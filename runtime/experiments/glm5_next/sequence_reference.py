"""Layer-streamed official-FP8 reference for frozen token sequences.

This offline acceptance tool executes every known token in every frozen
sequence through one Target decoder layer before loading the next layer.  It
therefore preserves exact per-sequence KDA/DSA state while amortizing each
large layer load across all prompts.  Candidate continuations are never trusted
as reference truth: the official Target Router and logits verify every
teacher-forced transition and identify the first divergent token.

This module is intentionally model-specific and may use vLLM/PyTorch and the
source checkpoint.  None of it is part of Mirage's model-generic online path.
"""

from __future__ import annotations

import argparse
import gc
import os
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import full_model_reference as full
import layerwise_reference as support

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class SequenceSpec:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    continuation_token_ids: tuple[int, ...]
    max_new_tokens: int

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self.prompt_token_ids + self.continuation_token_ids


@dataclass
class SequenceCarry:
    hidden: torch.Tensor
    residual: torch.Tensor | None
    post: torch.Tensor | None
    comb: torch.Tensor | None


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _token_ids(value: object, label: str, *, allow_empty: bool) -> tuple[int, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "an array" if allow_empty else "a non-empty array"
        raise support.ReferenceProbeError(f"{label} must be {qualifier}")
    if not all(_is_non_negative_int(item) for item in value):
        raise support.ReferenceProbeError(
            f"{label} must contain only non-negative integer token IDs"
        )
    return tuple(value)


def _candidate_map(candidate: object | None) -> dict[str, tuple[int, ...]]:
    if candidate is None:
        return {}
    if not isinstance(candidate, dict) or candidate.get("schema_version") != 1:
        raise support.ReferenceProbeError(
            "candidate continuation fixture must use schema_version 1"
        )
    rows = candidate.get("sequences")
    if not isinstance(rows, list) or not rows:
        raise support.ReferenceProbeError(
            "candidate continuation fixture must contain sequences"
        )
    result: dict[str, tuple[int, ...]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise support.ReferenceProbeError(
                f"candidate sequences[{index}] must be an object"
            )
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise support.ReferenceProbeError(
                f"candidate sequences[{index}].request_id must be non-empty"
            )
        if request_id in result:
            raise support.ReferenceProbeError(
                f"duplicate candidate request_id: {request_id}"
            )
        result[request_id] = _token_ids(
            row.get("continuation_token_ids"),
            f"candidate {request_id}.continuation_token_ids",
            allow_empty=True,
        )
    return result


def _parse_sequences(
    fixture: object,
    candidate: object | None,
    max_positions: int,
) -> tuple[SequenceSpec, ...]:
    if not isinstance(fixture, dict) or fixture.get("schema_version") != 1:
        raise support.ReferenceProbeError("prompt fixture must use schema_version 1")
    sequence_limit = fixture.get("sequence_limit")
    if (
        isinstance(sequence_limit, bool)
        or not isinstance(sequence_limit, int)
        or sequence_limit <= 0
        or sequence_limit > max_positions
    ):
        raise support.ReferenceProbeError(
            "prompt fixture sequence_limit must fit --max-positions"
        )
    rows = fixture.get("prompts")
    if not isinstance(rows, list) or not rows:
        raise support.ReferenceProbeError("prompt fixture must contain prompts")
    candidates = _candidate_map(candidate)
    result: list[SequenceSpec] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise support.ReferenceProbeError(f"prompts[{index}] must be an object")
        request_id = row.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise support.ReferenceProbeError(
                f"prompts[{index}].request_id must be non-empty"
            )
        if request_id in seen:
            raise support.ReferenceProbeError(f"duplicate request_id: {request_id}")
        seen.add(request_id)
        prompt = _token_ids(
            row.get("input_token_ids"),
            f"prompt {request_id}.input_token_ids",
            allow_empty=False,
        )
        if row.get("input_tokens") != len(prompt):
            raise support.ReferenceProbeError(
                f"prompt {request_id}.input_tokens does not match token IDs"
            )
        max_new_tokens = row.get("max_new_tokens")
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens <= 0
        ):
            raise support.ReferenceProbeError(
                f"prompt {request_id}.max_new_tokens must be positive"
            )
        continuation = candidates.get(request_id, ())
        if len(continuation) > max_new_tokens:
            raise support.ReferenceProbeError(
                f"candidate {request_id} exceeds max_new_tokens"
            )
        if len(prompt) + len(continuation) > sequence_limit:
            raise support.ReferenceProbeError(
                f"sequence {request_id} exceeds frozen sequence_limit"
            )
        result.append(
            SequenceSpec(
                request_id=request_id,
                prompt_token_ids=prompt,
                continuation_token_ids=continuation,
                max_new_tokens=max_new_tokens,
            )
        )
    unknown = sorted(set(candidates) - seen)
    missing = sorted(seen - set(candidates)) if candidate is not None else []
    if unknown or missing:
        raise support.ReferenceProbeError(
            "candidate request IDs must exactly match prompts: "
            f"unknown={unknown}, missing={missing}"
        )
    return tuple(result)


def _teacher_forced_verdict(
    spec: SequenceSpec, greedy_token_ids: list[int]
) -> dict[str, object]:
    if len(greedy_token_ids) != len(spec.token_ids):
        raise support.ReferenceProbeError(
            f"{spec.request_id} logits count does not match sequence length"
        )
    prompt_length = len(spec.prompt_token_ids)
    official = [
        greedy_token_ids[prompt_length - 1 + offset]
        for offset in range(len(spec.continuation_token_ids))
    ]
    first_mismatch = next(
        (
            offset
            for offset, (actual, expected) in enumerate(
                zip(spec.continuation_token_ids, official)
            )
            if actual != expected
        ),
        None,
    )
    valid_prefix = (
        len(spec.continuation_token_ids) if first_mismatch is None else first_mismatch
    )
    recommended = list(spec.continuation_token_ids[:valid_prefix])
    if first_mismatch is not None:
        recommended.append(official[first_mismatch])
    elif len(recommended) < spec.max_new_tokens:
        recommended.append(greedy_token_ids[-1])
    return {
        "prompt_tokens": prompt_length,
        "candidate_tokens": len(spec.continuation_token_ids),
        "max_new_tokens": spec.max_new_tokens,
        "verified_candidate_prefix_tokens": valid_prefix,
        "candidate_matches": first_mismatch is None,
        "generation_complete": (
            first_mismatch is None
            and len(spec.continuation_token_ids) == spec.max_new_tokens
        ),
        "first_mismatch_offset": first_mismatch,
        "official_greedy_for_candidate_positions": official,
        "next_greedy_token_id": greedy_token_ids[-1],
        "recommended_continuation_token_ids": recommended,
    }


def _read_embeddings(
    model_root: Path,
    sequences: tuple[SequenceSpec, ...],
    dtype: torch.dtype,
) -> list[SequenceCarry]:
    import torch
    from safetensors import safe_open

    name = "model.language_model.embed_tokens.weight"
    index = support._load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not isinstance(weight_map.get(name), str):
        raise support.ReferenceProbeError(f"tensor is absent from index: {name}")
    shard = weight_map[name]
    if Path(shard).name != shard:
        raise support.ReferenceProbeError(f"unsafe embedding shard path: {shard}")
    unique_ids = sorted({token for spec in sequences for token in spec.token_ids})
    rows: dict[int, torch.Tensor] = {}
    with safe_open(model_root / shard, framework="pt") as tensors:
        available = set(tensors.keys())
        if name not in available:
            raise support.ReferenceProbeError(
                f"index/header mismatch for {name} in {shard}"
            )
        view = tensors.get_slice(name)
        shape = view.get_shape()
        if len(shape) != 2:
            raise support.ReferenceProbeError(
                f"embedding tensor must be rank two, got {shape}"
            )
        for token_id in unique_ids:
            if token_id >= shape[0]:
                raise support.ReferenceProbeError(
                    f"token {token_id} is outside embedding shape {shape}"
                )
            rows[token_id] = view[token_id : token_id + 1]
    return [
        SequenceCarry(
            hidden=torch.cat([rows[token] for token in spec.token_ids]).to(
                device="cuda", dtype=dtype
            ),
            residual=None,
            post=None,
            comb=None,
        )
        for spec in sequences
    ]


def _validate_step_output(
    layer: object,
    layer_id: int,
    final_layer_id: int,
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    post: torch.Tensor | None,
    comb: torch.Tensor | None,
    hidden_size: int,
) -> None:
    import torch

    if tuple(hidden.shape) != (1, hidden_size):
        raise support.ReferenceProbeError(
            f"layer {layer_id} hidden shape is {tuple(hidden.shape)}"
        )
    if layer_id == final_layer_id:
        if residual is not None or post is not None or comb is not None:
            raise support.ReferenceProbeError(
                "final decoder layer did not contract mHC carry"
            )
    else:
        expected = {
            "residual": (1, layer.n, hidden_size),
            "post": (1, layer.n, 1),
            "comb": (1, layer.n, layer.n),
        }
        for name, value in (
            ("residual", residual),
            ("post", post),
            ("comb", comb),
        ):
            if value is None or tuple(value.shape) != expected[name]:
                raise support.ReferenceProbeError(
                    f"layer {layer_id} {name} shape is "
                    f"{None if value is None else tuple(value.shape)}"
                )
    for name, value in (
        ("hidden", hidden),
        ("residual", residual),
        ("post", post),
        ("comb", comb),
    ):
        if value is not None and not bool(torch.isfinite(value).all().item()):
            raise support.ReferenceProbeError(
                f"layer {layer_id} produced non-finite {name}"
            )


def _route_receipt(
    layer: object,
    runner: object | None,
    captured: list[torch.Tensor],
    expected_steps: int,
) -> dict[str, object] | None:
    import torch

    if runner is None:
        if captured:
            raise support.ReferenceProbeError("dense layer emitted MoE routes")
        return None
    if len(captured) != expected_steps:
        raise support.ReferenceProbeError(
            f"MoE router emitted {len(captured)} of {expected_steps} routes"
        )
    ids = torch.cat(captured, dim=0)
    experts_per_token = runner.moe_config.experts_per_token
    if tuple(ids.shape) != (expected_steps, experts_per_token):
        raise support.ReferenceProbeError(
            f"unexpected routed expert shape: {tuple(ids.shape)}"
        )
    if bool(((ids < 0) | (ids >= layer.num_experts)).any().item()):
        raise support.ReferenceProbeError("router returned an invalid Expert ID")
    if any(torch.unique(row).numel() != experts_per_token for row in ids):
        raise support.ReferenceProbeError("router returned duplicate Expert IDs")
    receipt = support._tensor_receipt(ids)
    receipt["expert_ids"] = [[int(value) for value in row] for row in ids.tolist()]
    return receipt


def _cache_receipt_kda(state: dict[str, object]) -> dict[str, object]:
    active = int(state["active_block_id"])
    null = int(state["null_block_id"])
    conv_state = state["conv_state"]
    recurrent_state = state["recurrent_state"]
    values = {
        "conv_active": support._tensor_receipt(conv_state[active]),
        "recurrent_active": support._tensor_receipt(recurrent_state[active]),
        "conv_null": support._tensor_receipt(conv_state[null]),
        "recurrent_null": support._tensor_receipt(recurrent_state[null]),
    }
    if values["conv_active"]["nonzero_count"] == 0:
        raise support.ReferenceProbeError("KDA conv state did not advance")
    if values["recurrent_active"]["nonzero_count"] == 0:
        raise support.ReferenceProbeError("KDA recurrent state did not advance")
    if values["conv_null"]["nonzero_count"]:
        raise support.ReferenceProbeError("KDA modified reserved conv null block")
    if values["recurrent_null"]["nonzero_count"]:
        raise support.ReferenceProbeError("KDA modified reserved recurrent null block")
    if not all(value["finite"] for value in values.values()):
        raise support.ReferenceProbeError("KDA state contains non-finite values")
    return {"kind": "kda", **values}


def _cache_receipt_dsa(
    layer: object,
    caches: dict[str, torch.Tensor],
    layouts: dict[str, dict[str, object]],
    sequence_length: int,
) -> dict[str, object]:
    import torch

    outer = layer.self_attn
    indexer = outer.indexer
    if indexer is None:
        raise support.ReferenceProbeError("DSA layer has no indexer")
    main_name = outer.mla_attn.mla_attn.layer_name
    indexer_name = indexer.k_cache.prefix
    tail_name = indexer.tail_cache.prefix
    expected_names = {main_name, indexer_name, tail_name}
    if set(caches) != expected_names:
        raise support.ReferenceProbeError(
            f"unexpected DSA cache set: {sorted(caches)} != {sorted(expected_names)}"
        )
    main = support._tensor_receipt(caches[main_name])
    compressed = support._tensor_receipt(caches[indexer_name])
    tail = support._tensor_receipt(caches[tail_name])
    kpool = int(layouts[tail_name]["storage_block_size"])
    if main["nonzero_count"] == 0 or tail["nonzero_count"] == 0:
        raise support.ReferenceProbeError("DSA cache did not advance")
    if sequence_length < kpool and compressed["nonzero_count"] != 0:
        raise support.ReferenceProbeError("DSA compressed an incomplete kpool")
    if sequence_length >= kpool and compressed["nonzero_count"] == 0:
        raise support.ReferenceProbeError("DSA did not compress a complete kpool")
    if not main["finite"] or not compressed["finite"] or not tail["finite"]:
        raise support.ReferenceProbeError("DSA cache contains non-finite values")
    topk_row = outer.mla_attn.topk_indices_buffer[0]
    valid_positions = torch.nonzero(topk_row >= 0).flatten()
    valid_values = topk_row.index_select(0, valid_positions)
    expected = list(range(sequence_length))
    if (
        sorted(valid_values.tolist()) != expected
        or valid_values.numel() != sequence_length
        or bool((topk_row < -1).any().item())
    ):
        raise support.ReferenceProbeError(
            f"DSA final causal set is {valid_values.tolist()}"
        )
    return {
        "kind": "dsa",
        "layouts": layouts,
        "main": main,
        "indexer": compressed,
        "tail": tail,
        "topk": support._tensor_receipt(topk_row),
        "topk_valid_buffer_positions": valid_positions.tolist(),
        "topk_valid_token_indices": valid_values.tolist(),
    }


def _execute_layer_sequences(
    loaded: full.LoadedLayer,
    carries: list[SequenceCarry],
    sequences: tuple[SequenceSpec, ...],
    vllm_config: object,
    layer_id: int,
    final_layer_id: int,
) -> tuple[list[SequenceCarry], dict[str, object]]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    if len(carries) != len(sequences):
        raise support.ReferenceProbeError("sequence/carry count mismatch")
    layer = loaded.module
    kind = str(loaded.receipt["kind"])
    runners = [module for module in layer.modules() if isinstance(module, MoERunner)]
    expected_runners = 1 if bool(loaded.receipt["is_moe"]) else 0
    if len(runners) != expected_runners:
        raise support.ReferenceProbeError(
            f"layer {layer_id} expected {expected_runners} MoE runners, "
            f"found {len(runners)}"
        )
    runner = runners[0] if runners else None
    kda_metadata = None
    kda_state = None
    dsa_caches = None
    dsa_layouts = None
    dsa_main_name = None
    if kind == "linear_attention":
        kda_metadata, kda_state = full._kda_metadata(layer)
    elif kind == "deepseek_sparse_attention":
        reset_workspace_manager()
        init_workspace_manager(torch.device("cuda"))
        dsa_caches, dsa_layouts = support._allocate_attention_caches(layer, vllm_config)
        dsa_main_name = layer.self_attn.mla_attn.mla_attn.layer_name
    else:
        raise support.ReferenceProbeError(
            f"unsupported layer type at {layer_id}: {kind}"
        )

    hidden_size = vllm_config.model_config.hf_config.hidden_size
    next_carries: list[SequenceCarry] = []
    sequence_receipts: list[dict[str, object]] = []
    started = time.monotonic()
    for spec, carry in zip(sequences, carries):
        outputs: list[torch.Tensor] = []
        residuals: list[torch.Tensor] = []
        posts: list[torch.Tensor] = []
        combs: list[torch.Tensor] = []
        captured: list[torch.Tensor] = []
        if runner is not None:
            runner.router.set_capture_fn(
                lambda ids, target=captured: target.append(ids.detach().clone())
            )
        if kda_state is not None:
            kda_state["conv_state"].zero_()
            kda_state["recurrent_state"].zero_()
        if dsa_caches is not None:
            for cache in dsa_caches.values():
                cache.zero_()
        sequence_started = time.monotonic()
        try:
            for position in range(len(spec.token_ids)):
                position_tensor = torch.tensor(
                    [position], dtype=torch.long, device="cuda"
                )
                if kind == "linear_attention":
                    metadata = kda_metadata
                    slot_mapping = None
                else:
                    metadata, main_slot = support._dsa_decode_metadata(
                        layer, dsa_layouts, position
                    )
                    slot_mapping = {dsa_main_name: main_slot}
                    topk_buffer = layer.self_attn.mla_attn.topk_indices_buffer
                    if topk_buffer is None:
                        raise support.ReferenceProbeError(
                            "DSA layer has no top-k token buffer"
                        )
                    topk_buffer.fill_(-2)
                residual_input = (
                    carry.residual[position : position + 1]
                    if carry.residual is not None
                    else None
                )
                post_input = (
                    carry.post[position : position + 1]
                    if carry.post is not None
                    else None
                )
                comb_input = (
                    carry.comb[position : position + 1]
                    if carry.comb is not None
                    else None
                )
                route_offset = len(captured)
                with (
                    torch.inference_mode(),
                    set_forward_context(
                        metadata,
                        vllm_config,
                        num_tokens=1,
                        slot_mapping=slot_mapping,
                        skip_compiled=True,
                    ),
                ):
                    hidden, residual, post, comb = layer(
                        position_tensor,
                        carry.hidden[position : position + 1],
                        residual_input,
                        post_input,
                        comb_input,
                    )
                if runner is not None and len(captured) != route_offset + 1:
                    raise support.ReferenceProbeError(
                        f"layer {layer_id} did not emit one route at "
                        f"{spec.request_id}[{position}]"
                    )
                _validate_step_output(
                    layer,
                    layer_id,
                    final_layer_id,
                    hidden,
                    residual,
                    post,
                    comb,
                    hidden_size,
                )
                if kind == "deepseek_sparse_attention":
                    topk_row = layer.self_attn.mla_attn.topk_indices_buffer[0]
                    valid_positions = torch.nonzero(topk_row >= 0).flatten()
                    valid_values = topk_row.index_select(0, valid_positions)
                    expected = list(range(position + 1))
                    if (
                        sorted(valid_values.tolist()) != expected
                        or valid_values.numel() != position + 1
                        or bool((topk_row < -1).any().item())
                    ):
                        raise support.ReferenceProbeError(
                            f"layer {layer_id} DSA causal set diverged at "
                            f"{spec.request_id}[{position}]"
                        )
                outputs.append(hidden.detach().clone())
                if residual is not None:
                    residuals.append(residual.detach().clone())
                    posts.append(post.detach().clone())
                    combs.append(comb.detach().clone())
            torch.cuda.synchronize()
        finally:
            if runner is not None:
                runner.router.set_capture_fn(None)

        next_carry = SequenceCarry(
            hidden=torch.cat(outputs, dim=0),
            residual=torch.cat(residuals, dim=0) if residuals else None,
            post=torch.cat(posts, dim=0) if posts else None,
            comb=torch.cat(combs, dim=0) if combs else None,
        )
        route = _route_receipt(layer, runner, captured, len(spec.token_ids))
        if kind == "linear_attention":
            cache = _cache_receipt_kda(kda_state)
        else:
            cache = _cache_receipt_dsa(
                layer, dsa_caches, dsa_layouts, len(spec.token_ids)
            )
        carry_receipts = {
            "hidden": support._tensor_receipt(next_carry.hidden),
            "residual": (
                support._tensor_receipt(next_carry.residual)
                if next_carry.residual is not None
                else None
            ),
            "post": (
                support._tensor_receipt(next_carry.post)
                if next_carry.post is not None
                else None
            ),
            "comb": (
                support._tensor_receipt(next_carry.comb)
                if next_carry.comb is not None
                else None
            ),
        }
        sequence_receipts.append(
            {
                "request_id": spec.request_id,
                "tokens": len(spec.token_ids),
                "elapsed_seconds": round(time.monotonic() - sequence_started, 6),
                "carry": carry_receipts,
                "route": route,
                "cache": cache,
            }
        )
        next_carries.append(next_carry)

    return next_carries, {
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "sequences": sequence_receipts,
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": full._rss_bytes(),
    }


def _carry_tensors(carries: list[SequenceCarry]) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for index, carry in enumerate(carries):
        prefix = f"sequence_{index:03d}"
        result[f"{prefix}.hidden"] = carry.hidden.detach().cpu().contiguous()
        for name in ("residual", "post", "comb"):
            value = getattr(carry, name)
            if value is not None:
                result[f"{prefix}.{name}"] = value.detach().cpu().contiguous()
    return result


def _save_progress(
    state_dir: Path,
    identity: dict[str, object],
    next_layer: int,
    carries: list[SequenceCarry],
    layer_receipts: list[dict[str, object]],
) -> None:
    from safetensors.torch import save_file

    state_dir.mkdir(parents=True, exist_ok=True)
    filename = f"carries-{next_layer:02d}.safetensors"
    final_path = state_dir / filename
    temporary = state_dir / f".{filename}.{os.getpid()}.tmp"
    tensors = _carry_tensors(carries)
    save_file(tensors, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(final_path)
    final_path.chmod(0o644)
    full._atomic_json(
        state_dir / "progress.json",
        {
            "schema_version": 1,
            "identity": identity,
            "next_layer": next_layer,
            "carry_file": filename,
            "carry": {
                name: support._tensor_receipt(value) for name, value in tensors.items()
            },
            "layers": layer_receipts,
        },
    )


def _load_progress(
    state_dir: Path,
    identity: dict[str, object],
    sequence_count: int,
) -> tuple[int, list[SequenceCarry], list[dict[str, object]]] | None:
    from safetensors.torch import load_file

    progress_path = state_dir / "progress.json"
    if not progress_path.exists():
        return None
    progress = support._load_object(progress_path, "sequence reference progress")
    if progress.get("schema_version") != 1 or progress.get("identity") != identity:
        raise support.ReferenceProbeError(
            "stale or incompatible sequence reference progress"
        )
    next_layer = progress.get("next_layer")
    filename = progress.get("carry_file")
    receipts = progress.get("carry")
    layers = progress.get("layers")
    if (
        isinstance(next_layer, bool)
        or not isinstance(next_layer, int)
        or next_layer < 0
        or not isinstance(filename, str)
        or Path(filename).name != filename
        or not isinstance(receipts, dict)
        or not isinstance(layers, list)
    ):
        raise support.ReferenceProbeError("malformed sequence reference progress")
    tensors = load_file(state_dir / filename, device="cpu")
    if set(tensors) != set(receipts):
        raise support.ReferenceProbeError("progress carry tensor set is invalid")
    for name, expected in receipts.items():
        if not isinstance(expected, dict):
            raise support.ReferenceProbeError("progress carry receipt is malformed")
        actual = support._tensor_receipt(tensors[name])
        if actual.get("sha256") != expected.get("sha256"):
            raise support.ReferenceProbeError(f"progress hash mismatch for {name}")
    carries: list[SequenceCarry] = []
    for index in range(sequence_count):
        prefix = f"sequence_{index:03d}"
        hidden_name = f"{prefix}.hidden"
        if hidden_name not in tensors:
            raise support.ReferenceProbeError(f"progress lacks {hidden_name}")
        carries.append(
            SequenceCarry(
                hidden=tensors[hidden_name].to(device="cuda"),
                residual=(
                    tensors[f"{prefix}.residual"].to(device="cuda")
                    if f"{prefix}.residual" in tensors
                    else None
                ),
                post=(
                    tensors[f"{prefix}.post"].to(device="cuda")
                    if f"{prefix}.post" in tensors
                    else None
                ),
                comb=(
                    tensors[f"{prefix}.comb"].to(device="cuda")
                    if f"{prefix}.comb" in tensors
                    else None
                ),
            )
        )
    return next_layer, carries, layers


def _validate_loaded_carries(
    carries: list[SequenceCarry],
    sequences: tuple[SequenceSpec, ...],
    next_layer: int,
    final_layer_count: int,
    hidden_size: int,
) -> None:
    import torch

    if len(carries) != len(sequences):
        raise support.ReferenceProbeError("sequence/carry count mismatch")
    expect_deferred = 0 < next_layer < final_layer_count
    for spec, carry in zip(sequences, carries):
        tokens = len(spec.token_ids)
        if tuple(carry.hidden.shape) != (tokens, hidden_size):
            raise support.ReferenceProbeError(
                f"{spec.request_id} checkpoint hidden shape is "
                f"{tuple(carry.hidden.shape)}"
            )
        deferred = (carry.residual, carry.post, carry.comb)
        if expect_deferred and any(value is None for value in deferred):
            raise support.ReferenceProbeError(
                f"{spec.request_id} checkpoint dropped deferred mHC carry"
            )
        if not expect_deferred and any(value is not None for value in deferred):
            raise support.ReferenceProbeError(
                f"{spec.request_id} checkpoint has unexpected mHC carry"
            )
        for name, value in (
            ("hidden", carry.hidden),
            ("residual", carry.residual),
            ("post", carry.post),
            ("comb", carry.comb),
        ):
            if value is not None and value.shape[0] != tokens:
                raise support.ReferenceProbeError(
                    f"{spec.request_id} checkpoint {name} token dimension is "
                    f"{value.shape[0]}, expected {tokens}"
                )
            if value is not None and not bool(torch.isfinite(value).all().item()):
                raise support.ReferenceProbeError(
                    f"{spec.request_id} checkpoint {name} is non-finite"
                )


def _finish_sequences(
    model_root: Path,
    vllm_config: object,
    sequences: tuple[SequenceSpec, ...],
    carries: list[SequenceCarry],
) -> dict[str, object]:
    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = vllm_config.model_config.hf_config
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with set_default_torch_dtype(vllm_config.model_config.dtype), torch.device("cuda"):
        norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix="lm_head",
        )
    norm_source = full._read_source_tensor(
        model_root, "model.language_model.norm.weight"
    )
    head_source = full._read_source_tensor(model_root, "lm_head.weight")
    getattr(norm.weight, "weight_loader", default_weight_loader)(
        norm.weight, norm_source
    )
    getattr(head.weight, "weight_loader", default_weight_loader)(
        head.weight, head_source
    )
    del norm_source, head_source
    gc.collect()
    process_weights_after_loading(head, vllm_config.model_config, torch.device("cuda"))
    processor = LogitsProcessor(
        config.vocab_size, scale=getattr(config, "logit_scale", 1.0)
    )
    receipts: list[dict[str, object]] = []
    for spec, carry in zip(sequences, carries):
        with torch.inference_mode():
            normalized = norm(carry.hidden)
            logits = processor(head, normalized)
        torch.cuda.synchronize()
        expected_shape = (len(spec.token_ids), config.vocab_size)
        if logits is None or tuple(logits.shape) != expected_shape:
            raise support.ReferenceProbeError(
                f"unexpected logits shape for {spec.request_id}: "
                f"{None if logits is None else tuple(logits.shape)}"
            )
        if not bool(torch.isfinite(logits).all().item()):
            raise support.ReferenceProbeError(
                f"final logits contain non-finite values for {spec.request_id}"
            )
        float_logits = logits.float()
        top_values, top_ids = torch.topk(float_logits, k=10, dim=-1)
        greedy = torch.argmax(logits, dim=-1)
        greedy_ids = [int(value) for value in greedy.tolist()]
        receipts.append(
            {
                "request_id": spec.request_id,
                "tokens": len(spec.token_ids),
                "candidate_continuation_token_ids": list(spec.continuation_token_ids),
                "normalized_hidden": support._tensor_receipt(normalized),
                "logits": support._tensor_receipt(logits),
                "greedy_token_ids_by_position": greedy_ids,
                "top10_token_ids_by_position": [
                    [int(value) for value in row] for row in top_ids.tolist()
                ],
                "top10_logits_by_position": [
                    [float(value) for value in row] for row in top_values.tolist()
                ],
                "teacher_forced": _teacher_forced_verdict(spec, greedy_ids),
            }
        )
    return {
        "sequences": receipts,
        "all_candidates_match": all(
            row["teacher_forced"]["candidate_matches"] for row in receipts
        ),
        "all_generations_complete": all(
            row["teacher_forced"]["generation_complete"] for row in receipts
        ),
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": full._rss_bytes(),
    }


def run(
    model_root: Path,
    prompt_fixture: Path,
    candidate_continuations: Path | None,
    max_positions: int,
    state_dir: Path,
    output: Path,
    stop_after_layer: int | None,
    container_image: str,
    container_image_id: str,
    memory_ceiling_bytes: int,
) -> dict[str, object]:
    import torch
    from vllm.config import set_current_vllm_config

    model_root = model_root.resolve(strict=True)
    prompt_fixture = prompt_fixture.resolve(strict=True)
    candidate_continuations = (
        candidate_continuations.resolve(strict=True)
        if candidate_continuations is not None
        else None
    )
    fixture = support._load_object(prompt_fixture, "prompt fixture")
    candidate = (
        support._load_object(candidate_continuations, "candidate continuations")
        if candidate_continuations is not None
        else None
    )
    sequences = _parse_sequences(fixture, candidate, max_positions)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = support._load_object(config_path, "Target config")
    text = support._text_config(config)
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or not layer_types:
        raise support.ReferenceProbeError("Target layer_types must be non-empty")
    final_layer_id = len(layer_types) - 1
    if stop_after_layer is not None and not 0 <= stop_after_layer <= final_layer_id:
        raise support.ReferenceProbeError("--stop-after-layer is out of range")
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    block_size = support._required_block_size(text, capability[0])
    topk_width = support._topk_buffer_width(text)
    identity = {
        "runner_sha256": support._file_sha256(Path(__file__).resolve()),
        "layer_runner_sha256": support._file_sha256(Path(full.__file__).resolve()),
        "support_sha256": support._file_sha256(Path(support.__file__).resolve()),
        "model_root_basename": model_root.name,
        "config_sha256": support._file_sha256(config_path),
        "index_sha256": support._file_sha256(index_path),
        "prompt_fixture_sha256": support._file_sha256(prompt_fixture),
        "candidate_continuations_sha256": (
            support._file_sha256(candidate_continuations)
            if candidate_continuations is not None
            else None
        ),
        "request_ids": [spec.request_id for spec in sequences],
        "sequence_lengths": [len(spec.token_ids) for spec in sequences],
        "max_positions": max_positions,
        "block_size": block_size,
        "cuda_capability": list(capability),
        "num_hidden_layers": len(layer_types),
        "container_image": container_image,
        "container_image_id": container_image_id,
        "memory_ceiling_bytes": memory_ceiling_bytes,
    }
    vllm_config = support._make_vllm_config(model_root, max_positions, block_size)
    started = time.monotonic()
    with support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
        resumed = _load_progress(state_dir, identity, len(sequences))
        if resumed is None:
            carries = _read_embeddings(
                model_root, sequences, vllm_config.model_config.dtype
            )
            next_layer = 0
            layer_receipts: list[dict[str, object]] = []
        else:
            next_layer, carries, layer_receipts = resumed
        _validate_loaded_carries(
            carries,
            sequences,
            next_layer,
            len(layer_types),
            vllm_config.model_config.hf_config.hidden_size,
        )
        if next_layer != len(layer_receipts) or not 0 <= next_layer <= len(layer_types):
            raise support.ReferenceProbeError(
                "progress layer count does not match next_layer"
            )
        layer_ids = [row.get("layer_id") for row in layer_receipts]
        if layer_ids != list(range(next_layer)):
            raise support.ReferenceProbeError(
                "progress layer receipts are not a contiguous prefix"
            )
        last_requested = (
            final_layer_id if stop_after_layer is None else stop_after_layer
        )
        if next_layer > last_requested + 1:
            raise support.ReferenceProbeError(
                "progress is beyond the requested stop layer"
            )
        topk_buffer = torch.empty(
            max_positions, topk_width, dtype=torch.int32, device="cuda"
        )
        for layer_id in range(next_layer, last_requested + 1):
            with full._loaded_layer(
                model_root, layer_id, vllm_config, topk_buffer
            ) as loaded:
                carries, execution = _execute_layer_sequences(
                    loaded,
                    carries,
                    sequences,
                    vllm_config,
                    layer_id,
                    final_layer_id,
                )
                layer_receipts.append(
                    {
                        "layer_id": layer_id,
                        "load": loaded.receipt,
                        "execution": execution,
                    }
                )
                observed = max(
                    int(loaded.receipt["load_peak_reserved_bytes"]),
                    int(loaded.receipt["load_rss_bytes"]),
                    int(execution["peak_reserved_bytes"]),
                    int(execution["rss_bytes"]),
                )
                if observed > memory_ceiling_bytes:
                    raise support.ReferenceProbeError(
                        f"layer {layer_id} exceeded memory ceiling: "
                        f"{observed} > {memory_ceiling_bytes}"
                    )
            del loaded
            gc.collect()
            torch.cuda.empty_cache()
            layer_receipts[-1]["post_unload_memory"] = {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "rss_bytes": full._rss_bytes(),
            }
            _save_progress(
                state_dir,
                identity,
                layer_id + 1,
                carries,
                layer_receipts,
            )

        complete = last_requested == final_layer_id
        final = (
            _finish_sequences(model_root, vllm_config, sequences, carries)
            if complete
            else None
        )
        if final is not None:
            observed = max(int(final["peak_reserved_bytes"]), int(final["rss_bytes"]))
            if observed > memory_ceiling_bytes:
                raise support.ReferenceProbeError(
                    f"final head exceeded memory ceiling: "
                    f"{observed} > {memory_ceiling_bytes}"
                )
        receipt = {
            "schema_version": 1,
            "status": "pass" if complete else "partial",
            "probe": "glm5next-layer-streamed-sequence-reference",
            "identity": identity,
            "environment": {
                "gpu": torch.cuda.get_device_name(0),
                "cuda_capability": list(capability),
                "torch": torch.__version__,
                "vllm": version("vllm"),
            },
            "next_layer": last_requested + 1,
            "layers": layer_receipts,
            "final": final,
            "elapsed_seconds_this_process": round(time.monotonic() - started, 6),
        }
        full._atomic_json(output, receipt)
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--prompt-fixture", type=Path, required=True)
    parser.add_argument("--candidate-continuations", type=Path)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-after-layer", type=int)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument(
        "--memory-ceiling-bytes", type=int, default=64 * 1024 * 1024 * 1024
    )
    args = parser.parse_args()
    if args.max_positions <= 0:
        parser.error("--max-positions must be positive")
    if args.memory_ceiling_bytes <= 0:
        parser.error("--memory-ceiling-bytes must be positive")
    try:
        run(
            args.model_root,
            args.prompt_fixture,
            args.candidate_continuations,
            args.max_positions,
            args.state_dir,
            args.output,
            args.stop_after_layer,
            args.container_image,
            args.container_image_id,
            args.memory_ceiling_bytes,
        )
    except support.ReferenceProbeError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

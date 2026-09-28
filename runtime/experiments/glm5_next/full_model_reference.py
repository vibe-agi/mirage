"""Crash-resumable, layer-streamed GLM5Next official-FP8 reference.

This is an offline acceptance tool, not Mirage's online runtime.  It constructs
and finalizes one upstream vLLM decoder layer at a time, advances one frozen
token through the complete Target graph, checkpoints the mHC carry after every
layer, and unloads that layer before constructing the next one.  The source
checkpoint and Python framework are intentionally permitted only on this side
of the reference boundary.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import layerwise_reference as support

if TYPE_CHECKING:
    import torch


@dataclass
class LayerCarry:
    hidden: torch.Tensor
    residual: torch.Tensor | None
    post: torch.Tensor | None
    comb: torch.Tensor | None


@dataclass
class LoadedLayer:
    module: object
    receipt: dict[str, object]


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB":
                return int(fields[1]) * 1024
    raise support.ReferenceProbeError("cannot read VmRSS from /proc/self/status")


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _read_source_tensor(model_root: Path, tensor_name: str) -> torch.Tensor:
    from safetensors import safe_open

    index = support._load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict) or not isinstance(
        raw_map.get(tensor_name), str
    ):
        raise support.ReferenceProbeError(
            f"tensor is absent from index: {tensor_name}"
        )
    shard = raw_map[tensor_name]
    if Path(shard).name != shard:
        raise support.ReferenceProbeError(f"unsafe shard path in index: {shard}")
    with safe_open(model_root / shard, framework="pt") as tensors:
        available = set(tensors.keys())
        if tensor_name not in available:
            raise support.ReferenceProbeError(
                f"index/header mismatch for {tensor_name} in {shard}"
            )
        return tensors.get_tensor(tensor_name)


@contextmanager
def _loaded_layer(
    model_root: Path,
    layer_id: int,
    vllm_config: object,
    topk_buffer: torch.Tensor,
) -> Iterator[LoadedLayer]:
    import torch
    from vllm.model_executor.model_loader.utils import (
        process_weights_after_loading,
    )
    from vllm.models.glm5next.nvidia.model import (
        Glm5NextDecoderLayer,
        Glm5NextModel,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    text = support._text_config(
        support._load_object(model_root / "config.json", "Target config")
    )
    layer_kind = support._layer_kind(text, layer_id)
    selection, by_shard = support._select_layer_sources(model_root, layer_id)
    contexts = vllm_config.compilation_config.static_forward_context
    prior_context_names = set(contexts)
    prefix = f"model.layers.{layer_id}"
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    layer = None
    shell = None
    try:
        with set_default_torch_dtype(vllm_config.model_config.dtype), torch.device(
            "cuda"
        ):
            layer = Glm5NextDecoderLayer(
                vllm_config,
                vllm_config.model_config.hf_config,
                layer_id,
                prefix=prefix,
                topk_indices_buffer=topk_buffer,
            )
            shell = torch.nn.Module()
            shell.config = vllm_config.model_config.hf_config
            shell.model = torch.nn.Module()
            shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})

        parameter_names = set(dict(shell.named_parameters()))
        parameter_bytes_before = sum(
            value.numel() * value.element_size() for value in shell.parameters()
        )
        loaded = Glm5NextModel.load_weights(
            shell,
            support._iter_layer_weights(
                model_root, layer_id, by_shard, accounting
            ),
        )
        missing = sorted(parameter_names - loaded)
        if accounting["source_tensors_yielded"] != selection.tensor_count:
            raise support.ReferenceProbeError(
                f"layer {layer_id} yielded "
                f"{accounting['source_tensors_yielded']} of "
                f"{selection.tensor_count} selected tensors"
            )
        if missing:
            raise support.ReferenceProbeError(
                f"layer {layer_id} has {len(missing)} missing parameters"
            )
        process_weights_after_loading(
            shell, vllm_config.model_config, torch.device("cuda")
        )
        layer.eval()
        torch.cuda.synchronize()
        receipt = {
            "kind": layer_kind,
            "is_moe": bool(layer._mlp_is_moe),
            "source_selection": {
                "tensor_count": selection.tensor_count,
                "shard_count": selection.shard_count,
                "tensor_names_sha256": selection.tensor_names_sha256,
            },
            **accounting,
            "loaded_parameter_records": len(loaded),
            "parameter_bytes_before_finalize": parameter_bytes_before,
            "parameter_bytes_after_finalize": sum(
                value.numel() * value.element_size()
                for value in shell.parameters()
            ),
            "load_elapsed_seconds": round(time.monotonic() - started, 6),
            "load_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "load_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "load_rss_bytes": _rss_bytes(),
        }
        yield LoadedLayer(module=layer, receipt=receipt)
    finally:
        for name in sorted(set(contexts) - prior_context_names):
            module = contexts.pop(name)
            if hasattr(module, "kv_cache"):
                module.kv_cache = None
        shell = None
        layer = None
        gc.collect()
        torch.cuda.empty_cache()


def _kda_metadata(layer: object) -> tuple[dict[str, object], dict[str, object]]:
    import torch
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import NULL_BLOCK_ID
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    active_block_id = NULL_BLOCK_ID + 1
    conv_state, recurrent_state = support._new_kda_state(
        layer, active_block_id + 1
    )
    layer.self_attn.kv_cache = (conv_state, recurrent_state)
    metadata = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=1,
        num_decode_tokens=1,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=1,
        non_spec_query_start_loc=torch.tensor(
            [0, 1], dtype=torch.int32, device="cuda"
        ),
        non_spec_state_indices_tensor=torch.tensor(
            [active_block_id], dtype=torch.int32, device="cuda"
        ),
    )
    return {layer.self_attn.prefix: metadata}, {
        "null_block_id": NULL_BLOCK_ID,
        "active_block_id": active_block_id,
        "conv_state": conv_state,
        "recurrent_state": recurrent_state,
    }


def _execute_layer(
    loaded: LoadedLayer,
    carry: LayerCarry,
    vllm_config: object,
    layer_id: int,
    final_layer_id: int,
) -> tuple[LayerCarry, dict[str, object]]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    layer = loaded.module
    layer_kind = str(loaded.receipt["kind"])
    position = torch.tensor([0], dtype=torch.long, device="cuda")
    cache_receipt: dict[str, object]
    slot_mapping = None
    if layer_kind == "linear_attention":
        metadata, state = _kda_metadata(layer)
        cache_receipt = {"kind": "kda", **state}
    elif layer_kind == "deepseek_sparse_attention":
        reset_workspace_manager()
        init_workspace_manager(torch.device("cuda"))
        caches, layouts = support._allocate_attention_caches(layer, vllm_config)
        metadata, main_slot_mapping = support._dsa_decode_metadata(
            layer, layouts, 0
        )
        main_name = layer.self_attn.mla_attn.mla_attn.layer_name
        indexer = layer.self_attn.indexer
        if indexer is None:
            raise support.ReferenceProbeError("DSA layer has no indexer")
        indexer_name = indexer.k_cache.prefix
        tail_name = indexer.tail_cache.prefix
        slot_mapping = {main_name: main_slot_mapping}
        cache_receipt = {
            "kind": "dsa",
            "layouts": layouts,
            "caches": caches,
            "main_name": main_name,
            "indexer_name": indexer_name,
            "tail_name": tail_name,
        }
        topk_buffer = layer.self_attn.mla_attn.topk_indices_buffer
        if topk_buffer is None:
            raise support.ReferenceProbeError("DSA layer has no top-k buffer")
        topk_buffer.fill_(-2)
    else:
        raise support.ReferenceProbeError(
            f"unsupported layer type at {layer_id}: {layer_kind}"
        )

    routed_experts: list[torch.Tensor] = []
    runners = [module for module in layer.modules() if isinstance(module, MoERunner)]
    expected_runner_count = 1 if bool(loaded.receipt["is_moe"]) else 0
    if len(runners) != expected_runner_count:
        raise support.ReferenceProbeError(
            f"layer {layer_id} expected {expected_runner_count} MoE runners, "
            f"found {len(runners)}"
        )
    if runners:
        runners[0].router.set_capture_fn(
            lambda ids: routed_experts.append(ids.detach().clone())
        )
    started = time.monotonic()
    try:
        with torch.inference_mode(), set_forward_context(
            metadata,
            vllm_config,
            num_tokens=1,
            slot_mapping=slot_mapping,
            skip_compiled=True,
        ):
            hidden, residual, post, comb = layer(
                position,
                carry.hidden,
                carry.residual,
                carry.post,
                carry.comb,
            )
        torch.cuda.synchronize()
    finally:
        if runners:
            runners[0].router.set_capture_fn(None)

    if layer_id == final_layer_id:
        if residual is not None or post is not None or comb is not None:
            raise support.ReferenceProbeError(
                "final decoder layer did not materialize and contract mHC carry"
            )
    elif residual is None or post is None or comb is None:
        raise support.ReferenceProbeError(
            f"layer {layer_id} dropped deferred mHC carry"
        )

    route_receipt = None
    if runners:
        if len(routed_experts) != 1:
            raise support.ReferenceProbeError(
                f"layer {layer_id} emitted {len(routed_experts)} routes"
            )
        ids = routed_experts[0]
        expected_experts = runners[0].moe_config.experts_per_token
        if tuple(ids.shape) != (1, expected_experts):
            raise support.ReferenceProbeError(
                f"layer {layer_id} route shape is {tuple(ids.shape)}"
            )
        if torch.unique(ids).numel() != expected_experts:
            raise support.ReferenceProbeError(
                f"layer {layer_id} route contains duplicate Experts"
            )
        if bool(((ids < 0) | (ids >= layer.num_experts)).any().item()):
            raise support.ReferenceProbeError(
                f"layer {layer_id} route contains an invalid Expert"
            )
        route_receipt = support._tensor_receipt(ids)

    if cache_receipt["kind"] == "kda":
        active = int(cache_receipt["active_block_id"])
        null = int(cache_receipt["null_block_id"])
        conv_state = cache_receipt["conv_state"]
        recurrent_state = cache_receipt["recurrent_state"]
        conv_active = support._tensor_receipt(conv_state[active])
        recurrent_active = support._tensor_receipt(recurrent_state[active])
        conv_null = support._tensor_receipt(conv_state[null])
        recurrent_null = support._tensor_receipt(recurrent_state[null])
        if conv_active["nonzero_count"] == 0:
            raise support.ReferenceProbeError(
                f"layer {layer_id} KDA conv state did not advance"
            )
        if recurrent_active["nonzero_count"] == 0:
            raise support.ReferenceProbeError(
                f"layer {layer_id} KDA recurrent state did not advance"
            )
        if conv_null["nonzero_count"] or recurrent_null["nonzero_count"]:
            raise support.ReferenceProbeError(
                f"layer {layer_id} modified the reserved KDA null block"
            )
        if not all(
            row["finite"]
            for row in (conv_active, recurrent_active, conv_null, recurrent_null)
        ):
            raise support.ReferenceProbeError(
                f"layer {layer_id} KDA state contains non-finite values"
            )
        frozen_cache = {
            "kind": "kda",
            "conv_active": conv_active,
            "recurrent_active": recurrent_active,
            "conv_null": conv_null,
            "recurrent_null": recurrent_null,
        }
    else:
        caches = cache_receipt["caches"]
        main = support._tensor_receipt(caches[cache_receipt["main_name"]])
        indexer_cache = support._tensor_receipt(
            caches[cache_receipt["indexer_name"]]
        )
        tail = support._tensor_receipt(caches[cache_receipt["tail_name"]])
        topk_row = layer.self_attn.mla_attn.topk_indices_buffer[0]
        valid_positions = torch.nonzero(topk_row >= 0).flatten()
        valid_values = topk_row.index_select(0, valid_positions)
        if valid_values.tolist() != [0] or bool((topk_row < -1).any().item()):
            raise support.ReferenceProbeError(
                f"layer {layer_id} DSA causal set is {valid_values.tolist()}"
            )
        if main["nonzero_count"] == 0 or tail["nonzero_count"] == 0:
            raise support.ReferenceProbeError(
                f"layer {layer_id} DSA cache did not advance"
            )
        if indexer_cache["nonzero_count"] != 0:
            raise support.ReferenceProbeError(
                f"layer {layer_id} compressed an incomplete kpool"
            )
        if not main["finite"] or not indexer_cache["finite"] or not tail["finite"]:
            raise support.ReferenceProbeError(
                f"layer {layer_id} DSA cache contains non-finite values"
            )
        frozen_cache = {
            "kind": "dsa",
            "layouts": cache_receipt["layouts"],
            "main": main,
            "indexer": indexer_cache,
            "tail": tail,
            "topk": support._tensor_receipt(topk_row),
            "topk_valid_buffer_positions": valid_positions.tolist(),
            "topk_valid_token_indices": valid_values.tolist(),
        }

    next_carry = LayerCarry(
        hidden=hidden.detach().clone(),
        residual=residual.detach().clone() if residual is not None else None,
        post=post.detach().clone() if post is not None else None,
        comb=comb.detach().clone() if comb is not None else None,
    )
    hidden_size = vllm_config.model_config.hf_config.hidden_size
    if tuple(next_carry.hidden.shape) != (1, hidden_size):
        raise support.ReferenceProbeError(
            f"layer {layer_id} hidden shape is {tuple(next_carry.hidden.shape)}"
        )
    if layer_id != final_layer_id:
        streams = layer.n
        expected_shapes = {
            "residual": (1, streams, hidden_size),
            "post": (1, streams, 1),
            "comb": (1, streams, streams),
        }
        for name, expected_shape in expected_shapes.items():
            value = getattr(next_carry, name)
            if value is None or tuple(value.shape) != expected_shape:
                raise support.ReferenceProbeError(
                    f"layer {layer_id} {name} shape is "
                    f"{None if value is None else tuple(value.shape)}, "
                    f"expected {expected_shape}"
                )
    hidden_receipt = support._tensor_receipt(next_carry.hidden)
    residual_receipt = (
        support._tensor_receipt(next_carry.residual)
        if next_carry.residual is not None
        else None
    )
    post_receipt = (
        support._tensor_receipt(next_carry.post)
        if next_carry.post is not None
        else None
    )
    comb_receipt = (
        support._tensor_receipt(next_carry.comb)
        if next_carry.comb is not None
        else None
    )
    carry_receipts = (
        hidden_receipt,
        residual_receipt,
        post_receipt,
        comb_receipt,
    )
    if any(row is not None and not row["finite"] for row in carry_receipts):
        raise support.ReferenceProbeError(
            f"layer {layer_id} produced non-finite hidden/carry state"
        )
    execution = {
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "hidden": hidden_receipt,
        "residual": residual_receipt,
        "post": post_receipt,
        "comb": comb_receipt,
        "route": route_receipt,
        "cache": frozen_cache,
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": _rss_bytes(),
    }
    return next_carry, execution


def _carry_tensors(carry: LayerCarry) -> dict[str, torch.Tensor]:
    values = {"hidden": carry.hidden.detach().cpu().contiguous()}
    for name in ("residual", "post", "comb"):
        value = getattr(carry, name)
        if value is not None:
            values[name] = value.detach().cpu().contiguous()
    return values


def _save_progress(
    state_dir: Path,
    identity: dict[str, object],
    next_layer: int,
    carry: LayerCarry,
    layer_receipts: list[dict[str, object]],
) -> None:
    from safetensors.torch import save_file

    state_dir.mkdir(parents=True, exist_ok=True)
    filename = f"carry-{next_layer:02d}.safetensors"
    final_path = state_dir / filename
    temporary = state_dir / f".{filename}.{os.getpid()}.tmp"
    tensors = _carry_tensors(carry)
    save_file(tensors, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(final_path)
    carry_receipts = {
        name: support._tensor_receipt(value) for name, value in tensors.items()
    }
    _atomic_json(
        state_dir / "progress.json",
        {
            "schema_version": 1,
            "identity": identity,
            "next_layer": next_layer,
            "carry_file": filename,
            "carry": carry_receipts,
            "layers": layer_receipts,
        },
    )


def _load_progress(
    state_dir: Path, identity: dict[str, object]
) -> tuple[int, LayerCarry, list[dict[str, object]]] | None:
    from safetensors.torch import load_file

    progress_path = state_dir / "progress.json"
    if not progress_path.exists():
        return None
    progress = support._load_object(progress_path, "reference progress")
    if progress.get("schema_version") != 1 or progress.get("identity") != identity:
        raise support.ReferenceProbeError("stale or incompatible reference progress")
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
        raise support.ReferenceProbeError("malformed reference progress")
    tensors = load_file(state_dir / filename, device="cpu")
    for name, expected in receipts.items():
        if name not in tensors or not isinstance(expected, dict):
            raise support.ReferenceProbeError("progress carry is incomplete")
        actual = support._tensor_receipt(tensors[name])
        if actual.get("sha256") != expected.get("sha256"):
            raise support.ReferenceProbeError(
                f"progress carry hash mismatch for {name}"
            )
    unknown = set(tensors) - {"hidden", "residual", "post", "comb"}
    if "hidden" not in tensors or unknown:
        raise support.ReferenceProbeError("progress carry tensor set is invalid")
    return (
        next_layer,
        LayerCarry(
            hidden=tensors["hidden"].to(device="cuda"),
            residual=(
                tensors["residual"].to(device="cuda")
                if "residual" in tensors
                else None
            ),
            post=(
                tensors["post"].to(device="cuda")
                if "post" in tensors
                else None
            ),
            comb=(
                tensors["comb"].to(device="cuda")
                if "comb" in tensors
                else None
            ),
        ),
        layers,
    )


def _finish_logits(
    model_root: Path, vllm_config: object, hidden: torch.Tensor
) -> dict[str, object]:
    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.model_loader.utils import (
        process_weights_after_loading,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.utils.torch_utils import set_default_torch_dtype

    config = vllm_config.model_config.hf_config
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with set_default_torch_dtype(vllm_config.model_config.dtype), torch.device(
        "cuda"
    ):
        norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix="lm_head",
        )
    norm_source = _read_source_tensor(
        model_root, "model.language_model.norm.weight"
    )
    head_source = _read_source_tensor(model_root, "lm_head.weight")
    norm_loader = getattr(norm.weight, "weight_loader", default_weight_loader)
    head_loader = getattr(head.weight, "weight_loader", default_weight_loader)
    norm_loader(norm.weight, norm_source)
    head_loader(head.weight, head_source)
    del norm_source, head_source
    gc.collect()
    process_weights_after_loading(
        head, vllm_config.model_config, torch.device("cuda")
    )
    processor = LogitsProcessor(
        config.vocab_size, scale=getattr(config, "logit_scale", 1.0)
    )
    with torch.inference_mode():
        normalized = norm(hidden)
        logits = processor(head, normalized)
    torch.cuda.synchronize()
    if logits is None or tuple(logits.shape) != (1, config.vocab_size):
        raise support.ReferenceProbeError(
            f"unexpected logits shape: {None if logits is None else logits.shape}"
        )
    if not bool(torch.isfinite(logits).all().item()):
        raise support.ReferenceProbeError("final logits contain non-finite values")
    top_values, top_ids = torch.topk(logits[0].float(), k=10)
    return {
        "normalized_hidden": support._tensor_receipt(normalized),
        "logits": support._tensor_receipt(logits),
        "greedy_token_id": int(torch.argmax(logits[0]).item()),
        "top10_token_ids": [int(value) for value in top_ids.tolist()],
        "top10_logits": [float(value) for value in top_values.tolist()],
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": _rss_bytes(),
    }


def run(
    model_root: Path,
    token_id: int,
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
        "support_sha256": support._file_sha256(Path(support.__file__).resolve()),
        "model_root_basename": model_root.name,
        "config_sha256": support._file_sha256(config_path),
        "index_sha256": support._file_sha256(index_path),
        "token_id": token_id,
        "max_positions": max_positions,
        "block_size": block_size,
        "cuda_capability": list(capability),
        "num_hidden_layers": len(layer_types),
        "container_image": container_image,
        "container_image_id": container_image_id,
        "memory_ceiling_bytes": memory_ceiling_bytes,
    }
    vllm_config = support._make_vllm_config(
        model_root, max_positions, block_size
    )

    started = time.monotonic()
    with support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
        resumed = _load_progress(state_dir, identity)
        if resumed is None:
            embedding = support._read_tensor_row(
                model_root,
                "model.language_model.embed_tokens.weight",
                token_id,
            ).to(device="cuda", dtype=vllm_config.model_config.dtype)
            carry = LayerCarry(embedding, None, None, None)
            next_layer = 0
            layer_receipts: list[dict[str, object]] = []
        else:
            next_layer, carry, layer_receipts = resumed
        if next_layer != len(layer_receipts) or not 0 <= next_layer <= len(
            layer_types
        ):
            raise support.ReferenceProbeError(
                "progress layer count does not match next_layer"
            )
        if not all(isinstance(row, dict) for row in layer_receipts):
            raise support.ReferenceProbeError(
                "progress layer receipts must be JSON objects"
            )
        layer_ids = [row.get("layer_id") for row in layer_receipts]
        if layer_ids != list(range(next_layer)):
            raise support.ReferenceProbeError(
                "progress layer receipts are not a contiguous prefix"
            )

        topk_buffer = torch.empty(
            max_positions, topk_width, dtype=torch.int32, device="cuda"
        )
        last_requested = (
            final_layer_id if stop_after_layer is None else stop_after_layer
        )
        for layer_id in range(next_layer, last_requested + 1):
            with _loaded_layer(
                model_root, layer_id, vllm_config, topk_buffer
            ) as loaded:
                carry, execution = _execute_layer(
                    loaded,
                    carry,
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
                "rss_bytes": _rss_bytes(),
            }
            _save_progress(
                state_dir,
                identity,
                layer_id + 1,
                carry,
                layer_receipts,
            )

        complete = last_requested == final_layer_id
        final = (
            _finish_logits(model_root, vllm_config, carry.hidden)
            if complete
            else None
        )
        if final is not None:
            observed = max(
                int(final["peak_reserved_bytes"]), int(final["rss_bytes"])
            )
            if observed > memory_ceiling_bytes:
                raise support.ReferenceProbeError(
                    f"final head exceeded memory ceiling: "
                    f"{observed} > {memory_ceiling_bytes}"
                )
        receipt = {
            "schema_version": 1,
            "status": "pass" if complete else "partial",
            "probe": "glm5next-layer-streamed-full-model-reference",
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
        _atomic_json(output, receipt)
        return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--token-id", type=int, required=True)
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
    if args.token_id < 0:
        parser.error("--token-id must be non-negative")
    if args.max_positions <= 0:
        parser.error("--max-positions must be positive")
    if args.memory_ceiling_bytes <= 0:
        parser.error("--memory-ceiling-bytes must be positive")
    try:
        run(
            args.model_root,
            args.token_id,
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

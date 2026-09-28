"""Crash-resumable, layer-streamed official GLM-5.3 FP8 reference.

This offline fixture advances one token through the complete base-generation
graph while keeping only one upstream vLLM decoder layer resident. New captures
are diagnostic until the complete Worker profile is qualified; this is never
an online execution path.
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

import layer_forward_probe as support
import layer_load_probe as load_support
from reference_profile import ReferenceProfileError, worker_reference_profile

if TYPE_CHECKING:
    import torch


@dataclass
class Carry:
    hidden: torch.Tensor
    residual: torch.Tensor | None


def _read_source_tensor(model_root: Path, tensor_name: str) -> torch.Tensor:
    index = load_support._load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict) or not isinstance(raw_map.get(tensor_name), str):
        raise support.ForwardProbeError(f"tensor is absent from index: {tensor_name}")
    shard = raw_map[tensor_name]
    if Path(shard).name != shard:
        raise support.ForwardProbeError(f"unsafe shard path in index: {shard}")
    from safetensors import safe_open

    with safe_open(model_root / shard, framework="pt") as tensors:
        if tensor_name not in set(tensors.keys()):
            raise support.ForwardProbeError(
                f"index/header mismatch for {tensor_name} in {shard}"
            )
        return tensors.get_tensor(tensor_name)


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


def _save_progress(
    state_dir: Path,
    identity: dict[str, object],
    next_layer: int,
    carry: Carry,
    topk_buffer: torch.Tensor,
    layer_receipts: list[dict[str, object]],
) -> None:
    from safetensors.torch import save_file

    state_dir.mkdir(parents=True, exist_ok=True)
    filename = f"carry-{next_layer:03d}.safetensors"
    final_path = state_dir / filename
    temporary = state_dir / f".{filename}.{os.getpid()}.tmp"
    tensors = {
        "hidden": carry.hidden.detach().cpu().contiguous(),
        "topk": topk_buffer[0].detach().cpu().contiguous(),
    }
    if carry.residual is not None:
        tensors["residual"] = carry.residual.detach().cpu().contiguous()
    save_file(tensors, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(final_path)
    _atomic_json(
        state_dir / "progress.json",
        {
            "schema_version": 1,
            "identity": identity,
            "next_layer": next_layer,
            "carry_file": filename,
            "carry": {
                name: support._tensor_receipt(value)
                for name, value in sorted(tensors.items())
            },
            "layers": layer_receipts,
        },
    )


def _load_progress(
    state_dir: Path,
    identity: dict[str, object],
    topk_buffer: torch.Tensor,
) -> tuple[int, Carry, list[dict[str, object]]] | None:
    from safetensors.torch import load_file

    progress_path = state_dir / "progress.json"
    if not progress_path.exists():
        return None
    progress = load_support._load_object(progress_path, "reference progress")
    if progress.get("schema_version") != 1 or progress.get("identity") != identity:
        raise support.ForwardProbeError("stale or incompatible reference progress")
    next_layer = progress.get("next_layer")
    filename = progress.get("carry_file")
    expected = progress.get("carry")
    layers = progress.get("layers")
    if (
        isinstance(next_layer, bool)
        or not isinstance(next_layer, int)
        or next_layer < 0
        or not isinstance(filename, str)
        or Path(filename).name != filename
        or not isinstance(expected, dict)
        or not isinstance(layers, list)
    ):
        raise support.ForwardProbeError("malformed reference progress")
    tensors = load_file(state_dir / filename, device="cpu")
    required = {"hidden", "topk"}
    if set(tensors) not in (required, required | {"residual"}):
        raise support.ForwardProbeError("progress carry tensor set is invalid")
    if set(expected) != set(tensors):
        raise support.ForwardProbeError("progress carry receipts are not closed")
    for name, value in tensors.items():
        receipt = expected.get(name)
        if not isinstance(receipt, dict):
            raise support.ForwardProbeError(f"missing progress receipt for {name}")
        if support._tensor_receipt(value).get("sha256") != receipt.get("sha256"):
            raise support.ForwardProbeError(f"progress hash mismatch for {name}")
    if tuple(tensors["topk"].shape) != tuple(topk_buffer[0].shape):
        raise support.ForwardProbeError("progress top-k shape is incompatible")
    topk_buffer.fill_(-2)
    topk_buffer[0].copy_(tensors["topk"].to(device="cuda"))
    return (
        next_layer,
        Carry(
            hidden=tensors["hidden"].to(device="cuda"),
            residual=(
                tensors["residual"].to(device="cuda") if "residual" in tensors else None
            ),
        ),
        layers,
    )


@contextmanager
def _capture_route(
    layer: object, expected: bool, *, capture: bool = True
) -> Iterator[list[torch.Tensor]]:
    if type(capture) is not bool:
        raise support.ForwardProbeError("capture must be a bool")
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    captures: list[torch.Tensor] = []
    runners = [module for module in layer.modules() if isinstance(module, MoERunner)]
    expected_count = 1 if expected else 0
    if len(runners) != expected_count:
        raise support.ForwardProbeError(
            f"expected {expected_count} MoE runners, found {len(runners)}"
        )
    if not capture and runners and runners[0].router.capture_fn is not None:
        raise support.ForwardProbeError(
            "existing Router capture prevents no-capture qualification"
        )
    if capture and runners:
        runners[0].router.set_capture_fn(
            lambda ids: captures.append(ids.detach().clone())
        )
    try:
        yield captures
    finally:
        if capture and runners:
            runners[0].router.set_capture_fn(None)


def _topk_semantics(topk_buffer: torch.Tensor) -> tuple[list[int], list[int]]:
    import torch

    row = topk_buffer[0]
    positions = torch.nonzero(row >= 0).flatten()
    values = row.index_select(0, positions)
    result = [int(value) for value in values.tolist()]
    if result != [0] or bool((row < -1).any().item()):
        raise support.ForwardProbeError(f"position-zero causal token set is {result}")
    return positions.tolist(), result


def _remaining_layers(next_layer: int, last_requested: int) -> range:
    """Return the valid resume window without allowing state to move backwards."""
    if next_layer > last_requested + 1:
        raise support.ForwardProbeError(
            "reference progress is beyond the requested stop layer"
        )
    return range(next_layer, last_requested + 1)


def _execute_layer(
    layer: object,
    carry: Carry,
    topk_buffer: torch.Tensor,
    vllm_config: object,
    text: dict[str, object],
    layer_id: int,
) -> tuple[Carry, dict[str, object]]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    is_moe = load_support._is_moe_layer(text, layer_id)
    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = support._allocate_caches(layer, vllm_config)
    metadata, slot_mapping = support._decode_metadata(layer, layouts, 0)
    has_indexer = layer.self_attn.indexer is not None
    if has_indexer:
        topk_buffer.fill_(-2)
    else:
        _topk_semantics(topk_buffer)
    started = time.monotonic()
    position = torch.tensor([0], dtype=torch.long, device="cuda")
    with _capture_route(layer, is_moe) as route_captures:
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
            hidden, residual = layer(position, carry.hidden, carry.residual)
        torch.cuda.synchronize()
    hidden_receipt = support._tensor_receipt(hidden)
    residual_receipt = support._tensor_receipt(residual)
    if not hidden_receipt["finite"] or not residual_receipt["finite"]:
        raise support.ForwardProbeError(f"layer {layer_id} produced non-finite carry")
    expected_shape = (
        1,
        load_support._positive_int(text.get("hidden_size"), "hidden_size"),
    )
    if tuple(hidden.shape) != expected_shape or tuple(residual.shape) != expected_shape:
        raise support.ForwardProbeError(f"layer {layer_id} carry shape is invalid")

    main_name = layer.self_attn.layer_name
    main_cache = support._tensor_receipt(caches[main_name])
    if main_cache["nonzero_count"] == 0:
        raise support.ForwardProbeError(f"layer {layer_id} main KV did not advance")
    index_cache = None
    if has_indexer:
        index_name = layer.self_attn.indexer.k_cache.prefix
        index_cache = support._tensor_receipt(caches[index_name])
        if index_cache["nonzero_count"] == 0:
            raise support.ForwardProbeError(
                f"layer {layer_id} indexer KV did not advance"
            )
    valid_positions, valid_values = _topk_semantics(topk_buffer)

    route = None
    if is_moe:
        if len(route_captures) != 1:
            raise support.ForwardProbeError(
                f"layer {layer_id} emitted {len(route_captures)} routes"
            )
        ids = route_captures[0]
        expected_k = load_support._positive_int(
            text.get("num_experts_per_tok"), "num_experts_per_tok"
        )
        experts = load_support._positive_int(
            text.get("n_routed_experts"), "n_routed_experts"
        )
        if tuple(ids.shape) != (1, expected_k):
            raise support.ForwardProbeError(
                f"layer {layer_id} route shape is {tuple(ids.shape)}"
            )
        if torch.unique(ids).numel() != expected_k:
            raise support.ForwardProbeError(
                f"layer {layer_id} route contains duplicate Experts"
            )
        if bool(((ids < 0) | (ids >= experts)).any().item()):
            raise support.ForwardProbeError(
                f"layer {layer_id} route contains invalid Experts"
            )
        route = support._tensor_receipt(ids)
    elif route_captures:
        raise support.ForwardProbeError(f"dense layer {layer_id} emitted a route")

    return Carry(hidden.detach().clone(), residual.detach().clone()), {
        "elapsed_seconds": round(time.monotonic() - started, 6),
        "hidden": hidden_receipt,
        "residual": residual_receipt,
        "route": route,
        "attention": {
            "has_indexer": has_indexer,
            "cache_layouts": layouts,
            "main_kv_cache": main_cache,
            "indexer_kv_cache": index_cache,
            "topk_token_indices": support._tensor_receipt(topk_buffer[0]),
            "topk_valid_buffer_positions": valid_positions,
            "topk_valid_token_indices": valid_values,
        },
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rss_bytes": load_support._rss_bytes(),
    }


def _finish_logits(
    model_root: Path, vllm_config: object, carry: Carry
) -> dict[str, object]:
    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.models.common.ops.fused_allreduce_rms_norm import (
        fused_allreduce_rms_norm,
    )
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
    norm_source = _read_source_tensor(model_root, "model.norm.weight")
    head_source = _read_source_tensor(model_root, "lm_head.weight")
    getattr(norm.weight, "weight_loader", default_weight_loader)(
        norm.weight, norm_source
    )
    getattr(head.weight, "weight_loader", default_weight_loader)(
        head.weight, head_source
    )
    del norm_source, head_source
    gc.collect()
    process_weights_after_loading(head, vllm_config.model_config, torch.device("cuda"))
    # Match DeepseekV2ForCausalLM exactly. The pinned official config does not
    # define ``logit_scale``, so vLLM's constructor default is authoritative.
    processor = LogitsProcessor(config.vocab_size)
    with torch.inference_mode():
        normalized, _ = fused_allreduce_rms_norm(carry.hidden, carry.residual, norm)
        logits = processor(head, normalized)
    torch.cuda.synchronize()
    if logits is None or tuple(logits.shape) != (1, config.vocab_size):
        raise support.ForwardProbeError("final logits shape is invalid")
    if not bool(torch.isfinite(logits).all().item()):
        raise support.ForwardProbeError("final logits contain non-finite values")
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
        "rss_bytes": load_support._rss_bytes(),
    }


def run(
    model_root: Path,
    token_id: int,
    max_positions: int,
    block_size: int,
    state_dir: Path,
    output: Path,
    stop_after_layer: int | None,
    memory_ceiling_bytes: int,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    container_image: str,
    container_image_id: str,
    *,
    image_binding: Path,
    vllm_source: Path,
) -> dict[str, object]:
    import torch
    from vllm.config import set_current_vllm_config

    model_root = model_root.resolve(strict=True)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = load_support._load_object(config_path, "Target config")
    load_support._validate_identity(model_id, revision)
    load_support._validate_sha256(expected_config_sha256, "expected config hash")
    load_support._validate_sha256(expected_index_sha256, "expected index hash")
    text = load_support._validate_target(config, 0)
    config_sha256 = load_support._file_sha256(config_path)
    index_sha256 = load_support._file_sha256(index_path)
    if config_sha256 != expected_config_sha256 or index_sha256 != expected_index_sha256:
        raise support.ForwardProbeError("Target metadata differs from snapshot receipt")
    layer_count = load_support._positive_int(
        text.get("num_hidden_layers"), "num_hidden_layers"
    )
    if stop_after_layer is not None and not 0 <= stop_after_layer < layer_count:
        raise support.ForwardProbeError("--stop-after-layer is out of range")
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    vllm_config = support._make_vllm_config(model_root, max_positions, block_size)
    identity = {
        "runner_sha256": load_support._file_sha256(Path(__file__).resolve()),
        "forward_support_sha256": load_support._file_sha256(
            Path(support.__file__).resolve()
        ),
        "load_support_sha256": load_support._file_sha256(
            Path(load_support.__file__).resolve()
        ),
        "model_id": model_id,
        "revision": revision,
        "config_sha256": config_sha256,
        "index_sha256": index_sha256,
        "token_id": token_id,
        "max_positions": max_positions,
        "block_size": block_size,
        "cuda_capability": list(capability),
        "num_hidden_layers": layer_count,
        "container_image": container_image,
        "container_image_id": container_image_id,
        "memory_ceiling_bytes": memory_ceiling_bytes,
    }
    started = time.monotonic()
    with (
        load_support._single_rank(vllm_config),
        set_current_vllm_config(vllm_config),
        worker_reference_profile(
            vllm_config, image_binding=image_binding, vllm_source=vllm_source
        ) as profile,
    ):
        # Profile/source changes must reject old progress before reusing carry.
        identity["worker_reference_profile"] = profile.identity
        if container_image_id != profile.identity["sources"]["image_id"]:
            raise ReferenceProfileError(
                "container image ID differs from pinned profile"
            )
        topk_buffer = torch.empty(
            max_positions,
            load_support._positive_int(text.get("index_topk"), "index_topk"),
            dtype=torch.int32,
            device="cuda",
        )
        resumed = _load_progress(state_dir, identity, topk_buffer)
        if resumed is None:
            embedding = support._read_tensor_row(
                model_root, "model.embed_tokens.weight", token_id
            ).to(device="cuda", dtype=vllm_config.model_config.dtype)
            carry = Carry(embedding, None)
            topk_buffer.fill_(-2)
            next_layer = 0
            layers: list[dict[str, object]] = []
        else:
            next_layer, carry, layers = resumed
        if next_layer != len(layers) or [
            row.get("layer_id") for row in layers if isinstance(row, dict)
        ] != list(range(next_layer)):
            raise support.ForwardProbeError("progress is not a contiguous layer prefix")
        last_requested = (
            layer_count - 1 if stop_after_layer is None else stop_after_layer
        )
        for layer_id in _remaining_layers(next_layer, last_requested):
            torch.cuda.reset_peak_memory_stats()
            layer_started = time.monotonic()
            with support._loaded_layer(
                model_root, layer_id, vllm_config, topk_buffer
            ) as loaded:
                with profile.observe_norms() as norm_dispatch:
                    carry, execution = _execute_layer(
                        loaded.module,
                        carry,
                        topk_buffer,
                        vllm_config,
                        text,
                        layer_id,
                    )
                execution["norm_dispatch"] = norm_dispatch
                layer_receipt = {
                    "layer_id": layer_id,
                    "is_moe": load_support._is_moe_layer(text, layer_id),
                    "load": loaded.load_receipt,
                    "execution": execution,
                    "elapsed_seconds": round(time.monotonic() - layer_started, 6),
                }
                observed = max(
                    torch.cuda.max_memory_allocated(),
                    torch.cuda.max_memory_reserved(),
                    load_support._rss_bytes(),
                )
                if observed > memory_ceiling_bytes:
                    raise support.ForwardProbeError(
                        f"layer {layer_id} exceeded memory ceiling: "
                        f"{observed} > {memory_ceiling_bytes}"
                    )
            del loaded
            gc.collect()
            torch.cuda.empty_cache()
            layer_receipt["post_unload_memory"] = {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "rss_bytes": load_support._rss_bytes(),
            }
            layers.append(layer_receipt)
            _save_progress(
                state_dir, identity, layer_id + 1, carry, topk_buffer, layers
            )
            print(
                f"completed_layer={layer_id} is_moe={layer_receipt['is_moe']} "
                f"hidden={execution['hidden']['sha256']}"
            )

        complete = last_requested == layer_count - 1
        final = None
        if complete:
            with profile.observe_norms() as norm_dispatch:
                final = _finish_logits(model_root, vllm_config, carry)
            final["norm_dispatch"] = norm_dispatch
        if (
            final is not None
            and max(int(final["peak_reserved_bytes"]), int(final["rss_bytes"]))
            > memory_ceiling_bytes
        ):
            raise support.ForwardProbeError("final head exceeded memory ceiling")
        receipt = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-layer-streamed-full-model-reference",
            # Known installed attention patches are not yet qualified. A full
            # traversal is useful diagnostic data, not accepted Oracle evidence.
            "status": "diagnostic-complete" if complete else "diagnostic-partial",
            "completion_mode": "integrated-layer-streamed",
            "identity": identity,
            "environment": {
                "cuda_device": torch.cuda.get_device_name(0),
                "cuda_capability": list(capability),
                "torch_version": torch.__version__,
                "vllm_version": version("vllm"),
            },
            "next_layer": last_requested + 1,
            "layers": layers,
            "final": final,
            "elapsed_seconds_this_process": round(time.monotonic() - started, 6),
        }
        _atomic_json(output, receipt)
        return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--token-id", type=int, default=42)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-after-layer", type=int)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.token_id < 0
        or args.max_positions <= 0
        or args.block_size <= 0
        or args.memory_ceiling_bytes <= 0
    ):
        parser.error("token must be non-negative; sizes must be positive")
    try:
        run(
            args.model,
            args.token_id,
            args.max_positions,
            args.block_size,
            args.state_dir,
            args.output,
            args.stop_after_layer,
            args.memory_ceiling_bytes,
            args.model_id,
            args.revision,
            args.expected_config_sha256,
            args.expected_index_sha256,
            args.container_image,
            args.container_image_id,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
        )
    except (load_support.ReferenceProbeError, ReferenceProfileError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

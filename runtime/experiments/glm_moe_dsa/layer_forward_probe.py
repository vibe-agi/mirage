"""One-token official-FP8 DSA/MLA reference for a pinned decoder layer.

This is an offline, model-specific acceptance tool.  It loads one official
``glm_moe_dsa`` layer through the pinned upstream vLLM implementation, creates
the native cache layouts, executes position zero twice from clean state, and
freezes output/cache/indexer receipts.  Mirage's online Runtime never imports
this module.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING

import layer_load_probe as load_support

if TYPE_CHECKING:
    import torch


class ForwardProbeError(load_support.ReferenceProbeError):
    """Raised when the bounded forward cannot prove its contract."""


@dataclass(frozen=True)
class LoadedLayer:
    module: object
    load_receipt: dict[str, object]


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _tensor_receipt(value: torch.Tensor) -> dict[str, object]:
    import torch

    frozen = value.detach().contiguous().cpu()
    payload = frozen.view(torch.uint8).numpy().tobytes()
    fp32 = frozen.float().reshape(-1)
    return {
        "shape": list(frozen.shape),
        "dtype": str(frozen.dtype),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "finite": bool(torch.isfinite(fp32).all().item()),
        "nonzero_count": int(torch.count_nonzero(frozen).item()),
        "min": float(fp32.min().item()) if fp32.numel() else None,
        "max": float(fp32.max().item()) if fp32.numel() else None,
        "sample": [float(item) for item in fp32[:8].tolist()],
    }


def _read_tensor_row(model_root: Path, tensor_name: str, row: int) -> torch.Tensor:
    index = load_support._load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict) or not isinstance(raw_map.get(tensor_name), str):
        raise ForwardProbeError(f"tensor is absent from index: {tensor_name}")
    shard = raw_map[tensor_name]
    if Path(shard).name != shard:
        raise ForwardProbeError(f"unsafe shard path in index: {shard}")
    from safetensors import safe_open

    with safe_open(model_root / shard, framework="pt") as tensors:
        if tensor_name not in set(tensors.keys()):
            raise ForwardProbeError(
                f"index/header mismatch for {tensor_name} in {shard}"
            )
        view = tensors.get_slice(tensor_name)
        shape = view.get_shape()
        if len(shape) != 2 or row < 0 or row >= shape[0]:
            raise ForwardProbeError(f"row {row} is outside {tensor_name} shape {shape}")
        return view[row : row + 1]


def _make_vllm_config(model_root: Path, max_positions: int, block_size: int) -> object:
    from vllm.engine.arg_utils import EngineArgs

    return EngineArgs(
        model=str(model_root),
        language_model_only=True,
        max_model_len=max_positions,
        max_num_seqs=1,
        max_num_batched_tokens=max_positions,
        block_size=block_size,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config=None,
        dtype="bfloat16",
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
    ).create_engine_config()


@contextmanager
def _loaded_layer(
    model_root: Path,
    layer_id: int,
    vllm_config: object,
    topk_buffer: torch.Tensor,
) -> Iterator[LoadedLayer]:
    import torch
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.nvidia.model import (
        DeepseekV32DecoderLayer,
        DeepseekV32Model,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    selection, by_shard = load_support._select_layer_sources(model_root, layer_id)
    contexts = vllm_config.compilation_config.static_forward_context
    prior_context_names = set(contexts)
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    layer = None
    shell = None
    try:
        with (
            set_default_torch_dtype(vllm_config.model_config.dtype),
            torch.device("cuda"),
        ):
            layer = DeepseekV32DecoderLayer(
                vllm_config=vllm_config,
                prefix=f"model.layers.{layer_id}",
                topk_indices_buffer=topk_buffer,
            )
            shell = torch.nn.Module()
            shell.config = vllm_config.model_config.hf_config
            shell.num_redundant_experts = 0
            shell.model = torch.nn.Module()
            shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})

        parameter_names = set(dict(shell.named_parameters()))
        before, before_bytes = load_support._parameter_inventory(shell)
        loaded = DeepseekV32Model.load_weights(
            shell,
            load_support._iter_layer_weights(model_root, by_shard, accounting),
        )
        missing = sorted(parameter_names - loaded)
        if accounting["source_tensors_yielded"] != selection.tensor_count:
            raise ForwardProbeError("not every selected source tensor was yielded")
        if missing:
            raise ForwardProbeError(
                f"layer {layer_id} has {len(missing)} missing parameters: {missing[:3]}"
            )
        process_weights_after_loading(
            shell, vllm_config.model_config, torch.device("cuda")
        )
        layer.eval()
        torch.cuda.synchronize()
        after, after_bytes = load_support._parameter_inventory(shell)
        yield LoadedLayer(
            module=layer,
            load_receipt={
                "source_selection": {**asdict(selection), **accounting},
                "loaded_parameter_records": len(loaded),
                "before_finalize": {
                    "parameter_count": len(before),
                    "parameter_bytes": before_bytes,
                    "inventory_sha256": _canonical_sha256(before),
                },
                "after_finalize": {
                    "parameter_count": len(after),
                    "parameter_bytes": after_bytes,
                    "inventory_sha256": _canonical_sha256(after),
                },
            },
        )
    finally:
        for name in sorted(set(contexts) - prior_context_names):
            module = contexts.pop(name)
            if hasattr(module, "kv_cache"):
                module.kv_cache = None
        shell = None
        layer = None
        gc.collect()
        torch.cuda.empty_cache()


def _cache_pages(max_positions: int, storage_block_size: int) -> int:
    load_support._positive_int(max_positions, "max_positions")
    load_support._positive_int(storage_block_size, "storage_block_size")
    return (max_positions + storage_block_size - 1) // storage_block_size


def _cache_block_table(
    layout: dict[str, object], position: int, *, indexer: bool = False
) -> list[int]:
    storage = load_support._positive_int(layout["storage_block_size"], "cache tile")
    pages = load_support._positive_int(layout.get("logical_pages", 1), "cache pages")
    capacity = load_support._positive_int(
        layout.get("max_positions", pages * storage), "cache capacity"
    )
    physical = load_support._positive_int(
        layout["physical_blocks_per_logical_page"], "physical blocks per page"
    )
    if (
        capacity > pages * storage
        or isinstance(position, bool)
        or not isinstance(position, int)
        or not 0 <= position < capacity
    ):
        raise ForwardProbeError("decode position is outside the allocated cache")
    # MLA addresses kernel tiles; the native indexer addresses storage tiles.
    return list(range(pages if indexer else pages * physical))


def _allocate_caches(
    layer: object, vllm_config: object, *, max_positions: int | None = None
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, object]]]:
    if max_positions is not None:
        load_support._positive_int(max_positions, "max_positions")
    import torch

    layer_prefix = f"model.layers.{layer.layer_idx}.self_attn"
    caches: dict[str, torch.Tensor] = {}
    layouts: dict[str, dict[str, object]] = {}
    contexts = vllm_config.compilation_config.static_forward_context
    for name, module in sorted(contexts.items()):
        if not name.startswith(layer_prefix) or not hasattr(
            module, "get_kv_cache_spec"
        ):
            continue
        spec = module.get_kv_cache_spec(vllm_config)
        backend = module.get_attn_backend()
        storage_block_size = getattr(spec, "storage_block_size", spec.block_size)
        kernel_sizes = [
            value
            for value in backend.get_supported_kernel_block_sizes()
            if isinstance(value, int) and value > 0 and storage_block_size % value == 0
        ]
        if not kernel_sizes:
            raise ForwardProbeError(
                f"{name} has no concrete kernel tile for block {storage_block_size}"
            )
        kernel_block_size = max(kernel_sizes)
        physical_blocks = storage_block_size // kernel_block_size
        pages = (
            1
            if max_positions is None
            else _cache_pages(max_positions, storage_block_size)
        )
        cache_dtype_str = getattr(spec, "cache_dtype_str", None) or "auto"
        shape = backend.get_kv_cache_shape(
            pages * physical_blocks,
            kernel_block_size,
            getattr(spec, "num_kv_heads", 1),
            spec.head_size,
            cache_dtype_str,
        )
        cache = torch.zeros(shape, dtype=spec.dtype, device="cuda")
        actual_bytes = cache.numel() * cache.element_size()
        expected_bytes = pages * spec.page_size_bytes
        if actual_bytes != expected_bytes:
            raise ForwardProbeError(
                f"cache shape mismatch for {name}: {actual_bytes} != {expected_bytes}"
            )
        module.kv_cache = cache
        caches[name] = cache
        layouts[name] = {
            "backend": backend.get_name(),
            "shape": list(shape),
            "dtype": str(spec.dtype),
            "page_size_bytes": spec.page_size_bytes,
            "storage_block_size": storage_block_size,
            "kernel_block_size": kernel_block_size,
            "physical_blocks_per_logical_page": physical_blocks,
            "cache_dtype_str": cache_dtype_str,
        }
        if max_positions is not None:
            layouts[name].update(logical_pages=pages, max_positions=max_positions)
    return caches, layouts


def _decode_metadata(
    layer: object, layouts: dict[str, dict[str, object]], position: int
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    import torch
    from vllm.utils.deep_gemm import get_paged_mqa_logits_metadata
    from vllm.utils.platform_utils import num_compute_units
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseMetadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
    )

    outer = layer.self_attn
    main_name = outer.layer_name
    main_layout = layouts.get(main_name)
    if main_layout is None:
        raise ForwardProbeError(f"missing main MLA cache layout: {main_name}")
    device = torch.device("cuda")
    seq_len = position + 1
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    main_slot = torch.tensor([position], dtype=torch.int64, device=device)
    main_block_table = torch.tensor(
        [_cache_block_table(main_layout, position)],
        dtype=torch.int32,
        device=device,
    )
    metadata: dict[str, object] = {
        main_name: FlashInferMLASparseMetadata(
            num_reqs=1,
            max_query_len=1,
            max_seq_len=seq_len,
            num_actual_tokens=1,
            query_start_loc=query_start_loc,
            slot_mapping=main_slot,
            block_table=main_block_table,
            req_id_per_token=torch.tensor([0], dtype=torch.int32, device=device),
            seq_lens=seq_lens,
            num_decodes=1,
            num_prefills=0,
            num_decode_tokens=1,
            prefill_max_seq_len=0,
            prefill=None,
            block_size=int(main_layout["kernel_block_size"]),
            topk_tokens=int(outer.topk_indices_buffer.shape[1]),
        )
    }
    indexer = outer.indexer
    if indexer is not None:
        indexer_name = indexer.k_cache.prefix
        indexer_layout = layouts.get(indexer_name)
        if indexer_layout is None:
            raise ForwardProbeError(
                f"missing sparse-indexer cache layout: {indexer_name}"
            )
        decode_seq_lens = seq_lens.unsqueeze(-1)
        schedule = get_paged_mqa_logits_metadata(
            decode_seq_lens,
            int(indexer_layout["storage_block_size"]),
            num_compute_units(device.index),
        )
        decode_lens = torch.tensor([1], dtype=torch.int32, device=device)
        metadata[indexer_name] = DeepseekV32IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=seq_len,
            slot_mapping=torch.tensor([position], dtype=torch.int64, device=device),
            num_decodes=1,
            num_decode_tokens=1,
            num_prefills=0,
            num_prefill_tokens=0,
            prefill=None,
            decode=DeepSeekV32IndexerDecodeMetadata(
                block_table=torch.tensor(
                    [_cache_block_table(indexer_layout, position, indexer=True)],
                    dtype=torch.int32,
                    device=device,
                ),
                seq_lens=decode_seq_lens,
                decode_lens=decode_lens,
                requires_padding=False,
                schedule_metadata=schedule,
                per_req_decode_lens=decode_lens,
                decode_is_uniform=True,
                write_max_decode_len=1,
            ),
        )
    return metadata, {main_name: main_slot}


def _run_once(
    layer: object,
    vllm_config: object,
    embedding: torch.Tensor,
    topk_buffer: torch.Tensor,
) -> dict[str, object]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, layouts = _allocate_caches(layer, vllm_config)
    metadata, slot_mapping = _decode_metadata(layer, layouts, 0)
    topk_buffer.fill_(-2)
    position = torch.tensor([0], dtype=torch.long, device="cuda")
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
        hidden, residual = layer(position, embedding.clone(), None)
    torch.cuda.synchronize()
    if tuple(hidden.shape) != tuple(embedding.shape) or tuple(residual.shape) != tuple(
        embedding.shape
    ):
        raise ForwardProbeError("decoder output/residual shape differs from embedding")
    rows = (_tensor_receipt(hidden), _tensor_receipt(residual))
    if not all(row["finite"] for row in rows):
        raise ForwardProbeError("decoder output or residual contains non-finite values")

    outer = layer.self_attn
    main = _tensor_receipt(caches[outer.layer_name])
    if main["nonzero_count"] == 0:
        raise ForwardProbeError("main DSA/MLA cache did not advance")
    indexer = outer.indexer
    if indexer is None:
        raise ForwardProbeError("bounded layer gate requires a full-indexer layer")
    index_cache = _tensor_receipt(caches[indexer.k_cache.prefix])
    if index_cache["nonzero_count"] == 0:
        raise ForwardProbeError("sparse-indexer cache did not advance")
    topk_row = topk_buffer[0]
    valid_positions = torch.nonzero(topk_row >= 0).flatten()
    valid_values = topk_row.index_select(0, valid_positions)
    if valid_values.tolist() != [0] or bool((topk_row < -1).any().item()):
        raise ForwardProbeError(
            f"position-zero causal token set is {valid_values.tolist()}"
        )
    return {
        "position": 0,
        "hidden": rows[0],
        "residual": rows[1],
        "cache_layouts": layouts,
        "main_kv_cache": main,
        "indexer_kv_cache": index_cache,
        "topk_token_indices": _tensor_receipt(topk_row),
        "topk_valid_buffer_positions": valid_positions.tolist(),
        "topk_valid_token_indices": valid_values.tolist(),
    }


def run_probe(
    model_root: Path,
    layer_id: int,
    token_id: int,
    max_positions: int,
    block_size: int,
    memory_ceiling_bytes: int,
    model_id: str,
    revision: str,
    expected_config_sha256: str,
    expected_index_sha256: str,
    container_image: str,
    container_image_id: str,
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
    config_sha256 = load_support._file_sha256(config_path)
    index_sha256 = load_support._file_sha256(index_path)
    if config_sha256 != expected_config_sha256:
        raise ForwardProbeError("Target config differs from snapshot receipt")
    if index_sha256 != expected_index_sha256:
        raise ForwardProbeError("Target index differs from snapshot receipt")
    text = load_support._validate_target(config, layer_id)
    if load_support._is_moe_layer(text, layer_id):
        raise ForwardProbeError("first bounded forward must use a dense layer")
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    vllm_config = _make_vllm_config(model_root, max_positions, block_size)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    with load_support._single_rank(vllm_config), set_current_vllm_config(vllm_config):
        topk_buffer = torch.empty(
            max_positions,
            load_support._positive_int(text.get("index_topk"), "index_topk"),
            dtype=torch.int32,
            device="cuda",
        )
        with _loaded_layer(model_root, layer_id, vllm_config, topk_buffer) as loaded:
            if loaded.module.self_attn.indexer is None:
                raise ForwardProbeError("selected dense layer has no full indexer")
            embedding = _read_tensor_row(
                model_root, "model.embed_tokens.weight", token_id
            ).to(device="cuda", dtype=vllm_config.model_config.dtype)
            first = _run_once(loaded.module, vllm_config, embedding, topk_buffer)
            repeat = _run_once(loaded.module, vllm_config, embedding, topk_buffer)
            first_sha256 = _canonical_sha256(first)
            repeat_sha256 = _canonical_sha256(repeat)
            if first_sha256 != repeat_sha256:
                raise ForwardProbeError("clean-state forward repeats differ")
            observed = max(
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
                load_support._rss_bytes(),
            )
            if observed > memory_ceiling_bytes:
                raise ForwardProbeError(
                    f"layer {layer_id} exceeded memory ceiling: "
                    f"{observed} > {memory_ceiling_bytes}"
                )
            return {
                "schema_version": 1,
                "kind": "glm-moe-dsa-layer-forward-reference",
                "target": {
                    "model_id": model_id,
                    "revision": revision,
                    "source": f"hf://{model_id}@{revision}",
                    "config_sha256": config_sha256,
                    "index_sha256": index_sha256,
                },
                "implementation": {
                    "container_image": container_image,
                    "container_image_id": container_image_id,
                    "runner_sha256": load_support._file_sha256(
                        Path(__file__).resolve()
                    ),
                    "load_support_sha256": load_support._file_sha256(
                        Path(load_support.__file__).resolve()
                    ),
                    "cuda_device": torch.cuda.get_device_name(0),
                    "cuda_capability": list(capability),
                    "torch_version": torch.__version__,
                    "vllm_version": version("vllm"),
                },
                "fixture": {
                    "layer_id": layer_id,
                    "token_id": token_id,
                    "max_positions": max_positions,
                    "block_size": block_size,
                    "embedding": _tensor_receipt(embedding),
                    "load": loaded.load_receipt,
                    "first": first,
                    "repeat": repeat,
                    "first_receipt_sha256": first_sha256,
                    "repeat_receipt_sha256": repeat_sha256,
                    "repeat_bitwise_equal": True,
                },
                "resources": {
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "rss_bytes": load_support._rss_bytes(),
                    "memory_ceiling_bytes": memory_ceiling_bytes,
                },
            }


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--token-id", type=int, default=42)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--memory-ceiling-bytes", type=int, default=96 * 1024**3)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--expected-index-sha256", required=True)
    parser.add_argument("--container-image", required=True)
    parser.add_argument("--container-image-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.layer < 0
        or args.token_id < 0
        or args.max_positions <= 0
        or args.block_size <= 0
        or args.memory_ceiling_bytes <= 0
    ):
        parser.error("layer/token must be non-negative; sizes must be positive")
    try:
        result = run_probe(
            args.model,
            args.layer,
            args.token_id,
            args.max_positions,
            args.block_size,
            args.memory_ceiling_bytes,
            args.model_id,
            args.revision,
            args.expected_config_sha256,
            args.expected_index_sha256,
            args.container_image,
            args.container_image_id,
        )
    except ForwardProbeError as exc:
        parser.error(str(exc))
    _atomic_json(args.output, result)
    fixture = result["fixture"]
    resources = result["resources"]
    print(
        f"layer={fixture['layer_id']} token={fixture['token_id']} "
        f"repeat={fixture['repeat_bitwise_equal']} "
        f"peak_reserved_bytes={resources['peak_reserved_bytes']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Bounded layer-load probe for the GLM5Next exact-reference harness.

This program is intentionally offline and model-specific.  It runs inside the
pinned vLLM image, constructs exactly one decoder layer, streams only that
layer's tensors from the pinned safetensors checkpoint, invokes vLLM's own
weight loaders/finalizers, and emits a machine-readable receipt.  It does not
construct or serve the complete model.

The probe is the first stage of the R0 layerwise golden-reference runner.  A
successful receipt proves that the upstream layer representation fits on one
Spark and that checkpoint-to-runtime transformations can be replayed without
requiring all model weights to be resident at once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


_SOURCE_LAYER_ROOT = "model.language_model.layers"
_RUNTIME_LAYER_ROOT = "model.layers"


class ReferenceProbeError(RuntimeError):
    """Raised when the bounded reference probe cannot prove its contract."""


@dataclass(frozen=True)
class SourceSelection:
    layer_id: int
    tensor_count: int
    shard_count: int
    tensor_names_sha256: str
    shards: tuple[str, ...]


def _canonical_json_sha256(value: object) -> str:
    payload = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_object(path: Path, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ReferenceProbeError(f"missing {label}: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReferenceProbeError(f"invalid {label}: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ReferenceProbeError(f"{label} must be a JSON object")
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ReferenceProbeError(f"{label} must be a positive integer")
    return value


def _source_prefix(layer_id: int) -> str:
    return f"{_SOURCE_LAYER_ROOT}.{layer_id}."


def _runtime_name(source_name: str, layer_id: int) -> str:
    source_prefix = _source_prefix(layer_id)
    if not source_name.startswith(source_prefix):
        raise ReferenceProbeError(
            f"tensor is outside requested layer {layer_id}: {source_name}"
        )
    suffix = source_name[len(source_prefix) :]
    return f"{_RUNTIME_LAYER_ROOT}.{layer_id}.{suffix}"


def _select_layer_sources(
    model_root: Path, layer_id: int
) -> tuple[SourceSelection, dict[str, tuple[str, ...]]]:
    index_path = model_root / "model.safetensors.index.json"
    index = _load_object(index_path, "safetensors index")
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict):
        raise ReferenceProbeError("safetensors index weight_map must be an object")

    by_shard: dict[str, list[str]] = defaultdict(list)
    prefix = _source_prefix(layer_id)
    for name, shard in raw_map.items():
        if not isinstance(name, str) or not isinstance(shard, str):
            raise ReferenceProbeError("safetensors weight_map must map strings")
        if name.startswith(prefix):
            if Path(shard).name != shard:
                raise ReferenceProbeError(f"unsafe shard path in index: {shard}")
            by_shard[shard].append(name)

    if not by_shard:
        raise ReferenceProbeError(f"checkpoint has no tensors for layer {layer_id}")
    frozen = {
        shard: tuple(sorted(names)) for shard, names in sorted(by_shard.items())
    }
    names = tuple(name for shard_names in frozen.values() for name in shard_names)
    selection = SourceSelection(
        layer_id=layer_id,
        tensor_count=len(names),
        shard_count=len(frozen),
        tensor_names_sha256=_canonical_json_sha256(names),
        shards=tuple(frozen),
    )
    return selection, frozen


def _iter_layer_weights(
    model_root: Path,
    layer_id: int,
    by_shard: dict[str, tuple[str, ...]],
    accounting: dict[str, int],
) -> Iterator[tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    for shard, names in by_shard.items():
        shard_path = model_root / shard
        if not shard_path.is_file():
            raise ReferenceProbeError(f"missing checkpoint shard: {shard_path}")
        with safe_open(shard_path, framework="pt") as tensors:
            available = set(tensors.keys())
            for source_name in names:
                if source_name not in available:
                    raise ReferenceProbeError(
                        f"index/header mismatch for {source_name} in {shard}"
                    )
                value = tensors.get_tensor(source_name)
                accounting["source_tensors_yielded"] += 1
                accounting["source_bytes_yielded"] += (
                    value.numel() * value.element_size()
                )
                yield _runtime_name(source_name, layer_id), value


def _read_tensor_row(
    model_root: Path, tensor_name: str, row: int
) -> torch.Tensor:
    from safetensors import safe_open

    index = _load_object(
        model_root / "model.safetensors.index.json", "safetensors index"
    )
    raw_map = index.get("weight_map")
    if not isinstance(raw_map, dict) or not isinstance(
        raw_map.get(tensor_name), str
    ):
        raise ReferenceProbeError(f"tensor is absent from index: {tensor_name}")
    shard = raw_map[tensor_name]
    if Path(shard).name != shard:
        raise ReferenceProbeError(f"unsafe shard path in index: {shard}")
    with safe_open(model_root / shard, framework="pt") as tensors:
        view = tensors.get_slice(tensor_name)
        shape = view.get_shape()
        if len(shape) != 2 or row < 0 or row >= shape[0]:
            raise ReferenceProbeError(
                f"row {row} is outside {tensor_name} shape {shape}"
            )
        return view[row : row + 1]


def _text_config(config: dict[str, object]) -> dict[str, object]:
    value = config.get("text_config", config)
    if not isinstance(value, dict):
        raise ReferenceProbeError("Target text config must be an object")
    return value


def _layer_kind(text: dict[str, object], layer_id: int) -> str:
    layer_types = text.get("layer_types")
    if not isinstance(layer_types, list) or not all(
        isinstance(item, str) for item in layer_types
    ):
        raise ReferenceProbeError("Target layer_types must be a string array")
    if layer_id < 0 or layer_id >= len(layer_types):
        raise ReferenceProbeError(
            f"layer {layer_id} is outside base graph 0..{len(layer_types) - 1}"
        )
    return layer_types[layer_id]


def _required_block_size(text: dict[str, object], cuda_major: int) -> int:
    # The indexer stores one key per kpool. DeepGEMM accepts a 32-entry storage
    # page on SM9x/10x, but its FP8 path on SM12x requires 64 entries. Derive
    # the raw-token logical block from model config and detected hardware.
    kpool = _positive_int(text.get("index_kpool"), "index_kpool")
    storage_tile = 64 if cuda_major >= 12 else 32
    return kpool * storage_tile


def _topk_buffer_width(text: dict[str, object]) -> int:
    topk = _positive_int(text.get("index_topk"), "index_topk")
    return (topk + 127) // 128 * 128


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as stream:
        stream.bind(("127.0.0.1", 0))
        return int(stream.getsockname()[1])


@contextmanager
def _single_rank(vllm_config: object) -> Iterator[None]:
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{_free_tcp_port()}",
            local_rank=0,
            backend="nccl",
        )
        initialize_model_parallel(1, 1)
        try:
            yield
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _make_vllm_config(
    model_root: Path, max_positions: int, block_size: int
) -> object:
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


def _cache_specs(vllm_config: object) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    contexts = vllm_config.compilation_config.static_forward_context
    for name, module in sorted(contexts.items()):
        if not hasattr(module, "get_kv_cache_spec"):
            continue
        spec = module.get_kv_cache_spec(vllm_config)
        rows.append(
            {
                "name": name,
                "module_type": f"{type(module).__module__}.{type(module).__name__}",
                "spec_type": type(spec).__name__,
                "block_size": getattr(spec, "block_size", None),
                "storage_block_size": getattr(spec, "storage_block_size", None),
                "page_size_bytes": spec.page_size_bytes,
                "real_page_size_bytes": getattr(spec, "real_page_size_bytes", None),
                "dtype": str(getattr(spec, "dtype", None)),
                "cache_dtype_str": getattr(spec, "cache_dtype_str", None),
                "head_size": getattr(spec, "head_size", None),
            }
        )
    return rows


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


def _new_kda_state(
    layer: object, num_cache_blocks: int
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    shapes = layer.self_attn.get_state_shape()
    dtypes = layer.self_attn.get_state_dtype()
    if len(shapes) != 2 or len(dtypes) != 2:
        raise ReferenceProbeError("KDA must expose conv and recurrent state")
    return tuple(
        torch.zeros((num_cache_blocks, *shape), dtype=dtype, device="cuda")
        for shape, dtype in zip(shapes, dtypes, strict=True)
    )


def _run_kda_token_once(
    layer: object, vllm_config: object, hidden: torch.Tensor, position: int
) -> dict[str, object]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import NULL_BLOCK_ID
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    # vLLM reserves NULL_BLOCK_ID (currently block 0) as a sink for padded
    # requests.  A real sequence must never use it: the conv and recurrent
    # kernels intentionally skip writes to that block.  Keep one null block
    # plus one active block so the probe verifies both sides of the contract.
    active_block_id = NULL_BLOCK_ID + 1
    conv_state, recurrent_state = _new_kda_state(layer, active_block_id + 1)
    layer.self_attn.kv_cache = (conv_state, recurrent_state)
    positions = torch.tensor([position], dtype=torch.long, device="cuda")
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
    with torch.inference_mode(), set_forward_context(
        {layer.self_attn.prefix: metadata},
        vllm_config,
        num_tokens=1,
        skip_compiled=True,
    ):
        output, residual, post, comb = layer(positions, hidden.clone())
    torch.cuda.synchronize()
    if residual is None or post is None or comb is None:
        raise ReferenceProbeError("non-final mHC layer did not return carry state")
    conv_active = _tensor_receipt(conv_state[active_block_id])
    recurrent_active = _tensor_receipt(recurrent_state[active_block_id])
    conv_null = _tensor_receipt(conv_state[NULL_BLOCK_ID])
    recurrent_null = _tensor_receipt(recurrent_state[NULL_BLOCK_ID])
    if conv_active["nonzero_count"] == 0:
        raise ReferenceProbeError("KDA conv state did not advance active cache block")
    if recurrent_active["nonzero_count"] == 0:
        raise ReferenceProbeError(
            "KDA recurrent state did not advance active cache block"
        )
    if conv_null["nonzero_count"] != 0 or recurrent_null["nonzero_count"] != 0:
        raise ReferenceProbeError("KDA kernels modified the reserved null cache block")
    return {
        "output": _tensor_receipt(output),
        "residual": _tensor_receipt(residual),
        "post": _tensor_receipt(post),
        "comb": _tensor_receipt(comb),
        "cache_block_ids": {
            "null": NULL_BLOCK_ID,
            "active": active_block_id,
        },
        "conv_state_active": conv_active,
        "recurrent_state_active": recurrent_active,
        "conv_state_null": conv_null,
        "recurrent_state_null": recurrent_null,
    }


def _allocate_attention_caches(
    layer: object, vllm_config: object
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, object]]]:
    import torch

    prefix = f"model.layers.{layer.layer_idx}.self_attn"
    caches: dict[str, torch.Tensor] = {}
    layouts: dict[str, dict[str, object]] = {}
    contexts = vllm_config.compilation_config.static_forward_context
    for name, module in sorted(contexts.items()):
        if not name.startswith(prefix) or not hasattr(module, "get_kv_cache_spec"):
            continue
        spec = module.get_kv_cache_spec(vllm_config)
        backend = module.get_attn_backend()
        storage_block_size = getattr(spec, "storage_block_size", spec.block_size)
        concrete_kernel_sizes = [
            size
            for size in backend.get_supported_kernel_block_sizes()
            if isinstance(size, int)
            and size > 0
            and storage_block_size % size == 0
        ]
        kernel_block_size = (
            max(concrete_kernel_sizes)
            if concrete_kernel_sizes
            else storage_block_size
        )
        physical_blocks = storage_block_size // kernel_block_size
        cache_dtype_str = getattr(spec, "cache_dtype_str", None) or "auto"
        shape = backend.get_kv_cache_shape(
            physical_blocks,
            kernel_block_size,
            getattr(spec, "num_kv_heads", 1),
            spec.head_size,
            cache_dtype_str,
        )
        cache = torch.zeros(shape, dtype=spec.dtype, device="cuda")
        actual_bytes = cache.numel() * cache.element_size()
        if actual_bytes != spec.page_size_bytes:
            raise ReferenceProbeError(
                f"cache shape mismatch for {name}: {actual_bytes} != "
                f"{spec.page_size_bytes}"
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
    return caches, layouts


def _dsa_decode_metadata(
    layer: object,
    cache_layouts: dict[str, dict[str, object]],
    position: int,
) -> tuple[dict[str, object], torch.Tensor]:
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
    indexer = outer.indexer
    if indexer is None:
        raise ReferenceProbeError("DSA probe requires the sparse indexer")
    main_attention = outer.mla_attn.mla_attn
    main_name = main_attention.layer_name
    indexer_name = indexer.k_cache.prefix
    tail_name = indexer.tail_cache.prefix
    device = torch.device("cuda")
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32, device=device)
    seq_len = position + 1
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    main_layout = cache_layouts[main_name]
    physical_blocks = int(main_layout["physical_blocks_per_logical_page"])
    block_table = torch.arange(
        physical_blocks, dtype=torch.int32, device=device
    ).unsqueeze(0)
    main_slot_mapping = torch.tensor([position], dtype=torch.int64, device=device)
    kpool = int(cache_layouts[tail_name]["storage_block_size"])
    completes_pool = seq_len % kpool == 0
    compressed_len = seq_len // kpool
    indexer_slot_mapping = torch.tensor(
        [compressed_len - 1 if completes_pool else -1],
        dtype=torch.int64,
        device=device,
    )
    tail_slot_mapping = torch.tensor(
        [position % kpool], dtype=torch.int64, device=device
    )
    compressed_seq_lens = torch.tensor(
        [[compressed_len]], dtype=torch.int32, device=device
    )
    decode_lens = torch.tensor([1], dtype=torch.int32, device=device)
    indexer_schedule = get_paged_mqa_logits_metadata(
        compressed_seq_lens,
        int(cache_layouts[indexer_name]["kernel_block_size"]),
        num_compute_units(device.index),
    )

    main_metadata = FlashInferMLASparseMetadata(
        num_reqs=1,
        max_query_len=1,
        max_seq_len=seq_len,
        num_actual_tokens=1,
        query_start_loc=query_start_loc,
        slot_mapping=main_slot_mapping,
        block_table=block_table,
        req_id_per_token=torch.tensor([0], dtype=torch.int32, device=device),
        seq_lens=seq_lens,
        num_decodes=1,
        num_prefills=0,
        num_decode_tokens=1,
        prefill_max_seq_len=0,
        prefill=None,
        block_size=int(main_layout["kernel_block_size"]),
        topk_tokens=indexer.topk_tokens,
    )
    indexer_metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=seq_len,
        slot_mapping=indexer_slot_mapping,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
            seq_lens=compressed_seq_lens,
            decode_lens=decode_lens,
            requires_padding=False,
            schedule_metadata=indexer_schedule,
            per_req_decode_lens=decode_lens,
            decode_is_uniform=True,
            write_max_decode_len=1,
        ),
    )
    tail_metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=seq_len,
        slot_mapping=tail_slot_mapping,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        decode=None,
    )
    return {
        main_name: main_metadata,
        indexer_name: indexer_metadata,
        tail_name: tail_metadata,
    }, main_slot_mapping


def _run_dsa_sequence_once(
    layer: object,
    vllm_config: object,
    hidden: torch.Tensor,
    positions_count: int,
) -> dict[str, object]:
    import torch
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.models.glm5next.nvidia.model import hc_expand
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        reset_workspace_manager,
    )

    if positions_count <= 0:
        raise ReferenceProbeError("DSA positions_count must be positive")
    reset_workspace_manager()
    init_workspace_manager(torch.device("cuda"))
    caches, cache_layouts = _allocate_attention_caches(layer, vllm_config)

    outer = layer.self_attn
    indexer = outer.indexer
    if indexer is None:
        raise ReferenceProbeError("DSA probe requires the sparse indexer")
    main_name = outer.mla_attn.mla_attn.layer_name
    indexer_name = indexer.k_cache.prefix
    tail_name = indexer.tail_cache.prefix
    expected_names = {main_name, indexer_name, tail_name}
    if set(caches) != expected_names:
        raise ReferenceProbeError(
            f"unexpected DSA cache set: {sorted(caches)} != {sorted(expected_names)}"
        )
    kpool = int(cache_layouts[tail_name]["storage_block_size"])

    routed_experts: list[torch.Tensor] = []
    runners = [module for module in layer.modules() if isinstance(module, MoERunner)]
    if len(runners) != 1:
        raise ReferenceProbeError(f"expected one MoE runner, found {len(runners)}")
    runners[0].router.set_capture_fn(
        lambda ids: routed_experts.append(ids.detach().clone())
    )

    topk_buffer = outer.mla_attn.topk_indices_buffer
    if topk_buffer is None:
        raise ReferenceProbeError("DSA probe requires a shared top-k token buffer")
    steps: list[dict[str, object]] = []
    try:
        for position in range(positions_count):
            metadata, main_slot_mapping = _dsa_decode_metadata(
                layer, cache_layouts, position
            )
            topk_buffer.fill_(-2)
            positions = torch.tensor(
                [position], dtype=torch.long, device=hidden.device
            )
            expanded = hc_expand(hidden.clone(), layer.n)
            route_offset = len(routed_experts)
            with torch.inference_mode(), set_forward_context(
                metadata,
                vllm_config,
                num_tokens=1,
                slot_mapping={main_name: main_slot_mapping},
                skip_compiled=True,
            ):
                output, residual, post, comb = layer(positions, expanded)
            torch.cuda.synchronize()

            if residual is None or post is None or comb is None:
                raise ReferenceProbeError(
                    "non-final mHC layer did not return carry state"
                )
            if len(routed_experts) != route_offset + 1:
                raise ReferenceProbeError(
                    "MoE router must emit one route per decode step"
                )
            expert_ids = routed_experts[-1]
            expected_experts = runners[0].moe_config.experts_per_token
            if tuple(expert_ids.shape) != (1, expected_experts):
                raise ReferenceProbeError(
                    f"unexpected routed expert shape: {tuple(expert_ids.shape)}"
                )
            if bool(
                ((expert_ids < 0) | (expert_ids >= layer.num_experts)).any().item()
            ):
                raise ReferenceProbeError(
                    "MoE router returned an out-of-range expert id"
                )
            if torch.unique(expert_ids).numel() != expected_experts:
                raise ReferenceProbeError("MoE router returned duplicate expert ids")

            topk_row = topk_buffer[0]
            valid_positions = torch.nonzero(topk_row >= 0).flatten()
            valid_values = topk_row.index_select(0, valid_positions)
            expected_values = list(range(position + 1))
            if (
                sorted(valid_values.tolist()) != expected_values
                or valid_values.numel() != len(expected_values)
                or bool((topk_row < -1).any().item())
            ):
                raise ReferenceProbeError(
                    "decode did not select every causal token exactly once: "
                    f"position={position} values={valid_values.tolist()}"
                )

            main_cache = _tensor_receipt(caches[main_name])
            indexer_cache = _tensor_receipt(caches[indexer_name])
            tail_cache = _tensor_receipt(caches[tail_name])
            if main_cache["nonzero_count"] == 0:
                raise ReferenceProbeError("DSA main KV cache was not populated")
            if position < kpool - 1 and indexer_cache["nonzero_count"] != 0:
                raise ReferenceProbeError(
                    "incomplete first kpool populated compressed index cache"
                )
            if position == kpool - 1 and indexer_cache["nonzero_count"] == 0:
                raise ReferenceProbeError(
                    "completed first kpool did not populate compressed index cache"
                )
            if tail_cache["nonzero_count"] == 0:
                raise ReferenceProbeError("DSA kpool tail cache was not populated")

            steps.append(
                {
                    "position": position,
                    "output": _tensor_receipt(output),
                    "residual": _tensor_receipt(residual),
                    "post": _tensor_receipt(post),
                    "comb": _tensor_receipt(comb),
                    "routed_expert_ids": _tensor_receipt(expert_ids),
                    "topk_token_indices": _tensor_receipt(topk_row),
                    "topk_valid_positions": valid_positions.tolist(),
                    "topk_valid_values": valid_values.tolist(),
                    "main_kv_cache": main_cache,
                    "indexer_kv_cache": indexer_cache,
                    "tail_kv_cache": tail_cache,
                }
            )
    finally:
        runners[0].router.set_capture_fn(None)

    return {
        "positions_count": positions_count,
        "steps": steps,
        "cache_layouts": cache_layouts,
    }


def _bounded_forward_probe(
    model_root: Path,
    layer: object,
    vllm_config: object,
    layer_kind: str,
    token_id: int,
    positions_count: int,
) -> dict[str, object]:
    if layer_kind not in {"linear_attention", "deepseek_sparse_attention"}:
        raise ReferenceProbeError(f"bounded forward probe does not support {layer_kind}")
    embedding = _read_tensor_row(
        model_root, "model.language_model.embed_tokens.weight", token_id
    ).to(device="cuda", dtype=vllm_config.model_config.dtype)
    layer.eval()
    if layer_kind == "linear_attention":
        if positions_count != 1:
            raise ReferenceProbeError(
                "multi-position KDA probing is not implemented yet"
            )
        first = _run_kda_token_once(layer, vllm_config, embedding, 0)
        second = _run_kda_token_once(layer, vllm_config, embedding, 0)
    else:
        first = _run_dsa_sequence_once(
            layer, vllm_config, embedding, positions_count
        )
        second = _run_dsa_sequence_once(
            layer, vllm_config, embedding, positions_count
        )
    first_receipt_sha256 = _canonical_json_sha256(first)
    repeat_receipt_sha256 = _canonical_json_sha256(second)
    repeat_bitwise_equal = first_receipt_sha256 == repeat_receipt_sha256
    if not repeat_bitwise_equal:
        raise ReferenceProbeError("independent forward repeats were not bitwise equal")
    return {
        "token_id": token_id,
        "position": 0,
        "positions_count": positions_count,
        "embedding": _tensor_receipt(embedding),
        "first": first,
        "repeat": second,
        "first_receipt_sha256": first_receipt_sha256,
        "repeat_receipt_sha256": repeat_receipt_sha256,
        "repeat_bitwise_equal": repeat_bitwise_equal,
    }


def run_probe(
    model_root: Path,
    layer_id: int,
    max_positions: int,
    forward_token_id: int | None,
    forward_positions: int,
) -> dict[str, object]:
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.glm5next.nvidia.model import (
        Glm5NextDecoderLayer,
        Glm5NextModel,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    model_root = model_root.resolve(strict=True)
    config_path = model_root / "config.json"
    index_path = model_root / "model.safetensors.index.json"
    config = _load_object(config_path, "Target config")
    text = _text_config(config)
    layer_kind = _layer_kind(text, layer_id)
    torch.cuda.set_device(0)
    cuda_capability = torch.cuda.get_device_capability(0)
    block_size = _required_block_size(text, cuda_capability[0])
    topk_width = _topk_buffer_width(text)
    selection, by_shard = _select_layer_sources(model_root, layer_id)
    vllm_config = _make_vllm_config(model_root, max_positions, block_size)

    torch.cuda.reset_peak_memory_stats()
    accounting = {"source_tensors_yielded": 0, "source_bytes_yielded": 0}
    started = time.monotonic()

    with _single_rank(vllm_config), set_current_vllm_config(vllm_config):
        with set_default_torch_dtype(vllm_config.model_config.dtype), torch.device(
            "cuda"
        ):
            topk_buffer = torch.empty(
                max_positions, topk_width, dtype=torch.int32, device="cuda"
            )
            layer = Glm5NextDecoderLayer(
                vllm_config,
                vllm_config.model_config.hf_config,
                layer_id,
                prefix=f"model.layers.{layer_id}",
                topk_indices_buffer=topk_buffer,
            )

            # Recreate the prefix hierarchy expected by the upstream loader
            # without constructing any other decoder layer.
            shell = torch.nn.Module()
            shell.config = vllm_config.model_config.hf_config
            shell.model = torch.nn.Module()
            shell.model.layers = torch.nn.ModuleDict({str(layer_id): layer})

        parameter_bytes_before = sum(
            item.numel() * item.element_size() for item in shell.parameters()
        )
        parameter_names_before = set(dict(shell.named_parameters()))
        loaded = Glm5NextModel.load_weights(
            shell,
            _iter_layer_weights(
                model_root, layer_id, by_shard, accounting
            ),
        )
        missing_before_finalize = sorted(parameter_names_before - loaded)
        process_weights_after_loading(
            shell, vllm_config.model_config, torch.device("cuda")
        )
        torch.cuda.synchronize()

        forward_receipt = None
        if forward_token_id is not None:
            forward_receipt = _bounded_forward_probe(
                model_root,
                layer,
                vllm_config,
                layer_kind,
                forward_token_id,
                forward_positions,
            )

        receipt: dict[str, object] = {
            "schema_version": 1,
            "status": "pass",
            "probe": "glm5next-bounded-layer-load",
            "model": {
                "root_basename": model_root.name,
                "config_sha256": _file_sha256(config_path),
                "index_sha256": _file_sha256(index_path),
            },
            "layer": {
                "id": layer_id,
                "kind": layer_kind,
                "is_moe": bool(layer._mlp_is_moe),
                "source_selection": asdict(selection),
                **accounting,
                "loaded_parameter_records": len(loaded),
                "missing_parameter_names_before_finalize": missing_before_finalize,
                "parameter_bytes_before_finalize": parameter_bytes_before,
                "parameter_bytes_after_finalize": sum(
                    item.numel() * item.element_size()
                    for item in shell.parameters()
                ),
            },
            "launch": {
                "max_positions": max_positions,
                "block_size": vllm_config.cache_config.block_size,
                "requested_kv_cache_dtype": "auto",
                "resolved_kv_cache_dtype": vllm_config.cache_config.cache_dtype,
                "topk_buffer_width": topk_width,
                "cuda_capability": list(cuda_capability),
                "indexer_storage_tile": block_size
                // _positive_int(text.get("index_kpool"), "index_kpool"),
                "dtype": str(vllm_config.model_config.dtype),
                "quant_config": type(vllm_config.quant_config).__name__,
                "enforce_eager": True,
                "prefix_caching": False,
                "speculative_decoding": False,
            },
            "cache_specs": _cache_specs(vllm_config),
            "forward": forward_receipt,
            "memory": {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            },
            "elapsed_seconds": round(time.monotonic() - started, 6),
        }

        del shell, layer, topk_buffer
        torch.cuda.empty_cache()
        return receipt


def _write_receipt(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if str(path) == "-":
        print(payload, end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--max-positions", type=int, default=128)
    parser.add_argument("--forward-token-id", type=int)
    parser.add_argument("--forward-positions", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("-"))
    args = parser.parse_args()
    if args.max_positions <= 0:
        parser.error("--max-positions must be positive")
    if args.forward_positions <= 0:
        parser.error("--forward-positions must be positive")
    if args.forward_positions > args.max_positions:
        parser.error("--forward-positions cannot exceed --max-positions")
    try:
        receipt = run_probe(
            args.model_root,
            args.layer,
            args.max_positions,
            args.forward_token_id,
            args.forward_positions,
        )
    except ReferenceProbeError as exc:
        parser.error(str(exc))
    _write_receipt(args.output, receipt)


if __name__ == "__main__":
    main()

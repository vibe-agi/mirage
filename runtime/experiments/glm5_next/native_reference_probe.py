#!/usr/bin/env python3
"""Capture source-bound native-dispatch facts from the frozen reference image.

This probe deliberately does not load the checkpoint or execute a model.  It
records the exact Python dispatch sources and the explicit workspace constants
that are part of the accepted upstream reference environment.  Actual mapped
and JIT-native artifacts are captured by the full-model reference runner and
joined with this receipt by ``native_reference_report.py``.

The file is GLM5Next experiment code, not part of Mirage's model-generic online
runtime.  Model-family names and upstream framework imports are therefore
intentional here.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class NativeReferenceProbeError(RuntimeError):
    """Raised when the frozen reference environment cannot be described."""


@dataclass(frozen=True)
class SourceTarget:
    operation: str
    module: str
    qualname: str


SOURCE_TARGETS = (
    SourceTarget(
        "embedding",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "UnquantizedEmbeddingMethod.embedding",
    ),
    SourceTarget(
        "rms_norm",
        "vllm.model_executor.layers.layernorm",
        "RMSNorm.forward_cuda",
    ),
    SourceTarget(
        "mhc_pre",
        "vllm.model_executor.layers.mhc",
        "MHCPreOp.forward_cuda",
    ),
    SourceTarget(
        "mhc_post",
        "vllm.model_executor.layers.mhc",
        "MHCPostOp.forward_cuda",
    ),
    SourceTarget(
        "mhc_fused_post_pre",
        "vllm.model_executor.layers.mhc",
        "MHCFusedPostPreOp.forward_cuda",
    ),
    SourceTarget(
        "mhc_pre_tilelang_impl",
        "vllm.model_executor.kernels.mhc.tilelang",
        "mhc_pre_tilelang",
    ),
    SourceTarget(
        "mhc_fused_post_pre_tilelang_impl",
        "vllm.model_executor.kernels.mhc.tilelang",
        "mhc_fused_post_pre_tilelang",
    ),
    SourceTarget(
        "decoder_layer",
        "vllm.models.glm5next.nvidia.model",
        "Glm5NextDecoderLayer.forward",
    ),
    SourceTarget(
        "target_router_and_moe",
        "vllm.models.glm5next.nvidia.model",
        "Glm5NextMoE.forward",
    ),
    SourceTarget(
        "kda",
        "vllm.models.glm5next.nvidia.kda",
        "Glm5NextLinearAttention.forward",
    ),
    SourceTarget(
        "kda_decode_body",
        "vllm.models.glm5next.nvidia.kda",
        "Glm5NextLinearAttention._forward",
    ),
    SourceTarget(
        "causal_conv_decode",
        "vllm.model_executor.layers.mamba.ops.causal_conv1d",
        "causal_conv1d_update",
    ),
    SourceTarget(
        "kda_recurrent_decode",
        "vllm.third_party.flash_linear_attention.ops.kda",
        "fused_recurrent_kda",
    ),
    SourceTarget(
        "sparse_indexer",
        "vllm.models.glm5next.nvidia.attention",
        "Indexer.forward",
    ),
    SourceTarget(
        "sparse_indexer_kpool",
        "vllm.model_executor.layers.sparse_attn_indexer_kpool",
        "sparse_attn_indexer_kpool",
    ),
    SourceTarget(
        "sparse_mla",
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse",
        "FlashInferMLASparseImpl.forward_mqa",
    ),
    SourceTarget(
        "fp8_linear",
        "vllm.model_executor.layers.quantization.fp8",
        "Fp8LinearMethod.apply",
    ),
    SourceTarget(
        "fp8_linear_deep_gemm",
        "vllm.model_executor.kernels.linear.scaled_mm.deep_gemm",
        "DeepGemmFp8BlockScaledMMKernel",
    ),
    SourceTarget(
        "fp8_moe",
        "vllm.model_executor.layers.quantization.fp8",
        "Fp8MoEMethod.apply",
    ),
    SourceTarget(
        "routed_experts",
        "vllm.model_executor.layers.fused_moe.routed_experts",
        "RoutedExperts.forward",
    ),
    SourceTarget(
        "routed_experts_deep_gemm",
        "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe",
        "DeepGemmExperts.workspace_shapes",
    ),
    SourceTarget(
        "moe_workspace",
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        "FusedMoEKernelModularImpl._allocate_buffers",
    ),
    SourceTarget(
        "logits",
        "vllm.model_executor.layers.logits_processor",
        "LogitsProcessor._apply_head",
    ),
    SourceTarget(
        "shared_workspace_allocator",
        "vllm.v1.worker.workspace",
        "WorkspaceManager.get_simultaneous",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(module: Any, qualname: str) -> Any:
    value = module
    for component in qualname.split("."):
        try:
            value = getattr(value, component)
        except AttributeError as exc:
            raise NativeReferenceProbeError(
                f"missing reference symbol {module.__name__}.{qualname}"
            ) from exc
    return value


def _relative_source_path(path: Path) -> str:
    normalized = path.as_posix()
    marker = "/site-packages/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    marker = "/dist-packages/"
    if marker in normalized:
        return normalized.split(marker, 1)[1]
    return path.name


def _source_receipts() -> tuple[list[dict[str, object]], dict[str, str]]:
    receipts: list[dict[str, object]] = []
    source_hashes: dict[str, str] = {}
    for target in SOURCE_TARGETS:
        module = importlib.import_module(target.module)
        symbol = _resolve(module, target.qualname)
        source_name = inspect.getsourcefile(symbol)
        if source_name is None:
            raise NativeReferenceProbeError(
                f"reference symbol has no source file: {target.module}.{target.qualname}"
            )
        source_path = Path(source_name).resolve(strict=True)
        relative_path = _relative_source_path(source_path)
        digest = _sha256(source_path)
        prior = source_hashes.setdefault(relative_path, digest)
        if prior != digest:
            raise NativeReferenceProbeError(
                f"inconsistent source hash for {relative_path}: {prior} != {digest}"
            )
        try:
            _, first_line = inspect.getsourcelines(symbol)
        except (OSError, TypeError) as exc:
            raise NativeReferenceProbeError(
                f"cannot inspect source line for {target.module}.{target.qualname}"
            ) from exc
        receipts.append(
            {
                "operation": target.operation,
                "symbol": f"{target.module}.{target.qualname}",
                "source_path": relative_path,
                "source_sha256": digest,
                "first_line": first_line,
            }
        )
    return receipts, dict(sorted(source_hashes.items()))


def run_probe(
    *,
    hidden_size: int,
    routed_experts: int,
    top_k: int,
    expert_intermediate_size: int,
    hc_residual_streams: int,
) -> dict[str, object]:
    import torch
    import transformers
    import triton
    import vllm
    from vllm import envs

    # Import the model package before the k-pool implementation.  The pinned
    # image's model __init__ imports attention, which in turn imports k-pool;
    # starting at k-pool would expose an upstream circular-import edge that the
    # real model-load order never takes.
    importlib.import_module("vllm.models.glm5next.nvidia.model")
    from vllm.model_executor.kernels.mhc.tilelang_kernels import compute_num_split
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        compute_aligned_M_and_alignment,
    )
    from vllm.model_executor.layers.sparse_attn_indexer_kpool import (
        RADIX_TOPK_WORKSPACE_SIZE,
    )
    from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

    positive_facts = {
        "hidden_size": hidden_size,
        "routed_experts": routed_experts,
        "top_k": top_k,
        "expert_intermediate_size": expert_intermediate_size,
        "hc_residual_streams": hc_residual_streams,
    }
    for name, value in positive_facts.items():
        if value <= 0:
            raise NativeReferenceProbeError(f"{name} must be positive")
    if top_k > routed_experts:
        raise NativeReferenceProbeError("top_k exceeds routed_experts")

    sources, source_hashes = _source_receipts()
    if envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE <= 0:
        raise NativeReferenceProbeError("FlashInfer workspace must be positive")
    if RADIX_TOPK_WORKSPACE_SIZE <= 0:
        raise NativeReferenceProbeError("radix Top-K workspace must be positive")

    cuda_available = torch.cuda.is_available()
    cuda: dict[str, object] = {"available": cuda_available}
    if cuda_available:
        properties = torch.cuda.get_device_properties(0)
        cuda.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "runtime": torch.version.cuda,
                "multiprocessor_count": properties.multi_processor_count,
            }
        )

    mk_alignment = get_mk_alignment_for_contiguous_layout()
    if len(mk_alignment) != 2 or any(value <= 0 for value in mk_alignment):
        raise NativeReferenceProbeError(
            f"invalid DeepGEMM MK alignment: {mk_alignment!r}"
        )
    padded_rows, alignment_used = compute_aligned_M_and_alignment(
        1,
        top_k,
        routed_experts,
        mk_alignment[0],
        None,
    )
    hc_hidden_size = hc_residual_streams * hidden_size
    mhc_pre_splits = compute_num_split(64, hc_hidden_size, 1)

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "probe": "glm5next-native-reference-source-and-workspace",
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "transformers": transformers.__version__,
            "triton": triton.__version__,
            "cuda": cuda,
            "math_policy": {
                "torch_float32_matmul_precision": (
                    torch.get_float32_matmul_precision()
                ),
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cuda_matmul_allow_bf16_reduced_precision_reduction": (
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                ),
                "cuda_matmul_allow_fp16_reduced_precision_reduction": (
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
                ),
            },
        },
        "explicit_workspace_facts": {
            "flashinfer_sparse_mla": {
                "bytes": envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE,
                "dtype": "int8",
                "lifetime": "process-global-lazy-singleton",
                "simultaneous_slices": 1,
            },
            "sparse_indexer_radix_topk": {
                "bytes": RADIX_TOPK_WORKSPACE_SIZE,
                "dtype": "uint8",
                "lifetime": "shared-workspace-manager-per-active-ubatch",
                "simultaneous_slices": 1,
            },
            "sparse_indexer_logits_guard": {
                "configured_prefill_cap_bytes": (
                    envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
                ),
                "acceptance_decode_formula": (
                    "max_num_seqs*(num_speculative_tokens+1)*max_model_len*4"
                ),
                "classification": "output-or-profiling-sentinel-not-opaque-workspace",
            },
            "workspace_manager": {
                "alignment_bytes": 256,
                "allocation_dtype": "uint8",
                "lifetime": "one-growable-buffer-per-active-ubatch",
                "accounting": "maximum simultaneous request, not sum across operations",
            },
        },
        "acceptance_backend_shape_facts": {
            **positive_facts,
            "tokens_per_launch": 1,
            "deep_gemm_contiguous_mk_alignment": mk_alignment,
            "deep_gemm_moe_padded_rows": padded_rows,
            "deep_gemm_moe_alignment_used": alignment_used,
            "mhc_hc_hidden_size": hc_hidden_size,
            "mhc_standalone_pre_split_count": mhc_pre_splits,
            "mhc_standalone_pre_block_k": 64,
            "mhc_standalone_pre_grid_size": 1,
        },
        "sources": sources,
        "source_hashes": source_hashes,
    }


def _write_receipt(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    if str(path) == "-":
        sys.stdout.write(payload)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(payload)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("-"))
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--routed-experts", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--expert-intermediate-size", type=int, required=True)
    parser.add_argument("--hc-residual-streams", type=int, required=True)
    args = parser.parse_args()
    try:
        receipt = run_probe(
            hidden_size=args.hidden_size,
            routed_experts=args.routed_experts,
            top_k=args.top_k,
            expert_intermediate_size=args.expert_intermediate_size,
            hc_residual_streams=args.hc_residual_streams,
        )
    except NativeReferenceProbeError as exc:
        parser.error(str(exc))
    _write_receipt(args.output, receipt)


if __name__ == "__main__":
    main()

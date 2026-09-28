"""Capture source-bound native dispatch and workspace facts for GLM MoE-DSA.

This is model-Adapter acceptance code. It does not load checkpoint tensors and
is not imported by Mirage's model-generic online Runtime. Every inspected
symbol must resolve to a source file already closed by the frozen graph's
reference-image binding.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import platform
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


class NativeReferenceProbeError(RuntimeError):
    """Raised when the reference environment cannot be closed exactly."""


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
        "fused_residual_allreduce_rms_norm",
        "vllm.models.common.ops.fused_allreduce_rms_norm",
        "fused_allreduce_rms_norm",
    ),
    SourceTarget(
        "decoder_layer",
        "vllm.models.deepseek_v32.nvidia.model",
        "DeepseekV32DecoderLayer.forward",
    ),
    SourceTarget(
        "model_weight_loader",
        "vllm.models.deepseek_v32.nvidia.model",
        "DeepseekV32Model.load_weights",
    ),
    SourceTarget(
        "attention",
        "vllm.models.deepseek_v32.attention",
        "DeepseekV32Attention.forward",
    ),
    SourceTarget(
        "attention_load_transform",
        "vllm.model_executor.layers.attention.mla_attention",
        "MLAAttention.process_weights_after_loading",
    ),
    SourceTarget(
        "indexer_wk_load_transform",
        "vllm.model_executor.models.deepseek_v2",
        "_try_load_fp8_indexer_wk",
    ),
    SourceTarget(
        "fused_norm_rope_cache_write",
        "vllm.models.deepseek_v32.common.kernels",
        "fused_norm_rope",
    ),
    SourceTarget(
        "fused_query_rope_quant",
        "vllm.models.deepseek_v32.common.kernels",
        "fused_q",
    ),
    SourceTarget(
        "sparse_indexer",
        "vllm.model_executor.layers.sparse_attn_indexer",
        "sparse_attn_indexer",
    ),
    SourceTarget(
        "sparse_mla",
        "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120",
        "FlashInferMLASparseSM120Impl.forward_mqa",
    ),
    SourceTarget(
        "fp8_linear",
        "vllm.model_executor.layers.quantization.fp8",
        "Fp8LinearMethod.apply",
    ),
    SourceTarget(
        "fp8_linear_load_transform",
        "vllm.model_executor.kernels.linear.scaled_mm.deep_gemm",
        "DeepGemmFp8BlockScaledMMKernel.process_weights_after_loading",
    ),
    SourceTarget(
        "fp8_linear_deep_gemm",
        "vllm.model_executor.kernels.linear.scaled_mm.deep_gemm",
        "DeepGemmFp8BlockScaledMMKernel.apply_block_scaled_mm",
    ),
    SourceTarget(
        "dense_and_shared_swiglu",
        "vllm.model_executor.models.deepseek_v2",
        "DeepseekV2MLP.forward",
    ),
    SourceTarget(
        "moe",
        "vllm.model_executor.models.deepseek_v2",
        "DeepseekV2MoE.forward",
    ),
    SourceTarget(
        "router_gate",
        "vllm.model_executor.layers.fused_moe.router.gate_linear",
        "GateLinear.forward",
    ),
    SourceTarget(
        "router_grouped_topk",
        "vllm.model_executor.layers.fused_moe.router.grouped_topk_router",
        "GroupedTopKRouter._compute_routing",
    ),
    SourceTarget(
        "fp8_moe_load_transform",
        "vllm.model_executor.layers.quantization.fp8",
        "Fp8MoEMethod.process_weights_after_loading",
    ),
    SourceTarget(
        "fp8_moe",
        "vllm.model_executor.layers.quantization.fp8",
        "Fp8MoEMethod.apply",
    ),
    SourceTarget(
        "routed_experts",
        "vllm.model_executor.layers.fused_moe.routed_experts",
        "RoutedExperts.forward_modular",
    ),
    SourceTarget(
        "routed_experts_deep_gemm",
        "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe",
        "DeepGemmExperts.apply",
    ),
    SourceTarget(
        "moe_workspace_shape",
        "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe",
        "DeepGemmExperts.workspace_shapes",
    ),
    SourceTarget(
        "moe_workspace_allocation",
        "vllm.model_executor.layers.fused_moe.modular_kernel",
        "FusedMoEKernelModularImpl._allocate_buffers",
    ),
    SourceTarget(
        "shared_workspace_allocator",
        "vllm.v1.worker.workspace",
        "WorkspaceManager.get_simultaneous",
    ),
    SourceTarget(
        "logits_head",
        "vllm.model_executor.layers.logits_processor",
        "LogitsProcessor._apply_head",
    ),
)


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise NativeReferenceProbeError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise NativeReferenceProbeError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except OSError as exc:
        raise NativeReferenceProbeError(f"cannot hash source: {path.name}") from exc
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
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in normalized:
            return normalized.split(marker, 1)[1]
    return path.name


def _closed_image_sources(binding: dict[str, Any]) -> dict[str, str]:
    source = binding.get("python_source")
    if not isinstance(source, dict) or source.get("all_closed") is not True:
        raise NativeReferenceProbeError("reference-image binding is not closed")
    files = source.get("files")
    if not isinstance(files, list) or not files:
        raise NativeReferenceProbeError("reference-image binding has no source files")
    closed: dict[str, str] = {}
    for row in files:
        if not isinstance(row, dict) or row.get("status") not in {
            "equal",
            "allowed-mismatch",
        }:
            raise NativeReferenceProbeError("invalid bound source record")
        path = row.get("path")
        digest = row.get("observed_sha256")
        if not isinstance(path, str) or not isinstance(digest, str):
            raise NativeReferenceProbeError("bound source identity is incomplete")
        if path in closed:
            raise NativeReferenceProbeError(f"duplicate bound source: {path}")
        closed[path] = digest
    return closed


def _source_receipts(binding: dict[str, Any]) -> tuple[list[dict[str, object]], dict[str, str]]:
    closed = _closed_image_sources(binding)
    receipts: list[dict[str, object]] = []
    source_hashes: dict[str, str] = {}
    for target in SOURCE_TARGETS:
        module = importlib.import_module(target.module)
        symbol = _resolve(module, target.qualname)
        source_name = inspect.getsourcefile(symbol)
        if source_name is None:
            raise NativeReferenceProbeError(
                f"reference symbol has no source: {target.module}.{target.qualname}"
            )
        source_path = Path(source_name).resolve(strict=True)
        relative = _relative_source_path(source_path)
        digest = _sha256(source_path)
        if closed.get(relative) != digest:
            raise NativeReferenceProbeError(
                f"operation source is not image-bound: {target.operation} ({relative})"
            )
        prior = source_hashes.setdefault(relative, digest)
        if prior != digest:
            raise NativeReferenceProbeError(f"inconsistent source hash: {relative}")
        try:
            _, first_line = inspect.getsourcelines(symbol)
        except (OSError, TypeError) as exc:
            raise NativeReferenceProbeError(
                f"cannot inspect source line: {target.operation}"
            ) from exc
        receipts.append(
            {
                "operation": target.operation,
                "symbol": f"{target.module}.{target.qualname}",
                "source_path": relative,
                "source_sha256": digest,
                "first_line": first_line,
            }
        )
    return receipts, dict(sorted(source_hashes.items()))


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise NativeReferenceProbeError(f"{label} must be a positive integer")
    return value


def _graph_shape(graph: dict[str, Any]) -> dict[str, int]:
    topology = graph.get("topology")
    dimensions = graph.get("dimensions")
    session = graph.get("session_state_formula")
    if not all(isinstance(item, dict) for item in (topology, dimensions, session)):
        raise NativeReferenceProbeError("graph shape sections are missing")
    assert isinstance(topology, dict)
    assert isinstance(dimensions, dict)
    assert isinstance(session, dict)
    shape = {
        "hidden_size": _positive_int(topology.get("hidden_size"), "hidden_size"),
        "routed_experts": _positive_int(
            topology.get("routed_experts_per_layer"), "routed_experts"
        ),
        "top_k": _positive_int(
            topology.get("selected_experts_per_token"), "top_k"
        ),
        "expert_intermediate_size": _positive_int(
            dimensions.get("expert_intermediate_size"), "expert_intermediate_size"
        ),
        "maximum_positions": _positive_int(
            dimensions.get("maximum_positions"), "maximum_positions"
        ),
        "acceptance_positions": _positive_int(
            session.get("bytes_at_128_positions"), "bytes_at_128_positions"
        )
        // _positive_int(session.get("total_bytes_per_position"), "state bytes"),
    }
    if shape["top_k"] > shape["routed_experts"]:
        raise NativeReferenceProbeError("top_k exceeds routed_experts")
    return shape


def run_probe(graph: dict[str, Any], binding: dict[str, Any]) -> dict[str, object]:
    import torch
    import transformers
    import triton
    import vllm
    from vllm import envs
    from vllm.model_executor.layers.fused_moe.deep_gemm_utils import (
        compute_aligned_M_and_alignment,
    )
    from vllm.model_executor.layers.sparse_attn_indexer import (
        RADIX_TOPK_WORKSPACE_SIZE,
    )
    from vllm.utils.deep_gemm import get_mk_alignment_for_contiguous_layout

    shape = _graph_shape(graph)
    sources, source_hashes = _source_receipts(binding)
    if envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE <= 0:
        raise NativeReferenceProbeError("FlashInfer workspace must be positive")
    if RADIX_TOPK_WORKSPACE_SIZE <= 0:
        raise NativeReferenceProbeError("radix Top-K workspace must be positive")

    mk_alignment = tuple(get_mk_alignment_for_contiguous_layout())
    if len(mk_alignment) != 2 or any(value <= 0 for value in mk_alignment):
        raise NativeReferenceProbeError(f"invalid DeepGEMM alignment: {mk_alignment}")
    padded_rows, alignment_used = compute_aligned_M_and_alignment(
        1,
        shape["top_k"],
        shape["routed_experts"],
        mk_alignment[0],
        None,
    )
    activation_out = shape["expert_intermediate_size"]
    w13_out = activation_out * 2
    workspace_width = max(w13_out, shape["hidden_size"])
    moe_each = padded_rows * workspace_width * torch.bfloat16.itemsize

    cuda: dict[str, object] = {"available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        cuda.update(
            {
                "device_name": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "runtime": torch.version.cuda,
                "multiprocessor_count": properties.multi_processor_count,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "glm-moe-dsa-native-reference-source-and-workspace",
        "status": "pass",
        "identity": {
            "model_id": graph["target"]["model_id"],
            "revision": graph["target"]["revision"],
            "graph_sha256": binding.get("graph_sha256"),
            "container_image_id": binding["container"]["image_id"],
        },
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "transformers": transformers.__version__,
            "triton": triton.__version__,
            "cuda": cuda,
            "math_policy": {
                "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cuda_matmul_allow_bf16_reduced_precision_reduction": (
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                ),
                "cuda_matmul_allow_fp16_reduced_precision_reduction": (
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
                ),
            },
        },
        "shape_facts": {
            **shape,
            "tokens_per_decode_launch": 1,
            "deep_gemm_contiguous_mk_alignment": list(mk_alignment),
            "deep_gemm_moe_padded_rows": padded_rows,
            "deep_gemm_moe_alignment_used": alignment_used,
        },
        "explicit_workspace_facts": {
            "flashinfer_sparse_mla": {
                "bytes": envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE,
                "dtype": "int8",
                "lifetime": "process-global-lazy-singleton",
            },
            "sparse_indexer_radix_topk": {
                "bytes": RADIX_TOPK_WORKSPACE_SIZE,
                "dtype": "uint8",
                "lifetime": "shared-workspace-manager-per-active-ubatch",
            },
            "deep_gemm_moe_one_token_top8": {
                "common_workspace_bytes": moe_each,
                "workspace2_bytes": moe_each,
                "simultaneous_shared_request_bytes": moe_each * 2,
                "formula": (
                    "padded_rows*max(2*expert_intermediate,hidden_size)*sizeof(BF16)"
                    " for each of common_workspace and workspace2"
                ),
            },
            "workspace_manager": {
                "alignment_bytes": 256,
                "allocation_dtype": "uint8",
                "accounting": "maximum simultaneous request per ubatch, not a sum",
            },
        },
        "sources": sources,
        "source_hashes": source_hashes,
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--image-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        graph = _load_object(args.graph, "frozen graph")
        binding = _load_object(args.image_binding, "reference-image binding")
        receipt = run_probe(graph, binding)
    except NativeReferenceProbeError as exc:
        parser.error(str(exc))
    _atomic_json(args.output, receipt)
    print(
        f"sources={len(receipt['sources'])} "
        f"unique_files={len(receipt['source_hashes'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the public R0 native-dispatch and workspace-closure receipt.

The report joins four independent evidence classes:

* the complete semantic operation inventory;
* source/callable facts captured inside the frozen reference image;
* mapped and JIT artifacts observed during an accepted full-model run; and
* backend-selection messages from that run.

Absolute runtime paths are never published.  They are environment-local facts,
not package identity, and may contain user/container names.  Only allow-listed
artifact suffixes are retained under normalized logical roots.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MANIFEST_ROW = re.compile(r"^([0-9a-f]{64})  (/.+)$")


class NativeReferenceReportError(RuntimeError):
    """Raised when native reference evidence is incomplete or inconsistent."""


@dataclass(frozen=True)
class OperationBinding:
    kernel_id: str
    source_operations: tuple[str, ...]
    native_path: tuple[str, ...]
    artifact_groups: tuple[str, ...]
    workspace: str


OPERATION_BINDINGS = (
    OperationBinding(
        "glm5next.embedding.v1",
        ("embedding",),
        ("PyTorch CUDA embedding gather",),
        ("torch_cuda",),
        "none",
    ),
    OperationBinding(
        "glm5next.mhc-pre-rms.v1",
        ("mhc_pre", "mhc_pre_tilelang_impl", "rms_norm"),
        (
            "torch.ops.vllm.mhc_pre_tilelang",
            "DeepGEMM SM120 TF32 HC prenorm GEMM",
            "TileLang fused mix/Sinkhorn/RMSNorm",
        ),
        ("tilelang_runtime", "deep_gemm_mhc"),
        "mhc_pre_transient",
    ),
    OperationBinding(
        "glm5next.mhc-post-contract.v1",
        ("mhc_post", "mhc_fused_post_pre", "mhc_fused_post_pre_tilelang_impl"),
        (
            "torch.ops.vllm.mhc_fused_post_pre_tilelang",
            "TileLang small-token fused post/pre",
            "torch.ops.vllm.mhc_post_tilelang for final contraction",
        ),
        ("tilelang_runtime",),
        "mhc_fused_transient",
    ),
    OperationBinding(
        "glm5next.kda-projections.v1",
        ("kda",),
        ("BF16 unquantized GEMM through PyTorch CUDA/cuBLAS",),
        ("torch_cuda", "cublas"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.kda-core.v1",
        ("kda_decode_body", "causal_conv_decode", "kda_recurrent_decode"),
        (
            "Triton causal_conv1d_update",
            "Triton fused recurrent gated-delta-rule decode",
        ),
        ("triton_runtime", "causal_conv", "kda_recurrent"),
        "state_and_activation_only",
    ),
    OperationBinding(
        "glm5next.kda-output.v1",
        ("kda",),
        ("Triton fused RMSNorm-gated", "BF16 output GEMM through cuBLAS"),
        ("triton_runtime", "kda_output", "cublas"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.sparse-mla-qkv.v1",
        ("decoder_layer", "sparse_indexer"),
        ("load-time BF16 operands", "BF16 projection GEMMs through cuBLAS"),
        ("torch_cuda", "cublas"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.sparse-indexer.v1",
        ("sparse_indexer", "sparse_indexer_kpool"),
        (
            "Triton FWHT/FP8 quantization and k-pool maintenance",
            "DeepGEMM SM120 paged MQA logits",
            "vLLM persistent radix Top-K",
        ),
        ("triton_runtime", "deep_gemm_indexer", "indexer", "vllm_c"),
        "sparse_indexer",
    ),
    OperationBinding(
        "glm5next.sparse-mla-attention.v1",
        ("sparse_mla",),
        ("FlashInfer TRT-LLM SM120 sparse MLA decode",),
        ("flashinfer_sparse_mla",),
        "flashinfer_sparse_mla",
    ),
    OperationBinding(
        "glm5next.sparse-mla-output.v1",
        ("decoder_layer",),
        ("load-time BF16 operand", "BF16 projection GEMM through cuBLAS"),
        ("torch_cuda", "cublas"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.fp8-dense-mlp.v1",
        ("fp8_linear", "fp8_linear_deep_gemm"),
        ("DeepGEMM SM120 block-FP8 normal GEMM",),
        ("deep_gemm_runtime", "deep_gemm_linear"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.router-noaux-top8.v1",
        ("target_router_and_moe", "routed_experts"),
        (
            "F32 Target gate logits",
            "sigmoid noaux_tc grouped Top-8 and normalized route weights",
        ),
        ("torch_cuda", "vllm_moe_c", "moe_support"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.fp8-routed-expert.v1",
        (
            "target_router_and_moe",
            "fp8_moe",
            "routed_experts_deep_gemm",
            "moe_workspace",
        ),
        (
            "vLLM modular MoE prepare/finalize",
            "DeepGEMM SM120 M-grouped block-FP8 GEMM",
        ),
        ("deep_gemm_runtime", "deep_gemm_grouped_moe", "moe_support"),
        "deep_gemm_moe",
    ),
    OperationBinding(
        "glm5next.fp8-shared-expert.v1",
        ("target_router_and_moe", "fp8_linear", "fp8_linear_deep_gemm"),
        ("DeepGEMM SM120 block-FP8 normal GEMM",),
        ("deep_gemm_runtime", "deep_gemm_linear"),
        "activation_only",
    ),
    OperationBinding(
        "glm5next.final-norm-logits.v1",
        ("rms_norm", "logits"),
        ("vLLM native RMSNorm", "BF16 LM-head GEMM through cuBLAS"),
        ("vllm_c", "torch_cuda", "cublas"),
        "activation_only",
    ),
)


MAPPED_GROUPS = {
    "torch_cuda": (
        "*/torch/lib/libtorch_cuda.so",
        "*/torch/lib/libc10_cuda.so",
    ),
    "cublas": (
        "*/nvidia/cu13/lib/libcublas.so.13",
        "*/nvidia/cu13/lib/libcublasLt.so.13",
    ),
    "vllm_c": ("*/vllm/_C_stable_libtorch.abi3.so",),
    "vllm_moe_c": ("*/vllm/_moe_C_stable_libtorch.abi3.so",),
    "deep_gemm_runtime": ("*/vllm/third_party/deep_gemm/_C.cpython-312-*.so",),
    "flashinfer_sparse_mla": (
        "*/flashinfer_jit_cache/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so",
    ),
    "tilelang_runtime": (
        "*/tilelang/lib/libtilelang.so",
        "*/tilelang/lib/libtvm_runtime.so",
        "*/tilelang/lib/libtvm_compiler.so",
    ),
    "triton_runtime": ("*/triton/_C/libtriton.so",),
}


JIT_GROUPS = {
    "deep_gemm_linear": ("*/kernel.sm120_fp8_fp4_gemm_1d1d.*/kernel.cubin",),
    "deep_gemm_grouped_moe": (
        "*/kernel.sm120_m_grouped_fp8_fp4_gemm_contiguous_1d1d.*/kernel.cubin",
    ),
    "deep_gemm_indexer": (
        "*/kernel.sm120_fp8_paged_mqa_logits.*/kernel.cubin",
        "*/kernel.sm120_paged_mqa_logits_metadata.*/kernel.cubin",
    ),
    "deep_gemm_mhc": ("*/kernel.sm120_tf32_hc_prenorm_gemm.*/kernel.cubin",),
    "causal_conv": ("*/_causal_conv1d_update_kernel.cubin",),
    "kda_recurrent": ("*/fused_recurrent_gated_delta_rule_fwd_kernel.cubin",),
    "kda_output": ("*/layer_norm_gated_fwd_kernel.cubin",),
    "indexer": (
        "*/_fwht_quant_kernel.cubin",
        "*/_kpool_decode_update_batched_kernel.cubin",
        "*/_expand_pools_and_append_tail_kernel.cubin",
        "*/_convert_req_index_to_global_index_kernel.cubin",
    ),
    "moe_support": (
        "*/_fwd_kernel_ep_gather.cubin",
        "*/_fwd_kernel_ep_scatter_1.cubin",
        "*/_fwd_kernel_ep_scatter_2.cubin",
        "*/_silu_mul_quant_fp8_packed_kernel.cubin",
        "*/_count_expert_num_tokens.cubin",
    ),
}


REQUIRED_LOG_MARKERS = {
    "fp8_linear": "Selected DeepGemmFp8BlockScaledMMKernel for Fp8LinearMethod",
    "sparse_mla": "Using FLASHINFER_MLA_SPARSE_SM120 attention backend",
    "kv_cache": "Using fp8_ds_mla KV cache format",
    "fp8_moe": "Using DEEPGEMM Fp8 MoE backend",
    "moe_prepare_finalize": "Using MoEPrepareAndFinalizeNoDPEPModular",
    "mhc_pre": "completes to compile kernel `mhc_pre_big_fuse_with_norm_tilelang`",
    "mhc_fused": "completes to compile kernel `mhc_fused_tilelang`",
    "mhc_post": "completes to compile kernel `mhc_post_tilelang`",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise NativeReferenceReportError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise NativeReferenceReportError(f"{label} must be a JSON object")
    return value


def _parse_manifest(path: Path, label: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen_paths: set[str] = set()
    try:
        lines = path.read_text().splitlines()
    except OSError as exc:
        raise NativeReferenceReportError(f"cannot read {label}: {exc}") from exc
    for number, line in enumerate(lines, 1):
        if not line:
            continue
        match = _MANIFEST_ROW.fullmatch(line)
        if match is None:
            raise NativeReferenceReportError(f"invalid {label} row {number}")
        digest, absolute_path = match.groups()
        if absolute_path in seen_paths:
            raise NativeReferenceReportError(
                f"duplicate path in {label}: {absolute_path}"
            )
        seen_paths.add(absolute_path)
        rows.append({"sha256": digest, "absolute_path": absolute_path})
    if not rows:
        raise NativeReferenceReportError(f"{label} is empty")
    return rows


def _logical_path(absolute_path: str) -> str:
    prefixes = (
        ("/root/.cache/vllm/", "vllm-cache/"),
        ("/tmp/torchinductor_root/", "torchinductor/"),
        ("/usr/local/lib/python3.12/dist-packages/", "site-packages/"),
    )
    for prefix, replacement in prefixes:
        if absolute_path.startswith(prefix):
            return replacement + absolute_path[len(prefix) :]
    return "system/" + Path(absolute_path).name


def _group_artifacts(
    mapped: list[dict[str, str]], jit: list[dict[str, str]]
) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for name, patterns in MAPPED_GROUPS.items():
        matches = [
            {"logical_path": _logical_path(row["absolute_path"]), "sha256": row["sha256"]}
            for row in mapped
            if any(fnmatch.fnmatch(row["absolute_path"], pattern) for pattern in patterns)
        ]
        if not matches:
            raise NativeReferenceReportError(f"mapped artifact group is empty: {name}")
        groups[name] = sorted(matches, key=lambda item: item["logical_path"])
    for name, patterns in JIT_GROUPS.items():
        matches = [
            {"logical_path": _logical_path(row["absolute_path"]), "sha256": row["sha256"]}
            for row in jit
            if any(fnmatch.fnmatch(row["absolute_path"], pattern) for pattern in patterns)
        ]
        if not matches:
            raise NativeReferenceReportError(f"JIT artifact group is empty: {name}")
        groups[name] = sorted(matches, key=lambda item: item["logical_path"])
    return groups


def _require_equal(label: str, left: object, right: object) -> None:
    if left != right:
        raise NativeReferenceReportError(f"{label} mismatch: {left!r} != {right!r}")


def _workspace_ledger(
    inventory: dict[str, Any], probe: dict[str, Any]
) -> dict[str, object]:
    topology = inventory["topology"]
    mlp = topology["mlp"]
    mhc = topology["mhc"]
    hidden_size = int(topology["hidden_size"])
    max_positions = int(topology["selected_acceptance_positions"])
    top_k = int(mlp["experts_per_token"])
    experts = int(mlp["routed_experts_per_layer"])
    expert_intermediate = int(mlp["expert_intermediate_size"])
    hc_mult = int(mhc["residual_streams"])
    if top_k > experts:
        raise NativeReferenceReportError("Top-K exceeds routed Expert count")

    facts = probe["explicit_workspace_facts"]
    shape_facts = probe["acceptance_backend_shape_facts"]
    for label, expected in {
        "hidden_size": hidden_size,
        "routed_experts": experts,
        "top_k": top_k,
        "expert_intermediate_size": expert_intermediate,
        "hc_residual_streams": hc_mult,
        "tokens_per_launch": 1,
    }.items():
        _require_equal(
            f"native shape fact {label}", int(shape_facts[label]), expected
        )
    flashinfer = int(facts["flashinfer_sparse_mla"]["bytes"])
    radix_topk = int(facts["sparse_indexer_radix_topk"]["bytes"])

    # The accepted path runs one token at a time.  DeepGEMM pads each of its
    # eight non-empty Expert rows to the SM120 contiguous-layout M alignment.
    block_m = int(shape_facts["deep_gemm_moe_alignment_used"])
    active_experts = top_k
    moe_padded_rows = int(shape_facts["deep_gemm_moe_padded_rows"])
    if moe_padded_rows != active_experts * block_m:
        raise NativeReferenceReportError(
            "DeepGEMM padded-row fact does not match one-token unique Top-K"
        )
    activation_out_dim = expert_intermediate
    workspace_width = max(hidden_size, activation_out_dim)
    bf16_bytes = 2
    moe_common = moe_padded_rows * workspace_width * bf16_bytes
    moe_workspace2 = moe_padded_rows * max(expert_intermediate, hidden_size) * bf16_bytes
    moe_shared_pool = moe_common + moe_workspace2

    # Small-token fused post/pre forces split-K=8 for H<=4096; standalone pre
    # uses the observed DeepGEMM split count 48 for [1,4,4096].  These tensors
    # are regular activations, not opaque persistent workspaces.
    hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
    mhc_pre_splits = int(shape_facts["mhc_standalone_pre_split_count"])
    mhc_fused_splits = 8 if hidden_size <= 4096 else 4
    mhc_pre_scratch = mhc_pre_splits * (hc_mult3 + 1) * 4
    mhc_fused_scratch = mhc_fused_splits * (hc_mult3 + 1) * 4

    sparse_logits = 1 * 1 * max_positions * 4
    shared_manager_peak = max(radix_topk, moe_shared_pool)
    explicit_total = flashinfer + shared_manager_peak
    reserved = int(inventory["acceptance_memory_budget"]["kernel_workspace_reserved_bytes"])
    if explicit_total > reserved:
        raise NativeReferenceReportError(
            f"explicit workspace {explicit_total} exceeds R0 reserve {reserved}"
        )
    return {
        "accounting_rule": (
            "FlashInfer owns a separate process-global buffer; radix Top-K and "
            "modular MoE reuse one per-ubatch WorkspaceManager buffer, so the "
            "shared-pool maximum is counted once. Outputs, KV/state, and normal "
            "intermediate tensors are activation/state allocations, not opaque workspace."
        ),
        "acceptance_shape": {
            "tokens_per_launch": 1,
            "max_positions": max_positions,
            "top_k": top_k,
            "routed_experts": experts,
            "hidden_size": hidden_size,
            "expert_intermediate_size": expert_intermediate,
            "hc_residual_streams": hc_mult,
        },
        "flashinfer_sparse_mla_bytes": flashinfer,
        "sparse_indexer_radix_topk_shared_request_bytes": radix_topk,
        "sparse_indexer_decode_logits_activation_bytes": sparse_logits,
        "deep_gemm_moe": {
            "block_m": block_m,
            "active_experts": active_experts,
            "padded_rows": moe_padded_rows,
            "common_workspace_bytes": moe_common,
            "workspace2_bytes": moe_workspace2,
            "simultaneous_shared_request_bytes": moe_shared_pool,
            "formula": (
                "top_k*block_m*max(hidden_size,expert_intermediate_size)*2 "
                "+ top_k*block_m*max(expert_intermediate_size,hidden_size)*2"
            ),
        },
        "mhc_regular_transients": {
            "standalone_pre_split_count": mhc_pre_splits,
            "standalone_pre_gemm_scratch_bytes": mhc_pre_scratch,
            "fused_post_pre_split_count": mhc_fused_splits,
            "fused_post_pre_gemm_scratch_bytes": mhc_fused_scratch,
            "formula": "n_splits*one_token*(2*hc_mult+hc_mult^2+1)*sizeof(F32)",
        },
        "shared_workspace_manager_peak_bytes": shared_manager_peak,
        "explicit_native_workspace_upper_bytes": explicit_total,
        "r0_reserved_bytes": reserved,
        "reserve_headroom_bytes": reserved - explicit_total,
        "passes_reserve": True,
    }


def build_report(
    inventory_path: Path,
    probe_path: Path,
    agreement_path: Path,
    mapped_manifest_path: Path,
    jit_manifest_path: Path,
    reference_log_path: Path,
) -> dict[str, object]:
    inventory = _load_json(inventory_path, "R0 inventory")
    probe = _load_json(probe_path, "native source probe")
    agreement = _load_json(agreement_path, "full-model agreement")
    if inventory.get("status") not in {
        "accounting-and-single-token-reference-complete-prompt-suite-pending",
        "accounting-native-contract-and-single-token-reference-complete-prompt-suite-pending",
        "pass",
    }:
        raise NativeReferenceReportError("R0 inventory has an unexpected status")
    if probe.get("status") != "pass":
        raise NativeReferenceReportError("native source probe is not passing")
    if agreement.get("status") != "pass":
        raise NativeReferenceReportError("full-model agreement is not passing")

    reference = inventory["reference"]
    environment = probe["environment"]
    _require_equal("vLLM", environment["vllm"], reference["vllm"])
    _require_equal("Torch", environment["torch"], reference["torch"])
    _require_equal(
        "CUDA capability",
        environment["cuda"]["capability"],
        agreement["environment"]["cuda_capability"],
    )
    _require_equal(
        "container image ID",
        agreement["identity"]["container_image_id"],
        reference["container_image_id"],
    )
    math_policy = environment.get("math_policy")
    required_math_policy = {
        "torch_float32_matmul_precision": str,
        "cuda_matmul_allow_tf32": bool,
        "cuda_matmul_allow_bf16_reduced_precision_reduction": bool,
        "cuda_matmul_allow_fp16_reduced_precision_reduction": bool,
    }
    if not isinstance(math_policy, dict) or any(
        not isinstance(math_policy.get(name), value_type)
        for name, value_type in required_math_policy.items()
    ):
        raise NativeReferenceReportError(
            "native source probe has an incomplete CUDA math policy"
        )
    launch_contract = reference.get("launch_contract")
    if not isinstance(launch_contract, dict):
        raise NativeReferenceReportError("R0 inventory has no launch contract")
    for name in required_math_policy:
        _require_equal(
            f"CUDA math policy {name}",
            math_policy[name],
            launch_contract.get(name),
        )

    mapped_manifest = _parse_manifest(mapped_manifest_path, "mapped manifest")
    jit_manifest = _parse_manifest(jit_manifest_path, "JIT manifest")
    mapped_sha = _sha256(mapped_manifest_path)
    jit_sha = _sha256(jit_manifest_path)
    expected_evidence = agreement["evidence"]
    _require_equal(
        "mapped manifest SHA-256",
        mapped_sha,
        expected_evidence["native_mapped_manifest"]["sha256"],
    )
    _require_equal(
        "JIT manifest SHA-256",
        jit_sha,
        expected_evidence["native_jit_manifest"]["sha256"],
    )
    groups = _group_artifacts(mapped_manifest, jit_manifest)

    try:
        reference_log = reference_log_path.read_text()
    except OSError as exc:
        raise NativeReferenceReportError(f"cannot read reference log: {exc}") from exc
    selection_evidence: dict[str, dict[str, object]] = {}
    for name, marker in REQUIRED_LOG_MARKERS.items():
        count = reference_log.count(marker)
        if count <= 0:
            raise NativeReferenceReportError(f"missing reference-log marker: {marker}")
        selection_evidence[name] = {"marker": marker, "occurrences": count}

    inventory_operations = inventory["operation_inventory"]
    inventory_by_id = {row["kernel_id"]: row for row in inventory_operations}
    binding_by_id = {row.kernel_id: row for row in OPERATION_BINDINGS}
    if len(inventory_by_id) != len(inventory_operations):
        raise NativeReferenceReportError("duplicate Kernel ID in R0 inventory")
    _require_equal(
        "operation Kernel IDs", set(inventory_by_id), set(binding_by_id)
    )

    source_rows = probe["sources"]
    sources_by_operation = {row["operation"]: row for row in source_rows}
    if len(sources_by_operation) != len(source_rows):
        raise NativeReferenceReportError("duplicate operation in source probe")

    operations: list[dict[str, object]] = []
    for binding in OPERATION_BINDINGS:
        missing_sources = [
            name for name in binding.source_operations if name not in sources_by_operation
        ]
        if missing_sources:
            raise NativeReferenceReportError(
                f"{binding.kernel_id} missing source evidence: {missing_sources}"
            )
        missing_groups = [
            name for name in binding.artifact_groups if name not in groups
        ]
        if missing_groups:
            raise NativeReferenceReportError(
                f"{binding.kernel_id} missing artifact groups: {missing_groups}"
            )
        semantic = inventory_by_id[binding.kernel_id]
        operations.append(
            {
                "kernel_id": binding.kernel_id,
                "inventory_count": semantic["count"],
                "storage_operands": semantic["storage_operands"],
                "input": semantic["input"],
                "accumulation": semantic["accumulation"],
                "output": semantic["output"],
                "kv_behavior": semantic["kv_behavior"],
                "source_evidence": [
                    sources_by_operation[name] for name in binding.source_operations
                ],
                "native_path": list(binding.native_path),
                "artifact_groups": list(binding.artifact_groups),
                "workspace_class": binding.workspace,
            }
        )

    used_groups = sorted(
        {group for binding in OPERATION_BINDINGS for group in binding.artifact_groups}
    )
    source_hashes = probe["source_hashes"]
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "pass",
        "probe": "glm5next-r0-native-operation-contract-closure",
        "identity": {
            "model_id": inventory["model"]["model_id"],
            "revision": inventory["model"]["revision"],
            "container_image": reference["image_repository"],
            "container_image_id": reference["container_image_id"],
            "cuda_capability": environment["cuda"]["capability"],
            "vllm": environment["vllm"],
            "torch": environment["torch"],
            "inventory_sha256": _sha256(inventory_path),
            "source_probe_sha256": _sha256(probe_path),
            "full_model_agreement_sha256": _sha256(agreement_path),
            "reference_log_sha256": _sha256(reference_log_path),
        },
        "coverage": {
            "operation_families": len(operations),
            "all_inventory_operations_bound": True,
            "all_dispatch_sources_content_addressed": True,
            "all_selected_artifact_groups_present": True,
            "all_explicit_workspace_owners_accounted": True,
        },
        "math_policy": math_policy,
        "selection_evidence": selection_evidence,
        "source_files": source_hashes,
        "native_artifacts": {
            "mapped_manifest": {
                "sha256": mapped_sha,
                "rows": len(mapped_manifest),
            },
            "jit_manifest": {"sha256": jit_sha, "rows": len(jit_manifest)},
            "groups": {name: groups[name] for name in used_groups},
            "path_policy": (
                "Only normalized logical paths are published; absolute machine paths "
                "are intentionally excluded from portable evidence."
            ),
        },
        "workspace_ledger": _workspace_ledger(inventory, probe),
        "operations": operations,
    }


def _write_report(path: Path, value: dict[str, object]) -> None:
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
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--source-probe", type=Path, required=True)
    parser.add_argument("--full-model-agreement", type=Path, required=True)
    parser.add_argument("--mapped-manifest", type=Path, required=True)
    parser.add_argument("--jit-manifest", type=Path, required=True)
    parser.add_argument("--reference-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("-"))
    args = parser.parse_args()
    try:
        report = build_report(
            args.inventory,
            args.source_probe,
            args.full_model_agreement,
            args.mapped_manifest,
            args.jit_manifest,
            args.reference_log,
        )
    except NativeReferenceReportError as exc:
        parser.error(str(exc))
    _write_report(args.output, report)


if __name__ == "__main__":
    main()

"""Capture the pinned GLM grouped-MoE CUDA specialization and exact rows.

Offline experiment only. The online candidate will consume independent Mirage
Expert Blocks; this reference builds a temporary contiguous eight-Expert bank
solely to obtain the native DeepGEMM contract and compare its arithmetic with
the already-frozen direct-Expert Oracle.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import aot_freeze_support as aot
import fixed_routed_m1_oracle as direct


def require(value: object, message: str) -> None:
    if not value:
        raise ValueError(message)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def physical(value: object) -> bytes:
    import torch

    assert isinstance(value, torch.Tensor)
    span = 1 + sum((size - 1) * stride for size, stride in zip(value.shape, value.stride()))
    require(
        (value.storage_offset() + span) * value.element_size()
        <= value.untyped_storage().nbytes(),
        "tensor exceeds physical storage",
    )
    return (
        torch.as_strided(value, (span,), (1,), value.storage_offset())
        .view(torch.uint8)
        .cpu()
        .numpy()
        .tobytes()
    )


def source_hashes(vllm_root: Path) -> dict[str, str]:
    observed: dict[str, str] = {}
    for relative, expected in direct.SOURCE_HASHES.items():
        if not relative.startswith("vllm/"):
            continue
        raw = (vllm_root / relative.removeprefix("vllm/")).read_bytes()
        require(digest(raw) == expected, f"pinned vLLM source differs: {relative}")
        observed[relative] = expected
    return observed


def capture_gemms(cache: Path, cuda_root: Path) -> dict[str, object]:
    roles = {("4096", "6144"): "w13", ("6144", "2048"): "w2"}
    found: dict[str, object] = {}
    for source in sorted((cache / "cache").glob("*/kernel.cu")):
        raw = source.read_bytes()
        matches = re.findall(
            rb"sm120_fp8_fp4_gemm_1d1d_impl\s*<([^>]+)>", raw, re.S
        )
        if not matches:
            continue
        require(len(matches) == 1, "ambiguous grouped specialization")
        fields = [part.strip().decode() for part in matches[0].split(b",")]
        if len(fields) != 27 or fields[16] != "GemmType::MGroupedContiguous":
            continue
        role = roles.get(tuple(fields[1:3]))
        if role is None:
            continue
        require(role not in found, f"duplicate grouped {role} specialization")
        require(
            fields[0] == "0"
            and fields[3:6] == ["128", "128", "256"]
            and fields[17:25]
            == [
                "false",
                "cutlass::bfloat16_t",
                "epilogue::transform::EpilogueIdentity",
                "false",
                "false",
                "false",
                "true",
                "false",
            ]
            and fields[-1] == "1",
            f"grouped {role} family differs",
        )
        cubin = source.with_name("kernel.cubin")
        cubin_raw = cubin.read_bytes()
        entries = aot.kernel_entry_symbols(cuda_root, cubin)
        require(len(entries) == 1, f"grouped {role} cubin entry count differs")
        found[role] = {
            "source": str(source),
            "source_sha256": digest(raw),
            "cubin": str(cubin),
            "cubin_bytes": len(cubin_raw),
            "cubin_sha256": digest(cubin_raw),
            "entry": entries[0],
            "template": fields,
            "binary": aot.inspect_single_elf_no_ptx(cuda_root, cubin),
        }
    require(set(found) == {"w13", "w2"}, "missing pinned grouped specializations")
    return found


def run(args: argparse.Namespace) -> dict[str, object]:
    cache = Path(os.environ.get("DG_JIT_CACHE_DIR", ""))
    require(cache.is_absolute(), "DG_JIT_CACHE_DIR must be an absolute fresh directory")
    require(not args.output.exists(), "output already exists")

    blocks, package_index_sha, pack_sha = direct._read_blocks(args.package)
    hidden_raw = direct.fixed_input_bytes()
    direct_rows = direct._run_once(blocks, hidden_raw)
    gc.collect()

    import torch
    import vllm
    import vllm.utils.deep_gemm as dg
    from vllm.model_executor.layers.fused_moe import deep_gemm_utils as moe
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        silu_mul_quant_fp8_packed_triton,
    )

    require(
        torch.cuda.get_device_capability(0) == (12, 1)
        and torch.cuda.get_device_properties(0).multi_processor_count == 48
        and dg.is_deep_gemm_e8m0_used(),
        "reference GB10/E8M0 configuration differs",
    )
    vllm_root = Path(vllm.__file__).resolve().parent
    pins = source_hashes(vllm_root)

    # Match the real GLM local Expert domain so the captured template keeps
    # kNumGroups=256. Only Experts 0..7 are reachable in this bounded call.
    w13 = torch.zeros((256, 4096, 6144), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    w2 = torch.zeros((256, 6144, 2048), device="cuda", dtype=torch.uint8).view(
        torch.float8_e4m3fn
    )
    s13 = torch.zeros(
        256 * 4096 * 12, device="cuda", dtype=torch.int32
    ).as_strided((256, 4096, 12), (4096 * 12, 1, 4096))
    s2 = torch.zeros(
        256 * 6144 * 4, device="cuda", dtype=torch.int32
    ).as_strided((256, 6144, 4), (6144 * 4, 1, 6144))
    for expert, block in enumerate(blocks):
        weight, scale = direct._tensor_from_block(block, "w13")
        w13[expert].copy_(weight)
        s13[expert].copy_(scale)
        weight, scale = direct._tensor_from_block(block, "w2")
        w2[expert].copy_(weight)
        s2[expert].copy_(scale)

    hidden = (
        torch.frombuffer(bytearray(hidden_raw), dtype=torch.bfloat16)
        .reshape(1, direct.HIDDEN_SIZE)
        .to("cuda")
    )
    ids = torch.arange(8, dtype=torch.int32, device="cuda").reshape(1, 8)
    weights = torch.tensor(direct.ROUTE_WEIGHTS, dtype=torch.float32, device="cuda").reshape(1, 8)
    aq, sf = moe_kernel_quantize_input(
        hidden, None, torch.float8_e4m3fn, False, [128, 128]
    )
    aq_perm, sf_perm, indices, inverse, alignment = moe.deepgemm_moe_permute(
        aq, sf, ids, 256, None, None
    )
    m_sum = aq_perm.shape[0]
    require(m_sum == 512 and alignment == 64, "GLM grouped decode padding differs")

    first = torch.empty((m_sum, 4096), dtype=torch.bfloat16, device="cuda")
    second = torch.empty((m_sum, 6144), dtype=torch.bfloat16, device="cuda")
    output = torch.empty((1, 6144), dtype=torch.bfloat16, device="cuda")

    def execute() -> tuple[object, object]:
        with dg.mk_alignment_scope(alignment):
            dg.m_grouped_fp8_gemm_nt_contiguous(
                (aq_perm, sf_perm), (w13, s13), first, indices
            )
            a2, sfa2 = silu_mul_quant_fp8_packed_triton(first, group_size=128)
            dg.m_grouped_fp8_gemm_nt_contiguous(
                (a2, sfa2), (w2, s2), second, indices
            )
        moe.deepgemm_unpermute_and_reduce(second, ids, weights, inverse, None, output)
        return a2, sfa2

    a2, sfa2 = execute()
    torch.cuda.synchronize()
    valid = inverse.reshape(-1).to(torch.int64)
    gate_rows = first.index_select(0, valid).contiguous()
    activation_rows = a2.index_select(0, valid).contiguous()
    route_rows = second.index_select(0, valid).contiguous()
    require(
        physical(route_rows) == direct_rows["expected-route-outputs.bf16.raw"],
        "grouped unweighted route rows differ from frozen direct Oracle",
    )
    require(
        physical(output) == direct_rows["expected-output.bf16.raw"],
        "grouped reduction differs from frozen direct Oracle",
    )
    require(
        physical(gate_rows[-1]) == direct_rows["expected-gate-up.bf16.raw"]
        and physical(activation_rows[-1])
        == direct_rows["expected-activation.fp8.raw"],
        "grouped final-route intermediates differ from frozen direct Oracle",
    )
    expected_scale = direct_rows["expected-activation-scale.i32.raw"]
    expected_words = [struct.unpack_from("<I", expected_scale, offset)[0] for offset in (0, 16, 32, 48)]
    require(
        [int(value) & 0xFFFFFFFF for value in sfa2[valid[-1]].cpu().tolist()]
        == expected_words,
        "grouped final-route activation scales differ",
    )

    timings: list[float] = []
    for iteration in range(110):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        execute()
        stop.record()
        stop.synchronize()
        if iteration >= 10:
            timings.append(start.elapsed_time(stop))
    gemms = capture_gemms(cache, args.cuda_root)

    args.output.mkdir()
    artifacts = {
        "grouped-input.bf16.raw": physical(hidden),
        "grouped-input.fp8.raw": physical(aq_perm.index_select(0, valid).contiguous()),
        "grouped-input-scale.i32.raw": physical(
            sf_perm.index_select(0, valid).contiguous()
        ),
        "grouped-gate-up.bf16.raw": physical(gate_rows),
        "grouped-activation.fp8.raw": physical(activation_rows),
        "grouped-activation-scale.i32.raw": physical(
            sfa2.index_select(0, valid).contiguous()
        ),
        "grouped-route-outputs.bf16.raw": physical(route_rows),
        "grouped-output.bf16.raw": physical(output),
        "grouped-indices.i32.raw": physical(indices),
    }
    receipts = []
    for name, raw in artifacts.items():
        direct._atomic_bytes(args.output / name, raw)
        receipts.append({"file": name, "bytes": len(raw), "sha256": digest(raw)})
    result = {
        "schema_version": 1,
        "kind": "glm53-routed-grouped-reference-capture",
        "status": "pass",
        "target": {
            "model_id": direct.MODEL_ID,
            "revision": direct.MODEL_REVISION,
            "target_sm": direct.TARGET_SM,
        },
        "package": {
            "index_sha256": package_index_sha,
            "pack_sha256": pack_sha,
            "block_sha256": [digest(block) for block in blocks],
        },
        "reference": {
            "vllm_revision": direct.VLLM_REVISION,
            "deepgemm_revision": direct.DEEPGEMM_REVISION,
            "source_sha256": pins,
            "compute_capability": [12, 1],
        },
        "geometry": {
            "global_experts": 256,
            "active_experts": 8,
            "top_k": 8,
            "m_sum": m_sum,
            "alignment": alignment,
            "inverse": inverse.cpu().reshape(-1).tolist(),
            "indices_sha256": digest(physical(indices)),
        },
        "numeric": {
            "all_route_outputs_bit_exact": True,
            "final_output_bit_exact": True,
            "last_route_intermediates_bit_exact": True,
        },
        "grouped_pipeline_ms": {
            "samples": len(timings),
            "p50": statistics.median(timings),
            "p95": sorted(timings)[94],
            "mean": statistics.fmean(timings),
        },
        "gemms": gemms,
        "artifacts": receipts,
        "online_candidate_built": False,
    }
    direct._atomic_bytes(
        args.output / "capture.json", aot.canonical_json(result) + b"\n"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        started = time.monotonic()
        result = run(args)
        print(
            json.dumps(
                {
                    "elapsed_seconds": time.monotonic() - started,
                    "output": str(args.output),
                    "p50_ms": result["grouped_pipeline_ms"]["p50"],
                    "status": result["status"],
                },
                sort_keys=True,
            )
        )
    except (OSError, ValueError, KeyError, TypeError, direct.OracleError, aot.AotFreezeError) as error:
        parser.exit(1, f"GLM grouped reference rejected: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

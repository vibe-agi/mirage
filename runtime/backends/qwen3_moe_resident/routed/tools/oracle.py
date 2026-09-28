"""One eight-route grouped reference/cubin capture for the routed Plugin.

No full-model rebuild or alternative precision reference. Setup copies below
are offline Oracle setup only; the native Plugin reads independent Blocks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import measure as prep

sys.path.insert(0, str(prep.REPO / "runtime/backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

DG_SHA = "0f8e9775f382275489fa4114c3ba47fef8077bff8fb97ef81cebd9173783b949"
PINS = {
    "utils/deep_gemm.py": "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b",
    "model_executor/layers/quantization/utils/fp8_utils.py": "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90",
    "model_executor/layers/fused_moe/deep_gemm_utils.py": "bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b",
    "model_executor/layers/fused_moe/utils.py": "09856c1e68a9069caaa5942e9e3d3effff847e8d213b877b7b5d8db981c30f64",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def load_inputs(root, expected_sha):
    raw = prep.regular(root / "inputs.json", 1024 * 1024)
    require(prep.sha(raw) == expected_sha, "inputs SHA differs")
    record = json.loads(raw)
    require(record["kind"] == "qwen3-routed-bounded-reference-inputs" and
            record["model_revision"] == prep.REVISION and record["route_order"] == list(prep.ROUTES),
            "prepared Target/routes differ")
    blocks, inputs = [], {}
    require([b["expert_id"] for b in record["blocks"]] == list(range(8)), "eight distinct official Experts required")
    for row in record["blocks"] + record["inputs"]:
        name = row["file"]
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", name) is not None
                and name not in (".", ".."), "unsafe prepared artifact filename")
        payload = prep.regular(root / name, prep.BLOCK_BYTES)
        require(len(payload) == row["bytes"] and prep.sha(payload) == row["sha256"], "prepared artifact changed")
        if "expert_id" in row:
            require(len(payload) == prep.BLOCK_BYTES, "complete Block bytes required")
            blocks.append(payload)
        else:
            inputs[name] = payload
    require(set(inputs) == {"hidden.bf16.raw", "routes.i32.raw", "weights.f32.raw"}, "input roles differ")
    require(len(inputs["hidden.bf16.raw"]) == 4096 and
            inputs["routes.i32.raw"] == struct.pack("<8i", *prep.ROUTES) and
            inputs["weights.f32.raw"] == struct.pack("<8f", *prep.WEIGHTS), "bounded input bytes differ")
    return record, blocks, inputs


def worker(args):
    record, blocks, raw_inputs = load_inputs(args.inputs, args.inputs_sha256)
    import torch
    import vllm
    import vllm.utils.deep_gemm as dg
    from vllm.model_executor.layers.quantization.utils import fp8_utils as fp8
    from vllm.model_executor.layers.fused_moe import deep_gemm_utils as moe
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input

    root = Path(vllm.__file__).resolve().parent
    source_hashes = {p: prep.sha(prep.regular(root / p, 1024 * 1024)) for p in PINS}
    require(source_hashes == PINS, "actual vLLM sources differ from pinned reference")
    module = dg._import_deep_gemm()
    require(module is not None, "DeepGEMM missing")
    extension = Path(module._C.__file__).resolve()
    require(prep.sha(prep.regular(extension, 256 * 1024 * 1024)) == DG_SHA, "DeepGEMM extension differs")
    require(torch.cuda.get_device_capability(0) == (12, 1) and
            torch.cuda.get_device_properties(0).multi_processor_count == 48 and dg.is_deep_gemm_e8m0_used(),
            "reference GB10/E8M0 configuration differs")

    def tensor(raw, dtype, shape):
        return torch.frombuffer(bytearray(raw), dtype=dtype).to("cuda").reshape(shape)

    def physical(t):
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
        require((t.storage_offset() + span) * t.element_size() <= t.untyped_storage().nbytes(), "tensor exceeds storage")
        return torch.as_strided(t, (span,), (1,), t.storage_offset()).view(torch.uint8).cpu().numpy().tobytes()

    # Independent native finalizer comparison for precisely these 8 requested
    # Experts. No other source weight payload is read.
    config = prep.regular(args.model_source / "config.json", 65536, allow_symlink=True)
    index = prep.regular(args.model_source / "model.safetensors.index.json", 8 * 1024 * 1024, allow_symlink=True)
    require(prep.sha(config) == prep.CONFIG_SHA and prep.sha(index) == prep.INDEX_SHA, "official source identity differs")
    inspection = prep.inspect_model(args.model_source, hash_router=False)
    contract = prep.inspect_qwen3_moe_fp8(json.loads(config), inspection)
    records = tuple(s.tensor for s in contract.source_tensors if s.layer_id == 0 and
                    s.expert_id is not None and 0 <= s.expert_id < 8)
    require(len(records) == 48, "eight source Experts do not close")
    by_name = {r.name: r for r in records}
    w13 = torch.zeros((128, 1536, 2048), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    w2 = torch.zeros((128, 2048, 768), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
    s13 = torch.empty_strided((128, 1536, 4), (6144, 1, 1536), device="cuda", dtype=torch.int32)
    s2 = torch.empty_strided((128, 2048, 2), (4096, 1, 2048), device="cuda", dtype=torch.int32)
    s13.zero_(); s2.zero_()
    with prep.SourceTensorReader(args.model_source, inspection.shard_file_bytes, records) as reader:
        for e in range(8):
            def source(projection, scale=False):
                name = f"model.layers.0.mlp.experts.{e}.{projection}_proj.weight" + ("_scale_inv" if scale else "")
                r = by_name[name]
                return tensor(reader.read(r).payload, torch.float32 if scale else torch.float8_e4m3fn, r.shape)
            a = torch.cat((source("gate"), source("up")), dim=0)
            sa = torch.cat((source("gate", True), source("up", True)), dim=0)
            b, sb = source("down"), source("down", True)
            a, sa = fp8.deepgemm_post_process_fp8_weight_block(a, sa, (128, 128), True)
            b, sb = fp8.deepgemm_post_process_fp8_weight_block(b, sb, (128, 128), True)
            require(physical(a) + physical(sa) + physical(b) + physical(sb) == blocks[e],
                    f"native finalizer differs from official Block {e}")
            # Reference-only contiguous bank. Unrequested Experts are unreachable:
            # the original permutation is checked below to contain only IDs0..7.
            w13[e].copy_(a); s13[e].copy_(sa); w2[e].copy_(b); s2[e].copy_(sb)

    hidden = tensor(raw_inputs["hidden.bf16.raw"], torch.bfloat16, (1, 2048))
    ids = tensor(raw_inputs["routes.i32.raw"], torch.int32, (1, 8))
    weights = tensor(raw_inputs["weights.f32.raw"], torch.float32, (1, 8))
    aq, sf = moe_kernel_quantize_input(hidden, None, torch.float8_e4m3fn, False, [128, 128])
    aq_perm, sf_perm, indices, inverse, alignment = moe.deepgemm_moe_permute(aq, sf, ids, 128, None, None)
    m_sum = aq_perm.shape[0]
    inverse_cpu = inverse.cpu().reshape(-1).tolist()
    index_cpu = indices.cpu().tolist()
    starts = sorted(inverse_cpu)
    require(len(set(starts)) == 8 and starts[0] == 0, "invalid original permutation")
    spans = [b - a for a, b in zip(starts, starts[1:] + [m_sum])]
    require(len(set(spans)) == 1 and spans[0] > 0, "single-token Expert regions differ")
    require(all(index_cpu[i] == (prep.ROUTES[inverse_cpu.index(i)] if i in inverse_cpu else -1)
                for i in range(m_sum)), "original permutation contains foreign or extra valid rows")
    local_rows = spans[0]  # Measured, not inferred from BLOCK_M.
    first = torch.empty((m_sum, 1536), device="cuda", dtype=torch.bfloat16)
    second = torch.empty((m_sum, 2048), device="cuda", dtype=torch.bfloat16)
    output = torch.empty((1, 2048), device="cuda", dtype=torch.bfloat16)
    # Exact sequence in the selected DeepGemmExperts.apply. No normal-GEMM
    # substitution and no separately chosen unfused activation reference.
    with dg.mk_alignment_scope(alignment):
        dg.m_grouped_fp8_gemm_nt_contiguous((aq_perm, sf_perm), (w13, s13), first, indices)
        a2, sfa2 = fp8.silu_mul_quant_fp8_packed_triton(first, group_size=128)
        dg.m_grouped_fp8_gemm_nt_contiguous((a2, sfa2), (w2, s2), second, indices)
    moe.deepgemm_unpermute_and_reduce(second, ids, weights, inverse, None, output)
    torch.cuda.synchronize()
    valid = inverse.reshape(-1).to(torch.int64)
    result_dir = args.output / "worker"
    result_dir.mkdir()
    artifacts = {}
    for name, value in (
        ("input.fp8.raw", aq), ("input-scale.f32.raw", sf),
        ("gate-up-rows.bf16.raw", first.index_select(0, valid)),
        ("activation-rows.fp8.raw", a2.index_select(0, valid)),
        ("activation-scale-rows.i32.raw", sfa2.index_select(0, valid).contiguous()),
        ("route-rows.bf16.raw", second.index_select(0, valid)),
        ("expected.bf16.raw", output), ("m-indices.i32.raw", indices), ("inverse.i32.raw", inverse),
    ):
        payload = physical(value)
        artifacts[name] = prep.write(result_dir / name, payload)
    report = {"model_revision": prep.REVISION, "inputs_sha256": args.inputs_sha256,
              "native_finalizer_matches_blocks": 8, "source_hashes": source_hashes,
              "deepgemm_extension_sha256": DG_SHA, "source_head_verified": False,
              "m_sum": m_sum, "alignment_used": alignment, "local_rows": local_rows,
              "inverse_permutation": inverse_cpu, "route_order": list(prep.ROUTES),
              "artifacts": artifacts, "cuda_synchronized": True,
              "padding_rows_are_not_numerical_evidence": True,
              "reference_only_contiguous_weight_setup": True,
              "native_plugin_numeric_gate_passed": False, "model_numeric_gate_passed": False}
    prep.write(result_dir / "worker.json", aot.canonical_json(report) + b"\n")


def finish(args):
    record = json.loads(prep.regular(args.output / "worker/worker.json", 1024 * 1024))
    require(record["inputs_sha256"] == args.inputs_sha256 and record["cuda_synchronized"] is True
            and record["native_finalizer_matches_blocks"] == 8, "worker completion differs")
    log = prep.regular(args.output / "worker.log", 32 * 1024 * 1024).decode()
    sources = sorted((args.output / "dg-cache/cache").glob("*/kernel.cu"))
    gemms = {}
    for source in sources:
        payload = prep.regular(source, 1024 * 1024)
        found = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl\s*<([^>]+)>", payload.decode(), re.S)
        if not found:
            continue
        require(len(found) == 1, "ambiguous grouped source")
        fields = [x.strip() for x in found[0].split(",")]
        require(len(fields) == 27 and fields[16] == "GemmType::MGroupedContiguous"
                and fields[17:25] == ["false", "cutlass::bfloat16_t", "epilogue::transform::EpilogueIdentity",
                                     "false", "false", "false", "true", "false"] and fields[-1] == "1",
                "not the original non-accumulating F1 grouped family")
        role = {("1536", "2048"): "w13", ("2048", "768"): "w2"}.get(tuple(fields[1:3]))
        require(role is not None and role not in gemms and fields[0] == "0" and fields[5] == "128",
                "grouped shape/expert-count differs")
        require(record["local_rows"] % int(fields[6]) == 0, "observed Expert span cannot hold native tiles")
        cubin = source.with_name("kernel.cubin")
        raw = prep.regular(cubin, 8 * 1024 * 1024)
        symbols = aot.kernel_entry_symbols(args.cuda_root, cubin)
        require(len(symbols) == 1, "grouped cubin must have one entry")
        gemms[role] = {"source": str(source.relative_to(args.output)), "source_sha256": prep.sha(payload),
                       "cubin": str(cubin.relative_to(args.output)), "cubin_sha256": prep.sha(raw),
                       "cubin_bytes": len(raw), "entry": symbols[0], "template": fields,
                       "binary": aot.inspect_single_elf_no_ptx(args.cuda_root, cubin)}
    require(set(gemms) == {"w13", "w2"}, "missing original grouped kernels")
    record.update(schema_version=1, kind="qwen3-routed-private-grouped-capture", gemms=gemms,
                  actual_tma_lines=[s for s in log.splitlines() if s.startswith("Making TMA desc:")],
                  actual_launch_lines=[s for s in log.splitlines() if s.startswith("Launch kernel with")],
                  nvcc_commands=[s for s in log.splitlines() if s.startswith("Running NVCC command:")],
                  worker_log_sha256=prep.sha(log.encode()), original_grouped_reference=True)
    prep.write(args.output / "oracle.pending.json", aot.canonical_json(record) + b"\n")
    (args.output / "oracle.pending.json").rename(args.output / "oracle.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "model-source", "output", "cuda-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        load_inputs(args.inputs, args.inputs_sha256)
        if args.worker:
            worker(args)
            return 0
        require(not args.output.exists() and not args.output.is_symlink(), "output already exists")
        args.output = args.output.absolute()
        require(all(not p.is_symlink() for p in (args.output, *args.output.parents)), "output symlink rejected")
        args.cuda_root = args.cuda_root.resolve(strict=True)
        require(aot.nvcc_version(args.cuda_root) == "13.0.88", "reference NVCC version differs")
        args.output.mkdir()
        env = os.environ.copy()
        env.update(DG_JIT_CACHE_DIR=str(args.output / "dg-cache"), DG_JIT_USE_NVRTC="0", DG_JIT_DEBUG="1",
                   DG_JIT_PRINT_COMPILER_COMMAND="1", DG_JIT_NVCC_COMPILER=str(args.cuda_root / "bin/nvcc"))
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                   "--inputs", str(args.inputs.absolute()), "--inputs-sha256", args.inputs_sha256,
                   "--model-source", str(args.model_source.absolute()), "--output", str(args.output),
                   "--cuda-root", str(args.cuda_root)]
        with (args.output / "worker.log").open("xb") as stream:
            result = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
        prep.write(args.output / "worker.exit", (str(result.returncode) + "\n").encode())
        require(result.returncode == 0, "native worker failed; complete log/partial data retained")
        finish(args)
    except (OSError, ValueError, KeyError, TypeError, prep.MirageError, aot.AotFreezeError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Qwen routed oracle failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

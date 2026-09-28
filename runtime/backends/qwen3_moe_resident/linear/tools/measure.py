"""Bounded, offline Qwen QKV/O operand and native-GEMM measurement.

Consumes the immutable post-load witness, never the source checkpoint. GPU
dependencies are imported only in an isolated measurement worker.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys


REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "src"))
from mirage.errors import MirageError
from mirage.io_reader import BufferedPreadReader
sys.path.insert(0, str(REPO / "runtime/backends/deepgemm_aot/tools"))
import aot_freeze_support as aot


REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
DEEPGEMM_DECLARED_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
DEEPGEMM_EXTENSION_SHA = "0f8e9775f382275489fa4114c3ba47fef8077bff8fb97ef81cebd9173783b949"
SOURCE_PINS = {
    "utils/deep_gemm.py": "ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b",
    "model_executor/layers/quantization/utils/fp8_utils.py":
        "ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90",
    "model_executor/kernels/linear/scaled_mm/deep_gemm.py":
        "26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8",
}
NVCC_OPTIONS = (
    "-std=c++20", "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage",
    "-I$DEEPGEMM_INCLUDE", "-gencode=arch=compute_120f,code=sm_120f",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
)


@dataclass(frozen=True)
class Projection:
    name: str
    n: int
    k: int
    source: str

    @property
    def scale_packs(self):
        return (self.k // 128 + 3) // 4

    @property
    def input_scale_bytes(self):
        return self.input_scale_bytes_for(1)

    def input_scale_bytes_for(self, tokens):
        return self.scale_packs * ((tokens + 3) // 4 * 4) * 4


PROJECTIONS = {
    "qkv": Projection("qkv", 5120, 2048, "model.layers.0.self_attn.qkv_proj"),
    "attention_output": Projection("attention_output", 2048, 4096,
                                   "model.layers.0.self_attn.o_proj"),
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path: Path, maximum: int) -> bytes:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("non-symlink regular input required")
    reader = BufferedPreadReader(path)
    try:
        if reader.identity.size > maximum:
            raise ValueError("opened file exceeds bounded input size")
        result = reader.read_exact(0, reader.identity.size, str(path)) if reader.identity.size else b""
        reader.verify_unchanged()
        return result
    finally:
        reader.close()


def load_inputs(root: Path, expected_sha: str, projection: Projection):
    if re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None:
        raise ValueError("witness SHA must be explicit SHA-256")
    raw = regular(root / "witness.json", 4 * 1024 * 1024)
    if digest(raw) != expected_sha:
        raise ValueError("witness SHA differs")
    witness = json.loads(raw)
    if (witness.get("kind") != "qwen3-full-resident-offline-reference-witness"
            or witness.get("model_revision") != REVISION):
        raise ValueError("witness Target identity differs")
    result = {}
    for role, shape, strides, dtype, width in (
        ("weight", [projection.n, projection.k], [projection.k, 1], "torch.float8_e4m3fn", 1),
        ("weight_scale_inv", [projection.n, projection.scale_packs], [1, projection.n], "torch.int32", 4),
    ):
        matches = [v for v in witness["view_witnesses"]
                   if v.get("parameter") == projection.source + "." + role and v.get("expert") is None]
        if len(matches) != 1:
            raise ValueError("witness requires one exact Resident operand per role")
        view = matches[0]
        expected_bytes = shape[0] * shape[1] * width
        if (view.get("shape") != shape or view.get("element_strides") != strides
                or view.get("dtype") != dtype or view.get("element_bytes") != width
                or view.get("device") != "cuda:0" or view.get("bytes") != expected_bytes
                or view.get("logical_bytes") != expected_bytes):
            raise ValueError("Resident operand shape/stride/dtype/bytes differs")
        offset, storage = view.get("storage_offset_elements"), view.get("storage_bytes")
        if (type(offset) is not int or type(storage) is not int or offset < 0
                or offset * width + expected_bytes > storage):
            raise ValueError("Resident operand exceeds original storage")
        filename = view["file"]
        if not isinstance(filename, str) or re.fullmatch(r"[A-Za-z0-9_-]+\.bin", filename) is None:
            raise ValueError("operand filename must be a plain relative basename")
        payload = regular(root / filename, expected_bytes)
        if len(payload) != expected_bytes or digest(payload) != view["sha256"]:
            raise ValueError("Resident operand complete byte/hash differs")
        result[role] = payload
    return result


def write_new(path: Path, payload: bytes):
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def worker(args):
    """Real offline CUDA invocation; no reference model/forward is reconstructed."""
    projection = PROJECTIONS[args.projection]
    inputs = load_inputs(args.witness, args.witness_sha256, projection)
    import torch
    import vllm
    import vllm.utils.deep_gemm as dg
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )

    vllm_root = Path(vllm.__file__).resolve().parent
    source_hashes = {name: digest(regular(vllm_root / name, 1024 * 1024)) for name in SOURCE_PINS}
    if source_hashes != SOURCE_PINS:
        raise ValueError("installed vLLM sources differ from reference")
    deep_gemm = dg._import_deep_gemm()
    if deep_gemm is None:
        raise ValueError("vLLM cannot resolve DeepGEMM")
    extension = Path(deep_gemm._C.__file__).resolve()
    if digest(regular(extension, 256 * 1024 * 1024)) != DEEPGEMM_EXTENSION_SHA:
        raise ValueError("DeepGEMM extension differs from reference")
    properties = torch.cuda.get_device_properties(0)
    if torch.cuda.get_device_capability(0) != (12, 1) or properties.multi_processor_count != 48:
        raise ValueError("Qwen linear measurement requires GB10 sm121 / 48 SMs")
    if not dg.is_deep_gemm_e8m0_used():
        raise ValueError("reference E8M0 mode is not enabled")

    def gpu_bytes(raw, dtype):
        return torch.frombuffer(bytearray(raw), dtype=dtype).to(device="cuda")

    def physical(tensor):
        span = 1 + sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride()))
        if (tensor.storage_offset() + span) * tensor.element_size() > tensor.untyped_storage().nbytes():
            raise ValueError("native tensor span exceeds storage")
        return torch.as_strided(tensor, (span,), (1,), tensor.storage_offset()).view(
            torch.uint8).cpu().numpy().tobytes()

    weight = gpu_bytes(inputs["weight"], torch.float8_e4m3fn).reshape(projection.n, projection.k)
    scales = torch.as_strided(gpu_bytes(inputs["weight_scale_inv"], torch.int32),
                             (projection.n, projection.scale_packs), (1, projection.n))
    # Exactly representable finite BF16 input, independent of a model forward.
    raw_input = b"".join(struct.pack("<f", ((i * 17) % 257 - 128) / 128.0)[2:]
                         for i in range(args.tokens * projection.k))
    hidden = gpu_bytes(raw_input, torch.bfloat16).reshape(args.tokens, projection.k)
    quantized, logical_sf = per_token_group_quant_fp8_packed_for_deepgemm(hidden, 128, use_ue8m0=True)
    # Own the complete padded TMA footprint, not empty_strided's shorter span.
    # This layout is declared by the pinned quantizer and measured again below.
    aligned_rows = (args.tokens + 3) // 4 * 4
    if tuple(logical_sf.shape) != (args.tokens, projection.scale_packs) or tuple(logical_sf.stride()) != (1, aligned_rows):
        raise ValueError("native packed quantizer layout differs")
    sf_storage = torch.zeros(projection.input_scale_bytes_for(args.tokens) // 4, device="cuda", dtype=torch.int32)
    input_sf = torch.as_strided(sf_storage, (args.tokens, projection.scale_packs), (1, aligned_rows))
    input_sf.copy_(logical_sf)
    result = torch.empty((args.tokens, projection.n), device="cuda", dtype=torch.bfloat16)
    dg.fp8_gemm_nt((quantized, input_sf), (weight, scales), result,
                   is_deep_gemm_e8m0_used=True)
    torch.cuda.synchronize()
    if physical(weight) != inputs["weight"] or physical(scales) != inputs["weight_scale_inv"]:
        raise ValueError("normal GEMM modified finalized Resident operands")
    output = args.output / "worker"
    output.mkdir()
    payloads = {"input.bf16.raw": raw_input, "input.fp8.raw": physical(quantized),
                "input-scale.i32.raw": physical(sf_storage), "expected.bf16.raw": physical(result),
                "weight.fp8.raw": inputs["weight"], "weight-scale.i32.raw": inputs["weight_scale_inv"]}
    for name, raw in payloads.items():
        write_new(output / name, raw)
    report = {
        "projection": projection.name, "tokens": args.tokens, "witness_sha256": args.witness_sha256,
        "cuda_synchronized": True, "readonly_operands_unchanged": True,
        "compute_capability": [12, 1], "num_sms": properties.multi_processor_count,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "vllm_revision": VLLM_REVISION, "source_hashes": source_hashes,
        "deepgemm_extension": str(extension), "deepgemm_extension_sha256": DEEPGEMM_EXTENSION_SHA,
        "deepgemm_declared_revision": DEEPGEMM_DECLARED_REVISION,
        "source_head_verified": False,
        "input_scale": {"shape": list(input_sf.shape), "element_strides": list(input_sf.stride()),
                        "physical_bytes": sf_storage.untyped_storage().nbytes()},
        "artifacts": {name: {"bytes": len(raw), "sha256": digest(raw)} for name, raw in payloads.items()},
    }
    write_new(output / "worker.json", aot.canonical_json(report) + b"\n")


def finish(args):
    """Admit this exact native capture, not a broad portable receipt format."""
    p = PROJECTIONS[args.projection]
    root = args.output
    report = json.loads(regular(root / "worker/worker.json", 1024 * 1024))
    tokens = args.tokens
    scale_bytes = p.input_scale_bytes_for(tokens)
    aligned_rows = (tokens + 3) // 4 * 4
    if (report["projection"] != p.name or report["witness_sha256"] != args.witness_sha256
            or report["cuda_synchronized"] is not True or report["readonly_operands_unchanged"] is not True
            or report["tokens"] != tokens
            or report["input_scale"] != {"shape": [tokens, p.scale_packs], "element_strides": [1, aligned_rows],
                                         "physical_bytes": scale_bytes}):
        raise ValueError("worker identity, CUDA completion or complete scale footprint differs")
    log = regular(root / "worker.log", 16 * 1024 * 1024).decode()
    sources = sorted((root / "deepgemm-cache/cache").glob("*/kernel.cu"))
    gemm_sources = [path for path in sources if b"sm120_fp8_fp4_gemm_1d1d_impl" in regular(path, 1024 * 1024)]
    if len(gemm_sources) != 1:
        raise ValueError("measurement requires exactly one fresh normal GEMM specialization")
    source = gemm_sources[0]
    cubin = source.with_name("kernel.cubin")
    source_bytes = regular(source, 1024 * 1024)
    matches = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl\s*<([^>]+)>", source_bytes.decode(), re.S)
    if len(matches) != 1:
        raise ValueError("exactly one normal DeepGEMM instantiation required")
    template = [v.strip() for v in matches[0].split(",")]
    if (len(template) != 27 or template[2:6] != [str(p.k), "128", "128", "1"]
            or template[16:25] != ["GemmType::Normal", "false", "cutlass::bfloat16_t",
                                  "epilogue::transform::EpilogueIdentity", "false", "false", "false", "true", "false"]
            or any(re.fullmatch(r"\d+", v) is None for v in template[:16] + template[25:])):
        raise ValueError("generated normal BF16/E8M0 template differs")
    split_k = int(template[-1])
    if split_k != 1 or len(sources) != 1:
        # Do not force a heuristic or silently omit its reduction. The actual
        # worker/cubin/source/log remain available for the necessary next bind.
        write_new(root / "observed-split-k.json", aot.canonical_json({
            "split_k": split_k, "logical_mnk": [tokens, p.n, p.k],
            "source": str(source.relative_to(root)), "native_sources": [str(v.relative_to(root)) for v in sources],
            "plugin_binding_complete": False}) + b"\n")
        raise ValueError("actual split-K/multiple-kernel path captured; bind its complete workspace/reduction before admission")
    # These tile choices came from the actual normal reference decode trace.
    expected_tile = [128, 16, 64, 64, 64, 0, 10, 128, 256, 48] if p.name == "qkv" else [64, 16, 128, 128, 128, 0, 9, 128, 256, 48]
    if tokens == 1 and (template[:2] != ["0", "1"] or [int(v) for v in template[6:16]] != expected_tile):
        raise ValueError("fresh kernel differs from reference decode specialization")
    if tokens > 1 and template[:2] != ["0", str(p.n)]:
        raise ValueError("prefill requires the actual non-swap dynamic-M specialization")
    commands = re.findall(r"^Running NVCC command: (.+)$", log, re.M)
    loaded = re.findall(r"^Loading CUBIN: (.+)$", log, re.M)
    launches = re.findall(r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: (\d+) bytes, cluster: (\d+), pdl: (\d+)", log)
    descriptors = re.findall(r"GemmDesc\([^\n]*m=(\d+), n=(\d+), k=(\d+)[^\n]*num_sms=(\d+), tc_util=(\d+)", log)
    effective_mnk = [p.n, 1, p.k] if tokens == 1 else [tokens, p.n, p.k]
    if (len(commands) != 1 or loaded != [str(cubin)] or len(launches) != 1
            or len(descriptors) != 1 or descriptors[0][:4] != (*map(str, effective_mnk), "48")):
        raise ValueError("fresh native compiler/load/launch/shape closure differs")
    gx, gy, threads, smem, cluster, pdl = map(int, launches[0])
    if (gx != 48 or gy != 1 or threads != int(template[13]) + int(template[14]) or
            not 0 < smem <= 101376 or cluster != 1 or pdl != 0 or int(template[15]) != 48):
        raise ValueError("actual launch is outside the admitted single-CTA SM121 path")
    if tokens == 1 and (threads != 384 or smem != (98816 if p.name == "qkv" else 95872)):
        raise ValueError("actual decode launch differs")
    invocation = aot.validate_deepgemm_nvcc_command(commands[0], args.cuda_root, source, cubin,
                                                   aot.DeepGemmNvccPolicy(NVCC_OPTIONS))
    tmas = []
    expression = (r"^Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
                  r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)$")
    for values in re.findall(expression, log, re.M):
        g0, g1, b0, b1, stride, swizzle, base, size, pointer = map(int, values)
        tmas.append({"dimensions": [g0, g1], "box": [b0, b1], "outer_stride_elements": stride,
                     "swizzle_bytes": swizzle, "swizzle_base": base, "element_bytes": size,
                     "observed_pointer": pointer})
    if len(tmas) != 5:
        raise ValueError("five complete actual TMA descriptors required")
    binary = aot.inspect_single_elf_no_ptx(args.cuda_root, cubin)
    symbols = aot.kernel_entry_symbols(args.cuda_root, cubin)
    if len(symbols) != 1:
        raise ValueError("GEMM cubin requires one CUDA entry")
    headers = {}
    for directory in ("deep_gemm", "cutlass", "cute"):
        tree = invocation.include_root / directory
        if not tree.is_dir() or tree.is_symlink():
            raise ValueError("actual native include directory is absent")
        for path in sorted(tree.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError("native source tree contains nonregular input")
            if path.is_file():
                headers[str(path.relative_to(invocation.include_root))] = digest(regular(path, 8 * 1024 * 1024))
    artifacts = {}
    for name, expected in report["artifacts"].items():
        if re.fullmatch(r"[a-z0-9.-]+\.raw", name) is None:
            raise ValueError("invalid raw artifact name")
        raw = regular(root / "worker" / name, 32 * 1024 * 1024)
        if expected != {"bytes": len(raw), "sha256": digest(raw)}:
            raise ValueError("worker raw artifact differs")
        artifacts["worker/" + name] = expected
    for path in (source, cubin, root / "worker.log", root / "worker/worker.json"):
        raw = regular(path, 32 * 1024 * 1024)
        artifacts[str(path.relative_to(root))] = {"bytes": len(raw), "sha256": digest(raw)}
    result = {"schema_version": 1, "kind": "qwen3-normal-linear-private-measurement",
              "projection": p.name, "model_revision": REVISION, "witness_sha256": args.witness_sha256,
              "logical_mnk": [tokens, p.n, p.k], "effective_mnk": effective_mnk,
              "template_arguments": template, "actual_tma": tmas,
              "launch": {"grid": [gx, gy, 1], "block": [threads, 1, 1], "smem_bytes": smem,
                         "cluster": 1, "pdl": False},
              "split_k": split_k, "split_k_workspace_bytes": 0,
              "input_scale_bytes": scale_bytes, "binary": binary, "entry_symbol": symbols[0],
              "source": str(source.relative_to(root)), "cubin": str(cubin.relative_to(root)),
              "artifacts": artifacts, "native_include_root": str(invocation.include_root),
              "native_header_hashes": headers, "worker_identity": report,
              "nvcc_command": commands[0], "nvcc_version": aot.nvcc_version(args.cuda_root),
              "nvcc_sha256": digest(regular(args.cuda_root / "bin/nvcc", 256 * 1024 * 1024)),
              "measure_source_sha256": digest(regular(Path(__file__).resolve(), 1024 * 1024)),
              "helper_sha256": digest(regular(Path(aot.__file__).resolve(), 1024 * 1024)),
              "native_numeric_gate_passed": False, "model_numeric_gate_passed": False,
              "scope": "actual native oracle + source/launch capture; pure Driver replay remains separate",
              "reproducible_cubin_claimed": False}
    write_new(root / "measurement.pending.json", aot.canonical_json(result) + b"\n")
    (root / "measurement.pending.json").rename(root / "measurement.json")


def measure(args):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("output already exists; measurements are immutable")
    load_inputs(args.witness, args.witness_sha256, PROJECTIONS[args.projection])
    args.cuda_root = args.cuda_root.resolve(strict=True)
    if aot.nvcc_version(args.cuda_root) != "13.0.88":
        raise ValueError("measurement requires the reference NVCC 13.0.88")
    args.output = args.output.absolute()
    if any(p.is_symlink() for p in (args.output, *args.output.parents)):
        raise ValueError("measurement output must not traverse symlinks")
    args.output.mkdir()
    env = os.environ.copy()
    env.update(DG_JIT_CACHE_DIR=str(args.output / "deepgemm-cache"), DG_JIT_USE_NVRTC="0",
               DG_JIT_DEBUG="1", DG_JIT_PRINT_COMPILER_COMMAND="1",
               DG_JIT_NVCC_COMPILER=str(args.cuda_root / "bin/nvcc"))
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", "--projection", args.projection,
               "--tokens", str(args.tokens),
               "--witness", str(args.witness.absolute()), "--witness-sha256", args.witness_sha256,
               "--output", str(args.output)]
    with (args.output / "worker.log").open("xb") as log:
        completed = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    write_new(args.output / "worker.exit", (str(completed.returncode) + "\n").encode())
    if completed.returncode:
        raise ValueError("native worker failed; full log and partial output retained")
    finish(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", choices=tuple(PROJECTIONS), required=True)
    parser.add_argument("--tokens", type=int, default=1, help="actual native rows; 1 preserves the original decode measurement")
    parser.add_argument("--witness", type=Path, required=True)
    parser.add_argument("--witness-sha256", required=True)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cuda-root", type=Path)
    args = parser.parse_args()
    try:
        if not 1 <= args.tokens <= 1024:
            raise ValueError("measurement tokens must be in [1,1024]")
        if not args.check_inputs:
            if args.output is None or (not args.worker and args.cuda_root is None):
                raise ValueError("measurement requires output and cuda-root")
            if args.worker:
                worker(args)
            else:
                measure(args)
            return 0
        projection = PROJECTIONS[args.projection]
        inputs = load_inputs(args.witness, args.witness_sha256, projection)
        print(json.dumps({"projection": projection.name,
                          "tokens": args.tokens,
                          "weight_bytes": len(inputs["weight"]),
                          "input_scale_bytes": projection.input_scale_bytes_for(args.tokens),
                          "cuda_executed": False, "native_numeric_gate_passed": False}, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, MirageError, aot.AotFreezeError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Qwen linear measurement failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Admit two independently generated serving WO-A cubins for a Driver-only probe.

Build-only, fixed M=1 / TP2 boundary. Does not replace the official BF16 Oracle.
The installed wheel is source-hash pinned; it is NOT the older standalone
DeepGEMM checkout used by the GLM experiments.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

REFERENCE_SHA = "c17bd5e59f2a7854f25989386aeba4c5231a4083a7352259d078feec185d63d2"
SOURCE_SHA = "aca4b89cbe2127a4445f7af6e62ae52f01038ba3113b8d392233afc46cb4c1ea"
CUBIN_SHA = "4bf11f8ead3bd70e796259868209183797d66836b4775ae87319131bbf6e202d"
HEADER_SHA = "315fc38d9c23ad0fe29428d5074a21625e08ea4b0c519e6ea09d92062b239f40"
POLICY = aot.LocalSymbolPolicy(10, 1)
OPTIONS = (
    "-std=c++20", "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage", "-I$DEEPGEMM_INCLUDE",
    "-gencode=arch=compute_120f,code=sm_120f",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
)
# Actual installed-provider debug log, including the four-row TMA scale padding.
TMA_LINES = (
    "Making 3D TMA desc: global memory: 4096 1024 4, shared memory: 128 128 1, outer stride: 4096 4194304, swizzle: 128, elem size: 1",
    "Making 3D TMA desc: global memory: 4096 1 4, shared memory: 128 16 1, outer stride: 4096 4096, swizzle: 128, elem size: 1",
    "Making TMA desc: global memory: 1024 32, shared memory: 128 1, outer stride: 1024, swizzle: 0 (base: 0), elem size: 4",
    "Making TMA desc: global memory: 4 32, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4",
    "Making 3D TMA desc: global memory: 1 1024 4, shared memory: 16 128 1, outer stride: 4096 1024, swizzle: 0, elem size: 2",
)
LAYOUTS = {
    "input": ("torch.float8_e4m3fn", [1, 4, 4096], [4096, 4096, 1], 16384),
    "input_scale": ("torch.int32", [1, 4, 8], [1, 32, 4], 512),
    "weight": ("torch.float8_e4m3fn", [4, 1024, 4096], [4194304, 4096, 1], 16777216),
    "weight_scale": ("torch.int32", [4, 1024, 8], [8192, 1, 1024], 131072),
    "serving_output": ("torch.bfloat16", [1, 4, 1024], [4096, 1024, 1], 8192),
}


def regular(path: Path, maximum: int) -> bytes:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink artifact path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= maximum:
            raise ValueError("nonregular/oversized artifact")
        with os.fdopen(fd, "rb", closefd=False) as f:
            value = f.read(maximum + 1)
        if len(value) != info.st_size:
            raise ValueError("artifact extent changed")
        return value
    finally:
        os.close(fd)


def validate_reference(root: Path) -> dict:
    raw = regular(root / "receipt.json", 1024 * 1024)
    if aot.sha256(raw) != REFERENCE_SHA:
        raise ValueError("serving reference identity differs")
    reference = json.loads(raw)
    for rank in (0, 1):
        for name, (dtype, shape, strides, size) in LAYOUTS.items():
            key = f"rank{rank}_{name}"
            row = reference["artifacts"][key]
            if (row["dtype"], row["shape"], row["element_strides"], row["storage_bytes"],
                    row["storage_offset_bytes"]) != (dtype, shape, strides, size, 0):
                raise ValueError("serving physical operand differs: " + key)
            data = regular(root / (key + ".bin"), size)
            if len(data) != size or aot.sha256(data) != row["sha256"]:
                raise ValueError("serving operand identity differs: " + key)
    return reference


def parameter_layout(dump: str) -> list[tuple[int, int, int]]:
    rows = []
    for block in dump.split("Attribute:"):
        if not block.lstrip().startswith("EIATTR_KPARAM_INFO"):
            continue
        row = []
        for field in ("Ordinal", "Offset", "Size"):
            match = re.findall(field + r"\s*:\s*(0x[0-9a-fA-F]+|[0-9]+)", block)
            if len(match) != 1:
                raise ValueError("ambiguous cubin parameter metadata")
            row.append(int(match[0], 0))
        rows.append(tuple(row))
    expected = [(i, i * 8, 8) for i in range(7)]
    expected += [(i, 56 + (i - 7) * 4, 4) for i in range(7, 13)]
    expected += [(i, 128 + (i - 13) * 128, 128) for i in range(13, 18)]
    if sorted(rows) != expected:
        raise ValueError("WO-A native launch ABI differs")
    return expected


def freeze(args) -> None:
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("output must be a new child directory")
    if any(p.is_symlink() for p in (args.output.parent, *args.output.parent.parents)):
        raise ValueError("output parent contains a symlink")
    reference = validate_reference(args.reference)
    cuda = args.cuda_home
    if aot.nvcc_version(cuda) != "13.0.88":
        raise ValueError("pinned compiler differs")
    raw_log = regular(args.debug_log, 4 * 1024 * 1024).decode()
    if (any(line not in raw_log for line in TMA_LINES) or
            "Launch kernel with {48, 1} x 384, shared memory: 95616 bytes, cluster: 1, pdl: 1" not in raw_log or
            "m=1024, n=1, k=4096, num_groups=4" not in raw_log or
            "split_k=1)" not in raw_log):
        raise ValueError("observed provider geometry differs")
    # Reuse the shared exact NVCC command policy; never execute logged shell text.
    debug_sources = list(args.debug_cache.glob("cache/kernel.sm120_fp8_fp4_bmm.*/kernel.cu"))
    if len(debug_sources) != 1 or args.cache.resolve() == args.repeat_cache.resolve():
        raise ValueError("one debug kernel and two distinct generation roots are required")
    debug_source = debug_sources[0]
    commands = re.findall(r"^Running NVCC command: (.*)$", raw_log, re.M)
    if len(commands) != 2:
        raise ValueError("unexpected JIT compilation set")
    invocation = aot.validate_deepgemm_nvcc_command(
        commands[1], cuda, debug_source, debug_source.with_suffix(".cubin"),
        aot.DeepGemmNvccPolicy(OPTIONS))
    include = invocation.include_root
    header = include / "deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
    if aot.sha256(regular(header, 256 * 1024)) != HEADER_SHA:
        raise ValueError("installed vendored DeepGEMM header differs")
    if aot.sha256(regular(debug_source, 4096)) != SOURCE_SHA:
        raise ValueError("debug launch generated source differs")
    normalized, images, sources = [], [], []
    for cache in (args.cache, args.repeat_cache):
        matches = list(cache.glob("cache/kernel.sm120_fp8_fp4_bmm.*/kernel.cu"))
        if len(matches) != 1:
            raise ValueError("expected one WO-A kernel in each independent cache")
        source = regular(matches[0], 4096)
        if aot.sha256(source) != SOURCE_SHA:
            raise ValueError("generated WO-A instantiation differs")
        cubin = matches[0].with_suffix(".cubin")
        binary = regular(cubin, 128 * 1024)
        aot.inspect_single_elf_no_ptx(cuda, cubin)
        aot.verify_canonicalizable_symbols_are_local(cuda, cubin, POLICY)
        canonical, proof = aot.canonicalize_deepgemm_local_symbols(binary, SOURCE_SHA, POLICY)
        if aot.sha256(canonical) != CUBIN_SHA:
            raise ValueError("WO-A executable differs after local-symbol normalization")
        dump = subprocess.check_output([str(cuda / "bin/cuobjdump"), "-elf", str(cubin)], text=True)
        parameters = parameter_layout(dump)
        entries = aot.kernel_entry_symbols(cuda, cubin)
        if len(entries) != 1 or "sm120_fp8_fp4_gemm_1d1d_impl" not in entries[0]:
            raise ValueError("WO-A kernel entry set differs")
        normalized.append(canonical)
        sources.append(source)
        images.append({"raw_cubin_sha256": aot.sha256(binary), "local_symbols": proof})
    if normalized[0] != normalized[1]:
        raise ValueError("independent WO-A compilation is not reproducible")
    staging = Path(tempfile.mkdtemp(prefix=".v4-woa-aot-", dir=args.output.parent))
    (staging / "woa.cubin").write_bytes(normalized[0])
    (staging / "kernel.cu").write_bytes(sources[0])
    licenses = staging / "licenses"
    licenses.mkdir()
    repo = Path(__file__).resolve().parents[3]
    for name in ("LICENSE.deepgemm.txt", "LICENSE.cutlass.txt", "LICENSE.vllm.txt"):
        (licenses / name).write_bytes(regular(repo / "third_party/native-kernels" / name, 32768))
    cutlass = regular(include / "cutlass/cutlass.h", 128 * 1024)
    (licenses / "NOTICE.installed-cutlass.txt").write_bytes(cutlass[:cutlass.index(b"*/") + 2] + b"\n")
    # Record the actually consumed wheel's full native include tree, not a false Git pin.
    headers = {str(p.relative_to(include)): aot.sha256(regular(p, 8 * 1024 * 1024))
               for p in sorted(include.rglob("*")) if p.is_file()}
    (staging / "native-headers.json").write_bytes(aot.canonical_json(headers))
    body = ["#pragma once\n#include <cstddef>\nnamespace woa_frozen {\n",
            f'inline constexpr char entry[] = "{entries[0]}";\n',
            f'inline constexpr char reference_sha[] = "{REFERENCE_SHA}";\n',
            "alignas(16) inline constexpr unsigned char cubin[] = {\n"]
    body += [", ".join(f"0x{x:02x}" for x in normalized[0][i:i+16]) + ",\n"
             for i in range(0, len(normalized[0]), 16)]
    body += ["};\nstruct Artifact { const char* file; std::size_t bytes; const char* sha; };\n",
             "inline constexpr Artifact operands[2][5] = {\n"]
    for rank in (0, 1):
        body.append("{\n")
        for name in LAYOUTS:
            key = f"rank{rank}_{name}"
            row = reference["artifacts"][key]
            body.append(f'{{"{key}.bin", {row["storage_bytes"]}, "{row["sha256"]}"}},\n')
        body.append("},\n")
    body.append("};\n}\n")
    (staging / "woa_aot.hpp").write_text("".join(body))
    result = {"schema_version": 1, "kind": "v4-serving-woa-m1-aot",
              "scope": "prequantized TP2 WO-A only; not full attention or model parity",
              "reference_sha256": REFERENCE_SHA, "provider": reference["upstream"],
              "source_sha256": SOURCE_SHA, "native_header_sha256": HEADER_SHA,
              "native_headers_sha256": aot.file_sha256(staging / "native-headers.json"),
              "nvcc": "13.0.88", "nvcc_options": OPTIONS,
              "cubin_sha256": CUBIN_SHA, "independent_compilations": images,
              "entry": entries[0], "parameters": parameters, "elf_arch": "sm_120",
              "ptx": False, "workspace_bytes": 0, "split_k": 1,
              "grid": [48, 1, 1], "block": [384, 1, 1], "smem_bytes": 95616,
              "pdl": True, "tma_debug_lines": TMA_LINES,
              "debug_log_sha256": aot.sha256(raw_log.encode()),
              "script_sha256": aot.file_sha256(Path(__file__)),
              "shared_helper_sha256": aot.file_sha256(Path(aot.__file__)),
              "artifacts": [aot.artifact_receipt(str(p.relative_to(staging)),
                            str(p.relative_to(staging)), staging)
                            for p in sorted(staging.rglob("*")) if p.is_file()]}
    (staging / "receipt.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    aot.publish_staging_directory(staging, args.output)
    print(json.dumps({"receipt_sha256": aot.file_sha256(args.output / "receipt.json"),
                      "cubin_sha256": CUBIN_SHA}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "repeat_cache", "debug_cache", "debug_log", "reference", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    freeze(p.parse_args())

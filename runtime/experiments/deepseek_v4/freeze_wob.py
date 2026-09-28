"""Offline admit the measured WO-B GEMM and reuse Mirage's packed quantizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

# Same pinned wheel/compiler ABI, file reader and NVCC policy as WO-A; no new
# compiler runner or generic artifact framework is needed for this boundary.
from freeze_woa import aot, regular, OPTIONS, HEADER_SHA, parameter_layout

REFERENCE_SHA = "805f016eb76bd8777ec47a988464c251edd6139dd9c133da2ffc37ad6d47a8c4"
SOURCE_SHA = "875b088e3384b480ee510f2f9a7e4bb6bd17e54d7f6728bc677d966534f29fdc"
CUBIN_SHA = "8ea1d086112f2a70d34e6da44c63edbcfbfb32684ef0c161e3a383a7c077f37a"
QUANT_SHA = "e9fbbe1222d142863434060d04dadae85fb5376324ec4af1487f1e9af07ba393"
LAYOUTS = {
    "input": ("torch.float8_e4m3fn", [1, 4096], [4096, 1], 4096),
    "input_scale": ("torch.int32", [1, 8], [1, 4], 128),
    "weight": ("torch.float8_e4m3fn", [4096, 4096], [4096, 1], 16777216),
    "weight_scale": ("torch.int32", [4096, 8], [1, 4096], 131072),
    "output": ("torch.bfloat16", [1, 4096], [4096, 1], 8192),
    "input_bf16": ("torch.bfloat16", [1, 4096], [4096, 1], 8192),
}
TMA_LINES = (
    "global memory: 4096 4096, shared memory: 64 128, outer stride: 4096, swizzle: 64 (base: 0), elem size: 1",
    "global memory: 4096 1, shared memory: 64 16, outer stride: 4096, swizzle: 64 (base: 0), elem size: 1",
    "global memory: 4096 8, shared memory: 128 1, outer stride: 4096, swizzle: 0 (base: 0), elem size: 4",
    "global memory: 4 8, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4",
    "global memory: 4096 4096, shared memory: 16 128, outer stride: 4096, swizzle: 0 (base: 0), elem size: 2",
)


def validate_reference(root: Path) -> dict:
    data = regular(root / "receipt.json", 1024 * 1024)
    if aot.sha256(data) != REFERENCE_SHA:
        raise ValueError("WO-B measured reference differs")
    ref = json.loads(data)
    for rank in (0, 1):
        for name, (dtype, shape, strides, size) in LAYOUTS.items():
            key = f"rank{rank}_{name}"
            row = ref["artifacts"][key]
            if (row["dtype"], row["shape"], row["element_strides"], row["storage_bytes"],
                    row["storage_offset_bytes"]) != (dtype, shape, strides, size, 0):
                raise ValueError("WO-B physical operand differs: " + key)
            payload = regular(root / (key + ".bin"), size)
            if len(payload) != size or aot.sha256(payload) != row["sha256"]:
                raise ValueError("WO-B operand identity differs: " + key)
    return ref


def freeze(args) -> None:
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("output must be a new child directory")
    if any(p.is_symlink() for p in (args.output.parent, *args.output.parent.parents)):
        raise ValueError("output parent contains a symlink")
    if args.cache.resolve() == args.repeat_cache.resolve():
        raise ValueError("independent caches required")
    ref = validate_reference(args.reference)
    if ref != validate_reference(args.repeat_reference):
        raise ValueError("independent reference differs")
    cuda = args.cuda_home
    if aot.nvcc_version(cuda) != "13.0.88":
        raise ValueError("compiler differs")
    log = regular(args.debug_log, 4 * 1024 * 1024).decode()
    if (any(line not in log for line in TMA_LINES) or
            "m=4096, n=1, k=4096, num_groups=1" not in log or "split_k=1)" not in log or
            "Launch kernel with {48, 1} x 384, shared memory: 98816 bytes, cluster: 1, pdl: 1" not in log):
        raise ValueError("WO-B observed launch differs")
    policy = aot.LocalSymbolPolicy(10, 1)
    images, proofs = [], []
    for cache in (args.cache, args.repeat_cache):
        sources = list(cache.glob("cache/kernel.sm120_fp8_fp4_gemm_1d1d.*/kernel.cu"))
        if len(sources) != 1 or aot.sha256(regular(sources[0], 4096)) != SOURCE_SHA:
            raise ValueError("WO-B generated specialization differs")
        cubin = sources[0].with_suffix(".cubin")
        aot.inspect_single_elf_no_ptx(cuda, cubin)
        aot.verify_canonicalizable_symbols_are_local(cuda, cubin, policy)
        binary, proof = aot.canonicalize_deepgemm_local_symbols(
            regular(cubin, 256 * 1024), SOURCE_SHA, policy)
        if aot.sha256(binary) != CUBIN_SHA:
            raise ValueError("WO-B compiled executable differs")
        entries = aot.kernel_entry_symbols(cuda, cubin)
        if len(entries) != 1 or "sm120_fp8_fp4_gemm_1d1d_impl" not in entries[0]:
            raise ValueError("WO-B entry set differs")
        parameters = parameter_layout(subprocess.check_output(
            [str(cuda / "bin/cuobjdump"), "-elf", str(cubin)], text=True))
        images.append(binary)
        proofs.append({"raw_sha256": aot.file_sha256(cubin), "local_symbols": proof})
    if images[0] != images[1]:
        raise ValueError("WO-B independent compilation differs")
    commands = re.findall(r"^Running NVCC command: (.*)$", log, re.M)
    if len(commands) != 2:
        raise ValueError("unexpected compilation set")
    source = next(args.cache.glob("cache/kernel.sm120_fp8_fp4_gemm_1d1d.*/kernel.cu"))
    invocation = aot.validate_deepgemm_nvcc_command(commands[1], cuda, source,
        source.with_suffix(".cubin"), aot.DeepGemmNvccPolicy(OPTIONS))
    if aot.file_sha256(invocation.include_root / "deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh") != HEADER_SHA:
        raise ValueError("consumed native header differs")
    repo = Path(__file__).resolve().parents[3]
    quant = repo / "runtime/backends/qwen3_moe_resident/linear/cuda/quant_m1.cu"
    if aot.sha256(regular(quant, 32768)) != QUANT_SHA:
        raise ValueError("existing Mirage quantizer changed")
    stage = Path(tempfile.mkdtemp(prefix=".v4-wob-aot-", dir=args.output.parent))
    quant_images = []
    for repeat in range(2):
        with tempfile.TemporaryDirectory(prefix=".wob-quant-", dir=args.output.parent) as scratch:
            output = Path(scratch) / "quant.cubin"
            subprocess.run([str(cuda / "bin/nvcc"), str(quant), "-cubin", "-o", str(output),
                            "--std=c++20", "-O3", "-arch=sm_120"], check=True)
            aot.inspect_single_elf_no_ptx(cuda, output)
            quant_entries = aot.kernel_entry_symbols(cuda, output)
            expected = tuple(sorted("mirage_qwen_quantize_" + name for name in
                ("2048_m1", "4096_m1", "2048_rows", "4096_rows")))
            if tuple(sorted(quant_entries)) != expected:
                raise ValueError("existing quantizer entry set differs")
            quant_images.append(regular(output, 256 * 1024))
    if quant_images[0] != quant_images[1]:
        raise ValueError("independent quant compilation differs")
    (stage / "wob.cubin").write_bytes(images[0])
    (stage / "kernel.cu").write_bytes(regular(source, 4096))
    (stage / "quant.cubin").write_bytes(quant_images[0])
    licenses = stage / "licenses"
    licenses.mkdir()
    for name in ("LICENSE.deepgemm.txt", "LICENSE.cutlass.txt", "LICENSE.vllm.txt"):
        (licenses / name).write_bytes(regular(repo / "third_party/native-kernels" / name, 32768))
    prior = repo / "reports/deepseek-v4-0731-vllm-parity-20260927/woa-native/aot"
    for name in ("native-headers.json", "licenses/NOTICE.installed-cutlass.txt"):
        (stage / name).write_bytes(regular(prior / name, 2 * 1024 * 1024))
    header = ["#pragma once\n#include <cstddef>\nnamespace wob_frozen {\n",
              f'inline constexpr char entry[]="{entries[0]}";\n',
              'inline constexpr char quant_entry[]="mirage_qwen_quantize_4096_m1";\n']
    for name, binary in (("cubin", images[0]), ("quant_cubin", quant_images[0])):
        header.append(f"alignas(16) inline constexpr unsigned char {name}[]={{\n")
        header.extend(",".join(str(b) for b in binary[i:i+24]) + ",\n" for i in range(0, len(binary), 24))
        header.append("};\n")
    header += ["struct Artifact {const char* file;std::size_t bytes;const char* sha;};\n",
               "inline constexpr Artifact operands[2][6]={\n"]
    for rank in (0, 1):
        header.append("{\n")
        for name in LAYOUTS:
            key = f"rank{rank}_{name}"
            row = ref["artifacts"][key]
            header.append(f'{{"{key}.bin",{row["storage_bytes"]},"{row["sha256"]}"}},\n')
        header.append("},\n")
    header.append("};\n}\n")
    (stage / "wob_aot.hpp").write_text("".join(header))
    receipt = {"schema_version": 1, "kind": "v4-serving-wob-m1-aot", "reference_sha256": REFERENCE_SHA,
        "source_sha256": SOURCE_SHA, "cubin_sha256": CUBIN_SHA, "upstream": ref["upstream"],
        "parameters": parameters, "entry": entries[0], "grid": [48,1,1], "block": [384,1,1],
        "smem_bytes": 98816, "pdl": True, "split_k": 1,
        "workspace_bytes": 0, "workspace_status": "candidate; requires Driver numerical execution",
        "input_scale_bytes": 128, "tma_debug_lines": TMA_LINES,
        "independent_compilations": proofs, "nvcc": "13.0.88", "nvcc_options": OPTIONS,
        "quant_source": str(quant.relative_to(repo)), "quant_source_sha256": QUANT_SHA,
        "quant_cubin_sha256": aot.sha256(quant_images[0]), "quant_entries": sorted(quant_entries),
        "quant_grid": [8,1,1], "quant_block": [128,1,1], "quant_dynamic_smem_bytes": 0,
        "script_sha256": aot.file_sha256(Path(__file__)),
        "shared_helper_sha256": aot.file_sha256(Path(aot.__file__)),
        "debug_log_sha256": aot.sha256(log.encode()),
        "artifacts": [aot.artifact_receipt(str(p.relative_to(stage)), str(p.relative_to(stage)), stage)
                      for p in sorted(stage.rglob("*")) if p.is_file()]}
    (stage / "receipt.json").write_bytes(aot.canonical_json(receipt) + b"\n")
    aot.publish_staging_directory(stage, args.output)
    print(json.dumps({"receipt_sha256": aot.file_sha256(args.output / "receipt.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "repeat_cache", "reference", "repeat_reference", "debug_log", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cuda-home", type=Path, default=Path("/usr/local/cuda"))
    freeze(parser.parse_args())

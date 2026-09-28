"""Admit the one actual grouped capture, then embed its unchanged cubins.

Build-only: independent-Block TMA dimensions are derived explicitly here. This
does not modify weight bytes, generated kernel source or the original cubin.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import measure as prep
import oracle

GLUE_SOURCE_SHA = "819fb679d088e62b191e030620312298e0ff30fe522598c125ba859f315b1d5b"
BATCH_SOURCE_SHA = "97f9b698e2aa129ad52e73ba0cd916b4b3b86529197ce6346e988a3faff27a4e"
ENTRIES = ("mirage_qwen_routed_quantize", "mirage_qwen_routed_reduce", "mirage_qwen_routed_swiglu")
BATCH_ENTRIES = tuple("mirage_qwen_routed_batch_" + name for name in ("gather", "quantize", "reduce", "scatter", "swiglu"))
TMA = re.compile(r"Making TMA desc: global memory: (\d+) (\d+), shared memory: (\d+) (\d+), "
                 r"outer stride: (\d+), swizzle: (\d+) \(base: (\d+)\), elem size: (\d+), pointer: (\d+)")
require = oracle.require


def relative(root, name):
    require(isinstance(name, str) and name and not name.startswith("/") and
            all(p not in ("", ".", "..") for p in name.split("/")), "unsafe capture artifact path")
    return root / name


def capture(path, expected_sha):
    raw = prep.regular(path, 2 * 1024 * 1024)
    require(prep.sha(raw) == expected_sha, "Oracle SHA differs")
    r = json.loads(raw)
    require(r["kind"] == "qwen3-routed-private-grouped-capture" and r["schema_version"] == 1 and
            r["model_revision"] == prep.REVISION and r["source_hashes"] == oracle.PINS and
            r["deepgemm_extension_sha256"] == oracle.DG_SHA, "original reference identity differs")
    require(r["m_sum"] == 512 and r["local_rows"] == 64 and r["alignment_used"] == 64 and
            r["route_order"] == list(prep.ROUTES) and
            r["inverse_permutation"] == [448, 0, 320, 128, 384, 64, 256, 192] and
            r["native_finalizer_matches_blocks"] == 8 and r["cuda_synchronized"] is True and
            r["original_grouped_reference"] is True, "actual grouped permutation/finish differs")
    root = path.parent
    require(prep.regular(root / "worker.exit", 32).decode().strip() == "0", "reference worker did not exit zero")
    log = prep.regular(root / "worker.log", 32 * 1024 * 1024)
    require(prep.sha(log) == r["worker_log_sha256"], "reference log changed")
    for key, prefix in (("actual_tma_lines", "Making TMA desc:"),
                        ("actual_launch_lines", "Launch kernel with"),
                        ("nvcc_commands", "Running NVCC command:")):
        require(r[key] == [s for s in log.decode().splitlines() if s.startswith(prefix)], "capture/log differs")
    worker = json.loads(prep.regular(root / "worker/worker.json", 2 * 1024 * 1024))
    require(all(r[key] == value for key, value in worker.items()), "root changed original worker fields")
    artifacts = {}
    for name, item in r["artifacts"].items():
        payload = prep.regular(relative(root / "worker", name), 1024 * 1024)
        require(item == {"file": name, "bytes": len(payload), "sha256": prep.sha(payload)}, "original numeric artifact changed")
        artifacts[name] = payload
    sizes = {"input.fp8.raw": 2048, "input-scale.f32.raw": 64, "gate-up-rows.bf16.raw": 24576,
             "activation-rows.fp8.raw": 6144, "activation-scale-rows.i32.raw": 64,
             "route-rows.bf16.raw": 32768, "expected.bf16.raw": 4096,
             "m-indices.i32.raw": 2048, "inverse.i32.raw": 32}
    require({n: len(v) for n, v in artifacts.items()} == sizes, "numeric artifact coverage differs")
    require(set(r["gemms"]) == {"w13", "w2"} and len(r["actual_tma_lines"]) == 10, "grouped kernel/map coverage differs")
    require(r["actual_launch_lines"][-2:] == [
        "Launch kernel with {48, 1} x 384, shared memory: 92672 bytes, cluster: 1, pdl: 0, stream: 0"] * 2,
        "original grouped launch differs")
    results = []
    for g, (name, n, k, packs) in enumerate((("w13", 1536, 2048, 4), ("w2", 2048, 768, 2))):
        entry = r["gemms"][name]
        source = prep.regular(relative(root, entry["source"]), 1024 * 1024)
        cubin = prep.regular(relative(root, entry["cubin"]), 8 * 1024 * 1024)
        require(prep.sha(source) == entry["source_sha256"] and prep.sha(cubin) == entry["cubin_sha256"] and
                len(cubin) == entry["cubin_bytes"] and entry["binary"] == {"elf_arch": "sm_120", "embedded_ptx": False},
                "original grouped source/cubin changed")
        fields = ["0", str(n), str(k), "128", "128", "128", "64", "128", "128", "128", "128", "128",
                  "3", "128", "256", "48", "GemmType::MGroupedContiguous", "false", "cutlass::bfloat16_t",
                  "epilogue::transform::EpilogueIdentity", "false", "false", "false", "true", "false", "64", "1"]
        found = re.findall(r"sm120_fp8_fp4_gemm_1d1d_impl\s*<([^>]+)>", source.decode(), re.S)
        require(len(found) == 1 and [x.strip() for x in found[0].split(",")] == fields == entry["template"],
                "grouped specialization changed")
        require(re.fullmatch(r"[A-Za-z0-9_]+", entry["entry"]) is not None, "unsafe kernel entry")
        expected_maps = [
            (k, 512, 128, 64, k, 128, 0, 1),
            (k, n*128, 128, 128, k, 128, 0, 1),
            (512, packs, 64, 1, 512, 0, 0, 4),
            (n, 128*packs, 128, 1, n, 0, 0, 4),
            (n, 512, 64, 64, n, 128, 0, 2),
        ]
        recipes = []
        for i, wanted in enumerate(expected_maps):
            match = TMA.fullmatch(r["actual_tma_lines"][g*5+i])
            require(match is not None and tuple(map(int, match.groups()[:8])) == wanted and int(match[9]) > 0,
                    "actual grouped TMA map differs")
            width, height, bx, by, stride, swizzle, _, element = wanted
            # Only physical dimensions/stride change for a single borrowed
            # Block at local group0. Tile/swizzle/types/source/math stay exact.
            dims = ((k, 64), (k, n), (64, packs), (n, packs), (n, 64))[i]
            outer = 64 if i == 2 else stride
            recipes.append((dims, (bx, by), outer*element, element, swizzle))
        results.append((name, entry, cubin, recipes))
    return r, artifacts, results


def array(name, raw):
    lines = [", ".join(f"0x{x:02x}" for x in raw[i:i+16]) for i in range(0, len(raw), 16)]
    return f"alignas(16) inline constexpr unsigned char {name}[] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("oracle", "glue-cubin", "cuda-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--oracle-sha256", required=True)
    parser.add_argument("--batch-glue-cubin", type=Path)
    args = parser.parse_args()
    try:
        record, _, results = capture(args.oracle, args.oracle_sha256)
        cuda = args.cuda_root.resolve(strict=True)
        require(oracle.aot.nvcc_version(cuda) == "13.0.88", "CUDA build compiler differs")
        for _, item, _, _ in results:
            binary = relative(args.oracle.parent, item["cubin"])
            require(oracle.aot.inspect_single_elf_no_ptx(cuda, binary) == item["binary"] and
                    oracle.aot.kernel_entry_symbols(cuda, binary) == (item["entry"],), "actual grouped ELF/entry differs")
        glue = prep.regular(args.glue_cubin, 8 * 1024 * 1024)
        source = Path(__file__).resolve().parents[1] / "cuda/glue.cu"
        require(prep.sha(prep.regular(source, 64 * 1024)) == GLUE_SOURCE_SHA, "reviewed glue source differs")
        oracle.aot.inspect_single_elf_no_ptx(cuda, args.glue_cubin)
        require(tuple(sorted(oracle.aot.kernel_entry_symbols(cuda, args.glue_cubin))) == ENTRIES,
                "glue cubin must contain exactly the three reviewed entries")
        require(args.batch_glue_cubin is not None, "batch build must provide its own bounded glue cubin")
        batch = prep.regular(args.batch_glue_cubin, 8 * 1024 * 1024)
        source = Path(__file__).resolve().parents[1] / "cuda/batch_glue.cu"
        require(prep.sha(prep.regular(source, 64 * 1024)) == BATCH_SOURCE_SHA, "reviewed batch source differs")
        oracle.aot.inspect_single_elf_no_ptx(cuda, args.batch_glue_cubin)
        require(tuple(sorted(oracle.aot.kernel_entry_symbols(cuda, args.batch_glue_cubin))) == BATCH_ENTRIES,
                "batch cubin must contain exactly its five reviewed entries")
        output = '#pragma once\n#include "artifact_contract.hpp"\n'
        output += 'namespace mirage::backends::qwen3_moe_resident::routed_embedded {\n'
        output += f'inline constexpr const char* oracle_sha256="{args.oracle_sha256}";\n'
        output += f'inline constexpr std::size_t local_rows={record["local_rows"]};\n'
        for name, item, binary, recipes in results:
            output += array(name + "_cubin", binary)
            text = ["{{" + ",".join(map(str, dims)) + "},{" + ",".join(map(str, box)) + "}," +
                    ",".join(map(str, (stride, element, swizzle))) + "}"
                    for dims, box, stride, element, swizzle in recipes]
            output += f'inline constexpr GemmArtifact {name}{{{name}_cubin,"{item["entry"]}",'
            output += f'{item["template"][1]},{item["template"][2]},92672,{{{{' + ",".join(text) + '}}};\n'
        output += array("glue_cubin", glue) + array("batch_glue_cubin", batch) + '}\n'
        payload = output.encode()
        require(not any(p.is_symlink() for p in (args.output, *args.output.parents)), "output traverses a symlink")
        if args.output.exists():
            require(prep.regular(args.output, 8 * 1024 * 1024) == payload, "refusing to replace different generated header")
        else:
            pending = args.output.with_suffix(".pending.hpp")
            prep.write(pending, payload)
            pending.rename(args.output)
        print(json.dumps({"header_sha256": prep.sha(payload), "glue_cubin_sha256": prep.sha(glue),
                          "glue_source_sha256": GLUE_SOURCE_SHA, "local_rows": record["local_rows"],
                          "batch_glue_source_sha256": BATCH_SOURCE_SHA, "batch_glue_cubin_sha256": prep.sha(batch),
                          "workspace_bytes": 2475776, "batch_workspace_bytes": 45920256,
                          "native_numeric_gate_passed": False}, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, prep.MirageError, oracle.aot.AotFreezeError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Qwen routed embed rejected: {error}\n")


if __name__ == "__main__":
    main()

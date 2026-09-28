"""Freeze the GLM independent-Block grouped CUDA candidate.

Build-only: Python/vLLM are not part of the produced online data plane.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

import overlay

sys.path.insert(0, str(overlay.HERE.parent / "tools"))
import fixed_routed_m1_oracle as direct
sys.path.insert(0, str(overlay.HERE.parents[1] / "tools"))
import aot_freeze_support as aot

require = overlay.require
GLUE_ENTRIES = (
    "mirage_glm_indirect_quantize",
    "mirage_glm_indirect_reduce",
    "mirage_glm_indirect_swiglu",
)
GEMM_OPTIONS = (
    "-std=c++20", "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage",
    "-gencode=arch=compute_120f,code=sm_120f",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda",
)
REFERENCE_GEMMS = {
    "w13": {
        "source_sha256": "afd3c7396c48a8366da6fb8e6806ee6ee8c98d81b52c3d16fef7cb591aca8bc2",
        "cubin_bytes": 40824,
        "template": [
            "0", "4096", "6144", "128", "128", "256", "64", "128", "128",
            "128", "128", "128", "3", "128", "256", "48",
            "GemmType::MGroupedContiguous", "false", "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity", "false", "false", "false",
            "true", "false", "64", "1",
        ],
    },
    "w2": {
        "source_sha256": "488f465a794406a6d43a8e3cb4e8458fe55a19c23a66a41600978ad55b429734",
        "cubin_bytes": 40848,
        "template": [
            "0", "6144", "2048", "128", "128", "256", "64", "128", "128",
            "128", "128", "128", "3", "128", "256", "48",
            "GemmType::MGroupedContiguous", "false", "cutlass::bfloat16_t",
            "epilogue::transform::EpilogueIdentity", "false", "false", "false",
            "true", "false", "64", "1",
        ],
    },
}


def run(argv: list[object], log: Path) -> dict[str, object]:
    with log.open("xb") as stream:
        result = subprocess.run(
            [str(value) for value in argv], stdout=stream,
            stderr=subprocess.STDOUT, timeout=240, check=False
        )
        stream.flush()
        os.fsync(stream.fileno())
    require(result.returncode == 0, f"command failed exit{result.returncode}: {log}")
    return {
        "argv": [str(value) for value in argv],
        "exit_code": result.returncode,
        "log": log.name,
        "log_sha256": overlay.digest(overlay.regular(log, 16 * 1024 * 1024)),
    }


def dependency_paths(path: Path) -> list[Path]:
    text = overlay.regular(path, 4 * 1024 * 1024).decode().replace("\\\n", " ")
    require(":" in text, "NVCC did not emit a dependency target")
    result = [Path(name).resolve(strict=True) for name in shlex.split(text.split(":", 1)[1])]
    require(result, "NVCC dependency list is empty")
    return result


def parameters(elf_dump: str) -> list[dict[str, int]]:
    result = []
    number = r"(0x[0-9a-fA-F]+|[0-9]+)"
    for block in elf_dump.split("Attribute:"):
        if not block.lstrip().startswith("EIATTR_KPARAM_INFO"):
            continue
        values = []
        for name in ("Ordinal", "Offset", "Size"):
            found = re.findall(name + r"\s*:\s*" + number, block)
            require(len(found) == 1, "unrecognized actual CUDA parameter metadata")
            values.append(int(found[0], 0))
        result.append(dict(zip(("ordinal", "offset", "bytes"), values)))
    result.sort(key=lambda value: value["ordinal"])
    sizes = [8] * 7 + [4] * 6 + [128, 2048, 128, 128]
    require(
        [value["ordinal"] for value in result] == list(range(17))
        and [value["bytes"] for value in result] == sizes,
        "actual grouped GEMM parameter sizes differ",
    )
    end = 0
    for value, size in zip(result, sizes):
        alignment = 128 if value["ordinal"] >= 13 else size
        require(value["offset"] >= end and value["offset"] % alignment == 0,
                "actual parameter packing overlaps or is misaligned")
        end = value["offset"] + size
    require(end <= 4096, "actual parameter footprint exceeds 4 KiB")
    return result


def array(name: str, raw: bytes) -> str:
    lines = [", ".join(f"0x{value:02x}" for value in raw[index:index + 16])
             for index in range(0, len(raw), 16)]
    return f"alignas(16) inline constexpr unsigned char {name}[] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def capture(path: Path, expected_sha256: str) -> dict[str, object]:
    raw = overlay.regular(path, 2 * 1024 * 1024)
    require(overlay.digest(raw) == expected_sha256, "grouped reference capture SHA differs")
    value = json.loads(raw)
    require(
        value["schema_version"] == 1
        and value["kind"] == "glm53-routed-grouped-reference-capture"
        and value["status"] == "pass"
        and value["target"]
        == {
            "model_id": direct.MODEL_ID,
            "revision": direct.MODEL_REVISION,
            "target_sm": direct.TARGET_SM,
        }
        and value["reference"]["vllm_revision"] == direct.VLLM_REVISION
        and value["reference"]["deepgemm_revision"] == direct.DEEPGEMM_REVISION
        and value["geometry"]
        == {
            "global_experts": 256,
            "active_experts": 8,
            "top_k": 8,
            "m_sum": 512,
            "alignment": 64,
            "inverse": [0, 64, 128, 192, 256, 320, 384, 448],
            "indices_sha256": value["geometry"]["indices_sha256"],
        }
        and value["numeric"]
        == {
            "all_route_outputs_bit_exact": True,
            "final_output_bit_exact": True,
            "last_route_intermediates_bit_exact": True,
        }
        and value["online_candidate_built"] is False,
        "grouped reference identity/geometry/numeric gate differs",
    )
    require(set(value["gemms"]) == set(REFERENCE_GEMMS), "grouped reference GEMM set differs")
    for name, wanted in REFERENCE_GEMMS.items():
        got = value["gemms"][name]
        require(
            got["source_sha256"] == wanted["source_sha256"]
            and got["cubin_bytes"] == wanted["cubin_bytes"]
            and isinstance(got["cubin_sha256"], str)
            and len(got["cubin_sha256"]) == 64
            and got["template"] == wanted["template"]
            and got["binary"] == {"elf_arch": "sm_120", "embedded_ptx": False},
            f"grouped reference {name} differs",
        )
    names = {item["file"] for item in value["artifacts"]}
    require(
        {
            "grouped-gate-up.bf16.raw",
            "grouped-activation.fp8.raw",
            "grouped-route-outputs.bf16.raw",
            "grouped-output.bf16.raw",
        }
        <= names,
        "grouped reference artifacts are incomplete",
    )
    return value


def tma(role: str) -> list[tuple[tuple[int, int], tuple[int, int], int, int, int]]:
    if role == "w13":
        return [
            ((6144, 512), (128, 64), 6144, 1, 128),
            ((6144, 4096), (128, 128), 6144, 1, 128),
            ((512, 12), (64, 1), 2048, 4, 0),
            ((4096, 12), (128, 1), 16384, 4, 0),
            ((4096, 512), (64, 64), 8192, 2, 128),
        ]
    require(role == "w2", "unknown grouped projection")
    return [
        ((2048, 512), (128, 64), 2048, 1, 128),
        ((2048, 6144), (128, 128), 2048, 1, 128),
        ((512, 4), (64, 1), 2048, 4, 0),
        ((6144, 4), (128, 1), 24576, 4, 0),
        ((6144, 512), (64, 64), 12288, 2, 128),
    ]


def recipe(value: tuple[tuple[int, int], tuple[int, int], int, int, int]) -> str:
    dimensions, box, stride, element, swizzle = value
    return "{{" + ",".join(map(str, dimensions)) + "},{" + ",".join(map(str, box)) + "}," + ",".join(map(str, (stride, element, swizzle))) + "}"


def build(args: argparse.Namespace) -> dict[str, object]:
    reference = capture(args.capture, args.capture_sha256)
    deep = args.deepgemm_include.resolve(strict=True)
    source = deep / "deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
    candidate, admission, patch = overlay.transform(overlay.regular(source))
    pins = {
        source: overlay.SOURCE_SHA,
        deep / "deep_gemm/scheduler/gemm.cuh": overlay.SCHEDULER_SHA,
        deep / "deep_gemm/common/tma_copy.cuh": overlay.TMA_COPY_SHA,
    }
    for path, sha in pins.items():
        require(overlay.digest(overlay.regular(path)) == sha, "native dependency differs: " + str(path))
    glue = overlay.regular(overlay.HERE / "glue.cu")
    cuda = args.cuda_root.resolve(strict=True)
    require(aot.nvcc_version(cuda) == "13.0.88", "CUDA compiler differs")
    includes = [deep]
    if args.cutlass_include is not None:
        includes.append(args.cutlass_include.resolve(strict=True))
    require(
        any((root / "cutlass/arch/barrier.h").is_file() and
            (root / "cute/arch/copy_sm90_tma.hpp").is_file() for root in includes),
        "CUTLASS/CUTE include root is missing",
    )
    output = args.output.absolute()
    require(not output.exists() and output.parent.is_dir() and
            not any(path.is_symlink() for path in (output, *output.parents)),
            "output exists/traverses symlink or parent is missing")
    stage = Path(tempfile.mkdtemp(prefix="mirage-glm-indirect-stage.", dir=output.parent)).resolve()
    for name in ("include", "sources", "binaries", "logs", "licenses"):
        (stage / name).mkdir()
    overlay.write_new(stage / "include/mirage_sm120_indirect_fp8_gemm.cuh", candidate)
    overlay.write_new(stage / "overlay.diff", patch)
    overlay.write_new(stage / "sources/glue.cu", glue)
    overlay.write_new(stage / "artifact_contract.hpp",
                      overlay.regular(overlay.HERE / "artifact_contract.hpp", 65536))
    for name in ("LICENSE.deepgemm.txt", "LICENSE.vllm.txt", "LICENSE.cutlass.txt"):
        overlay.write_new(stage / "licenses" / name,
                          overlay.regular(overlay.REPO / "third_party/native-kernels" / name, 65536))

    compiled: list[tuple[str, Path, list[str]]] = []
    for name in ("w13", "w2"):
        source_text = (
            "#include <mirage_sm120_indirect_fp8_gemm.cuh>\n"
            "using namespace deep_gemm;\n"
            "static void __instantiate_kernel() {\n"
            "  auto ptr = reinterpret_cast<void*>(&mirage_sm120_indirect_fp8_gemm<\n    "
            + ", ".join(reference["gemms"][name]["template"])
            + ">);\n}\n"
        )
        path = stage / "sources" / f"{name}.cu"
        overlay.write_new(path, source_text.encode())
        compiled.append((name, path, list(GEMM_OPTIONS)))
    compiled.append(("glue", stage / "sources/glue.cu", ["--std=c++20", "-O3", "-arch=sm_120"]))

    commands: list[dict[str, object]] = []
    compiler_seeds: dict[str, dict[str, object]] = {}
    dependency_receipts: dict[str, dict[str, object]] = {}
    products: dict[str, dict[str, object]] = {}
    for name, source_path, options in compiled:
        seed_inputs = {
            "role": name,
            "source_sha256": overlay.digest(overlay.regular(source_path)),
            "overlay_sha256": admission["overlay_sha256"],
        }
        seed_digest = overlay.digest(aot.canonical_json(seed_inputs))
        seed = "0x" + seed_digest[:8]
        require(all(item["seed"] != seed for item in compiler_seeds.values()),
                "translation-unit random seeds collide")
        compiler_seeds[name] = {
            "inputs": seed_inputs,
            "derivation_sha256": seed_digest,
            "seed": seed,
            "derivation": "first32bits(SHA256(canonical_json(inputs))) as numeric hex",
        }
        primary = stage / "binaries" / f"{name}.cubin"
        repeat = stage / "binaries" / f"{name}.repeat.cubin"
        for suffix, destination in (("", primary), ("-repeat", repeat)):
            dep = stage / "logs" / f"{name}{suffix}.d"
            argv = [
                cuda / "bin/nvcc", source_path, "-cubin", "-o", destination,
                *options, "--frandom-seed=" + seed, "-I" + str(stage / "include"),
                *["-I" + str(root) for root in includes], "-MD", "-MF", dep, "-v",
            ]
            commands.append(run(argv, stage / "logs" / f"{name}{suffix}-nvcc.log"))
            for dependency in dependency_paths(dep):
                raw = overlay.regular(dependency, 32 * 1024 * 1024)
                dependency_receipts[str(dependency)] = {
                    "bytes": len(raw), "sha256": overlay.digest(raw)
                }
        primary_raw = overlay.regular(primary)
        repeat_raw = overlay.regular(repeat)
        require(primary_raw == repeat_raw, f"independent {name} compiles differ")
        binary = aot.inspect_single_elf_no_ptx(cuda, primary)
        entries = aot.kernel_entry_symbols(cuda, primary)
        if name == "glue":
            require(tuple(sorted(entries)) == GLUE_ENTRIES, "GLM grouped glue entries differ")
            actual_parameters = None
        else:
            require(len(entries) == 1 and "mirage_sm120_indirect_fp8_gemm" in entries[0],
                    "private grouped GEMM entry differs")
            elf = stage / "logs" / f"{name}.elf.txt"
            commands.append(run([cuda / "bin/cuobjdump", "-elf", primary], elf))
            actual_parameters = parameters(
                overlay.regular(elf, 16 * 1024 * 1024).decode()
            )
        sass = stage / "logs" / f"{name}.sass.txt"
        commands.append(run([cuda / "bin/cuobjdump", "-sass", primary], sass))
        require(overlay.regular(sass, 16 * 1024 * 1024), "actual SASS is empty")
        products[name] = {
            "entry": entries if name == "glue" else entries[0],
            "binary": binary,
            "actual_parameters": actual_parameters,
            "cubin": str(primary.relative_to(stage)),
            "cubin_bytes": len(primary_raw),
            "cubin_sha256": overlay.digest(primary_raw),
            "repeat_cubin_sha256": overlay.digest(repeat_raw),
            "source": str(source_path.relative_to(stage)),
            "source_sha256": overlay.digest(overlay.regular(source_path)),
        }

    header = (
        "#pragma once\n"
        "#include \"artifact_contract.hpp\"\n"
        "namespace mirage::backends::deepgemm_aot::routed::indirect::embedded {\n"
    )
    for name in ("w13", "w2"):
        raw = overlay.regular(stage / products[name]["cubin"])
        header += array(name + "_cubin", raw)
        n, k = map(int, reference["gemms"][name]["template"][1:3])
        maps = ",".join(recipe(value) for value in tma(name))
        header += (
            f'inline constexpr GemmArtifact {name}{{{name}_cubin,sizeof({name}_cubin),'
            f'"{products[name]["entry"]}",{n},{k},92672,{{{{{maps}}}}}}};\n'
        )
    header += array("glue_cubin", overlay.regular(stage / products["glue"]["cubin"]))
    header += (
        'inline constexpr const char* quantize_entry="mirage_glm_indirect_quantize";\n'
        'inline constexpr const char* swiglu_entry="mirage_glm_indirect_swiglu";\n'
        'inline constexpr const char* reduce_entry="mirage_glm_indirect_reduce";\n'
        '}  // namespace mirage::backends::deepgemm_aot::routed::indirect::embedded\n'
    )
    overlay.write_new(stage / "glm_indirect_artifacts.hpp", header.encode())

    tool_paths = [Path(__file__).resolve(), overlay.HERE / "overlay.py", overlay.HERE / "glue.cu",
                  overlay.HERE / "artifact_contract.hpp"]
    tool_sources = {str(path): overlay.digest(overlay.regular(path)) for path in tool_paths}
    for path, row in dependency_receipts.items():
        raw = overlay.regular(Path(path), 32 * 1024 * 1024)
        require(row == {"bytes": len(raw), "sha256": overlay.digest(raw)},
                "compile dependency changed: " + path)
    for path, sha in pins.items():
        require(overlay.digest(overlay.regular(path)) == sha, "pinned native source changed")
    artifacts = {}
    for path in sorted(stage.rglob("*")):
        if path.is_file():
            raw = overlay.regular(path, 32 * 1024 * 1024)
            artifacts[str(path.relative_to(stage))] = {"bytes": len(raw), "sha256": overlay.digest(raw)}
    receipt = {
        "schema_version": 1,
        "kind": "glm53-private-independent-block-grouped-build",
        "target": {"model_id": direct.MODEL_ID, "revision": direct.MODEL_REVISION,
                   "target_sm": direct.TARGET_SM},
        "capture_sha256": args.capture_sha256,
        "capture_package": reference["package"],
        "source_admission": admission,
        "products": products,
        "commands": commands,
        "compiler_seeds": compiler_seeds,
        "dependencies": dependency_receipts,
        "tool_sources": tool_sources,
        "artifacts": artifacts,
        "header": "glm_indirect_artifacts.hpp",
        "header_sha256": overlay.digest(header.encode()),
        "workspace_bytes": 8_423_424,
        "public_plugin_abi_changed": False,
        "cuda_context_created": False,
        "native_numeric_passed": False,
        "complete_model_passed": False,
    }
    payload = aot.canonical_json(receipt) + b"\n"
    overlay.write_new(stage / "receipt.json", payload)
    aot.publish_staging_directory(stage, output)
    return {
        "output": str(output),
        "receipt_sha256": overlay.digest(payload),
        "header_sha256": overlay.digest(header.encode()),
        "native_numeric_passed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "deepgemm-include", "cuda-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--cutlass-include", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args), sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError,
            aot.AotFreezeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"GLM independent-Block grouped Build rejected: {error}\n")


if __name__ == "__main__":
    main()

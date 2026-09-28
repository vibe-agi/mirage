"""Hash-admit the two actual captures and quant cubin before emitting C++ data.

This is a bounded Build tool. Runtime reads no JSON, source or weights through it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess

import measure

QUANT_SOURCE_SHA = "e9fbbe1222d142863434060d04dadae85fb5376324ec4af1487f1e9af07ba393"

def require(value, message):
    if not value:
        raise ValueError(message)


def relative(root, name):
    require(isinstance(name, str), "artifact path must be text")
    path = Path(name)
    require(not path.is_absolute() and bool(path.parts) and
            all(part not in (".", "..") for part in name.split("/")), "artifact path escapes capture")
    return root / path


def capture(path, expected, projection, *, tokens=1):
    raw = measure.regular(path, 4 * 1024 * 1024)
    require(measure.digest(raw) == expected, "measurement SHA differs")
    record = json.loads(raw)
    require(record["kind"] == "qwen3-normal-linear-private-measurement" and record["schema_version"] == 1
            and record["projection"] == projection.name and record["model_revision"] == measure.REVISION,
            "measurement model/operation differs")
    require(tokens in (1, 1024), "only the existing decode or first C1024 prefill capture is admitted")
    effective_mnk = [projection.n, 1, projection.k] if tokens == 1 else [tokens, projection.n, projection.k]
    require(record["logical_mnk"] == [tokens, projection.n, projection.k] and
            record["effective_mnk"] == effective_mnk and
            record["split_k"] == 1 and record["split_k_workspace_bytes"] == 0 and
            record["input_scale_bytes"] == projection.input_scale_bytes_for(tokens),
            "measurement shape/F1/scale-capacity differs")
    smem = 98816 if projection.name == "qkv" else 95872
    if tokens == 1:
        require(record["launch"] == {"grid": [48, 1, 1], "block": [384, 1, 1], "smem_bytes": smem,
                                      "cluster": 1, "pdl": False}, "measurement launch differs")
    else:
        template = record["template_arguments"]
        require(len(template) == 27 and template[:6] == ["0", str(projection.n), str(projection.k), "128", "128", "1"] and
                template[16:25] == ["GemmType::Normal", "false", "cutlass::bfloat16_t",
                    "epilogue::transform::EpilogueIdentity", "false", "false", "false", "true", "false"] and
                template[-1] == "1" and all(re.fullmatch(r"\d+", v) for v in template[:16] + template[25:]),
                "prefill requires measured non-swap dynamic-M BF16/E8M0 template")
        require(0 < record["launch"]["smem_bytes"] <= 101376 and int(template[15]) == 48 and
                record["launch"] == {"grid": [48, 1, 1], "block": [int(template[13]) + int(template[14]), 1, 1],
                    "smem_bytes": record["launch"]["smem_bytes"], "cluster": 1, "pdl": False},
                "measured prefill launch differs")
    require(record["binary"] == {"elf_arch": "sm_120", "embedded_ptx": False}, "measurement binary differs")
    require(record["worker_identity"]["cuda_synchronized"] is True and
            record["worker_identity"]["readonly_operands_unchanged"] is True,
            "measurement lacks actual completed native invocation")
    root = path.parent
    actual = {}
    for name, item in record["artifacts"].items():
        payload = measure.regular(relative(root, name), 32 * 1024 * 1024)
        require(item == {"bytes": len(payload), "sha256": measure.digest(payload)}, "measurement artifact changed")
        actual[name] = payload
    require(record["source"] in actual and record["cubin"] in actual,
            "source/cubin is not in the authenticated artifact set")
    require(measure.regular(root / "worker.exit", 32).decode().strip() == "0", "worker did not exit successfully")
    tma = record["actual_tma"]
    require(len(tma) == 5, "actual five-map TMA contract is missing")
    dims = [[projection.k, projection.n], [projection.k, 1],
            [projection.n, projection.scale_packs], [4, projection.scale_packs],
            [projection.n, projection.n]]
    strides = [projection.k, projection.k, projection.n, 4, projection.n]
    if tokens > 1:
        dims = [[projection.k, tokens], [projection.k, projection.n],
                [tokens, projection.scale_packs], [projection.n, projection.scale_packs], [projection.n, tokens]]
        strides = [projection.k, projection.k, tokens, projection.n, projection.n]
        require(record["worker_identity"]["input_scale"] == {"shape": [tokens, projection.scale_packs],
                "element_strides": [1, tokens], "physical_bytes": projection.input_scale_bytes_for(tokens)},
                "complete native prefill scale footprint differs")
    sizes = [1, 1, 4, 4, 2]
    for i, row in enumerate(tma):
        require(row["dimensions"] == dims[i] and row["outer_stride_elements"] == strides[i]
                and row["element_bytes"] == sizes[i] and row["swizzle_base"] == 0
                and row["swizzle_bytes"] in (0, 64, 128), "actual TMA physical view differs")
        require(len(row["box"]) == 2 and all(type(v) is int and 0 < v <= 256 for v in row["box"]),
                "actual TMA tile is outside the bounded specialization")
    require(re.fullmatch(r"[A-Za-z0-9_]+", record["entry_symbol"]) is not None, "invalid native entry symbol")
    return record, actual[record["cubin"]]


def array(name, raw):
    rows = [", ".join(f"0x{v:02x}" for v in raw[i:i + 16]) for i in range(0, len(raw), 16)]
    return f"alignas(16) inline constexpr unsigned char {name}[] = {{\n  " + ",\n  ".join(rows) + "\n};\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qkv", "attention-output", "quant-cubin", "cuda-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--qkv-sha256", required=True)
    parser.add_argument("--attention-output-sha256", required=True)
    for name in ("qkv-prefill", "attention-output-prefill"):
        parser.add_argument("--" + name, type=Path)
        parser.add_argument("--" + name + "-sha256")
    args = parser.parse_args()
    try:
        prefill = (args.qkv_prefill, args.qkv_prefill_sha256, args.attention_output_prefill, args.attention_output_prefill_sha256)
        require(all(prefill) or not any(prefill), "both prefill captures and their SHA pins are required together")
        captures = [capture(args.qkv, args.qkv_sha256, measure.PROJECTIONS["qkv"]),
                    capture(args.attention_output, args.attention_output_sha256,
                            measure.PROJECTIONS["attention_output"])]
        paths = [args.qkv, args.attention_output]
        identities = [args.qkv_sha256, args.attention_output_sha256]
        names = ["qkv", "attention_output"]
        if all(prefill):
            captures.extend((capture(args.qkv_prefill, args.qkv_prefill_sha256, measure.PROJECTIONS["qkv"], tokens=1024),
                             capture(args.attention_output_prefill, args.attention_output_prefill_sha256,
                                     measure.PROJECTIONS["attention_output"], tokens=1024)))
            paths.extend((args.qkv_prefill, args.attention_output_prefill))
            identities.extend((args.qkv_prefill_sha256, args.attention_output_prefill_sha256))
            names.extend(("qkv_prefill_data", "attention_output_prefill_data"))
        cuda = args.cuda_root.resolve(strict=True)
        require(measure.aot.nvcc_version(cuda) == "13.0.88", "reference CUDA compiler version differs")
        for (record, _), path in zip(captures, paths):
            module = relative(path.parent, record["cubin"])
            require(measure.aot.inspect_single_elf_no_ptx(cuda, module) == record["binary"], "actual cubin architecture differs")
            require(measure.aot.kernel_entry_symbols(cuda, module) == (record["entry_symbol"],), "actual CUDA entry differs")
        quant = measure.regular(args.quant_cubin, 8 * 1024 * 1024)
        source = Path(__file__).resolve().parents[1] / "cuda/quant_m1.cu"
        require(measure.digest(measure.regular(source, 64 * 1024)) == QUANT_SOURCE_SHA,
                "quant source differs from the reviewed implementation")
        measure.aot.inspect_single_elf_no_ptx(cuda, args.quant_cubin)
        require(sorted(measure.aot.kernel_entry_symbols(cuda, args.quant_cubin)) ==
                ["mirage_qwen_quantize_2048_m1", "mirage_qwen_quantize_2048_rows",
                 "mirage_qwen_quantize_4096_m1", "mirage_qwen_quantize_4096_rows"],
                "quant cubin must contain exactly the decode and bounded-row entries")
        output = '#pragma once\n#include "artifact_contract.hpp"\n'
        output += '// Generated only after complete native artifact admission.\n'
        output += 'namespace mirage::backends::qwen3_moe_resident::embedded {\n'
        for (record, raw), identity, name in zip(captures, identities, names):
            output += f'inline constexpr const char* {name}_measurement_sha256 = "{identity}";\n'
            output += array(name + "_cubin", raw)
            recipes = []
            for row in record["actual_tma"]:
                dims = ", ".join(map(str, row["dimensions"]))
                box = ", ".join(map(str, row["box"]))
                recipes.append("{{" + dims + "}, {" + box + "}, " +
                               str(row["outer_stride_elements"] * row["element_bytes"]) + ", " +
                               str(row["element_bytes"]) + ", " + str(row["swizzle_bytes"]) + "}")
            n, k = record["logical_mnk"][1:]
            output += f'inline constexpr GemmArtifact {name}{{{name}_cubin, "{record["entry_symbol"]}", '
            output += f'{n}, {k}, {record["launch"]["smem_bytes"]}, {{{{' + ", ".join(recipes) + '}}'
            output += f', {record["launch"]["grid"][0]}, {record["launch"]["block"][0]}' + '};\n'
        for name in ("qkv", "attention_output"):
            pointer = "&" + name + "_prefill_data" if all(prefill) else "nullptr"
            output += f'inline constexpr const GemmArtifact* {name}_prefill = {pointer};\n'
        output += array("quant_cubin", quant) + '}\n'
        payload = output.encode()
        if args.output.exists():
            require(measure.regular(args.output, 32 * 1024 * 1024) == payload,
                    "refusing to replace a different generated artifact header")
        else:
            require(not args.output.is_symlink() and all(not p.is_symlink() for p in args.output.parents),
                    "generated header cannot traverse symlinks")
            pending = args.output.with_suffix(".pending.hpp")
            measure.write_new(pending, payload)
            pending.rename(args.output)
        print(json.dumps({"header_sha256": measure.digest(payload), "header_bytes": len(payload),
                          "quant_cubin_sha256": measure.digest(quant),
                          "quant_source_sha256": QUANT_SOURCE_SHA,
                          "compiler_invocation_observed_by_embed": False,
                          "native_numeric_gate_passed": False}, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, measure.MirageError, measure.aot.AotFreezeError,
            subprocess.SubprocessError) as error:
        parser.exit(1, f"Qwen linear embed rejected: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

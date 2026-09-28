"""Build-only admission of the four fixed dense-M1 native modules."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO / "src"))
from mirage.io_reader import read_file_bytes

sys.path.insert(0, str(ROOT.parents[1] / "deepgemm_aot/tools"))
import aot_freeze_support as aot

SOURCES = {
    "gate_up": "ffd68a7bb3b9f7f27fd337a345d8ed091ea5c550e6321bf25266c45311847662",
    "down": "b2788c820124169fc72889cccf2e670b4bf5eece2180bcfe403e94390b6f5f9f",
    "quant": "d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03",
    "activation": "2fce744cd790cf6ea9e03b11c75d81fb25f5057c4bff9dc8a6e433b2694efe7f",
}
MEASUREMENT_SHA = "9c52c225a345a3faf46fac47f093d702ee6e5cd786087440502665e6508c773e"
NVCC_SHA = "fbb111f057786ddd10ba723d993cc7dd43abf978b6baa32fedd3c9d806dc79e1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("dense Build input must not contain symlinks")
    return read_file_bytes(path)


def admit(kind, source, include_root, override_root):
    if digest(regular(source)) != SOURCES[kind]:
        raise ValueError("dense module source differs from reviewed source")
    encoded = regular(REPO / "reports/glm53-753b-plan-review/dense-ffn-measurement.json")
    if digest(encoded) != MEASUREMENT_SHA:
        raise ValueError("dense measurement identity differs")
    measured = json.loads(encoded)
    row = {"module": kind, "source_sha256": SOURCES[kind],
           "measurement_sha256": MEASUREMENT_SHA, "header_override": None,
           "base_header_inventory_sha256": None, "effective_header_inventory_sha256": None}
    if kind in ("gate_up", "down"):
        if override_root is None:
            raise ValueError("dense GEMM requires the reviewed stage-release overlay")
        artifacts = [v for v in measured["jit_artifacts"] if v["used_by_projections"] == [kind]]
        if len(artifacts) != 1 or artifacts[0]["source"]["sha256"] != SOURCES[kind]:
            raise ValueError("dense measured GEMM source closure differs")
        row["entry_symbols"] = artifacts[0]["entry_symbols"]
        expected = {**measured["jit_include_identity"]["deepgemm"],
                    **measured["jit_include_identity"]["cutlass"]}
        actual = {}
        for name in ("deep_gemm", "cutlass", "cute"):
            tree = include_root / name
            if tree.is_symlink() or not tree.is_dir():
                raise ValueError("dense native include tree is missing")
            for path in sorted(tree.rglob("*")):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise ValueError("dense native include contains nonregular entries")
                if path.is_file():
                    actual[str(path.relative_to(include_root))] = digest(regular(path))
        if actual != expected:
            raise ValueError("dense complete original header map differs")
        row["base_header_inventory_sha256"] = digest(aot.canonical_json(actual))
        sys.path.insert(0, str(ROOT.parent / "tools"))
        import sm120_stage_release_override as correction

        row["header_override"] = correction.validate(include_root, override_root)
        actual[correction.HEADER.as_posix()] = correction.MODIFIED_SHA256
        row["effective_header_inventory_sha256"] = digest(aot.canonical_json(actual))
    else:
        if override_root is not None:
            raise ValueError("dense non-GEMM module cannot select a header overlay")
        row["entry_symbols"] = (["mirage_glm_dense_silu_mul_m1"] if kind == "activation" else [
            "mirage_glm_shared_add_m1", "mirage_glm_shared_quantize_hidden_m1",
            "mirage_glm_shared_swiglu_quantize_m1"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=tuple(SOURCES), required=True)
    for name in ("source", "include-root", "cuda-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cubin", "output", "override-root"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--check-source-only", action="store_true")
    args = parser.parse_args()
    try:
        cuda = args.cuda_root.resolve(strict=True)
        if aot.nvcc_version(cuda) != "13.0.88" or digest(regular(cuda / "bin/nvcc")) != NVCC_SHA:
            raise ValueError("dense native compiler differs")
        row = admit(args.kind, args.source, args.include_root, args.override_root)
        if args.check_source_only:
            if args.cubin is not None or args.output is not None:
                raise ValueError("source-only admission cannot claim a built artifact")
            return 0
        if args.cubin is None or args.output is None:
            raise ValueError("dense artifact admission requires cubin and output")
        raw = regular(args.cubin)
        binary = aot.inspect_single_elf_no_ptx(cuda, args.cubin)
        if sorted(aot.kernel_entry_symbols(cuda, args.cubin)) != sorted(row["entry_symbols"]):
            raise ValueError("dense module CUDA entry set differs")
        row.update(schema_version=1, kind="dense-ffn-native-module-build",
                   compiler_version="13.0.88", compiler_sha256=NVCC_SHA,
                   cubin_sha256=digest(raw), cubin_bytes=len(raw), binary=binary,
                   attester_sha256=digest(regular(Path(__file__).resolve())),
                   aot_helper_sha256=digest(regular(Path(aot.__file__).resolve())),
                   numerical_acceptance=False, compiler_command_observed=False)
        row["build_seed"] = {"gate_up": "0xffd68a7", "down": "0xb2788c8"}.get(args.kind)
        temporary = args.output.with_suffix(".pending.json")
        temporary.write_bytes(aot.canonical_json(row) + b"\n")
        temporary.replace(args.output)
    except (OSError, ValueError, aot.AotFreezeError) as error:
        parser.exit(1, f"dense native admission failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

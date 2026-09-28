"""Build-only source/header/ELF admission for the two private q_b modules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "deepgemm_aot/tools"))
import aot_freeze_support as aot

_ROOT = Path(__file__).resolve().parents[1]
_MEASUREMENT = _ROOT.parents[3] / "reports/glm53-753b-plan-review/q-b-measurement.json"
_MEASUREMENT_SHA256 = "cf93a1520c0b19402db76f8f994567135616000219279c43ea7826c69afaf01b"
_M2_MEASUREMENT_ROOT = (
    _ROOT.parents[3] / "reports/glm53-753b-layer0-m2-prefix/q-b-measurement"
)
_M2_MEASUREMENTS = {
    "q_b-a": "c9c39ab39f39df468a645a6ff52983bacc4f0e0165b761704e0f755341913f39",
    "q_b-b": "bda15c6c424e22b29a80fa2c67ecba3b0286d09d51a433f3ebc7672d090316cb",
    "indexer_q_b-a": "617da99433b39d2876fea3b78b027b22aba0f107f6c2e2e7b06fc3dac1ae0ede",
    "indexer_q_b-b": "2d68934e958bfc0667e8eaed9b6d5da43251666c404c24b4de7015201a95d8b3",
}
_HELPER_SHA256 = "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
_QUANT_SHA256 = "d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03"
_QUANT_SYMBOLS = (
    "mirage_glm_shared_add_m1",
    "mirage_glm_shared_quantize_hidden_m1",
    "mirage_glm_shared_swiglu_quantize_m1",
)
_M2_QUANT_SHA256 = "e5c963345a464228a35ce8d5916c08a0a507178a73861ffb410ed1658603fa7b"
_M2_QUANT_SYMBOLS = ("mirage_glm_q_b_quantize_hidden_m2",)


def measurement(tokens: int):
    if type(tokens) is not int or tokens not in (1, 2):
        raise aot.AotFreezeError("q_b source token count must be 1 or 2")
    if tokens == 1:
        encoded = _MEASUREMENT.read_bytes()
        if aot.sha256(encoded) != _MEASUREMENT_SHA256:
            raise aot.AotFreezeError("q_b measurement root differs")
        return json.loads(encoded)
    # Reuse the existing bounded regular-FD reader; hash the bytes we parse.
    sys.path.insert(0, str(_ROOT.parent / "tools"))
    import sm120_stage_release_override as correction

    rows = []
    for name, digest in _M2_MEASUREMENTS.items():
        encoded = correction._read(_M2_MEASUREMENT_ROOT / name / "measurement.json")
        if aot.sha256(encoded) != digest:
            raise aot.AotFreezeError("q_b M=2 measurement root differs: " + name)
        row = json.loads(encoded)
        observed = row["observed_jit"]
        width = 4096 if name.startswith("indexer_") else 16384
        if (
            row["tokens"] != 2
            or row["measurement_completed"] is not True
            or observed["api_shape_mnk"] != [2, width, 2048]
            or observed["split_k"] != 1
            or observed["split_k_workspace_bytes_observed"] != 0
            or observed["scratch_allocations"] != []
        ):
            raise aot.AotFreezeError("q_b M=2 measured shape/workspace differs")
        rows.append(row)
    first = rows[0]
    (kernel,) = first["jit_artifacts"]
    for row in rows[1:]:
        (other,) = row["jit_artifacts"]
        if (
            other["source"] != kernel["source"]
            or other["entry_symbols"] != kernel["entry_symbols"]
            or row["jit_header_sha256"] != first["jit_header_sha256"]
            or row["jit_cutlass"]["header_files"]
            != first["jit_cutlass"]["header_files"]
            or row["observed_jit"]["generated_template_arguments"]
            != first["observed_jit"]["generated_template_arguments"]
        ):
            raise aot.AotFreezeError("q_b/indexer M=2 source/header closure differs")
    return first


def header_override(include_root: Path, override_root: Path | None):
    if override_root is None:
        return None
    sys.path.insert(0, str(_ROOT.parent / "tools"))
    import sm120_stage_release_override as correction

    return correction.validate(include_root, override_root)


def admit_source(
    kind: str,
    source: Path,
    include_root: Path,
    *,
    tokens: int = 1,
    override_root: Path | None = None,
):
    if override_root is not None and kind != "gemm":
        raise aot.AotFreezeError("only GEMM may use the stage-release header override")
    if aot.file_sha256(Path(aot.__file__)) != _HELPER_SHA256:
        raise aot.AotFreezeError("q_b build helper source differs")
    measured = measurement(tokens)
    if kind == "quant":
        expected = _QUANT_SHA256 if tokens == 1 else _M2_QUANT_SHA256
        symbols = _QUANT_SYMBOLS if tokens == 1 else _M2_QUANT_SYMBOLS
    elif kind == "gemm":
        (kernel,) = measured["jit_artifacts"]
        expected = kernel["source"]["sha256"]
        symbols = tuple(kernel["entry_symbols"])
    else:
        raise aot.AotFreezeError("q_b build module kind differs")
    if (
        source.is_symlink()
        or not source.is_file()
        or aot.file_sha256(source) != expected
    ):
        raise aot.AotFreezeError("q_b source differs from the measured/native source")
    if kind == "gemm":
        expected_headers = {
            **measured["jit_header_sha256"],
            **measured["jit_cutlass"]["header_files"],
        }
        actual_headers = {}
        for name in ("deep_gemm", "cutlass", "cute"):
            tree = include_root / name
            if tree.is_symlink() or not tree.is_dir():
                raise aot.AotFreezeError("q_b native header tree missing")
            for path in sorted(tree.rglob("*")):
                if path.is_symlink() or not (path.is_file() or path.is_dir()):
                    raise aot.AotFreezeError("q_b non-regular native header entry")
                if path.is_file():
                    actual_headers[str(path.relative_to(include_root))] = (
                        aot.file_sha256(path)
                    )
        if actual_headers != expected_headers:
            raise aot.AotFreezeError(
                "q_b complete native header inventory/content differs"
            )
    header_override(include_root, override_root)
    return expected, symbols, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("gemm", "quant"), required=True)
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    for name in ("source", "cubin", "include-root", "cuda-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override-root", type=Path)
    args = parser.parse_args()
    try:
        source_sha, symbols, measurement = admit_source(
            args.kind,
            args.source,
            args.include_root,
            tokens=args.tokens,
            override_root=args.override_root,
        )
        correction = header_override(args.include_root, args.override_root)
        base_headers = {
            **measurement["jit_header_sha256"],
            **measurement["jit_cutlass"]["header_files"],
        }
        effective_headers = dict(base_headers)
        if correction is not None:
            effective_headers["deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"] = (
                "e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022"
            )
        if args.cubin.is_symlink() or not args.cubin.is_file():
            raise aot.AotFreezeError("q_b cubin must be a regular file")
        version = aot.nvcc_version(args.cuda_root)
        if version != "13.0.88":
            raise aot.AotFreezeError("q_b compiler differs from CUDA 13.0.88")
        binary = aot.inspect_single_elf_no_ptx(args.cuda_root, args.cubin)
        if binary != {"elf_arch": "sm_120", "embedded_ptx": False}:
            raise aot.AotFreezeError("q_b native ELF architecture differs")
        if tuple(sorted(aot.kernel_entry_symbols(args.cuda_root, args.cubin))) != tuple(
            sorted(symbols)
        ):
            raise aot.AotFreezeError("q_b cubin entry symbols differ")
        result = {
            "schema_version": 1,
            "kind": "q-b-private-module-build",
            "module": args.kind,
            "measurement_sha256": _MEASUREMENT_SHA256
            if args.tokens == 1
            else _M2_MEASUREMENTS["q_b-a"],
            "source_sha256": source_sha,
            "cubin_sha256": aot.file_sha256(args.cubin),
            "cubin_bytes": args.cubin.stat().st_size,
            "compiler_version": version,
            "compiler_sha256": aot.file_sha256(args.cuda_root / "bin/nvcc"),
            "entry_symbols": symbols,
            "binary": binary,
            "header_override": correction,
            "base_header_hashes_sha256": None
            if args.kind == "quant"
            else aot.sha256(aot.canonical_json(base_headers)),
            "build_policy": None
            if args.kind == "quant"
            else {
                "added_nvcc_flag": "--frandom-seed=0x" + source_sha[:7],
                "resolved_source_path": str(args.source.resolve()),
                "same_resolved_source_path_required_for_repeated_builds": True,
                "compiler_command_observed_by_attester": False,
                "original_measurement_cubin_byte_identity_required": False,
                "original_oracle_changed": False,
            },
            "native_header_hashes_sha256": None
            if args.kind == "quant"
            else aot.sha256(aot.canonical_json(effective_headers)),
            "helper_source_sha256": _HELPER_SHA256,
            "attester_source_sha256": aot.file_sha256(Path(__file__)),
            "numerical_acceptance": False,
            "allocated_sections_equal_to_original_verified": False,
            "repeat_build_byte_identity_verified": False,
            "scope": "source/header/ELF/entry admission; command/repeat/code-section and native numerical/memory gates are separate",
        }
        if args.tokens == 2:
            result.update(
                {
                    "tokens": 2,
                    "measurement_sha256_by_run": dict(_M2_MEASUREMENTS),
                }
            )
        args.output.write_bytes(aot.canonical_json(result) + b"\n")
    except (OSError, ValueError, aot.AotFreezeError) as error:
        parser.exit(1, f"q_b build admission failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

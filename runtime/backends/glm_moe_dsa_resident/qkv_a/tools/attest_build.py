"""Build-only checks for the three private QKV modules; not numerical acceptance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "deepgemm_aot/tools"))
import aot_freeze_support as aot

_ROOT = Path(__file__).resolve().parents[1]
_MEASUREMENT = (
    _ROOT.parents[3] / "reports/glm53-753b-plan-review/qkv-a-package-measurement.json"
)
_MEASUREMENT_SHA256 = "e75663a8567bacfa48c01da6c11cf98e9c32dd56650fb953eac877adc1c274bc"
_M2_ACCEPTANCE = _ROOT.parents[3] / "reports/glm53-753b-qkv-a-m2/acceptance.json"
_M2_ACCEPTANCE_SHA256 = "e3ae451a1d4a8ac2283c548e4e7b194b2a9cbfad41bb6c90e97d973a71b89b86"
_QUANT_SOURCE_SHA256 = (
    "d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03"
)
_M2_QUANT_SOURCE_SHA256 = (
    "a7bcedde43fddbf182a90181d9b9dc7215d830c3833aa5cd408c428bc9ac4e0f"
)
_QUANT_SYMBOLS = (
    "mirage_glm_shared_add_m1",
    "mirage_glm_shared_quantize_hidden_m1",
    "mirage_glm_shared_swiglu_quantize_m1",
)
_M2_QUANT_SYMBOLS = ("mirage_glm_shared_quantize_hidden_m2",)
_CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
_CUTLASS_HEADERS_SHA256 = (
    "f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0"
)


def require_cutlass_headers(include_root: Path):
    # Independently compared with all 802 include/cutlass + include/cute files
    # in the clean pinned upstream checkout, not inferred from image metadata.
    headers = {}
    for name in ("cutlass", "cute"):
        root = include_root / name
        if root.is_symlink() or not root.is_dir():
            raise aot.AotFreezeError("QKV requires the pinned CUTLASS/CuTe headers")
        for path in sorted(root.rglob("*")):
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise aot.AotFreezeError(
                    "QKV CUTLASS/CuTe tree has a non-regular entry"
                )
            if path.is_file():
                headers[str(path.relative_to(include_root))] = aot.file_sha256(path)
    if (
        len(headers) != 802
        or aot.sha256(aot.canonical_json(headers)) != _CUTLASS_HEADERS_SHA256
    ):
        raise aot.AotFreezeError("QKV CUTLASS/CuTe headers differ from pinned revision")
    return headers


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
    if isinstance(tokens, bool) or tokens not in (1, 2):
        raise aot.AotFreezeError("QKV source token count must be 1 or 2")
    if override_root is not None and kind != "gemm":
        raise aot.AotFreezeError("only GEMM may use the stage-release header override")
    if aot.file_sha256(_MEASUREMENT) != _MEASUREMENT_SHA256:
        raise aot.AotFreezeError("QKV measurement root differs")
    measurement = json.loads(_MEASUREMENT.read_bytes())
    if kind == "quant":
        expected = _QUANT_SOURCE_SHA256 if tokens == 1 else _M2_QUANT_SOURCE_SHA256
        symbols = _QUANT_SYMBOLS if tokens == 1 else _M2_QUANT_SYMBOLS
    elif tokens == 2:
        if kind != "gemm":
            raise aot.AotFreezeError("M=2 reuses the admitted M=1 reduce module")
        if aot.file_sha256(_M2_ACCEPTANCE) != _M2_ACCEPTANCE_SHA256:
            raise aot.AotFreezeError("QKV M=2 acceptance evidence differs")
        accepted = json.loads(_M2_ACCEPTANCE.read_bytes())
        expected = accepted["generated"]["gemm_source_sha256"]
        symbols = (accepted["generated"]["gemm_entry_symbol"],)
    else:
        kernel = measurement["jit_artifacts"][{"gemm": 0, "reduce": 1}[kind]]
        expected = kernel["source"]["sha256"]
        symbols = tuple(kernel["entry_symbols"])
    if (
        source.is_symlink()
        or not source.is_file()
        or aot.file_sha256(source) != expected
    ):
        raise aot.AotFreezeError("QKV source is not the measured native instantiation")
    if kind != "quant":
        require_cutlass_headers(include_root)
        for relative, digest in measurement["jit_header_sha256"].items():
            header = include_root / relative
            if (
                header.is_symlink()
                or not header.is_file()
                or aot.file_sha256(header) != digest
            ):
                raise aot.AotFreezeError(f"QKV native include differs: {relative}")
    header_override(include_root, override_root)
    return expected, symbols


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("gemm", "reduce", "quant"), required=True)
    parser.add_argument("--tokens", type=int, choices=(1, 2), default=1)
    for name in ("source", "cubin", "include-root", "cuda-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override-root", type=Path)
    args = parser.parse_args()
    try:
        source_sha, symbols = admit_source(
            args.kind,
            args.source,
            args.include_root,
            tokens=args.tokens,
            override_root=args.override_root,
        )
        correction = header_override(args.include_root, args.override_root)
        base_headers = None
        effective_headers = None
        if args.kind != "quant":
            base_headers = {
                **json.loads(_MEASUREMENT.read_bytes())["jit_header_sha256"],
                **require_cutlass_headers(args.include_root),
            }
            effective_headers = dict(base_headers)
            if correction is not None:
                effective_headers["deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"] = (
                    "e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022"
                )
        if args.cubin.is_symlink() or not args.cubin.is_file():
            raise aot.AotFreezeError("QKV cubin must be a regular file")
        version = aot.nvcc_version(args.cuda_root)
        if version != "13.0.88":
            raise aot.AotFreezeError("QKV compiler differs from pinned CUDA 13.0.88")
        binary = aot.inspect_single_elf_no_ptx(args.cuda_root, args.cubin)
        if tuple(sorted(aot.kernel_entry_symbols(args.cuda_root, args.cubin))) != tuple(
            sorted(symbols)
        ):
            raise aot.AotFreezeError("QKV cubin entry symbols differ")
        result = {
            "schema_version": 1,
            "kind": "qkv-a-private-module-build",
            "module": args.kind,
            "tokens": args.tokens,
            "measurement_sha256": _MEASUREMENT_SHA256
            if args.tokens == 1
            else _M2_ACCEPTANCE_SHA256,
            "header_inventory_measurement_sha256": _MEASUREMENT_SHA256
            if args.kind != "quant"
            else None,
            "source_sha256": source_sha,
            "cubin_sha256": aot.file_sha256(args.cubin),
            "cubin_bytes": args.cubin.stat().st_size,
            "compiler_version": version,
            "compiler_sha256": aot.file_sha256(args.cuda_root / "bin/nvcc"),
            "entry_symbols": symbols,
            "cutlass": None
            if args.kind == "quant"
            else {
                "revision": _CUTLASS_REVISION,
                "header_files": 802,
                "headers_sha256": _CUTLASS_HEADERS_SHA256,
            },
            "binary": binary,
            "header_override": correction,
            "base_header_hashes_sha256": None if base_headers is None
            else aot.sha256(aot.canonical_json(base_headers)),
            "native_header_hashes_sha256": None if effective_headers is None
            else aot.sha256(aot.canonical_json(effective_headers)),
            "attester_source_sha256": aot.file_sha256(Path(__file__)),
            "helper_source_sha256": aot.file_sha256(Path(aot.__file__)),
            "compiler_command_observed_by_attester": False,
            "build_policy": None if args.kind != "gemm" else {
                "added_nvcc_flag": "--frandom-seed=" + (
                    "0x044b371" if args.tokens == 1 else "0xcd5ff8a"
                ),
                "resolved_source_path": str(args.source.resolve()),
                "same_resolved_source_path_required_for_repeated_builds": True,
                "compiler_command_observed_by_attester": False,
                "original_measurement_cubin_byte_identity_required": False,
                "original_oracle_changed": False,
            },
            "numerical_acceptance": False,
            "scope": "source/include/ELF/entry closure; native numerical and memory gates remain separate",
        }
        args.output.write_bytes(aot.canonical_json(result) + b"\n")
    except (OSError, ValueError, aot.AotFreezeError) as error:
        parser.exit(1, f"QKV build admission failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

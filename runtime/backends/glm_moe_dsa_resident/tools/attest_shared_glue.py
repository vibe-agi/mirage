"""Build-only shared glue attestation; no CUDA execution or GPU access."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "deepgemm_aot" / "tools"))
from aot_freeze_support import (
    AotFreezeError,
    canonical_json,
    file_sha256,
    inspect_single_elf_no_ptx,
    kernel_entry_symbols,
    nvcc_version,
    sha256,
)

SYMBOLS = (
    "mirage_glm_shared_add_m1",
    "mirage_glm_shared_quantize_hidden_m1",
    "mirage_glm_shared_swiglu_quantize_m1",
)


def attest(cuda_root: Path, source: Path, cubin: Path) -> dict[str, object]:
    if (
        source.is_symlink()
        or cubin.is_symlink()
        or not source.is_file()
        or not cubin.is_file()
    ):
        raise AotFreezeError("source and cubin must be regular non-symlink files")
    version = nvcc_version(cuda_root)
    if not version.startswith("13.0."):
        raise AotFreezeError(
            "shared candidate must use the pinned CUDA 13.0 compiler family"
        )
    binary = inspect_single_elf_no_ptx(cuda_root, cubin, "sm_120")
    symbols = tuple(sorted(kernel_entry_symbols(cuda_root, cubin)))
    if symbols != SYMBOLS:
        raise AotFreezeError("shared cubin entries differ; routed glue is not accepted")
    command = [
        "$CUDA/bin/nvcc",
        "--cubin",
        "--std=c++20",
        "-O3",
        "-arch=sm_120",
        "-o",
        "$BUILD/shared_m1.cubin",
        "$SOURCE/shared_m1_glue.cu",
    ]
    return {
        "schema_version": 1,
        "kind": "mirage-glm-shared-m1-build-attestation",
        "status": "compiled-not-numerically-accepted",
        "nvcc_version": version,
        "compiler_sha256": file_sha256(cuda_root / "bin" / "nvcc"),
        "compiler_command": command,
        "compiler_command_sha256": sha256(canonical_json(command)),
        "source_sha256": file_sha256(source),
        "cubin_sha256": file_sha256(cubin),
        "cubin_bytes": cubin.stat().st_size,
        "symbols": symbols,
        "binary": binary,
        "runtime_device": "sm_121",
        "license": "Apache-2.0",
        "numerical_gate": "pending-independent-official-shared-oracle",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cubin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = attest(args.cuda_root, args.source, args.cubin)
        args.output.write_bytes(canonical_json(report) + b"\n")
    except (OSError, AotFreezeError) as error:
        parser.exit(1, f"shared glue attestation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

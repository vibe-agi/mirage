"""Source/header/ELF admission for selected native Sparse MLA modules, offline only."""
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
    "attention": "3f22cff336cfe7b50deb63325d40214181b7edcad20f539670e0be05cdaeb710",
    "metadata": "2e6a7c35373aa20db5e8313f6aa7f5111b48618775257f168cb804c19e3ab061",
}
MEASUREMENT = REPO / "reports/glm53-753b-plan-review/sparse-mla-measurement.json"
MEASUREMENT_SHA256 = "68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f"
FLASHINFER_REVISION = "a0a6b019b9b27d49d209f85d028a1ae5a9b347d7"
ENTRIES = {
    "attention": [
        "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm",
        "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii",
    ],
    "metadata": ["mirage_sparse_mla_lengths"],
}


def regular(path: Path) -> bytes:
    if ".." in path.parts or any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError("source paths cannot contain traversal or symlinks")
    return read_file_bytes(path)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def admit_source(kind: str, source: Path, include_root: Path) -> dict:
    if kind not in SOURCES or digest(regular(source)) != SOURCES[kind]:
        raise ValueError("Sparse MLA source differs")
    if kind == "attention":
        encoded = regular(MEASUREMENT)
        if digest(encoded) != MEASUREMENT_SHA256:
            raise ValueError("Sparse MLA original measurement differs")
        measured = json.loads(encoded)
        if measured["source_revisions"]["flashinfer"] != FLASHINFER_REVISION:
            raise ValueError("Sparse MLA upstream revision differs")
        prefix = "/flashinfer-source/include/"
        headers = {name[len(prefix):]: value for name, value in measured["source_files"].items()
                   if name.startswith(prefix)}
        if len(headers) != 18:
            raise ValueError("Sparse MLA selected header inventory differs")
        for name, expected in headers.items():
            if digest(regular(include_root / name)) != expected:
                raise ValueError("Sparse MLA header differs: " + name)
        return {"source_sha256": SOURCES[kind], "upstream_revision": FLASHINFER_REVISION,
                "measurement_sha256": MEASUREMENT_SHA256, "selected_headers": headers,
                "upstream_headers_sha256": digest(json.dumps(headers,sort_keys=True,separators=(",", ":")).encode())}
    return {"source_sha256": SOURCES[kind], "upstream_headers_sha256": None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=SOURCES, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--include-root", type=Path, required=True)
    parser.add_argument("--check-source-only", action="store_true")
    for name in ("cubin", "cuda-root", "output"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    try:
        source = admit_source(args.kind, args.source, args.include_root)
        if args.check_source_only:
            if any(value is not None for value in (args.cubin,args.cuda_root,args.output)):
                raise ValueError("source-only check cannot claim a cubin")
            return 0
        if any(value is None for value in (args.cubin,args.cuda_root,args.output)):
            raise ValueError("cubin/cuda-root/output are required for artifact admission")
        # Installed SDK roots may be aliases; resolve once and inspect/hash the
        # same selected toolchain. Source/header/artifact inputs still reject links.
        args.cuda_root = args.cuda_root.resolve(strict=True)
        raw = regular(args.cubin)
        version = aot.nvcc_version(args.cuda_root)
        if version != "13.0.88":
            raise ValueError("Sparse MLA compiler differs from CUDA 13.0.88")
        binary = aot.inspect_single_elf_no_ptx(args.cuda_root,args.cubin)
        entries = sorted(aot.kernel_entry_symbols(args.cuda_root,args.cubin))
        if entries != sorted(ENTRIES[args.kind]):
            raise ValueError("Sparse MLA native entries differ")
        result = {"schema_version":1,"kind":"sparse-mla-private-module-build","module":args.kind,
                  **source,"cubin_sha256":digest(raw),"cubin_bytes":len(raw),
                  "compiler_version":version,"compiler_sha256":digest(regular(args.cuda_root/"bin/nvcc")),
                  "binary":binary,"entry_symbols":entries,
                  "attester_sha256":digest(regular(Path(__file__).resolve())),
                  "aot_helper_sha256":digest(regular(Path(aot.__file__).resolve())),
                  "compiler_command_observed":False,"numerical_acceptance":False,
                  "scope":"selected source/header/ELF/entry admission only; not numerical or full-layer acceptance"}
        temp=args.output.with_suffix(".pending.json")
        temp.write_bytes(aot.canonical_json(result)+b"\n")
        temp.replace(args.output)
    except (OSError,ValueError,aot.AotFreezeError) as error:
        parser.exit(1,f"Sparse MLA build admission failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

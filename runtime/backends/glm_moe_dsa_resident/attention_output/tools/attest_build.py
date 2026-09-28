"""Build-only source/header/ELF admission for the measured native o-projection."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[3]
sys.path.insert(0,str(REPO/"src"))
from mirage.io_reader import read_file_bytes

sys.path.insert(0,str(ROOT.parents[1]/"deepgemm_aot/tools"))
import aot_freeze_support as aot

QUANT_SHA="d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03"
MEASUREMENT=REPO/"reports/glm53-753b-plan-review/attention-output-measurement.json"
MEASUREMENT_SHA="8e60aa8966f2878b0185d915f885811758f3551ba44146104d53c7907791ee0c"
GEMM_SHA="c6645964b6748da8f6520d335a2edf1ecf455e34faad6b21e51b9d0a656fdd23"
QUANT_SYMBOLS=["mirage_glm_shared_add_m1","mirage_glm_shared_quantize_hidden_m1","mirage_glm_shared_swiglu_quantize_m1"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path):
    if any(p.is_symlink() for p in (path,*path.parents)):
        raise ValueError("regular non-symlink build input required")
    return read_file_bytes(path)


def admit_source(kind,source,include_root,*,override_root=None):
    if kind not in ("gemm","quant") or (kind!="gemm" and override_root is not None):
        raise ValueError("o-projection source or override differs")
    expected_source=QUANT_SHA if kind=="quant" else GEMM_SHA
    if digest(regular(source))!=expected_source:
        raise ValueError("o-projection source differs")
    reference_raw=regular(MEASUREMENT)
    if digest(reference_raw)!=MEASUREMENT_SHA:
        raise ValueError("o-projection measurement differs")
    measured=json.loads(reference_raw)
    row={"source_sha256":expected_source,"measurement_sha256":MEASUREMENT_SHA,
         "header_override":None,"base_header_hashes_sha256":None,"native_header_hashes_sha256":None,
         "entry_symbols":QUANT_SYMBOLS if kind=="quant" else measured["jit_artifacts"][0]["entry_symbols"]}
    if kind=="gemm":
        expected={**measured["jit_include_identity"]["deepgemm"],**measured["jit_include_identity"]["cutlass"]}
        actual={}
        for name in ("deep_gemm","cutlass","cute"):
            tree=include_root/name
            if tree.is_symlink() or not tree.is_dir():
                raise ValueError("o-projection native header tree missing")
            for path in sorted(tree.rglob("*")):
                if path.is_symlink() or not(path.is_file() or path.is_dir()):
                    raise ValueError("o-projection nonregular header entry")
                if path.is_file():
                    actual[str(path.relative_to(include_root))]=digest(regular(path))
        if actual!=expected:
            raise ValueError("o-projection complete header inventory differs")
        row["base_header_hashes_sha256"]=digest(aot.canonical_json(actual))
        if override_root is not None:
            sys.path.insert(0,str(ROOT.parent/"tools"))
            import sm120_stage_release_override as correction

            row["header_override"]=correction.validate(include_root,override_root)
            actual[correction.HEADER.as_posix()]=correction.MODIFIED_SHA256
        row["native_header_hashes_sha256"]=digest(aot.canonical_json(actual))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind",choices=("gemm","quant"),required=True)
    for name in ("source","include-root"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("cubin","cuda-root","output","override-root"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--check-source-only",action="store_true")
    args=parser.parse_args()
    try:
        row=admit_source(args.kind,args.source,args.include_root,override_root=args.override_root)
        if args.check_source_only:
            if any(p is not None for p in (args.cubin,args.cuda_root,args.output)):
                raise ValueError("source-only admission cannot claim a cubin")
            return 0
        if any(p is None for p in (args.cubin,args.cuda_root,args.output)):
            raise ValueError("cubin/cuda-root/output required for artifact admission")
        raw=regular(args.cubin)
        cuda=args.cuda_root.resolve(strict=True)
        if aot.nvcc_version(cuda)!="13.0.88":
            raise ValueError("o-projection requires pinned NVCC 13.0.88")
        binary=aot.inspect_single_elf_no_ptx(cuda,args.cubin)
        entries=sorted(aot.kernel_entry_symbols(cuda,args.cubin))
        if entries!=sorted(row["entry_symbols"]):
            raise ValueError("o-projection ELF entry symbols differ")
        row.update(schema_version=1,kind="attention-output-private-module-build",module=args.kind,
                   cubin_sha256=digest(raw),cubin_bytes=len(raw),binary=binary,
                   compiler_version="13.0.88",compiler_sha256=digest(regular(cuda/"bin/nvcc")),
                   attester_sha256=digest(regular(Path(__file__).resolve())),
                   aot_helper_sha256=digest(regular(Path(aot.__file__).resolve())),
                   numerical_acceptance=False,compiler_command_observed=False,
                   scope="source/header/ELF admission; numerical/native gate is separate")
        row["build_policy"] = None if args.kind=="quant" else {
            "added_nvcc_flag":"--frandom-seed=0xc664596",
            "resolved_source_path":str(args.source.resolve()),
            "same_resolved_source_path_required_for_repeated_builds":True,
            "compiler_command_observed_by_attester":False,
            "original_oracle_changed":False,
        }
        temp=args.output.with_suffix(".pending.json")
        temp.write_bytes(aot.canonical_json(row)+b"\n")
        temp.replace(args.output)
    except (OSError,ValueError,aot.AotFreezeError) as error:
        parser.exit(1,f"o-projection build admission failed: {error}\n")
    return 0


if __name__=="__main__":
    raise SystemExit(main())

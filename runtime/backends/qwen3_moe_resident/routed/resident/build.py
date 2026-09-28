"""Compiler-only Build for the optional single-layer resident routed Window."""
from __future__ import annotations
import argparse
import difflib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import table_overlay
import affine_overlay
import tile_variant

# Reuse the existing command/dependency/reader/publication utilities, not an
# alternate framework or a copied historical GLM freezer.
spec=importlib.util.spec_from_file_location("mirage_indirect_build",table_overlay.HERE.parent/"indirect/build.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
io=table_overlay.base
oracle=base.oracle
GLUE_SHA="116f94a31d431b2098c82990e370dfcc1e54ebd171c578bb56bb62d7fd189805"
DATA_SHA="83c916ecde97d4687a60fed725f14f8e137949b7aece6c5486eb2994dc36b9f6"
ENTRIES=tuple("mirage_qwen_resident_"+s for s in ("quantize","reduce","swiglu","validate"))


def parameters(text,addressing="global"):
    io.require(addressing in ("global","affine"),"unknown resident weight addressing")
    result=[]
    for block in text.split("Attribute:"):
        if not block.lstrip().startswith("EIATTR_KPARAM_INFO"):continue
        values=[]
        for name in ("Ordinal","Offset","Size"):
            found=re.findall(name+r"\s*:\s*(0x[0-9a-fA-F]+|[0-9]+)",block)
            io.require(len(found)==1,"unrecognized resident CUDA parameter record")
            values.append(int(found[0],0))
        result.append(dict(zip(("ordinal","offset","bytes"),values)))
    result.sort(key=lambda x:x["ordinal"])
    sizes=[8]*7+[4]*6+[128,256 if addressing=="affine" else 8,128,128,8]
    io.require([r["ordinal"] for r in result]==list(range(18)) and [r["bytes"] for r in result]==sizes,
               "actual resident GEMM must have18 expected parameters")
    end=0
    for r,size in zip(result,sizes):
        align=128 if r["ordinal"] in (13,15,16) or (addressing=="affine" and r["ordinal"]==14) else size
        io.require(r["offset"]>=end and r["offset"]%align==0,"resident parameter overlap/alignment differs")
        end=r["offset"]+size
    io.require(end<=4096,"resident parameters exceed4KiB")
    return result


def compile_in_stage(argv,log,stage):
    # Keep NVCC's TU/include spelling stable without a shared global tmp path.
    # Each invocation still owns its unique stage; only its cwd is changed.
    with log.open("xb") as stream:
        result=base.subprocess.run([str(x) for x in argv],cwd=stage,stdout=stream,
          stderr=base.subprocess.STDOUT,timeout=240,check=False)
        stream.flush();os.fsync(stream.fileno())
    io.require(result.returncode==0,f"command failed exit{result.returncode}: {log}")
    return {"argv":[str(x) for x in argv],"cwd":str(stage),"exit_code":result.returncode,
            "log":str(log.relative_to(stage)),"log_sha256":io.digest(io.regular(log,16*1024*1024))}


def compile_dependencies(path,stage):
    text=io.regular(path,4*1024*1024).decode().replace("\\\n"," ")
    io.require(":" in text,"NVCC did not emit a dependency target")
    names=base.shlex.split(text.split(":",1)[1])
    io.require(names,"NVCC dependency list is empty")
    return [(p if p.is_absolute() else stage/p).resolve(strict=True) for p in map(Path,names)]


def prepare_stage(output,name):
    if name is None:
        return Path(tempfile.mkdtemp(prefix="mirage-resident-stage.",dir=output.parent)).resolve()
    io.require(isinstance(name,str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",name) is not None,
               "stage-name must be one bounded ASCII basename")
    io.require(name!=output.name,"stage-name must differ from the final output basename")
    stage=output.parent/name
    # Explicit opt-in for separate containers with distinct host mounts but the
    # same in-container /out path. Never reuse/share an existing directory.
    stage.mkdir(mode=0o700,parents=False,exist_ok=False)
    return stage.resolve(strict=True)


def build(args):
    io.require(args.addressing in ("global","affine"),"unknown resident weight addressing")
    affine=args.addressing=="affine"
    tile=tile_variant.tile_config(args.tile)
    io.require(args.tile=="retained" or affine,"non-retained tile requires affine addressing")
    selected_overlay=affine_overlay if affine else table_overlay
    kernel_name="mirage_sm120_affine_fp8_gemm" if affine else "mirage_sm120_resident_fp8_gemm"
    tool_paths=(Path(__file__).resolve(),table_overlay.HERE/"table_overlay.py",Path(affine_overlay.__file__).resolve(),
      Path(tile_variant.__file__).resolve(),table_overlay.HERE.parent/"src/artifact_contract.hpp",
      Path(base.__file__).resolve(),Path(io.__file__).resolve(),
      Path(base.embed.__file__).resolve(),Path(oracle.__file__).resolve(),Path(oracle.prep.__file__).resolve(),
      Path(oracle.aot.__file__).resolve(),io.REPO/"src/mirage/io_reader.py",io.REPO/"runtime/include/mirage/device_page_table.hpp")
    tool_sources={str(p):io.digest(io.regular(p)) for p in tool_paths}
    deep=args.deepgemm_include.resolve(strict=True);cuda=args.cuda_root.resolve(strict=True)
    source=deep/"deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
    original=io.regular(source);candidate,admission,patch=selected_overlay.transform(original)
    tile_admission=None
    if args.tile!="retained":
        candidate,tile_admission=tile_variant.transform(candidate,args.tile)
        admission={**admission,**tile_admission}
        patch="".join(difflib.unified_diff(original.decode().splitlines(True),candidate.decode().splitlines(True),
          fromfile="installed/sm120_fp8_fp4_gemm_1d1d.cuh",tofile="resident/"+kernel_name+".cuh")).encode()
    pins={source:io.SOURCE_SHA,deep/"deep_gemm/scheduler/gemm.cuh":io.SCHEDULER_SHA,
          deep/"deep_gemm/common/tma_copy.cuh":io.TMA_COPY_SHA}
    for p,sha in pins.items():io.require(io.digest(io.regular(p))==sha,"pinned native source differs")
    record,_,gemms=base.embed.capture(args.oracle,args.oracle_sha256)
    original_templates={role:list(item["template"]) for role,item,_,_ in gemms}
    gemms=[(role,{**item,"template":tile_variant.specialize_template(item["template"],args.tile)},extra,
            tile_variant.specialize_tma(item["template"],recipes,args.tile))
           for role,item,extra,recipes in gemms]
    glue=io.regular(table_overlay.HERE/"glue.cu");data=io.regular(table_overlay.HERE/"data.hpp")
    io.require(io.digest(glue)==GLUE_SHA and io.digest(data)==DATA_SHA,"resident reviewed glue/data changed")
    io.require(oracle.aot.nvcc_version(cuda)=="13.0.88","resident compiler differs")
    output=args.output.absolute()
    io.require(not output.exists() and not any(p.is_symlink() for p in (output,*output.parents)) and output.parent.is_dir(),
               "resident output must be a new non-symlink directory")
    includes=[deep]
    if args.cutlass_include is not None:includes.append(args.cutlass_include.resolve(strict=True))
    io.require(any((p/"cutlass/arch/barrier.h").is_file() and (p/"cute/arch/copy_sm90_tma.hpp").is_file() for p in includes),
               "actual CUTLASS/CUTE headers missing; supply --cutlass-include")
    stage=prepare_stage(output,args.stage_name)
    for d in ("include","sources","binaries","logs","licenses"):(stage/d).mkdir()
    io.write_new(stage/"include"/(kernel_name+".cuh"),candidate)
    io.write_new(stage/"include/data.hpp",data);io.write_new(stage/"sources/glue.cu",glue)
    io.write_new(stage/"overlay.diff",patch)
    for name in ("LICENSE.deepgemm.txt","LICENSE.vllm.txt","LICENSE.cutlass.txt"):
        io.write_new(stage/"licenses"/name,io.regular(io.REPO/"third_party/native-kernels"/name,65536))
    compiled=[]
    for role,item,_,_ in gemms:
        text=f'#include <{kernel_name}.cuh>\nusing namespace deep_gemm;\n'
        text+=f'static void __instantiate_kernel(){{ auto ptr=reinterpret_cast<void*>(&{kernel_name}<\n'
        text+=', '.join(item["template"])+'>); }\n'
        p=stage/"sources"/(role+".cu");io.write_new(p,text.encode());compiled.append((role,p,list(base.GEMM_OPTIONS)))
    compiled.append(("glue",stage/"sources/glue.cu",["--std=c++20","-O3","-arch=sm_120"]))
    products={};commands=[];dependencies={};compiler_seeds={}
    for role,src,options in compiled:
        binary=stage/"binaries"/(role+".cubin");dep=stage/"logs"/(role+".d")
        # NVCC13.0 --frandom-seed controls otherwise random internal symbols.
        # Use content/role only: no staging paths, clocks or process identity.
        # https://docs.nvidia.com/cuda/archive/13.0.0/cuda-compiler-driver-nvcc/index.html#frandom-seed-frandom-seed
        seed_inputs={"role":role,"source_sha256":io.digest(io.regular(src)),"overlay_sha256":admission["overlay_sha256"]}
        seed_digest=io.digest(oracle.aot.canonical_json(seed_inputs));seed="0x"+seed_digest[:8]
        io.require(all(row["seed"]!=seed for row in compiler_seeds.values()),"translation-unit random seeds collide")
        compiler_seeds[role]={"inputs":seed_inputs,"derivation_sha256":seed_digest,"seed":seed,
                              "derivation":"first32bits(SHA256(canonical_json(inputs))) as numeric hex"}
        argv=[cuda/"bin/nvcc",src.relative_to(stage),"-cubin","-o",binary.relative_to(stage),*options,
              "--frandom-seed="+seed,"-Iinclude",*["-I"+str(p) for p in includes],
              "-I"+str(io.REPO/"runtime/include"),"-MD","-MF",dep.relative_to(stage),"-v"]
        commands.append(compile_in_stage(argv,stage/"logs"/(role+"-nvcc.log"),stage))
        for p in compile_dependencies(dep,stage):
            raw=io.regular(p,32*1024*1024);row={"bytes":len(raw),"sha256":io.digest(raw)}
            io.require(str(p) not in dependencies or dependencies[str(p)]==row,"dependency changed across compiles")
            dependencies[str(p)]=row
        kind=oracle.aot.inspect_single_elf_no_ptx(cuda,binary);entries=oracle.aot.kernel_entry_symbols(cuda,binary)
        io.require(tuple(sorted(entries))==ENTRIES if role=="glue" else len(entries)==1 and kernel_name in entries[0],
                   "resident native entries differ")
        sass=stage/"logs"/(role+".sass.txt");elf=stage/"logs"/(role+".elf.txt")
        commands.append(base.run([cuda/"bin/cuobjdump","-sass",binary],sass))
        commands.append(base.run([cuda/"bin/cuobjdump","-elf",binary],elf))
        text=io.regular(sass,16*1024*1024).decode()
        io.require(all(e in text for e in entries) and re.search(r"/\*[0-9a-fA-F]+\*/",text),"actual resident SASS missing")
        elf_text=io.regular(elf,16*1024*1024).decode()
        if role!="glue":
            bounds=re.findall(r"Attribute:\s*EIATTR_MAX_THREADS\s+Format:\s*EIFMT_SVAL\s+Value:\s*(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)",elf_text)
            io.require(len(bounds)==1 and [int(v,16) for v in bounds[0]]==[tile["threads"],1,1],
                       "actual ELF thread bound differs from the selected tile")
        products[role]={"entry":entries[0] if role!="glue" else list(entries),"binary":kind,
            "cubin":str(binary.relative_to(stage)),"cubin_sha256":io.digest(io.regular(binary)),
            "actual_parameters":parameters(elf_text,args.addressing) if role!="glue" else None,
            "actual_max_threads":[tile["threads"],1,1] if role!="glue" else None}
    header='#pragma once\n#include "artifact_contract.hpp"\n'
    header+=f'#ifndef MIRAGE_QWEN3_RESIDENT_AFFINE\n#define MIRAGE_QWEN3_RESIDENT_AFFINE {int(affine)}\n'
    header+=f'#elif MIRAGE_QWEN3_RESIDENT_AFFINE != {int(affine)}\n#error "Resident artifact addressing differs from compiled Plugin"\n#endif\n'
    full_clear=int(tile["full_clear_required"])
    header+=f'#ifndef MIRAGE_QWEN3_RESIDENT_FULL_CLEAR\n#define MIRAGE_QWEN3_RESIDENT_FULL_CLEAR {full_clear}\n'
    header+=f'#elif MIRAGE_QWEN3_RESIDENT_FULL_CLEAR != {full_clear}\n#error "Resident tile padding contract differs from compiled Plugin"\n#endif\n'
    header+='namespace mirage::backends::qwen3_moe_resident::routed_embedded {\n'
    header+=f'inline constexpr bool resident_affine={str(affine).lower()};\n'
    for role,item,_,recipes in gemms:
        header+=base.embed.array("resident_"+role+"_cubin",io.regular(stage/products[role]["cubin"]))
        maps=[]
        for i,(dims,box,stride,element,swizzle) in enumerate(recipes):
            dims=list(dims)
            if i in (0,4):dims[1]=512
            if i==2:dims[0]=512;stride=2048
            maps.append("{{"+",".join(map(str,dims))+"},{"+",".join(map(str,box))+"},"+",".join(map(str,(stride,element,swizzle)))+"}")
        header+=f'inline constexpr GemmArtifact resident_{role}{{resident_{role}_cubin,"{products[role]["entry"]}",'
        header+=f'{item["template"][1]},{item["template"][2]},{tile["smem_bytes"]},{{{{'+','.join(maps)+'}},'+str(tile["threads"])+'};\n'
    header+=base.embed.array("resident_glue_cubin",io.regular(stage/products["glue"]["cubin"]))+'}\n'
    io.write_new(stage/"qwen_resident_artifacts.hpp",header.encode())
    for p,row in dependencies.items():
        raw=io.regular(Path(p),32*1024*1024);io.require(row=={"bytes":len(raw),"sha256":io.digest(raw)},"resident dependency changed after compile")
    for p,sha in pins.items():io.require(io.digest(io.regular(p))==sha,"native source changed during resident Build")
    for p,sha in tool_sources.items():io.require(io.digest(io.regular(Path(p)))==sha,"resident Build tool source changed")
    artifacts={}
    for p in sorted(stage.rglob("*")):
        if p.is_dir():continue
        raw=io.regular(p,32*1024*1024);artifacts[str(p.relative_to(stage))]={"bytes":len(raw),"sha256":io.digest(raw)}
    receipt={"schema_version":1,"kind":"qwen3-private-resident-grouped-build","header":"qwen_resident_artifacts.hpp",
      "header_sha256":io.digest(header.encode()),"source_admission":admission,"products":products,"commands":commands,
      "compiler_seeds":compiler_seeds,"addressing":args.addressing,"resident_affine":affine,
      "tile":tile,"tile_source_admission":tile_admission,"full_output_clear_required":bool(full_clear),
      "original_oracle_templates":original_templates,
      "compiled_templates":{role:item["template"] for role,item,_,_ in gemms},
      "smem_bound_kind":"ceil256 of reviewed source layout; conservative allocation, not a Driver measurement",
      "tool_sources":tool_sources,"nvcc_version":"13.0.88","nvcc_sha256":io.digest(io.regular(cuda/"bin/nvcc",128*1024*1024)),
      "build_environment":{k:os.environ.get(k) for k in ("NVCC_CCBIN","CUDAHOSTCXX","CC","CXX")},
      "dependencies":dependencies,"artifacts":artifacts,"actual_compile_staging_root":str(stage),
      "stage_name":args.stage_name,"stage_creation":"exclusive-mkdir" if args.stage_name is not None else "mkdtemp",
      "oracle_sha256":args.oracle_sha256,"model_revision":record["model_revision"],"glue_source_sha256":GLUE_SHA,"data_source_sha256":DATA_SHA,
      "device_table_bytes":3072 if affine else 68608,"host_weight_map_bytes":512 if affine else 0,
      "status_is_caller_owned":True,"cuda_context_created":False,"native_numeric_passed":False}
    raw=oracle.aot.canonical_json(receipt)+b"\n";io.write_new(stage/"receipt.json",raw)
    oracle.aot.publish_staging_directory(stage,output)
    return {"receipt_sha256":io.digest(raw),"header_sha256":io.digest(header.encode()),"output":str(output),"native_numeric_passed":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("deepgemm-include","cuda-root","oracle","output"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--oracle-sha256",required=True);p.add_argument("--cutlass-include",type=Path)
    p.add_argument("--addressing",choices=("global","affine"),default="global",
                   help="Explicit native weight addressing; affine requires all128 actual Blocks to have one positive stride")
    p.add_argument("--tile",choices=("retained","m32n128s3","m32n256s2","m64n256s2e32","m64n192s2e32"),default="retained",
                   help="Explicit offline GEMM tile; compact scheduler requires affine addressing")
    p.add_argument("--stage-name",help="Optional exclusive basename under output parent; use only with isolated output mounts")
    args=p.parse_args()
    try:print(json.dumps(build(args),sort_keys=True))
    except (OSError,ValueError,KeyError,TypeError,io.MirageError,oracle.aot.AotFreezeError,base.subprocess.SubprocessError) as e:
        p.exit(1,f"resident Build rejected: {e}\n")


if __name__=="__main__":main()

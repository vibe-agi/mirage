"""Build and embed the frozen Qwen addressing-only indirect CUDA candidate.

Compiler-only (NVCC/cuobjdump), no CUDA context, Torch, weights or model run.
The immutable root is published only after ELF/SASS/parameter/source checks.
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

sys.path.insert(0,str(overlay.HERE.parent/"tools"))
import embed
import oracle

GLUE_SHA="98bbf9f6baff627d8ac8d0673ee152f90a2f44259fe2360c691a2151b17ab7d8"
OLD_GLUE_SHA="819fb679d088e62b191e030620312298e0ff30fe522598c125ba859f315b1d5b"
GLUE_ENTRIES=("mirage_qwen_indirect_quantize","mirage_qwen_indirect_swiglu")
GEMM_OPTIONS=("-std=c++20","--diag-suppress=39,161,174,177,186,940",
  "--ptxas-options=--register-usage-level=10","--ptxas-options=--verbose,--warn-on-local-memory-usage",
  "-gencode=arch=compute_120f,code=sm_120f",
  "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
  "-O3","--expt-relaxed-constexpr","--expt-extended-lambda")
require=overlay.require


def run(argv,log):
    # A timeout/failure leaves this private staging/log for diagnosis, not a
    # published success root. No shell expansion or unbounded output capture.
    with log.open("xb") as stream:
        result=subprocess.run([str(x) for x in argv],stdout=stream,stderr=subprocess.STDOUT,timeout=240,check=False)
        stream.flush();os.fsync(stream.fileno())
    require(result.returncode==0,f"command failed exit{result.returncode}: {log}")
    return {"argv":[str(x) for x in argv],"exit_code":result.returncode,"log":log.name,
            "log_sha256":overlay.digest(overlay.regular(log,16*1024*1024))}


def parameters(elf_dump):
    # Read the actual cubin's EIATTR_KPARAM_INFO, not a predicted C++ packing.
    # Each GEMM cubin is separately required to have exactly one entry.
    result=[]
    number=r"(0x[0-9a-fA-F]+|[0-9]+)"
    for block in elf_dump.split("Attribute:"):
        if not block.lstrip().startswith("EIATTR_KPARAM_INFO"):continue
        values=[]
        for name in ("Ordinal","Offset","Size"):
            found=re.findall(name+r"\s*:\s*"+number,block)
            require(len(found)==1,"unrecognized actual CUDA parameter metadata")
            values.append(int(found[0],0))
        result.append(dict(zip(("ordinal","offset","bytes"),values)))
    result.sort(key=lambda x:x["ordinal"])
    sizes=[8]*7+[4]*6+[128,2048,128,128]
    require([x["ordinal"] for x in result]==list(range(17)) and [x["bytes"] for x in result]==sizes,
            "actual GEMM does not expose the required17 parameter sizes")
    end=0
    for row,size in zip(result,sizes):
        alignment=128 if row["ordinal"]>=13 else size
        require(row["offset"]>=end and row["offset"]%alignment==0,"actual parameter packing overlaps/misaligns")
        end=row["offset"]+size
    require(end<=4096,"actual parameter footprint exceeds4KiB")
    return result


def dependencies(path):
    text=overlay.regular(path,4*1024*1024).decode().replace("\\\n"," ")
    require(":" in text,"NVCC did not emit a dependency target")
    names=shlex.split(text.split(":",1)[1])
    require(names,"NVCC dependency list is empty")
    return [Path(name).resolve(strict=True) for name in names]


def build(args):
    tools=(Path(__file__).resolve(),overlay.HERE/"overlay.py",Path(embed.__file__).resolve(),
           Path(oracle.__file__).resolve(),Path(oracle.prep.__file__).resolve(),Path(oracle.aot.__file__).resolve(),
           overlay.REPO/"src/mirage/io_reader.py")
    tool_sources={str(p):overlay.digest(overlay.regular(p)) for p in tools}
    deep=args.deepgemm_include.resolve(strict=True)
    source=deep/"deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
    source_raw=overlay.regular(source)
    candidate,admission,patch=overlay.transform(source_raw)
    source_pins={source:overlay.SOURCE_SHA,
      deep/"deep_gemm/scheduler/gemm.cuh":overlay.SCHEDULER_SHA,
      deep/"deep_gemm/common/tma_copy.cuh":overlay.TMA_COPY_SHA}
    for path,sha in source_pins.items():require(overlay.digest(overlay.regular(path))==sha,"actual native dependency differs: "+str(path))
    record,_,gemms=embed.capture(args.oracle,args.oracle_sha256)
    glue_source=overlay.regular(overlay.HERE/"glue.cu")
    require(overlay.digest(glue_source)==GLUE_SHA and
      overlay.digest(overlay.regular(overlay.HERE.parent/"cuda/glue.cu"))==OLD_GLUE_SHA,"admitted glue arithmetic source changed")
    cuda=args.cuda_root.resolve(strict=True)
    require(oracle.aot.nvcc_version(cuda)=="13.0.88","actual CUDA compiler differs from13.0.88")
    output=args.output.absolute()
    require(not output.exists() and not any(p.is_symlink() for p in (output,*output.parents)),"output exists/traverses symlink")
    require(output.parent.is_dir(),"output parent must already exist")
    stage=Path(tempfile.mkdtemp(prefix="mirage-indirect-stage.",dir=output.parent)).resolve()
    for name in ("include","sources","binaries","logs","licenses"):(stage/name).mkdir()
    overlay.write_new(stage/"include/mirage_sm120_indirect_fp8_gemm.cuh",candidate)
    overlay.write_new(stage/"overlay.diff",patch)
    overlay.write_new(stage/"sources/glue.cu",glue_source)
    for name in ("LICENSE.deepgemm.txt","LICENSE.vllm.txt","LICENSE.cutlass.txt"):
        overlay.write_new(stage/"licenses"/name,overlay.regular(overlay.REPO/"third_party/native-kernels"/name,65536))
    includes=[deep]
    if args.cutlass_include is not None:includes.append(args.cutlass_include.resolve(strict=True))
    require(any((p/"cutlass/arch/barrier.h").is_file() and (p/"cute/arch/copy_sm90_tma.hpp").is_file() for p in includes),
            "actual CUTLASS/CUTE includes are missing; supply the installed include root explicitly")
    commands=[];all_dependencies={};compiled=[]
    for name,item,_,recipes in gemms:
        source_text='#include <mirage_sm120_indirect_fp8_gemm.cuh>\nusing namespace deep_gemm;\n'
        source_text+='static void __instantiate_kernel() {\n    auto ptr = reinterpret_cast<void*>(&mirage_sm120_indirect_fp8_gemm<\n        '
        source_text+=', '.join(item["template"])+'>);\n}\n'
        path=stage/"sources"/(name+".cu");overlay.write_new(path,source_text.encode())
        compiled.append((name,path,list(GEMM_OPTIONS),item,recipes))
    compiled.append(("glue",stage/"sources/glue.cu",["--std=c++20","-O3","-arch=sm_120"],None,None))
    products={}
    for name,path,options,item,recipes in compiled:
        cubin=stage/"binaries"/(name+".cubin");dep=stage/"logs"/(name+".d")
        argv=[cuda/"bin/nvcc",path,"-cubin","-o",cubin,*options,
              "-I"+str(stage/"include"),*["-I"+str(p) for p in includes],"-MD","-MF",dep,"-v"]
        commands.append(run(argv,stage/"logs"/(name+"-nvcc.log")))
        for dependency in dependencies(dep):
            raw=overlay.regular(dependency,32*1024*1024)
            all_dependencies[str(dependency)]={"bytes":len(raw),"sha256":overlay.digest(raw)}
        binary=oracle.aot.inspect_single_elf_no_ptx(cuda,cubin)
        entries=oracle.aot.kernel_entry_symbols(cuda,cubin)
        if name=="glue":require(tuple(sorted(entries))==GLUE_ENTRIES,"indirect glue CUDA entries differ")
        else:require(len(entries)==1 and "mirage_sm120_indirect_fp8_gemm" in entries[0],"private GEMM entry differs")
        sass=stage/"logs"/(name+".sass.txt");elf=stage/"logs"/(name+".elf.txt")
        commands.append(run([cuda/"bin/cuobjdump","-sass",cubin],sass))
        commands.append(run([cuda/"bin/cuobjdump","-elf",cubin],elf))
        sass_text=overlay.regular(sass,16*1024*1024).decode()
        require(all(e in sass_text for e in entries) and re.search(r"/\*[0-9a-fA-F]+\*/",sass_text),"missing actual SASS instructions")
        actual_params=parameters(overlay.regular(elf,16*1024*1024).decode()) if name!="glue" else None
        products[name]={"entry":entries[0] if name!="glue" else list(entries),"binary":binary,"actual_parameters":actual_params,
          "cubin":str(cubin.relative_to(stage)),"cubin_sha256":overlay.digest(overlay.regular(cubin)),
          "source":str(path.relative_to(stage)),"source_sha256":overlay.digest(overlay.regular(path))}
    header='#pragma once\n#include "artifact_contract.hpp"\nnamespace mirage::backends::qwen3_moe_resident::routed_embedded {\n'
    for name,item,_,recipes in gemms:
        cubin=overlay.regular(stage/products[name]["cubin"])
        header+=embed.array("indirect_"+name+"_cubin",cubin)
        maps=[]
        for i,(dims,box,stride,element,swizzle) in enumerate(recipes):
            dims=list(dims)
            if i in (0,4):dims[1]=512
            if i==2:dims[0]=512;stride=2048
            maps.append("{{"+",".join(map(str,dims))+"},{"+",".join(map(str,box))+"},"+",".join(map(str,(stride,element,swizzle)))+"}")
        header+=f'inline constexpr GemmArtifact indirect_{name}{{indirect_{name}_cubin,"{products[name]["entry"]}",'
        header+=f'{item["template"][1]},{item["template"][2]},92672,{{{{'+",".join(maps)+'}}};\n'
    header+=embed.array("indirect_glue_cubin",overlay.regular(stage/products["glue"]["cubin"]))
    header+='inline constexpr const char* indirect_quantize_entry="mirage_qwen_indirect_quantize";\n'
    header+='inline constexpr const char* indirect_swiglu_entry="mirage_qwen_indirect_swiglu";\n}\n'
    overlay.write_new(stage/"qwen_indirect_artifacts.hpp",header.encode())
    # Re-read dependencies after all compiles, including the unchanged scheduler
    # and source. Metadata is not substituted for the actual opened file bytes.
    for path,row in all_dependencies.items():
        raw=overlay.regular(Path(path),32*1024*1024)
        require(row=={"bytes":len(raw),"sha256":overlay.digest(raw)},"compile dependency changed: "+path)
    for path,sha in source_pins.items():require(overlay.digest(overlay.regular(path))==sha,"pinned native source changed during build")
    for path,sha in tool_sources.items():require(overlay.digest(overlay.regular(Path(path)))==sha,"Build tool source changed during build")
    artifacts={}
    for path in sorted(stage.rglob("*")):
        if path.is_dir():continue
        raw=overlay.regular(path,32*1024*1024)
        artifacts[str(path.relative_to(stage))]={"bytes":len(raw),"sha256":overlay.digest(raw)}
    receipt={"schema_version":1,"kind":"qwen3-private-indirect-grouped-build","oracle_sha256":args.oracle_sha256,
      "header":"qwen_indirect_artifacts.hpp","header_sha256":overlay.digest(header.encode()),"tool_sources":tool_sources,
      "actual_compile_staging_root":str(stage),
      "model_revision":record["model_revision"],"source_admission":admission,"products":products,"commands":commands,
      "dependencies":all_dependencies,"artifacts":artifacts,"glue_source_sha256":GLUE_SHA,"old_glue_source_sha256":OLD_GLUE_SHA,
      "nvcc_version":"13.0.88","nvcc_sha256":overlay.digest(overlay.regular(cuda/"bin/nvcc",128*1024*1024)),
      "build_environment":{key:os.environ.get(key) for key in ("NVCC_CCBIN","CUDAHOSTCXX","CC","CXX")},
      "declared_deepgemm_revision":overlay.DEEPGEMM_REVISION,"actual_vllm_revision":overlay.VLLM_REVISION,
      "source_head_reconstructed":False,"workspace_footprint":5126144,"public_plugin_abi_changed":False,
      "cuda_context_created":False,"native_numeric_passed":False,"complete_model_passed":False}
    payload=oracle.aot.canonical_json(receipt)+b"\n"
    overlay.write_new(stage/"receipt.json",payload)
    oracle.aot.publish_staging_directory(stage,output)
    return {"receipt_sha256":overlay.digest(payload),"header_sha256":overlay.digest(header.encode()),"output":str(output),
            "native_numeric_passed":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("deepgemm-include","cuda-root","oracle","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--oracle-sha256",required=True);p.add_argument("--cutlass-include",type=Path)
    a=p.parse_args()
    try:print(json.dumps(build(a),sort_keys=True))
    except (OSError,ValueError,KeyError,TypeError,overlay.MirageError,oracle.aot.AotFreezeError,subprocess.SubprocessError) as e:
        p.exit(1,f"indirect Build rejected: {e}\n")


if __name__=="__main__":main()

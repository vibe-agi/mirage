"""One normal pinned-provider batch reference using eight already-admitted Blocks.

No new weights, finalizer, easier numerical provider, or full-model claim. The
original provider chooses its batch specialization normally; keep its cache
source/cubin for diagnosis rather than assuming M1 tiles prove batch parity.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import struct
import sys
import embed
import oracle
import measure as prep


def run(args):
    old, _, _=embed.capture(args.m1_oracle,args.m1_oracle_sha256)
    _,blocks,_=oracle.load_inputs(args.inputs,old["inputs_sha256"])
    oracle.require(not args.output.exists() and not any(p.is_symlink() for p in (args.output,*args.output.parents)),
                   "new batch output must not exist or traverse symlinks")
    cuda=args.cuda_root.resolve(strict=True)
    oracle.require(oracle.aot.nvcc_version(cuda)=="13.0.88","CUDA compiler differs")
    args.output.mkdir()
    os.environ.update(DG_JIT_CACHE_DIR=str(args.output/"dg-cache"),DG_JIT_USE_NVRTC="0",DG_JIT_DEBUG="1",
                      DG_JIT_PRINT_COMPILER_COMMAND="1",DG_JIT_NVCC_COMPILER=str(cuda/"bin/nvcc"))
    import torch
    import vllm
    import vllm.utils.deep_gemm as dg
    from vllm.model_executor.layers.quantization.utils import fp8_utils as fp8
    from vllm.model_executor.layers.fused_moe import deep_gemm_utils as moe
    from vllm.model_executor.layers.fused_moe.utils import moe_kernel_quantize_input
    source=Path(vllm.__file__).resolve().parent
    actual={name:prep.sha(prep.regular(source/name,1024*1024)) for name in oracle.PINS}
    oracle.require(actual==oracle.PINS,"actual reference source changed")
    module=dg._import_deep_gemm()
    oracle.require(module is not None and prep.sha(prep.regular(Path(module._C.__file__).resolve(),256*1024*1024))==oracle.DG_SHA,
                   "reference native extension changed")
    oracle.require(torch.cuda.get_device_capability(0)==(12,1) and
                   torch.cuda.get_device_properties(0).multi_processor_count==48 and dg.is_deep_gemm_e8m0_used(),
                   "reference GB10/E8M0 differs")
    def tensor(raw,dtype,shape):
        return torch.frombuffer(bytearray(raw),dtype=dtype).to("cuda").reshape(shape)
    def packed(raw,n,k):
        return tensor(raw,torch.int32,(n*k,)).as_strided((n,k),(1,n))
    # The old actual eight-Expert Oracle authenticated these exact final bytes.
    # This is only reference-side contiguous setup; Mirage never copies weights.
    w13=torch.zeros((128,1536,2048),device="cuda",dtype=torch.uint8).view(torch.float8_e4m3fn)
    w2=torch.zeros((128,2048,768),device="cuda",dtype=torch.uint8).view(torch.float8_e4m3fn)
    s13=torch.empty_strided((128,1536,4),(6144,1,1536),device="cuda",dtype=torch.int32);s13.zero_()
    s2=torch.empty_strided((128,2048,2),(4096,1,2048),device="cuda",dtype=torch.int32);s2.zero_()
    for eid,b in enumerate(blocks):
        w13[eid].copy_(tensor(b[:3145728],torch.float8_e4m3fn,(1536,2048)))
        s13[eid].copy_(packed(b[3145728:3170304],1536,4))
        w2[eid].copy_(tensor(b[3170304:4743168],torch.float8_e4m3fn,(2048,768)))
        s2[eid].copy_(packed(b[4743168:],2048,2))
    t=args.tokens
    hidden=b"".join(struct.pack("<f",((i*17+token*13)%257-128)/128.0)[2:]
                    for token in range(t) for i in range(2048))
    ids=[prep.ROUTES[(ordinal+token)%8] for token in range(t) for ordinal in range(8)]
    weights=[prep.WEIGHTS[(ordinal+token*3)%8] for token in range(t) for ordinal in range(8)]
    raw_ids=struct.pack(f"<{len(ids)}i",*ids);raw_weights=struct.pack(f"<{len(weights)}f",*weights)
    a=tensor(hidden,torch.bfloat16,(t,2048));eid=tensor(raw_ids,torch.int32,(t,8));weight=tensor(raw_weights,torch.float32,(t,8))
    aq,sf=moe_kernel_quantize_input(a,None,torch.float8_e4m3fn,False,[128,128])
    perm,psf,indices,inverse,alignment=moe.deepgemm_moe_permute(aq,sf,eid,128,None,None)
    first=torch.empty((perm.shape[0],1536),device="cuda",dtype=torch.bfloat16)
    second=torch.empty((perm.shape[0],2048),device="cuda",dtype=torch.bfloat16)
    out=torch.empty((t,2048),device="cuda",dtype=torch.bfloat16)
    with dg.mk_alignment_scope(alignment):
        dg.m_grouped_fp8_gemm_nt_contiguous((perm,psf),(w13,s13),first,indices)
        activation,asf=fp8.silu_mul_quant_fp8_packed_triton(first,group_size=128)
        dg.m_grouped_fp8_gemm_nt_contiguous((activation,asf),(w2,s2),second,indices)
    moe.deepgemm_unpermute_and_reduce(second,eid,weight,inverse,None,out)
    torch.cuda.synchronize()
    flat=inverse.reshape(-1).to(torch.int64);flat_cpu=flat.cpu().tolist();index_cpu=indices.cpu().tolist()
    oracle.require(len(set(flat_cpu))==t*8 and all(0<=p<len(index_cpu) for p in flat_cpu),"invalid native permutation")
    selected={p:ids[i] for i,p in enumerate(flat_cpu)}
    oracle.require(all(e==selected.get(i,-1) for i,e in enumerate(index_cpu)),"native permutation has extra/missing valid rows")
    unique=list(dict.fromkeys(ids));last=unique[-1]
    last_positions=[i for i,e in enumerate(ids) if e==last]
    last_rows=flat.index_select(0,torch.tensor(last_positions,device="cuda",dtype=torch.int64))
    artifacts={}
    for name,raw in (("hidden.bf16.raw",hidden),("ids.i32.raw",raw_ids),("weights.f32.raw",raw_weights)):
        artifacts[name]=prep.write(args.output/name,raw)
    for name,value in (("input.fp8.raw",aq),("input-scale.f32.raw",sf),
        ("last-gate.bf16.raw",first.index_select(0,last_rows)),("last-activation.fp8.raw",activation.index_select(0,last_rows)),
        ("last-scale.i32.raw",asf.index_select(0,last_rows)),("routes.bf16.raw",second.index_select(0,flat)),
        ("expected.bf16.raw",out)):
        raw=value.contiguous().view(torch.uint8).cpu().numpy().tobytes()
        artifacts[name]=prep.write(args.output/name,raw)
    kernels={}
    for path in sorted((args.output/"dg-cache/cache").glob("*/kernel.cu")):
        for file in (path,path.with_suffix(".cubin")):
            raw=prep.regular(file,8*1024*1024)
            kernels[str(file.relative_to(args.output))]={"bytes":len(raw),"sha256":prep.sha(raw)}
    record={"schema_version":1,"kind":"qwen3-routed-normal-batch-reference","model_revision":prep.REVISION,
      "m1_oracle_sha256":args.m1_oracle_sha256,"inputs_sha256":old["inputs_sha256"] ,"tokens":t,"capacity":1024,
      "source_hashes":actual,"deepgemm_extension_sha256":oracle.DG_SHA,"unique_experts":unique,
      "valid_counts":{str(e):ids.count(e) for e in unique},"last_expert":last,"last_expert_ordinals":last_positions,
      "actual_m_sum":perm.shape[0],"actual_alignment":alignment,"artifacts":artifacts,"native_kernel_artifacts":kernels,
      "cuda_synchronized":True,"original_grouped_provider":True,"mirage_numeric_passed":False,"full_model_passed":False}
    prep.write(args.output/"reference.pending.json",oracle.aot.canonical_json(record)+b"\n")
    (args.output/"reference.pending.json").rename(args.output/"reference.json")
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("inputs","m1-oracle","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--m1-oracle-sha256",required=True)
    p.add_argument("--tokens",type=int,choices=(1,65,1024),required=True)
    p.add_argument("--cuda-root",type=Path,default=Path("/usr/local/cuda"))
    args=p.parse_args()
    try:
        r=run(args)
        print(json.dumps({"reference_sha256":prep.sha(prep.regular(args.output/"reference.json",1024*1024)),
                          "tokens":r["tokens"],"actual_m_sum":r["actual_m_sum"],"mirage_numeric_passed":False},sort_keys=True))
    except (OSError,ValueError,KeyError,TypeError,prep.MirageError,oracle.aot.AotFreezeError) as error:
        p.exit(1,f"Qwen batch reference rejected: {error}\n")


if __name__=="__main__":main()

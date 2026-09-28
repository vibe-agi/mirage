"""Offline freeze of installed vLLM inverse-RoPE/FP8 quant + WO-A witnesses.

Uses a real frozen layer-0 sparse output at several supplied rotary positions.
Nonzero positions test the operator, NOT a full autoregressive layer trajectory.
Triton is only a build tool; the produced executable loads a cubin with Driver API.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import re
import tempfile

from freeze_woa import REFERENCE_SHA, aot, regular, validate_reference


def freeze(reference: Path, sparse_reference: Path, output: Path) -> None:
    import torch
    import triton
    from vllm.utils.deep_gemm import fp8_einsum
    from vllm.third_party.deep_gemm import _C as native
    from vllm_hc_numeric_probe import raw
    ref = validate_reference(reference)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be a new child directory")
    if any(p.is_symlink() for p in (output.parent,*output.parent.parents)):
        raise ValueError("output parent contains a symlink")
    quant = importlib.import_module("vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant")
    if (aot.file_sha256(Path(quant.__file__)) != ref["upstream"][quant.__name__] or
            aot.file_sha256(Path(native.__file__)) != ref["upstream"][native.__name__] or
            triton.__version__ != "3.6.0"):
        raise ValueError("frozen quant provider/compiler differs")
    sparse_meta = regular(sparse_reference / "receipt.json", 1024 * 1024)
    if aot.sha256(sparse_meta) != ref["reference_receipt_sha256"]:
        raise ValueError("original sparse input reference differs")
    row = next(r for r in json.loads(sparse_meta)["artifacts"] if r["role"] == "sparse_output_bf16")
    data = regular(sparse_reference / "sparse_output_bf16.bin", 65536)
    if aot.sha256(data) != row["sha256"] or len(data) != 65536:
        raise ValueError("original sparse output differs")
    attention = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(1,64,512).cuda()
    frequencies = 1.0 / (10000.0 ** (torch.arange(32, device="cuda").float() / 32))
    phase = torch.outer(torch.arange(128, device="cuda").float(), frequencies)
    cs = torch.cat((phase.cos(), phase.sin()), -1).contiguous()
    position = torch.zeros(1, device="cuda", dtype=torch.int64)
    x = torch.empty((4,1,4096), device="cuda", dtype=torch.float8_e4m3fn)
    scale = torch.empty(128, device="cuda", dtype=torch.int32)
    staging = Path(tempfile.mkdtemp(prefix=".v4-woa-quant-", dir=output.parent))
    artifacts = {}

    def save(name, payload):
        (staging / name).write_bytes(payload)
        artifacts[name] = {"bytes": len(payload), "sha256": aot.sha256(payload)}

    save("cos_sin.fp32.bin", raw(cs))
    cases = []
    compiled = None
    for rank in (0,1):
        q = attention[:,rank*32:(rank+1)*32].contiguous()
        save(f"rank{rank}_sparse.bf16.bin", raw(q))
        w = torch.frombuffer(bytearray(regular(reference/f"rank{rank}_weight.bin",16777216)),
                             dtype=torch.float8_e4m3fn).reshape(4,1024,4096).cuda()
        s = torch.frombuffer(bytearray(regular(reference/f"rank{rank}_weight_scale.bin",131072)),
                             dtype=torch.int32).cuda().as_strided((4,1024,8),(8192,1,1024))
        for pos in (0,1,3,127):
            position.fill_(pos)
            actual_x, actual_s = quant.fused_inv_rope_fp8_quant(q,position,cs,4,8,tma_aligned_scales=True)
            scale_storage = torch.empty(0,device="cuda",dtype=torch.uint8).set_(
                actual_s.untyped_storage(),0,(512,),(1,))
            expected = torch.empty((1,4,1024),device="cuda",dtype=torch.bfloat16)
            fp8_einsum("bhr,hdr->bhd",(actual_x,actual_s),(w,s),expected,recipe=(1,1,128))
            compiled = quant._fused_inv_rope_fp8_quant_per_head[(4,32)](
                q,position,cs,x,scale,1,heads_per_group=8,o_stride_token=16384,
                o_stride_head=512,cache_stride_pos=64,fp8_stride_group=4096,
                fp8_stride_token=4096,scale_stride_group=32,scale_stride_k=4,
                fp8_max=448.0,eps=1e-10,QUANT_GROUP_SIZE=128,CHUNKS_PER_HEAD=4,
                ROPE_START=64,HALF_ROPE=32,TMA_ALIGNED_SCALES=True,USE_GDC=True,
                launch_pdl=True,num_stages=1)
            if raw(x) != raw(actual_x) or raw(scale) != raw(scale_storage):
                raise ValueError("explicit frozen invocation differs from installed serving API")
            keys = [f"rank{rank}_p{pos}_{suffix}.bin" for suffix in ("fp8","scale","bf16")]
            for key,value in zip(keys,(raw(actual_x),raw(scale_storage),raw(expected))):
                save(key,value)
            if pos==0:
                for name,value in (("input",raw(actual_x)),("input_scale",raw(scale_storage)),
                                   ("serving_output",raw(expected))):
                    if aot.sha256(value)!=ref["artifacts"][f"rank{rank}_{name}"]["sha256"]:
                        raise ValueError("original position-0 WO-A boundary changed")
            cases.append({"rank":rank,"position":pos,"artifacts":keys})
    metadata = compiled.metadata
    if (metadata.shared,metadata.num_warps,metadata.num_ctas,metadata.global_scratch_size,
            metadata.profile_scratch_size,metadata.launch_pdl)!=(16,4,1,0,0,True):
        raise ValueError("native quant launch metadata differs")
    image=compiled.asm["cubin"]
    signature=compiled.asm["ptx"].split(".visible .entry "+compiled.name+"(")[1].split(")")[0]
    if re.findall(r"\.param \.(u\d+)",signature)!=["u64"]*5+["u32"]*8+["u64"]*2:
        raise ValueError("quant compiled parameter types differ")
    save("quant.cubin",image)
    save("quant.ptx",compiled.asm["ptx"].encode())  # Build evidence only; never loaded online.
    elf = aot.inspect_single_elf_no_ptx(Path("/usr/local/cuda"),staging/"quant.cubin","sm_121a")
    if aot.kernel_entry_symbols(Path("/usr/local/cuda"),staging/"quant.cubin")!=(compiled.name,):
        raise ValueError("unexpected quant kernel entries")
    save("LICENSE.vllm.txt",regular(Path(__file__).resolve().parents[3]/
        "third_party/native-kernels/LICENSE.vllm.txt",32768))
    triton_license=next(Path(triton.__file__).parent.parent.glob("triton-*.dist-info/licenses/LICENSE"))
    save("LICENSE.triton.txt",regular(triton_license,32768))
    header=["#pragma once\n#include <cstddef>\n#include <cstdint>\nnamespace woa_quant_frozen {\n",
            f'inline constexpr char entry[]="{compiled.name}";\n',
            "alignas(16) inline constexpr unsigned char cubin[]={\n"]
    header += [",".join(str(v) for v in image[i:i+24])+",\n" for i in range(0,len(image),24)]
    header += ["};\nstruct Artifact{const char* file;std::size_t bytes;const char* sha;};\n"]

    def descriptor(key):
        return '{"'+key+'",'+str(artifacts[key]["bytes"])+',"'+artifacts[key]["sha256"]+'"}'

    header.append("inline constexpr Artifact rotary="+descriptor("cos_sin.fp32.bin")+";\n")
    header.append("inline constexpr Artifact sparse[2]={"+",".join(descriptor(f"rank{r}_sparse.bf16.bin") for r in (0,1))+"};\n")
    header.append("struct Case{int rank;std::int64_t position;Artifact expected[3];};\ninline constexpr Case cases[]={\n")
    for case in cases:
        header.append("{"+str(case["rank"])+","+str(case["position"])+",{"+
                      ",".join(descriptor(k) for k in case["artifacts"])+"}},\n")
    header.append("};\n}\n")
    save("woa_quant_aot.hpp","".join(header).encode())
    receipt={"schema_version":1,"kind":"v4-serving-woa-quant-m1-aot",
             "scope":"real position-0 sparse input reused at supplied rotary positions; not full-layer trajectory",
             "reference_sha256":REFERENCE_SHA,"quant_provider_sha256":aot.file_sha256(Path(quant.__file__)),
             "script_sha256":aot.file_sha256(Path(__file__)),"triton":"3.6.0",
             "torch":torch.__version__,"grid":[4,32,1],"block":[128,1,1],
             "smem_bytes":16,"pdl":True,"scratch_bytes":0,"binary":elf,
             "entry":compiled.name,"rotary_fixture":{"base":10000,"positions":128},
             "cases":cases,"artifacts":artifacts}
    (staging/"receipt.json").write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n")
    aot.publish_staging_directory(staging,output)
    print(json.dumps({"receipt_sha256":aot.file_sha256(output/"receipt.json"),
                      "cubin_sha256":aot.sha256(image)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reference","sparse_reference","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    freeze(args.reference,args.sparse_reference,args.output)

"""Offline admission of one complete batch reference before emitting probe stdin."""
import argparse
import json
from pathlib import Path
import struct
import sys
import embed
import oracle
import measure as prep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--reference-sha256",required=True)
    a=p.parse_args()
    try:
        raw=prep.regular(a.reference,1024*1024)
        oracle.require(prep.sha(raw)==a.reference_sha256,"batch reference SHA differs")
        r=json.loads(raw);t=r["tokens"]
        oracle.require(r["kind"]=="qwen3-routed-normal-batch-reference" and r["schema_version"]==1 and
          r["model_revision"]==prep.REVISION and r["capacity"]==1024 and type(t) is int and t in (1,65,1024) and
          r["source_hashes"]==oracle.PINS and r["deepgemm_extension_sha256"]==oracle.DG_SHA and
          r["cuda_synchronized"] is True and r["original_grouped_provider"] is True,"batch reference contract differs")
        _,blocks,_=oracle.load_inputs(a.inputs,r["inputs_sha256"])
        sizes={"hidden.bf16.raw":4096*t,"ids.i32.raw":32*t,"weights.f32.raw":32*t,
          "input.fp8.raw":2048*t,"input-scale.f32.raw":64*t,"last-gate.bf16.raw":3072*t,
          "last-activation.fp8.raw":768*t,"last-scale.i32.raw":8*t,"routes.bf16.raw":32768*t,"expected.bf16.raw":4096*t}
        oracle.require(set(r["artifacts"])==set(sizes),"batch artifact coverage differs")
        data={}
        for name,size in sizes.items():
            data[name]=prep.regular(a.reference.parent/name,64*1024*1024)
            oracle.require(len(data[name])==size and r["artifacts"][name]==
                {"file":name,"bytes":size,"sha256":prep.sha(data[name])},"batch raw artifact changed")
        for name,item in r["native_kernel_artifacts"].items():
            payload=prep.regular(embed.relative(a.reference.parent,name),8*1024*1024)
            oracle.require(item=={"bytes":len(payload),"sha256":prep.sha(payload)},"original batch kernel artifact changed")
        ids=[prep.ROUTES[(ordinal+token)%8] for token in range(t) for ordinal in range(8)]
        weights=[prep.WEIGHTS[(ordinal+token*3)%8] for token in range(t) for ordinal in range(8)]
        oracle.require(data["ids.i32.raw"]==struct.pack(f"<{t*8}i",*ids) and
          data["weights.f32.raw"]==struct.pack(f"<{t*8}f",*weights) and
          r["unique_experts"]==list(prep.ROUTES) and r["last_expert"]==prep.ROUTES[-1] and
          r["valid_counts"]=={str(e):t for e in prep.ROUTES} and
          r["last_expert_ordinals"]==[i for i,e in enumerate(ids) if e==prep.ROUTES[-1]],"batch logical route contract differs")
        ordered=[struct.pack("<I",t),*[data[n] for n in ("hidden.bf16.raw","ids.i32.raw","weights.f32.raw")],*blocks,
          *[data[n] for n in ("input.fp8.raw","input-scale.f32.raw","last-gate.bf16.raw","last-activation.fp8.raw",
                              "last-scale.i32.raw","routes.bf16.raw","expected.bf16.raw")]]
        for payload in ordered:sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()
    except (OSError,ValueError,KeyError,TypeError,prep.MirageError) as error:
        p.exit(1,f"batch replay input rejected: {error}\n")


if __name__=="__main__":main()

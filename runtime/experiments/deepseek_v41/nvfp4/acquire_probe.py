"""Fetch only layer 0/10/35 expert0 NVFP4 tensors from pinned public ranges."""
from __future__ import annotations
import argparse,hashlib,json,math,re,struct
from pathlib import Path
from urllib.request import Request,urlopen
from reference import permute_scales
REVISION='3431dde3247c13b5957f682b1e3c6fcae2566079'
MODEL='nvidia/DeepSeek-V4.1-Flash-NVFP4'
MAX_RANGE=6*1024*1024

def fetch(url,start,end,total):
    size=end-start+1
    if not 0<size<=MAX_RANGE: raise ValueError('range exceeds expert sample bound')
    req=Request(url,headers={'User-Agent':'Mozilla/5.0','Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    with urlopen(req,timeout=60) as response:
        if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':
            raise ValueError('server did not honor exact bounded range')
        if response.headers.get('Content-Encoding','identity')!='identity': raise ValueError('encoded response')
        data=response.read(size+1)
        if len(data)!=size: raise ValueError('wrong range length')
        return data

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(exist_ok=False)
    index=json.loads((args.metadata/'model.safetensors.index.json').read_text())['weight_map']
    receipt=json.loads((args.metadata/'receipt.json').read_text());records=[]
    shards={x['shard']:x for x in receipt['shards']}
    if receipt['model_id']!=MODEL or receipt['revision']!=REVISION: raise ValueError('unpinned metadata')
    for layer in (0,10,35):
        for projection in ('w1','w3','w2'):
            tensors={}
            for role in ('weight','weight_scale','weight_scale_2','input_scale'):
                name=f'layers.{layer}.ffn.experts.0.{projection}.{role}';shard=index[name]
                header=(args.metadata/'headers'/f'{shard}.header.json').read_bytes()
                if hashlib.sha256(header).hexdigest()!=shards[shard]['header_sha256']: raise ValueError('header hash differs')
                entry=json.loads(header)[name];a,b=entry['data_offsets'];start=8+len(header)+a;end=8+len(header)+b-1
                url=f'https://hf-mirror.com/{MODEL}/resolve/{REVISION}/{shard}'
                data=fetch(url,start,end,shards[shard]['file_bytes'])
                path=args.output/f'l{layer}-{projection}-{role}.bin';path.write_bytes(data);tensors[role]=data
                records.append(dict(name=name,shard=shard,range=[start,end],bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),path=path.name,**entry))
            for role in ('weight_scale_2','input_scale'):
                value=struct.unpack('<f',tensors[role])[0]
                if not math.isfinite(value) or value<=0: raise ValueError('invalid scalar scale')
            if any(x>=127 for x in tensors['weight_scale']): raise ValueError('invalid nonnegative E4M3 scale')
            n,k=(5120,2304) if projection=='w2' else (2304,5120)
            physical=permute_scales(tensors['weight_scale'],n,k)
            (args.output/f'l{layer}-{projection}-physical_scale.bin').write_bytes(physical)
            print(layer,projection,'input_scale',struct.unpack('<f',tensors['input_scale'])[0],flush=True)
    (args.output/'receipt.json').write_text(json.dumps(dict(schema_version=1,model_id=MODEL,revision=REVISION,expert=0,layers=[0,10,35],full_model_download=False,tensors=records),indent=2)+'\n')
if __name__=='__main__':main()

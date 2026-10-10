"""Public inputs for the unchanged NVFP4 RoPE compiler; no new math or oracle."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request

from mirage.model_composition import Nvfp4SourceLock
from . import guard

WHEELS = Path(__file__).with_name('literal_wheels.json')
FIXTURES = Path(__file__).resolve().parents[4]/'tests/fixtures'
FULL_SHA = '05106ae8c428f59e11ea3e53aeda4e5fa8e31b554d2b30c652e0f03e074cd1e8'



def publish_layout(output: Path):
    """Extract the public declared layout; this is not a fresh GPU receipt."""
    from mirage.adapters.deepseek_v41_nvfp4_pack import load_nvfp4_kernel_layout
    from runtime.experiments.deepseek_v41.full_target_build.build_package import _write_new
    source = Path(__file__).with_name('probe.cu')
    declarations = re.findall(r'R"JSON\((.*?)\)JSON"',source.read_text(),re.S)
    if len(declarations) != 1:
        raise ValueError('single public layout declaration required')
    body = json.loads(declarations[0])
    data = (json.dumps(body,sort_keys=True,separators=(',',':'))+'\n').encode()
    with tempfile.TemporaryDirectory(prefix='mirage-nvfp4-layout-') as temporary:
        candidate = Path(temporary)/'layout.json'
        candidate.write_bytes(data)
        layout = load_nvfp4_kernel_layout(candidate)
        if layout.layout_sha256 != '297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510':
            raise ValueError('public declared layout pin differs')
    output.parent.mkdir(parents=True,exist_ok=True)
    _write_new(output,data)
    load_nvfp4_kernel_layout(output)
    return {'layout_sha256':layout.layout_sha256,'file_sha256':guard.sha(output),
            'source_sha256':guard.sha(source),'gpu_executed':False}

def prepare_fixtures(output: Path):
    from runtime.experiments.deepseek_v41.full_target_build.build_package import (
        ROPE_PREFIXES, HASH_RECEIPT_SHA, _hash_literals,
    )
    output.mkdir(parents=True,exist_ok=False)
    source = FIXTURES/'deepseek_v41_engram_hash'
    if guard.sha(source/'receipt.json') != HASH_RECEIPT_SHA:
        raise ValueError('public Engram receipt differs')
    target = output/'native-engram-hash/oracle'
    target.mkdir(parents=True)
    receipt = guard.get(source/'receipt.json')
    for row in receipt['artifacts'].values():
        path = guard.regular(source/row['artifact'])
        if path.stat().st_size != row['bytes'] or guard.sha(path) != row['sha256']:
            raise ValueError('public Engram artifact differs')
        shutil.copyfile(path,target/path.name)
    shutil.copyfile(source/'receipt.json',target/'receipt.json')
    _hash_literals(output)
    for name,size,expected in ROPE_PREFIXES:
        path = guard.regular(FIXTURES/'deepseek_v41_rope'/name)
        if path.stat().st_size != size or guard.sha(path) != expected:
            raise ValueError('public RoPE frozen prefix differs')
        destination = output/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,destination)
    return {'fixtures':str(output),'full_rope_sha256':FULL_SHA}


def acquire_wheels(output: Path, seconds: float):
    """Pinned official wheel acquisition; caller separately installs offline."""
    output.mkdir(parents=True,exist_ok=False)
    end = time.monotonic()+seconds
    rows = guard.get(WHEELS)['wheels']
    for row in rows:
        if time.monotonic() >= end:
            raise TimeoutError('wheel acquisition deadline')
        if urllib.parse.urlparse(row['url']).scheme != 'https' or Path(row['filename']).name != row['filename']:
            raise ValueError('public wheel record malformed')
        pending = output/(row['filename']+'.pending')
        h = hashlib.sha256(); count = 0
        with urllib.request.urlopen(row['url'],timeout=min(30,end-time.monotonic())) as response, pending.open('xb') as out:
            while chunk := response.read(1024*1024):
                if time.monotonic() >= end: raise TimeoutError('wheel acquisition deadline')
                out.write(chunk); h.update(chunk); count += len(chunk)
                if count > row['bytes']: raise ValueError('wheel size exceeds pin')
        if count != row['bytes'] or h.hexdigest() != row['sha256']:
            raise ValueError('public wheel differs')
        pending.rename(output/row['filename'])
    return {'files':len(rows),'bytes':sum(r['bytes'] for r in rows),'model_executed':False}


def generate(source: Path, evidence: Path, output: Path, *, source_lock: Nvfp4SourceLock | None = None):
    """Execute only under a separately established finite GPU owner/guard."""
    import torch
    from mirage.adapters import deepseek_v41_nvfp4 as nv
    from mirage.adapters.deepseek_v41_resident import compile_deepseek_v41_rope_literal
    from runtime.experiments.deepseek_v41.full_target_build.build_package import (
        ROPE_POSITIONS, ROPE_ROW_BYTES, ROPE_PREFIXES, _check_rope_prefixes, _write_new, put,
    )
    if torch.__version__ != '2.13.0+cu130' or torch.version.cuda != '13.0' or torch.cuda.get_device_capability() != (12,1):
        raise ValueError('pinned Torch/CUDA/device differs')
    if source_lock is not None:
        from .stage import load_verified_nvfp4_source
        verified = load_verified_nvfp4_source(source,source_lock=source_lock)
        contract = verified.contract
    else:
        inspection = nv._metadata_inspection(source,model_id=nv.MODEL_ID,revision=nv.REVISION)
        audit = nv.audit_nvfp4_index(source,model_id=nv.MODEL_ID,revision=nv.REVISION)
        contract = nv.inspect_deepseek_v41_nvfp4(guard.get(source/'config.json'),
              nv.normalized_nvfp4_inspection(inspection,audit),hf_quant_config=guard.get(source/'hf_quant_config.json'))
    rope = compile_deepseek_v41_rope_literal(contract,ROPE_POSITIONS,device='cuda')
    if len(rope) != 268435456 or hashlib.sha256(rope).hexdigest() != FULL_SHA:
        raise ValueError('full unchanged RoPE literal differs')
    _check_rope_prefixes(evidence,rope)
    prefixes = {}
    for positions in (65536,131072):
        direct = compile_deepseek_v41_rope_literal(contract,positions,device='cuda')
        if direct != rope[:positions*ROPE_ROW_BYTES]: raise ValueError('direct RoPE prefix differs')
        prefixes[str(positions)] = hashlib.sha256(direct).hexdigest()
    receipt = {'schema_version':1,'kind':'deepseek-v41-compressed-rope-literal',
       'positions':ROPE_POSITIONS,'bytes':len(rope),'sha256':FULL_SHA,'row_bytes':ROPE_ROW_BYTES,
       'device':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,
       'frozen_oracle_prefixes':[row[0] for row in ROPE_PREFIXES],'direct_prefix_sha256':prefixes}
    if source_lock is not None:
        from .stage import _check_files
        _check_files(verified.root,verified.identities)
        receipt.update(model_id=source_lock.model_id,revision=source_lock.revision,
                       source_lock_sha256=source_lock.source_sha256)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() or output.with_name(output.name+'.json').exists(): raise ValueError('literal output exists')
    _write_new(output,rope)
    put(output.with_name(output.name+'.json'),receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('fixtures','acquire-wheels','generate','layout'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--evidence',type=Path)
    parser.add_argument('--seconds',type=float,default=3600)
    parser.add_argument("--composition-lock",type=Path)
    args=parser.parse_args()
    from mirage.model_composition import load_composition_lock
    source_lock=load_composition_lock(args.composition_lock).source if args.composition_lock else None
    if args.command == 'layout': result=publish_layout(args.output)
    elif args.command == 'fixtures': result=prepare_fixtures(args.output)
    elif args.command == 'acquire-wheels':
        if not 0 < args.seconds <= 7200: raise ValueError('finite acquisition bound required')
        result=acquire_wheels(args.output,args.seconds)
    else:
        if args.source is None or args.evidence is None: raise ValueError('source and public fixture evidence required')
        result=generate(args.source,args.evidence,args.output,source_lock=source_lock)
    print(json.dumps(result,sort_keys=True))


if __name__ == '__main__': main()

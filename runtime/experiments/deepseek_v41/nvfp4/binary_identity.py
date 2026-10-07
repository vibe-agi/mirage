"""Bind successfully executed probe receipts to native cubin/PTX identities."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path

def _ptx(binary: Path, ptx: Path) -> tuple[bytes, str]:
    if ptx.is_file():
        raw = ptx.read_bytes()
    else:
        # --keep output names differ between Make and Ninja generators.  The
        # linked probe always carries the same PTX, so use cuobjdump as the
        # deterministic fallback when the intermediate path is unavailable.
        raw = subprocess.check_output(['/usr/local/cuda/bin/cuobjdump', '--dump-ptx', str(binary)])
    return raw, raw.decode('utf-8', errors='replace')


def identity(binary: Path, ptx: Path) -> dict:
    ptx_bytes, text = _ptx(binary, ptx)
    instruction='mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3'
    if instruction not in text: raise ValueError('no native blockscaled FP4 in PTX')
    sass=subprocess.check_output(['/usr/local/cuda/bin/cuobjdump','--dump-sass',str(binary)],text=True)
    native=[x.strip() for x in sass.splitlines() if 'QMMA' in x and 'E2M1' in x]
    if not native: native=[x.strip() for x in sass.splitlines() if 'OMMA.SF' in x and 'E2M1' in x]
    if not native: raise ValueError('no native FP4 block-scaled MMA in loaded binary')
    normalized='\n'.join(re.sub(r'/\*.*?\*/','',x).strip() for x in sass.splitlines() if x.strip() and 'Fatbin' not in x and 'code version' not in x)
    return dict(code_arch='sm_121a',hardware_compute_capability='12.1',binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),ptx_sha256=hashlib.sha256(ptx_bytes).hexdigest(),normalized_sass_sha256=hashlib.sha256(normalized.encode()).hexdigest(),native_fp4_sass_count=len(native),native_fp4_sass_example=native[0],ptx_instruction=instruction)

def main():
    p=argparse.ArgumentParser();p.add_argument('--binary',type=Path,required=True);p.add_argument('--ptx',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--probe',type=Path,action='append',default=[]);a=p.parse_args();record=identity(a.binary,a.ptx)
    for path in a.probe:
        result=json.loads(path.read_text())
        if result.get('skipped') is not False or result.get('executed_kernel_count',0)<=0 or not result.get('fp64_oracle') or not result.get('row_invariant'): raise ValueError('probe did not establish native execution and correctness')
        result['binary_identity']=record;path.write_text(json.dumps(result,indent=2)+'\n')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(record, indent=2) + '\n')
if __name__=='__main__':main()

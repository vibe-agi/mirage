"""Verify capture manifest, split the two cases, retain CPU calibration stats."""
import argparse,hashlib,json,struct,math
from pathlib import Path
from reference_fixture import write_fixture

def main():
 p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--samples',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 manifest=json.loads((a.capture/'manifest.json').read_text());a.output.mkdir(exist_ok=False);records=[]
 for entry in manifest['selected']:
  raw=(a.capture/entry['file']).read_bytes();assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256']
  layer=entry['layer'];assert len(raw)==1024*5120*2
  for case,tokens in enumerate((300,2048)):
   data=raw[case*512*5120*2:(case+1)*512*5120*2];path=a.output/f'layer{layer}-input{tokens}.bf16';path.write_bytes(data)
   values=[struct.unpack('<f',struct.pack('<I',b[0]<<16))[0] for b in struct.iter_unpack('<H',data)];assert all(map(math.isfinite,values))
   fixture_dir=a.output/'fixtures'/f'layer{layer}-input{tokens}';fixture_dir.mkdir(parents=True,exist_ok=True)
   reference_sha256=hashlib.sha256((Path(__file__).parent/'reference.py').read_bytes()).hexdigest()
   stats=[]
   for proj in ('w1','w3'):
    scale=struct.unpack('<f',(a.samples/f'l{layer}-{proj}-input_scale.bin').read_bytes())[0];limit=scale*6*448
    write_fixture(values[:5120],scale,fixture_dir/f'{proj}.bin',reference_sha256)
    stats.append(dict(projection=proj,input_scale=scale,calibrated_global_amax=limit,values_exceeding_calibration=sum(abs(v)>limit for v in values),blocks_exceeding_calibration=sum(max(map(abs,values[i:i+16]))>limit for i in range(0,len(values),16))))
   records.append(dict(layer=layer,input_tokens=tokens,rows=512,source_row_start=case*512,path=path.name,sha256=hashlib.sha256(data).hexdigest(),amax=max(map(abs,values)),rms=math.sqrt(sum(v*v for v in values)/len(values)),calibration=stats))
 (a.output/'manifest.json').write_text(json.dumps(dict(schema_version=1,capture_manifest_sha256=hashlib.sha256((a.capture/'manifest.json').read_bytes()).hexdigest(),records=records),indent=2)+'\n')
if __name__=='__main__':main()

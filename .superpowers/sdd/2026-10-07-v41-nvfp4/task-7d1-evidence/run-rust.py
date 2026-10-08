import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

revision=sys.argv[1]
base=Path('/home/null/mirage-nvfp4-20261008')
native=base/('task7d1-native-'+revision)
source=native/'source'
inputs=base/'public-toolchain-inputs'
vendor_receipt=json.loads((inputs/'cargo-vendor-verified.json').read_text())
assert vendor_receipt['package_count']==259
lock=source/'runtime/services/deepseek_v41_agent/Cargo.lock'
assert hashlib.sha256(lock.read_bytes()).hexdigest()==vendor_receipt['lock_sha256']
vendor=base/'public-cargo-vendor-914a7da-r2/output/vendor'
run=base/('task7d1-rust-'+revision)
run.mkdir(exist_ok=False)
output=run/'output';output.mkdir()
config=run/'vendor-config.toml'
config.write_text('[source.crates-io]\nreplace-with = "vendored-sources"\n[source.vendored-sources]\ndirectory = "/deps/vendor"\n')
language=json.loads((base/'public-language-inputs-run1/completion.json').read_text())
image=(inputs/'public-native-toolchain-run1/install2/installed-image.id').read_text().strip()
name='mirage-task7d1-rust-'+revision
cargo=['/opt/rust/bin/cargo']
common=['--locked','--offline','--manifest-path','/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml','--jobs','4','--config','/inputs/config.toml']
commands=[['frontend-build',cargo+['build',*common,'--release','--bin','mirage-model-server'],1500],
 ['main-target',cargo+['test',*common,'--bin','mirage-model-server','target_manifest_schema_','--','--nocapture'],1500],
 ['lib-nvfp4',cargo+['test',*common,'--lib','nvfp4_','--','--nocapture'],1500],
 ['lib-closed',cargo+['test',*common,'--lib','readiness_rejects_unknown_nested_provenance_and_slot_fields','--','--nocapture'],120],
 ['child-provenance',cargo+['test',*common,'--test','cursor_stdio_interop','nvfp4_schema2_child_provenance','--','--nocapture'],1500],
 ['health-provenance',cargo+['test',*common,'--test','resident_http','nvfp4_schema2_health_provenance','--','--nocapture'],1500]]
inner = """import json,pathlib,subprocess,sys,time
root=pathlib.Path('/workspace/output')
for name,argv,limit in json.loads(sys.argv[1]):
    start=time.monotonic()
    with (root/(name+'.stdout')).open('w') as out,(root/(name+'.stderr')).open('w') as err:
        result=subprocess.run(argv,stdout=out,stderr=err,timeout=limit)
    (root/(name+'.json')).write_text(json.dumps({'command':argv,'exit_code':result.returncode,'elapsed_s':time.monotonic()-start},indent=2))
    if result.returncode: raise SystemExit(result.returncode)
"""
command=['docker','run','--rm','--name',name,'--label','mirage.job='+name,'--network','none','--read-only',
    '--user',f'{os.getuid()}:{os.getgid()}','--cpus','6','--memory','12g','--tmpfs','/tmp:rw,size=1g',
    '--workdir','/workspace/src','-e','PATH=/opt/rust/bin:/usr/bin:/bin','-e','CARGO_HOME=/workspace/output/cargo-home',
    '-e','CARGO_TARGET_DIR=/workspace/output/target','-e','CC=/usr/bin/gcc-13','-e','CXX=/usr/bin/g++-13',
    '-e','MIRAGE_CURSOR_CPU_BACKEND=/native/modules/model_runtime/mirage_cursor_backend_harness',
    '-v',str(source)+':/workspace/src:ro','-v',str(output)+':/workspace/output',
    '-v',str(native/'output/native')+':/native:ro',
    '-v',str(vendor)+':/deps/vendor:ro','-v',str(config)+':/inputs/config.toml:ro',
    '-v',language['rust_prefix']+':/opt/rust:ro','--entrypoint','python3',image,'-c',inner,json.dumps(commands)]
(run/'launch.json').write_text(json.dumps({'command':command,'source':revision,'gpu_used':False,
    'vendor_receipt_sha256':hashlib.sha256((inputs/'cargo-vendor-verified.json').read_bytes()).hexdigest(),
    'started_unix':time.time()},indent=2)+'\n')
started=time.monotonic()
with (run/'stdout.log').open('w') as out,(run/'stderr.log').open('w') as err:
    try: result=subprocess.run(command,stdout=out,stderr=err,timeout=7500)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','kill',name],capture_output=True,timeout=20)
        raise
receipt={'source':revision,'exit_code':result.returncode,'elapsed_s':time.monotonic()-started,
         'gpu_used':False,'stderr_tail':(run/'stderr.log').read_text()[-4000:]}
for phase,argv,limit in commands:
    path=output/(phase+'.json')
    if path.exists(): receipt[phase]=json.loads(path.read_text())
    for kind in ['stdout','stderr']:
        path=output/(phase+'.'+kind)
        if path.exists(): receipt[phase+'_'+kind+'_tail']=path.read_text()[-6000:]
if result.returncode==0:
    binary=output/'target/release/mirage-model-server'
    receipt['binary']={'path':str(binary),'bytes':binary.stat().st_size,'sha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
(run/'completion.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))

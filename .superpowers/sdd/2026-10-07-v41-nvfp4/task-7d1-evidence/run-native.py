"""Controller's bounded native build from an immutable export and public inputs."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

revision, archive_sha, archive_size = sys.argv[1:]
assert re.fullmatch('[0-9a-f]{7,40}', revision) and re.fullmatch('[0-9a-f]{64}', archive_sha)
BASE = Path('/home/null/mirage-nvfp4-20261008')
INPUT = BASE / 'public-toolchain-inputs'
archive_path = BASE / ('task7d1-inputs-' + revision) / ('source-' + revision + '.tar.gz')
assert archive_path.stat().st_size == int(archive_size)
assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == archive_sha
RUN = BASE / ('task7d1-native-' + revision)
RUN.mkdir(exist_ok=False)
source = RUN / 'source'; source.mkdir()
with tarfile.open(archive_path) as archive:
    archive.extractall(source, filter='data')
output = RUN / 'output'; output.mkdir()
language = json.loads((BASE / 'public-language-inputs-run1/completion.json').read_text())
assert language['exit_code'] == 0
image = (INPUT / 'public-native-toolchain-run1/install2/installed-image.id').read_text().strip()
provenance = INPUT / 'public-aot-toolchain-provenance.json'
assert hashlib.sha256(provenance.read_bytes()).hexdigest() == '42f5eeb07079a6c3ecc6f6fe5a5393252356e4e4ec9c95af67f1056373b03041'
wheel = INPUT / 'tilelang-0.1.12-cp38-abi3-manylinux_2_34_aarch64.whl'
assert hashlib.sha256(wheel.read_bytes()).hexdigest() == 'a1701eba4ad603d73f1b128b88f6a2350f1b1161729e5b2d1e540a1ec7a82d52'
cutlass = Path('/home/null/mirage-nvfp4-20261007/dependencies/cutlass-0b55a2f691d69981583568fd9eb69687b1f0de8a')
assert (cutlass / 'include/cutlass/cutlass.h').is_file()
targets = ['mirage_deepseek_v41_serve', 'mirage_deepseek_v41_target_manifest_test',
           'mirage_session_backend_service_test', 'mirage_cursor_backend_service_test',
           'mirage_cursor_backend_harness']
configure = ['cmake','-S','/workspace/src/runtime','-B','/workspace/output/native','-G','Unix Makefiles',
    '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_COMPILER=/usr/bin/g++-13',
    '-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.0/bin/nvcc','-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13',
    '-DCMAKE_CUDA_ARCHITECTURES=121a','-DMIRAGE_BUILD_DEEPSEEK_V41_LAYER0_FFN=ON',
    '-DMIRAGE_BUILD_DEEPSEEK_V41_NVFP4=ON','-DMIRAGE_BUILD_DEEPSEEK_V4_ROUTED=OFF',
    '-DMIRAGE_BUILD_RDMA_PEER=OFF','-DMIRAGE_MODEL_RUNTIME_BUILD_CUDA_PLATFORM=ON',
    '-DMIRAGE_CUDA_EXECUTION_PLATFORM_BUILD_CUDART=ON','-DMIRAGE_NVFP4_CODE_ARCH=sm_121a',
    '-DMIRAGE_CUTLASS_SOURCE_DIR=/deps/cutlass','-DMIRAGE_V4_NCCL_ROOT=/opt/nccl',
    '-DMIRAGE_NVTX3_INCLUDE_DIR=/usr/local/cuda-13.0/targets/sbsa-linux/include',
    '-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/deps/json','-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
    '-DMIRAGE_V41_AOT_MODE=source','-DMIRAGE_V41_AOT_ARTIFACT_DIR=/workspace/output/native/resident-aot',
    '-DMIRAGE_V41_AOT_TILELANG_WHEEL=/inputs/tilelang.whl',
    '-DMIRAGE_V41_AOT_HOST_CXX=/usr/bin/g++-13','-DMIRAGE_V41_AOT_TOOLKIT_ROOT=/usr/local/cuda-13.0',
    '-DMIRAGE_V41_AOT_HOST_INCLUDE_ROOTS=/usr/include;/usr/lib/gcc/aarch64-linux-gnu/13',
    '-DMIRAGE_V41_AOT_TOOLCHAIN_PROVENANCE=/metadata/toolchain.json']
build = ['cmake','--build','/workspace/output/native','--parallel','2','--target',*targets]
inner = '''import json,pathlib,subprocess,sys,time
commands = json.loads(sys.argv[1]); root=pathlib.Path('/workspace/output')
for name,argv,limit in commands:
    started=time.monotonic()
    with (root/(name+'.stdout')).open('w') as out,(root/(name+'.stderr')).open('w') as err:
        result=subprocess.run(argv,stdout=out,stderr=err,timeout=limit)
    (root/(name+'.json')).write_text(json.dumps({'command':argv,'exit_code':result.returncode,'elapsed_s':time.monotonic()-started},indent=2)+'\\n')
    if result.returncode: raise SystemExit(result.returncode)
'''
name = 'mirage-task7d1-native-' + revision
command = ['docker','run','--rm','--name',name,'--label','mirage.job='+name,'--network','none','--read-only',
           '--user',f'{os.getuid()}:{os.getgid()}','--cpus','6','--memory','16g',
           '--tmpfs','/tmp:rw,size=2g','--workdir','/workspace/src',
           '-e','PATH=/usr/local/cuda-13.0/bin:/usr/bin:/bin',
           '-e','LIBRARY_PATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib/stubs',
           '-v',str(source)+':/workspace/src:ro','-v',str(output)+':/workspace/output',
           '-v',str(cutlass)+':/deps/cutlass:ro','-v',language['json_source']+':/deps/json:ro',
           '-v',str(wheel)+':/inputs/tilelang.whl:ro','-v',str(provenance)+':/metadata/toolchain.json:ro',
           '--entrypoint','python3',image,'-c',inner,json.dumps([['configure',configure,120],['build',build,1500],['ctest',['ctest','--test-dir','/workspace/output/native','--output-on-failure','-V','-R','^mirage_(deepseek_v41_target_manifest|session_backend_service|cursor_backend_service)_test$'],180]])]
(RUN/'launch.json').write_text(json.dumps({'source':revision,'archive_sha256':archive_sha,'command':command,
    'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'started_unix':time.time(),'gpu_used':False},indent=2)+'\n')
started=time.monotonic()
with (RUN/'stdout.log').open('w') as out,(RUN/'stderr.log').open('w') as err:
    try:
        result=subprocess.run(command,stdout=out,stderr=err,timeout=1900)
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','kill',name],capture_output=True,timeout=30)
        raise
receipt={'exit_code':result.returncode,'elapsed_s':time.monotonic()-started,'gpu_used':False,'source':revision}
for phase in ['configure','build','ctest']:
    path=output/(phase+'.json')
    if path.exists():receipt[phase]=json.loads(path.read_text())
    for kind in ['stdout','stderr']:
        path=output/(phase+'.'+kind)
        if path.exists():receipt[phase+'_'+kind+'_tail']=path.read_text()[-2500:]
if result.returncode == 0:
    artifacts=[]
    for target in targets:
        matches=[p for p in output.rglob(target) if p.is_file()]
        assert len(matches)==1,(target,matches)
        path=matches[0]
        artifacts.append({'target':target,'path':str(path.relative_to(output)),
                          'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    receipt['artifacts']=artifacts
    aot=json.loads((output/'native/resident-aot/artifacts.json').read_text())
    receipt['aot_artifact_set_id']=aot['artifact_set_id'];receipt['aot_count']=len(aot['artifacts'])
(RUN/'completion.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print(json.dumps(receipt))

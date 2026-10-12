"""Rebuild a full committed source tree using the installed offline toolchain."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

base = Path('/home/null/mirage-nvfp4-20261008')
rank, commit = int(sys.argv[1]), sys.argv[2]
tag = 'latest-' + commit[:12]
source = base / (tag + '-source')
out = base / (tag + f'-rank{rank}')
old = base / f'first-model-perf-balanced-rank{rank}'
if len(sys.argv) > 3:
    old = base / (sys.argv[3] + f'-rank{rank}')
    prior_source = base / (sys.argv[3] + '-source')
    # Preserve timestamps only for byte-identical full-source inputs so CMake
    # can reuse the previous failed attempt's independently compiled objects.
    for p in source.rglob('*'):
        q = prior_source / p.relative_to(source)
        if p.is_file() and q.is_file() and p.read_bytes() == q.read_bytes():
            os.utime(p, ns=(q.stat().st_atime_ns, q.stat().st_mtime_ns))
original = base / f'task7d2-local-540dfce-rank{rank}'
assert len(commit) == 40 and all(c in '0123456789abcdef' for c in commit)
assert source.is_dir() and not out.exists()
out.mkdir(mode=0o700)
for name in ('native', 'target', 'cargo-home', 'runtime-libraries'):
    subprocess.run(['cp', '-a', '--reflink=auto', str(old/name), str(out/name)], check=True)
for name in ('runtime-closure.json', 'native-consumed-files.json'):
    shutil.copy2(old/name, out/name)
for p in out.rglob('*'):
    if not p.is_symlink():
        p.chmod(p.stat().st_mode | 0o200 | (0o100 if p.is_dir() else 0))

def pin(p):
    with p.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': digest}

commands = []
phases = []
started = time.time()
for language in ('native', 'rust'):
    launch = json.loads(next(original.glob(f'*-{language}.launch.json')).read_text())
    argv = launch['argv'][:]
    for i, item in enumerate(argv):
        if item == '--name': argv[i+1] = f'mirage-{tag}-{language}-r{rank}'
        if item == '--label': argv[i+1] = f'mirage.job={tag}-{language}-r{rank}'
        if item == '-v':
            host, target, mode = argv[i+1].split(':')
            if target == '/workspace/src': argv[i+1] = f'{source}:{target}:ro'
            if target == '/workspace/output': argv[i+1] = f'{out}:{target}:rw'
            if target == '/inputs/config.toml': argv[i+1] = f'{original}/vendor-config.toml:{target}:ro'
    if language == 'native':
        checks = [
            ['native-build', ['cmake', '--build', '/workspace/output/native', '--parallel', '2', '--target',
                              'mirage_deepseek_v41_serve', 'mirage_deepseek_v41_nvfp4_ffn_test', 'mirage_deepseek_v41_fp8_gemv_test', 'mirage_tp2_serving_test',
                              'mirage_deepseek_v41_session_state_test', 'mirage_deepseek_v41_target_manifest_test',
                              'mirage_session_backend_service_test',
                              'mirage_deepseek_v41_nvfp4_colsplit_prefill_test', 'mirage_deepseek_v41_prefill_ffn_test',
                              'mirage_deepseek_v41_prefill_colsplit_waves_test', 'mirage_deepseek_v41_prefill_driver_test',
                              'mirage_deepseek_v41_joint_decode_driver_test', 'mirage_deepseek_v41_prefill_plan_test'], 2400],
            ['checkpoint-tests', ['/workspace/output/native/modules/tp2_serving/mirage_tp2_serving_test'], 90],
            ['session-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_session_state_test'], 90],
            ['target-manifest-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_target_manifest_test'], 90],
            ['colsplit-waves-tests', ['/workspace/output/native/backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_colsplit_waves_test'], 300],
            ['prefill-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_driver_test'], 300],
            ['joint-driver-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_joint_decode_driver_test'], 300],
            ['prefill-plan-tests', ['/workspace/output/native/experiments/deepseek_v41/serve/mirage_deepseek_v41_prefill_plan_test'], 300],
        ]
    else:
        common = ['--locked', '--offline', '--manifest-path',
                  '/workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml',
                  '--jobs', '4', '--config', '/inputs/config.toml']
        checks = [
            ['frontend-lib-tests', ['/opt/rust/bin/cargo', 'test', *common, '--lib'], 300],
            ['frontend-bin-tests', ['/opt/rust/bin/cargo', 'test', *common, '--bin', 'mirage-model-server'], 300],
            ['frontend-build', ['/opt/rust/bin/cargo', 'build', *common, '--release', '--bin', 'mirage-model-server'], 600],
        ]
    argv[-1] = json.dumps(checks)
    commands.append(argv)
    print(json.dumps({'phase': language, 'rank': rank, 'source_commit': commit}), flush=True)
    with (out/(language+'-driver.stdout')).open('wb') as stdout, (out/(language+'-driver.stderr')).open('wb') as stderr:
        result = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=1600)
    for name, _, _ in checks:
        if (out/(name+'.json')).exists():
            phases.append({'name': name, **json.loads((out/(name+'.json')).read_text())})
    if result.returncode:
        print((out/(language+'-driver.stderr')).read_text()[-4000:])
        for name, _, _ in checks:
            for suffix in ('stdout', 'stderr'):
                p = out/(name+'.'+suffix)
                if p.exists(): print(p.name, p.read_text()[-5000:])
        raise SystemExit(result.returncode)
receipt = {
    'kind': 'latest-source-build', 'source_commit': commit,
    'source_archive': pin(base/(tag+'.tar')), 'rank': rank,
    'exit_code': 0, 'elapsed_seconds': time.time()-started, 'phases': phases,
    'argv': commands,
    'native': pin(out/'native/experiments/deepseek_v41/layer0_ffn/mirage_deepseek_v41_serve'),
    'frontend': pin(out/'target/release/mirage-model-server'),
}
(out/'diagnostic-build.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps({k: receipt[k] for k in ('source_commit', 'rank', 'exit_code', 'elapsed_seconds', 'native', 'frontend')}), flush=True)

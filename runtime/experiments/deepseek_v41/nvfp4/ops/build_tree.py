"""Rebuild a full committed source tree using the installed offline toolchain."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from build_checks import native_checks, rust_checks

base = Path('/home/mirage/mirage-nvfp4-20261008')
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
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return {'path': str(p), 'bytes': p.stat().st_size, 'sha256': h.hexdigest()}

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
    checks = native_checks() if language == 'native' else rust_checks()
    argv[-1] = json.dumps(checks)
    commands.append(argv)
    print(json.dumps({'phase': language, 'rank': rank, 'source_commit': commit}), flush=True)
    with (out/(language+'-driver.stdout')).open('wb') as stdout, (out/(language+'-driver.stderr')).open('wb') as stderr:
        # The runner executes checks sequentially; allow every inner timeout
        # plus bounded container startup and receipt-writing overhead.
        phase_timeout = sum(timeout for _, _, timeout in checks) + 120
        result = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=phase_timeout)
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

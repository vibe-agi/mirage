"""gpu-run.py RANK TAG BINARY_REL [KEY=VALUE ...] [-- ARGS...]: run one GPU test binary of
latest-TAG-rankRANK in the same locked-down container as the NVFP4 gate (no network,
read-only, no capabilities, 16 GB), with optional env and arguments; prints the tail."""
import os, subprocess, sys, time
from pathlib import Path
base = Path('/home/mirage/mirage-nvfp4-20261008')
rank, tag, rel = int(sys.argv[1]), sys.argv[2], sys.argv[3]
rest = sys.argv[4:]
args = rest[rest.index('--') + 1:] if '--' in rest else []
env = [x for x in (rest[:rest.index('--')] if '--' in rest else rest)]
out = base / f'latest-{tag}-rank{rank}'
binary = out / 'native' / rel
assert binary.is_file(), binary
images = ['sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe',
          'sha256:37d5166f35742c013ac3f2ae93279e0741083026236df0e9def1fcc879384b2d']
name = f'mirage-{tag}-gpurun-r{rank}-' + os.urandom(4).hex()
argv = ['docker', 'run', '--rm', '--name', name, '--gpus', 'all', '--network', 'none', '--read-only',
        '--user', '1000:1000', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
        '--pids-limit', '256', '--memory', '16g', '--cpus', '4',
        '--tmpfs', '/tmp:rw,nosuid,nodev,size=256m', '--mount', f'type=bind,src={out},dst={out},readonly']
for item in env: argv += ['-e', item]
argv += ['--entrypoint', '/usr/bin/timeout', images[rank], '-k', '5', '1500', str(binary), *args]
started = time.monotonic()
result = subprocess.run(argv, capture_output=True, text=True)
print(f'{rel} {" ".join(env)} exit={result.returncode} seconds={time.monotonic()-started:.1f}')
print('\n'.join((result.stdout + result.stderr).splitlines()[-25:]))
sys.exit(result.returncode)

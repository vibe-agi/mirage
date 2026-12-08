"""cleanup_builds.py [--delete]: superseded build trees, sources, archives, operator copies and
logs in the deployment base, keeping the production (7f43478ed55f) and rollback (76c5cbd13bf2)
chains; dry run unless --delete."""
import re, shutil, sys
from pathlib import Path
base = Path('/home/mirage/mirage-nvfp4-20261008')
keep = {'7f43478ed55f', '76c5cbd13bf2'}
victims = []
for p in sorted(base.iterdir()):
    name = p.name
    m = (re.match(r'^latest-([0-9a-f]{12}|85a8failed)(-|\.tar$)', name) or
         re.match(r'^llc2-([0-9a-f]{12})-operator\.py$', name) or
         re.match(r'^build-latest-([0-9a-f]{12})-r[01](-b)?\.log$', name) or
         re.match(r'^gpu-test-([0-9a-f]{12})\.py$', name) or
         re.match(r'^build-latest-([0-9a-f]{12})\.py$', name))
    if not m or m.group(1) in keep:
        continue
    victims.append(p)
total = 0
for p in victims:
    size = sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink()) if p.is_dir() and not p.is_symlink() else (p.lstat().st_size)
    total += size
    print(f'{size/2**30:8.2f} GiB  {p.name}')
print(f'total {total/2**30:.1f} GiB in {len(victims)} entries')
if '--delete' in sys.argv:
    for p in victims:
        if p.is_symlink() or p.is_file(): p.unlink()
        else: shutil.rmtree(p)
    print('deleted')

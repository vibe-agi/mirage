"""Copy the installed b12x package to DEST and add the missing release fence to
the fused W4A16 MoE grid barrier: every arriving CTA must publish its global
writes (fc1 tiles, activations) before incrementing the arrival count, as
cooperative-groups grid.sync does. Arithmetic is untouched."""
import pathlib
import shutil
import sys

import b12x

source = pathlib.Path(b12x.__file__).parent
dest = pathlib.Path(sys.argv[1]) / "b12x"
if dest.exists():
    raise SystemExit(f"{dest} exists")
shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__"))
kernel = dest / "moe/fused/w4a16/kernel.py"
text = kernel.read_text()
old = """            old_sense = ld_global_acquire_i32(sense_addr)
            old_count = atomic_add_global_i32(count_addr, Int32(1))
"""
new = """            old_sense = ld_global_acquire_i32(sense_addr)
            # Release this CTA's global writes (ordered before by the CTA
            # barrier above) before arriving; only the last arriver fenced.
            threadfence()
            old_count = atomic_add_global_i32(count_addr, Int32(1))
"""
if text.count(old) != 1:
    raise SystemExit("grid barrier pattern differs")
kernel.write_text(text.replace(old, new))
print("patched", kernel)

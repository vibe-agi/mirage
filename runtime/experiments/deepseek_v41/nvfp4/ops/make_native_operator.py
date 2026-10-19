"""Publish a fresh native wrapper directory without reading legacy templates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .. import deploy, guard
from . import native_operator


def write_native_operator(config: dict, output: Path) -> dict:
    reader = deploy._NativeEvidence()
    native_operator.admit(config,_reader=reader)
    output = deploy.absolute(str(Path(output).absolute()))
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    pending = Path(tempfile.mkdtemp(prefix='.'+output.name+'-',dir=output.parent))
    tag = config['source_revision'][:12]
    stem = f'llc2-{tag}-operator'
    raw = (json.dumps(config,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    sha256 = hashlib.sha256(raw).hexdigest()
    script = ("#!/usr/bin/env python3\nimport sys\nsys.dont_write_bytecode = True\nfrom pathlib import Path\n"
        "from runtime.experiments.deepseek_v41.nvfp4.ops.native_operator import main\n"
        "if __name__ == '__main__':\n"
        f"    raise SystemExit(main(Path(__file__).with_suffix('.json'), {sha256!r}))\n")
    compile(script,stem+'.py','exec')
    try:
        for name,data in ((stem+'.json',raw),(stem+'.py',script.encode())):
            with (pending/name).open('xb') as stream:
                stream.write(data);stream.flush();os.fsync(stream.fileno())
        # mkdir reserves the final name atomically; files are immutable no-replace links.
        native_operator.check_admission(config,reader)
        output.mkdir(mode=0o700)
        for name in (stem+'.json',stem+'.py'):
            os.link(pending/name,output/name,follow_symlinks=False)
        fd = os.open(output,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        shutil.rmtree(pending)
    return {'operator':deploy.descriptor(output/(stem+'.py')),
            'operator_config':deploy.descriptor(output/(stem+'.json'))}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    print(json.dumps(write_native_operator(guard.get(args.config),args.output),sort_keys=True))


if __name__ == '__main__': main()

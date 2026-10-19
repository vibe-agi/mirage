"""Native composition admission facade; operational lifecycle remains in nvfp4.deploy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from mirage.model_composition import load_composition_lock
from .nvfp4 import build, prepare, stage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    bind = commands.add_parser('bind')
    publish = commands.add_parser('publish')
    for command in (bind, publish):
        command.add_argument('--stage', type=Path, required=True)
        command.add_argument('--lock', type=Path, required=True)
        command.add_argument('--reserve', type=int, required=True)
        command.add_argument('--states', type=int, required=True)
        command.add_argument('--scheduling', type=Path, required=True)
    bind.add_argument('--rank', type=int, choices=(0,1), required=True)
    bind.add_argument('--mem-total', type=int, required=True)
    publish.add_argument('--patch', type=Path)
    publish.add_argument('--rank0-mem-total', type=int, required=True)
    publish.add_argument('--rank1-mem-total', type=int, required=True)
    publish.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify-publication')
    verify.add_argument('--stage', type=Path, required=True)
    verify.add_argument('--lock', type=Path)
    release = commands.add_parser('build')
    release.add_argument('--config', type=Path, required=True)
    release.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'build':
        result = build.build_composition_release(build._json(args.config), args.output)
    elif args.command == 'verify-publication':
        result = prepare.verify_composition_publication(args.stage,
            composition=load_composition_lock(args.lock) if args.lock else None)
    else:
        kwargs = dict(composition=load_composition_lock(args.lock),
            resident_states=args.states, additional_host_reserve_bytes=args.reserve,
            scheduling=build._json(args.scheduling))
        if args.command == 'bind':
            result = stage.bind_composition_stage(args.stage, rank=args.rank,
                mem_total_bytes=args.mem_total, **kwargs)
        else:
            result = prepare.publish_composition_profiles(args.stage, args.patch,
                output=args.output, rank_mem_total_bytes={0:args.rank0_mem_total,1:args.rank1_mem_total}, **kwargs)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return result


if __name__ == '__main__':
    main()

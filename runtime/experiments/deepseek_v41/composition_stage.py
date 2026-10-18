"""Build source-only native composition inputs, experts, and unbound stages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mirage.errors import MirageError
from mirage.model_composition import load_composition_lock

from .nvfp4.stage import plan_composition_inputs, assemble_composition_stage
from .nvfp4.build_package import build_composition_experts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('inputs', 'experts', 'assemble'):
        subparser = commands.add_parser(command, allow_abbrev=False)
        for flag in ('source', 'composition-lock', 'output'):
            subparser.add_argument('--' + flag, type=Path, required=True)
        if command == 'inputs':
            subparser.add_argument('--tokenizer', type=Path, required=True)
        else:
            subparser.add_argument('--inputs', type=Path, required=True)
            subparser.add_argument('--rank', type=int, choices=(0, 1), required=True)
        if command == 'assemble':
            for flag in ('expert-package', 'literal-evidence', 'rope-literal'):
                subparser.add_argument('--' + flag, type=Path, required=True)
            subparser.add_argument('--rope-receipt-sha256', required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop('command')
    lock_path = args.pop('composition_lock')
    try:
        args['composition'] = load_composition_lock(lock_path)
        result = {'inputs': plan_composition_inputs,
                  'experts': build_composition_experts,
                  'assemble': assemble_composition_stage}[command](**args)
    except (MirageError, OSError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

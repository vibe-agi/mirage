"""Create an immutable portable composition lock from complete local payloads."""
import argparse
from pathlib import Path
from mirage.errors import MirageError
from mirage.model_composition import load_composition_recipe, create_composition_lock, write_composition_lock


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    lock=commands.add_parser('lock')
    for name in ('recipe','source','tokenizer','output'):lock.add_argument('--'+name,type=Path,required=True)
    lock.add_argument('--patch',type=Path)
    args=parser.parse_args(argv)
    try:
        result=create_composition_lock(load_composition_recipe(args.recipe),source=args.source,tokenizer=args.tokenizer,patch=args.patch)
        write_composition_lock(args.output,result)
    except (MirageError,OSError) as exc:parser.exit(1,f'{exc}\n')
    print(result.composition_sha256)
    return 0


if __name__=='__main__':raise SystemExit(main())

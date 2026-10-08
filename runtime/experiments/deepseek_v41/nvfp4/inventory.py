"""Create exact regular-file inventories for explicit local build inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .build import BuildError, _sha, verify_tree


def inventory_tree(root: Path) -> dict:
    root = root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise BuildError("inventory root is not a directory")
    files = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise BuildError(f"inventory tree contains symlink: {path}")
        if path.is_file():
            files.append({"path": path.relative_to(root).as_posix(),
                          "bytes": path.stat().st_size, "sha256": _sha(path)})
        elif not path.is_dir():
            raise BuildError(f"unsupported inventory entry: {path}")
    files.sort(key=lambda row: row["path"])
    verify_tree(root, files)
    return {"schema_version": 1, "files": files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise BuildError("inventory output already exists")
    value = inventory_tree(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"file_count": len(value["files"]), "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()

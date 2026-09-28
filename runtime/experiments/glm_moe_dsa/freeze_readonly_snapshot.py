"""Freeze a path-free receipt for a read-only Hugging Face cache replica."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any


class ReadonlySnapshotError(RuntimeError):
    """Raised when a supposedly immutable cache replica is not closed."""


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ReadonlySnapshotError(f"cannot load {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReadonlySnapshotError(f"{label} must be an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def freeze_receipt(
    cache_root: Path,
    snapshot_root: Path,
    acquisition: dict[str, Any],
    *,
    acquisition_sha256: str,
    replica_role: str,
) -> dict[str, object]:
    cache = cache_root.resolve(strict=True)
    snapshot = snapshot_root.resolve(strict=True)
    blobs = (cache / "blobs").resolve(strict=True)
    if not cache.is_dir() or not snapshot.is_dir() or not blobs.is_dir():
        raise ReadonlySnapshotError("cache, snapshot, and blobs must be directories")
    if not _inside(snapshot, cache):
        raise ReadonlySnapshotError("snapshot resolves outside cache")
    if re.fullmatch(r"[a-z][a-z0-9-]{0,31}", replica_role) is None:
        raise ReadonlySnapshotError("replica role must be a portable identifier")
    if (
        acquisition.get("schema_version") != 1
        or acquisition.get("hash_mode") != "all"
        or acquisition.get("content_verified_files") != acquisition.get("file_count")
        or acquisition.get("content_verified_bytes")
        != acquisition.get("repository_bytes")
    ):
        raise ReadonlySnapshotError("full-content acquisition receipt is not closed")
    file_count = acquisition.get("file_count")
    if isinstance(file_count, bool) or not isinstance(file_count, int) or file_count <= 0:
        raise ReadonlySnapshotError("acquisition file count is invalid")

    regular_files = 0
    directories = 0
    symlinks = 0
    writable = 0
    unsupported = 0
    for directory, names, filenames in os.walk(cache, followlinks=False):
        base = Path(directory)
        directories += 1
        base_mode = base.lstat().st_mode
        if base_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            writable += 1
        for name in (*names, *filenames):
            path = base / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                symlinks += 1
            elif stat.S_ISDIR(mode):
                # A real directory is counted when os.walk visits it.
                continue
            elif stat.S_ISREG(mode):
                regular_files += 1
                if mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                    writable += 1
            else:
                unsupported += 1
    if unsupported:
        raise ReadonlySnapshotError("cache contains unsupported filesystem entries")
    if writable:
        raise ReadonlySnapshotError(f"cache contains {writable} writable entries")

    snapshot_symlinks = 0
    for directory, names, filenames in os.walk(snapshot, followlinks=False):
        base = Path(directory)
        for name in (*names, *filenames):
            path = base / name
            if path.is_dir() and not path.is_symlink():
                continue
            if not path.is_symlink():
                raise ReadonlySnapshotError("snapshot contains a non-symlink file")
            target = path.resolve(strict=True)
            if not target.is_file() or not _inside(target, blobs):
                raise ReadonlySnapshotError("snapshot symlink escapes the blob store")
            snapshot_symlinks += 1
    if snapshot_symlinks != file_count:
        raise ReadonlySnapshotError(
            f"snapshot symlink count differs: {snapshot_symlinks} != {file_count}"
        )
    return {
        "schema_version": 1,
        "kind": "hf-readonly-replica-receipt",
        "status": "pass",
        "replica_role": replica_role,
        "source": acquisition["source"],
        "snapshot_manifest_sha256": acquisition["snapshot_manifest_sha256"],
        "full_content_manifest_sha256": acquisition["content_manifest_sha256"],
        "acquisition_receipt_sha256": acquisition_sha256,
        "filesystem_entries": {
            "regular_files": regular_files,
            "directories": directories,
            "snapshot_symlinks": snapshot_symlinks,
            "all_cache_symlinks": symlinks,
            "writable_regular_files_or_directories": writable,
        },
        "checks": {
            "full_content_verified": True,
            "snapshot_symlink_closure": True,
            "symlink_targets_confined_to_blob_store": True,
            "regular_content_and_directories_read_only": True,
            "symlink_mode_bits_excluded_as_non_authoritative": True,
        },
    }


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--replica-role", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    acquisition = _load_object(args.acquisition, "acquisition receipt")
    result = freeze_receipt(
        args.cache_root,
        args.snapshot_root,
        acquisition,
        acquisition_sha256=_sha256(args.acquisition),
        replica_role=args.replica_role,
    )
    _atomic_json(args.output, result)
    print(
        f"role={args.replica_role} files={acquisition['file_count']} "
        f"manifest={acquisition['content_manifest_sha256']} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

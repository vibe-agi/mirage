"""Resume and verify only the full shards a frozen rank-Package Build plan needs.

Those are the shards holding Resident sources plus both Engram table shards
(bound on rank 0).  Routed Expert packs are never rebuilt, so their shards are
not needed unless they also hold Resident sources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from mirage.hf_inspection import _http_range, _normalize_endpoint, _resolve_url
from mirage.resident_build import _write_json_atomic

_CHUNK = 64 * 1024 * 1024


def _require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def _sha256(path: Path, expected_bytes: int) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK |
                         getattr(os, "O_NOFOLLOW", 0))
    try:
        info = os.fstat(descriptor)
        _require(stat.S_ISREG(info.st_mode) and info.st_size == expected_bytes,
                 "acquired shard extent/type differs: " + str(path))
        digest = hashlib.sha256()
        offset = 0
        while offset < expected_bytes:
            payload = os.pread(descriptor, min(16 * 1024 * 1024,
                                               expected_bytes - offset), offset)
            _require(payload, "short acquired shard read: " + str(path))
            digest.update(payload)
            offset += len(payload)
        return digest.hexdigest()
    finally:
        os.close(descriptor)


def _safe_root(path: Path) -> Path:
    path = path.expanduser().absolute()
    _require(".." not in path.parts, "output root must be canonical")
    path.mkdir(parents=True, exist_ok=True)
    _require(path.is_dir() and not path.is_symlink() and
             all(not parent.is_symlink() for parent in (path, *path.parents)),
             "output root must be an ordinary directory tree")
    return path


def acquire(plan_path: Path, output: Path, *, node: str,
            endpoint: str) -> dict[str, object]:
    raw_plan = plan_path.resolve().read_bytes()
    plan = json.loads(raw_plan)
    identity = plan.get("identity", {})
    _require(plan.get("schema_version") == 1 and
             plan.get("kind") == "deepseek-v41-rank-package-build-plan" and
             isinstance(identity.get("model_id"), str) and
             isinstance(identity.get("revision"), str), "Build plan identity differs")
    rows = {}
    for item in [*plan.get("sources", {}).get("resident_shards", []),
                 *(table | {"path": table.get("shard")}
                   for rank in plan.get("ranks", []) for table in rank.get("engram_tables", []))]:
        row = {"path": item.get("path"), "bytes": item.get("bytes"),
               "sha256": item.get("sha256")}
        _require(rows.setdefault(row["path"], row) == row, "Build plan shard rows disagree")
    rows = [rows[path] for path in sorted(rows)]
    _require(rows, "Build plan names no shard")
    root = _safe_root(output)
    endpoint = _normalize_endpoint(endpoint)
    verified = []
    for ordinal, row in enumerate(rows, 1):
        relative = row.get("path")
        size = row.get("bytes")
        expected = row.get("sha256")
        _require(isinstance(relative, str) and Path(relative).name == relative and
                 isinstance(size, int) and size > 0 and
                 isinstance(expected, str) and len(expected) == 64,
                 "Build plan shard descriptor differs")
        final = root / relative
        partial = root / (relative + ".partial")
        if final.exists():
            _require(not partial.exists(), "final and partial shard both exist")
            actual = _sha256(final, size)
        else:
            if partial.exists():
                descriptor = os.open(partial, os.O_RDWR | os.O_CLOEXEC | os.O_NONBLOCK |
                                     getattr(os, "O_NOFOLLOW", 0))
            else:
                descriptor = os.open(partial, os.O_RDWR | os.O_CREAT | os.O_EXCL |
                                     os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0), 0o644)
            with os.fdopen(descriptor, "r+b", buffering=0) as stream:
                info = os.fstat(stream.fileno())
                _require(stat.S_ISREG(info.st_mode) and info.st_size <= size,
                         "partial shard extent/type differs")
                offset = info.st_size
                stream.seek(offset)
                while offset < size:
                    end = min(size, offset + _CHUNK) - 1
                    payload, total = _http_range(
                        _resolve_url(identity["model_id"], identity["revision"],
                                     relative, endpoint), offset, end)
                    _require(total == size and len(payload) == end - offset + 1,
                             "HTTP shard range identity differs: " + relative)
                    _require(stream.write(payload) == len(payload),
                             "short shard write: " + relative)
                    offset += len(payload)
                    if offset % (1024 * 1024 * 1024) == 0 or offset == size:
                        stream.flush()
                        os.fsync(stream.fileno())
                    print(json.dumps({"shard": relative, "ordinal": ordinal,
                                      "of": len(rows), "bytes": offset,
                                      "total": size}), flush=True)
            actual = _sha256(partial, size)
            _require(actual == expected, "downloaded shard SHA-256 differs: " + relative)
            partial.replace(final)
            directory = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        _require(actual == expected, "acquired shard SHA-256 differs: " + relative)
        info = final.stat()
        verified.append({"path": relative, "bytes": size, "sha256": actual,
                         "device": info.st_dev, "inode": info.st_ino,
                         "mtime_ns": info.st_mtime_ns, "ctime_ns": info.st_ctime_ns})
        print(json.dumps({"verified": relative, "ordinal": ordinal,
                          "of": len(rows)}), flush=True)

    receipt = {
        "schema_version": 1,
        "kind": "deepseek-v41-text-source-acquisition",
        "node": node,
        "endpoint": endpoint,
        "plan_sha256": hashlib.sha256(raw_plan).hexdigest(),
        "model_id": identity["model_id"],
        "revision": identity["revision"],
        "file_count": len(verified),
        "verified_bytes": sum(item["bytes"] for item in verified),
        "files": verified,
    }
    receipt_path = root / "acquisition.json"
    encoded = (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode()
    if receipt_path.exists():
        _require(receipt_path.read_bytes() == encoded,
                 "existing acquisition receipt differs")
    else:
        _write_json_atomic(receipt_path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    args = parser.parse_args()
    receipt = acquire(args.plan, args.output, node=args.node, endpoint=args.endpoint)
    print(json.dumps({"status": "complete", "files": receipt["file_count"],
                      "bytes": receipt["verified_bytes"]}, sort_keys=True))


if __name__ == "__main__":
    main()

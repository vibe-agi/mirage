"""Build a bounded sparse fixture with the production Engram row layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile


INPUT_RECEIPT_SHA = "7f72d5131d6048e2d5800d06057ee4d47e602348bc87ab440963288e014cebf2"
ROWS = 384_006_168
WEIGHT_ROW_BYTES = 256
SCALE_ROW_BYTES = 8


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def write_all(fd: int, payload: bytes, offset: int) -> None:
    position = 0
    while position != len(payload):
        written = os.pwrite(fd, payload[position:], offset + position)
        require(written > 0, "short Engram sparse-row write")
        position += written


def build(inputs: Path, output: Path) -> dict:
    require(output.parent.is_dir() and not output.exists() and not output.is_symlink(),
            "output must be a new child of an existing directory")
    receipt_bytes = (inputs / "receipt.json").read_bytes()
    require(digest(receipt_bytes) == INPUT_RECEIPT_SHA,
            "position-0 Engram input receipt differs")
    receipt = json.loads(receipt_bytes)
    require((receipt["contract"]["layer"], receipt["contract"]["position"]) == (1, 0),
            "position-0 Engram contract differs")
    rows_payload = (inputs / "hash_rows.i64").read_bytes()
    rows = struct.unpack("<24q", rows_payload)
    require(len(set(rows)) == 24 and all(0 <= row < ROWS for row in rows),
            "position-0 Engram rows differ")

    weights = (inputs / "embed_weight_rows.bin").read_bytes()
    scales = (inputs / "embed_scale_rows.bin").read_bytes()
    require(len(weights) == 24 * WEIGHT_ROW_BYTES and
            len(scales) == 24 * SCALE_ROW_BYTES,
            "position-0 Engram row payload differs")

    temporary = Path(tempfile.mkdtemp(prefix=".engram-row-store-", dir=output.parent))
    try:
        artifacts = {}
        for name, payload, row_bytes in (
                ("weight.pack", weights, WEIGHT_ROW_BYTES),
                ("scale.pack", scales, SCALE_ROW_BYTES)):
            path = temporary / name
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC |
                         os.O_NOFOLLOW, 0o644)
            try:
                os.ftruncate(fd, ROWS * row_bytes)
                extent = hashlib.sha256()
                for index, row in enumerate(rows):
                    value = payload[index * row_bytes:(index + 1) * row_bytes]
                    write_all(fd, value, row * row_bytes)
                    extent.update(struct.pack("<q", row))
                    extent.update(value)
                os.fsync(fd)
            finally:
                os.close(fd)
            stat = path.stat()
            artifacts[name] = {
                "logical_bytes": ROWS * row_bytes,
                "allocated_bytes_at_build": stat.st_blocks * 512,
                "row_bytes": row_bytes,
                "selected_extents_sha256": extent.hexdigest(),
            }

        result = {
            "schema_version": 1,
            "kind": "deepseek-v41-engram-sparse-row-store-fixture",
            "source": receipt["source"],
            "source_layout_sha256": receipt["source_layout_sha256"],
            "input_receipt_sha256": INPUT_RECEIPT_SHA,
            "layer": 1,
            "rows": ROWS,
            "selected_rows": list(rows),
            "selected_rows_sha256": digest(rows_payload),
            "layout": "dense-logical-row-major-v1",
            "artifacts": artifacts,
        }
        payload = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
        receipt_fd = os.open(temporary / "receipt.json",
                             os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC |
                             os.O_NOFOLLOW, 0o644)
        try:
            write_all(receipt_fd, payload, 0)
            os.fsync(receipt_fd)
        finally:
            os.close(receipt_fd)
        directory = os.open(temporary, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        temporary.rename(output)
        parent = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
        return result
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.inputs.resolve(), args.output.resolve()), sort_keys=True))


if __name__ == "__main__":
    main()

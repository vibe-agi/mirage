from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mirage.errors import MirageError
from mirage.hf_acquisition import verify_hf_snapshot
from mirage.hf_snapshot import (
    HfContentIdentity,
    HfSnapshotFile,
    HfSnapshotReceipt,
    load_hf_snapshot_receipt,
)


def _git_blob_sha1(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def _receipt(files: dict[str, tuple[bytes, bool]]) -> HfSnapshotReceipt:
    records = tuple(
        HfSnapshotFile(
            path=path,
            size=len(payload),
            git_blob_sha1=_git_blob_sha1(payload),
            lfs_sha256=hashlib.sha256(payload).hexdigest() if lfs else None,
        )
        for path, (payload, lfs) in sorted(files.items())
    )
    encoded = json.dumps(
        [item.to_dict() for item in records],
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    config = files["config.json"][0]
    return HfSnapshotReceipt(
        schema_version=1,
        source=f"hf://owner/model@{'a' * 40}",
        model_id="owner/model",
        revision="a" * 40,
        license_tag="test",
        file_count=len(records),
        repository_bytes=sum(item.size for item in records),
        manifest_sha256=hashlib.sha256(encoded).hexdigest(),
        files=records,
        content_identities=(
            HfContentIdentity(
                "config.json", len(config), hashlib.sha256(config).hexdigest()
            ),
        ),
    )


class HfAcquisitionTest(unittest.TestCase):
    def test_all_mode_verifies_regular_files_and_portable_receipt(self) -> None:
        files = {
            "config.json": (b'{}\n', False),
            "model.safetensors": (b"weights", True),
        }
        receipt = _receipt(files)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "snapshot"
            root.mkdir()
            for relative, (payload, _) in files.items():
                (root / relative).write_bytes(payload)
            receipt_path = Path(raw) / "receipt.json"
            receipt_path.write_text(json.dumps(receipt.to_dict()))
            loaded = load_hf_snapshot_receipt(receipt_path)
            result = verify_hf_snapshot(root, loaded, hash_mode="all")
        self.assertEqual(result.hash_mode, "all")
        self.assertEqual(result.content_verified_files, 2)
        self.assertEqual(result.content_verified_bytes, len(b"{}\nweights"))
        self.assertNotIn(str(root), json.dumps(result.to_dict()))

    def test_metadata_mode_accepts_only_explicit_hf_cache_root(self) -> None:
        files = {
            "config.json": (b'{}\n', False),
            "model.safetensors": (b"weights", True),
        }
        receipt = _receipt(files)
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            snapshot = base / "snapshots" / receipt.revision
            blobs = base / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            for relative, (payload, lfs) in files.items():
                record = next(item for item in receipt.files if item.path == relative)
                blob_name = record.lfs_sha256 if lfs else record.git_blob_sha1
                blob = blobs / str(blob_name)
                blob.write_bytes(payload)
                (snapshot / relative).symlink_to(blob)
            with self.assertRaisesRegex(MirageError, "outside approved roots"):
                verify_hf_snapshot(snapshot, receipt, hash_mode="metadata")
            result = verify_hf_snapshot(
                snapshot,
                receipt,
                hash_mode="metadata",
                allowed_content_roots=(blobs,),
            )
        self.assertEqual(result.hash_mode, "metadata")
        self.assertEqual(result.content_verified_files, 1)

    def test_rejects_unexpected_file_and_content_corruption(self) -> None:
        files = {
            "config.json": (b'{}\n', False),
            "model.safetensors": (b"weights", True),
        }
        receipt = _receipt(files)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for relative, (payload, _) in files.items():
                (root / relative).write_bytes(payload)
            (root / "unexpected").write_text("x")
            with self.assertRaisesRegex(MirageError, "closure differs"):
                verify_hf_snapshot(root, receipt)
            (root / "unexpected").unlink()
            (root / "model.safetensors").write_bytes(b"corrupt")
            with self.assertRaisesRegex(MirageError, "sha256 differs"):
                verify_hf_snapshot(root, receipt)


if __name__ == "__main__":
    unittest.main()

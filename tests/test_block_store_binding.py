from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_inspection import write_model

from mirage.block_store import PackedBlockStore
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.packing import pack_owner
from mirage.physical import build_physical_manifest


def _write_pack(root: Path) -> Path:
    model = root / "model"
    packed = root / "packed"
    write_model(model)
    inspection = inspect_model(model, hash_router=False)
    ownership = plan_expert_ownership(inspection, ("a",))
    manifest = build_physical_manifest(inspection, ownership)
    pack_owner(manifest, model, "a", packed)
    return packed


class PackedBlockStoreBindingTest(unittest.TestCase):
    expert = ExpertKey(3, 0)

    def test_retains_one_fd_across_loads_and_path_rename(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            real_open = os.open
            with patch("mirage.io_reader.os.open", wraps=real_open) as opened:
                store = PackedBlockStore(packed, expected_owner="a", verify_pack=True)
                first = store.load(self.expert)
                moved = packed / "experts.moved"
                (packed / "experts.pack").rename(moved)
                second = store.load(self.expert)
                store.close()
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(first.tensors[0].data, b"ex")
            self.assertEqual(second.tensors[0].data, b"ex")
            with self.assertRaisesRegex(MirageError, "closed"):
                store.load(self.expert)

    def test_binding_receipt_separates_content_and_local_identity(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            receipt_path = root / "bindings" / "node-a.json"
            with PackedBlockStore(
                packed, expected_owner="a", verify_pack=True
            ) as store:
                receipt = store.write_binding_receipt(receipt_path)
                observed_inode = os.stat(packed / "experts.pack").st_ino
            encoded = json.loads(receipt_path.read_text())
        self.assertTrue(receipt.content_verified)
        self.assertEqual(receipt.file.inode, observed_inode)
        self.assertEqual(encoded["pack_sha256"], receipt.pack_sha256)
        self.assertEqual(encoded["file"]["inode"], observed_inode)
        self.assertEqual(encoded["package_kind"], "source-owner-pack")

    def test_verified_receipt_reopens_without_rehashing_content(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            receipt_path = root / "binding.json"
            with PackedBlockStore(packed, verify_pack=True) as store:
                store.write_binding_receipt(receipt_path)
            with (
                patch(
                    "mirage.block_store._sha256_reader",
                    side_effect=AssertionError("unexpected full-pack hash"),
                ),
                PackedBlockStore(
                    packed,
                    binding_receipt=receipt_path,
                ) as rebound,
            ):
                self.assertTrue(rebound.content_verified)
                self.assertEqual(
                    rebound.load(self.expert).tensors[0].data,
                    b"ex",
                )

    def test_binding_receipt_rejects_unknown_v1_field(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            receipt_path = root / "binding.json"
            with PackedBlockStore(packed, verify_pack=True) as store:
                store.write_binding_receipt(receipt_path)
            value = json.loads(receipt_path.read_text())
            value["unreleased_extension"] = True
            receipt_path.write_text(json.dumps(value))
            with self.assertRaisesRegex(MirageError, "fields do not match schema v1"):
                PackedBlockStore(packed, binding_receipt=receipt_path)

    def test_stale_local_binding_fails_before_reads(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            receipt_path = root / "binding.json"
            with PackedBlockStore(packed, verify_pack=True) as store:
                store.write_binding_receipt(receipt_path)
            pack_path = packed / "experts.pack"
            with pack_path.open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
                stream.flush()
                os.fsync(stream.fileno())
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                PackedBlockStore(packed, binding_receipt=receipt_path)

    def test_unverified_store_cannot_publish_binding_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            with (
                PackedBlockStore(packed) as store,
                self.assertRaisesRegex(MirageError, "before content"),
            ):
                store.write_binding_receipt(root / "binding.json")

    def test_same_inode_mutation_fails_content_verification(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packed = _write_pack(Path(raw))
            pack_path = packed / "experts.pack"
            inode = pack_path.stat().st_ino
            with pack_path.open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
                stream.flush()
                os.fsync(stream.fileno())
            self.assertEqual(pack_path.stat().st_ino, inode)
            with self.assertRaisesRegex(MirageError, "sha256"):
                PackedBlockStore(packed, expected_owner="a", verify_pack=True)

    def test_active_fd_survives_replacement_but_reactivation_rejects_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            with PackedBlockStore(
                packed, expected_owner="a", verify_pack=True
            ) as store:
                replacement = root / "replacement"
                replacement.write_bytes(b"X" * store.pack_bytes)
                os.replace(replacement, packed / "experts.pack")
                self.assertEqual(store.load(self.expert).tensors[0].data, b"ex")
                self.assertNotEqual(
                    store.file_identity.inode,
                    os.stat(packed / "experts.pack").st_ino,
                )
            with self.assertRaisesRegex(MirageError, "sha256"):
                PackedBlockStore(packed, expected_owner="a", verify_pack=True)

    def test_identical_copy_rebinds_with_a_different_inode(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            copied = root / "copied"
            shutil.copytree(packed, copied)
            self.assertNotEqual(
                os.stat(packed / "experts.pack").st_ino,
                os.stat(copied / "experts.pack").st_ino,
            )
            with PackedBlockStore(
                copied, expected_owner="a", verify_pack=True
            ) as store:
                self.assertEqual(store.load(self.expert).tensors[0].data, b"ex")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_inspection import write_model

from mirage import packing
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.packing import pack_owner
from mirage.physical import MaterializationRange, build_physical_manifest


class PackingTest(unittest.TestCase):
    def test_can_pack_a_verified_expert_subset_from_portable_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-subset"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            result = pack_owner(
                manifest,
                model,
                "a",
                output,
                experts=(ExpertKey(3, 1),),
            )
            index = json.loads((output / "index.json").read_text())
        self.assertEqual(result.data_bytes, 2)
        self.assertEqual(len(result.tensors), 1)
        self.assertEqual(index["tensors"][0]["expert_id"], 1)

    def test_rejects_an_unavailable_expert_subset(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            with self.assertRaisesRegex(MirageError, "unavailable"):
                pack_owner(
                    manifest,
                    model,
                    "a",
                    root / "packed-subset",
                    experts=(ExpertKey(3, 99),),
                )

    def test_writes_aligned_pack_and_relocated_tensor_index(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-a"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            result = pack_owner(manifest, model, "a", output, alignment=8)
            index = json.loads((output / "index.json").read_text())
            payload = (output / "experts.pack").read_bytes()
        self.assertEqual(result.data_bytes, 2)
        self.assertEqual(result.pack_bytes, 2)
        self.assertEqual(len(result.tensors), 1)
        self.assertEqual(payload, b"ex")
        self.assertEqual(index["pack_sha256"], result.pack_sha256)
        self.assertEqual(index["tensors"][0]["pack_offset"], 0)

    def test_refuses_to_overwrite_existing_pack(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed-a"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            pack_owner(manifest, model, "a", output)
            with self.assertRaisesRegex(MirageError, "already exists"):
                pack_owner(manifest, model, "a", output)

    def test_aligns_separate_ranges_and_relocates_each_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            records = sorted(
                (tensor for expert in manifest.experts for tensor in expert.tensors),
                key=lambda item: item.offset,
            )
            split_manifest = replace(
                manifest,
                ranges=tuple(
                    MaterializationRange(
                        owner="a",
                        shard=item.shard,
                        offset=item.offset,
                        length=item.storage_bytes,
                        tensor_count=1,
                    )
                    for item in records
                ),
            )
            result = pack_owner(
                split_manifest,
                model,
                "a",
                root / "packed",
                alignment=8,
            )
            payload = (root / "packed/experts.pack").read_bytes()
        self.assertEqual(result.data_bytes, 4)
        self.assertEqual(result.padding_bytes, 6)
        self.assertEqual(result.pack_bytes, 10)
        self.assertEqual([item.pack_offset for item in result.tensors], [0, 8])
        self.assertEqual(payload, b"ex" + bytes(6) + b"ex")

    def test_rejects_non_power_of_two_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            with self.assertRaisesRegex(MirageError, "power of two"):
                pack_owner(manifest, model, "a", root / "packed", alignment=3)

    def test_resumes_from_last_durable_range(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            output = root / "packed"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a",))
            manifest = build_physical_manifest(inspection, ownership)
            records = sorted(
                (tensor for expert in manifest.experts for tensor in expert.tensors),
                key=lambda item: item.offset,
            )
            split_manifest = replace(
                manifest,
                ranges=tuple(
                    MaterializationRange(
                        owner="a",
                        shard=item.shard,
                        offset=item.offset,
                        length=item.storage_bytes,
                        tensor_count=1,
                    )
                    for item in records
                ),
            )
            original_copy = packing._copy_range
            calls = 0

            def fail_second(source, destination, item, digest):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected interruption")
                return original_copy(source, destination, item, digest)

            with (
                patch("mirage.packing._copy_range", side_effect=fail_second),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                pack_owner(
                    split_manifest,
                    model,
                    "a",
                    output,
                    alignment=8,
                    checkpoint_ranges=1,
                )
            self.assertTrue((output / "experts.pack.partial").is_file())
            self.assertTrue((output / "receipt.json").is_file())
            result = pack_owner(
                split_manifest,
                model,
                "a",
                output,
                alignment=8,
                checkpoint_ranges=1,
            )
            payload = (output / "experts.pack").read_bytes()
        self.assertEqual(result.pack_bytes, 10)
        self.assertEqual(payload, b"ex" + bytes(6) + b"ex")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_inspection import write_model

from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.ownership import plan_expert_ownership
from mirage.physical import build_physical_manifest, load_physical_manifest


class PhysicalManifestTest(unittest.TestCase):
    def test_binds_every_expert_tensor_to_one_owner(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            inspection = inspect_model(root, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
        self.assertEqual(len(manifest.experts), 2)
        self.assertEqual(
            [(item.expert.expert_id, item.owner) for item in manifest.experts],
            [(0, "a"), (1, "b")],
        )
        self.assertEqual(sum(item.length for item in manifest.ranges), 4)
        self.assertEqual(manifest.resident_bytes, 16)
        self.assertEqual(manifest.auxiliary_bytes, 8)

    def test_rejects_ownership_from_another_layout(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "model"
            write_model(root)
            inspection = inspect_model(root, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            wrong = replace(ownership, layout_sha256="different")
            with self.assertRaisesRegex(MirageError, "layout_sha256"):
                build_physical_manifest(inspection, wrong)

    def test_portable_manifest_round_trips_without_source_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            manifest = build_physical_manifest(inspection, ownership)
            path = root / "physical.json"
            path.write_text(json.dumps(manifest.to_dict()))
            loaded = load_physical_manifest(path)
        self.assertEqual(loaded.to_dict(), manifest.to_dict())

    def test_loader_rejects_inconsistent_expert_byte_count(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model"
            write_model(model)
            inspection = inspect_model(model, hash_router=False)
            ownership = plan_expert_ownership(inspection, ("a", "b"))
            value = build_physical_manifest(inspection, ownership).to_dict()
            value["experts"][0]["resident_bytes"] += 1
            path = root / "physical.json"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(MirageError, "bytes differ"):
                load_physical_manifest(path)


if __name__ == "__main__":
    unittest.main()

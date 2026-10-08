from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mirage.adapters.deepseek_v41_nvfp4 import MODEL_ID, REVISION, SHARD_HEADERS_SHA256
from mirage.errors import MirageError
from runtime.experiments.deepseek_v41.nvfp4 import acquire


AUTHORITY = Path(acquire.__file__).resolve().parent / "source_authority"
PINS = {
    "task-1-controller-provenance.json": "f0ae0a4369fb0c34cc7b0d6b3611b93046b1ad7482683ad7c30f0c77a2548f52",
    "source-tree.json": "16d2224dbac7ac078d29d1afe501597e80aa5939437afb8a6cd9b48514b0892d",
    "source-metadata/receipt.json": "5917ac641a9a36e464b385e29ee862739468b30a189bb95781eddc2b9d87f0ab",
}


def _bound_gate():
    return {
        "qualified": True,
        "task2_commit": "8310200",
        "hardware_runtime_sm": "sm_121",
        "shard_headers_sha256": SHARD_HEADERS_SHA256,
        "controller_provenance_sha256": PINS["task-1-controller-provenance.json"],
        "controller_source_receipt_sha256": PINS["source-metadata/receipt.json"],
        "source_tree_sha256": PINS["source-tree.json"],
        "source_metadata_sha256": PINS["source-metadata/receipt.json"],
    }


class Nvfp4AuthorityTest(unittest.TestCase):
    def test_production_authority_from_clean_cwd_preserves_pins_and_all_lfs_identities(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                self.assertFalse(Path(".superpowers").exists())
                controller, controller_raw, tree_raw, metadata_raw = acquire._read_authority()
                files = acquire._authoritative_files()
                self.assertEqual(acquire._authority_root(), AUTHORITY)
                for name, raw in zip(PINS, (controller_raw, tree_raw, metadata_raw)):
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), PINS[name])
                    self.assertEqual(raw, (AUTHORITY / name).read_bytes())
                self.assertEqual(controller["exact_headers"], 48)
                self.assertIs(controller["weight_payload_verified"], False)
                metadata = json.loads(metadata_raw)
                self.assertEqual((metadata["model_id"], metadata["revision"]), (MODEL_ID, REVISION))
                self.assertIs(metadata["payload_verified"], False)
                tree = {item["path"]: item for item in json.loads(tree_raw)}
                shards = {item["shard"]: item for item in metadata["shards"]}
                expected_names = {f"model-{index:05d}-of-00048.safetensors" for index in range(1, 49)}
                self.assertEqual({name for name in files if name.endswith(".safetensors")}, expected_names)
                self.assertEqual(set(shards), expected_names)
                self.assertEqual(set(SHARD_HEADERS_SHA256), expected_names)
                for name in sorted(expected_names):
                    with self.subTest(shard=name):
                        self.assertEqual(files[name]["lfs_oid"], tree[name]["lfs"]["oid"])
                        self.assertRegex(files[name]["lfs_oid"], r"^[0-9a-f]{64}$")
                        self.assertEqual(files[name]["lfs_size"], tree[name]["lfs"]["size"])
                        self.assertEqual(files[name]["bytes"], tree[name]["size"])
                        self.assertEqual(files[name]["bytes"], shards[name]["file_bytes"])
                        self.assertEqual(files[name]["bytes"], files[name]["lfs_size"])
                        self.assertEqual(shards[name]["header_sha256"], SHARD_HEADERS_SHA256[name])
                self.assertEqual(acquire._validate_controller_gate(_bound_gate()), _bound_gate())
                self.assertFalse(Path(".superpowers").exists())
            finally:
                os.chdir(previous)

    def test_each_modified_authority_file_is_rejected(self):
        for name, message in (
            ("task-1-controller-provenance.json", "controller provenance digest differs"),
            ("source-tree.json", "source-tree digest differs"),
            ("source-metadata/receipt.json", "source-metadata digest differs"),
        ):
            with self.subTest(file=name), tempfile.TemporaryDirectory() as directory:
                private_root = Path(directory) / "authority"
                shutil.copytree(AUTHORITY, private_root)
                target = private_root / name
                target.write_bytes(target.read_bytes() + b"\n")
                with patch.object(acquire, "_authority_root", return_value=private_root):
                    with self.assertRaisesRegex(MirageError, message):
                        acquire._read_authority()
                    with self.assertRaisesRegex(MirageError, message):
                        acquire._validate_controller_gate(_bound_gate())

    def test_self_authored_or_foreign_gate_is_rejected(self):
        historical = {name: value for name, value in _bound_gate().items()
                      if name in ("qualified", "task2_commit", "hardware_runtime_sm", "shard_headers_sha256")}
        with self.assertRaisesRegex(MirageError, "controller_provenance_sha256 is not bound"):
            acquire._validate_controller_gate(historical)
        for field in _bound_gate():
            with self.subTest(field=field):
                gate = _bound_gate()
                gate[field] = "foreign"
                with self.assertRaisesRegex(MirageError, f"{field} is not bound"):
                    acquire._validate_controller_gate(gate)
        gate = _bound_gate()
        gate["controller_provenance"] = {"passed": True, "weight_payload_verified": True}
        with self.assertRaisesRegex(MirageError, "controller provenance content differs"):
            acquire._validate_controller_gate(gate)


if __name__ == "__main__":
    unittest.main()

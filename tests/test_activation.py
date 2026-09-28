from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mirage.activation import load_activation_manifest, validate_activation_inputs
from mirage.block_store import PackedBlockStore
from mirage.errors import MirageError

MODEL_ID = "fixture/target"
REVISION = "fixture-revision"
LAYOUT = "a" * 64
KERNEL = "fixture-expert-kernel-v1"
SLOT_BYTES = 4096


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_package(
    root: Path,
    name: str,
    owner: str,
    expert_id: int,
    *,
    kernel: str = KERNEL,
    scope: str = "fixture",
) -> tuple[Path, Path, str]:
    package = root / "packages" / name
    package.mkdir(parents=True)
    payload = bytes((expert_id + index) % 251 for index in range(SLOT_BYTES))
    (package / "experts.pack").write_bytes(payload)
    pack_sha256 = hashlib.sha256(payload).hexdigest()
    index = {
        "schema_version": 1,
        "package_kind": "fixture-execution-package",
        "scope": scope,
        "compiler_id": "fixture-compiler",
        "model_id": MODEL_ID,
        "revision": REVISION,
        "source_layout_sha256": LAYOUT,
        "source_manifest_sha256": "b" * 64,
        "config_sha256": "c" * 64,
        "owner": owner,
        "target_sm": "sm_fixture",
        "kernel_id": kernel,
        "kernel_plugin_abi": 1,
        "quantization_id": "fixture-quantization-v1",
        "quantization": {"method": "fixture"},
        "workspace": {"bytes_per_token": 256, "max_tokens": 1},
        "alignment": SLOT_BYTES,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": SLOT_BYTES,
        "data_bytes": SLOT_BYTES,
        "padding_bytes": 0,
        "pack_bytes": SLOT_BYTES,
        "pack_sha256": pack_sha256,
        "blocks": [
            {
                "layer_id": 7,
                "expert_id": expert_id,
                "owner": owner,
                "pack_offset": 0,
                "useful_bytes": SLOT_BYTES,
                "stored_bytes": SLOT_BYTES,
                "padding_bytes": 0,
                "sha256": pack_sha256,
                "tensors": [
                    {
                        "role": "fixture_weight",
                        "block_offset": 0,
                        "length": SLOT_BYTES,
                        "dtype": "U8",
                        "shape": [SLOT_BYTES],
                        "element_strides": [1],
                        "sha256": pack_sha256,
                        "sources": [],
                    }
                ],
            }
        ],
    }
    index_path = package / "index.json"
    _write_json(index_path, index)
    package_sha256 = hashlib.sha256(index_path.read_bytes()).hexdigest()
    receipt = root / "bindings" / f"{name}.json"
    with PackedBlockStore(package, expected_owner=owner, verify_pack=True) as store:
        store.write_binding_receipt(receipt)
    return package, receipt, package_sha256


def _manifest(
    root: Path,
    packages: list[tuple[Path, Path, str, str]],
    **updates: object,
) -> Path:
    value: dict[str, object] = {
        "schema_version": 1,
        "runtime_abi": "mirage-package-runtime-v1",
        "target": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "source_layout_sha256": LAYOUT,
            "target_sm": "sm_fixture",
        },
        "packages": [
            {
                "role": "routed-experts",
                "owner": owner,
                "package_dir": str(package.relative_to(root)),
                "binding_receipt": str(receipt.relative_to(root)),
                "package_sha256": package_sha256,
            }
            for package, receipt, package_sha256, owner in packages
        ],
        "arena": {"slots": 2, "demand_slots": 2},
        "io": {
            "mode": "io-uring-direct",
            "queue_depth": 2,
            "prewarm_blocks": 0,
            "register_files": True,
            "register_buffers": "required",
        },
        "integrity": {
            "activation": "verified-local-binding",
            "fault": "retained-fd",
        },
    }
    value.update(updates)
    path = root / "activation.json"
    _write_json(path, value)
    return path


class ActivationManifestTest(unittest.TestCase):
    def test_accepts_two_arbitrary_owner_packages(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            west = _write_package(
                root, "west", "owner-west", 41, scope="fixture-west"
            )
            east = _write_package(
                root, "east", "owner-east", 3, scope="fixture-east"
            )
            path = _manifest(
                root,
                [(*west, "owner-west"), (*east, "owner-east")],
            )
            result = validate_activation_inputs(load_activation_manifest(path))
        self.assertEqual(result.package_count, 2)
        self.assertEqual(result.expert_count, 2)
        self.assertEqual(result.owners, ("owner-east", "owner-west"))
        self.assertEqual(result.kernel_ids, (KERNEL,))
        self.assertEqual(result.arena_slot_bytes, SLOT_BYTES)

    def test_rejects_duplicate_expert_keys_across_owners(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = _write_package(root, "first", "alpha", 9)
            second = _write_package(root, "second", "omega", 9)
            path = _manifest(root, [(*first, "alpha"), (*second, "omega")])
            with self.assertRaisesRegex(MirageError, "duplicate Expert Key"):
                validate_activation_inputs(load_activation_manifest(path))

    def test_rejects_stale_local_binding(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = _write_package(root, "only", "owner", 1)
            path = _manifest(root, [(*package, "owner")])
            with (package[0] / "experts.pack").open("r+b") as stream:
                stream.write(b"X")
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                validate_activation_inputs(load_activation_manifest(path))

    def test_rejects_incompatible_kernel_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = _write_package(root, "first", "alpha", 1)
            second = _write_package(
                root, "second", "omega", 2, kernel="different-kernel"
            )
            path = _manifest(root, [(*first, "alpha"), (*second, "omega")])
            with self.assertRaisesRegex(MirageError, "incompatible kernel"):
                validate_activation_inputs(load_activation_manifest(path))

    def test_rejects_unknown_schema_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = _write_package(root, "only", "owner", 1)
            path = _manifest(root, [(*package, "owner")], surprise=True)
            with self.assertRaisesRegex(MirageError, "unknown fields: surprise"):
                load_activation_manifest(path)

    def test_rejects_boolean_schema_version(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            package = _write_package(root, "only", "owner", 1)
            path = _manifest(root, [(*package, "owner")], schema_version=True)
            with self.assertRaisesRegex(MirageError, "schema_version must be 1"):
                load_activation_manifest(path)


if __name__ == "__main__":
    unittest.main()

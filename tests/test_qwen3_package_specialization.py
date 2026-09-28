"""Offline byte-reuse seam: no checkpoint/compiler or CUDA test doubles."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "runtime/experiments/qwen3_moe/resident_control"
sys.path.insert(0, str(TOOLS))
from specialize_package import copy_pack, proofs

PROOF_ROOT = Path(__file__).resolve().parents[1] / "reports/qwen3-fully-resident-control/batch-check-3"
PROOF_NAMES = ("routed-65.json", "routed-1024.json", "qkv.json", "attention_output.json", "gqa-batch.json",
               "basic-native-17/comparison.json", "basic-native-1024/comparison.json", "basic-native-1/comparison.json")


class BatchProofAdmissionTest(unittest.TestCase):
    """Exercise the agreed proofs(root) seam using real receipt files, not CUDA mocks."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="qwen-proof-admission-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.original = {name: (PROOF_ROOT / name).read_bytes() for name in PROOF_NAMES}
        for name, raw in self.original.items():
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)

    def reject_changed(self, name, change):
        value = json.loads(self.original[name])
        change(value)
        target = self.root / name
        target.write_text(json.dumps(value))
        try:
            with self.assertRaises(ValueError):
                proofs(self.root)
        finally:
            target.write_bytes(self.original[name])

    def test_retained_actual_batch_receipts_return_their_original_content_identities(self):
        # Independently retained shasum results; no native output is generated
        # or changed by this offline admission test.
        expected = {
            "routed-65.json": "2b94c6c2fc5f997bf3559f8415a443fe5fd9d814c42310321286d790bf83469e",
            "routed-1024.json": "cc1721e9a06354a0d061a508c968548677948dc2a306bc002ef17d32bb74ee10",
            "qkv.json": "59224537f0030f58318b42b30db35aa03b741427efaede6f19b1ae568d0cf14f",
            "attention_output.json": "426342e5115ef330448e9ca71d1323492da4b0547909b3a2b29539df12770683",
            "gqa-batch.json": "88bbd61bbd29a66871e9776a62020a7f2fe3db35ae4406e8acda0e88ac0996e1",
            "basic-native-17/comparison.json": "769ffdbc3238bea39685b4222c1db70b1ec3ef01bbe8d4609947eeb415d789c9",
            "basic-native-1024/comparison.json": "16167baf6c83de8d8e85ddaa2b841fa1bf6739641b9f68815db7e26119897f6a",
            "basic-native-1/comparison.json": "4373e048ef3c9b16ec451396adca35d89ccfd5c850d70c7ba1dbed367fa9d9df",
        }
        self.assertEqual(proofs(self.root), expected)
        self.assertEqual({name: (self.root / name).read_bytes() for name in PROOF_NAMES}, self.original)

    def test_native_batch_proofs_reject_wrong_workspace_projection_and_empty_execution(self):
        for name, changes in (
            ("routed-65.json", {"workspace_bytes": 0, "launches": 0, "unique_experts": 0,
                                "grouped_gemms_per_forward": 0, "inactive_tail_unchanged": False}),
            ("routed-1024.json", {"workspace_bytes": 44844, "readonly_unchanged": False}),
            ("qkv.json", {"projection": "attention_output", "workspace_bytes": 4227072,
                          "complete_input_scale_bytes": 0, "launches": 0}),
            ("attention_output.json", {"projection": "qkv", "workspace_bytes": 2113536,
                                       "guards_and_exact_allocations": False}),
        ):
            for field, replacement in changes.items():
                with self.subTest(name=name, field=field):
                    self.reject_changed(name, lambda value: value.update({field: replacement}))

    def test_gqa_requires_each_causal_extent_and_positive_complete_bf16_counts(self):
        changes = (
            lambda value: value.update(cases=[{"position": 0, "tokens": 0, "elements": 0,
                                               "matching_bf16": 0, "max_abs": 0.0}] * 4),
            lambda value: value["cases"].__setitem__(1, dict(value["cases"][0])),
            lambda value: value["cases"][0].update(tokens=17),
            lambda value: value["cases"][0].update(elements=1, matching_bf16=1),
            lambda value: value["cases"][0].update(max_abs=float("nan")),
            lambda value: value.update(fa2_sha256="0" * 64),
        )
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                self.reject_changed("gqa-batch.json", change)

    def test_basic_requires_nine_unique_case_scopes_and_every_exact_output_check(self):
        changes = (
            lambda value: value.update(cases=[value["cases"][0]] * 9),
            lambda value: value["cases"][0].update(case="initialize_residual_rmsnorm-varying-c1-t17"),
            lambda value: value["cases"][0].update(case="initialize_residual_rmsnorm-varying-c1024-t1"),
            lambda value: value["cases"][0].update(checks=value["cases"][0]["checks"][:1]),
            lambda value: value["cases"][4]["checks"][1].update(file="output0.bin"),
            lambda value: value["cases"][0]["checks"][0].update(bytes=0),
            lambda value: value["cases"][0]["checks"][0].update(bytes=4096),
            lambda value: value["cases"][0]["checks"][0].update(equal=False),
            lambda value: value["cases"][0]["checks"][0].update(first_different_byte=0),
            lambda value: value["cases"][0]["checks"][0].update(actual_sha256="0" * 64),
            lambda value: value["cases"][0]["checks"][0].update(actual_sha256="invalid", expected_sha256="invalid"),
            lambda value: value["cases"][0].update(exit=False),
            lambda value: value.update(binary_sha256="0" * 64),
            lambda value: value.update(reference_sha256="0" * 64),
        )
        for index, change in enumerate(changes):
            with self.subTest(index=index):
                self.reject_changed("basic-native-17/comparison.json", change)


class IndependentWeightCopyTest(unittest.TestCase):
    def test_existing_destination_is_preserved_not_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.pack", root / "target.pack"
            source.write_bytes(b"new bytes")
            target.write_bytes(b"existing published bytes")
            with self.assertRaises(ValueError):
                copy_pack(source, target, hashlib.sha256(source.read_bytes()).hexdigest(), 9)
            self.assertEqual(target.read_bytes(), b"existing published bytes")

    def test_new_inode_copy_preserves_original_binding_identity_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.pack", root / "target.pack"
            payload = bytes(range(256)) * 64
            source.write_bytes(payload)
            before = source.stat()
            copy_pack(source, target, hashlib.sha256(payload).hexdigest(), len(payload))
            after, new = source.stat(), target.stat()
            for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"):
                self.assertEqual(getattr(before, field), getattr(after, field))
            self.assertNotEqual((after.st_dev, after.st_ino), (new.st_dev, new.st_ino))
            self.assertEqual(target.read_bytes(), payload)

    def test_wrong_content_hash_does_not_publish_a_pack(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.pack", root / "target.pack"
            source.write_bytes(b"immutable")
            with self.assertRaises(ValueError):
                copy_pack(source, target, "0" * 64, 9)
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()

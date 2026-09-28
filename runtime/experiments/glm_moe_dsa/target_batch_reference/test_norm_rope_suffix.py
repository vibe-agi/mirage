from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from full_generation_reference.capture import save_raw
from target_batch_reference import norm_rope_suffix as suffix


class NormRopeSuffixContractTest(unittest.TestCase):
    def test_extra_observation_is_separate_and_cannot_replace_frozen_capture(self):
        value = {"raw": b"\x01", "dtype": "U8", "shape": [1],
                 "element_strides": [1], "actual_view": {"storage_bytes": 1}}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            for index, extra in enumerate((
                {},
                {"captures": {}, "evidence": {"ok": True}},
                {"captures": {"../escape": value}, "evidence": {"ok": True}},
                {"captures": {"query_../escape": value}, "evidence": {"ok": True}},
                {"captures": {"bmm_existing": value}, "evidence": {"ok": True}},
                {"captures": {"bmm_new": value}, "evidence": {}},
            )):
                with self.subTest(extra=extra), self.assertRaises(suffix.NormRopeSuffixError):
                    suffix._publish(root / str(index), {"bmm_existing": value}, {}, extra)
                self.assertFalse((root / str(index)).exists())
            original = {"positions": value}
            receipt = suffix._publish(root / "valid", original, {"schema_version": 1},
                                      {"captures": {"bmm_q_input": value},
                                       "evidence": {"kind": "observed-original-bmm"}})
            self.assertEqual(set(original), {"positions"})
            self.assertEqual(set(receipt["artifacts"]), {"positions", "bmm_q_input"})
            self.assertEqual(receipt["extra_observation"]["kind"], "observed-original-bmm")
            artifact = dict(value, actual_view={"kind": "offline-provenance",
                                               "original_filename": "kernel.cubin"})
            receipt = suffix._publish(root / "query", original, {"schema_version": 1},
                                      {"captures": {"query_artifact_cubin": artifact},
                                       "evidence": {"kind": "observed-original-query"}})
            self.assertEqual((root / "query/query-artifact-cubin.bin").read_bytes(), b"\x01")
            self.assertEqual(receipt["physical_views"]["query_artifact_cubin"],
                             artifact["actual_view"])

    def test_fixture_has_no_configurable_model_inputs(self) -> None:
        fixture = suffix._expected_fixture()
        self.assertEqual(fixture["suffix_ids"], [358, 2776])
        self.assertEqual(fixture["suffix"]["positions"], [2048, 2049])
        self.assertEqual(fixture["suffix"]["slot_mapping"], [2048, 2049])
        self.assertEqual(fixture["suffix"]["per_token_seq_lens"], [2049, 2050])

    def test_typed_input_is_opened_and_hash_checked(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            root = Path(temporary)
            record = save_raw(root, "hidden", b"\x01\x02\x03\x04", "U8", [4], [1])
            spec = ("hidden.bin", "U8", [4], [1], 4)
            self.assertEqual(
                suffix._load_typed(root, record, spec, "fixture"),
                b"\x01\x02\x03\x04",
            )
            changed = dict(record)
            changed["bytes"] = 3
            with self.assertRaisesRegex(suffix.NormRopeSuffixError, "descriptor"):
                suffix._load_typed(root, changed, spec, "fixture")

    def test_two_reference_payloads_must_be_byte_identical(self) -> None:
        receipt = {
            "target": {"model_id": "m"},
            "fixture": {"positions": [2048, 2049]},
            "implementation": {"provider": "p"},
            "load": {"weights": "same"},
            "prefix": {"cache_sha256": "a" * 64},
        }
        left = {
            "receipt": receipt,
            "artifacts": {role: role.encode() for role in suffix._ARTIFACT_SPECS},
            "caches": {
                owner: {"before": owner.encode(), "after": b"after"}
                for owner in suffix._CACHE_SPECS
            },
        }
        right = {
            "receipt": {
                key: value.copy() if isinstance(value, dict) else value
                for key, value in receipt.items()
            },
            "artifacts": dict(left["artifacts"]),
            "caches": {
                owner: dict(value) for owner, value in left["caches"].items()
            },
        }
        suffix.compare_references(left, right)
        right["artifacts"]["hidden"] = b"different"
        with self.assertRaisesRegex(suffix.NormRopeSuffixError, "hidden bytes"):
            suffix.compare_references(left, right)

    def test_publish_writes_receipt_after_immutable_artifact(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temporary:
            output = Path(temporary) / "capture"
            captures = {
                "positions": {
                    "raw": (2048).to_bytes(8, "little")
                    + (2049).to_bytes(8, "little"),
                    "dtype": "I64",
                    "shape": [2],
                    "element_strides": [1],
                    "actual_view": {
                        "element_strides": [1],
                        "storage_offset": 0,
                        "storage_bytes": 16,
                    },
                }
            }
            receipt = {"schema_version": 1, "status": "reference-complete"}
            suffix._publish(output, captures, receipt)
            self.assertEqual(
                (output / "positions.bin").read_bytes(), captures["positions"]["raw"]
            )
            self.assertTrue((output / "receipt.json").is_file())
            self.assertEqual(receipt["artifacts"]["positions"]["sha256"], suffix._sha256(captures["positions"]["raw"]))


if __name__ == "__main__":
    unittest.main()

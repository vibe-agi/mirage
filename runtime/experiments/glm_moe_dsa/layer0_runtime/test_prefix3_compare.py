"""Offline literal supplement fixtures, never evidence of native arithmetic."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import prefix_extra_capture as extra
import prefix_reference as original
from layer0_runtime import prefix3_compare as compare
from test_prefix_extra_capture import REFERENCE, literal_capture

from mirage.errors import MirageError

EXTRA_ORDER = (
    "ffn_input",
    "route_weights",
    "routed_output",
    "shared_output",
    "final_norm",
    "all_logits",
    "greedy",
)


class WireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with original.prefix_reference(REFERENCE) as source:
            cls.source = source
        with extra.replay_p0(REFERENCE) as replay:
            cls.replay = replay
            cls.capture = literal_capture(replay)
        profile = json.loads(cls.source.worker_profile_json)
        profile["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
            "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
        )
        cls.profile = original.frozen.aot.canonical_json(profile)
        cls.expected_wire = (
            b"".join(
                tensor.raw
                for layer in cls.source.positions[0].layers
                for tensor in (*layer.expected_inputs, *layer.expected_states)
            )
            + bytes(12288)
            + b"".join(cls.capture[role] for role in EXTRA_ORDER)
        )

    def reference(self):
        return compare._freeze_reference(
            self.source,
            {role: self.capture[role] for role in EXTRA_ORDER},
            worker_profile_json=self.profile,
        )

    def literal_pair(self, root):
        """SHA-bound file-contract fixture, NOT an actual CUDA producer receipt."""
        files = {}
        for run in ("first", "second"):
            for directory, names in (
                ("observed", self.capture),
                ("unhooked", extra._COMMON_ROLES),
            ):
                for role in names:
                    name = f"{run}/{directory}/{role}.bin"
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(self.capture[role])
                    files[name] = {
                        "file": name,
                        "bytes": len(self.capture[role]),
                        "sha256": original.frozen._sha(self.capture[role]),
                    }
        receipt = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-prefix3-extra-p0-pair",
            "pair_verified": True,
            "scope": self.replay.receipt()["scope"],
            "reference": self.replay.receipt(),
            "source_sha256": {
                "/source/runtime/experiments/glm_moe_dsa/prefix_extra_capture.py": "4798b78730987dda81a5996d48941d302929e3d3780e4442acf8da5779d3a821"
            },
            "worker_reference_profile": json.loads(self.profile),
            "actual_p0_replays": 4,
            "fresh_worker_count": 2,
            # Not interpreted as execution evidence by the byte comparator.
            "executions": [{"fixture_only": True}, {"fixture_only": True}],
            "pair": extra.compare_capture_pair(self.capture, self.capture, self.replay),
            "raw_files": files,
            "compiler_binaries": [],
            "head_weight_reference": extra._HEAD_WEIGHT_REFERENCE,
            "public_blas_log_review_required": True,
            "native_parity": False,
            "original_65_reference_rerun": False,
        }
        raw = original.frozen.aot.canonical_json(receipt) + b"\n"
        (root / "receipt.json").write_bytes(raw)
        return original.frozen._sha(raw), receipt

    def test_complete_p0_wire_is_exact_but_literal_extra_does_not_prove_producer(self):
        reference = self.reference()
        result = compare.compare_p0(self.expected_wire, reference).receipt()
        self.assertEqual(len(self.expected_wire), 974920)
        self.assertTrue(result["byte_exact"])
        self.assertEqual(result["position"], 0)
        self.assertEqual(len(result["roles"]), 35)
        self.assertEqual(result["roles"][27]["role"], "reset_residual_diagnostic")
        self.assertEqual(result["roles"][27]["wire_offset"], 603680)
        self.assertEqual(result["roles"][-1]["wire_offset"], 974912)
        self.assertEqual(
            result["reference_authentication"], "private_byte_contract_only"
        )
        self.assertFalse(result["producer_execution_proven_by_comparator"])
        self.assertFalse(result["complete_C4"])

    def test_public_expected_reader_closes_complete_paired_raw_and_actual_fd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            digest, _ = self.literal_pair(root)
            actual = root / "actual.bin"
            actual.write_bytes(self.expected_wire)
            with compare.prefix3_reference(
                REFERENCE, root, extra_receipt_sha256=digest
            ) as reference:
                report = compare.compare_p0_file(
                    actual,
                    reference,
                    actual_sha256=original.frozen._sha(self.expected_wire),
                ).receipt()
            self.assertTrue(report["byte_exact"])
            self.assertEqual(report["extra_receipt_sha256"], digest)
            self.assertEqual(
                report["reference_authentication"],
                "sha_bound_original_and_paired_extra_bytes",
            )
            self.assertFalse(report["producer_execution_proven_by_comparator"])
            self.assertFalse(report["complete_C4"])

    def test_first_difference_reports_every_role_in_full_wire_packing_order(self):
        expected = (
            (0, "input_hidden", 0),
            (0, "hidden", 12288),
            (0, "residual", 24576),
            (0, "model.layers.0.self_attn.attn", 36864),
            (0, "model.layers.0.self_attn.indexer.k_cache", 120832),
            (0, "topk", 137728),
            (1, "input_hidden", 145920),
            (1, "input_residual", 158208),
            (1, "hidden", 170496),
            (1, "residual", 182784),
            (1, "model.layers.1.self_attn.attn", 195072),
            (1, "model.layers.1.self_attn.indexer.k_cache", 279040),
            (1, "topk", 295936),
            (2, "input_hidden", 304128),
            (2, "input_residual", 316416),
            (2, "hidden", 328704),
            (2, "residual", 340992),
            (2, "model.layers.2.self_attn.attn", 353280),
            (2, "model.layers.2.self_attn.indexer.k_cache", 437248),
            (2, "topk", 454144),
            (3, "input_hidden", 462336),
            (3, "input_residual", 474624),
            (3, "hidden", 486912),
            (3, "residual", 499200),
            (3, "model.layers.3.self_attn.attn", 511488),
            (3, "topk", 595456),
            (3, "route_ids", 603648),
            (0, "reset_residual_diagnostic", 603680),
            (3, "ffn_input", 615968),
            (3, "route_weights", 628256),
            (3, "routed_expert_output", 628288),
            (3, "shared_expert_output", 640576),
            (-1, "model.final_norm", 652864),
            (-1, "logits", 665152),
            (-1, "greedy", 974912),
        )
        reference = self.reference()
        for layer, role, offset in expected:
            with self.subTest(role=role, layer=layer):
                altered = bytearray(self.expected_wire)
                altered[offset + 3] ^= 1
                with self.assertRaises(compare.ComparisonMismatch) as raised:
                    compare.compare_p0(bytes(altered), reference)
                self.assertEqual(
                    raised.exception.first_divergence.receipt(),
                    {
                        "position": 0,
                        "layer": layer,
                        "role": role,
                        "byte_offset": 3,
                        "wire_offset": offset + 3,
                        "expected": self.expected_wire[offset + 3],
                        "actual": altered[offset + 3],
                    },
                )
                self.assertIn(f"role={role}", str(raised.exception))

    def test_missing_trailing_and_earlier_mutation_never_qualify(self):
        reference = self.reference()
        for actual, role, offset, missing in (
            (b"", "input_hidden", 0, True),
            (self.expected_wire[:603648], "route_ids", 603648, True),
            (self.expected_wire[:-1], "greedy", 974919, True),
            (self.expected_wire + b"Z", "<trailing>", 974920, False),
            (
                bytes([self.expected_wire[0] ^ 1]) + self.expected_wire[1:-1],
                "input_hidden",
                0,
                False,
            ),
        ):
            with self.subTest(role=role, size=len(actual)):
                with self.assertRaises(compare.ComparisonMismatch) as raised:
                    compare.compare_p0(actual, reference)
                difference = raised.exception.first_divergence
                self.assertEqual(
                    (difference.role, difference.wire_offset), (role, offset)
                )
                if missing:
                    self.assertIsNone(difference.actual)
        with self.assertRaisesRegex(ValueError, "immutable"):
            compare.compare_p0(bytearray(self.expected_wire), reference)

    def test_actual_nan_wrong_route_and_consumer_topk_report_exact_first_bytes(self):
        for offset, replacement, role in (
            (615968, b"\xc0\x7f", "ffn_input"),
            (628256, struct.pack("<f", float("nan")), "route_weights"),
            (603648, struct.pack("<i", 256), "route_ids"),
            (595456, struct.pack("<i", 1), "topk"),
        ):
            actual = (
                self.expected_wire[:offset]
                + replacement
                + self.expected_wire[offset + len(replacement) :]
            )
            with (
                self.subTest(role=role),
                self.assertRaises(compare.ComparisonMismatch) as raised,
            ):
                compare.compare_p0(actual, self.reference())
            self.assertEqual(raised.exception.first_divergence.role, role)
            self.assertGreaterEqual(
                raised.exception.first_divergence.wire_offset, offset
            )

    def test_expected_dictionary_extent_metadata_and_profile_fail_closed(self):
        for kind in ("missing", "unknown", "mutable", "short", "nan"):
            extras = {name: self.capture[name] for name in EXTRA_ORDER}
            if kind == "missing":
                del extras["greedy"]
            elif kind == "unknown":
                extras["router_logits"] = bytes(1024)
            elif kind == "mutable":
                extras["ffn_input"] = bytearray(extras["ffn_input"])
            elif kind == "short":
                extras["ffn_input"] = extras["ffn_input"][:-1]
            else:
                extras["ffn_input"] = b"\xc0\x7f" + extras["ffn_input"][2:]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                compare._freeze_reference(
                    self.source, extras, worker_profile_json=self.profile
                )
        reference = self.reference()
        for bad in (
            dataclasses.replace(reference.parts[0], wire_offset=1),
            dataclasses.replace(reference.parts[0], sha256="0" * 64),
            dataclasses.replace(
                reference.parts[0],
                descriptor=dataclasses.replace(
                    reference.parts[0].descriptor, shape=(6144, 1)
                ),
            ),
        ):
            with self.assertRaises(ValueError):
                compare.compare_p0(
                    self.expected_wire,
                    dataclasses.replace(reference, parts=(bad, *reference.parts[1:])),
                )
        with self.assertRaisesRegex(ValueError, "profile"):
            compare.compare_p0(
                self.expected_wire,
                dataclasses.replace(
                    reference, worker_profile_json=self.source.worker_profile_json
                ),
            )

    def test_caller_mutations_do_not_change_frozen_bytes_or_descriptors(self):
        extras = {name: self.capture[name] for name in EXTRA_ORDER}
        reference = compare._freeze_reference(
            self.source, extras, worker_profile_json=self.profile
        )
        extras.clear()
        result = compare.compare_p0(self.expected_wire, reference)
        report = result.receipt()
        report["roles"][0]["wire_offset"] = -1
        report["roles"][0]["shape"][0] = 42
        self.assertEqual(result.receipt()["roles"][0]["wire_offset"], 0)
        self.assertEqual(result.receipt()["roles"][0]["shape"], [1, 6144])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            reference.parts[0].wire_offset = 1

    def test_malformed_authentication_metadata_cannot_label_comparison_certified(self):
        for changes in (
            {"authentication": "complete_C4"},
            {"authentication": "sha_bound_original_and_paired_extra_bytes"},
            {"extra_receipt_sha256": "0" * 64},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare.compare_p0(
                    self.expected_wire, dataclasses.replace(self.reference(), **changes)
                )

    def test_fifo_directory_and_symlink_actual_are_fast_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "fifo"
            os.mkfifo(path)
            script = (
                "import sys; from layer0_runtime.prefix3_compare import compare_p0_file\n"
                "compare_p0_file(sys.argv[1], None, actual_sha256='0'*64)"
            )
            result = subprocess.run(
                [sys.executable, "-c", script, str(path)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("regular", result.stderr)
            with self.assertRaisesRegex(Exception, "regular"):
                compare.compare_p0_file(root, self.reference(), actual_sha256="0" * 64)
            (root / "link").symlink_to(path)
            with self.assertRaisesRegex(ValueError, "symlink"):
                compare.compare_p0_file(
                    root / "link", self.reference(), actual_sha256="0" * 64
                )

    def test_actual_file_hash_and_empty_file_remain_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "actual.bin"
            path.write_bytes(self.expected_wire)
            with self.assertRaisesRegex(ValueError, "identity"):
                compare.compare_p0_file(path, self.reference(), actual_sha256="0" * 64)
            path.write_bytes(b"")
            with self.assertRaises(compare.ComparisonMismatch) as raised:
                compare.compare_p0_file(
                    path, self.reference(), actual_sha256=original.frozen._sha(b"")
                )
            self.assertEqual(raised.exception.first_divergence.wire_offset, 0)

    def test_public_receipt_role_extent_metadata_profile_and_scope_negatives(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, good = self.literal_pair(root)
            for case in (
                "missing",
                "unknown",
                "offset",
                "shape",
                "hash",
                "source",
                "profile",
                "old_profile",
                "position",
                "original",
                "unhooked_extent",
            ):
                receipt = copy.deepcopy(good)
                if case == "missing":
                    del receipt["raw_files"]["second/observed/router_logits.bin"]
                elif case == "unknown":
                    name = "first/observed/unknown.bin"
                    receipt["raw_files"][name] = {
                        "file": name,
                        "bytes": 1,
                        "sha256": "0" * 64,
                    }
                elif case == "offset":
                    receipt["raw_files"]["first/observed/ffn_input.bin"]["offset"] = 1
                elif case == "shape":
                    receipt["pair"]["artifacts"]["ffn_input"]["shape"] = [6144]
                elif case == "hash":
                    receipt["pair"]["artifacts"]["ffn_input"]["sha256"] = "0" * 64
                elif case == "source":
                    receipt["source_sha256"][
                        "/source/runtime/experiments/glm_moe_dsa/prefix_extra_capture.py"
                    ] = "ef4ffea2cfebb913f0dfe6ffc9685296a3f58b23a5ea0b1e63c215d01ca1537c"
                elif case == "profile":
                    receipt["worker_reference_profile"]["unapproved_precision"] = "fast"
                elif case == "old_profile":
                    receipt["worker_reference_profile"] = json.loads(
                        self.source.worker_profile_json
                    )
                elif case == "position":
                    receipt["scope"]["positions"] = [1]
                elif case == "original":
                    receipt["reference"]["case"]["position"] = 1
                else:
                    receipt["raw_files"]["second/unhooked/all_logits.bin"]["bytes"] -= 2
                raw = original.frozen.aot.canonical_json(receipt) + b"\n"
                (root / "receipt.json").write_bytes(raw)
                with (
                    self.subTest(case=case),
                    self.assertRaises(ValueError),
                    compare.prefix3_reference(
                        REFERENCE, root, extra_receipt_sha256=original.frozen._sha(raw)
                    ),
                ):
                    self.fail("malformed expected receipt yielded a reference")

    def test_all_pair_roles_including_non_wire_and_unhooked_are_read_and_compared(self):
        for name in (
            "second/observed/router_logits.bin",
            "second/observed/ffn_input.bin",
            "second/unhooked/final_norm.bin",
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                _, receipt = self.literal_pair(root)
                path = root / name
                raw = path.read_bytes()
                raw = bytes([raw[0] ^ 1]) + raw[1:]
                path.write_bytes(raw)
                receipt["raw_files"][name]["sha256"] = original.frozen._sha(raw)
                encoded = original.frozen.aot.canonical_json(receipt) + b"\n"
                (root / "receipt.json").write_bytes(encoded)
                with (
                    self.assertRaises(ValueError),
                    compare.prefix3_reference(
                        REFERENCE,
                        root,
                        extra_receipt_sha256=original.frozen._sha(encoded),
                    ),
                ):
                    self.fail("partial paired comparison qualified")

    def test_nan_supplement_is_rejected_even_with_updated_extent_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _, receipt = self.literal_pair(root)
            for run in ("first", "second"):
                name = f"{run}/observed/route_weights.bin"
                path = root / name
                raw = struct.pack("<f", float("nan")) + path.read_bytes()[4:]
                path.write_bytes(raw)
                receipt["raw_files"][name]["sha256"] = original.frozen._sha(raw)
            encoded = original.frozen.aot.canonical_json(receipt) + b"\n"
            (root / "receipt.json").write_bytes(encoded)
            with (
                self.assertRaisesRegex(ValueError, "nonfinite"),
                compare.prefix3_reference(
                    REFERENCE, root, extra_receipt_sha256=original.frozen._sha(encoded)
                ),
            ):
                self.fail("nonfinite expected weights qualified")

    def test_expected_fifo_rejects_actual_opened_object_without_waiting(self):
        for name in ("receipt.json", "second/observed/ffn_input.bin"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                digest, _ = self.literal_pair(root)
                (root / name).unlink()
                os.mkfifo(root / name)
                script = (
                    "import sys; from layer0_runtime.prefix3_compare import prefix3_reference\n"
                    "with prefix3_reference(sys.argv[1], sys.argv[2], extra_receipt_sha256=sys.argv[3]): pass"
                )
                result = subprocess.run(
                    [sys.executable, "-c", script, str(REFERENCE), str(root), digest],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("regular", result.stderr)

    def test_retained_expected_bytes_and_path_replacement_are_rejected_on_exit(self):
        for case in ("append", "replace"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                digest, _ = self.literal_pair(root)
                with (
                    self.assertRaises((ValueError, MirageError)),
                    compare.prefix3_reference(
                        REFERENCE, root, extra_receipt_sha256=digest
                    ),
                ):
                    path = root / "first/observed/ffn_input.bin"
                    if case == "append":
                        with path.open("ab") as stream:
                            stream.write(b"\x00")
                    else:
                        replacement = root / "replacement.bin"
                        replacement.write_bytes(path.read_bytes())
                        os.replace(replacement, path)


if __name__ == "__main__":
    unittest.main()

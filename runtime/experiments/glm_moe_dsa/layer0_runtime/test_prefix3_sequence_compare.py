"""Literal expected-only sequence contracts, not a CUDA numerical Oracle."""

from __future__ import annotations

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
import prefix_sequence_extra_capture as nonzero
from layer0_runtime import prefix3_compare as p0
from layer0_runtime import prefix3_sequence_compare as sequence
from test_prefix_extra_capture import REFERENCE, literal_capture
from test_prefix_sequence_extra_capture import (
    literal_pair_directory,
    literal_position_capture,
)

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


def literal_position(position):
    """Independent fixture literals; only archived states are real Oracle data."""
    old = {tensor.role: tensor.raw for tensor in position.layers[3].expected_states}
    return {
        "ffn_input": struct.pack("<H", 0x3F80 + position.position) * 6144,
        "router_logits": bytes(1024),
        "route_ids": old["route_ids"],
        "route_weights": struct.pack("<8f", *([0.3125] * 8)),
        "shared_output": bytes(12288),
        "routed_output": old["hidden"],
        "combined_output": old["hidden"],
        "layer_hidden": old["hidden"],
        "layer_residual": old["residual"],
        "mla_cache": old["model.layers.3.self_attn.attn"],
        "inherited_topk": old["topk"],
        "final_norm": b"\x80\x3f" * 6144,
        "final_residual": b"\x00\x40" * 6144,
        "all_logits": bytes(14) + b"\x80\x3f" + bytes(309744),
        "greedy": struct.pack("<q", 7),
    }


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with original.prefix_reference(REFERENCE) as source:
            cls.source = source
        profile = json.loads(source.worker_profile_json)
        profile["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
            "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
        )
        cls.profile = original.frozen.aot.canonical_json(profile)
        cls.captures = tuple(
            literal_position(position) for position in source.positions
        )
        cls.p0_reference = p0._freeze_reference(
            source,
            {name: cls.captures[0][name] for name in EXTRA_ORDER},
            worker_profile_json=cls.profile,
        )
        cls.supplements = tuple(
            (position, tuple(cls.captures[position].items()))
            for position in range(1, 65)
        )
        cls.frames = tuple(
            b"".join(
                tensor.raw
                for layer in position.layers
                for tensor in (*layer.expected_inputs, *layer.expected_states)
            )
            + (
                bytes(12288)
                if position.position == 0
                else source.positions[position.position - 1]
                .layers[3]
                .expected_states[1]
                .raw
            )
            + b"".join(cls.captures[position.position][name] for name in EXTRA_ORDER)
            for position in source.positions
        )
        cls.wire = b"".join(cls.frames)

    def reference(self):
        return sequence._freeze_sequence_reference(
            self.source,
            self.p0_reference,
            self.supplements,
            worker_profile_json=self.profile,
        )

    def test_complete_65_position_wire_keeps_real_prior_layer3_residual(self):
        reference = self.reference()
        result = sequence.compare_sequence(self.wire, reference).receipt()
        self.assertEqual(len(self.wire), 63369800)
        self.assertEqual(len(result["frames"]), 65)
        self.assertTrue(result["byte_exact"])
        self.assertEqual(
            result["reference_authentication"], "private_byte_contract_only"
        )
        self.assertFalse(result["native_execution_performed"])
        self.assertFalse(result["producer_execution_proven_by_comparator"])
        self.assertFalse(result["complete_C4"])
        self.assertEqual(
            result["frames"][0]["roles"][27]["sha256"],
            original.frozen._sha(bytes(12288)),
        )
        for position in (1, 63, 64):
            diagnostic = result["frames"][position]["roles"][27]
            prior = self.source.positions[position - 1].layers[3].expected_states[1]
            self.assertEqual(diagnostic["sha256"], prior.sha256)
            self.assertEqual(
                diagnostic["source_tensor"], f"position.{position - 1}.layer.3.residual"
            )
            self.assertEqual(diagnostic["source_file_offset"], prior.source_file_offset)
            self.assertEqual(diagnostic["wire_offset"], position * 974920 + 603680)
        self.assertEqual(result["frames"][64]["roles"][-1]["wire_offset"], 63369792)

    def test_sha_bound_actual_file_and_empty_output_use_the_same_exact_contract(self):
        reference = self.reference()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "native.bin"
            path.write_bytes(self.wire)
            result = sequence.compare_sequence_file(
                path, reference, actual_sha256=original.frozen._sha(self.wire)
            ).receipt()
            self.assertTrue(result["byte_exact"])
            self.assertEqual(result["bytes"], 63369800)
            with self.assertRaisesRegex(ValueError, "identity"):
                sequence.compare_sequence_file(path, reference, actual_sha256="0" * 64)
            path.write_bytes(b"")
            with self.assertRaises(sequence.ComparisonMismatch) as raised:
                sequence.compare_sequence_file(
                    path, reference, actual_sha256=original.frozen._sha(b"")
                )
            self.assertEqual(raised.exception.first_divergence.position, 0)
            self.assertEqual(raised.exception.first_divergence.wire_offset, 0)
            self.assertIsNone(raised.exception.first_divergence.actual)

    def test_later_position_first_difference_is_not_hidden_by_successful_p0(self):
        reference = self.reference()
        for position, role, local, layer in (
            (1, "reset_residual_diagnostic", 603680, 0),
            (63, "ffn_input", 615968, 3),
            (64, "model.layers.3.self_attn.attn", 511488, 3),
            (64, "greedy", 974912, -1),
        ):
            with self.subTest(position=position, role=role):
                offset = position * 974920 + local + 3
                actual = (
                    self.wire[:offset]
                    + bytes([self.wire[offset] ^ 1])
                    + self.wire[offset + 1 :]
                )
                with self.assertRaises(sequence.ComparisonMismatch) as raised:
                    sequence.compare_sequence(actual, reference)
                self.assertEqual(
                    raised.exception.first_divergence.receipt(),
                    {
                        "position": position,
                        "layer": layer,
                        "role": role,
                        "byte_offset": 3,
                        "wire_offset": offset,
                        "expected": self.wire[offset],
                        "actual": self.wire[offset] ^ 1,
                    },
                )

    def test_partial_extra_and_earlier_bad_byte_are_never_accepted(self):
        reference = self.reference()
        for actual, position, role, offset in (
            (self.wire[:974920], 1, "input_hidden", 974920),
            (
                self.wire[: 63 * 974920 + 603680],
                63,
                "reset_residual_diagnostic",
                63 * 974920 + 603680,
            ),
            (self.wire[:-1], 64, "greedy", 63369799),
            (self.wire + b"X", 65, "<trailing>", 63369800),
            (bytes([self.wire[0] ^ 1]) + self.wire[1:-1], 0, "input_hidden", 0),
        ):
            with (
                self.subTest(position=position, role=role),
                self.assertRaises(sequence.ComparisonMismatch) as raised,
            ):
                sequence.compare_sequence(actual, reference)
            error = raised.exception.first_divergence
            self.assertEqual(
                (error.position, error.role, error.wire_offset),
                (position, role, offset),
            )

    def test_exact_nonzero_positions_roles_and_original_identity_are_required(self):
        for supplements in (
            self.supplements[:-1],
            self.supplements + (self.supplements[-1],),
            ((2, self.supplements[0][1]),) + self.supplements[1:],
            ((True, self.supplements[0][1]),) + self.supplements[1:],
            ((1, self.supplements[0][1][:-1]),) + self.supplements[1:],
            ((1, self.supplements[0][1][::-1]),) + self.supplements[1:],
        ):
            with (
                self.subTest(first=supplements[0][0], length=len(supplements)),
                self.assertRaises(ValueError),
            ):
                sequence._freeze_sequence_reference(
                    self.source,
                    self.p0_reference,
                    supplements,
                    worker_profile_json=self.profile,
                )
        with self.assertRaises(ValueError):
            sequence._freeze_sequence_reference(
                dataclasses.replace(self.source, source_archive_sha256="0" * 64),
                self.p0_reference,
                self.supplements,
                worker_profile_json=self.profile,
            )
        with self.assertRaisesRegex(ValueError, "profile"):
            sequence._freeze_sequence_reference(
                self.source,
                self.p0_reference,
                self.supplements,
                worker_profile_json=self.source.worker_profile_json,
            )
        with self.assertRaisesRegex(ValueError, "profile"):
            sequence._freeze_sequence_reference(
                dataclasses.replace(self.source, worker_profile_json=b"{}"),
                self.p0_reference,
                self.supplements,
                worker_profile_json=self.profile,
            )

    def test_nonfinite_new_roles_are_rejected_before_any_comparison(self):
        for name, value in (
            ("router_logits", struct.pack("<f", float("nan")) + bytes(1020)),
            ("route_weights", struct.pack("<f", float("inf")) + bytes(28)),
            ("ffn_input", b"\xc0\x7f" + bytes(12286)),
        ):
            modified = dict(self.supplements[0][1])
            modified[name] = value
            supplements = ((1, tuple(modified.items())),) + self.supplements[1:]
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "nonfinite"),
            ):
                sequence._freeze_sequence_reference(
                    self.source,
                    self.p0_reference,
                    supplements,
                    worker_profile_json=self.profile,
                )

    def test_reference_descriptor_hash_and_prior_residual_cannot_be_rewritten(self):
        reference = self.reference()
        frame = reference.frames[1]
        for index, part in (
            (28, dataclasses.replace(frame.parts[28], sha256="0" * 64)),
            (28, dataclasses.replace(frame.parts[28], wire_offset=0)),
            (
                28,
                dataclasses.replace(
                    frame.parts[28], raw=bytearray(frame.parts[28].raw)
                ),
            ),
            (
                27,
                dataclasses.replace(
                    frame.parts[27],
                    raw=bytes(12288),
                    sha256=original.frozen._sha(bytes(12288)),
                ),
            ),
            (
                27,
                dataclasses.replace(
                    frame.parts[27], source_tensor="position.0.layer.6.residual"
                ),
            ),
        ):
            parts = frame.parts[:index] + (part,) + frame.parts[index + 1 :]
            bad = dataclasses.replace(
                reference,
                frames=(reference.frames[0], dataclasses.replace(frame, parts=parts))
                + reference.frames[2:],
            )
            with self.subTest(index=index), self.assertRaises(ValueError):
                sequence.compare_sequence(self.wire, bad)
        report = sequence.compare_sequence(self.wire, reference)
        detached = report.receipt()
        detached["frames"][64]["roles"][0]["shape"][0] = 999
        self.assertEqual(report.receipt()["frames"][64]["roles"][0]["shape"], [1, 6144])

    def test_actual_fifo_and_nonregular_files_reject_before_waiting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "actual.bin"
            os.mkfifo(path)
            script = (
                "from layer0_runtime.prefix3_sequence_compare import compare_sequence_file\n"
                "import sys\n"
                "compare_sequence_file(sys.argv[1], None, actual_sha256='0'*64)"
            )
            child = subprocess.run(
                [sys.executable, "-B", "-c", script, str(path)],
                capture_output=True,
                timeout=3,
                check=False,
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"regular file", child.stderr)
            with self.assertRaises((ValueError, MirageError)):
                sequence.compare_sequence_file(root, None, actual_sha256="0" * 64)
            path.unlink()
            path.write_bytes(b"a")
            link = root / "alias.bin"
            link.symlink_to(path)
            with self.assertRaises((ValueError, MirageError)):
                sequence.compare_sequence_file(link, None, actual_sha256="0" * 64)
            with path.open("r+b") as handle:
                handle.truncate(128 * 1024**2 + 1)
            with self.assertRaisesRegex(ValueError, "bounded admission"):
                sequence.compare_sequence_file(path, None, actual_sha256="0" * 64)


def literal_p0_directory(root, replay, profile):
    """The existing p0 byte receipt, with explicitly invented extra outputs."""
    values = literal_capture(replay)
    files = {}
    for run in ("first", "second"):
        for directory, names in (
            ("observed", extra._SPECS),
            ("unhooked", extra._COMMON_ROLES),
        ):
            for name in names:
                relative = f"{run}/{directory}/{name}.bin"
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(values[name])
                files[relative] = {
                    "file": relative,
                    "bytes": len(values[name]),
                    "sha256": original.frozen._sha(values[name]),
                }
    receipt = {
        "schema_version": 1,
        "kind": "glm-moe-dsa-prefix3-extra-p0-pair",
        "pair_verified": True,
        "scope": replay.receipt()["scope"],
        "reference": replay.receipt(),
        "source_sha256": {
            str(Path(extra.__file__).resolve()): original.frozen._sha(
                Path(extra.__file__).read_bytes()
            )
        },
        "worker_reference_profile": json.loads(profile),
        "actual_p0_replays": 4,
        "fresh_worker_count": 2,
        "pair": extra.compare_capture_pair(values, values, replay),
        "raw_files": files,
        "head_weight_reference": extra._HEAD_WEIGHT_REFERENCE,
        "public_blas_log_review_required": True,
        "native_parity": False,
        "original_65_reference_rerun": False,
    }
    raw = original.frozen.aot.canonical_json(receipt) + b"\n"
    (root / "receipt.json").write_bytes(raw)
    return values, original.frozen._sha(raw)


class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(
            prefix="mirage-sequence-byte-contract-"
        )
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name).resolve()
        cls.p0_root, cls.nonzero_root = cls.root / "p0", cls.root / "nonzero"
        cls.p0_root.mkdir()
        cls.nonzero_root.mkdir()
        with original.prefix_reference(REFERENCE) as source:
            cls.source = source
        profile = json.loads(source.worker_profile_json)
        profile["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
            "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380"
        )
        cls.profile = original.frozen.aot.canonical_json(profile)
        with extra.replay_p0(REFERENCE) as replay:
            first, cls.p0_sha = literal_p0_directory(cls.p0_root, replay, cls.profile)
        with nonzero.replay_nonzero(REFERENCE) as replay:
            _, cls.nonzero_sha = literal_pair_directory(cls.nonzero_root, replay)
            values = (first, *(literal_position_capture(case) for case in replay.cases))
        cls.producer_sha = original.frozen._sha(Path(nonzero.__file__).read_bytes())
        cls.wire = b"".join(
            b"".join(
                t.raw
                for layer in position.layers
                for t in (*layer.expected_inputs, *layer.expected_states)
            )
            + (
                bytes(12288)
                if position.position == 0
                else source.positions[position.position - 1]
                .layers[3]
                .expected_states[1]
                .raw
            )
            + b"".join(values[position.position][name] for name in EXTRA_ORDER)
            for position in source.positions
        )

    def context(self, **changes):
        arguments = {
            "p0_receipt_sha256": self.p0_sha,
            "nonzero_receipt_sha256": self.nonzero_sha,
            "nonzero_producer_sha256": self.producer_sha,
        }
        arguments.update(changes)
        return sequence.prefix3_sequence_reference(
            REFERENCE, self.p0_root, self.nonzero_root, **arguments
        )

    def test_reader_composes_all_three_frozen_sources_without_execution_claim(self):
        with self.context() as reference:
            comparison = sequence.compare_sequence(self.wire, reference)
        report = comparison.receipt()  # Publish ONLY after all retained readers exit.
        self.assertTrue(report["byte_exact"])
        self.assertEqual(
            report["reference_authentication"],
            "sha_bound_original_and_paired_sequence_extra_bytes",
        )
        self.assertEqual(report["p0_extra_receipt_sha256"], self.p0_sha)
        self.assertEqual(report["nonzero_extra_receipt_sha256"], self.nonzero_sha)
        self.assertEqual(report["nonzero_producer_sha256"], self.producer_sha)
        self.assertFalse(report["producer_execution_proven_by_comparator"])
        self.assertFalse(report["complete_C4"])

    def test_caller_reviewed_producer_pin_cannot_be_replaced_by_receipt_self_report(
        self,
    ):
        with (
            self.assertRaisesRegex(ValueError, "reviewed producer identity"),
            self.context(nonzero_producer_sha256="a" * 64),
        ):
            self.fail("a self-consistent but unreviewed producer was admitted")
        for change in (
            {"p0_receipt_sha256": "0" * 64},
            {"nonzero_receipt_sha256": "0" * 64},
            {"nonzero_producer_sha256": "not-a-digest"},
        ):
            with (
                self.subTest(change=change),
                self.assertRaises((ValueError, MirageError)),
                self.context(**change),
            ):
                self.fail("wrong identity entered expected context")

    def test_late_position_file_change_blocks_publication_after_equal_comparison(self):
        path = self.nonzero_root / "second/position-064/observed/ffn_input.bin"
        before = path.read_bytes()
        published = []
        compared = mutated = False
        try:
            with self.assertRaises((ValueError, MirageError)):
                with self.context() as reference:
                    immutable = reference.frames[64].parts[28].raw
                    comparison = sequence.compare_sequence(self.wire, reference)
                    compared = True
                    path.write_bytes(bytes(len(before)))
                    mutated = True
                    self.assertEqual(immutable, before)
                published.append(comparison.receipt())
        finally:
            path.write_bytes(before)
        self.assertEqual(published, [])
        self.assertTrue(
            compared and mutated, "rejection happened before the actual late mutation"
        )

    def test_reader_reverifies_even_when_caller_raises(self):
        path = self.p0_root / "first/observed/ffn_input.bin"
        before = path.read_bytes()
        mutated = False
        try:
            with self.assertRaises((ValueError, MirageError)), self.context():
                path.write_bytes(bytes(len(before)))
                mutated = True
                raise RuntimeError("caller canceled")
        finally:
            path.write_bytes(before)
        self.assertTrue(
            mutated, "rejection happened before the caller's actual mutation"
        )


if __name__ == "__main__":
    unittest.main()

"""OFFLINE byte/provenance contracts, never evidence of CUDA execution."""

from __future__ import annotations

import dataclasses
import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import prefix_sequence_extra_capture as capture
from mirage.errors import MirageError

REFERENCE = Path(os.environ.get(
    "MIRAGE_ORIGINAL_WORKER_REFERENCE",
    "/private/tmp/mirage-performance.7OHfX9/worker-reference",
))


def literal_position_capture(case):
    """Literal byte fixture, NOT an upstream numerical result or CUDA evidence."""
    old = {value.role: value.raw for value in case.expected_states}
    return {
        "ffn_input": b"\x80\x3f" * 6144,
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
        "all_logits": bytes(14) + b"\x80\x3f" + bytes(22) + b"\x80\x3f" + bytes(309720),
        "greedy": struct.pack("<q", 7),
    }


def literal_pair_directory(root, replay):
    """Authenticated byte fixture only; invented extras are NOT GPU evidence."""
    profile = json.loads(replay.worker_profile_json)
    profile["sources"]["helper_source_sha256"]["aot_freeze_support"] = (
        "e15f2f924e1b40e8637a56932b1a93cf28ea33c81276b26c5ca59b226700e380")
    files, pairs = {}, []
    for case in replay.cases:
        values = literal_position_capture(case)
        pairs.append(capture.compare_position_pair(values, values, case))
        for run in ("first", "second"):
            for directory, names in (("observed", capture.OBSERVED_ROLES),
                                     ("unhooked", capture.old._COMMON_ROLES)):
                for role in names:
                    name = f"{run}/position-{case.position:03d}/{directory}/{role}.bin"
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(values[role])
                    files[name] = {"file": name, "bytes": len(values[role]),
                                   "sha256": hashlib.sha256(values[role]).hexdigest()}
    receipt = {
        "schema_version": 1, "kind": "glm-moe-dsa-prefix3-extra-nonzero-pair",
        "pair_verified": True, "fresh_worker_count": 2,
        "actual_position_replays": 256, "layer_loads_per_worker": 1,
        "tail_loads_per_worker": 1, "native_parity": False,
        "complete_C4": False, "original_65_reference_rerun": False,
        "public_blas_log_review_required": True,
        "reference": replay.receipt(), "scope": replay.receipt()["scope"],
        "source_sha256": {
            str(Path(capture.__file__).resolve()): hashlib.sha256(Path(capture.__file__).read_bytes()).hexdigest(),
            str(Path(capture.old.__file__).resolve()): hashlib.sha256(Path(capture.old.__file__).read_bytes()).hexdigest(),
        },
        "worker_reference_profile": profile, "raw_files": files,
        "head_weight_reference": capture.old._HEAD_WEIGHT_REFERENCE,
        "pair": {"byte_exact": True, "positions": pairs,
                 "upstream_execution_proven_by_bytes": False},
    }
    raw = capture.aot.canonical_json(receipt) + b"\n"
    (root / "receipt.json").write_bytes(raw)
    return receipt, hashlib.sha256(raw).hexdigest()


@unittest.skipUnless(REFERENCE.is_dir(), "original immutable Worker archive absent")
class OriginalSelectionTests(unittest.TestCase):
    def test_all_nonzero_cases_preserve_original_history_and_same_token_carry(self):
        with capture.replay_nonzero(REFERENCE) as replay:
            self.assertEqual(tuple(case.position for case in replay.cases), tuple(range(1, 65)))
            self.assertEqual((replay.cases[0].token, replay.cases[-1].token), (43, 106))
            first, last = replay.cases[0], replay.cases[-1]
            self.assertEqual(first.prior_cache.source_tensor,
                             "position.0.layer.3.model.layers.3.self_attn.attn")
            self.assertEqual(last.prior_cache.source_tensor,
                             "position.63.layer.3.model.layers.3.self_attn.attn")
            for case in replay.cases:
                self.assertFalse(case.original_reset_zero)
                self.assertEqual(tuple(t.raw for t in case.current_inputs),
                                 tuple(t.raw for t in case.producer_carry))
                self.assertEqual(case.inherited_topk.raw, case.expected_states[-2].raw)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                first.position = 0
            report = replay.receipt()
            report["scope"]["positions"].clear()
            self.assertEqual(replay.receipt()["scope"]["positions"], list(range(1, 65)))
            self.assertFalse(replay.receipt()["scope"]["continuous_prefix_execution"])

    def test_position_pair_checks_the_complete_capture_without_claiming_execution(self):
        with capture.replay_nonzero(REFERENCE) as replay:
            case = replay.cases[-1]
            first = literal_position_capture(case)
            report = capture.compare_position_pair(first, dict(first), case)
            self.assertEqual(report["position"], 64)
            self.assertTrue(report["byte_exact"])
            self.assertFalse(report["upstream_execution_proven_by_bytes"])
            self.assertEqual(tuple(report["artifacts"]), capture.OBSERVED_ROLES)
            wrong = dict(first)
            wrong["inherited_topk"] = replay.cases[0].inherited_topk.raw
            with self.assertRaises(ValueError):
                capture.compare_position_pair(first, wrong, case)

    def test_pair_rejects_nonfinite_routes_mutable_bytes_missing_and_extra_roles(self):
        with capture.replay_nonzero(REFERENCE) as replay:
            case = replay.cases[0]
            first = literal_position_capture(case)
            changes = [
                ("ffn_input", b"\x80\x7f" + first["ffn_input"][2:]),
                ("route_weights", struct.pack("<f", float("nan")) + first["route_weights"][4:]),
                ("route_ids", struct.pack("<i", 256) + first["route_ids"][4:]),
                ("ffn_input", bytearray(first["ffn_input"])),
                ("greedy", first["greedy"][:-1]),
            ]
            for role, value in changes:
                with self.subTest(role=role, kind=type(value)):
                    wrong = {**first, role: value}
                    with self.assertRaises(ValueError):
                        capture.compare_position_pair(first, wrong, case)
            for remove in (True, False):
                wrong = dict(first)
                if remove:
                    del wrong["router_logits"]
                else:
                    wrong["unknown"] = b"x"
                with self.assertRaises(ValueError):
                    capture.compare_position_pair(first, wrong, case)

    def test_external_upstream_pass_schedule_restores_each_nonzero_case_twice(self):
        with capture.replay_nonzero(REFERENCE) as replay:
            events = []
            def external(case, hooked):
                events.append((case.position, case.token, hooked, case.prior_cache.source_tensor))
                values = literal_position_capture(case)
                return values if hooked else {name: values[name] for name in capture.old._COMMON_ROLES}
            rows = capture.run_position_passes(replay, external)
            self.assertEqual(len(rows), 64)
            self.assertEqual(events[:2], [(1, 43, False, "position.0.layer.3.model.layers.3.self_attn.attn"),
                                           (1, 43, True, "position.0.layer.3.model.layers.3.self_attn.attn")])
            self.assertEqual(events[-2:], [(64, 106, False, "position.63.layer.3.model.layers.3.self_attn.attn"),
                                            (64, 106, True, "position.63.layer.3.model.layers.3.self_attn.attn")])
            self.assertEqual(len(events), 128)

    def test_external_failure_stops_without_retries_or_later_positions(self):
        with capture.replay_nonzero(REFERENCE) as replay:
            calls = []
            def external(case, hooked):
                calls.append((case.position, hooked))
                if case.position == 2 and hooked:
                    raise RuntimeError("actual external failure")
                values = literal_position_capture(case)
                return values if hooked else {name: values[name] for name in capture.old._COMMON_ROLES}
            with self.assertRaisesRegex(RuntimeError, "actual external failure"):
                capture.run_position_passes(replay, external)
            self.assertEqual(calls, [(1, False), (1, True), (2, False), (2, True)])


@unittest.skipUnless(REFERENCE.is_dir(), "original immutable Worker archive absent")
class ReaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="mirage-nonzero-byte-fixture-")
        cls.root = Path(cls.temporary.name).resolve()
        with capture.replay_nonzero(REFERENCE) as replay:
            cls.replay = replay
            cls.receipt, cls.digest = literal_pair_directory(cls.root, replay)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_complete_64_position_pair_is_immutable_and_source_bound(self):
        with capture.nonzero_reference(REFERENCE, self.root, receipt_sha256=self.digest) as result:
            self.assertEqual(tuple(p.position for p in result.positions), tuple(range(1, 65)))
            self.assertEqual(tuple(name for name, _ in result.positions[-1].roles), capture.OBSERVED_ROLES)
            self.assertEqual(result.positions[-1].roles, tuple(literal_position_capture(self.replay.cases[-1]).items()))
            self.assertEqual(result.producer_sha256, hashlib.sha256(Path(capture.__file__).read_bytes()).hexdigest())
            self.assertEqual(result.receipt_sha256, self.digest)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                result.positions[0].position = 0

    def test_missing_extra_offset_scope_source_profile_and_pair_metadata_are_rejected(self):
        def missing(receipt):
            del receipt["raw_files"]["second/position-064/unhooked/greedy.bin"]
        def unknown(receipt):
            receipt["raw_files"]["first/position-001/observed/unknown.bin"] = {
                "file": "first/position-001/observed/unknown.bin", "bytes": 8, "sha256": "0" * 64}
        def offset(receipt):
            receipt["raw_files"]["first/position-001/observed/greedy.bin"]["offset"] = 8
        def scope(receipt):
            receipt["scope"]["positions"][0] = 0
        def source(receipt):
            receipt["source_sha256"][str(Path(capture.__file__).resolve())] = "0" * 64
        def profile(receipt):
            receipt["worker_reference_profile"]["unapproved_math_change"] = True
        def dtype(receipt):
            receipt["pair"]["positions"][0]["artifacts"]["ffn_input"]["dtype"] = "F16"
        for change in (missing, unknown, offset, scope, source, profile, dtype):
            with self.subTest(change=change.__name__):
                receipt = copy.deepcopy(self.receipt)
                change(receipt)
                raw = capture.aot.canonical_json(receipt) + b"\n"
                path = self.root / "receipt.json"
                previous = path.read_bytes()
                try:
                    path.write_bytes(raw)
                    with self.assertRaises((ValueError, MirageError)):
                        with capture.nonzero_reference(REFERENCE, self.root,
                                receipt_sha256=hashlib.sha256(raw).hexdigest()):
                            pass
                finally:
                    path.write_bytes(previous)

    def test_retained_tensor_fd_is_reverified_after_caller_and_returned_bytes_are_detached(self):
        path = self.root / "first/position-001/observed/ffn_input.bin"
        original = path.read_bytes()
        entered = returned = mutated = False
        try:
            with self.assertRaises((ValueError, MirageError)):
                with capture.nonzero_reference(REFERENCE, self.root, receipt_sha256=self.digest) as result:
                    entered = True
                    immutable = dict(result.positions[0].roles)["ffn_input"]
                    returned = True
                    path.write_bytes(bytes(len(original)))
                    mutated = True
                    self.assertEqual(immutable, original)
        finally:
            path.write_bytes(original)
        self.assertTrue(entered, "rejection happened before entering the reader context")
        self.assertTrue(returned, "rejection happened before obtaining immutable returned bytes")
        self.assertTrue(mutated, "rejection happened before the actual file mutation")

    def test_fifo_and_symlink_reject_before_any_blocking_read(self):
        path = self.root / "first/position-001/observed/ffn_input.bin"
        original = path.read_bytes()
        for mode in ("fifo", "symlink"):
            with self.subTest(mode=mode):
                path.unlink()
                try:
                    if mode == "fifo":
                        os.mkfifo(path)
                    else:
                        path.symlink_to(self.root / "second/position-001/observed/ffn_input.bin")
                    command = [sys.executable, "-c",
                        "from prefix_sequence_extra_capture import nonzero_reference\n"
                        "import sys\nwith nonzero_reference(sys.argv[1], sys.argv[2], receipt_sha256=sys.argv[3]): pass",
                        str(REFERENCE), str(self.root), self.digest]
                    child = subprocess.run(command, capture_output=True, timeout=5,
                                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                    self.assertNotEqual(child.returncode, 0)
                finally:
                    path.unlink()
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()

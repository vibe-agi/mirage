"""Offline comparison, child-process, and final-publication seam tests."""

import hashlib
import json
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_sequence


def fixture():
    """Synthetic bytes only: this fixture can never satisfy the official SHA gate."""
    raw = bytes(9484800)
    positions = []
    roles = (
        ("input_hidden", "BF16", [1, 6144], 12288),
        ("hidden", "BF16", [1, 6144], 12288),
        ("residual", "BF16", [1, 6144], 12288),
        ("model.layers.0.self_attn.attn", "U8", [2, 64, 656], 83968),
        ("model.layers.0.self_attn.indexer.k_cache", "U8", [2, 64, 132], 16896),
        ("topk", "I32", [2048], 8192),
    )
    offset = 0
    for position in range(65):
        states = []
        for role, dtype, shape, size in roles:
            states.append({"role": role, "dtype": dtype, "shape": list(shape),
                           "bytes": size, "output_offset": offset,
                           "sha256": hashlib.sha256(bytes(size)).hexdigest()})
            offset += size
        positions.append({"position": position, "supplied_token_id": position + 42,
                          "output_offset": position * 145920, "bytes": 145920,
                          "sha256": hashlib.sha256(bytes(145920)).hexdigest(),
                          "states": states})
    return {"positions_count": 65, "bytes_per_position": 145920,
            "native_input_authorized": False, "expected_only": True,
            "positions": positions,
            "artifact": {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}}, raw


class SequenceComparisonTest(unittest.TestCase):
    def test_exact_sequence_has_all_390_state_hashes_without_mutable_receipt_aliases(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        metadata["positions"][64]["states"][1]["bytes"] = 1
        metadata["positions"][64]["states"][1]["shape"][1] = 1
        result = run_sequence.compare_sequence(expected, reference)
        self.assertTrue(result["byte_exact"])
        self.assertIsNone(result["first_divergence"])
        self.assertEqual(len(result["positions"]), 65)
        self.assertEqual(sum(len(row["states"]) for row in result["positions"]), 390)
        self.assertEqual(result["positions"][64]["states"][1]["bytes"], 12288)

    def test_first_difference_identifies_position_role_and_byte_even_after_page_crossing(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        changed = bytearray(expected)
        changed[9351175] = 255
        result = run_sequence.compare_sequence(bytes(changed), reference)
        self.assertFalse(result["byte_exact"])
        self.assertEqual(result["first_divergence"], {
            "kind": "value", "position": 64, "role": "hidden",
            "sequence_byte_offset": 9351175, "frame_byte_offset": 12295,
            "state_byte_offset": 7, "expected_byte": 0, "actual_byte": 255})

    def test_truncated_and_extra_bytes_are_not_silently_ignored(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        missing = run_sequence.compare_sequence(expected[:9351175], reference)
        self.assertFalse(missing["byte_exact"])
        self.assertEqual(missing["first_divergence"], {
            "kind": "missing", "position": 64, "role": "hidden", "sequence_byte_offset": 9351175,
            "frame_byte_offset": 12295, "state_byte_offset": 7, "expected_byte": 0, "actual_byte": None})
        extra = run_sequence.compare_sequence(expected + b"x", reference)
        self.assertFalse(extra["byte_exact"])
        self.assertEqual(extra["first_divergence"]["kind"], "extra")
        self.assertEqual(extra["first_divergence"]["sequence_byte_offset"], 9484800)

    def test_wrong_extent_or_hash_cannot_redefine_the_frozen_reference(self):
        for field, value in (("output_offset", 0), ("bytes", 1), ("sha256", "0" * 64)):
            metadata, expected = fixture()
            metadata["positions"][64]["states"][1][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                run_sequence.freeze_reference(metadata, expected)


class NativeChildTest(unittest.TestCase):
    def test_native_receives_only_activation_and_empty_stdin_never_expected_tensors(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            binary = root / "native"
            binary.write_bytes(b"synthetic native process identity")
            activation = root / "activation.json"
            calls = []
            communications = []

            def child(command, **kwargs):
                calls.append((command, kwargs))
                def communicate(**options):
                    communications.append(options)
                    return (expected, (
                        b"whole_plan_steps=260 reset_replays=2 sessions=2 platform_resources_retired=true\n"
                        b"layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true\n"))
                return SimpleNamespace(returncode=0, communicate=communicate)

            with patch("subprocess.Popen", child):
                row = run_sequence.run_native(binary, hashlib.sha256(binary.read_bytes()).hexdigest(),
                                              activation, root / "row", reference, mode="release")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0], [str(binary), str(activation)])
            self.assertEqual(calls[0][1], {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE,
                                        "stderr": subprocess.PIPE, "start_new_session": True})
            self.assertEqual(communications, [{"input": b"", "timeout": 1200}])
            self.assertTrue(row["passed"])
            self.assertEqual((root / "row/native.bin").read_bytes(), expected)

    def test_timeout_retains_partial_native_bytes_and_is_never_accepted(self):
        metadata, expected = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            binary = root / "native"
            binary.write_bytes(b"synthetic native process identity")
            failure = subprocess.TimeoutExpired([str(binary)], 1200, output=b"partial", stderr=b"progress")
            calls = []

            def communicate(**kwargs):
                calls.append(kwargs)
                if len(calls) == 1:
                    raise failure
                return b"partial", b"progress"

            process = SimpleNamespace(pid=876543, returncode=-9, communicate=communicate)
            with patch("subprocess.Popen", return_value=process), patch("os.killpg") as kill:
                row = run_sequence.run_native(binary, hashlib.sha256(binary.read_bytes()).hexdigest(),
                    root / "activation.json", root / "row",
                    run_sequence.freeze_reference(metadata, expected), mode="release")
            kill.assert_called_once_with(876543, signal.SIGKILL)
            self.assertEqual(calls, [{"input": b"", "timeout": 1200}, {"timeout": 30}])
            self.assertFalse(row["passed"])
            self.assertTrue(row["timed_out"])
            self.assertEqual((root / "row/native.bin").read_bytes(), b"partial")
            self.assertEqual((root / "row/stderr.log").read_bytes(), b"progress")

    def test_memcheck_must_have_one_zero_error_and_zero_leak_summary(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        for log, passed in (((b"========= ERROR SUMMARY: 0 errors\n"
                              b"========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"), True),
                            (b"========= ERROR SUMMARY: 0 errors\n", False),
                            ((b"========= ERROR SUMMARY: 0 errors\n"
                              b"========= ERROR SUMMARY: 1 errors\n"
                              b"========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"), False)):
            with self.subTest(log=log), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                binary = root / "native"
                binary.write_bytes(b"synthetic native process identity")

                def child(command, binary=binary, root=root, log=log, **kwargs):
                    self.assertEqual(command[:9], ["/old-sanitizer/compute-sanitizer", "--tool",
                        "memcheck", "--padding", "128", "--leak-check", "full", "--error-exitcode", "99"])
                    self.assertEqual(command[-2:], [str(binary), str(root / "activation.json")])
                    Path(command[command.index("--log-file") + 1]).write_bytes(log)
                    return SimpleNamespace(returncode=0, communicate=lambda **options: (expected, (
                        b"whole_plan_steps=260 reset_replays=2 sessions=2 platform_resources_retired=true\n"
                        b"layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true\n")))

                with patch("subprocess.Popen", child):
                    row = run_sequence.run_native(binary, hashlib.sha256(binary.read_bytes()).hexdigest(),
                        root / "activation.json", root / "row", reference, mode="release", memcheck=True)
                self.assertEqual(row["passed"], passed)

    def test_exact_bytes_do_not_hide_nonzero_exit_or_missing_duplicate_lifecycle_markers(self):
        metadata, expected = fixture()
        reference = run_sequence.freeze_reference(metadata, expected)
        lifecycle = b"whole_plan_steps=260 reset_replays=2 sessions=2 platform_resources_retired=true\n"
        observation = b"layer0_sequence_positions=65 state_copies_per_step=6 caller_event_drained=true\n"
        for code, stderr in ((99, lifecycle + observation), (0, observation),
                             (0, lifecycle * 2 + observation), (0, lifecycle)):
            with self.subTest(code=code, stderr=stderr), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                binary = root / "native"
                binary.write_bytes(b"synthetic native process identity")
                process = SimpleNamespace(returncode=code,
                    communicate=lambda stderr=stderr, **kwargs: (expected, stderr))
                with patch("subprocess.Popen", return_value=process):
                    row = run_sequence.run_native(binary, hashlib.sha256(binary.read_bytes()).hexdigest(),
                        root / "activation.json", root / "row", reference, mode="release")
                self.assertFalse(row["passed"])

    def test_changed_binary_is_rejected_before_launch(self):
        metadata, expected = fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            binary = root / "native"
            binary.write_bytes(b"not the approved binary")
            with patch("subprocess.Popen") as launch, self.assertRaises(RuntimeError):
                run_sequence.run_native(binary, "0" * 64, root / "activation.json", root / "row",
                    run_sequence.freeze_reference(metadata, expected), mode="release")
            launch.assert_not_called()
            self.assertFalse((root / "row").exists())


class SequencePublicationTest(unittest.TestCase):
    def test_partial_or_failed_rows_cannot_publish_a_completed_final_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with self.assertRaises(RuntimeError):
                run_sequence.publish_sequence_review(root, {"completed": True, "rows": []})
            self.assertFalse((root / "accepted").exists())

    def test_final_fsync_failure_withdraws_accepted_but_keeps_diagnostic_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            progress = root / "progress.json"
            progress.write_text('{"completed":false}\n')
            rows = [{"mode": mode, "memcheck": memcheck, "passed": True,
                     "returncode": 0, "timed_out": False, "process_error": None,
                     "lifecycle": True, "observation": True, "comparison": {"byte_exact": True},
                     "zero_device_errors_and_leaks": True}
                    for mode, memcheck in (("release", False), ("sanitized", False), ("release", True))]
            original = os.fsync
            parent_inode = root.stat().st_ino

            def fsync(fd):
                if os.fstat(fd).st_ino == parent_inode:
                    raise OSError("synthetic final directory fsync failure")
                return original(fd)

            with patch("os.fsync", fsync), self.assertRaises(OSError):
                run_sequence.publish_sequence_review(root, {"completed": True, "rows": rows})
            self.assertFalse((root / "accepted").exists())
            self.assertEqual(json.loads(progress.read_bytes()), {"completed": False})


if __name__ == "__main__":
    unittest.main()

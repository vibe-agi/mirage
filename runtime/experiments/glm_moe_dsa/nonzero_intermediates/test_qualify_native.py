"""External child-process admission tests, never CUDA numerical evidence.

The wire bytes are the independent synthetic fixture from test_compare. Only
Popen and process-group signals are replaced; SHA binding, byte comparison, and
diagnostic artifact persistence execute normally.
"""

import hashlib
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nonzero_intermediates import qualify
from nonzero_intermediates.compare import freeze_reference
from nonzero_intermediates.test_compare import fixture

LIFECYCLE = (
    b"whole_plan_steps=260 reset_replays=2 sessions=2 "
    b"platform_resources_retired=true\n"
)
OBSERVATION = (
    b"layer0_intermediate_positions=1,63,64 sequence_positions=65 "
    b"caller_event_drained=true\n"
)
SANITIZER_ENVIRONMENT = {
    "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
    "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
}


class NativeQualificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sequence, captures, cls.actual = fixture()
        cls.reference = freeze_reference(sequence, captures)

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="mirage-qualify-native-host-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.binary = self.root / "native"
        payload = b"host-only externally replaced native process identity"
        self.binary.write_bytes(payload)
        self.digest = hashlib.sha256(payload).hexdigest()
        self.activation = self.root / "activation.json"
        self.output = self.root / "row"

    def run_child(self, process, *, mode="sanitized"):
        with patch.object(qualify.subprocess, "Popen", return_value=process) as start:
            row = qualify.run_native(
                self.binary, self.digest, self.activation, self.output, self.reference,
                mode=mode, memcheck=False,
            )
        return row, start

    def completed_child(self, stderr=LIFECYCLE + OBSERVATION):
        return SimpleNamespace(
            pid=876543, returncode=0,
            communicate=Mock(return_value=(self.actual, stderr)),
        )

    def test_exact_output_and_complete_lifecycle_pass_without_reference_child_input(self):
        process = self.completed_child()
        row, start = self.run_child(process)
        self.assertTrue(row["passed"])
        self.assertTrue(row["comparison"]["byte_exact"])
        self.assertIsNone(row["comparison"]["first_divergence"])
        self.assertEqual(row["comparison"]["bytes"], 10150308)
        self.assertEqual(start.call_args.args, ([str(self.binary), str(self.activation)],))
        options = start.call_args.kwargs
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertEqual(options["stdout"], subprocess.PIPE)
        self.assertEqual(options["stderr"], subprocess.PIPE)
        self.assertIs(options["start_new_session"], True)
        process.communicate.assert_called_once_with(timeout=1200)
        self.assertEqual((self.output / "native.bin").read_bytes(), self.actual)
        self.assertEqual((self.output / "stderr.log").read_bytes(), LIFECYCLE + OBSERVATION)

    def test_exit_zero_with_ubsan_diagnostic_is_not_a_sanitized_pass(self):
        stderr = (LIFECYCLE + OBSERVATION
                  + b"/source/probe.cpp:99:7: runtime error: signed integer overflow\n")
        row, _ = self.run_child(self.completed_child(stderr))
        self.assertEqual(row["returncode"], 0)
        self.assertTrue(row["comparison"]["byte_exact"])
        self.assertTrue(row["lifecycle"])
        self.assertTrue(row["observation"])
        self.assertFalse(row["passed"])
        self.assertFalse(row["sanitizer_diagnostics_absent"])
        self.assertEqual((self.output / "stderr.log").read_bytes(), stderr)

    def test_incomplete_lifecycle_cannot_pass_even_with_exact_output(self):
        stderr = LIFECYCLE.replace(b"steps=260", b"steps=259") + OBSERVATION
        row, _ = self.run_child(self.completed_child(stderr))
        self.assertTrue(row["comparison"]["byte_exact"])
        self.assertFalse(row["lifecycle"])
        self.assertFalse(row["passed"])

    def test_double_timeout_kills_process_group_and_retains_latest_partial_output(self):
        initial = subprocess.TimeoutExpired(
            [str(self.binary)], 1200, output=b"first partial", stderr=b"first diagnostic",
        )
        cleanup = subprocess.TimeoutExpired(
            [str(self.binary)], 30, output=b"more partial", stderr=b"latest diagnostic",
        )
        process = SimpleNamespace(
            pid=876543, returncode=None,
            communicate=Mock(side_effect=[initial, cleanup]),
        )
        with patch.object(qualify.os, "killpg") as kill:
            row, _ = self.run_child(process, mode="release")
        self.assertFalse(row["passed"])
        self.assertTrue(row["timed_out"])
        self.assertIsNotNone(row["process_error"])
        kill.assert_called_once_with(876543, signal.SIGKILL)
        self.assertEqual(
            [entry.kwargs for entry in process.communicate.call_args_list],
            [{"timeout": 1200}, {"timeout": 30}],
        )
        self.assertEqual((self.output / "native.bin").read_bytes(), b"more partial")
        self.assertEqual((self.output / "stderr.log").read_bytes(), b"latest diagnostic")

    def test_sanitizer_fail_fast_options_override_inherited_recovery_options(self):
        inherited = {
            "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=0",
            "UBSAN_OPTIONS": "halt_on_error=0",
            "MIRAGE_QUALIFY_EXTERNAL_TEST": "preserved",
        }
        with patch.dict(os.environ, inherited):
            row, start = self.run_child(self.completed_child())
            self.assertEqual({key: os.environ[key] for key in inherited}, inherited)
        environment = start.call_args.kwargs.get("env", {})
        self.assertEqual(
            {key: environment.get(key) for key in SANITIZER_ENVIRONMENT},
            SANITIZER_ENVIRONMENT,
        )
        self.assertEqual(environment.get("MIRAGE_QUALIFY_EXTERNAL_TEST"), "preserved")
        self.assertEqual(row["sanitizer_environment"], SANITIZER_ENVIRONMENT)
        self.assertTrue(row["sanitizer_diagnostics_absent"])
        self.assertTrue(row["passed"])


if __name__ == "__main__":
    unittest.main()

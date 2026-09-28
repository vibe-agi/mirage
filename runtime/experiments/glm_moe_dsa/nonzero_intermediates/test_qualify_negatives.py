"""Real host-only fake children and files; never CUDA numerical evidence."""

import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from nonzero_intermediates import qualify_negatives as gate
from nonzero_intermediates.test_negative_compare import negative_fixture

CASES = ("control", "selector_short_length", "sparse_short_length", "future_selected_id",
         "out_of_range_selected_id", "swapped_mla_pages")


def child_fixture(control, case):
    # Literal, independent wire/audit contracts, not the comparator's metadata.
    wire = bytearray(control)
    selector = bytearray(control[9920280:9928472])
    if case == "selector_short_length":
        wire[9920536:9920540] = b"\xff" * 4
        selector[256:260] = b"\xff" * 4
        wire[10150300:10150304] = b"\x40\0\0\0"
    if case == "sparse_short_length":
        wire[10150304:10150308] = b"\x40\0\0\0"
    if case in ("future_selected_id", "out_of_range_selected_id"):
        wire[9920280:9920284] = struct.pack("<i", 65 if case == "future_selected_id" else 128)
    consumer = bytes(wire[9920280:9928472])
    cache = control[9782552 + 36864:9782552 + 120832]
    stopped = case == "out_of_range_selected_id"
    submitted = bytes(83968) if stopped else cache
    if case == "swapped_mla_pages":
        submitted = cache[41984:] + cache[:41984]
    if stopped:
        wire = wire[:9782552] + consumer
    elif case != "control":
        wire[10084508] = 0x90
    marker = {
        "case": case, "position": 64, "injections": 0 if case == "control" else 1,
        "selector_calls": 65, "sparse_calls": 64 if stopped else 65,
        "selector_at_fault": 1, "sparse_at_fault": 0 if stopped else 1,
        "selector_position": 63 if case == "selector_short_length" else 64,
        "sparse_position": 0 if stopped else 63 if case == "sparse_short_length" else 64,
        "audit_parts": 7 if stopped else 15, "audit_bytes": 184320,
        "preconsumer_rejected": stopped, "session_poisoned": stopped,
        "failed_steps": 1 if stopped else 0, "producer_pointer_matched": True,
        "production_device_guard": False, "diagnostic_device_bytes": 83968,
    }
    stderr = (
        f"whole_plan_steps={64 if stopped else 65} reset_replays=0 sessions=1 platform_resources_retired=true\n"
        + "producer_negative=" + json.dumps(marker, separators=(",", ":")) + "\n"
        + "layer0_intermediate_positions=1,63,64 sequence_positions=65 caller_event_drained=true\n"
        + "producer_negative_resources_retired=true caller_event_drained=true\n"
    ).encode()
    return bytes(wire) + bytes(selector) + consumer + cache + submitted, stderr


class NegativeGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference, cls.control = negative_fixture()

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="mirage-negative-child-host-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.activation = self.root / "actual-activation.json"
        self.activation.write_text('{"test_only_actual_activation":true}')
        self.binary = self.root / "fake-native"

    def install_child(self, case="control", *, raw=None, stderr=None, code=0, extra=""):
        default_raw, default_stderr = child_fixture(self.control, case)
        (self.root / "wire.bin").write_bytes(default_raw if raw is None else raw)
        (self.root / "diagnostics.bin").write_bytes(default_stderr if stderr is None else stderr)
        self.binary.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\nfrom pathlib import Path\n"
            "root=Path(__file__).parent\n"
            "(root/'invocation.json').write_text(json.dumps({'argv':sys.argv[1:],"
            "'stdin':sys.stdin.buffer.read().decode(),'asan':os.getenv('ASAN_OPTIONS'),"
            "'ubsan':os.getenv('UBSAN_OPTIONS')}))\n"
            "sys.stdout.buffer.write((root/'wire.bin').read_bytes());sys.stdout.buffer.flush()\n"
            "sys.stderr.buffer.write((root/'diagnostics.bin').read_bytes());sys.stderr.buffer.flush()\n"
            + extra + f"\nsys.exit({code})\n")
        self.binary.chmod(0o700)
        return hashlib.sha256(self.binary.read_bytes()).hexdigest()

    def test_control_real_child_receives_only_activation_and_case_and_persists_complete_raw_audit(self):
        digest = self.install_child()
        output = self.root / "row"
        row = gate.run_case(self.binary, digest, self.activation, output, self.reference,
                            case="control", mode="release", memcheck=False)
        self.assertTrue(row["passed"])
        self.assertTrue(row["comparison"]["passed"])
        self.assertTrue(row["audit"]["passed"])
        self.assertEqual(row["raw_bytes"], 10334628)
        raw, stderr = child_fixture(self.control, "control")
        self.assertEqual((output / "native.bin").read_bytes(), raw)
        self.assertEqual((output / "stderr.log").read_bytes(), stderr)
        invocation = json.loads((self.root / "invocation.json").read_bytes())
        self.assertEqual(invocation["argv"], [str(self.activation), "control"])
        self.assertEqual(invocation["stdin"], "")

    def test_all_six_cases_bind_actual_selector_consumer_ids_and_exact_cache_transforms(self):
        for case in CASES:
            digest = self.install_child(case)
            with self.subTest(case=case):
                row = gate.run_case(self.binary, digest, self.activation, self.root / case, self.reference,
                                    case=case, mode="release", memcheck=False)
                self.assertTrue(row["passed"])
                self.assertTrue(row["comparison"]["passed"])
                self.assertTrue(row["audit"]["passed"])
                self.assertEqual(row["audit"]["bytes"], 184320)
                self.assertEqual([p["bytes"] for p in row["audit"]["parts"]], [8192, 8192, 83968, 83968])
                self.assertEqual([p["offset"] for p in row["audit"]["parts"]], [0, 8192, 16384, 100352])
                raw, _ = child_fixture(self.control, case)
                self.assertEqual(row["audit"]["parts"][3]["page_sha256"], [
                    hashlib.sha256(raw[-83968:-41984]).hexdigest(), hashlib.sha256(raw[-41984:]).hexdigest()])
                self.assertFalse(row["audit"]["page_table_qualified"])
                self.assertEqual(row["comparison"]["bytes"], 9790744 if case == "out_of_range_selected_id" else 10150308)

    def test_forged_duplicate_missing_or_ill_typed_markers_cannot_pass_exact_output(self):
        _, original = child_fixture(self.control, "control")
        producer_line = next(line for line in original.splitlines(keepends=True) if line.startswith(b"producer_negative="))
        cases = (original.replace(b'"selector_calls":65', b'"selector_calls":64'),
                 original.replace(b'"selector_at_fault":1', b'"selector_at_fault":true'),
                 original.replace(b'"selector_calls":65', b'"selector_calls":65,"selector_calls":65'),
                 original + producer_line, original.replace(producer_line, b""),
                 original.replace(b"whole_plan_steps=65", b"whole_plan_steps=64"),
                 original.replace(b"sessions=1", b"sessions=2"),
                 original.replace(b'"production_device_guard":false', b'"production_device_guard":true'),
                 original.replace(b"producer_negative_resources_retired=true caller_event_drained=true\n", b""))
        for index, stderr in enumerate(cases):
            digest = self.install_child(stderr=stderr)
            with self.subTest(index=index):
                row = gate.run_case(self.binary, digest, self.activation, self.root / f"bad-marker-{index}", self.reference,
                                    case="control", mode="release", memcheck=False)
                self.assertTrue(row["comparison"]["passed"])
                self.assertFalse(row["passed"])
                self.assertFalse(row["markers"]["passed"])

    def test_sanitizer_diagnostic_with_exit_zero_fails_and_inherited_recovery_options_are_overridden(self):
        _, stderr = child_fixture(self.control, "control")
        digest = self.install_child(stderr=stderr + b"probe.cpp:7: runtime error: signed integer overflow\n")
        with patch.dict(os.environ, {"ASAN_OPTIONS": "halt_on_error=0:detect_leaks=0", "UBSAN_OPTIONS": "halt_on_error=0"}):
            row = gate.run_case(self.binary, digest, self.activation, self.root / "sanitized", self.reference,
                                case="control", mode="sanitized", memcheck=False)
        self.assertEqual(row["returncode"], 0)
        self.assertFalse(row["passed"])
        self.assertFalse(row["sanitizer_diagnostics_absent"])
        invocation = json.loads((self.root / "invocation.json").read_bytes())
        self.assertEqual(invocation["asan"], "detect_leaks=1:halt_on_error=1")
        self.assertEqual(invocation["ubsan"], "halt_on_error=1:print_stacktrace=1")

    def test_missing_truncated_and_extra_wire_are_retained_as_failed_evidence(self):
        original, _ = child_fixture(self.control, "control")
        for index, raw in enumerate((b"", original[:17], original[:-1], original + b"extra")):
            digest = self.install_child(raw=raw)
            output = self.root / f"incomplete-{index}"
            with self.subTest(index=index):
                row = gate.run_case(self.binary, digest, self.activation, output, self.reference,
                                    case="control", mode="release", memcheck=False)
                self.assertFalse(row["passed"])
                self.assertIsNotNone(row["comparison_error"])
                self.assertEqual((output / "native.bin").read_bytes(), raw)

    def test_timeout_kills_the_real_process_group_and_retains_partial_pipe_output(self):
        digest = self.install_child(raw=b"partial stdout", stderr=b"partial stderr", extra=(
            "import time\nif os.fork()==0:\n time.sleep(4)\n os._exit(0)\ntime.sleep(4)\n"))
        output = self.root / "timeout"
        start = time.monotonic()
        row = gate.run_case(self.binary, digest, self.activation, output, self.reference,
                            case="control", mode="release", memcheck=False, timeout=1)
        self.assertLess(time.monotonic() - start, 3)
        self.assertFalse(row["passed"])
        self.assertTrue(row["timed_out"])
        self.assertIsNotNone(row["process_error"])
        self.assertEqual((output / "native.bin").read_bytes(), b"partial stdout")
        self.assertEqual((output / "stderr.log").read_bytes(), b"partial stderr")

    def install_memcheck(self, log):
        executable = self.root / "fake-memcheck"
        executable.write_text(
            f"#!{sys.executable}\nimport os, sys\nfrom pathlib import Path\n"
            "index=sys.argv.index('--log-file')+1\n"
            + (f"Path(sys.argv[index]).write_bytes({log!r})\n" if log is not None else "")
            + "command=sys.argv[index+1:]\nos.execv(command[0],command)\n")
        executable.chmod(0o700)
        return executable

    def test_memcheck_needs_exact_unique_zero_error_and_leak_summaries_not_only_exit_zero(self):
        clean = b"========= COMPUTE-SANITIZER\n========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n========= ERROR SUMMARY: 0 errors\n"
        for index, log in enumerate((clean, None, clean.replace(b"0 errors", b"1 errors"),
                                     clean + b"========= ERROR SUMMARY: 0 errors\n",
                                     clean.replace(b"0 bytes leaked", b"8 bytes leaked"))):
            digest = self.install_child()
            memcheck = self.install_memcheck(log)
            with self.subTest(index=index):
                row = gate.run_case(self.binary, digest, self.activation, self.root / f"memcheck-{index}", self.reference,
                                    case="control", mode="release", memcheck=True, memcheck_binary=memcheck)
                self.assertEqual(row["passed"], index == 0)
                self.assertEqual(row["zero_device_errors_and_leaks"], index == 0)
                self.assertTrue(row["comparison"]["passed"])
                self.assertIn("--error-exitcode", row["command"])

    def test_junit_requires_44_actual_unique_successful_testcases_not_a_claimed_summary(self):
        names = [f"host-{i}" for i in range(42)] + [
            "mirage_glm_moe_dsa_layer0_producer_negative_test",
            "mirage_glm_moe_dsa_layer0_producer_negative_adversarial_test"]
        cases = [f'<testcase name="{name}" status="run"/>' for name in names]
        valid = ('<testsuite tests="44" failures="0">' + ''.join(cases) + '</testsuite>').encode()
        path = self.root / "ctest.xml"
        path.write_bytes(valid)
        report = gate.verify_ctest(path, hashlib.sha256(valid).hexdigest())
        self.assertEqual(report["test_count"], 44)
        self.assertTrue(report["passed"])
        variants = (b'<testsuite tests="44" failures="0"/>',
                    valid.replace(cases[0].encode(), b""),
                    valid.replace(cases[0].encode(), cases[1].encode()),
                    valid.replace(b'<testcase name="host-0" status="run"/>',
                                  b'<testcase name="host-0" status="run"><failure/></testcase>'),
                    valid.replace(b'status="run"', b'status="notrun"', 1),
                    valid.replace(b'failures="0"', b'failures="1"'),
                    valid.replace(b'producer_negative_adversarial_test', b'unrelated_test'))
        for index, raw in enumerate(variants):
            path.write_bytes(raw)
            with self.subTest(index=index), self.assertRaises((RuntimeError, ValueError)):
                gate.verify_ctest(path, hashlib.sha256(raw).hexdigest())

    def test_cli_preflight_exposes_only_bound_build_capture_and_fresh_output_arguments(self):
        child = subprocess.run([sys.executable, "-B", gate.__file__, "--help"], capture_output=True, timeout=30, check=False)
        self.assertEqual(child.returncode, 0)
        for flag in (b"--build-root", b"--output-dir", b"--build-sha256", b"--capture", b"--capture-sha256"):
            self.assertIn(flag, child.stdout)
        self.assertNotIn(b"--reference-input", child.stdout)

    def test_only_complete_18_actual_process_rows_publish_root_last_and_recheck_retained_bytes(self):
        output = self.root / "gate"
        output.mkdir()
        memcheck = self.install_memcheck(b"========= ERROR SUMMARY: 0 errors\n========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n")
        rows = []
        for mode, checked in (("release", False), ("sanitized", False), ("release", True)):
            for case in CASES:
                digest = self.install_child(case)
                rows.append(gate.run_case(self.binary, digest, self.activation, output / f"row-{len(rows)}",
                    self.reference, case=case, mode=mode, memcheck=checked, memcheck_binary=memcheck))
        report = {"completed": True, "rows": rows, "source_and_artifact_identities_rechecked": True,
                  "package_binding_rechecked": True, "producer_negative_gates_complete": True,
                  "production_device_guard_qualified": False, "reference_tensors_uploaded": False}
        variants = []
        missing = copy.deepcopy(report)
        missing["rows"].pop()
        variants.append(missing)
        duplicate = copy.deepcopy(report)
        duplicate["rows"][-1] = copy.deepcopy(duplicate["rows"][0])
        variants.append(duplicate)
        for field in ("source_and_artifact_identities_rechecked", "package_binding_rechecked"):
            invalid = copy.deepcopy(report)
            invalid[field] = False
            variants.append(invalid)
        for field in ("passed", "sanitizer_diagnostics_absent", "zero_device_errors_and_leaks"):
            invalid = copy.deepcopy(report)
            invalid["rows"][-1][field] = False
            variants.append(invalid)
        for section in ("comparison", "audit", "markers"):
            invalid = copy.deepcopy(report)
            invalid["rows"][-1][section]["passed"] = False
            variants.append(invalid)
        for index, invalid in enumerate(variants):
            with self.subTest(index=index), self.assertRaises((RuntimeError, ValueError)):
                gate.publish_negative_review(output, invalid)
            self.assertFalse((output / "accepted").exists())
        raw_path = output / "row-0/native.bin"
        original = raw_path.read_bytes()
        raw_path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaises((RuntimeError, ValueError)):
            gate.publish_negative_review(output, report)
        self.assertFalse((output / "accepted").exists())
        raw_path.write_bytes(original)
        gate.publish_negative_review(output, report)
        self.assertEqual(json.loads((output / "accepted/review.json").read_bytes()), report)
        with self.assertRaises((RuntimeError, ValueError, OSError)):
            gate.publish_negative_review(output, report)

    def test_real_audit_bytes_are_required_even_when_wire_and_all_markers_are_correct(self):
        mutations = (("control", 0, "selector_ids"), ("control", 8192, "consumer_ids"),
                     ("control", 16384, "input_cache"), ("control", 100352, "submitted_cache"),
                     ("swapped_mla_pages", 100352 + 41984, "submitted_cache"),
                     ("out_of_range_selected_id", 8192, "consumer_ids"),
                     ("out_of_range_selected_id", 100352, "submitted_cache"))
        for index, (case, offset, failed_check) in enumerate(mutations):
            raw, _ = child_fixture(self.control, case)
            corrupt = bytearray(raw)
            corrupt[len(raw) - 184320 + offset] ^= 1
            digest = self.install_child(case, raw=bytes(corrupt))
            with self.subTest(case=case, offset=offset):
                row = gate.run_case(self.binary, digest, self.activation, self.root / f"audit-{index}", self.reference,
                                    case=case, mode="release", memcheck=False)
                self.assertTrue(row["comparison"]["passed"])
                self.assertTrue(row["markers"]["passed"])
                self.assertFalse(row["audit"]["checks"][failed_check])
                self.assertFalse(row["passed"])

    def test_admission_failures_do_not_execute_a_child_or_replace_existing_artifacts(self):
        digest = self.install_child()
        output = self.root / "row"
        with self.assertRaises(RuntimeError):
            gate.run_case(self.binary, "0" * 64, self.activation, output, self.reference,
                          case="control", mode="release", memcheck=False)
        self.assertFalse(output.exists())
        self.assertFalse((self.root / "invocation.json").exists())
        for target in (output, self.root / "symlink-row"):
            if target == output:
                target.mkdir()
            else:
                target.symlink_to(output, target_is_directory=True)
            with self.subTest(target=target), self.assertRaises((RuntimeError, OSError)):
                gate.run_case(self.binary, digest, self.activation, target, self.reference,
                              case="control", mode="release", memcheck=False)
            self.assertFalse((self.root / "invocation.json").exists())
        fifo = self.root / "fifo-binary"
        os.mkfifo(fifo)
        start = time.monotonic()
        with self.assertRaises(gate.MirageError):
            gate.run_case(fifo, digest, self.activation, self.root / "fifo-row", self.reference,
                          case="control", mode="release", memcheck=False)
        self.assertLess(time.monotonic() - start, 1)

    def test_cli_wrong_build_hash_and_incomplete_source_binding_leave_failed_not_accepted_evidence(self):
        build = self.root / "build"
        build.mkdir()
        metadata = {"schema_version": 1, "kind": "layer0-intermediate-probe-build", "completed": True,
                    "numerical_gate_passed": False, "rows": [{"mode": "release"}, {"mode": "sanitized"}],
                    "source_sha256": {}}
        raw = json.dumps(metadata).encode()
        (build / "build.json").write_bytes(raw)
        for index, digest in enumerate(("0" * 64, hashlib.sha256(raw).hexdigest())):
            output = self.root / f"bad-build-{index}"
            result = subprocess.run([sys.executable, "-B", gate.__file__, "--build-root", str(build),
                "--output-dir", str(output), "--build-sha256", digest, "--capture", str(self.root / "capture-a"),
                str(self.root / "capture-b"), "--capture-sha256", "1" * 64, "2" * 64],
                capture_output=True, timeout=30, check=False)
            with self.subTest(index=index):
                self.assertNotEqual(result.returncode, 0)
                failure = json.loads((output / "failed.json").read_bytes())
                self.assertFalse(failure["passed"])
                self.assertFalse(failure["completed"])
                self.assertIn("artifact SHA differs" if index == 0 else "missing actual producer-negative build source",
                              failure["error"])
                self.assertFalse((output / "accepted").exists())
                self.assertFalse((output / "progress.json").exists())



if __name__ == "__main__":
    unittest.main()

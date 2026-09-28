"""Real-file protocol tests with an external process fixture, never CUDA math."""

import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "experiments/glm_moe_dsa"))
from test_verify_latent_bmm_native import fixture

SPEC = importlib.util.spec_from_file_location("latent_bmm_plugin_verifier", HERE.parent / "tools/verify_native_probe.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


def external_fixture(root, capacity=1):
    args = fixture(root)
    expected = root / "fake-results.bin"
    raw = expected.read_bytes()[:98304]
    if capacity == 2:
        raw = raw[:65536] + b"\xa5" * 65536 + raw[65536:] + b"\xa5" * 32768
    expected.write_bytes(raw)
    capacity_checks = (
        "assert sys.argv[1:]==['--tokens','1','--capacity','2']\n"
        "assert raw[32768:65536]==bytes(32768) and raw[131072:196608]==bytes(65536)\n"
        if capacity == 2 else ""
    )
    args[2].write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\n"
        f"raw=sys.stdin.buffer.read()\nassert len(raw)=={29360128+98304*capacity}\n"
        f"assert raw[{98304*capacity}:]==bytes(29360128)\n"
        f"{capacity_checks}"
        f"sys.stdout.buffer.write(Path({str(expected)!r}).read_bytes())\n"
    )
    return args


class PluginVerifierTest(unittest.TestCase):
    def test_frozen_receipt_keeps_its_historical_reader_identity(self):
        root = HERE.parents[4]
        raw = (root / "reports/glm53-753b-plan-review/latent-bmm-measurement.json").read_bytes()
        expected = verifier.comparison.MEASUREMENT_SHA256
        measured = verifier._measurement(raw, expected)
        self.assertNotEqual(measured["helper_source_sha256"]["verify_resident_operand_oracle.py"],
                            verifier._PACKAGE_READER_SHA256)
        with self.assertRaisesRegex(ValueError, "measurement root"):
            verifier._measurement(raw + b" ", expected)
        with patch.object(verifier, "_PACKAGE_READER_SHA256", "0" * 64), \
                self.assertRaisesRegex(ValueError, "current Package reader source"):
            verifier._measurement(raw, expected)

    def test_only_two_actual_outputs_are_accepted(self):
        q, value = b"\x80\x3f" * 32768, b"\x00\x40" * 16384
        reference = {"q": q, "value": value}
        result = verifier.check_result(q + value, reference)
        self.assertTrue(result["numerical_gate_passed"])
        self.assertEqual(set(result["comparisons"]), {"q", "value"})
        self.assertEqual(set(result["raw_artifacts"]), {"q", "value"})
        with self.assertRaisesRegex(ValueError, "length"):
            verifier.check_result((q + value) * 2, reference)
        self.assertFalse(verifier.check_result(b"\xc0\x7f" + q[2:] + value, reference)["numerical_gate_passed"])

    def test_real_package_to_two_output_external_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = external_fixture(root)
            verifier.run(*args[:4], expected_measurement_sha256=args[4], expected_model_root_sha256=args[5])
            report = json.loads((args[3] / "receipt.json").read_text())
            self.assertTrue(report["numerical_gate_passed"])
            self.assertEqual(set(report["comparisons"]), {"q", "value"})
            self.assertEqual(report["input_bytes"], 29458432)
            self.assertEqual(report["package"]["model_index_sha256"], args[5])
            self.assertFalse(report["full_layer_qualified"])

    def test_capacity_two_runs_real_m1_and_checks_inactive_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = external_fixture(root, capacity=2)
            verifier.run(*args[:4], expected_measurement_sha256=args[4],
                         expected_model_root_sha256=args[5], capacity=2)
            report = json.loads((args[3] / "receipt.json").read_text())
            self.assertTrue(report["inactive_output_rows_unchanged"])
            self.assertEqual(report["input_bytes"], 29556736)
            raw = (args[3] / "native.bin").read_bytes()
            reference = {"q": raw[:65536], "value": raw[131072:163840]}
            for offset in (65536, 196607):
                damaged = raw[:offset] + b"\x00" + raw[offset+1:]
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "inactive"):
                    verifier.check_result(damaged, reference, capacity=2)

    def test_failures_preserve_diagnostics_without_an_accepted_root(self):
        for failure in ("exit", "numbers", "late-package", "external-root"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                args = list(external_fixture(root))
                if failure == "exit":
                    args[2].write_text(args[2].read_text() + "sys.exit(9)\n")
                elif failure == "numbers":
                    (root / "fake-results.bin").write_bytes(bytes(98304))
                elif failure == "late-package":
                    args[2].write_text(args[2].read_text() +
                                      f"with Path({str(args[1] / 'resident/resident.pack')!r}).open('r+b') as f: f.write(b'X')\n")
                else:
                    args[5] = "0" * 64
                with self.assertRaises((ValueError, RuntimeError)):
                    verifier.run(*args[:4], expected_measurement_sha256=args[4], expected_model_root_sha256=args[5])
                self.assertFalse(args[3].exists())
                staging = next(root.glob(".latent-bmm-plugin-*"))
                self.assertFalse((staging / "receipt.json").exists())
                self.assertFalse(json.loads((staging / "failure.json").read_text())["accepted"])
                self.assertEqual((staging / "native.bin").exists(), failure != "external-root")


if __name__ == "__main__":
    unittest.main()

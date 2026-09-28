"""Host-only gates for the frozen M=2 latent-BMM verifier."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("latent_bmm_m2_verifier", HERE / "verify_m2_probe.py")
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)


class VerifyM2ProbeTest(unittest.TestCase):
    def test_real_frozen_pair_and_transpose_are_admitted(self):
        reports = HERE.parents[4] / "reports/glm53-753b-layer0-m2-prefix/latent-measurement"
        _, payloads = verifier._load_references(reports / "a", reports / "b")
        expected = verifier._expected_outputs(payloads)
        self.assertEqual([len(expected["q"]), len(expected["value"])], [131072, 65536])
        raw = b"a0b0a1b1"
        self.assertEqual(verifier._transpose_head_token(raw, 2, 2, 1), b"a0a1b0b1")

    def test_per_token_damage_and_nonfinite_output_fail(self):
        q = b"\x80\x3f" * 65536
        value = b"\x00\x40" * 32768
        reference = {"q": q, "value": value}
        exact = verifier.check_result(q + value, reference)
        self.assertTrue(exact["numerical_gate_passed"])
        self.assertTrue(all(row["bitwise_equal"] for rows in exact["per_token_comparisons"].values()
                            for row in rows))

        damaged = q[:65536] + bytes(65536) + value
        result = verifier.check_result(damaged, reference)
        self.assertTrue(result["per_token_comparisons"]["q"][0]["gate_passed"])
        self.assertFalse(result["per_token_comparisons"]["q"][1]["gate_passed"])
        self.assertFalse(result["numerical_gate_passed"])

        nonfinite = b"\xc0\x7f" + q[2:] + value
        result = verifier.check_result(nonfinite, reference)
        self.assertFalse(result["comparisons"]["q"]["all_finite"])
        self.assertFalse(result["numerical_gate_passed"])

    def test_current_blas_environment_drift_is_rejected(self):
        reference = (HERE.parents[4] /
                     "reports/glm53-753b-layer0-m2-prefix/latent-measurement/a")
        name = verifier._BLAS_ENVIRONMENT[0]
        with patch.dict(os.environ, {name: "1"}), \
                self.assertRaisesRegex(ValueError, "current BLAS environment differs"):
            verifier._load_reference(reference, verifier.REFERENCE_SHA256["a"])


if __name__ == "__main__":
    unittest.main()

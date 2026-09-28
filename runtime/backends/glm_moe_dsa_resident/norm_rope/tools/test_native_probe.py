"""Host tests for the bounded Driver result checker, not CUDA evidence."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_native_probe as verify
from verify_native_probe import check_result


def fixture():
    expected = {
        "normalized_q_c": bytes(4096),
        "mla_cache_after": b"\xa5" * 83968,
        "indexer_cache_after": b"\xa5" * 16896,
        "topk_after": b"\xff" * 8192,
        "topk_before": b"\x07\x00\x00\x00" * 2048,
    }
    common = b"".join(expected[key] for key in (
        "normalized_q_c", "mla_cache_after", "indexer_cache_after"
    ))
    return expected, (common + expected["topk_after"]) * 2 + (common + expected["topk_before"]) * 2


class NativeResultTest(unittest.TestCase):
    def test_all_four_modes_close_every_byte(self):
        expected, raw = fixture()
        result = check_result(raw, expected)
        self.assertEqual(len(result["modes"]), 4)
        self.assertEqual(result["normalized_q_bf16_exact_elements_per_mode"], 2048)
        self.assertEqual(result["three_cta_topk_untouched"], True)

    def test_rejects_one_changed_byte_in_each_mode_and_output(self):
        expected, raw = fixture()
        for mode in range(4):
            for offset in (0, 4096, 88064, 104960, 113151):
                with self.subTest(mode=mode, offset=offset):
                    changed = bytearray(raw)
                    changed[113152 * mode + offset] ^= 1
                    with self.assertRaises(ValueError):
                        check_result(bytes(changed), expected)

    def test_rejects_truncated_or_trailing_results(self):
        expected, raw = fixture()
        for changed in (raw[:-1], raw + b"x", b""):
            with self.assertRaises(ValueError):
                check_result(changed, expected)

    def test_rejects_nonfinite_even_when_reference_matches(self):
        expected, _ = fixture()
        expected["normalized_q_c"] = b"\x80\x7f" * 2048
        common = b"".join(expected[key] for key in (
            "normalized_q_c", "mla_cache_after", "indexer_cache_after"
        ))
        raw = (common + expected["topk_after"]) * 2 + (common + expected["topk_before"]) * 2
        with self.assertRaises(ValueError):
            check_result(raw, expected)

    def test_cli_publishes_only_after_raw_validation(self):
        for valid in (True, False):
            with self.subTest(valid=valid), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                expected, raw = fixture()
                for role, size in verify.INPUTS:
                    expected[role] = bytes(size)
                artifacts = {}
                for role, value in expected.items():
                    (root / (role + ".bin")).write_bytes(value)
                    artifacts[role] = {"file": role + ".bin", "bytes": len(value), "sha256": verify.digest(value)}
                measured = json.dumps({"artifacts": artifacts}).encode()
                (root / "measurement.json").write_bytes(measured)
                probe = root / "probe"
                probe.write_bytes(b"host fixture only")
                (root / "tools").mkdir()
                (root / "src").mkdir()
                (root / "tools/native_probe.cpp").write_bytes(b"host fixture source")
                (root / "src/plugin.cpp").write_bytes(b"host fixture Plugin source")
                completed = subprocess.CompletedProcess([], 0, raw if valid else raw[:-1], b"")
                with (
                    patch.object(verify, "MEASUREMENT_SHA256", verify.digest(measured)),
                    patch.object(verify, "_HERE", root / "tools"),
                    patch.object(verify.subprocess, "run", return_value=completed),
                    patch.object(verify.sys, "argv", ["verify", "--measurement", str(root), "--probe", str(probe), "--output", str(root / "result")]),
                ):
                    if valid:
                        verify.main()
                        self.assertTrue((root / "result/receipt.json").is_file())
                        self.assertEqual((root / "result/result.bin").read_bytes(), raw)
                    else:
                        with self.assertRaises(ValueError):
                            verify.main()
                        self.assertFalse((root / "result").exists())


if __name__ == "__main__":
    unittest.main()

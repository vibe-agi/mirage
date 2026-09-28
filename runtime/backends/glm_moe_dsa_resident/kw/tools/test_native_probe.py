import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_native_probe as probe
from verify_native_probe import check_result


class NativeKwResultTest(unittest.TestCase):
    def test_combined_and_split_bytes_are_independently_checked(self):
        expected = struct.pack("<160H", *range(160))
        result = check_result(expected + expected, expected)
        self.assertEqual(result["combined_bf16_exact_elements"], 160)
        self.assertEqual(result["split_output_exact_elements"], [128, 32])
        for offset in (0, 319, 320, 575, 639):
            raw = bytearray(expected + expected)
            raw[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                check_result(bytes(raw), expected)
        for bad in (b"", expected, expected + expected + b"x"):
            with self.assertRaises(ValueError):
                check_result(bad, expected)

    def test_nonfinite_reference_cannot_make_a_native_pass(self):
        for bits in (0x7F80, 0xFF80, 0x7FC0):
            expected = struct.pack("<160H", *([bits] * 160))
            with self.subTest(bits=bits), self.assertRaises(ValueError):
                check_result(expected + expected, expected)

    def test_two_token_result_preserves_token_major_combined_and_split_rows(self):
        first = struct.pack("<160H", *range(160))
        second = struct.pack("<160H", *range(160, 320))
        expected = first + second
        split = first[:256] + second[:256] + first[256:] + second[256:]
        result = check_result(expected + split, expected)
        self.assertEqual(result["combined_bf16_exact_elements"], 320)
        self.assertEqual(result["split_output_exact_elements"], [256, 64])
        wrong_row_order = expected + first[:256] + first[256:] + second[:256] + second[256:]
        with self.assertRaises(ValueError):
            check_result(wrong_row_order, expected)

    def test_memcheck_rejects_contradictory_duplicate_or_missing_summaries(self):
        clean = (b"========= LEAK SUMMARY: 0 bytes leaked in 0 allocations\n"
                 b"========= ERROR SUMMARY: 0 errors\n")
        self.assertTrue(probe.clean_memcheck(clean))
        for log in (b"", clean + clean,
                    clean + b"========= ERROR SUMMARY: 1 error\n",
                    clean.replace(b"0 bytes leaked", b"16 bytes leaked"),
                    b"========= ERROR SUMMARY: 0 errors\n"):
            self.assertFalse(probe.clean_memcheck(log))

    def test_receipt_is_last_atomic_step_without_stdout_dependency(self):
        class ClosedOutput(io.StringIO):
            def write(self, value):
                raise BrokenPipeError("consumer closed stdout")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference"
            reference.mkdir()
            artifacts = {}
            for role, size in (("norm_output",12288), ("weight",1966080),
                               ("kw_output",320), ("index_k",256), ("index_weights",64)):
                raw = bytes(size)
                (reference / (role + ".bin")).write_bytes(raw)
                artifacts[role] = {"file":role + ".bin", "bytes":size,
                                   "sha256":hashlib.sha256(raw).hexdigest()}
            receipt = json.dumps({"raw_artifacts":artifacts}).encode()
            (reference / "measurement.json").write_bytes(receipt)
            binary = root / "probe"
            binary.write_bytes(b"host-only fake process boundary")
            for fail_rename in (False, True):
                output = root / str(fail_rename)
                with patch.object(probe, "MEASUREMENT_SHA256", hashlib.sha256(receipt).hexdigest()), \
                     patch.object(sys, "argv", ["verify", "--measurement", str(reference),
                         "--probe", str(binary), "--output", str(output)]), \
                     patch.object(sys, "stdout", ClosedOutput()), \
                     patch.object(probe.subprocess, "run", return_value=
                         subprocess.CompletedProcess([], 0, bytes(640), b"")):
                    if fail_rename:
                        with patch.object(Path, "replace", side_effect=OSError("rename failure")), \
                             self.assertRaises(OSError):
                            probe.main()
                        self.assertFalse((output / "receipt.json").exists())
                    else:
                        probe.main()
                        result = json.loads((output / "receipt.json").read_bytes())
                        self.assertEqual(result["combined_bf16_exact_elements"], 160)


if __name__ == "__main__":
    unittest.main()

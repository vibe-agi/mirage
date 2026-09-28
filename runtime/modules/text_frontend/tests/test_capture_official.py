"""CLI admission failures run real children and leave no successful Oracle."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CAPTURE = Path(__file__).resolve().parents[1] / "tools" / "capture_official.py"


class CaptureOfficialTest(unittest.TestCase):
    def test_corrupt_official_source_is_rejected_before_provider_import_or_publication(
        self,
    ):
        source = os.environ.get("MIRAGE_TEXT_TEST_ASSETS")
        if not source:
            self.skipTest("set MIRAGE_TEXT_TEST_ASSETS for the original official files")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidate = root / "source"
            shutil.copytree(source, candidate)
            tokenizer = candidate / "tokenizer.json"
            with tokenizer.open("r+b") as stream:
                stream.write(b"!")
            output = root / "oracle.json"
            child = subprocess.run(
                [
                    sys.executable,
                    str(CAPTURE),
                    "--source-dir",
                    str(candidate),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(
                "source SHA-256 differs from the pinned checkpoint", child.stderr
            )
            self.assertNotIn("ModuleNotFoundError", child.stderr)
            self.assertFalse(output.exists())

    def test_existing_oracle_is_preserved_before_provider_import(self):
        source = os.environ.get("MIRAGE_TEXT_TEST_ASSETS")
        if not source:
            self.skipTest("set MIRAGE_TEXT_TEST_ASSETS for the original official files")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "oracle.json"
            output.write_bytes(b"previous independent evidence\n")
            child = subprocess.run(
                [
                    sys.executable,
                    str(CAPTURE),
                    "--source-dir",
                    source,
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            self.assertNotEqual(child.returncode, 0)
            self.assertIn("Oracle output already exists", child.stderr)
            self.assertNotIn("ModuleNotFoundError", child.stderr)
            self.assertEqual(output.read_bytes(), b"previous independent evidence\n")


if __name__ == "__main__":
    unittest.main()

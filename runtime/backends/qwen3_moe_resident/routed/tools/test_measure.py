"""Offline CLI seam tests, not proof of CUDA execution."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MeasureTest(unittest.TestCase):
    def test_existing_output_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            marker = root / "preserve"
            marker.write_bytes(b"original")
            result = subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("measure.py")),
                "--model-source", str(root / "missing-model"),
                "--output", str(root), "--prepare-only",
            ], capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)
            self.assertEqual(marker.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()

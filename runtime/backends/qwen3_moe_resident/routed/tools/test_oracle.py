"""Tests at the bounded native Oracle CLI; no GPU math is simulated."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class OracleTest(unittest.TestCase):
    def test_unknown_prepared_identity_is_rejected_before_cuda(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "inputs.json").write_bytes(b"{}\n")
            output = root / "output"
            result = subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("oracle.py")),
                "--inputs", str(root), "--inputs-sha256", "0" * 64,
                "--model-source", str(root / "absent"), "--cuda-root", str(root / "absent"),
                "--output", str(output),
            ], capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("inputs SHA differs", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

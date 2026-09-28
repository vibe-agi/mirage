"""Bounded Build CLI admission; this is not CUDA numerical evidence."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EmbedTest(unittest.TestCase):
    def run_bad(self, fifo=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            source = root / "oracle.json"
            if fifo:
                os.mkfifo(source)
            else:
                source.write_bytes(b"{}\n")
            output = root / "must-not-exist.hpp"
            result = subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("embed.py")),
                "--oracle", str(source), "--oracle-sha256", "0" * 64,
                "--glue-cubin", str(root / "absent.cubin"),
                "--cuda-root", str(root / "absent-cuda"), "--output", str(output),
            ], capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("regular file" if fifo else "Oracle SHA differs", result.stderr)
            self.assertFalse(output.exists())

    def test_unadmitted_root_cannot_emit_header(self):
        self.run_bad()

    def test_actual_fifo_fd_is_rejected_without_wait(self):
        self.run_bad(True)


if __name__ == "__main__":
    unittest.main()

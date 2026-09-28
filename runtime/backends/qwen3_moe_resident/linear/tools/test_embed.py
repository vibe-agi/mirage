"""Build CLI admission tests; no synthetic artifact qualifies native execution."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class EmbedTest(unittest.TestCase):
    def test_prefill_capture_pair_cannot_be_partially_bound(self):
        result = subprocess.run([
            sys.executable, "-B", str(Path(__file__).with_name("embed.py")),
            "--qkv", "/absent", "--qkv-sha256", "0" * 64,
            "--attention-output", "/absent", "--attention-output-sha256", "0" * 64,
            "--qkv-prefill", "/absent", "--qkv-prefill-sha256", "0" * 64,
            "--quant-cubin", "/absent", "--cuda-root", "/absent", "--output", "/absent"],
            capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("both prefill captures and their SHA", result.stderr)

    def test_nonregular_completion_stamp_fails_without_blocking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            raw = b"fixture"
            for name in ("kernel.cu", "kernel.cubin"):
                (root / name).write_bytes(raw)
            record = {
                "kind": "qwen3-normal-linear-private-measurement", "schema_version": 1,
                "projection": "qkv", "model_revision": "d206ba732169f29bb77fbf80fc2c4b81d4d30782",
                "logical_mnk": [1, 5120, 2048], "effective_mnk": [5120, 1, 2048],
                "split_k": 1, "split_k_workspace_bytes": 0, "input_scale_bytes": 64,
                "launch": {"grid": [48, 1, 1], "block": [384, 1, 1], "smem_bytes": 98816,
                           "cluster": 1, "pdl": False},
                "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
                "worker_identity": {"cuda_synchronized": True, "readonly_operands_unchanged": True},
                "source": "kernel.cu", "cubin": "kernel.cubin",
                "artifacts": {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                              for name in ("kernel.cu", "kernel.cubin")},
            }
            payload = json.dumps(record).encode()
            path = root / "measurement.json"
            path.write_bytes(payload)
            os.mkfifo(root / "worker.exit")
            result = subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("embed.py")),
                "--qkv", str(path), "--qkv-sha256", hashlib.sha256(payload).hexdigest(),
                "--attention-output", str(path), "--attention-output-sha256", "0" * 64,
                "--quant-cubin", str(root / "absent"), "--cuda-root", str(root / "absent"),
                "--output", str(root / "must-not-exist.hpp"),
            ], capture_output=True, text=True, timeout=2)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("regular file", result.stderr)
            self.assertFalse((root / "must-not-exist.hpp").exists())

    def test_wrong_capture_identity_cannot_emit_header(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "measurement.json").write_bytes(b"{}\n")
            output = root / "generated.hpp"
            result = subprocess.run([
                sys.executable, "-B", str(Path(__file__).with_name("embed.py")),
                "--qkv", str(root / "measurement.json"), "--qkv-sha256", "0" * 64,
                "--attention-output", str(root / "measurement.json"),
                "--attention-output-sha256", "0" * 64,
                "--quant-cubin", str(root / "absent.cubin"),
                "--cuda-root", str(root / "absent-cuda"), "--output", str(output),
            ], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("measurement SHA differs", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

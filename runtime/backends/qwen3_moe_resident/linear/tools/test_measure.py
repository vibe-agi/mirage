"""CPU checks at the offline measurement CLI; these are not CUDA evidence."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).with_name("measure.py")
REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"


class WitnessAdmissionTest(unittest.TestCase):
    def test_measurement_never_replaces_existing_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            result = subprocess.run(
                [sys.executable, "-B", str(TOOL), "--projection", "qkv",
                 "--witness", str(root), "--witness-sha256", "0" * 64,
                 "--output", str(root), "--cuda-root", "/not-a-cuda-install"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output already exists", result.stderr)

    def test_offline_cli_accepts_complete_qkv_operands_without_gpu_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            views = []
            for name, shape, strides, dtype, width in (
                ("weight", [5120, 2048], [2048, 1], "torch.float8_e4m3fn", 1),
                ("weight_scale_inv", [5120, 4], [1, 5120], "torch.int32", 4),
            ):
                payload = bytes(shape[0] * shape[1] * width)
                filename = name + ".bin"
                (root / filename).write_bytes(payload)
                views.append({
                    "parameter": "model.layers.0.self_attn.qkv_proj." + name,
                    "expert": None, "file": filename,
                    "shape": shape, "element_strides": strides,
                    "dtype": dtype, "device": "cuda:0", "element_bytes": width,
                    "logical_bytes": len(payload), "bytes": len(payload),
                    "storage_bytes": len(payload), "storage_offset_elements": 0,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "tma_footprint_qualified": False,
                })
            witness = json.dumps({
                "kind": "qwen3-full-resident-offline-reference-witness",
                "model_revision": REVISION, "view_witnesses": views,
            }).encode()
            (root / "witness.json").write_bytes(witness)
            result = subprocess.run(
                [sys.executable, "-B", str(TOOL), "--check-inputs", "--projection", "qkv",
                 "--witness", str(root), "--witness-sha256", hashlib.sha256(witness).hexdigest()],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["input_scale_bytes"], 64)
            self.assertEqual(report["weight_bytes"], 10485760)
            self.assertFalse(report["cuda_executed"])
            self.assertFalse(report["native_numeric_gate_passed"])
            batch = subprocess.run(
                [sys.executable, "-B", str(TOOL), "--check-inputs", "--tokens", "1024", "--projection", "qkv",
                 "--witness", str(root), "--witness-sha256", hashlib.sha256(witness).hexdigest()],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(batch.returncode, 0, batch.stderr)
            batch_report = json.loads(batch.stdout)
            self.assertEqual(batch_report["tokens"], 1024)
            self.assertEqual(batch_report["input_scale_bytes"], 16384)
            self.assertFalse(batch_report["cuda_executed"])


if __name__ == "__main__":
    unittest.main()

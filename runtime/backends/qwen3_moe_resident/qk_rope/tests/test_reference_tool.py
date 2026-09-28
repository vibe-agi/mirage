"""Host-only admission checks for the public offline reference-tool interface."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReferenceToolTest(unittest.TestCase):
    def test_admits_only_complete_hash_bound_qkv_and_qk_gamma_inputs(self):
        spec = importlib.util.spec_from_file_location("qwen_qk_reference", ROOT / "tools/generate_reference.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            config = root / "config.json"
            config.write_text(json.dumps({"model_type": "qwen3_moe", "hidden_size": 2048,
                "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
                "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
                "rope_scaling": None, "max_position_embeddings": 40960}))
            qkv = root / "qkv.bin"
            qkv.write_bytes(bytes(10240))
            rows = []
            for name, filename in (("q", "q.bin"), ("k", "k.bin")):
                value = bytes.fromhex("803f") * 128
                (root / filename).write_bytes(value)
                rows.append({"parameter": f"model.layers.0.self_attn.{name}_norm.weight",
                    "expert": None, "file": filename, "sha256": hashlib.sha256(value).hexdigest(),
                    "dtype": "torch.bfloat16", "shape": [128], "element_strides": [1],
                    "element_bytes": 2, "bytes": 256, "logical_bytes": 256,
                    "storage_bytes": 256, "storage_offset_elements": 0})
            witness = root / "witness.json"
            witness.write_text(json.dumps({"model_revision": module.MODEL_REVISION, "view_witnesses": rows}))
            pins = {"config": hashlib.sha256(config.read_bytes()).hexdigest(),
                    "qkv": hashlib.sha256(qkv.read_bytes()).hexdigest(),
                    "witness": hashlib.sha256(witness.read_bytes()).hexdigest()}
            admitted = module.admit_inputs(config, qkv, root, pins)
            self.assertEqual([len(admitted["raw"][name]) for name in ("qkv", "q_gamma", "k_gamma")], [10240, 256, 256])
            (root / "q.bin").write_bytes(bytes(256))
            with self.assertRaisesRegex(ValueError, "SHA|hash"):
                module.admit_inputs(config, qkv, root, pins)


if __name__ == "__main__":
    unittest.main()

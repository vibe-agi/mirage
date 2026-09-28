from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

MODULE_PATH = Path(__file__).with_name("layer_load_probe.py")
SPEC = importlib.util.spec_from_file_location("layer_load_probe", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
layer_load_probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = layer_load_probe
SPEC.loader.exec_module(layer_load_probe)


def _write_metadata(root: Path) -> None:
    (root / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["GlmMoeDsaForCausalLM"],
                "model_type": "glm_moe_dsa",
                "num_hidden_layers": 4,
            }
        )
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-1.safetensors",
                    "model.layers.2.input_layernorm.weight": "model-1.safetensors",
                    "model.layers.2.mlp.experts.0.down_proj.weight": (
                        "model-2.safetensors"
                    ),
                    "model.layers.3.input_layernorm.weight": "model-3.safetensors",
                }
            }
        )
    )


class LayerLoadProbeTest(unittest.TestCase):
    def test_tensor_record_captures_storage_descriptor(self) -> None:
        value = SimpleNamespace(
            shape=(2, 3),
            dtype="fixture.fp8",
            numel=lambda: 6,
            element_size=lambda: 1,
        )
        self.assertEqual(
            layer_load_probe._tensor_record("model.layers.0.weight", value),
            {
                "name": "model.layers.0.weight",
                "shape": [2, 3],
                "dtype": "fixture.fp8",
                "bytes": 6,
            },
        )

    def test_moe_layer_detection_uses_declared_frequency(self) -> None:
        text = {
            "first_k_dense_replace": 2,
            "moe_layer_freq": 2,
            "n_routed_experts": 8,
        }
        self.assertFalse(layer_load_probe._is_moe_layer(text, 1))
        self.assertTrue(layer_load_probe._is_moe_layer(text, 2))
        self.assertFalse(layer_load_probe._is_moe_layer(text, 3))
        self.assertTrue(layer_load_probe._is_moe_layer(text, 4))
        self.assertFalse(
            layer_load_probe._is_moe_layer(
                {"first_k_dense_replace": 2, "moe_layer_freq": 1}, 3
            )
        )

    def test_selects_requested_layer_and_preserves_official_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_metadata(root)
            selection, by_shard = layer_load_probe._select_layer_sources(root, 2)
        self.assertEqual(selection.layer_id, 2)
        self.assertEqual(selection.tensor_count, 2)
        self.assertEqual(
            selection.shards, ("model-1.safetensors", "model-2.safetensors")
        )
        self.assertEqual(
            layer_load_probe._runtime_name(
                "model.layers.2.mlp.experts.0.down_proj.weight"
            ),
            "model.layers.2.mlp.experts.0.down_proj.weight",
        )
        self.assertEqual(set(by_shard), set(selection.shards))

    def test_rejects_non_target_and_auxiliary_layer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_metadata(root)
            config = json.loads((root / "config.json").read_text())
            config["model_type"] = "other"
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(
                layer_load_probe.ReferenceProbeError, "not official"
            ):
                layer_load_probe._select_layer_sources(root, 2)

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_metadata(root)
            with self.assertRaisesRegex(
                layer_load_probe.ReferenceProbeError, "outside base graph"
            ):
                layer_load_probe._validate_target(
                    json.loads((root / "config.json").read_text()), 4
                )

    def test_rejects_unsafe_shard_path(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _write_metadata(root)
            index_path = root / "model.safetensors.index.json"
            index = json.loads(index_path.read_text())
            index["weight_map"]["model.layers.2.input_layernorm.weight"] = (
                "../escape.safetensors"
            )
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(
                layer_load_probe.ReferenceProbeError, "unsafe shard"
            ):
                layer_load_probe._select_layer_sources(root, 2)


if __name__ == "__main__":
    unittest.main()

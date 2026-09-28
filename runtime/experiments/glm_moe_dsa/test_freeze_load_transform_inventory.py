from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "freeze_load_transform_inventory.py"
SPEC = importlib.util.spec_from_file_location("freeze_load_transform_inventory", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
inventory = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = inventory
SPEC.loader.exec_module(inventory)


def _record(name: str, shape: list[int], dtype: str) -> dict[str, object]:
    sizes = {
        "torch.bfloat16": 2,
        "torch.float8_e4m3fn": 1,
        "torch.float32": 4,
        "torch.int32": 4,
    }
    elements = 1
    for dimension in shape:
        elements *= dimension
    return {
        "name": name,
        "shape": shape,
        "dtype": dtype,
        "bytes": elements * sizes[dtype],
    }


class FreezeLoadTransformInventoryTest(unittest.TestCase):
    def test_source_mapping_closes_stacks_casts_and_expert_pack(self) -> None:
        prefix = "model.layers.3"
        source = [
            _record(f"{prefix}.input_layernorm.weight", [4], "torch.bfloat16"),
            _record(f"{prefix}.mlp.shared_experts.gate_proj.weight", [2, 4], "torch.float8_e4m3fn"),
            _record(f"{prefix}.mlp.shared_experts.up_proj.weight", [2, 4], "torch.float8_e4m3fn"),
        ]
        for expert in range(2):
            for projection in ("gate_proj", "up_proj"):
                source.append(
                    _record(
                        f"{prefix}.mlp.experts.{expert}.{projection}.weight",
                        [2, 4],
                        "torch.float8_e4m3fn",
                    )
                )
        loaded = [
            _record(f"{prefix}.input_layernorm.weight", [4], "torch.bfloat16"),
            _record(f"{prefix}.mlp.shared_experts.gate_up_proj.weight", [4, 4], "torch.float8_e4m3fn"),
            _record(f"{prefix}.mlp.experts.routed_experts.w13_weight", [2, 4, 4], "torch.float8_e4m3fn"),
        ]
        result = inventory.analyze_source_to_loaded(source, loaded, experts=2)
        self.assertTrue(result["all_source_tensors_closed"])
        self.assertEqual(
            result["transform_counts"],
            {"axis0-stack": 1, "expert-axis-pack": 1, "identity": 1},
        )

    def test_source_mapping_closes_indexer_dequantize_stack(self) -> None:
        prefix = "model.layers.0.self_attn.indexer"
        source = [
            _record(f"{prefix}.wk.weight", [4, 8], "torch.float8_e4m3fn"),
            _record(f"{prefix}.wk.weight_scale_inv", [1, 1], "torch.float32"),
            _record(f"{prefix}.weights_proj.weight", [2, 8], "torch.bfloat16"),
        ]
        loaded = [
            _record(f"{prefix}.wk_weights_proj.weight", [6, 8], "torch.bfloat16")
        ]
        result = inventory.analyze_source_to_loaded(source, loaded, experts=2)
        self.assertEqual(
            result["transform_counts"], {"fp8-wk-dequantize-and-stack": 1}
        )

    def test_finalizer_closes_deepgemm_scales_and_mla_factors(self) -> None:
        prefix = "model.layers.0.self_attn"
        loaded = [
            _record(f"{prefix}.q_b_proj.weight", [8, 4], "torch.float8_e4m3fn"),
            _record(f"{prefix}.q_b_proj.weight_scale_inv", [1, 1], "torch.float32"),
            _record(f"{prefix}.kv_b_proj.weight", [8, 2], "torch.float8_e4m3fn"),
        ]
        final = [
            loaded[0],
            _record(f"{prefix}.q_b_proj.weight_scale_inv", [8, 1], "torch.int32"),
            loaded[2],
            _record(f"{prefix}.W_UK_T", [2, 1, 2], "torch.bfloat16"),
            _record(f"{prefix}.W_UV", [2, 2, 1], "torch.bfloat16"),
        ]
        dimensions = {
            "attention_heads": 2,
            "qk_nope_head_dim": 1,
            "kv_lora_rank": 2,
            "value_head_dim": 1,
        }
        result = inventory.analyze_loaded_to_cuda(
            loaded, final, dimensions=dimensions
        )
        self.assertEqual(len(result["scale_repacks"]), 1)
        self.assertEqual(len(result["derived_operands"]), 2)
        self.assertTrue(result["all_cuda_parameters_closed"])

    def test_finalizer_rejects_an_unexplained_operand(self) -> None:
        prefix = "model.layers.0.self_attn"
        loaded = [
            _record(f"{prefix}.kv_b_proj.weight", [8, 2], "torch.float8_e4m3fn")
        ]
        final = [*loaded, _record(f"{prefix}.mystery", [1], "torch.bfloat16")]
        dimensions = {
            "attention_heads": 2,
            "qk_nope_head_dim": 1,
            "kv_lora_rank": 2,
            "value_head_dim": 1,
        }
        with self.assertRaisesRegex(inventory.LoadTransformError, "derived CUDA"):
            inventory.analyze_loaded_to_cuda(loaded, final, dimensions=dimensions)


if __name__ == "__main__":
    unittest.main()

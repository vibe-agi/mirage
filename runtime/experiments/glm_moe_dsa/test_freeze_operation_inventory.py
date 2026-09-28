from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "freeze_operation_inventory.py"
SPEC = importlib.util.spec_from_file_location("freeze_operation_inventory", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
inventory = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = inventory
SPEC.loader.exec_module(inventory)


def _fixtures() -> tuple[dict, dict, dict, dict]:
    topology = {
        "hidden_size": 6144,
        "hidden_layers": 4,
        "routed_layers": [3],
        "full_indexer_layers": [0, 2],
        "routed_experts_per_layer": 256,
        "selected_experts_per_token": 8,
        "main_expert_blocks": 256,
    }
    dimensions = {
        "vocab_size": 154880,
        "dense_intermediate_size": 12288,
        "expert_intermediate_size": 2048,
        "attention_heads": 64,
        "q_lora_rank": 2048,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "qk_head_dim": 256,
        "value_head_dim": 256,
        "indexer_heads": 32,
        "indexer_head_dim": 128,
        "indexer_top_k": 2048,
    }
    graph = {
        "target": {"model_id": "fixture/model", "revision": "a" * 40},
        "topology": topology,
        "dimensions": dimensions,
    }
    binding = {
        "status": "pass",
        "graph_sha256": "g" * 64,
        "python_source": {"all_closed": True},
    }
    operations = sorted(inventory.REQUIRED_SOURCE_OPERATIONS)
    probe = {
        "status": "pass",
        "identity": {
            "model_id": "fixture/model",
            "revision": "a" * 40,
            "graph_sha256": "g" * 64,
        },
        "environment": {"math_policy": {}},
        "explicit_workspace_facts": {
            "flashinfer_sparse_mla": {"bytes": 413138944},
            "sparse_indexer_radix_topk": {"bytes": 1048576},
            "deep_gemm_moe_one_token_top8": {
                "simultaneous_shared_request_bytes": 12582912
            },
        },
        "sources": [{"operation": name} for name in operations],
    }
    layers = []
    for layer_id in range(4):
        route = None
        if layer_id == 3:
            route = {"shape": [1, 8], "finite": True}
        attention = {}
        if layer_id == 0:
            attention = {
                "cache_layouts": {
                    "main": {
                        "cache_dtype_str": "fp8_ds_mla",
                        "backend": "FLASHINFER_MLA_SPARSE_SM120",
                        "shape": [1, 64, 656],
                        "storage_block_size": 64,
                    },
                    "index": {
                        "cache_dtype_str": "auto",
                        "backend": "DEEPSEEK_V32_INDEXER",
                        "shape": [1, 64, 132],
                        "storage_block_size": 64,
                    },
                }
            }
        layers.append(
            {
                "layer_id": layer_id,
                "execution": {"route": route, "attention": attention},
            }
        )
    reference = {
        "status": "pass",
        "next_layer": 4,
        "identity": {"model_id": "fixture/model", "revision": "a" * 40},
        "layers": layers,
        "final": {
            "normalized_hidden": {"finite": True, "sha256": "h" * 64},
            "logits": {"finite": True, "sha256": "l" * 64},
            "greedy_token_id": 7,
        },
    }
    return graph, binding, probe, reference


class FreezeOperationInventoryTest(unittest.TestCase):
    def test_builds_complete_unique_inventory_from_graph_dimensions(self) -> None:
        graph, binding, probe, reference = _fixtures()
        result = inventory.build_inventory(
            graph,
            binding,
            probe,
            reference,
            graph_sha256="g" * 64,
            binding_sha256="b" * 64,
            probe_sha256="p" * 64,
            reference_sha256="r" * 64,
        )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["coverage"]["operation_families"], 23)
        by_id = {row["kernel_id"]: row for row in result["operations"]}
        self.assertEqual(
            by_id["glm_moe_dsa.initialize_residual_rmsnorm.v1"]["logical_nodes"], 1
        )
        self.assertEqual(
            by_id["glm_moe_dsa.input_residual_rmsnorm.v1"]["logical_nodes"], 3
        )
        self.assertEqual(
            by_id["glm_moe_dsa.fp8_routed_expert.v1"]["logical_nodes"], 256
        )
        self.assertEqual(
            by_id["glm_moe_dsa.fp8_routed_expert.v1"]
            ["invocations_per_single_token"],
            8,
        )

    def test_rejects_missing_source_evidence(self) -> None:
        graph, binding, probe, reference = _fixtures()
        probe["sources"] = probe["sources"][:-1]
        with self.assertRaisesRegex(inventory.OperationInventoryError, "lacks source"):
            inventory.build_inventory(
                graph,
                binding,
                probe,
                reference,
                graph_sha256="g" * 64,
                binding_sha256="b" * 64,
                probe_sha256="p" * 64,
                reference_sha256="r" * 64,
            )

    def test_rejects_noncontiguous_complete_reference(self) -> None:
        graph, binding, probe, reference = _fixtures()
        reference["layers"][2]["layer_id"] = 9
        with self.assertRaisesRegex(inventory.OperationInventoryError, "contiguous"):
            inventory.build_inventory(
                graph,
                binding,
                probe,
                reference,
                graph_sha256="g" * 64,
                binding_sha256="b" * 64,
                probe_sha256="p" * 64,
                reference_sha256="r" * 64,
            )

    def test_rejects_missing_cache_layout_evidence(self) -> None:
        graph, binding, probe, reference = _fixtures()
        reference["layers"][0]["execution"]["attention"] = {}
        with self.assertRaisesRegex(inventory.OperationInventoryError, "cache"):
            inventory.build_inventory(
                graph,
                binding,
                probe,
                reference,
                graph_sha256="g" * 64,
                binding_sha256="b" * 64,
                probe_sha256="p" * 64,
                reference_sha256="r" * 64,
            )


if __name__ == "__main__":
    unittest.main()

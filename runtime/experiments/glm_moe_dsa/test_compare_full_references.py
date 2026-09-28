from __future__ import annotations

import importlib.util
import sys
import unittest
from copy import deepcopy
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
MODULE_PATH = EXPERIMENT_DIR / "compare_full_references.py"
SPEC = importlib.util.spec_from_file_location("compare_full_references", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
compare = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = compare
SPEC.loader.exec_module(compare)


def _report() -> dict[str, object]:
    identity = {key: key for key in compare.IDENTITY_FIELDS}
    identity.update({"num_hidden_layers": 1, "runner_sha256": "0" * 64})
    return {
        "schema_version": 1,
        "kind": "glm-moe-dsa-layer-streamed-full-model-reference",
        "status": "pass",
        "next_layer": 1,
        "identity": identity,
        "environment": {"vllm_version": "pinned"},
        "layers": [
            {
                "layer_id": 0,
                "is_moe": True,
                "load": {
                    "source_selection": {"tensor_count": 1},
                    "loaded_parameter_records": 1,
                    "before_finalize": {"inventory_sha256": "1" * 64},
                    "after_finalize": {"inventory_sha256": "2" * 64},
                },
                "execution": {
                    "hidden": {"sha256": "3" * 64},
                    "residual": {"sha256": "4" * 64},
                    "route": {"sha256": "5" * 64},
                    "attention": {
                        "has_indexer": True,
                        "cache_layouts": {"main": {}},
                        "main_kv_cache": {"sha256": "6" * 64},
                        "indexer_kv_cache": {"sha256": "7" * 64},
                        "topk_token_indices": {"sha256": "8" * 64},
                        "topk_valid_buffer_positions": [0],
                        "topk_valid_token_indices": [0],
                    },
                    "elapsed_seconds": 1.0,
                    "peak_allocated_bytes": 10,
                },
                "elapsed_seconds": 2.0,
                "post_unload_memory": {"allocated_bytes": 3},
            }
        ],
        "final": {
            "normalized_hidden": {"sha256": "9" * 64},
            "logits": {"sha256": "a" * 64},
            "greedy_token_id": 42,
            "top10_token_ids": [42],
            "top10_logits": [1.0],
            "elapsed_seconds": 4.0,
        },
        "elapsed_seconds_this_process": 5.0,
    }


class CompareFullReferencesTest(unittest.TestCase):
    def test_ignores_timing_allocator_and_runner_change(self) -> None:
        first = _report()
        second = deepcopy(first)
        second["identity"]["runner_sha256"] = "f" * 64  # type: ignore[index]
        second["layers"][0]["execution"]["elapsed_seconds"] = 9.0  # type: ignore[index]
        second["layers"][0]["post_unload_memory"] = {"allocated_bytes": 99}  # type: ignore[index]
        result = compare.compare(first, second)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["moe_route_count"], 1)
        self.assertIs(result["independent_processes_established"], True)

    def test_same_runner_does_not_claim_process_independence(self) -> None:
        result = compare.compare(_report(), _report())
        self.assertIs(result["independent_processes_established"], False)

    def test_rejects_layer_semantic_divergence(self) -> None:
        first = _report()
        second = deepcopy(first)
        second["layers"][0]["execution"]["route"] = {"sha256": "b" * 64}  # type: ignore[index]
        with self.assertRaisesRegex(Exception, "layer 0"):
            compare.compare(first, second)

    def test_rejects_incomplete_report(self) -> None:
        first = _report()
        first["status"] = "partial"
        with self.assertRaisesRegex(Exception, "complete passing"):
            compare.compare(first, _report())


if __name__ == "__main__":
    unittest.main()

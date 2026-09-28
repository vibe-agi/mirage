from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "full_model_finalize.py"
SPEC = importlib.util.spec_from_file_location("full_model_finalize", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
finalize = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = finalize
SPEC.loader.exec_module(finalize)


def _receipt(shape: list[int], sample: list[float] | None = None) -> dict[str, object]:
    return {
        "shape": shape,
        "dtype": "torch.bfloat16",
        "sha256": "0" * 64,
        "finite": True,
        "nonzero_count": 1,
        "sample": sample or [0.0],
    }


def _layer(layer_id: int, moe: bool) -> dict[str, object]:
    has_indexer = layer_id == 0
    layouts: dict[str, object] = {
        f"model.layers.{layer_id}.self_attn.attn": {
            "shape": [1, 1, 1],
            "dtype": "torch.uint8",
        }
    }
    if has_indexer:
        layouts[f"model.layers.{layer_id}.self_attn.indexer.k_cache"] = {
            "shape": [1, 1, 1],
            "dtype": "torch.uint8",
        }
    return {
        "layer_id": layer_id,
        "is_moe": moe,
        "load": {
            "source_selection": {
                "layer_id": layer_id,
                "tensor_count": 1,
                "source_tensors_yielded": 1,
                "source_bytes_yielded": 1,
            },
            "before_finalize": {
                "parameter_count": 1,
                "parameter_bytes": 1,
                "inventory_sha256": "1" * 64,
            },
            "after_finalize": {
                "parameter_count": 1,
                "parameter_bytes": 1,
                "inventory_sha256": "2" * 64,
            },
        },
        "execution": {
            "hidden": _receipt([1, 16]),
            "residual": _receipt([1, 16]),
            "route": _receipt([1, 2], [1.0, 3.0]) if moe else None,
            "attention": {
                "topk_valid_buffer_positions": [0],
                "topk_valid_token_indices": [0],
                "topk_token_indices": {**_receipt([2]), "dtype": "torch.int32"},
                "has_indexer": has_indexer,
                "cache_layouts": layouts,
                "main_kv_cache": {
                    **_receipt([1, 1, 1]),
                    "dtype": "torch.uint8",
                },
                "indexer_kv_cache": (
                    {**_receipt([1, 1, 1]), "dtype": "torch.uint8"}
                    if has_indexer
                    else None
                ),
            },
        },
    }


class FullModelFinalizeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "hidden_size": 16,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "index_topk": 2,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
        }

    def test_accepts_only_a_closed_contiguous_graph(self) -> None:
        layers = [_layer(0, False), _layer(1, True)]
        self.assertEqual(
            finalize._validate_complete_layers(layers, self.config, 2), layers
        )

    def test_rejects_partial_graph(self) -> None:
        with self.assertRaisesRegex(Exception, "every main layer"):
            finalize._validate_complete_layers([_layer(0, False)], self.config, 2)

    def test_rejects_duplicate_route_sample(self) -> None:
        layers = [_layer(0, False), _layer(1, True)]
        layers[1]["execution"]["route"]["sample"] = [1.0, 1.0]  # type: ignore[index]
        with self.assertRaisesRegex(Exception, "valid Expert set"):
            finalize._validate_complete_layers(layers, self.config, 2)

    def test_rejects_sparse_token_state_other_than_position_zero(self) -> None:
        layers = [_layer(0, False), _layer(1, True)]
        layers[1]["execution"]["attention"]["topk_valid_token_indices"] = [1]  # type: ignore[index]
        with self.assertRaisesRegex(Exception, "position zero"):
            finalize._validate_complete_layers(layers, self.config, 2)

    def test_final_carry_must_match_last_layer(self) -> None:
        layers = [_layer(0, False), _layer(1, True)]
        execution = layers[-1]["execution"]  # type: ignore[index]
        progress = {
            "carry": {
                "hidden": execution["hidden"],  # type: ignore[index]
                "residual": execution["residual"],  # type: ignore[index]
                "topk": {**_receipt([2]), "sha256": "1" * 64},
            }
        }
        with self.assertRaisesRegex(Exception, "topk does not match"):
            finalize._validate_final_carry_receipts(progress, layers)

    def test_preflight_rejects_partial_before_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            (state / "progress.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "identity": {"model": "fixed", "cuda_capability": [12, 1]},
                        "next_layer": 1,
                        "layers": [{}],
                    }
                )
            )
            with self.assertRaisesRegex(Exception, "partial: 1/2"):
                finalize._preflight_complete_progress(state, {"model": "fixed"}, 2)

    def test_legacy_finalizer_rejects_new_worker_profile_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory)
            (state / "progress.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "identity": {
                            "model": "fixed",
                            "cuda_capability": [12, 1],
                            "worker_reference_profile": {"full_layer_qualified": False},
                        },
                        "next_layer": 2,
                        "layers": [{}, {}],
                    }
                )
            )
            with self.assertRaisesRegex(Exception, "identity is not closed"):
                finalize._preflight_complete_progress(state, {"model": "fixed"}, 2)


if __name__ == "__main__":
    unittest.main()

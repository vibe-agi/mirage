from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from compare_sequence_references import SequenceComparisonError, compare


def _tensor(digest: str, shape: list[int]) -> dict[str, object]:
    return {
        "shape": shape,
        "dtype": "torch.bfloat16",
        "sha256": digest,
        "finite": True,
        "nonzero_count": 1,
        "min": 0.0,
        "max": 1.0,
        "sample": [1.0],
    }


def _receipt() -> dict[str, object]:
    route = {**_tensor("route", [2, 2]), "expert_ids": [[1, 2], [2, 3]]}
    cache = {
        "kind": "kda",
        "conv_active": _tensor("conv-active", [1]),
        "recurrent_active": _tensor("recurrent-active", [1]),
        "conv_null": _tensor("conv-null", [1]),
        "recurrent_null": _tensor("recurrent-null", [1]),
    }
    sequence = {
        "request_id": "alpha",
        "tokens": 2,
        "carry": {
            "hidden": _tensor("hidden", [2, 4]),
            "residual": None,
            "post": None,
            "comb": None,
        },
        "route": route,
        "cache": cache,
        "elapsed_seconds": 1.0,
    }
    layer = {
        "layer_id": 0,
        "load": {
            "kind": "linear_attention",
            "is_moe": True,
            "source_selection": {"tensor_count": 1},
            "source_tensors_yielded": 1,
            "source_bytes_yielded": 2,
            "loaded_parameter_records": 1,
            "parameter_bytes_before_finalize": 2,
            "parameter_bytes_after_finalize": 2,
            "load_elapsed_seconds": 2.0,
            "load_peak_reserved_bytes": 10,
            "load_rss_bytes": 11,
        },
        "execution": {
            "sequences": [sequence],
            "elapsed_seconds": 3.0,
            "peak_reserved_bytes": 12,
            "rss_bytes": 13,
        },
        "post_unload_memory": {"reserved_bytes": 3, "rss_bytes": 4},
    }
    final_sequence = {
        "request_id": "alpha",
        "tokens": 2,
        "candidate_continuation_token_ids": [],
        "normalized_hidden": _tensor("norm", [2, 4]),
        "logits": _tensor("logits", [2, 8]),
        "greedy_token_ids_by_position": [4, 5],
        "top10_token_ids_by_position": [[4], [5]],
        "top10_logits_by_position": [[1.0], [1.0]],
        "teacher_forced": {
            "candidate_matches": True,
            "generation_complete": False,
            "recommended_continuation_token_ids": [5],
        },
    }
    return {
        "schema_version": 1,
        "status": "pass",
        "probe": "glm5next-layer-streamed-sequence-reference",
        "identity": {"num_hidden_layers": 1, "runner_sha256": "runner"},
        "environment": {"gpu": "synthetic"},
        "next_layer": 1,
        "layers": [layer],
        "final": {
            "sequences": [final_sequence],
            "all_candidates_match": True,
            "all_generations_complete": False,
            "elapsed_seconds": 4.0,
            "peak_reserved_bytes": 14,
            "rss_bytes": 15,
        },
    }


class SequenceReferenceComparisonTest(unittest.TestCase):
    def _write_pair(self, root: Path) -> tuple[Path, Path]:
        first = _receipt()
        repeat = copy.deepcopy(first)
        repeat["layers"][0]["load"]["load_elapsed_seconds"] = 20.0
        repeat["layers"][0]["load"]["load_rss_bytes"] = 21
        repeat["layers"][0]["execution"]["elapsed_seconds"] = 30.0
        repeat["layers"][0]["execution"]["rss_bytes"] = 31
        repeat["final"]["elapsed_seconds"] = 40.0
        repeat["final"]["rss_bytes"] = 41
        first_path = root / "first.json"
        repeat_path = root / "repeat.json"
        first_path.write_text(json.dumps(first))
        repeat_path.write_text(json.dumps(repeat))
        return first_path, repeat_path

    def test_ignores_measurements_and_preserves_exact_routes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = compare(*self._write_pair(Path(directory)))
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["agreement"]["route_rows"], 2)
        self.assertTrue(result["agreement"]["routes_equal"])
        self.assertEqual(
            result["layers"][0]["sequences"][0]["route"]["expert_ids"],
            [[1, 2], [2, 3]],
        )

    def test_reports_first_route_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_path, repeat_path = self._write_pair(root)
            repeat = json.loads(repeat_path.read_text())
            repeat["layers"][0]["execution"]["sequences"][0]["route"]["expert_ids"][1][
                1
            ] = 4
            repeat_path.write_text(json.dumps(repeat))
            with self.assertRaisesRegex(
                SequenceComparisonError, r"first divergence at layer\[0\]"
            ):
                compare(first_path, repeat_path)


if __name__ == "__main__":
    unittest.main()

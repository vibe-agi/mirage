from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from compare_full_model_references import ComparisonError, compare


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor(sha256: str, sample: list[float]) -> dict[str, object]:
    return {
        "dtype": "torch.bfloat16",
        "finite": True,
        "max": max(sample),
        "min": min(sample),
        "nonzero_count": len(sample),
        "sample": sample,
        "sha256": sha256,
        "shape": [1, len(sample)],
    }


class FullModelReferenceComparisonTest(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path, Path, Path]:
        identity = {
            "runner_sha256": "first-runner",
            "support_sha256": "support",
            "model_root_basename": "snapshot",
            "config_sha256": "config",
            "index_sha256": "index",
            "token_id": 7,
            "max_positions": 128,
            "block_size": 256,
            "cuda_capability": [12, 1],
            "num_hidden_layers": 1,
            "container_image": "image",
            "container_image_id": "image-id",
            "memory_ceiling_bytes": 1024,
        }
        hidden = _tensor("hidden", [1.0, 2.0])
        route = {
            **_tensor("route", [3.0, 5.0]),
            "dtype": "torch.int32",
            "shape": [1, 2],
        }
        cache = {
            "kind": "kda",
            "conv_active": _tensor("conv-active", [1.0]),
            "recurrent_active": _tensor("recurrent-active", [1.0]),
            "conv_null": _tensor("conv-null", [0.0]),
            "recurrent_null": _tensor("recurrent-null", [0.0]),
        }
        load = {
            "kind": "linear_attention",
            "is_moe": True,
            "source_selection": {"tensor_count": 1, "sha256": "sources"},
            "source_tensors_yielded": 1,
            "source_bytes_yielded": 2,
            "loaded_parameter_records": 1,
            "parameter_bytes_before_finalize": 2,
            "parameter_bytes_after_finalize": 2,
            "load_peak_reserved_bytes": 10,
            "load_rss_bytes": 11,
            "load_elapsed_seconds": 1.0,
        }
        execution = {
            "hidden": hidden,
            "residual": None,
            "post": None,
            "comb": None,
            "route": route,
            "cache": cache,
            "peak_reserved_bytes": 12,
            "rss_bytes": 13,
            "elapsed_seconds": 2.0,
        }
        layer = {
            "layer_id": 0,
            "load": load,
            "execution": execution,
            "post_unload_memory": {"reserved_bytes": 3, "rss_bytes": 4},
        }
        first = {
            "schema_version": 1,
            "identity": identity,
            "next_layer": 1,
            "layers": [layer],
        }
        first_path = root / "first.json"
        _write(first_path, first)
        final = {
            "normalized_hidden": _tensor("normalized", [1.0, 2.0]),
            "logits": _tensor("logits", [4.0, 2.0]),
            "greedy_token_id": 0,
            "top10_token_ids": [0, 1],
            "top10_logits": [4.0, 2.0],
            "peak_reserved_bytes": 14,
            "rss_bytes": 15,
        }
        recovered = {
            "schema_version": 1,
            "status": "pass",
            "identity": {
                key: identity[key]
                for key in (
                    "model_root_basename",
                    "config_sha256",
                    "index_sha256",
                    "num_hidden_layers",
                    "container_image",
                    "container_image_id",
                    "memory_ceiling_bytes",
                )
            },
            "source_progress": {
                "sha256": _sha256(first_path),
                "layer_runner_sha256": "first-runner",
                "layers": 1,
                "route_receipts": 1,
            },
            "final_hidden": hidden,
            "final": final,
        }
        recovered_path = root / "recovered.json"
        _write(recovered_path, recovered)
        repeat = copy.deepcopy(first)
        repeat["status"] = "pass"
        repeat["environment"] = {"gpu": "synthetic"}
        repeat["identity"]["runner_sha256"] = "repeat-runner"
        repeat["layers"][0]["load"]["load_elapsed_seconds"] = 9.0
        repeat["layers"][0]["execution"]["elapsed_seconds"] = 8.0
        repeat["layers"][0]["post_unload_memory"]["rss_bytes"] = 20
        repeat["final"] = final
        repeat_path = root / "repeat.json"
        _write(repeat_path, repeat)
        mapped = root / "mapped.sha256"
        jit = root / "jit.sha256"
        mapped.write_text("mapped  file.so\n")
        jit.write_text("jit  kernel.cubin\n")
        return first_path, recovered_path, repeat_path, mapped, jit

    def test_ignores_measurements_but_requires_numerical_equality(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = self._fixture(Path(directory))
            receipt = compare(*paths)
        self.assertEqual(receipt["status"], "pass")
        self.assertTrue(receipt["agreement"]["routes_equal"])
        self.assertEqual(receipt["agreement"]["route_receipts"], 1)

    def test_reports_first_semantic_divergence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self._fixture(root)
            repeat = json.loads(paths[2].read_text())
            repeat["layers"][0]["execution"]["route"]["sha256"] = "changed"
            _write(paths[2], repeat)
            with self.assertRaisesRegex(
                ComparisonError, r"layer\[0\]\.execution\.route"
            ):
                compare(*paths)


if __name__ == "__main__":
    unittest.main()

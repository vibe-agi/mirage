import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from compare_routed_expert_oracle import ComparisonError, compare_reports


def _bf16(values: list[float]) -> bytes:
    result = bytearray()
    for value in values:
        bits = struct.unpack("<I", struct.pack("<f", value))[0]
        result.extend(struct.pack("<H", bits >> 16))
    return bytes(result)


class CompareRoutedExpertOracleTests(unittest.TestCase):
    def _reports(
        self, root: Path, mirage_values: list[float], oracle_values: list[float]
    ) -> tuple[Path, Path]:
        mirage_raw = _bf16(mirage_values)
        oracle_raw = _bf16(oracle_values)
        (root / "mirage.bf16").write_bytes(mirage_raw)
        (root / "oracle.bf16").write_bytes(oracle_raw)
        target = {
            "model_id": "zai-org/GLM-5.3",
            "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
            "config_sha256": "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69",
            "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
        }
        route_ids = list(range(8))
        route_weights = [
            0.25,
            0.1875,
            0.15625,
            0.125,
            0.09375,
            0.078125,
            0.0625,
            0.046875,
        ]
        fixture = {
            "generator_id": "affine-mod257-qdiv64-bf16-v1",
            "layer_id": 3,
            "hidden_sha256": "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa",
            "route_ids_sha256": "ff1f6ee5d67458cfac950f62e93042e21fcb867e2234dcc8721801231064ad40",
            "route_weights_sha256": "581a97dad2b12cd494aba9dd4309a88770bd462d43ae930bbcaa3b809560d2b2",
            "route_ids": route_ids,
            "route_weights": route_weights,
        }
        mirage = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-fixed-routed-expert-result",
            "status": "completed-not-compared",
            "target": target,
            "fixed_input": {
                "generator_id": fixture["generator_id"],
                "hidden": {"sha256": fixture["hidden_sha256"]},
                "route_ids": {
                    "sha256": fixture["route_ids_sha256"],
                    "values": route_ids,
                },
                "route_weights": {
                    "sha256": fixture["route_weights_sha256"],
                    "values": route_weights,
                },
            },
            "invocation": {"layer_id": 3},
            "evidence_gate": {
                "name": "bounded-eight-distinct-experts",
                "weak": False,
                "distinct_block_count": 8,
            },
            "package": {
                "index_sha256": "d" * 64,
                "pack_sha256": "e" * 64,
                "pack_bytes": 304_349_184,
                "kernel_id": "glm_moe_dsa.fp8_routed_expert.v1",
                "quantization_id": "glm-moe-dsa-fp8-block128-e8m0-v1",
                "target_sm": "sm_121",
            },
            "plugin": {
                "abi_version": 1,
                "plugin_id": "mirage.glm_moe_dsa.reference_routed_expert.v1",
                "implementation": "scalar-cuda-correctness-reference",
                "online_python": False,
                "online_pytorch": False,
                "online_vllm_runtime": False,
                "online_repack": False,
                "online_jit": False,
                "launch_time_cuda_malloc": False,
            },
            "hardware": {"compute_capability": [12, 1]},
            "output": {
                "dtype": "BF16",
                "shape": [1, len(mirage_values)],
                "bytes": len(mirage_raw),
                "sha256": hashlib.sha256(mirage_raw).hexdigest(),
                "raw_file": "mirage.bf16",
            },
        }
        oracle = {
            "schema_version": 1,
            "kind": "glm-moe-dsa-fixed-routed-expert-upstream-oracle",
            "status": "pass",
            "target": target,
            "fixture": fixture,
            "package_verification": {
                "index_sha256": "d" * 64,
                "pack_sha256": "e" * 64,
                "pack_bytes": 304_349_184,
                "block_count": 8,
                "all_blocks_byte_equal": True,
            },
            "reference": {
                "container_image": "ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3",
                "container_image_id": "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa",
                "vllm_revision": "487ecf187d3dfe74d2cf6119a92881dba403c219",
                "cuda_capability": [12, 1],
            },
            "output": {
                "dtype": "BF16",
                "shape": [1, len(oracle_values)],
                "bytes": len(oracle_raw),
                "sha256": hashlib.sha256(oracle_raw).hexdigest(),
                "raw_file": "oracle.bf16",
            },
        }
        mirage_path = root / "mirage.json"
        oracle_path = root / "oracle.json"
        mirage_path.write_text(json.dumps(mirage))
        oracle["reference"]["harness_report_sha256"] = hashlib.sha256(
            mirage_path.read_bytes()
        ).hexdigest()
        oracle_path.write_text(json.dumps(oracle))
        return mirage_path, oracle_path

    def test_identical_outputs_pass(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            values = [1.0, -2.0, 0.5] + [0.0] * 6_141
            first, second = self._reports(Path(raw), values, values)
            result = compare_reports(first, second)
            metrics = cast(dict[str, Any], result["metrics"])
            self.assertEqual(result["status"], "pass")
            self.assertEqual(metrics["normalized_rmse"], 0.0)
            self.assertTrue(metrics["bitwise_equal"])

    def test_large_numerical_error_fails(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            first_values = [1.0, 2.0, 3.0] + [0.0] * 6_141
            second_values = [-1.0, -2.0, -3.0] + [0.0] * 6_141
            first, second = self._reports(Path(raw), first_values, second_values)
            result = compare_reports(first, second)
            metrics = cast(dict[str, Any], result["metrics"])
            self.assertEqual(result["status"], "fail")
            self.assertLess(metrics["cosine_similarity"], 0.9999)

    def test_path_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            values = [1.0] + [0.0] * 6_143
            first, second = self._reports(Path(raw), values, values)
            report = json.loads(first.read_text())
            report["output"]["raw_file"] = "../outside.bf16"
            first.write_text(json.dumps(report))
            with self.assertRaises(ComparisonError):
                compare_reports(first, second)

    def test_package_identity_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            values = [1.0] + [0.0] * 6_143
            first, second = self._reports(Path(raw), values, values)
            report = json.loads(second.read_text())
            report["package_verification"]["pack_sha256"] = "f" * 64
            second.write_text(json.dumps(report))
            with self.assertRaises(ComparisonError):
                compare_reports(first, second)

    def test_unpinned_reference_or_changed_harness_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            values = [1.0] + [0.0] * 6_143
            first, second = self._reports(Path(raw), values, values)
            report = json.loads(second.read_text())
            report["reference"]["vllm_revision"] = "0" * 40
            second.write_text(json.dumps(report))
            with self.assertRaises(ComparisonError):
                compare_reports(first, second)

            first, second = self._reports(Path(raw), values, values)
            report = json.loads(first.read_text())
            report["hardware"]["compute_capability"] = [9, 0]
            first.write_text(json.dumps(report))
            with self.assertRaises(ComparisonError):
                compare_reports(first, second)


if __name__ == "__main__":
    unittest.main()

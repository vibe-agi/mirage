import copy
import hashlib
import struct
import unittest
from typing import Any

from fixed_routed_expert_oracle import (
    OracleError,
    _validate_package_metadata,
    _validate_source_provenance,
    validate_harness_report,
)


class FixedRoutedExpertOracleTests(unittest.TestCase):
    def _report(self) -> dict[str, Any]:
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
        return {
            "schema_version": 1,
            "kind": "glm-moe-dsa-fixed-routed-expert-result",
            "status": "completed-not-compared",
            "target": {
                "model_id": "zai-org/GLM-5.3",
                "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
                "config_sha256": "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69",
                "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
            },
            "evidence_gate": {
                "name": "bounded-eight-distinct-experts",
                "weak": False,
                "distinct_block_count": 8,
                "p4_numerical_candidate": True,
                "official_top8_router_closure": False,
            },
            "package": {
                "index_sha256": "a" * 64,
                "pack_sha256": "b" * 64,
                "pack_bytes": 304_349_184,
                "kernel_id": "glm_moe_dsa.fp8_routed_expert.v1",
                "quantization_id": "glm-moe-dsa-fp8-block128-e8m0-v1",
                "target_sm": "sm_121",
            },
            "fixed_input": {
                "generator_id": "affine-mod257-qdiv64-bf16-v1",
                "byte_order": "little",
                "hidden": {
                    "dtype": "BF16",
                    "shape": [1, 6144],
                    "bytes": 12288,
                    "sha256": "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa",
                    "raw_file": "result.input.bf16",
                },
                "route_ids": {
                    "dtype": "I32",
                    "shape": [1, 8],
                    "values": route_ids,
                    "sha256": hashlib.sha256(
                        struct.pack("<8i", *route_ids)
                    ).hexdigest(),
                },
                "route_weights": {
                    "dtype": "F32",
                    "shape": [1, 8],
                    "values": route_weights,
                    "sha256": hashlib.sha256(
                        struct.pack("<8f", *route_weights)
                    ).hexdigest(),
                },
            },
            "routes": [
                {
                    "route_index": index,
                    "route_expert_id": index,
                    "source_expert_id": index,
                    "source_block_sha256": f"{index:x}" * 64,
                    "pack_offset": index * 38_043_648,
                    "block_bytes": 38_043_648,
                    "unique_block_index": index,
                    "aliased": False,
                }
                for index in range(8)
            ],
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
            "execution": {
                "tokens": 1,
                "route_count": 8,
                "workspace_bytes": 12_582_912,
                "workspace_preallocated": True,
                "blocks_materialized_before_launch": True,
                "launch_milliseconds": 1.0,
                "free_bytes_before_launch": 1_000_000,
                "free_bytes_after_launch": 999_000,
            },
            "hardware": {
                "cuda_device": "NVIDIA GB10",
                "compute_capability": [12, 1],
                "cuda_driver_version": 13_000,
                "cuda_runtime_version": 13_000,
                "total_device_bytes": 128_000_000_000,
            },
            "invocation": {
                "layer_id": 3,
                "weak_alias_requested": False,
            },
        }

    def _package(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "package_kind": "mirage-expert-execution-package",
            "scope": "routed-experts",
            "compiler_id": "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1",
            "model_id": "zai-org/GLM-5.3",
            "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
            "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
            "source_manifest_sha256": "c" * 64,
            "config_sha256": "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69",
            "owner": "fixture",
            "target_sm": "sm_121",
            "kernel_id": "glm_moe_dsa.fp8_routed_expert.v1",
            "kernel_plugin_abi": 1,
            "quantization_id": "glm-moe-dsa-fp8-block128-e8m0-v1",
            "quantization": {"method": "fp8"},
            "workspace": {
                "max_tokens": 1,
                "layout_id": "deepgemm-dynamic-fp8-group128-v1",
                "bytes_per_token": 20_480,
            },
            "alignment": 4_096,
            "pack_gap_bytes": 0,
            "arena_slot_bytes": 38_043_648,
            "data_bytes": 304_349_184,
            "padding_bytes": 0,
            "pack_bytes": 304_349_184,
            "pack_sha256": "b" * 64,
            "blocks": [{} for _ in range(8)],
        }

    def test_accepts_only_honest_strong_fixed_fixture(self) -> None:
        fixture = validate_harness_report(self._report())
        self.assertEqual(fixture.layer_expert_ids, tuple(range(8)))
        self.assertEqual(sum(fixture.route_weights), 1.0)
        self.assertEqual(fixture.input_raw_file, "result.input.bf16")

    def test_independent_hidden_generator_is_frozen(self) -> None:
        from fixed_routed_expert_oracle import fixed_hidden_bytes

        payload = fixed_hidden_bytes()
        self.assertEqual(len(payload), 12_288)
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa",
        )

    def test_rejects_weak_alias_as_upstream_top8_oracle(self) -> None:
        report = self._report()
        report["evidence_gate"]["name"] = "weak-single-block-alias"
        report["evidence_gate"]["weak"] = True
        report["evidence_gate"]["distinct_block_count"] = 1
        report["evidence_gate"]["p4_numerical_candidate"] = False
        with self.assertRaises(OracleError):
            validate_harness_report(report)

    def test_rejects_changed_route_weight_bytes(self) -> None:
        report = copy.deepcopy(self._report())
        report["fixed_input"]["route_weights"]["values"][0] = 0.5
        with self.assertRaises(OracleError):
            validate_harness_report(report)

    def test_rejects_route_to_different_source_block(self) -> None:
        report = copy.deepcopy(self._report())
        report["routes"][7]["source_expert_id"] = 0
        report["routes"][7]["aliased"] = True
        with self.assertRaises(OracleError):
            validate_harness_report(report)

    def test_rejects_untrusted_plugin_or_hardware_receipt(self) -> None:
        for path, value in (
            (("plugin", "online_jit"), True),
            (("plugin", "plugin_id"), "other"),
            (("hardware", "compute_capability"), [9, 0]),
            (("execution", "workspace_preallocated"), False),
        ):
            report = copy.deepcopy(self._report())
            report[path[0]][path[1]] = value
            with self.subTest(path=path), self.assertRaises(OracleError):
                validate_harness_report(report)

    def test_package_metadata_closes_compiler_quantization_and_workspace(self) -> None:
        fixture = validate_harness_report(self._report())
        self.assertEqual(len(_validate_package_metadata(self._package(), fixture)), 8)

        for mutation in (
            lambda package: package.__setitem__("compiler_id", "other"),
            lambda package: package["quantization"].__setitem__("method", "int8"),
            lambda package: package["workspace"].__setitem__("max_tokens", 2),
        ):
            package = self._package()
            mutation(package)
            with self.subTest(package=package), self.assertRaises(OracleError):
                _validate_package_metadata(package, fixture)

    def test_tensor_source_provenance_must_be_nonempty_objects(self) -> None:
        _validate_source_provenance([{"tensor": "source"}], "operand")
        for sources in (None, [], ["source"]):
            with self.subTest(sources=sources), self.assertRaises(OracleError):
                _validate_source_provenance(sources, "operand")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import importlib.util
import unittest
from pathlib import Path
from typing import Any

_MODULE_PATH = Path(__file__).with_name("fixed_routed_m1_oracle.py")
_SPEC = importlib.util.spec_from_file_location("fixed_routed_m1_oracle", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
oracle = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(oracle)


def package_fixture() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts",
        "compiler_id": "mirage-glm-moe-dsa-fp8-deepgemm-compiler-v1",
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "target_sm": "sm_121",
        "kernel_id": "glm_moe_dsa.fp8_routed_expert.v1",
        "kernel_plugin_abi": 1,
        "quantization_id": "glm-moe-dsa-fp8-block128-e8m0-v1",
        "alignment": 4_096,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": 38_043_648,
        "data_bytes": 304_349_184,
        "padding_bytes": 0,
        "pack_bytes": 304_349_184,
        "pack_sha256": "a" * 64,
        "blocks": [
            {
                "layer_id": 3,
                "expert_id": expert,
                "pack_offset": expert * 38_043_648,
                "useful_bytes": 38_043_648,
                "stored_bytes": 38_043_648,
                "padding_bytes": 0,
                "sha256": f"{expert:064x}",
            }
            for expert in range(8)
        ],
    }


class FixedRoutedM1OracleTests(unittest.TestCase):
    def test_fixed_input_identity(self) -> None:
        payload = oracle.fixed_input_bytes()
        self.assertEqual(len(payload), 12_288)
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "7ed931f082f900d554d69bfc4e296729e16af9a68b65d3f3f519bea92cb109aa",
        )

    def test_accepts_only_exact_eight_block_package(self) -> None:
        fixture = package_fixture()
        ranges = oracle.validate_package_metadata(fixture, 304_349_184)
        self.assertEqual(ranges[0], (0, "0" * 64))
        self.assertEqual(ranges[-1], (7 * 38_043_648, f"{7:064x}"))

        for mutation in (
            lambda value: value.__setitem__("revision", "moving"),
            lambda value: value.__setitem__("target_sm", "sm_120"),
            lambda value: value["blocks"][3].__setitem__("expert_id", 9),
            lambda value: value["blocks"][5].__setitem__("pack_offset", 0),
        ):
            with self.subTest(mutation=mutation):
                changed = package_fixture()
                mutation(changed)
                with self.assertRaises(oracle.OracleError):
                    oracle.validate_package_metadata(changed, 304_349_184)

    def test_rejects_observed_pack_size_and_non_digest(self) -> None:
        with self.assertRaises(oracle.OracleError):
            oracle.validate_package_metadata(package_fixture(), 304_349_183)
        changed = package_fixture()
        changed["pack_sha256"] = "not-a-digest"
        with self.assertRaises(oracle.OracleError):
            oracle.validate_package_metadata(changed, 304_349_184)


if __name__ == "__main__":
    unittest.main()

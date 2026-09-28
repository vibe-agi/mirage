"""Offline artifact-consumer negatives, not CUDA numerical evidence."""

import copy
import unittest

import verify_native_probe as gate


class DenseBuildAdmissionTests(unittest.TestCase):
    def test_changed_compiler_source_or_layout_is_rejected(self):
        expected = {
            "module": "activation",
            "source_sha256": "1" * 64,
            "measurement_sha256": "2" * 64,
            "entry_symbols": ["activation"],
            "header_override": None,
            "base_header_inventory_sha256": None,
            "effective_header_inventory_sha256": None,
        }
        cubin = b"synthetic artifact, not CUDA"
        record = {
            **expected,
            "schema_version": 1,
            "kind": "dense-ffn-native-module-build",
            "compiler_version": "13.0.88",
            "compiler_sha256": gate.NVCC_SHA,
            "cubin_sha256": gate.sha(cubin),
            "cubin_bytes": len(cubin),
            "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
            "attester_sha256": gate.ATTESTER_SHA,
            "aot_helper_sha256": gate.AOT_SHA,
            "numerical_acceptance": False,
            "compiler_command_observed": False,
            "build_seed": None,
        }
        gate.validate_module_record(record, expected, cubin)
        for key, value in (
            ("source_sha256", "0" * 64),
            ("entry_symbols", ["wrong"]),
            ("compiler_sha256", "0" * 64),
            ("attester_sha256", "0" * 64),
            ("aot_helper_sha256", "0" * 64),
            ("header_override", {}),
            ("base_header_inventory_sha256", "0" * 64),
            ("effective_header_inventory_sha256", "0" * 64),
            ("binary", {"elf_arch": "sm_121", "embedded_ptx": False}),
            ("numerical_acceptance", True),
            ("build_seed", "unexpected"),
            ("cubin_bytes", True),
            ("unknown_approval", True),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(record)
                changed[key] = value
                with self.assertRaises(ValueError):
                    gate.validate_module_record(changed, expected, cubin)
        with self.assertRaises(ValueError):
            gate.validate_module_record(record, expected, cubin + b"corrupt")


if __name__ == "__main__":
    unittest.main()

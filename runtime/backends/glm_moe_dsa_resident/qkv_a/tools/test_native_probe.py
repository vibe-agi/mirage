import json
import struct
import tempfile
import unittest
from pathlib import Path

import verify_native_probe as verifier
from verify_native_probe import check_result


class QkvNativeComparisonTest(unittest.TestCase):
    def test_missing_build_proof_cannot_be_accepted_as_native_evidence(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaises((OSError, ValueError, RuntimeError)),
        ):
            verifier.check_build_artifacts(Path(directory))

    def test_native_evidence_binds_cubin_and_exact_override_provenance(self):
        # Synthetic external build protocol, not a GPU/ELF Oracle. Source and
        # override policy are the actual pinned files used by this verifier.
        import sys
        sys.path.insert(0, str(verifier.build._ROOT.parent / "tools"))
        import sm120_stage_release_override as correction

        measured = json.loads(verifier.build._MEASUREMENT.read_bytes())
        accepted_m2 = json.loads(verifier.build._M2_ACCEPTANCE.read_bytes())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for tokens in (1, 2):
                for kind in ("gemm", "reduce", "quant"):
                    source_tokens = 1 if kind == "reduce" else tokens
                    artifact = kind if source_tokens == 1 else f"{kind}_m2"
                    cubin = b"synthetic-build-protocol-" + artifact.encode()
                    (root / f"qkv_a_{artifact}.cubin").write_bytes(cubin)
                    if kind == "quant" and source_tokens == 1:
                        source = verifier.build._ROOT.parent / "cuda/shared_m1_glue.cu"
                        source_sha = verifier.build._QUANT_SOURCE_SHA256
                        symbols = list(verifier.build._QUANT_SYMBOLS)
                    elif kind == "quant":
                        source = verifier.build._ROOT / "cuda/quant_m2.cu"
                        source_sha = verifier.build._M2_QUANT_SOURCE_SHA256
                        symbols = list(verifier.build._M2_QUANT_SYMBOLS)
                    elif kind == "gemm" and source_tokens == 2:
                        source = verifier.build._ROOT / "cuda/gemm_m2.cu"
                        source_sha = accepted_m2["generated"]["gemm_source_sha256"]
                        symbols = [accepted_m2["generated"]["gemm_entry_symbol"]]
                    else:
                        source = verifier.build._ROOT / "cuda" / f"{kind}_m1.cu"
                        kernel = measured["jit_artifacts"][0 if kind == "gemm" else 1]
                        source_sha = kernel["source"]["sha256"]
                        symbols = kernel["entry_symbols"]
                    row = {
                        "schema_version": 1, "kind": "qkv-a-private-module-build", "module": kind,
                        "tokens": source_tokens,
                        "measurement_sha256": verifier._MEASUREMENT_SHA256 if source_tokens == 1
                        else verifier.build._M2_ACCEPTANCE_SHA256,
                        "header_inventory_measurement_sha256": verifier._MEASUREMENT_SHA256
                        if kind != "quant" else None,
                        "source_sha256": source_sha,
                        "cubin_sha256": verifier.digest(cubin), "cubin_bytes": len(cubin),
                        "compiler_version": "13.0.88", "compiler_sha256": "a" * 64,
                        "entry_symbols": symbols,
                        "binary": {"elf_arch": "sm_120", "embedded_ptx": False},
                        "cutlass": None if kind == "quant" else {
                            "revision": verifier.build._CUTLASS_REVISION,
                            "header_files": 802,
                            "headers_sha256": verifier.build._CUTLASS_HEADERS_SHA256,
                        },
                        "compiler_command_observed_by_attester": False,
                        "build_policy": None if kind != "gemm" else {
                            "added_nvcc_flag": "--frandom-seed=" + (
                                "0x044b371" if source_tokens == 1 else "0xcd5ff8a"
                            ),
                            "resolved_source_path": str(source.resolve()),
                            "same_resolved_source_path_required_for_repeated_builds": True,
                            "compiler_command_observed_by_attester": False,
                            "original_measurement_cubin_byte_identity_required": False,
                            "original_oracle_changed": False,
                        },
                        "helper_source_sha256": verifier.digest(Path(verifier.build.aot.__file__).read_bytes()),
                        "attester_source_sha256": verifier.digest(Path(verifier.build.__file__).read_bytes()),
                        "base_header_hashes_sha256": None if kind == "quant" else verifier._BASE_HEADERS_SHA256,
                        "native_header_hashes_sha256": None if kind == "quant" else (
                            verifier._CORRECTED_HEADERS_SHA256 if kind == "gemm" else verifier._BASE_HEADERS_SHA256),
                        "header_override": correction.expected_provenance() if kind == "gemm" else None,
                        "numerical_acceptance": False,
                    }
                    if source_tokens == 1:
                        # Existing M1 receipts predate these additive attester fields.
                        row.pop("tokens")
                        row.pop("header_inventory_measurement_sha256")
                    (root / f"qkv_a_{artifact}_build.json").write_text(json.dumps(row))
            accepted = verifier.check_build_artifacts(root)
            self.assertEqual(set(accepted), {"gemm", "reduce", "quant"})
            accepted_m2_builds = verifier.check_build_artifacts(root, 2)
            self.assertEqual(
                {
                    kind: row["attestation"].get("tokens", 1)
                    for kind, row in accepted_m2_builds.items()
                },
                {"gemm": 2, "reduce": 1, "quant": 2},
            )
            m2_path = root / "qkv_a_gemm_m2_build.json"
            m2_original = m2_path.read_bytes()
            changed = json.loads(m2_original)
            changed["header_override"] = None
            changed["native_header_hashes_sha256"] = verifier._BASE_HEADERS_SHA256
            m2_path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                verifier.check_build_artifacts(root, 2)
            m2_path.write_bytes(m2_original)
            path = root / "qkv_a_gemm_build.json"
            original = path.read_bytes()
            for field, value in (
                ("cutlass", None),
                ("compiler_command_observed_by_attester", True),
                ("schema_version", True),
                ("compiler_sha256", 10**63),
                ("build_policy", None),
                ("cubin_sha256", "0" * 64),
                ("native_header_hashes_sha256", verifier._BASE_HEADERS_SHA256),
                ("base_header_hashes_sha256", verifier._CORRECTED_HEADERS_SHA256),
                ("header_override", {"claimed_patch": "unproven"}),
            ):
                changed = json.loads(original)
                changed[field] = value
                path.write_text(json.dumps(changed))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    verifier.check_build_artifacts(root)
            path.write_bytes(original)
            (root / "qkv_a_quant.cubin").write_bytes(b"changed after build admission")
            verifier.check_build_artifacts(root, 2)
            with self.assertRaises(ValueError):
                verifier.check_build_artifacts(root)

    def test_whole_physical_results_and_finite_partials(self):
        expected = {
            "input_fp8": bytes(6144),
            "input_scale": bytes(192),
            "qkv_output": bytes(5248),
        }
        result = bytearray([0xA5] * 38016)
        for offset, payload in (
            (0, expected["input_fp8"]),
            (6144, expected["input_scale"]),
            (6400, expected["qkv_output"]),
            (11776, bytes(20992)),
            (32768, expected["qkv_output"]),
        ):
            result[offset : offset + len(payload)] = payload
        self.assertEqual(
            check_result(bytes(result), expected)["combined_bf16_exact_elements"], 2624
        )
        for offset in (0, 6335, 6400, 32768):
            changed = result.copy()
            changed[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                check_result(bytes(changed), expected)
        changed = result.copy()
        changed[11776:11780] = struct.pack("<f", float("nan"))
        with self.assertRaises(ValueError):
            check_result(bytes(changed), expected)
        # Failure-only first/current pairs must never pass as one native result.
        for changed in (result[:-1], result + b"\0", result + result):
            with self.assertRaises(ValueError):
                check_result(bytes(changed), expected)

    def test_physical_padding_is_not_ignored(self):
        expected = {
            "input_fp8": bytes(6144),
            "input_scale": bytes(192),
            "qkv_output": bytes(5248),
        }
        result = bytearray(38016)
        result[6336:6400] = b"\xa5" * 64
        result[11648:11776] = b"\xa5" * 128
        check_result(bytes(result), expected)
        for offset in (6336, 6399, 11648, 11775):
            changed = result.copy()
            changed[offset] = 0
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                check_result(bytes(changed), expected)

    def test_m2_pitched_outputs_and_full_workspace_are_checked(self):
        row0 = b"\x11" * 4096 + b"\x12" * 1024 + b"\x13" * 128
        row1 = b"\x21" * 4096 + b"\x22" * 1024 + b"\x23" * 128
        expected = {
            "input_fp8": bytes(12288),
            "input_scale": bytes(192),
            "qkv_output": row0 + row1,
            "split_k_partials": bytes(41984),
        }
        split = (
            b"\x11" * 4096 + b"\x21" * 4096
            + b"\x12" * 1024 + b"\x22" * 1024
            + b"\x13" * 128 + b"\x23" * 128
        )
        raw = bytearray([0xA5] * 75520)
        for offset, payload in (
            (0, expected["input_fp8"]),
            (12288, expected["input_scale"]),
            (12544, expected["qkv_output"]),
            (23040, expected["split_k_partials"]),
            (65024, split),
        ):
            raw[offset : offset + len(payload)] = payload
        checked = check_result(bytes(raw), expected, 2)
        self.assertEqual(checked["combined_bf16_exact_elements"], 5248)
        self.assertEqual(checked["split_output_exact_elements"], [4096, 1024, 128])
        with self.assertRaises(ValueError):
            check_result(bytes(raw), expected, 3)
        for offset in (0, 12288, 12480, 12544, 23040, 65024):
            changed = raw.copy()
            changed[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                check_result(bytes(changed), expected, 2)
        changed = raw.copy()
        changed[23040:23044] = struct.pack("<f", float("nan"))
        with self.assertRaises(ValueError):
            check_result(bytes(changed), expected, 2)
        for changed in (raw[:-1], raw + b"\0", raw + raw):
            with self.assertRaises(ValueError):
                check_result(bytes(changed), expected, 2)

    def test_independent_split_k_oracle_cannot_be_skipped(self):
        expected = {
            "input_fp8": bytes(6144),
            "input_scale": bytes(192),
            "qkv_output": bytes(5248),
            "split_k_partials": bytes(20992),
        }
        raw = bytearray(38016)
        raw[6336:6400] = b"\xa5" * 64
        raw[11648:11776] = b"\xa5" * 128
        self.assertTrue(
            check_result(bytes(raw), expected)["split_k_partials_independent_oracle"]
        )
        raw[11776:11780] = struct.pack("<f", 1.0)
        with self.assertRaises(ValueError):
            check_result(bytes(raw), expected)


if __name__ == "__main__":
    unittest.main()

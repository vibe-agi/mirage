"""Host contract fixtures only; no fixture here is official numerical evidence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import oracle


class NormOracleTest(unittest.TestCase):
    def invoke(self, *arguments: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(Path(oracle.__file__)), *map(str, arguments)],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )

    def test_missing_receipt_is_rejected_without_cuda_or_output_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.invoke(
                "compare",
                "--oracle",
                root,
                "--oracle-sha256",
                "0" * 64,
                "--candidate",
                root / "candidate",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("receipt", result.stderr)
            self.assertEqual(list(root.iterdir()), [])

    def fixture(self, root: Path) -> tuple[Path, Path, str]:
        """Literal BF16 data tests the comparison protocol, not RMSNorm math."""
        expected = root / "oracle"
        candidate = root / "candidate"
        expected.mkdir()
        candidate.mkdir()
        artifacts = {}
        for role, shape in oracle.ARTIFACT_SHAPES.items():
            # Distinct input rows make stale first-token residual observable.
            payload = (
                bytes.fromhex(
                    "0040"
                    if role in ("embedding_token43", "first_init_token43.residual")
                    else "803f"
                )
                * 6144
            )
            name = role + ".bf16.bin"
            (expected / name).write_bytes(payload)
            artifacts[role] = {
                "file": name,
                "dtype": "bf16",
                "shape": list(shape),
                "element_strides": [1] if len(shape) == 1 else [6144, 1],
                "bytes": 12288,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        for name in oracle.CANDIDATE_FILES:
            (candidate / name).write_bytes((expected / name).read_bytes())
        receipt = {
            "schema_version": 1,
            "kind": oracle.KIND,
            "scope": oracle.SCOPE,
            "target": dict(oracle.TARGET),
            "semantics": dict(oracle.SEMANTICS),
            "reference": {
                **oracle.REFERENCE,
                "ir_enable_torch_wrap": False,
                "native_library_loaded_path": "/reference/site-packages/"
                + oracle.NATIVE_LIBRARY["path"],
                "callables": {
                    name: {
                        "source_file": path,
                        "source_file_sha256": oracle.SOURCE_HASHES[path],
                        "function_source_sha256": "0" * 64,
                    }
                    for name, path in oracle.CALLABLE_FILES.items()
                },
            },
            "cases": list(oracle.CASES),
            "artifacts": artifacts,
            "sources": {
                role: {
                    "tensor_name": name,
                    "shard": "model-00001-of-00050.safetensors",
                    "row": token,
                    "raw_sha256": artifacts[role]["sha256"],
                }
                for role, name, token in (
                    ("embedding_token42", "model.embed_tokens.weight", 42),
                    ("embedding_token43", "model.embed_tokens.weight", 43),
                    *(
                        (role, name, None)
                        for role, name in oracle.GAMMA_SOURCES.items()
                    ),
                )
            },
            "capture_passes": 2,
            "bitwise_repeatable": True,
            "capture_sha256": oracle.freezer.canonical_sha256(artifacts),
            "capture_tool_sha256": "0" * 64,
            "capture_helpers_sha256": {
                name: "0" * 64 for name in oracle.CAPTURE_HELPERS
            },
            "memory_samples_not_uma_budget_proof": [
                {
                    "pass": i,
                    "rss_bytes": 0,
                    "cuda_peak_allocated_bytes": 0,
                    "cuda_peak_reserved_bytes": 0,
                }
                for i in range(2)
            ],
        }
        (expected / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
        return expected, candidate, oracle.freezer.canonical_sha256(receipt)

    def test_compare_authenticates_eight_cases_and_fourteen_candidate_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, candidate, digest = self.fixture(Path(directory))
            result = self.invoke(
                "compare",
                "--oracle",
                expected,
                "--oracle-sha256",
                digest,
                "--candidate",
                candidate,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertIs(report["passed"], True)
            self.assertEqual(report["compared_artifacts"], 14)
            self.assertEqual(len(report["cases"]), 8)
            self.assertTrue(
                all(row["output"]["exact_elements"] == 6144 for row in report["cases"])
            )

    def test_rebound_receipt_cannot_claim_native_provider_without_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, candidate, _ = self.fixture(Path(directory))
            path = expected / "receipt.json"
            receipt = json.loads(path.read_text())
            receipt["reference"] = {"actual_provider": "native"}
            path.write_text(json.dumps(receipt))
            result = self.invoke(
                "compare",
                "--oracle",
                expected,
                "--candidate",
                candidate,
                "--oracle-sha256",
                oracle.freezer.canonical_sha256(receipt),
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("reference", result.stderr)

    def test_first_init_rejects_stale_previous_token_residual_even_when_rehashed(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, _, _ = self.fixture(Path(directory))
            path = expected / "receipt.json"
            receipt = json.loads(path.read_text())
            row = receipt["artifacts"]["first_init_token43.residual"]
            stale = (expected / "embedding_token42.bf16.bin").read_bytes()
            (expected / row["file"]).write_bytes(stale)
            row["sha256"] = hashlib.sha256(stale).hexdigest()
            receipt["capture_sha256"] = oracle.freezer.canonical_sha256(
                receipt["artifacts"]
            )
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(oracle.NormOracleError, "initial residual"):
                oracle.verify(expected, oracle.freezer.canonical_sha256(receipt))

    def test_two_initializations_call_plain_native_and_add_cases_call_fused(self):
        calls = []

        def norm(value):
            calls.append(("plain", value))
            return "native-normalized-" + value

        def fused(value, residual, module):
            self.assertIs(module, norm)
            calls.append(("fused", value, residual))
            return "native-fused-output", "native-fused-residual"

        residual = "stale"
        for token in ("token42", "token43"):
            output, residual = oracle.run_native_case(
                "first_init", token, residual, norm, fused
            )
            self.assertEqual(output, "native-normalized-" + token)
            self.assertEqual(residual, token)
        for operation in ("input_residual", "post_attention", "final_norm"):
            self.assertEqual(
                oracle.run_native_case(operation, "x", "r", norm, fused),
                ("native-fused-output", "native-fused-residual"),
            )
        self.assertEqual(calls[:2], [("plain", "token42"), ("plain", "token43")])
        self.assertEqual(calls[2:], [("fused", "x", "r")] * 3)
        with self.assertRaisesRegex(oracle.NormOracleError, "operation"):
            oracle.run_native_case("unknown", "x", "r", norm, fused)

    def test_actual_dispatch_is_observed_and_fallback_never_executes(self):
        class ExternalOp:
            def __init__(self, provider):
                self.provider = provider

            def dispatch(self, *_args):
                return SimpleNamespace(provider=self.provider)

        for provider in ("vllm_c", "native"):
            with self.subTest(provider=provider):
                op = ExternalOp(provider)
                original = op.dispatch
                executed = []

                def norm(value, op=op, executed=executed):
                    op.dispatch(value)
                    executed.append(value)
                    return "output"

                if provider == "vllm_c":
                    self.assertEqual(
                        oracle.capture_native_case(
                            "first_init", "x", "r", norm, None, op, False
                        ),
                        ("output", "x", "vllm_c"),
                    )
                    self.assertEqual(executed, ["x"])
                else:
                    with self.assertRaisesRegex(oracle.NormOracleError, "provider"):
                        oracle.capture_native_case(
                            "first_init", "x", "r", norm, None, op, False
                        )
                    self.assertEqual(executed, [])
                self.assertEqual(op.dispatch, original)
        with self.assertRaisesRegex(oracle.NormOracleError, "batch_invariant"):
            oracle.capture_native_case("first_init", "x", "r", None, None, None, True)

    def test_capture_rejects_existing_output_before_loading_native_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            (output / "keep").write_bytes(b"existing evidence")
            result = self.invoke(
                "capture",
                "--model-root",
                "/missing-model",
                "--vllm-source",
                "/missing-source",
                "--output",
                output,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(
                {p.name: p.read_bytes() for p in output.iterdir()},
                {"keep": b"existing evidence"},
            )

    def test_receipt_rejects_unrecognized_status_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, _, _ = self.fixture(Path(directory))
            path = expected / "receipt.json"
            receipt = json.loads(path.read_text())
            receipt["full_layer_passed"] = True
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(oracle.freezer.BridgeFixtureError, "receipt"):
                oracle.verify(expected, oracle.freezer.canonical_sha256(receipt))

    def test_receipt_distinguishes_pinned_source_from_reviewed_installed_patch(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, candidate, _ = self.fixture(Path(directory))
            path = expected / "receipt.json"
            receipt = json.loads(path.read_text())
            installed = {
                name: digest
                for name, digest in oracle.SOURCE_HASHES.items()
                if name.startswith("vllm/")
            }
            installed["vllm/platforms/cuda.py"] = (
                "654e62487ecc059feefe204897012622ec4ea85907775d37b9dde5fec47e3e7e"
            )
            receipt["reference"]["installed_source_files"] = installed
            path.write_text(json.dumps(receipt))
            report = oracle.compare(
                expected, oracle.freezer.canonical_sha256(receipt), candidate
            )
            self.assertTrue(report["passed"])
            self.assertEqual(
                receipt["reference"]["source_files"]["vllm/platforms/cuda.py"],
                "3e8e250f07800c418d6ec88e5161938b44accd0c819fa15f70c5454b62ad7815",
            )

    def test_installed_extension_rejects_unknown_patch_or_widened_scope(self):
        mutations = (
            lambda r: r["installed_source_files"].update(
                {"vllm/platforms/cuda.py": "0" * 64}
            ),
            lambda r: r["installed_source_files"].update(
                {"vllm/kernels/vllm_c.py": "0" * 64}
            ),
            lambda r: r["source_files"].update(
                {
                    "vllm/platforms/cuda.py": r["installed_source_files"][
                        "vllm/platforms/cuda.py"
                    ]
                }
            ),
            lambda r: r.pop("installed_source_review"),
            lambda r: r["installed_source_review"].update(scope="full-layer approved"),
            lambda r: r["installed_source_review"].update(reason="unreviewed patch"),
            lambda r: r["ir_priority_function"].update(
                installed_function_sha256="0" * 64
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as directory:
                expected, _, _ = self.fixture(Path(directory))
                path = expected / "receipt.json"
                receipt = json.loads(path.read_text())
                mutate(receipt["reference"])
                path.write_text(json.dumps(receipt))
                with self.assertRaises((ValueError, oracle.freezer.BridgeFixtureError)):
                    oracle.verify(expected, oracle.freezer.canonical_sha256(receipt))

    def test_rebound_semantic_and_provenance_mutations_fail_closed(self):
        mutations = (
            lambda r: r["semantics"].update(epsilon=1e-6),
            lambda r: r["reference"].update(device_type="cpu"),
            lambda r: r["reference"].update(batch_invariant=True),
            lambda r: r["reference"]["kernel_config.ir_op_priority"].update(
                rms_norm=["native"]
            ),
            lambda r: r["cases"][3].update(actual_provider="native"),
            lambda r: r["cases"][1].update(batch_invariant=True),
            lambda r: r["artifacts"]["embedding_token42"].update(shape=[True, 6144]),
            lambda r: r["sources"].pop("input_gamma"),
            lambda r: r["sources"]["embedding_token42"].update(
                shard="../model.safetensors"
            ),
            lambda r: r["sources"]["embedding_token42"].update(raw_sha256="0" * 64),
            lambda r: r["reference"]["callables"]["RMSNorm.forward_native"].update(
                function_source_sha256="bad"
            ),
            lambda r: r["reference"]["native_library"].update(sha256="0" * 64),
            lambda r: r.update(capture_passes=True),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as directory:
                expected, _, _ = self.fixture(Path(directory))
                path = expected / "receipt.json"
                receipt = json.loads(path.read_text())
                mutate(receipt)
                path.write_text(json.dumps(receipt))
                with self.assertRaises((ValueError, oracle.freezer.BridgeFixtureError)):
                    oracle.verify(expected, oracle.freezer.canonical_sha256(receipt))

    def test_output_tolerance_and_residual_exactness_are_distinct_gates(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, candidate, digest = self.fixture(Path(directory))
            output = candidate / "input_residual_token42.output.bf16.bin"
            output.write_bytes(bytes.fromhex("813f") + output.read_bytes()[2:])
            report = oracle.compare(expected, digest, candidate)
            self.assertTrue(report["passed"])
            score = report["cases"][2]["output"]
            self.assertFalse(score["bitwise_equal"])
            self.assertNotEqual(score["actual_sha256"], score["expected_sha256"])
            residual = candidate / "input_residual_token42.residual.bf16.bin"
            residual.write_bytes(bytes.fromhex("813f") + residual.read_bytes()[2:])
            report = oracle.compare(expected, digest, candidate)
            self.assertFalse(report["passed"])
            self.assertFalse(report["cases"][2]["residual"]["passed"])

    def test_candidate_nonfinite_extent_and_symlink_fail_closed(self):
        for mode in ("nonfinite", "short", "long", "symlink", "far_output"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                expected, candidate, digest = self.fixture(Path(directory))
                path = candidate / "first_init_token42.output.bf16.bin"
                if mode == "symlink":
                    path.unlink()
                    path.symlink_to(expected / path.name)
                else:
                    data = {
                        "nonfinite": bytes.fromhex("807f") * 6144,
                        "short": b"\0\0",
                        "long": b"\0" * 12289,
                        "far_output": b"\0" * 12288,
                    }[mode]
                    path.write_bytes(data)
                result = self.invoke(
                    "compare",
                    "--oracle",
                    expected,
                    "--oracle-sha256",
                    digest,
                    "--candidate",
                    candidate,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
                self.assertFalse(json.loads(result.stderr or result.stdout)["passed"])

    def test_receipt_duplicate_fields_wrong_hash_and_nonobject_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, _, _ = self.fixture(Path(directory))
            with self.assertRaisesRegex(oracle.NormOracleError, "hash"):
                oracle.verify(expected, "0" * 64)
            (expected / "receipt.json").write_text('{"a":1,"a":2}')
            with self.assertRaisesRegex(oracle.freezer.BridgeFixtureError, "duplicate"):
                oracle.verify(expected, "0" * 64)
            (expected / "receipt.json").write_text("[]")
            with self.assertRaisesRegex(oracle.freezer.BridgeFixtureError, "receipt"):
                oracle.verify(expected, oracle.freezer.canonical_sha256([]))

    def test_native_failure_restores_observer_and_missing_dispatch_is_rejected(self):
        op = SimpleNamespace(dispatch=lambda value: SimpleNamespace(provider="vllm_c"))
        original = op.dispatch

        def failure(value):
            op.dispatch(value)
            raise RuntimeError("native failure")

        with self.assertRaisesRegex(RuntimeError, "native failure"):
            oracle.capture_native_case("first_init", "x", "r", failure, None, op, False)
        self.assertIs(op.dispatch, original)
        with self.assertRaisesRegex(oracle.NormOracleError, "dispatch count"):
            oracle.capture_native_case(
                "first_init", "x", "r", lambda x: x, None, op, False
            )
        self.assertIs(op.dispatch, original)

    def test_host_import_does_not_load_torch_or_vllm(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("vllm", sys.modules)


if __name__ == "__main__":
    unittest.main()

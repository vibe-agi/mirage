"""Host admission/observation tests, never CUDA or numerical Oracle evidence."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lm_head_probe import probe


def input_fixture(root):
    """A separately bound synthetic protocol fixture, not a native Norm result."""
    dense = json.loads(
        (
            probe._EXPERIMENTS.parents[2]
            / "reports/glm53-753b-plan-review/layer0-native-dense-input.json"
        ).read_bytes()
    )
    payloads = {role: b"\x80\x3f" * 6144 for role in probe._INPUT_ROLES}
    digests = {role: probe.aot.sha256(raw) for role, raw in payloads.items()}
    value = {
        "schema_version": 1,
        "kind": "glm-moe-dsa-layer0-lm-head-input",
        "measurement_completed": True,
        "full_layer_qualified": False,
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "model_root_sha256": probe.MODEL_ROOT_SHA256,
        "source_sequence_receipt_sha256": probe.SEQUENCE_SHA256,
        "source_dense_input_receipt_sha256": probe.DENSE_INPUT_SHA256,
        "target": probe._TARGET,
        "worker_reference_profile": dense["worker_reference_profile"],
        "norm": {
            "provider": "vllm_c",
            "epsilon": 1e-5,
            "native_parameter_matches_package": True,
            "two_calls_byte_identical": True,
            "callable": "fused_allreduce_rms_norm(..., RMSNorm)",
            "callable_sha256": "1a90d99b3f9ac1087e4dab4ead4410418439967e7a7992edec0053a0f94ef0f9",
            "native_sources_sha256": probe._NORM_SOURCES,
            "observations": dense["norm_dispatch"],
        },
        "source_provenance": {"host_only_synthetic_fixture": True},
        "artifacts": {},
    }
    for role, raw in payloads.items():
        (root / (role + ".bin")).write_bytes(raw)
        value["artifacts"][role] = {
            "file": role + ".bin",
            "role": role,
            "dtype": "torch.bfloat16",
            "shape": [6144] if role == "norm_gamma" else [1, 6144],
            "element_strides": [1] if role == "norm_gamma" else [6144, 1],
            "bytes": 12288,
            "storage_bytes": 12288,
            "storage_offset": 0,
            "sha256": digests[role],
        }
    path = root / "receipt.json"
    path.write_bytes(probe.aot.canonical_json(value))
    return path, value, digests


class HeadProbeTest(unittest.TestCase):
    def test_existing_output_is_untouched(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            output = root / "result"
            output.mkdir()
            marker = output / "measurement.json"
            marker.write_bytes(b"prior evidence")
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                probe._parent(SimpleNamespace(output=output))
            self.assertEqual(marker.read_bytes(), b"prior evidence")
            self.assertEqual(list(root.iterdir()), [output])

    def test_duplicate_json_keys_are_rejected_even_with_a_matching_external_hash(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            path = root / "receipt.json"
            raw = b'{"schema_version":1,"schema_version":1}'
            path.write_bytes(raw)
            digest = probe.aot.sha256(raw)
            with (
                patch.object(probe, "INPUT_RECEIPT_SHA256", digest),
                self.assertRaisesRegex(RuntimeError, "duplicate key"),
            ):
                probe.load_input(path, digest)

    def test_publisher_checks_every_raw_byte_before_atomic_publication(self):
        for damage in (
            None,
            "short",
            "trailing",
            "hash",
            "projection",
            "greedy",
            "empty-log",
            "source",
            "atomic",
        ):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                inputs = root / "inputs"
                inputs.mkdir()
                path, input_value, digests = input_fixture(inputs)
                digest = probe.aot.sha256(path.read_bytes())
                args = SimpleNamespace(
                    input_receipt=path,
                    expected_input_receipt_sha256=digest,
                    output=root / "result",
                )
                staging = root / "staging"
                staging.mkdir()
                sources = probe._sources()
                worker = {
                    "schema_version": 1,
                    "kind": "glm-moe-dsa-lm-head-measurement",
                    "worker_execution_completed": True,
                    "measurement_completed": False,
                    "parity_verified": False,
                    "full_layer_qualified": False,
                    "full_model": False,
                    "input_receipt_sha256": digest,
                    "input_reference": input_value,
                    "source_sha256": sources,
                    "calls": {"dispatch_calls": 1, "linear_calls": 1},
                    "warmup_calls": 0,
                    "head_dtype": "torch.bfloat16",
                    "head_tp_size": 1,
                    "head_vocab_padded": 154880,
                    "actual_quant_method": "UnquantizedEmbeddingMethod",
                    "worker_reference_profile": input_value["worker_reference_profile"],
                    "norm_executed_by_this_probe": False,
                    "public_blas_api": None,
                    "algorithm": None,
                    "algorithm_workspace_bytes": None,
                    "vendor_log_interpretation_pending": True,
                    "plan_workspace_qualified": False,
                    "launch_allocation_trace": False,
                    "complete_uma_budget_proven": False,
                    "unhooked_chain": False,
                    "package_verification": {
                        "model_index_sha256": probe.MODEL_ROOT_SHA256
                    },
                    "raw_artifacts": {},
                }
                for role, (size, dtype, shape, strides) in probe._OUTPUTS.items():
                    raw = bytes(8) if role == "greedy" else b"\x80\x3f" * (size // 2)
                    if damage == "projection" and role == "head_projection":
                        raw = b"\x00\x40" + raw[2:]
                    if damage == "greedy" and role == "greedy":
                        raw = (154880).to_bytes(8, "little")
                    output = staging / (role + ".bin")
                    output.write_bytes(raw)
                    worker["raw_artifacts"][role] = {
                        "role": role,
                        "file": output.name,
                        "bytes": size,
                        "sha256": probe.aot.sha256(raw),
                        "finite": True,
                        "tensor": {
                            "dtype": dtype,
                            "shape": shape,
                            "element_strides": strides,
                            "storage_offset": 0,
                            "storage_bytes": size,
                            "device": "cuda:0",
                        },
                    }
                for name in ("cublas.log", "worker.stdout.log", "worker.stderr.log"):
                    (staging / name).write_bytes(b"host-only protocol fixture\n")
                if damage == "empty-log":
                    (staging / "cublas.log").write_bytes(b"")
                if damage in ("short", "trailing", "hash"):
                    output = staging / "logits.bin"
                    raw = output.read_bytes()
                    output.write_bytes(
                        {
                            "short": raw[:-1],
                            "trailing": raw + b"x",
                            "hash": b"x" + raw[1:],
                        }[damage]
                    )
                if damage == "source":
                    worker["source_sha256"] = {"producer": "0" * 64}
                (staging / "worker.json").write_bytes(probe.aot.canonical_json(worker))
                original_fsync = os.fsync

                def fsync(fd, damage=damage, root=root, original_fsync=original_fsync):
                    # Fail only the real publisher's final parent-directory sync.
                    if damage == "atomic" and os.fstat(fd).st_ino == root.stat().st_ino:
                        raise OSError("host injected parent fsync failure")
                    original_fsync(fd)

                with (
                    patch.object(probe, "INPUT_RECEIPT_SHA256", digest),
                    patch.object(probe, "INPUT_RAW_SHA256", digests),
                    patch.object(os, "fsync", side_effect=fsync),
                ):
                    if damage is None:
                        probe._publish(args, staging, sources)
                        result = json.loads(
                            (args.output / "measurement.json").read_bytes()
                        )
                        self.assertTrue(result["measurement_completed"])
                        self.assertFalse(result["parity_verified"])
                    else:
                        with self.assertRaises((RuntimeError, OSError)):
                            probe._publish(args, staging, sources)
                        self.assertFalse(args.output.exists())
                        self.assertFalse((staging / "measurement.json").exists())
                        self.assertTrue((staging / "logits.bin").exists())

    def test_failed_worker_keeps_logs_without_publishing(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as name:
                root = Path(name).resolve()
                path, _, digests = input_fixture(root)
                digest = probe.aot.sha256(path.read_bytes())
                args = SimpleNamespace(
                    input_receipt=path,
                    expected_input_receipt_sha256=digest,
                    package=root / "package",
                    model_root=root / "model",
                    vllm_source=root / "vllm",
                    image_binding=root / "binding.json",
                    output=root / "result",
                    expected_model_root_sha256=probe.MODEL_ROOT_SHA256,
                )

                def child(*positional, timed_out=timeout, **kwargs):
                    self.assertEqual(kwargs["timeout"], 300)
                    for key in (
                        "CUBLASLT_LOG_LEVEL",
                        "CUBLASLT_LOG_MASK",
                        "CUBLASLT_LOG_FILE",
                    ):
                        self.assertNotIn(key, kwargs["env"])
                    self.assertEqual(kwargs["env"]["CUBLAS_LOGINFO_DBG"], "1")
                    kwargs["stderr"].write(b"retained child failure")
                    if timed_out:
                        raise subprocess.TimeoutExpired(positional[0], 300)
                    return subprocess.CompletedProcess(positional[0], 9)

                with (
                    patch.object(probe, "INPUT_RECEIPT_SHA256", digest),
                    patch.object(probe, "INPUT_RAW_SHA256", digests),
                    patch.dict(
                        os.environ,
                        {
                            "CUBLASLT_LOG_LEVEL": "5",
                            "CUBLASLT_LOG_MASK": "31",
                            "CUBLASLT_LOG_FILE": "outside.log",
                        },
                        clear=True,
                    ),
                    patch.object(probe.subprocess, "run", side_effect=child),
                    self.assertRaises((RuntimeError, subprocess.TimeoutExpired)),
                ):
                    probe._parent(args)
                self.assertFalse(args.output.exists())
                staging = next(root.glob(".lm-head-*"))
                self.assertEqual(
                    (staging / "worker.stderr.log").read_bytes(),
                    b"retained child failure",
                )
                self.assertFalse((staging / "measurement.json").exists())
                self.assertFalse(
                    json.loads((staging / "failure.json").read_bytes())[
                        "measurement_completed"
                    ]
                )

    def test_authenticated_raw_and_semantic_admission(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            path, original, digests = input_fixture(root)
            for damage in (
                None,
                "shape",
                "provider",
                "profile",
                "bytes",
                "path",
                "tamper",
                "short",
                "trailing",
                "symlink",
            ):
                with self.subTest(damage=damage):
                    value = copy.deepcopy(original)
                    raw_path = root / "normalized_hidden.bin"
                    if raw_path.is_symlink():
                        raw_path.unlink()
                    raw_path.write_bytes(b"\x80\x3f" * 6144)
                    if damage in ("shape", "bytes", "path"):
                        field, replacement = {
                            "shape": ("shape", [6144]),
                            "bytes": ("bytes", True),
                            "path": ("file", "../escape.bin"),
                        }[damage]
                        value["artifacts"]["normalized_hidden"][field] = replacement
                    elif damage == "provider":
                        value["norm"]["observations"][0]["actual_provider"] = "native"
                    elif damage == "profile":
                        value["worker_reference_profile"]["runtime"][
                            "cuda_matmul_allow_tf32"
                        ] = True
                    elif damage in ("tamper", "short", "trailing"):
                        raw_path.write_bytes(
                            {
                                "tamper": bytes(12288),
                                "short": b"x",
                                "trailing": b"\x80\x3f" * 6144 + b"x",
                            }[damage]
                        )
                    elif damage == "symlink":
                        raw_path.unlink()
                        raw_path.symlink_to(root / "norm_gamma.bin")
                    path.write_bytes(probe.aot.canonical_json(value))
                    digest = probe.aot.sha256(path.read_bytes())
                    with (
                        patch.object(probe, "INPUT_RECEIPT_SHA256", digest),
                        patch.object(probe, "INPUT_RAW_SHA256", digests),
                    ):
                        if damage is None:
                            admitted, payloads = probe.load_input(path, digest)
                            self.assertEqual(admitted, value)
                            self.assertEqual(
                                payloads["normalized_hidden"], b"\x80\x3f" * 6144
                            )
                        else:
                            with self.assertRaises(RuntimeError):
                                probe.load_input(path, digest)

    def test_unfrozen_input_cannot_be_admitted(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            with (
                patch.object(probe, "INPUT_RECEIPT_SHA256", None),
                self.assertRaisesRegex(RuntimeError, "input pins are not frozen"),
            ):
                probe.load_input(root / "absent.json", "0" * 64)
            self.assertEqual(list(root.iterdir()), [])

    def test_observer_calls_the_original_and_restores_on_every_exit(self):
        def check(damage):
            hidden, weight, output = object(), object(), object()
            actual_calls = []

            def original(x, w, bias=None):
                actual_calls.append((x, w, bias))
                if damage == "exception":
                    raise RuntimeError("original failure")
                return output

            functional = SimpleNamespace(linear=original)
            torch = SimpleNamespace(
                nn=SimpleNamespace(functional=functional),
                _C=SimpleNamespace(_nn=SimpleNamespace(linear=original)),
            )

            def implementation(layer, x, w, bias=None):
                return functional.linear(x, w, bias)

            def dispatch():
                return (lambda *args: None) if damage == "provider" else implementation

            utils = SimpleNamespace(
                dispatch_unquantized_gemm=dispatch,
                default_unquantized_gemm=implementation,
            )
            embedding = SimpleNamespace(dispatch_unquantized_gemm=dispatch)

            def execute():
                with probe.observe_head(
                    torch,
                    embedding,
                    utils,
                    hidden,
                    weight,
                    lambda function, *args: function(*args),
                ) as calls:
                    if damage != "missing":
                        provider = embedding.dispatch_unquantized_gemm()
                        result = provider(
                            None, object() if damage == "input" else hidden, weight
                        )
                        self.assertIs(result, output)
                        if damage == "duplicate":
                            provider(None, hidden, weight)
                    return calls

            if damage is None:
                self.assertEqual(execute(), {"dispatch_calls": 1, "linear_calls": 1})
            else:
                with self.assertRaises(RuntimeError):
                    execute()
            self.assertIs(functional.linear, original)
            self.assertIs(embedding.dispatch_unquantized_gemm, dispatch)
            self.assertEqual(
                len(actual_calls),
                0 if damage in ("missing", "provider", "input") else 1,
            )

        for damage in (None, "missing", "duplicate", "provider", "input", "exception"):
            with self.subTest(damage=damage):
                check(damage)

    def test_cli_rejects_unbound_input_without_torch_or_output(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            source = Path(probe.__file__)
            command = [sys.executable, str(source)]
            for key in (
                "input-receipt",
                "package",
                "model-root",
                "vllm-source",
                "image-binding",
                "output",
            ):
                command += ["--" + key, str(root / key)]
            command += [
                "--expected-input-receipt-sha256",
                "0" * 64,
                "--expected-model-root-sha256",
                probe.MODEL_ROOT_SHA256,
            ]
            completed = subprocess.run(
                command, capture_output=True, timeout=10, check=False
            )
            self.assertEqual(completed.returncode, 1)
            self.assertFalse(json.loads(completed.stdout)["measurement_completed"])
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

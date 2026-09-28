"""Host contracts only; no GPU or numerical evidence is fabricated here."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kw_probe as probe
from test_qkv_a_probe import package_metadata


def kw_package():
    package = package_metadata()
    package["views"].append(
        {
            "view_id": "resident.layer.0.indexer.wk_weights",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [160, 6144],
            "element_strides": [6144, 1],
            "bytes": 1966080,
            "length": 1966080,
        }
    )
    package["plan"]["nodes"].append(
        {
            "node_id": "layer.0.full_indexer_kw",
            "kernel_id": "glm_moe_dsa.full_indexer_kw.v1",
            "dependencies": ["layer.0.qkv_a"],
            "inputs": ["activation.layer.0.attention_input"],
            "outputs": [
                "activation.layer.0.index_k",
                "activation.layer.0.index_weights",
            ],
            "resident_views": ["resident.layer.0.indexer.wk_weights"],
            "mutable_state": [],
        }
    )
    for role, width in (("index_k", 128), ("index_weights", 32)):
        package["plan"]["buffers"].append(
            {
                "buffer_id": "activation.layer.0." + role,
                "dtype": "bf16",
                "element_bytes": 2,
                "shape": [1, width],
                "element_strides": [width, 1],
                "bytes": width * 2,
            }
        )
    return package


class KwProbeTest(unittest.TestCase):
    def test_selects_only_embedding_gamma_and_published_kw(self):
        package = kw_package()
        before = copy.deepcopy(package)
        selected = probe.kw_package_inputs(package)
        self.assertEqual(list(selected), ["embedding", "gamma", "weight"])
        self.assertEqual(selected["weight"]["bytes"], 1966080)
        self.assertEqual(package, before)

    def test_rejects_wrong_kw_view_node_and_output_binding(self):
        for mutate in (
            lambda p: p["views"][-1].update(shape=[128, 6144]),
            lambda p: p["views"][-1].update(dtype="fp32"),
            lambda p: p["views"][-1].update(element_strides=[1, 160]),
            lambda p: p["views"].append(copy.deepcopy(p["views"][-1])),
            lambda p: p["plan"]["nodes"][-1].update(inputs=["activation.embedding"]),
            lambda p: p["plan"]["nodes"][-1].update(resident_views=[]),
            lambda p: p["plan"]["nodes"][-1].update(mutable_state=["state.residual"]),
            lambda p: p["plan"]["buffers"][-1].update(shape=[True, 32]),
        ):
            package = kw_package()
            mutate(package)
            with self.subTest(mutation=mutate), self.assertRaises(RuntimeError):
                probe.kw_package_inputs(package)

    def test_fresh_worker_enables_only_public_api_log_without_changing_math(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            with (
                patch.dict(
                    probe.os.environ,
                    {
                        "TORCH_BLAS_PREFER_CUBLASLT": "0",
                        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                    },
                    clear=True,
                ),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(SimpleNamespace(output=output))
            environment = run.call_args.kwargs["env"]
            self.assertEqual(run.call_args.kwargs["timeout"], 300)
            self.assertEqual(environment["CUBLAS_LOGINFO_DBG"], "1")
            self.assertEqual(
                environment["CUBLAS_LOGDEST_DBG"], str(output / "cublas.log")
            )
            for key in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
                self.assertNotIn(key, environment)
            self.assertEqual(environment["TORCH_BLAS_PREFER_CUBLASLT"], "0")
            self.assertEqual(environment["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertFalse((output / "measurement.json").exists())
            self.assertFalse(
                json.loads((output / "failure.json").read_bytes())[
                    "measurement_completed"
                ]
            )

    def test_child_drops_inherited_lt_loggers_but_preserves_workspace_settings(self):
        inherited = {
            "CUBLASLT_LOG_LEVEL": "5",
            "CUBLASLT_LOG_MASK": "31",
            "CUBLASLT_LOG_FILE": "/external/diagnostic.log",
            "CUBLASLT_WORKSPACE_SIZE": "1048576",
            "TORCH_CUBLASLT_UNIFIED_WORKSPACE": "1",
        }
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.dict(probe.os.environ, inherited, clear=True),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(SimpleNamespace(output=Path(directory) / "new-output"))
            environment = run.call_args.kwargs["env"]
            for key in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
                self.assertNotIn(key, environment)
            self.assertEqual(environment["CUBLASLT_WORKSPACE_SIZE"], "1048576")
            self.assertEqual(environment["TORCH_CUBLASLT_UNIFIED_WORKSPACE"], "1")

    def test_worker_timeout_retains_logs_and_failure_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            with (
                patch.dict(probe.os.environ, {}, clear=True),
                patch.object(
                    probe.subprocess,
                    "run",
                    side_effect=subprocess.TimeoutExpired("KW worker", 300),
                ),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                probe._parent(SimpleNamespace(output=output))
            self.assertTrue((output / "worker.stdout.log").is_file())
            self.assertTrue((output / "worker.stderr.log").is_file())
            self.assertFalse((output / "measurement.json").exists())
            self.assertFalse(
                json.loads((output / "failure.json").read_bytes())[
                    "measurement_completed"
                ]
            )

    def test_raw_artifact_byte_count_must_match_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"

            def worker(*_, **__):
                (output / "kw_output.bin").write_bytes(b"host-fixture")
                (output / "cublas.log").write_text("host protocol fixture only")
                artifact = probe.aot.artifact_receipt(
                    "kw_output", "kw_output.bin", output
                )
                artifact["bytes"] += 1
                probe.common._json(
                    output / "worker.json",
                    {
                        "worker_execution_completed": True,
                        "raw_artifacts": {"kw_output": artifact},
                    },
                )
                return SimpleNamespace(returncode=0)

            with (
                patch.dict(probe.os.environ, {}, clear=True),
                patch.object(probe.subprocess, "run", side_effect=worker),
                self.assertRaisesRegex(RuntimeError, "KW raw artifact"),
            ):
                probe._parent(SimpleNamespace(output=output))
            self.assertFalse((output / "measurement.json").exists())

    def test_library_maps_require_unique_live_paths(self):
        paths = {
            name: "/bound/" + name
            for name in (
                "libcublas.so.13",
                "libcublasLt.so.13",
                "libtorch_cuda.so",
            )
        }
        lines = [f"1000-2000 r-xp 00000000 08:01 99 {path}" for path in paths.values()]
        self.assertEqual(probe.mapped_library_paths("\n".join(lines + lines)), paths)
        for text in (
            "\n".join(lines[:-1]),
            "\n".join(lines) + " (deleted)",
            "\n".join(lines + [lines[0].replace("/bound/", "/other/")]),
        ):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                probe.mapped_library_paths(text)

    def test_cli_bad_external_root_fails_without_torch_or_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            command = [
                sys.executable,
                str(Path(probe.__file__)),
                "--expected-model-root-sha256",
                "invalid",
                "--output",
                str(output),
            ]
            for name in ("package", "model-root", "vllm-source", "image-binding"):
                command.extend(["--" + name, directory])
            result = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("external Model root", json.loads(result.stdout)["error"])
            self.assertNotIn("torch", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

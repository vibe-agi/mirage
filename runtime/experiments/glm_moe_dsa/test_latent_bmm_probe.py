"""Host observer/publication contracts, never CUDA or numerical evidence."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import latent_bmm_probe as probe


def tensor(shape, strides, *, offset=0, storage_bytes=None):
    extent = (
        offset + 1 + sum((size - 1) * stride for size, stride in zip(shape, strides))
    )
    storage = SimpleNamespace(
        nbytes=lambda: storage_bytes or extent * 2, data_ptr=lambda: 4096
    )
    return SimpleNamespace(
        dtype="torch.bfloat16",
        device="cuda:0",
        shape=shape,
        stride=lambda: strides,
        storage_offset=lambda: offset,
        untyped_storage=lambda: storage,
        data_ptr=lambda: 4096 + offset * 2,
        element_size=lambda: 2,
        marker="before",
    )


def boundary():
    q = tensor((64, 1, 192), (256, 16384, 1))
    uk = tensor((64, 192, 512), (448, 1, 28672), storage_bytes=29360128)
    x = tensor((64, 1, 512), (512, 32768, 1))
    uv = tensor((64, 512, 256), (448, 28672, 1), offset=192, storage_bytes=29360128)
    q_result = tensor((64, 1, 512), (512, 512, 1))
    out = tensor((64, 1, 256), (256, 16384, 1))
    events = []

    def bmm(*args, **kwargs):
        events.append(("native", args, kwargs))
        value = kwargs.get("out", q_result)
        value.marker = "native-result"
        return value

    def capture(role, value, *, initialized=True):
        events.append(("capture", role, value, initialized))
        return {"role": role, "marker": value.marker}

    torch = SimpleNamespace(bmm=bmm, cuda=SimpleNamespace(synchronize=lambda: None))
    attention = SimpleNamespace(W_UK_T=uk, W_UV=uv)
    return torch, attention, capture, events, (q, uk, x, uv, q_result, out)


def worker_files(command, **_):
    output = Path(command[command.index("--output") + 1])
    artifacts = {}
    for role in (
        "q_latent_bmm.a",
        "q_latent_bmm.b",
        "q_latent_bmm.output",
        "value_latent_bmm.a",
        "value_latent_bmm.b",
        "value_latent_bmm.out_before",
        "value_latent_bmm.output",
    ):
        for form in ("logical", "storage"):
            name = role + "." + form
            (output / (name + ".bin")).write_bytes(b"host-only protocol fixture")
            artifacts[name] = probe.aot.artifact_receipt(name, name + ".bin", output)
    (output / "cublas.log").write_text("host-only log, no GPU execution")
    probe.common._json(
        output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "unhooked_chain": False,
            "bmm_calls": 2,
            "raw_artifacts": artifacts,
            "calls": [
                {"operation": "q_latent_bmm", "public_blas_api": None},
                {"operation": "value_latent_bmm", "public_blas_api": None},
            ],
            "probe_source_sha256": probe.aot.file_sha256(Path(probe.__file__)),
        },
    )
    return SimpleNamespace(returncode=0)


class LatentBmmProbeTest(unittest.TestCase):
    def test_rejects_a_view_outside_its_storage_before_native_call(self):
        torch, attention, capture, events, values = boundary()
        values[0].untyped_storage().nbytes = lambda: 2
        original = torch.bmm
        with (
            self.assertRaisesRegex(RuntimeError, "storage"),
            probe.observe_latent_bmms(torch, attention, capture, dict),
        ):
            torch.bmm(values[0], values[1])
        self.assertIs(torch.bmm, original)
        self.assertFalse(events)

    def test_observes_original_calls_and_captures_before_later_alias_overwrite(self):
        torch, attention, capture, events, values = boundary()
        q, uk, x, uv, q_result, out = values
        original = torch.bmm
        with probe.observe_latent_bmms(
            torch, attention, capture, lambda: {"policy": "unchanged"}
        ) as calls:
            self.assertIs(torch.bmm(q, uk), q_result)
            q_result.marker = "overwritten-by-later-operation"
            self.assertIs(torch.bmm(x, uv, out=out), out)
            out.marker = "overwritten-by-later-operation"
        self.assertIs(torch.bmm, original)
        self.assertEqual(
            [row["operation"] for row in calls], ["q_latent_bmm", "value_latent_bmm"]
        )
        self.assertEqual(
            [row["output"]["marker"] for row in calls],
            ["native-result", "native-result"],
        )
        self.assertEqual(calls[0]["arguments"]["b"]["element_strides"], [448, 1, 28672])
        self.assertEqual(calls[1]["arguments"]["b"]["storage_offset"], 192)
        self.assertTrue(calls[1]["returned_is_out"])
        self.assertEqual(calls[1]["arguments"]["out"]["object_id"], id(out))
        self.assertEqual(
            [event for event in events if event[0] == "native"],
            [
                ("native", (q, uk), {}),
                ("native", (x, uv), {"out": out}),
            ],
        )

    def test_failed_child_keeps_diagnostics_without_publishing_and_strips_only_lt_loggers(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory) / "new",
                model_root=Path(directory),
                vllm_source=Path(directory),
                image_binding=Path(directory) / "binding",
            )
            with (
                patch.dict(
                    probe.os.environ,
                    {
                        "CUBLASLT_LOG_LEVEL": "5",
                        "CUBLASLT_LOG_MASK": "31",
                        "CUBLASLT_LOG_FILE": "unsafe.log",
                        "CUBLASLT_WORKSPACE_SIZE": "1048576",
                        "TORCH_BLAS_PREFER_CUBLASLT": "0",
                    },
                    clear=True,
                ),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=-6)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            environment = run.call_args.kwargs["env"]
            self.assertEqual(environment["CUBLAS_LOGINFO_DBG"], "1")
            self.assertEqual(environment["CUBLASLT_WORKSPACE_SIZE"], "1048576")
            self.assertEqual(environment["TORCH_BLAS_PREFER_CUBLASLT"], "0")
            for key in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
                self.assertNotIn(key, environment)
            self.assertGreater(run.call_args.kwargs["timeout"], 0)
            self.assertFalse(args.output.exists())
            retained = list(Path(directory).glob(".new-*"))
            self.assertEqual(len(retained), 1)
            self.assertFalse(
                json.loads((retained[0] / "failure.json").read_text())[
                    "measurement_completed"
                ]
            )
            self.assertTrue((retained[0] / "worker.stderr.log").is_file())

    def test_successful_child_publishes_closed_raws_but_does_not_claim_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory) / "new",
                model_root=Path(directory),
                vllm_source=Path(directory),
                image_binding=Path(directory) / "binding",
            )
            with (
                patch.dict(probe.os.environ, {}, clear=True),
                patch.object(probe.subprocess, "run", side_effect=worker_files),
            ):
                probe._parent(args)
            receipt = json.loads((args.output / "measurement.json").read_text())
            self.assertTrue(receipt["measurement_completed"])
            self.assertFalse(receipt["parity_verified"])
            self.assertFalse(receipt["full_layer_qualified"])
            self.assertEqual(len(receipt["raw_artifacts"]), 14)
            self.assertEqual(
                [row["public_blas_api"] for row in receipt["calls"]], [None, None]
            )
            self.assertEqual(list(Path(directory).glob(".new-*")), [])

    def test_cli_rejects_unpinned_metadata_before_torch_or_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text("{}")
            (root / "binding.json").write_text("{}")
            result = subprocess.run(
                [
                    sys.executable,
                    probe.__file__,
                    "--model-root",
                    directory,
                    "--vllm-source",
                    directory,
                    "--image-binding",
                    str(root / "binding.json"),
                    "--output",
                    str(root / "new"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("config.json", json.loads(result.stdout)["error"])
            self.assertNotIn("torch", result.stderr)
            self.assertFalse((root / "new").exists())

    def test_missing_extra_or_wrong_calls_fail_and_restore_the_external_function(self):
        for case in ("missing", "extra", "weight", "shape", "out", "out_identity"):
            with self.subTest(case=case):
                torch, attention, capture, _, values = boundary()
                q, uk, x, uv, _q_result, out = values
                if case == "out_identity":
                    native = torch.bmm
                    torch.bmm = lambda *a, _native=native, **kw: (
                        tensor((64, 1, 256), (256, 16384, 1)) if kw else _native(*a)
                    )
                original = torch.bmm
                with (
                    self.assertRaises(RuntimeError),
                    probe.observe_latent_bmms(torch, attention, capture, dict),
                ):
                    if case == "shape":
                        q.shape = (64, True, 192)
                    torch.bmm(q, object() if case == "weight" else uk)
                    if case != "missing":
                        torch.bmm(x, uv, **({} if case == "out" else {"out": out}))
                    if case == "extra":
                        torch.bmm(q, uk)
                self.assertIs(torch.bmm, original)

    def test_blas_drift_and_capture_or_body_failures_restore_the_external_function(
        self,
    ):
        for case in ("blas", "capture", "body", "native"):
            with self.subTest(case=case):
                torch, attention, capture, _, values = boundary()

                def fail(*_, **__):
                    raise RuntimeError("external failure")

                facts = iter(({"precision": "highest"}, {"precision": "high"}))
                if case == "native":
                    torch.bmm = fail
                original = torch.bmm
                with (
                    self.assertRaises(RuntimeError),
                    probe.observe_latent_bmms(
                        torch,
                        attention,
                        fail if case == "capture" else capture,
                        (lambda facts=facts: next(facts)) if case == "blas" else dict,
                    ),
                ):
                    if case == "body":
                        fail()
                    torch.bmm(values[0], values[1])
                self.assertIs(torch.bmm, original)

    def test_invalid_or_missing_raws_and_false_success_cannot_publish(self):
        for case in (
            "bytes",
            "sha256",
            "path",
            "symlink",
            "missing",
            "qualified",
            "api",
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                args = SimpleNamespace(
                    output=Path(directory) / "new",
                    model_root=Path(directory),
                    vllm_source=Path(directory),
                    image_binding=Path(directory) / "binding",
                )

                def worker(command, case=case, **kwargs):
                    result = worker_files(command, **kwargs)
                    output = Path(command[command.index("--output") + 1])
                    path = output / "worker.json"
                    receipt = json.loads(path.read_text())
                    role = "q_latent_bmm.a.logical"
                    row = receipt["raw_artifacts"][role]
                    if case == "bytes":
                        row["bytes"] += 1
                    elif case == "sha256":
                        row["sha256"] = "0" * 64
                    elif case == "path":
                        row["file"] = "../outside.bin"
                    elif case == "symlink":
                        raw = output / row["file"]
                        raw.unlink()
                        raw.symlink_to(output / "cublas.log")
                    elif case == "missing":
                        del receipt["raw_artifacts"][role]
                    elif case == "qualified":
                        receipt["full_layer_qualified"] = True
                    elif case == "api":
                        receipt["calls"][0]["public_blas_api"] = "guessed Lt"
                    probe.common._json(path, receipt)
                    return result

                with (
                    patch.dict(probe.os.environ, {}, clear=True),
                    patch.object(probe.subprocess, "run", side_effect=worker),
                    self.assertRaises(RuntimeError),
                ):
                    probe._parent(args)
                self.assertFalse(args.output.exists())
                retained = next(Path(directory).glob(".new-*"))
                self.assertFalse((retained / "measurement.json").exists())

    def test_timeout_and_existing_output_never_publish_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                output=Path(directory) / "new",
                model_root=Path(directory),
                vllm_source=Path(directory),
                image_binding=Path(directory) / "binding",
            )
            with (
                patch.dict(probe.os.environ, {}, clear=True),
                patch.object(
                    probe.subprocess,
                    "run",
                    side_effect=subprocess.TimeoutExpired("host worker", 900),
                ),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                probe._parent(args)
            self.assertFalse(args.output.exists())
            args.output.mkdir()
            (args.output / "owned.txt").write_text("existing user data")
            with self.assertRaisesRegex(RuntimeError, "fresh nonexistent"):
                probe._parent(args)
            self.assertEqual(
                (args.output / "owned.txt").read_text(), "existing user data"
            )


if __name__ == "__main__":
    unittest.main()

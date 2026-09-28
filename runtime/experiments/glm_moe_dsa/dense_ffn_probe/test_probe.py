"""Offline capture CLI and external-boundary tests; not CUDA numerical gates."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dense_ffn_probe import probe


class DenseCaptureCliTest(unittest.TestCase):
    def test_bound_raw_tampering_and_unsafe_cli_inputs_fail_before_external_process(
        self,
    ):
        fixture = Path(
            os.environ.get(
                "MIRAGE_DENSE_INPUT_FIXTURE",
                "/tmp/mirage-layer0-attention-integration.zf34oy/layer0-native-dense-input-bound",
            )
        ).resolve()
        if not fixture.is_dir():
            self.skipTest("Main-authenticated norm-to-FFN input fixture is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ("receipt.json", "ffn_input.bin", "expected_mlp_output.bin"):
                (root / name).write_bytes((fixture / name).read_bytes())
            command = []
            for name, path in {
                "package": root,
                "model-root": root,
                "vllm-source": root,
                "deepgemm-source": root,
                "image-binding": root / "image.json",
                "input-receipt": root / "receipt.json",
                "input-raw": root / "ffn_input.bin",
                "output": root / "result",
            }.items():
                command += ["--" + name, str(path)]
            command += [
                "--expected-model-root-sha256",
                "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
            ]

            def rejected(arguments, text):
                output = io.StringIO()
                with (
                    patch(
                        "subprocess.run",
                        side_effect=AssertionError("FORBIDDEN_EXTERNAL_PROCESS"),
                    ),
                    redirect_stdout(output),
                ):
                    self.assertEqual(probe.main(arguments), 1)
                self.assertIn(text, json.loads(output.getvalue())["error"])
                self.assertFalse(list(root.glob(".result.dense-ffn-*")))

            for name in ("ffn_input.bin", "expected_mlp_output.bin"):
                original = (root / name).read_bytes()
                (root / name).write_bytes(bytes([original[0] ^ 1]) + original[1:])
                rejected(command, "bound dense raw")
                (root / name).write_bytes(original)
            (root / "pipe").touch()
            (root / "pipe").unlink()
            os.mkfifo(root / "pipe")
            bad = list(command)
            bad[bad.index("--input-raw") + 1] = str(root / "pipe")
            rejected(bad, "bounded regular file")
            (root / "link").symlink_to(root / "ffn_input.bin")
            bad[bad.index("--input-raw") + 1] = str(root / "link")
            rejected(bad, "symlink argument")
            bad = list(command)
            bad[-1] = "0" * 64
            rejected(bad, "fixed dense Package root SHA")
            (root / "result").mkdir()
            (root / "result" / "keep").write_bytes(b"existing output")
            rejected(command, "fresh nonexistent directory")
            self.assertEqual(
                (root / "result" / "keep").read_bytes(), b"existing output"
            )

    def test_zero_exit_without_complete_worker_evidence_is_not_published(self):
        fixture = Path(
            os.environ.get(
                "MIRAGE_DENSE_INPUT_FIXTURE",
                "/tmp/mirage-layer0-attention-integration.zf34oy/layer0-native-dense-input-bound",
            )
        ).resolve()
        if not fixture.is_dir():
            self.skipTest("Main-authenticated norm-to-FFN input fixture is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            command = []
            for name, path in {
                "package": root,
                "model-root": root,
                "vllm-source": root,
                "deepgemm-source": root,
                "image-binding": root / "image.json",
                "input-receipt": fixture / "receipt.json",
                "input-raw": fixture / "ffn_input.bin",
                "output": root / "result",
            }.items():
                command += ["--" + name, str(path)]
            command += [
                "--expected-model-root-sha256",
                "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
            ]

            def worker_process(argv, **options):
                staging = Path(argv[argv.index("--output") + 1])
                (staging / "worker.json").write_text(
                    '{"worker_execution_completed":true}'
                )
                return subprocess.CompletedProcess(argv, 0)

            output = io.StringIO()
            with patch("subprocess.run", worker_process), redirect_stdout(output):
                status = probe.main(command)
            self.assertEqual(status, 1)
            self.assertIn(
                "dense worker schema_version", json.loads(output.getvalue())["error"]
            )
            self.assertFalse((root / "result").exists())
            self.assertEqual(
                len(list(root.glob(".result.dense-ffn-*/failure.json"))), 1
            )

    def test_bound_input_worker_failure_keeps_diagnostics_without_publishing(self):
        fixture = Path(
            os.environ.get(
                "MIRAGE_DENSE_INPUT_FIXTURE",
                "/tmp/mirage-layer0-attention-integration.zf34oy/layer0-native-dense-input-bound",
            )
        ).resolve()
        if not fixture.is_dir():
            self.skipTest("Main-authenticated norm-to-FFN input fixture is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            command = []
            for name, path in {
                "package": root,
                "model-root": root,
                "vllm-source": root,
                "deepgemm-source": root,
                "image-binding": root / "image.json",
                "input-receipt": fixture / "receipt.json",
                "input-raw": fixture / "ffn_input.bin",
                "output": root / "result",
            }.items():
                command += ["--" + name, str(path)]
            command += [
                "--expected-model-root-sha256",
                "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
            ]

            def worker_process(argv, **options):
                self.assertIn("--worker", argv)
                self.assertEqual(options["env"]["DG_JIT_USE_NVRTC"], "0")
                self.assertEqual(options["env"]["VLLM_USE_DEEP_GEMM_E8M0"], "1")
                options["stderr"].write(b"external worker failure\n")
                return subprocess.CompletedProcess(argv, 23)

            output = io.StringIO()
            with patch("subprocess.run", worker_process), redirect_stdout(output):
                status = probe.main(command)
            self.assertEqual(status, 1)
            self.assertIn("exit 23", json.loads(output.getvalue())["error"])
            self.assertFalse((root / "result").exists())
            failures = list(root.glob(".result.dense-ffn-*/failure.json"))
            self.assertEqual(len(failures), 1)
            self.assertFalse(
                json.loads(failures[0].read_text())["measurement_completed"]
            )
            self.assertEqual(
                (failures[0].parent / "worker.stderr.log").read_bytes(),
                b"external worker failure\n",
            )

    def test_external_jit_protocol_keeps_both_actual_factors_and_reused_reducer(self):
        # External JIT stdout/source protocol, NOT a measured GPU recipe.
        def source(k):
            return f"""auto p = &sm120_fp8_fp4_gemm_1d1d_impl<
0, 1, {k}, 128, 128, 1, 128, 16, 64, 64, 64, 0, 10, 128, 256, 48,
GemmType::Normal, false, cutlass::bfloat16_t,
epilogue::transform::EpilogueIdentity, false, false, false, true, false, 128, 2>;"""

        def body(k, n):
            config = f"GemmDesc(gemm_type=0, m={n}, n=1, k={k}, num_sms=48): GemmConfig(block_m=128, block_n=16, block_k=64, swizzle_a_mode=64, swizzle_b_mode=64, swizzle_cd_mode=0, num_stages=10, num_tma_threads=128, num_math_threads=256, num_threads=384, store_block_m=128, smem_size=98816, split_k=1)\n"
            maps = (
                (k, n, 64, 128, k, 64, 1, 100),
                (k, 1, 64, 16, k, 64, 1, 200),
                (n, k // 512, 128, 1, n, 0, 4, 300),
                (4, k // 512, 16, 1, 4, 0, 4, 400),
                (n, n, 16, 128, n, 0, 2, 500),
            )
            return config + "".join(
                f"Making TMA desc: global memory: {a} {b}, shared memory: {c} {d}, outer stride: {e}, swizzle: {f} (base: 0), elem size: {g}, pointer: {h}\n"
                for a, b, c, d, e, f, g, h in maps
            )

        gate = Path("/capture/deepgemm-cache/cache/gate/kernel.cu")
        down = Path("/capture/deepgemm-cache/cache/down/kernel.cu")
        reduce = Path("/capture/deepgemm-cache/cache/reduce/kernel.cu")
        sources = {
            gate: source(6144),
            down: source(12288),
            reduce: "auto p = &sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>;",
        }

        def compiled(path):
            return (
                sources[path]
                + "\nRunning NVCC command: protocol-only\nLoading CUBIN: "
                + str(path.with_name("kernel.cubin"))
                + "\n"
            )

        launch = "Launch kernel with {48, 1} x 384, shared memory: 98816 bytes, cluster: 1, pdl: 0, stream: 9\n"
        log = (
            "MIRAGE_DENSE_GATE_UP_BEGIN\n"
            + body(6144, 24576)
            + compiled(gate)
            + launch
            + compiled(reduce)
            + "Launch kernel with {96, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n"
            + "MIRAGE_DENSE_GATE_UP_END\nMIRAGE_DENSE_DOWN_BEGIN\n"
            + body(12288, 6144)
            + compiled(down)
            + launch
            + "Launch kernel with {24, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n"
            + "MIRAGE_DENSE_DOWN_END\n"
        )
        result = probe.measurement_evidence(log, sources)
        self.assertEqual(result["stages"]["gate_up"]["split_k"], 2)
        self.assertEqual(result["stages"]["gate_up"]["split_k_workspace_bytes"], 196608)
        self.assertEqual(result["stages"]["down"]["split_k_workspace_bytes"], 49152)
        self.assertEqual(result["stages"]["down"]["reused_sources"], [reduce])
        for bad in (
            log.replace("MIRAGE_DENSE_DOWN_END\n", ""),
            log.replace("m=6144, n=1, k=12288", "m=6144, n=1, k=2048"),
            log + launch,
            log.replace(
                "MIRAGE_DENSE_DOWN_BEGIN\n",
                compiled(gate) + "MIRAGE_DENSE_DOWN_BEGIN\n",
            ),
        ):
            with self.assertRaises(RuntimeError):
                probe.measurement_evidence(bad, sources)
        f1_sources = {
            path: text.replace("128, 2>;", "128, 1>;")
            for path, text in sources.items()
            if path != reduce
        }
        f1_log = log.replace(compiled(reduce), "").replace("128, 2>;", "128, 1>;")
        for blocks in (96, 24):
            f1_log = f1_log.replace(
                f"Launch kernel with {{{blocks}, 1}} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n",
                "",
            )
        f1 = probe.measurement_evidence(f1_log, f1_sources)
        for stage in ("gate_up", "down"):
            self.assertEqual(f1["stages"][stage]["split_k"], 1)
            self.assertEqual(f1["stages"][stage]["split_k_workspace_bytes"], 0)
            self.assertEqual(len(f1["stages"][stage]["sources"]), 1)

    def test_external_native_calls_keep_the_original_mlp_dataflow_and_arguments(self):
        # External framework/native boundaries only; tags have no tensor math.
        tags = [SimpleNamespace(data_ptr=lambda p=p: p) for p in range(1, 13)]
        hidden, q1, s1, gate, activated, q2, s2, output, w1, ws1, w2, ws2 = tags
        calls, captures, phases = [], [], []
        quant_results = iter(((q1, s1), (q2, s2)))

        def quant(*args, **kwargs):
            calls.append(("quant", args, kwargs))
            return next(quant_results)

        def gemm(*args, **kwargs):
            calls.append(("gemm", args, kwargs))

        quant_module = SimpleNamespace(
            per_token_group_quant_fp8_packed_for_deepgemm=quant
        )
        gemm_module = SimpleNamespace(fp8_gemm_nt=gemm)

        class Module:
            def __init__(self, forward, weight=None, scale=None):
                self.forward = forward
                self.weight, self.weight_scale_inv = weight, scale

            def __call__(self, *args, **kwargs):
                return self.forward(*args, **kwargs)

        def linear1(value):
            pair = quant_module.per_token_group_quant_fp8_packed_for_deepgemm(
                value, group_size=128, use_ue8m0=True
            )
            gemm_module.fp8_gemm_nt(pair, (w1, ws1), gate, is_deep_gemm_e8m0_used=True)
            return gate, None

        def activation(value):
            calls.append(("activation", (value,), {}))
            return activated

        def linear2(value):
            pair = quant_module.per_token_group_quant_fp8_packed_for_deepgemm(
                value, group_size=128, use_ue8m0=True
            )
            gemm_module.fp8_gemm_nt(
                pair, (w2, ws2), output, is_deep_gemm_e8m0_used=True
            )
            return output, None

        mlp = SimpleNamespace(
            gate_up_proj=Module(linear1, w1, ws1),
            act_fn=Module(activation),
            down_proj=Module(linear2, w2, ws2),
        )
        with probe.observe_mlp(
            mlp,
            hidden,
            quant_module,
            gemm_module,
            capture=lambda role, tensor: captures.append((role, tensor)),
            synchronize=lambda: None,
            phase_marker=lambda marker: phases.append(marker),
        ) as observed:
            result, _ = mlp.gate_up_proj(hidden)
            result = mlp.act_fn(result)
            result, _ = mlp.down_proj(result)
        self.assertIs(result, output)
        self.assertEqual(observed["order"], ["gate_up", "activation", "down"])
        self.assertEqual(
            [call[0] for call in calls],
            ["quant", "gemm", "activation", "quant", "gemm"],
        )
        self.assertIs(calls[2][1][0], gate)
        self.assertIs(calls[3][1][0], activated)
        self.assertEqual(
            captures,
            [
                ("gate_up_output", gate),
                ("activation_output", activated),
                ("down_output", output),
            ],
        )
        self.assertEqual(len(phases), 4)
        self.assertIs(mlp.act_fn.forward, activation)
        self.assertIs(gemm_module.fp8_gemm_nt, gemm)
        # An invalid native call order must restore all observed SDK boundaries.
        before_calls = list(calls)
        with (
            self.assertRaisesRegex(RuntimeError, "dense projection order"),
            probe.observe_mlp(
                mlp,
                hidden,
                quant_module,
                gemm_module,
                capture=lambda *_: None,
                synchronize=lambda: None,
                phase_marker=lambda _: None,
            ),
        ):
            mlp.down_proj(hidden)
        self.assertEqual(calls, before_calls)
        self.assertIs(mlp.gate_up_proj.forward, linear1)
        self.assertIs(mlp.down_proj.forward, linear2)
        self.assertIs(mlp.act_fn.forward, activation)
        self.assertIs(quant_module.per_token_group_quant_fp8_packed_for_deepgemm, quant)
        self.assertIs(gemm_module.fp8_gemm_nt, gemm)

    def test_unbound_input_fails_before_torch_or_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "input.json").write_text("{}")
            (root / "ffn_input.bin").write_bytes(b"not an authenticated layer0 input")
            (root / "torch.py").write_text(
                "raise RuntimeError('FORBIDDEN_TORCH_IMPORT')\n"
            )
            script = Path(__file__).with_name("probe.py")
            command = [sys.executable, "-B", str(script)]
            for name, path in {
                "package": root,
                "model-root": root,
                "vllm-source": root,
                "deepgemm-source": root,
                "image-binding": root / "image.json",
                "input-receipt": root / "input.json",
                "input-raw": root / "ffn_input.bin",
                "output": root / "result",
            }.items():
                command += ["--" + name, str(path)]
            command += [
                "--expected-model-root-sha256",
                "53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442",
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
                env={**os.environ, "PYTHONPATH": str(root)},
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertFalse(json.loads(result.stdout)["measurement_completed"])
            self.assertNotIn("FORBIDDEN_TORCH_IMPORT", result.stdout + result.stderr)
            self.assertFalse((root / "result").exists())


if __name__ == "__main__":
    unittest.main()

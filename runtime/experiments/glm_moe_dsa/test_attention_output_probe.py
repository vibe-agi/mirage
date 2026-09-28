"""Host admission/protocol tests only; never GPU numerical evidence."""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import attention_output_probe as probe

# Pinned generator/log protocol examples, not observed GPU configuration.
GEMM = """auto ptr = &sm120_fp8_fp4_gemm_1d1d_impl<
0, 1, 16384, 128, 128, 1, 128, 16, 64, 64, 64, 0, 10, 128, 256, 48,
GemmType::Normal, false, cutlass::bfloat16_t,
epilogue::transform::EpilogueIdentity, false, false, false, true, false, 128, 2>;"""
CONFIG = """GemmDesc(gemm_type=0, m=6144, n=1, k=16384, num_sms=48): GemmConfig(layout=Layout(block_m=128, block_n=16, block_k=64), storage_config=StorageConfig(store_block_m=128, swizzle_a_mode=64, swizzle_b_mode=64, swizzle_cd_mode=0), pipeline_config=PipelineConfig(smem_size=98816, num_stages=10), launch_config=LaunchConfig(num_sms=48, num_threads=384, num_tma_threads=128, num_math_threads=256), split_k=1)
"""
TMA = """Making TMA desc: global memory: 16384 6144, shared memory: 64 128, outer stride: 16384, swizzle: 64 (base: 0), elem size: 1, pointer: 100
Making TMA desc: global memory: 16384 1, shared memory: 64 16, outer stride: 16384, swizzle: 64 (base: 0), elem size: 1, pointer: 200
Making TMA desc: global memory: 6144 32, shared memory: 128 1, outer stride: 6144, swizzle: 0 (base: 0), elem size: 4, pointer: 300
Making TMA desc: global memory: 4 32, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4, pointer: 400
Making TMA desc: global memory: 6144 6144, shared memory: 16 128, outer stride: 6144, swizzle: 0 (base: 0), elem size: 2, pointer: 500
"""
LAUNCH = "Launch kernel with {48, 1} x 384, shared memory: 98816 bytes, cluster: 1, pdl: 0, stream: 9\n"
REDUCE = "auto ptr = &sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>;"
REDUCE_LAUNCH = "Launch kernel with {24, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n"
BEGIN = "MIRAGE_ATTENTION_OUTPUT_MEASUREMENT_BEGIN\n"
END = "MIRAGE_ATTENTION_OUTPUT_MEASUREMENT_END\n"


def jit_protocol():
    gemm = Path("/capture/deepgemm-cache/cache/gemm/kernel.cu")
    reduce = Path("/capture/deepgemm-cache/cache/reduce/kernel.cu")
    body = CONFIG + TMA
    for source, text, launch in ((gemm, GEMM, LAUNCH), (reduce, REDUCE, REDUCE_LAUNCH)):
        body += text + "\nRunning NVCC command: protocol-only command\n"
        body += (
            "Loading CUBIN: " + str(source.with_name("kernel.cubin")) + "\n" + launch
        )
    return BEGIN + body + END, {gemm: GEMM, reduce: REDUCE}


def package_metadata():
    # Schema examples, not a published Package or synthetic numerical Oracle.
    views = [
        {
            "view_id": "resident.layer.0.attention_output." + suffix,
            "dtype": dtype,
            "element_bytes": width,
            "shape": shape,
            "element_strides": strides,
            "bytes": size,
            "length": size,
            "sha256": digest,
        }
        for suffix, dtype, width, shape, strides, size, digest in (
            (
                "weight",
                "fp8_e4m3",
                1,
                [6144, 16384],
                [16384, 1],
                100663296,
                "b04bfbfda0fe93fa4896e757b966cd622f188dbfb38b47a1211e9b43a0757d42",
            ),
            (
                "inverse_scale",
                "int32",
                4,
                [6144, 32],
                [1, 6144],
                786432,
                "46b9f88cfe6ca70032e909fcd48ec71ea6fbc784017bebc1dbe22ffc80050a2f",
            ),
        )
    ]
    return {
        "verification": {
            "model_index_sha256": "dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704"
        },
        "views": views,
        "plan": {
            "identity": {
                "model_id": "zai-org/GLM-5.3",
                "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
                "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
                "target_sm": "sm_121",
                "kernel_plugin_abi": 1,
                "checkpoint_storage_dtype": "fp8",
                "compute_dtype": "bf16",
                "accumulation_dtype": "fp32",
                "source_layout_sha256": "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
            },
            "nodes": [
                {
                    "node_id": "layer.0.attention_output",
                    "node_kind": "resident",
                    "kernel_plugin_abi": 1,
                    "kernel_id": "glm_moe_dsa.fp8_attention_output.v1",
                    "dependencies": ["layer.0.value_latent"],
                    "inputs": ["activation.layer.0.attention_value"],
                    "outputs": ["activation.layer.0.attention_output"],
                    "resident_views": [v["view_id"] for v in views],
                    "mutable_state": [],
                }
            ],
            "buffers": [
                {
                    "buffer_id": "activation.layer.0." + name,
                    "dtype": "bf16",
                    "element_bytes": 2,
                    "shape": shape,
                    "element_strides": strides,
                    "bytes": size,
                }
                for name, shape, strides, size in (
                    ("attention_value", [1, 64, 256], [16384, 256, 1], 32768),
                    ("attention_output", [1, 6144], [6144, 1], 12288),
                )
            ],
        },
    }


class AttentionOutputProbeTest(unittest.TestCase):
    def test_model_metadata_accepts_only_the_same_hf_repository_blob_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            snapshot = root / "cache" / "snapshots" / ("a" * 40)
            blobs = root / "cache" / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            blob = blobs / ("b" * 40)
            blob.write_bytes(b'{"fixture":true}')
            config = snapshot / "config.json"
            config.symlink_to("../../blobs/" + blob.name)
            self.assertEqual(probe.read_model_metadata(snapshot, "config.json"), b'{"fixture":true}')
            self.assertTrue(config.is_symlink())
            for target in (str(blob), "../../blobs/../outside", "../config.json"):
                config.unlink()
                config.symlink_to(target)
                with self.subTest(target=target), self.assertRaises(RuntimeError):
                    probe.read_model_metadata(snapshot, "config.json")

    def test_model_metadata_keeps_blob_and_artifact_boundaries_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plain = root / "plain"
            plain.mkdir()
            (plain / "config.json").write_bytes(b"regular metadata")
            self.assertEqual(probe.read_model_metadata(plain, "config.json"), b"regular metadata")
            with self.assertRaises(RuntimeError):
                probe.read_model_metadata(plain, "../config.json")
            snapshot = root / "cache" / "snapshots" / ("a" * 40)
            blobs = root / "cache" / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            blob = blobs / ("b" * 64)
            (snapshot / "config.json").symlink_to("../../blobs/" + blob.name)
            blob.symlink_to(plain / "config.json")
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                probe.read_model_metadata(snapshot, "config.json")
            blob.unlink()
            os.mkfifo(blob)
            with self.assertRaisesRegex(RuntimeError, "regular file"):
                probe.read_model_metadata(snapshot, "config.json")


    def test_failed_module_load_with_nonnull_handle_still_unloads(self):
        unloaded = []

        def load(handle, _payload):
            handle._obj.value = 123
            return 500

        def unexpected(*_args):
            self.fail("failed module load must not query a function or parameter")

        def unload(module):
            unloaded.append(module.value)
            return 0

        driver = SimpleNamespace(
            cuModuleLoadData=load,
            cuModuleGetFunction=unexpected,
            cuFuncGetParamInfo=unexpected,
            cuModuleUnload=unload,
        )
        with self.assertRaisesRegex(RuntimeError, "cuModuleLoadData failed: 500"):
            probe.query_compiled_parameters(driver, b"boundary-only", "entry", "gemm")
        self.assertEqual(unloaded, [123])

    def test_failed_module_load_with_null_handle_does_not_unload(self):
        def load(_handle, _payload):
            return 500

        def unexpected(*_args):
            self.fail("failed null module load must not query or unload")

        driver = SimpleNamespace(
            cuModuleLoadData=load,
            cuModuleGetFunction=unexpected,
            cuFuncGetParamInfo=unexpected,
            cuModuleUnload=unexpected,
        )
        with self.assertRaisesRegex(RuntimeError, "cuModuleLoadData failed: 500"):
            probe.query_compiled_parameters(driver, b"boundary-only", "entry", "gemm")

    def test_real_bound_receipt_still_rejects_bad_raw_and_nonregular_inputs(self):
        receipt = (
            Path(__file__).resolve().parents[3]
            / "reports/glm53-753b-plan-review/latent-bmm-measurement.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            raw = root / "input.bin"
            for payload, error in (
                (b"short", "input bytes"),
                (bytes(32768), "input SHA"),
            ):
                raw.write_bytes(payload)
                with (
                    self.subTest(error=error),
                    self.assertRaisesRegex(RuntimeError, error),
                ):
                    probe.bound_input(receipt, raw)
            link = root / "link.bin"
            link.symlink_to(raw)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                probe.bound_input(receipt, link)
            fifo = root / "fifo.bin"
            os.mkfifo(fifo)
            with self.assertRaisesRegex(RuntimeError, "regular file"):
                probe.bound_input(receipt, fifo)

    def test_success_exit_without_closed_worker_receipt_cannot_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = SimpleNamespace(
                output=root / "new",
                package=root,
                model_root=root,
                vllm_source=root,
                deepgemm_source=root,
                image_binding=root / "image.json",
                input_receipt=root / "receipt.json",
                input_raw=root / "input.bin",
                expected_model_root_sha256="dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704",
            )

            def child(command, **_):
                staging = Path(command[command.index("--output") + 1])
                (staging / "worker.json").write_bytes(b"{}")
                return SimpleNamespace(returncode=0)

            with (
                patch.object(probe.subprocess, "run", side_effect=child),
                self.assertRaisesRegex(RuntimeError, "worker_execution_completed"),
            ):
                probe.produce(args)
            self.assertFalse(args.output.exists())
            retained = list(root.glob(".new.o-proj-*"))
            self.assertEqual(len(retained), 1)
            self.assertFalse((retained[0] / "measurement.json").exists())
            self.assertTrue((retained[0] / "failure.json").is_file())

    def test_package_root_node_and_unique_view_identity_fail_closed(self):
        for change in (
            lambda p: p["verification"].update(model_index_sha256="a" * 64),
            lambda p: p["views"].append(copy.deepcopy(p["views"][0])),
            lambda p: p["plan"]["nodes"].append(copy.deepcopy(p["plan"]["nodes"][0])),
            lambda p: p["plan"]["nodes"][0].update(
                inputs=["activation.layer.0.ffn_input"]
            ),
            lambda p: p["plan"]["identity"].update(kernel_plugin_abi=True),
        ):
            package = package_metadata()
            change(package)
            with self.assertRaises(RuntimeError):
                probe.attention_output_package_inputs(package)

    def test_jit_rejects_unclaimed_cache_entry_duplicate_load_and_extra_phase_marker(
        self,
    ):
        log, sources = jit_protocol()
        extra = dict(sources)
        extra[Path("/capture/deepgemm-cache/cache/other/kernel.cu")] = "unclaimed"
        with self.assertRaisesRegex(RuntimeError, "cache closure"):
            probe.measurement_evidence(log, extra)
        duplicate = log.replace(
            END,
            "Loading CUBIN: /capture/deepgemm-cache/cache/gemm/kernel.cubin\n" + END,
        )
        for bad in (duplicate, BEGIN + log, log.replace(END, "")):
            with self.assertRaises(RuntimeError):
                probe.measurement_evidence(bad, sources)

    def test_allocation_observer_is_entered_inside_the_actual_gemm_delegate(self):
        active = []
        tensors = [SimpleNamespace(data_ptr=lambda p=p: p) for p in range(1, 7)]
        hidden, q, scale, weight, weight_scale, output = tensors
        allocation = object()  # External allocation identity, no tensor math.

        @contextmanager
        def mode():
            active.append(True)
            try:
                yield [allocation]
            finally:
                active.pop()

        def quant(*_, **__):
            self.assertFalse(active)
            return q, scale

        def gemm(*_, **__):
            self.assertEqual(active, [True])

        quant_module = SimpleNamespace(
            per_token_group_quant_fp8_packed_for_deepgemm=quant
        )
        gemm_module = SimpleNamespace(fp8_gemm_nt=gemm)
        with probe.observe_projection(
            hidden,
            {"weight": weight, "weight_scale": weight_scale},
            quant_module,
            gemm_module,
            allocation_capture=mode,
        ) as observed:
            pair = quant_module.per_token_group_quant_fp8_packed_for_deepgemm(
                hidden, group_size=128, use_ue8m0=True
            )
            gemm_module.fp8_gemm_nt(
                pair, (weight, weight_scale), output, is_deep_gemm_e8m0_used=True
            )
        self.assertEqual(observed["allocations"], [allocation])
        self.assertFalse(active)

    def test_failed_worker_keeps_diagnostics_and_never_publishes_a_final_directory(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = SimpleNamespace(
                output=root / "new",
                package=root,
                model_root=root,
                vllm_source=root,
                deepgemm_source=root,
                image_binding=root / "image.json",
                input_receipt=root / "receipt.json",
                input_raw=root / "input.bin",
                expected_model_root_sha256="dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704",
            )
            with (
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=9)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe.produce(args)
            self.assertFalse(args.output.exists())
            retained = list(root.glob(".new.o-proj-*"))
            self.assertEqual(len(retained), 1)
            self.assertFalse(
                json.loads((retained[0] / "failure.json").read_text())[
                    "measurement_completed"
                ]
            )
            self.assertTrue((retained[0] / "worker.stderr.log").is_file())
            self.assertGreater(run.call_args.kwargs["timeout"], 0)

    def test_compiled_abi_query_unloads_module_and_does_not_launch(self):
        layouts = [(i * 8, 8) for i in range(7)]
        layouts += [(56 + i * 4, 4) for i in range(6)]
        layouts += [(128 + i * 128, 128) for i in range(5)]
        events = []

        def load(handle, _payload):
            handle._obj.value = 100
            events.append("load")
            return 0

        def function(handle, _module, _symbol):
            handle._obj.value = 200
            return 0

        def parameter(_function, index, offset, size):
            if index == 18:
                return 1  # CUDA_ERROR_INVALID_VALUE: past final parameter.
            offset._obj.value, size._obj.value = layouts[index]
            return 0

        def unload(_module):
            events.append("unload")
            return 0

        driver = SimpleNamespace(
            cuModuleLoadData=load,
            cuModuleGetFunction=function,
            cuFuncGetParamInfo=parameter,
            cuModuleUnload=unload,
        )
        result = probe.query_compiled_parameters(
            driver, b"boundary-only", "entry", "gemm"
        )
        self.assertEqual(
            result["parameters"][-1], {"ordinal": 17, "offset": 640, "size": 128}
        )
        self.assertFalse(result["original_launch_argument_values_observed"])
        self.assertEqual(events, ["load", "unload"])
        driver.cuModuleGetFunction = lambda *_: 500
        with self.assertRaisesRegex(RuntimeError, "cuModuleGetFunction"):
            probe.query_compiled_parameters(driver, b"boundary-only", "entry", "gemm")
        self.assertEqual(events[-2:], ["load", "unload"])

    def test_measured_factor_and_geometry_come_from_this_phase_not_f1_prediction(self):
        log, sources = jit_protocol()
        evidence = probe.measurement_evidence(log, sources)
        self.assertEqual(evidence["observed_jit"]["split_k"], 2)
        self.assertEqual(
            evidence["observed_jit"]["split_k_workspace_bytes_from_observed_factor"],
            49152,
        )
        self.assertEqual(evidence["observed_jit"]["launches"][1]["grid"], [24, 1, 1])
        self.assertEqual(
            evidence["observed_jit"]["tma"][3]["global_dimensions"], [4, 32]
        )
        for changed in (
            log.replace("k=16384", "k=6144"),
            log.replace("4 32, shared", "4 4, shared"),
            log + LAUNCH,
            log.replace(BEGIN, "").replace(END, BEGIN + END),
        ):
            with self.subTest(changed=changed[:80]), self.assertRaises(RuntimeError):
                probe.measurement_evidence(changed, sources)

    def test_public_cli_rejects_invalid_input_without_creating_or_overwriting_output(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "receipt.json").write_bytes(b"{}")
            for existing in (False, True):
                output = root / ("existing" if existing else "new")
                if existing:
                    output.mkdir()
                    (output / "sentinel").write_bytes(b"keep")
                command = [
                    sys.executable,
                    probe.__file__,
                    "--expected-model-root-sha256",
                    "dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704",
                ]
                for name, path in {
                    "package": root,
                    "model-root": root,
                    "vllm-source": root,
                    "deepgemm-source": root,
                    "image-binding": root / "image.json",
                    "input-receipt": root / "receipt.json",
                    "input-raw": root / "input.bin",
                    "output": output,
                }.items():
                    command += ["--" + name, str(path)]
                result = subprocess.run(
                    command, capture_output=True, text=True, timeout=10, check=False
                )
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertFalse(json.loads(result.stdout)["measurement_completed"])
                if existing:
                    self.assertEqual((output / "sentinel").read_bytes(), b"keep")
                else:
                    self.assertFalse(output.exists())

    def test_observer_delegates_original_quant_and_gemm_arguments_unchanged(self):
        # External vLLM call boundaries only: no Torch math or synthetic result.
        values = [SimpleNamespace(data_ptr=lambda p=p: p) for p in range(100, 106)]
        hidden, q, scale, weight, weight_scale, output = values
        events = []

        def quant(*args, **kwargs):
            events.append(("quant", args, kwargs))
            return q, scale

        def gemm(*args, **kwargs):
            events.append(("gemm", args, kwargs))

        quant_module = SimpleNamespace(
            per_token_group_quant_fp8_packed_for_deepgemm=quant
        )
        gemm_module = SimpleNamespace(fp8_gemm_nt=gemm)
        with probe.observe_projection(
            hidden,
            {"weight": weight, "weight_scale": weight_scale},
            quant_module,
            gemm_module,
        ) as observed:
            pair = quant_module.per_token_group_quant_fp8_packed_for_deepgemm(
                hidden, group_size=128, use_ue8m0=True
            )
            gemm_module.fp8_gemm_nt(
                pair, (weight, weight_scale), output, is_deep_gemm_e8m0_used=True
            )
        self.assertIs(observed["quant"][0][1], scale)
        self.assertIs(observed["gemm"][0][2], output)
        self.assertIs(quant_module.per_token_group_quant_fp8_packed_for_deepgemm, quant)
        self.assertIs(gemm_module.fp8_gemm_nt, gemm)
        self.assertEqual(
            events,
            [
                ("quant", (hidden,), {"group_size": 128, "use_ue8m0": True}),
                (
                    "gemm",
                    ((q, scale), (weight, weight_scale), output),
                    {"is_deep_gemm_e8m0_used": True},
                ),
            ],
        )

    def test_only_the_bound_o_projection_views_are_selected(self):
        package = package_metadata()
        selected = probe.attention_output_package_inputs(package)
        self.assertEqual(list(selected), ["weight", "weight_scale"])
        for key, bad_value in (
            ("shape", [16384, 6144]),
            ("element_strides", [32, 1]),
            ("sha256", "a" * 64),
        ):
            bad = copy.deepcopy(package)
            bad["views"][1][key] = bad_value
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                probe.attention_output_package_inputs(bad)

    def test_candidate_scale_extends_only_zero_padding_without_reading_past_500(self):
        # Independent worked layout: first and last logical packed words.
        original = b"\x01\x02\x03\x04" + bytes(492) + b"\x05\x06\x07\x08"
        self.assertEqual(probe.prepare_candidate_scale(original), original + bytes(12))
        with self.assertRaisesRegex(RuntimeError, "padding"):
            probe.prepare_candidate_scale(original[:4] + b"x" + original[5:])

    def test_unbound_external_receipt_is_rejected_before_reading_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            receipt = root / "receipt.json"
            receipt.write_bytes(b"{}")
            with self.assertRaisesRegex(RuntimeError, "BMM receipt SHA"):
                probe.bound_input(receipt, root / "absent.bin")


if __name__ == "__main__":
    unittest.main()

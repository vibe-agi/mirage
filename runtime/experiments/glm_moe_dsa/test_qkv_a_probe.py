"""Host admission tests only; these literals are not GPU numerical evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import qkv_a_probe as probe

# Protocol examples transcribed from the pinned generator/printf format. They
# exercise admission only and are never written to a measurement directory.
GEMM_SOURCE = """
auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
    0, 1, 6144, 128, 128, 1, 128, 16, 128, 128, 128, 0, 5, 128, 256, 48,
    GemmType::Normal, false, cutlass::bfloat16_t,
    epilogue::transform::EpilogueIdentity, false, false, false, true, false, 128, 2
>);
"""
M2_GEMM_SOURCE = GEMM_SOURCE.replace("0, 1, 6144", "0, 2, 6144", 1)
OTHER_M2_GEMM_SOURCE = M2_GEMM_SOURCE.replace(
    "128, 16, 128, 128, 128, 0, 5", "128, 16, 64, 64, 64, 0, 10"
).replace("false, 128, 2", "false, 128, 1")
REDUCE_SOURCE = "auto ptr = &sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>;"
TMA_M1 = """Making TMA desc: global memory: 6144 2624, shared memory: 128 128, outer stride: 6144, swizzle: 128 (base: 0), elem size: 1, pointer: 4096
Making TMA desc: global memory: 6144 1, shared memory: 128 16, outer stride: 6144, swizzle: 128 (base: 0), elem size: 1, pointer: 8192
Making TMA desc: global memory: 2624 12, shared memory: 128 1, outer stride: 2624, swizzle: 0 (base: 0), elem size: 4, pointer: 12288
Making TMA desc: global memory: 4 12, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4, pointer: 16384
Making TMA desc: global memory: 2624 2624, shared memory: 16 128, outer stride: 2624, swizzle: 0 (base: 0), elem size: 2, pointer: 20480
"""
TMA_M2 = TMA_M1.replace("global memory: 6144 1,", "global memory: 6144 2,", 1)
JIT_LOG = """GemmDesc(gemm_type=0, m=2624, n=1, k=6144, cd_dtype=BFloat16): GemmConfig(PipelineConfig(smem_size=95616), split_k=1)
""" + TMA_M1 + """Launch kernel with {48, 1} x 384, shared memory: 95616 bytes, cluster: 1, pdl: 0, stream: 0
Launch kernel with {11, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 0
"""
M2_JIT_LOG = """GemmDesc(gemm_type=0, m=2624, n=2, k=6144, cd_dtype=BFloat16): GemmConfig(PipelineConfig(smem_size=95616), split_k=1)
""" + TMA_M2 + """Launch kernel with {48, 1} x 384, shared memory: 95616 bytes, cluster: 1, pdl: 0, stream: 7
Launch kernel with {21, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 7
"""


def package_metadata():
    identity = {
        "model_id": "zai-org/GLM-5.3",
        "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
        "graph_variant": "base-text-greedy-no-mtp-prefix-1-v1",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "fp8",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
    }
    views = []
    for name, dtype, size, shape, strides, length in (
        ("resident.embedding.weight", "bf16", 2, [154880, 6144], [6144, 1], 1903165440),
        ("resident.layer.0.input_norm.gamma", "bf16", 2, [6144], [1], 12288),
        (
            "resident.layer.0.qkv_a.weight",
            "fp8_e4m3",
            1,
            [2624, 6144],
            [6144, 1],
            16121856,
        ),
        (
            "resident.layer.0.qkv_a.inverse_scale",
            "int32",
            4,
            [2624, 12],
            [1, 2624],
            125952,
        ),
    ):
        views.append(
            {
                "view_id": name,
                "dtype": dtype,
                "element_bytes": size,
                "shape": shape,
                "element_strides": strides,
                "bytes": length,
                "length": length,
                "offset": 4096,
                "sha256": "a" * 64,
            }
        )
    node = {
        "node_id": "layer.0.qkv_a",
        "kernel_id": "glm_moe_dsa.fp8_qkv_a.v1",
        "inputs": ["activation.layer.0.attention_input"],
        "outputs": [
            "activation.layer.0.q_c",
            "activation.layer.0.kv_c",
            "activation.layer.0.k_pe",
        ],
        "resident_views": [views[2]["view_id"], views[3]["view_id"]],
    }
    embedding = {
        "node_id": "model.embedding",
        "kernel_id": "glm_moe_dsa.embedding.v1",
        "inputs": ["input.token_ids"],
        "outputs": ["activation.embedding"],
        "resident_views": [views[0]["view_id"]],
        "mutable_state": [],
    }
    norm = {
        "node_id": "layer.0.input_residual_rmsnorm",
        "kernel_id": "glm_moe_dsa.initialize_residual_rmsnorm.v1",
        "inputs": ["activation.embedding"],
        "outputs": ["activation.layer.0.attention_input"],
        "resident_views": [views[1]["view_id"]],
        "mutable_state": ["state.residual"],
    }
    node["mutable_state"] = []
    buffers = []
    for name, width in (
        ("activation.embedding", 6144),
        ("state.residual", 6144),
        ("activation.layer.0.attention_input", 6144),
        ("activation.layer.0.q_c", 2048),
        ("activation.layer.0.kv_c", 512),
        ("activation.layer.0.k_pe", 64),
    ):
        buffers.append(
            {
                "buffer_id": name,
                "dtype": "bf16",
                "shape": [1, width],
                "element_strides": [width, 1],
                "element_bytes": 2,
                "bytes": width * 2,
            }
        )
    return {
        "plan": {
            "identity": identity,
            "nodes": [embedding, norm, node],
            "buffers": buffers,
        },
        "views": views,
    }


def split_k_allocation(tokens=1, **changes):
    # Metadata-only stand-in for the external Torch allocation boundary;
    # deliberately has no clone, arithmetic or device-copy operations.
    allocation = SimpleNamespace(
        dtype="torch.float32",
        device="cuda:0",
        shape=(2, 2624, tokens),
        stride=lambda: (2624 * tokens, tokens, 1),
        storage_offset=lambda: 0,
        untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 20992 * tokens),
    )
    allocation.__dict__.update(changes)
    return allocation


class QkvProbeContractTest(unittest.TestCase):
    def test_split_k_capture_retains_the_original_allocation_without_copy(self):
        capture = probe.SplitKAllocationCapture()
        allocation = split_k_allocation()
        capture.observe(allocation)
        self.assertIs(capture.require(), allocation)

    def test_split_k_capture_rejects_missing_or_duplicate_allocation(self):
        capture = probe.SplitKAllocationCapture()
        with self.assertRaisesRegex(probe.QkvProbeError, "not observed"):
            capture.require()
        allocation = split_k_allocation()
        capture.observe(allocation)
        with self.assertRaisesRegex(probe.QkvProbeError, "multiple"):
            capture.observe(allocation)

    def test_split_k_capture_rejects_changed_allocation_metadata(self):
        for changes in (
            {"shape": (1, 2624, 1)},
            {"shape": (2, 1, 2624)},
            {"shape": (2.0, 2624, 1)},
            {"dtype": "torch.bfloat16"},
            {"device": "cpu"},
            {"device": "cuda:1"},
            {"stride": lambda: (2624, 2624, 1)},
            {"storage_offset": lambda: 1},
            {"untyped_storage": lambda: SimpleNamespace(nbytes=lambda: 21504)},
        ):
            capture = probe.SplitKAllocationCapture()
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(probe.QkvProbeError, "native split-K"):
                    capture.observe(split_k_allocation(**changes))
                with self.assertRaisesRegex(probe.QkvProbeError, "not observed"):
                    capture.require()

    def test_m2_split_k_and_full_input_scale_contracts(self):
        capture = probe.SplitKAllocationCapture(tokens=2)
        allocation = split_k_allocation(tokens=2)
        capture.observe(allocation)
        self.assertIs(capture.require(), allocation)
        scale = SimpleNamespace(
            dtype="torch.int32",
            device="cuda:0",
            shape=(2, 12),
            stride=lambda: (1, 4),
            storage_offset=lambda: 0,
            untyped_storage=lambda: SimpleNamespace(nbytes=lambda: 192),
        )
        probe._validate_input_scale(scale, 2)
        rows = [[1] * 12, [2] * 12, [0] * 12, [0] * 12]
        probe._validate_input_scale_rows(rows, 2)
        for changed_rows in (
            rows[:3],
            [*rows[:3], [0] * 11],
            [*rows[:3], [1] * 12],
        ):
            with self.subTest(rows=changed_rows), self.assertRaisesRegex(
                probe.QkvProbeError, "input scale"
            ):
                probe._validate_input_scale_rows(changed_rows, 2)
        for changes in (
            {"shape": (1, 12)},
            {"stride": lambda: (12, 1)},
            {"untyped_storage": lambda: SimpleNamespace(nbytes=lambda: 184)},
        ):
            changed = copy.copy(scale)
            changed.__dict__.update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(
                probe.QkvProbeError, "input scale"
            ):
                probe._validate_input_scale(changed, 2)

    def test_split_k_observer_is_scoped_and_delegates_without_tensor_math(self):
        active = []

        class Mode:
            def __enter__(self):
                active.append(self)

            def __exit__(self, *_):
                active.pop()

        allocation = split_k_allocation()

        def allocate():
            return allocation

        torch = SimpleNamespace(
            ops=SimpleNamespace(
                aten=SimpleNamespace(empty=SimpleNamespace(memory_format=allocate))
            )
        )
        # Only the external Torch mode boundary is doubled, not CUDA math.
        with patch.dict(
            sys.modules,
            {
                "torch": torch,
                "torch.utils._python_dispatch": SimpleNamespace(TorchDispatchMode=Mode),
            },
        ):
            with probe._capture_split_k(True) as capture:
                other = object()
                self.assertIs(active[-1].__torch_dispatch__(lambda: other, ()), other)
                self.assertIs(active[-1].__torch_dispatch__(allocate, ()), allocation)
            self.assertIs(capture.require(), allocation)
            self.assertEqual(active, [])
            with (
                self.assertRaisesRegex(probe.QkvProbeError, "not observed"),
                probe._capture_split_k(True),
            ):
                pass
            self.assertEqual(active, [])
            with (
                self.assertRaisesRegex(RuntimeError, "native failure"),
                probe._capture_split_k(True),
            ):
                raise RuntimeError("native failure")
            self.assertEqual(active, [])
        with (
            patch.dict(sys.modules, {"torch": None}),
            probe._capture_split_k(False) as capture,
        ):
            self.assertIsNone(capture)

    def test_measurement_does_not_require_optional_nvdisasm(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory) / "measurement")
            with (
                patch.dict(probe.os.environ, {"DG_JIT_DUMP_SASS": "1"}, clear=True),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as launch,
                self.assertRaisesRegex(probe.QkvProbeError, "native worker failed"),
            ):
                probe._parent(args)
            environment = launch.call_args.kwargs["env"]
            self.assertFalse("DG_JIT_DUMP_SASS" in environment)
            self.assertEqual(environment["DG_JIT_DEBUG"], "1")
            self.assertEqual(environment["DG_JIT_PRINT_COMPILER_COMMAND"], "1")

    def test_selects_final_physical_operands_without_repacking(self):
        package = package_metadata()
        selected = probe.qkv_package_inputs(package)
        self.assertEqual(
            list(selected), ["embedding", "gamma", "weight", "weight_scale"]
        )
        self.assertEqual(selected["weight_scale"]["element_strides"], [1, 2624])
        bad = copy.deepcopy(package)
        bad["views"][3]["element_strides"] = [12, 1]
        with self.assertRaisesRegex(probe.QkvProbeError, "weight_scale"):
            probe.qkv_package_inputs(bad)

    def test_package_reader_binding_matches_the_complete_shared_io_sources(self):
        sources = {
            probe._HERE
            / "verify_resident_operand_oracle.py": probe._PACKAGE_READER_SHA256,
            **{
                probe._HERE.parents[2] / "src/mirage" / name: digest
                for name, digest in probe._PACKAGE_IO_SHA256.items()
            },
        }
        self.assertEqual(len(sources), 4)
        for path, expected in sources.items():
            with self.subTest(source=path.name):
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(), expected
                )

    def test_split_k_requires_the_actual_reduce_source_and_launch(self):
        measured = probe.measurement_evidence(JIT_LOG, [GEMM_SOURCE, REDUCE_SOURCE])
        # get_best_config prints before split-K selection; its split_k=1 is not
        # evidence of the factor actually instantiated and executed.
        self.assertEqual(measured["split_k"], 2)
        self.assertEqual(measured["launches"][0]["grid"], [48, 1, 1])
        self.assertEqual(
            measured["split_k_workspace_bytes_from_observed_factor"], 20992
        )
        with self.assertRaisesRegex(probe.QkvProbeError, "reduce"):
            probe.measurement_evidence(JIT_LOG, [GEMM_SOURCE])

    def test_m2_selects_the_unique_qkv_source_and_validates_launch_and_tma(self):
        measured = probe.measurement_evidence(
            M2_JIT_LOG,
            [GEMM_SOURCE, OTHER_M2_GEMM_SOURCE, M2_GEMM_SOURCE, REDUCE_SOURCE],
            tokens=2,
        )
        self.assertEqual(measured["api_shape_mnk"], [2, 2624, 6144])
        self.assertEqual(measured["generated_template_arguments"][1], "2")
        self.assertEqual(measured["split_k"], 2)
        self.assertEqual(
            measured["split_k_workspace_bytes_from_observed_factor"], 41984
        )
        self.assertEqual(measured["launches"][1]["grid"], [21, 1, 1])
        self.assertEqual(measured["tma"][1]["global_dimensions"], [6144, 2])
        self.assertEqual(measured["tma"][3]["global_dimensions"], [4, 12])
        with self.assertRaises(probe.QkvProbeError):
            probe.measurement_evidence(
                M2_JIT_LOG, [GEMM_SOURCE, REDUCE_SOURCE], tokens=2
            )

    def test_rejects_changed_norm_semantics_and_typed_shapes(self):
        mutations = (
            lambda p: p["plan"]["nodes"][1].update(
                kernel_id="glm_moe_dsa.input_residual_rmsnorm.v1"
            ),
            lambda p: p["plan"]["nodes"][2].update(
                outputs=[
                    "activation.layer.0.kv_c",
                    "activation.layer.0.q_c",
                    "activation.layer.0.k_pe",
                ]
            ),
            lambda p: p["plan"]["buffers"][2].update(shape=[True, 6144]),
            lambda p: p["plan"]["identity"].update(
                graph_variant="base-text-greedy-no-mtp-v1"
            ),
            lambda p: p["views"].append(copy.deepcopy(p["views"][0])),
            lambda p: p["views"][2].update(shape=[2624, 6144.0]),
        )
        for mutate in mutations:
            package = package_metadata()
            mutate(package)
            with self.subTest(mutation=mutate), self.assertRaises(probe.QkvProbeError):
                probe.qkv_package_inputs(package)

    def test_cli_rejects_invalid_root_hash_before_importing_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(probe.__file__)),
                    "--package",
                    directory,
                    "--expected-model-root-sha256",
                    "invalid",
                    "--capture-split-k",
                    "--model-root",
                    directory,
                    "--vllm-source",
                    directory,
                    "--deepgemm-source",
                    directory,
                    "--image-binding",
                    directory,
                    "--output",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("external Model root", json.loads(result.stdout)["error"])
            self.assertNotIn("torch", result.stderr)
            self.assertFalse(output.exists())

    def test_cli_admits_only_m1_or_m2_before_importing_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(probe.__file__)),
                    "--tokens",
                    "3",
                    "--package",
                    directory,
                    "--expected-model-root-sha256",
                    "a" * 64,
                    "--model-root",
                    directory,
                    "--vllm-source",
                    directory,
                    "--deepgemm-source",
                    directory,
                    "--image-binding",
                    directory,
                    "--output",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("tokens", json.loads(result.stdout)["error"])
            self.assertNotIn("torch", result.stderr)
            self.assertFalse(output.exists())
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(probe.__file__)),
                    "--tokens",
                    "2",
                    "--package",
                    directory,
                    "--expected-model-root-sha256",
                    "a" * 64,
                    "--model-root",
                    directory,
                    "--vllm-source",
                    directory,
                    "--deepgemm-source",
                    directory,
                    "--image-binding",
                    directory,
                    "--output",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("capture-split-k", json.loads(result.stdout)["error"])
            self.assertFalse(output.exists())

    def test_missing_launch_or_pdl_enabled_never_counts_as_measurement(self):
        for log in (
            JIT_LOG.replace("pdl: 0", "pdl: 1"),
            JIT_LOG[: JIT_LOG.rfind("Launch kernel")],
            JIT_LOG.replace("m=2624, n=1", "m=4096, n=1"),
        ):
            with self.subTest(log=log), self.assertRaises(probe.QkvProbeError):
                probe.measurement_evidence(log, [GEMM_SOURCE, REDUCE_SOURCE])
        single = GEMM_SOURCE.replace("false, 128, 2", "false, 128, 1")
        log = JIT_LOG[: JIT_LOG.rfind("Launch kernel")]
        self.assertEqual(probe.measurement_evidence(log, [single])["split_k"], 1)

    def test_failed_worker_keeps_logs_without_a_success_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "new-output"
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(probe.__file__)),
                    "--package",
                    directory,
                    "--expected-model-root-sha256",
                    "a" * 64,
                    "--model-root",
                    directory,
                    "--vllm-source",
                    directory,
                    "--deepgemm-source",
                    directory,
                    "--image-binding",
                    directory,
                    "--output",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertFalse((output / "measurement.json").exists())
            self.assertFalse(
                json.loads((output / "failure.json").read_bytes())[
                    "measurement_completed"
                ]
            )
            self.assertTrue((output / "worker.stdout.log").is_file())
            self.assertTrue((output / "worker.stderr.log").is_file())
            # No CUDA/Torch double: invalid published/source inputs fail before
            # any GPU import or invocation in the real worker process.
            self.assertTrue((output / "worker.stdout.log").read_bytes())


if __name__ == "__main__":
    unittest.main()

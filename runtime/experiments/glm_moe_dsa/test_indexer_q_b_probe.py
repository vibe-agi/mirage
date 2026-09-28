"""Host admission/protocol checks, never a simulated numerical Oracle."""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import indexer_q_b_probe as probe
from test_q_b_probe import q_b_package, workspace_observation

# Source/log protocol literals, not an execution result or numerical Oracle.
GEMM = """auto ptr = &sm120_fp8_fp4_gemm_1d1d_impl<
0, 1, 2048, 128, 128, 1, 128, 16, 64, 64, 64, 0, 10, 128, 256, 48,
GemmType::Normal, false, cutlass::bfloat16_t,
epilogue::transform::EpilogueIdentity, false, false, false, true, false, 128, 1>;"""
CONFIG = """GemmDesc(gemm_type=0, m=4096, n=1, k=2048, num_sms=48): GemmConfig(layout=Layout(block_m=128, block_n=16, block_k=64), storage_config=StorageConfig(store_block_m=128, swizzle_a_mode=64, swizzle_b_mode=64, swizzle_cd_mode=0), pipeline_config=PipelineConfig(smem_size=98816, num_stages=10), launch_config=LaunchConfig(num_sms=48, num_threads=384, num_tma_threads=128, num_math_threads=256), split_k=1)
"""
TMA = """Making TMA desc: global memory: 2048 4096, shared memory: 64 128, outer stride: 2048, swizzle: 64 (base: 0), elem size: 1, pointer: 100
Making TMA desc: global memory: 2048 1, shared memory: 64 16, outer stride: 2048, swizzle: 64 (base: 0), elem size: 1, pointer: 200
Making TMA desc: global memory: 4096 4, shared memory: 128 1, outer stride: 4096, swizzle: 0 (base: 0), elem size: 4, pointer: 300
Making TMA desc: global memory: 4 4, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4, pointer: 400
Making TMA desc: global memory: 4096 4096, shared memory: 16 128, outer stride: 4096, swizzle: 0 (base: 0), elem size: 2, pointer: 500
"""
LAUNCH = "Launch kernel with {48, 1} x 384, shared memory: 98816 bytes, cluster: 1, pdl: 0, stream: 9\n"
REDUCE = "auto ptr = &sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>;"
REDUCE_LAUNCH = "Launch kernel with {16, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n"


def phase_log(source=GEMM, reduce=False, tokens=1):
    source = source.replace("0, 1, 2048", f"0, {tokens}, 2048")
    prep = Path("/fresh/cache/prep/kernel.cu")
    target = Path("/fresh/cache/indexer/kernel.cu")

    def generated(path, text):
        return (
            text
            + "\nRunning NVCC command: protocol-only\n"
            + f"Loading CUBIN: {path.with_name('kernel.cubin')}\n"
        )

    sources = {prep: "preparation kernel", target: source}
    log = generated(prep, sources[prep]) + probe.qb._MEASURE_BEGIN + "\n"
    log += (
        CONFIG.replace("n=1,", f"n={tokens},")
        + TMA.replace("global memory: 2048 1,", f"global memory: 2048 {tokens},")
        + generated(target, source)
        + LAUNCH
    )
    if reduce:
        path = Path("/fresh/cache/reduce/kernel.cu")
        sources[path] = REDUCE
        log += generated(path, REDUCE) + REDUCE_LAUNCH.replace(
            "{16, 1}", f"{{{16 * tokens}, 1}}"
        )
    return log + probe.qb._MEASURE_END + "\n", sources


def indexer_package():
    package = q_b_package()
    for role, dtype, width, shape, strides, size in (
        ("weight", "fp8_e4m3", 1, [4096, 2048], [2048, 1], 8388608),
        ("inverse_scale", "int32", 4, [4096, 4], [1, 4096], 65536),
    ):
        package["views"].append(
            {
                "view_id": "resident.layer.0.indexer.q_b." + role,
                "dtype": dtype,
                "element_bytes": width,
                "shape": shape,
                "element_strides": strides,
                "bytes": size,
                "length": size,
                "offset": 16384,
                "sha256": "b" * 64,
            }
        )
    package["plan"]["nodes"].extend(
        [
            {"node_id": "layer.0.q_latent"},
            {
                "node_id": "layer.0.indexer_q_b",
                "node_kind": "resident",
                "kernel_plugin_abi": 1,
                "kernel_id": "glm_moe_dsa.fp8_indexer_q_b.v1",
                "dependencies": ["layer.0.q_latent"],
                "inputs": ["activation.layer.0.normalized_q_c"],
                "outputs": ["activation.layer.0.raw_index_query"],
                "mutable_state": [],
                "resident_views": [v["view_id"] for v in package["views"][-2:]],
            },
        ]
    )
    package["plan"]["buffers"].append(
        {
            "buffer_id": "activation.layer.0.raw_index_query",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, 32, 128],
            "element_strides": [4096, 128, 1],
            "bytes": 8192,
        }
    )
    return package


class IndexerQBProbeTest(unittest.TestCase):
    def test_helpers_are_bound_to_the_current_reviewed_source(self):
        for name in ("q_b_probe.py", "qkv_a_probe.py"):
            self.assertEqual(
                probe.aot.file_sha256(probe._HERE / name), probe._HELPERS[name]
            )

    def test_m2_actual_template_workspace_and_output_do_not_require_a_c2_plan(self):
        before = indexer_package()
        self.assertEqual(set(probe.package_inputs(before)), {"weight", "weight_scale"})
        self.assertEqual(before["plan"]["buffers"][-1]["shape"], [1, 32, 128])
        self.assertEqual(probe.raw_bytes(2)["oracle_input_scale"], 56)
        self.assertEqual(probe.raw_bytes(2)["input_fp8"], 4096)
        self.assertEqual(probe.raw_bytes(2)["index_q"], 16384)
        for factor in (1, 2):
            log, sources = phase_log(
                GEMM.replace("false, 128, 1>", f"false, 128, {factor}>"),
                reduce=factor > 1,
                tokens=2,
            )
            measured, _ = probe.measurement_evidence(log, sources, tokens=2)
            self.assertEqual(measured["api_shape_mnk"], [2, 4096, 2048])
            self.assertEqual(measured["split_k"], factor)
            self.assertEqual(measured["output_tensor_bytes"], 16384)
            probe.qb.close_workspace_observation(
                workspace_observation(factor, 4096), measured, 2
            )
            self.assertEqual(
                measured["split_k_workspace_bytes_observed"], 65536 if factor > 1 else 0
            )
            with self.assertRaises(RuntimeError):
                probe.measurement_evidence(log, sources)  # M2 must be explicit.
            with self.assertRaises(RuntimeError):
                probe.measurement_evidence(
                    log.replace("n=2,", "n=1,"), sources, tokens=2
                )
            if factor > 1:
                self.assertEqual(measured["launches"][1]["grid"], [32, 1, 1])
                with self.assertRaises(RuntimeError):
                    probe.measurement_evidence(
                        log.replace("{32, 1}", "{16, 1}"), sources, tokens=2
                    )
                with self.assertRaises(RuntimeError):
                    probe.qb.close_workspace_observation(
                        workspace_observation(2, 16384), measured, 2
                    )

    def test_cli_missing_input_retains_failure_logs_without_success_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "new-output"
            command = [sys.executable, probe.__file__, "--output", str(output)]
            for name in (
                "package",
                "model-root",
                "vllm-source",
                "deepgemm-source",
                "image-binding",
                "norm-receipt",
            ):
                command.extend(["--" + name, str(root / "absent")])
            for digest in ("invalid", "a" * 64):
                child = subprocess.run(
                    command + ["--expected-model-root-sha256", digest],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=15,
                )
                self.assertEqual(child.returncode, 1, child.stderr)
                self.assertFalse(json.loads(child.stdout)["measurement_completed"])
                self.assertFalse(output.exists())
            stages = list(root.glob(".new-output.indexer_q_b-*"))
            self.assertEqual(len(stages), 1)
            self.assertFalse((stages[0] / "measurement.json").exists())
            self.assertTrue((stages[0] / "worker.stdout.log").is_file())
            self.assertTrue((stages[0] / "worker.stderr.log").is_file())
            self.assertFalse(
                json.loads((stages[0] / "failure.json").read_bytes())[
                    "measurement_completed"
                ]
            )

    def test_actual_template_factor_and_launch_are_not_inherited_from_q_b(self):
        single, phases = probe.measurement_evidence(*phase_log())
        self.assertEqual(single["api_shape_mnk"], [1, 4096, 2048])
        self.assertEqual(single["split_k"], 1)
        self.assertEqual(single["split_k_workspace_bytes_from_observed_factor"], 0)
        self.assertEqual(single["output_tensor_bytes"], 8192)
        self.assertEqual(len(phases["preparation"]["sources"]), 1)
        self.assertEqual(single["tma"][3]["global_dimensions"], [4, 4])
        split, _ = probe.measurement_evidence(
            *phase_log(GEMM.replace("false, 128, 1>", "false, 128, 2>"), True)
        )
        self.assertEqual(split["split_k"], 2)
        self.assertEqual(split["split_k_workspace_bytes_from_observed_factor"], 32768)
        self.assertEqual(split["launches"][1]["grid"], [16, 1, 1])
        log, sources = phase_log()
        for bad_log, bad_sources in (
            (log.replace(probe.qb._MEASURE_BEGIN + "\n", ""), sources),
            (log + probe.qb._MEASURE_END + "\n", sources),
            (log.replace(CONFIG, CONFIG * 2), sources),
            (log.replace("m=4096, n=1", "m=16384, n=1"), sources),
            (log.replace("global memory: 4 4", "global memory: 1 4"), sources),
            (log.replace("pdl: 0", "pdl: 1"), sources),
            (log.replace("x 384", "x 256"), sources),
            (
                log.replace(LAUNCH, LAUNCH + "Launch kernel with unrecognized ABI\n"),
                sources,
            ),
            (log.replace("block_k=64", "block_k=128"), sources),
            phase_log(GEMM.replace("false, 128, 1>", "false, 128, 2>")),
            phase_log(GEMM, True),
        ):
            with self.subTest(log=bad_log), self.assertRaises(RuntimeError):
                probe.measurement_evidence(bad_log, bad_sources)

    def test_selects_exact_published_indexer_operands_and_original_plan_input(self):
        package = indexer_package()
        before = copy.deepcopy(package)
        selected = probe.package_inputs(package)
        self.assertEqual(list(selected), ["weight", "weight_scale"])
        self.assertIs(selected["weight_scale"], package["views"][-1])
        self.assertEqual(package, before)
        for mutate in (
            lambda p: p["views"][-1].update(element_strides=[4, 1]),
            lambda p: p["views"][-2].update(shape=[4096, 2048.0]),
            lambda p: p["views"].append(copy.deepcopy(p["views"][-1])),
            lambda p: p["plan"]["nodes"][-1].update(kernel_plugin_abi=True),
            lambda p: p["plan"]["nodes"][-1].update(inputs=["activation.layer.0.q_c"]),
            lambda p: p["plan"]["nodes"][-1].update(mutable_state=["state.residual"]),
            lambda p: p["plan"]["buffers"][-1].update(shape=[1, 64, 64]),
        ):
            bad = copy.deepcopy(package)
            mutate(bad)
            with self.subTest(mutation=mutate), self.assertRaises(RuntimeError):
                probe.package_inputs(bad)


if __name__ == "__main__":
    unittest.main()

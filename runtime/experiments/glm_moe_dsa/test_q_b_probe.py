"""Host admission/protocol tests only; no synthetic GPU numerical Oracle."""

import argparse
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

import q_b_probe as probe
from test_qkv_a_probe import package_metadata

# Transcribed external log/template protocol, NOT measured GPU configurations.
GEMM = """auto ptr = &sm120_fp8_fp4_gemm_1d1d_impl<
0, 1, 2048, 128, 128, 1, 128, 16, 128, 128, 128, 0, 5, 128, 256, 48,
GemmType::Normal, false, cutlass::bfloat16_t,
epilogue::transform::EpilogueIdentity, false, false, false, true, false, 128, 1>;"""
CONFIG = """GemmDesc(gemm_type=0, m=16384, n=1, k=2048, num_sms=48): GemmConfig(layout=Layout(block_m=128, block_n=16, block_k=128), storage_config=StorageConfig(store_block_m=128, swizzle_a_mode=128, swizzle_b_mode=128, swizzle_cd_mode=0), pipeline_config=PipelineConfig(smem_size=95616, num_stages=5), launch_config=LaunchConfig(num_sms=48, num_threads=384, num_tma_threads=128, num_math_threads=256), split_k=1)
"""
TMA = """Making TMA desc: global memory: 2048 16384, shared memory: 128 128, outer stride: 2048, swizzle: 128 (base: 0), elem size: 1, pointer: 100
Making TMA desc: global memory: 2048 1, shared memory: 128 16, outer stride: 2048, swizzle: 128 (base: 0), elem size: 1, pointer: 200
Making TMA desc: global memory: 16384 4, shared memory: 128 1, outer stride: 16384, swizzle: 0 (base: 0), elem size: 4, pointer: 300
Making TMA desc: global memory: 4 4, shared memory: 16 1, outer stride: 4, swizzle: 0 (base: 0), elem size: 4, pointer: 400
Making TMA desc: global memory: 16384 16384, shared memory: 16 128, outer stride: 16384, swizzle: 0 (base: 0), elem size: 2, pointer: 500
"""
LAUNCH = "Launch kernel with {48, 1} x 384, shared memory: 95616 bytes, cluster: 1, pdl: 0, stream: 9\n"
REDUCE = "auto ptr = &sm120_split_k_reduce_impl<cutlass::bfloat16_t, 2>;"
REDUCE_LAUNCH = "Launch kernel with {64, 1} x 256, shared memory: 0 bytes, cluster: 0, pdl: 0, stream: 9\n"
BEGIN = "MIRAGE_Q_B_MEASUREMENT_BEGIN\n"
END = "MIRAGE_Q_B_MEASUREMENT_END\n"


def jit_log(path, source, config=CONFIG, tma=TMA, launch=LAUNCH):
    return (
        config
        + tma
        + source
        + "\nRunning NVCC command: protocol-only command\n"
        + f"Loading CUBIN: {path.with_name('kernel.cubin')}\n"
        + launch
    )


def q_b_package():
    package = package_metadata()
    for role, dtype, width, shape, strides, size in (
        ("weight", "fp8_e4m3", 1, [16384, 2048], [2048, 1], 33554432),
        ("inverse_scale", "int32", 4, [16384, 4], [1, 16384], 262144),
    ):
        package["views"].append(
            {
                "view_id": "resident.layer.0.q_b." + role,
                "dtype": dtype,
                "element_bytes": width,
                "shape": shape,
                "element_strides": strides,
                "bytes": size,
                "length": size,
                "offset": 8192,
                "sha256": "a" * 64,
            }
        )
    package["plan"]["nodes"].extend(
        [
            {"node_id": "layer.0.full_indexer_kw"},
            {
                "node_id": "layer.0.norm_rope_cache",
                "kernel_id": "glm_moe_dsa.fused_norm_rope_cache.v1",
                "outputs": ["activation.layer.0.normalized_q_c"],
            },
            {
                "node_id": "layer.0.q_b",
                "node_kind": "resident",
                "kernel_plugin_abi": 1,
                "kernel_id": "glm_moe_dsa.fp8_q_b.v1",
                "dependencies": ["layer.0.norm_rope_cache"],
                "inputs": ["activation.layer.0.normalized_q_c"],
                "outputs": ["activation.layer.0.q"],
                "mutable_state": [],
                "resident_views": [v["view_id"] for v in package["views"][-2:]],
            },
        ]
    )
    for name, shape, strides, size in (
        ("normalized_q_c", [1, 2048], [2048, 1], 4096),
        ("q", [1, 64, 256], [16384, 256, 1], 32768),
    ):
        package["plan"]["buffers"].append(
            {
                "buffer_id": "activation.layer.0." + name,
                "dtype": "bf16",
                "element_bytes": 2,
                "shape": shape,
                "element_strides": strides,
                "bytes": size,
            }
        )
    return package


def workspace_observation(factor, width):
    # Allocator protocol data only; never a numerical GPU result.
    return {
        "workspace_observation": {
            "enabled": True,
            "allocation_lifetime_extended": False,
            "allocations": [
                {
                    "dtype": "torch.float32",
                    "device": "cuda:0",
                    "shape": [factor, width, 2],
                    "element_strides": [width * 2, 2, 1],
                    "storage_offset": 0,
                    "storage_bytes": factor * width * 2 * 4,
                    "device_pointer": 1024,
                    "storage_base_pointer": 1024,
                }
            ]
            if factor > 1
            else [],
        },
        "deepgemm_source_files": {probe._GEMM_RUNTIME_SOURCE: "a" * 64},
    }


class QBProbeTest(unittest.TestCase):
    def test_workspace_observer_delegates_original_call_without_retaining_storage(self):
        active = []

        class Mode:
            def __enter__(self):
                active.append(self)

            def __exit__(self, *_):
                active.pop()

        row = workspace_observation(2, 16384)["workspace_observation"]["allocations"][0]
        allocation = SimpleNamespace(
            dtype=row["dtype"],
            device=row["device"],
            shape=row["shape"],
            stride=lambda: row["element_strides"],
            storage_offset=lambda: 0,
            data_ptr=lambda: 1024,
            untyped_storage=lambda: SimpleNamespace(
                nbytes=lambda: row["storage_bytes"], data_ptr=lambda: 1024
            ),
        )

        def allocate():
            return allocation

        torch = SimpleNamespace(
            ops=SimpleNamespace(
                aten=SimpleNamespace(empty=SimpleNamespace(memory_format=allocate))
            )
        )
        # Only the external dispatch protocol is doubled, never device arithmetic.
        with patch.dict(
            sys.modules,
            {
                "torch": torch,
                "torch.utils._python_dispatch": SimpleNamespace(TorchDispatchMode=Mode),
            },
        ):
            with probe.observe_gemm_workspace(2) as observations:
                self.assertIs(active[-1].__torch_dispatch__(allocate, ()), allocation)
                other = object()
                self.assertIs(active[-1].__torch_dispatch__(lambda: other, ()), other)
            self.assertEqual(observations, [row])
            self.assertEqual(active, [])
            with (
                self.assertRaisesRegex(RuntimeError, "upstream error"),
                probe.observe_gemm_workspace(2),
            ):
                raise RuntimeError("upstream error")
            self.assertEqual(active, [])
        with (
            patch.dict(sys.modules, {"torch": None}),
            probe.observe_gemm_workspace(1) as observations,
        ):
            self.assertEqual(observations, [])

    def test_preparation_jit_is_retained_but_not_misidentified_as_measured_q_b(self):
        preparation = Path("/fresh/cache/preparation/kernel.cu")
        measured = Path("/fresh/cache/q_b/kernel.cu")
        prep_source = GEMM.replace("0, 1, 2048", "0, 28672, 512")
        prep_log = jit_log(
            preparation,
            prep_source,
            CONFIG.replace("m=16384, n=1, k=2048", "m=512, n=28672, k=512"),
        )
        target_log = jit_log(measured, GEMM)
        sources = {preparation: prep_source, measured: GEMM}
        phases = probe.jit_phases(
            prep_log + BEGIN + target_log + END + "worker retired\n", sources
        )
        self.assertEqual(phases["preparation"]["sources"], [preparation])
        self.assertEqual(phases["preparation"]["log"], prep_log)
        self.assertEqual(phases["measured"]["sources"], [measured])
        self.assertEqual(phases["measured"]["log"], target_log)
        evidence = probe.measurement_evidence(
            phases["measured"]["log"],
            [sources[path] for path in phases["measured"]["sources"]],
        )
        self.assertEqual(evidence["effective_shape_mnk"], [16384, 1, 2048])
        self.assertEqual(evidence["split_k"], 1)

    def test_measured_phase_rejects_ambiguous_boundaries_and_cache_attribution(self):
        source = Path("/fresh/cache/q_b/kernel.cu")
        target_log = jit_log(source, GEMM)
        valid = BEGIN + target_log + END
        for log, sources in (
            (target_log, {source: GEMM}),
            (BEGIN + target_log, {source: GEMM}),
            (target_log + END, {source: GEMM}),
            (BEGIN + valid, {source: GEMM}),
            (valid + END, {source: GEMM}),
            (END + target_log + BEGIN, {source: GEMM}),
            ("embedded " + valid, {source: GEMM}),
            (valid + LAUNCH, {source: GEMM}),
            (valid.replace("/q_b/", "/unknown/"), {source: GEMM}),
            (BEGIN + target_log * 2 + END, {source: GEMM}),
            (target_log + BEGIN + target_log + END, {source: GEMM}),
            (GEMM + "\n" + valid.replace(GEMM, ""), {source: GEMM}),
            (valid, {source: GEMM, Path("/fresh/cache/unclaimed/kernel.cu"): REDUCE}),
        ):
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                probe.jit_phases(log, sources)
        # An extra GEMM inside the marker cannot be hidden by taking the last one.
        phases = probe.jit_phases(BEGIN + CONFIG + target_log + END, {source: GEMM})
        with self.assertRaisesRegex(RuntimeError, "one actual GEMM config"):
            probe.measurement_evidence(phases["measured"]["log"], [GEMM])

    def test_phase_marker_flushes_real_c_stdio_before_each_python_marker(self):
        program = """import ctypes
import q_b_probe as probe
native = ctypes.CDLL(None)
native.printf(ctypes.c_char_p(b'preparation\\n'))
probe._phase_marker(probe._MEASURE_BEGIN)
native.printf(ctypes.c_char_p(b'measured\\n'))
probe._phase_marker(probe._MEASURE_END)
"""
        child = subprocess.run(
            [sys.executable, "-c", program],
            cwd=Path(probe.__file__).parent,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(child.stdout, "preparation\n" + BEGIN + "measured\n" + END)

    def test_worker_clears_inherited_dg_and_vendor_loggers_without_changing_workspace(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = SimpleNamespace(
                package=root,
                model_root=root,
                vllm_source=root,
                deepgemm_source=root,
                image_binding=root,
                norm_receipt=root,
                output=root / "output",
                expected_model_root_sha256="a" * 64,
                tokens=1,
                norm_receipt_sha256=None,
            )
            inherited = {
                "DG_JIT_DUMP_SASS": "1",
                "DG_UNKNOWN_SWITCH": "x",
                "CUBLAS_LOGINFO_DBG": "1",
                "CUBLAS_LOGDEST_DBG": "/unowned/log",
                "CUBLASLT_LOG_LEVEL": "5",
                "CUBLASLT_LOG_FILE": "/unowned/lt-log",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
            with (
                patch.dict(probe.os.environ, inherited, clear=True),
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            environment = run.call_args.kwargs["env"]
            for name in inherited:
                if name != "CUBLAS_WORKSPACE_CONFIG":
                    self.assertFalse(name in environment, name)
            self.assertEqual(environment["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertEqual(environment["DG_PRINT_CONFIGS"], "1")
            self.assertFalse(args.output.exists())

    def test_m1_default_and_explicit_m2_are_forwarded_to_the_fresh_worker(self):
        parser = argparse.ArgumentParser()
        probe.token_arguments(parser)
        self.assertEqual(parser.parse_args([]).tokens, 1)
        self.assertEqual(
            probe._norm_sha(parser.parse_args([])), probe._NORM_RECEIPT_SHA256
        )
        args = parser.parse_args(["--tokens", "2"])
        self.assertEqual(probe._norm_sha(args), probe._M2_NORM_RECEIPT_SHA256[0])
        for tokens in (0, 3, True, 2.0, "2"):
            with self.subTest(tokens=tokens), self.assertRaises(RuntimeError):
                probe.scale_layout(tokens)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            args = SimpleNamespace(
                **{name: root for name in probe._PATH_ARGS},
                expected_model_root_sha256=probe._MODEL_ROOT_SHA256,
                tokens=2,
                norm_receipt_sha256=probe._M2_NORM_RECEIPT_SHA256[1],
            )
            args.output = root / "m2-output"
            with (
                patch.object(
                    probe.subprocess, "run", return_value=SimpleNamespace(returncode=1)
                ) as run,
                self.assertRaisesRegex(RuntimeError, "worker failed"),
            ):
                probe._parent(args)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--tokens") + 1], "2")
            self.assertEqual(
                command[command.index("--norm-receipt-sha256") + 1],
                probe._M2_NORM_RECEIPT_SHA256[1],
            )

    def test_cli_failure_never_publishes_measurement_and_retains_worker_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "new-output"
            command = [
                sys.executable,
                str(Path(probe.__file__)),
                "--output",
                str(output),
            ]
            for name in (
                "package",
                "model-root",
                "vllm-source",
                "deepgemm-source",
                "image-binding",
                "norm-receipt",
            ):
                command.extend(["--" + name, str(root / "absent")])
            invalid = subprocess.run(
                command + ["--expected-model-root-sha256", "invalid"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(invalid.returncode, 1, invalid.stderr)
            self.assertIn("external Model root", json.loads(invalid.stdout)["error"])
            self.assertFalse(output.exists())
            failed = subprocess.run(
                command + ["--expected-model-root-sha256", "a" * 64],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            self.assertEqual(failed.returncode, 1, failed.stderr)
            self.assertFalse(json.loads(failed.stdout)["measurement_completed"])
            self.assertFalse(output.exists())
            stages = list(root.glob(".new-output.q_b-*"))
            self.assertEqual(len(stages), 1)
            self.assertFalse((stages[0] / "measurement.json").exists())
            self.assertTrue((stages[0] / "worker.stdout.log").is_file())
            self.assertTrue((stages[0] / "worker.stderr.log").is_file())
            self.assertFalse(
                json.loads((stages[0] / "failure.json").read_bytes())[
                    "measurement_completed"
                ]
            )

    def test_jit_factor_is_observed_not_inherited_from_qkv_or_preselection_log(self):
        single = probe.measurement_evidence(CONFIG + TMA + LAUNCH, [GEMM])
        self.assertEqual(single["split_k"], 1)
        self.assertEqual(single["split_k_workspace_bytes_from_observed_factor"], 0)
        self.assertTrue(single["ab_swap"])
        self.assertEqual(single["tma"][3]["global_dimensions"], [4, 4])
        split_source = GEMM.replace("false, 128, 1>", "false, 128, 2>")
        split = probe.measurement_evidence(
            CONFIG + TMA + LAUNCH + REDUCE_LAUNCH, [split_source, REDUCE]
        )
        self.assertEqual(split["split_k"], 2)
        self.assertEqual(split["split_k_workspace_bytes_from_observed_factor"], 131072)
        for log, sources in (
            (CONFIG + TMA + LAUNCH, [split_source, REDUCE]),
            (CONFIG + TMA + LAUNCH + REDUCE_LAUNCH, [split_source]),
            (CONFIG + TMA + LAUNCH + REDUCE_LAUNCH, [GEMM, REDUCE]),
            (CONFIG + TMA + LAUNCH.replace("pdl: 0", "pdl: 1"), [GEMM]),
            (CONFIG + TMA + LAUNCH.replace("x 384", "x 256"), [GEMM]),
            (
                CONFIG
                + TMA.replace("global memory: 4 4", "global memory: 1 4")
                + LAUNCH,
                [GEMM],
            ),
            (CONFIG.replace("block_m=128", "block_m=64") + TMA + LAUNCH, [GEMM]),
            (CONFIG + TMA + LAUNCH, [GEMM.replace("0, 1, 2048", "0, 1, 6144")]),
        ):
            with (
                self.subTest(log=log, sources=sources),
                self.assertRaises(RuntimeError),
            ):
                probe.measurement_evidence(log, sources)

    def test_m2_template_launch_and_observed_workspace_close_for_each_real_factor(self):
        config = CONFIG.replace("n=1,", "n=2,")
        tma = TMA.replace("global memory: 2048 1,", "global memory: 2048 2,")
        for factor in (1, 2, 4):
            source = GEMM.replace("0, 1, 2048", "0, 2, 2048").replace(
                "false, 128, 1>", f"false, 128, {factor}>"
            )
            reduce = REDUCE.replace("_t, 2>", f"_t, {factor}>")
            log = config + tma + LAUNCH
            sources = [source]
            if factor > 1:
                sources.append(reduce)
                log += REDUCE_LAUNCH.replace("{64, 1}", "{128, 1}")
            measured = probe.measurement_evidence(log, sources, tokens=2)
            self.assertEqual(measured["api_shape_mnk"], [2, 16384, 2048])
            self.assertEqual(measured["split_k"], factor)
            self.assertEqual(measured["output_tensor_bytes"], 65536)
            result = workspace_observation(factor, 16384)
            probe.close_workspace_observation(result, measured, 2)
            self.assertEqual(
                measured["split_k_workspace_bytes_observed"],
                factor * 16384 * 2 * 4 if factor > 1 else 0,
            )
            self.assertTrue(measured["scratch_allocator_observation_enabled"])
            self.assertEqual(measured["scratch_allocation_observed"], factor > 1)
            for bad_log, bad_sources in (
                (log.replace("n=2,", "n=1,"), sources),
                (log, [item.replace("0, 2, 2048", "0, 1, 2048") for item in sources]),
                (log + "Launch kernel with unknown protocol\n", sources),
            ):
                with self.assertRaises(RuntimeError):
                    probe.measurement_evidence(bad_log, bad_sources, tokens=2)
            if factor > 1:
                for change in (
                    lambda r: r["workspace_observation"].update(allocations=[]),
                    lambda r: r["workspace_observation"]["allocations"].append(
                        copy.deepcopy(r["workspace_observation"]["allocations"][0])
                    ),
                    lambda r: r["workspace_observation"]["allocations"][0].update(
                        shape=[2, 2624, 2]
                    ),
                    lambda r: r["workspace_observation"]["allocations"][0].update(
                        storage_bytes=0
                    ),
                    lambda r: r["workspace_observation"]["allocations"][0].update(
                        element_strides=[16384, 1, 1]
                    ),
                ):
                    bad = copy.deepcopy(result)
                    change(bad)
                    with self.assertRaises(RuntimeError):
                        probe.close_workspace_observation(bad, measured, 2)
                with self.assertRaises(RuntimeError):
                    probe.measurement_evidence(
                        log.replace("{128, 1}", "{64, 1}"), sources, tokens=2
                    )
            else:
                with self.assertRaises(RuntimeError):
                    probe.close_workspace_observation(
                        workspace_observation(2, 16384), measured, 2
                    )

    def test_norm_input_is_bound_to_external_receipt_and_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            raw = b"\x80\x3f" * 2048  # Host BF16 file validation, not a math Oracle.
            document = {
                "measurement_completed": True,
                "worker_execution_completed": True,
                "expected_model_root_sha256": "a" * 64,
                "artifacts": {
                    "normalized_q_c": {
                        "role": "normalized_q_c",
                        "file": "normalized_q_c.bin",
                        "dtype": "torch.bfloat16",
                        "shape": [1, 2048],
                        "element_strides": [2048, 1],
                        "storage_offset": 0,
                        "storage_bytes": 4096,
                        "bytes": 4096,
                        "finite": True,
                        "sha256": probe.aot.sha256(raw),
                    }
                },
            }
            receipt = root / "receipt.json"
            encoded = json.dumps(document).encode()
            receipt.write_bytes(encoded)
            (root / "normalized_q_c.bin").write_bytes(raw)
            bound, payload = probe.norm_input(
                receipt, probe.aot.sha256(encoded), "a" * 64
            )
            self.assertEqual(payload, raw)
            self.assertEqual(bound["receipt_sha256"], probe.aot.sha256(encoded))
            with self.assertRaises(RuntimeError):
                probe.norm_input(receipt, "b" * 64, "a" * 64)
            with self.assertRaises(RuntimeError):
                probe.norm_input(receipt, probe.aot.sha256(encoded), "b" * 64)
            for payload in (raw[:-1], b"\x80\x7f" + raw[2:]):
                (root / "normalized_q_c.bin").write_bytes(payload)
                document["artifacts"]["normalized_q_c"]["sha256"] = probe.aot.sha256(
                    payload
                )
                encoded = json.dumps(document).encode()
                receipt.write_bytes(encoded)
                with self.assertRaises(RuntimeError):
                    probe.norm_input(receipt, probe.aot.sha256(encoded), "a" * 64)

    def test_m2_norm_receipt_admission_uses_frozen_suffix_artifact_and_physical_view(
        self,
    ):
        # File-admission fixture only. Frozen production SHA pins are changed
        # explicitly inside the test; this is never an alternate math Oracle.
        raw = b"\x80\x3f" * 4096
        document = {
            "schema_version": 1,
            "kind": "glm53-753b-target-layer0-m2-norm-rope-suffix-reference",
            "status": "reference-complete",
            "scope": {
                "offline_only": True,
                "online_runtime_dependency": False,
                "layer_id": 0,
                "prefix_recomputed": False,
                "real_m2_suffix_calls": 1,
                "thresholds_relaxed": False,
                "native_plugin_parity_claimed": False,
            },
            "fixture": {
                "token_ids": [358, 2776],
                "positions": [2048, 2049],
                "slot_mapping": [2048, 2049],
                "prefix_length": 2048,
            },
            "target": {
                "model_id": "zai-org/GLM-5.3",
                "revision": "187fb9fff6319062325ff825627ef6db084d9bc6",
            },
            "implementation": {
                "runner_sha256": probe._M2_NORM_SOURCE_SHA256,
                "worker_reference_profile": {"host_protocol_only": True},
            },
            "artifacts": {
                "normalized_q_c": {
                    "file": "normalized-q-c.bin",
                    "dtype": "BF16",
                    "shape": [2, 2048],
                    "element_strides": [2048, 1],
                    "bytes": 8192,
                    "sha256": probe.aot.sha256(raw),
                }
            },
            "physical_views": {
                "normalized_q_c": {
                    "element_strides": [2048, 1],
                    "storage_bytes": 8192,
                    "storage_offset": 0,
                }
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            receipt, artifact = root / "receipt.json", root / "normalized-q-c.bin"

            def admit(doc, payload=raw, model_root=probe._MODEL_ROOT_SHA256):
                encoded = json.dumps(doc).encode()
                receipt.write_bytes(encoded)
                artifact.write_bytes(payload)
                digest = probe.aot.sha256(encoded)
                with (
                    patch.object(probe, "_M2_NORM_RECEIPT_SHA256", (digest,)),
                    patch.object(
                        probe,
                        "_M2_NORM_INPUT_SHA256",
                        doc["artifacts"]["normalized_q_c"]["sha256"],
                    ),
                ):
                    return probe.norm_input(receipt, digest, model_root, tokens=2)

            binding, observed = admit(document)
            self.assertEqual(observed, raw)
            self.assertEqual(
                binding["physical_view"], document["physical_views"]["normalized_q_c"]
            )
            self.assertEqual(
                binding["worker_reference_profile"],
                document["implementation"]["worker_reference_profile"],
            )
            with self.assertRaisesRegex(RuntimeError, "frozen Norm/RoPE"):
                probe.norm_input(
                    receipt,
                    binding["receipt_sha256"],
                    probe._MODEL_ROOT_SHA256,
                    tokens=2,
                )
            with self.assertRaises(RuntimeError):
                admit(document, model_root="b" * 64)
            for change in (
                lambda d: d["scope"].update(thresholds_relaxed=True),
                lambda d: d["fixture"].update(token_ids=[42, 43]),
                lambda d: d["fixture"].update(positions=[0, 1]),
                lambda d: d["target"].update(model_id="different"),
                lambda d: d["implementation"].update(runner_sha256="b" * 64),
                lambda d: d["artifacts"]["normalized_q_c"].update(
                    file="../normalized-q-c.bin"
                ),
                lambda d: d["artifacts"]["normalized_q_c"].update(shape=[1, 4096]),
                lambda d: d["physical_views"]["normalized_q_c"].update(
                    storage_offset=1
                ),
                lambda d: d["physical_views"]["normalized_q_c"].update(
                    storage_bytes=16384
                ),
                lambda d: d["physical_views"]["normalized_q_c"].update(
                    element_strides=[2624, 1]
                ),
            ):
                bad = copy.deepcopy(document)
                change(bad)
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    admit(bad)
            for payload in (raw[:-1], raw[:-2] + b"\x80\x7f"):
                bad = copy.deepcopy(document)
                bad["artifacts"]["normalized_q_c"]["sha256"] = probe.aot.sha256(payload)
                with self.assertRaises(RuntimeError):
                    admit(bad, payload)

    def test_regular_reads_reject_fifo_and_symlink_without_blocking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            os.mkfifo(root / "pipe")
            (root / "data").write_bytes(b"x")
            (root / "link").symlink_to(root / "data")
            for name in ("pipe", "link"):
                with self.subTest(name=name), self.assertRaises(RuntimeError):
                    probe.read_regular(root / name, 16)

    def test_prepared_scale_copies_only_four_real_words_and_never_reads_tail(self):
        for tokens, span in ((1, 52), (2, 56)):
            # Only the admitted span is available, never a 64B Oracle allocation.
            raw = bytearray(span)
            for group in range(4):
                for token in range(tokens):
                    offset = group * 16 + token * 4
                    raw[offset : offset + 4] = bytes([group * 2 + token + 1]) * 4
            prepared = probe.prepare_candidate_scale(bytes(raw), tokens)
            self.assertEqual(len(prepared), 64)
            self.assertEqual(prepared[:span], raw)
            self.assertEqual(prepared[span:], bytes(64 - span))
            self.assertEqual(
                probe.scale_layout(tokens)["padding_bytes"], 64 - tokens * 16
            )
            for malformed in (bytes(span - 1), bytes(64)):
                with self.assertRaises(RuntimeError):
                    probe.prepare_candidate_scale(malformed, tokens)
            raw[tokens * 4] = 9
            with self.assertRaises(RuntimeError):
                probe.prepare_candidate_scale(bytes(raw), tokens)

    def test_selects_only_finalized_q_b_views_without_repacking(self):
        package = q_b_package()
        before = copy.deepcopy(package)
        selected = probe.q_b_package_inputs(package)
        self.assertEqual(list(selected), ["weight", "weight_scale"])
        self.assertIs(selected["weight_scale"], package["views"][-1])
        self.assertEqual(package, before)
        for mutate in (
            lambda p: p["views"][-1].update(element_strides=[4, 1]),
            lambda p: p["views"][-2].update(shape=[16384, 2048.0]),
            lambda p: p["views"].append(copy.deepcopy(p["views"][-1])),
            lambda p: p["plan"]["nodes"][-1].update(kernel_plugin_abi=True),
            lambda p: p["plan"]["nodes"][-1].update(inputs=["activation.layer.0.q_c"]),
            lambda p: p["plan"]["nodes"][-1].update(mutable_state=["state.residual"]),
            lambda p: p["plan"]["buffers"][-1].update(shape=[1, 64, 192]),
        ):
            bad = copy.deepcopy(package)
            mutate(bad)
            with self.subTest(mutation=mutate), self.assertRaises(RuntimeError):
                probe.q_b_package_inputs(bad)


if __name__ == "__main__":
    unittest.main()

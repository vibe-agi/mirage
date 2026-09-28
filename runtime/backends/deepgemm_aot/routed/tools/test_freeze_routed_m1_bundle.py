from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_MODULE_PATH = Path(__file__).with_name("freeze_routed_m1_bundle.py")
_SPEC = importlib.util.spec_from_file_location("freeze_routed_m1_bundle", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
freezer = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = freezer
_SPEC.loader.exec_module(freezer)


def _write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.sources_root = root / "sources"
        self.sources_root.mkdir()
        self.vllm_license = self.sources_root / "LICENSE.vLLM"
        self.deepgemm_license = self.sources_root / "LICENSE.DeepGEMM"
        self.cutlass_license = self.sources_root / "LICENSE.CUTLASS"
        _write(self.vllm_license, b"vLLM license\n")
        _write(self.deepgemm_license, b"DeepGEMM license\n")
        _write(self.cutlass_license, b"CUTLASS license\n")
        self.sources = freezer.SourceIdentity(
            self.sources_root,
            self.sources_root,
            self.sources_root,
            dict(freezer.SOURCE_HASHES),
            self.vllm_license.read_bytes(),
            self.deepgemm_license.read_bytes(),
            self.cutlass_license.read_bytes(),
        )
        self.package = freezer.PackageIdentity(
            freezer._support.sha256(b"package-index"),
            freezer._support.sha256(b"package-pack"),
            tuple(
                freezer._support.sha256(f"block-{index}".encode()) for index in range(8)
            ),
        )
        self.cuda_home = root / "cuda"
        self.cuda_home.mkdir()
        self.package_root = root / "package"
        self.package_root.mkdir()
        self.w13 = self._child("w13")
        self.w2 = self._child("w2")
        self.oracle = self._oracle()
        self.output = root / "bundle"
        self.glue_source = _MODULE_PATH.parent.parent / "cuda" / "routed_m1_glue.cu"

    def _child(self, role: str) -> Path:
        spec = freezer.PROJECTIONS[role]
        root = self.root / role
        root.mkdir()
        sizes = {
            "kernel_source": 17,
            "kernel_cubin": 23,
            "input_bf16": spec.input_bytes,
            "input_fp8": spec.input_fp8_bytes,
            "input_scale_i32": spec.input_scale_bytes,
            "expected_bf16": spec.expected_bytes,
            "build_log": 19,
            "deepgemm_license": self.deepgemm_license.stat().st_size,
            "cutlass_license": self.cutlass_license.stat().st_size,
            "vllm_license": self.vllm_license.stat().st_size,
        }
        license_sources = {
            "deepgemm_license": self.deepgemm_license,
            "cutlass_license": self.cutlass_license,
            "vllm_license": self.vllm_license,
        }
        artifacts = []
        for artifact_role, name in freezer.CHILD_ARTIFACT_FILES.items():
            destination = root / name
            if artifact_role in license_sources:
                payload = license_sources[artifact_role].read_bytes()
            else:
                payload = bytes([len(artifact_role)]) * sizes[artifact_role]
            _write(destination, payload)
            artifacts.append(
                {
                    "role": artifact_role,
                    "file": name,
                    "bytes": len(payload),
                    "sha256": freezer._support.sha256(payload),
                }
            )
        config = {
            "block_m": 128,
            "block_n": 64,
            "block_k": 128,
            "load_block_m": 128,
            "load_block_n": 64,
            "store_block_m": 1,
            "num_stages": 4,
            "swizzle_a_bytes": 128,
            "swizzle_b_bytes": 128,
            "swizzle_cd_bytes": 0,
        }
        receipt = {
            "schema_version": 1,
            "kind": freezer.CHILD_KIND,
            "operation": {
                "id": spec.operation_id,
                "logical": {"m": 1, "n": spec.logical_n, "k": spec.logical_k},
                "effective": {
                    "m": spec.logical_n,
                    "n": 1,
                    "k": spec.logical_k,
                },
                "swap_ab": True,
                "with_accumulation": False,
                "gran_k_a": 128,
                "gran_k_b": 128,
                "split_k": 1,
                "output_dtype": "BF16",
            },
            "target": {
                "binary_arch": "sm_120f",
                "elf_arch": "sm_120",
                "embedded_ptx": False,
                "device_compute_capability": [12, 1],
                "num_sms": 48,
                "tc_util": 100,
            },
            "upstream": {
                "vllm_revision": freezer.VLLM_REVISION,
                "deepgemm_revision": freezer.DEEPGEMM_REVISION,
                "cutlass_revision": freezer.CUTLASS_REVISION,
                "deepgemm_extension_sha256": freezer._support.sha256(
                    b"DeepGEMM extension"
                ),
                "vllm_wrapper_sha256": freezer.SOURCE_HASHES["vllm/utils/deep_gemm.py"],
                "vllm_quantizer_sha256": freezer.SOURCE_HASHES[
                    "vllm/model_executor/layers/quantization/utils/fp8_utils.py"
                ],
                "reference_image_id": freezer.REFERENCE_IMAGE_ID,
            },
            "toolchain": {
                "nvcc_version": "13.0.88",
                "cuda_toolkit_version": 13_000,
                "driver_version_at_build": 13_000,
                "online_minimum_driver_version": 13_000,
                "compiler_command_sha256": freezer._support.sha256(
                    f"{role}-compiler".encode()
                ),
            },
            "artifacts": artifacts,
            "kernel": {
                "symbol": "fixture_deepgemm_kernel",
                "config": config,
                "launch": {
                    "grid": [48, 1, 1],
                    "block": [384, 1, 1],
                    "dynamic_smem_bytes": 32_768,
                    "cluster": [1, 1, 1],
                    "programmatic_stream_serialization": True,
                },
                "arguments": [
                    {"name": name, "type": kind}
                    for name, kind in freezer.CHILD_ARGUMENTS
                ],
                "launch_recipe_sha256": "",
            },
            "tma_descriptors": freezer._expected_child_tma(spec, config),
            "expert_block": {
                "bytes": freezer.BLOCK_BYTES,
                "alignment": 4_096,
                "weight": dict(spec.weight),
                "scale": dict(spec.scale),
                "oracle_coordinate": {
                    "model_id": freezer.MODEL_ID,
                    "revision": freezer.MODEL_REVISION,
                    "layer_id": 3,
                    "expert_id": 0,
                    "block_sha256": self.package.block_sha256[0],
                },
            },
            "workspace": {"bytes": 0, "preallocated": True},
            "numerical_gate": {"cosine_min": 0.9999, "max_abs_max": 0.01},
            "online_contract": dict(freezer.ONLINE_CONTRACT),
        }
        receipt["kernel"]["launch_recipe_sha256"] = freezer._child_launch_recipe(
            receipt
        )
        self._write_receipt(root, receipt)
        return root

    @staticmethod
    def _write_receipt(root: Path, receipt: object) -> None:
        encoded = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
        _write(root / "receipt.json", encoded)
        _write(
            root / "receipt.sha256",
            (freezer._support.sha256(encoded) + "\n").encode(),
        )

    def rewrite_child(self, root: Path, mutate: object) -> None:
        receipt = json.loads((root / "receipt.json").read_bytes())
        mutate(receipt)
        receipt["kernel"]["launch_recipe_sha256"] = freezer._child_launch_recipe(
            receipt
        )
        self._write_receipt(root, receipt)

    def _oracle(self) -> Path:
        root = self.root / "oracle"
        root.mkdir()
        route_ids = struct.pack("<8i", *range(8))
        route_weights = struct.pack(
            "<8f",
            0.25,
            0.1875,
            0.15625,
            0.125,
            0.09375,
            0.078125,
            0.0625,
            0.046875,
        )
        payloads = {
            name: bytes([index + 1]) * size
            for index, (name, (unused_role, size)) in enumerate(
                freezer.ORACLE_ARTIFACTS.items()
            )
        }
        payloads["input.bf16.raw"] = freezer._fixed_input_bytes()
        payloads["route-ids.i32.raw"] = route_ids
        payloads["route-weights.f32.raw"] = route_weights
        artifacts = []
        for name, payload in payloads.items():
            _write(root / name, payload)
            artifacts.append(
                {
                    "file": name,
                    "bytes": len(payload),
                    "sha256": freezer._support.sha256(payload),
                }
            )
        report = {
            "schema_version": 1,
            "kind": "mirage-deepgemm-aot-routed-m1-upstream-oracle",
            "status": "pass",
            "scope": "fixed-layer3-experts0-7-direct-primitives-not-router-or-layer",
            "target": {
                "model_id": freezer.MODEL_ID,
                "revision": freezer.MODEL_REVISION,
                "target_sm": "sm_121",
            },
            "fixture": {
                "generator_id": freezer.FIXED_INPUT_ID,
                "layer_id": 3,
                "expert_ids": list(range(8)),
                "route_weights": [
                    0.25,
                    0.1875,
                    0.15625,
                    0.125,
                    0.09375,
                    0.078125,
                    0.0625,
                    0.046875,
                ],
                "hidden_sha256": freezer._support.sha256(payloads["input.bf16.raw"]),
                "route_ids_sha256": freezer._support.sha256(route_ids),
                "route_weights_sha256": freezer._support.sha256(route_weights),
            },
            "package": {
                "index_sha256": self.package.index_sha256,
                "pack_sha256": self.package.pack_sha256,
                "pack_bytes": freezer.PACK_BYTES,
                "block_sha256": list(self.package.block_sha256),
            },
            "reference": {
                "image_id": freezer.REFERENCE_IMAGE_ID,
                "vllm_revision": freezer.VLLM_REVISION,
                "deepgemm_revision": freezer.DEEPGEMM_REVISION,
                "cutlass_revision": freezer.CUTLASS_REVISION,
                "source_sha256": dict(freezer.SOURCE_HASHES),
                "cuda_device": "fixture GB10",
                "compute_capability": [12, 1],
                "torch_version": "fixture",
            },
            "semantics": {
                "input_quant": "native-packed-e4m3-ue8m0-group128",
                "w13": "DeepGEMM-fp8-gemm-nt",
                "activation": "pinned-triton-silu-mul-bf16-round",
                "activation_quant": "e4m3-packed-ue8m0-group128",
                "w2": "DeepGEMM-fp8-gemm-nt",
                "reduction": "pinned-ep-gather-fp32-route-order-final-bf16",
                "transient_capture": "last-route-expert7",
                "repeat_bitwise_equal": True,
            },
            "artifacts": artifacts,
        }
        _write(
            root / "oracle.json",
            (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
        )
        return root

    def args(self, output=None) -> argparse.Namespace:
        return argparse.Namespace(
            package=str(self.package_root),
            oracle=str(self.oracle),
            w13_bundle=str(self.w13),
            w2_bundle=str(self.w2),
            glue_source=str(self.glue_source),
            vllm_source_root=str(self.sources_root),
            deepgemm_source_root=str(self.sources_root),
            cutlass_source_root=str(self.sources_root),
            cuda_home=str(self.cuda_home),
            reference_image_id=freezer.REFERENCE_IMAGE_ID,
            output=str(output or self.output),
        )


class FreezeRoutedM1BundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.fixture = Fixture(Path(self.temporary.name))
        self.patches = [
            mock.patch.object(
                freezer, "_validate_package", return_value=self.fixture.package
            ),
            mock.patch.object(
                freezer, "_validate_sources", return_value=self.fixture.sources
            ),
            mock.patch.object(
                freezer._support,
                "inspect_single_elf_no_ptx",
                return_value={"elf_arch": "sm_120", "embedded_ptx": False},
            ),
            mock.patch.object(
                freezer._support,
                "kernel_entry_symbols",
                return_value=("fixture_deepgemm_kernel",),
            ),
            mock.patch.object(
                freezer,
                "_compile_glue_twice",
                return_value=freezer.GlueBuild(
                    self.fixture.glue_source.read_bytes(),
                    b"fixed routed cubin",
                    "13.0.88",
                    13_000,
                    freezer._support.sha256(b"glue command"),
                    b'{"deterministic":true}\n',
                ),
            ),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self) -> None:
        for patch in reversed(self.patches):
            patch.stop()
        self.temporary.cleanup()

    def test_freeze_publishes_exact_receipt_and_is_idempotent(self) -> None:
        freezer.freeze(self.fixture.args())
        receipt_bytes = (self.fixture.output / "receipt.json").read_bytes()
        receipt = json.loads(receipt_bytes)
        self.assertEqual(
            (self.fixture.output / "receipt.sha256").read_text(),
            freezer._support.sha256(receipt_bytes) + "\n",
        )
        self.assertEqual(
            receipt["launch_recipe_sha256"], freezer._routed_recipe(receipt)
        )
        self.assertEqual(
            [row["role"] for row in receipt["artifacts"]],
            [
                "glue_source",
                "glue_cubin",
                *[value[0] for value in freezer.ORACLE_ARTIFACTS.values()],
                "build_log",
                "vllm_license",
                "deepgemm_license",
                "cutlass_license",
            ],
        )
        before = {
            path.relative_to(self.fixture.output).as_posix(): path.read_bytes()
            for path in self.fixture.output.rglob("*")
            if path.is_file()
        }
        freezer.freeze(self.fixture.args())
        after = {
            path.relative_to(self.fixture.output).as_posix(): path.read_bytes()
            for path in self.fixture.output.rglob("*")
            if path.is_file()
        }
        self.assertEqual(after, before)

    def test_freeze_passes_an_uncreated_glue_scratch_directory(self) -> None:
        expected = freezer.GlueBuild(
            self.fixture.glue_source.read_bytes(),
            b"fixed routed cubin",
            "13.0.88",
            13_000,
            freezer._support.sha256(b"glue command"),
            b'{"deterministic":true}\n',
        )

        def compile_glue(_source: Path, _cuda: Path, scratch: Path) -> object:
            self.assertFalse(scratch.exists())
            scratch.mkdir()
            return expected

        with mock.patch.object(
            freezer, "_compile_glue_twice", side_effect=compile_glue
        ):
            freezer.freeze(self.fixture.args())

    def test_existing_conflicting_root_fails_closed(self) -> None:
        freezer.freeze(self.fixture.args())
        (self.fixture.output / "build.log").write_bytes(b"conflict")
        with self.assertRaisesRegex(freezer.FreezeError, "conflicts at build.log"):
            freezer.freeze(self.fixture.args())

    def test_existing_root_with_extra_empty_directory_fails_closed(self) -> None:
        freezer.freeze(self.fixture.args())
        (self.fixture.output / "unattested").mkdir()
        with self.assertRaisesRegex(freezer.FreezeError, "file set conflicts"):
            freezer.freeze(self.fixture.args())

    def test_interrupted_publication_leaves_no_output_or_staging(self) -> None:
        output = self.fixture.root / "interrupted"
        with (
            mock.patch.object(
                freezer._support,
                "publish_staging_directory",
                side_effect=KeyboardInterrupt,
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            freezer.freeze(self.fixture.args(output))
        self.assertFalse(output.exists())
        self.assertEqual(list(self.fixture.root.glob(".interrupted.*")), [])

    def test_old_minimal_tma_scale_is_rejected_even_when_rehashed(self) -> None:
        scale = self.fixture.w13 / "input-scale.i32.raw"
        scale.write_bytes(b"x" * 180)

        def mutate(receipt: object) -> None:
            for artifact in receipt["artifacts"]:
                if artifact["role"] == "input_scale_i32":
                    artifact["bytes"] = 180
                    artifact["sha256"] = freezer._support.file_sha256(scale)

        self.fixture.rewrite_child(self.fixture.w13, mutate)
        with self.assertRaisesRegex(freezer.FreezeError, "input_scale_i32.bytes"):
            freezer.freeze(self.fixture.args())

    def test_old_w2_minimal_tma_scale_is_rejected_even_when_rehashed(self) -> None:
        scale = self.fixture.w2 / "input-scale.i32.raw"
        scale.write_bytes(b"x" * 52)

        def mutate(receipt: object) -> None:
            for artifact in receipt["artifacts"]:
                if artifact["role"] == "input_scale_i32":
                    artifact["bytes"] = 52
                    artifact["sha256"] = freezer._support.file_sha256(scale)

        self.fixture.rewrite_child(self.fixture.w2, mutate)
        with self.assertRaisesRegex(freezer.FreezeError, "input_scale_i32.bytes"):
            freezer.freeze(self.fixture.args())

    def test_child_online_contract_fails_closed(self) -> None:
        def mutate(receipt: object) -> None:
            receipt["online_contract"]["jit"] = True

        self.fixture.rewrite_child(self.fixture.w2, mutate)
        with self.assertRaisesRegex(freezer.FreezeError, "w2.online"):
            freezer.freeze(self.fixture.args())

    def test_child_artifact_symlink_fails_closed(self) -> None:
        artifact = self.fixture.w13 / "kernel.cubin"
        outside = self.fixture.root / "outside-cubin"
        outside.write_bytes(artifact.read_bytes())
        artifact.unlink()
        artifact.symlink_to(outside)
        with self.assertRaisesRegex(freezer.FreezeError, "regular non-symlink"):
            freezer.freeze(self.fixture.args())

    def test_child_artifact_path_escape_fails_closed(self) -> None:
        def mutate(receipt: object) -> None:
            receipt["artifacts"][0]["file"] = "../kernel.cu"

        self.fixture.rewrite_child(self.fixture.w13, mutate)
        with self.assertRaisesRegex(freezer.FreezeError, "safe basename"):
            freezer.freeze(self.fixture.args())

    def test_child_cubin_inspection_uses_authenticated_snapshot(self) -> None:
        observed: list[tuple[Path, bytes]] = []

        def inspect(_cuda: Path, path: Path, _arch: str) -> dict[str, object]:
            observed.append((path, path.read_bytes()))
            return {"elf_arch": "sm_120", "embedded_ptx": False}

        def symbols(_cuda: Path, path: Path) -> tuple[str, ...]:
            observed.append((path, path.read_bytes()))
            return ("fixture_deepgemm_kernel",)

        with (
            mock.patch.object(
                freezer._support, "inspect_single_elf_no_ptx", side_effect=inspect
            ),
            mock.patch.object(
                freezer._support, "kernel_entry_symbols", side_effect=symbols
            ),
        ):
            freezer._validate_child(
                "w13",
                self.fixture.w13,
                self.fixture.sources,
                self.fixture.cuda_home,
                self.fixture.package,
            )

        source = self.fixture.w13 / "kernel.cubin"
        expected = source.read_bytes()
        self.assertEqual(len(observed), 2)
        for path, payload in observed:
            self.assertNotEqual(path, source)
            self.assertEqual(payload, expected)

    def test_oracle_artifact_tamper_fails_closed(self) -> None:
        artifact = self.fixture.oracle / "expected-output.bf16.raw"
        payload = bytearray(artifact.read_bytes())
        payload[0] ^= 1
        artifact.write_bytes(payload)
        with self.assertRaisesRegex(freezer.FreezeError, "Oracle artifact SHA-256"):
            freezer.freeze(self.fixture.args())


class CompileRoutedGlueTests(unittest.TestCase):
    def test_compile_uses_fixed_non_shell_argv_twice(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            root = Path(root_raw)
            source = _MODULE_PATH.parent.parent / "cuda" / "routed_m1_glue.cu"
            cuda = root / "cuda"
            (cuda / "bin").mkdir(parents=True)
            calls = []

            def run(argv: object, **kwargs: object) -> subprocess.CompletedProcess:
                calls.append((argv, kwargs))
                (kwargs["cwd"] / "routed_m1_glue.cubin").write_bytes(b"cubin")
                return subprocess.CompletedProcess(argv, 0, stdout="")

            with (
                mock.patch.object(freezer.subprocess, "run", side_effect=run),
                mock.patch.object(
                    freezer._support,
                    "inspect_single_elf_no_ptx",
                    return_value={"elf_arch": "sm_120", "embedded_ptx": False},
                ),
                mock.patch.object(
                    freezer._support,
                    "kernel_entry_symbols",
                    return_value=freezer.EXPECTED_GLUE_SYMBOLS,
                ),
                mock.patch.object(
                    freezer._support, "nvcc_version", return_value="13.0.88"
                ),
            ):
                result = freezer._compile_glue_twice(source, cuda, root / "scratch")
            self.assertEqual(result.cubin, b"cubin")
            self.assertEqual(len(calls), 2)
            for argv, kwargs in calls:
                self.assertIsInstance(argv, list)
                self.assertFalse(kwargs["shell"])
                self.assertIn("-gencode=arch=compute_120f,code=sm_120f", argv)

    def test_compile_rejects_non_deterministic_cubin(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            root = Path(root_raw)
            source = _MODULE_PATH.parent.parent / "cuda" / "routed_m1_glue.cu"
            cuda = root / "cuda"
            (cuda / "bin").mkdir(parents=True)
            count = 0

            def run(argv: object, **kwargs: object) -> subprocess.CompletedProcess:
                nonlocal count
                count += 1
                (kwargs["cwd"] / "routed_m1_glue.cubin").write_bytes(bytes([count]))
                return subprocess.CompletedProcess(argv, 0, stdout="")

            with (
                mock.patch.object(freezer.subprocess, "run", side_effect=run),
                self.assertRaisesRegex(freezer.FreezeError, "not byte-identical"),
            ):
                freezer._compile_glue_twice(source, cuda, root / "scratch")


if __name__ == "__main__":
    unittest.main()

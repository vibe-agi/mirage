from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).with_name("freeze_w2_m1_bundle.py")
SPEC = importlib.util.spec_from_file_location("freeze_w2_m1_bundle", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FreezeW2M1BundleTest(unittest.TestCase):
    def test_reads_detached_git_metadata_without_git_executable(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            root = Path(root_raw)
            git_dir = root / ".git"
            git_dir.mkdir()
            revision = "1" * 40
            (git_dir / "HEAD").write_text(revision + "\n", encoding="ascii")
            MODULE._git_revision(root, revision, "fixture")
            with self.assertRaisesRegex(MODULE.FreezeError, "differs"):
                MODULE._git_revision(root, "2" * 40, "fixture")

    def test_reads_submodule_gitdir_metadata_without_git_executable(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            parent = Path(root_raw)
            root = parent / "checkout"
            root.mkdir()
            git_dir = parent / "metadata"
            git_dir.mkdir()
            revision = "3" * 40
            (git_dir / "HEAD").write_text(revision + "\n", encoding="ascii")
            (root / ".git").write_text("gitdir: ../metadata\n", encoding="utf-8")
            MODULE._git_revision(root, revision, "fixture")

    def test_parses_exact_generated_template(self) -> None:
        values = [
            "0",
            "0",
            "0",
            "128",
            "128",
            "1",
            "128",
            "16",
            "64",
            "64",
            "64",
            "0",
            "5",
            "128",
            "256",
            "48",
            "GemmType::Normal",
            "false",
            "cutlass::bfloat16_t",
            "EpilogueType::None",
            "false",
            "false",
            "false",
            "true",
            "false",
            "128",
            "1",
        ]
        parsed = MODULE._parse_template(
            "auto p = &sm120_fp8_fp4_gemm_1d1d_impl<" + ",".join(values) + ">;"
        )
        self.assertEqual(parsed["block_m"], 128)
        self.assertEqual(parsed["num_sms"], 48)
        self.assertEqual(parsed["split_k"], 1)

    def test_rejects_split_k(self) -> None:
        values = [
            "0",
            "0",
            "0",
            "128",
            "128",
            "1",
            "128",
            "16",
            "64",
            "64",
            "64",
            "0",
            "5",
            "128",
            "256",
            "48",
            "GemmType::Normal",
            "false",
            "cutlass::bfloat16_t",
            "EpilogueType::None",
            "false",
            "false",
            "false",
            "true",
            "false",
            "128",
            "2",
        ]
        with self.assertRaisesRegex(MODULE.FreezeError, "split_k"):
            MODULE._parse_template(
                "sm120_fp8_fp4_gemm_1d1d_impl<" + ",".join(values) + ">"
            )

    def test_parses_one_launch_and_nvcc_command(self) -> None:
        launch, command = MODULE._parse_log(
            "GemmDesc(gemm_type=0, m=6144, n=1, k=2048, num_sms=48, "
            "tc_util=100, compiled_dims=): GemmConfig(...)\n"
            "Running NVCC command: /usr/local/cuda/bin/nvcc x -cubin\n"
            "Launch kernel with {48, 1} x 384, shared memory: 98432 bytes, "
            "cluster: 1, pdl: 1, stream: 7\n"
        )
        self.assertEqual(launch["grid_x"], 48)
        self.assertEqual(launch["threads"], 384)
        self.assertTrue(launch["pdl"])
        self.assertEqual(launch["tc_util"], 100)
        self.assertEqual(command, "/usr/local/cuda/bin/nvcc x -cubin")

    def test_parses_w13_shape_only_when_selected(self) -> None:
        log = (
            "GemmDesc(gemm_type=0, m=4096, n=1, k=6144, num_sms=48, "
            "tc_util=97, compiled_dims=): GemmConfig(...)\n"
            "Running NVCC command: /usr/local/cuda/bin/nvcc x -cubin\n"
            "Launch kernel with {48, 1} x 384, shared memory: 98432 bytes, "
            "cluster: 1, pdl: 1, stream: 7\n"
        )
        launch, _ = MODULE._parse_log(log, MODULE.PROJECTIONS["w13"])
        self.assertEqual(launch["num_sms"], 48)
        self.assertEqual(launch["tc_util"], 97)
        with self.assertRaisesRegex(MODULE.FreezeError, "shape differs"):
            MODULE._parse_log(log, MODULE.PROJECTIONS["w2"])

    def test_projection_contracts_cover_exact_expert_views(self) -> None:
        w13 = MODULE.PROJECTIONS["w13"]
        w2 = MODULE.PROJECTIONS["w2"]
        self.assertEqual(
            (w13.weight_offset, w13.weight_bytes, w13.scale_offset, w13.scale_bytes),
            (0, 25_165_824, 25_165_824, 196_608),
        )
        self.assertEqual(
            (w2.weight_offset, w2.weight_bytes, w2.scale_offset, w2.scale_bytes),
            (25_362_432, 12_582_912, 37_945_344, 98_304),
        )
        self.assertEqual(w13.scale_offset + w13.scale_bytes, w2.weight_offset)
        self.assertEqual(w2.scale_offset + w2.scale_bytes, MODULE.BLOCK_BYTES)

    def test_fixed_inputs_match_each_projection_k_extent(self) -> None:
        w13 = MODULE._fixed_input_bytes(MODULE.PROJECTIONS["w13"].logical_k)
        w2 = MODULE._fixed_input_bytes(MODULE.PROJECTIONS["w2"].logical_k)
        self.assertEqual(len(w13), 6_144 * 2)
        self.assertEqual(len(w2), 2_048 * 2)
        self.assertEqual(w13[: len(w2)], w2)

    def test_validates_exact_nvcc_argv_without_executing_shell(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            root = Path(root_raw)
            cuda_home = root / "cuda"
            (cuda_home / "bin").mkdir(parents=True)
            include = root / "site" / "include"
            header = include / "deep_gemm" / "impls" / "sm120_fp8_fp4_gemm_1d1d.cuh"
            header.parent.mkdir(parents=True)
            header.write_text("fixture\n", encoding="utf-8")
            source = root / "cache" / "cache" / "digest" / "kernel.cu"
            source.parent.mkdir(parents=True)
            source.write_text("fixture\n", encoding="utf-8")
            cubin = source.with_name("kernel.cubin")
            generated_source = (
                root / "cache" / "tmp" / "54-a775ee76-481b4f2c-7e1a2455" / "kernel.cu"
            )
            options = [
                item.replace("$DEEPGEMM_INCLUDE", str(include))
                for item in MODULE._NVCC_OPTIONS
            ]
            command = " ".join(
                [
                    "cd",
                    str(root / "cache" / "tmp"),
                    "&&",
                    str(cuda_home / "bin" / "nvcc"),
                    str(generated_source),
                    "-cubin",
                    "-o",
                    str(generated_source.with_name("kernel.cubin")),
                    *options,
                ]
            )
            observed, observed_include, generated_directory = (
                MODULE._validated_nvcc_options(command, cuda_home, source, cubin)
            )
            self.assertEqual(observed, options)
            self.assertEqual(observed_include, include)
            self.assertEqual(generated_directory, generated_source.parent)

            with self.assertRaisesRegex(MODULE.FreezeError, "options differ"):
                MODULE._validated_nvcc_options(
                    command + " --device-debug", cuda_home, source, cubin
                )

    @staticmethod
    def _elf_with_local_symbols(first: bytes, second: bytes, ordinal: bytes) -> bytes:
        names = []
        internal = b"_INTERNAL_" + first + b"_9_kernel_cu_" + second + b"_" + ordinal
        anonymous = b"_GLOBAL__N__" + first + b"_9_kernel_cu_" + second + b"_" + ordinal
        for index in range(10):
            suffix = b""
            if index == 4:
                suffix = str(len(anonymous)).encode() + anonymous
            names.append(
                b"_ZN" + str(len(internal)).encode() + internal + b"4cuda" + suffix
            )
        strings = b"\0" + b"\0".join(names) + b"\0"
        section_offset = 64
        string_offset = section_offset + 2 * 64
        payload = bytearray(string_offset + len(strings))
        payload[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<Q", payload, 40, section_offset)
        struct.pack_into("<H", payload, 58, 64)
        struct.pack_into("<H", payload, 60, 2)
        string_header = section_offset + 64
        struct.pack_into("<I", payload, string_header + 4, 3)
        struct.pack_into("<Q", payload, string_header + 24, string_offset)
        struct.pack_into("<Q", payload, string_header + 32, len(strings))
        payload[string_offset:] = strings
        return bytes(payload)

    def test_canonicalizes_only_local_elf_string_table_names(self) -> None:
        digest = "1234567890abcdef" + "0" * 48
        first, evidence = MODULE._canonicalize_local_symbol_names(
            self._elf_with_local_symbols(b"aaaaaaaa", b"bbbbbbbb", b"88"), digest
        )
        second, _ = MODULE._canonicalize_local_symbol_names(
            self._elf_with_local_symbols(b"cccccccc", b"dddddddd", b"90"), digest
        )
        self.assertEqual(first, second)
        self.assertEqual(evidence["internal_symbols"], 10)
        self.assertEqual(evidence["anonymous_symbols"], 1)
        self.assertEqual(evidence["replacement"], "12345678:90abcdef:00")

    def test_rejects_non_elf_local_symbol_input(self) -> None:
        with self.assertRaisesRegex(MODULE.FreezeError, "ELF64"):
            MODULE._canonicalize_local_symbol_names(b"not an ELF", "0" * 64)

    def test_normalizes_only_volatile_reference_evidence(self) -> None:
        value = MODULE._normalize_reference_log(
            "INFO 09-04 20:38:04 [deep_gemm.py:191] message\n"
            "Making TMA desc: pointer: 13671333888\n"
            "ptxas info : Compile time = 36.518 ms\n"
            "Load time (/cache): 0.19 ms\n"
        )
        self.assertIn("INFO $TIME [deep_gemm.py:191] message", value)
        self.assertIn("pointer: $DEVICE_POINTER", value)
        self.assertIn("Compile time = $COMPILE_TIME ms", value)
        self.assertIn("Load time (/cache): $LOAD_TIME ms", value)

    def test_inspects_single_sm120_elf_without_ptx(self) -> None:
        results = [
            MODULE.subprocess.CompletedProcess(
                [],
                0,
                "Fatbin elf code:\n================\nELF file    1: kernel.sm_120.cubin\n",
            ),
            MODULE.subprocess.CompletedProcess([], 0, "No PTX file found\n"),
        ]
        with mock.patch.object(MODULE.subprocess, "run", side_effect=results):
            self.assertEqual(
                MODULE._inspect_cubin(Path("/cuda"), Path("kernel.cubin")),
                {"elf_arch": "sm_120", "embedded_ptx": False},
            )

    def test_rejects_embedded_ptx(self) -> None:
        results = [
            MODULE.subprocess.CompletedProcess(
                [], 0, "ELF file    1: kernel.sm_120.cubin\n"
            ),
            MODULE.subprocess.CompletedProcess(
                [], 0, "PTX file    1: kernel.sm_120.ptx\n"
            ),
        ]
        with (
            mock.patch.object(MODULE.subprocess, "run", side_effect=results),
            self.assertRaisesRegex(MODULE.FreezeError, "must not embed PTX"),
        ):
            MODULE._inspect_cubin(Path("/cuda"), Path("kernel.cubin"))

    def test_canonical_launch_hash_ignores_digest_field(self) -> None:
        receipt: dict[str, object] = {
            "operation": {"m": 1},
            "target": {"sm": 121},
            "kernel": {
                "config": {"tile": 16},
                "launch": {"grid": [1, 1, 1]},
                "arguments": [{"name": "a"}],
                "launch_recipe_sha256": "0" * 64,
            },
            "tma_descriptors": [{"name": "a"}],
            "expert_block": {"bytes": 1},
            "workspace": {"bytes": 0},
        }
        first = MODULE._launch_recipe_sha256(receipt)
        kernel = receipt["kernel"]
        assert isinstance(kernel, dict)
        kernel["launch_recipe_sha256"] = "f" * 64
        self.assertEqual(first, MODULE._launch_recipe_sha256(receipt))


if __name__ == "__main__":
    unittest.main()

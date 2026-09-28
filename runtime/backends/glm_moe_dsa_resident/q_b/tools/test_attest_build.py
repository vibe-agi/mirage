"""Host-only build-admission checks; no GPU or synthetic numerical reference."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_TOOLS = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "q_b_build_attester", _TOOLS / "attest_build.py"
)
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)


class BuildAdmissionTest(unittest.TestCase):
    def test_quant_cannot_admit_a_gemm_header_override(self):
        with self.assertRaisesRegex(build.aot.AotFreezeError, "GEMM"):
            build.admit_source(
                "quant",
                _TOOLS.parents[1] / "cuda/shared_m1_glue.cu",
                Path("unused"),
                override_root=Path("unused"),
            )

    def test_quant_admission_reuses_exact_existing_source_without_new_math(self):
        source = _TOOLS.parents[1] / "cuda/shared_m1_glue.cu"
        digest, symbols, _ = build.admit_source(
            "quant", source, Path("/missing/include")
        )
        self.assertEqual(
            digest, "d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03"
        )
        self.assertIn("mirage_glm_shared_quantize_hidden_m1", symbols)
        with self.assertRaises(build.aot.AotFreezeError):
            build.admit_source("gemm", source, Path("/missing/include"))

    def test_measured_source_requires_its_complete_native_header_tree(self):
        source = _TOOLS.parent / "cuda/gemm_m1.cu"
        with self.assertRaisesRegex(build.aot.AotFreezeError, "header"):
            build.admit_source("gemm", source, Path("/missing/include"))
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "changed.cu"
            changed.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(build.aot.AotFreezeError, "source"):
                build.admit_source("gemm", changed, Path("/missing/include"))

    def test_m2_sources_are_bound_to_both_projections_and_fresh_runs(self):
        measured = build.measurement(2)
        gemm = _TOOLS.parent / "cuda/gemm_m2.cu"
        self.assertEqual(gemm.stat().st_size, 606)
        self.assertEqual(
            build.aot.file_sha256(gemm),
            "f616c4147d8e64a58f16894379e850901758c497f108287c8bb0032517207f86",
        )
        for name in build._M2_MEASUREMENTS:
            root = build._M2_MEASUREMENT_ROOT / name
            row = json.loads((root / "measurement.json").read_bytes())
            self.assertEqual(
                build.aot.file_sha256(gemm),
                row["jit_artifacts"][0]["source"]["sha256"],
            )
            self.assertEqual(row["observed_jit"]["split_k"], 1)
            self.assertEqual(row["observed_jit"]["scratch_allocations"], [])
        self.assertEqual(len(measured["jit_header_sha256"]), 55)
        self.assertEqual(len(measured["jit_cutlass"]["header_files"]), 802)
        quant = _TOOLS.parent / "cuda/quant_m2.cu"
        digest, symbols, selected = build.admit_source(
            "quant", quant, Path("unused"), tokens=2
        )
        self.assertEqual(digest, build._M2_QUANT_SHA256)
        self.assertEqual(symbols, ("mirage_glm_q_b_quantize_hidden_m2",))
        self.assertEqual(selected, measured)
        with self.assertRaisesRegex(build.aot.AotFreezeError, "header"):
            build.admit_source("gemm", gemm, Path("/missing/include"), tokens=2)
        for kind, candidate, tokens in (
            ("gemm", gemm, 1),
            ("gemm", _TOOLS.parent / "cuda/gemm_m1.cu", 2),
            ("quant", quant, 1),
            ("quant", _TOOLS.parents[1] / "cuda/shared_m1_glue.cu", 2),
        ):
            with (
                self.subTest(kind=kind, tokens=tokens),
                self.assertRaisesRegex(build.aot.AotFreezeError, "source"),
            ):
                build.admit_source(kind, candidate, Path("unused"), tokens=tokens)
        with self.assertRaisesRegex(build.aot.AotFreezeError, "GEMM"):
            build.admit_source(
                "quant", quant, Path("unused"), tokens=2, override_root=Path("unused")
            )

    def test_m2_requires_every_unchanged_measurement_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in build._M2_MEASUREMENTS:
                (root / name).mkdir()
                (root / name / "measurement.json").write_bytes(
                    (
                        build._M2_MEASUREMENT_ROOT / name / "measurement.json"
                    ).read_bytes()
                )
            with patch.object(build, "_M2_MEASUREMENT_ROOT", root):
                for name in build._M2_MEASUREMENTS:
                    candidate = root / name / "measurement.json"
                    original = candidate.read_bytes()
                    candidate.write_bytes(original + b"\n")
                    with (
                        self.subTest(run=name),
                        self.assertRaisesRegex(
                            build.aot.AotFreezeError, "measurement root"
                        ),
                    ):
                        build.measurement(2)
                    candidate.write_bytes(original)

    def test_m2_receipt_symlink_and_fifo_are_rejected(self):
        original = build._M2_MEASUREMENT_ROOT / "q_b-a/measurement.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "q_b-a").mkdir()
            candidate = root / "q_b-a/measurement.json"
            candidate.symlink_to(original)
            with patch.object(build, "_M2_MEASUREMENT_ROOT", root):
                with self.assertRaisesRegex(ValueError, "safely read"):
                    build.measurement(2)
                candidate.unlink()
                if hasattr(os, "mkfifo"):
                    os.mkfifo(candidate)
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        build.measurement(2)

    def test_invalid_token_counts_are_rejected(self):
        for tokens in (False, True, 0, 3, 1.0, 2.0, "2"):
            with (
                self.subTest(tokens=tokens),
                self.assertRaisesRegex(build.aot.AotFreezeError, "token count"),
            ):
                build.measurement(tokens)

    def test_cli_token_binding_preserves_m1_identity(self):
        # Serialization only: no CUDA compiler, headers or synthetic numerical gate.
        for tokens in (1, 2):
            measured = build.measurement(tokens)
            source = _TOOLS.parent / f"cuda/gemm_m{tokens}.cu"
            digest = build.aot.file_sha256(source)
            symbols = tuple(measured["jit_artifacts"][0]["entry_symbols"])
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "bin").mkdir()
                (root / "bin/nvcc").write_bytes(b"host-test compiler identity")
                cubin, output = root / "input.cubin", root / "build.json"
                cubin.write_bytes(b"host-test ELF inspection boundary")
                command = [
                    "attest_build.py",
                    "--kind",
                    "gemm",
                    "--source",
                    str(source),
                    "--include-root",
                    str(root),
                    "--cubin",
                    str(cubin),
                    "--cuda-root",
                    str(root),
                    "--output",
                    str(output),
                ]
                if tokens == 2:
                    command.extend(("--tokens", "2"))
                with (
                    patch.object(sys, "argv", command),
                    patch.object(
                        build, "admit_source", return_value=(digest, symbols, measured)
                    ) as admit,
                    patch.object(build.aot, "nvcc_version", return_value="13.0.88"),
                    patch.object(
                        build.aot,
                        "inspect_single_elf_no_ptx",
                        return_value={"elf_arch": "sm_120", "embedded_ptx": False},
                    ),
                    patch.object(
                        build.aot, "kernel_entry_symbols", return_value=symbols
                    ),
                ):
                    self.assertEqual(build.main(), 0)
                self.assertEqual(admit.call_args.kwargs["tokens"], tokens)
                row = json.loads(output.read_bytes())
                self.assertEqual(
                    row["build_policy"]["added_nvcc_flag"],
                    "--frandom-seed=0x" + digest[:7],
                )
                self.assertFalse(row["numerical_acceptance"])
                self.assertFalse(row["repeat_build_byte_identity_verified"])
                self.assertFalse(row["allocated_sections_equal_to_original_verified"])
                if tokens == 1:
                    self.assertEqual(
                        row["measurement_sha256"], build._MEASUREMENT_SHA256
                    )
                    self.assertNotIn("tokens", row)
                    self.assertNotIn("measurement_sha256_by_run", row)
                else:
                    self.assertEqual(row["tokens"], 2)
                    self.assertEqual(
                        row["measurement_sha256"], build._M2_MEASUREMENTS["q_b-a"]
                    )
                    self.assertEqual(
                        row["measurement_sha256_by_run"], build._M2_MEASUREMENTS
                    )

    def test_cli_failure_does_not_create_success_attestation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "build.json"
            child = subprocess.run(
                [
                    sys.executable,
                    str(_TOOLS / "attest_build.py"),
                    "--kind",
                    "quant",
                    "--source",
                    str(_TOOLS.parents[1] / "cuda/shared_m1_glue.cu"),
                    "--include-root",
                    str(root),
                    "--cubin",
                    str(root / "absent.cubin"),
                    "--cuda-root",
                    str(root),
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            self.assertEqual(child.returncode, 1, child.stderr)
            self.assertIn("q_b build admission failed", child.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

import tempfile
import unittest
from pathlib import Path

import attest_build as attest


class QkvBuildAdmissionTest(unittest.TestCase):
    def test_quant_and_reduce_cannot_admit_a_gemm_header_override(self):
        source = attest._ROOT.parent / "cuda/shared_m1_glue.cu"
        for kind in ("quant", "reduce"):
            with self.subTest(kind=kind), self.assertRaisesRegex(
                attest.aot.AotFreezeError, "GEMM"
            ):
                attest.admit_source(
                    kind, source, Path("unused"), override_root=Path("unused")
                )

    def test_cutlass_missing_or_partial_tree_is_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with self.assertRaises(attest.aot.AotFreezeError):
                attest.require_cutlass_headers(root)
            (root / "cute").mkdir()
            (root / "cutlass").mkdir()
            (root / "cutlass/bfloat16.h").write_bytes(b"not the pinned header")
            with self.assertRaises(attest.aot.AotFreezeError):
                attest.require_cutlass_headers(root)

    def test_actual_quant_source_and_changed_or_symlink_source(self):
        source = attest._ROOT.parent / "cuda/shared_m1_glue.cu"
        digest, symbols = attest.admit_source("quant", source, Path("unused"))
        self.assertEqual(digest, attest._QUANT_SOURCE_SHA256)
        self.assertEqual(len(symbols), 3)
        with tempfile.TemporaryDirectory() as raw:
            changed = Path(raw) / "changed.cu"
            changed.write_bytes(source.read_bytes() + b"\n")
            linked = Path(raw) / "linked.cu"
            linked.symlink_to(source)
            for candidate in (changed, linked):
                with (
                    self.subTest(candidate=candidate.name),
                    self.assertRaises(attest.aot.AotFreezeError),
                ):
                    attest.admit_source("quant", candidate, Path("unused"))
        with self.assertRaises(attest.aot.AotFreezeError):
            attest.admit_source("reduce", source, Path("unused"))

    def test_m2_admits_only_its_measured_gemm_and_quant_sources(self):
        gemm = attest._ROOT / "cuda/gemm_m2.cu"
        quant = attest._ROOT / "cuda/quant_m2.cu"
        digest, symbols = attest.admit_source("quant", quant, Path("unused"), tokens=2)
        self.assertEqual(digest, attest._M2_QUANT_SOURCE_SHA256)
        self.assertEqual(symbols, attest._M2_QUANT_SYMBOLS)
        with self.assertRaisesRegex(attest.aot.AotFreezeError, "reuses"):
            attest.admit_source("reduce", gemm, Path("unused"), tokens=2)
        with tempfile.TemporaryDirectory() as raw:
            changed = Path(raw) / "changed.cu"
            changed.write_bytes(gemm.read_bytes() + b"\n")
            with self.assertRaises(attest.aot.AotFreezeError):
                attest.admit_source("gemm", changed, Path("unused"), tokens=2)


if __name__ == "__main__":
    unittest.main()

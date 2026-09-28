"""Build-only source admission against retained primary-source hashes."""
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("sparse_mla_attester", HERE / "attest_build.py")
build = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


class SparseMlaBuildTest(unittest.TestCase):
    def test_cli_source_check_and_missing_cubin_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "build.json"
            command = [sys.executable, str(HERE / "attest_build.py"), "--kind", "metadata",
                       "--source", str(HERE.parent / "cuda/metadata_m1.cu"),
                       "--include-root", directory]
            checked = subprocess.run(command + ["--check-source-only"], capture_output=True, timeout=5, check=False)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            rejected = subprocess.run(command + ["--cubin", str(Path(directory) / "missing.cubin"),
                       "--cuda-root", directory, "--output", str(output)], capture_output=True, timeout=5, check=False)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertFalse(output.exists())

    def test_attention_requires_pinned_real_headers_and_rejects_changes(self):
        include = Path("/tmp/flashinfer-a0a6-src/include").resolve()
        if not include.exists():
            self.skipTest("pinned external FlashInfer headers unavailable")
        source = HERE.parent / "cuda/attention_m1.cu"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            relative = Path("flashinfer/attention/sparse_mla_sm120")
            shutil.copytree(include / relative, root / relative)
            accepted = build.admit_source("attention", source, root)
            self.assertEqual(accepted["upstream_revision"], "a0a6b019b9b27d49d209f85d028a1ae5a9b347d7")
            header = root / relative / "decode_dsv3_2_kernel.cuh"
            header.write_bytes(header.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "header"):
                build.admit_source("attention", source, root)

    def test_actual_metadata_source_and_modified_source(self):
        source = HERE.parent / "cuda/metadata_m1.cu"
        accepted = build.admit_source("metadata", source, Path("unused"))
        self.assertEqual(accepted["source_sha256"],
                         "36281d4a82dcc25ff7e0eb9788ff5a71cafc7d8ca404f462e27ab629a0899bc9")
        self.assertIsNone(accepted["upstream_headers_sha256"])
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "metadata.cu"
            changed.write_bytes(source.read_bytes() + b"changed")
            with self.assertRaises((ValueError, RuntimeError)):
                build.admit_source("metadata", changed, Path("unused"))


if __name__ == "__main__":
    unittest.main()

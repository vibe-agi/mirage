"""Offline source admission, not CUDA numerical evidence."""
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
SPEC=importlib.util.spec_from_file_location("attention_output_build",HERE/"attest_build.py")
build=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(build)


class BuildAdmissionTest(unittest.TestCase):
    def test_cli_rejects_missing_artifact_instead_of_success(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/"build.json"
            command=[sys.executable,str(HERE/"attest_build.py"),"--kind","quant",
                     "--source",str(HERE.parents[1]/"cuda/shared_m1_glue.cu"),
                     "--include-root",directory]
            checked=subprocess.run(command+["--check-source-only"],capture_output=True,check=False,timeout=5)
            self.assertEqual(checked.returncode,0,checked.stderr)
            rejected=subprocess.run(command+["--cubin",str(Path(directory)/"missing.cubin"),
                     "--cuda-root",directory,"--output",str(output)],capture_output=True,check=False,timeout=5)
            self.assertNotEqual(rejected.returncode,0)
            self.assertFalse(output.exists())

    def test_gemm_requires_the_actual_complete_header_inventory(self):
        source=HERE.parent/"cuda/gemm_m1.cu"
        with self.assertRaisesRegex(ValueError,"header"):
            build.admit_source("gemm",source,Path("/missing-headers"))

    def test_quant_reuses_exact_source_and_rejects_gemm_override(self):
        source=HERE.parents[1]/"cuda/shared_m1_glue.cu"
        row=build.admit_source("quant",source,Path("unused"))
        self.assertEqual(row["source_sha256"],"d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03")
        with self.assertRaises(ValueError):
            build.admit_source("quant",source,Path("unused"),override_root=Path("unused"))
        with tempfile.TemporaryDirectory() as directory:
            changed=Path(directory)/"changed.cu"
            changed.write_bytes(source.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                build.admit_source("quant",changed,Path("unused"))


if __name__=="__main__":
    unittest.main()

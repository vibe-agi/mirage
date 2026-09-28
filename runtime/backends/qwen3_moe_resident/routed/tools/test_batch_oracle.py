import pathlib
import subprocess
import sys
import tempfile
import unittest


class BatchOracleTest(unittest.TestCase):
    def test_reference_identity_rejected_before_cuda_or_output_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp).resolve()
            (root/"oracle.json").write_bytes(b"{}\n")
            result=subprocess.run([sys.executable,"-B",str(pathlib.Path(__file__).with_name("batch_oracle.py")),
                "--inputs",str(root/"absent"),"--m1-oracle",str(root/"oracle.json"),
                "--m1-oracle-sha256","0"*64,"--tokens","65","--output",str(root/"output")],
                text=True,capture_output=True,timeout=5)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("Oracle SHA differs",result.stderr)
            self.assertFalse((root/"output").exists())


if __name__=="__main__":unittest.main()

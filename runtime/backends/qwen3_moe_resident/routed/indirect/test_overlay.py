"""Test the offline source-admission CLI; no CUDA execution is claimed."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[4]
SOURCE=REPO/"reports/qwen3-fully-resident-control/vllm-image/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
MARKER=b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"


class OverlayTest(unittest.TestCase):
    def invoke(self,source,output):
        return subprocess.run([sys.executable,"-B",str(HERE/"overlay.py"),"--source",str(source),"--output",str(output)],
                              text=True,capture_output=True,timeout=5)

    def test_unknown_source_rejected_before_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();source=root/"source.cuh";source.write_bytes(b"not the installed reference")
            output=root/"overlay.cuh";result=self.invoke(source,output)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("source SHA differs",result.stderr)
            self.assertFalse(output.exists())

    def test_pinned_source_keeps_entire_consumer_and_has_exact17_arguments(self):
        source=SOURCE.read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(),"21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef")
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp).resolve()/"overlay.cuh";result=self.invoke(SOURCE,output)
            self.assertEqual(result.returncode,0,result.stderr)
            actual=output.read_bytes()
            self.assertEqual(actual.split(MARKER,1)[1],source.split(MARKER,1)[1])
            signature=actual.split(b"mirage_sm120_indirect_fp8_gemm(",1)[1].split(b") {",1)[0]
            parameters=[x.strip().split()[-1] for x in signature.split(b",")]
            self.assertEqual(parameters,[b"gmem_d",b"gmem_c",b"gmem_a_ptr",b"gmem_b_ptr",b"grouped_layout",
                b"tensor_map_buffer",b"gmem_workspace",b"shape_m",b"shape_n",b"shape_k",b"stride_cd_m",
                b"stride_cd_n",b"stride_cd_batch",b"tensor_map_a_base",b"block_maps",b"tensor_map_sfa",b"tensor_map_cd"])
            self.assertTrue(b"struct alignas(128) MirageRouteTensorMaps" in actual,"actual CUTE128-byte alignment is required")
            self.assertTrue(b"static_assert(alignof(MirageRouteTensorMaps) == 128);" in actual,"exact128 alignment assertion missing")
            self.assertIn(b"block_maps.B[route_ordinal]",actual)
            self.assertIn(b"block_maps.SFB[route_ordinal]",actual)
            self.assertNotIn(b"scheduler.template get_global_idx<kBGroupOffset>",actual)
            self.assertNotIn(b"scheduler.template get_global_idx<kSFBGroupOffset",actual)
        self.assertEqual(SOURCE.read_bytes(),source)

    def test_nonregular_source_and_existing_destination_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();source=root/"fifo";os.mkfifo(source)
            result=self.invoke(source,root/"absent.cuh")
            self.assertNotEqual(result.returncode,0);self.assertIn("regular file",result.stderr)
            output=root/"existing.cuh";output.write_bytes(b"previous evidence")
            result=self.invoke(SOURCE,output)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(output.read_bytes(),b"previous evidence")


if __name__=="__main__":unittest.main()

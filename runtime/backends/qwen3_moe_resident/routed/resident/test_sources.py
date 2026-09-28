"""Offline source-admission CLI checks; GPU semantics require Main's replay."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[4]/"reports/qwen3-fully-resident-control/vllm-image/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
MARKER=b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"


class SourceTest(unittest.TestCase):
    def invoke(self,source,output,overlay="table_overlay.py"):
        return subprocess.run([sys.executable,"-B",str(HERE/overlay),"--source",str(source),"--output",str(output)],
                              text=True,capture_output=True,timeout=5)

    def test_consumer_unchanged_global_publication_and18_arguments(self):
        raw=SOURCE.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),"21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef")
        with tempfile.TemporaryDirectory() as t:
            out=Path(t).resolve()/"table.cuh";result=self.invoke(SOURCE,out)
            self.assertEqual(result.returncode,0,result.stderr)
            actual=out.read_bytes();prefix,consumer=actual.split(MARKER,1)
            self.assertEqual(consumer,raw.split(MARKER,1)[1])
            self.assertEqual(prefix.count(b"fence.proxy.tensormap::generic.acquire.sys"),2)
            self.assertTrue(b'asm volatile("trap;")' not in prefix,"resident route validation must not trap")
            self.assertTrue(b"prefetch_tma_descriptor(&block_maps" not in prefix,"global descriptors cannot use param prefetch")
            params=actual.split(b"mirage_sm120_resident_fp8_gemm(",1)[1].split(b") {",1)[0].split(b",")
            self.assertEqual(len(params),18)
            self.assertTrue(params[14].strip().endswith(b"* block_maps"))
            self.assertTrue(params[-1].strip().endswith(b"* device_status"))
        self.assertEqual(SOURCE.read_bytes(),raw)

    def test_affine_uses_rank3_only_for_B_and_SFB_preserving_math(self):
        raw=SOURCE.read_bytes()
        with tempfile.TemporaryDirectory() as t:
            out=Path(t).resolve()/"affine.cuh";result=self.invoke(SOURCE,out,"affine_overlay.py")
            self.assertEqual(result.returncode,0,result.stderr)
            actual=out.read_bytes();prefix,consumer=actual.split(MARKER,1)
            self.assertEqual(consumer,raw.split(MARKER,1)[1])
            self.assertNotIn(b"fence.proxy.tensormap::generic.acquire.sys",prefix)
            self.assertNotIn(b'asm volatile("trap;")',prefix)
            self.assertIn(b"sizeof(MirageAffineTensorMaps) == 256",prefix)
            self.assertIn(b"alignof(MirageAffineTensorMaps) == 128",prefix)
            self.assertIn(b"tma::copy<BLOCK_N, BLOCK_K, 0, char, true>(tma_sfb_desc,",prefix)
            self.assertIn(b"tma::copy<BLOCK_K, BLOCK_N, kTMACopySwizzleB, char, true>(tma_b_desc,",prefix)
            self.assertEqual(prefix.count(b", 1, expert_id);"),2)
            self.assertIn(b"tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa,",prefix)
            self.assertIn(b"char, kIsBatchedMM>(tma_a_desc",prefix)
            self.assertIn(b"kGemmType == GemmType::MGroupedContiguous",prefix)
            self.assertIn(b"if (*device_status != 0) return;",prefix)
            params=actual.split(b"mirage_sm120_affine_fp8_gemm(",1)[1].split(b") {",1)[0].split(b",")
            self.assertEqual(len(params),18)
            self.assertIn(b"__grid_constant__ MirageAffineTensorMaps block_maps",params[14])
            self.assertTrue(params[-1].strip().endswith(b"* device_status"))
            self.assertNotEqual(self.invoke(SOURCE,out,"affine_overlay.py").returncode,0)
        self.assertEqual(SOURCE.read_bytes(),raw)

    def test_build_exposes_explicit_addressing_choice(self):
        result=subprocess.run([sys.executable,"-B",str(HERE/"build.py"),"--help"],
                              text=True,capture_output=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("--addressing {global,affine}",result.stdout)

    def test_build_exposes_bounded_tile_choices(self):
        result=subprocess.run([sys.executable,"-B",str(HERE/"build.py"),"--help"],
                              text=True,capture_output=True,timeout=5)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn("--tile {retained,m32n128s3,m32n256s2,m64n256s2e32,m64n192s2e32}",result.stdout)

    def test_wrong_source_cannot_publish(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();source=root/"bad.cuh";source.write_bytes(b"unknown")
            out=root/"out.cuh";result=self.invoke(source,out)
            self.assertNotEqual(result.returncode,0);self.assertIn("source SHA differs",result.stderr)
            self.assertFalse(out.exists())


if __name__=="__main__":unittest.main()

import hashlib
from pathlib import Path
import unittest

import overlay


SOURCE = (
    overlay.REPO
    / "reports/qwen3-fully-resident-control/vllm-image/vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh"
)


class OverlayTest(unittest.TestCase):
    def test_reuses_only_the_admitted_producer_overlay(self):
        raw = SOURCE.read_bytes()
        output, record, patch = overlay.transform(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), overlay.SOURCE_SHA)
        self.assertIn(b"kNumGroups == 256", output)
        self.assertIn(b"SHAPE_N == 4096 and SHAPE_K == 6144", output)
        self.assertIn(b"SHAPE_N == 6144 and SHAPE_K == 2048", output)
        marker = b"    // CONSUMER WARP GROUPS (math warps, 232 regs)\n"
        self.assertEqual(raw.split(marker, 1)[1], output.split(marker, 1)[1])
        self.assertEqual(record["base_qwen_overlay_sha256"], overlay.BASE_SHA256)
        self.assertIn(b"mirage_glm_sm120_indirect_fp8_gemm.cuh", patch)

    def test_rejects_unknown_native_source(self):
        raw = bytearray(SOURCE.read_bytes())
        raw[-1] ^= 1
        with self.assertRaises(ValueError):
            overlay.transform(bytes(raw))


if __name__ == "__main__":
    unittest.main()

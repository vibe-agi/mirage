from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional Build dependency
    np = None

from mirage.adapters.glm_moe_dsa_fp8 import (
    combine_deepgemm_scales,
    requantize_fp8_block_weight,
)
from mirage.errors import MirageError


@unittest.skipIf(np is None, "NumPy Build dependency is unavailable")
class GlmMoeDsaFp8TransformTest(unittest.TestCase):
    @staticmethod
    def _oracle_report():
        path = (
            Path(__file__).resolve().parents[1]
            / "reports"
            / "glm53-753b-fp8-transform-oracle.json"
        )
        return json.loads(path.read_bytes())

    def _oracle_input(self):
        assert np is not None
        rows, columns = 128, 1024
        weight = (
            ((np.arange(rows * columns, dtype=np.int64) * 73 + 19) % 254)
            .astype(np.uint8)
            .reshape(rows, columns)
        )
        weight[weight == 127] = 126
        scale = np.array(
            [[1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]],
            dtype="<f4",
        )
        return weight.tobytes(), scale.tobytes()

    def test_matches_pinned_vllm_deepgemm_gb10_oracle(self) -> None:
        weight, scale = self._oracle_input()
        oracle = self._oracle_report()
        fixture = oracle["fixture"]
        expected = oracle["output"]
        self.assertEqual(hashlib.sha256(weight).hexdigest(), fixture["weight_sha256"])
        self.assertEqual(scale.hex(), fixture["scale_hex"])
        result = requantize_fp8_block_weight(weight, (128, 1024), scale, (1, 8))
        self.assertEqual(
            hashlib.sha256(result.weight).hexdigest(),
            expected["weight"]["physical_sha256"],
        )
        self.assertEqual(
            hashlib.sha256(result.scale).hexdigest(),
            expected["scale"]["physical_sha256"],
        )
        self.assertEqual(result.scale_shape, tuple(expected["scale"]["shape"]))
        self.assertEqual(
            result.scale_strides, tuple(expected["scale"]["element_strides"])
        )
        self.assertEqual(
            result.weight[:64].hex(),
            expected["weight"]["physical_prefix_hex"],
        )
        self.assertEqual(
            result.scale[:64].hex(),
            expected["scale"]["physical_prefix_hex"],
        )

    def test_combines_scale_rows_before_mn_major_storage(self) -> None:
        weight, scale = self._oracle_input()
        first = requantize_fp8_block_weight(weight, (128, 1024), scale, (1, 8))
        second = requantize_fp8_block_weight(weight, (128, 1024), scale, (1, 8))
        payload, shape, strides = combine_deepgemm_scales((first, second))
        self.assertEqual(shape, (256, 2))
        self.assertEqual(strides, (1, 256))
        self.assertEqual(len(payload), 256 * 2 * 4)
        # A simple concatenation of the two already-transposed scale images is
        # not the physical layout of a combined gate/up matrix.
        self.assertNotEqual(payload, first.scale + second.scale)

    def test_rejects_invalid_source_contracts(self) -> None:
        weight, scale = self._oracle_input()
        with self.assertRaisesRegex(MirageError, "scale shape differs"):
            requantize_fp8_block_weight(weight, (128, 1024), scale, (1, 7))
        invalid = bytearray(weight)
        invalid[0] = 0x7F
        with self.assertRaisesRegex(MirageError, "NaN code"):
            requantize_fp8_block_weight(bytes(invalid), (128, 1024), scale, (1, 8))


if __name__ == "__main__":
    unittest.main()

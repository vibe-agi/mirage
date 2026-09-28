from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import attention_output_tp_probe as probe


class AttentionOutputTpProbeTest(unittest.TestCase):
    def test_column_major_scale_rows_are_repacked_per_shard(self) -> None:
        words = [100 * column + row for column in range(3) for row in range(6)]
        payload = b"".join(word.to_bytes(4, "little") for word in words)
        actual = probe.slice_column_major_rows(
            payload,
            rows=6,
            columns=3,
            first_row=3,
            row_count=3,
            element_bytes=4,
        )
        expected = [3, 4, 5, 103, 104, 105, 203, 204, 205]
        self.assertEqual(
            actual, b"".join(word.to_bytes(4, "little") for word in expected)
        )

    def test_slice_rejects_invalid_storage_and_range(self) -> None:
        with self.assertRaisesRegex(probe.ProbeError, "outside"):
            probe.slice_column_major_rows(
                b"x" * 24,
                rows=6,
                columns=1,
                first_row=5,
                row_count=2,
                element_bytes=4,
            )

    def test_export_publishes_closed_immutable_tp2_shards(self) -> None:
        weight = bytes(range(24))
        words = [100 * column + row for column in range(2) for row in range(4)]
        scale = b"".join(word.to_bytes(4, "little") for word in words)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "tp2"
            receipt = probe.export_tp2_shards(
                output,
                weight=weight,
                weight_scale=scale,
                rows=4,
                columns=6,
                scale_columns=2,
            )

            self.assertEqual(
                json.loads((output / "receipt.json").read_bytes()), receipt
            )
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {
                    "rank0.weight.bin",
                    "rank0.weight_scale.bin",
                    "rank1.weight.bin",
                    "rank1.weight_scale.bin",
                    "receipt.json",
                },
            )
            self.assertEqual((output / "rank0.weight.bin").read_bytes(), weight[:12])
            self.assertEqual((output / "rank1.weight.bin").read_bytes(), weight[12:])
            expected_scales = ([0, 1, 100, 101], [2, 3, 102, 103])
            for rank, expected in enumerate(expected_scales):
                payload = (output / f"rank{rank}.weight_scale.bin").read_bytes()
                self.assertEqual(
                    payload,
                    b"".join(word.to_bytes(4, "little") for word in expected),
                )
                artifact = receipt["rank_shards"][rank]["artifacts"]
                for role in ("weight", "weight_scale"):
                    path = output / artifact[role]["file"]
                    self.assertEqual(path.stat().st_size, artifact[role]["bytes"])
                    self.assertEqual(
                        hashlib.sha256(path.read_bytes()).hexdigest(),
                        artifact[role]["sha256"],
                    )
            frozen_receipt = (output / "receipt.json").read_bytes()
            with self.assertRaisesRegex(probe.ProbeError, "already exists"):
                probe.export_tp2_shards(
                    output,
                    weight=weight,
                    weight_scale=scale,
                    rows=4,
                    columns=6,
                    scale_columns=2,
                )
            self.assertEqual((output / "receipt.json").read_bytes(), frozen_receipt)


if __name__ == "__main__":
    unittest.main()

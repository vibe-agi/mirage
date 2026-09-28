from __future__ import annotations

import unittest

from . import boundary
from .capture import TargetBatchError


class BoundaryDescriptorTest(unittest.TestCase):
    def test_target_fixture_derives_contiguous_history(self) -> None:
        self.assertEqual(
            boundary.target_fixture(2),
            {
                "batch_size": 2,
                "suffix_ids": (358, 2776),
                "suffix_positions": (2048, 2049),
                "continuation_id": 264,
                "continuation_position": 2050,
            },
        )
        self.assertEqual(
            boundary.target_fixture(5),
            {
                "batch_size": 5,
                "suffix_ids": (358, 2776, 264, 220, 98360),
                "suffix_positions": (2048, 2049, 2050, 2051, 2052),
                "continuation_id": 4666,
                "continuation_position": 2053,
            },
        )

    def test_target_fixture_rejects_non_capacity_batch(self) -> None:
        for batch_size in (True, 2.0, 1, 6):
            with self.subTest(batch_size=batch_size):
                with self.assertRaises(TargetBatchError):
                    boundary.target_fixture(batch_size)

    def test_first_ranked_topk_boundary(self) -> None:
        descriptor = boundary.boundary_descriptor(2048, 2048, [2048, 2049])
        self.assertEqual(descriptor["per_token_seq_lens"], [2049, 2050])
        self.assertEqual(descriptor["query_start_loc"], [0, 2])

    def test_rejects_non_boundary_fixture(self) -> None:
        for prefix, topk, positions in (
            (2047, 2048, [2047, 2048]),
            (2048, 2048, [2049, 2050]),
            (True, 2048, [2048, 2049]),
        ):
            with self.subTest(prefix=prefix, topk=topk, positions=positions):
                with self.assertRaises(TargetBatchError):
                    boundary.boundary_descriptor(prefix, topk, positions)


if __name__ == "__main__":
    unittest.main()

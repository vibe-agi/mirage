from __future__ import annotations

import unittest

from . import capture


class CausalDescriptorTest(unittest.TestCase):
    def test_m2_descriptor_is_one_request_and_token_causal(self) -> None:
        self.assertEqual(
            capture.causal_descriptor([4, 5], 128),
            {
                "num_reqs": 1,
                "query_len": 2,
                "query_start_loc": [0, 2],
                "positions": [4, 5],
                "slot_mapping": [4, 5],
                "req_id_per_token": [0, 0],
                "request_seq_lens": [6],
                "per_token_seq_lens": [5, 6],
                "decode_lens": [2],
            },
        )
        fixture = capture.fixture_contract(
            [9703, 11, 1879, 0], [358, 2776], [4, 5], 128
        )
        self.assertEqual(fixture["suffix"]["per_token_seq_lens"], [5, 6])

    def test_rejects_noncausal_or_unsafe_inputs(self) -> None:
        for positions, limit in (
            ([], 128),
            ([4, 6], 128),
            ([4, True], 128),
            ([127, 128], 128),
        ):
            with self.subTest(positions=positions, limit=limit):
                with self.assertRaises(capture.TargetBatchError):
                    capture.causal_descriptor(positions, limit)
        with self.assertRaisesRegex(capture.TargetBatchError, "immediately follow"):
            capture.fixture_contract([1, 2, 3, 4], [5, 6], [5, 6], 128)
        with self.assertRaisesRegex(capture.TargetBatchError, "exactly two"):
            capture.fixture_contract([1], [2], [1], 128)


if __name__ == "__main__":
    unittest.main()

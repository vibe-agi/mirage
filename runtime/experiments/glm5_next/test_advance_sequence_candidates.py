from __future__ import annotations

import copy
import unittest

from advance_sequence_candidates import CandidateAdvanceError, advance


def _receipt() -> dict[str, object]:
    return {
        "schema_version": 1,
        "probe": "glm5next-layer-streamed-sequence-reference",
        "status": "pass",
        "final": {
            "all_generations_complete": False,
            "sequences": [
                {
                    "request_id": "alpha",
                    "candidate_continuation_token_ids": [10, 99],
                    "teacher_forced": {
                        "verified_candidate_prefix_tokens": 1,
                        "max_new_tokens": 3,
                        "generation_complete": False,
                        "recommended_continuation_token_ids": [10, 11],
                    },
                },
                {
                    "request_id": "beta",
                    "candidate_continuation_token_ids": [],
                    "teacher_forced": {
                        "verified_candidate_prefix_tokens": 0,
                        "max_new_tokens": 2,
                        "generation_complete": False,
                        "recommended_continuation_token_ids": [20],
                    },
                },
            ],
        },
    }


class CandidateAdvanceTest(unittest.TestCase):
    def test_retains_only_verified_prefix_and_one_authoritative_token(self) -> None:
        result = advance(_receipt())
        self.assertEqual(
            result["sequences"],
            [
                {"request_id": "alpha", "continuation_token_ids": [10, 11]},
                {"request_id": "beta", "continuation_token_ids": [20]},
            ],
        )
        self.assertFalse(result["all_generations_complete"])

    def test_rejects_recommendation_that_changes_verified_prefix(self) -> None:
        receipt = copy.deepcopy(_receipt())
        receipt["final"]["sequences"][0]["teacher_forced"][
            "recommended_continuation_token_ids"
        ] = [12, 11]
        with self.assertRaisesRegex(CandidateAdvanceError, "verified prefix"):
            advance(receipt)

    def test_complete_sequence_does_not_grow(self) -> None:
        receipt = _receipt()
        row = receipt["final"]["sequences"][0]
        row["candidate_continuation_token_ids"] = [10, 11, 12]
        row["teacher_forced"] = {
            "verified_candidate_prefix_tokens": 3,
            "max_new_tokens": 3,
            "generation_complete": True,
            "recommended_continuation_token_ids": [10, 11, 12],
        }
        result = advance(receipt)
        self.assertEqual(result["sequences"][0]["continuation_token_ids"], [10, 11, 12])


if __name__ == "__main__":
    unittest.main()

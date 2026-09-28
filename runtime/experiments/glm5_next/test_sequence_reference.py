from __future__ import annotations

import unittest

from layerwise_reference import ReferenceProbeError
from sequence_reference import (
    SequenceSpec,
    _parse_sequences,
    _teacher_forced_verdict,
)


def _fixture() -> dict[str, object]:
    return {
        "schema_version": 1,
        "sequence_limit": 8,
        "prompts": [
            {
                "request_id": "alpha",
                "input_token_ids": [1, 2, 3],
                "input_tokens": 3,
                "max_new_tokens": 3,
            },
            {
                "request_id": "beta",
                "input_token_ids": [4, 5],
                "input_tokens": 2,
                "max_new_tokens": 2,
            },
        ],
    }


class SequenceFixtureTest(unittest.TestCase):
    def test_prompt_only_and_exact_candidate_mapping(self) -> None:
        prompt_only = _parse_sequences(_fixture(), None, 8)
        self.assertEqual([row.request_id for row in prompt_only], ["alpha", "beta"])
        self.assertEqual(prompt_only[0].continuation_token_ids, ())

        candidates = {
            "schema_version": 1,
            "sequences": [
                {"request_id": "alpha", "continuation_token_ids": [7, 8]},
                {"request_id": "beta", "continuation_token_ids": []},
            ],
        }
        parsed = _parse_sequences(_fixture(), candidates, 8)
        self.assertEqual(parsed[0].token_ids, (1, 2, 3, 7, 8))
        self.assertEqual(parsed[1].token_ids, (4, 5))

    def test_candidate_ids_must_match_prompt_ids(self) -> None:
        candidates = {
            "schema_version": 1,
            "sequences": [
                {"request_id": "alpha", "continuation_token_ids": []},
            ],
        }
        with self.assertRaisesRegex(ReferenceProbeError, "exactly match"):
            _parse_sequences(_fixture(), candidates, 8)

    def test_rejects_candidate_beyond_generation_or_sequence_limit(self) -> None:
        candidates = {
            "schema_version": 1,
            "sequences": [
                {
                    "request_id": "alpha",
                    "continuation_token_ids": [6, 7, 8, 9],
                },
                {"request_id": "beta", "continuation_token_ids": []},
            ],
        }
        with self.assertRaisesRegex(ReferenceProbeError, "max_new_tokens"):
            _parse_sequences(_fixture(), candidates, 8)


class TeacherForcedVerdictTest(unittest.TestCase):
    def test_empty_candidate_recommends_authoritative_next_token(self) -> None:
        spec = SequenceSpec("alpha", (1, 2, 3), (), 3)
        verdict = _teacher_forced_verdict(spec, [10, 11, 12])
        self.assertTrue(verdict["candidate_matches"])
        self.assertFalse(verdict["generation_complete"])
        self.assertEqual(verdict["recommended_continuation_token_ids"], [12])

    def test_first_mismatch_truncates_untrusted_suffix(self) -> None:
        spec = SequenceSpec("alpha", (1, 2, 3), (12, 99, 88), 3)
        # Positions 2, 3, 4 predict the three teacher-forced continuation IDs.
        verdict = _teacher_forced_verdict(spec, [4, 5, 12, 13, 77, 91])
        self.assertFalse(verdict["candidate_matches"])
        self.assertEqual(verdict["first_mismatch_offset"], 1)
        self.assertEqual(verdict["verified_candidate_prefix_tokens"], 1)
        self.assertEqual(verdict["recommended_continuation_token_ids"], [12, 13])

    def test_exact_full_candidate_is_complete(self) -> None:
        spec = SequenceSpec("alpha", (1, 2), (6, 7), 2)
        verdict = _teacher_forced_verdict(spec, [3, 6, 7, 8])
        self.assertTrue(verdict["candidate_matches"])
        self.assertTrue(verdict["generation_complete"])
        self.assertEqual(verdict["recommended_continuation_token_ids"], [6, 7])


if __name__ == "__main__":
    unittest.main()

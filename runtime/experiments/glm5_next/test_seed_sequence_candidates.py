from __future__ import annotations

import unittest

from seed_sequence_candidates import CandidateSeedError, seed_candidates


def _fixture() -> dict[str, object]:
    return {
        "schema_version": 1,
        "sequence_limit": 8,
        "prompts": [
            {
                "request_id": "alpha",
                "input_token_ids": [1, 2],
                "input_tokens": 2,
                "max_new_tokens": 2,
            },
            {
                "request_id": "beta",
                "input_token_ids": [3],
                "input_tokens": 1,
                "max_new_tokens": 2,
            },
        ],
    }


class CandidateSeedTest(unittest.TestCase):
    def test_preserves_fixture_order_and_requires_echoed_token_ids(self) -> None:
        calls: list[tuple[str, dict[str, object], float]] = []

        def post(url: str, payload: dict[str, object], timeout: float) -> object:
            calls.append((url, payload, timeout))
            return {
                "choices": [
                    {
                        "index": 1,
                        "prompt_token_ids": [3],
                        "token_ids": [30, 31],
                    },
                    {
                        "index": 0,
                        "prompt_token_ids": [1, 2],
                        "token_ids": [10, 11],
                    },
                ]
            }

        result = seed_candidates(
            _fixture(),
            endpoint="http://spark:8888/",
            model="candidate",
            timeout=12,
            post_json=post,
        )
        self.assertFalse(result["acceptance_authority"])
        self.assertEqual(
            result["sequences"],
            [
                {"request_id": "alpha", "continuation_token_ids": [10, 11]},
                {"request_id": "beta", "continuation_token_ids": [30, 31]},
            ],
        )
        self.assertEqual(calls[0][0], "http://spark:8888/v1/completions")
        self.assertEqual(calls[0][1]["prompt"], [[1, 2], [3]])
        self.assertTrue(calls[0][1]["return_token_ids"])
        self.assertTrue(calls[0][1]["ignore_eos"])

    def test_rejects_server_retokenization(self) -> None:
        response = {
            "choices": [
                {"index": 0, "prompt_token_ids": [9], "token_ids": [10, 11]},
                {"index": 1, "prompt_token_ids": [3], "token_ids": [30, 31]},
            ]
        }
        with self.assertRaisesRegex(CandidateSeedError, "changed in transit"):
            seed_candidates(
                _fixture(),
                endpoint="http://spark",
                model="candidate",
                timeout=1,
                post_json=lambda *_: response,
            )

    def test_rejects_short_generation(self) -> None:
        response = {
            "choices": [
                {"index": 0, "prompt_token_ids": [1, 2], "token_ids": [10]},
                {"index": 1, "prompt_token_ids": [3], "token_ids": [30, 31]},
            ]
        }
        with self.assertRaisesRegex(CandidateSeedError, "returned 1 of 2"):
            seed_candidates(
                _fixture(),
                endpoint="http://spark",
                model="candidate",
                timeout=1,
                post_json=lambda *_: response,
            )

    def test_groups_different_generation_lengths(self) -> None:
        fixture = _fixture()
        fixture["prompts"][1]["max_new_tokens"] = 3
        calls: list[int] = []

        def post(_url: str, payload: dict[str, object], _timeout: float) -> object:
            count = int(payload["max_tokens"])
            calls.append(count)
            prompt = payload["prompt"][0]
            return {
                "choices": [
                    {
                        "index": 0,
                        "prompt_token_ids": prompt,
                        "token_ids": list(range(count)),
                    }
                ]
            }

        result = seed_candidates(
            fixture,
            endpoint="http://spark",
            model="candidate",
            timeout=1,
            post_json=post,
        )
        self.assertEqual(calls, [2, 3])
        self.assertEqual(len(result["sequences"][1]["continuation_token_ids"]), 3)

    def test_continues_from_an_exact_prefix(self) -> None:
        prefixes = {
            "schema_version": 1,
            "sequences": [
                {"request_id": "alpha", "continuation_token_ids": [10]},
                {"request_id": "beta", "continuation_token_ids": [30]},
            ],
        }

        def post(_url: str, payload: dict[str, object], _timeout: float) -> object:
            self.assertEqual(payload["prompt"], [[1, 2, 10], [3, 30]])
            self.assertEqual(payload["max_tokens"], 1)
            return {
                "choices": [
                    {
                        "index": 0,
                        "prompt_token_ids": [1, 2, 10],
                        "token_ids": [11],
                    },
                    {
                        "index": 1,
                        "prompt_token_ids": [3, 30],
                        "token_ids": [31],
                    },
                ]
            }

        result = seed_candidates(
            _fixture(),
            endpoint="http://spark",
            model="candidate",
            timeout=1,
            prefixes=prefixes,
            post_json=post,
        )
        self.assertEqual(
            result["sequences"],
            [
                {"request_id": "alpha", "continuation_token_ids": [10, 11]},
                {"request_id": "beta", "continuation_token_ids": [30, 31]},
            ],
        )


if __name__ == "__main__":
    unittest.main()

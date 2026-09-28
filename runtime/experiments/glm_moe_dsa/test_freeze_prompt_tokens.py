from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).parent
sys.path.insert(0, str(EXPERIMENT_DIR))
MODULE_PATH = EXPERIMENT_DIR / "freeze_prompt_tokens.py"
SPEC = importlib.util.spec_from_file_location("freeze_prompt_tokens", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
fixtures = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = fixtures
SPEC.loader.exec_module(fixtures)


class FakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        reasoning_effort: str,
    ) -> object:
        assert add_generation_prompt
        rendered = f"effort={reasoning_effort}|{messages[0]['content']}|assistant"
        return (
            {"input_ids": [1, 7, 9], "attention_mask": [1, 1, 1]}
            if tokenize
            else rendered
        )

    def encode(self, rendered: str, *, add_special_tokens: bool) -> list[int]:
        assert rendered and not add_special_tokens
        return [1, 7, 9]


class FreezePromptTokensTest(unittest.TestCase):
    def test_loads_exact_unique_public_prompt_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            path.write_text(json.dumps({"request_id": "one", "prompt": "hello"}) + "\n")
            self.assertEqual(
                fixtures._load_prompts(path, 1),
                [{"request_id": "one", "prompt": "hello"}],
            )

    def test_rejects_duplicate_prompt_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prompts.jsonl"
            line = json.dumps({"request_id": "same", "prompt": "hello"})
            path.write_text(f"{line}\n{line}\n")
            with self.assertRaisesRegex(Exception, "duplicate"):
                fixtures._load_prompts(path, 2)

    def test_freezes_chat_template_ids_and_round_trip(self) -> None:
        result = fixtures._encode_prompt(
            FakeTokenizer(),
            "hello",
            reasoning_effort="max",
            model_vocab_size=16,
        )
        self.assertEqual(result["token_ids"], [1, 7, 9])
        self.assertEqual(result["token_count"], 3)
        self.assertTrue(result["attention_mask_all_ones"])

    def test_rejects_invalid_attention_mask(self) -> None:
        with self.assertRaisesRegex(Exception, "attention_mask"):
            fixtures._token_ids({"input_ids": [1, 2], "attention_mask": [1, 0]})


if __name__ == "__main__":
    unittest.main()

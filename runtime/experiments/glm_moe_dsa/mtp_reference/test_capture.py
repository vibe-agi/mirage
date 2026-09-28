from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from . import capture


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


class TargetHistoryTest(unittest.TestCase):
    def make_history(self, root: Path) -> None:
        prompt = [1, 2]
        steps = [
            {"position": 0, "input_token": 1, "phase": "prefill", "greedy": 9},
            {"position": 1, "input_token": 2, "phase": "prefill", "greedy": 3},
            {"position": 2, "input_token": 3, "phase": "decode", "greedy": 4},
            {"position": 3, "input_token": 4, "phase": "decode", "greedy": 5},
        ]
        _write_json(
            root / "progress.json",
            {
                "identity": {
                    "model_id": capture.MODEL_ID,
                    "revision": capture.REVISION,
                    "input_sha256": "a" * 64,
                    "request": {"prompt_ids": prompt},
                },
                "generation": {"steps": steps},
            },
        )
        _write_json(root / "receipt.json", {"capture_completed": True})
        payload = bytes(12288)
        for position, row in enumerate(steps):
            directory = root / "positions" / f"position-{position:03d}"
            (directory / "tail").mkdir(parents=True)
            (directory / "tail" / "final_norm.bin").write_bytes(payload)
            _write_json(
                directory / "receipt.json",
                {
                    **row,
                    "tail": {
                        "final_norm": {
                            "file": "final_norm.bin",
                            "dtype": "BF16",
                            "shape": [1, 6144],
                            "element_strides": [6144, 1],
                            "bytes": 12288,
                            "sha256": capture.sha(payload),
                        }
                    },
                },
            )

    def test_derives_shifted_prompt_and_target_drafts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.make_history(root)
            _, steps, hidden, inputs, expected, provenance = (
                capture._validate_target_history(root, 2)
            )
            self.assertEqual(inputs, [2, 3])
            self.assertEqual(expected, [4, 5])
            self.assertEqual(len(steps), 4)
            self.assertEqual(len(hidden), 4)
            self.assertEqual(len(provenance["positions"]), 4)

    def test_rejects_mutated_hidden_payload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.make_history(root)
            path = root / "positions/position-000/tail/final_norm.bin"
            path.write_bytes(b"x" + path.read_bytes()[1:])
            with self.assertRaisesRegex(ValueError, "bytes/hash differ"):
                capture._validate_target_history(root, 2)

    def test_rejects_nonterminal_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            self.make_history(root)
            _write_json(root / "receipt.json", {"capture_completed": False})
            with self.assertRaisesRegex(capture.MTPReferenceError, "not a terminal"):
                capture._validate_target_history(root, 2)


class PercentileTest(unittest.TestCase):
    def test_uses_nearest_rank(self) -> None:
        self.assertEqual(capture._percentile(list(range(1, 21)), 0.95), 19)
        self.assertEqual(capture._percentile([3.0], 0.95), 3.0)

    def test_rejects_invalid_input(self) -> None:
        with self.assertRaisesRegex(capture.MTPReferenceError, "requires samples"):
            capture._percentile([], 0.95)
        with self.assertRaisesRegex(capture.MTPReferenceError, "requires samples"):
            capture._percentile([1.0], 0.0)


if __name__ == "__main__":
    unittest.main()

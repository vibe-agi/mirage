from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mirage.capture_client import capture_openai_routes
from mirage.errors import MirageError
from mirage.trace_io import load_trace


class CaptureClientTest(unittest.TestCase):
    def test_captures_multiple_requests_into_one_trace(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        routes = np.array([[[1], [2]]], dtype=np.uint16)
        stream = io.BytesIO()
        np.save(stream, routes)
        encoded = base64.b64encode(stream.getvalue()).decode()
        response = {
            "choices": [{"index": 0, "routed_experts": encoded}],
            "usage": {"prompt_tokens": 1},
        }
        calls: list[dict[str, object]] = []

        def fake_post(url: str, payload: dict[str, object], timeout: float) -> object:
            self.assertEqual(url, "http://spark/v1/completions")
            self.assertGreater(timeout, 0)
            calls.append(payload)
            return response

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            prompts = root / "prompts.jsonl"
            prompts.write_text(
                json.dumps({"request_id": "a", "prompt": "alpha"})
                + "\n"
                + json.dumps({"request_id": "b", "prompt": "beta"})
                + "\n"
            )
            output = root / "proxy.jsonl"
            with patch("mirage.capture_client._post_json", side_effect=fake_post):
                summary = capture_openai_routes(
                    prompts,
                    endpoint="http://spark",
                    model="model",
                    layers=(0, 1),
                    output=output,
                    raw_dir=root / "raw",
                )
            events = load_trace(output, role="proxy")
            raw_files = tuple((root / "raw").iterdir())
        self.assertEqual(summary.requests, 2)
        self.assertEqual(summary.events, 4)
        self.assertEqual(len(events), 4)
        self.assertEqual(len(raw_files), 2)
        self.assertEqual([call["request_id"] for call in calls], ["a", "b"])
        self.assertTrue(all(call["max_tokens"] == 1 for call in calls))

    def test_rejects_duplicate_prompt_ids(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "prompts.jsonl"
            row = json.dumps({"request_id": "same", "prompt": "text"})
            path.write_text(row + "\n" + row + "\n")
            with self.assertRaisesRegex(MirageError, "duplicate request_id"):
                capture_openai_routes(
                    path,
                    endpoint="http://spark",
                    model="model",
                    layers=(0,),
                    output=Path(raw) / "trace.jsonl",
                )


if __name__ == "__main__":
    unittest.main()

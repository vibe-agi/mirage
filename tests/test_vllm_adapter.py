from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from mirage.errors import MirageError
from mirage.vllm_adapter import decode_response


class VllmAdapterTest(unittest.TestCase):
    def test_decodes_integer_npy_payload(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        routes = np.array(
            [
                [[0, 0], [1, 2], [3, 4]],
                [[0, 0], [2, 3], [4, 5]],
            ],
            dtype=np.uint16,
        )
        stream = io.BytesIO()
        np.save(stream, routes)
        response = {
            "choices": [
                {
                    "index": 0,
                    "routed_experts": base64.b64encode(stream.getvalue()).decode(),
                }
            ]
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "response.json"
            path.write_text(json.dumps(response))
            events = decode_response(
                path,
                request_id="r",
                layers=(1, 2),
                token_start=0,
                token_count=2,
            )
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0].key.layer_id, 1)
        self.assertEqual(events[0].selected_expert_ids, frozenset((1, 2)))

    def test_rejects_dense_zero_rows_when_selected(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not installed")
        stream = io.BytesIO()
        np.save(stream, np.zeros((1, 1, 2), dtype=np.uint8))
        response = {
            "choices": [
                {
                    "index": 0,
                    "routed_experts": base64.b64encode(stream.getvalue()).decode(),
                }
            ]
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "response.json"
            path.write_text(json.dumps(response))
            with self.assertRaisesRegex(MirageError, "duplicate routed Expert"):
                decode_response(path, request_id="r", layers=(0,))


if __name__ == "__main__":
    unittest.main()

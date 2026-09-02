from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mirage.cli import _positive_int, parse_bytes, parse_layers
from mirage.errors import MirageError
from mirage.model import ExpertKey
from mirage.trace_io import load_manifest, load_trace


class TraceIoTest(unittest.TestCase):
    def test_loads_manifest_and_proxy_trace(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            trace = root / "trace.jsonl"
            trace.write_text(
                json.dumps(
                    {
                        "request_id": "r",
                        "token_index": 0,
                        "layer_id": 2,
                        "top_expert_ids": [3, 4],
                        "router_scores": [0.7, 0.2],
                        "selected_expert_ids": [3],
                    }
                )
                + "\n"
            )
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "experts": [
                            {"layer_id": 2, "expert_id": 3, "resident_bytes": 99}
                        ],
                    }
                )
            )
            events = load_trace(trace, role="proxy")
            layout = load_manifest(manifest)
        self.assertEqual(events[0].candidates[0].expert_id, 3)
        self.assertEqual(layout.bytes_for(ExpertKey(2, 3)), 99)

    def test_duplicate_event_fails_closed(self) -> None:
        row = {
            "request_id": "r",
            "token_index": 0,
            "layer_id": 0,
            "top_expert_ids": [1],
            "router_scores": [1.0],
        }
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "trace.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
            with self.assertRaisesRegex(MirageError, "duplicate event key"):
                load_trace(path, role="proxy")

    def test_byte_quantities(self) -> None:
        self.assertEqual(parse_bytes("160GiB"), 160 * 1024**3)
        self.assertEqual(parse_bytes("4096"), 4096)
        with self.assertRaises(MirageError):
            parse_bytes("1GB")

    def test_layer_ranges(self) -> None:
        self.assertEqual(parse_layers("3-5,8,10-11"), (3, 4, 5, 8, 10, 11))
        with self.assertRaises(MirageError):
            parse_layers("5-3")

    def test_positive_integer(self) -> None:
        self.assertEqual(_positive_int("8", "window"), 8)
        for invalid in ("0", "-1", "abc"):
            with self.assertRaises(MirageError):
                _positive_int(invalid, "window")


if __name__ == "__main__":
    unittest.main()

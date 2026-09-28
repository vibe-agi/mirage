from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from test_block_store_binding import _write_pack

from mirage.block_store import PackedBlockStore
from mirage.errors import MirageError
from mirage.io_benchmark import benchmark_pack_io


class PackIoBenchmarkTest(unittest.TestCase):
    def test_reports_first_and_repeat_pass_with_reader_counters(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            packed = _write_pack(root)
            binding = root / "binding.json"
            with PackedBlockStore(packed, verify_pack=True) as store:
                store.write_binding_receipt(binding)
            with PackedBlockStore(packed, binding_receipt=binding) as store:
                experts = store.available_experts
                report = benchmark_pack_io(store, experts, rounds=2)
        self.assertEqual(report.reader_mode, "buffered-pread")
        self.assertEqual(report.activation_open_calls, 1)
        self.assertEqual(len(report.rounds), 2)
        self.assertEqual(report.rounds[0].phase, "first-pass")
        self.assertEqual(report.rounds[1].phase, "repeat")
        self.assertEqual(report.rounds[0].operations, len(experts))
        self.assertEqual(report.rounds[0].open_calls, 0)
        self.assertEqual(report.rounds[0].useful_bytes, 4)
        self.assertEqual(report.rounds[0].submitted_bytes, 4)
        self.assertEqual(report.rounds[0].read_amplification, 1.0)
        self.assertEqual(report.first_pass_latency.samples, len(experts))
        self.assertEqual(report.repeat_latency.samples, len(experts))

    def test_requires_verified_binding_and_available_experts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            packed = _write_pack(Path(raw))
            with (
                PackedBlockStore(packed) as store,
                self.assertRaisesRegex(MirageError, "verified"),
            ):
                benchmark_pack_io(store, store.available_experts, rounds=1)


if __name__ == "__main__":
    unittest.main()

"""Offline historical-input seam; no reference file becomes Mirage input."""
from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from nonzero_intermediates.history import historical_inputs

from mirage.errors import MirageError

OFFICIAL = Path(os.environ.get(
    "MIRAGE_FROZEN_WORKER_REFERENCE",
    "/private/tmp/mirage-performance.7OHfX9/worker-reference",
))


class HistoricalInputTests(unittest.TestCase):
    def test_fifo_receipt_fails_without_waiting_for_a_writer(self):
        with tempfile.TemporaryDirectory(prefix="mirage-history-test-") as raw:
            root = Path(raw).resolve()
            os.mkfifo(root / "receipt.json")
            child = subprocess.run([
                sys.executable, "-B", "-c",
                ("from nonzero_intermediates.history import historical_inputs; "
                "import sys; "
                "manager=historical_inputs(sys.argv[1]); manager.__enter__()"),
                str(root),
            ], capture_output=True, timeout=5, check=False)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"requires a regular file", child.stderr)

    def test_unrecognized_receipt_is_not_reinterpreted_as_historical_input(self):
        with tempfile.TemporaryDirectory(prefix="mirage-history-test-") as raw:
            root = Path(raw).resolve()
            (root / "receipt.json").write_bytes(b'{"native_input_authorized":true}')
            with self.assertRaises(ValueError), historical_inputs(root):
                self.fail("untrusted fixture reached caller")

    @unittest.skipUnless(OFFICIAL.is_dir(), "requires the immutable official 52c/671 archive")
    def test_receipt_copy_cannot_change_immutable_case_offsets(self):
        with historical_inputs(OFFICIAL) as fixture:
            detached = fixture.receipt()
            original = fixture.cases[0].cache_inputs[0].source_file_offset
            detached["cases"][0]["cache_inputs"][0]["source_file_offset"] = 0
            self.assertEqual(fixture.cases[0].cache_inputs[0].source_file_offset, original)
            self.assertFalse(fixture.receipt()["mirage_input_authorized"])

    @unittest.skipUnless(OFFICIAL.is_dir(), "requires the immutable official 52c/671 archive")
    def test_retained_source_mutation_rejects_before_caller_can_publish(self):
        with tempfile.TemporaryDirectory(prefix="mirage-history-mutation-") as raw:
            root = Path(raw).resolve()
            # Independent copies: never modify or relink the immutable original.
            for name in ("receipt.json", "first.safetensors"):
                shutil.copyfile(OFFICIAL / name, root / name)
            entered = False
            with self.assertRaises(MirageError), historical_inputs(root):
                entered = True
                with (root / "first.safetensors").open("r+b") as stream:
                    stream.seek(-1, os.SEEK_END)
                    value = stream.read(1)
                    stream.seek(-1, os.SEEK_END)
                    stream.write(bytes([value[0] ^ 1]))
            self.assertTrue(entered)

    @unittest.skipUnless(OFFICIAL.is_dir(), "requires the immutable official 52c/671 archive")
    def test_positions_use_previous_post_cache_not_current_expected_state(self):
        with historical_inputs(OFFICIAL) as fixture:
            self.assertEqual([(c.position, c.token, c.history_position) for c in fixture.cases],
                             [(1, 43, 0), (63, 105, 62), (64, 106, 63)])
            self.assertEqual(fixture.source_receipt_sha256,
                             "52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64")
            final = fixture.cases[2]
            self.assertEqual(final.expected_frame_sha256,
                             "651b6a2ec38362c0e9eadc7438923aceffa921f813923d85973d438c189c2e7b")
            self.assertEqual([v.shape for v in final.cache_inputs],
                             [(2, 64, 656), (2, 64, 132)])
            self.assertEqual([len(v.raw) for v in final.cache_inputs], [83968, 16896])
            self.assertTrue(all("position.63.layer.0." in v.source_tensor
                                for v in final.cache_inputs))
            # Post-p63 has no second physical page; these bytes are actually read,
            # not synthesized to turn a p0 fixture into a nonzero one.
            self.assertEqual(final.cache_inputs[0].raw[41984:], bytes(41984))
            self.assertEqual(final.cache_inputs[1].raw[8448:], bytes(8448))
            self.assertNotEqual(final.cache_inputs[0].raw, final.expected_states[3].raw)
            with self.assertRaises(dataclasses.FrozenInstanceError):
                final.cache_inputs[0].source_file_offset = 0
            self.assertIsInstance(final.cache_inputs[0].raw, bytes)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mirage.errors import MirageError
from mirage.io_reader import (
    BufferedPreadReader,
    DirectPreadReader,
    open_reader,
    plan_aligned_read,
    read_file_bytes,
)


class AlignedReadTest(unittest.TestCase):
    def test_expands_unaligned_range_to_direct_io_envelope(self) -> None:
        span = plan_aligned_read(4097, 4096, alignment=4096, file_size=16384)
        self.assertEqual(span.physical_offset, 4096)
        self.assertEqual(span.physical_length, 8192)
        self.assertEqual(span.prefix, 1)

    def test_last_envelope_can_extend_past_logical_eof(self) -> None:
        span = plan_aligned_read(8191, 2, alignment=4096, file_size=8193)
        self.assertEqual(span.physical_offset, 4096)
        self.assertEqual(span.physical_length, 8192)
        self.assertEqual(span.prefix, 4095)

    def test_rejects_out_of_bounds_and_invalid_alignment(self) -> None:
        with self.assertRaisesRegex(MirageError, "outside"):
            plan_aligned_read(8, 2, alignment=8, file_size=9)
        with self.assertRaisesRegex(MirageError, "power of two"):
            plan_aligned_read(0, 1, alignment=3, file_size=1)


class BufferedPreadReaderTest(unittest.TestCase):
    def test_whole_file_read_rejects_growth_including_initially_empty_file(
        self,
    ) -> None:
        for payload in (b"", b"{}"):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as raw:
                path = Path(raw) / "metadata"
                path.write_bytes(payload)
                fstat = os.fstat
                grew = False

                def append_after_stat(fd, fstat=fstat, path=path):
                    nonlocal grew
                    observed = fstat(fd)
                    if not grew:
                        grew = True
                        with path.open("ab") as stream:
                            stream.write(b"unverified-tail")
                    return observed

                with (
                    patch("os.fstat", side_effect=append_after_stat),
                    self.assertRaisesRegex(MirageError, "changed"),
                ):
                    read_file_bytes(path)
                self.assertTrue(grew)

    def test_fifo_is_rejected_without_waiting_for_a_writer(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "fifo"
            os.mkfifo(path)
            code = f"""
import sys
sys.path[:] = {sys.path!r}
from pathlib import Path
from mirage.errors import MirageError
from mirage.io_reader import BufferedPreadReader
try:
    reader = BufferedPreadReader(Path(sys.argv[1]))
except MirageError as error:
    assert 'regular file' in str(error), str(error)
else:
    reader.close()
    raise AssertionError('FIFO was admitted')
"""
            result = subprocess.run(
                [sys.executable, "-B", "-c", code, str(path)],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_type_check_uses_open_fd_and_closes_rejected_descriptors(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "ordinary-file"
            path.write_bytes(b"data")
            # Substitute the OS result after all path checks: only fstat(fd)
            # can tell that the opened object is not the ordinary path above.
            descriptor = os.open(os.devnull, os.O_RDONLY)
            try:
                with (
                    patch("os.open", return_value=descriptor),
                    self.assertRaisesRegex(MirageError, "regular file"),
                ):
                    BufferedPreadReader(path)
                with self.assertRaises(OSError):
                    os.fstat(descriptor)
            finally:
                try:
                    os.close(descriptor)
                except OSError:
                    pass

    def test_reads_positionally_and_reports_useful_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "blocks"
            path.write_bytes(bytes(range(32)))
            reader = BufferedPreadReader(path)
            try:
                self.assertEqual(reader.read_exact(3, 5, "slice"), bytes(range(3, 8)))
                stats = reader.snapshot()
            finally:
                reader.close()
        self.assertEqual(stats.mode, "buffered-pread")
        self.assertEqual(stats.open_calls, 1)
        self.assertEqual(stats.read_calls, 1)
        self.assertEqual(stats.useful_bytes, 5)
        self.assertEqual(stats.submitted_bytes, 5)
        self.assertEqual(stats.read_amplification, 1.0)

    def test_unknown_mode_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "blocks"
            path.write_bytes(b"data")
            with self.assertRaisesRegex(MirageError, "unknown"):
                open_reader(path, mode="imaginary")


@unittest.skipUnless(
    sys.platform.startswith("linux") and hasattr(os, "O_DIRECT"),
    "Linux O_DIRECT is required",
)
class DirectPreadReaderTest(unittest.TestCase):
    def test_reads_unaligned_logical_range_from_aligned_envelope(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "blocks"
            payload = bytes(range(256)) * 32
            path.write_bytes(payload)
            reader = DirectPreadReader(path, alignment=4096)
            try:
                self.assertEqual(
                    reader.read_exact(4097, 8, "slice"), payload[4097:4105]
                )
                stats = reader.snapshot()
            finally:
                reader.close()
        self.assertEqual(stats.useful_bytes, 8)
        self.assertEqual(stats.submitted_bytes, 4096)
        self.assertEqual(stats.read_amplification, 512.0)


if __name__ == "__main__":
    unittest.main()

"""Host filesystem contracts for the build-only cubin embedding boundary."""

from __future__ import annotations

import hashlib
import importlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ABC_SHA = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class VerifiedCubinTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mirage-verified-cubin-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def test_fifo_is_rejected_without_waiting_for_a_writer(self):
        fifo = self.root / "blocked.cubin"
        os.mkfifo(fifo)
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(HERE / "verified_cubin.py"),
                "--check",
                str(fifo),
                "--sha256",
                ABC_SHA,
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("regular file", result.stderr)

    def test_verification_reads_the_opened_file_not_a_replacement_path(self):
        helper = importlib.import_module("verified_cubin")
        artifact = self.root / "artifact.cubin"
        replacement = self.root / "replacement.cubin"
        artifact.write_bytes(b"abc")
        replacement.write_bytes(b"not the admitted bytes")
        real_open = os.open
        replaced = False

        def open_then_replace(path, flags, *args, **kwargs):
            nonlocal replaced
            fd = real_open(path, flags, *args, **kwargs)
            if os.fspath(path) in (artifact.name, str(artifact)):
                os.replace(replacement, artifact)
                replaced = True
            return fd

        with patch.object(os, "open", side_effect=open_then_replace):
            retained = helper.read_verified(artifact, ABC_SHA)
        self.assertTrue(replaced)
        self.assertIs(type(retained), bytes)
        self.assertEqual(retained, b"abc")
        self.assertEqual(artifact.read_bytes(), b"not the admitted bytes")

    def test_header_contains_verified_bytes_even_if_input_path_is_replaced(self):
        helper = importlib.import_module("verified_cubin")
        artifact = self.root / "artifact.cubin"
        source = self.root / "source.py"
        output = self.root / "generated.hpp"
        original = b"\x7fELF\x01"
        artifact.write_bytes(original)
        source.write_bytes(b"abc")
        replacement = self.root / "replacement.cubin"
        replacement.write_bytes(b"\x7fELF\xff")
        real_open = os.open
        replaced = False

        def open_source_then_replace_input(path, flags, *args, **kwargs):
            nonlocal replaced
            fd = real_open(path, flags, *args, **kwargs)
            if os.fspath(path) in (source.name, str(source)):
                os.replace(replacement, artifact)
                replaced = True
            return fd

        pin = hashlib.sha256(original).hexdigest()
        with patch.object(os, "open", side_effect=open_source_then_replace_input):
            self.assertEqual(
                helper.main(
                    [
                        "--input",
                        str(artifact),
                        "--source",
                        str(source),
                        "--output",
                        str(output),
                        "--input-sha256",
                        pin,
                        "--source-sha256",
                        ABC_SHA,
                        "--symbol",
                        "norm_rope_shared",
                    ]
                ),
                0,
            )
        self.assertTrue(replaced)
        self.assertEqual(artifact.read_bytes(), b"\x7fELF\xff")
        self.assertEqual(
            output.read_text(),
            (
                "#pragma once\n"
                "namespace mirage::backends::glm_moe_dsa_resident::embedded {\n"
                "alignas(16) inline constexpr unsigned char norm_rope_shared_cubin[]"
                "{0x7f,0x45,0x4c,0x46,0x01,};\n"
                f'inline constexpr char norm_rope_shared_cubin_sha256[] = "{pin}";\n'
                f'inline constexpr char norm_rope_shared_source_sha256[] = "{ABC_SHA}";\n'
                "}\n"
            ),
        )

    def test_nonregular_symlink_and_traversal_paths_fail_closed(self):
        helper = importlib.import_module("verified_cubin")
        regular = self.root / "regular"
        regular.write_bytes(b"abc")
        folder = self.root / "folder"
        folder.mkdir()
        (folder / "regular").write_bytes(b"abc")
        leaf_link = self.root / "leaf-link"
        leaf_link.symlink_to(regular)
        parent_link = self.root / "parent-link"
        parent_link.symlink_to(folder, target_is_directory=True)
        paths = (
            "/dev/null",
            "/dev/zero",
            folder,
            leaf_link,
            parent_link / "regular",
            str(folder) + "/../regular",
        )
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ValueError):
                helper.read_verified(path, ABC_SHA)

    def test_system_tmp_root_alias_is_allowed_but_child_symlink_is_not(self):
        helper = importlib.import_module("verified_cubin")
        with tempfile.TemporaryDirectory(
            prefix="mirage-cubin-root-", dir="/tmp"
        ) as raw:
            aliased = Path(raw)
            regular = aliased / "regular"
            regular.write_bytes(b"abc")
            self.assertEqual(helper.read_verified(regular, ABC_SHA), b"abc")
            (aliased / "child-link").symlink_to(regular)
            with self.assertRaises(ValueError):
                helper.read_verified(aliased / "child-link", ABC_SHA)

    def test_byte_limit_and_hash_apply_to_the_opened_regular_file(self):
        helper = importlib.import_module("verified_cubin")
        regular = self.root / "regular"
        regular.write_bytes(b"abc")
        self.assertEqual(helper.read_verified(regular, ABC_SHA, maximum=3), b"abc")
        with self.assertRaisesRegex(ValueError, "byte limit"):
            helper.read_verified(regular, ABC_SHA, maximum=2)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            helper.read_verified(regular, "0" * 64)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            helper.read_verified(regular, "not-a-digest")
        with regular.open("wb") as stream:
            stream.truncate(2 * 1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "byte limit"):
            helper.read_verified(regular, ABC_SHA)

    def test_same_bytes_with_changed_fd_timestamps_are_rejected(self):
        helper = importlib.import_module("verified_cubin")
        regular = self.root / "regular"
        regular.write_bytes(b"abc")
        before = regular.stat()
        real_read = os.read
        changed = False

        def read_then_touch(fd, size):
            nonlocal changed
            data = real_read(fd, size)
            if data and not changed:
                os.utime(
                    regular, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000000)
                )
                changed = True
            return data

        with (
            patch.object(os, "read", side_effect=read_then_touch),
            self.assertRaisesRegex(ValueError, "changed during read"),
        ):
            helper.read_verified(regular, ABC_SHA)
        self.assertTrue(changed)
        self.assertEqual(regular.read_bytes(), b"abc")

    def test_check_cli_accepts_valid_file_and_rejects_mixed_modes(self):
        regular = self.root / "file with spaces"
        regular.write_bytes(b"abc")
        command = [
            sys.executable,
            "-B",
            str(HERE / "verified_cubin.py"),
            "--check",
            str(regular),
            "--sha256",
            ABC_SHA,
        ]
        good = subprocess.run(
            command, capture_output=True, text=True, timeout=3, check=False
        )
        self.assertEqual(good.returncode, 0, good.stderr)
        bad = subprocess.run(
            command + ["--source", str(regular)],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)

    def _build_arguments(self, payload=b"\x7fELF\x01", *, output=None):
        artifact = self.root / "input.cubin"
        source = self.root / "source.py"
        artifact.write_bytes(payload)
        source.write_bytes(b"abc")
        return [
            "--input",
            str(artifact),
            "--source",
            str(source),
            "--output",
            str(output or self.root / "generated.hpp"),
            "--input-sha256",
            hashlib.sha256(payload).hexdigest(),
            "--source-sha256",
            ABC_SHA,
            "--symbol",
            "query_rope_shared",
        ]

    def test_incremental_header_replacement_preserves_an_open_old_header(self):
        helper = importlib.import_module("verified_cubin")
        output = self.root / "generated.hpp"
        self.assertEqual(helper.main(self._build_arguments()), 0)
        old = output.read_bytes()
        with output.open("rb") as old_stream:
            old_inode = os.fstat(old_stream.fileno()).st_ino
            self.assertEqual(helper.main(self._build_arguments(b"\x7fELF\x02")), 0)
            self.assertEqual(old_stream.read(), old)
            self.assertNotEqual(output.stat().st_ino, old_inode)
        self.assertNotEqual(output.read_bytes(), old)
        self.assertIn(b"0x7f,0x45,0x4c,0x46,0x02,", output.read_bytes())
        self.assertEqual(list(self.root.glob(".*.tmp-*")), [])

    def test_invalid_elf_or_symbol_or_source_pin_preserves_existing_header(self):
        helper = importlib.import_module("verified_cubin")
        output = self.root / "generated.hpp"
        self.assertEqual(helper.main(self._build_arguments()), 0)
        original = output.read_bytes()
        for case, expected in (
            ("elf", "not an ELF cubin"),
            ("symbol", "C++ identifier"),
            ("source", "SHA-256 mismatch"),
        ):
            argv = self._build_arguments(
                b"not ELF" if case == "elf" else b"\x7fELF\x01"
            )
            if case == "symbol":
                argv[-1] = "bad;identifier"
            elif case == "source":
                argv[argv.index("--source-sha256") + 1] = "0" * 64
            diagnostics = io.StringIO()
            with self.subTest(case=case), redirect_stderr(diagnostics):
                with self.assertRaises(SystemExit) as error:
                    helper.main(argv)
                self.assertNotEqual(error.exception.code, 0)
                self.assertIn(expected, diagnostics.getvalue())
                self.assertEqual(output.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".*.tmp-*")), [])

    def test_output_symlink_is_not_followed_or_replaced(self):
        helper = importlib.import_module("verified_cubin")
        output = self.root / "generated.hpp"
        target = self.root / "unrelated"
        target.write_bytes(b"leave unrelated bytes alone")
        output.symlink_to(target)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            helper.main(self._build_arguments(output=output))
        self.assertNotEqual(error.exception.code, 0)
        self.assertTrue(output.is_symlink())
        self.assertEqual(target.read_bytes(), b"leave unrelated bytes alone")
        self.assertEqual(list(self.root.glob(".*.tmp-*")), [])

    def test_partial_write_failure_removes_temp_and_preserves_previous_header(self):
        helper = importlib.import_module("verified_cubin")
        output = self.root / "generated.hpp"
        self.assertEqual(helper.main(self._build_arguments()), 0)
        original = output.read_bytes()
        real_write = os.write
        wrote_prefix = False

        def prefix_then_fail(fd, payload):
            nonlocal wrote_prefix
            if wrote_prefix:
                raise OSError("injected filesystem write failure")
            wrote_prefix = True
            return real_write(fd, payload[:7])

        with (
            patch.object(os, "write", side_effect=prefix_then_fail),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            helper.main(self._build_arguments(b"\x7fELF\x02"))
        self.assertNotEqual(error.exception.code, 0)
        self.assertTrue(wrote_prefix)
        self.assertEqual(output.read_bytes(), original)
        self.assertEqual(list(self.root.glob(".*.tmp-*")), [])

    def test_short_reads_are_completed_and_io_failure_closes_the_actual_fd(self):
        helper = importlib.import_module("verified_cubin")
        regular = self.root / "regular"
        regular.write_bytes(b"abc")
        real_read = os.read
        observed_fd = None

        def one_byte_at_a_time(fd, size):
            nonlocal observed_fd
            observed_fd = fd
            return real_read(fd, min(1, size))

        with patch.object(os, "read", side_effect=one_byte_at_a_time):
            self.assertEqual(helper.read_verified(regular, ABC_SHA), b"abc")
        with self.assertRaises(OSError):
            os.fstat(observed_fd)

        def failing_read(fd, size):
            nonlocal observed_fd
            observed_fd = fd
            raise OSError("injected disk read failure")

        with (
            patch.object(os, "read", side_effect=failing_read),
            self.assertRaisesRegex(ValueError, "injected disk read failure"),
        ):
            helper.read_verified(regular, ABC_SHA)
        with self.assertRaises(OSError):
            os.fstat(observed_fd)

    def test_growing_file_is_rejected_even_when_the_original_prefix_hash_matches(self):
        helper = importlib.import_module("verified_cubin")
        regular = self.root / "regular"
        regular.write_bytes(b"abc")
        real_read = os.read
        changed = False

        def read_then_grow(fd, size):
            nonlocal changed
            data = real_read(fd, size)
            if data and not changed:
                with regular.open("ab") as stream:
                    stream.write(b"extra bytes")
                changed = True
            return data

        with (
            patch.object(os, "read", side_effect=read_then_grow),
            self.assertRaisesRegex(ValueError, "changed during read"),
        ):
            helper.read_verified(regular, ABC_SHA)
        self.assertTrue(changed)

    def test_output_symlink_installed_during_write_is_rejected(self):
        helper = importlib.import_module("verified_cubin")
        output = self.root / "generated.hpp"
        self.assertEqual(helper.main(self._build_arguments()), 0)
        target = self.root / "unrelated"
        target.write_bytes(b"leave unrelated bytes alone")
        real_fsync = os.fsync
        changed = False

        def fsync_then_replace_output(fd):
            nonlocal changed
            real_fsync(fd)
            if not changed:
                output.unlink()
                output.symlink_to(target)
                changed = True

        with (
            patch.object(os, "fsync", side_effect=fsync_then_replace_output),
            redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            helper.main(self._build_arguments(b"\x7fELF\x02"))
        self.assertNotEqual(error.exception.code, 0)
        self.assertTrue(changed)
        self.assertTrue(output.is_symlink())
        self.assertEqual(target.read_bytes(), b"leave unrelated bytes alone")
        self.assertEqual(list(self.root.glob(".*.tmp-*")), [])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TOOLS_ROOT = str(Path(__file__).resolve().parent)
if _TOOLS_ROOT not in sys.path:
    sys.path.insert(0, _TOOLS_ROOT)
import aot_freeze_support as support


def _elf_with_local_symbols(first: bytes, second: bytes, ordinal: bytes) -> bytes:
    names = []
    internal = b"_INTERNAL_" + first + b"_9_kernel_cu_" + second + b"_" + ordinal
    anonymous = b"_GLOBAL__N__" + first + b"_9_kernel_cu_" + second + b"_" + ordinal
    for index in range(10):
        suffix = b""
        if index == 4:
            suffix = str(len(anonymous)).encode() + anonymous
        names.append(
            b"_ZN" + str(len(internal)).encode() + internal + b"4cuda" + suffix
        )
    strings = b"\0" + b"\0".join(names) + b"\0"
    section_offset = 64
    string_offset = section_offset + 2 * 64
    payload = bytearray(string_offset + len(strings))
    payload[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", payload, 40, section_offset)
    struct.pack_into("<H", payload, 58, 64)
    struct.pack_into("<H", payload, 60, 2)
    string_header = section_offset + 64
    struct.pack_into("<I", payload, string_header + 4, 3)
    struct.pack_into("<Q", payload, string_header + 24, string_offset)
    struct.pack_into("<Q", payload, string_header + 32, len(strings))
    payload[string_offset:] = strings
    return bytes(payload)


class AotFreezeSupportTests(unittest.TestCase):
    def test_canonicalization_is_path_tag_independent(self) -> None:
        policy = support.LocalSymbolPolicy(10, 1)
        digest = "1234567890abcdef" + "0" * 48
        first, evidence = support.canonicalize_deepgemm_local_symbols(
            _elf_with_local_symbols(b"aaaaaaaa", b"bbbbbbbb", b"88"),
            digest,
            policy,
        )
        second, _ = support.canonicalize_deepgemm_local_symbols(
            _elf_with_local_symbols(b"cccccccc", b"dddddddd", b"90"),
            digest,
            policy,
        )
        self.assertEqual(first, second)
        self.assertEqual(evidence["replacement"], "12345678:90abcdef:00")

    def test_canonicalization_rejects_policy_drift(self) -> None:
        with self.assertRaisesRegex(support.AotFreezeError, "shape differs"):
            support.canonicalize_deepgemm_local_symbols(
                _elf_with_local_symbols(b"aaaaaaaa", b"bbbbbbbb", b"88"),
                "0" * 64,
                support.LocalSymbolPolicy(9, 1),
            )

    def test_inspection_rejects_ptx(self) -> None:
        outputs = [
            "ELF file    1: kernel.sm_120.cubin\n",
            "PTX file    1: kernel.sm_120.ptx\n",
        ]
        with (
            mock.patch.object(support, "_cuobjdump", side_effect=outputs),
            self.assertRaisesRegex(support.AotFreezeError, "must not embed PTX"),
        ):
            support.inspect_single_elf_no_ptx(Path("/cuda"), Path("kernel.cubin"))

    def test_publish_is_new_tree_only_and_rejects_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as root_raw:
            root = Path(root_raw)
            staging = root / ".bundle.staging"
            staging.mkdir()
            (staging / "receipt.json").write_text("{}\n", encoding="utf-8")
            output = root / "bundle"
            support.publish_staging_directory(staging, output)
            self.assertEqual((output / "receipt.json").read_text(), "{}\n")

            replacement = root / ".replacement.staging"
            replacement.mkdir()
            (replacement / "receipt.json").write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(support.AotFreezeError, "already exists"):
                support.publish_staging_directory(replacement, output)

            symlink_tree = root / ".symlink.staging"
            symlink_tree.mkdir()
            (symlink_tree / "link").symlink_to(output / "receipt.json")
            with self.assertRaisesRegex(support.AotFreezeError, "symlink"):
                support.publish_staging_directory(symlink_tree, root / "bad")

    def test_inspection_preserves_exact_architecture_qualifier(self) -> None:
        for architecture in ("sm_120", "sm_120f", "sm_121a"):
            with self.subTest(architecture=architecture), mock.patch.object(
                support, "_cuobjdump", side_effect=[
                    f"ELF file    1: kernel.{architecture}.cubin\n",
                    "cuobjdump info : No PTX file found to extract\n",
                ],
            ):
                self.assertEqual(
                    support.inspect_single_elf_no_ptx(
                        Path("/cuda"), Path("kernel.cubin"), architecture
                    ),
                    {"elf_arch": architecture, "embedded_ptx": False},
                )
        for expected, observed in (("sm_121", "sm_121a"), ("sm_121a", "sm_121"),
                                   ("sm_120a", "sm_120f")):
            with self.subTest(expected=expected, observed=observed), mock.patch.object(
                support, "_cuobjdump", return_value=f"ELF file 1: kernel.{observed}.cubin\n"
            ), self.assertRaisesRegex(support.AotFreezeError, "architecture must be"):
                support.inspect_single_elf_no_ptx(Path("/cuda"), Path("kernel.cubin"), expected)

    def test_inspection_rejects_ambiguous_or_malformed_qualified_images(self) -> None:
        for output in (
            "ELF file 1: kernel.sm_121a.cubin\nELF file 2: other.sm_121a.cubin\n",
            "ELF file 1: kernel.sm_121ab.cubin\n",
            "ELF file 1: kernel.sm_121x.cubin\n",
        ):
            with self.subTest(output=output), mock.patch.object(
                support, "_cuobjdump", return_value=output
            ), self.assertRaisesRegex(support.AotFreezeError, "exactly one named ELF"):
                support.inspect_single_elf_no_ptx(Path("/cuda"), Path("kernel.cubin"), "sm_121a")

    def test_publish_retracts_tree_after_parent_sync_or_close_failure(self) -> None:
        for operation in ("fsync", "close"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                staging, output = root / ".staging", root / "accepted"
                staging.mkdir()
                (staging / "receipt.json").write_text("{}\n")
                identity = root.stat()
                native = getattr(support.os, operation)

                def fail_parent(fd, identity=identity, operation=operation, native=native):
                    current = support.os.fstat(fd)
                    if (current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino):
                        if operation == "close":
                            native(fd)
                        raise OSError("injected parent publication failure")
                    return native(fd)

                with mock.patch.object(support.os, operation, side_effect=fail_parent), \
                     self.assertRaisesRegex(OSError, "injected parent"):
                    support.publish_staging_directory(staging, output)
                self.assertFalse(output.exists())
                self.assertEqual((staging / "receipt.json").read_text(), "{}\n")


if __name__ == "__main__":
    unittest.main()

"""Fixture corruption must fail before model contract consumers receive bytes."""

from __future__ import annotations

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import frozen_metadata


class FrozenMetadataTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = b'{"original": true}\n'
        self.name = "model/config.json"
        self.path = self.root / "config.json.gz"
        self.path.write_bytes(gzip.compress(self.raw, mtime=0))
        self.manifest = self.root / "manifest.json"
        self.entry = {
            "repository_file": self.path.name,
            "compression": "gzip",
            "raw_bytes": len(self.raw),
            "raw_sha256": hashlib.sha256(self.raw).hexdigest(),
        }
        self.write_manifest()
        self.addCleanup(patch.stopall)
        patch.object(frozen_metadata, "_REPOSITORY", self.root).start()
        patch.object(frozen_metadata, "_MANIFEST", self.manifest).start()

    def write_manifest(self):
        self.manifest.write_text(json.dumps({"fixtures": {self.name: self.entry}}))

    def test_materializes_original_gzip_bytes_and_creates_parents(self):
        destination = self.root / "output/nested/config.json"
        result = frozen_metadata.materialize_frozen(self.name, destination)
        self.assertEqual(result, destination)
        self.assertEqual(result.read_bytes(), self.raw)

    def test_reads_uncompressed_original_bytes(self):
        self.entry["compression"] = "none"
        self.path.write_bytes(self.raw)
        self.write_manifest()
        self.assertEqual(frozen_metadata.read_frozen(self.name), self.raw)

    def test_missing_file_names_logical_and_physical_paths(self):
        self.path.unlink()
        with self.assertRaises(FileNotFoundError) as raised:
            frozen_metadata.read_frozen(self.name)
        self.assertIn(self.name, str(raised.exception))
        self.assertIn(str(self.path), str(raised.exception))

    def test_corruption_reports_length_hash_and_gzip_failures(self):
        for content, reason in (
            (b"short", "length"),
            (b"x" * len(self.raw), "SHA-256"),
        ):
            with self.subTest(reason=reason):
                self.path.write_bytes(gzip.compress(content, mtime=0))
                with self.assertRaisesRegex(
                    ValueError, f"{reason} mismatch.*{self.name}"
                ):
                    frozen_metadata.read_frozen(self.name)
        self.path.write_bytes(b"not gzip")
        with self.assertRaisesRegex(ValueError, f"invalid gzip.*{self.name}"):
            frozen_metadata.read_frozen(self.name)
        corrupt = bytearray(gzip.compress(self.raw, mtime=0))
        corrupt[10] = 255  # Valid gzip header with an invalid deflate block.
        self.path.write_bytes(corrupt)
        with self.assertRaisesRegex(ValueError, f"invalid gzip.*{self.name}"):
            frozen_metadata.read_frozen(self.name)

    def test_unknown_name_is_not_read_from_the_filesystem(self):
        with self.assertRaisesRegex(FileNotFoundError, "not registered"):
            frozen_metadata.read_frozen("../config.json.gz")

    def test_failed_verification_leaves_destination_intact(self):
        destination = self.root / "existing.json"
        destination.write_bytes(b"previous bytes")
        self.path.write_bytes(gzip.compress(b"wrong", mtime=0))
        with self.assertRaises(ValueError):
            frozen_metadata.materialize_frozen(self.name, destination)
        self.assertEqual(destination.read_bytes(), b"previous bytes")

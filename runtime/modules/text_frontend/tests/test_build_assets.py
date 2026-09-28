"""Actual official asset publishing; no native output is used as an Oracle."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "tools" / "build_assets.py"
SPEC = importlib.util.spec_from_file_location("text_build_assets", MODULE)
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class BuildAssetsTest(unittest.TestCase):
    def setUp(self):
        configured = os.environ.get("MIRAGE_TEXT_TEST_ASSETS")
        if not configured:
            self.skipTest(
                "set MIRAGE_TEXT_TEST_ASSETS to authenticated official source assets"
            )
        self.source = Path(configured)

    def test_official_assets_publish_exact_bytes_and_three_derived_eos(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "assets"
            result = builder.build_assets(self.source, output)
            metadata_bytes = (output / "metadata.json").read_bytes()
            metadata = json.loads(metadata_bytes)
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["LICENSE", "metadata.json", "tokenizer.json"],
            )
            self.assertEqual(
                (output / "LICENSE").read_bytes(),
                (MODULE.parent.parent / "licenses" / "GLM-5.3-LICENSE").read_bytes(),
            )
            self.assertEqual(
                (output / "tokenizer.json").read_bytes(),
                (self.source / "tokenizer.json").read_bytes(),
            )
            self.assertEqual(
                metadata["tokenizer"],
                {
                    "sha256": "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
                    "bytes": 20217442,
                    "vocab_size": 154856,
                },
            )
            self.assertEqual(metadata["eos_token_ids"], [154820, 154827, 154829])
            self.assertEqual(metadata["model_vocab_size"], 154880)
            self.assertEqual(
                metadata["special_tokens"][0],
                {"id": 154820, "content": "<|endoftext|>"},
            )
            self.assertEqual(len(metadata["special_tokens"]), 18)
            self.assertEqual(
                metadata["source"]["generation_config_sha256"],
                "ac76b43d8683d3b930126870fc8be73d8679308fe752fa1f381096d8354f6a55",
            )
            self.assertEqual(
                result["metadata_sha256"], hashlib.sha256(metadata_bytes).hexdigest()
            )

    def test_nonregular_source_entries_are_rejected_by_real_children_without_blocking(
        self,
    ):
        for kind in ("fifo", "directory", "symlink"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = root / "source"
                source.mkdir()
                path = source / "tokenizer.json"
                if kind == "fifo":
                    os.mkfifo(path)
                elif kind == "directory":
                    path.mkdir()
                else:
                    path.symlink_to(self.source / "tokenizer.json")
                output = root / "output"
                child = subprocess.run(
                    [
                        sys.executable,
                        str(MODULE),
                        "--source-dir",
                        str(source),
                        "--output-dir",
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                self.assertNotEqual(child.returncode, 0)
                if kind == "symlink":
                    self.assertIn("Too many levels of symbolic links", child.stderr)
                else:
                    self.assertIn(
                        "expected a regular file of 20217442 bytes", child.stderr
                    )
                self.assertFalse(output.exists())

    def test_existing_output_is_never_overwritten_and_changed_source_has_no_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            builder.build_assets(self.source, output)
            before = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaises(FileExistsError):
                builder.build_assets(self.source, output)
            self.assertEqual(
                {path.name: path.read_bytes() for path in output.iterdir()}, before
            )
            candidate = root / "source"
            shutil.copytree(self.source, candidate)
            with (candidate / "generation_config.json").open("r+b") as stream:
                stream.write(b"!")
            failed = root / "failed"
            with self.assertRaisesRegex(ValueError, "source SHA-256 differs"):
                builder.build_assets(candidate, failed)
            self.assertFalse(failed.exists())


if __name__ == "__main__":
    unittest.main()

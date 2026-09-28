"""Offline extraction seam; synthetic rejection fixtures are not references."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layer0_state_reference import extract


class Layer0StateReferenceTest(unittest.TestCase):
    def reference(self):
        fixture = os.environ.get("MIRAGE_WORKER_REFERENCE_FIXTURE")
        if not fixture:
            self.skipTest("MIRAGE_WORKER_REFERENCE_FIXTURE is not configured")
        path = Path(fixture).resolve()
        if not (path / "first.safetensors").is_file():
            self.skipTest("Main-supplied original Worker fixture is unavailable")
        return path

    def test_actual_frozen_six_states_keep_order_offsets_and_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "reference"
            receipt = extract.extract_layer0_state_reference(self.reference(), output)
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["expected.bin", "receipt.json"],
            )
            self.assertEqual(json.loads((output / "receipt.json").read_text()), receipt)
            expected = (output / "expected.bin").read_bytes()
            self.assertEqual(len(expected), 145920)
            self.assertEqual(
                hashlib.sha256(expected).hexdigest(),
                "d7b847e5462be755dc8661f07a1f584e81d2ae4a6a957caa91444158b132a499",
            )
            self.assertEqual(
                [row["role"] for row in receipt["states"]],
                [
                    "input_hidden",
                    "hidden",
                    "residual",
                    "model.layers.0.self_attn.attn",
                    "model.layers.0.self_attn.indexer.k_cache",
                    "topk",
                ],
            )
            self.assertEqual(
                [row["source_file_offset"] for row in receipt["states"]],
                [4080280, 4067992, 4092568, 25633432, 25717400, 332312],
            )
            self.assertEqual(
                [row["output_offset"] for row in receipt["states"]],
                [0, 12288, 24576, 36864, 120832, 137728],
            )
            self.assertTrue(receipt["expected_only"])
            self.assertFalse(receipt["native_input_authorized"])
            self.assertFalse(receipt["reference_rerun"])
            self.assertFalse(receipt["native_execution_performed"])

    def test_synthetic_wrong_receipt_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "synthetic-reference"
            reference.mkdir()
            (reference / "receipt.json").write_text("{}")
            (reference / "first.safetensors").write_bytes(b"not a Worker artifact")
            with self.assertRaisesRegex(ValueError, "receipt.*identity"):
                extract.extract_layer0_state_reference(reference, root / "output")
            self.assertFalse((root / "output").exists())

    def test_existing_output_and_symlink_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            output = root / "existing"
            output.mkdir()
            (output / "keep").write_bytes(b"caller-owned")
            with self.assertRaisesRegex(ValueError, "fresh nonexistent"):
                extract.extract_layer0_state_reference(self.reference(), output)
            self.assertEqual((output / "keep").read_bytes(), b"caller-owned")
            link = root / "source-link"
            link.symlink_to(self.reference(), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                extract.extract_layer0_state_reference(link, root / "output")
            self.assertFalse((root / "output").exists())

    def test_cli_refuses_fifo_without_waiting_for_a_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "synthetic-fifo"
            source.mkdir()
            os.mkfifo(source / "receipt.json")
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    extract.__file__,
                    "--reference-dir",
                    str(source),
                    "--output",
                    str(root / "output"),
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn("regular file", result.stderr)
            self.assertFalse((root / "output").exists())

    def test_synthetic_out_of_bounds_header_fails_identity_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "synthetic-header"
            source.mkdir()
            shutil.copyfile(self.reference() / "receipt.json", source / "receipt.json")
            with (source / "first.safetensors").open("wb") as stream:
                stream.write(struct.pack("<Q", 2**64 - 1))
                stream.truncate(68231832)
            with self.assertRaisesRegex(ValueError, "first.safetensors identity"):
                extract.extract_layer0_state_reference(source, root / "output")
            self.assertFalse((root / "output").exists())

    def test_late_mutation_of_captured_copy_prevents_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "captured-copy-to-corrupt"
            source.mkdir()
            for name in ("receipt.json", "first.safetensors"):
                shutil.copyfile(self.reference() / name, source / name)
            write = Path.write_bytes
            touched = []

            def writing(path, data):
                count = write(path, data)
                if path.name == "expected.bin":
                    with (source / "first.safetensors").open("r+b") as stream:
                        stream.seek(-1, 2)
                        last = stream.read(1)
                        stream.seek(-1, 2)
                        stream.write(bytes([last[0] ^ 1]))
                    touched.append(True)
                return count

            with (
                patch.object(Path, "write_bytes", writing),
                self.assertRaisesRegex(Exception, "changed|identity"),
            ):
                extract.extract_layer0_state_reference(source, root / "output")
            self.assertTrue(touched)
            self.assertFalse((root / "output").exists())

    def test_source_close_failure_or_late_output_damage_cannot_publish(self):
        source = self.reference()
        inode = (source / "first.safetensors").stat().st_ino
        for failure in ("close", "output"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                close = os.close

                def closing(fd, *, mode=failure, close_fn=close, parent=root):
                    match = os.fstat(fd).st_ino == inode
                    close_fn(fd)
                    if match and mode == "close":
                        raise OSError("synthetic source close failure")
                    if match and mode == "output":
                        paths = list(
                            parent.glob(".output.layer0-states-*/expected.bin")
                        )
                        self.assertEqual(len(paths), 1)
                        with paths[0].open("r+b") as stream:
                            first = stream.read(1)
                            stream.seek(0)
                            stream.write(bytes([first[0] ^ 1]))

                with (
                    patch("os.close", closing),
                    self.assertRaisesRegex(Exception, "close failure|identity"),
                ):
                    extract.extract_layer0_state_reference(source, root / "output")
                self.assertFalse((root / "output").exists())

    def test_post_rename_durability_failure_retracts_final_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            inode = root.stat().st_ino
            fsync = os.fsync

            def syncing(fd):
                if os.fstat(fd).st_ino == inode:
                    raise OSError("synthetic parent durability failure")
                return fsync(fd)

            with (
                patch("os.fsync", syncing),
                self.assertRaisesRegex(OSError, "durability failure"),
            ):
                extract.extract_layer0_state_reference(
                    self.reference(), root / "output"
                )
            self.assertEqual(list(root.iterdir()), [])

    def test_cli_does_not_write_stdout_after_successful_publication(self):
        class ClosedOutput(io.StringIO):
            def write(self, value):
                raise BrokenPipeError("synthetic closed stdout")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with patch("sys.stdout", ClosedOutput()):
                result = extract.main(
                    [
                        "--reference-dir",
                        str(self.reference()),
                        "--output",
                        str(root / "output"),
                    ]
                )
            self.assertEqual(result, 0)
            self.assertTrue((root / "output" / "expected.bin").is_file())


if __name__ == "__main__":
    unittest.main()

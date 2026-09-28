"""Offline extraction seam; only the pinned Worker is a numerical reference."""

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

from . import extract


class Layer0SequenceReferenceTest(unittest.TestCase):
    def reference(self):
        fixture = os.environ.get("MIRAGE_WORKER_REFERENCE_FIXTURE")
        if not fixture:
            self.skipTest("MIRAGE_WORKER_REFERENCE_FIXTURE is not configured")
        source = Path(fixture).resolve()
        if not (source / "first.safetensors").is_file():
            self.skipTest("Main-supplied original Worker fixture is unavailable")
        return source

    def test_actual_all_positions_preserve_six_role_order_and_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "sequence"
            receipt = extract.extract_layer0_sequence_reference(
                self.reference(), output
            )
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["expected.bin", "receipt.json"],
            )
            self.assertEqual(
                json.loads((output / "receipt.json").read_bytes()), receipt
            )
            raw = (output / "expected.bin").read_bytes()
            self.assertEqual(len(raw), 9484800)
            self.assertEqual(
                hashlib.sha256(raw).hexdigest(),
                "23410a0132b52e2103dc72b1aad4ba74d967717e6015cc02526ca894a1251d9e",
            )
            self.assertEqual(len(receipt["positions"]), 65)
            for position, row in enumerate(receipt["positions"]):
                self.assertEqual(row["position"], position)
                self.assertEqual(row["supplied_token_id"], 42 + position)
                self.assertEqual(row["output_offset"], 145920 * position)
                self.assertEqual(row["bytes"], 145920)
                self.assertEqual(
                    [s["role"] for s in row["states"]],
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
                    [s["output_offset"] - row["output_offset"] for s in row["states"]],
                    [0, 12288, 24576, 36864, 120832, 137728],
                )
                for state in row["states"]:
                    start = state["output_offset"]
                    value = raw[start : start + state["bytes"]]
                    self.assertEqual(hashlib.sha256(value).hexdigest(), state["sha256"])
                    self.assertEqual(
                        state["source_tensor"],
                        f"position.{position}.layer.0.{state['role']}",
                    )
            for position, digest in (
                (0, "d7b847e5462be755dc8661f07a1f584e81d2ae4a6a957caa91444158b132a499"),
                (
                    63,
                    "edb20dcc0de39343b97d26f5226de733d6bfd5353e245690d75b6e10d926dd21",
                ),
                (
                    64,
                    "651b6a2ec38362c0e9eadc7438923aceffa921f813923d85973d438c189c2e7b",
                ),
            ):
                self.assertEqual(receipt["positions"][position]["sha256"], digest)
            self.assertEqual(
                [s["source_file_offset"] for s in receipt["positions"][64]["states"]],
                [24318616, 24306328, 24330904, 65610392, 65694360, 3838104],
            )
            self.assertEqual(receipt["phase"], "supplied_tokens")
            self.assertEqual(receipt["capture"], "first")
            self.assertTrue(receipt["expected_only"])
            for flag in (
                "native_input_authorized",
                "generated_tokens",
                "full_model",
                "reference_rerun",
                "native_execution_performed",
                "mirage_runtime_qualified",
            ):
                self.assertFalse(receipt[flag])

    def test_actual_whole_cache_snapshots_close_unused_and_completed_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "sequence"
            receipt = extract.extract_layer0_sequence_reference(
                self.reference(), output
            )
            raw = (output / "expected.bin").read_bytes()
            self.assertEqual(
                receipt["cache_validation"]["full_snapshots_sha_verified"], 130
            )
            self.assertFalse(receipt["cache_validation"]["pre_step_raw_available"])
            for position, row in enumerate(receipt["positions"]):
                for state, page_bytes in zip(row["states"][3:5], (41984, 8448)):
                    checks = state["cache_page_checks"]
                    start = state["output_offset"]
                    snapshot = raw[start : start + state["bytes"]]
                    self.assertEqual(
                        checks["completed_history_bytes"],
                        page_bytes if position == 64 else 0,
                    )
                    self.assertEqual(
                        checks["unwritten_future_bytes"],
                        0 if position == 64 else page_bytes,
                    )
                    self.assertTrue(checks["history_byte_exact"])
                    self.assertTrue(checks["unwritten_future_zero"])
                    if position < 64:
                        self.assertEqual(snapshot[page_bytes:], bytes(page_bytes))
                    else:
                        previous = start - 145920
                        self.assertEqual(
                            snapshot[:page_bytes], raw[previous : previous + page_bytes]
                        )

    def test_every_output_range_is_bound_to_its_actual_header_and_receipt_tensor(self):
        source = self.reference()
        original = json.loads((source / "receipt.json").read_bytes())
        archive = (source / "first.safetensors").read_bytes()
        header_bytes = struct.unpack_from("<Q", archive)[0]
        header = json.loads(archive[8 : 8 + header_bytes])
        base = 8 + header_bytes
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "sequence"
            receipt = extract.extract_layer0_sequence_reference(source, output)
            exported = (output / "expected.bin").read_bytes()
            for position in receipt["positions"]:
                tensors = original["fixture"]["first"][position["position"]]["layers"][
                    0
                ]["tensors"]
                for state in position["states"]:
                    entry = header[state["source_tensor"]]
                    expected = tensors[state["role"]]
                    start, end = entry["data_offsets"]
                    self.assertEqual(state["source_data_offsets"], [start, end])
                    self.assertEqual(state["source_file_offset"], base + start)
                    self.assertEqual(state["shape"], expected["shape"])
                    self.assertEqual(state["dtype"], entry["dtype"])
                    self.assertEqual(state["sha256"], expected["sha256"])
                    offset = state["output_offset"]
                    self.assertEqual(
                        exported[offset : offset + state["bytes"]],
                        archive[base + start : base + end],
                    )
            self.assertEqual(
                receipt["original_worker"]["worker_reference_profile"],
                original["implementation"]["worker_reference_profile"],
            )
            self.assertEqual(
                receipt["original_worker"]["worker_reference_profile"]["sources"][
                    "helper_source_sha256"
                ]["aot_freeze_support"],
                "614829fda3288c179183ea997c7c3f4759716987c67681bfe72e7e233e91885b",
            )

    def test_returned_metadata_is_owned_and_cannot_corrupt_later_frames_or_exports(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first = extract.extract_layer0_sequence_reference(
                self.reference(), root / "first"
            )
            first["positions"][0]["states"][0]["shape"][0] = 999
            first["helper_source_sha256"].clear()
            first["cache_layouts"]["model.layers.0.self_attn.attn"]["shape"][0] = 999
            self.assertEqual(first["positions"][1]["states"][0]["shape"], [1, 6144])
            second = extract.extract_layer0_sequence_reference(
                self.reference(), root / "second"
            )
            self.assertEqual(
                json.loads((root / "first/receipt.json").read_bytes()), second
            )
            self.assertEqual(
                (root / "first/expected.bin").read_bytes(),
                (root / "second/expected.bin").read_bytes(),
            )

    def test_archive_read_footprint_is_bounded_not_one_full_read_per_position(self):
        source = self.reference()
        inode = (source / "first.safetensors").stat().st_ino
        pread = os.pread
        archive_bytes = []

        def reading(fd, size, offset):
            data = pread(fd, size, offset)
            if os.fstat(fd).st_ino == inode:
                archive_bytes.append(len(data))
            return data

        with tempfile.TemporaryDirectory() as directory, patch("os.pread", reading):
            extract.extract_layer0_sequence_reference(
                source, Path(directory).resolve() / "sequence"
            )
        # Initial identity + end-of-source revalidation, bounded independently of 65 frames.
        self.assertGreaterEqual(sum(archive_bytes), 68231832)
        self.assertLessEqual(sum(archive_bytes), 3 * 68231832)

    def test_synthetic_receipt_and_corrupt_archive_are_never_reference_inputs(self):
        for corruption in ("receipt", "header", "last-byte"):
            with (
                self.subTest(corruption=corruption),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                source = root / "synthetic-invalid-source"
                source.mkdir()
                if corruption == "receipt":
                    (source / "receipt.json").write_bytes(b"{}")
                else:
                    shutil.copyfile(
                        self.reference() / "receipt.json", source / "receipt.json"
                    )
                    shutil.copyfile(
                        self.reference() / "first.safetensors",
                        source / "first.safetensors",
                    )
                    with (source / "first.safetensors").open("r+b") as stream:
                        if corruption == "header":
                            stream.write(struct.pack("<Q", 2**64 - 1))
                        else:
                            stream.seek(-1, 2)
                            last = stream.read(1)
                            stream.seek(-1, 2)
                            stream.write(bytes([last[0] ^ 1]))
                with self.assertRaisesRegex(ValueError, "identity differs"):
                    extract.extract_layer0_sequence_reference(source, root / "output")
                self.assertFalse((root / "output").exists())

    def test_existing_output_symlink_paths_and_missing_sources_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            existing = root / "existing"
            existing.mkdir()
            (existing / "keep").write_bytes(b"caller-owned")
            with self.assertRaisesRegex(ValueError, "fresh nonexistent"):
                extract.extract_layer0_sequence_reference(self.reference(), existing)
            self.assertEqual((existing / "keep").read_bytes(), b"caller-owned")
            linked = root / "source-link"
            linked.symlink_to(self.reference(), target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                extract.extract_layer0_sequence_reference(linked, root / "output")
            dangling = root / "dangling-output"
            dangling.symlink_to(root / "absent")
            with self.assertRaisesRegex(ValueError, "symlink"):
                extract.extract_layer0_sequence_reference(self.reference(), dangling)
            with self.assertRaisesRegex(ValueError, "existing directories"):
                extract.extract_layer0_sequence_reference(
                    root / "absent", root / "output"
                )
            with self.assertRaisesRegex(ValueError, "parent traversal"):
                extract.extract_layer0_sequence_reference(
                    root / "x/../y", root / "output"
                )
            self.assertFalse((root / "output").exists())

    def test_cli_rejects_fifo_at_either_source_without_waiting_for_a_writer(self):
        for name in ("receipt.json", "first.safetensors"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                source = root / "synthetic-fifo"
                source.mkdir()
                if name != "receipt.json":
                    shutil.copyfile(
                        self.reference() / "receipt.json", source / "receipt.json"
                    )
                os.mkfifo(source / name)
                child = subprocess.run(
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
                self.assertEqual(child.returncode, 1, child.stdout + child.stderr)
                self.assertIn("regular file", child.stderr)
                self.assertEqual(child.stdout, "")
                self.assertFalse((root / "output").exists())

    def test_late_source_mutation_or_replacement_prevents_publication(self):
        for corruption in ("mutation", "replacement"):
            with (
                self.subTest(corruption=corruption),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                source = root / "captured-copy-to-corrupt"
                source.mkdir()
                for name in ("receipt.json", "first.safetensors"):
                    shutil.copyfile(self.reference() / name, source / name)
                write = Path.write_bytes

                def writing(
                    path, data, *, mode=corruption, write_fn=write, source_root=source
                ):
                    count = write_fn(path, data)
                    if path.name == "expected.bin":
                        target = source_root / "first.safetensors"
                        if mode == "replacement":
                            temporary = source_root / "replacement.bin"
                            shutil.copyfile(target, temporary)
                            temporary.replace(target)
                        else:
                            with target.open("r+b") as stream:
                                stream.seek(-1, 2)
                                last = stream.read(1)
                                stream.seek(-1, 2)
                                stream.write(bytes([last[0] ^ 1]))
                    return count

                with (
                    patch.object(Path, "write_bytes", writing),
                    self.assertRaisesRegex(Exception, "changed|identity"),
                ):
                    extract.extract_layer0_sequence_reference(source, root / "output")
                self.assertFalse((root / "output").exists())

    def test_source_close_failure_and_staging_damage_cannot_publish(self):
        source = self.reference()
        inode = (source / "first.safetensors").stat().st_ino
        for failure in ("close", "output", "extra", "fifo"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                close = os.close

                def closing(fd, *, mode=failure, close_fn=close, parent=root):
                    match = os.fstat(fd).st_ino == inode
                    close_fn(fd)
                    if not match:
                        return
                    if mode == "close":
                        raise OSError("synthetic source close failure")
                    staging = list(parent.glob(".output.layer0-sequence-*"))
                    self.assertEqual(len(staging), 1)
                    target = staging[0] / "expected.bin"
                    if mode == "extra":
                        (staging[0] / "unexpected.bin").write_bytes(b"extra")
                    elif mode == "fifo":
                        target.unlink()
                        os.mkfifo(target)
                    else:
                        with target.open("r+b") as stream:
                            first = stream.read(1)
                            stream.seek(0)
                            stream.write(bytes([first[0] ^ 1]))

                with (
                    patch("os.close", closing),
                    self.assertRaisesRegex(
                        Exception, "close failure|identity|file closure|regular file"
                    ),
                ):
                    extract.extract_layer0_sequence_reference(source, root / "output")
                self.assertFalse((root / "output").exists())

    def test_interrupted_write_and_post_rename_durability_failure_leave_no_final_root(
        self,
    ):
        for failure in ("write", "fsync"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                inode = root.stat().st_ino
                fsync = os.fsync
                write = Path.write_bytes

                def writing(path, data, *, write_fn=write):
                    write_fn(path, data[:7])
                    raise OSError("synthetic interrupted write")

                def syncing(fd, *, parent_inode=inode, sync_fn=fsync):
                    if os.fstat(fd).st_ino == parent_inode:
                        raise OSError("synthetic parent durability failure")
                    return sync_fn(fd)

                boundary = (
                    patch.object(Path, "write_bytes", writing)
                    if failure == "write"
                    else patch("os.fsync", syncing)
                )
                with (
                    boundary,
                    self.assertRaisesRegex(OSError, "interrupted|durability"),
                ):
                    extract.extract_layer0_sequence_reference(
                        self.reference(), root / "output"
                    )
                self.assertEqual(list(root.iterdir()), [])

    def test_cli_is_quiet_after_success_and_rejects_missing_arguments(self):
        class ClosedOutput(io.StringIO):
            def write(self, value):
                raise BrokenPipeError("synthetic closed stdout")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "sequence"
            with patch("sys.stdout", ClosedOutput()):
                result = extract.main(
                    ["--reference-dir", str(self.reference()), "--output", str(output)]
                )
            self.assertEqual(result, 0)
            self.assertTrue((output / "expected.bin").is_file())
        child = subprocess.run(
            [sys.executable, "-B", extract.__file__],
            capture_output=True,
            timeout=5,
            check=False,
        )
        self.assertEqual(child.returncode, 2)


if __name__ == "__main__":
    unittest.main()

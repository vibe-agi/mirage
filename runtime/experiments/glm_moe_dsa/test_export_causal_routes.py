"""Offline conversion seam tests; synthetic rejection data is not an Oracle."""

from __future__ import annotations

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

import export_causal_routes as exporter

from mirage.trace_io import load_manifest, load_trace


class WorkerRouteExportTest(unittest.TestCase):
    def reference(self):
        # Actual Main-supplied captured evidence, never a synthetic numerical fixture.
        location = os.environ.get("MIRAGE_WORKER_REFERENCE_FIXTURE")
        if not location:
            self.skipTest("MIRAGE_WORKER_REFERENCE_FIXTURE is not configured")
        root = Path(location).resolve()
        if not (root / "first.safetensors").is_file():
            self.skipTest("Main-supplied frozen Worker raw fixture is unavailable")
        return root

    def test_frozen_first_capture_exports_only_existing_route_and_layout_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "routes"
            manifest = exporter.export_worker_routes(self.reference(), output)
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["events.jsonl", "layout.json", "manifest.json"],
            )
            self.assertEqual(
                json.loads((output / "manifest.json").read_text()), manifest
            )
            self.assertEqual(manifest["scope"], "supplied-token-prefix-0-6")
            self.assertEqual(manifest["phase"], "supplied_tokens")
            self.assertFalse(manifest["timing_available"])
            self.assertFalse(manifest["generated_tokens"])
            self.assertFalse(manifest["full_model"])
            self.assertTrue(manifest["cannot_extrapolate_75_layers"])
            self.assertEqual(manifest["layout_basis"]["full_domain_bytes"], 38956695552)
            self.assertEqual(manifest["layout_basis"]["full_domain_GiB"], 36.28125)
            self.assertEqual(manifest["statistics"]["route_events"], 260)
            self.assertEqual(manifest["statistics"]["expert_demands"], 2080)
            self.assertEqual(manifest["source_archive"]["header_bytes"], 332304)
            self.assertEqual(manifest["routes"][0]["file_offset"], 356888)
            self.assertEqual(manifest["routes"][0]["data_offsets"], [24576, 24608])
            events = load_trace(output / "events.jsonl", role="target")
            self.assertEqual(
                [(e.key.token_index, e.key.layer_id) for e in events],
                [(p, layer) for p in range(65) for layer in (3, 4, 5, 6)],
            )
            self.assertEqual(
                [c.expert_id for c in events[0].candidates],
                [250, 82, 183, 102, 248, 140, 160, 211],
            )
            self.assertEqual(
                [c.score for c in events[0].candidates],
                [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            )
            self.assertEqual(
                events[0].selected_expert_ids,
                frozenset((250, 82, 183, 102, 248, 140, 160, 211)),
            )
            layout = load_manifest(output / "layout.json")
            self.assertEqual(len(layout.resident_bytes), 1024)
            self.assertEqual(set(layout.resident_bytes.values()), {38043648})
            self.assertEqual(layout.target_id, "zai-org/GLM-5.3")
            self.assertEqual(layout.target_sha256, "")
            self.assertNotIn("torch", sys.modules)

    def test_synthetic_unbound_input_is_rejected_without_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "synthetic-reference"
            reference.mkdir()
            (reference / "receipt.json").write_text("{}")
            (reference / "first.safetensors").write_bytes(b"synthetic-not-an-oracle")
            with self.assertRaisesRegex(ValueError, "receipt.*identity"):
                exporter.export_worker_routes(reference, root / "export")
            self.assertFalse((root / "export").exists())

    def test_late_damage_to_captured_copy_prevents_final_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "captured-copy-to-corrupt"
            reference.mkdir()
            for name in ("receipt.json", "first.safetensors"):
                shutil.copyfile(self.reference() / name, reference / name)
            write = Path.write_bytes
            damaged = []

            def writing(path, payload):
                count = write(path, payload)
                if path.name == "layout.json":
                    with (reference / "first.safetensors").open("r+b") as stream:
                        stream.seek(-1, 2)
                        byte = stream.read(1)
                        stream.seek(-1, 2)
                        stream.write(bytes([byte[0] ^ 1]))
                    damaged.append(True)
                return count

            with (
                patch.object(Path, "write_bytes", writing),
                self.assertRaisesRegex(Exception, "changed|identity"),
            ):
                exporter.export_worker_routes(reference, root / "export")
            self.assertTrue(damaged)
            self.assertFalse((root / "export").exists())

    def test_staging_manifest_tampering_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            write = Path.write_bytes

            def writing(path, payload):
                if path.name == "manifest.json":
                    changed = json.loads(payload)
                    changed["phase"] = "not-a-real-decode-claim"
                    payload = json.dumps(changed).encode()
                return write(path, payload)

            with (
                patch.object(Path, "write_bytes", writing),
                self.assertRaisesRegex(ValueError, "manifest.*identity"),
            ):
                exporter.export_worker_routes(self.reference(), root / "export")
            self.assertFalse((root / "export").exists())

    def test_cli_success_has_no_fallible_stdout_write_after_publication(self):
        class BrokenOutput(io.StringIO):
            def write(self, value):
                raise BrokenPipeError("synthetic closed external stdout")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "export"
            with patch("sys.stdout", BrokenOutput()):
                status = exporter.main(
                    ["--reference-dir", str(self.reference()), "--output", str(output)]
                )
            self.assertEqual(status, 0)
            self.assertTrue(
                json.loads((output / "manifest.json").read_text())["export_completed"]
            )

    def test_existing_outputs_and_symlink_components_are_protected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            old_file, old_dir = root / "existing-file", root / "existing-dir"
            old_file.write_bytes(b"owned by caller")
            old_dir.mkdir()
            (old_dir / "keep").write_bytes(b"also owned by caller")
            for output in (old_file, old_dir):
                with self.assertRaisesRegex(ValueError, "fresh nonexistent"):
                    exporter.export_worker_routes(self.reference(), output)
            self.assertEqual(old_file.read_bytes(), b"owned by caller")
            self.assertEqual((old_dir / "keep").read_bytes(), b"also owned by caller")
            reference_link = root / "source-link"
            reference_link.symlink_to(self.reference(), target_is_directory=True)
            output_link = root / "output-parent-link"
            output_link.symlink_to(old_dir, target_is_directory=True)
            for reference, output in (
                (reference_link, root / "export"),
                (self.reference(), output_link / "export"),
            ):
                with self.assertRaisesRegex(ValueError, "symlink"):
                    exporter.export_worker_routes(reference, output)
            leaf = root / "reference-leaf-link"
            leaf.mkdir()
            (leaf / "receipt.json").symlink_to(self.reference() / "receipt.json")
            with self.assertRaisesRegex(ValueError, "symlink"):
                exporter.export_worker_routes(leaf, root / "export")

    def test_cli_refuses_fifo_inputs_without_waiting_for_a_writer(self):
        for name in ("receipt.json", "first.safetensors"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                reference = root / "synthetic-fifo-reference"
                reference.mkdir()
                if name == "first.safetensors":
                    shutil.copyfile(
                        self.reference() / "receipt.json", reference / "receipt.json"
                    )
                os.mkfifo(reference / name)
                process = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        exporter.__file__,
                        "--reference-dir",
                        str(reference),
                        "--output",
                        str(root / "export"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
                self.assertFalse(json.loads(process.stderr)["export_completed"])
                self.assertIn("regular file", process.stderr)
                self.assertFalse((root / "export").exists())

    def test_synthetic_out_of_bounds_archive_is_rejected_by_identity_before_parsing(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "synthetic-invalid-safetensors"
            reference.mkdir()
            shutil.copyfile(
                self.reference() / "receipt.json", reference / "receipt.json"
            )
            # A sparse all-zero fixture with an impossible header extent, not captured tensor data.
            with (reference / "first.safetensors").open("wb") as stream:
                stream.write(struct.pack("<Q", 2**64 - 1))
                stream.truncate(68231832)
            with self.assertRaisesRegex(ValueError, "first.safetensors identity"):
                exporter.export_worker_routes(reference, root / "export")
            self.assertFalse((root / "export").exists())

    def test_interrupted_writes_and_durability_failure_leave_no_final_root(self):
        for failure in ("write", "fsync", "parent-fsync"):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                write, fsync = Path.write_bytes, os.fsync
                parent_inode = root.stat().st_ino

                def writing(path, payload, *, mode=failure, write_fn=write):
                    if mode == "write" and path.name == "layout.json":
                        raise OSError("synthetic interrupted write")
                    return write_fn(path, payload)

                def syncing(fd, *, mode=failure, inode=parent_inode, sync_fn=fsync):
                    if (
                        mode == "fsync"
                        or mode == "parent-fsync"
                        and os.fstat(fd).st_ino == inode
                    ):
                        raise OSError("synthetic durability failure")
                    return sync_fn(fd)

                with (
                    patch.object(Path, "write_bytes", writing),
                    patch("os.fsync", syncing),
                    self.assertRaises(OSError),
                ):
                    exporter.export_worker_routes(self.reference(), root / "export")
                self.assertFalse((root / "export").exists())
                self.assertEqual(list(root.iterdir()), [])

    def test_source_descriptor_close_failure_precedes_publication(self):
        reference = self.reference()
        raw_inode = (reference / "first.safetensors").stat().st_ino
        close = os.close
        failures = []

        def closing(fd):
            match = os.fstat(fd).st_ino == raw_inode
            close(fd)
            if match:
                failures.append(True)
                raise OSError("synthetic source close failure")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "export"
            with (
                patch("os.close", closing),
                self.assertRaisesRegex(OSError, "source close failure"),
            ):
                exporter.export_worker_routes(reference, output)
            self.assertTrue(failures)
            self.assertFalse(output.exists())

    def test_output_damage_at_source_close_is_checked_before_publication(self):
        reference = self.reference()
        raw_inode = (reference / "first.safetensors").stat().st_ino
        close = os.close
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()

            def closing(fd):
                match = os.fstat(fd).st_ino == raw_inode
                close(fd)
                if match:
                    paths = list(root.glob(".export.worker-routes-*/manifest.json"))
                    self.assertEqual(len(paths), 1)
                    paths[0].write_bytes(paths[0].read_bytes() + b" ")

            with (
                patch("os.close", closing),
                self.assertRaisesRegex(ValueError, "manifest.*identity"),
            ):
                exporter.export_worker_routes(reference, root / "export")
            self.assertFalse((root / "export").exists())


if __name__ == "__main__":
    unittest.main()

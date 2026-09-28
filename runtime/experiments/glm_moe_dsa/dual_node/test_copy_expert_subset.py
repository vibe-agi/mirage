"""CPU-only D3 copy/bind checks; small final-Block fixture, no checkpoint."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copy_expert_subset as copier
from mirage.block_store import PackedBlockStore


class CopyExpertSubsetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.source = self.root / "source"
        self.source.mkdir()
        self.binding = self.root / "source-binding.json"
        self.output = self.root / "subset"
        self.keys = [copier.ExpertKey(3, key) for key in (250, 82)]
        # Nonzero final Block padding, inter-Block gaps and leading spacing.
        payload = bytearray(b"L" * 64)
        blocks = []
        for i, expert in enumerate((4, 19, 82, 102, 140, 160, 183, 211, 248, 250)):
            if i:
                payload.extend(b"G" * 64)
            data = bytes([i + 1]) * 192 + bytes([128 + i]) * 64
            views = []
            for role, offset, length, dtype, shape, strides in (
                ("weight", 0, 128, "BF16", [8, 8], [8, 1]),
                ("scale", 128, 64, "F32", [16], [1]),
            ):
                views.append({"role": role, "block_offset": offset, "length": length,
                    "dtype": dtype, "shape": shape, "element_strides": strides,
                    "sha256": copier.sha(data[offset:offset + length]),
                    "sources": [{"name": f"layer.3.expert.{expert}.{role}", "shard": "original.safetensors",
                        "offset": i * 1024 + offset, "length": length, "sha256": "a" * 64}]})
            blocks.append({"layer_id": 3, "expert_id": expert, "owner": "head-storage",
                "pack_offset": len(payload), "useful_bytes": 192, "stored_bytes": 256,
                "padding_bytes": 64, "sha256": copier.sha(data), "tensors": views})
            payload.extend(data)
        self.index = {"schema_version": 1, "package_kind": "mirage-cuda-expert-execution",
            "scope": "test-final-blocks", "compiler_id": "fixture-existing-compiler",
            "model_id": "fixture/architecture", "revision": "fixed-original-revision",
            "source_layout_sha256": "b" * 64, "source_manifest_sha256": "c" * 64,
            "config_sha256": "d" * 64, "owner": "head-storage", "target_sm": "sm_121",
            "kernel_id": "fixture/kernel-v1", "kernel_plugin_abi": 1,
            "quantization_id": "fixture/final-layout", "quantization": {"rounding": "original"},
            "workspace": {"bytes_per_token": 192, "max_tokens": 1}, "alignment": 64,
            "pack_gap_bytes": 64, "arena_slot_bytes": 256, "data_bytes": 1920,
            "padding_bytes": len(payload) - 1920, "pack_bytes": len(payload),
            "pack_sha256": copier.sha(payload), "blocks": blocks}
        (self.source / "experts.pack").write_bytes(payload)
        self.refresh_index_binding()
        copier.verify_execution_package(self.source)

    def refresh_index_binding(self):
        copier._write_json_atomic(self.source / "index.json", self.index)
        self.index_sha = copier.sha((self.source / "index.json").read_bytes())
        with PackedBlockStore(self.source, verify_pack=True) as store:
            copier._write_json_atomic(self.binding, store.binding_receipt().to_dict())
        self.binding_sha = copier.sha(self.binding.read_bytes())

    def rewrite_binding(self, **updates):
        value = json.loads(self.binding.read_bytes())
        value.update(updates)
        copier._write_json_atomic(self.binding, value)
        self.binding_sha = copier.sha(self.binding.read_bytes())

    def copy(self, **changes):
        arguments = dict(source_package=self.source, source_index_sha256=self.index_sha,
            source_binding=self.binding, source_binding_sha256=self.binding_sha,
            experts=self.keys, owner="worker-storage", output=self.output)
        arguments.update(changes)
        return copier.copy_subset(**arguments)

    def reject(self, message, **changes):
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex((ValueError, OSError), message):
            self.copy(**changes)
        self.assertFalse(self.output.exists())

    def test_exact_copy_only_selected_ranges_and_preserves_final_layout(self):
        before = {p: p.read_bytes() for p in (self.binding, self.source / "index.json", self.source / "experts.pack")}
        reads, verifications = [], []
        original_read = copier._SafeReader.read_exact
        original_verify = copier.verify_execution_package

        def read(reader, offset, length, name):
            if reader.path == self.source / "experts.pack":
                reads.append((offset, length))
            return original_read(reader, offset, length, name)

        def verify(path):
            self.assertNotEqual(path, self.source)
            verifications.append(path)
            return original_verify(path)

        with patch.object(copier._SafeReader, "read_exact", read), patch.object(copier, "verify_execution_package", verify):
            result = self.copy()
        selected = [b for b in self.index["blocks"] if b["expert_id"] in (250, 82)]
        self.assertEqual(reads, [(b["pack_offset"], 256) for b in selected])
        self.assertEqual(len(verifications), 1)
        self.assertEqual(result["pack_bytes"], 576)
        new = json.loads((self.output / "index.json").read_bytes())
        raw = (self.output / "experts.pack").read_bytes()
        for old, copied in zip(selected, new["blocks"]):
            self.assertEqual({**old, "owner": "worker-storage", "pack_offset": copied["pack_offset"]}, copied)
            self.assertEqual(raw[copied["pack_offset"]:copied["pack_offset"] + 256],
                             before[self.source / "experts.pack"][old["pack_offset"]:old["pack_offset"] + 256])
        self.assertEqual(raw[256:320], bytes(64))  # Package spacing, not Block repack.
        preserved = set(self.index) - {"owner", "blocks", "pack_bytes", "pack_sha256", "data_bytes", "padding_bytes"}
        self.assertEqual({k: new[k] for k in preserved}, {k: self.index[k] for k in preserved})
        receipt = json.loads((self.output / "copy.json").read_bytes())
        self.assertEqual(receipt["source_index_sha256"], self.index_sha)
        self.assertEqual(receipt["source_binding_sha256"], self.binding_sha)
        self.assertEqual(receipt["destination_index_sha256"], result["package_sha256"])
        self.assertEqual(receipt["destination_pack_sha256"], result["pack_sha256"])
        self.assertFalse(receipt["source_pack_rehashed"])
        self.assertTrue(receipt["source_selected_blocks_sha256_verified"])
        self.assertFalse(receipt["repacked"] or receipt["route_owner_calculated"] or receipt["worker_binding_created"])
        self.assertEqual({p: p.read_bytes() for p in before}, before)
        self.assertFalse(any(self.root.glob(".subset.staging-*")))

    def test_eight_explicit_keys_and_single_block(self):
        eight = [copier.ExpertKey(3, i) for i in (250, 82, 183, 102, 248, 140, 160, 211)]
        result = self.copy(experts=eight)
        self.assertEqual(result["blocks"], 8)
        self.assertEqual(result["pack_bytes"], 8 * 256 + 7 * 64)
        one = self.copy(experts=eight[:1], output=self.root / "one")
        self.assertEqual(one["blocks"], 1)
        self.assertEqual(one["pack_bytes"], 256)

    def test_final_path_binding_uses_fresh_actual_fd_and_does_not_change_package(self):
        result = self.copy()
        worker = self.root / "worker-final"
        shutil.copytree(self.output, worker)
        before = {p.name: p.read_bytes() for p in worker.iterdir()}
        fragment = copier.bind_subset(worker, result["package_sha256"], self.root / "worker-binding")
        receipt = copier.LocalBindingReceipt.from_dict(json.loads(Path(fragment["binding_receipt"]).read_bytes()))
        self.assertEqual(receipt.file, copier.LocalFileIdentity.from_stat((worker / "experts.pack").stat()))
        self.assertNotEqual(receipt.file.inode, (self.source / "experts.pack").stat().st_ino)
        self.assertNotEqual(receipt.file.inode, (self.output / "experts.pack").stat().st_ino)
        self.assertEqual(fragment["package_dir"], str(worker))
        self.assertEqual(fragment["owner"], "worker-storage")
        self.assertEqual(receipt.index_sha256, result["package_sha256"])
        self.assertTrue(receipt.content_verified)
        self.assertEqual({p.name: p.read_bytes() for p in worker.iterdir()}, before)

    def test_key_bounds_and_storage_owner(self):
        for keys in ([], self.keys * 2, [copier.ExpertKey(3, i) for i in range(9)],
                     [copier.ExpertKey(True, 82)], [copier.ExpertKey(3, -1)], [copier.ExpertKey(3, 1 << 32)]):
            with self.subTest(keys=keys):
                self.reject("unique explicit|invalid", experts=keys)
        for owner in ("", "x\0y", "x" * 129, True):
            with self.subTest(owner=owner):
                self.reject("storage owner", owner=owner)
        self.reject("absent", experts=[copier.ExpertKey(3, 99)])

    def test_input_pins_binding_content_and_identity(self):
        self.reject("metadata SHA", source_index_sha256="0" * 64)
        self.reject("metadata SHA", source_binding_sha256="0" * 64)
        self.rewrite_binding(content_verified=False)
        self.reject("not verified content")
        self.rewrite_binding(content_verified=True, owner="wrong-owner")
        self.reject("binding/index contract")
        self.rewrite_binding(owner="head-storage", schema_version=1.0)
        self.reject("binding must use schema v1")
        self.rewrite_binding(schema_version=1)
        pack = self.source / "experts.pack"
        replacement = self.source / "replacement"
        replacement.write_bytes(pack.read_bytes())
        replacement.replace(pack)
        self.reject("stale actual FD")

    def test_source_block_and_view_hash_fail_closed(self):
        for field in ("block", "view"):
            with self.subTest(field=field):
                original = json.loads(json.dumps(self.index))
                if field == "block":
                    self.index["blocks"][2]["sha256"] = "0" * 64
                else:
                    self.index["blocks"][2]["tensors"][0]["sha256"] = "0" * 64
                self.refresh_index_binding()
                self.reject("SHA differs|sha256 mismatch")
                self.index = original

    def test_source_duplicate_keys_and_selected_range_fail_closed(self):
        self.index["blocks"][0]["expert_id"] = 82
        # Deliberately malformed pinned catalog, unchanged admitted pack bytes.
        copier._write_json_atomic(self.source / "index.json", self.index)
        self.index_sha = copier.sha((self.source / "index.json").read_bytes())
        self.rewrite_binding(index_sha256=self.index_sha)
        self.reject("duplicate source ExpertKey")
        self.index["blocks"][0]["expert_id"] = 4
        self.index["blocks"][2]["stored_bytes"] = 255
        self.refresh_index_binding()
        self.reject("Block owner/range")

    def test_bounds_reject_oversize_before_payload_read(self):
        with patch.object(copier, "MAX_INDEX_BYTES", 64):
            self.reject("metadata size")
        with patch.object(copier, "MAX_OUTPUT_BYTES", 128):
            self.reject("bounded output bytes")

    def test_duplicate_metadata_fields_rejected(self):
        path = self.source / "index.json"
        raw = path.read_bytes().replace(b'{', b'{"schema_version": 1,', 1)
        path.write_bytes(raw)
        self.reject("duplicate JSON field", source_index_sha256=copier.sha(raw))

    def test_source_path_symlinks_and_traversal_rejected(self):
        for target in (self.source / "index.json", self.source / "experts.pack", self.binding):
            with self.subTest(target=target):
                moved = target.with_suffix(target.suffix + ".real")
                target.rename(moved)
                target.symlink_to(moved)
                self.reject("symlink/traversal")
                target.unlink()
                moved.rename(target)
        alias = self.root / "source-alias"
        alias.symlink_to(self.source, target_is_directory=True)
        self.reject("symlink/traversal", source_package=alias)
        self.reject("symlink/traversal", source_package=self.source / ".." / "source")

    def test_output_immutable_outside_source_and_parent_not_symlink(self):
        self.reject("outside source", output=self.source / "nested")
        alias = self.root / "parent-alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.reject("symlink/traversal", output=alias / "subset")
        existing = self.root / "existing"
        existing.mkdir()
        (existing / "keep").write_bytes(b"untouched")
        self.reject("already exists", output=existing)
        self.assertEqual((existing / "keep").read_bytes(), b"untouched")
        broken = self.root / "broken"
        broken.symlink_to(self.root / "missing")
        self.reject("symlink/traversal", output=broken)

    def test_fifo_rejected_by_actual_fd_without_waiting_for_writer(self):
        fifo = self.root / "fifo-binding"
        os.mkfifo(fifo)
        argv = [sys.executable, "-B", str(Path(copier.__file__)), "copy",
            "--source-package", str(self.source), "--source-index-sha256", self.index_sha,
            "--source-binding", str(fifo), "--source-binding-sha256", self.binding_sha,
            "--expert", "3:82", "--owner", "worker-storage", "--output", str(self.output)]
        result = subprocess.run(argv, capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("regular file", result.stderr)
        self.assertFalse(self.output.exists())

    def test_source_changed_after_selected_read_rejected_at_end(self):
        original = copier._SafeReader.read_exact
        changed = False

        def read(reader, offset, length, name):
            nonlocal changed
            value = original(reader, offset, length, name)
            if reader.path == self.source / "experts.pack" and not changed:
                changed = True
                with reader.path.open("r+b") as stream:
                    stream.write(b"X")  # Change unselected leading spacing.
            return value

        with patch.object(copier._SafeReader, "read_exact", read):
            self.reject("changed during read|identity changed")
        self.assertTrue(changed)
        stages = list(self.root.glob(".subset.staging-*"))
        self.assertEqual(len(stages), 1)
        self.assertTrue((stages[0] / "index.json").is_file())

    def test_data_fsynced_before_index_and_root_published_only_after_verification(self):
        order, synced = [], set()
        write_json, fsync, publish = copier._write_json_atomic, os.fsync, copier.publish_staging_directory

        def sync(fd):
            synced.add(os.fstat(fd).st_ino)
            return fsync(fd)

        def write(path, value):
            self.assertFalse(self.output.exists())
            self.assertIn((path.parent / "experts.pack").stat().st_ino, synced)
            order.append(path.name)
            return write_json(path, value)

        def finish(stage, output):
            self.assertEqual(order, ["copy.json", "index.json"])
            self.assertFalse(output.exists())
            copier.verify_execution_package(stage)
            return publish(stage, output)

        with patch.object(copier.os, "fsync", sync), patch.object(copier, "_write_json_atomic", write), \
                patch.object(copier, "publish_staging_directory", finish):
            self.copy()

    def test_interrupted_index_publication_retains_private_stage_and_source(self):
        before = (self.source / "experts.pack").read_bytes()
        original = copier._write_json_atomic

        def interrupt(path, value):
            if path.name == "index.json":
                raise KeyboardInterrupt("injected interruption")
            return original(path, value)

        with patch.object(copier, "_write_json_atomic", interrupt), redirect_stderr(io.StringIO()), \
                self.assertRaises(KeyboardInterrupt):
            self.copy()
        self.assertFalse(self.output.exists())
        stage, = self.root.glob(".subset.staging-*")
        self.assertTrue((stage / "experts.pack").is_file())
        self.assertFalse((stage / "index.json").exists())
        self.assertEqual((self.source / "experts.pack").read_bytes(), before)
        self.copy()  # Fresh invocation succeeds; failed stage is not deleted.
        self.assertTrue(stage.exists())

    def test_data_and_post_rename_durability_failure_leave_no_accepted_root(self):
        fsync = os.fsync
        for when in ("data", "published"):
            with self.subTest(when=when):
                def fail(fd):
                    if when == "data" or self.output.exists():
                        raise OSError("injected durability failure")
                    return fsync(fd)
                with patch.object(copier.os, "fsync", fail):
                    self.reject("durability failure")
        self.assertEqual(len(list(self.root.glob(".subset.staging-*"))), 2)

    def test_binding_rejects_whole_source_bad_pin_and_mutated_small_package(self):
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "block count"):
            copier.bind_subset(self.source, self.index_sha, self.root / "too-large-binding")
        result = self.copy()
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "metadata SHA"):
            copier.bind_subset(self.output, "0" * 64, self.root / "bad-pin-binding")
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "outside package"):
            copier.bind_subset(self.output, result["package_sha256"], self.output / "nested-binding")
        pack = self.output / "experts.pack"
        data = pack.read_bytes()
        pack.write_bytes(b"X" + data[1:])
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "pack sha256 mismatch"):
            copier.bind_subset(self.output, result["package_sha256"], self.root / "bad-pack-binding")

    def test_binding_end_closure_rejects_pack_replacement(self):
        result = self.copy()
        verify = copier.verify_execution_package
        destination = self.root / "changed-binding"

        def replace_after_verification(path):
            admitted = verify(path)
            pack = path / "experts.pack"
            replacement = path / "replacement"
            replacement.write_bytes(pack.read_bytes())
            replacement.replace(pack)
            return admitted

        with patch.object(copier, "verify_execution_package", replace_after_verification), \
                redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, "changed during read|identity changed"):
            copier.bind_subset(self.output, result["package_sha256"], destination)
        self.assertFalse(destination.exists())

    def test_binding_fifo_metadata_and_pack_rejected_without_blocking(self):
        result = self.copy()
        for name in ("index.json", "experts.pack"):
            with self.subTest(name=name):
                path = self.output / name
                payload = path.read_bytes()
                path.unlink()
                os.mkfifo(path)
                destination = self.root / ("fifo-binding-" + name)
                argv = [sys.executable, "-B", str(Path(copier.__file__)), "bind", "--package", str(self.output),
                    "--package-sha256", result["package_sha256"], "--output", str(destination)]
                rejected = subprocess.run(argv, capture_output=True, text=True, timeout=5)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIn("regular file", rejected.stderr)
                self.assertFalse(destination.exists())
                path.unlink()
                path.write_bytes(payload)

    def test_cli_roundtrip(self):
        argv = ["copy", "--source-package", str(self.source), "--source-index-sha256", self.index_sha,
            "--source-binding", str(self.binding), "--source-binding-sha256", self.binding_sha,
            "--expert", "3:250", "--expert", "3:82", "--owner", "worker-storage", "--output", str(self.output)]
        result = subprocess.run([sys.executable, "-B", str(Path(copier.__file__)), *argv],
                                capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        record = json.loads(result.stdout)
        fragment = copier.main(["bind", "--package", str(self.output), "--package-sha256", record["package_sha256"],
                                "--output", str(self.root / "cli-binding")])
        self.assertEqual(fragment["role"], "routed-experts")
        self.assertTrue(Path(fragment["binding_receipt"]).is_file())


if __name__ == "__main__":
    unittest.main()

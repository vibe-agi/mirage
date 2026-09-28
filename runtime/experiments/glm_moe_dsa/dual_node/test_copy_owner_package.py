"""Small CPU fixtures only, including an actual SIGKILL of the copy writer."""
from __future__ import annotations

from contextlib import redirect_stderr
import copy
import io
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import copy_owner_package as copier
import test_copy_expert_subset as old_fixture
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))
from test_model_package import _buffer, _node, _plan


class CopyOwnerPackageTest(unittest.TestCase):
    def setUp(self):
        fixture = old_fixture.CopyExpertSubsetTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.root, self.source, self.binding = fixture.root, fixture.source, fixture.binding
        self.output, self.plan_path = self.root / "owner-package", self.root / "plan.json"
        old_raw = (self.source / "experts.pack").read_bytes()
        template = copy.deepcopy(fixture.index["blocks"])
        blocks, raw = [], bytearray(b"L" * 64)
        for layer in (3, 6):
            for eid in range(256):
                if blocks:
                    raw.extend(b"G" * 64)
                block = copy.deepcopy(template[eid % len(template)])
                payload = old_raw[block["pack_offset"]:block["pack_offset"] + block["stored_bytes"]]
                block.update(layer_id=layer, expert_id=eid, pack_offset=len(raw))
                for view in block["tensors"]:
                    view["sources"][0]["name"] = f"layer.{layer}.expert.{eid}.{view['role']}"
                blocks.append(block)
                raw.extend(payload)
        self.index = fixture.index
        self.index.update(blocks=blocks, pack_bytes=len(raw), pack_sha256=copier.sha(raw),
                          data_bytes=len(blocks) * 192, padding_bytes=len(raw) - len(blocks) * 192)
        (self.source / "experts.pack").write_bytes(raw)
        fixture.refresh_index_binding()
        self.plan = _plan()
        self.plan["identity"].update({k: self.index[k] for k in
            ("model_id", "revision", "source_layout_sha256", "target_sm", "kernel_plugin_abi")})
        self.plan["buffers"] = [_buffer("tokens", "input", "int32", 4, [1], 0, 0),
                                _buffer("h0", "scratch", "bf16", 2, [2], 0, 2)]
        self.plan["nodes"] = [_node("embed", "resident", [], ["tokens"], ["h0"], resident_views=["embedding"])]
        self.plan["routed_domains"] = []
        previous = "embed"
        for i, layer in enumerate((3, 6)):
            router, expert, ids, weights = (f"{s}{layer}" for s in ("router", "experts", "ids", "weights"))
            start = 1 + 2 * i
            self.plan["buffers"] += [_buffer(ids, "scratch", "int32", 4, [1, 1], start, start + 1),
                _buffer(weights, "scratch", "fp32", 4, [1, 1], start, start + 1),
                _buffer(f"h{i + 1}", "scratch", "bf16", 2, [2], start + 1, 5 if i else 4)]
            self.plan["nodes"] += [_node(router, "router", [previous], [f"h{i}"], [ids, weights], resident_views=["router"]),
                _node(expert, "routed-expert", [router], [f"h{i}", ids, weights], [f"h{i + 1}"], kernel_id=self.index["kernel_id"])]
            self.plan["routed_domains"].append(dict(domain_id=f"layer-{layer}", layer_id=layer,
                router_node_id=router, expert_node_id=expert, route_ids_buffer=ids, route_weights_buffer=weights,
                expert_id_start=0, expert_count=256, top_k=1, expert_kernel_id=self.index["kernel_id"],
                expert_kernel_plugin_abi=1, quantization_id=self.index["quantization_id"]))
            previous = expert
        self.plan["buffers"] += [_buffer("final_hidden", "output", "bf16", 2, [2], 5, 8),
            _buffer("logits", "output", "bf16", 2, [2], 6, 8), _buffer("greedy", "output", "int32", 4, [1], 7, 8)]
        self.plan["nodes"] += [_node("norm", "resident", [previous], ["h2"], ["final_hidden"], resident_views=["norm"]),
            _node("lm", "resident", ["norm"], ["final_hidden"], ["logits"], resident_views=["lm_head"]),
            _node("argmax", "resident", ["lm"], ["logits"], ["greedy"])]
        self.refresh_plan()
        copier.verify_execution_package(self.source)

    def refresh_plan(self):
        copier._write_json_atomic(self.plan_path, self.plan)
        self.plan_sha = copier.sha(self.plan_path.read_bytes())
        copier.validate_model_plan(self.plan)

    def arguments(self, **changes):
        values = dict(source_package=self.source, source_index_sha256=self.fixture.index_sha,
            source_binding=self.binding, source_binding_sha256=self.fixture.binding_sha,
            plan=self.plan_path, plan_sha256=self.plan_sha, owner_count=2, owner_rank=1, owner="worker-storage",
            layers=[3], all_layers=False, expected_blocks=128, max_output_bytes=128 * 256 + 127 * 64,
            output=self.output, checkpoint_blocks=8)
        values.update(changes)
        return values

    def run_copy(self, **changes):
        return copier.copy_owner(**self.arguments(**changes))

    def reject(self, message, **changes):
        with redirect_stderr(io.StringIO()), self.assertRaisesRegex((ValueError, OSError), message):
            self.run_copy(**changes)
        self.assertFalse(self.output.exists())

    def interrupted(self):
        writer = copier._write_json_atomic
        def interrupt(path, value):
            writer(path, value)
            if path.name == "receipt.json" and value["completed_blocks"] == 8:
                raise KeyboardInterrupt("after durable receipt")
        with patch.object(copier, "_write_json_atomic", interrupt), redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            self.run_copy()
        stage, = self.root.glob(".owner-package.staging-*")
        return stage

    def test_full_layer_selection_not_old_trace_and_only_selected_source_reads(self):
        seen, verifications = [], []
        read, verify = copier._SafeReader.read_exact, copier.verify_execution_package
        def observed(reader, offset, length, name):
            if reader.path == self.source / "experts.pack":
                seen.append((offset, length))
            return read(reader, offset, length, name)
        def verified(path):
            self.assertNotEqual(path, self.source)
            verifications.append(path)
            return verify(path)
        before = (self.source / "experts.pack").read_bytes()
        with patch.object(copier._SafeReader, "read_exact", observed), patch.object(copier, "verify_execution_package", verified):
            result = self.run_copy()
        expected = [b for b in self.index["blocks"] if b["layer_id"] == 3 and b["expert_id"] % 2 == 1]
        self.assertEqual(seen, [(b["pack_offset"], 256) for b in expected])
        self.assertEqual(len(verifications), 1)
        self.assertEqual(result["blocks"], 128)
        new = json.loads((self.output / "index.json").read_bytes())
        raw = (self.output / "experts.pack").read_bytes()
        for i, (source, block) in enumerate(zip(expected, new["blocks"])):
            self.assertEqual(block, {**source, "owner": "worker-storage", "pack_offset": i * 320})
            self.assertEqual(raw[block["pack_offset"]:block["pack_offset"] + 256],
                             before[source["pack_offset"]:source["pack_offset"] + 256])
        unchanged = set(self.index) - {"owner", "blocks", "pack_bytes", "pack_sha256", "data_bytes", "padding_bytes"}
        self.assertEqual({k: new[k] for k in unchanged}, {k: self.index[k] for k in unchanged})
        self.assertEqual((self.source / "experts.pack").read_bytes(), before)
        self.assertFalse(result["worker_binding_created"])

    def test_full_scope_requires_explicit_argument_and_new_bounds(self):
        self.reject("choose explicit", layers=None)
        self.reject("choose explicit", all_layers=True)
        self.reject("count/byte bound", layers=None, all_layers=True)
        result = self.run_copy(layers=None, all_layers=True, expected_blocks=256, max_output_bytes=256 * 320 - 64)
        self.assertEqual(result["blocks"], 256)
        self.assertEqual(json.loads((self.output / "copy-contract.json").read_bytes())["layers"], [3, 6])

    def test_modulo_uses_actual_expert_id_not_layer_local_ordinal(self):
        for block in self.index["blocks"]:
            block["expert_id"] += 5
        for domain in self.plan["routed_domains"]:
            domain["expert_id_start"] = 5
        self.fixture.refresh_index_binding()
        self.refresh_plan()
        result = self.run_copy(owner_count=3, owner_rank=1, expected_blocks=85, max_output_bytes=85 * 320 - 64)
        self.assertEqual(result["blocks"], 85)
        actual = json.loads((self.output / "index.json").read_bytes())
        self.assertEqual([b["expert_id"] for b in actual["blocks"]], [eid for eid in range(5, 261) if eid % 3 == 1])

    def test_scope_and_types_fail_closed(self):
        for change, message in ((dict(layers=[3, 3]), "duplicate layer"), (dict(layers=[True]), "layer ID"),
                (dict(layers=[4]), "absent"), (dict(owner_rank=2), "owner rank"),
                (dict(owner_count=True), "owner count"), (dict(expected_blocks=True), "expected Blocks"),
                (dict(expected_blocks=127), "bound"), (dict(max_output_bytes=40000), "bound")):
            with self.subTest(change=change):
                self.reject(message, **change)

    def test_complete_inventory_holes_duplicates_and_plan_pins(self):
        def malformed_index_binding():
            # Admit unchanged original bytes, but deliberately malformed catalog.
            copier._write_json_atomic(self.source / "index.json", self.index)
            self.fixture.index_sha = copier.sha((self.source / "index.json").read_bytes())
            self.fixture.rewrite_binding(index_sha256=self.fixture.index_sha)
        self.reject("metadata SHA", plan_sha256="0" * 64)
        self.index["blocks"][0]["expert_id"] = 2
        malformed_index_binding()
        self.reject("duplicate source")
        self.index["blocks"][0]["expert_id"] = 999
        malformed_index_binding()
        self.reject("complete inventory keys")
        self.index["blocks"].pop()
        malformed_index_binding()
        self.reject("inventory count")

    def test_initialization_interruption_has_no_prefix_to_repeat(self):
        writer = copier._write_json_atomic
        def interrupt(path, value):
            writer(path, value)
            if path.name == "copy-contract.json":
                raise KeyboardInterrupt("after contract, before empty files")
        with patch.object(copier, "_write_json_atomic", interrupt), redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            self.run_copy()
        stage, = self.root.glob(".owner-package.staging-*")
        self.assertFalse((stage / "receipt.json").exists())
        result = self.run_copy(resume_staging=stage)
        self.assertEqual(result["resumed_blocks"], 0)

    def test_actual_sigkill_resume_does_not_read_or_rewrite_durable_source(self):
        script = """
import json, signal, sys
sys.path.insert(0, sys.argv[1])
import copy_owner_package as copier
write = copier._write_json_atomic
def stop_after_durable(path, value):
    write(path, value)
    if path.name == 'receipt.json' and value['completed_blocks'] == 8:
        print(str(path.parent), flush=True)
        signal.pause()
copier._write_json_atomic = stop_after_durable
copier.copy_owner(**json.loads(sys.argv[2]))
"""
        arguments = {k: str(v) if isinstance(v, Path) else v for k, v in self.arguments().items()}
        child = subprocess.Popen([sys.executable, "-B", "-c", script, str(Path(copier.__file__).parent), json.dumps(arguments)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertTrue(select.select([child.stdout], [], [], 10)[0], "child did not reach a durable receipt")
            line = child.stdout.readline().strip()
            if not line:
                self.fail(child.stderr.read())
            stage = Path(line)
            child.kill()
            child.wait(timeout=5)
            self.assertEqual(child.returncode, -signal.SIGKILL)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
            child.stdout.close()
            child.stderr.close()
        self.assertFalse(self.output.exists())
        receipt = json.loads((stage / "receipt.json").read_bytes())
        self.assertEqual(receipt["completed_blocks"], 8)
        prefix = (stage / "experts.pack.partial").read_bytes()
        with (stage / "experts.pack.partial").open("ab") as stream:
            stream.write(b"undurable-tail")
        with (stage / "blocks.jsonl.partial").open("ab") as stream:
            stream.write(b"incomplete-journal-tail")
        (stage / ".receipt.json.InterruptedAtomicWrite").write_bytes(b"retained")
        reads = []
        read = copier._SafeReader.read_exact
        def observed(reader, offset, length, name):
            if reader.path == self.source / "experts.pack":
                reads.append(offset)
            return read(reader, offset, length, name)
        with patch.object(copier._SafeReader, "read_exact", observed):
            result = self.run_copy(resume_staging=stage)
        expected = [b["pack_offset"] for b in self.index["blocks"] if b["layer_id"] == 3 and b["expert_id"] % 2][8:]
        self.assertEqual(reads, expected)
        self.assertEqual(result["source_blocks_read_this_invocation"], 120)
        self.assertEqual(result["resumed_blocks"], 8)
        self.assertEqual((self.output / "experts.pack").read_bytes()[:len(prefix)], prefix)
        self.assertEqual((self.output / ".receipt.json.InterruptedAtomicWrite").read_bytes(), b"retained")

    def test_resume_rejects_changed_source_contract_and_stale_fd(self):
        stage = self.interrupted()
        original = (stage / "experts.pack.partial").read_bytes()
        self.reject("metadata SHA", resume_staging=stage, owner_rank=0)
        self.reject("metadata SHA", resume_staging=stage, source_index_sha256="0" * 64)
        self.reject("metadata SHA", resume_staging=stage, source_binding_sha256="0" * 64)
        replacement = self.source / "replacement"
        replacement.write_bytes((self.source / "experts.pack").read_bytes())
        replacement.replace(self.source / "experts.pack")
        self.reject("stale actual FD", resume_staging=stage)
        self.assertEqual((stage / "experts.pack.partial").read_bytes(), original)

    def test_resume_descriptor_is_compared_to_full_original_not_only_offset(self):
        stage = self.interrupted()
        path = stage / "blocks.jsonl.partial"
        lines = path.read_bytes().splitlines(keepends=True)
        changed = json.loads(lines[0])
        changed["tensors"][0]["sources"][0]["name"] = "invented-source"
        lines[0] = copier._canonical_bytes(changed) + b"\n"
        path.write_bytes(b"".join(lines))
        receipt = json.loads((stage / "receipt.json").read_bytes())
        receipt.update(journal_bytes=path.stat().st_size, journal_sha256=copier.sha(path.read_bytes()))
        copier._write_json_atomic(stage / "receipt.json", receipt)
        self.reject("descriptor differs", resume_staging=stage)

    def test_durable_block_corruption_and_boolean_receipt_fail_closed(self):
        stage = self.interrupted()
        path = stage / "receipt.json"
        receipt = json.loads(path.read_bytes())
        altered = {**receipt, "completed_blocks": True}
        copier._write_json_atomic(path, altered)
        self.reject("completed Blocks", resume_staging=stage)
        copier._write_json_atomic(path, receipt)
        with (stage / "experts.pack.partial").open("r+b") as stream:
            stream.write(b"X")
        self.reject("durable Block SHA", resume_staging=stage)

    def test_selected_source_block_hash_checked(self):
        self.index["blocks"][1]["sha256"] = "0" * 64
        self.fixture.refresh_index_binding()
        self.reject("selected source Block SHA")

    def test_source_changed_after_read_is_rejected(self):
        read = copier._SafeReader.read_exact
        changed = False
        def observed(reader, offset, length, name):
            nonlocal changed
            raw = read(reader, offset, length, name)
            if reader.path == self.source / "experts.pack" and not changed:
                changed = True
                with reader.path.open("r+b") as stream:
                    stream.write(b"X")  # Unselected leading spacing, not the read Block.
            return raw
        with patch.object(copier._SafeReader, "read_exact", observed):
            self.reject("changed during read|identity changed")
        self.assertTrue(changed)

    def test_fifo_and_symlink_are_fast_actual_fd_rejections(self):
        stage = self.interrupted()
        path = stage / "blocks.jsonl.partial"
        path.unlink()
        os.mkfifo(path)
        arguments = self.arguments(resume_staging=stage)
        script = "import sys,json; sys.path.insert(0,sys.argv[1]); import copy_owner_package as c; c.copy_owner(**json.loads(sys.argv[2]))"
        serialized = {k: str(v) if isinstance(v, Path) else v for k, v in arguments.items()}
        result = subprocess.run([sys.executable, "-B", "-c", script, str(Path(copier.__file__).parent), json.dumps(serialized)],
                                capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("regular file", result.stderr)
        path.unlink()
        path.symlink_to(self.source / "experts.pack")
        self.reject("symlink/traversal", resume_staging=stage)
        alias = self.root / "plan-alias"
        alias.symlink_to(self.plan_path)
        self.reject("symlink/traversal", plan=alias)

    def test_low_space_and_existing_output_rejected_without_copy(self):
        actual = os.statvfs(self.root)
        empty = type("Empty", (), {"f_bavail": 0, "f_blocks": actual.f_blocks,
                                   "f_frsize": actual.f_frsize, "f_favail": actual.f_favail})()
        with patch.object(copier.os, "statvfs", return_value=empty):
            self.reject("15 percent")
        self.assertFalse(list(self.root.glob(".owner-package.staging-*")))
        self.output.mkdir()
        (self.output / "keep").write_bytes(b"untouched")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_copy()
        self.assertEqual((self.output / "keep").read_bytes(), b"untouched")

    def test_data_journal_receipt_order_and_index_before_root(self):
        order, synced = [], []
        write, fsync, publish = copier._write_json_atomic, copier.os.fsync, copier.publish_staging_directory
        def sync(fd):
            synced.append(os.fstat(fd).st_ino)
            return fsync(fd)
        def record(path, value):
            if path.name == "receipt.json":
                self.assertIn((path.parent / "experts.pack.partial").stat().st_ino, synced)
                self.assertIn((path.parent / "blocks.jsonl.partial").stat().st_ino, synced)
                order.append(value["completed_blocks"])
                synced.clear()
            if path.name == "index.json":
                self.assertEqual(order[-1], 128)
                self.assertFalse(self.output.exists())
            return write(path, value)
        def finish(stage, output):
            self.assertTrue((stage / "index.json").is_file())
            self.assertEqual(order, list(range(0, 129, 8)))
            return publish(stage, output)
        with patch.object(copier.os, "fsync", sync), patch.object(copier, "_write_json_atomic", record), \
                patch.object(copier, "publish_staging_directory", finish):
            self.run_copy()

    def test_failure_after_final_pack_rename_resumes_without_source_reads(self):
        write = copier._write_json_atomic
        def interrupt(path, value):
            if path.name == "index.json":
                raise KeyboardInterrupt("before index")
            return write(path, value)
        with patch.object(copier, "_write_json_atomic", interrupt), redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            self.run_copy()
        stage, = self.root.glob(".owner-package.staging-*")
        self.assertTrue((stage / "experts.pack").exists())
        result = self.run_copy(resume_staging=stage)
        self.assertEqual(result["source_blocks_read_this_invocation"], 0)

    def test_final_worker_binding_uses_worker_inode_and_leaves_package_unchanged(self):
        result = self.run_copy()
        worker = self.root / "worker-final"
        shutil.copytree(self.output, worker)
        before = {p.name: p.read_bytes() for p in worker.iterdir()}
        fragment = copier.bind_owner(worker, result["copy_sha256"], self.root / "worker-binding")
        binding = copier.LocalBindingReceipt.from_dict(json.loads(Path(fragment["binding_receipt"]).read_bytes()))
        self.assertEqual(binding.file, copier.LocalFileIdentity.from_stat((worker / "experts.pack").stat()))
        self.assertNotEqual(binding.file.inode, (self.output / "experts.pack").stat().st_ino)
        self.assertEqual(binding.resolved_path, str(worker / "experts.pack"))
        self.assertEqual({p.name: p.read_bytes() for p in worker.iterdir()}, before)
        with self.assertRaisesRegex(ValueError, "metadata SHA"):
            copier.bind_owner(worker, "0" * 64, self.root / "invalid-binding")

    def test_binding_rejects_boolean_schema_and_end_replacement(self):
        result = self.run_copy()
        receipt_path = self.output / "copy.json"
        original = receipt_path.read_bytes()
        receipt = json.loads(original)
        receipt["schema_version"] = True
        copier._write_json_atomic(receipt_path, receipt)
        with self.assertRaisesRegex(ValueError, "receipt schema"):
            copier.bind_owner(self.output, copier.sha(receipt_path.read_bytes()), self.root / "invalid-binding")
        receipt_path.write_bytes(original)
        verify = copier.verify_execution_package
        def replace(path):
            result = verify(path)
            replacement = self.root / "replacement"
            replacement.write_bytes((path / "experts.pack").read_bytes())
            replacement.replace(path / "experts.pack")
            return result
        with patch.object(copier, "verify_execution_package", replace), redirect_stderr(io.StringIO()), \
                self.assertRaisesRegex(ValueError, "identity changed|changed during read"):
            copier.bind_owner(self.output, result["copy_sha256"], self.root / "invalid-binding")
        self.assertFalse((self.root / "invalid-binding").exists())

    def test_cli_roundtrip_and_scope_is_required(self):
        argv = ["copy"]
        for name, value in self.arguments().items():
            if name == "all_layers":
                continue
            if name == "layers":
                argv += ["--layer", "3"]
            else:
                argv += ["--" + name.replace("_", "-"), str(value)]
        result = subprocess.run([sys.executable, "-B", str(Path(copier.__file__)), *argv],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        fragment = copier.main(["bind", "--package", str(self.output), "--copy-sha256", receipt["copy_sha256"],
                                "--output", str(self.root / "cli-binding")])
        self.assertEqual(fragment["role"], "routed-experts")
        self.assertTrue(Path(fragment["binding_receipt"]).is_file())
        missing_scope = argv.copy()
        offset = missing_scope.index("--layer")
        del missing_scope[offset:offset + 2]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
            copier.main(missing_scope)
        self.assertEqual(rejected.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

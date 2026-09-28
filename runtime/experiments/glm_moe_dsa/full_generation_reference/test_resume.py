"""HOST-ONLY tiny typed files and literal external forward, never CUDA evidence."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from full_generation_reference.capture import encoded, generate, save_raw, sha
from full_generation_reference.resume import publish_boundary, resume_history
from mirage.errors import MirageError
from sequence_reference import SequenceReferenceError


def literal_archive(root, *, max_new_tokens=2):
    """78 tiny literal layer records exercise file closure, not model numerics."""
    root.mkdir()
    directory = root / "positions" / "position-000"
    directory.mkdir(parents=True)
    request = {"prompt_ids": [5], "eos_ids": [2], "max_new_tokens": max_new_tokens, "max_positions": 128}
    graph = [{"layer_id": i, "router": i >= 3, "indexer": "full" if i % 3 == 0 else "shared"}
             for i in range(78)]
    expected = {"identity": {"request": request, "target": "literal-host-only"},
                "worker_reference_profile": {"scope": "literal-host-only"},
                "source_sha256": {"literal-host-only.py": "1" * 64}, "layers": graph,
                "hidden_size": 2, "vocab_size": 16, "index_topk": 4,
                "num_experts_per_tok": 2, "n_routed_experts": 4}
    layers = []
    last_indexer = None
    for spec in graph:
        i = spec["layer_id"]
        layer_dir = directory / f"layer-{i:03d}"
        layer_dir.mkdir()
        artifacts = {}
        for role in ("input_hidden", "hidden", "residual") + (() if i == 0 else ("input_residual",)):
            artifacts[role] = save_raw(layer_dir, role, b"\x80\x3f\x00\x40", "BF16", [1, 2], [2, 1])
        artifacts["topk"] = save_raw(layer_dir, "topk", struct.pack("<4i", 0, -1, -1, -1), "I32", [4], [1])
        if spec["router"]:
            artifacts["route_ids"] = save_raw(layer_dir, "route_ids", struct.pack("<2i", 0, 1), "I32", [1, 2], [2, 1])
        layouts, roles, pointers, before = {}, {}, {}, {}
        for suffix, role in (("attn", "mla_cache"),) + (("indexer", "indexer_cache"),) * (spec["indexer"] == "full"):
            name = f"model.layers.{i}.self_attn.{suffix}"
            # A literal external backend shape, not asserted to be the official CUDA layout.
            layouts[name] = {"backend": "literal-host-only", "shape": [2, 64, 1], "dtype": "torch.uint8",
                "page_size_bytes": 64, "storage_block_size": 64, "kernel_block_size": 64,
                "physical_blocks_per_logical_page": 1, "cache_dtype_str": "auto",
                "logical_pages": 2, "max_positions": 128}
            roles[name], pointers[name], before[name] = role, 4096 + len(roles) * 256, sha(bytes(128))
            artifacts[role] = save_raw(layer_dir, role, bytes(128), "U8", [2, 64, 1], [64, 1, 1])
        if spec["indexer"] == "full":
            last_indexer = i
        layers.append({"layer_id": i, "input_residual_is_none": i == 0, "indexer_source_layer": last_indexer,
                       "cache_layouts": layouts, "cache_roles": roles, "cache_pointers": pointers,
                       "prior_cache_sha256": before, "topk_pointer": 8192, "load": {}, "norm_dispatch": [],
                       "artifacts": artifacts})
    tail_dir = directory / "tail"
    tail_dir.mkdir()
    tail = {role: save_raw(tail_dir, role, b"\x80\x3f\x00\x40", "BF16", [1, 2], [2, 1])
            for role in ("final_norm", "final_residual")}
    tail["all_logits"] = save_raw(tail_dir, "all_logits", bytes(14) + b"\x80\x3f" + bytes(16), "BF16", [1, 16], [16, 1])
    tail["greedy"] = save_raw(tail_dir, "greedy", struct.pack("<q", 7), "I64", [1], [1])
    blas = {"allow_bf16_reduced_precision_reduction": True, "allow_tf32": False,
            "configured_cublas_workspace_bytes": 33554432, "configured_cublaslt_workspace_bytes": 1048576,
            "environment": dict.fromkeys(("CUBLASLT_WORKSPACE_SIZE", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "TORCH_BLAS_PREFER_CUBLASLT", "TORCH_CUBLASLT_UNIFIED_WORKSPACE")),
            "float32_matmul_precision": "highest", "preferred_library": "_BlasBackend.Cublas",
            "workspace_values_are_not_algorithm_requirements": True}
    row = {"position": 0, "input_token": 5, "phase": "prefill", "greedy": 7, "layers": layers,
           "tail": tail, "tail_norm_dispatch": [], "head_calls": [], "blas_configuration": blas}
    generation = {"generated_ids": [7], "prefill_steps": 1, "decode_steps": 0, "next_position": 1,
                  "stop_reason": "not_finished", "complete": False,
                  "steps": [{"position": 0, "input_token": 5, "phase": "prefill", "greedy": 7}]}
    publish_boundary(root, expected, generation, [row])
    return expected, sha((root / "progress.json").read_bytes())


def replace_position(root, row):
    """Only mutate a host fixture and explicitly rebind its new control SHA."""
    raw = encoded(row)
    (root / "positions/position-000/receipt.json").write_bytes(raw)
    progress = json.loads((root / "progress.json").read_bytes())
    progress["latest_complete_position"] = row
    progress["resume_contract"]["history"][0].update(bytes=len(raw), sha256=sha(raw))
    (root / "progress.json").write_bytes(encoded(progress))
    return sha(encoded(progress))


def add_second_literal_position(root, expected, *, origins=()):
    first = json.loads((root / "positions/position-000/receipt.json").read_bytes())
    second = json.loads(encoded(first))
    second.update(position=1, input_token=7, phase="decode", greedy=8)
    directory = root / "positions/position-001"
    shutil.copytree(root / "positions/position-000", directory)
    (directory / "receipt.json").unlink()
    for layer in second["layers"]:
        data_dir = directory / f"layer-{layer['layer_id']:03d}"
        for role in ("topk", *layer["cache_roles"].values()):
            data = struct.pack("<4i", 0, 1, -1, -1) if role == "topk" else b"\x01" + bytes(127)
            (data_dir / (role + ".bin")).write_bytes(data)
            layer["artifacts"][role]["sha256"] = sha(data)
    for role, data in (("greedy", struct.pack("<q", 8)), ("all_logits", bytes(16) + b"\x80\x3f" + bytes(14))):
        (directory / "tail" / (role + ".bin")).write_bytes(data)
        second["tail"][role]["sha256"] = sha(data)
    generation = {"generated_ids": [7, 8], "prefill_steps": 1, "decode_steps": 1, "next_position": 2,
                  "stop_reason": "not_finished", "complete": False,
                  "steps": [{"position": 0, "input_token": 5, "phase": "prefill", "greedy": 7},
                            {"position": 1, "input_token": 7, "phase": "decode", "greedy": 8}]}
    publish_boundary(root, expected, generation, [first, second], origins=origins)
    return sha((root / "progress.json").read_bytes())


class ResumeFilesTests(unittest.TestCase):
    def test_earlier_cache_layout_cannot_differ_while_only_latest_layout_looks_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            old = root / "old"
            expected, _ = literal_archive(old, max_new_tokens=3)
            digest = add_second_literal_position(old, expected)
            (root / "valid").mkdir()
            resume_history(old, digest, root / "valid", expected=expected)
            first_path = old / "positions/position-000/receipt.json"
            row = json.loads(first_path.read_bytes())
            layout = next(iter(row["layers"][77]["cache_layouts"].values()))
            layout["cache_dtype_str"] = "different-serialization"
            data = encoded(row)
            first_path.write_bytes(data)
            progress = json.loads((old / "progress.json").read_bytes())
            progress["resume_contract"]["history"][0].update(bytes=len(data), sha256=sha(data))
            data = encoded(progress)
            (old / "progress.json").write_bytes(data)
            (root / "failed").mkdir()
            with self.assertRaisesRegex(ValueError, "historical cache layout"):
                resume_history(old, sha(data), root / "failed", expected=expected)
            self.assertFalse((root / "failed/progress.json").exists())

    def test_second_resume_keeps_ancestor_closure_and_rejects_foreign_profile_origin(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            first, middle, final = root / "first", root / "middle", root / "final"
            expected, digest = literal_archive(first, max_new_tokens=3)
            middle.mkdir()
            restored = resume_history(first, digest, middle, expected=expected)
            digest = add_second_literal_position(middle, expected, origins=json.loads(restored.origins_json))
            final.mkdir()
            again = resume_history(middle, digest, final, expected=expected)
            self.assertEqual(len(json.loads(again.origins_json)), 2)
            for origin in json.loads(again.origins_json):
                self.assertEqual(sha((final / origin["file"]).read_bytes()), origin["sha256"])
            progress = json.loads((middle / "progress.json").read_bytes())
            origin = progress["resume_contract"]["origins"][0]
            ancestor = json.loads((middle / origin["file"]).read_bytes())
            ancestor["resume_contract"]["worker_reference_profile"] = {"foreign": True}
            raw = encoded(ancestor)
            changed = {"file": "history/progress-" + sha(raw) + ".json", "bytes": len(raw), "sha256": sha(raw)}
            (middle / changed["file"]).write_bytes(raw)
            progress["resume_contract"]["origins"][0] = changed
            raw = encoded(progress)
            (middle / "progress.json").write_bytes(raw)
            (root / "failed").mkdir()
            with self.assertRaisesRegex(ValueError, "origin.*profile"):
                resume_history(middle, sha(raw), root / "failed", expected=expected)
            self.assertFalse((root / "failed/progress.json").exists())

    def test_rebound_raw_still_must_satisfy_original_finite_and_router_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            expected, digest = literal_archive(root / "baseline")
            (root / "valid").mkdir()
            resume_history(root / "baseline", digest, root / "valid", expected=expected)
            for role, data in (("route_ids", struct.pack("<2i", 4, 1)), ("hidden", b"\x80\x7f\x00\x40")):
                with self.subTest(role=role):
                    old, out = root / role, root / (role + "-out")
                    shutil.copytree(root / "baseline", old)
                    out.mkdir()
                    row = json.loads((old / "positions/position-000/receipt.json").read_bytes())
                    (old / "positions/position-000/layer-003" / (role + ".bin")).write_bytes(data)
                    row["layers"][3]["artifacts"][role]["sha256"] = sha(data)
                    current_sha = replace_position(old, row)
                    with self.assertRaisesRegex(ValueError, "capture invariant"):
                        resume_history(old, current_sha, out, expected=expected)
                    self.assertFalse((out / "progress.json").exists())

    def test_all_prior_positions_are_required_and_only_latest_kv_is_restored(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            old = root / "old"
            expected, _ = literal_archive(old, max_new_tokens=3)
            digest = add_second_literal_position(old, expected)
            (root / "valid").mkdir()
            restored = resume_history(old, digest, root / "valid", expected=expected)
            self.assertEqual(len(restored.cache_payloads), 104)
            self.assertTrue(all(data == b"\x01" + bytes(127) for _, _, data in restored.cache_payloads))
            self.assertEqual(json.loads(restored.generation_json)["next_position"], 2)
            (old / "positions/position-000/layer-077/mla_cache.bin").unlink()
            (root / "failed").mkdir()
            with self.assertRaisesRegex(MirageError, "cannot open"):
                resume_history(old, digest, root / "failed", expected=expected)
            self.assertFalse((root / "failed/progress.json").exists())

    def test_output_positions_symlink_cannot_redirect_the_history_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            expected, digest = literal_archive(root / "old")
            output, outside = root / "new", root / "outside"
            output.mkdir()
            outside.mkdir()
            (output / "positions").symlink_to(outside, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "output namespace"):
                resume_history(root / "old", digest, output, expected=expected)
            self.assertEqual(list(outside.iterdir()), [])

    def test_legacy_identity_and_missing_or_stale_artifacts_reject_after_valid_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            expected, digest = literal_archive(root / "baseline")
            (root / "valid").mkdir()
            resume_history(root / "baseline", digest, root / "valid", expected=expected)
            for kind in ("legacy", "missing_contract", "profile", "source", "input", "gap", "missing_layer",
                         "bad_stride", "missing_raw", "raw_hash", "stale_progress", "symlink"):
                with self.subTest(kind=kind):
                    old, output = root / kind, root / (kind + "-output")
                    shutil.copytree(root / "baseline", old)
                    output.mkdir()
                    progress = json.loads((old / "progress.json").read_bytes())
                    modified_digest = digest
                    if kind in ("legacy", "missing_contract", "profile", "source", "input", "gap"):
                        if kind == "legacy": progress["resume_supported"] = False
                        elif kind == "missing_contract": del progress["resume_contract"]
                        elif kind == "profile": progress["resume_contract"]["worker_reference_profile"] = {"different": True}
                        elif kind == "source": progress["resume_contract"]["source_sha256"]["literal-host-only.py"] = "2" * 64
                        elif kind == "input": progress["identity"]["request"]["prompt_ids"] = [6]
                        else: progress["resume_contract"]["history"][0]["position"] = 1
                        data = encoded(progress)
                        (old / "progress.json").write_bytes(data)
                        modified_digest = sha(data)
                    elif kind in ("missing_layer", "bad_stride"):
                        row = progress["latest_complete_position"]
                        if kind == "missing_layer": row["layers"].pop()
                        else: row["layers"][77]["artifacts"]["mla_cache"]["element_strides"][0] = 1
                        modified_digest = replace_position(old, row)
                    elif kind in ("missing_raw", "raw_hash", "symlink"):
                        raw_path = old / "positions/position-000/layer-077/mla_cache.bin"
                        if kind == "missing_raw": raw_path.unlink()
                        elif kind == "raw_hash": raw_path.write_bytes(b"\xff" + bytes(127))
                        else:
                            raw_path.rename(raw_path.with_suffix(".retained"))
                            raw_path.symlink_to("mla_cache.retained")
                    elif kind == "stale_progress": modified_digest = "0" * 64
                    with self.assertRaises((ValueError, MirageError)):
                        resume_history(old, modified_digest, output, expected=expected)
                    self.assertFalse((output / "progress.json").exists())

    def test_fifo_is_rejected_by_actual_opened_fd_without_waiting_for_a_writer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            expected, digest = literal_archive(root / "old")
            (root / "valid").mkdir()
            resume_history(root / "old", digest, root / "valid", expected=expected)
            raw_path = root / "old/positions/position-000/layer-000/hidden.bin"
            raw_path.unlink()
            os.mkfifo(raw_path)
            (root / "out").mkdir()
            (root / "expected.json").write_bytes(encoded(expected))
            child = subprocess.run([sys.executable, "-c", (
                "import json,sys;from pathlib import Path;"
                "from full_generation_reference.resume import resume_history;"
                "resume_history(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),"
                "expected=json.loads(Path(sys.argv[4]).read_bytes()))"), str(root / "old"), digest,
                str(root / "out"), str(root / "expected.json")], capture_output=True, timeout=5)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn(b"requires a regular file", child.stderr)
            self.assertFalse((root / "out/progress.json").exists())

    def test_same_set_but_changed_shared_topk_bytes_are_not_a_real_producer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            old, valid, failed = root / "old", root / "valid", root / "failed"
            expected, digest = literal_archive(old)
            valid.mkdir()
            resume_history(old, digest, valid, expected=expected)  # Establish actual admission first.
            row = json.loads((old / "positions/position-000/receipt.json").read_bytes())
            data = struct.pack("<4i", -1, 0, -1, -1)
            (old / "positions/position-000/layer-001/topk.bin").write_bytes(data)
            row["layers"][1]["artifacts"]["topk"]["sha256"] = sha(data)
            digest = replace_position(old, row)
            failed.mkdir()
            with self.assertRaisesRegex(ValueError, "shared TopK"):
                resume_history(old, digest, failed, expected=expected)
            self.assertFalse((failed / "progress.json").exists())

    def test_rebound_matching_topk_still_requires_the_original_causal_set(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            old, valid, failed = root / "old", root / "valid", root / "failed"
            expected, digest = literal_archive(old)
            valid.mkdir()
            resume_history(old, digest, valid, expected=expected)
            row = json.loads((old / "positions/position-000/receipt.json").read_bytes())
            data = struct.pack("<4i", 65, -1, -1, -1)
            for layer in row["layers"]:
                path = old / f"positions/position-000/layer-{layer['layer_id']:03d}/topk.bin"
                path.write_bytes(data)
                layer["artifacts"]["topk"]["sha256"] = sha(data)
            digest = replace_position(old, row)
            failed.mkdir()
            with self.assertRaisesRegex(SequenceReferenceError, "invalid complete causal Top-K at position 0"):
                resume_history(old, digest, failed, expected=expected)
            self.assertFalse((failed / "progress.json").exists())

    def test_authenticated_files_are_closed_in_new_directory_and_greedy_is_next_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            old, new = root / "old", root / "new"
            expected, digest = literal_archive(old)
            before = {str(p.relative_to(old)): sha(p.read_bytes()) for p in old.rglob("*") if p.is_file()}
            new.mkdir()
            restored = resume_history(old, digest, new, expected=expected)
            calls = []
            result = generate(expected["identity"]["request"], lambda *args: calls.append(args) or 8,
                              vocab_size=16, initial=json.loads(restored.generation_json))
            self.assertEqual(calls, [(1, 7, "decode")])
            self.assertEqual(result["generated_ids"], [7, 8])
            self.assertEqual(len(restored.cache_payloads), 104)
            self.assertTrue(all(type(data) is bytes and data == bytes(128) for _, _, data in restored.cache_payloads))
            for relative, old_hash in before.items():
                self.assertEqual(sha((old / relative).read_bytes()), old_hash)
                if relative.startswith("positions/"):
                    self.assertEqual(sha((new / relative).read_bytes()), old_hash)
            self.assertFalse((new / "progress.json").exists())


if __name__ == "__main__":
    unittest.main()

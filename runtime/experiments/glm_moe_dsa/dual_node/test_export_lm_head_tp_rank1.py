from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import export_lm_head_tp_rank1 as export
from mirage.errors import MirageError


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha(value: object) -> str:
    return _sha(json.dumps(value, separators=(",", ":"), sort_keys=True).encode())


def _write_json(path: Path, value: object) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(payload)
    return _sha(payload)


def _identity() -> dict[str, object]:
    return {
        "model_id": "fixture/model",
        "revision": "fixed-revision",
        "source_layout_sha256": "a" * 64,
        "graph_sha256": "b" * 64,
        "graph_variant": "fixture",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "bf16",
        "compute_dtype": "bf16",
        "accumulation_dtype": "fp32",
        "router_scoring_dtype": "fp32",
        "tokenizer_sha256": "c" * 64,
    }


def _buffer(
    buffer_id: str,
    storage: str,
    dtype: str,
    element_bytes: int,
    live_from: int,
    live_through: int,
) -> dict[str, object]:
    return {
        "buffer_id": buffer_id,
        "storage": storage,
        "dtype": dtype,
        "element_bytes": element_bytes,
        "shape": [1],
        "element_strides": [1],
        "bytes": element_bytes,
        "alignment": 1,
        "initialization": {
            "input": "caller",
            "scratch": "undefined",
            "output": "undefined",
        }[storage],
        "live_from": live_from,
        "live_through": live_through,
    }


def _node(
    node_id: str,
    dependency: str | None,
    input_id: str,
    output_id: str,
    views: list[str],
) -> dict[str, object]:
    return {
        "node_id": node_id,
        "node_kind": "resident",
        "operation_id": node_id,
        "kernel_id": "fixture.lm-head" if views else "fixture.copy",
        "kernel_plugin_abi": 1,
        "dependencies": [] if dependency is None else [dependency],
        "inputs": [input_id],
        "outputs": [output_id],
        "mutable_state": [],
        "resident_views": views,
        "workspace_bytes": 0,
        "workspace_alignment": 1,
    }


def _fixture(
    root: Path,
    *,
    rows: int = 4,
    columns: int = 3,
    wrong_view_sha: bool = False,
    duplicate_reference: bool = False,
) -> tuple[Path, str, Path, str, bytes]:
    resident_root = root / "resident"
    resident_root.mkdir()
    weight = bytes(range(rows * columns * 2))
    (resident_root / "resident.pack").write_bytes(weight)
    source = [{
        "name": export.VIEW_ID,
        "shard": "fixture.safetensors",
        "offset": 0,
        "length": len(weight),
        "sha256": _sha(weight),
    }]
    operand = {
        "view_id": export.VIEW_ID,
        "dtype": "bf16",
        "element_bytes": 2,
        "shape": [rows, columns],
        "element_strides": [columns, 1],
        "bytes": len(weight),
    }
    view = {
        **operand,
        "offset": 0,
        "length": len(weight),
        "alignment": 1,
        "sha256": "0" * 64 if wrong_view_sha else _sha(weight),
        "sources": source,
        "source_set_sha256": _canonical_sha(source),
    }
    view.pop("bytes")

    nodes = [
        _node("model.seed", None, "tokens", "final_hidden", []),
        _node(export.NODE_ID, "model.seed", "final_hidden", "logits", [export.VIEW_ID]),
    ]
    buffers = [
        _buffer("tokens", "input", "int32", 4, 0, 0),
        _buffer("final_hidden", "output", "bf16", 2, 0, 3 + duplicate_reference),
    ]
    logits_storage = "scratch" if duplicate_reference else "output"
    buffers.append(_buffer("logits", logits_storage, "bf16", 2, 1, 2))
    if duplicate_reference:
        nodes.append(
            _node("model.lm_head.copy", export.NODE_ID, "logits", "logits.copy", [export.VIEW_ID])
        )
        buffers.append(_buffer("logits.copy", "output", "bf16", 2, 2, 4))
        logits_output = "logits.copy"
        argmax_input = "logits.copy"
        argmax_dependency = "model.lm_head.copy"
    else:
        logits_output = "logits"
        argmax_input = "logits"
        argmax_dependency = export.NODE_ID
    nodes.append(_node("model.argmax", argmax_dependency, argmax_input, "greedy", []))
    argmax_ordinal = len(nodes) - 1
    buffers.append(_buffer("greedy", "output", "int32", 4, argmax_ordinal, len(nodes)))
    if not duplicate_reference:
        buffers[2]["live_through"] = len(nodes)

    plan = {
        "schema_version": 1,
        "plan_kind": "mirage-model-execution-plan",
        "identity": _identity(),
        "limits": {"max_sessions": 1, "max_positions": 1, "vocab_size": rows},
        "buffers": buffers,
        "resident_operands": [operand],
        "nodes": nodes,
        "routed_domains": [],
        "outputs": {
            "final_hidden_buffer": "final_hidden",
            "logits_buffer": logits_output,
            "greedy_token_buffer": "greedy",
        },
    }
    plan_path = root / "plan.json"
    plan_sha = _write_json(plan_path, plan)
    resident = {
        "schema_version": 1,
        "package_kind": "mirage-resident-execution-package",
        "compiler_id": "fixture-compiler",
        "identity": _identity(),
        "plan_sha256": plan_sha,
        "build_contract_sha256": "d" * 64,
        "pack_relative_path": "resident.pack",
        "pack_sha256": _sha(weight),
        "alignment": 1,
        "data_bytes": len(weight),
        "padding_bytes": 0,
        "pack_bytes": len(weight),
        "views": [view],
    }
    index_path = resident_root / "index.json"
    index_sha = _write_json(index_path, resident)
    return plan_path, plan_sha, index_path, index_sha, weight


class ExportLmHeadRank1Test(unittest.TestCase):
    def test_success_receipt_and_atomic_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, weight = _fixture(root)
            output = root / "rank1"
            receipt = export.export_rank1(
                plan_path=plan,
                plan_sha256=plan_sha,
                resident_index_path=index,
                resident_index_sha256=index_sha,
                output=output,
            )
            expected = weight[len(weight) // 2 :]
            self.assertEqual((output / export.WEIGHT_PACK).read_bytes(), expected)
            self.assertEqual(receipt, json.loads((output / export.RECEIPT).read_bytes()))
            self.assertEqual(receipt["identity"]["model_id"], "fixture/model")
            self.assertEqual(receipt["row_split"]["ranks"][1], {
                "rank": 1, "first_row": 2, "row_count": 2
            })
            self.assertEqual(receipt["output"]["length"], len(expected))
            self.assertEqual(receipt["output"]["sha256"], _sha(expected))
            self.assertTrue(receipt["source"]["resident_pack"]["selected_view_sha256_verified"])
            snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaisesRegex(export.ExportError, "already exists"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=output,
                )
            self.assertEqual(snapshot, {path.name: path.read_bytes() for path in output.iterdir()})
            self.assertEqual(list(root.glob(".rank1.staging-*")), [])

    def test_odd_rows_and_duplicate_node_are_rejected(self) -> None:
        for label, args, message in (
            ("odd", {"rows": 3}, "positive and even"),
            ("duplicate", {"duplicate_reference": True}, "not unique"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, plan_sha, index, index_sha, _weight = _fixture(root, **args)
                with self.assertRaisesRegex(export.ExportError, message):
                    export.export_rank1(
                        plan_path=plan,
                        plan_sha256=plan_sha,
                        resident_index_path=index,
                        resident_index_sha256=index_sha,
                        output=root / "rank1",
                    )

    def test_metadata_pins_and_selected_view_hash_are_required(self) -> None:
        for label, bad_plan, bad_index, wrong_view, message in (
            ("plan", True, False, False, "Model Plan SHA-256 differs"),
            ("index", False, True, False, "Resident index SHA-256 differs"),
            ("view", False, False, True, "LM-head weight SHA-256 differs"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, plan_sha, index, index_sha, _weight = _fixture(
                    root, wrong_view_sha=wrong_view
                )
                with self.assertRaisesRegex((export.ExportError, MirageError), message):
                    export.export_rank1(
                        plan_path=plan,
                        plan_sha256="0" * 64 if bad_plan else plan_sha,
                        resident_index_path=index,
                        resident_index_sha256="0" * 64 if bad_index else index_sha,
                        output=root / "rank1",
                    )
                self.assertFalse((root / "rank1").exists())

    def test_symlink_traversal_and_fifo_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weight = _fixture(root)
            link = root / "plan-link.json"
            link.symlink_to(plan)
            with self.assertRaisesRegex(export.ExportError, "symlink rejected"):
                export.export_rank1(
                    plan_path=link,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "rank1-link",
                )
            with self.assertRaisesRegex(export.ExportError, "path traversal"):
                export.export_rank1(
                    plan_path=root / "resident" / ".." / "plan.json",
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "rank1-traversal",
                )
            if hasattr(os, "mkfifo"):
                pack = root / "resident/resident.pack"
                pack.unlink()
                os.mkfifo(pack)
                with self.assertRaisesRegex(MirageError, "regular file"):
                    export.export_rank1(
                        plan_path=plan,
                        plan_sha256=plan_sha,
                        resident_index_path=index,
                        resident_index_sha256=index_sha,
                        output=root / "rank1-fifo",
                    )


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

import export_attention_output_tp_rank1 as export
from mirage.errors import MirageError


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha(value: object) -> str:
    return _sha(
        json.dumps(
            value, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode()
    )


def _write_json(path: Path, value: object) -> str:
    payload = (
        json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    path.write_bytes(payload)
    return _sha(payload)


def _identity() -> dict[str, object]:
    return {
        "model_id": "fixture/moe",
        "revision": "fixed-revision",
        "source_layout_sha256": "a" * 64,
        "graph_sha256": "b" * 64,
        "graph_variant": "fixture",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": "fp8",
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
    *,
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
        "operation_id": "fixture." + node_id,
        "kernel_id": "fixture.attention-output" if views else "fixture.finalize",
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
    layer_ids: tuple[int, ...] = (0, 1),
    rows: int = 4,
    columns: int = 3,
    scale_columns: int = 2,
    wrong_weight_sha: bool = False,
) -> tuple[Path, str, Path, str, list[bytes], list[bytes]]:
    resident_root = root / "resident"
    resident_root.mkdir()
    operands: list[dict[str, object]] = []
    views: list[dict[str, object]] = []
    weights: list[bytes] = []
    scales: list[bytes] = []
    pack = bytearray()
    for layer in layer_ids:
        weight = bytes((layer * 31 + value) % 256 for value in range(rows * columns))
        scale = b"".join(
            struct.pack("<i", layer * 1000 + column * 100 + row)
            for column in range(scale_columns)
            for row in range(rows)
        )
        weights.append(weight)
        scales.append(scale)
        for role, payload, dtype, width, shape, strides in (
            ("weight", weight, "fp8_e4m3", 1, [rows, columns], [columns, 1]),
            (
                "inverse_scale",
                scale,
                "int32",
                4,
                [rows, scale_columns],
                [1, rows],
            ),
        ):
            view_id = f"resident.layer.{layer}.attention_output.{role}"
            digest = (
                "0" * 64
                if wrong_weight_sha and role == "weight"
                else _sha(payload)
            )
            operands.append(
                {
                    "view_id": view_id,
                    "dtype": dtype,
                    "element_bytes": width,
                    "shape": shape,
                    "element_strides": strides,
                    "bytes": len(payload),
                }
            )
            sources = [
                {
                    "name": view_id,
                    "shard": "fixture.safetensors",
                    "offset": len(pack),
                    "length": len(payload),
                    "sha256": _sha(payload),
                }
            ]
            views.append(
                {
                    **operands[-1],
                    "offset": len(pack),
                    "length": len(payload),
                    "alignment": 1,
                    "sha256": digest,
                    "sources": sources,
                    "source_set_sha256": _canonical_sha(sources),
                }
            )
            views[-1].pop("bytes")
            pack.extend(payload)
    (resident_root / "resident.pack").write_bytes(pack)

    nodes: list[dict[str, object]] = []
    buffers = [_buffer("tokens", "input", "int32", 4, live_from=0, live_through=0)]
    previous_node: str | None = None
    previous_buffer = "tokens"
    for index, layer in enumerate(layer_ids):
        node_id = f"layer.{layer}.attention_output"
        last = index == len(layer_ids) - 1
        output_id = "final_hidden" if last else f"hidden.{index}"
        nodes.append(
            _node(
                node_id,
                previous_node,
                previous_buffer,
                output_id,
                [
                    f"resident.layer.{layer}.attention_output.weight",
                    f"resident.layer.{layer}.attention_output.inverse_scale",
                ],
            )
        )
        if not last:
            buffers.append(
                _buffer(
                    output_id,
                    "scratch",
                    "bf16",
                    2,
                    live_from=index,
                    live_through=index + 1,
                )
            )
        previous_node, previous_buffer = node_id, output_id

    layer_count = len(layer_ids)
    logits_node = "logits_node"
    nodes.append(_node(logits_node, previous_node, "final_hidden", "logits", []))
    nodes.append(_node("argmax", logits_node, "logits", "greedy", []))
    end = len(nodes)
    buffers.extend(
        [
            _buffer(
                "final_hidden",
                "output",
                "bf16",
                2,
                live_from=layer_count - 1,
                live_through=end,
            ),
            _buffer(
                "logits",
                "output",
                "bf16",
                2,
                live_from=layer_count,
                live_through=end,
            ),
            _buffer(
                "greedy",
                "output",
                "int32",
                4,
                live_from=layer_count + 1,
                live_through=end,
            ),
        ]
    )
    plan = {
        "schema_version": 1,
        "plan_kind": "mirage-model-execution-plan",
        "identity": _identity(),
        "limits": {"max_sessions": 1, "max_positions": 1, "vocab_size": 1},
        "buffers": buffers,
        "resident_operands": operands,
        "nodes": nodes,
        "routed_domains": [],
        "outputs": {
            "final_hidden_buffer": "final_hidden",
            "logits_buffer": "logits",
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
        "pack_sha256": _sha(pack),
        "alignment": 1,
        "data_bytes": len(pack),
        "padding_bytes": 0,
        "pack_bytes": len(pack),
        "views": views,
    }
    index_path = resident_root / "index.json"
    index_sha = _write_json(index_path, resident)
    return plan_path, plan_sha, index_path, index_sha, weights, scales


class ExportAttentionOutputRank1Test(unittest.TestCase):
    def _export(self, root: Path, **fixture_args):
        plan, plan_sha, index, index_sha, weights, scales = _fixture(
            root, **fixture_args
        )
        output = root / "rank1"
        receipt = export.export_rank1(
            plan_path=plan,
            plan_sha256=plan_sha,
            resident_index_path=index,
            resident_index_sha256=index_sha,
            output=output,
        )
        return output, receipt, weights, scales, (plan, plan_sha, index, index_sha)

    def test_scale_repack_receipt_closure_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, receipt, weights, scales, inputs = self._export(root)
            expected_weight = b"".join(value[len(value) // 2 :] for value in weights)
            expected_scale = b"".join(
                export.slice_column_major_rows(
                    value,
                    rows=4,
                    columns=2,
                    first_row=2,
                    row_count=2,
                    element_bytes=4,
                )
                for value in scales
            )
            self.assertEqual(
                (output / export.WEIGHT_PACK).read_bytes(), expected_weight
            )
            self.assertEqual(
                (output / export.SCALE_PACK).read_bytes(), expected_scale
            )
            self.assertEqual(
                receipt, json.loads((output / export.RECEIPT).read_bytes())
            )
            self.assertEqual(receipt["layer_ids"], [0, 1])
            self.assertFalse(receipt["source"]["resident_pack"]["full_sha256_verified"])
            self.assertTrue(
                receipt["source"]["resident_pack"]["selected_view_sha256_verified"]
            )
            for role, payload in (
                ("weight", expected_weight),
                ("inverse_scale", expected_scale),
            ):
                self.assertEqual(receipt["outputs"][role]["bytes"], len(payload))
                self.assertEqual(receipt["outputs"][role]["sha256"], _sha(payload))
            snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
            plan, plan_sha, index, index_sha = inputs
            with self.assertRaisesRegex(export.ExportError, "already exists"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=output,
                )
            self.assertEqual(
                snapshot, {path.name: path.read_bytes() for path in output.iterdir()}
            )
            self.assertEqual(
                list(root.glob(f".{output.name}.staging-*")), [], "staging leaked"
            )

    def test_missing_layer_is_rejected_without_publication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weights, _scales = _fixture(
                root, layer_ids=(0, 2)
            )
            output = root / "rank1"
            with self.assertRaisesRegex(export.ExportError, "not contiguous"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=output,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(root.glob(".rank1.staging-*")), [])

    def test_odd_output_rows_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weights, _scales = _fixture(
                root, layer_ids=(4,), rows=3
            )
            with self.assertRaisesRegex(export.ExportError, "must be even"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "rank1",
                )

    def test_selected_view_hash_error_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weights, _scales = _fixture(
                root, layer_ids=(0,), wrong_weight_sha=True
            )
            output = root / "rank1"
            with self.assertRaisesRegex(export.ExportError, "weight SHA-256 differs"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=output,
                )
            self.assertFalse(output.exists())

    def test_symlink_and_path_traversal_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weights, _scales = _fixture(
                root, layer_ids=(0,)
            )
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

    @unittest.skipUnless(hasattr(os, "mkfifo"), "FIFO unavailable")
    def test_non_regular_pack_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _weights, _scales = _fixture(
                root, layer_ids=(0,)
            )
            pack = root / "resident/resident.pack"
            pack.unlink()
            os.mkfifo(pack)
            with self.assertRaisesRegex(MirageError, "regular file"):
                export.export_rank1(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "rank1",
                )


if __name__ == "__main__":
    unittest.main()

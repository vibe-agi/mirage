from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

import export_shared_experts_worker as export
from mirage.errors import MirageError


LAYERS = (2, 7)
SPECS = {
    "gate_up.weight": ("fp8_e4m3", 1, [4, 3], [3, 1], 8),
    "gate_up.inverse_scale": ("int32", 4, [4, 1], [1, 4], 16),
    "down.weight": ("fp8_e4m3", 1, [3, 2], [2, 1], 4),
    "down.inverse_scale": ("int32", 4, [3, 1], [1, 3], 16),
}


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_sha(value: object) -> str:
    return _sha(
        json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    )


def _write_json(path: Path, value: object) -> str:
    payload = (json.dumps(value, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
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
    kernel_id: str,
    dependencies: list[str],
    inputs: list[str],
    output: str,
    views: list[str],
) -> dict[str, object]:
    return {
        "node_id": node_id,
        "node_kind": "resident",
        "operation_id": node_id,
        "kernel_id": kernel_id,
        "kernel_plugin_abi": 1,
        "dependencies": dependencies,
        "inputs": inputs,
        "outputs": [output],
        "mutable_state": [],
        "resident_views": views,
        "workspace_bytes": 0,
        "workspace_alignment": 1,
    }


def _fixture(
    root: Path,
    *,
    wrong_hash: bool = False,
    missing: tuple[int, str] | None = None,
    duplicate_plan_view: bool = False,
    descriptor_mismatch: bool = False,
) -> tuple[Path, str, Path, str, dict[tuple[int, str], bytes], bytes]:
    resident_root = root / "resident"
    resident_root.mkdir()
    operands: list[dict[str, object]] = []
    raw_views: list[dict[str, object]] = []
    payloads: dict[tuple[int, str], bytes] = {}
    resident_pack = bytearray()
    data_bytes = 0

    for layer in LAYERS:
        for ordinal, role in enumerate(export.ROLES):
            dtype, element_bytes, shape, strides, alignment = SPECS[role]
            view_id = f"resident.layer.{layer}.shared.{role}"
            length = shape[0] * shape[1] * element_bytes
            payload = bytes((layer * 31 + ordinal * 17 + index) % 256 for index in range(length))
            payloads[layer, role] = payload
            operand = {
                "view_id": view_id,
                "dtype": dtype,
                "element_bytes": element_bytes,
                "shape": list(shape),
                "element_strides": list(strides),
                "bytes": length,
            }
            operands.append(operand)
            if missing == (layer, role):
                continue
            padding = (-len(resident_pack)) % alignment
            resident_pack.extend(bytes(padding))
            source = [
                {
                    "name": f"model.layers.{layer}.shared.{role}",
                    "shard": f"fixture-{layer}.safetensors",
                    "offset": ordinal * 100,
                    "length": length,
                    "sha256": _sha(payload),
                }
            ]
            view = {
                **operand,
                "offset": len(resident_pack),
                "length": length,
                "alignment": alignment,
                "sha256": (
                    "0" * 64 if wrong_hash and (layer, role) == (2, export.ROLES[0]) else _sha(payload)
                ),
                "sources": source,
                "source_set_sha256": _canonical_sha(source),
            }
            view.pop("bytes")
            if descriptor_mismatch and (layer, role) == (7, export.ROLES[0]):
                view["element_strides"] = [1, 1]
            raw_views.append(view)
            resident_pack.extend(payload)
            data_bytes += length

    if duplicate_plan_view:
        operands.append(copy.deepcopy(operands[0]))

    views = lambda layer: [
        f"resident.layer.{layer}.shared.{role}" for role in export.ROLES
    ]
    nodes = [
        _node("model.seed", "fixture.seed", [], ["tokens"], "hidden.0", []),
        _node(
            "layer.2.shared_expert",
            export.KERNEL_ID,
            ["model.seed"],
            ["hidden.0", "routed.2"],
            "hidden.2",
            views(2),
        ),
        _node(
            "layer.7.shared_expert",
            export.KERNEL_ID,
            ["layer.2.shared_expert"],
            ["hidden.2", "routed.7"],
            "final_hidden",
            views(7),
        ),
        _node("model.logits", "fixture.logits", ["layer.7.shared_expert"], ["final_hidden"], "logits", []),
        _node("model.argmax", "fixture.argmax", ["model.logits"], ["logits"], "greedy", []),
    ]
    plan = {
        "schema_version": 1,
        "plan_kind": "mirage-model-execution-plan",
        "identity": _identity(),
        "limits": {"max_sessions": 1, "max_positions": 1, "vocab_size": 4},
        "buffers": [
            _buffer("tokens", "input", "int32", 4, 0, 0),
            _buffer("routed.2", "input", "bf16", 2, 0, 1),
            _buffer("routed.7", "input", "bf16", 2, 0, 2),
            _buffer("hidden.0", "scratch", "bf16", 2, 0, 1),
            _buffer("hidden.2", "scratch", "bf16", 2, 1, 2),
            _buffer("final_hidden", "output", "bf16", 2, 2, 5),
            _buffer("logits", "output", "bf16", 2, 3, 5),
            _buffer("greedy", "output", "int32", 4, 4, 5),
        ],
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
    pack_path = resident_root / "resident.pack"
    pack_path.write_bytes(resident_pack)
    resident = {
        "schema_version": 1,
        "package_kind": "mirage-resident-execution-package",
        "compiler_id": "fixture-compiler",
        "identity": _identity(),
        "plan_sha256": plan_sha,
        "build_contract_sha256": "d" * 64,
        "pack_relative_path": "resident.pack",
        "pack_sha256": _sha(resident_pack),
        "alignment": 16,
        "data_bytes": data_bytes,
        "padding_bytes": len(resident_pack) - data_bytes,
        "pack_bytes": len(resident_pack),
        "views": raw_views,
    }
    index_path = resident_root / "index.json"
    index_sha = _write_json(index_path, resident)

    expected = bytearray()
    for layer in LAYERS:
        for role in export.ROLES:
            alignment = SPECS[role][4]
            expected.extend(bytes((-len(expected)) % alignment))
            expected.extend(payloads[layer, role])
    return plan_path, plan_sha, index_path, index_sha, payloads, bytes(expected)


class ExportSharedExpertsWorkerTest(unittest.TestCase):
    def test_success_layout_receipt_and_atomic_no_clobber(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, payloads, expected = _fixture(root)
            output = root / "worker"
            receipt = export.export_shared_experts(
                plan_path=plan,
                plan_sha256=plan_sha,
                resident_index_path=index,
                resident_index_sha256=index_sha,
                output=output,
            )
            actual = (output / export.PACK).read_bytes()
            self.assertEqual(actual, expected)
            self.assertEqual(receipt, json.loads((output / export.RECEIPT).read_bytes()))
            self.assertEqual(
                set(receipt),
                {"schema_version", "kind", "identity", "source", "blocks", "pack"},
            )
            self.assertEqual([block["layer_id"] for block in receipt["blocks"]], [2, 7])
            self.assertEqual(receipt["pack"]["pack_bytes"], len(actual))
            self.assertEqual(receipt["pack"]["sha256"], _sha(actual))
            self.assertEqual(
                receipt["pack"]["data_bytes"], sum(len(value) for value in payloads.values())
            )
            self.assertEqual(
                receipt["pack"]["padding_bytes"],
                len(actual) - receipt["pack"]["data_bytes"],
            )
            for block in receipt["blocks"]:
                self.assertEqual(
                    set(block),
                    {"layer_id", "node_id", "operation_id", "kernel_id", "operands"},
                )
                self.assertEqual(block["node_id"], block["operation_id"])
                self.assertEqual(block["kernel_id"], export.KERNEL_ID)
                self.assertEqual(
                    [(item["ordinal"], item["role"]) for item in block["operands"]],
                    list(enumerate(export.ROLES)),
                )
                for item in block["operands"]:
                    self.assertEqual(
                        set(item), {"ordinal", "role", "source", "destination"}
                    )
                    destination = item["destination"]
                    self.assertEqual(
                        set(destination),
                        {
                            "view_id",
                            "file",
                            "offset",
                            "length",
                            "sha256",
                            "dtype",
                            "element_bytes",
                            "shape",
                            "element_strides",
                            "alignment",
                        },
                    )
                    self.assertEqual(destination["view_id"], item["source"]["view_id"])
                    self.assertEqual(destination["offset"] % destination["alignment"], 0)
                    payload = actual[
                        destination["offset"] : destination["offset"] + destination["length"]
                    ]
                    self.assertEqual(payload, payloads[block["layer_id"], item["role"]])
                    self.assertEqual(destination["sha256"], _sha(payload))
            last = receipt["blocks"][-1]["operands"][-1]["destination"]
            self.assertEqual(last["offset"] + last["length"], len(actual))
            self.assertFalse(receipt["source"]["resident_pack"]["full_sha256_verified"])
            self.assertTrue(
                receipt["source"]["resident_pack"]["selected_views_sha256_verified"]
            )

            snapshot = {path.name: path.read_bytes() for path in output.iterdir()}
            with self.assertRaisesRegex(export.ExportError, "already exists"):
                export.export_shared_experts(
                    plan_path=plan,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=output,
                )
            self.assertEqual(snapshot, {path.name: path.read_bytes() for path in output.iterdir()})
            self.assertEqual(list(root.glob(".worker.staging-*")), [])

    def test_pins_and_selected_view_hash_fail_closed(self) -> None:
        for label, bad_plan, bad_index, wrong_view, message in (
            ("plan", True, False, False, "Model Plan SHA-256 differs"),
            ("index", False, True, False, "Resident index SHA-256 differs"),
            ("view", False, False, True, "gate_up.weight SHA-256 differs"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, plan_sha, index, index_sha, _payloads, _expected = _fixture(
                    root, wrong_hash=wrong_view
                )
                with self.assertRaisesRegex((export.ExportError, MirageError), message):
                    export.export_shared_experts(
                        plan_path=plan,
                        plan_sha256="0" * 64 if bad_plan else plan_sha,
                        resident_index_path=index,
                        resident_index_sha256="0" * 64 if bad_index else index_sha,
                        output=root / "worker",
                    )
                self.assertFalse((root / "worker").exists())

    def test_missing_duplicate_and_descriptor_mismatch_are_rejected(self) -> None:
        for label, options, message in (
            ("missing", {"missing": (7, "down.inverse_scale")}, "view closure differs"),
            ("duplicate", {"duplicate_plan_view": True}, "duplicate resident view ID"),
            ("descriptor", {"descriptor_mismatch": True}, "Plan/Resident element_strides differs"),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, plan_sha, index, index_sha, _payloads, _expected = _fixture(
                    root, **options
                )
                with self.assertRaisesRegex((export.ExportError, MirageError), message):
                    export.export_shared_experts(
                        plan_path=plan,
                        plan_sha256=plan_sha,
                        resident_index_path=index,
                        resident_index_sha256=index_sha,
                        output=root / "worker",
                    )

    def test_symlink_traversal_and_fifo_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, plan_sha, index, index_sha, _payloads, _expected = _fixture(root)
            link = root / "plan-link.json"
            link.symlink_to(plan)
            with self.assertRaisesRegex(export.ExportError, "symlink rejected"):
                export.export_shared_experts(
                    plan_path=link,
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "worker-link",
                )
            with self.assertRaisesRegex(export.ExportError, "path traversal"):
                export.export_shared_experts(
                    plan_path=root / "resident" / ".." / "plan.json",
                    plan_sha256=plan_sha,
                    resident_index_path=index,
                    resident_index_sha256=index_sha,
                    output=root / "worker-traversal",
                )
            if hasattr(os, "mkfifo"):
                pack = root / "resident/resident.pack"
                pack.unlink()
                os.mkfifo(pack)
                with self.assertRaisesRegex(MirageError, "regular file"):
                    export.export_shared_experts(
                        plan_path=plan,
                        plan_sha256=plan_sha,
                        resident_index_path=index,
                        resident_index_sha256=index_sha,
                        output=root / "worker-fifo",
                    )


if __name__ == "__main__":
    unittest.main()

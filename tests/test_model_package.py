from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mirage.errors import MirageError
from mirage.model_activation import (
    load_model_activation_manifest,
    validate_model_activation,
)
from mirage.model_binding import (
    bind_model_package,
    load_model_binding_receipt,
    validate_model_binding,
)
from mirage.model_package import (
    MODEL_PACKAGE_KIND_V1,
    MODEL_PLAN_KIND_V1,
    RESIDENT_PACKAGE_KIND_V1,
    validate_model_plan,
    verify_model_package,
    verify_resident_package,
)


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: object) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return _sha(payload)


def _identity(*, storage_dtype: str = "fp8") -> dict[str, object]:
    return {
        "model_id": "fixture/atlas-moe",
        "revision": "immutable-revision",
        "source_layout_sha256": "a" * 64,
        "graph_sha256": "b" * 64,
        "graph_variant": "fixture-moe",
        "target_sm": "sm_121",
        "kernel_plugin_abi": 1,
        "checkpoint_storage_dtype": storage_dtype,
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
    shape: list[int],
    live_from: int,
    live_through: int,
) -> dict[str, object]:
    elements = 1
    for extent in shape:
        elements *= extent
    element_strides = [1] * len(shape)
    for index in range(len(shape) - 2, -1, -1):
        element_strides[index] = element_strides[index + 1] * shape[index + 1]
    return {
        "buffer_id": buffer_id,
        "storage": storage,
        "dtype": dtype,
        "element_bytes": element_bytes,
        "shape": shape,
        "element_strides": element_strides,
        "bytes": elements * element_bytes,
        "alignment": 4,
        "initialization": {
            "input": "caller",
            "session-state": "zero",
            "scratch": "undefined",
            "output": "undefined",
        }[storage],
        "live_from": live_from,
        "live_through": live_through,
    }


def _node(
    node_id: str,
    node_kind: str,
    dependencies: list[str],
    inputs: list[str],
    outputs: list[str],
    *,
    mutable_state: list[str] | None = None,
    resident_views: list[str] | None = None,
    kernel_id: str | None = None,
) -> dict[str, object]:
    return {
        "node_id": node_id,
        "node_kind": node_kind,
        "operation_id": f"fixture.operation.{node_id}",
        "kernel_id": kernel_id or f"fixture.kernel.{node_id}",
        "kernel_plugin_abi": 1,
        "dependencies": dependencies,
        "inputs": inputs,
        "outputs": outputs,
        "mutable_state": mutable_state or [],
        "resident_views": resident_views or [],
        "workspace_bytes": 64,
        "workspace_alignment": 64,
    }


def _plan(*, storage_dtype: str = "fp8") -> dict[str, object]:
    expert_kernel_id = f"fixture.expert.{storage_dtype}"
    quantization_id = f"fixture.{storage_dtype}.block"
    operands = [
        {
            "view_id": view_id,
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2],
            "element_strides": [1],
            "bytes": 4,
        }
        for view_id in ("embedding", "router", "norm", "lm_head")
    ]
    return {
        "schema_version": 1,
        "plan_kind": MODEL_PLAN_KIND_V1,
        "identity": _identity(storage_dtype=storage_dtype),
        "limits": {
            "max_sessions": 1,
            "max_positions": 128,
            "vocab_size": 16,
        },
        "buffers": [
            _buffer("tokens", "input", "int32", 4, [1], 0, 0),
            _buffer("kv", "session-state", "bf16", 2, [2], 0, 3),
            _buffer("hidden0", "scratch", "bf16", 2, [2], 0, 2),
            _buffer("route_ids", "scratch", "int32", 4, [1, 1], 1, 2),
            _buffer("route_weights", "scratch", "fp32", 4, [1, 1], 1, 2),
            _buffer("hidden1", "scratch", "bf16", 2, [2], 2, 3),
            _buffer("final_hidden", "output", "bf16", 2, [2], 3, 6),
            _buffer("logits", "output", "bf16", 2, [2], 4, 6),
            _buffer("greedy", "output", "int32", 4, [1], 5, 6),
        ],
        "resident_operands": operands,
        "nodes": [
            _node(
                "embed",
                "resident",
                [],
                ["tokens"],
                ["hidden0"],
                mutable_state=["kv"],
                resident_views=["embedding"],
            ),
            _node(
                "router",
                "router",
                ["embed"],
                ["hidden0"],
                ["route_ids", "route_weights"],
                resident_views=["router"],
            ),
            _node(
                "experts",
                "routed-expert",
                ["router"],
                ["hidden0", "route_ids", "route_weights"],
                ["hidden1"],
                kernel_id=expert_kernel_id,
            ),
            _node(
                "norm",
                "resident",
                ["experts"],
                ["hidden1"],
                ["final_hidden"],
                mutable_state=["kv"],
                resident_views=["norm"],
            ),
            _node(
                "logits_node",
                "resident",
                ["norm"],
                ["final_hidden"],
                ["logits"],
                resident_views=["lm_head"],
            ),
            _node(
                "argmax",
                "resident",
                ["logits_node"],
                ["logits"],
                ["greedy"],
            ),
        ],
        "routed_domains": [
            {
                "domain_id": "layer-1",
                "layer_id": 1,
                "router_node_id": "router",
                "expert_node_id": "experts",
                "route_ids_buffer": "route_ids",
                "route_weights_buffer": "route_weights",
                "expert_id_start": 0,
                "expert_count": 2,
                "top_k": 1,
                "expert_kernel_id": expert_kernel_id,
                "expert_kernel_plugin_abi": 1,
                "quantization_id": quantization_id,
            }
        ],
        "outputs": {
            "final_hidden_buffer": "final_hidden",
            "logits_buffer": "logits",
            "greedy_token_buffer": "greedy",
        },
    }


def _expert_index(pack: bytes, *, storage_dtype: str = "fp8") -> dict[str, object]:
    blocks = []
    for expert_id, offset in enumerate((0, 8)):
        useful = pack[offset : offset + 4]
        stored = pack[offset : offset + 8]
        blocks.append(
            {
                "layer_id": 1,
                "expert_id": expert_id,
                "owner": "node-a",
                "pack_offset": offset,
                "useful_bytes": 4,
                "stored_bytes": 8,
                "padding_bytes": 4,
                "sha256": _sha(stored),
                "tensors": [
                    {
                        "role": "weight",
                        "block_offset": 0,
                        "length": 4,
                        "dtype": storage_dtype,
                        "shape": [2, 2],
                        "element_strides": [2, 1],
                        "sha256": _sha(useful),
                        "sources": [
                            {
                                "name": f"fixture.experts.{expert_id}.weight",
                                "shard": "fixture.safetensors",
                                "offset": expert_id * 4,
                                "length": 4,
                                "sha256": _sha(useful),
                            }
                        ],
                    }
                ],
            }
        )
    return {
        "schema_version": 1,
        "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts",
        "compiler_id": "fixture-compiler",
        "model_id": "fixture/atlas-moe",
        "revision": "immutable-revision",
        "source_layout_sha256": "a" * 64,
        "source_manifest_sha256": "d" * 64,
        "config_sha256": "e" * 64,
        "owner": "node-a",
        "target_sm": "sm_121",
        "kernel_id": f"fixture.expert.{storage_dtype}",
        "kernel_plugin_abi": 1,
        "quantization_id": f"fixture.{storage_dtype}.block",
        "quantization": {},
        "workspace": {"bytes_per_token": 8, "max_tokens": 1},
        "alignment": 4,
        "pack_gap_bytes": 0,
        "arena_slot_bytes": 8,
        "data_bytes": 8,
        "padding_bytes": 8,
        "pack_bytes": 16,
        "pack_sha256": _sha(pack),
        "blocks": blocks,
    }


def _build_package(root: Path, *, storage_dtype: str = "fp8", max_sessions: int = 1) -> dict[str, object]:
    plan = _plan(storage_dtype=storage_dtype)
    plan["limits"]["max_sessions"] = max_sessions
    plan_sha = _write_json(root / "plan.json", plan)

    resident_pack = b"AAAABBBBCCCCDDDD"
    resident_root = root / "resident"
    resident_root.mkdir(parents=True)
    (resident_root / "resident.pack").write_bytes(resident_pack)
    views = []
    for index, view_id in enumerate(("embedding", "router", "norm", "lm_head")):
        payload = resident_pack[index * 4 : index * 4 + 4]
        sources = [
            {
                "name": f"source.{view_id}",
                "shard": "weights.bin",
                "offset": index * 4,
                "length": 4,
                "sha256": _sha(payload),
            }
        ]
        views.append(
            {
                "view_id": view_id,
                "offset": index * 4,
                "length": 4,
                "dtype": "bf16",
                "element_bytes": 2,
                "shape": [2],
                "element_strides": [1],
                "alignment": 4,
                "sha256": _sha(payload),
                "sources": sources,
                "source_set_sha256": _sha(
                    json.dumps(sources, separators=(",", ":"), sort_keys=True).encode()
                ),
            }
        )
    resident = {
        "schema_version": 1,
        "package_kind": RESIDENT_PACKAGE_KIND_V1,
        "compiler_id": "fixture-compiler",
        "identity": _identity(storage_dtype=storage_dtype),
        "plan_sha256": plan_sha,
        "build_contract_sha256": "b" * 64,
        "pack_relative_path": "resident.pack",
        "pack_sha256": _sha(resident_pack),
        "alignment": 4,
        "data_bytes": 16,
        "padding_bytes": 0,
        "pack_bytes": 16,
        "views": views,
    }
    resident_sha = _write_json(resident_root / "index.json", resident)

    expert_pack = b"W000" + bytes(4) + b"W111" + bytes(4)
    expert_root = root / "experts" / "node-a"
    expert_root.mkdir(parents=True)
    (expert_root / "experts.pack").write_bytes(expert_pack)
    expert = _expert_index(expert_pack, storage_dtype=storage_dtype)
    expert_sha = _write_json(expert_root / "index.json", expert)

    model = {
        "schema_version": 1,
        "package_kind": MODEL_PACKAGE_KIND_V1,
        "compiler_id": "fixture-compiler",
        "identity": _identity(storage_dtype=storage_dtype),
        "plan": {
            "relative_path": "plan.json",
            "index_sha256": plan_sha,
        },
        "resident": {
            "relative_path": "resident/index.json",
            "index_sha256": resident_sha,
        },
        "experts": [
            {
                "owner": "node-a",
                "relative_path": "experts/node-a/index.json",
                "index_sha256": expert_sha,
            }
        ],
        "totals": {
            "resident_pack_bytes": 16,
            "expert_pack_bytes": 16,
            "expert_blocks": 2,
            "expert_packages": 1,
        },
    }
    _write_json(root / "model.index.json", model)
    return {"plan": plan, "resident": resident, "expert": expert, "model": model}


def _write_activation(
    workspace: Path,
    package_root: Path,
    binding_path: Path,
    model_sha: str,
    *,
    storage_dtype: str = "fp8",
    updates: dict[str, object] | None = None,
) -> Path:
    value: dict[str, object] = {
        "schema_version": 1,
        "runtime_abi": "mirage-model-runtime-v1",
        "target": _identity(storage_dtype=storage_dtype),
        "model_package_dir": package_root.relative_to(workspace).as_posix(),
        "binding_receipt": binding_path.relative_to(workspace).as_posix(),
        "model_index_sha256": model_sha,
        "limits": {
            "sessions": 1,
            "positions": 128,
            "cuda_uma_ceiling_bytes": 1024,
        },
        "expert_pools": [
            {
                "pool_id": "primary",
                "kernel_id": f"fixture.expert.{storage_dtype}",
                "quantization_id": f"fixture.{storage_dtype}.block",
                "slots": 2,
                "demand_slots": 1,
                "prewarm_blocks": 0,
            }
        ],
        "io": {
            "mode": "io-uring-direct",
            "queue_depth": 2,
            "register_files": True,
            "register_buffers": "required",
        },
        "integrity": {
            "activation": "verified-model-binding",
            "fault": "retained-fd",
        },
    }
    if updates:
        value.update(updates)
    path = workspace / f"activation-{storage_dtype}.json"
    _write_json(path, value)
    return path


class ModelPackageTest(unittest.TestCase):
    def test_plan_resident_and_root_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)
            plan = validate_model_plan(fixture["plan"])
            resident = verify_resident_package(root / "resident")
            model = verify_model_package(root)
        self.assertEqual(plan.node_count, 6)
        self.assertEqual(plan.buffer_count, 9)
        self.assertEqual(plan.routed_domain_count, 1)
        self.assertEqual(resident.verified_views, 4)
        self.assertEqual(model.resident_pack_bytes, 16)
        self.assertEqual(model.expert_block_count, 2)

    def test_plan_and_resident_require_matching_element_strides(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)
            missing = copy.deepcopy(fixture["plan"])
            del missing["resident_operands"][0]["element_strides"]
            with self.assertRaisesRegex(MirageError, "missing: element_strides"):
                validate_model_plan(missing)

            resident_path = root / "resident" / "index.json"
            resident = json.loads(resident_path.read_text())
            resident["views"][0]["element_strides"] = [2]
            resident_sha = _write_json(resident_path, resident)
            model_path = root / "model.index.json"
            model = json.loads(model_path.read_text())
            model["resident"]["index_sha256"] = resident_sha
            _write_json(model_path, model)
            with self.assertRaisesRegex(MirageError, "descriptor differs"):
                verify_model_package(root)

    def test_plan_rejects_unknown_missing_and_duplicate_ids(self) -> None:
        plan = _plan()
        plan["surprise"] = True
        with self.assertRaisesRegex(MirageError, "unknown fields: surprise"):
            validate_model_plan(plan)

        plan = _plan()
        del plan["limits"]
        with self.assertRaisesRegex(MirageError, "is missing: limits"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"].append(copy.deepcopy(plan["buffers"][0]))
        with self.assertRaisesRegex(MirageError, "duplicate buffer ID"):
            validate_model_plan(plan)

    def test_plan_rejects_cycle_future_dependency_and_missing_data_edge(self) -> None:
        plan = _plan()
        plan["nodes"][0]["dependencies"] = ["argmax"]
        with self.assertRaisesRegex(MirageError, "dependency cycle"):
            validate_model_plan(plan)

        plan = _plan()
        plan["nodes"][5]["dependencies"] = []
        plan["nodes"][0]["dependencies"] = ["argmax"]
        with self.assertRaisesRegex(MirageError, "not earlier"):
            validate_model_plan(plan)

        plan = _plan()
        plan["nodes"][2]["dependencies"] = ["embed"]
        with self.assertRaisesRegex(MirageError, "does not depend on buffer producer"):
            validate_model_plan(plan)

    def test_plan_rejects_use_before_definition_liveness_and_role_alias(self) -> None:
        plan = _plan()
        plan["nodes"][1]["inputs"] = ["hidden1"]
        with self.assertRaisesRegex(MirageError, "used before definition"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"][2]["live_through"] = 1
        with self.assertRaisesRegex(MirageError, "liveness differs"):
            validate_model_plan(plan)

        plan = _plan()
        plan["nodes"][0]["mutable_state"] = ["kv", "tokens"]
        with self.assertRaisesRegex(MirageError, "buffer roles overlap"):
            validate_model_plan(plan)

    def test_plan_rejects_bad_identity_abi_and_output_closure(self) -> None:
        plan = _plan()
        plan["identity"]["target_sm"] = "blackwell"
        with self.assertRaisesRegex(MirageError, "target_sm is invalid"):
            validate_model_plan(plan)

        plan = _plan()
        plan["identity"]["kernel_plugin_abi"] = 2
        with self.assertRaisesRegex(MirageError, "unsupported.*ABI"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"].append(_buffer("unpublished", "output", "int32", 4, [1], 4, 5))
        plan["nodes"][4]["outputs"].append("unpublished")
        plan["nodes"][5]["inputs"].append("unpublished")
        with self.assertRaisesRegex(MirageError, "output buffer closure differs"):
            validate_model_plan(plan)

    def test_plan_rejects_shapes_outside_kernel_plugin_abi(self) -> None:
        plan = _plan()
        plan["buffers"][0]["shape"] = [1, 1, 1, 1, 1]
        with self.assertRaisesRegex(MirageError, "exceeds Kernel Plugin ABI v1 rank"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"][0]["shape"] = [1 << 63]
        with self.assertRaisesRegex(MirageError, "extent exceeds int64"):
            validate_model_plan(plan)

    def test_plan_rejects_invalid_routed_buffer_contract(self) -> None:
        plan = _plan()
        plan["buffers"][3]["dtype"] = "fp32"
        with self.assertRaisesRegex(MirageError, "routed scalar contract differs"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"][4]["element_bytes"] = 2
        plan["buffers"][4]["bytes"] = 2
        with self.assertRaisesRegex(MirageError, "routed scalar contract differs"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"][3]["shape"] = [1]
        plan["buffers"][3]["element_strides"] = [1]
        with self.assertRaisesRegex(MirageError, "not dense.*tokens, top_k"):
            validate_model_plan(plan)

        plan = _plan()
        plan["buffers"][4]["element_strides"] = [2, 1]
        with self.assertRaisesRegex(MirageError, "not dense.*tokens, top_k"):
            validate_model_plan(plan)

    def test_resident_rejects_overlap_range_overflow_and_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)
            resident_path = root / "resident" / "index.json"

            resident = copy.deepcopy(fixture["resident"])
            resident["views"][1]["offset"] = 0
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "views overlap"):
                verify_resident_package(root / "resident")

            resident = copy.deepcopy(fixture["resident"])
            resident["views"][3]["offset"] = 16
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "exceeds Resident pack"):
                verify_resident_package(root / "resident")

            resident = copy.deepcopy(fixture["resident"])
            resident["views"][0]["offset"] = (1 << 64) - 4
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "overflows uint64"):
                verify_resident_package(root / "resident")

            resident = copy.deepcopy(fixture["resident"])
            resident["pack_sha256"] = "0" * 64
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "pack SHA-256 differs"):
                verify_resident_package(root / "resident")

    def test_resident_rejects_incomplete_or_noncanonical_source_provenance(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)
            resident_path = root / "resident" / "index.json"

            resident = copy.deepcopy(fixture["resident"])
            resident["views"][0]["sources"][0]["sha256"] = "0" * 64
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "source_set_sha256 differs"):
                verify_resident_package(root / "resident")

            resident = copy.deepcopy(fixture["resident"])
            resident["views"][0]["sources"][0]["shard"] = "../weights.bin"
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "safe relative path"):
                verify_resident_package(root / "resident")

            resident = copy.deepcopy(fixture["resident"])
            first = resident["views"][0]["sources"][0]
            second = {**first, "name": "source.aaa", "offset": 4}
            sources = [first, second]
            resident["views"][0]["sources"] = sources
            resident["views"][0]["source_set_sha256"] = _sha(
                json.dumps(sources, separators=(",", ":"), sort_keys=True).encode()
            )
            _write_json(resident_path, resident)
            with self.assertRaisesRegex(MirageError, "not canonical"):
                verify_resident_package(root / "resident")

    def test_root_rejects_child_identity_domain_and_totals(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)

            model = copy.deepcopy(fixture["model"])
            model["plan"]["index_sha256"] = "0" * 64
            _write_json(root / "model.index.json", model)
            with self.assertRaisesRegex(MirageError, "child identity differs"):
                verify_model_package(root)

            model = copy.deepcopy(fixture["model"])
            model["totals"]["expert_blocks"] = 3
            _write_json(root / "model.index.json", model)
            with self.assertRaisesRegex(MirageError, "root total differs"):
                verify_model_package(root)

            expert = copy.deepcopy(fixture["expert"])
            expert["blocks"][1]["expert_id"] = 2
            expert_sha = _write_json(root / "experts" / "node-a" / "index.json", expert)
            model = copy.deepcopy(fixture["model"])
            model["experts"][0]["index_sha256"] = expert_sha
            _write_json(root / "model.index.json", model)
            with self.assertRaisesRegex(MirageError, "domain/package closure"):
                verify_model_package(root)

    def test_plan_fixed_routed_rows(self) -> None:
        """routed_domains[].rows fixes a domain's routed row count to its route
        buffers' rows (the DSpark drafter); absent keeps the step's tokens."""
        plan = _plan()
        plan["routed_domains"][0]["rows"] = 1
        self.assertEqual(validate_model_plan(plan).routed_domain_count, 1)
        plan["routed_domains"][0]["rows"] = 2
        with self.assertRaisesRegex(MirageError, "rows differs"):
            validate_model_plan(plan)
        plan["routed_domains"][0]["rows"] = 0
        with self.assertRaisesRegex(MirageError, "rows"):
            validate_model_plan(plan)

    def test_root_shared_operands_leave_the_resident_closure(self) -> None:
        """A Plan operand named in root.shared_operands is bound by the activation
        from another Package: the Resident index must not hold it, every other
        operand still must, and the list is strict (unique, non-empty, Plan operands)."""
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            fixture = _build_package(root)
            resident_path = root / "resident" / "index.json"
            model_path = root / "model.index.json"

            def publish(resident_views: list[dict[str, object]], shared: object) -> None:
                resident = copy.deepcopy(fixture["resident"])
                resident["views"] = resident_views
                resident["data_bytes"] = 4 * len(resident_views)
                resident["padding_bytes"] = 16 - resident["data_bytes"]
                resident_sha = _write_json(resident_path, resident)
                model = copy.deepcopy(fixture["model"])
                model["resident"]["index_sha256"] = resident_sha
                if shared is not None:
                    model["shared_operands"] = shared
                _write_json(model_path, model)

            views = fixture["resident"]["views"]
            # The head quarter lives elsewhere: accepted with the declaration ...
            publish(views[:3], ["lm_head"])
            self.assertEqual(verify_model_package(root).resident_views, 3)
            # ... and refused without it, or when the declared view is still a Resident view.
            publish(views[:3], None)
            with self.assertRaisesRegex(MirageError, "closure differs"):
                verify_model_package(root)
            publish(views, ["lm_head"])
            with self.assertRaisesRegex(MirageError, "also a Resident view"):
                verify_model_package(root)
            # Strictness: not a Plan operand, duplicated, empty, wrong type.
            publish(views[:3], ["lm_head", "stranger"])
            with self.assertRaisesRegex(MirageError, "not a Plan operand"):
                verify_model_package(root)
            publish(views[:3], ["lm_head", "lm_head"])
            with self.assertRaisesRegex(MirageError, "duplicate shared operands"):
                verify_model_package(root)
            publish(views[:3], [])
            with self.assertRaisesRegex(MirageError, "non-empty array"):
                verify_model_package(root)
            publish(views[:3], "lm_head")
            with self.assertRaisesRegex(MirageError, "non-empty array"):
                verify_model_package(root)
            # Binding works on the declared package: the receipt covers the same files.
            publish(views[:3], ["lm_head"])
            model_sha = _sha(model_path.read_bytes())
            receipt = bind_model_package(root, root.parent / "shared-binding.json",
                                         expected_model_index_sha256=model_sha)
            self.assertEqual(len(receipt.files), 6)

    def test_root_rejects_duplicate_json_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _build_package(root)
            original = (root / "model.index.json").read_text()
            duplicate = original.replace(
                '  "schema_version": 1,',
                '  "schema_version": 1,\n  "schema_version": 1,',
                1,
            )
            (root / "model.index.json").write_text(duplicate)
            with self.assertRaisesRegex(MirageError, "duplicate JSON field"):
                verify_model_package(root)


class ModelBindingTest(unittest.TestCase):
    def test_generic_artifact_is_verified_and_bound(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            fixture = _build_package(root)
            artifact = b"model-specific-random-access-data"
            path = root / "artifacts" / "table.pack"
            path.parent.mkdir()
            path.write_bytes(artifact)
            model = fixture["model"]
            model["artifacts"] = [{
                "artifact_id": "table.weight",
                "role": "random-access-weight",
                "relative_path": "artifacts/table.pack",
                "sha256": _sha(artifact),
                "bytes": len(artifact),
            }]
            model_sha = _write_json(root / "model.index.json", model)
            receipt_path = workspace / "binding.json"
            with patch("mirage.model_binding.os.open", wraps=os.open) as opened:
                receipt = bind_model_package(
                    root, receipt_path, expected_model_index_sha256=model_sha
                )
            package_opens = [
                call for call in opened.call_args_list
                if Path(call.args[0]).resolve().is_relative_to(root.resolve())
            ]
            self.assertTrue(package_opens)
            self.assertTrue(all(call.args[1] & os.O_NONBLOCK
                                for call in package_opens))
            validation = validate_model_binding(
                root, receipt, expected_model_index_sha256=model_sha
            )
            bound = {item.file_id: item for item in receipt.files}

            self.assertEqual(validation.files, 7)
            self.assertEqual(bound["artifact:table.weight"].role,
                             "random-access-weight")
            with path.open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
                stream.flush()
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                validate_model_binding(
                    root, receipt, expected_model_index_sha256=model_sha
                )

    def test_bind_validate_and_rename_preserves_inode_binding(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            _build_package(root)
            model_sha = _sha((root / "model.index.json").read_bytes())
            receipt_path = workspace / "binding.json"
            receipt = bind_model_package(
                root,
                receipt_path,
                expected_model_index_sha256=model_sha,
            )
            validation = validate_model_binding(
                root,
                load_model_binding_receipt(receipt_path),
                expected_model_index_sha256=model_sha,
            )
            renamed = workspace / "renamed-package"
            root.rename(renamed)
            after_rename = validate_model_binding(
                renamed,
                receipt,
                expected_model_index_sha256=model_sha,
            )
            receipt_text = receipt_path.read_text()
        self.assertEqual(validation.files, 6)
        self.assertEqual(validation.files, after_rename.files)
        self.assertNotIn(str(root), receipt_text)

    def test_binding_rejects_wrong_root_and_stale_file_identity(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            _build_package(root)
            model_sha = _sha((root / "model.index.json").read_bytes())
            receipt_path = workspace / "binding.json"
            with self.assertRaisesRegex(MirageError, "requested identity"):
                bind_model_package(
                    root,
                    receipt_path,
                    expected_model_index_sha256="0" * 64,
                )
            receipt = bind_model_package(
                root,
                receipt_path,
                expected_model_index_sha256=model_sha,
            )
            with (root / "experts" / "node-a" / "experts.pack").open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
                stream.flush()
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                validate_model_binding(
                    root,
                    receipt,
                    expected_model_index_sha256=model_sha,
                )

    def test_copy_to_new_inodes_requires_rebinding(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            _build_package(root)
            model_sha = _sha((root / "model.index.json").read_bytes())
            receipt = bind_model_package(
                root,
                workspace / "binding.json",
                expected_model_index_sha256=model_sha,
            )
            copied = workspace / "copied-package"
            shutil.copytree(root, copied)
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                validate_model_binding(
                    copied,
                    receipt,
                    expected_model_index_sha256=model_sha,
                )

    def test_binding_detects_change_during_verification(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            _build_package(root)
            model_sha = _sha((root / "model.index.json").read_bytes())
            from mirage.model_binding import verify_model_package as real_verify

            def verify_then_mutate(package_root: Path):
                result = real_verify(package_root)
                path = package_root / "resident" / "resident.pack"
                with path.open("r+b") as stream:
                    stream.seek(0)
                    stream.write(b"Z")
                    stream.flush()
                return result

            with (
                patch(
                    "mirage.model_binding.verify_model_package",
                    side_effect=verify_then_mutate,
                ),
                self.assertRaisesRegex(MirageError, "changed while binding"),
            ):
                bind_model_package(
                    root,
                    workspace / "binding.json",
                    expected_model_index_sha256=model_sha,
                )

    def test_binding_receipt_rejects_unknown_and_duplicate_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "package"
            _build_package(root)
            model_sha = _sha((root / "model.index.json").read_bytes())
            receipt_path = workspace / "binding.json"
            bind_model_package(
                root,
                receipt_path,
                expected_model_index_sha256=model_sha,
            )
            value = json.loads(receipt_path.read_bytes())
            value["surprise"] = True
            _write_json(receipt_path, value)
            with self.assertRaisesRegex(MirageError, "unknown fields: surprise"):
                load_model_binding_receipt(receipt_path)

            duplicate = json.dumps(value).replace(
                '"schema_version": 1,',
                '"schema_version": 1, "schema_version": 1,',
                1,
            )
            receipt_path.write_text(duplicate)
            with self.assertRaisesRegex(MirageError, "duplicate JSON field"):
                load_model_binding_receipt(receipt_path)


class ModelActivationTest(unittest.TestCase):
    def test_each_pool_must_have_a_demand_slot_per_session(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "two-sessions"
            _build_package(root, max_sessions=2)
            model_sha = _sha((root / "model.index.json").read_bytes())
            binding = workspace / "binding.json"
            bind_model_package(root, binding, expected_model_index_sha256=model_sha)
            path = _write_activation(workspace, root, binding, model_sha)
            manifest = load_model_activation_manifest(path)
            manifest = replace(manifest, limits=replace(manifest.limits, sessions=2))
            with self.assertRaisesRegex(MirageError, "demand slots.*sessions"):
                validate_model_activation(manifest)
            accepted = replace(manifest, expert_pools=(replace(manifest.expert_pools[0], demand_slots=2),))
            self.assertEqual(validate_model_activation(accepted).pool_ids, ("primary",))

    def _fixture(
        self, workspace: Path, *, storage_dtype: str = "fp8"
    ) -> tuple[Path, Path, str, Path]:
        root = workspace / f"package-{storage_dtype}"
        _build_package(root, storage_dtype=storage_dtype)
        model_sha = _sha((root / "model.index.json").read_bytes())
        binding = workspace / f"binding-{storage_dtype}.json"
        bind_model_package(
            root,
            binding,
            expected_model_index_sha256=model_sha,
        )
        activation = _write_activation(
            workspace,
            root,
            binding,
            model_sha,
            storage_dtype=storage_dtype,
        )
        return root, binding, model_sha, activation

    def test_activation_validates_binding_pool_and_preallocation_budget(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            _root, _binding, _model_sha, path = self._fixture(workspace)
            result = validate_model_activation(load_model_activation_manifest(path))
        self.assertEqual(result.pool_ids, ("primary",))
        self.assertEqual(result.required_queue_depth, 2)
        self.assertEqual(result.budget.resident_bytes, 16)
        self.assertEqual(result.budget.per_session_buffer_bytes, 36)
        self.assertEqual(result.budget.per_session_workspace_bytes, 64)
        self.assertEqual(result.budget.expert_arena_bytes, 16)
        self.assertEqual(result.budget.expert_workspace_bytes, 0)
        self.assertEqual(result.budget.expert_page_table_bytes, 48)
        self.assertEqual(result.budget.registered_io_buffer_bytes, 0)
        self.assertEqual(result.budget.minimum_cuda_uma_bytes, 180)

    def test_routed_workspace_is_owned_once_per_session_not_per_arena_slot(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            _root, _binding, _sha_value, path = self._fixture(Path(raw))
            manifest = load_model_activation_manifest(path)
            for slots, minimum in ((1, 172), (2, 180)):
                with self.subTest(slots=slots):
                    activation = replace(
                        manifest,
                        expert_pools=(replace(manifest.expert_pools[0], slots=slots),),
                        limits=replace(manifest.limits, cuda_uma_ceiling_bytes=minimum),
                    )
                    budget = validate_model_activation(activation).budget
                    self.assertEqual(budget.expert_workspace_bytes, 0)
                    self.assertEqual(budget.all_session_workspace_bytes, 64)
                    self.assertEqual(budget.minimum_cuda_uma_bytes, minimum)
                    with self.assertRaisesRegex(
                        MirageError, "allocation exceeds ceiling"
                    ):
                        validate_model_activation(
                            replace(
                                activation,
                                limits=replace(
                                    activation.limits,
                                    cuda_uma_ceiling_bytes=minimum - 1,
                                ),
                            )
                        )

    def test_resident_only_package_activates_without_an_expert_pool(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root = workspace / "resident-only"
            fixture = _build_package(root)
            plan = fixture["plan"]
            plan["buffers"] = [
                _buffer("tokens", "input", "int32", 4, [1], 0, 0),
                _buffer("kv", "session-state", "bf16", 2, [2], 0, 0),
                _buffer("final_hidden", "output", "bf16", 2, [2], 0, 3),
                _buffer("logits", "output", "bf16", 2, [2], 1, 3),
                _buffer("greedy", "output", "int32", 4, [1], 2, 3),
            ]
            plan["nodes"] = [
                _node(
                    "dense",
                    "resident",
                    [],
                    ["tokens"],
                    ["final_hidden"],
                    mutable_state=["kv"],
                    resident_views=["embedding", "router", "norm"],
                ),
                _node(
                    "logits_node",
                    "resident",
                    ["dense"],
                    ["final_hidden"],
                    ["logits"],
                    resident_views=["lm_head"],
                ),
                _node("argmax", "resident", ["logits_node"], ["logits"], ["greedy"]),
            ]
            plan["routed_domains"] = []
            plan_sha = _write_json(root / "plan.json", plan)
            fixture["resident"]["plan_sha256"] = plan_sha
            resident_sha = _write_json(
                root / "resident/index.json", fixture["resident"]
            )
            model = fixture["model"]
            model["plan"]["index_sha256"] = plan_sha
            model["resident"]["index_sha256"] = resident_sha
            model["experts"] = []
            model["totals"].update(
                expert_pack_bytes=0, expert_blocks=0, expert_packages=0
            )
            model_sha = _write_json(root / "model.index.json", model)
            binding = workspace / "binding.json"
            bind_model_package(root, binding, expected_model_index_sha256=model_sha)
            path = _write_activation(
                workspace, root, binding, model_sha, updates={"expert_pools": []}
            )
            result = validate_model_activation(load_model_activation_manifest(path))
            self.assertEqual(result.pool_ids, ())
            self.assertEqual(result.required_queue_depth, 0)
            self.assertEqual(result.budget.minimum_cuda_uma_bytes, 100)
            self.assertEqual(result.budget.expert_arena_bytes, 0)
            self.assertEqual(result.budget.expert_page_table_bytes, 0)

            path = _write_activation(workspace, root, binding, model_sha)
            with self.assertRaisesRegex(MirageError, "pool closure differs"):
                validate_model_activation(load_model_activation_manifest(path))

    def test_routed_package_still_requires_its_declared_pool(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root, binding, model_sha, _path = self._fixture(workspace)
            path = _write_activation(
                workspace, root, binding, model_sha, updates={"expert_pools": []}
            )
            with self.assertRaisesRegex(MirageError, "pool closure differs"):
                validate_model_activation(load_model_activation_manifest(path))
            for invalid in (None, {}, "", 0):
                with self.subTest(expert_pools=invalid):
                    path = _write_activation(
                        workspace,
                        root,
                        binding,
                        model_sha,
                        updates={"expert_pools": invalid},
                    )
                    with self.assertRaisesRegex(MirageError, "expert_pools must be"):
                        load_model_activation_manifest(path)

    def test_activation_rejects_target_limits_pool_queue_and_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root, binding, model_sha, _path = self._fixture(workspace)

            path = _write_activation(
                workspace,
                root,
                binding,
                model_sha,
                updates={"target": _identity(storage_dtype="bf16")},
            )
            with self.assertRaisesRegex(MirageError, "Target identity differs"):
                validate_model_activation(load_model_activation_manifest(path))

            path = _write_activation(
                workspace,
                root,
                binding,
                model_sha,
                updates={
                    "limits": {
                        "sessions": 1,
                        "positions": 129,
                        "cuda_uma_ceiling_bytes": 1024,
                    }
                },
            )
            with self.assertRaisesRegex(MirageError, "positions exceed"):
                validate_model_activation(load_model_activation_manifest(path))

            value = json.loads(
                _write_activation(workspace, root, binding, model_sha).read_bytes()
            )
            value["expert_pools"][0]["kernel_id"] = "wrong.kernel"
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "pool closure differs"):
                validate_model_activation(
                    load_model_activation_manifest(workspace / "activation-fp8.json")
                )

            value["expert_pools"][0]["kernel_id"] = "fixture.expert.fp8"
            value["io"]["queue_depth"] = 0
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "queue_depth.*outside range"):
                load_model_activation_manifest(workspace / "activation-fp8.json")

            # Native admission rejects the same short queue (Arena slots 2).
            value["io"]["queue_depth"] = 1
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "cannot cover one demand wave"):
                validate_model_activation(
                    load_model_activation_manifest(workspace / "activation-fp8.json")
                )

            value["io"].update(queue_depth=2, register_files=False)
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "requires fixed-file registration"):
                load_model_activation_manifest(workspace / "activation-fp8.json")

            value["io"]["register_files"] = True
            value["limits"]["cuda_uma_ceiling_bytes"] = 179
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "allocation exceeds ceiling"):
                validate_model_activation(
                    load_model_activation_manifest(workspace / "activation-fp8.json")
                )

            # Expert store v2 optional pool fields: the streaming ring shares
            # the Arena (budget and queue depth), the owner filter and the
            # prewarm profile are parsed; anything else is still rejected.
            value["limits"]["cuda_uma_ceiling_bytes"] = 1 << 20
            pool = value["expert_pools"][0]
            pool.update(stream_slots=1, expert_id_range=[0, 192], prewarm_profile="profile.json")
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "cannot cover one demand wave"):
                validate_model_activation(
                    load_model_activation_manifest(workspace / "activation-fp8.json")
                )
            value["io"]["queue_depth"] = 3
            _write_json(workspace / "activation-fp8.json", value)
            manifest = load_model_activation_manifest(workspace / "activation-fp8.json")
            self.assertEqual(manifest.expert_pools[0].stream_slots, 1)
            self.assertEqual(manifest.expert_pools[0].expert_id_range, (0, 192))
            self.assertEqual(manifest.expert_pools[0].prewarm_profile,
                             (workspace / "profile.json").resolve())
            ring = validate_model_activation(manifest)
            self.assertEqual(ring.required_queue_depth, 3)
            pool["expert_id_range"] = [5, 5]
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "expert_id_range"):
                load_model_activation_manifest(workspace / "activation-fp8.json")
            pool["expert_id_range"] = [0, 192]
            pool["ring"] = 2
            _write_json(workspace / "activation-fp8.json", value)
            with self.assertRaisesRegex(MirageError, "unknown fields: ring"):
                load_model_activation_manifest(workspace / "activation-fp8.json")

    def test_fp8_and_bf16_select_distinct_opaque_pool_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            _root, _binding, _sha_value, fp8_path = self._fixture(
                workspace, storage_dtype="fp8"
            )
            _root, _binding, _sha_value, bf16_path = self._fixture(
                workspace, storage_dtype="bf16"
            )
            fp8 = validate_model_activation(load_model_activation_manifest(fp8_path))
            bf16 = validate_model_activation(load_model_activation_manifest(bf16_path))
        self.assertEqual(fp8.identity.checkpoint_storage_dtype, "fp8")
        self.assertEqual(bf16.identity.checkpoint_storage_dtype, "bf16")
        self.assertNotEqual(
            fp8.package.expert_pools[0].kernel_id,
            bf16.package.expert_pools[0].kernel_id,
        )

    def test_activation_rejects_unknown_fields_and_stale_binding(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            workspace = Path(raw)
            root, _binding, _model_sha, path = self._fixture(workspace)
            value = json.loads(path.read_bytes())
            value["surprise"] = True
            _write_json(path, value)
            with self.assertRaisesRegex(MirageError, "unknown fields: surprise"):
                load_model_activation_manifest(path)

            del value["surprise"]
            _write_json(path, value)
            with (root / "resident" / "resident.pack").open("r+b") as stream:
                stream.seek(0)
                stream.write(b"Y")
                stream.flush()
            with self.assertRaisesRegex(MirageError, "stale local file identity"):
                validate_model_activation(load_model_activation_manifest(path))


if __name__ == "__main__":
    unittest.main()

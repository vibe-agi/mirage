"""The drafter's loadable Model Package and its Activation (DSpark module M3c).

M2's ``model/dspark/`` (``deepseek_v41_dspark_package``) holds the bytes: ``plan-stub.json``,
``resident/{index.json,resident.pack}`` and ``experts/rank<r>/{index.json,experts.pack}``.
The native loader (``activate_model_package``) needs a complete Model Package: ``plan.json``
(M3a's rank Plan), a Resident index whose ``plan_sha256``/``identity`` are the Plan's,
``model.index.json``, a local ``binding.json`` and an ``activation.json``. This module writes
that package as a sibling tree -- ``<stage>/dspark/model/`` -- without touching M2's files:

* ``plan.json`` is the compiled drafter Plan, admitted only if its Resident operands are
  M2's stub list in pack order followed by exactly the stub's ``shared_target_views``;
* ``resident/index.json`` is M2's index with ``plan_sha256`` re-pointed to ``plan.json`` and
  ``identity`` set to the Plan's (the views, offsets and digests are unchanged;
  ``build_contract_sha256`` stays M2's build provenance);
* ``resident/resident.pack`` and ``experts/rank<r>/*`` are hard links to M2's files (the
  binding records inode identities; the packs are never copied or rewritten);
* ``model.index.json`` declares the target view(s) under ``shared_operands`` (since M12 only the
  embedding quarter; the head quarter is the drafter's own pack view): the loader
  excludes them from the Resident closure and the serve binds them from the TARGET
  ModelRuntime of the same rank (``ModelRuntime::export_operand``).

``bind_dspark_package`` then writes ``binding.json`` (``bind_model_package``: every file is
hashed) and ``activation.json`` (one session, the Plan's positions, one Expert pool of all
384 blocks prewarmed, io-uring, retained-FD faults). Pure Python; fails closed with
``MirageError``.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

from ..errors import MirageError
from ..model_activation import parse_model_activation_manifest, validate_model_activation
from ..model_binding import bind_model_package
from ..model_package import MODEL_PACKAGE_KIND_V1, validate_model_plan, verify_model_package
from . import deepseek_v41_dspark_package as dp
from .deepseek_v41_nvfp4_colsplit import _write_json_atomic

COMPILER_ID = "mirage.deepseek_v41.dspark_rank_draft.v1"
ADOPTION_KIND = "deepseek-v41-dspark-package-adoption"
POOL_ID = "dspark-routed"
# Demand slots per step: the block's rows x top-3 distinct experts at most; the
# pool holds and prewarms every block, so demand never waits on a read.
DEMAND_SLOTS = 15


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("DeepSeek-V4.1 dspark activation: " + message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    _require(path.is_file(), f"missing file: {path}")
    value = json.loads(path.read_bytes())
    _require(isinstance(value, dict), f"not a JSON object: {path}")
    return value


def _link_or_check(source: Path, target: Path) -> None:
    """Hard-link ``source`` at ``target``; an existing target must be the same inode."""
    _require(source.is_file() and not source.is_symlink(), f"missing package file: {source}")
    if target.exists():
        _require(os.path.samefile(source, target), f"a different file exists: {target}")
        return
    try:
        os.link(source, target)
    except OSError as exc:
        raise MirageError(f"DeepSeek-V4.1 dspark activation: cannot hard-link {source} -> {target}: {exc}") from exc


def check_plan_adopts_stub(plan: Mapping, stub: Mapping) -> list[str]:
    """The Plan's operands are the stub's pack-order list plus exactly its shared target
    views; identities agree except the graph digest. Returns the shared view ids."""
    _require(stub.get("kind") == dp.STUB_KIND and stub.get("schema_version") == 1, "plan-stub.json differs")
    operands = plan["resident_operands"]
    expected = stub["resident_operands"]
    _require(operands[:len(expected)] == expected, "Plan operands do not start with the stub's pack order")
    shared = [view["view_id"] for view in operands[len(expected):]]
    _require(shared == list(stub["shared_target_views"]) and len(set(shared)) == len(shared),
             "Plan's trailing operands are not the stub's shared target views")
    plan_identity, stub_identity = plan["identity"], stub["identity"]
    _require({k: v for k, v in plan_identity.items() if k != "graph_sha256"} ==
             {k: v for k, v in stub_identity.items() if k != "graph_sha256"},
             "Plan identity differs from the stub's (beyond graph_sha256)")
    _require(plan["routed_domains"] and all(
        dom["expert_kernel_id"] == stub["expert_pool"]["kernel_id"] and
        dom["quantization_id"] == stub["expert_pool"]["quantization_id"] and
        dom["layer_id"] in stub["layer_ids"] for dom in plan["routed_domains"]),
        "Plan routed domains differ from the stub's Expert pool")
    return shared


def adopt_dspark_package(m2_dir: Path, output: Path, plan: Mapping) -> dict:
    """Write ``output/model/`` (the loadable package) from M2's ``m2_dir`` and ``plan``.

    Idempotent: an existing adopted package must hold the same plan.json and root.
    Returns the adoption record (also written to ``output/adoption.json``).
    """
    m2_dir, output = Path(m2_dir).resolve(), Path(output).resolve()
    validation = validate_model_plan(plan)
    stub = _read_json(m2_dir / "plan-stub.json")
    shared = check_plan_adopts_stub(plan, stub)
    rank = stub["tp_rank"]
    owner = f"rank{rank}"
    m2_resident = _read_json(m2_dir / "resident" / "index.json")
    m2_expert = _read_json(m2_dir / "experts" / owner / "index.json")
    _require(m2_resident.get("plan_sha256") == _sha((m2_dir / "plan-stub.json").read_bytes()),
             "M2 resident index is not bound to its plan-stub.json")
    _require([v["view_id"] for v in m2_resident["views"]] == [v["view_id"] for v in stub["resident_operands"]],
             "M2 resident views differ from the stub")
    _require(m2_expert.get("owner") == owner and len(m2_expert.get("blocks", [])) == stub["expert_pool"]["blocks"],
             "M2 expert index differs from the stub's pool")

    package = output / "model"
    (package / "resident").mkdir(parents=True, exist_ok=True)
    (package / "experts" / owner).mkdir(parents=True, exist_ok=True)
    plan_bytes = (json.dumps(plan, allow_nan=False, indent=2, sort_keys=True) + "\n").encode()
    plan_path = package / "plan.json"
    if plan_path.exists():
        _require(plan_path.read_bytes() == plan_bytes, f"a different plan.json exists: {plan_path}")
    else:
        _write_json_atomic(plan_path, plan)
    plan_sha = _sha(plan_path.read_bytes())

    resident = dict(m2_resident)
    resident["plan_sha256"] = plan_sha
    resident["identity"] = dict(plan["identity"])
    resident_path = package / "resident" / "index.json"
    if resident_path.exists():
        _require(json.loads(resident_path.read_bytes()) == resident, f"a different resident index exists: {resident_path}")
    else:
        _write_json_atomic(resident_path, resident)
    _link_or_check(m2_dir / "resident" / "resident.pack", package / "resident" / "resident.pack")
    _link_or_check(m2_dir / "experts" / owner / "index.json", package / "experts" / owner / "index.json")
    _link_or_check(m2_dir / "experts" / owner / "experts.pack", package / "experts" / owner / "experts.pack")

    expert_index_bytes = (package / "experts" / owner / "index.json").read_bytes()
    root = {
        "schema_version": 1, "package_kind": MODEL_PACKAGE_KIND_V1, "compiler_id": COMPILER_ID,
        "identity": dict(plan["identity"]),
        "plan": {"relative_path": "plan.json", "index_sha256": plan_sha},
        "resident": {"relative_path": "resident/index.json", "index_sha256": _sha(resident_path.read_bytes())},
        "experts": [{"owner": owner, "relative_path": f"experts/{owner}/index.json",
                     "index_sha256": _sha(expert_index_bytes)}],
        "shared_operands": shared,
        "totals": {"resident_pack_bytes": resident["pack_bytes"], "expert_pack_bytes": m2_expert["pack_bytes"],
                   "expert_blocks": len(m2_expert["blocks"]), "expert_packages": 1},
    }
    root_path = package / "model.index.json"
    if root_path.exists():
        _require(json.loads(root_path.read_bytes()) == root, f"a different model.index.json exists: {root_path}")
    else:
        _write_json_atomic(root_path, root)
    verification = verify_model_package(package, payload_hashes=False)
    _require(verification.resident_views == len(resident["views"]) and
             verification.expert_block_count == len(m2_expert["blocks"]), "adopted package verification differs")
    record = {
        "schema_version": 1, "kind": ADOPTION_KIND, "tp_rank": rank, "m2_package": str(m2_dir),
        "plan_stub_sha256": m2_resident["plan_sha256"], "plan_sha256": plan_sha,
        "model_index_sha256": _sha(root_path.read_bytes()), "shared_operands": shared,
        "graph_sha256": plan["identity"]["graph_sha256"], "nodes": validation.node_count,
        "session_state_bytes": validation.session_state_bytes,
        "resident_pack_bytes": resident["pack_bytes"], "expert_pack_bytes": m2_expert["pack_bytes"],
        "expert_blocks": len(m2_expert["blocks"]),
    }
    _write_json_atomic(output / "adoption.json", record)
    return record


def dspark_activation_manifest(stage: Path, *, cuda_uma_ceiling_bytes: int,
                               demand_slots: int | None = None) -> dict:
    """The drafter's Activation: one session at the Plan's positions; one pool holding
    and prewarming every block (no Expert paging); io-uring at the pool's depth.
    ``demand_slots`` defaults to min(DEMAND_SLOTS, blocks)."""
    stage = Path(stage).resolve()
    package = stage / "model"
    root = _read_json(package / "model.index.json")
    plan = _read_json(package / "plan.json")
    expert = _read_json(package / root["experts"][0]["relative_path"])
    blocks = len(expert["blocks"])
    if demand_slots is None:
        demand_slots = min(DEMAND_SLOTS, blocks)
    _require(type(cuda_uma_ceiling_bytes) is int and cuda_uma_ceiling_bytes > 0, "cuda_uma_ceiling_bytes must be positive")
    _require(type(demand_slots) is int and 1 <= demand_slots <= blocks, "demand_slots must be in [1, blocks]")
    return {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1", "target": root["identity"],
        "model_package_dir": "model", "binding_receipt": "binding.json",
        "model_index_sha256": _sha((package / "model.index.json").read_bytes()),
        "limits": {"sessions": 1, "positions": plan["limits"]["max_positions"],
                   "cuda_uma_ceiling_bytes": cuda_uma_ceiling_bytes},
        "expert_pools": [{"pool_id": POOL_ID, "kernel_id": expert["kernel_id"],
                          "quantization_id": expert["quantization_id"], "slots": blocks,
                          "demand_slots": demand_slots, "prewarm_blocks": blocks}],
        "io": {"mode": "io-uring-direct", "queue_depth": blocks, "register_files": True,
               "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }


def bind_dspark_package(stage: Path, *, cuda_uma_ceiling_bytes: int, demand_slots: int | None = None) -> dict:
    """Write ``<stage>/binding.json`` (every file hashed) and ``<stage>/activation.json``."""
    stage = Path(stage).resolve()
    package = stage / "model"
    root_sha = _sha((package / "model.index.json").read_bytes())
    binding = stage / "binding.json"
    if not binding.exists():
        bind_model_package(package, binding, expected_model_index_sha256=root_sha)
    else:
        _require(json.loads(binding.read_bytes()).get("model_index_sha256") == root_sha,
                 "binding.json belongs to another package root")
    manifest = dspark_activation_manifest(stage, cuda_uma_ceiling_bytes=cuda_uma_ceiling_bytes,
                                          demand_slots=demand_slots)
    validate_model_activation(parse_model_activation_manifest(manifest, base=stage))
    activation = stage / "activation.json"
    if activation.exists():
        _require(json.loads(activation.read_bytes()) == manifest, "a different activation.json exists")
    else:
        _write_json_atomic(activation, manifest)
    return {"model_index_sha256": root_sha, "activation_sha256": _sha(activation.read_bytes()),
            "binding_sha256": _sha(binding.read_bytes())}

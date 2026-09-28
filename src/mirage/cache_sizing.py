"""Offline, startup-only sizing of existing v1 Activations; no Runtime changes.

The Package budget is a lower bound, not an exact UMA ledger. The caller must
reserve measured native/context/metadata overhead AND a safety margin, then
qualify actual allocations under the same external memory ceiling. Nothing
here authorizes hot-path allocation or reclaims slots from a live Runtime.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .activation import parse_activation_manifest, validate_activation_inputs
from .errors import MirageError
from .model_activation import (
    MODEL_PAGE_TABLE_ENTRY_BYTES_V1,
    _checked_product,
    _u64,
    parse_model_activation_manifest,
    validate_model_activation,
)
from .model_package import _read_json


def fit_slots(*, fixed_bytes: int, slot_bytes: int, minimum_slots: int,
              maximum_slots: int, ceiling_bytes: int, available_bytes: int,
              reserve_bytes: int) -> int:
    for value in (fixed_bytes, slot_bytes, minimum_slots, maximum_slots,
                  ceiling_bytes, available_bytes, reserve_bytes):
        if type(value) is not int or not 0 <= value < 1 << 64:
            raise MirageError("cache sizing requires non-negative uint64 integers")
    if not slot_bytes or not minimum_slots or not reserve_bytes:
        raise MirageError("slot size, minimum slots and native reserve must be positive")
    slots = min(maximum_slots, 32768,
                (min(ceiling_bytes, available_bytes) - fixed_bytes - reserve_bytes) // slot_bytes)
    if slots < minimum_slots:
        raise MirageError("available memory cannot fit the minimum demand plus native reserve")
    return slots


def probe_memory(*, system_reserve_bytes: int,
                 proc: Path = Path("/proc"), cgroup: Path = Path("/sys/fs/cgroup")) -> dict:
    """Linux MemAvailable and visible cgroup-v2 ancestor headroom, sampled cold.

    Host reserve is subtracted from host availability only. Cgroup and CUDA
    memory are not additional physical RAM. memory.high is respected as well
    as memory.max, to avoid selecting a size that immediately gets throttled.
    Run in the same cgroup/limits intended for the later native process.
    """
    if type(system_reserve_bytes) is not int or not 0 <= system_reserve_bytes < 1 << 64:
        raise MirageError("system reserve must be a non-negative uint64")
    rows = [row.split() for row in (proc / "meminfo").read_text().splitlines()
            if row.startswith("MemAvailable:")]
    if len(rows) != 1 or len(rows[0]) != 3 or rows[0][2] != "kB" or not rows[0][1].isdigit():
        raise MirageError("Linux MemAvailable is missing or malformed")
    host = int(rows[0][1]) * 1024
    members = [row[3:] for row in (proc / "self/cgroup").read_text().splitlines()
               if row.startswith("0::")]
    if len(members) != 1 or not (cgroup / "cgroup.controllers").is_file():
        raise MirageError("cache sizing requires visible cgroup v2")
    member = Path(members[0])
    if not member.is_absolute() or ".." in member.parts:
        raise MirageError("unsafe cgroup membership")
    directory = cgroup / str(member).lstrip("/")
    if not directory.is_dir() or not directory.resolve().is_relative_to(cgroup.resolve()):
        raise MirageError("cgroup membership is not visible under its mount")
    leaf = directory
    available = max(0, host - system_reserve_bytes)
    limits = []
    while True:
        files = [directory / name for name in ("memory.max", "memory.high", "memory.current")]
        present = [path.is_file() for path in files]
        # Only a walked-to host root can legitimately have no memory controller
        # files. An invisible leaf/ancestor is not evidence of an unlimited cgroup.
        if directory == cgroup and directory != leaf and not any(present):
            break
        if not all(present):
            raise MirageError("cgroup memory controller files are not fully visible")
        current = files[2].read_text().strip()
        if not current.isdigit():
            raise MirageError("malformed cgroup memory current")
        for name in ("memory.max", "memory.high"):
            path = directory / name
            raw = path.read_text().strip()
            if raw == "max":
                continue
            if not raw.isdigit():
                raise MirageError("malformed cgroup memory limit/current")
            headroom = max(0, int(raw) - int(current))
            available = min(available, headroom)
            limits.append({"path": str(path), "limit_bytes": int(raw),
                           "current_bytes": int(current), "headroom_bytes": headroom})
        if directory == cgroup:
            break
        directory = directory.parent
    return {"host_available_bytes": host, "system_reserve_bytes": system_reserve_bytes,
            "cgroup_limits": limits, "available_bytes": available}


def size_activation(path: Path, *, available_bytes: int, ceiling_bytes: int,
                    reserve_bytes: int) -> dict:
    """Return a fresh manifest and budget receipt; never edit the input/Package.

    Relative paths retain their original base. Mount the new manifest at the
    original logical location (or keep it in the same directory) before use.
    Native activation must still validate bindings and perform real admission.
    """
    original, value = _read_json(path, "cache sizing Activation")
    updated = copy.deepcopy(value)
    base = path.absolute().parent
    if value.get("runtime_abi") == "mirage-model-runtime-v1":
        manifest = parse_model_activation_manifest(value, base=base)
        valid = validate_model_activation(manifest)
        # ponytail: one pool is the deployed use case; reject multiple pools
        # until an actual workload requires a cross-pool allocation policy.
        if len(manifest.expert_pools) != 1:
            raise MirageError("cache sizing currently requires exactly one Expert pool")
        pool, contract = manifest.expert_pools[0], valid.package.expert_pools[0]
        fixed = valid.budget.minimum_cuda_uma_bytes - valid.budget.expert_arena_bytes
        per_slot = contract.arena_slot_bytes
        count = contract.expert_block_count
        minimum = max(contract.maximum_top_k, pool.demand_slots, pool.prewarm_blocks)
        ceiling = min(ceiling_bytes, manifest.limits.cuda_uma_ceiling_bytes)
        updated["limits"]["cuda_uma_ceiling_bytes"] = ceiling
        target = updated["expert_pools"][0]
        model_budget = valid.budget.to_dict()
    elif value.get("runtime_abi") == "mirage-package-runtime-v1":
        manifest = parse_activation_manifest(value, base=base)
        valid = validate_activation_inputs(manifest)
        count, per_slot = valid.expert_count, valid.arena_slot_bytes
        fixed = count * MODEL_PAGE_TABLE_ENTRY_BYTES_V1
        # Standalone Activation has no Plan Top-K contract. Preserve its
        # already admitted demand capacity rather than guessing a smaller one.
        minimum = max(manifest.arena.slots, manifest.arena.demand_slots, manifest.io.prewarm_blocks)
        # Conservatively include legacy per-slot workspace. Routed owners
        # do not allocate this term; their scratch is covered by the reserve.
        workspaces = []
        for package in manifest.packages:
            raw, index = _read_json(package.package_dir / "index.json", "Expert index")
            if hashlib.sha256(raw).hexdigest() != package.package_sha256:
                raise MirageError("Expert index identity changed during cache sizing")
            workspaces.append(index["workspace"])
        workspace = max(_checked_product(
            _u64(w.get("bytes_per_token"), "workspace.bytes_per_token"),
            _u64(w.get("max_tokens"), "workspace.max_tokens", positive=True),
            "workspace bytes",
        ) for w in workspaces)
        per_slot += workspace * manifest.arena.demand_slots
        ceiling, target, model_budget = ceiling_bytes, updated["arena"], None
    else:
        raise MirageError("unsupported cache sizing Runtime ABI")
    slots = fit_slots(fixed_bytes=fixed, slot_bytes=per_slot, minimum_slots=minimum,
                      maximum_slots=count, ceiling_bytes=ceiling,
                      available_bytes=available_bytes, reserve_bytes=reserve_bytes)
    target["slots"] = slots
    updated["io"]["queue_depth"] = slots
    # Reuse the complete existing validator after mutation; source identities,
    # integrity, demand concurrency, paths and prewarm policy are unchanged.
    if model_budget is not None:
        validate_model_activation(parse_model_activation_manifest(updated, base=base))
    else:
        validate_activation_inputs(parse_activation_manifest(updated, base=base))
    payload = (json.dumps(updated, indent=2, sort_keys=True) + "\n").encode()
    return {"kind": "mirage-offline-cache-sizing-v1", "activation": updated,
            "input_activation_sha256": hashlib.sha256(original).hexdigest(),
            "activation_sha256": hashlib.sha256(payload).hexdigest(),
            "activation_base": str(base), "actual_uma_qualified": False,
            "budget": {"slots": slots, "minimum_slots": minimum,
                       "catalog_experts": count, "fixed_lower_bound_bytes": fixed,
                       "slot_budget_bytes": per_slot, "native_and_safety_reserve_bytes": reserve_bytes,
                       "available_bytes": available_bytes, "ceiling_bytes": ceiling,
                       "planned_with_reserve_bytes": fixed + slots * per_slot + reserve_bytes,
                       "original_model_budget": model_budget}}

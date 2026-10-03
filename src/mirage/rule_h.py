"""Memory Rule H: static per-host budget and Expert Arena sizing (fail closed).

docs/plans/deepseek-v41-agent-design.md §3.2, rule H1:

    R + A + sum_slots S(max_positions) + K*C_ckpt + W + E + G + B_cuda
        <= MemTotal - F - X_ext

Every term except the Expert Arena ``A`` is a declared, activation-time
constant (H2: nothing is allocated later; H3: nothing grows with context).
F is the host floor the budget records (``os_floor_bytes``; builders write
:data:`OS_FLOOR_BYTES`, 8 GiB since 2026-10-01, the user's decision, with the
serving H4 guard refusing/cancelling/aborting at 8/6/4 GiB MemAvailable).
A Package builder writes the declared terms into a ``memory-budget`` document
bound to its Model Package; :func:`size_activation_rule_h` measures MemTotal,
derives ``A`` as whole slots and writes a NEW activation (inputs are never
edited).  Any missing, malformed or unaffordable term fails closed.

The native loader keeps its own peak-aware ledger (resident placement + Plan
buffers + workspace + Arena and ring + page table + factory allocations; a
mapped source released after placement is only an activation transient).  The
derived ``cuda_uma_ceiling_bytes`` is the H1 budget minus every steady term the
loader does not count, so the loader's check and H1 agree, and
``ceiling + F <= MemTotal`` always holds.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .errors import MirageError

MEMORY_BUDGET_KIND_V1 = "mirage-memory-budget-rule-h-v1"
# The one host floor of Memory Rule H (H1 sizing; the native loader's
# memory_floor_bytes and the H4 refuse limit use the same 8 GiB).
OS_FLOOR_BYTES = 8 * 1024**3
_U64_MAX = (1 << 64) - 1
_TERM_FIELDS = frozenset(
    ("name", "bytes", "source", "loader_ledger", "steady_state", "note")
)
_SOURCES = frozenset(("package", "plan", "declared", "measured"))
_ROOT_FIELDS = frozenset(
    (
        "schema_version",
        "kind",
        "model_index_sha256",
        "plan_sha256",
        "tp_rank",
        "slot_bytes",
        "minimum_slots",
        "maximum_slots",
        "stream_slots",
        "external_baseline_bytes",
        "os_floor_bytes",
        "terms",
    )
)
_MAX_QUEUE_DEPTH = 1 << 15


def _u64(value: object, label: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0) or value > _U64_MAX:
        raise MirageError(
            f"Rule H {label} must be a {'positive ' if positive else ''}uint64"
        )
    return value


def budget_term(
    name: str,
    size: int,
    *,
    source: str,
    loader_ledger: bool,
    steady_state: bool = True,
    note: str = "",
) -> dict[str, object]:
    """One H1 term. ``steady_state`` False marks an activation-only transient."""
    return {
        "name": name,
        "bytes": size,
        "source": source,
        "loader_ledger": loader_ledger,
        "steady_state": steady_state,
        "note": note,
    }


def validate_memory_budget(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or frozenset(value) != _ROOT_FIELDS:
        raise MirageError("Rule H memory budget fields differ")
    if value["schema_version"] != 1 or value["kind"] != MEMORY_BUDGET_KIND_V1:
        raise MirageError("unsupported Rule H memory budget schema/kind")
    for field in ("model_index_sha256", "plan_sha256"):
        digest = value[field]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(item not in "0123456789abcdef" for item in digest)
        ):
            raise MirageError(f"Rule H {field} must be a SHA-256")
    if type(value["tp_rank"]) is not int or value["tp_rank"] < 0:
        raise MirageError("Rule H tp_rank must be a non-negative integer")
    slot = _u64(value["slot_bytes"], "slot_bytes", positive=True)
    minimum = _u64(value["minimum_slots"], "minimum_slots", positive=True)
    maximum = _u64(value["maximum_slots"], "maximum_slots", positive=True)
    stream = _u64(value["stream_slots"], "stream_slots")
    _u64(value["external_baseline_bytes"], "external_baseline_bytes")
    _u64(value["os_floor_bytes"], "os_floor_bytes", positive=True)
    if minimum + stream > maximum or slot > _U64_MAX // maximum:
        raise MirageError("Rule H slot bounds are inconsistent")
    terms = value["terms"]
    if not isinstance(terms, list) or not terms:
        raise MirageError("Rule H memory budget has no terms")
    names = set()
    for term in terms:
        if not isinstance(term, dict) or frozenset(term) != _TERM_FIELDS:
            raise MirageError("Rule H term fields differ")
        name = term["name"]
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or name == "expert_streaming_ring"
        ):  # derived from stream_slots
            raise MirageError(
                f"Rule H term name is missing, repeated or reserved: {name!r}"
            )
        names.add(name)
        _u64(term["bytes"], f"term {name}")
        if (
            term["source"] not in _SOURCES
            or type(term["loader_ledger"]) is not bool
            or type(term["steady_state"]) is not bool
            or not isinstance(term["note"], str)
        ):
            raise MirageError(f"Rule H term {name} is malformed")
    return value


def read_mem_total(meminfo: Path = Path("/proc/meminfo")) -> int:
    rows = [
        row.split()
        for row in meminfo.read_text().splitlines()
        if row.startswith("MemTotal:")
    ]
    if (
        len(rows) != 1
        or len(rows[0]) != 3
        or rows[0][2] != "kB"
        or not rows[0][1].isdigit()
    ):
        raise MirageError("Linux MemTotal is missing or malformed")
    return int(rows[0][1]) * 1024


def derive_rule_h(
    budget: dict[str, object],
    *,
    mem_total_bytes: int,
    external_bytes: int | None = None,
) -> dict[str, object]:
    """Return the H1 derivation: whole Arena slots and the loader ceiling."""
    validate_memory_budget(budget)
    mem_total = _u64(mem_total_bytes, "MemTotal", positive=True)
    external = (
        budget["external_baseline_bytes"]
        if external_bytes is None
        else _u64(external_bytes, "external baseline")
    )
    slot = budget["slot_bytes"]
    # The streaming ring shares the Arena allocation (loader ledger, steady).
    terms = [
        *budget["terms"],
        budget_term(
            "expert_streaming_ring",
            budget["stream_slots"] * slot,
            source="declared",
            loader_ledger=True,
            note=f"{budget['stream_slots']} ring slots in the Expert Arena",
        ),
    ]
    steady = sum(term["bytes"] for term in terms if term["steady_state"])
    outside_loader = sum(
        term["bytes"]
        for term in terms
        if term["steady_state"] and not term["loader_ledger"]
    )
    floor = budget["os_floor_bytes"]
    available = mem_total - floor - external
    if available <= steady:
        raise MirageError(
            "Rule H: MemTotal - floor - X_ext cannot hold the fixed terms"
        )
    slots = min(
        budget["maximum_slots"] - budget["stream_slots"], (available - steady) // slot
    )
    if slots < budget["minimum_slots"]:
        raise MirageError(
            f"Rule H: only {slots} Expert slots fit; the declared floor is "
            f"{budget['minimum_slots']}"
        )
    arena = slots * slot
    # The loader is peak-aware (a released mapped source is an activation
    # transient) and also requires ceiling + floor <= MemTotal.
    ceiling = available - outside_loader
    return {
        "mem_total_bytes": mem_total,
        "os_floor_bytes": floor,
        "external_baseline_bytes": external,
        "available_bytes": available,
        "fixed_steady_state_bytes": steady,
        "expert_slots": slots,
        "stream_slots": budget["stream_slots"],
        "expert_arena_bytes": arena,
        "slot_bytes": slot,
        "headroom_bytes": available - steady - arena,
        "cuda_uma_ceiling_bytes": ceiling,
        "terms": [dict(term) for term in terms],
    }


def size_activation_rule_h(
    manifest: Path,
    budget_path: Path,
    *,
    mem_total_bytes: int | None = None,
    external_bytes: int | None = None,
) -> dict[str, object]:
    """Derive a fresh Rule-H activation next to ``manifest`` (never edits inputs)."""
    from .model_activation import (
        parse_model_activation_manifest,
        validate_model_activation,
    )
    from .model_package import _read_json

    original, value = _read_json(manifest, "Rule H Activation")
    budget_raw, budget = _read_json(budget_path, "Rule H memory budget")
    validate_memory_budget(budget)
    if value.get("runtime_abi") != "mirage-model-runtime-v1":
        raise MirageError("Rule H sizing requires a Model Runtime v1 Activation")
    if value.get("model_index_sha256") != budget["model_index_sha256"]:
        raise MirageError("Rule H memory budget belongs to another Model Package")
    pools = value.get("expert_pools")
    if not isinstance(pools, list) or len(pools) != 1:
        raise MirageError("Rule H sizing requires exactly one Expert pool")
    derived = derive_rule_h(
        budget,
        mem_total_bytes=read_mem_total()
        if mem_total_bytes is None
        else mem_total_bytes,
        external_bytes=external_bytes,
    )
    updated = copy.deepcopy(value)
    slots, stream = derived["expert_slots"], derived["stream_slots"]
    if slots + stream > _MAX_QUEUE_DEPTH:
        raise MirageError(
            "Rule H: one Arena demand wave exceeds the io_uring queue limit"
        )
    updated["expert_pools"][0]["slots"] = slots
    if stream:
        # Optional pool field of the Expert-store v2 Activation schema (V7).
        updated["expert_pools"][0]["stream_slots"] = stream
    updated["io"]["queue_depth"] = slots + stream
    updated["limits"]["cuda_uma_ceiling_bytes"] = derived["cuda_uma_ceiling_bytes"]
    base = manifest.absolute().parent
    parsed = parse_model_activation_manifest(updated, base=base)
    admitted = validate_model_activation(parsed)
    contract = admitted.package.expert_pools[0]
    if (
        contract.arena_slot_bytes != budget["slot_bytes"]
        or budget["maximum_slots"] > contract.expert_block_count
    ):
        raise MirageError(
            "Rule H memory budget slot facts differ from the Package pool"
        )
    _root_raw, root = _read_json(
        parsed.model_package_dir / "model.index.json", "root index"
    )
    if root.get("plan", {}).get("index_sha256") != budget["plan_sha256"]:
        raise MirageError("Rule H memory budget belongs to another Plan")
    ledger = admitted.budget.to_dict()
    payload = (json.dumps(updated, indent=2, sort_keys=True) + "\n").encode()
    return {
        "kind": "mirage-rule-h-sizing-v1",
        "activation": updated,
        "activation_payload": payload,
        "input_activation_sha256": hashlib.sha256(original).hexdigest(),
        "memory_budget_sha256": hashlib.sha256(budget_raw).hexdigest(),
        "activation_sha256": hashlib.sha256(payload).hexdigest(),
        "activation_base": str(base),
        "rule_h": derived,
        "loader_ledger": ledger,
    }

#!/usr/bin/env python3
"""Re-derive and check one TP4 rank stage's documents for a profile-only cascade (M5).

The deployed stage (``/home/mirage/tp4-deploy/rank<r>``: activation.json,
tp4-profile.json, memory-budget.json, control.json, mounts.json, binding.json,
model/) was derived by ``deepseek_v41_tp_profile.derive_tp4_rank_profile`` from the
``derivation_inputs`` the profile records. When the profile code changes (exp7:
``demand_slots`` 1 -> 41; M5: resident banks 4 -> 3, ``demand_slots`` 41 -> 44,
the ``dspark_drafter_reserve`` term; M12: that term re-pinned M5 -> M12 for the
drafter's own BF16 head quarter, docs/plans/deepseek-v41-dspark-m12-bf16-head.md; KV2:
the "checkpoints" term 8 + 4 x 2 -> 10 x 3 checkpoints, docs/plans/2026-10-28-kv-cache.md §5)
the stage is re-derived in place; this tool makes that cascade explicit and fail-closed:

    rederive_profile.py snapshot STAGE SNAPSHOT_DIR
        copy every stage document (never a payload) into SNAPSHOT_DIR; refuses to
        overwrite a snapshot that differs.
    rederive_profile.py derive STAGE SNAPSHOT_DIR [--mem-total N] [--target T]
        no Plan change (the stage's model/plan.json is the recorded one): re-derive
        tp4-profile.json and memory-budget.json from the recorded derivation_inputs
        with the current code and the M5 reserve, write them, then `check`.
        activation.json is NOT written here: build_package.py --phase tp4-bind
        writes it from the validated profile (remove the old one first).
    rederive_profile.py check STAGE SNAPSHOT_DIR [--mem-total N] [--target T]
        after a re-derive (this tool or build_package.py tp4-prepare /
        tp4-reseal-resident / tp4-assemble / tp4-bind for a Plan change such as
        M6): diff the snapshot's profile against the stage's, print every changed
        field, refuse any change outside the M5 (+ M6 Plan) allow-list, validate
        the profile's complete re-derivation, require memory-budget.json and
        activation.json to equal the profile's, and admit the stage with the
        Python mirror of the native TP group admission (the real target.json
        when given, else a target naming this stage).

Run inside the build container with PYTHONPATH=src (host paths; the stage is
written only by `derive`). Every output is one JSON document on stdout.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from mirage.adapters import deepseek_v41_tp4_admission as admission  # noqa: E402
from mirage.adapters import deepseek_v41_tp_profile as tp  # noqa: E402
from mirage.adapters.deepseek_v41_tp_profile import (  # noqa: E402
    DEMAND_SLOTS,
    RESIDENT_STATES,
    TP4_DSPARK_RESERVE_BYTES,
    TP4_DSPARK_RESERVE_BYTES_M5,
    derive_tp4_rank_profile,
    validate_tp4_rank_profile,
)
from mirage.errors import MirageError  # noqa: E402
from mirage.rule_h import read_mem_total  # noqa: E402

MAIN_HIDDEN_NODE = "main_hidden"
MAIN_HIDDEN_KERNEL = "deepseek_v41.main_hidden.tp4_local.v1"
MAIN_HIDDEN_BUFFER = "output.main_hidden"
# Budget terms the M5 re-budget moves (three banks; the drafter reserve); KV2 moves "checkpoints" only.
BANK_TERMS = ("runtime_state_bank", "runtime_state_bank_alignment", "checkpoints", "dspark_drafter_reserve")
# Profile paths that may differ between the snapshot and the re-derived stage.
ALLOWED = {
    "resident_states", "profile_sha256", "activation_sha256", "memory_budget_sha256", "rule_h", "totals",
    "activation.limits.cuda_uma_ceiling_bytes", "activation.expert_pools[0].demand_slots",
    "activation.model_index_sha256", "activation.target.graph_sha256",
    "memory_budget.plan_sha256", "memory_budget.model_index_sha256",
    *(f"memory_budget.terms[{name}].{field}" for name in BANK_TERMS for field in ("bytes", "note")),
    "derivation_inputs.plan", "derivation_inputs.plan_sha256", "derivation_inputs.model_index_sha256",
    "derivation_inputs.dspark_reserve_bytes",
}


def fail(reason: str) -> None:
    raise MirageError("rederive_profile: " + reason)


def require(ok: bool, reason: str) -> None:
    if not ok:
        fail(reason)


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def load(path: Path):
    return json.loads(Path(path).read_bytes())


def documents(stage: Path, rank: int) -> list[str]:
    """The stage's metadata documents (relative paths), never a payload."""
    names = ["activation.json", "tp4-profile.json", "memory-budget.json", "control.json", "mounts.json",
             "binding.json", "byte-audit.json", "model/plan.json", "model/model.index.json",
             "model/resident/index.json", f"model/experts/rank{rank}/index.json"]
    return [name for name in names if (stage / name).is_file() or name != "byte-audit.json"]


def flatten(value, prefix: str = "") -> dict[str, object]:
    """path -> leaf; budget/rule terms are keyed by name, lists otherwise by index."""
    out: dict[str, object] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if path.endswith(".terms") and isinstance(item, list) and all(isinstance(t, dict) and "name" in t for t in item):
                for term in item:
                    out.update(flatten(term, f"{path}[{term['name']}]"))
            else:
                out.update(flatten(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            out.update(flatten(item, f"{prefix}[{index}]"))
    else:
        out[prefix] = value
    return out


def plan_delta(old: dict, new: dict) -> dict:
    """The M6 Plan delta and nothing else: one appended main_hidden node, its
    output buffer and output entry, the three source buffers kept live for it,
    the identity's graph_sha256."""
    if old == new:
        return {"changed": False}
    require(set(old) == set(new), "Plan field set differs")
    for key in old:
        if key in ("identity", "nodes", "buffers", "outputs", "schema_version"):
            continue
        require(old[key] == new[key], f"Plan field differs outside the M6 export: {key}")
    # Schema 1 admits exactly the three head outputs as a closed object; the fourth
    # output needs the schema-2 named list (deepseek_v41_plan.py), same buffers, same order.
    require((old["schema_version"], new["schema_version"]) in ((1, 2), (2, 2)), "Plan schema_version differs beyond 1 -> 2")
    if old["schema_version"] == 1:
        old_outputs = [{"name": "final_hidden", "buffer_id": old["outputs"]["final_hidden_buffer"]},
                       {"name": "logits", "buffer_id": old["outputs"]["logits_buffer"]},
                       {"name": "greedy_token", "buffer_id": old["outputs"]["greedy_token_buffer"]}]
        require(set(old["outputs"]) == {"final_hidden_buffer", "logits_buffer", "greedy_token_buffer"},
                "schema-1 Plan outputs differ")
    else:
        old_outputs = old["outputs"]
    require({k: v for k, v in old["identity"].items() if k != "graph_sha256"} ==
            {k: v for k, v in new["identity"].items() if k != "graph_sha256"},
            "Plan identity differs beyond graph_sha256")
    require(len(new["nodes"]) == len(old["nodes"]) + 1 and new["nodes"][:-1] == old["nodes"] and
            new["nodes"][-1]["node_id"] == MAIN_HIDDEN_NODE and new["nodes"][-1]["kernel_id"] == MAIN_HIDDEN_KERNEL and
            new["nodes"][-1]["outputs"] == [MAIN_HIDDEN_BUFFER], "Plan nodes differ beyond the appended main_hidden node")
    old_buffers = {b["buffer_id"]: b for b in old["buffers"]}
    new_buffers = {b["buffer_id"]: b for b in new["buffers"]}
    require(set(new_buffers) == set(old_buffers) | {MAIN_HIDDEN_BUFFER} and MAIN_HIDDEN_BUFFER not in old_buffers,
            "Plan buffers differ beyond output.main_hidden")
    extended = []
    for buffer_id, before in old_buffers.items():
        after = new_buffers[buffer_id]
        if before != after:
            same_record = ({k: v for k, v in before.items() if k != "live_through"} ==
                           {k: v for k, v in after.items() if k != "live_through"})
            # Its liveness ends at the export node (a source), or at the Plan's end
            # (an output: the validator consumes outputs at len(nodes), one later).
            source = buffer_id in new["nodes"][-1]["inputs"] and after["live_through"] == len(new["nodes"]) - 1
            output = (before["storage"] == "output" and before["live_through"] == len(old["nodes"]) and
                      after["live_through"] == len(new["nodes"]))
            require(same_record and (source or output), f"Plan buffer differs beyond the export's liveness: {buffer_id}")
            if source:
                extended.append(buffer_id)
    require(new["outputs"] == old_outputs + [{"name": MAIN_HIDDEN_NODE, "buffer_id": MAIN_HIDDEN_BUFFER}],
            "Plan outputs differ beyond main_hidden")
    return {"changed": True, "appended_node": {"node_id": MAIN_HIDDEN_NODE, "ordinal": len(new["nodes"]) - 1,
                                               "kernel_id": MAIN_HIDDEN_KERNEL},
            "new_buffer": new_buffers[MAIN_HIDDEN_BUFFER], "liveness_extended": extended,
            "graph_sha256": [old["identity"]["graph_sha256"], new["identity"]["graph_sha256"]]}


def profile_delta(old: dict, new: dict) -> dict:
    """Every changed profile path; refuses paths outside ALLOWED and wrong M5 values."""
    flat_old, flat_new = flatten(old), flatten(new)
    changed = sorted(path for path in set(flat_old) | set(flat_new) if flat_old.get(path) != flat_new.get(path))
    unexpected = []
    for path in changed:
        head = path
        if path.startswith("rule_h.") or path.startswith("totals."):
            head = path.split(".")[0]
        elif path.startswith("derivation_inputs.plan."):
            head = "derivation_inputs.plan"
        if head not in ALLOWED:
            unexpected.append(path)
    require(not unexpected, "unexpected profile change: " + ", ".join(unexpected))
    require((old["resident_states"], new["resident_states"]) == (4, RESIDENT_STATES) or
            old["resident_states"] == new["resident_states"] == RESIDENT_STATES,
            f"resident_states must go 4 -> {RESIDENT_STATES}")
    slots = [old["activation"]["expert_pools"][0]["demand_slots"], new["activation"]["expert_pools"][0]["demand_slots"]]
    # 1: the first build's documents (pre-exp7, e.g. node-2's /home/mirage/tp4-pkg); 41: the deployed exp7 stages.
    require(slots[1] == DEMAND_SLOTS and slots[0] in (1, 41, DEMAND_SLOTS), f"demand_slots must go 1|41 -> {DEMAND_SLOTS}")
    # 0: pre-M5 stages; the M5 pin: the stages deployed by the M5 re-bind (M12 re-pins).
    reserve = [old["derivation_inputs"]["dspark_reserve_bytes"], new["derivation_inputs"]["dspark_reserve_bytes"]]
    require(reserve[1] == TP4_DSPARK_RESERVE_BYTES and
            reserve[0] in (0, TP4_DSPARK_RESERVE_BYTES_M5, TP4_DSPARK_RESERVE_BYTES),
            f"dspark_reserve_bytes must go 0|{TP4_DSPARK_RESERVE_BYTES_M5} -> {TP4_DSPARK_RESERVE_BYTES}")
    for key in ("mem_total_bytes", "resident_pack_bytes", "resident_device_copy"):
        require(old["derivation_inputs"][key] == new["derivation_inputs"][key], f"derivation input moved: {key}")
    terms = lambda profile: {t["name"]: t["bytes"] for t in profile["memory_budget"]["terms"]}  # noqa: E731
    old_terms, new_terms = terms(old), terms(new)
    rule = lambda profile, key: profile["rule_h"][key]  # noqa: E731
    return {
        "changed_paths": changed,
        "resident_states": [old["resident_states"], new["resident_states"]],
        "demand_slots": slots,
        "dspark_reserve_bytes": reserve,
        "terms": {name: [old_terms.get(name), new_terms.get(name)] for name in BANK_TERMS},
        "rule_h": {key: [rule(old, key), rule(new, key)] for key in
                   ("fixed_steady_state_bytes", "headroom_bytes", "cuda_uma_ceiling_bytes", "expert_slots")},
        "headroom_delta_bytes": rule(new, "headroom_bytes") - rule(old, "headroom_bytes"),
        "plan": plan_delta(old["derivation_inputs"]["plan"], new["derivation_inputs"]["plan"]),
        "profile_sha256": [old["profile_sha256"], new["profile_sha256"]],
        "activation_sha256": [old["activation_sha256"], new["activation_sha256"]],
    }


def synthetic_target(stage: Path, rank: int) -> dict:
    """A group target naming this stage in every rank slot (admission reads rank's)."""
    plan, control, profile = load(stage / "model/plan.json"), load(stage / "control.json"), load(stage / "tp4-profile.json")
    index = load(stage / "model" / f"experts/rank{rank}/index.json")
    digests = {"package": sha((stage / "model/model.index.json").read_bytes()),
               "activation": sha((stage / "activation.json").read_bytes()), "profile": profile["profile_sha256"]}
    return {"schema_version": 1, "kind": "mirage.v41.tp-group-target", "tp_world": 4,
            "architecture_profile": admission.ARCHITECTURE_PROFILE, "model_id": admission.MODEL_ID,
            "source_revision": admission.SOURCE_REVISION,
            "source_layout_sha256": plan["identity"]["source_layout_sha256"], "served_model": "deepseek-v4.1-flash",
            "build_plan_sha256": control["build_plan_sha256"], "kernel_id": admission.KERNEL_ID,
            "layout_id": admission.LAYOUT_ID, "layout_sha256": index["quantization"]["layout_sha256"],
            "quantization_id": admission.QUANTIZATION_ID, "target_sm": "sm_121", "code_arch": "sm_121a",
            "block_bytes": admission.SLOT_BYTES, "package_sha256": [digests["package"]] * 4,
            "activation_sha256": [digests["activation"]] * 4, "profile_sha256": [digests["profile"]] * 4,
            "release_build_id": "0" * 64}


def rank_of(stage: Path) -> int:
    profile = load(stage / "tp4-profile.json")
    rank = profile["tp_rank"]
    require(type(rank) is int and 0 <= rank < 4 and profile["kind"] == tp.PROFILE_KIND, "not a TP4 rank stage")
    return rank


def snapshot(stage: Path, target: Path) -> dict:
    rank = rank_of(stage)
    target.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in documents(stage, rank):
        source, destination = stage / name, target / name
        require(source.is_file(), f"stage is missing {name}")
        payload = source.read_bytes()
        if destination.exists():
            require(destination.read_bytes() == payload, f"snapshot differs from the stage: {name}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            require(destination.read_bytes() == payload, f"snapshot copy differs: {name}")
        copied[name] = sha(payload)
    return {"stage": str(stage), "snapshot": str(target), "rank": rank, "documents": copied}


def check(stage: Path, snapshot_dir: Path, *, target_path: Path | None, mem_total: int | None) -> dict:
    rank = rank_of(stage)
    old = load(snapshot_dir / "tp4-profile.json")
    new = load(stage / "tp4-profile.json")
    require(old["tp_rank"] == new["tp_rank"] == rank, "snapshot and stage are different ranks")
    validate_tp4_rank_profile(copy.deepcopy(new))
    delta = profile_delta(old, new)
    plan_payload = (stage / "model/plan.json").read_bytes()
    require(sha(plan_payload) == new["derivation_inputs"]["plan_sha256"] and
            json.loads(plan_payload) == new["derivation_inputs"]["plan"], "stage model/plan.json is not the profile's Plan")
    require(sha((stage / "model/model.index.json").read_bytes()) == new["derivation_inputs"]["model_index_sha256"],
            "stage model/model.index.json is not the profile's root")
    require(load(stage / "memory-budget.json") == new["memory_budget"], "memory-budget.json differs from the profile")
    activation_path = stage / "activation.json"
    report = {"rank": rank, "stage": str(stage), "snapshot": str(snapshot_dir), **delta}
    if activation_path.is_file():
        require(load(activation_path) == new["activation"], "activation.json differs from the profile")
        host_mem_total = read_mem_total() if mem_total is None else mem_total
        target = load(target_path) if target_path else synthetic_target(stage, rank)
        rule = admission.admit_tp4_rank_stage(stage, target, rank, host_mem_total)
        report["admission"] = {"target": str(target_path) if target_path else "synthetic (this stage)",
                               "host_mem_total": host_mem_total, "expert_slots": rule["expert_slots"],
                               "headroom_bytes": rule["headroom_bytes"],
                               "cuda_uma_ceiling_bytes": rule["cuda_uma_ceiling_bytes"],
                               "mem_available_floor_bytes": rule["mem_available_floor_bytes"]}
    else:
        report["admission"] = "skipped: no activation.json yet (build_package.py --phase tp4-bind writes it)"
    return report


def derive(stage: Path, snapshot_dir: Path, *, target_path: Path | None, mem_total: int | None) -> dict:
    rank = rank_of(stage)
    old = load(stage / "tp4-profile.json")
    inputs = old["derivation_inputs"]
    require(sha((stage / "model/plan.json").read_bytes()) == inputs["plan_sha256"] and
            sha((stage / "model/model.index.json").read_bytes()) == inputs["model_index_sha256"],
            "the stage's Plan or root differs from the recorded derivation inputs: this is a Plan change; "
            "use build_package.py tp4-prepare / tp4-reseal-resident / tp4-assemble / tp4-bind, then `check`")
    for name in ("tp4-profile.json", "memory-budget.json", "control.json", "model/plan.json", "model/model.index.json"):
        require((snapshot_dir / name).is_file() and (snapshot_dir / name).read_bytes() == (stage / name).read_bytes(),
                f"snapshot must hold the stage's current {name} (run `snapshot` first)")
    new = derive_tp4_rank_profile(tp_rank=rank, **{**inputs, "dspark_reserve_bytes": TP4_DSPARK_RESERVE_BYTES})
    profile_delta(old, new)  # refuse before writing
    require(not (stage / "activation.json").is_file(),
            "remove activation.json first (snapshotted); tp4-bind rewrites it from the new profile")
    (stage / "memory-budget.json").write_bytes(encoded(new["memory_budget"]))
    (stage / "tp4-profile.json").write_bytes(encoded(new))
    report = check(stage, snapshot_dir, target_path=target_path, mem_total=mem_total)
    report["written"] = ["memory-budget.json", "tp4-profile.json"]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("snapshot", "derive", "check"))
    parser.add_argument("stage", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--target", type=Path, help="the group target.json (default: a target naming this stage)")
    parser.add_argument("--mem-total", type=int, help="host MemTotal in bytes (default: /proc/meminfo)")
    args = parser.parse_args(argv)
    stage, snap = args.stage.resolve(), args.snapshot.resolve()
    try:
        if args.command == "snapshot":
            result = snapshot(stage, snap)
        elif args.command == "derive":
            result = derive(stage, snap, target_path=args.target, mem_total=args.mem_total)
        else:
            result = check(stage, snap, target_path=args.target, mem_total=args.mem_total)
    except MirageError as exc:
        print(json.dumps({"command": args.command, "stage": str(stage), "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps({"command": args.command, **result}, sort_keys=True, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Derive a TP4 layer-range rank stage from an existing full TP4 rank stage (plan A1).

    derive_layer_range_stage(parent, output, spec=Tp4StageSpec(2, 0, 0, 20), tp_rank=r)

``parent`` is a complete full-model TP4 rank stage (tp4-assemble/tp4-bind output,
optionally the 1017 overlay): control.json, model/{plan.json, model.index.json,
resident/, experts/rank<r>/index.json}, mounts.json, tp4-profile.json. The stage
written to ``output`` holds exactly the Plan, Resident views and Expert blocks of
the layer range, as BYTE COPIES of the parent's (no requantization, no re-cut):

* Expert pack: the format admits no partial reference into the parent pack (the
  Python ``verify_execution_package`` and the native ``package_catalog.cpp`` both
  require contiguous blocks ending at ``pack_bytes`` = the file size; only block 0
  may start late), so the range's blocks are copied into a new pack in the stage
  (positions rebased, every block record and SHA-256 otherwise unchanged). Each
  copied block is hashed and compared with its parent index record.
* Resident pack: the stage Plan's views in the parent's physical order, 4096-aligned
  with zero padding (the Resident Build layout); every view hashed against the parent
  record. The parent pack is read where it is (the overlay stages hold it in-stage).
* Engram (stage 0, rank 0): the parent's descriptors and its bind-mounts of the
  existing table shards (no copy).
* DSpark drafter (last stage, ``dspark=True``): the parent's ``dspark/`` package as
  plain file copies (new inodes); binding.json / activation.json are re-made by
  tp4-dspark-bind.

Never hard-links (a new link moves the ctime of the bound inode and stales its
bindings). The new packs are new inodes: tp4-bind hashes them (no prior binding).
``layer-range.json`` records the parent identity and every copied extent.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from ..errors import MirageError
from ..model_package import verify_model_package
from . import deepseek_v41_tp4_pipeline as pp

RECEIPT_KIND = "mirage.v41.tp4-layer-range-stage"
MOUNTS_KIND = "deepseek-v41-rank-package-mounts"
CONTROL_KIND = "deepseek-v41-tp4-rank-build-control"
OVERLAY_KIND = "mirage.v41.tp4-resident-overlay"
TRANSFORM = "tp4-layer-range-byte-subset-v1"
_CHUNK = 8 * 1024**2


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("TP4 layer range: " + reason)


def _encoded(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical(value) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _read(path: Path) -> bytes:
    _require(path.is_file() and not path.is_symlink(), f"missing or not a regular file: {path}")
    return path.read_bytes()


def _doc(path: Path) -> tuple[bytes, dict]:
    payload = _read(path)
    return payload, json.loads(payload)


def _put(path: Path, value) -> bytes:
    payload = _encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        view = memoryview(payload)
        while view:
            view = view[os.write(descriptor, view):]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return payload


def _drop(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def copy_extents(source: Path, destination: Path, extents: list[dict], *, total_bytes: int) -> str:
    """Write ``destination`` (new file, ``total_bytes``) from ``source`` byte ranges.

    ``extents`` are {parent_offset, offset, length, sha256} in destination order;
    gaps are zeros. Each extent's bytes must hash to its recorded sha256 (the
    parent index record). Returns the SHA-256 of the whole new file. The page
    cache is dropped behind both files (large copies stall GB10 starts).
    """
    partial = destination.with_name(destination.name + ".partial")
    _require(not destination.exists() and not partial.exists(), f"{destination} exists")
    digest = hashlib.sha256()
    src = os.open(source, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        size = os.fstat(src).st_size
        dst = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0), 0o644)
        try:
            cursor = 0

            def emit(payload: bytes) -> None:
                nonlocal cursor
                view = memoryview(payload)
                while view:
                    written = os.pwrite(dst, view, cursor)
                    _require(written > 0, f"short write to {partial}")
                    digest.update(view[:written])
                    view, cursor = view[written:], cursor + written

            for extent in extents:
                _require(extent["offset"] >= cursor, "extents overlap or are out of order")
                while cursor < extent["offset"]:
                    emit(bytes(min(_CHUNK, extent["offset"] - cursor)))
                _require(extent["parent_offset"] + extent["length"] <= size,
                         f"extent beyond the parent file {source}")
                piece, done = hashlib.sha256(), 0
                while done < extent["length"]:
                    payload = os.pread(src, min(_CHUNK, extent["length"] - done), extent["parent_offset"] + done)
                    _require(bool(payload), f"short read of {source}")
                    piece.update(payload)
                    emit(payload)
                    done += len(payload)
                _drop(src, extent["parent_offset"], extent["length"])
                _require(piece.hexdigest() == extent["sha256"],
                         f"parent bytes differ from their record at offset {extent['parent_offset']} of {source}")
            while cursor < total_bytes:
                emit(bytes(min(_CHUNK, total_bytes - cursor)))
            _require(cursor == total_bytes, "destination size differs")
            os.fsync(dst)
            _drop(dst, 0, total_bytes)
        finally:
            os.close(dst)
    finally:
        os.close(src)
    os.rename(partial, destination)
    return digest.hexdigest()


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _parent(parent: Path, tp_rank: int) -> dict:
    """Read and cross-check the full TP4 rank stage's documents (no payload reads)."""
    control_raw, control = _doc(parent / "control.json")
    _require(control.get("kind") == CONTROL_KIND and control.get("tp_world") == 4 and
             control.get("tp_rank") == tp_rank and "pipeline" not in control,
             f"{parent} is not a full TP4 stage of rank {tp_rank}")
    package = parent / "model"
    plan_raw, plan = _doc(package / "plan.json")
    root_raw, root = _doc(package / "model.index.json")
    resident_raw, resident = _doc(package / root["resident"]["relative_path"])
    owner = f"rank{tp_rank}"
    _require(len(root["experts"]) == 1 and root["experts"][0]["owner"] == owner, "parent Expert children differ")
    expert_raw, expert = _doc(package / root["experts"][0]["relative_path"])
    _require(control["model_plan_sha256"] == _sha(plan_raw) and
             root["plan"]["index_sha256"] == _sha(plan_raw) and
             root["resident"]["index_sha256"] == _sha(resident_raw) and
             root["experts"][0]["index_sha256"] == _sha(expert_raw) and
             resident["plan_sha256"] == _sha(plan_raw),
             "parent documents do not bind each other (control / plan / root / indexes)")
    # Only the parent profile's binding and its resident_device_copy are used; it is not
    # re-derived here (a live profile may predate the current ledger code: rederive_profile.py).
    profile = json.loads(_read(parent / "tp4-profile.json"))
    _require(profile["derivation_inputs"]["model_index_sha256"] == _sha(root_raw) and
             profile["tp_rank"] == tp_rank, "parent profile belongs to another root")
    mounts = json.loads(_read(parent / "mounts.json"))
    _require(mounts.get("kind") == MOUNTS_KIND and mounts.get("model_index_sha256") == _sha(root_raw),
             "parent mounts.json belongs to another root")
    overlay = parent / "overlay.json"
    return {"control": control, "control_raw": control_raw, "plan": plan, "plan_raw": plan_raw,
            "root": root, "root_raw": root_raw, "resident": resident, "resident_raw": resident_raw,
            "expert": expert, "expert_raw": expert_raw, "profile": profile, "mounts": mounts,
            "overlay": json.loads(_read(overlay)) if overlay.exists() else None}


def _mount_source(mounts: dict, target: str) -> Path | None:
    rows = [row for row in mounts["mounts"] if row["target"] == target]
    _require(len(rows) <= 1, f"duplicate mount {target}")
    return Path(rows[0]["source"]) if rows else None


def derive_layer_range_stage(parent: Path, output: Path, *, spec: pp.Tp4StageSpec, tp_rank: int,
                             expert_pack: Path | None = None, dspark: bool = False,
                             mem_total_bytes: int | None = None, co_tenant_bytes: int = 0,
                             resident_states: int = pp.RESIDENT_STATES,
                             stream_slots: int = pp.STREAM_SLOTS, dry_run: bool = False) -> dict:
    """Write the layer-range stage ``output`` (a new directory) from ``parent``.

    ``expert_pack`` is the parent's Expert pack on this host (default: the
    source of the parent's mounts.json entry, else the in-stage file).
    ``dry_run`` writes and copies nothing: it returns the stage's sizes, Rule H
    totals and ``footprint_bytes`` (the co-tenant charge for a sibling stage
    process on the same host).
    """
    parent, output = Path(parent).absolute(), Path(output).absolute()
    _require(spec.stages > 1, "P = 1 is the parent stage itself; nothing to derive")
    _require(dry_run or (output.parent.is_dir() and not output.exists()), "output must be a new directory")
    facts = _parent(parent, tp_rank)
    owner = f"rank{tp_rank}"
    plan = pp.derive_tp4_stage_plan(facts["plan"], spec=spec, tp_rank=tp_rank)
    if dspark:
        pp.validate_tp4_stage_ranges(pp._ranges_with(spec), plan=facts["plan"], dspark=True)
        _require(spec.last, "the DSpark drafter belongs to the last stage")
        _require((parent / "dspark" / "model" / "model.index.json").is_file(),
                 "parent has no adopted DSpark drafter package (dspark/model)")
    plan_raw = _encoded(plan)
    package = output / "model"

    # Resident: the stage operands in the parent's physical order.
    parent_resident = facts["resident"]
    wanted = {view["view_id"] for view in plan["resident_operands"]}
    alignment = parent_resident["alignment"]
    views, extents, cursor, data = [], [], 0, 0
    for view in parent_resident["views"]:
        if view["view_id"] not in wanted:
            continue
        offset = _align(cursor, max(alignment, view["alignment"]))
        views.append(dict(view, offset=offset))
        extents.append({"kind": "resident", "view_id": view["view_id"], "parent_offset": view["offset"],
                        "offset": offset, "length": view["length"], "sha256": view["sha256"]})
        cursor, data = offset + view["length"], data + view["length"]
    _require({v["view_id"] for v in views} == wanted, "parent Resident index lacks stage operands")
    resident_pack_bytes = _align(cursor, alignment)
    resident_rel = parent_resident["pack_relative_path"]
    parent_resident_dir = (parent / "model" / facts["root"]["resident"]["relative_path"]).parent

    # Experts: blocks of [layer_begin, layer_end), copied into a new pack.
    parent_expert = facts["expert"]
    slot = parent_expert["arena_slot_bytes"]
    experts_per_layer = len(parent_expert["blocks"]) // pp.LAYERS
    _require(experts_per_layer * pp.LAYERS == len(parent_expert["blocks"]) and parent_expert["pack_gap_bytes"] == 0 and
             [(b["layer_id"], b["expert_id"]) for b in parent_expert["blocks"]] ==
             [(i // experts_per_layer, i % experts_per_layer) for i in range(len(parent_expert["blocks"]))],
             "parent Expert index is not layer-major over 40 layers")
    selected = parent_expert["blocks"][spec.layer_begin * experts_per_layer:spec.layer_end * experts_per_layer]
    blocks, expert_extents = [], []
    for position, block in enumerate(selected):
        _require(block["stored_bytes"] == slot, "parent block size differs from the slot")
        blocks.append(dict(block, pack_offset=position * slot))
        expert_extents.append({"parent_offset": block["pack_offset"], "offset": position * slot,
                               "length": slot, "sha256": block["sha256"]})
    pack_bytes = len(blocks) * slot
    target = f"model/experts/{owner}/experts.pack"
    source = expert_pack or _mount_source(facts["mounts"], target) or parent / target
    _require(Path(source).is_file() and os.stat(source).st_size == parent_expert["pack_bytes"],
             f"parent Expert pack {source} is absent or has another size")
    profile_inputs = dict(
        plan=plan, tp_rank=tp_rank, plan_sha256=_sha(plan_raw), resident_pack_bytes=resident_pack_bytes,
        mem_total_bytes=mem_total_bytes, dspark=dspark, co_tenant_bytes=co_tenant_bytes,
        resident_states=resident_states, stream_slots=stream_slots,
        resident_device_copy=facts["profile"]["derivation_inputs"]["resident_device_copy"])
    if dry_run:
        # Rule H of the stage as it would be written (the root digest is not known yet).
        profile = pp.derive_tp4_stage_profile(model_index_sha256="0" * 64, **profile_inputs)
        return {"dry_run": True, "plan_sha256": _sha(plan_raw), "resident_pack_bytes": resident_pack_bytes,
                "expert_pack_bytes": pack_bytes, "expert_blocks": len(blocks), "expert_pack_source": str(source),
                "footprint_bytes": pp.tp4_stage_footprint_bytes(profile), "totals": profile["totals"]}
    _require(not output.exists(), "output must be a new directory")
    output.mkdir()
    (package / "resident").mkdir(parents=True)
    resident_sha = copy_extents(parent_resident_dir / resident_rel, package / "resident" / resident_rel,
                                extents, total_bytes=resident_pack_bytes)
    resident = dict(parent_resident, identity=plan["identity"], plan_sha256=_sha(plan_raw),
                    build_contract_sha256=_canonical({
                        "transform": TRANSFORM, "pipeline": spec.to_dict(), "tp_rank": tp_rank,
                        "parent_build_contract_sha256": parent_resident["build_contract_sha256"],
                        "parent_resident_index_sha256": _sha(facts["resident_raw"]),
                        "parent_pack_sha256": parent_resident["pack_sha256"]}),
                    pack_sha256=resident_sha, data_bytes=data, padding_bytes=resident_pack_bytes - data,
                    pack_bytes=resident_pack_bytes, views=views)
    (package / "experts" / owner).mkdir(parents=True)
    expert_sha = copy_extents(Path(source), package / "experts" / owner / "experts.pack", expert_extents,
                              total_bytes=pack_bytes)
    useful = sum(b["useful_bytes"] for b in blocks)
    expert = dict(parent_expert, blocks=blocks, pack_bytes=pack_bytes, pack_sha256=expert_sha,
                  data_bytes=useful, padding_bytes=pack_bytes - useful)

    plan_path = package / "plan.json"
    _put(plan_path, plan)
    resident_raw = _put(package / "resident" / "index.json", resident)
    expert_raw = _put(package / "experts" / owner / "index.json", expert)

    # Engram row stores: stage 0, rank 0 only (same descriptors, same mounted shards).
    root = facts["root"]
    artifacts, mounts = [], []
    if spec.first and tp_rank == 0:
        artifacts = list(root.get("artifacts", []))
        _require(len(artifacts) == 4, "parent rank 0 must hold both Engram tables")
        for artifact in artifacts:
            path = package / artifact["relative_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if artifact["role"] == "random-access-index":
                payload = _read(parent / "model" / artifact["relative_path"])
                _require(_sha(payload) == artifact["sha256"], "parent Engram descriptor differs")
                path.write_bytes(payload)
            else:
                mount = _mount_source(facts["mounts"], "model/" + artifact["relative_path"])
                _require(mount is not None, f"parent has no mount for {artifact['relative_path']}")
                os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644))  # placeholder
                mounts.append(next(r for r in facts["mounts"]["mounts"]
                                   if r["target"] == "model/" + artifact["relative_path"]))
    model_root = dict(root, identity=plan["identity"],
                      plan={"relative_path": "plan.json", "index_sha256": _sha(plan_raw)},
                      resident={"relative_path": "resident/index.json", "index_sha256": _sha(resident_raw)},
                      experts=[{"owner": owner, "relative_path": f"experts/{owner}/index.json",
                                "index_sha256": _sha(expert_raw)}],
                      totals={"resident_pack_bytes": resident_pack_bytes, "expert_pack_bytes": pack_bytes,
                              "expert_blocks": len(blocks), "expert_packages": 1})
    model_root.pop("artifacts", None)
    if artifacts:
        model_root["artifacts"] = artifacts
    root_sha = _sha(_put(package / "model.index.json", model_root))
    verification = verify_model_package(package, payload_hashes=False)
    _require(verification.expert_block_count == len(blocks), "stage package closure differs")
    _put(output / "mounts.json", {"schema_version": 1, "kind": MOUNTS_KIND,
                                  "model_index_sha256": root_sha, "mounts": mounts})
    control = dict(facts["control"], model_plan_sha256=_sha(plan_raw),
                   resident_views=len(views), pipeline=spec.to_dict())
    _put(output / "control.json", control)
    if facts["overlay"] is not None:
        receipt = facts["overlay"]
        _require(receipt.get("kind") == OVERLAY_KIND and receipt.get("tp_rank") == tp_rank and
                 receipt.get("resident_pack_sha256") == parent_resident["pack_sha256"],
                 "parent overlay receipt differs from its resident pack")
        offsets = {view["view_id"]: view["offset"] for view in views}
        changed = [dict(v, offset=offsets[v["view_id"]]) for v in receipt["changed_views"] if v["view_id"] in wanted]
        _put(output / "overlay.json", dict(
            receipt, resident_pack_sha256=resident_sha, changed_views=changed,
            changed_bytes=sum(v["bytes"] for v in changed),
            layer_range={"pipeline": spec.to_dict(), "parent_resident_pack_sha256": parent_resident["pack_sha256"],
                         "parent_overlay_sha256": _sha(_read(parent / "overlay.json"))}))
    profile = pp.derive_tp4_stage_profile(model_index_sha256=root_sha, **profile_inputs)
    _put(output / "memory-budget.json", profile["memory_budget"])
    _put(output / "tp4-profile.json", profile)
    copied_dspark = []
    if dspark:
        for path in sorted((parent / "dspark").rglob("*")):
            relative = path.relative_to(parent)
            _require(not path.is_symlink(), f"parent drafter tree has a symlink: {relative}")
            if path.is_dir() or (path.name in ("binding.json", "activation.json") and path.parent == parent / "dspark"):
                continue
            (output / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, output / relative)  # a new inode with the same bytes; never a link
            copied_dspark.append(str(relative))
    record = {
        "schema_version": 1, "kind": RECEIPT_KIND, "transform": TRANSFORM, "tp_rank": tp_rank,
        "pipeline": spec.to_dict(), "dspark": dspark,
        "parent": {"stage": str(parent), "control_sha256": _sha(facts["control_raw"]),
                   "model_index_sha256": _sha(facts["root_raw"]), "plan_sha256": _sha(facts["plan_raw"]),
                   "resident_index_sha256": _sha(facts["resident_raw"]),
                   "resident_pack_sha256": parent_resident["pack_sha256"],
                   "expert_index_sha256": _sha(facts["expert_raw"]),
                   "expert_pack_sha256": parent_expert["pack_sha256"], "expert_pack_source": str(source),
                   "profile_sha256": facts["profile"]["profile_sha256"]},
        "stage": {"model_index_sha256": root_sha, "plan_sha256": _sha(plan_raw),
                  "resident_pack_sha256": resident_sha, "resident_pack_bytes": resident_pack_bytes,
                  "expert_pack_sha256": expert_sha, "expert_pack_bytes": pack_bytes,
                  "expert_blocks": len(blocks), "profile_sha256": profile["profile_sha256"]},
        "resident_extents": extents,
        "expert_extents": {"parent_offset": selected[0]["pack_offset"], "offset": 0, "blocks": len(blocks),
                           "slot_bytes": slot, "first_block": [selected[0]["layer_id"], selected[0]["expert_id"]],
                           "last_block": [selected[-1]["layer_id"], selected[-1]["expert_id"]]},
        "dspark_files": copied_dspark,
        "payload_validation": "every copied Resident view and Expert block hashed against its parent index "
                              "record; both new packs hashed while written; no link, no requantization",
    }
    _put(output / "layer-range.json", record)
    return {"output": str(output), "model_index_sha256": root_sha, "plan_sha256": _sha(plan_raw),
            "resident_pack_bytes": resident_pack_bytes, "expert_pack_bytes": pack_bytes,
            "expert_blocks": len(blocks), "headroom_bytes": profile["totals"]["headroom_bytes"],
            "profile_sha256": profile["profile_sha256"]}

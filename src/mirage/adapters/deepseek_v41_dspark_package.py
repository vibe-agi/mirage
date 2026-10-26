"""The per-rank ``dspark`` package of the DeepSeek-V4.1-Flash-1017 drafter (TP4 rank r).

The drafter runs as a second Mirage model package and ModelRuntime per rank
(docs/plans/deepseek-v41-dspark-integration.md §1), cut from the checkpoint's
``mtp.*`` tensors (shards 44..46) with the target's TP4 conventions
(docs/plans/deepseek-v41-dspark-drafter.md §3, ``deepseek_v41_dspark._PLACEMENT``):

* **Routed experts** go through the target's own colsplit4 derivation
  (``deepseek_v41_tp4_experts.derive_tp4_expert_packages``): 3 stages x 128 experts
  = 384 blocks in the uniform 5,050,368-byte slot of
  ``deepseek_v41.fp4_routed_expert.colsplit4.v1`` (W1/W3 rows in whole 128-row
  tiles 5/5/4/4, W2 rows [1,280 r, +1,280); MXFP4 weights + UE8M0 scales, no
  requantization), with an ``index.json`` of the target's schema, so the target's
  kernel, Windows and Expert store serve them unchanged.
* **Everything else** is a Resident view in the target's Resident Package format
  (``mirage.resident_build`` / ``mirage.model_package.verify_resident_package``):
  a byte-exact copy of the official tensor (replicated) or of this rank's row /
  column quarter (the very ``tp4-rank{r}-rows|columns`` transforms of
  ``deepseek_v41_resident``), checkpoint dtype kept (``wo_a`` stays FP8 + UE8M0).
* **The LM head** (M12): the drafter's own copy of the target's vocab quarter of
  ``head.weight``, the checkpoint's BF16 rows ``[32,320 r, +32,320)`` (the
  ``tp4-rank{r}-rows`` transform, no widening: the target widens the same rows to FP32
  for its bit-exact head). It is the pack's LAST view, so the pack up to it is the
  pre-M12 pack byte for byte. The embedding stays the target's view (shared operand).

**Layer ids.** Drafter stage s is layer id ``geometry.target_layers + s`` (40, 41, 42
for the 1017 checkpoint): the ids the official model gives ``DSparkBlock`` and the
ids ``compress_ratios`` indexes, and they never collide with the target's 0..39.
Expert keys are ``(layer_id, expert_id 0..127)``; Resident view ids are
``resident.<checkpoint name>`` (replicated) and ``resident.<checkpoint name>.rank{r}``
(split), as the target's rank Plans name theirs.

**plan-stub.json** is the contract for the drafter Plan (module M3): its
``resident_operands`` are exactly the views of ``resident.pack`` in pack order, and
the Resident index's ``plan_sha256`` is the digest of that file. A Plan that lists
the same operands in the same order can adopt the pack by re-pointing the index;
any other operand list is a different package.

Pure Python: safetensors headers and preads only; tensor payloads are read once
each, page cache dropped behind. Everything fails closed with ``MirageError``.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

from ..errors import MirageError
from ..inspection import TensorRecord
from ..model import ExpertKey
from ..model_package import RESIDENT_PACKAGE_KIND_V1, verify_resident_package
from ..package import verify_execution_package
from ..resident_build import _canonical_sha256
from . import deepseek_v41_dspark as dspark
from . import deepseek_v41_tp4_experts as tx
from .deepseek_v41_nvfp4_colsplit import _write_json_atomic
from .deepseek_v41_resident import _SOURCE_DTYPES, _rank_columns, _rank_rows

STUB_KIND = "deepseek-v41-dspark-package-stub"
RESIDENT_COMPILER_ID = "mirage.deepseek_v41.dspark_rank_resident.v1"
GRAPH_VARIANT = "deepseek-v41-flash-1017-dspark-draft-tp4-rank{rank}"
ALIGNMENT = 4096
LAYOUT = tx.LAYOUT
EXPERT_ROLES = {role for role, *_ in tx.ROLES}   # w1.weight, w1.scale, w2.weight, ...
WORLD = 4
# D4 (H8): transform suffixes of the FP8 head quarter's two views (after tp4-rank{r}-rows-).
HEAD_FP8_VALUES = "fp8-e4m3-32x32"
HEAD_FP8_SCALES = "ue8m0-32x32"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("DeepSeek-V4.1 dspark package: " + message)


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def layer_id(geo: dspark.DsparkGeometry, stage: int) -> int:
    """The drafter stage's layer id (the official ``DSparkBlock`` layer id)."""
    _require(0 <= stage < geo.stages, "stage differs")
    return geo.target_layers + stage


# ---- source records -----------------------------------------------------------------------

def select_records(records: Iterable[TensorRecord], inv: dspark.DsparkInventory,
                   ) -> dict[str, TensorRecord]:
    """The inventory's owned tensors (``mtp.*`` + the drafter's head) out of ``records``
    (a header scan), checked against the inventory's dtype, shape, byte count and shard."""
    by_name = {record.name: record for record in records}
    out: dict[str, TensorRecord] = {}
    for tensor in inv.owned:
        record = by_name.get(tensor.name)
        _require(record is not None, f"source record is missing: {tensor.name}")
        _require(record.dtype == tensor.dtype and tuple(record.shape) == tensor.shape and
                 record.storage_bytes == tensor.bytes and record.shard == inv.shards[tensor.name],
                 f"source record differs from the inventory: {tensor.name}")
        out[tensor.name] = record
    return out


def tensor_records(checkpoint: Path, inv: dspark.DsparkInventory) -> dict[str, TensorRecord]:
    """Header-only scan of the drafter shards (and the head's shard): name -> record with
    the absolute payload offset (8 + header length + data_offsets[0]); never reads a payload."""
    root = Path(checkpoint)
    geo = inv.geometry
    experts = {t.name: (layer_id(geo, t.stage), t.expert_id) for t in inv.tensors
               if t.component == "routed_expert"}
    records: list[TensorRecord] = []
    for file in sorted(set(inv.shards[t.name] for t in inv.owned)):
        with (root / file).open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            _require(0 < length < 1 << 28, f"header length of {file} is implausible")
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        base = 8 + length
        for name, entry in header.items():
            begin, end = entry["data_offsets"]
            _require(0 <= begin <= end, f"data offsets of {name} are invalid")
            expert = experts.get(name)
            records.append(TensorRecord(
                name, file, base + begin, end - begin, entry["dtype"], tuple(entry["shape"]),
                "dspark", ExpertKey(*expert) if expert is not None else None))
    return select_records(records, inv)


# ---- routed experts -----------------------------------------------------------------------

@dataclass(frozen=True)
class _ExpertSource:
    role: str
    expert: ExpertKey
    tensor: TensorRecord


def expert_grid(inv: dspark.DsparkInventory, records: Mapping[str, TensorRecord]):
    """``{(layer_id, expert_id): {checkpoint role: record}}`` of the 3 x 128 drafter
    experts, in the form ``derive_tp4_expert_packages`` packs (stage-major, then
    expert id), checked against the official MXFP4 shapes."""
    sources = []
    for tensor in inv.tensors:
        if tensor.component != "routed_expert":
            continue
        role = tensor.name.rsplit(".", 2)[-2] + "." + tensor.name.rsplit(".", 1)[-1]
        _require(role in EXPERT_ROLES, f"unexpected expert tensor {tensor.name}")
        sources.append(_ExpertSource(role, ExpertKey(layer_id(inv.geometry, tensor.stage),
                                                     tensor.expert_id), records[tensor.name]))
    grid = tx.expert_tensor_grid(sources)
    expected = [(layer_id(inv.geometry, stage), expert)
                for stage in range(inv.geometry.stages) for expert in range(inv.geometry.experts)]
    _require(list(grid) == expected, "expert grid differs from stages x experts")
    return grid


def expert_pool(inv: dspark.DsparkInventory, rank: int) -> dict:
    """Static facts of the rank's Expert pool (for the Plan stub and the audit)."""
    blocks = inv.geometry.stages * inv.geometry.experts
    return {"kernel_id": LAYOUT.kernel_id, "layout_id": LAYOUT.layout_id,
            "quantization_id": LAYOUT.quantization_id, "owner": f"rank{rank}",
            "layer_ids": [layer_id(inv.geometry, s) for s in range(inv.geometry.stages)],
            "experts_per_layer": inv.geometry.experts, "blocks": blocks,
            "slot_bytes": LAYOUT.slot_bytes, "useful_bytes": LAYOUT.useful_bytes(rank),
            "pack_bytes": blocks * LAYOUT.slot_bytes, "data_bytes": blocks * LAYOUT.useful_bytes(rank),
            "relative_path": f"experts/rank{rank}/index.json"}


# ---- resident views -----------------------------------------------------------------------

@dataclass(frozen=True)
class ResidentView:
    """One Resident operand of the drafter Plan and how it is cut from its tensor."""

    view_id: str
    name: str              # checkpoint tensor
    stage: int | None      # None: the shared head.weight
    component: str
    transform: str         # identity | tp4-rank{r}-rows | tp4-rank{r}-columns
    dtype: str             # Mirage dtype name (bf16, fp32, fp8_e4m3, uint8)
    element_bytes: int
    shape: tuple[int, ...]
    source_shape: tuple[int, ...]

    @property
    def bytes(self) -> int:
        size = self.element_bytes
        for dim in self.shape:
            size *= dim
        return size

    def operand(self) -> dict:
        strides, stride = [], 1
        for dim in reversed(self.shape):
            strides.append(stride)
            stride *= dim
        return {"view_id": self.view_id, "dtype": self.dtype, "element_bytes": self.element_bytes,
                "shape": list(self.shape), "element_strides": strides[::-1], "bytes": self.bytes}


def resident_views(inv: dspark.DsparkInventory, rank: int, world: int = WORLD,
                   ) -> tuple[ResidentView, ...]:
    """Rank's Resident views in ``inv.owned`` (= pack) order: every drafter tensor that is
    not a routed expert and not excluded, with the placement's rank transform, then the
    drafter's head quarter (M12)."""
    _require(world == WORLD and 0 <= rank < world, "rank differs")
    views = []
    shards = {shard.name: shard for shard in dspark.rank_layout(inv, world, rank)}
    for tensor in inv.owned:
        shard = shards[tensor.name]
        if tensor.component == "routed_expert" or shard.placement == "excluded":
            continue
        _require(shard.placement in ("replicated", "rows", "columns"),
                 f"resident placement differs: {tensor.name} {shard.placement}")
        dtype = _SOURCE_DTYPES.get(tensor.dtype)
        _require(dtype is not None, f"resident dtype differs: {tensor.name} {tensor.dtype}")
        if shard.placement == "replicated":
            view_id, transform = "resident." + tensor.name, "identity"
        else:
            view_id = f"resident.{tensor.name}.rank{rank}"
            transform = f"tp{world}-rank{rank}-{shard.placement}"
        views.append(ResidentView(view_id, tensor.name, tensor.stage, tensor.component, transform,
                                  dtype, dspark.ELEMENT_BYTES[tensor.dtype], shard.shape,
                                  tensor.shape))
        _require(views[-1].bytes == shard.bytes, f"view bytes differ: {tensor.name}")
        if tensor.component == "target_head" and inv.head_numerics == "fp8":
            # D4 (H8): the BF16 quarter above stays (the target's decode and span heads read it:
            # D2 shared head, V1), and the drafter's own head gets the same rows as E4M3 values
            # and UE8M0 32 x 32 block scales (deepseek_v41_dspark_head_fp8), appended after it so
            # the pack up to them is the M12 pack byte for byte.
            _require(shard.placement == "rows" and tensor.dtype == "BF16", "FP8 head source differs")
            rows, cols = shard.shape
            views.append(ResidentView(f"resident.head.fp8.rank{rank}", tensor.name, tensor.stage,
                                      tensor.component, f"tp{world}-rank{rank}-rows-{HEAD_FP8_VALUES}",
                                      "fp8_e4m3", 1, (rows, cols), tensor.shape))
            views.append(ResidentView(f"resident.head.scale.rank{rank}", tensor.name, tensor.stage,
                                      tensor.component, f"tp{world}-rank{rank}-rows-{HEAD_FP8_SCALES}",
                                      "uint8", 1, (rows // dspark.FP8_BLOCK, cols // dspark.FP8_BLOCK),
                                      tensor.shape))
            _require(views[-1].bytes + views[-2].bytes ==
                     dspark.head_quarter_bytes(inv.geometry, world, "fp8"), "FP8 head view bytes differ")
    return tuple(views)


def cut_resident_view(view: ResidentView, payload: bytes, rank: int, world: int = WORLD) -> bytes:
    """The view's bytes out of its whole official tensor (the target's transforms)."""
    fp8_head = view.transform in (f"tp{world}-rank{rank}-rows-{HEAD_FP8_VALUES}",
                                  f"tp{world}-rank{rank}-rows-{HEAD_FP8_SCALES}")
    source_bytes = 2 if fp8_head else view.element_bytes  # D4: the FP8 head views come from BF16 rows
    for dim in view.source_shape:
        source_bytes *= dim
    _require(len(payload) == source_bytes, f"source payload differs: {view.name}")
    if view.transform == "identity":
        out = bytes(payload)
    elif view.transform == f"tp{world}-rank{rank}-rows":
        out = _rank_rows(payload, rank, world)
    elif view.transform == f"tp{world}-rank{rank}-columns":
        out = _rank_columns(payload, view.source_shape, rank, world)
    elif view.transform in (f"tp{world}-rank{rank}-rows-{HEAD_FP8_VALUES}",
                            f"tp{world}-rank{rank}-rows-{HEAD_FP8_SCALES}"):
        from . import deepseek_v41_dspark_head_fp8 as head_fp8
        rows = view.source_shape[0] // world
        values, scales = head_fp8.quantize_head_rows(_rank_rows(payload, rank, world), rows,
                                                     view.source_shape[1])
        out = values if view.transform.endswith(HEAD_FP8_VALUES) else scales
    else:
        raise MirageError(f"DeepSeek-V4.1 dspark package: transform differs: {view.transform}")
    _require(len(out) == view.bytes, f"cut bytes differ: {view.view_id}")
    return out


def _resident_contract(identity: Mapping, plan_sha256: str, transform_contract: Mapping,
                       views: tuple[ResidentView, ...], records: Mapping[str, TensorRecord]) -> str:
    """This package's build-contract digest: the Plan, the transforms and the exact
    source ranges (the generic Resident Build binds the same facts)."""
    return _canonical_sha256({
        "schema_version": 1, "compiler_id": RESIDENT_COMPILER_ID, "alignment": ALIGNMENT,
        "identity": dict(identity), "plan_sha256": plan_sha256,
        "transform_contract": dict(transform_contract),
        "views": [{"view_id": v.view_id, "transform": v.transform,
                   "source": {"name": v.name, "shard": records[v.name].shard,
                              "offset": records[v.name].offset,
                              "length": records[v.name].storage_bytes}} for v in views]})


def write_resident_package(root: Path, records: Mapping[str, TensorRecord],
                           views: tuple[ResidentView, ...], output: Path, *, rank: int,
                           identity: Mapping, plan_sha256: str, transform_contract: Mapping,
                           progress: Callable[[dict], None] | None = None) -> dict:
    """Write ``output/{resident.pack,index.json}`` in the target's Resident Package
    format and verify it with the target's verifier. Each view is its tensor's
    byte-exact cut, 4 KiB aligned, in ``views`` order; a view's source is the whole
    official tensor (name, shard, offset, length, sha256), as the Resident Build
    records it. A finished package is verified and returned, never rewritten."""
    _require(bool(views), "no resident views")
    root, output = Path(root).resolve(), Path(output).expanduser().resolve()
    contract_sha256 = _resident_contract(identity, plan_sha256, transform_contract, views, records)
    output.mkdir(parents=True, exist_ok=True)
    index_path, pack_path, partial = output / "index.json", output / "resident.pack", \
        output / "resident.pack.partial"
    if index_path.exists():
        existing = json.loads(index_path.read_bytes())
        _require(existing.get("identity") == dict(identity) and
                 existing.get("plan_sha256") == plan_sha256 and
                 existing.get("build_contract_sha256") == contract_sha256 and
                 [v.get("view_id") for v in existing.get("views", [])] == [v.view_id for v in views],
                 f"a different resident package exists: {output}")
        verification = verify_resident_package(output)
        _require(verification.pack_sha256 == existing["pack_sha256"], "existing resident pack differs")
        return existing
    _require(not pack_path.exists(), f"unowned resident pack: {pack_path}")
    reader = tx._ShardReader(root)
    digest = hashlib.sha256()
    package_views: list[dict] = []
    pack_bytes = data_bytes = 0
    try:
        with partial.open("wb") as stream:
            for position, view in enumerate(views):
                record = records[view.name]
                payload = reader.read(record)
                source = {"name": record.name, "shard": record.shard, "offset": record.offset,
                          "length": record.storage_bytes, "sha256": _sha(payload)}
                cut = cut_resident_view(view, payload, rank)
                trailing = (-len(cut)) % ALIGNMENT
                stream.write(cut)
                digest.update(cut)
                if trailing:
                    zeros = bytes(trailing)
                    stream.write(zeros)
                    digest.update(zeros)
                operand = view.operand()
                package_views.append({
                    "view_id": operand["view_id"], "offset": pack_bytes, "length": len(cut),
                    "dtype": operand["dtype"], "element_bytes": operand["element_bytes"],
                    "shape": operand["shape"], "element_strides": operand["element_strides"],
                    "alignment": ALIGNMENT, "sha256": _sha(cut), "sources": [source],
                    "source_set_sha256": _canonical_sha256([source])})
                pack_bytes += len(cut) + trailing
                data_bytes += len(cut)
                if progress is not None:
                    progress({"resident_views_done": position + 1, "resident_views": len(views)})
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        reader.close()
    partial.replace(pack_path)
    index = {
        "schema_version": 1, "package_kind": RESIDENT_PACKAGE_KIND_V1,
        "compiler_id": RESIDENT_COMPILER_ID, "identity": dict(identity), "plan_sha256": plan_sha256,
        "build_contract_sha256": contract_sha256, "pack_relative_path": "resident.pack",
        "pack_sha256": digest.hexdigest(), "alignment": ALIGNMENT, "data_bytes": data_bytes,
        "padding_bytes": pack_bytes - data_bytes, "pack_bytes": pack_bytes, "views": package_views,
    }
    _write_json_atomic(index_path, index)
    verification = verify_resident_package(output)
    _require(verification.pack_sha256 == index["pack_sha256"] and
             verification.verified_views == len(views), "published resident package differs")
    return index


# ---- Plan stub, audit, orchestration -------------------------------------------------------

def plan_identity(identity: Mapping, rank: int, *, tokenizer_sha256: str, graph: Mapping) -> dict:
    """The 12-field Model Package identity of the drafter's rank Plan (the target's
    values; its own graph variant so it is never mistaken for a target rank Plan)."""
    return {"model_id": identity["model_id"], "revision": identity["revision"],
            "source_layout_sha256": identity["source_layout_sha256"],
            "graph_sha256": _canonical_sha256(dict(graph)),
            "graph_variant": GRAPH_VARIANT.format(rank=rank), "target_sm": "sm_121",
            "kernel_plugin_abi": 1, "checkpoint_storage_dtype": "fp8-fp4-mixed",
            "compute_dtype": "bf16", "accumulation_dtype": "fp32", "router_scoring_dtype": "fp32",
            "tokenizer_sha256": tokenizer_sha256}


def shared_target_views(inv: dspark.DsparkInventory, rank: int) -> list[str]:
    """The target views the drafter Plan borrows (placement ``target``): since M12 only the
    embedding quarter; the head quarter is the drafter's own view."""
    return [f"resident.{t.name}.rank{rank}" for t in inv.shared if dspark.placement(t) == "target"]


def plan_stub(inv: dspark.DsparkInventory, rank: int, *, identity: Mapping, tokenizer_sha256: str,
              views: tuple[ResidentView, ...] | None = None) -> dict:
    """The drafter Plan's operand contract: Resident operands in pack order, the Expert
    pool, the target views it shares, and the layer-id convention."""
    geo = inv.geometry
    views = resident_views(inv, rank) if views is None else views
    graph = {"kind": STUB_KIND, "tp_world": WORLD, "tp_rank": rank,
             "layer_ids": [layer_id(geo, s) for s in range(geo.stages)],
             "resident_operands": [v.operand() for v in views], "expert_pool": expert_pool(inv, rank)}
    return {
        "schema_version": 1, "kind": STUB_KIND,
        "identity": plan_identity(identity, rank, tokenizer_sha256=tokenizer_sha256, graph=graph),
        "config_sha256": identity["config_sha256"], **graph,
        "resident": {"relative_path": "resident/index.json", "compiler_id": RESIDENT_COMPILER_ID,
                     "alignment": ALIGNMENT, "transforms": sorted({v.transform for v in views})},
        "shared_target_views": shared_target_views(inv, rank),
        "geometry": {"stages": geo.stages, "experts": geo.experts, "topk": geo.topk,
                     "block_size": geo.block_size, "window": geo.window, "noise_token_id": geo.noise_token_id,
                     "hidden_sources": list(geo.hidden_sources), "markov_rank": geo.markov_rank},
    }


def byte_audit(inv: dspark.DsparkInventory, rank: int, resident_index: Mapping,
               expert_index: Mapping) -> dict:
    """Per-component bytes of the written package against ``rank_bytes`` (useful expert
    bytes, as the inventory counts them); unequal totals fail closed."""
    expected = dspark.rank_bytes(inv, WORLD)[rank]
    component = {v.view_id: v.component for v in resident_views(inv, rank)}
    by: dict[str, int] = {}
    for view in resident_index["views"]:
        _require(view["view_id"] in component, f"unexpected resident view {view['view_id']}")
        by[component[view["view_id"]]] = by.get(component[view["view_id"]], 0) + view["length"]
    pool = expert_pool(inv, rank)
    blocks = expert_index["blocks"]
    _require([(b["layer_id"], b["expert_id"]) for b in blocks] ==
             [(layer, e) for layer in pool["layer_ids"] for e in range(pool["experts_per_layer"])] and
             expert_index["arena_slot_bytes"] == pool["slot_bytes"] and
             expert_index["kernel_id"] == pool["kernel_id"] and
             all(b["useful_bytes"] == pool["useful_bytes"] for b in blocks) and
             expert_index["data_bytes"] == pool["data_bytes"], "expert index differs from the pool")
    by["routed_expert"] = expert_index["data_bytes"]
    total = sum(by.values())
    _require(by == expected["by_component"] and total == expected["bytes"],
             f"rank {rank} bytes differ from the inventory: {total} != {expected['bytes']}")
    return {"schema_version": 1, "kind": "deepseek-v41-dspark-byte-audit", "tp_rank": rank,
            "bytes": total, "by_component": by, "resident_data_bytes": resident_index["data_bytes"],
            "resident_pack_bytes": resident_index["pack_bytes"],
            "expert_data_bytes": expert_index["data_bytes"], "expert_pack_bytes": expert_index["pack_bytes"],
            "expert_blocks": len(blocks), "inventory_bytes": expected["bytes"], "matches_inventory": True}


def build_dspark_package(source: Path, output: Path, rank: int, *, inv: dspark.DsparkInventory,
                         records: Mapping[str, TensorRecord], identity: Mapping, shard_receipt: Mapping,
                         workspace_bytes: int, tokenizer_sha256: str, workers: int = 8,
                         direct_io: bool = True, progress: Callable[[dict], None] | None = None) -> dict:
    """Write rank r's ``dspark`` package under ``output``::

        plan-stub.json             the Plan operand contract (M3)
        resident/{index.json,resident.pack}
        experts/rank{r}/{index.json,experts.pack}
        byte-audit.json

    ``identity`` carries model_id, revision, source_layout_sha256, source_manifest_sha256
    and config_sha256 (the Expert index identity); ``shard_receipt`` is the official
    shard verification (``verify_official_shards``) covering the drafter shards.
    Finished parts are verified and kept; the run is resumable at the expert pack.
    """
    _require(set(identity) >= set(tx._IDENTITY_FIELDS), "package identity is incomplete")
    _require(0 <= rank < WORLD, "rank differs")
    source, output = Path(source).resolve(), Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    views = resident_views(inv, rank)
    shards = sorted({records[t.name].shard for t in inv.owned})
    tx.check_shard_receipt(source, shard_receipt, shards)

    stub = plan_stub(inv, rank, identity=identity, tokenizer_sha256=tokenizer_sha256, views=views)
    stub_path = output / "plan-stub.json"
    if stub_path.exists():
        _require(json.loads(stub_path.read_bytes()) == stub, f"a different plan stub exists: {stub_path}")
    else:
        _write_json_atomic(stub_path, stub)
    plan_sha256 = _sha(stub_path.read_bytes())

    expert_dir = output / "experts" / f"rank{rank}"
    if (expert_dir / "index.json").exists():
        expert_index = json.loads((expert_dir / "index.json").read_bytes())
        verify_execution_package(expert_dir)
    else:
        grid = expert_grid(inv, records)
        expert_index = tx.derive_tp4_expert_packages(
            source, grid, {rank: expert_dir}, shard_receipt=shard_receipt,
            identity={k: identity[k] for k in tx._IDENTITY_FIELDS}, workspace_bytes=workspace_bytes,
            workers=workers, direct_io=direct_io, progress=progress)[rank]
    resident_index = write_resident_package(
        source, records, views, output / "resident", rank=rank, identity=stub["identity"],
        plan_sha256=plan_sha256,
        transform_contract={"source_layout_sha256": identity["source_layout_sha256"],
                            "config_sha256": identity["config_sha256"],
                            "transform": f"official-tp4-rank{rank}-dspark-v1",
                            "shard_receipt_sha256": _sha(json.dumps(shard_receipt, sort_keys=True).encode())},
        progress=progress)
    tx.check_shard_receipt(source, shard_receipt, shards)
    audit = byte_audit(inv, rank, resident_index, expert_index)
    _write_json_atomic(output / "byte-audit.json", audit)
    return {"output": str(output), "tp_rank": rank, "plan_stub_sha256": plan_sha256,
            "resident_index_sha256": _sha((output / "resident/index.json").read_bytes()),
            "resident_views": len(resident_index["views"]), "resident_pack_bytes": resident_index["pack_bytes"],
            "expert_index_sha256": _sha((expert_dir / "index.json").read_bytes()),
            "expert_blocks": len(expert_index["blocks"]), "expert_pack_bytes": expert_index["pack_bytes"],
            "bytes": audit["bytes"], "layer_ids": stub["layer_ids"]}

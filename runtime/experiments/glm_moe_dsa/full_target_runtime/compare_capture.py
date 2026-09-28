"""OFFLINE receipt-bound full-Target readback comparison; no CUDA or tolerance.

Main authenticates the producer/source/binary/Package and supplies independent
reference receipt anchors. This module compares bytes and recorded capture
ledgers; it cannot prove that those recorded calls actually ran. It never writes
an acceptance file. Inputs must be frozen single-writer experiment directories.
"""
from __future__ import annotations

from pathlib import Path
import re
import struct

from full_generation_reference import capture as frozen
from full_generation_reference import resume
from full_target_build.coordinator import derive_full_plan
import sequence_reference


PLAN_SHA256 = "f045aa815ddbaeaec2570ae59371eb140808f9738d0107f7a6cc8d4193ffd9d7"
PROFILE_SHA256 = "c5aac5895b146506c72240ea8a467a283fdd7be98a062806ecd370ff5a82a9d1"
FRAME_BYTES = 11_689_320
_REPO = Path(__file__).resolve().parents[4]
_LAYOUT_SCOPE = "actual native ports; complete layer states, Router IDs, caches and tail; no reference inputs"


def _require(condition, label):
    if not condition:
        raise ValueError("capture comparison: " + label)


def _same(actual, expected, label):
    _require(frozen.encoded(actual) == frozen.encoded(expected), label + " differs")


def _keys(value, keys, label):
    _require(type(value) is dict and set(value) == set(keys), label + " fields differ")


def _directory(root, frames):
    _require(".." not in root.parts and not any(p.is_symlink() for p in (root,*root.parents)),
             "capture directory symlink/traversal rejected")
    expected = {"layout.json"} | {f"frame-{i:06d}.{suffix}" for i in range(frames) for suffix in ("json","bin")}
    _same(sorted(p.name for p in root.iterdir()), sorted(expected), "complete capture directory")


def _digest(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "explicit lowercase SHA256 required")


def _uint(value, label, maximum=(1 << 64)-1, minimum=0):
    _require(type(value) is int and minimum <= value <= maximum, label + " is not a bounded integer")
    return value


def _owner_dispatch(mode):
    _require(type(mode) is str and mode in ("local_plugin", "owner_dispatch"),
             "routed_observation must be local_plugin or owner_dispatch")
    return mode == "owner_dispatch"


class ComparisonMismatch(ValueError):
    def __init__(self, ordinal, position, role, layer, offset, wire, expected, actual, summary):
        self._difference = frozen.encoded({"ordinal":ordinal, "position":position, "layer":layer,
            "role":role, "byte_offset":offset, "wire_offset":wire,
            "expected":expected, "actual":actual})
        self._summary = frozen.encoded(summary)
        super().__init__(f"frame={ordinal} position={position} layer={layer} role={role} "
                         f"byte_offset={offset} expected={expected} actual={actual}")

    @property
    def first_divergence(self):
        return frozen.json_object(self._difference)

    @property
    def actual_summary(self):
        return frozen.json_object(self._summary)


class _Files:
    """Existing FD reader per read, then content recheck before returning.

    Does not retain thousands of simultaneous FDs or claim an adversarial
    concurrent directory snapshot. Captured bytes and descriptors are detached.
    """
    def __init__(self):
        self.records = {}

    def read(self, path, limit=2*1024**2, digest=None):
        path = Path(path)
        raw = frozen.read_regular(path, limit)
        if digest is not None:
            _digest(digest)
            _require(frozen.sha(raw) == digest, "file SHA differs: " + str(path))
        record = (len(raw), frozen.sha(raw))
        if path in self.records:
            _same(record, self.records[path], "reopened input " + str(path))
        self.records[path] = record
        return raw

    def raw(self, directory, descriptor):
        raw = frozen.load_raw(directory, descriptor)
        path = Path(directory) / descriptor["file"]
        record = (len(raw), frozen.sha(raw))
        if path in self.records:
            _same(record, self.records[path], "reopened raw " + str(path))
        self.records[path] = record
        return raw

    def reverify(self):
        for path, (size, digest) in self.records.items():
            raw = frozen.read_regular(path, size)
            _require(len(raw) == size and frozen.sha(raw) == digest,
                     "input changed before return: " + str(path))


def _specification(files):
    plan = derive_full_plan(files.read(_REPO / "reports/glm53-753b-fp8-native-graph.json", 16*1024**2))
    nodes = {n["node_id"]:(index,n) for index,n in enumerate(plan["nodes"])}
    buffers = {b["buffer_id"]:b for b in plan["buffers"]}
    layers = sorted({int(name.split(".")[1]) for name in nodes if name.startswith("layer.")})
    roles, origins, edges, routers, offset = [], [], [], [], 0

    def role(layer, name, original, buffer):
        nonlocal offset
        item = buffers[buffer]
        roles.append({"layer":layer, "role":name, "buffer_id":buffer, "offset":offset,
            "bytes":item["bytes"], "dtype":{"bf16":"BF16", "uint8":"U8", "int32":"I32", "int64":"I64"}[item["dtype"]],
            "shape":item["shape"], "element_strides":item["element_strides"]})
        origins.append(original); offset += item["bytes"]

    producer = None
    for layer in layers:
        p = f"layer.{layer}"
        role(layer, "input_hidden", "input_hidden", nodes[p+".input_residual_rmsnorm"][1]["inputs"][0])
        if layer: role(layer, "input_residual", "input_residual", "state.residual")
        role(layer, "hidden", "hidden", f"activation.{p}.ffn_output")
        role(layer, "residual", "residual", "state.residual")
        role(layer, f"model.layers.{layer}.self_attn.attn", "mla_cache", f"state.{p}.mla_cache")
        if p+".indexer_topk" in nodes:
            producer = nodes[p+".indexer_topk"][0]
            role(layer, f"model.layers.{layer}.self_attn.indexer.k_cache", "indexer_cache", f"state.{p}.indexer_cache")
        consumer, sparse = nodes[p+".sparse_attention"]
        edges.append((producer, consumer))
        role(layer, "topk", "topk", sparse["inputs"][2])
        if p+".routed_expert" in nodes:
            routers.append((layer, nodes[p+".routed_expert"][0]))
            role(layer, "route_ids", "route_ids", f"activation.{p}.route_ids")
    role(-1, "final_norm", "final_norm", "output.final_hidden")
    role(-1, "logits", "all_logits", "output.logits")
    role(-1, "greedy", "greedy", "output.greedy_token")
    _require(len(roles) == 566 and offset == FRAME_BYTES, "frozen observation layout changed")
    return roles, origins, edges, routers


def _reference(files, directory, digest, position, roles, origins):
    base = Path(directory) / "positions" / f"position-{position:03d}"
    row = frozen.json_object(files.read(base / "receipt.json", digest=digest))
    _keys(row, ("blas_configuration","greedy","head_calls","input_token","layers","phase","position","tail","tail_norm_dispatch"),
          "reference position")
    _same(row["position"], position, "reference position")
    for key in ("input_token","greedy"): _uint(row[key], "reference " + key, maximum=154879)
    _require(row["phase"] in ("prefill","decode") and (position != 0 or row["phase"] == "prefill"), "reference phase differs")
    _require(type(row["layers"]) is list and len(row["layers"]) == 78, "reference layer count differs")
    frozen.validate_blas_configuration(row["blas_configuration"])
    parts, raw_roles = [], {}
    for role, origin in zip(roles, origins):
        layer = role["layer"]
        if layer < 0:
            item = row["tail"][origin]; folder = base / "tail"
        else:
            _same(row["layers"][layer]["layer_id"], layer, "reference layer order")
            item = row["layers"][layer]["artifacts"][origin]
            folder = base / f"layer-{layer:03d}"
        shape, strides = ([2048], [1]) if origin == "topk" else (role["shape"], role["element_strides"])
        _same({k:item[k] for k in ("dtype", "shape", "element_strides", "bytes", "file")},
              {"dtype":role["dtype"], "shape":shape, "element_strides":strides,
               "bytes":role["bytes"], "file":origin+".bin"}, "reference descriptor " + role["role"])
        raw = files.raw(folder, item)
        resume._capture_invariants(raw, item["dtype"], origin, {"n_routed_experts":256})
        if origin == "topk":
            sequence_reference._validate_causal_topk([v for (v,) in struct.iter_unpack("<i", raw)], position, 2048)
        raw_roles[layer, origin] = raw
        parts.append(raw)
    for layer in range(78):
        expected = {origin for role, origin in zip(roles, origins) if role["layer"] == layer}
        source = row["layers"][layer]
        _keys(source, ("artifacts","cache_layouts","cache_pointers","cache_roles","indexer_source_layer","input_residual_is_none",
                       "layer_id","load","norm_dispatch","prior_cache_sha256","topk_pointer"), "reference layer")
        _same(sorted(source["artifacts"]), sorted(expected), "reference exact layer roles")
        _same(source["input_residual_is_none"], layer == 0, "reference PRE residual kind")
        topk = next(role for role in roles if role["layer"] == layer and role["role"] == "topk")
        producer = int(topk["buffer_id"].split(".")[2])
        _same(source["indexer_source_layer"], producer, "reference producer layer")
        _require(raw_roles[layer,"topk"] == raw_roles[producer,"topk"], "reference producer TopK differs")
        owners = {f"model.layers.{layer}.self_attn.attn":"mla_cache"}
        if "indexer_cache" in expected: owners[f"model.layers.{layer}.self_attn.indexer.k_cache"] = "indexer_cache"
        _same(source["cache_roles"], owners, "reference cache owners")
        _same(sorted(source["cache_layouts"]), sorted(owners), "reference cache layout owners")
        for owner, name in owners.items(): resume._cache_layout(source["cache_layouts"][owner], source["artifacts"][name])
        if layer:
            _require(raw_roles[layer,"input_hidden"] == raw_roles[layer-1,"hidden"], "reference hidden carry differs")
            _require(raw_roles[layer,"input_residual"] == raw_roles[layer-1,"residual"], "reference residual carry differs")
    _same(sorted(row["tail"]), sorted(("final_norm", "final_residual", "all_logits", "greedy")), "reference tail roles")
    excluded = row["tail"]["final_residual"]
    _same({k:excluded[k] for k in ("dtype","shape","element_strides","bytes","file")},
          {"dtype":"BF16","shape":[1,6144],"element_strides":[6144,1],"bytes":12288,"file":"final_residual.bin"},
          "reference excluded final_residual descriptor")
    resume._capture_invariants(files.raw(base / "tail", excluded), "BF16", "final_residual", {})
    _same(struct.unpack("<q", raw_roles[-1,"greedy"])[0], row["greedy"], "reference greedy raw")
    return row, parts, raw_roles


def _ledger(step, edges, routers, raw_roles, *, routed_observation="local_plugin"):
    owner_dispatch = _owner_dispatch(routed_observation)
    _same({k:step[k] for k in ("total_launches", "resident_launches", "routed_launches", "copies")},
          {"total_launches":1075 if owner_dispatch else 1150, "resident_launches":1075,
           "routed_launches":0 if owner_dispatch else 75, "copies":566}, "launch/copy ledger")
    if owner_dispatch:
        _same(step["consumed_routes"], [], "owner dispatch has no Head-local consumed Block pointers")
        _same(step["logical_dispatches"], 75, "complete logical dispatch count")
    for key in ("session_id", "stream", "epoch"):
        _uint(step[key], key, minimum=1)
    _require(type(step["indexer_edges"]) is list and len(step["indexer_edges"]) == len(edges),
             "complete producer/consumer edge ledger required")
    producers = {}
    for actual, (producer, consumer) in zip(step["indexer_edges"], edges):
        _same(sorted(actual), sorted(("producer_node", "consumer_node", "producer", "consumer")), "producer edge fields")
        _same((actual["producer_node"], actual["consumer_node"]), (producer,consumer), "producer/consumer Plan nodes")
        for key, node in (("producer",producer),("consumer",consumer)):
            endpoint = actual[key]
            _same(sorted(endpoint), sorted(("pointer","stream","bytes","node","epoch","position","session_id")), "producer endpoint fields")
            _same({k:endpoint[k] for k in ("bytes","node","epoch","position","session_id","stream")},
                  {"bytes":8192,"node":node,"epoch":step["epoch"],"position":step["position"],
                   "session_id":step["session_id"],"stream":step["stream"]}, "producer endpoint")
            pointer = _uint(endpoint["pointer"], "producer pointer", maximum=(1 << 64)-8192, minimum=1)
            _require(pointer % 256 == 0, "producer pointer alignment differs")
        _same(actual["producer"]["pointer"], actual["consumer"]["pointer"], "producer/consumer actual buffer")
        if producer in producers:
            _same(actual["producer"], producers[producer], "same-token producer lifetime")
        producers[producer] = actual["producer"]
    route_ledger = step["logical_routes" if owner_dispatch else "consumed_routes"]
    _require(type(route_ledger) is list and len(route_ledger) == 600,
             "complete logical-route ledger required" if owner_dispatch else "complete consumed-route ledger required")
    result = []
    for domain, (layer,node) in enumerate(routers):
        ids = [v for (v,) in struct.iter_unpack("<i", raw_roles[layer,"route_ids"])]
        spans, pages = [], set()
        for index, expert in enumerate(ids):
            use = route_ledger[domain*8+index]
            if owner_dispatch:
                _keys(use, ("node","route_index","layer_id","expert_id"), "logical-route")
                _same(use, {"node":node,"route_index":index,"layer_id":layer,"expert_id":expert},
                      "logical route order/ID")
                continue
            _same(sorted(use), sorted(("node","route_index","layer_id","expert_id","page_index","generation","device_block","block_bytes")),
                  "consumed-route fields")
            _same({k:use[k] for k in ("node","route_index","layer_id","expert_id","block_bytes")},
                  {"node":node,"route_index":index,"layer_id":layer,"expert_id":expert,"block_bytes":38_043_648}, "consumed route order/ID")
            _uint(use["generation"], "route generation", minimum=1)
            page = _uint(use["page_index"], "route page", maximum=19_199)
            # This frozen single Pool has every key (3,0)..(77,255). The actual
            # catalog sorts ExpertKey then assigns its ordinal as page_index
            # (package_catalog.cpp); this is NOT the physical Arena slot index.
            _same(page, (layer-3)*256+expert, "published Expert Key/page")
            pointer = _uint(use["device_block"], "route block", maximum=(1 << 64)-38_043_648, minimum=1)
            _require(pointer % 256 == 0 and page not in pages and
                     all(pointer+38_043_648 <= start or end <= pointer for start,end in spans),
                     "current Demand aliases a page/block")
            pages.add(page); spans.append((pointer,pointer+38_043_648))
        result.append({"layer_id":layer,"expert_ids":ids})
    return result


def _actual_summary(actual, roles):
    result = {"routes":[], "greedy":None}
    for role in roles:
        if role["role"] not in ("route_ids","greedy"): continue
        part = actual[role["offset"]:role["offset"]+role["bytes"]]
        complete = len(part) == role["bytes"]
        if role["role"] == "route_ids":
            result["routes"].append({"layer_id":role["layer"], "expert_ids":list(struct.unpack("<8i",part)) if complete else None})
        elif complete: result["greedy"] = struct.unpack("<q",part)[0]
    return result


def compare_capture(capture_dir, reference_dir, *, reference_receipt_sha256s,
                    worker_profile_json, expected_frames, routed_observation="local_plugin"):
    """Compare an exact completed capture directory, including reset replays.

    Each reference SHA is a caller-authenticated position receipt, in order from
    position zero; the exact sequence is repeated, never skipped/subsampled.
    The canonical profile is externally authenticated by Main. This function
    neither reconstructs a producer identity from self-reported SHA nor claims
    complete generation, GPU execution, source provenance or resource approval.

    The caller explicitly selects owner_dispatch; untrusted metadata cannot
    weaken the default local Block/Lease gate. Owner mode checks logical routes
    only and requires a separate join of actual owner-local execution ledgers.
    """
    owner_dispatch = _owner_dispatch(routed_observation)
    _require(type(reference_receipt_sha256s) is tuple and 0 < len(reference_receipt_sha256s) <= 128,
             "explicit contiguous reference receipt tuple required")
    for digest in reference_receipt_sha256s: _digest(digest)
    _require(type(worker_profile_json) is bytes and frozen.sha(worker_profile_json) == PROFILE_SHA256,
             "frozen canonical Worker profile differs")
    _require(type(expected_frames) is int and 0 < expected_frames <= 128 and
             expected_frames % len(reference_receipt_sha256s) == 0, "complete reference sequence/replays required")
    root, files = Path(capture_dir), _Files()
    _directory(root, expected_frames)
    layout = frozen.json_object(files.read(root / "layout.json"))
    _keys(layout, ("kind","schema_version","frame_bytes","maximum_frames","layout_metadata","diagnostic_only","numerical_accepted"), "layout")
    roles, origins, edges, routers = _specification(files)
    _same({k:layout[k] for k in ("kind", "schema_version", "frame_bytes", "diagnostic_only", "numerical_accepted")},
          {"kind":"mirage-full-target-diagnostic-layout", "schema_version":1, "frame_bytes":FRAME_BYTES,
           "diagnostic_only":True, "numerical_accepted":False}, "layout contract")
    _require(type(layout["maximum_frames"]) is int and expected_frames <= layout["maximum_frames"] <= 128,
             "layout frame budget differs")
    _same(layout["layout_metadata"], {"plan_sha256":PLAN_SHA256, "node_count":1150, "roles":roles,
          "excluded_reference_roles":["tail.final_residual"], "scope":_LAYOUT_SCOPE}, "frozen role layout")
    references = [_reference(files, reference_dir, digest, position, roles, origins)
                  for position, digest in enumerate(reference_receipt_sha256s)]
    frames, owner = [], None
    for ordinal in range(expected_frames):
        position = ordinal % len(references)
        expected, parts, raw_roles = references[position]
        stem = f"frame-{ordinal:06d}"
        item = frozen.json_object(files.read(root / (stem+".json")))
        _keys(item, ("ordinal","file","bytes","sha256","actual_step_metadata","diagnostic_only","numerical_accepted"), "frame")
        _same({k:item[k] for k in ("ordinal", "file", "bytes", "diagnostic_only", "numerical_accepted")},
              {"ordinal":ordinal, "file":stem+".bin", "bytes":FRAME_BYTES,
               "diagnostic_only":True, "numerical_accepted":False}, "frame contract")
        actual = files.read(root / item["file"], FRAME_BYTES, item["sha256"])
        actual_summary = _actual_summary(actual, roles)
        actual_parts = {}
        for role, wanted, origin in zip(roles, parts, origins):
            value = actual[role["offset"]:role["offset"]+role["bytes"]]
            if value != wanted:
                byte = next((i for i,(a,b) in enumerate(zip(wanted,value)) if a != b), len(value))
                raise ComparisonMismatch(ordinal, position, role["role"], role["layer"], byte,
                    role["offset"]+byte, wanted[byte], value[byte] if byte < len(value) else None, actual_summary)
            actual_parts[role["layer"],origin] = value
        step = item["actual_step_metadata"]
        step_fields = ("replay","position","input_token","phase","greedy","epoch","session_id","stream",
                       "total_launches","resident_launches","routed_launches","copies","consumed_routes","indexer_edges")
        if owner_dispatch:
            step_fields += ("logical_dispatches", "logical_routes")
        _keys(step, step_fields, "step")
        _same({k:step[k] for k in ("replay", "position", "input_token", "phase", "greedy", "epoch")},
              {"replay":ordinal//len(references), "position":position, "input_token":expected["input_token"],
               "phase":expected["phase"], "greedy":expected["greedy"], "epoch":ordinal+1}, "actual step")
        routes = _ledger(step, edges, routers, actual_parts, routed_observation=routed_observation)
        current_owner = (step["session_id"],step["stream"])
        if owner is not None: _same(current_owner, owner, "actual session/stream across reset")
        owner = current_owner
        frames.append({"ordinal":ordinal, "position":position, "replay":step["replay"], "input_token":step["input_token"],
                       "phase":step["phase"], "epoch":step["epoch"], "session_id":step["session_id"], "stream":step["stream"],
                       "greedy":actual_summary["greedy"], "sha256":frozen.sha(actual),
                       "routes":routes})
    files.reverify()
    _directory(root, expected_frames)
    result = {"byte_exact":True, "compared_frames":expected_frames, "roles_per_frame":len(roles), "frame_bytes":FRAME_BYTES,
            "frames":frames, "reference_receipt_sha256s":list(reference_receipt_sha256s), "worker_profile_sha256":PROFILE_SHA256,
            "plan_sha256":PLAN_SHA256, "first_divergence":None, "complete_target_qualified":False,
            "recorded_capture_ledger_consistent":True, "complete_C4":False, "complete_96gib_ledger":False,
            "producer_execution_proven":False, "excluded_reference_roles":["tail.final_residual"],
            "difference_order":"ordinal/role packing, not CUDA operation order",
            "input_contents_reverified":True,
            "scope":"receipt-bound expected-only byte comparison; Main separately authenticates actual execution/source/Package"}
    if owner_dispatch:
        result.update(routed_observation="owner_dispatch", owner_local_lease_ledger_checked=False,
                      owner_dispatch_join_required=True)
    return result

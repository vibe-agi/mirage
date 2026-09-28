"""Private complete-token resume files; no CUDA, model math or compiler cache replay."""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import sequence_reference as sequence
from full_model_reference import _atomic_json
from .capture import (encoded, json_object, load_raw, read_regular, require, save_raw,
                      sha, validate_blas_configuration, validate_boundary)

_KIND = "glm-moe-dsa-complete-token-boundary"
_LAYOUT_KEYS = {"backend", "shape", "dtype", "page_size_bytes", "storage_block_size",
                "kernel_block_size", "physical_blocks_per_logical_page", "cache_dtype_str",
                "logical_pages", "max_positions"}


@dataclass(frozen=True)
class Resumed:
    generation_json: bytes
    positions_json: bytes
    cache_payloads: tuple[tuple[int, str, bytes], ...]
    origins_json: bytes


def _same(actual, expected, label):
    require(encoded(actual) == encoded(expected), "resume " + label + " differs")


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _exclusive(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(path.parent)


def publish_boundary(output, expected, generation, positions, *, origins=()):
    """Publish only after the caller has written all actual typed captures."""
    output, expected = Path(output), json_object(encoded(expected))
    require(len(positions) == len(generation["steps"]) > 0, "complete position rows required")
    history = []
    for position, row in enumerate(positions):
        require(type(row["position"]) is int and row["position"] == position, "position receipt gap")
        relative = f"positions/position-{position:03d}/receipt.json"
        raw = encoded(row)
        if os.path.lexists(output / relative):
            _same(read_regular(output / relative).decode(), raw.decode(), "immutable position receipt")
        else:
            for layer in row["layers"]:
                _sync_directory((output / relative).parent / f"layer-{layer['layer_id']:03d}")
            _sync_directory((output / relative).parent / "tail")
            _exclusive(output / relative, raw)
        history.append({"position": position, "file": relative, "bytes": len(raw), "sha256": sha(raw)})
    contract = {"schema_version": 1, "kind": _KIND,
                "worker_reference_profile": expected["worker_reference_profile"],
                "source_sha256": expected["source_sha256"], "history": history, "origins": list(origins)}
    progress = {"schema_version": 1, "identity": expected["identity"], "generation": generation,
                "completed_positions": len(positions), "latest_complete_position": positions[-1],
                "resume_contract": contract, "resume_supported": not generation["complete"],
                "capture_completed": False, "numerical_accepted": False}
    _sync_directory(output / "positions")
    _atomic_json(output / "progress.json", progress)


def _shape(record, dtype, shape, label):
    stride, strides = 1, []
    for size in reversed(shape):
        strides.insert(0, stride)
        stride *= size
    _same({key: record[key] for key in ("dtype", "shape", "element_strides")},
          {"dtype": dtype, "shape": shape, "element_strides": strides}, label + " descriptor")


def _capture_invariants(data, dtype, role, expected):
    if dtype in ("BF16", "F32"):
        format_, mask = ("<H", 0x7F80) if dtype == "BF16" else ("<I", 0x7F800000)
        require(all(value & mask != mask for (value,) in struct.iter_unpack(format_, data)),
                "resume finite capture invariant differs")
    if role == "route_ids":
        ids = [value for (value,) in struct.iter_unpack("<i", data)]
        require(len(set(ids)) == len(ids) and all(0 <= value < expected["n_routed_experts"] for value in ids),
                "resume Router capture invariant differs")


def _cache_layout(layout, record):
    require(type(layout) is dict and set(layout) == _LAYOUT_KEYS, "resume cache layout fields differ")
    for key in ("page_size_bytes", "storage_block_size", "kernel_block_size",
                "physical_blocks_per_logical_page", "logical_pages", "max_positions"):
        require(type(layout[key]) is int and layout[key] > 0, "resume cache layout integer differs")
    storage, tile, pages = layout["storage_block_size"], layout["kernel_block_size"], layout["logical_pages"]
    require(layout["max_positions"] == 128 and storage % tile == 0 and
            layout["physical_blocks_per_logical_page"] == storage // tile and pages == (128 + storage - 1) // storage,
            "resume cache geometry differs")
    names = {"torch.uint8": "U8", "torch.bfloat16": "BF16", "torch.float32": "F32"}
    require(layout["dtype"] in names and type(layout["backend"]) is str and bool(layout["backend"]) and
            type(layout["cache_dtype_str"]) is str, "resume cache dtype/backend differs")
    _shape(record, names[layout["dtype"]], layout["shape"], "cache")
    require(record["bytes"] == pages * layout["page_size_bytes"], "resume cache footprint differs")


def resume_history(old_directory, progress_sha256, output, *, expected):
    """Authenticate complete history, copy its closure, return immutable KV bytes.

    `expected` is the caller's already-admitted official config/graph, actual
    profile and current implementation sources. This byte seam does not prove
    the old GPU execution. Native backend layout admission still follows.
    """
    require(type(progress_sha256) is str and re.fullmatch(r"[0-9a-f]{64}", progress_sha256) is not None,
            "explicit resume progress SHA required")
    old, output = Path(old_directory), Path(output)
    require(all(".." not in p.parts and not any(q.is_symlink() for q in (p, *p.parents)) for p in (old, output)),
            "resume symlink/traversal rejected")
    require(old.resolve() != output.resolve() and old.resolve() not in output.resolve().parents and
            output.resolve() not in old.resolve().parents,
            "resume output must not modify the old experiment")
    positions = output / "positions"
    require(not positions.is_symlink() and (not os.path.lexists(positions) or
            (positions.is_dir() and not any(positions.iterdir()))) and not os.path.lexists(output / "history"),
            "resume output namespace must be empty and real")
    expected = json_object(encoded(expected))
    raw_progress = read_regular(old / "progress.json")
    require(sha(raw_progress) == progress_sha256, "resume progress SHA differs")
    progress = json_object(raw_progress)
    require(progress.get("resume_supported") is True and progress.get("capture_completed") is False and
            progress.get("numerical_accepted") is False and type(progress.get("schema_version")) is int and
            progress["schema_version"] == 1, "old/incomplete/qualified progress cannot resume")
    _same(progress["identity"], expected["identity"], "Target/input/graph identity")
    contract = progress.get("resume_contract")
    require(type(contract) is dict and set(contract) == {
        "schema_version", "kind", "worker_reference_profile", "source_sha256", "history", "origins"},
        "new complete-token resume contract required")
    _same({key: contract[key] for key in ("schema_version", "kind")}, {"schema_version": 1, "kind": _KIND}, "contract")
    for key in ("worker_reference_profile", "source_sha256"):
        _same(contract[key], expected[key], key)
    generation = validate_boundary(expected["identity"]["request"], progress["generation"], vocab_size=expected["vocab_size"])
    count = generation["next_position"]
    _same(progress["completed_positions"], count, "complete token count")
    history = contract["history"]
    require(type(history) is list and len(history) == count, "resume position history is incomplete")
    specs = expected["layers"]
    require([row["layer_id"] for row in specs] == list(range(78)) and sum(row["router"] for row in specs) == 75,
            "resume requires the whole 78-layer/75-Router graph")
    (output / "positions").mkdir(exist_ok=True)
    rows, latest, previous, layer_cache_contracts = [], [], {}, {}
    hidden_shape = [1, expected["hidden_size"]]
    for position, record in enumerate(history):
        relative = f"positions/position-{position:03d}/receipt.json"
        require(type(record) is dict and set(record) == {"position", "file", "bytes", "sha256"}, "resume history fields differ")
        _same((record["position"], record["file"]), (position, relative), "position order/path")
        row_raw = read_regular(old / relative)
        _same({"bytes": len(row_raw), "sha256": sha(row_raw)}, {key: record[key] for key in ("bytes", "sha256")}, "position receipt hash")
        row = json_object(row_raw)
        _same({key: row[key] for key in ("position", "input_token", "phase", "greedy")}, generation["steps"][position], "position/control")
        validate_blas_configuration(row["blas_configuration"])
        require(type(row["layers"]) is list and len(row["layers"]) == 78, "resume whole layer list is incomplete")
        destination = output / f"positions/position-{position:03d}"
        destination.mkdir()
        latest, producer, producer_topk = [], None, None
        for spec, layer in zip(specs, row["layers"]):
            i = spec["layer_id"]
            _same(layer["layer_id"], i, "layer order")
            if spec["indexer"] == "full":
                producer = i
            require(producer is not None, "resume shared indexer has no producer")
            _same(layer["indexer_source_layer"], producer, "same-token indexer producer")
            _same(layer["input_residual_is_none"], i == 0, "PRE residual kind")
            roles = {"input_hidden", "hidden", "residual", "topk", "mla_cache"}
            if i:
                roles.add("input_residual")
            if spec["router"]:
                roles.add("route_ids")
            if spec["indexer"] == "full":
                roles.add("indexer_cache")
            artifacts = layer["artifacts"]
            require(type(artifacts) is dict and set(artifacts) == roles, "resume layer raw roles are incomplete/unknown")
            cache_roles, layouts = layer["cache_roles"], layer["cache_layouts"]
            require(type(cache_roles) is dict and type(layouts) is dict and set(cache_roles) == set(layouts) and
                    len(set(cache_roles.values())) == len(cache_roles) and set(cache_roles.values()) == roles & {"mla_cache", "indexer_cache"},
                    "resume cache owner set differs")
            require(set(layer["prior_cache_sha256"]) == set(layouts) == set(layer["cache_pointers"]), "resume cache identity set differs")
            cache_contract = {"cache_roles": cache_roles, "cache_layouts": layouts}
            if position:
                _same(cache_contract, layer_cache_contracts[i], "historical cache layout/owner")
            else:
                layer_cache_contracts[i] = cache_contract
            layer_dir = destination / f"layer-{i:03d}"
            layer_dir.mkdir()
            for role in sorted(roles):
                item = artifacts[role]
                _same(item["file"], role + ".bin", "raw role filename")
                if role in ("input_hidden", "input_residual", "hidden", "residual"):
                    _shape(item, "BF16", hidden_shape, role)
                elif role == "topk":
                    _shape(item, "I32", [expected["index_topk"]], role)
                elif role == "route_ids":
                    _shape(item, "I32", [1, expected["num_experts_per_tok"]], role)
                else:
                    owner = next(name for name, mapped in cache_roles.items() if mapped == role)
                    require(owner.startswith(f"model.layers.{i}.self_attn"), "resume cache layer owner differs")
                    _cache_layout(layouts[owner], item)
                data = load_raw(old / f"positions/position-{position:03d}/layer-{i:03d}", item)
                _capture_invariants(data, item["dtype"], role, expected)
                if role == "topk":
                    sequence._validate_causal_topk(
                        [value for (value,) in struct.iter_unpack("<i", data)], position, expected["index_topk"])
                    if spec["indexer"] == "full":
                        producer_topk = data
                    else:
                        require(data == producer_topk, "resume shared TopK does not match this token's producer")
                copied = save_raw(layer_dir, role, data, item["dtype"], item["shape"], item["element_strides"])
                _same(copied, item, "copied raw descriptor")
                if role.endswith("_cache"):
                    prior = previous.get(owner, sha(bytes(item["bytes"])))
                    _same(layer["prior_cache_sha256"][owner], prior, "historical KV hash")
                    previous[owner] = item["sha256"]
                    latest.append((i, owner, data))
            _sync_directory(layer_dir)
        tail_dir = destination / "tail"
        tail_dir.mkdir()
        require(set(row["tail"]) == {"final_norm", "final_residual", "all_logits", "greedy"}, "resume tail roles differ")
        for role, item in row["tail"].items():
            _same(item["file"], role + ".bin", "tail filename")
            _shape(item, "I64" if role == "greedy" else "BF16",
                   [1] if role == "greedy" else [1, expected["vocab_size"]] if role == "all_logits" else hidden_shape, role)
            data = load_raw(old / f"positions/position-{position:03d}/tail", item)
            _capture_invariants(data, item["dtype"], role, expected)
            if role == "greedy":
                require(int.from_bytes(data, "little", signed=True) == row["greedy"], "resume greedy raw differs")
            _same(save_raw(tail_dir, role, data, item["dtype"], item["shape"], item["element_strides"]), item, "copied tail")
        _sync_directory(tail_dir)
        _exclusive(destination / "receipt.json", row_raw)
        rows.append(row)
    _same(progress["latest_complete_position"], rows[-1], "latest complete position")
    origins = contract["origins"]
    require(type(origins) is list and len(origins) < 128, "resume origins exceed bounded history")
    history_dir = output / "history"
    history_dir.mkdir()
    prior_count = 0
    for origin_index, origin in enumerate(origins):
        require(type(origin) is dict and set(origin) == {"file", "bytes", "sha256"} and
                type(origin["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", origin["sha256"]) is not None,
                "resume origin descriptor differs")
        name = "history/progress-" + origin["sha256"] + ".json"
        _same(origin["file"], name, "origin filename")
        raw = read_regular(old / name)
        _same({"bytes": len(raw), "sha256": sha(raw)}, {key: origin[key] for key in ("bytes", "sha256")}, "origin bytes")
        ancestor = json_object(raw)
        require(ancestor.get("resume_supported") is True and ancestor.get("capture_completed") is False and
                ancestor.get("numerical_accepted") is False, "resume origin qualification flags differ")
        _same(ancestor["schema_version"], 1, "origin schema")
        _same(ancestor["identity"], expected["identity"], "origin Target/input/graph")
        ancestor_contract = ancestor["resume_contract"]
        for key in ("schema_version", "kind", "worker_reference_profile", "source_sha256"):
            _same(ancestor_contract[key], contract[key], "origin " + key)
        state = validate_boundary(expected["identity"]["request"], ancestor["generation"], vocab_size=expected["vocab_size"])
        n = state["next_position"]
        require(prior_count < n < count, "resume origin boundaries are not strictly earlier")
        prior_count = n
        _same(ancestor["completed_positions"], n, "origin complete count")
        _same(state["steps"], generation["steps"][:n], "origin generation history")
        _same(ancestor["latest_complete_position"], rows[n - 1], "origin complete position")
        _same(ancestor_contract["history"], history[:n], "origin position receipts")
        _same(ancestor_contract["origins"], origins[:origin_index], "origin closure")
        _exclusive(output / name, raw)
    name = "history/progress-" + progress_sha256 + ".json"
    _exclusive(output / name, raw_progress)
    origins.append({"file": name, "bytes": len(raw_progress), "sha256": progress_sha256})
    require(read_regular(old / "progress.json") == raw_progress, "resume progress changed during admission")
    _sync_directory(output / "positions")
    _sync_directory(output)
    return Resumed(encoded(generation), encoded(rows), tuple(latest), encoded(origins))

"""Apply the pinned 1017 wo_b replacement to an existing TP4 resident pack.

Expert/Engram payloads keep their existing mounts and accepted bindings. Only
the resident pack is copied and changed; the graph and arithmetic stay intact.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

from mirage.adapters.deepseek_v41_tp_profile import derive_tp4_rank_profile
from mirage.errors import MirageError

PATCH = {
    "model_id": "drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated",
    "revision": "1aa2ab915d75d7686ce28274877e764769552662",
    "filename": "wo_b_l10_35_1017.safetensors",
    "sha256": "88324ceaa2c0754a2bdb4ef6bb388a088438e352358343e6c2c882009cdde864",
}


def require(ok, message):
    if not ok:
        raise MirageError("TP4 overlay: " + message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def put(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    Path(path).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def column_quarter(payload, shape, rank):
    rows, columns = shape
    require(type(rank) is int and 0 <= rank < 4 and columns % 4 == 0,
            "invalid column partition")
    require(len(payload) == rows * columns, "tensor byte extent differs")
    width = columns // 4
    view = memoryview(payload)
    return b"".join(view[row * columns + rank * width:row * columns + (rank + 1) * width]
                    for row in range(rows))


def validate_overlay(value):
    require(isinstance(value, dict) and set(value) == set(PATCH) | {"resident_pack_sha256"},
            "overlay fields differ")
    require(all(value[k] == v for k, v in PATCH.items()), "not the pinned 1017 patch")
    pins = value["resident_pack_sha256"]
    require(isinstance(pins, list) and len(pins) == 4 and all(
        isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)
        for s in pins), "four resident pack digests required")


def apply(stage: Path, output: Path, patch: Path, rank: int):
    stage, output, patch = stage.absolute(), output.absolute(), patch.absolute()
    require(not output.exists() and output != stage, "output must be a new stage")
    require(sha_file(patch) == PATCH["sha256"], "patch SHA-256 differs")
    with patch.open("rb") as stream:
        header_bytes = struct.unpack("<Q", stream.read(8))[0]
        require(0 < header_bytes <= 1 << 20, "invalid safetensors header")
        header = json.loads(stream.read(header_bytes))
    expected = {f"layers.{layer}.attn.wo_b.{kind}" for layer in range(10, 36)
                for kind in ("weight", "scale")}
    require(set(header) == expected, "patch must replace exactly layers 10..35 weight/scale")
    read = lambda rel: json.loads((stage / rel).read_bytes())
    control = read("control.json")
    require(control["tp_world"] == 4 and control["tp_rank"] == rank and
            control["revision"] == "1bae0e1088993b9b82de08f59de5be5a34e42170", "base rank differs")
    require(not (stage / "overlay.json").exists(), "base already has an overlay")
    # Copy the resident pack and metadata. Large expert/Engram files are mount
    # placeholders in these stages, never copied or read here.
    mounts = read("mounts.json")
    excluded = {row["target"] for row in mounts["mounts"]} | {"binding.json", "byte-audit.json"}
    output.mkdir()
    for source in stage.rglob("*"):
        rel = source.relative_to(stage)
        require(not source.is_symlink(), "base stage contains a symlink")
        destination = output / rel
        if source.is_dir():
            destination.mkdir(exist_ok=True)
        elif str(rel) in excluded:
            if str(rel) not in ("binding.json", "byte-audit.json"):
                destination.touch()
        else:
            shutil.copyfile(source, destination)
    index = read("model/resident/index.json")
    original_contract = index["build_contract_sha256"]
    views = {v["view_id"]: v for v in index["views"]}
    changes = []
    with patch.open("rb") as source, (output / "model/resident/resident.pack").open("r+b") as dest:
        for name in sorted(expected):
            row = header[name]
            is_weight = name.endswith(".weight")
            shape = [5120, 8192] if is_weight else [160, 256]
            require(row["shape"] == shape and row["dtype"] == ("F8_E4M3" if is_weight else "F8_E8M0"),
                    "patch tensor dtype/shape differs: " + name)
            start, end = row["data_offsets"]
            require(end - start == shape[0] * shape[1], "patch tensor extent differs")
            offset = 8 + header_bytes + start
            source.seek(offset); raw = source.read(end - start)
            quarter = column_quarter(raw, shape, rank)
            view = views[f"resident.{name}.rank{rank}"]
            require(view["shape"] == [shape[0], shape[1] // 4] and view["length"] == len(quarter) and
                    view["dtype"] == ("fp8_e4m3" if is_weight else "uint8"), "destination view differs")
            dest.seek(view["offset"]); dest.write(quarter)
            dest.flush(); dest.seek(view["offset"])
            require(dest.read(len(quarter)) == quarter, "replacement readback differs")
            before = view["sha256"]
            view["sha256"] = hashlib.sha256(quarter).hexdigest()
            view["sources"] = [dict(name=name, shard=PATCH["filename"], offset=offset,
                                    length=len(raw), sha256=hashlib.sha256(raw).hexdigest())]
            view["source_set_sha256"] = canonical(view["sources"])
            changes.append(dict(view_id=view["view_id"], offset=view["offset"], bytes=len(quarter),
                                before_sha256=before, after_sha256=view["sha256"]))
        os.fsync(dest.fileno())
    index["pack_sha256"] = sha_file(output / "model/resident/resident.pack")
    index["build_contract_sha256"] = canonical(dict(base_build_contract_sha256=original_contract,
        patch=PATCH, tp_rank=rank, transform="tp4-rowwise-column-quarters-v1"))
    resident_sha = put(output / "model/resident/index.json", index)
    model = read("model/model.index.json"); model["resident"]["index_sha256"] = resident_sha
    model_sha = put(output / "model/model.index.json", model)
    inputs = copy.deepcopy(read("tp4-profile.json")["derivation_inputs"])
    inputs["model_index_sha256"] = model_sha
    profile = derive_tp4_rank_profile(tp_rank=rank, **inputs)
    put(output / "tp4-profile.json", profile); put(output / "memory-budget.json", profile["memory_budget"])
    put(output / "activation.json", profile["activation"])
    mounts["model_index_sha256"] = model_sha; put(output / "mounts.json", mounts)
    receipt = dict(schema_version=1, kind="mirage.v41.tp4-resident-overlay", patch=PATCH,
        tp_rank=rank, base_resident_pack_sha256=read("model/resident/index.json")["pack_sha256"],
        resident_pack_sha256=index["pack_sha256"], changed_views=changes,
        changed_bytes=sum(v["bytes"] for v in changes), expert_payloads_read=False)
    put(output / "overlay.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "output", "patch"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    result = apply(args.stage, args.output, args.patch, args.rank)
    print(json.dumps({k: v for k, v in result.items() if k != "changed_views"}))

"""TP4 colsplit4 Expert packages derived directly from the official checkpoint.

Source policy (integrator, 2026-10-21): every TP4 artifact comes from the
hash-verified official safetensors (deepseek-ai/DeepSeek-V4.1-Flash-1017 @
1bae0e10..., checked against its published manifest), never from an earlier
derived pack. Rank r's block of expert (L, E) holds, per projection in the
registered native order (w1, w1 scale, w2, w2 scale, w3, w3 scale), the row
range of the official tensor ``layers.L.ffn.experts.E.w{1,2,3}.{weight,scale}``
given by ``TP4_EXPERTS`` (packed E2M1 weight rows of K/2 bytes, row-major UE8M0
scale rows of K/32 bytes; no requantization), packed back to back and zero
padded to the uniform slot.

Two passes, both streaming:

1. ``verify_official_shards`` hashes every shard holding an expert tensor
   against the manifest (16 MiB reads, page cache dropped behind) and records
   each file's identity.
2. ``derive_tp4_expert_packages`` reads each expert tensor once (one pread per
   tensor), requires the shard identities to be unchanged before and after, cuts
   all requested ranks and writes ``rank<r>/{experts.pack,index.json}`` with
   checkpointed resume. ``verify_tp4_expert_package`` re-reads and compares.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Mapping

from ..errors import MirageError
from . import deepseek_v41_nvfp4_colsplit as colsplit
from .deepseek_v41_nvfp4_colsplit import _ordered, _Pread, _Pwrite, _write_json_atomic

LAYOUT = colsplit.TP4_EXPERTS
SHARD_RECEIPT_KIND = "mirage.v41.official-shard-verification"
# (checkpoint role, layout view role, dtype, rows, row_bytes) in block order.
ROLES = tuple((view.role.split("_", 1)[0] + (".scale" if view.scale else ".weight"), view.role,
               "F8_E8M0" if view.scale else "I8",
               colsplit.HIDDEN if view.role.startswith("w2") else colsplit.INTERMEDIATE,
               view.row_bytes) for view in LAYOUT.views)
_CHUNK = 16 * 1024**2


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("TP4 experts: " + reason)


def _sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity(path: Path) -> dict[str, int]:
    st = os.stat(path)
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def _drop_cache(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


def expert_tensor_grid(source_tensors) -> dict[tuple[int, int], dict[str, object]]:
    """{(layer, expert): {checkpoint role: TensorRecord}} with exact dtypes/shapes.

    ``source_tensors`` are ``DeepseekV41Fp4ExpertContract.source_tensors`` (or
    any objects with ``role``, ``expert.layer_id``/``expert_id`` and ``tensor``).
    """
    grid: dict[tuple[int, int], dict[str, object]] = collections.defaultdict(dict)
    expected = {role: (dtype, rows, row_bytes) for role, _, dtype, rows, row_bytes in ROLES}
    for source in source_tensors:
        key = (source.expert.layer_id, source.expert.expert_id)
        _require(source.role in expected and source.role not in grid[key],
                 f"unexpected or repeated expert tensor {source.tensor.name}")
        dtype, rows, row_bytes = expected[source.role]
        tensor = source.tensor
        _require(tensor.dtype == dtype and tuple(tensor.shape) == (rows, row_bytes) and
                 tensor.storage_bytes == rows * row_bytes,
                 f"expert tensor differs from the official MXFP4 shape: {tensor.name}")
        grid[key][source.role] = tensor
    _require(bool(grid) and all(set(item) == set(expected) for item in grid.values()),
             "expert tensor grid is incomplete")
    return dict(sorted(grid.items()))


def verify_official_shards(root: Path, manifest: Mapping[str, object], paths, *,
                           model_id: str, revision: str, workers: int = 4,
                           progress: Callable[[dict], None] | None = None) -> dict:
    """Stream-hash every shard in ``paths`` against the official manifest."""
    root = Path(root).resolve()
    paths = sorted(set(paths))
    raw_manifest = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()

    def one(path: str) -> tuple[str, dict]:
        entry = manifest.get(path)
        _require(isinstance(entry, dict) and isinstance(entry.get("sha256"), str) and
                 type(entry.get("size")) is int, f"manifest has no sha256 pin for {path}")
        file = root / path
        before = _identity(file)
        _require(before["size"] == entry["size"], f"shard size differs from the manifest: {path}")
        digest = hashlib.sha256()
        fd = os.open(file, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            offset = 0
            while offset < before["size"]:
                chunk = os.pread(fd, min(_CHUNK, before["size"] - offset), offset)
                _require(bool(chunk), f"short read of {path}")
                digest.update(chunk)
                _drop_cache(fd, offset, len(chunk))
                offset += len(chunk)
        finally:
            os.close(fd)
        _require(digest.hexdigest() == entry["sha256"], f"shard differs from the manifest: {path}")
        _require(_identity(file) == before, f"shard changed while hashing: {path}")
        return path, {"bytes": before["size"], "sha256": entry["sha256"], "identity": before}

    files = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for count, (path, row) in enumerate(pool.map(one, paths), 1):
            files[path] = row
            if progress is not None:
                progress({"verified": count, "shards": len(paths), "path": path})
    return {"schema_version": 1, "kind": SHARD_RECEIPT_KIND, "model_id": model_id,
            "revision": revision, "manifest_sha256": _sha(raw_manifest), "files": files}


def check_shard_receipt(root: Path, receipt: Mapping[str, object], paths) -> None:
    """The shards are the very files the receipt hashed (identity unchanged)."""
    _require(receipt.get("kind") == SHARD_RECEIPT_KIND, "shard verification receipt kind differs")
    files = receipt.get("files", {})
    for path in sorted(set(paths)):
        _require(path in files, f"shard {path} was not verified")
        _require(_identity(Path(root) / path) == files[path]["identity"],
                 f"shard {path} changed since it was verified")


def _shards(grid) -> set[str]:
    return {tensor.shard for item in grid.values() for tensor in item.values()}


def cut_rank_blocks(tensors: Mapping[str, bytes], records: Mapping[str, object], ranks,
                    ) -> dict[int, tuple[bytes, list[dict]]]:
    """Rank blocks and tensor records of one expert from its six official tensors."""
    blocks = {rank: bytearray(LAYOUT.slot_bytes) for rank in ranks}
    views: dict[int, list[dict]] = {rank: [] for rank in ranks}
    for index, (role, view_role, _, rows, row_bytes) in enumerate(ROLES):
        payload, record = tensors[role], records[role]
        _require(len(payload) == rows * row_bytes, f"{record.name} read length differs")
        k = row_bytes * 2 if not view_role.endswith("e8m0") else row_bytes * 32
        for rank in ranks:
            begin, count = LAYOUT.rows(view_role.split("_", 1)[0], rank)
            part = bytes(payload[begin * row_bytes:(begin + count) * row_bytes])
            offset = LAYOUT.view_offset(index, rank)
            blocks[rank][offset:offset + len(part)] = part
            shape = [count, row_bytes] if view_role.endswith("e8m0") else [count, k]
            views[rank].append({
                "role": view_role, "block_offset": offset, "length": len(part),
                "dtype": "U8" if view_role.endswith("e8m0") else "NVFP4_PACKED",
                "shape": shape, "element_strides": [shape[1], 1], "sha256": _sha(part),
                "sources": [{"name": record.name, "shard": record.shard,
                             "offset": record.offset + begin * row_bytes,
                             "length": len(part), "sha256": _sha(part)}]})
    return {rank: (bytes(blocks[rank]), views[rank]) for rank in ranks}


class _ShardReader:
    """Buffered preads of whole tensors; page cache dropped behind each read."""

    def __init__(self, root: Path) -> None:
        self.root, self.fds = Path(root), {}

    def read(self, record) -> bytes:
        fd = self.fds.get(record.shard)
        if fd is None:
            fd = self.fds[record.shard] = os.open(self.root / record.shard,
                                                  os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        data = os.pread(fd, record.storage_bytes, record.offset)
        _require(len(data) == record.storage_bytes, f"short read of {record.name}")
        _drop_cache(fd, record.offset, record.storage_bytes)
        return data

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)


def _index(rank: int, identity: Mapping[str, object], blocks: list[dict], pack_bytes: int,
           pack_sha256: str, workspace_bytes: int) -> dict:
    useful = LAYOUT.useful_bytes(rank)
    return {
        "schema_version": 1, "package_kind": "mirage-expert-execution-package",
        "scope": "routed-experts", "compiler_id": LAYOUT.compiler_id,
        "model_id": identity["model_id"], "revision": identity["revision"],
        "source_layout_sha256": identity["source_layout_sha256"],
        "source_manifest_sha256": identity["source_manifest_sha256"],
        "config_sha256": identity["config_sha256"], "owner": f"rank{rank}", "target_sm": "sm_121",
        "kernel_id": LAYOUT.kernel_id, "kernel_plugin_abi": 1,
        "quantization_id": LAYOUT.quantization_id,
        "quantization": {"group_size": 32, "method": "fp4", "scale": "e8m0", "weight": "e2m1-packed",
                         "layout_sha256": colsplit.colsplit4_mxfp4_kernel_layout()["layout_sha256"],
                         "full_layout_sha256": LAYOUT.full_layout_sha256, "online_repack": False},
        "workspace": {"bytes_per_token": workspace_bytes, "max_tokens": 1},
        "alignment": LAYOUT.alignment, "pack_gap_bytes": 0, "arena_slot_bytes": LAYOUT.slot_bytes,
        "data_bytes": len(blocks) * useful, "padding_bytes": len(blocks) * (LAYOUT.slot_bytes - useful),
        "pack_bytes": pack_bytes, "pack_sha256": pack_sha256, "blocks": blocks,
    }


def _block_record(layer, expert, rank, position, data, views) -> dict:
    useful = LAYOUT.useful_bytes(rank)
    return {"layer_id": layer, "expert_id": expert, "owner": f"rank{rank}",
            "pack_offset": position * LAYOUT.slot_bytes, "useful_bytes": useful,
            "stored_bytes": LAYOUT.slot_bytes, "padding_bytes": LAYOUT.slot_bytes - useful,
            "sha256": _sha(data), "tensors": views}


_IDENTITY_FIELDS = ("model_id", "revision", "source_layout_sha256", "source_manifest_sha256",
                    "config_sha256")


def derive_tp4_expert_packages(root: Path, grid, outputs: Mapping[int, Path], *,
                               shard_receipt: Mapping[str, object], identity: Mapping[str, object],
                               workspace_bytes: int, workers: int = 8, direct_io: bool = True,
                               checkpoint_blocks: int = 384,
                               progress: Callable[[dict], None] | None = None) -> dict[int, dict]:
    """Write rank<r> colsplit4 packages for every rank in ``outputs`` in one pass."""
    _require(outputs and set(outputs) <= {0, 1, 2, 3}, "output ranks must be within 0..3")
    _require(set(identity) >= set(_IDENTITY_FIELDS), "package identity is incomplete")
    _require(type(workers) is int and 1 <= workers <= 64 and type(checkpoint_blocks) is int and
             checkpoint_blocks >= 1, "workers/checkpoint bounds are invalid")
    root = Path(root).resolve()
    shards = _shards(grid)
    check_shard_receipt(root, shard_receipt, shards)
    order = list(grid.items())
    ranks = sorted(outputs)
    fingerprint = _sha(json.dumps({"receipt": _sha(json.dumps(shard_receipt, sort_keys=True).encode()),
                                   "identity": {k: identity[k] for k in _IDENTITY_FIELDS},
                                   "layout": LAYOUT.layout_id, "ranks": ranks,
                                   "experts": [list(key) for key, _ in order]},
                                  sort_keys=True).encode())
    roots = {rank: Path(outputs[rank]).expanduser().resolve() for rank in ranks}
    for out in roots.values():
        out.mkdir(parents=True, exist_ok=True)
        _require(not (out / "index.json").exists(), f"refusing to overwrite a finished package: {out}")
    progress_paths = {rank: roots[rank] / "colsplit4-progress.json" for rank in ranks}
    journals = {rank: roots[rank] / "blocks.jsonl.partial" for rank in ranks}
    packs = {rank: roots[rank] / "experts.pack.partial" for rank in ranks}
    states = {rank: (json.loads(progress_paths[rank].read_bytes()) if progress_paths[rank].exists() else None)
              for rank in ranks}
    done = 0
    if any(state is not None for state in states.values()):
        _require(all(state is not None and state.get("fingerprint") == fingerprint for state in states.values())
                 and len({state["blocks_done"] for state in states.values()}) == 1,
                 "resume state belongs to other inputs; use new outputs")
        done = next(iter(states.values()))["blocks_done"]
    else:
        for rank in ranks:
            for path in (packs[rank], journals[rank]):
                _require(not path.exists() or path.stat().st_size == 0, f"unowned partial output: {path}")
            _write_json_atomic(progress_paths[rank], {"fingerprint": fingerprint, "blocks_done": 0,
                                                      "pack_prefix_sha256": _sha(b"")})
    slot = LAYOUT.slot_bytes
    reader = _ShardReader(root)
    writers = {rank: _Pwrite(packs[rank], direct_io) for rank in ranks}
    digests = {rank: hashlib.sha256() for rank in ranks}
    records: dict[int, list[dict]] = {}
    try:
        for rank in ranks:
            writers[rank].sync_truncate(done * slot)
            lines = journals[rank].read_bytes().splitlines(keepends=True) if journals[rank].exists() else []
            _require(len(lines) >= done, f"rank {rank} journal is shorter than its checkpoint")
            journals[rank].write_bytes(b"".join(lines[:done]))
            records[rank] = [json.loads(line) for line in lines[:done]]
            if done:
                prefix = _Pread(packs[rank], False)
                try:
                    for start in range(0, done * slot, 64 * slot):
                        chunk = prefix.read(start, min(64 * slot, done * slot - start))
                        digests[rank].update(chunk)
                        chunk.close()
                finally:
                    prefix.close()
                _require(digests[rank].hexdigest() == states[rank]["pack_prefix_sha256"],
                         f"rank {rank} durable prefix differs from its checkpoint")

        def work(position):
            (layer, expert), tensors = order[position]
            payloads = {role: reader.read(record) for role, record in tensors.items()}
            derived = cut_rank_blocks(payloads, tensors, ranks)
            return {rank: (data, _block_record(layer, expert, rank, position, data, views))
                    for rank, (data, views) in derived.items()}

        streams = {rank: journals[rank].open("ab") for rank in ranks}
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                cursor = done
                for derived in _ordered(pool, work, range(done, len(order)), max(2, 2 * workers)):
                    for rank in ranks:
                        data, record = derived[rank]
                        writers[rank].write(cursor * slot, data)
                        digests[rank].update(data)
                        streams[rank].write(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
                                            + b"\n")
                        records[rank].append(record)
                    cursor += 1
                    if cursor % checkpoint_blocks == 0 or cursor == len(order):
                        check_shard_receipt(root, shard_receipt, shards)
                        for rank in ranks:
                            os.fsync(writers[rank].fd)
                            streams[rank].flush()
                            os.fsync(streams[rank].fileno())
                            _write_json_atomic(progress_paths[rank], {
                                "fingerprint": fingerprint, "blocks_done": cursor,
                                "pack_prefix_sha256": digests[rank].hexdigest()})
                        if progress is not None:
                            progress({"blocks_done": cursor, "blocks": len(order)})
        finally:
            for stream in streams.values():
                stream.close()
    finally:
        reader.close()
        for writer in writers.values():
            writer.close()
    check_shard_receipt(root, shard_receipt, shards)
    results = {}
    for rank in ranks:
        _require(packs[rank].stat().st_size == len(order) * slot, f"rank {rank} pack size differs")
        value = _index(rank, identity, records[rank], len(order) * slot, digests[rank].hexdigest(),
                       workspace_bytes)
        packs[rank].replace(roots[rank] / "experts.pack")
        _write_json_atomic(roots[rank] / "index.json", value)
        for path in (journals[rank], progress_paths[rank]):
            path.unlink(missing_ok=True)
        results[rank] = value
    return results


def verify_tp4_expert_package(package: Path, rank: int, root: Path, grid, *,
                              shard_receipt: Mapping[str, object], identity: Mapping[str, object],
                              workspace_bytes: int, workers: int = 8) -> dict:
    """Re-read every block and its official tensors; the index must be exact."""
    package, root = Path(package).resolve(), Path(root).resolve()
    shards = _shards(grid)
    check_shard_receipt(root, shard_receipt, shards)
    value = json.loads((package / "index.json").read_bytes())
    order = list(grid.items())
    slot = LAYOUT.slot_bytes
    _require((package / "experts.pack").stat().st_size == len(order) * slot, "pack size differs")
    reader, stored = _ShardReader(root), _Pread(package / "experts.pack", False)
    digest, blocks = hashlib.sha256(), []
    try:
        def work(position):
            (layer, expert), tensors = order[position]
            data, views = cut_rank_blocks({role: reader.read(r) for role, r in tensors.items()},
                                          tensors, (rank,))[rank]
            block = stored.read(position * slot, slot)
            try:
                _require(block[:] == data, f"block ({layer}, {expert}) is not the cut of its tensors")
            finally:
                block.close()
            return data, _block_record(layer, expert, rank, position, data, views)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for data, record in _ordered(pool, work, range(len(order)), max(2, 2 * workers)):
                digest.update(data)
                blocks.append(record)
    finally:
        reader.close()
        stored.close()
    check_shard_receipt(root, shard_receipt, shards)
    expected = _index(rank, identity, blocks, len(order) * slot, digest.hexdigest(), workspace_bytes)
    _require(value == expected, "index differs from the derivation")
    return {"rank": rank, "blocks": len(blocks), "pack_sha256": digest.hexdigest(), "verified": True}

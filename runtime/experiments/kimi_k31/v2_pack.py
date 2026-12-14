"""Build compact column-sharded TP4 sidecar shards (o_proj, down/expand, vocab, DFlash2)
from existing verified raw PP4 partitions without touching the 345 GiB expert shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch import CUTS, atomic_text, checked_manifest, digest, verified
from pipeline import remote_cmd

WORLD = 4
LAYERS = 93
LAYOUT = "k31-tp4-v2-col"
CHUNK = 4 << 20

# Tensors in model-00001..00093 that must be column-sharded (along axis 1)
# to collapse Megatron TP4 collectives from 5/layer down to 2-3/layer.
COL_SPLIT_SUFFIXES = (
    "self_attn.o_proj.q8_weight",
    "self_attn.o_proj.weight",
    "mlp.down_proj.q8_weight",
    "block_sparse_moe.routed_expert_up_proj.q8_weight",
    "block_sparse_moe.shared_experts.down_proj.q6_packed",
    "block_sparse_moe.shared_experts.down_proj.q6_scale",
    "block_sparse_moe.shared_experts.down_proj.q6_bias",
    "block_sparse_moe.shared_experts.down_proj.weight",
)
# Companion 1D per-row scales that stay full-row replicated alongside column-sharded weights.
COL_SCALE_SUFFIXES = (
    "self_attn.o_proj.q8_scale",
    "mlp.down_proj.q8_scale",
    "block_sparse_moe.routed_expert_up_proj.q8_scale",
)

DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
}

# DFlash2 tensor sharding rules across TP4 ranks.
DFLASH_ROW_SPLIT = (
    ".self_attn.q_b_proj.weight",
    ".self_attn.kv_b_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
)
DFLASH_COL_SPLIT = (
    "fc.weight",
    ".self_attn.o_proj.weight",
    ".mlp.down_proj.weight",
)


def raw_name(layer: int) -> str:
    return f"model-{layer + 1:05d}-of-00096.safetensors"


def read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 32 << 20:
            raise ValueError(f"invalid safetensors header size in {path}")
        hdr = json.loads(f.read(n))
    return 8 + n, hdr


def slice_2d_cols(raw_bytes: bytes, rows: int, cols: int, elem_bytes: int, rank: int) -> bytes:
    """Slice contiguous column quarter [:, rank*(cols/4) : (rank+1)*(cols/4)] of a row-major 2D tensor."""
    if cols % WORLD != 0:
        raise ValueError(f"cols {cols} not divisible by {WORLD}")
    expected = rows * cols * elem_bytes
    if len(raw_bytes) != expected:
        raise ValueError(f"byte length {len(raw_bytes)} != {expected}")
    row_stride = cols * elem_bytes
    q_bytes = row_stride // WORLD
    col_off = rank * q_bytes
    out = bytearray(rows * q_bytes)
    mv_in = memoryview(raw_bytes)
    mv_out = memoryview(out)
    for r in range(rows):
        src_start = r * row_stride + col_off
        dst_start = r * q_bytes
        mv_out[dst_start : dst_start + q_bytes] = mv_in[src_start : src_start + q_bytes]
    return bytes(out)


def slice_axis0(raw_bytes: bytes, shape: list[int], elem_bytes: int, rank: int) -> tuple[list[int], bytes]:
    """Slice contiguous row quarter along axis 0."""
    if not shape or shape[0] % WORLD != 0:
        raise ValueError(f"shape {shape} axis 0 not divisible by {WORLD}")
    total = elem_bytes
    for d in shape:
        total *= d
    if len(raw_bytes) != total:
        raise ValueError(f"byte length {len(raw_bytes)} != {total}")
    q = total // WORLD
    new_shape = [shape[0] // WORLD, *shape[1:]]
    return new_shape, raw_bytes[rank * q : (rank + 1) * q]


def _encode_safetensors_header(entries: dict) -> bytes:
    encoded = json.dumps(entries, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded


def extract_layer_col_tensors(src: Path, layer: int, rank: int) -> list[tuple[str, str, list[int], bytes]]:
    """Extract column-sharded tensors for one layer and one rank from a raw layer shard."""
    if not (0 <= rank < WORLD and 0 <= layer < LAYERS):
        raise ValueError("invalid layer or rank")
    data_base, header = read_header(src)
    prefix = f"language_model.model.layers.{layer}."
    out: list[tuple[str, str, list[int], bytes]] = []
    with src.open("rb") as f:
        for key, entry in sorted(
            ((k, v) for k, v in header.items() if k != "__metadata__"),
            key=lambda kv: kv[1]["data_offsets"][0],
        ):
            if not key.startswith(prefix):
                continue
            suffix = key[len(prefix) :]
            if suffix not in COL_SPLIT_SUFFIXES and suffix not in COL_SCALE_SUFFIXES:
                continue
            start, end = entry["data_offsets"]
            dtype = entry["dtype"]
            shape = list(entry["shape"])
            eb = DTYPE_BYTES[dtype]
            f.seek(data_base + start)
            blob = f.read(end - start)
            if len(blob) != end - start:
                raise EOFError(f"short read for {key}")
            if suffix in COL_SPLIT_SUFFIXES:
                if len(shape) != 2:
                    raise ValueError(f"expected 2D tensor for col split: {key} {shape}")
                rows, cols = shape
                sliced = slice_2d_cols(blob, rows, cols, eb, rank)
                out.append((key, dtype, [rows, cols // WORLD], sliced))
            else:
                out.append((key, dtype, shape, blob))
        _drop_cache(f.fileno())
    return out


def extract_vocab_tensors(src: Path, rank: int) -> list[tuple[str, str, list[int], bytes]]:
    """Extract vocab-sharded lm_head & embed_tokens plus replicated output norms."""
    data_base, header = read_header(src)
    out: list[tuple[str, str, list[int], bytes]] = []
    with src.open("rb") as f:
        for key, entry in sorted(
            ((k, v) for k, v in header.items() if k != "__metadata__"),
            key=lambda kv: kv[1]["data_offsets"][0],
        ):
            start, end = entry["data_offsets"]
            dtype = entry["dtype"]
            shape = list(entry["shape"])
            eb = DTYPE_BYTES[dtype]
            if key in ("language_model.lm_head.weight", "language_model.model.embed_tokens.weight"):
                total = end - start
                if shape[0] % WORLD != 0 or total % WORLD != 0:
                    raise ValueError(f"unshardable vocab tensor {key} {shape}")
                q = total // WORLD
                f.seek(data_base + start + rank * q)
                blob = f.read(q)
                if len(blob) != q:
                    raise EOFError(f"short read for {key}")
                out.append((key, dtype, [shape[0] // WORLD, *shape[1:]], blob))
            else:
                f.seek(data_base + start)
                blob = f.read(end - start)
                if len(blob) != end - start:
                    raise EOFError(f"short read for {key}")
                out.append((key, dtype, shape, blob))
    return out


def extract_dflash_tensors(src: Path, rank: int) -> list[tuple[str, str, list[int], bytes]]:
    """Extract TP4-sharded DFlash2 weights (replicated small norms & candidate codebooks)."""
    data_base, header = read_header(src)
    out: list[tuple[str, str, list[int], bytes]] = []
    with src.open("rb") as f:
        for key, entry in sorted(
            ((k, v) for k, v in header.items() if k != "__metadata__"),
            key=lambda kv: kv[1]["data_offsets"][0],
        ):
            start, end = entry["data_offsets"]
            dtype = entry["dtype"]
            shape = list(entry["shape"])
            eb = DTYPE_BYTES[dtype]
            f.seek(data_base + start)
            blob = f.read(end - start)
            if len(blob) != end - start:
                raise EOFError(f"short read for {key}")
            if key == "fc.weight" or key.endswith(DFLASH_COL_SPLIT):
                rows, cols = shape
                sliced = slice_2d_cols(blob, rows, cols, eb, rank)
                out.append((key, dtype, [rows, cols // WORLD], sliced))
            elif key.endswith(DFLASH_ROW_SPLIT):
                new_shape, sliced = slice_axis0(blob, shape, eb, rank)
                out.append((key, dtype, new_shape, sliced))
            else:
                out.append((key, dtype, shape, blob))
        _drop_cache(f.fileno())
    return out


def _drop_cache(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _stream_safetensors(tensors: list[tuple[str, str, list[int], bytes]], stream, meta_prefix: list) -> None:
    """Compute aligned safetensors header and stream header + tensors + sha256 without doubling RAM."""
    entries = {}
    pos = 0
    pads: list[int] = []
    for key, dtype, shape, blob in tensors:
        pad = (-pos) % 16
        pads.append(pad)
        pos += pad
        entries[key] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(blob)]}
        pos += len(blob)
    header = _encode_safetensors_header(entries)
    total_size = len(header) + pos
    stream.write(json.dumps([*meta_prefix, total_size]).encode() + b"\n")
    h = hashlib.sha256(header)
    stream.write(header)
    for pad, (_, _, _, blob) in zip(pads, tensors):
        if pad:
            z = b"\x00" * pad
            h.update(z)
            stream.write(z)
        mv = memoryview(blob)
        for off in range(0, len(blob), CHUNK):
            part = mv[off : off + CHUNK]
            h.update(part)
            stream.write(part)
    stream.write(h.digest())
    stream.flush()


def write_safetensors_bytes(tensors: list[tuple[str, str, list[int], bytes]]) -> bytes:
    """Serialize a list of (key, dtype, shape, bytes) into an aligned safetensors blob."""
    entries = {}
    pos = 0
    chunks: list[bytes] = []
    for key, dtype, shape, blob in tensors:
        # Pad to 16-byte alignment for vectorized CUDA loads (uint4 / BF16x8).
        pad = (-pos) % 16
        if pad:
            chunks.append(b"\x00" * pad)
            pos += pad
        entries[key] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(blob)]}
        chunks.append(blob)
        pos += len(blob)
    header = _encode_safetensors_header(entries)
    return header + b"".join(chunks)


def manifest(root: Path) -> dict:
    return checked_manifest(json.loads((root / "raw" / "hf-manifest.json").read_bytes()))


def col_target(root: Path, rank: int, kind: str) -> Path:
    return root / "tp4_v2_col" / f"rank{rank}" / f"{kind}.safetensors"


def receipt(path: Path, rank: int, kind: str, source_sha: str, sha: str) -> list:
    st = path.stat()
    return [LAYOUT, rank, kind, source_sha, st.st_size, st.st_mtime_ns, sha]


def ready(path: Path, rank: int, kind: str, source_sha: str, full: bool = False) -> bool:
    try:
        data = json.loads(path.with_suffix(".json").read_bytes())
        sha = data[-1]
        return (
            bool(re.fullmatch("[0-9a-f]{64}", sha))
            and data == receipt(path, rank, kind, source_sha, sha)
            and (not full or digest(path, True) == sha)
        )
    except (OSError, ValueError, IndexError, TypeError, KeyError):
        return False


def source_digest_for_kind(files: dict, kind: str) -> str:
    if kind == "vocab":
        return files[raw_name(LAYERS)]["lfs"]["sha256"]
    if kind == "dflash2":
        return files["dflash2/model.safetensors"]["lfs"]["sha256"]
    if kind.startswith("col-l"):
        layer = int(kind[5:])
        return files[raw_name(layer)]["lfs"]["sha256"]
    raise ValueError(f"unknown kind {kind}")


def emit_kind(root: Path, rank: int, kinds: list[str], stream) -> None:
    files = manifest(root)
    for kind in kinds:
        src_sha = source_digest_for_kind(files, kind)
        if kind == "vocab":
            src = root / "raw" / raw_name(LAYERS)
            if not verified(src, files[src.name]):
                raise ValueError(f"invalid source {src}")
            tensors = extract_vocab_tensors(src, rank)
        elif kind == "dflash2":
            src = root / "raw" / "dflash2" / "model.safetensors"
            if not verified(src, files["dflash2/model.safetensors"]):
                raise ValueError(f"invalid source {src}")
            tensors = extract_dflash_tensors(src, rank)
        elif kind.startswith("col-l"):
            layer = int(kind[5:])
            src = root / "raw" / raw_name(layer)
            if not verified(src, files[src.name]):
                raise ValueError(f"invalid source {src}")
            tensors = extract_layer_col_tensors(src, layer, rank)
        else:
            raise ValueError(f"unknown kind {kind}")
        _stream_safetensors(tensors, stream, [LAYOUT, rank, kind, src_sha])
        del tensors


def receive_kind(root: Path, rank: int, kinds: list[str], stream) -> None:
    files = manifest(root)
    for kind in kinds:
        src_sha = source_digest_for_kind(files, kind)
        dest = col_target(root, rank, kind)
        record = json.loads(stream.readline(4096))
        if record[:4] != [LAYOUT, rank, kind, src_sha] or len(record) != 5 or record[4] <= 0:
            raise ValueError(f"unexpected v2 shard header for {kind}: {record}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and ready(dest, rank, kind, src_sha):
            # Drain stream cleanly? Better fail-fast so caller skips ready shards upfront.
            raise FileExistsError(dest)
        if shutil.disk_usage(dest.parent).free < record[4] + (64 << 20):
            raise OSError("insufficient space")
        fd, tmp = tempfile.mkstemp(dir=dest.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                rem = record[4]
                while rem:
                    data = stream.read(min(CHUNK, rem))
                    if not data:
                        raise EOFError(f"short v2 stream for {kind}")
                    f.write(data)
                    rem -= len(data)
                f.flush()
                os.fsync(f.fileno())
                _drop_cache(f.fileno())
            expected = stream.read(32).hex()
            if digest(Path(tmp), True) != expected:
                raise ValueError(f"v2 sha256 verification failed for {kind}")
            stamp = receipt(Path(tmp), rank, kind, src_sha, expected)
            if dest.exists():
                dest.unlink()
            os.link(tmp, dest)
            try:
                atomic_text(dest.with_suffix(".json"), json.dumps(stamp))
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
            print("verified-v2", rank, kind, record[4], flush=True)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def all_kinds() -> list[str]:
    return [*(f"col-l{i}" for i in range(LAYERS)), "vocab", "dflash2"]


def check_v2_partition(root: Path, rank: int, full: bool = False) -> str:
    files = manifest(root)
    h = hashlib.sha256(LAYOUT.encode())
    h.update(bytes([rank]))
    for kind in all_kinds():
        path = col_target(root, rank, kind)
        src_sha = source_digest_for_kind(files, kind)
        if not ready(path, rank, kind, src_sha, full=full):
            raise ValueError(f"missing or changed v2 shard {kind} on rank {rank}")
        h.update(bytes.fromhex(json.loads(path.with_suffix(".json").read_bytes())[-1]))
    return h.hexdigest()


def build(root: Path, hosts: list[str]) -> None:
    if len(set(hosts)) != WORLD:
        raise ValueError("expected four distinct hosts in rank order")

    def cmd(host: str, action: str, rank: int, kinds: list[str] = ()) -> list[str]:
        args = [
            "python3",
            str(root / "experiments/kimi_k31/v2_pack.py"),
            action,
            str(rank),
            *kinds,
            "--root",
            str(root),
        ]
        return remote_cmd("-" if host == socket.gethostname() else host, root, args)

    missing = [
        set(subprocess.check_output(cmd(h, "pending", i), text=True).split())
        for i, h in enumerate(hosts)
    ]

    def export_shift(src: int, shift: int) -> None:
        owned_kinds = [f"col-l{i}" for i in range(CUTS[src], min(LAYERS, CUTS[src + 1]))]
        if src == WORLD - 1:
            owned_kinds.extend(["vocab", "dflash2"])
        dst = (src + shift) % WORLD
        todo = [k for k in owned_kinds if k in missing[dst]]
        if not todo:
            return
        with subprocess.Popen(
            cmd(hosts[src], "emit", dst, todo),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
        ) as sender:
            try:
                subprocess.run(
                    cmd(hosts[dst], "receive", dst, todo),
                    stdin=sender.stdout,
                    check=True,
                )
            except BaseException:
                sender.kill()
                raise
            finally:
                sender.stdout.close()
            if sender.wait() != 0:
                raise RuntimeError(f"v2 export failed from {src} to {dst}")

    with ThreadPoolExecutor(WORLD) as pool:
        for shift in range(WORLD):
            list(pool.map(lambda s: export_shift(s, shift), range(WORLD)))
    for i, h in enumerate(hosts):
        subprocess.run(cmd(h, "check", i), check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["emit", "receive", "check", "pending", "build"])
    ap.add_argument("rank", type=int, nargs="?", choices=range(4))
    ap.add_argument("kinds", nargs="*")
    ap.add_argument("--hosts", nargs=4)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.action == "build":
        if not a.hosts or a.rank is not None or not a.root.is_absolute():
            ap.error("build requires --hosts in PP order and an absolute --root")
        build(a.root, a.hosts)
        raise SystemExit(0)
    if a.rank is None:
        ap.error("supply destination rank")
    kinds = a.kinds or all_kinds()
    if a.action == "emit":
        emit_kind(a.root, a.rank, kinds, sys.stdout.buffer)
    elif a.action == "receive":
        receive_kind(a.root, a.rank, kinds, sys.stdin.buffer)
    else:
        files = manifest(a.root)
        bad = [
            k
            for k in kinds
            if not ready(col_target(a.root, a.rank, k), a.rank, k, source_digest_for_kind(files, k), a.full)
        ]
        if a.action == "check" and bad:
            raise SystemExit(f"invalid or missing v2 shards: {bad[:10]} ({len(bad)} total)")
        print(*bad)

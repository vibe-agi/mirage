"""Stream lossless TP4/EP4 shards from the existing, verified PP4 partitions."""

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

WORLD, LAYERS, LOCAL_EXPERTS = 4, 93, 224
LAYOUT = "k31-tp4-v1"
EXPERT = re.compile(r"block_sparse_moe\.experts\.(\d+)\.(.+)")
# Output rows stay intact, so each dot product still traverses the full K.
SPLIT = (
    "self_attn.q_proj.",
    "self_attn.k_proj.",
    "self_attn.v_proj.",
    "self_attn.b_proj.",
    "self_attn.g_proj.",
    "self_attn.o_proj.",
    "self_attn.f_b_proj.",
    "self_attn.q_conv1d.",
    "self_attn.k_conv1d.",
    "self_attn.v_conv1d.",
    "self_attn.q_b_proj.",
    "self_attn.kv_b_proj.",
    "mlp.",
    "block_sparse_moe.shared_experts.",
    "block_sparse_moe.routed_expert_down_proj.",
    "block_sparse_moe.routed_expert_up_proj.",
)
CHUNK = 4 << 20


def name(layer):
    return f"model-{layer + 1:05d}-of-00096.safetensors"


def layout(header, layer, rank):
    if not (0 <= rank < WORLD and 0 <= layer < LAYERS):
        raise ValueError("invalid layer or rank")
    prefix = f"language_model.model.layers.{layer}."
    pos = 0
    entries = {}
    spans = []
    for key, entry in sorted(
        ((k, v) for k, v in header.items() if k != "__metadata__"),
        key=lambda pair: pair[1]["data_offsets"][0],
    ):
        if not key.startswith(prefix):
            raise ValueError(f"unexpected layer in {key}")
        suffix = key[len(prefix) :]
        start, end = entry["data_offsets"]
        shape = list(entry["shape"])
        if start < 0 or end <= start:
            raise ValueError(f"bad span {key}")
        expert = EXPERT.fullmatch(suffix)
        if expert:
            owner, local = divmod(int(expert[1]), LOCAL_EXPERTS)
            if owner >= WORLD:
                raise ValueError("invalid expert")
            if rank != owner:
                continue
            key = prefix + f"block_sparse_moe.experts.{local}.{expert[2]}"
        elif suffix.startswith(SPLIT) or suffix in (
            "self_attn.dt_bias",
            "block_sparse_moe.gate.weight",
            "block_sparse_moe.experts.jt_kbits",
        ):
            if shape[0] % WORLD or (end - start) % WORLD:
                raise ValueError(f"unshardable {key}")
            size = (end - start) // WORLD
            start += rank * size
            end = start + size
            shape[0] //= WORLD
        if key in entries or pos % 4:
            raise ValueError("unexpected TP tensor layout")
        entries[key] = {
            "dtype": entry["dtype"],
            "shape": shape,
            "data_offsets": [pos, pos + end - start],
        }
        pos += end - start
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    encoded = json.dumps(entries, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded, spans, pos


def manifest(root):
    return checked_manifest(
        json.loads((root / "raw" / "hf-manifest.json").read_bytes())
    )


def target(root, rank, layer):
    return root / "tp4" / f"rank{rank}" / name(layer)


def emit(root, rank, layers, stream):
    files = manifest(root)
    for layer in layers:
        src = root / "raw" / name(layer)
        item = files[src.name]
        if not verified(src, item):
            raise ValueError(f"invalid source {src}")
        with src.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            if length > 16 << 20:
                raise ValueError("invalid header size")
            header, spans, size = layout(json.loads(f.read(length)), layer, rank)
            line = [LAYOUT, rank, layer, item["lfs"]["sha256"], len(header) + size]
            stream.write(json.dumps(line).encode() + b"\n")
            h = hashlib.sha256(header)
            stream.write(header)
            for first, last in spans:
                f.seek(8 + length + first)
                while first < last:
                    data = f.read(min(CHUNK, last - first))
                    if not data:
                        raise EOFError("short source tensor")
                    h.update(data)
                    stream.write(data)
                    first += len(data)
            stream.write(h.digest())
            stream.flush()


def receipt(path, rank, layer, item, sha):
    stat = path.stat()
    return [
        LAYOUT,
        rank,
        layer,
        item["lfs"]["sha256"],
        stat.st_size,
        stat.st_mtime_ns,
        sha,
    ]


def ready(path, rank, layer, item, full=False):
    try:
        data = json.loads(path.with_suffix(".json").read_bytes())
        sha = data[-1]
        return (
            bool(re.fullmatch("[0-9a-f]{64}", sha))
            and data == receipt(path, rank, layer, item, sha)
            and (not full or digest(path, True) == sha)
        )
    except (OSError, ValueError, IndexError, TypeError, KeyError):
        return False


def receive(root, rank, layers, stream):
    files = manifest(root)
    for layer in layers:
        dest = target(root, rank, layer)
        item = files[dest.name]
        record = json.loads(stream.readline(2048))
        if (
            record[:4] != [LAYOUT, rank, layer, item["lfs"]["sha256"]]
            or len(record) != 5
            or not 0 < record[4] <= item["size"]
        ):
            raise ValueError("unexpected TP shard")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        if shutil.disk_usage(dest.parent).free < record[4]:
            raise OSError("insufficient space")
        fd, path = tempfile.mkstemp(dir=dest.parent)
        try:
            with os.fdopen(fd, "wb") as f:
                remaining = record[4]
                while remaining:
                    data = stream.read(min(CHUNK, remaining))
                    if not data:
                        raise EOFError("short TP stream")
                    f.write(data)
                    remaining -= len(data)
                f.flush()
                os.fsync(f.fileno())
            expected = stream.read(32).hex()
            if digest(Path(path), True) != expected:
                raise ValueError("TP byte verification failed")
            stamp = receipt(Path(path), rank, layer, item, expected)
            os.link(path, dest)
            try:
                atomic_text(dest.with_suffix(".json"), json.dumps(stamp))
            except BaseException:
                dest.unlink()
                raise
            print("verified", rank, layer, record[4], flush=True)
        finally:
            os.unlink(path)


def check_partition(root, rank):
    files = manifest(root)
    h = hashlib.sha256(LAYOUT.encode())
    h.update(bytes([rank]))
    for layer in range(LAYERS):
        path = target(root, rank, layer)
        if not ready(path, rank, layer, files[path.name]):
            raise ValueError(f"missing or changed TP layer {layer} on rank {rank}")
        h.update(bytes.fromhex(json.loads(path.with_suffix(".json").read_bytes())[-1]))
    return h.hexdigest()


def build(root, hosts):
    """Pipeline each PP source into one TP destination at a time."""
    if len(set(hosts)) != WORLD:
        raise ValueError("expected four different hosts in rank order")

    def cmd(host, action, rank, ids=()):
        args = [
            "python3",
            str(root / "experiments/kimi_k31/tp_pack.py"),
            action,
            str(rank),
            *(str(i) for i in ids),
            "--root",
            str(root),
        ]
        return remote_cmd("-" if host == socket.gethostname() else host, root, args)

    missing = [
        set(map(int, subprocess.check_output(cmd(h, "pending", i), text=True).split()))
        for i, h in enumerate(hosts)
    ]

    def export(src):
        for shift in range(WORLD):
            dst = (src + shift) % WORLD
            ids = [
                i
                for i in range(CUTS[src], min(LAYERS, CUTS[src + 1]))
                if i in missing[dst]
            ]
            if not ids:
                continue
            with subprocess.Popen(
                cmd(hosts[src], "emit", dst, ids),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
            ) as sender:
                try:
                    subprocess.run(
                        cmd(hosts[dst], "receive", dst, ids),
                        stdin=sender.stdout,
                        check=True,
                    )
                finally:
                    sender.stdout.close()
                if sender.wait() != 0:
                    raise RuntimeError(f"TP export failed from {src} to {dst}")

    with ThreadPoolExecutor(WORLD) as pool:
        list(pool.map(export, range(WORLD)))
    for i, h in enumerate(hosts):
        subprocess.run(cmd(h, "check", i), check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["emit", "receive", "check", "pending", "build"])
    ap.add_argument("rank", type=int, nargs="?", choices=range(4))
    ap.add_argument("--hosts", nargs=4)
    ap.add_argument("layers", nargs="*", type=int, choices=range(93))
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.action == "build":
        if not a.hosts or a.rank is not None or not a.root.is_absolute():
            ap.error("build requires --hosts in PP order and an absolute shared --root")
        build(a.root, a.hosts)
        raise SystemExit(0)
    if a.rank is None:
        ap.error("supply the destination rank")
    layers = a.layers or list(range(LAYERS))
    if a.action == "emit":
        emit(a.root, a.rank, layers, sys.stdout.buffer)
    elif a.action == "receive":
        receive(a.root, a.rank, layers, sys.stdin.buffer)
    else:
        files = manifest(a.root)
        missing = [
            layer
            for layer in layers
            if not ready(
                target(a.root, a.rank, layer), a.rank, layer, files[name(layer)], a.full
            )
        ]
        if a.action == "check" and missing:
            raise SystemExit(f"invalid or missing layers {missing}")
        print(*missing)

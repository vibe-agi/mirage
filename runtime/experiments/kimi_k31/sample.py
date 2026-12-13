"""Select the real layer-1 tensors used by the deterministic MoE probe. No model code is imported."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "dealignai/Kimi-K3.1-Pro-CYBER-JANGT"
REVISION = "806d2d0c1b9ec5c0fb3e8001f6b20bfe09b911ac"
SHARD = "model-00002-of-00096.safetensors"
SAMPLE_SHA256 = "75402077b31d6f91b3c22cc321d05eeca8aae87d3b37ae9dbbfc0ddd6eedee71"
PREFIX = "language_model.model.layers.1.block_sparse_moe."
# Frozen selection for probe_input(), plus the first expert of each rate.
# Both the native program and verify.py compute the routing again.
ACTIVE = {
    305,
    210,
    846,
    811,
    554,
    667,
    388,
    558,
    681,
    664,
    579,
    629,
    753,
    617,
    244,
    344,
}
COVERAGE = {0, 1, 2, 4, 7}


def read_range(source, start, end):
    length = end - start
    if not 0 < length <= 64 << 20:
        raise ValueError(f"unexpected range {start}..{end}")
    if isinstance(source, Path):
        with source.open("rb") as f:
            f.seek(start)
            data = f.read(length)
    else:
        # --dump-header also works with curl 7.81 on Ubuntu 22.04.
        with tempfile.TemporaryFile() as headers:
            data = subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "2",
                    "--max-time",
                    "120",
                    "--range",
                    f"{start}-{end - 1}",
                    "--max-filesize",
                    str(max(65536, length)),
                    "-D",
                    "/dev/stderr",
                    source,
                ],
                stderr=headers,
            )
            headers.seek(0)
            last = (
                headers.read()
                .replace(b"\r\n", b"\n")
                .strip()
                .split(b"\n\n")[-1]
                .lower()
                .splitlines()
            )
        if (
            not last
            or last[0].split()[1:2] != [b"206"]
            or not any(
                line.startswith(f"content-range: bytes {start}-{end - 1}/".encode())
                for line in last
            )
        ):
            raise ValueError(f"wrong HTTP range for {start}..{end}")
    if len(data) != length:
        raise ValueError(f"short read at {start}")
    return data


def extract(source):
    (length,) = struct.unpack("<Q", read_range(source, 0, 8))
    base = 8 + length
    header = json.loads(read_range(source, 8, base))
    selected = {}
    for name, info in header.items():
        if not name.startswith(PREFIX):
            continue
        suffix = name[len(PREFIX) :].split(".")
        if (
            suffix[0] == "experts"
            and suffix[1].isdecimal()
            and int(suffix[1]) not in ACTIVE | COVERAGE
        ):
            continue
        selected[name] = info
    if len(selected) != 208:
        raise ValueError(
            f"expected 208 tensors from the pinned layer-1 shard, found {len(selected)}"
        )

    # Merge adjacent tensors but bound peak range size, even on a full 4.8 GB layer.
    groups = []
    for name in sorted(selected, key=lambda n: selected[n]["data_offsets"][0]):
        start, end = selected[name]["data_offsets"]
        if start < 0 or end <= start:
            raise ValueError(f"invalid offsets for {name}")
        if groups and groups[-1][1] == start and end - groups[-1][0] <= 48 << 20:
            groups[-1][1] = end
            groups[-1][2].append(name)
        else:
            groups.append([start, end, [name]])

    def read_group(group):
        start, end, names = group
        buf = memoryview(read_range(source, base + start, base + end))
        result = {}
        for k in names:
            lo, hi = selected[k]["data_offsets"]
            result[k] = buf[lo - start : hi - start]
        return result

    blobs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for group in pool.map(read_group, groups):
            blobs.update(group)
    return selected, blobs


def partition(name, rank):
    tail = name[len(PREFIX) :].split(".")
    if tail[0] == "experts":
        return not tail[1].isdecimal() or (
            int(tail[1]) in ACTIVE and int(tail[1]) // 224 == rank
        )
    # Only rank 0 runs the post-reduction expansion and shared experts.
    return rank == 0 or tail[0] in ("gate", "routed_expert_down_proj")


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ergo" / "scripts"))
    from build_ergo_uncensored_308 import write_small_safetensors

    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--endpoint", default="https://huggingface.co")
    source.add_argument(
        "--local", type=Path, help="a local layer 1 shard or the compact sample"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--split", action="store_true", help="also create four routed-expert partitions"
    )
    a = p.parse_args()
    src = a.local or f"{a.endpoint.rstrip('/')}/{REPO}/resolve/{REVISION}/{SHARD}"
    dst = a.out / "sample.safetensors"
    if a.local and a.local.resolve() == dst.resolve():
        p.error("choose an output directory distinct from the input sample")
    header, blobs = extract(src)
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out) as d:
        staged = Path(d) / dst.name
        write_small_safetensors(staged, header, blobs)
        digest = hashlib.sha256()
        with staged.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != SAMPLE_SHA256:
            raise ValueError("sample differs from the pinned checkpoint fixture")
        staged.replace(dst)
    print("sha256", digest.hexdigest(), dst)
    if a.split:
        for rank in range(4):
            part = {k: v for k, v in header.items() if partition(k, rank)}
            write_small_safetensors(a.out / f"rank{rank}.safetensors", part, blobs)


if __name__ == "__main__":
    main()

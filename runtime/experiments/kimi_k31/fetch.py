"""Fetch one contiguous K3.1 pipeline partition from a pinned public revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sample import REPO, REVISION, read_range

# Files 1..93 hold transformer blocks. File 94 contains the vocabulary head.
CUTS = (0, 24, 48, 72, 94)
CHUNK = 32 << 20
# Canonical list of the 106 accepted files at REVISION. Exclude volatile
# Hub metadata and file ordering, while pinning actual content identities.
MANIFEST_SHA256 = "eedf9c0a90c3f001da8ec98bbc00a8ea903f6cb53e8e4b719042ec7e60158839"


def atomic_text(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def checked_manifest(manifest):
    if manifest["sha"] != REVISION or manifest["id"] != REPO:
        raise ValueError("wrong repository or revision")
    files = {x["rfilename"]: x for x in manifest["siblings"]}
    entries = {}
    for rank in range(4):
        for name in plan(rank):
            item = files[name]
            entries[name] = [
                item["size"],
                item["lfs"]["sha256"] if item.get("lfs") else item["blobId"],
            ]
    if manifest_hash(entries) != MANIFEST_SHA256:
        raise ValueError("Kimi checkpoint manifest mismatch")
    return files


def manifest_hash(entries):
    return hashlib.sha256(
        json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def plan(rank):
    first, end = CUTS[rank : rank + 2]
    names = ["config.json", "jangt_config.json"]
    if rank == 0:
        names += [
            "tokenizer_config.json",
            "preprocessor_config.json",
            "generation_config.json",
            "tiktoken.model",
            "LICENSE",
            "LICENSE.upstream",
        ]
    ids = list(range(first + 1, end + 1))
    if rank == 0:
        ids = [1, 4, 2, 3, 95, 96] + ids[4:]
    if rank == 3:
        ids = [94] + ids[:-1]
    for i in ids:
        names.append(f"model-{i:05d}-of-00096.safetensors")
        if i == 94:
            names.append("dflash2/config.json")
            names.append("dflash2/model.safetensors")
    return names


def digest(path, lfs):
    h = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(target, entry):
    size = entry["size"]
    lfs = entry.get("lfs")
    expected = lfs["sha256"] if lfs else entry["blobId"]
    receipt = target.with_name(target.name + ".verified")
    if target.is_file() and target.stat().st_size == size:
        if (
            receipt.is_file()
            and receipt.read_text() == f"{expected} {target.stat().st_mtime_ns}"
        ):
            return True
        if digest(target, lfs) == expected:
            atomic_text(receipt, f"{expected} {target.stat().st_mtime_ns}")
            return True
    return False


def fetch(url, target, entry, workers):
    target.parent.mkdir(parents=True, exist_ok=True)
    if verified(target, entry):
        return
    size = entry["size"]
    lfs = entry.get("lfs")
    expected = lfs["sha256"] if lfs else entry["blobId"]
    receipt = target.with_name(target.name + ".verified")
    part = target.with_name(target.name + ".part")
    resume = part.with_suffix(".ranges")
    reserved = part.stat().st_blocks * 512 if part.exists() else 0
    if shutil.disk_usage(target.parent).free < max(size - reserved, 0):
        raise OSError("not enough disk space for " + target.name)
    if size < (8 << 20):
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "120",
                "--retry",
                "3",
                "--max-filesize",
                str(max(size, 65536)),
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
    else:
        ranges = range(0, size, CHUNK)
        done = set()
        if resume.is_file() and part.is_file() and part.stat().st_size == size:
            state = json.loads(resume.read_text())
            if state["sha"] == expected and state["chunk"] == CHUNK:
                done = set(state["done"])
        with part.open("r+b" if part.exists() else "w+b") as f:
            f.truncate(size)

            def get(start):
                data = read_range(url, start, min(start + CHUNK, size))
                buf = memoryview(data)
                while buf:
                    n = os.pwrite(f.fileno(), buf, start)
                    if n == 0:
                        raise OSError("short local write")
                    buf = buf[n:]
                    start += n

            with ThreadPoolExecutor(workers) as pool:
                futures = {pool.submit(get, r): r for r in ranges if r not in done}
                for future in as_completed(futures):
                    future.result()
                    done.add(futures[future])
                    if len(done) % 8 == 0 or len(done) == len(ranges):
                        os.fsync(f.fileno())
                        atomic_text(
                            resume,
                            json.dumps(
                                {"sha": expected, "chunk": CHUNK, "done": sorted(done)}
                            ),
                        )
                        print(f"{target.name} {len(done)}/{len(ranges)}", flush=True)
    if part.stat().st_size != size or digest(part, lfs) != expected:
        resume.unlink(missing_ok=True)
        raise ValueError(f"integrity check failed for {target.name}")
    with part.open("rb") as f:
        os.fsync(f.fileno())
    part.replace(target)
    resume.unlink(missing_ok=True)
    atomic_text(receipt, f"{expected} {target.stat().st_mtime_ns}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank", type=int, choices=range(4))
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--endpoint", default="https://huggingface.co")
    a = p.parse_args()
    host = a.endpoint.rstrip("/")
    manifest = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "45",
                f"{host}/api/models/{REPO}/revision/{REVISION}?blobs=true",
            ]
        )
    )
    files = checked_manifest(manifest)
    a.dest.mkdir(parents=True, exist_ok=True)
    atomic_text(a.dest / "hf-manifest.json", json.dumps(manifest))
    todo = plan(a.rank)
    for attempt in range(5):
        retry = []
        for name in todo:
            try:
                fetch(
                    f"{host}/{REPO}/resolve/{REVISION}/{name}",
                    a.dest / name,
                    files[name],
                    a.workers,
                )
                print("verified", name, flush=True)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                print("retry later", name, type(exc).__name__, flush=True)
                retry.append(name)
        if not retry:
            print("complete", a.rank, flush=True)
            return
        todo = retry
        time.sleep(5 * (attempt + 1))
    raise SystemExit("unavailable files: " + ", ".join(todo))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Disk-friendly multi-range resumable HuggingFace/hf-mirror downloader (stdlib only).

Designed for 4x DGX Spark NVMe longevity & maximum throughput on per-stream throttled mirrors:
- Splits large files into 32 MiB ranges fetched in parallel (default 16 workers).
- Writes directly into pre-allocated .part files via os.pwrite (zero temp copies, zero fragmentation).
- Persists chunk resume state in a compact bitmap JSON updated every ~256 MiB.
- Handles HTTP 429 / Retry-After with shared global cooldown and single-flight CDN redirect refresh.
- Verifies exact LFS SHA256 before atomic os.replace into final destination.
- Emits structured progress JSON for monitoring without log spam.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import email.utils
import hashlib
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CHUNK_SIZE = 32 * 1024 * 1024  # 32 MiB per range request
USER_AGENT = "mirage-hf-fetch/1.1"


class RateLimitCooldown:
    """Thread-safe shared cooldown so all workers pause together on HTTP 429."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._until = 0.0

    def wait(self) -> None:
        while True:
            with self._lock:
                rem = self._until - time.monotonic()
            if rem <= 0:
                return
            time.sleep(min(rem, 5.0))

    def bump(self, delay_s: float) -> None:
        target = time.monotonic() + max(0.0, delay_s)
        with self._lock:
            if target > self._until:
                self._until = target


def _parse_retry_after(headers) -> Optional[float]:
    if headers is None:
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    raw = str(raw).strip()
    try:
        return max(5.0, min(float(raw), 300.0))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(5.0, min(delta, 300.0))
    except Exception:  # noqa: BLE001
        return None


def _is_http_status(exc: Exception, codes: Tuple[int, ...]) -> bool:
    return isinstance(exc, urllib.error.HTTPError) and exc.code in codes


def _retry_delay(exc: Exception, attempt: int) -> Tuple[float, bool]:
    """Return (sleep_seconds, is_rate_limited)."""
    if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
        ra = _parse_retry_after(getattr(exc, "headers", None))
        base = min(15.0 * (2 ** min(attempt, 4)), 180.0)
        return max(ra or 0.0, base) + random.uniform(0.5, 3.0), True
    if isinstance(exc, urllib.error.HTTPError) and exc.code in (500, 502, 503, 504):
        return min(3.0 * (2 ** min(attempt, 5)), 60.0) + random.uniform(0.2, 2.0), False
    return min(2.0 * (2 ** min(attempt, 5)), 45.0) + random.uniform(0.1, 1.5), False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def fetch_manifest(
    repo: str,
    endpoint: str,
    exclude_prefixes: Tuple[str, ...],
    cooldown: Optional[RateLimitCooldown] = None,
    max_attempts: int = 15,
) -> List[Tuple[str, int, str]]:
    url = f"{endpoint.rstrip('/')}/api/models/{repo}?blobs=true"
    headers = {"User-Agent": USER_AGENT}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    meta = None
    for attempt in range(max_attempts):
        if cooldown is not None:
            cooldown.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                meta = json.loads(r.read().decode("utf-8"))
            break
        except Exception as exc:  # noqa: BLE001
            if attempt + 1 >= max_attempts:
                raise RuntimeError(f"fetch_manifest({repo}): {exc}") from exc
            delay, rate_limited = _retry_delay(exc, attempt)
            if rate_limited and cooldown is not None:
                cooldown.bump(delay)
            print(
                f"[retry] manifest {repo}: {exc} -> sleeping {delay:.1f}s (attempt {attempt + 1}/{max_attempts})",
                flush=True,
            )
            time.sleep(delay)
    assert meta is not None
    out: List[Tuple[str, int, str]] = []
    for s in meta.get("siblings", []):
        name = s["rfilename"]
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        size = int(s.get("size") or (s.get("lfs") or {}).get("size") or 0)
        sha = str((s.get("lfs") or {}).get("sha256") or "")
        out.append((name, size, sha))
    # Download small metadata/config files first, then sorted shards.
    out.sort(key=lambda x: (x[1] > 4 * 1024 * 1024, x[0]))
    return out


def resolve_redirect_url(
    url: str,
    headers: Dict[str, str],
    cooldown: Optional[RateLimitCooldown] = None,
    max_attempts: int = 15,
) -> Tuple[str, int]:
    """Follow HF/mirror redirects once via a 1-byte Range request with 429 backoff."""
    h = dict(headers)
    h["Range"] = "bytes=0-0"
    for attempt in range(max_attempts):
        if cooldown is not None:
            cooldown.wait()
        try:
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=60) as resp:
                final_url = resp.geturl()
                cr = resp.headers.get("Content-Range") or ""
                total = 0
                if "/" in cr:
                    try:
                        total = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        total = 0
                if total == 0:
                    cl = resp.headers.get("Content-Length") or "0"
                    try:
                        total = int(cl)
                    except ValueError:
                        total = 0
                resp.read()
                return final_url, total
        except Exception as exc:  # noqa: BLE001
            if attempt + 1 >= max_attempts:
                raise RuntimeError(f"resolve_redirect_url({url}): {exc}") from exc
            delay, rate_limited = _retry_delay(exc, attempt)
            if rate_limited and cooldown is not None:
                cooldown.bump(delay)
            print(
                f"[retry] redirect {url.rsplit('/', 1)[-1]}: {exc} -> sleeping {delay:.1f}s "
                f"(attempt {attempt + 1}/{max_attempts})",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"resolve_redirect_url({url}): exhausted retries")


def download_small_file(
    url: str,
    target: Path,
    expected_size: int,
    expected_sha: str,
    headers: Dict[str, str],
    cooldown: Optional[RateLimitCooldown] = None,
    max_attempts: int = 12,
) -> None:
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(max_attempts):
        if cooldown is not None:
            cooldown.wait()
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if expected_size and len(data) != expected_size:
                raise RuntimeError(f"size {len(data)} != {expected_size}")
            if expected_sha:
                got = hashlib.sha256(data).hexdigest()
                if got != expected_sha:
                    raise RuntimeError(f"sha256 {got[:12]} != {expected_sha[:12]}")
            part.write_bytes(data)
            os.replace(part, target)
            return
        except Exception as exc:  # noqa: BLE001
            if attempt + 1 >= max_attempts:
                raise RuntimeError(f"{target.name}: {exc}") from exc
            delay, rate_limited = _retry_delay(exc, attempt)
            if rate_limited and cooldown is not None:
                cooldown.bump(delay)
            if rate_limited or attempt >= 2:
                print(
                    f"[retry] {target.name}: {exc} -> sleeping {delay:.1f}s "
                    f"(attempt {attempt + 1}/{max_attempts})",
                    flush=True,
                )
            time.sleep(delay)


def download_large_file(
    url: str,
    target: Path,
    expected_size: int,
    expected_sha: str,
    headers: Dict[str, str],
    workers: int,
    progress_cb,
    chunk_size: int = CHUNK_SIZE,
    cooldown: Optional[RateLimitCooldown] = None,
) -> None:
    part = target.with_suffix(target.suffix + ".part")
    state_path = target.with_suffix(target.suffix + ".chunks.json")
    cooldown = cooldown or RateLimitCooldown()

    # Resolve total size if manifest omitted it.
    direct_url, probed_size = resolve_redirect_url(url, headers, cooldown=cooldown)
    size = expected_size or probed_size
    if size <= 0:
        download_small_file(url, target, expected_size, expected_sha, headers, cooldown=cooldown)
        return

    n_chunks = (size + chunk_size - 1) // chunk_size
    done_chunks = set()
    if part.exists() and part.stat().st_size == size and state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            if st.get("size") == size and st.get("chunk_size") == chunk_size:
                done_chunks = set(int(x) for x in st.get("done", []))
        except Exception:  # noqa: BLE001
            done_chunks = set()

    fd = os.open(str(part), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        cur_size = os.fstat(fd).st_size
        if cur_size != size:
            os.ftruncate(fd, size)
            done_chunks.clear()

        todo = [i for i in range(n_chunks) if i not in done_chunks]
        lock = threading.Lock()
        redirect_lock = threading.Lock()
        url_holder = [direct_url]
        url_version = [0]
        completed_since_flush = [0]
        flush_every = max(4, (256 * 1024 * 1024) // max(1, chunk_size))
        bytes_done_local = [sum(min(chunk_size, size - i * chunk_size) for i in done_chunks)]
        t_file_start = time.monotonic()
        bytes_new = [0]

        def flush_state() -> None:
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"size": size, "chunk_size": chunk_size, "done": sorted(done_chunks)}),
                encoding="utf-8",
            )
            os.replace(tmp, state_path)

        def refresh_direct_url(seen_ver: int) -> str:
            with redirect_lock:
                if url_version[0] == seen_ver:
                    new_url, _ = resolve_redirect_url(url, headers, cooldown=cooldown)
                    url_holder[0] = new_url
                    url_version[0] += 1
                return url_holder[0]

        def fetch_chunk(idx: int) -> None:
            b0 = idx * chunk_size
            b1 = min(size, b0 + chunk_size) - 1
            need = b1 - b0 + 1
            max_attempts = 15
            for attempt in range(max_attempts):
                cooldown.wait()
                with redirect_lock:
                    use_url = url_holder[0]
                    seen_ver = url_version[0]
                try:
                    h = dict(headers)
                    h["Range"] = f"bytes={b0}-{b1}"
                    req = urllib.request.Request(use_url, headers=h)
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        status = getattr(resp, "status", 200)
                        if status not in (200, 206):
                            raise RuntimeError(f"HTTP {status}")
                        bufs = []
                        got = 0
                        while got < need:
                            b = resp.read(min(1024 * 1024, need - got))
                            if not b:
                                break
                            bufs.append(b)
                            got += len(b)
                        raw = b"".join(bufs)
                        if status == 200:
                            raw = raw[b0 : b1 + 1]
                        if len(raw) != need:
                            raise RuntimeError(f"short chunk {idx}: {len(raw)} != {need}")
                    os.pwrite(fd, raw, b0)
                    with lock:
                        done_chunks.add(idx)
                        bytes_done_local[0] += need
                        bytes_new[0] += need
                        completed_since_flush[0] += 1
                        if completed_since_flush[0] >= flush_every:
                            flush_state()
                            completed_since_flush[0] = 0
                            dt = max(0.001, time.monotonic() - t_file_start)
                            progress_cb(target.name, bytes_done_local[0], size, bytes_new[0] / dt)
                    return
                except Exception as exc:  # noqa: BLE001
                    if attempt + 1 >= max_attempts:
                        raise RuntimeError(f"{target.name} chunk {idx}: {exc}") from exc
                    delay, rate_limited = _retry_delay(exc, attempt)
                    if rate_limited:
                        cooldown.bump(delay)
                        print(
                            f"[retry] {target.name} chunk {idx}: HTTP 429 -> cooldown {delay:.1f}s "
                            f"(attempt {attempt + 1}/{max_attempts})",
                            flush=True,
                        )
                    elif _is_http_status(exc, (401, 403, 410)) or attempt >= 2:
                        if attempt >= 2:
                            print(
                                f"[retry] {target.name} chunk {idx}: {exc} -> refresh CDN URL & sleep {delay:.1f}s "
                                f"(attempt {attempt + 1}/{max_attempts})",
                                flush=True,
                            )
                        time.sleep(min(delay, 15.0))
                        refresh_direct_url(seen_ver)
                        continue
                    time.sleep(delay)

        if todo:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(fetch_chunk, i) for i in todo]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
            flush_state()
    finally:
        os.close(fd)

    if expected_sha:
        got_sha = sha256_file(part)
        if got_sha != expected_sha:
            part.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            raise RuntimeError(f"{target.name}: SHA256 mismatch {got_sha[:12]} != {expected_sha[:12]}")

    os.replace(part, target)
    state_path.unlink(missing_ok=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Multi-range resumable HF downloader")
    p.add_argument("--repo", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--chunk-mb", type=int, default=32)
    p.add_argument("--file-delay", type=float, default=2.0)
    p.add_argument("--exclude", default="tools/")
    p.add_argument("--progress-file", default="")
    args = p.parse_args()

    chunk_size = max(1, args.chunk_mb) * 1024 * 1024
    cooldown = RateLimitCooldown()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    excludes = tuple(x for x in args.exclude.split(",") if x)
    files = fetch_manifest(args.repo, args.endpoint, excludes, cooldown=cooldown)
    total_bytes = sum(x[1] for x in files)
    done_bytes = 0
    done_files = 0
    headers = {"User-Agent": USER_AGENT}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    t_all = time.monotonic()
    prog_path = Path(args.progress_file) if args.progress_file else None

    def write_progress(cur_file: str, cur_done: int, cur_size: int, cur_bps: float) -> None:
        if prog_path is None:
            return
        payload = {
            "repo": args.repo,
            "dest": str(dest),
            "files_done": done_files,
            "files_total": len(files),
            "bytes_done": done_bytes + cur_done,
            "bytes_total": total_bytes,
            "pct": round(100.0 * (done_bytes + cur_done) / max(1, total_bytes), 2),
            "current_file": cur_file,
            "current_file_pct": round(100.0 * cur_done / max(1, cur_size), 1),
            "speed_mb_s": round(cur_bps / 1e6, 2),
            "elapsed_s": round(time.monotonic() - t_all, 1),
            "updated_ts": time.time(),
        }
        tmp = prog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, prog_path)

    print(
        f"[{args.repo}] {len(files)} files, {total_bytes/1e9:.2f} GB -> {dest} "
        f"(workers={args.workers}, chunk={args.chunk_mb} MiB)",
        flush=True,
    )

    for idx, (name, size, sha) in enumerate(files, start=1):
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and (size == 0 or target.stat().st_size == size):
            done_bytes += target.stat().st_size
            done_files += 1
            write_progress(name, 0, size, 0.0)
            continue

        t0 = time.monotonic()
        url = f"{args.endpoint.rstrip('/')}/{args.repo}/resolve/main/{name}"
        if size <= chunk_size * 2:
            download_small_file(url, target, size, sha, headers, cooldown=cooldown)
        else:
            download_large_file(
                url,
                target,
                size,
                sha,
                headers,
                args.workers,
                write_progress,
                chunk_size=chunk_size,
                cooldown=cooldown,
            )
        dt = max(0.001, time.monotonic() - t0)
        fsize = target.stat().st_size
        done_bytes += fsize
        done_files += 1
        write_progress(name, 0, fsize, fsize / dt)
        print(
            f"[{done_files}/{len(files)}] {name}: {fsize/1e6:.1f} MB in {dt:.1f}s "
            f"({fsize/1e6/dt:.2f} MB/s) | total {done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB "
            f"({100.0*done_bytes/max(1,total_bytes):.1f}%)",
            flush=True,
        )
        if args.file_delay > 0 and idx < len(files):
            time.sleep(args.file_delay)

    print(f"[{args.repo}] COMPLETE: {done_files}/{len(files)} files, {done_bytes/1e9:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

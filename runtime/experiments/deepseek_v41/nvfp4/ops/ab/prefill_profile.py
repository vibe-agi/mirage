#!/usr/bin/env python3
"""Summarize a single 0:N layer/ced prefill gate from an nsys SQLite export.

The GPU window starts at expand_rows, after the embedding all-reduce, and
ends at the first greedy argmax (the probe's final prompt token). Entry
embedding/collective time is reported separately because it can wait for
the other rank's activation. State hashing and the subsequent generated
token are excluded. This window is not the gate's host wall timer.
Kernel/API totals can overlap; only gpu_busy_ms uses interval union.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3


def union_ns(intervals):
    total = 0
    stop = None
    for start, end in sorted(intervals):
        if stop is None or start > stop:
            total += end - start
        elif end > stop:
            total += end - stop
        stop = max(stop or end, end)
    return total


def summarize(path):
    path = Path(path)
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
        kernels = db.execute(
            "SELECT k.start,k.end,s.value,k.streamId FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"
        ).fetchall()
        embeds = [a for a, _, name, _ in kernels if name == "embed_rows"]
        if len(embeds) != 1:
            raise ValueError("expected one prefix=0 layer/ced case (one embed_rows)")
        entry = embeds[0]
        expands = [a for a, _, name, _ in kernels if name == "expand_rows"]
        if len(expands) != 1 or expands[0] < entry:
            raise ValueError("expected one expand_rows after the embedding collective")
        start = expands[0]
        entry_collective_ns = sum(b - a for a, b, name, _ in kernels
                                  if entry <= a and b <= start and name.startswith("nccl"))
        ends = [b for a, b, name, _ in kernels
                if name == "deepseek_v41_greedy_argmax" and a >= start]
        if not ends:
            raise ValueError("missing final prompt argmax; incomplete GPU trace")
        end = ends[0]
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        busy = []
        by_kernel = defaultdict(lambda: [0, 0])
        for a, b, name, _ in kernels:
            a, b = max(a, start), min(b, end)
            if a >= b:
                continue
            by_kernel[name][0] += 1
            by_kernel[name][1] += b - a
            busy.append((a, b))
        copies = defaultdict(lambda: [0, 0, 0])
        for table in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table not in tables:
                continue
            kind = "copyKind" if table.endswith("MEMCPY") else "-1"
            for a, b, size, copy_kind in db.execute(
                    f"SELECT start,end,bytes,{kind} FROM {table} WHERE end>? AND start<?",
                    (start, end)):
                a, b = max(a, start), min(b, end)
                busy.append((a, b))
                row = copies[f"{table.rsplit('_', 1)[1]}:{copy_kind}"]
                row[0] += 1
                row[1] += b - a
                row[2] += size
        apis = defaultdict(lambda: [0, 0])
        if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
            for a, b, name in db.execute(
                    "SELECT r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                    "JOIN StringIds s ON s.id=r.nameId WHERE r.start>=? AND r.end<=?", (start, end)):
                apis[name][0] += 1
                apis[name][1] += b - a
        acquire = defaultdict(lambda: [0, 0])
        if "NVTX_EVENTS" in tables:
            for a, b, name in db.execute(
                    "SELECT start,end,text FROM NVTX_EVENTS WHERE start>=? AND end<=? "
                    "AND text LIKE 'expert_%'", (start, end)):
                acquire[name][0] += 1
                acquire[name][1] += b - a
    def rows(values):
        return [{"name": name, "calls": count, "total_ms": ns / 1e6}
                for name, (count, ns) in sorted(values.items(), key=lambda item: -item[1][1])]
    busy_ns = union_ns(busy)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "sqlite": {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()},
        "scope": "expand_rows after embedding all-reduce through first greedy argmax; single prefix=0 gate",
        "entry_ms": (start - entry) / 1e6,
        "entry_collective_ms": entry_collective_ns / 1e6,
        "window_start_ns": start, "window_end_ns": end,
        "gpu_window_ms": (end - start) / 1e6, "gpu_busy_ms": busy_ns / 1e6,
        "gpu_idle_ms": (end - start - busy_ns) / 1e6,
        "kernels": rows(by_kernel), "runtime_apis": rows(apis), "expert_ranges": rows(acquire),
        "copies": [{"kind": key, "calls": count, "total_ms": ns / 1e6, "bytes": size}
                   for key, (count, ns, size) in sorted(copies.items())],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.sqlite), indent=2))

#!/usr/bin/env python3
"""Table of a rdma_probe_4host.sh run: per (op, bytes) NCCL vs RDMA, eager p50/p99/mean us and the graph per-call
us, with the digest checks (every rank equal; NCCL == RDMA for the same inputs).

  rdma_probe_table.py OUT_DIR [--rank R]   (default: rank 0's latencies; digests are checked over every rank)

P1a: runs with other modes (bulk, ncclwide: the driver's MODES) also get a per-mode table of the back-to-back
mean us and out_gbs (gathered output GB/s), and the digest check spans every mode.
"""
import glob
import json
import os
import sys


def load(out_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*-rank*.log"))):
        mode = os.path.basename(path).split("-rank")[0]
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                row["transport"] = row.get("mode", mode)
                row["mode"] = mode  # the driver's mode (nccl, rdma, bulk, ncclwide), from the file name
                rows.append(row)
    return rows


def main():
    out_dir = sys.argv[1]
    rank = 0
    if "--rank" in sys.argv:
        rank = int(sys.argv[sys.argv.index("--rank") + 1])
    rows = load(out_dir)
    by = {}
    for r in rows:
        if "op" not in r or r["op"].startswith("layer"):
            continue
        by.setdefault((r["op"], r["bytes"]), {}).setdefault(r["mode"], []).append(r)
    problems = []
    print(f"{'op':14} {'bytes':>8} | {'nccl p50':>8} {'p99':>8} {'mean':>8} | {'rdma p50':>8} {'p99':>8} {'mean':>8} | {'speedup':>7} | digests")
    for (op, nbytes), modes in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        cells = {}
        digest_ok = []
        for mode in ("nccl", "rdma"):
            runs = modes.get(mode, [])
            mine = [r for r in runs if r.get("rank") == rank]
            if mine and "error" not in mine[0]:
                r = mine[0]
                if op.endswith("_graph"):
                    cells[mode] = (r["per_call_us"], float("nan"), r["per_call_us"])
                else:
                    cells[mode] = (r["p50_us"], r["p99_us"], r["mean_us"])
            elif mine:
                cells[mode] = mine[0]["error"]
            digests = {r.get("digest") for r in runs if "digest" in r}
            if len(digests) > 1:
                problems.append(f"{op} {nbytes} {mode}: ranks differ {sorted(digests)}")
            digest_ok.append((mode, digests))
        both = [d for _, d in digest_ok if d]
        same = all(d == both[0] for d in both) if both else True
        if not same:
            problems.append(f"{op} {nbytes}: nccl and rdma differ {digest_ok}")
        def fmt(mode):
            c = cells.get(mode)
            if c is None:
                return f"{'-':>8} {'-':>8} {'-':>8}"
            if isinstance(c, str):
                return f"{c[:26]:>26}"
            return f"{c[0]:8.1f} {c[1]:8.1f} {c[2]:8.1f}"
        speed = ""
        if isinstance(cells.get("nccl"), tuple) and isinstance(cells.get("rdma"), tuple):
            speed = f"{cells['nccl'][0] / cells['rdma'][0]:6.2f}x"
        print(f"{op:14} {nbytes:8d} | {fmt('nccl')} | {fmt('rdma')} | {speed:>7} | "
              f"{'equal' if same and all(len(d) <= 1 for _, d in digest_ok) else 'DIFFER'}")
    extra = sorted({r["mode"] for r in rows} - {"nccl", "rdma"})
    if extra:
        # P1a: every mode's back-to-back mean (us) and gathered output GB/s, one digest per (op, bytes).
        modes = [m for m in ("nccl", "rdma") if any(r["mode"] == m for r in rows)] + extra
        print("\n" + f"{'op':14} {'bytes':>9} | " + " | ".join(f"{m + ' mean':>14} {'GB/s':>6}" for m in modes)
              + " | digests")
        for (op, nbytes), by_mode in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if op.endswith("_graph"):
                continue
            cells, digests = [], set()
            for m in modes:
                mine = [r for r in by_mode.get(m, []) if r.get("rank") == rank and "mean_us" in r]
                digests |= {r.get("digest") for r in by_mode.get(m, []) if "digest" in r}
                if mine:
                    cells.append(f"{mine[0]['mean_us']:14.1f} {mine[0].get('out_gbs', float('nan')):6.2f}")
                else:
                    cells.append(f"{'-':>14} {'-':>6}")
            if len(digests) > 1:
                problems.append(f"{op} {nbytes}: modes or ranks differ {sorted(digests)}")
            print(f"{op:14} {nbytes:9d} | " + " | ".join(cells) + f" | {'equal' if len(digests) <= 1 else 'DIFFER'}")
    layers = [r for r in rows if r.get("op", "").startswith("layer") and r.get("rank") == rank]
    if layers:
        print(f"\n{'layer bench':14} {'bytes':>8} | {'mode':>5} | {'kernels':>7} {'gathers':>7} | {'eager us/layer':>14} {'graph us/layer':>14} | recovered")
        for r in sorted(layers, key=lambda r: (r["op"], r["bytes"], r["mode"])):
            if "error" in r:
                print(f"{r['op']:14} {r['bytes']:8d} | {r['mode']:>5} | capture refused: {r['error'][:40]} (eager {r['eager_layer_us']:.1f})")
                continue
            print(f"{r['op']:14} {r['bytes']:8d} | {r['mode']:>5} | {r['kernels']:7d} {r['gathers']:7d} | "
                  f"{r['eager_layer_us']:14.1f} {r['graph_layer_us']:14.1f} | {r['eager_layer_us'] - r['graph_layer_us']:8.1f}")
    inits = [r for r in rows if r.get("event") == "init"]
    for r in inits:
        if r.get("ring"):
            print(f"rank {r['rank']} {r['mode']}: init {r['seconds']:.1f} s; {r['ring']}")
        if r.get("bulk"):
            print(f"rank {r['rank']} {r['mode']}: {r['bulk']}")
    finishes = [r for r in rows if r.get("event") == "finish"]
    print(f"finish lines: {len(finishes)} (4 per mode expected); proofs per mode: "
          + ", ".join(f"{m}={sorted({r['proof'] for r in finishes if r['mode'] == m})}"
                      for m in sorted({r['mode'] for r in finishes})))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

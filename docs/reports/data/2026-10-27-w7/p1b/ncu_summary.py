#!/usr/bin/env python3
"""ncu_summary.py RAW.csv... : one line per profiled kernel from `ncu --import R --page raw --csv` (GB10 has no
DRAM counters: L2 hit rate and memory throughput stand in)."""
import csv, re, sys
M = {"dur": "gpu__time_duration.sum", "sm%": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
     "mem%": "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
     "l2hit%": "lts__t_sector_hit_rate.pct", "warps%": "sm__warps_active.avg.pct_of_peak_sustained_active",
     "tensor%": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
     "fma%": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"}
STALL = "smsp__average_warps_issue_stalled_"
for path in sys.argv[1:]:
    rows = list(csv.reader(open(path)))
    h = rows[0]; idx = {k: i for i, k in enumerate(h)}
    print("==", path.rsplit("/", 1)[-1], "(dur in", rows[1][idx[M["dur"]]] + ")")
    for r in rows[2:]:
        if len(r) != len(h): continue
        name = r[idx["Kernel Name"]]
        short = re.sub(r"\(.*", "", name).split("::")[-1][:28]
        def f(k):
            try: return float(r[idx[k]].replace(",", ""))
            except (KeyError, ValueError): return float("nan")
        vals = {k: f(v) for k, v in M.items()}
        stalls = sorted(((f(k), k[len(STALL):].replace("_per_issue_active.ratio", "")) for k in h
                         if k.startswith(STALL) and k.endswith("_per_issue_active.ratio")), reverse=True)[:3]
        print(f"{short:28} grid {r[idx['Grid Size']] if 'Grid Size' in idx else r[idx.get('launch__grid_size', 0)]:>14} "
              + " ".join(f"{k} {v:8.1f}" for k, v in vals.items())
              + " | stalls " + ", ".join(f"{n} {v:.1f}" for v, n in stalls))

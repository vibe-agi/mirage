#!/usr/bin/env python3
"""Attribution of the 2-way joint verify step (roadmap #3 phase 1) from rank 0's nsys trace: run_tp4.sh with NSYS=DIR
(rank 0 under `nsys profile --cuda-graph-trace=node`) on a batch --joint-test, then `nsys export --type sqlite`.

Every graph launch's kernels and copies share the launch's correlation id: one launch = one step. A launch is a joint
step when joint_plan2 runs in it, a solo verify step when advance_verify runs without it (draft0 / prefill launches are
counted, not attributed). Per launch: its span (first start to last end), its GPU-busy time (the union of every
interval: two banks' concurrent kernels count once), each component's busy time (the union of its own intervals), the
TP gathers (collect kernels) and copies (count, bytes). The report: the medians per class, and per component the joint
step's median minus the solo verify step's; the JSON adds every kernel name's median time and count per launch and
class (to re-bucket offline), and --dump writes every kernel and copy record of the trace (kind, the class of its
launch, correlation id, start relative to the trace's first record, duration, name or bytes, stream id, graph node id
when the export has them) as gzipped CSV: a full offline re-analysis needs nothing else. --expect-kernels N (the joint
graph's node count from the engine's log): a warning when the joint launches' median kernel count is not in
[N / 2, N], i.e. the correlation ids did not group one graph launch each.

  joint_profile.py TRACE.sqlite [--json OUT] [--dump OUT.csv.gz] [--expect-kernels N]
"""
import csv
import gzip
import json
import sqlite3
import statistics
import sys

# (component, kernel name substrings): the first match wins; kernel names from backend/cuda/*.cu and rdma_gather.cu
COMPONENTS = [
    ("tp_gather", ("stage_kernel", "collect_kernel")),
    ("moe", ("moe_gate_up_rows", "moe_down_rows", "fp4_gate_up_rows", "fp4_down_rows", "moe_prep", "fp4_gate_up_groups",
             "fp4_down_groups", "fp8_amax", "fp8_to_nvfp4", "finish_gs", "gg_")),
    ("router", ("router_union", "router")),
    ("mhc", ("mhc_",)),
    ("kda_recurrent", ("kda_recurrent", "recurrent_step")),
    ("kda_conv", ("kda_conv", "conv_step")),
    ("kda_other", ("kda_stash", "gated_rmsnorm")),
    ("indexer_select", ("pool_scores", "select_topk")),
    ("sparse_mla", ("q_absorb", "attend", "combine_lat", "uv_proj")),
    ("dsa_writes", ("write_at_pos", "indexer_entry", "pool_key")),
    ("drafter_gemv", ("gemv4", "quantize_rows")),
    ("drafter_attn", ("draft_attn", "qk_norm_rope", "ctx_kv_write")),
    ("drafter_other", ("gconv", "draft_embed", "cand_topk", "cand_merge", "selector_walk", "silu_mul", "sum_gathered",
                       "rmsnorm1", "rows_to_fp8")),
    ("target_gemv", ("gemv_splitk", "gemv_multi", "w8a8_gemv", "gemv_128", "act_quant")),
    ("head_accept", ("logits_summary", "advance", "hc_mean")),
    ("sampling", ("assemble1", "assemble4", "digest", "prep_rows", "stage_row")),
    ("misc", ("rmsnorm", "layernorm", "embed", "aux_capture", "swiglu", "joint_plan2", "joint_fork_mark",
              "l2_prefetch", "to_bf16", "oracle_draft")),
]
EXACT = {"finish": "sampling"}  # sample.cu's finish (a bare substring would take mhc_pre_finish / finish_gs)


def component(name):
    if name in EXACT:
        return EXACT[name]
    for comp, keys in COMPONENTS:
        if any(k in name for k in keys):
            return comp
    return "other"


def union(intervals):
    total, end = 0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def columns(db, table):
    return {r[1] for r in db.execute("PRAGMA table_info(%s)" % table)}


def load(path):
    db = sqlite3.connect(path)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
    launches, raw = {}, []  # correlation id -> {"k": [(start, end, name)], "m": [(start, end, bytes)]}; every record
    kc = columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
    name_col = "shortName" if "shortName" in kc else "demangledName"
    extra = lambda cols: ", ".join(c if c in cols else "NULL" for c in ("streamId", "graphNodeId"))
    for start, end, corr, nid, sid, gid in db.execute(
            "SELECT start, end, correlationId, %s, %s FROM CUPTI_ACTIVITY_KIND_KERNEL" % (name_col, extra(kc))):
        name = strings.get(nid, str(nid))
        launches.setdefault(corr, {"k": [], "m": []})["k"].append((start, end, name))
        raw.append(("k", corr, start, end, name, sid, gid))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        mc = columns(db, "CUPTI_ACTIVITY_KIND_MEMCPY")
        for start, end, corr, nbytes, sid, gid in db.execute(
                "SELECT start, end, correlationId, bytes, %s FROM CUPTI_ACTIVITY_KIND_MEMCPY" % extra(mc)):
            raw.append(("m", corr, start, end, nbytes, sid, gid))
            if corr in launches:
                launches[corr]["m"].append((start, end, nbytes))
    return launches, raw


def summarize(launch):
    names = [k[2] for k in launch["k"]]
    if any("joint_plan2" in n for n in names):
        cls = "joint"
    elif any("advance_verify" in n for n in names):
        cls = "verify"
    elif any("selector_walk" in n for n in names):
        cls = "draft0"
    else:
        cls = "other"
    iv = [(k[0], k[1]) for k in launch["k"]] + [(m[0], m[1]) for m in launch["m"]]
    span = (max(b for _, b in iv) - min(a for a, _ in iv)) / 1e6 if iv else 0.0
    per = {}
    for a, b, n in launch["k"]:
        per.setdefault(component(n), []).append((a, b))
    if launch["m"]:
        per["copies"] = [(m[0], m[1]) for m in launch["m"]]
    by_name = {}
    for a, b, n in launch["k"]:
        t, k = by_name.get(n, (0, 0))
        by_name[n] = (t + b - a, k + 1)
    return cls, {
        "span_ms": span,
        "busy_ms": union(iv) / 1e6,
        "kernel_sum_ms": sum(b - a for a, b, _ in launch["k"]) / 1e6,
        "names": {n: (t / 1e6, k) for n, (t, k) in by_name.items()},
        "kernels": len(launch["k"]),
        "gathers": sum(1 for n in names if "collect_kernel" in n),
        "copies": len(launch["m"]),
        "copy_bytes": sum(m[2] for m in launch["m"]),
        "components": {c: union(v) / 1e6 for c, v in per.items()},
    }


def dump(path, raw, classes):
    t0 = min((r[2] for r in raw), default=0)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "class", "corr", "start_ns", "dur_ns", "name_or_bytes", "stream", "graph_node"])
        for kind, corr, a, b, x, sid, gid in sorted(raw, key=lambda r: r[2]):
            w.writerow([kind, classes.get(corr, "none"), corr, a - t0, b - a, x, sid, gid])


def main():
    path = sys.argv[1]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    dump_to = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None
    expect = int(sys.argv[sys.argv.index("--expect-kernels") + 1]) if "--expect-kernels" in sys.argv else None
    launches, raw = load(path)
    by, classes = {}, {}
    for corr, launch in launches.items():
        cls, s = summarize(launch)
        classes[corr] = cls
        by.setdefault(cls, []).append(s)
    med = lambda xs: statistics.median(xs) if xs else 0.0
    kernels = sum(len(x["k"]) for x in launches.values())
    largest = max((len(x["k"]) for x in launches.values()), default=0)
    report = {"classes": {}, "delta": {}, "groups": len(launches), "kernels": kernels}
    warn = []
    if len(launches) < 10 or largest > kernels / 2:  # graph launches not separated by correlation id: no attribution
        warn.append("WARNING: %d correlation groups for %d kernels (largest %d): not one group per graph launch" % (
            len(launches), kernels, largest))
    elif len(launches) > kernels / 2:  # the opposite: about one id per kernel (a step's graph has over a thousand)
        warn.append("WARNING: %d correlation groups for %d kernels (largest %d): one group per kernel, not per graph "
                    "launch" % (len(launches), kernels, largest))
    for cls, xs in sorted(by.items()):
        comps = sorted({c for x in xs for c in x["components"]})
        names = sorted({n for x in xs for n in x["names"]})
        report["classes"][cls] = {
            "launches": len(xs),
            "span_ms": med([x["span_ms"] for x in xs]),
            "busy_ms": med([x["busy_ms"] for x in xs]),
            "kernel_sum_ms": med([x["kernel_sum_ms"] for x in xs]),
            "names": {n: [med([x["names"].get(n, (0.0, 0))[0] for x in xs]),
                          med([x["names"].get(n, (0.0, 0))[1] for x in xs]), component(n)] for n in names},
            "kernels": med([x["kernels"] for x in xs]),
            "gathers": med([x["gathers"] for x in xs]),
            "copies": med([x["copies"] for x in xs]),
            "copy_bytes": med([x["copy_bytes"] for x in xs]),
            "components": {c: med([x["components"].get(c, 0.0) for x in xs]) for c in comps},
        }
    j, v = report["classes"].get("joint"), report["classes"].get("verify")
    if expect and not (j and expect / 2 <= j["kernels"] <= expect):
        warn.append("WARNING: the joint launches' median kernel count is %s, the joint graph has %d nodes" % (
            j["kernels"] if j else "absent", expect))
    report["expect_kernels"] = expect
    lines = list(warn)
    for cls, r in report["classes"].items():
        lines.append("%-7s %4d launches: span %.2f ms, GPU busy %.2f ms (kernel sum %.2f), %d kernels, %d gathers, "
                     "%d copies (%d B)" % (cls, r["launches"], r["span_ms"], r["busy_ms"], r["kernel_sum_ms"],
                                           r["kernels"], r["gathers"], r["copies"], r["copy_bytes"]))
    if j and v:
        comps = sorted(set(j["components"]) | set(v["components"]),
                       key=lambda c: -(j["components"].get(c, 0.0) - v["components"].get(c, 0.0)))
        lines.append("component        solo verify   joint   joint - solo   (medians per step, ms; busy unions)")
        for c in comps:
            a, b = v["components"].get(c, 0.0), j["components"].get(c, 0.0)
            report["delta"][c] = b - a
            lines.append("%-15s %10.2f %8.2f %+10.2f" % (c, a, b, b - a))
        lines.append("%-15s %10.2f %8.2f %+10.2f" % ("span", v["span_ms"], j["span_ms"], j["span_ms"] - v["span_ms"]))
        lines.append("%-15s %10.2f %8.2f %+10.2f" % ("idle (span-busy)", v["span_ms"] - v["busy_ms"],
                                                     j["span_ms"] - j["busy_ms"],
                                                     (j["span_ms"] - j["busy_ms"]) - (v["span_ms"] - v["busy_ms"])))
    if j and v:  # the unbucketed kernels, so a missing name shows
        other = sorted(((n, x) for n, x in j["names"].items() if x[2] == "other"), key=lambda t: -t[1][0])[:8]
        if other:
            lines.append("joint 'other': " + ", ".join("%s %.2f ms x%d" % (n[:40], x[0], x[1]) for n, x in other))
    print("\n".join(lines))
    if out:
        json.dump(report, open(out, "w"), indent=1)
    if dump_to:
        dump(dump_to, raw, classes)


if __name__ == "__main__":
    main()

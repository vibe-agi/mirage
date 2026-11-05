#!/usr/bin/env python3
"""sampled_runs.py LABEL [N]: N clean runs of sampled_probe.py on rank 0's host with sampled_prompts.json (the
harness's three prompts + two copy-heavy "rename X and print the file" edits that exercise the suffix drafter and
the 16-row verify cap), seeds 11 and 23, 384 tokens: 10 cases, ~70 s a run. Appends every run to
autoresearch/sampled.jsonl (gitignored) and prints one summary line a run: median decode tok/s overall and per
prompt, and whether the run was clean (no outside request overlapped it; contaminated runs are re-done).

Compare the shas across arms: they must stay equal (seeded sampling). The first runs after a restart read ~1 %
low (suffix history and the policy's T(k) estimates warm up): compare restart arms against a post-restart control.
Reference (2026-11-04, production 08243fe2 + F1, warm): overall 64.82 / 64.94; after R1 ~65.0."""
import json, pathlib, statistics, subprocess, sys, time
from ar_common import HERE, HOST, RELEASE_DIR, SERVER_ADDR, active, now, outside_overlaps, ssh

ROOT = HERE.parents[4]
LOG = ROOT / "autoresearch" / "sampled.jsonl"
SEEDS, MAX_TOKENS = "11,23", 384
# Prompt sizes of sampled_prompts.json (tokens): own requests, never outside traffic.
OWN_SIZES = {52, 56, 78, 1374, 1442}


def run_once() -> dict:
    for f in ("sampled_probe.py", "sampled_prompts.json"):
        subprocess.run(["scp", "-q", str(HERE / f), "%s:/tmp/ar-%s" % (HOST, f)], check=True)
    env = "MIRAGE_TP4_RELEASE=%s MIRAGE_TP4_SERVER_ADDR=%s" % (RELEASE_DIR, SERVER_ADDR)
    out = ssh("%s python3 /tmp/ar-sampled_probe.py /tmp/ar-sampled_prompts.json %s %d" % (env, SEEDS, MAX_TOKENS),
              timeout=1800)
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    label = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    clean, attempts = 0, 0
    while clean < n and attempts < 3 * n:
        attempts += 1
        while active() != 0:
            time.sleep(2)
        t0 = now()
        res = run_once()
        t1 = now()
        hits = outside_overlaps(t0, t1, OWN_SIZES | {v["in"] for v in res.values() if v.get("in")})
        per = {}
        for case, v in res.items():
            per.setdefault(case.split("|")[0], []).append(v["decode_tok_s"])
        rec = {"label": "%s-%d" % (label, attempts), "t0": t0, "t1": t1, "contaminated": bool(hits),
               "median_by_prompt": {k: statistics.median(v) for k, v in per.items()},
               "overall": round(statistics.median(v["decode_tok_s"] for v in res.values()), 2),
               "shas": {k: v["sha"] for k, v in res.items()}, "cases": res}
        with LOG.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps({k: rec[k] for k in ("label", "contaminated", "overall", "median_by_prompt")}), flush=True)
        if not hits:
            clean += 1


if __name__ == "__main__":
    main()

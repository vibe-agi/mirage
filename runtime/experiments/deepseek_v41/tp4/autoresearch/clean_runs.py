#!/usr/bin/env python3
"""clean_runs.py LABEL N [NOTE]: N harness.py measurements (labels LABEL-1, LABEL-2, ...) that no outside request
overlapped (ar_common.py). Before each run: wait for /healthz resident.active == 0; after it: reject the run if an
outside request overlapped it, and re-do it (at most 3N attempts). Every attempt still lands in results.tsv (the
harness is frozen); the JSON lines printed here say which runs were clean. Final line: the clean runs' summary.
A same-config block of 3 spreads about +-1.5 %: decide on interleaved blocks (A/B/A), not on single runs."""
import json, subprocess, sys, time
from ar_common import HERE, active, now, outside_overlaps


def main() -> None:
    label, n = sys.argv[1], int(sys.argv[2])
    note = sys.argv[3] if len(sys.argv) > 3 else ""
    clean, attempts = [], 0
    while len(clean) < n and attempts < 3 * n:
        attempts += 1
        waited = 0
        while active() != 0 and waited < 600:
            time.sleep(2)
            waited += 2
        t0 = now()
        tag = "%s-%d" % (label, attempts)
        r = subprocess.run([sys.executable, str(HERE / "harness.py"), "measure", "--label", tag, "--note", note],
                           capture_output=True, text=True)
        t1 = now()
        try:
            d = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:
            print(json.dumps({"label": tag, "error": (r.stdout + r.stderr)[-400:]}), flush=True)
            continue
        hits = outside_overlaps(t0, t1)
        rec = {"label": tag, "tok_s": d["decode_tok_s"], "per_prompt": d["per_prompt"],
               "guards": all(d["guards"].values()), "mem": d["mem_gib"], "t0": round(t0, 2), "t1": round(t1, 2),
               "contaminated": bool(hits), "outside": hits[:3]}
        print(json.dumps(rec), flush=True)
        if not hits:
            clean.append(rec)
    vals = [r["tok_s"] for r in clean]
    print(json.dumps({"summary": label, "clean": len(clean), "attempts": attempts, "tok_s": vals,
                      "mean": round(sum(vals) / len(vals), 2) if vals else None,
                      "all_guards": all(r["guards"] for r in clean)}), flush=True)


if __name__ == "__main__":
    main()

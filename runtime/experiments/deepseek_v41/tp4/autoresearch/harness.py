#!/usr/bin/env python3
"""The autoresearch harness (frozen): runs probe.py on spark-2a59 against the live
TP4 service, computes the metric and the guards, appends a row to
autoresearch/results.tsv and prints a verdict.

  harness.py measure --label <experiment> [--runs 3] [--baseline]  (--baseline writes reference_outputs.json)

Metric: decode_tok_s = median over prompts of the median per-prompt decode rate.
Guards: output sha per prompt == reference, tool call, needle 3/3, rank-0 MemAvailable >= 16 GiB.
"""
import argparse, datetime, json, pathlib, statistics, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[5]
AR = ROOT / "autoresearch"
PROBE = pathlib.Path(__file__).with_name("probe.py")
HOST = "null@spark-2a59"
FLOOR_GIB = 16.0


def run_probe(runs: int) -> dict:
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, "cat > /tmp/ar-probe.py && python3 /tmp/ar-probe.py %d; rm -f /tmp/ar-probe.py" % runs],
                         input=PROBE.read_bytes(), capture_output=True, timeout=3600)
    if out.returncode != 0:
        raise SystemExit("probe failed: " + out.stderr.decode()[-800:])
    return json.loads(out.stdout.decode().strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["measure"]); ap.add_argument("--label", required=True)
    ap.add_argument("--runs", type=int, default=3); ap.add_argument("--baseline", action="store_true"); ap.add_argument("--note", default="")
    a = ap.parse_args()
    r = run_probe(a.runs)
    per_prompt = {n: statistics.median(x["decode_tok_s"] for x in rows) for n, rows in r["prompts"].items()}
    metric = round(statistics.median(per_prompt.values()), 2)
    shas = {n: sorted({x["sha"] for x in rows}) for n, rows in r["prompts"].items()}
    ref_path = AR / "reference_outputs.json"
    guards = {}
    if a.baseline:
        ref_path.write_text(json.dumps({n: s[0] for n, s in shas.items()}, indent=1) + "\n")
        guards["output_identity"] = all(len(s) == 1 for s in shas.values())  # stable across runs
    else:
        ref = json.loads(ref_path.read_text())
        guards["output_identity"] = all(s == [ref[n]] for n, s in shas.items())
    guards["tool_call"] = r["tool"]["pass"]
    guards["needle_18k"] = r["needle"]["pass"]
    guards["cancel_continue"] = r.get("cancel_continue", {}).get("pass", False)
    guards["rank0_mem_available_gib"] = r["mem_available_gib_rank0"] >= FLOOR_GIB
    ok = all(guards.values())
    row = [datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), a.label, str(metric),
           json.dumps({k: round(v, 2) for k, v in per_prompt.items()}, separators=(",", ":")),
           "PASS" if ok else "FAIL:" + ",".join(k for k, v in guards.items() if not v),
           str(r["mem_available_gib_rank0"]), str(r["needle"]["ttft_s"]), a.note]
    tsv = AR / "results.tsv"
    if not tsv.exists():
        tsv.write_text("timestamp\tlabel\tdecode_tok_s\tper_prompt\tguards\trank0_mem_gib\tneedle_ttft_s\tnote\n")
    with tsv.open("a") as f: f.write("\t".join(row) + "\n")
    print(json.dumps({"label": a.label, "decode_tok_s": metric, "per_prompt": per_prompt, "guards": guards,
                      "mem_gib": r["mem_available_gib_rank0"], "needle_ttft_s": r["needle"]["ttft_s"]}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

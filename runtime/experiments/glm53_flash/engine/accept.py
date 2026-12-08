#!/usr/bin/env python3
"""Teacher-forced top-1 agreement of a glm_engine run with an sglang /generate gate (return_logprob,
top_logprobs_num >= 2, logprob_start_len 0), binned by sglang's top-1 / top-2 log-probability margin.
  accept.py GATE.json RESULT.json        (or --teacher GATE.json OUT.json: write the token list for --tokens)"""
import json, sys

if sys.argv[1] == "--teacher":
    m = json.load(open(sys.argv[2]))["meta_info"]
    json.dump([t[1] for t in m["input_token_logprobs"]] + [t[1] for t in m["output_token_logprobs"]], open(sys.argv[3], "w"))
    sys.exit(0)
m = json.load(open(sys.argv[1]))["meta_info"]
r = json.load(open(sys.argv[2]))
top = (m.get("input_top_logprobs") or []) + (m.get("output_top_logprobs") or [])
am = r["argmax"]
bins = [(0, .25), (.25, .5), (.5, 1), (1, 2), (2, 4), (4, 1e9)]
cnt = {b: [0, 0] for b in bins}
for pos in range(len(am)):
    if pos + 1 >= len(top) or not top[pos + 1] or len(top[pos + 1]) < 2:
        continue
    t1, t2 = top[pos + 1][0], top[pos + 1][1]
    margin = t1[0] - t2[0]
    for b in bins:
        if b[0] <= margin < b[1]:
            cnt[b][0] += 1
            cnt[b][1] += am[pos] == t1[1]
tot = sum(v[0] for v in cnt.values()); ok = sum(v[1] for v in cnt.values())
print("top-1 agreement with sglang: %.1f %% of %d positions; by sglang margin: %s" % (100.0 * ok / tot, tot, "  ".join(
    "[%g,%s) %.1f%% n=%d" % (b[0], "inf" if b[1] > 1e8 else "%g" % b[1], 100.0 * v[1] / v[0] if v[0] else 0, v[0]) for b, v in cnt.items())))
print("decode step median %.2f ms (%.1f tok/s)" % (r["decode_step_median_ms"], 1000 / r["decode_step_median_ms"]))

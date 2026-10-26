"""Agreement extension on the live traces: when DSpark's 5 drafts were all accepted (burst of 6)
and the suffix candidate equals them, verify 7 drafts (DSpark's 5 + the suffix's next 2,
or up to `cap`) instead of 5. Gain = extra accepted tokens; cost = T(cap) - T(5) on every
such verify. Also reports how often a full-accept burst follows a copy (cand == truth).

usage: extension.py requests.jsonl records.jsonl [cap...]
"""
import json
import sys

import live_sim
import render
import sim


def main():
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
    recs = [json.loads(l) for l in open(sys.argv[2]) if "events" in l]
    caps = [int(c) for c in sys.argv[3:]] or [7, 15]
    tot = {"tokens": 0, "ms": 0.0, "full": 0, "agree": 0}
    gain = {c: [0, 0.0] for c in caps}
    for rec in recs:
        body = reqs[rec["id"]]["body"]
        hist = []
        for _, toks in render.segments(body["system"], body["tools"], body["messages"]):
            hist.extend(toks)
        hist.extend(render.encode("<｜Assistant｜><think>"))
        out = live_sim.completion_tokens(rec)
        bs = live_sim.bursts(rec, 12.0)
        live = live_sim.LiveDspark(len(out), bs)
        d = sim.SuffixDrafter()
        d.extend(hist)
        prev = 0
        for i, end in enumerate(live.ends):
            if i == 0:
                d.extend(out[:end])
                prev = end
                continue
            s, length = prev, end - prev
            tot["tokens"] += length
            tot["ms"] += live.ms[i]
            if length == 6:
                tot["full"] += 1
                m, cand = d.draft(max(caps))
                if len(cand) >= 5 and cand[:5] == out[s:s + 5]:
                    tot["agree"] += 1
                    for c in caps:
                        a = sim.common(cand[:c], out[s:])
                        gain[c][0] += max(0, min(a + 1, len(out) - s) - 6)
                        gain[c][1] += sim.T(c) - sim.T(5)
            d.extend(out[s:end])
            prev = end
    base = 1000 * tot["tokens"] / tot["ms"]
    print(f"live DSpark: {tot['tokens']} tokens {base:.1f} tok/s; full-accept verifies {tot['full']}, "
          f"suffix agrees on all 5: {tot['agree']}")
    for c in caps:
        new = 1000 * (tot["tokens"] + gain[c][0]) / (tot["ms"] + gain[c][1])
        print(f"extend to {c}: +{gain[c][0]} tokens, +{gain[c][1]:.0f} ms -> {new:.1f} tok/s ({100 * (new / base - 1):+.1f} %)")


if __name__ == "__main__":
    main()

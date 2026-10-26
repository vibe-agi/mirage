"""Live-trace study: the target's own outputs (record.py on 2a59) -> per-request
(a) measured DSpark (stream bursts = verifies: tokens per burst, time per burst),
(b) suffix drafting, (d) hybrid suffix-else-DSpark, at k caps 7 and 15.

usage: live_sim.py requests.jsonl records.jsonl [gap_ms]
"""
import json
import sys

import oracle
import render
import sim


def completion_tokens(rec):
    """The target's generated tokens (DSML-rendered), and the delta count."""
    blocks = rec["blocks"]
    texts = [""] * len(blocks)
    for _, idx, piece in rec["events"]:
        if 0 <= idx < len(texts):
            texts[idx] += piece
    reasoning = "".join(t for b, t in zip(blocks, texts) if b["type"] == "thinking")
    text = "\n\n".join(t for b, t in zip(blocks, texts) if b["type"] == "text")
    calls = []
    for b, t in zip(blocks, texts):
        if b["type"] == "tool_use":
            try:
                args = json.loads(t) if t else {}
            except json.JSONDecodeError:
                args = {"arguments": t}
            calls.append((b["name"], args))
    out = render.completion_text(reasoning, text, calls)
    # completion_text renders the assistant turn after a user turn: strip nothing
    # (it starts with the reasoning, as the target generates after "<think>")
    return render.encode(out)


def bursts(rec, gap_ms):
    """Deltas grouped by arrival gaps: (deltas, ms since the previous burst)."""
    ts = [e[0] for e in rec["events"]]
    out, start, prev_end = [], 0, None
    for i in range(1, len(ts) + 1):
        if i == len(ts) or (ts[i] - ts[i - 1]) * 1000.0 > gap_ms:
            n = i - start
            ms = (ts[start] - prev_end) * 1000.0 if prev_end is not None else None
            out.append((n, ms))
            prev_end = ts[i - 1]
            start = i
    return out


class LiveDspark:
    """DSpark as measured: the output's token positions covered by bursts (scaled
    from deltas to tokens); from position p the live verify containing p gives
    min(remaining burst) tokens at that verify's measured time."""

    def __init__(self, n_tokens, bs):
        n_deltas = sum(b for b, _ in bs)
        scale = n_tokens / n_deltas if n_deltas else 1.0
        self.ends, self.ms = [], []
        pos = 0.0
        times = [ms for _, ms in bs if ms is not None]
        med = sorted(times)[len(times) // 2] if times else sim.T(0)
        for n, ms in bs:
            pos += n * scale
            self.ends.append(int(round(pos)))
            self.ms.append(ms if ms is not None else med)
        self.ends[-1] = n_tokens
        self.tok = n_tokens
        self.total_ms = sum(self.ms[1:]) if len(self.ms) > 1 else 0.0
        self._rate = (n_tokens - (self.ends[0] if self.ends else 0)) / self.total_ms if self.total_ms else 0.02

    def rate(self):
        return self._rate

    def step(self, p):
        # the live verify whose burst covers position p
        lo, hi = 0, len(self.ends) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.ends[mid] > p:
                hi = mid
            else:
                lo = mid + 1
        return max(1, self.ends[lo] - p), self.ms[lo]


SURV = {}


def main():
    reqs = {json.loads(l)["id"]: json.loads(l) for l in open(sys.argv[1])}
    recs = [json.loads(l) for l in open(sys.argv[2])]
    gap = float(sys.argv[3]) if len(sys.argv) > 3 else 12.0
    rows = []
    agg = {}
    for rec in recs:
        if "error" in rec or not rec.get("events"):
            continue
        req = reqs[rec["id"]]
        body = req["body"]
        hist = []
        for _, toks in render.segments(body["system"], body["tools"], body["messages"]):
            hist.extend(toks)
        hist.extend(render.encode("<｜Assistant｜><think>"))
        out = completion_tokens(rec)
        bs = bursts(rec, gap)
        live = LiveDspark(len(out), bs)
        # skip the first burst (TTFT) in every policy: start at the first decode token
        start = live.ends[0]
        res = {"id": rec["id"], "kind": rec["kind"], "out_tokens": len(out), "deltas": len(rec["events"]),
               "usage_out": rec["usage"].get("output_tokens"), "prompt": len(hist)}
        dec_tokens = len(out) - start
        res["dspark_live"] = (dec_tokens, live.total_ms)
        res["dspark_deltas"] = (sum(n for n, _ in bs[1:]), live.total_ms)
        res["bursts"] = len(bs) - 1
        for name, kcap, hybrid in (("suffix_k7", 7, False), ("suffix_k15", 15, False),
                                   ("hybrid_k7", 7, True), ("hybrid_k15", 15, True)):
            d = sim.SuffixDrafter()
            d.extend(hist)
            d.extend(out[:start])
            surv = SURV.setdefault(name, sim.Survival())  # learned across requests, as the serve does
            t = sim.run_suffix(out[start:], d, surv, kcap, fallback=_Shift(live, start) if hybrid else None)
            res[name] = (t.tokens, t.ms)
        for name, kcap in (("oracle_k7", 7), ("oracle_k15", 15)):
            d = sim.SuffixDrafter()
            d.extend(hist)
            d.extend(out[:start])
            t = oracle.run_oracle(out[start:], d, kcap, _Shift(live, start))
            res[name] = (t.tokens, t.ms)
        rows.append(res)
        for k in ("dspark_live", "dspark_deltas", "suffix_k7", "suffix_k15", "hybrid_k7", "hybrid_k15", "oracle_k7", "oracle_k15"):
            for cls in (rec["kind"], "all"):
                a = agg.setdefault(cls, {}).setdefault(k, [0, 0.0])
                a[0] += res[k][0]
                a[1] += res[k][1]
        print(rec["id"], res["prompt"], res["out_tokens"], res["deltas"], res["usage_out"],
              {k: round(1000 * v[0] / v[1], 1) if v[1] else None for k, v in res.items() if isinstance(v, tuple)})
    print("aggregate tok/s (tokens):")
    for cls, by in agg.items():
        print(cls, {k: (round(1000 * v[0] / v[1], 1), v[0]) for k, v in by.items()})
    json.dump({"rows": rows, "agg": agg}, open(sys.argv[2] + ".sim.json", "w"), indent=1)


class _Shift:
    """LiveDspark seen from output position start (run_suffix counts from 0)."""

    def __init__(self, live, start):
        self.live, self.start = live, start

    def rate(self):
        return self.live.rate()

    def step(self, p):
        return self.live.step(p + self.start)


if __name__ == "__main__":
    main()

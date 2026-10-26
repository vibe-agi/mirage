"""Proxy study: Claude CLI transcripts (Claude's own outputs as the 'target') -> suffix-drafter
acceptance per turn class. The copy structure (Edit old_string from a Read, Write of a known
file, commands built from earlier paths) is the workload's; the token distribution is Claude's,
not V4.1's: label every number 'proxy'.

usage: proxy.py OUT.json [max_files] [max_tokens_per_conversation]
"""
import glob
import json
import os
import random
import sys

import render
import sim
import transcripts

ROOT = os.path.expanduser("~/d1tr/mirage")


class DsparkModel:
    """DSpark per verify as an i.i.d. process fitted to the live counters (rank 0, 2026-10-26):
    conditional agreement per draft position and the k histogram of the throughput rule."""
    COND = [1557 / 2276, 973 / 1397, 569 / 764, 177 / 193, 135 / 164]
    KHIST = [7, 421, 756, 854, 33, 212]

    def __init__(self, seed):
        self.rng = random.Random(seed)
        ks = []
        for k, c in enumerate(self.KHIST):
            ks += [k] * c
        self.ks = ks
        # expected rate for the hybrid's decision
        tok = ms = 0.0
        for k, c in enumerate(self.KHIST):
            s, e = 1.0, 1.0
            for j in range(k):
                s *= self.COND[j]
                e += s
            tok += c * e
            ms += c * sim.T(k)
        self._rate = tok / ms

    def rate(self):
        return self._rate

    def step(self, p):
        k = self.rng.choice(self.ks)
        a = 0
        while a < k and self.rng.random() < self.COND[a]:
            a += 1
        return a + 1, sim.T(k)


POLICIES = {
    # name: (nset, kcap, mode, alpha, hybrid)
    "lookup_k3": ((2, 3, 4, 5), 3, "alpha", 100.0, False),
    "suffix_k7": (sim.NSET, 7, "rule", 0, False),
    "suffix_k15": (sim.NSET, 15, "rule", 0, False),
    "suffix_a1_k15": (sim.NSET, 15, "alpha", 1.0, False),
    "dspark": (None, 0, None, 0, True),
    "hybrid_k5": (sim.NSET, 5, "rule", 0, True),
    "hybrid_k7": (sim.NSET, 7, "rule", 0, True),
    "hybrid_k15": (sim.NSET, 15, "rule", 0, True),
}


def conversation(path, max_tokens):
    msgs = transcripts.load(path)
    tools = render.anthropic_tools(transcripts.tool_names(msgs))
    segs = render.segments(render.SYSTEM, tools, msgs)
    # segs[0] bos, segs[1] system, then one per message
    out, total = [], 0
    for i, (role, toks) in enumerate(segs):
        kind = None
        if role == "assistant":
            kind = transcripts.turn_kind(msgs[i - 2])
        out.append((role, kind, toks))
        total += len(toks)
        if total > max_tokens:
            break
    return out


def main():
    out_path = sys.argv[1]
    max_files = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
    files = sorted(glob.glob(os.path.join(ROOT, "**/subagents/*.jsonl"), recursive=True))[:max_files]
    results = {name: {} for name in POLICIES}
    per_file = []
    for fi, path in enumerate(files):
        conv = conversation(path, max_tokens)
        row = {"file": os.path.basename(path), "tokens": sum(len(t) for _, _, t in conv)}
        for name, (nset, kcap, mode, alpha, hybrid) in POLICIES.items():
            drafter = sim.SuffixDrafter(nset) if nset else None
            surv = sim.Survival()
            fb = DsparkModel(fi) if hybrid else None
            for role, kind, toks in conv:
                if role != "assistant":
                    if drafter:
                        drafter.extend(toks)
                    continue
                if drafter is None:  # dspark alone
                    t = sim.Tally()
                    p = 0
                    while p < len(toks):
                        e, ms = fb.step(p)
                        e = min(e, len(toks) - p)
                        t.tokens += e; t.ms += ms; t.verifies += 1; p += e
                else:
                    t = sim.run_suffix(toks, drafter, surv, kcap, mode=mode, alpha=alpha, fallback=fb)
                results[name].setdefault(kind, sim.Tally()).add(t)
                results[name].setdefault("all", sim.Tally()).add(t)
        per_file.append(row)
        print(f"[{fi + 1}/{len(files)}] {row['file']} tokens={row['tokens']}", file=sys.stderr, flush=True)
    summary = {}
    for name, by in results.items():
        summary[name] = {k: {"tokens": t.tokens, "tok_s": round(t.tok_s, 2), "tokens_per_forward": round(t.tpv, 3),
                             "suffix_share": round(t.suffix_tokens / t.tokens, 3) if t.tokens else 0,
                             "k_hist": dict(sorted(t.k_hist.items()))} for k, t in by.items()}
    json.dump({"summary": summary, "files": per_file}, open(out_path, "w"), indent=1)
    for name, by in summary.items():
        print(name, {k: (v["tok_s"], v["tokens_per_forward"], v["suffix_share"]) for k, v in by.items()})


if __name__ == "__main__":
    main()

"""Agentic-coding replay requests for the live target: real Claude CLI conversation prefixes
(subagent transcripts of this repo) cut right before an assistant turn of a chosen class.

usage: build_requests.py OUT.jsonl [n_edit n_tool n_text] [min_tok max_tok]
"""
import glob
import json
import os
import random
import sys

import render
import transcripts

ROOT = os.path.expanduser("~/d1tr/mirage")


def main():
    out = sys.argv[1]
    want = {"edit": int(sys.argv[2]) if len(sys.argv) > 2 else 12,
            "tool": int(sys.argv[3]) if len(sys.argv) > 3 else 6,
            "text": int(sys.argv[4]) if len(sys.argv) > 4 else 6}
    lo = int(sys.argv[5]) if len(sys.argv) > 5 else 4000
    hi = int(sys.argv[6]) if len(sys.argv) > 6 else 28000
    rng = random.Random(20261025)
    files = sorted(glob.glob(os.path.join(ROOT, "**/subagents/*.jsonl"), recursive=True))
    rng.shuffle(files)
    picked = {k: [] for k in want}
    for path in files:
        if all(len(picked[k]) >= want[k] for k in want):
            break
        msgs = transcripts.load(path)
        tools = render.anthropic_tools(transcripts.tool_names(msgs))
        segs = render.segments(render.SYSTEM, tools, msgs)
        cum, total = [], 0
        for _, toks in segs:
            total += len(toks)
            cum.append(total)
        cands = {k: [] for k in want}
        for i, m in enumerate(msgs):
            if m["role"] != "assistant" or i == 0 or msgs[i - 1]["role"] != "user":
                continue
            prefix_tokens = cum[i + 1]  # bos, system, msgs[:i]
            if not lo <= prefix_tokens <= hi:
                continue
            kind = transcripts.turn_kind(m)
            # a text turn that is the subagent's final report, or an edit/tool turn
            cands[kind].append((i, prefix_tokens))
        # at most one request per file per class, at most two per file
        took = 0
        for kind in ("edit", "text", "tool"):
            if took >= 2 or len(picked[kind]) >= want[kind] or not cands[kind]:
                continue
            i, ptok = rng.choice(cands[kind])
            body = {"model": "deepseek-v4.1-flash", "max_tokens": 2048, "temperature": 0, "stream": True,
                    "system": render.SYSTEM, "tools": tools, "messages": msgs[:i]}
            picked[kind].append({"id": f"{kind}-{len(picked[kind]):02d}", "kind": kind,
                                 "file": os.path.basename(path), "cut": i, "prefix_tokens_est": ptok,
                                 "body": body, "claude_turn": msgs[i]})
            took += 1
    with open(out, "w") as f:
        for kind in ("edit", "tool", "text"):
            for r in picked[kind]:
                f.write(json.dumps(r) + "\n")
    for kind in picked:
        print(kind, [(r["id"], r["prefix_tokens_est"]) for r in picked[kind]])


if __name__ == "__main__":
    main()

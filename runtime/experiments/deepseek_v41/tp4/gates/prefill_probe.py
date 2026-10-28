#!/usr/bin/env python3
"""Prefill probe: cold TTFT at fixed prompt sizes and the incremental TTFT of a follow-up turn in the same session.

  prefill_probe.py --url http://HOST:PORT --key-file FILE [--sizes 2000,4000,...] [--out run.json]

Each size: a fresh session with a deterministic synthetic code module of about SIZE tokens (greedy, 16 output
tokens), then a follow-up turn in the SAME session that appends a short tool-result-sized message (~600 tokens):
that second TTFT is what an agentic turn pays when the frontend reuses the session's cached prefix. The API key is
read from --key-file and never printed.
"""
import argparse
import json
import pathlib
import time
import urllib.parse
import uuid
import http.client

MODEL = "deepseek-v4.1-flash"


def module(lines, tag):
    return (f"Project {tag}.\n\n" + "\n".join(f"def f_{tag}_{i}(x):\n    return (x * {i}) % 97\n" for i in range(lines)) +
            "\n\nReview this module briefly.")


def stream(host, port, headers, body, session):
    c = http.client.HTTPConnection(host, port, timeout=3600)
    t0 = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(dict(body, model=MODEL, stream=True)),
              dict(headers, **{"x-claude-code-session-id": session}))
    r = c.getresponse()
    if r.status != 200:
        return {"error": f"HTTP {r.status}: {r.read()[:200]!r}"}
    ttft, text, usage = None, [], {}
    for line in r:
        if not line.startswith(b"data:"):
            continue
        try:
            ev = json.loads(line[5:])
        except ValueError:
            continue
        if ev.get("type") == "content_block_delta":
            d = ev["delta"]
            piece = d.get("text", "") + d.get("thinking", "")
            # Empty deltas are the frontend's prefill progress events (KV1).
            if ttft is None and (piece or d.get("partial_json")):
                ttft = time.monotonic() - t0
            text.append(piece)
        elif ev.get("type") in ("message_start", "message_delta"):
            usage.update((ev.get("message") or {}).get("usage", {}) or ev.get("usage", {}))
    c.close()
    return {"ttft_s": round(ttft, 3) if ttft else None, "total_s": round(time.monotonic() - t0, 3),
            "input_tokens": usage.get("input_tokens"), "text": "".join(text)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--key-file", required=True)
    p.add_argument("--sizes", default="2000,4000,8000,16000,32000,50000")
    p.add_argument("--out")
    a = p.parse_args()
    u = urllib.parse.urlparse(a.url)
    headers = {"content-type": "application/json", "anthropic-version": "2023-06-01",
               "x-api-key": pathlib.Path(a.key_file).read_text().strip()}
    follow = "Tool result:\n" + "\n".join(f"line {i}: value = {(i * 37) % 101}" for i in range(80)) + \
             "\n\nSummarize the tool result in one sentence."
    rows = []
    for size in (int(s) for s in a.sizes.split(",")):
        lines = max(4, size // 20)
        session = str(uuid.uuid4())
        first = [{"role": "user", "content": module(lines, f"p{size}")}]
        r1 = stream(u.hostname, u.port or 80, headers, {"max_tokens": 16, "temperature": 0, "messages": first}, session)
        history = first + [{"role": "assistant", "content": r1.get("text") or "ok"}, {"role": "user", "content": follow}]
        r2 = stream(u.hostname, u.port or 80, headers, {"max_tokens": 16, "temperature": 0, "messages": history}, session)
        row = {"size": size, "cold": {k: r1.get(k) for k in ("ttft_s", "input_tokens", "error")},
               "followup": {k: r2.get(k) for k in ("ttft_s", "input_tokens", "error")}}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()

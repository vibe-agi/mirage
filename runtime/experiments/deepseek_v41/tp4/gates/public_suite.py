#!/usr/bin/env python3
"""Public output-identity suite for a Mirage DeepSeek-V4.1 endpoint (any machine count).

Every case is deterministic and built from text in this file (no private transcripts), so anyone can run it
against their own deployment and compare with the reference recorded on four Sparks:

  public_suite.py record  --url http://HOST:PORT --key-file FILE --out run.json [--label L]
  public_suite.py compare REFERENCE.json run.json

`record` sends every case once (fresh session each), then the greedy cases again three at a time (concurrency
must not change bits), and writes per case: sha256 of the full content (thinking, text and tool calls),
output_tokens, stop_reason and the decode rate. `compare` exits 0 only if every case's digest, token count and
stop reason equal the reference. The API key is read from --key-file and never printed.
"""
import argparse
import hashlib
import http.client
import json
import pathlib
import statistics
import sys
import threading
import time
import urllib.parse
import uuid

MODEL = "deepseek-v4.1-flash"
SUITE_VERSION = 1

PROMPTS = {
    "bptree": "Explain in at least300 words how a B+ tree supports range queries, including page access, "
              "linked leaves and database tradeoffs.",
    "code": "Write a Python function parse_iso_duration(s) that parses ISO-8601 durations like 'P3DT4H5M6S' "
            "into a datetime.timedelta, with input validation and three unit tests using pytest.",
    "prose": "Write a short essay on why standardized shipping containers changed world trade more than any "
             "single invention of the twentieth century.",
}

# An agentic coding turn shaped like a Claude CLI request: tools, a system prompt, a file the model must edit.
AGENT_TOOLS = [
    {"name": "Read", "description": "Read a file from the workspace.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "Edit", "description": "Replace old_string with new_string in a file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"},
                                                      "new_string": {"type": "string"}},
                      "required": ["path", "old_string", "new_string"]}},
    {"name": "Bash", "description": "Run a shell command and return its output.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
]
AGENT_SYSTEM = "You are a coding agent working in a small Python repository. Use the tools to make changes."
AGENT_FILE = '''def mean(values):
    total = 0
    for v in values:
        total += v
    return total / len(values)


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle]
'''


def synthetic_module(lines, tag):
    return (f"Project {tag}.\n\n" + "\n".join(f"def f_{tag}_{i}(x):\n    return (x * {i}) % 97\n" for i in range(lines)) +
            "\n\nWrite a careful review of this module: list problems and propose a refactoring with code.")


def cases():
    """(case id, request body). Greedy unless the id says sampled; sampled cases carry a seed."""
    out = []
    for name, prompt in PROMPTS.items():
        out.append((f"greedy-{name}", {"max_tokens": 256, "temperature": 0,
                                       "messages": [{"role": "user", "content": prompt}]}))
    out.append(("agent-edit", {"max_tokens": 512, "temperature": 0, "system": AGENT_SYSTEM, "tools": AGENT_TOOLS,
                               "messages": [{"role": "user", "content": "median() is wrong for even-length lists and "
                                             "mean() crashes on an empty list. Fix both in stats.py."},
                                            {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01",
                                             "name": "Read", "input": {"path": "stats.py"}}]},
                                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01",
                                             "content": AGENT_FILE}]}]}))
    out.append(("agent-tool-roundtrip", {"max_tokens": 400, "temperature": 0, "tools": [
        {"name": "add", "description": "Add two integers", "input_schema": {"type": "object", "properties": {
            "a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}],
        "messages": [{"role": "user", "content": "Use the add tool to compute 17 + 25, then tell me the result."}]}))
    out.append(("context-16k", {"max_tokens": 256, "temperature": 0,
                                "messages": [{"role": "user", "content": synthetic_module(820, "ctx16k")}]}))
    for name in ("code", "prose"):
        for seed in (7, 1234567):
            out.append((f"sampled-{name}-{seed}", {"max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "seed": seed,
                                                   "messages": [{"role": "user", "content": PROMPTS[name]}]}))
    return out


class Endpoint:
    def __init__(self, url, key_file):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.headers = {"content-type": "application/json", "x-api-key": pathlib.Path(key_file).read_text().strip(),
                        "anthropic-version": "2023-06-01"}

    def stream(self, body):
        h = dict(self.headers, **{"x-claude-code-session-id": str(uuid.uuid4())})
        c = http.client.HTTPConnection(self.host, self.port, timeout=7200)
        t0 = time.monotonic()
        c.request("POST", "/v1/messages", json.dumps(dict(body, model=MODEL, stream=True)), h)
        r = c.getresponse()
        if r.status != 200:
            return {"error": f"HTTP {r.status}: {r.read()[:200]!r}"}
        parts, stamps, usage, stop = [], [], {}, None
        for line in r:
            if not line.startswith(b"data:"):
                continue
            try:
                ev = json.loads(line[5:])
            except ValueError:
                continue
            kind = ev.get("type")
            if kind == "content_block_start":
                block = ev.get("content_block", {})
                parts.append("\x1d" + block.get("type", "") + ":" + block.get("name", ""))
            elif kind == "content_block_delta":
                d = ev["delta"]
                piece = d.get("text", "") + d.get("thinking", "") + d.get("partial_json", "")
                parts.append(piece)
                if piece:  # empty deltas are the frontend's prefill progress events (KV1)
                    stamps.append(time.monotonic())
            elif kind == "message_delta":
                usage.update(ev.get("usage", {}))
                stop = ev.get("delta", {}).get("stop_reason", stop)
        c.close()
        tokens = usage.get("output_tokens", len(stamps))
        rate = round((tokens - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 and stamps[-1] > stamps[0] else None
        return {"sha": hashlib.sha256("".join(parts).encode()).hexdigest(), "output_tokens": tokens, "stop_reason": stop,
                "ttft_s": round(stamps[0] - t0, 3) if stamps else None, "decode_tok_s": rate,
                "total_s": round(time.monotonic() - t0, 3)}


def record(a):
    ep = Endpoint(a.url, a.key_file)
    result = {"suite_version": SUITE_VERSION, "label": a.label, "cases": {}, "concurrent": {}}
    plan = cases()
    for cid, body in plan:
        result["cases"][cid] = ep.stream(body)
        print(f"{cid}: {result['cases'][cid].get('error') or result['cases'][cid]['decode_tok_s']}", file=sys.stderr)
    greedy = [(cid, body) for cid, body in plan if cid.startswith("greedy-")]
    threads = [threading.Thread(target=lambda c=cid, b=body: result["concurrent"].__setitem__(c, ep.stream(b)))
               for cid, body in greedy]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rates = [c["decode_tok_s"] for c in result["cases"].values() if c.get("decode_tok_s")]
    result["summary"] = {"median_decode_tok_s": statistics.median(rates) if rates else None,
                         "greedy_code_decode_tok_s": result["cases"]["greedy-code"].get("decode_tok_s")}
    pathlib.Path(a.out).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(json.dumps(result["summary"]))


def compare(a):
    ref, run = (json.loads(pathlib.Path(p).read_text()) for p in (a.reference, a.run))
    if ref.get("suite_version") != run.get("suite_version"):
        print("suite versions differ"); sys.exit(2)
    keys = ("sha", "output_tokens", "stop_reason")
    bad = []
    for cid, want in ref["cases"].items():
        got = run["cases"].get(cid, {})
        if any(got.get(k) != want.get(k) for k in keys):
            bad.append(cid)
    for cid, got in run.get("concurrent", {}).items():
        if any(got.get(k) != ref["cases"][cid].get(k) for k in keys):
            bad.append(cid + " (concurrent)")
    total = len(ref["cases"]) + len(run.get("concurrent", {}))
    print(f"public suite: {total - len(bad)} equal, {len(bad)} differ" + (": " + ", ".join(bad) if bad else ""))
    sys.exit(0 if not bad else 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--url", required=True)
    r.add_argument("--key-file", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="")
    c = sub.add_parser("compare")
    c.add_argument("reference")
    c.add_argument("run")
    a = p.parse_args()
    record(a) if a.cmd == "record" else compare(a)


if __name__ == "__main__":
    main()

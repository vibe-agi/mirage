#!/usr/bin/env python3
"""KV6 probe: an agent's side question forks the agent's decoding turn; both outputs equal isolated runs.

  kv6_busy_fork_probe.py --url http://HOST:PORT --key-file FILE [--size 20000] [--out run.json]

1. References, each alone in a fresh session (greedy): the turn (a ~SIZE-token synthetic module, 300 output tokens)
   and the side question (the same conversation plus a short exchange, 24 output tokens).
2. Live, one session and one agent id (Claude Code's x-claude-code-session-id / x-claude-code-agent-id): the turn,
   then, once it streams its first token, the side question while the turn still decodes.
PASS: both live texts equal their references byte for byte, and the side question finished before the turn
(it ran beside it). The side question's time to first token is reported; with KV6 it is seconds (a fork of the
live turn plus a short prefill), before KV6 it waited for the whole turn. The frontend's request line for the side
question shows kept/cached ~= the turn's prompt. The API key is read from --key-file and never printed.
"""
import argparse
import http.client
import json
import pathlib
import sys
import threading
import time
import urllib.parse
import uuid

MODEL = "deepseek-v4.1-flash"


def module(lines, tag):
    return (f"Project {tag}.\n\n" + "\n".join(f"def f_{tag}_{i}(x):\n    return (x * {i}) % 97\n" for i in range(lines))
            + "\n\nExplain what this module computes, function by function.")


def stream(url, headers, body, on_first=None):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3600)
    t0 = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(dict(body, model=MODEL, stream=True, temperature=0)), headers)
    r = c.getresponse()
    if r.status != 200:
        return {"error": f"HTTP {r.status}: {r.read()[:200]!r}"}
    ttft, text = None, []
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
            if ttft is None and piece:  # empty deltas are prefill progress events
                ttft = time.monotonic() - t0
                if on_first:
                    on_first()
            text.append(piece)
    c.close()
    return {"ttft_s": round(ttft, 3) if ttft else None, "total_s": round(time.monotonic() - t0, 3),
            "end": time.monotonic(), "text": "".join(text)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--key-file", required=True)
    p.add_argument("--size", type=int, default=20000, help="approximate turn prompt tokens")
    p.add_argument("--out")
    a = p.parse_args()
    base = {"content-type": "application/json", "anthropic-version": "2023-06-01",
            "x-api-key": pathlib.Path(a.key_file).read_text().strip()}
    turn_msgs = [{"role": "user", "content": module(max(4, a.size // 20), "kv6")}]
    side_msgs = turn_msgs + [{"role": "assistant", "content": "Working on it."},
                             {"role": "user", "content": "In one sentence: what is the module's name?"}]
    turn = {"max_tokens": 300, "messages": turn_msgs}
    side = {"max_tokens": 24, "messages": side_msgs}

    def headers(session, agent):
        return dict(base, **{"x-claude-code-session-id": session, "x-claude-code-agent-id": agent})

    ref_turn = stream(a.url, headers(str(uuid.uuid4()), "ref-turn"), turn)
    ref_side = stream(a.url, headers(str(uuid.uuid4()), "ref-side"), side)
    session, agent = str(uuid.uuid4()), "kv6-agent"
    started = threading.Event()
    live = {}
    t = threading.Thread(target=lambda: live.__setitem__("turn", stream(a.url, headers(session, agent), turn,
                                                                         on_first=started.set)))
    t.start()
    if not started.wait(600):
        sys.exit("the live turn produced no token")
    live["side"] = stream(a.url, headers(session, agent), side)
    t.join()
    errors = [k for k, v in (("ref_turn", ref_turn), ("ref_side", ref_side), ("turn", live["turn"]),
                             ("side", live["side"])) if "error" in v]
    result = {
        "size": a.size,
        "errors": errors,
        "turn_identical": live["turn"].get("text") == ref_turn.get("text"),
        "side_identical": live["side"].get("text") == ref_side.get("text"),
        "side_beside_turn": not errors and live["side"]["end"] < live["turn"]["end"],
        "side_ttft_s": live["side"].get("ttft_s"), "side_total_s": live["side"].get("total_s"),
        "ref_side_ttft_s": ref_side.get("ttft_s"), "turn_total_s": live["turn"].get("total_s"),
    }
    result["pass"] = not errors and result["turn_identical"] and result["side_identical"] and \
        result["side_beside_turn"]
    print(json.dumps(result, indent=1))
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()

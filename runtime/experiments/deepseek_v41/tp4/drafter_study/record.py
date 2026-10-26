#!/usr/bin/python3
"""Runs ON spark-2a59: replays requests.jsonl against the TP4 frontend one at a time and
records every stream delta with its arrival time (per-verify bursts), the block structure
and rank 0's [v41-speculation] counter line before/after each request.
Uses ar_probe's endpoint and key (the key is never printed).

usage: record.py requests.jsonl out.jsonl [pause_s] [only_ids,...]
"""
import http.client
import os
import json
import subprocess
import sys
import time

sys.path.insert(0, "/home/null/v2-identity")
import ar_probe  # noqa: E402

CONTAINER = os.environ.get("D1_RANK0_CONTAINER", "mirage-tp4-20261022-v1-r0")  # rank 0 container for the counter lines


def spec_line():
    try:
        out = subprocess.run(["docker", "logs", "--tail", "300", CONTAINER], capture_output=True, text=True,
                             timeout=30)
        lines = [l for l in (out.stdout + out.stderr).splitlines() if l.startswith("[v41-speculation]")]
        return lines[-1] if lines else None
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


def stream(body, session):
    h = dict(ar_probe.HDR)
    h["x-claude-code-session-id"] = session
    c = http.client.HTTPConnection(ar_probe.HOST, ar_probe.PORT, timeout=3600)
    t0 = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(body), h)
    r = c.getresponse()
    if r.status != 200:
        return {"error": f"HTTP {r.status}: {r.read()[:300]!r}"}
    events, blocks, usage, stop = [], [], {}, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        t = time.monotonic() - t0
        ev = json.loads(line[5:])
        ty = ev.get("type")
        if ty == "content_block_start":
            cb = ev["content_block"]
            blocks.append({"type": cb["type"], "name": cb.get("name"), "start": t})
        elif ty == "content_block_delta":
            d = ev["delta"]
            piece = d.get("thinking") or d.get("text") or d.get("partial_json") or ""
            if piece:
                events.append([round(t, 5), ev.get("index", len(blocks) - 1), piece])
        elif ty == "message_start":
            usage.update(ev["message"].get("usage", {}))
        elif ty == "message_delta":
            usage.update(ev.get("usage", {}))
            stop = ev.get("delta", {}).get("stop_reason", stop)
    return {"total_s": round(time.monotonic() - t0, 3), "usage": usage, "stop_reason": stop, "blocks": blocks,
            "events": events}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    pause = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 and sys.argv[4] else None
    with open(dst, "a") as out:
        for line in open(src):
            req = json.loads(line)
            if only and req["id"] not in only:
                continue
            before = spec_line()
            res = stream(req["body"], session=f"d1-{req['id']}-{int(time.time())}")
            time.sleep(1.0)
            res.update({"id": req["id"], "kind": req["kind"], "spec_before": before, "spec_after": spec_line()})
            out.write(json.dumps(res) + "\n")
            out.flush()
            n = len(res.get("events", []))
            print(req["id"], res.get("error") or f"{res['usage'].get('output_tokens')} tok, {n} deltas, "
                  f"{res['total_s']} s, stop={res['stop_reason']}", flush=True)
            time.sleep(pause)


if __name__ == "__main__":
    main()

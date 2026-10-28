#!/usr/bin/env python3
"""KV2 long-conversation rollback probe (docs/plans/2026-10-28-kv-cache.md §5.6 step 4). Runs on rank 0's host.

  kv2_rollback_probe.py --url http://HOST:PORT --key-file FILE --unit UNIT [--turns 10] [--turn-tokens 35000]
                        [--depths 4000,40000,150000,300000] [--holder] [--cold] [--system-test] [--out run.json]

(a) One session grows a synthetic conversation (a ~3K-token system prompt, then TURNS user turns of about TURN_TOKENS
    tokens of code, each answered greedily) to about TURNS x TURN_TOKENS positions. Then, per depth d, a prompt that
    diverges about d tokens behind the end of the bank's history (the user turn holding that position has its lines
    changed from there on), followed by the original conversation again (back to the main branch). For each request
    the frontend's request line (journal of UNIT) gives prompt, cached (restored position), kept (planned reuse =
    the divergence) and slot. Pass per divergence: cached > 0, cached <= kept, and kept - cached <= 8192 when the depth
    is <= 16K (deeper ones are reported: the nearest kept anchor or spread checkpoint).
(b) --holder: a second session first takes a bank with a short prompt, so the long conversation lands on another
    bank (slot printed; slots 1-2 were the 4-checkpoint banks before KV2).
(c) --system-test: in the same session, a new system prompt (restores to 0), then the same system prompt with a
    different first user turn: cached must be > 0 and within a few tokens of kept (the system boundary checkpoint).
(d) --cold-from RUN.json right after a restart (empty banks): each divergent prompt sent to a fresh session must
    generate byte-identical text (and land with cached=0). --cold in the same run is NOT cold: KV1's bank choice
    gives the fresh session the bank holding its whole prefix (it then only checks a second restore).
The API key is read from --key-file and never printed. Empty deltas (KV1 prefill progress events) are not tokens.
"""
import argparse
import http.client
import json
import pathlib
import subprocess
import time
import urllib.parse
import uuid

MODEL = "deepseek-v4.1-flash"
LINE_TOKENS = 20  # about this many tokens per synthetic line (prefill_probe.py's estimate)


def lines(tag, start, count, variant=""):
    return "\n".join(f"def f_{tag}{variant}_{i}(x):\n    return (x * {i}) % 97\n" for i in range(start, start + count))


def user_turn(tag, n_lines, cut=None):
    """A code module of n_lines functions; with cut, the lines from cut on are a different variant."""
    if cut is None:
        body = lines(tag, 0, n_lines)
    else:
        body = lines(tag, 0, cut) + "\n" + lines(tag, cut, n_lines - cut, variant="x")
    return f"Module {tag}.\n\n{body}\n\nName the module's most common return expression in five words."


def system_prompt(tag):
    rules = "\n".join(f"Rule {i}: keep answer {tag} item {i} short and exact; prefer code over prose when asked." for i in range(150))
    return f"You are a careful coding assistant ({tag}).\n{rules}"


class Client:
    def __init__(self, url, key):
        u = urllib.parse.urlparse(url)
        self.host, self.port = u.hostname, u.port or 80
        self.headers = {"content-type": "application/json", "anthropic-version": "2023-06-01", "x-api-key": key}

    def send(self, session, system, messages, max_tokens=32):
        body = {"model": MODEL, "stream": True, "max_tokens": max_tokens, "temperature": 0, "system": system,
                "messages": messages}
        c = http.client.HTTPConnection(self.host, self.port, timeout=7200)
        t0 = time.monotonic()
        c.request("POST", "/v1/messages", json.dumps(body), dict(self.headers, **{"x-claude-code-session-id": session}))
        r = c.getresponse()
        if r.status != 200:
            return {"error": f"HTTP {r.status}: {r.read()[:200]!r}"}
        ttft, text, msg_id, stop = None, [], None, None
        for raw in r:
            if not raw.startswith(b"data:"):
                continue
            try:
                ev = json.loads(raw[5:])
            except ValueError:
                continue
            kind = ev.get("type")
            if kind == "message_start":
                msg_id = (ev.get("message") or {}).get("id")
            elif kind == "content_block_delta":
                d = ev["delta"]
                piece = d.get("text", "") + d.get("thinking", "") + d.get("partial_json", "")
                if piece and ttft is None:
                    ttft = time.monotonic() - t0
                text.append(piece)
            elif kind == "message_delta":
                stop = (ev.get("delta") or {}).get("stop_reason") or stop
        c.close()
        return {"id": msg_id, "ttft_s": round(ttft, 3) if ttft else None, "total_s": round(time.monotonic() - t0, 3),
                "text": "".join(text), "stop": stop}


def log_line(unit, msg_id, since):
    """The frontend's request line for msg_id: prompt, cached, kept, slot, evicted, spliced, splice_missed."""
    for _ in range(20):
        out = subprocess.run(["journalctl", "--user", "-u", unit, "--since", since, "--no-pager", "-o", "cat"],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            if f"[mirage] {msg_id} " in line:
                fields = dict(p.split("=", 1) for p in line.split() if "=" in p)
                return {k: fields.get(k) for k in ("prompt", "cached", "kept", "slot", "evicted", "spliced",
                                                    "splice_missed", "prefill_ms", "generated")}
        time.sleep(1)
    return {"missing": True}


def divergent_prompt(tag, convo, turn_end, n_lines, history, depth):
    """The prompt that diverges about `depth` tokens behind `history` (see main)."""
    target = history - depth
    k = next(i for i in range(len(turn_end)) if turn_end[i] > target)
    start = turn_end[k - 1] if k else 0
    cut = max(1, min(n_lines - 1, (target - start) // LINE_TOKENS))
    return target, convo[:2 * k] + [{"role": "user", "content": user_turn(f"t{k}{tag}", n_lines, cut=cut)}]


def cold_from(a, cl, since):
    run = json.loads(pathlib.Path(a.cold_from).read_text())
    s, rows = run["summary"], run["rows"]
    tag, n_lines = s["tag"], max(4, s["turn_tokens"] // LINE_TOKENS)
    system = system_prompt("main" + tag)
    convo = []
    for k in range(s["turns"]):
        grow = next(r for r in rows if r["label"] == f"grow{k}")
        convo += [{"role": "user", "content": user_turn(f"t{k}{tag}", n_lines)},
                  {"role": "assistant", "content": grow.get("text") or "ok"}]
    out = []
    for depth in (int(d) for d in a.depths.split(",")):
        warm = next(r for r in rows if r["label"] == f"diverge{depth}")
        _, prompt = divergent_prompt(tag, convo, s["turn_end"], n_lines, s["history"], depth)
        r = cl.send(str(uuid.uuid4()), system, prompt)
        line = log_line(a.unit, r["id"], since) if r.get("id") else {}
        res = {"depth": depth, "id": r.get("id"), "ttft_s": r.get("ttft_s"), "prompt": line.get("prompt"),
               "warm_prompt": warm.get("prompt"), "cached": line.get("cached"), "slot": line.get("slot"),
               "cold": line.get("cached") == "0", "identical": r.get("text") == warm.get("text")
               and r.get("stop") == warm.get("stop"), "error": r.get("error")}
        out.append(res)
        print("COLD " + json.dumps(res), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True)
    p.add_argument("--key-file", required=True)
    p.add_argument("--unit", required=True)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--turn-tokens", type=int, default=35000)
    p.add_argument("--depths", default="4000,40000,150000,300000")
    p.add_argument("--holder", action="store_true")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--system-test", action="store_true")
    p.add_argument("--tag", default=uuid.uuid4().hex[:6])
    p.add_argument("--out")
    p.add_argument("--cold-from", help="a previous run's --out file: rebuild its divergent prompts (same tag, the "
                   "recorded assistant texts) and send each to a fresh session. Run it right after a restart (empty "
                   "banks): KV1's bank choice gives a fresh session the bank that holds its prefix, so 'cold' is "
                   "only cold when no bank holds it (check cached=0)")
    a = p.parse_args()
    cl = Client(a.url, pathlib.Path(a.key_file).read_text().strip())
    since = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - 5))
    rows = []
    if a.cold_from:
        return cold_from(a, cl, since)

    def run(label, session, system, messages, **kw):
        r = cl.send(session, system, messages)
        row = {"label": label, **{k: r.get(k) for k in ("id", "ttft_s", "total_s", "stop", "error")},
               **(log_line(a.unit, r["id"], since) if r.get("id") else {}), "text": r.get("text")}
        row.update(kw)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "text"}), flush=True)
        return r, row

    if a.holder:
        run("holder", str(uuid.uuid4()), system_prompt("holder" + a.tag),
            [{"role": "user", "content": user_turn("h" + a.tag, 1000)}])

    session, system = str(uuid.uuid4()), system_prompt("main" + a.tag)
    n_lines = max(4, a.turn_tokens // LINE_TOKENS)
    convo, turn_end = [], []  # turn_end[k]: the bank's history length after turn k (prompt + generated)
    for k in range(a.turns):
        convo.append({"role": "user", "content": user_turn(f"t{k}{a.tag}", n_lines)})
        r, row = run(f"grow{k}", session, system, list(convo))
        convo.append({"role": "assistant", "content": r.get("text") or "ok"})
        turn_end.append(int(row.get("prompt") or 0) + int(row.get("generated") or 0))
    history = turn_end[-1]
    main_next = convo + [{"role": "user", "content": user_turn(f"next{a.tag}", 50)}]
    results = []
    for depth in (int(d) for d in a.depths.split(",")):
        # The user turn holding `target`: turn k spans [turn_end[k-1], turn_end[k]) (its user part comes first).
        target, divergent = divergent_prompt(a.tag, convo, turn_end, n_lines, history, depth)
        _, drow = run(f"diverge{depth}", session, system, divergent, depth=depth, target=target)
        res = {"depth": depth, "target": target, "prompt": drow.get("prompt"), "kept": drow.get("kept"),
               "cached": drow.get("cached"), "slot": drow.get("slot")}
        try:
            kept, cached = int(drow["kept"]), int(drow["cached"])
            res["gap"] = kept - cached
            res["pass"] = cached > 0 and cached <= kept and (depth > 16384 or kept - cached <= 8192)
        except (KeyError, TypeError, ValueError):
            res["pass"] = False
        if a.cold:
            _, crow = run(f"cold{depth}", str(uuid.uuid4()), system, divergent, depth=depth)
            res["cold_cached"] = crow.get("cached")
            res["identical"] = crow.get("text") == drow.get("text") and crow.get("stop") == drow.get("stop")
            res["pass"] = res["pass"] and res["identical"]
        _, brow = run(f"back{depth}", session, system, main_next, depth=depth)
        res["back"] = {"kept": brow.get("kept"), "cached": brow.get("cached"), "prompt": brow.get("prompt")}
        results.append(res)
        print("RESULT " + json.dumps(res), flush=True)

    if a.system_test:
        s2 = system_prompt("sys2" + a.tag)
        _, r1 = run("system_new", session, s2, [{"role": "user", "content": user_turn(f"s1{a.tag}", 100)}])
        _, r2 = run("system_same", session, s2, [{"role": "user", "content": user_turn(f"s2{a.tag}", 100)}])
        try:
            ok = int(r2["cached"]) > 0 and 0 <= int(r2["kept"]) - int(r2["cached"]) <= 16
        except (KeyError, TypeError, ValueError):
            ok = False
        res = {"system_test": True, "first": {"cached": r1.get("cached"), "kept": r1.get("kept")},
               "second": {"cached": r2.get("cached"), "kept": r2.get("kept"), "slot": r2.get("slot")}, "pass": ok}
        results.append(res)
        print("RESULT " + json.dumps(res), flush=True)

    summary = {"tag": a.tag, "session": session, "turns": a.turns, "turn_tokens": a.turn_tokens, "history": history,
               "turn_end": turn_end, "results": results,
               "pass": all(r.get("pass") for r in results)}
    print(json.dumps(summary), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()

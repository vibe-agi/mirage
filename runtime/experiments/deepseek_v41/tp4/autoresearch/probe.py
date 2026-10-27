#!/usr/bin/python3
"""Runs ON rank 0's host against the TP4 frontend. Prints one JSON object:
per-prompt greedy decode rates and output sha256 (runs x prompts), the tool-call
round trip, an ~17K-token needle check and rank 0's MemAvailable. The API key is
read from the release's frontend-config.json and never printed."""
import hashlib, http.client, json, os, pathlib, random, sys, time, uuid


def _endpoint():
    """The release dir and frontend address, from the environment (gate.sh / harness.py set them from the
    cluster conf: RELEASE_DIR, SERVER_ADDR); no host or path is named here."""
    try:
        release, addr = os.environ["MIRAGE_TP4_RELEASE"], os.environ["MIRAGE_TP4_SERVER_ADDR"]
    except KeyError as e:
        raise SystemExit("set %s (gate.sh and harness.py set it from the cluster conf)" % e)
    host, _, port = addr.rpartition(":")
    return pathlib.Path(release), host, int(port)


RELEASE, HOST, PORT = _endpoint()
cfg = json.loads((RELEASE / "frontend-config.json").read_text())
ref = cfg["environment"]["MIRAGE_API_KEY"]
KEY = pathlib.Path(ref["from_file"]).read_text().strip() if isinstance(ref, dict) else ref
HDR = {"content-type": "application/json", "x-api-key": KEY, "anthropic-version": "2023-06-01"}
PROMPTS = {
    "bptree": "Explain in at least300 words how a B+ tree supports range queries, including page access, "
              "linked leaves and database tradeoffs.",
    "code": "Write a Python function parse_iso_duration(s) that parses ISO-8601 durations like 'P3DT4H5M6S' "
            "into a datetime.timedelta, with input validation and three unit tests using pytest.",
    "prose": "Write a short essay on why standardized shipping containers changed world trade more than any "
             "single invention of the twentieth century.",
}


def stream(body, session=None, timeout=900):
    h = dict(HDR)
    if session: h["x-claude-code-session-id"] = session
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.monotonic(); c.request("POST", "/v1/messages", json.dumps(body), h); r = c.getresponse()
    if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
    stamps, text, usage = [], [], {}
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"): continue
        ev = json.loads(line[5:])
        if ev.get("type") == "content_block_delta":
            d = ev["delta"]; piece = d.get("thinking") or d.get("text") or d.get("partial_json") or ""
            if piece: stamps.append(time.monotonic()); text.append(piece)
        elif ev.get("type") == "message_start": usage.update(ev["message"].get("usage", {}))
        elif ev.get("type") == "message_delta": usage.update(ev.get("usage", {}))
    out = usage.get("output_tokens", len(stamps))
    return {"total_s": round(time.monotonic() - t0, 3), "ttft_s": round(stamps[0] - t0, 3) if stamps else None,
            "output_tokens": out, "decode_tok_s": round((out - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0,
            "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16], "text": "".join(text)}


def call(body):
    c = http.client.HTTPConnection(HOST, PORT, timeout=900)
    c.request("POST", "/v1/messages", json.dumps(body), HDR); r = c.getresponse(); d = json.loads(r.read())
    if r.status != 200: raise RuntimeError(f"HTTP {r.status}: {d}")
    return d


def tool_check():
    tools = [dict(name="add", description="Add two integers", input_schema=dict(type="object",
             properties=dict(a=dict(type="integer"), b=dict(type="integer")), required=["a", "b"]))]
    m = [dict(role="user", content="Use the add tool to compute 17 + 25, then tell me the result.")]
    d = call(dict(model="deepseek-v4.1-flash", max_tokens=400, temperature=0, messages=m, tools=tools))
    uses = [b for b in d["content"] if b["type"] == "tool_use"]
    ok = bool(uses) and uses[0]["name"] == "add" and uses[0]["input"] == {"a": 17, "b": 25}
    if ok:
        m += [dict(role="assistant", content=d["content"]),
              dict(role="user", content=[dict(type="tool_result", tool_use_id=uses[0]["id"], content="42")])]
        d2 = call(dict(model="deepseek-v4.1-flash", max_tokens=400, temperature=0, messages=m, tools=tools))
        ok = "42" in "".join(b.get("text", "") for b in d2["content"] if b["type"] == "text")
    return {"pass": ok}


def needle_check(target_tokens=18000):
    filler = ("The quarterly maintenance log notes routine checks of pumps, valves, sensors and cabling; "
              "no anomalies were recorded and all readings stayed within the documented tolerances. ")
    rng = random.Random(20261022); lines = max(8, target_tokens // 33); needles = {}
    for depth in (0.05, 0.5, 0.9):
        needles[int(lines * depth)] = (f"code-{rng.randrange(1000, 9999)}",
                                       f"{rng.choice(['amber', 'cobalt', 'violet', 'ochre', 'teal'])}-{rng.randrange(100, 999)}")
    body = [f"Reference tag {rng.randrange(10**6):06d}.\n"]
    for i in range(lines):
        body.append(f"{needles[i][0]} is {needles[i][1]}.\n" if i in needles else filler + "\n")
    q = "Answer only with 'key: value' lines for these codes: " + ", ".join(k for k, _ in needles.values())
    r = stream(dict(model="deepseek-v4.1-flash", max_tokens=200, temperature=0, stream=True,
                    messages=[dict(role="user", content="".join(body) + "\n" + q)]), session=str(uuid.uuid4()), timeout=3600)
    found = sum(1 for k, v in needles.values() if v in r["text"])
    return {"found": found, "of": 3, "ttft_s": r["ttft_s"], "pass": found == 3}


def cancel_continue_check():
    """Abort a stream after a few tokens, then continue the same session (the
    frontend's keep/digest path): the backend must stay healthy and accept."""
    sess = str(uuid.uuid4())
    u1 = "List twelve European capitals, one per line, then explain why Rome is special."
    c = http.client.HTTPConnection(HOST, PORT, timeout=120)
    c.request("POST", "/v1/messages", json.dumps(dict(model="deepseek-v4.1-flash", max_tokens=200, temperature=0, stream=True,
                                                     messages=[dict(role="user", content=u1)])), {**HDR, "X-Session-Id": sess})
    r = c.getresponse(); text = ""; deltas = 0
    while deltas < 6:
        line = r.readline()
        if not line: break
        if line.startswith(b"data:"):
            try: ev = json.loads(line[5:])
            except Exception: continue
            if ev.get("type") == "content_block_delta":
                deltas += 1; text += ev["delta"].get("text", "")
    c.close()  # abort mid-stream
    time.sleep(1.0)
    c = http.client.HTTPConnection(HOST, PORT, timeout=300)
    c.request("POST", "/v1/messages", json.dumps(dict(model="deepseek-v4.1-flash", max_tokens=96, temperature=0,
                                                     messages=[dict(role="user", content=u1), dict(role="assistant", content=text or "Paris"),
                                                               dict(role="user", content="Continue the list.")])), {**HDR, "X-Session-Id": sess})
    history = [dict(role="user", content=u1), dict(role="assistant", content=text or "Paris"),
               dict(role="user", content="Continue the list.")]
    r = c.getresponse(); body = r.read()
    def text_of(raw):
        try:
            d = json.loads(raw)
            # thinking + text + the generated count: an off-by-one state shows up in any of them
            return "".join(b.get("thinking", "") + "\x1f" + b.get("text", "") for b in d.get("content", [])) + \
                "\x1e%s" % d.get("usage", {}).get("output_tokens")
        except Exception: return None
    continued = text_of(body)
    # The same history in a fresh session (no cancel, no reuse): greedy outputs must be identical,
    # otherwise the cancelled session's state is off (exp15 / M9c run-ahead class).
    c = http.client.HTTPConnection(HOST, PORT, timeout=300)
    c.request("POST", "/v1/messages", json.dumps(dict(model="deepseek-v4.1-flash", max_tokens=96, temperature=0,
                                                     messages=history)), {**HDR, "X-Session-Id": str(uuid.uuid4())})
    f = c.getresponse(); fresh = text_of(f.read())
    try:
        h = http.client.HTTPConnection(HOST, PORT, timeout=30); h.request("GET", "/healthz"); health = json.loads(h.getresponse().read())["status"]
    except Exception: health = "unknown"
    same = continued is not None and continued == fresh and len(continued) > 8
    return {"aborted_after": deltas, "status": r.status, "health": health, "continuation_equals_fresh": same,
            "continued": (continued or "")[:60], "fresh": (fresh or "")[:60],
            "pass": r.status == 200 and f.status == 200 and health == "ok" and same}


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    results = {"prompts": {}, "mem_available_gib_rank0": None}
    for name, prompt in PROMPTS.items():
        session = str(uuid.uuid4()); rows = []
        for _ in range(runs):
            r = stream(dict(model="deepseek-v4.1-flash", max_tokens=128, temperature=0, top_p=1, stream=True,
                            messages=[dict(role="user", content=prompt)]), session=session)
            rows.append({k: r[k] for k in ("total_s", "ttft_s", "output_tokens", "decode_tok_s", "sha")})
        results["prompts"][name] = rows
    results["tool"] = tool_check()
    results["needle"] = needle_check()
    results["cancel_continue"] = cancel_continue_check()
    mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    results["mem_available_gib_rank0"] = round(mem["MemAvailable"] / 1048576, 2)
    print(json.dumps(results))


if __name__ == "__main__":
    main()

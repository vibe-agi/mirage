#!/usr/bin/env python3
"""The serving gates of roadmap #3 phases 1 + 1b through the real front: glm_front.py with its EngineDriver on a
glm_engine --slots 2 --joint 2 stack that glm_service.sh creates with the production image and key. Stdlib only (runs
with the host's python3); prints names, digests, counts and rates, never a response's text.

  serve_front.py sessions   --base URL [--key F] --mode solo|interleaved [--workers N] --out X.json
  serve_front.py compare    SOLO.json OTHER.json                    G3: every turn equal   -> exit 0 iff PASS
  serve_front.py idle       --base URL [--key F] --ref SOLO.json --stream-ref TP.json --gaps 360,660,360 --out X.json
                                                                    G5: sustained mixed load across idle gaps
  serve_front.py throughput --base URL [--key F] --out X.json [--tokens N] [--min-overlap F]
                                                                    live G6: each prompt alone, then both at once
  serve_front.py probe      --base URL [--key F] --image PNG --out X.json
                                                                    the serving deploy's fixed requests (digests)

Sessions (SESSIONS): multi-turn chats, each turn the history plus a new user message (greedy with thinking on and
off, seeded sampling with top_p / top_k, an image, streamed and not, Chinese). A turn's record: its status, the
normalised body (id / created / call ids dropped; a stream's chunks assembled) and a digest of it. solo runs one
request at a time; interleaved runs the sessions on N workers at once (N above the engine's 2 slots also exercises the
driver's queue). compare: every (session, turn) of OTHER equals SOLO's (G3); the digests only are printed.
idle (G5): the same sessions in rounds -- every session's turn k on 3 workers while two long greedy streams (THROUGHPUT's
prompts) run beside them -- with the idle gaps between the rounds and /healthz polled through each gap; every turn and
every stream must equal its solo reference (REF: sessions solo; TP: throughput's streams alone), every probe 200, the
front's cached-token counter rising in the rounds after the first two gaps (the sessions whose histories are parked on
the slots go first after each gap: parked slots reused).
throughput (live G6): each prompt alone, then the two at once, streamed and greedy; per stream its decode tokens and
time (first to last token), the outputs of the concurrent pair equal to the solo ones, and the pair's decode overlap:
the share of the shorter stream's decode time during which both decoded (~1 when the two slots decode together, 0
when they ran one after the other; --min-overlap F also fails below F). The analysis (analyze.py) applies G6's bars to
aggregate = both streams' tokens over the pair's decode wall time vs the solo sum, and each stream vs itself alone.
probe (the serving deploy and the serving gates' record): three fixed requests, the same as roadmap #6's deploy checks
-- a greedy text request (its answer's digest), a greedy tool-call request (the calls' count, names and a digest of
names, arguments, reasoning and content) and an image request (--image: the vision corpus shapes, the answer must name
the circle, the square and the triangle; only "ok" or the answer's digest is printed)."""
import argparse
import base64
import hashlib
import http.client
import json
import struct
import sys
import threading
import time
import urllib.parse
import zlib

M = "red-snow-5.3-flash-fp8"
NOTHINK = {"enable_thinking": False}


def png_shapes():
    """A deterministic 96 x 64 RGB PNG: a red square, a green band, a blue block on white (stdlib zlib)."""
    w, h = 96, 64
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if 8 <= x < 36 and 8 <= y < 36:
                px = (220, 30, 30)
            elif 44 <= x < 90 and 40 <= y < 52:
                px = (30, 170, 60)
            elif 56 <= x < 84 and 6 <= y < 30:
                px = (40, 60, 210)
            else:
                px = (255, 255, 255)
            row += bytes(px)
        rows.append(bytes(row))
    raw = zlib.compress(b"".join(rows), 9)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + \
        chunk(b"IEND", b"")


IMAGE_URL = "data:image/png;base64," + base64.b64encode(png_shapes()).decode()

# (name, turns, request options); a turn is a user message (text, or a content list with the image)
SESSIONS = [
    ("greedy-think", ["Explain in three sentences why the sky is blue.",
                      "Now explain why sunsets are red, in two sentences.",
                      "Summarise both answers in one line."], {"max_tokens": 384}),
    ("greedy-nothink-code", ["Write a Python function that checks whether a number is prime.",
                             "Add a docstring and one doctest to it."],
     {"max_tokens": 256, "chat_template_kwargs": NOTHINK}),
    ("seeded-topp", ["Write a four-line poem about a lighthouse.", "Write a second stanza, four lines."],
     {"max_tokens": 160, "temperature": 0.7, "top_p": 0.95, "seed": 1234, "chat_template_kwargs": NOTHINK}),
    ("seeded-topk-stream", ["Name three colours and a fruit for each.", "Pick one of them and describe it."],
     {"max_tokens": 200, "temperature": 1.0, "top_k": 20, "seed": 99, "stream": True}),
    ("image-nothink", [[{"type": "image_url", "image_url": {"url": IMAGE_URL}},
                        {"type": "text", "text": "List every shape in this image together with its colour."}],
                       "Which of those shapes is the largest?"],
     {"max_tokens": 160, "chat_template_kwargs": NOTHINK}),
    ("greedy-zh-stream", ["用两句话介绍长城。", "再用一句话说说它的历史。"], {"max_tokens": 256, "stream": True}),
    ("image-think-stream", [[{"type": "image_url", "image_url": {"url": IMAGE_URL}},
                             {"type": "text", "text": "Describe this picture briefly."}]],
     {"max_tokens": 384, "stream": True}),
    ("greedy-long", ["Describe the water cycle step by step, in detail."], {"max_tokens": 512}),
]
THROUGHPUT = [("tp-a", "Write a detailed, multi-paragraph explanation of how a steam engine works."),
              ("tp-b", "Write a long story about a fox who learns to sail, with several chapters.")]


class Front:
    def __init__(self, base, key_file, timeout=900.0):
        u = urllib.parse.urlparse(base)
        self.host, self.port, self.timeout = u.hostname, u.port or 80, timeout
        self.hdrs = {"Content-Type": "application/json"}
        if key_file:
            self.hdrs["Authorization"] = "Bearer " + open(key_file).read().strip()  # never printed

    def get(self, path):
        c = http.client.HTTPConnection(self.host, self.port, timeout=30)
        try:
            c.request("GET", path, headers={k: v for k, v in self.hdrs.items() if k != "Content-Type"})
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def post(self, body):
        """(status, normalised body, timing): a stream's chunks assembled, the first / last token times kept."""
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.time()
        first = last = None
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(body), self.hdrs)
            r = c.getresponse()
            if not body.get("stream"):
                data = r.read()
                last = time.time()
                try:
                    doc = json.loads(data)
                except ValueError:
                    return r.status, {"raw": data.decode("utf-8", "replace")[:200]}, (t0, None, last)
                return r.status, normalise(doc), (t0, None, last)
            content, reasoning, finish, usage, calls, err = [], [], None, None, [], None
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                doc = json.loads(payload)
                if "error" in doc:
                    err = doc["error"].get("message", "error")
                    continue
                for ch in doc.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content"):
                        now = time.time()
                        first = first or now
                        last = now
                    if d.get("content"):
                        content.append(d["content"])
                    if d.get("reasoning_content"):
                        reasoning.append(d["reasoning_content"])
                    for tc in d.get("tool_calls") or []:
                        calls.append({k: v for k, v in tc.items() if k != "id"})
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if doc.get("usage"):
                    usage = doc["usage"]
            out = {"content": "".join(content), "reasoning": "".join(reasoning), "finish": finish, "calls": calls}
            if usage:
                out["completion_tokens"] = usage.get("completion_tokens")
            if err:
                out["error"] = err
            return r.status, out, (t0, first, last or time.time())
        finally:
            c.close()


def normalise(doc):
    ch = (doc.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    calls = [{k: v for k, v in tc.items() if k != "id"} for tc in m.get("tool_calls") or []]
    out = {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
           "finish": ch.get("finish_reason"), "calls": calls}
    if doc.get("usage"):
        out["completion_tokens"] = doc["usage"].get("completion_tokens")
    if "error" in doc:
        out["error"] = doc["error"]
    return out


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def body_of(opts, messages):
    b = {"model": M, "messages": messages, "temperature": 0}
    b.update(opts)
    if b.get("stream"):
        b["stream_options"] = {"include_usage": True}
    return b


def run_session(front, s, turns=None, record=None, say=print):
    """One session's turns in order (turns: the indices to run, each from the reference history when given)."""
    name, users, opts = s
    hist = []
    out = []
    for k, u in enumerate(users):
        hist.append({"role": "user", "content": u})
        if turns is None or k in turns:
            status, body, t = front.post(body_of(opts, hist))
            rec = {"session": name, "turn": k, "status": status, "body": body, "digest": digest([status, body])}
            out.append(rec)
            if record is not None:
                record.append(rec)
            say("%-20s turn %d: %d %s %5.1f s" % (name, k, status, rec["digest"], t[2] - t[0]))
            content = body.get("content", "")
        else:
            content = turns_ref_content(s, k)
        hist.append({"role": "assistant", "content": content})
    return out


_REF = {}


def turns_ref_content(s, k):
    return _REF[(s[0], k)]["body"].get("content", "")


def cmd_sessions(a):
    front = Front(a.base, a.key)
    lock = threading.Lock()
    recs = []

    def say(m):
        with lock:
            print(m, flush=True)
    t0 = time.time()
    if a.mode == "solo":
        for s in SESSIONS:
            run_session(front, s, record=recs, say=say)
    else:
        todo = list(SESSIONS)

        def worker(w):
            time.sleep(0.4 * w)  # staggered: newcomers' prefills land while others decode
            while True:
                with lock:
                    if not todo:
                        return
                    s = todo.pop(0)
                got = run_session(front, s, say=say)
                with lock:
                    recs.extend(got)
        ts = [threading.Thread(target=worker, args=(w,)) for w in range(a.workers)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    recs.sort(key=lambda r: ([s[0] for s in SESSIONS].index(r["session"]), r["turn"]))
    json.dump({"mode": a.mode, "workers": a.workers, "wall_s": time.time() - t0, "turns": recs}, open(a.out, "w"),
              ensure_ascii=False, indent=0)
    bad = [r for r in recs if r["status"] != 200 or "error" in r["body"]]
    print("sessions %s: %d turns in %.0f s, %d not OK" % (a.mode, len(recs), time.time() - t0, len(bad)))
    return 1 if bad else 0


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    ka = {(r["session"], r["turn"]): r for r in A["turns"]}
    kb = {(r["session"], r["turn"]): r for r in B["turns"]}
    diffs = []
    for k in sorted(set(ka) | set(kb)):
        x, y = ka.get(k), kb.get(k)
        if x is None or y is None:
            diffs.append("%s turn %d: missing in %s" % (k[0], k[1], "the first" if x is None else "the second"))
        elif x["digest"] != y["digest"]:
            diffs.append("%s turn %d: %s vs %s" % (k[0], k[1], x["digest"], y["digest"]))
    errs = [r for r in A["turns"] + B["turns"] if r["status"] != 200 or "error" in r["body"]]
    for d in diffs:
        print("DIFF " + d)
    ok = not diffs and not errs and len(ka) == sum(len(s[1]) for s in SESSIONS)
    print("serve_front compare: %s (%d turns, %d differ, %d not OK; %s %s vs %s %s)" % (
        "PASS" if ok else "FAIL", len(ka), len(diffs), len(errs), A["mode"], a.a.rsplit("/", 1)[-1], B["mode"],
        a.b.rsplit("/", 1)[-1]))
    return 0 if ok else 1


def metrics(front):
    st, data = front.get("/metrics")
    vals = {}
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, v = line.rsplit(" ", 1)
        try:
            vals[name.split("{", 1)[0]] = float(v)
        except ValueError:
            pass
    return vals


def stream_one(front, name, prompt, tokens):
    status, body, t = front.post({"model": M, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                  "max_tokens": tokens, "stream": True, "stream_options": {"include_usage": True},
                                  "chat_template_kwargs": NOTHINK})
    return {"name": name, "status": status, "digest": digest([status, body]), "tokens": body.get("completion_tokens"),
            "t0": t[0], "first": t[1], "last": t[2], "error": body.get("error")}


def pair_overlap(pair):
    """The share of the shorter stream's decode time (first to last token) during which both streams decoded."""
    if any(r.get("first") is None or r.get("last") is None for r in pair):
        return 0.0
    both = min(r["last"] for r in pair) - max(r["first"] for r in pair)
    shorter = min(r["last"] - r["first"] for r in pair)
    return max(0.0, both) / shorter if shorter > 0 else 0.0


def cmd_throughput(a):
    front = Front(a.base, a.key)
    alone = [stream_one(front, n, p, a.tokens) for n, p in THROUGHPUT]
    pair = [None, None]

    def go(i):
        pair[i] = stream_one(front, THROUGHPUT[i][0], THROUGHPUT[i][1], a.tokens)
    ts = [threading.Thread(target=go, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    for r in alone + pair:
        print("%-6s %d tokens %s decode %.2f s %s" % (r["name"], r["tokens"] or -1, r["digest"],
                                                      (r["last"] - r["first"]) if r["first"] else -1, r["status"]))
    ov = pair_overlap(pair)
    json.dump({"tokens": a.tokens, "alone": alone, "pair": pair, "overlap": ov}, open(a.out, "w"), indent=0)
    same = all(x["digest"] == y["digest"] for x, y in zip(alone, pair))
    print("throughput: pair outputs %s the solo ones; decode overlap %.2f of the shorter stream%s" % (
        "equal" if same else "DIFFER from", ov, " (below %.2f)" % a.min_overlap if ov < a.min_overlap else ""))
    return 0 if same and ov >= a.min_overlap else 1


PROBE_TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                   "required": ["city"]}}}]


def probe_raw(front, body):
    """(status, the response document or None): one non-streamed request, the body as the front returned it."""
    c = http.client.HTTPConnection(front.host, front.port, timeout=front.timeout)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), front.hdrs)
        r = c.getresponse()
        data = r.read()
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, None
    finally:
        c.close()


def cmd_probe(a):
    front = Front(a.base, a.key)
    img = "data:image/png;base64," + base64.b64encode(open(a.image, "rb").read()).decode()
    reqs = {
        "text": {"model": M, "temperature": 0, "max_tokens": 48, "chat_template_kwargs": NOTHINK,
                 "messages": [{"role": "user", "content": "List the first ten prime numbers, comma-separated."}]},
        "tool": {"model": M, "temperature": 0, "max_tokens": 768, "tools": PROBE_TOOLS, "messages": [
            {"role": "user", "content": "What is the weather in Paris and in Tokyo right now? Call the tool once for "
                                        "each city."}]},
        "image": {"model": M, "temperature": 0, "max_tokens": 96, "chat_template_kwargs": NOTHINK, "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
                                         {"type": "text", "text": "List every shape in this image together with its "
                                                                  "color."}]}]},
    }
    out, codes = {}, {}
    for name, body in reqs.items():
        st, doc = probe_raw(front, body)
        codes[name] = st
        try:
            m = doc["choices"][0]["message"]
        except (TypeError, KeyError, IndexError):
            out[name] = "ERR %d" % st
            continue
        if st != 200:
            out[name] = "ERR %d" % st
        elif name == "text":
            out[name] = hashlib.sha256((m.get("content") or "").encode()).hexdigest()[:16]
        elif name == "tool":
            calls = m.get("tool_calls") or []
            k = [[x["function"]["name"], x["function"]["arguments"]] for x in calls]
            out[name] = "%d %s %s" % (len(calls), ",".join(n for n, _ in k) or "-", hashlib.sha256(
                json.dumps([k, m.get("reasoning_content"), m.get("content")]).encode()).hexdigest()[:16])
        else:
            ans = (m.get("content") or "").lower()
            out[name] = "ok" if all(w in ans for w in ("circle", "square", "triangle")) else \
                "WRONG (answer %s)" % hashlib.sha256(ans.encode()).hexdigest()[:16]
    json.dump({"probe": out, "status": codes}, open(a.out, "w"), indent=0)
    print("serve_front probe: text %s tool [%s] image %s" % (out["text"], out["tool"], out["image"]))
    return 0 if all(v == 200 for v in codes.values()) and out["image"] == "ok" else 1


def cmd_idle(a):
    front = Front(a.base, a.key)
    ref = json.load(open(a.ref))
    for r in ref["turns"]:
        _REF[(r["session"], r["turn"])] = r
    sref = json.load(open(a.stream_ref))  # throughput's: each stream alone, the same token budget
    if sref["tokens"] != a.tokens:
        raise SystemExit("serve_front idle: --tokens %d but the stream reference has %d" % (a.tokens, sref["tokens"]))
    stream_ref = [r["digest"] for r in sref["alone"]]
    gaps = [float(g) for g in a.gaps.split(",") if g]
    t0 = time.time()
    lock = threading.Lock()
    rounds, probes, streams, metrics_at = [], [], [], []

    def say(m):
        with lock:
            print("[t=%6.0fs] %s" % (time.time() - t0, m), flush=True)
    max_turns = max(len(s[1]) for s in SESSIONS)
    for k in range(max_turns + 1):  # rounds 0 .. max_turns - 1: turn k; the last round repeats turn 0 (fresh slots)
        turn = k if k < max_turns else 0
        todo = [s for s in SESSIONS if turn < len(s[1])]
        if k % 2:  # the sessions served last before a gap (their histories parked on the slots) come first after it
            todo.reverse()
        recs = []

        def worker():
            while True:
                with lock:
                    if not todo:
                        return
                    s = todo.pop(0)
                got = run_session(front, s, turns={turn}, say=say)
                with lock:
                    recs.extend(got)
        pair = [None, None]

        def go(i):
            pair[i] = stream_one(front, THROUGHPUT[i][0], THROUGHPUT[i][1], a.tokens)
        ts = [threading.Thread(target=worker) for _ in range(3)] + [threading.Thread(target=go, args=(i,)) for i in
                                                                    range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        rounds.append({"round": k, "turn": turn, "turns": recs})
        streams.append({"round": k, "pair": pair})
        metrics_at.append({"round": k, "t": time.time() - t0, "metrics": metrics(front)})
        say("round %d (turn %d): %d turns, streams %s" % (k, turn, len(recs), [p["digest"] for p in pair]))
        if k < len(gaps):
            end = time.time() + gaps[k]
            say("idle gap %d: %.0f s (slots parked)" % (k + 1, gaps[k]))
            while time.time() < end:
                time.sleep(min(30.0, max(0.0, end - time.time())))
                st, _ = front.get("/healthz")
                probes.append({"t": time.time() - t0, "gap": k + 1, "status": st})
    diffs = []
    for rd in rounds:
        for r in rd["turns"]:
            want = _REF.get((r["session"], r["turn"]))
            if want is None or want["digest"] != r["digest"]:
                diffs.append("round %d %s turn %d" % (rd["round"], r["session"], r["turn"]))
    for sd in streams:
        for i, p in enumerate(sd["pair"]):
            if p["digest"] != stream_ref[i] or p["status"] != 200:
                diffs.append("round %d stream %s" % (sd["round"], p["name"]))
    bad_probes = [p for p in probes if p["status"] != 200]
    cached = [m["metrics"].get("sglang:cached_tokens_total") for m in metrics_at]
    json.dump({"gaps": gaps, "rounds": rounds, "streams": streams, "probes": probes, "metrics": metrics_at},
              open(a.out, "w"), ensure_ascii=False, indent=0)
    for d in diffs:
        print("DIFF " + d)
    # parked slots reused: the rounds right after the first two gaps (turns 1 and 2, the parked sessions first) add
    # cached prompt tokens
    rising = all(isinstance(x, float) for x in cached[:3]) and cached[1] > cached[0] and cached[2] > cached[1]
    ok = not diffs and not bad_probes and rising
    print("serve_front idle: %s (%d rounds, gaps %s s, %d turns + %d streams compared, %d differ; %d / %d probes not "
          "200; cached tokens %s)" % ("PASS" if ok else "FAIL", len(rounds), "/".join("%.0f" % g for g in gaps),
                                      sum(len(r["turns"]) for r in rounds), 2 * len(streams), len(diffs),
                                      len(bad_probes), len(probes), "rising" if rising else "NOT rising: %s" % cached))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sessions")
    p.add_argument("--base", required=True)
    p.add_argument("--key")
    p.add_argument("--mode", choices=("solo", "interleaved"), required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("idle")
    p.add_argument("--base", required=True)
    p.add_argument("--key")
    p.add_argument("--ref", required=True)
    p.add_argument("--stream-ref", required=True)
    p.add_argument("--gaps", default="360,660,360")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--out", required=True)
    p = sub.add_parser("throughput")
    p.add_argument("--base", required=True)
    p.add_argument("--key")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--min-overlap", type=float, default=0.0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--base", required=True)
    p.add_argument("--key")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    return {"sessions": cmd_sessions, "compare": cmd_compare, "idle": cmd_idle, "throughput": cmd_throughput,
            "probe": cmd_probe}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

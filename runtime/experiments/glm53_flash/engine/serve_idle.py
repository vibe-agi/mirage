#!/usr/bin/env python3
"""The idle gate of glm_engine --serve-session in socket mode (--serve-socket PORT; roadmap #3 phase 0): sessions
parked on several slots across idle gaps longer than the RDMA ring's 300 s progress timeout, the first gap with the
cursor connection open (rank 0 waits in FdBuf::underflow and heartbeats), the second with it closed (rank 0 waits in
its accept loop and heartbeats). Per session (SPEC: its slot, prompt and sampling), one request at a time:
  fresh  keep 0, PROMPT                                          -> the reference tokens of `fresh`
  turn   keep |PROMPT| (the snapshot the slot took at |PROMPT| - 1), + PROMPT2  -> the reference of `turn`
Before the gaps: every session's fresh, then every session's turn. After each gap: every session's turn first (it
restores the state its slot parked before the gap), then its fresh. Every answer must equal its reference, tokens and
reused prompt tokens alike (a lost slot state would recompute: the same tokens, but nothing reused).
  serve_idle.py HOST:PORT SPEC.json PROMPT2.json NEW GAP1_S [GAP2_S]   (GAP2_S defaults to GAP1_S)
SPEC: [{"name": "A", "slot": 0, "prompt": "prompt-short.json", "sampling": null | {...}}, ...] (paths relative to SPEC).
The last line is "serve_idle: PASS ..." or "serve_idle: FAIL ..." (exit 0 iff PASS)."""
import json, os, socket, sys, time

host, port = sys.argv[1].rsplit(":", 1)
spec_path, p2, new = sys.argv[2], json.load(open(sys.argv[3])), int(sys.argv[4])
gap1 = float(sys.argv[5])
gap2 = float(sys.argv[6]) if len(sys.argv) > 6 else gap1
base = os.path.dirname(os.path.abspath(spec_path))
sessions = [dict(s, p1=json.load(open(os.path.join(base, s["prompt"])))) for s in json.load(open(spec_path))]
EOS = [154820, 154827, 154829]
T0 = time.time()


def say(msg):
    print("[%s t=%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, msg), flush=True)


def digest_of(tokens):
    d = 0xCBF29CE484222325
    for t in tokens:
        for shift in (0, 8, 16, 24):
            d ^= (t >> shift) & 0xFF
            d = (d * 0x100000001B3) & ((1 << 64) - 1)
    return "%016x" % d


class Conn:
    def __init__(self):
        for attempt in range(60):  # the engine accepts one client at a time, between connections
            try:
                self.sock = socket.create_connection((host, int(port)), timeout=30)
                break
            except OSError:
                time.sleep(2)
        else:
            raise SystemExit("serve_idle: FAIL (cannot connect to %s:%s)" % (host, port))
        self.sock.settimeout(900)
        self.f = self.sock.makefile("rwb", buffering=0)
        self.seq = 0
        ready = self.recv()
        if ready.get("event") != "backend_ready":
            raise SystemExit("serve_idle: FAIL (no backend_ready: %s)" % ready)
        self.caps = ready["capabilities"]
        self.send({"op": "hello", "capabilities": self.caps})
        self.recv()
        self.multi = self.caps.get("max_output_tokens", 0)

    def send(self, doc):
        self.seq += 1
        self.f.write((json.dumps(dict(doc, schema_version=3, sequence=self.seq), separators=(",", ":")) + "\n").encode())

    def recv(self):
        line = self.f.readline()
        if not line:
            raise SystemExit("serve_idle: FAIL (the engine closed the connection)")
        return json.loads(line)

    def request(self, rid, s, keep, append):
        digest = digest_of(s["p1"][:keep])
        doc = {"op": "begin", "request_id": rid, "slot": s["slot"], "keep": keep, "keep_digest": digest,
               "append": append, "eos_ids": EOS, "max_new_tokens": new}
        if s.get("sampling") is not None:
            doc["sampling"] = s["sampling"]
        self.send(doc)
        ev = self.recv()
        if ev.get("event") != "accepted":
            raise SystemExit("serve_idle: FAIL (%s not accepted: %s)" % (rid, ev))
        toks, t0 = [], time.time()
        while True:
            adv = {"op": "advance", "request_id": rid, "max_input_tokens": 4096}
            if self.multi:
                adv["max_output_tokens"] = self.multi
            self.send(adv)
            while True:
                ev = self.recv()
                e = ev.get("event")
                if e == "token":
                    toks.append(ev["token"])
                elif e == "yield":
                    break
                elif e == "done":
                    return {"tokens": toks, "digest": digest_of(toks), "reused": ev.get("reused"),
                            "forward_steps": ev.get("forward_steps"), "stop": ev.get("stop"),
                            "seconds": round(time.time() - t0, 2)}
                elif e in ("rejected", "error"):
                    raise SystemExit("serve_idle: FAIL (%s: %s)" % (rid, ev))

    def close(self):
        self.f.close()
        self.sock.close()


refs, fails, checked = {}, [], 0


def run(c, label, kind, s):
    global checked
    keep, append = (0, s["p1"]) if kind == "fresh" else (len(s["p1"]), p2)
    r = c.request("%s-%s-%s" % (label, s["name"], kind), s, keep, append)
    key = (s["name"], kind)
    print("RESULT " + json.dumps(dict(r, label=label, session=s["name"], slot=s["slot"], kind=kind)), flush=True)
    if key not in refs:
        refs[key] = r
        say("%s %s slot %d %s: %d tokens %s, reused %s (reference)" % (label, s["name"], s["slot"], kind, len(r["tokens"]),
                                                                      r["digest"], r["reused"]))
        return
    ref = refs[key]
    ok = r["tokens"] == ref["tokens"] and r["reused"] == ref["reused"]
    checked += 1
    say("%s %s slot %d %s: %s (digest %s, reused %s; reference %s, reused %s)" % (
        label, s["name"], s["slot"], kind, "OK" if ok else "MISMATCH", r["digest"], r["reused"], ref["digest"],
        ref["reused"]))
    if not ok:
        fails.append("%s/%s/%s" % (label, s["name"], kind))


c = Conn()
say("connected: %d slot(s), sessions %s" % (len(c.caps.get("slots", [])),
                                           ", ".join("%s@%d" % (s["name"], s["slot"]) for s in sessions)))
for s in sessions:
    if not 0 <= s["slot"] < len(c.caps.get("slots", [])):
        raise SystemExit("serve_idle: FAIL (session %s: no slot %d)" % (s["name"], s["slot"]))
for kind in ("fresh", "turn"):
    for s in sessions:
        run(c, "before", kind, s)
for s in sessions:  # an immediate repeat: what "equal" means without any gap
    run(c, "repeat", "turn", s)
say("gap 1: %.0f s idle with the connection open (rank 0 in FdBuf::underflow)" % gap1)
time.sleep(gap1)
for kind in ("turn", "fresh"):
    for s in sessions:
        run(c, "gap1", kind, s)
c.close()
say("gap 2: %.0f s idle with the connection closed (rank 0 in its accept loop)" % gap2)
time.sleep(gap2)
c = Conn()
for kind in ("turn", "fresh"):
    for s in sessions:
        run(c, "gap2", kind, s)
c.close()
ok = not fails and checked == 5 * len(sessions)
say("serve_idle: %s (%d answers checked against their references, %d mismatches%s; gaps %.0f / %.0f s)" % (
    "PASS" if ok else "FAIL", checked, len(fails), (": " + ", ".join(fails)) if fails else "", gap1, gap2))
sys.exit(0 if ok else 1)

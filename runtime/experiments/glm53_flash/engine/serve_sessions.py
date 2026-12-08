#!/usr/bin/env python3
"""Several sessions on one glm_engine --serve-session --slots N (cursor protocol, schema 3; roadmap #3 phase 0, the
per-slot isolation gate). Each session runs serve_client.py's four turns on its own slot -- 1: PROMPT; 2: its whole
history + PROMPT2; 3: keep |PROMPT| (a snapshot restore) + PROMPT2; 4: keep 0, PROMPT + PROMPT2 (a recompute) -- and the
sessions interleave, per pass:
  advance  every session's turn t begins together and their advances alternate round-robin: several live cursors, one
           slot prefilling while another decodes, every command of one slot between another's (time-slicing)
  turn     one request at a time, the sessions taking turns (A's turn t, B's turn t, ...): phase 0's serving pattern
Each (pass, session, turn) prints one "RESULT {json}" line with serve_client.py's fields plus "pass", "session" and
"slot", so a session's turns can be compared with its solo serve_client.py run (same prompt, PROMPT2, NEW, sampling):
tokens, forward_steps, reused and stop must be equal. The last line is "serve_sessions: done ..." (exit 0) or a reason.
  serve_sessions.py SPEC.json PROMPT2.json NEW [serve_tp4.sh args...]
SPEC: [{"name": "A", "slot": 1, "prompt": "prompt-mid.json", "sampling": null | {"temperature": .., "seed": ..}}, ...]
(prompt paths relative to SPEC's directory; distinct slots). PASSES="advance turn" (the default) selects the passes.
SERVE_CMD replaces serve_tp4.sh (a stand-in engine for testing this client)."""
import json, os, subprocess, sys, time

spec_path, p2, new = sys.argv[1], json.load(open(sys.argv[2])), int(sys.argv[3])
spec = json.load(open(spec_path))
base = os.path.dirname(os.path.abspath(spec_path))
sessions = []
for s in spec:
    prompt = json.load(open(os.path.join(base, s["prompt"])))
    sessions.append({"name": s["name"], "slot": int(s["slot"]), "p1": prompt, "prompt_file": s["prompt"],
                     "sampling": s.get("sampling")})
if len({s["slot"] for s in sessions}) != len(sessions) or len({s["name"] for s in sessions}) != len(sessions):
    raise SystemExit("serve_sessions: sessions need distinct names and slots")
passes = os.environ.get("PASSES", "advance turn").split()
if not passes or set(passes) - {"advance", "turn"}:
    raise SystemExit("serve_sessions: PASSES must name advance and / or turn")
here = os.path.dirname(os.path.abspath(__file__))
cmd = os.environ["SERVE_CMD"].split() if os.environ.get("SERVE_CMD") else [here + "/serve_tp4.sh"] + sys.argv[4:]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
seq = 0
EOS = [154820, 154827, 154829]


def send(doc):
    global seq
    seq += 1
    proc.stdin.write((json.dumps(dict(doc, schema_version=3, sequence=seq), separators=(",", ":")) + "\n").encode())


def recv():
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("serve_sessions: backend closed")
    return json.loads(line)


def digest_of(tokens):  # FNV-1a over each token's 4 little-endian bytes (the session history digest)
    d = 0xCBF29CE484222325
    for t in tokens:
        for shift in (0, 8, 16, 24):
            d ^= (t >> shift) & 0xFF
            d = (d * 0x100000001B3) & ((1 << 64) - 1)
    return "%016x" % d


ready = recv()
assert ready.get("event") == "backend_ready", ready
caps = ready["capabilities"]
print("backend_ready:", json.dumps(caps)[:300], flush=True)
n_slots = len(caps.get("slots", []))
for s in sessions:
    if not 0 <= s["slot"] < n_slots:
        raise SystemExit("serve_sessions: session %s on slot %d, the backend has %d slot(s)" % (s["name"], s["slot"], n_slots))
if len(sessions) > caps.get("max_active", 1):
    raise SystemExit("serve_sessions: %d sessions, max_active %s" % (len(sessions), caps.get("max_active")))
send({"op": "hello", "capabilities": caps})
print(recv(), flush=True)
multi = caps.get("max_output_tokens", 0)


class Request:
    """One turn of one session: begun, then advanced until done (the events of a command all name its request)."""

    def __init__(self, ps, s, turn):
        self.s, self.turn = s, turn
        if turn == 1:
            keep, digest, append = 0, digest_of([]), s["p1"]
        elif turn == 2:
            keep, digest, append = s["keep"], s["digest"], p2
        elif turn == 3:
            keep, digest, append = len(s["p1"]), digest_of(s["p1"]), p2
        else:
            keep, digest, append = 0, digest_of([]), s["p1"] + p2
        self.keep, self.append = keep, append
        self.rid = "%s-%s-t%d" % (ps, s["name"], turn)
        self.toks, self.done, self.t0, self.advances = [], None, time.time(), 0
        doc = {"op": "begin", "request_id": self.rid, "slot": s["slot"], "keep": keep, "keep_digest": digest,
               "append": append, "eos_ids": EOS, "max_new_tokens": new}
        if s["sampling"] is not None:
            doc["sampling"] = s["sampling"]
        send(doc)
        ev = recv()
        if ev.get("event") != "accepted":
            raise SystemExit("serve_sessions: %s not accepted: %s" % (self.rid, ev))

    def advance(self):  # one advance; True once done
        adv = {"op": "advance", "request_id": self.rid, "max_input_tokens": 4096}
        if multi:
            adv["max_output_tokens"] = multi
        send(adv)
        self.advances += 1
        while True:
            ev = recv()
            e = ev.get("event")
            if ev.get("request_id") not in (None, self.rid):
                raise SystemExit("serve_sessions: an event of %s during %s's advance" % (ev.get("request_id"), self.rid))
            if e == "token":
                self.toks.append(ev["token"])
            elif e == "yield":
                return False
            elif e == "done":
                self.done = ev
                return True
            elif e in ("rejected", "error"):
                raise SystemExit("serve_sessions: %s: %s" % (self.rid, ev))

    def report(self, ps):
        d = self.done
        self.s["keep"], self.s["digest"] = d["position"], d["digest"]  # turn 2 extends turn 1's whole history
        print("RESULT " + json.dumps({"pass": ps, "session": self.s["name"], "slot": self.s["slot"], "turn": self.turn,
                                      "prompt": len(self.append), "keep": self.keep, "reused": d.get("reused"),
                                      "tokens": self.toks, "digest": digest_of(self.toks),
                                      "forward_steps": d.get("forward_steps"), "stop": d.get("stop"),
                                      "sampling": d.get("sampling"), "advances": self.advances,
                                      "seconds": round(time.time() - self.t0, 3)}), flush=True)
        return self.toks


interleaved = 0  # advances that ran while another session's request was live (the time-slicing actually exercised)
for ps in passes:
    t_pass = time.time()
    outs = {s["name"]: {} for s in sessions}
    for turn in (1, 2, 3, 4):
        if ps == "turn":
            for s in sessions:
                r = Request(ps, s, turn)
                while not r.advance():
                    pass
                outs[s["name"]][turn] = r.report(ps)
            continue
        live = [Request(ps, s, turn) for s in sessions]
        while live:
            for r in list(live):
                if len(live) > 1:
                    interleaved += 1
                if r.advance():
                    outs[r.s["name"]][turn] = r.report(ps)
                    live.remove(r)
    for s in sessions:
        o = outs[s["name"]]
        print("%s pass, session %s (slot %d): turn 3 (restore) equals turn 4 (recompute): %s (%d / %d tokens)"
              % (ps, s["name"], s["slot"], o[3] == o[4], len(o[3]), len(o[4])), flush=True)
    print("%s pass: %.1f s" % (ps, time.time() - t_pass), flush=True)
proc.stdin.close()
proc.wait(timeout=180)
print("serve_sessions: done (%d sessions, passes %s, %d interleaved advances)" % (len(sessions), " ".join(passes),
                                                                                   interleaved), flush=True)

#!/usr/bin/env python3
"""Drive glm_engine --serve-session over the cursor protocol (schema 3), greedy: turn 1 = PROMPT1; turn 2 extends
turn 1's whole history with PROMPT2; turn 3 rolls back to PROMPT1 alone (the engine restores the state snapshot it
took at turn 1's last prompt token) and appends PROMPT2; turn 4 recomputes PROMPT1 + PROMPT2 from nothing. Turn 3's
tokens must equal turn 4's. Prints the tokens, decode tok/s, reused prompt tokens and forward steps per turn,
and per turn one line "RESULT {json}" with every token, their digest (FNV-1a), the forward steps and the engine's
sampling echo. SAMPLING='{"temperature": 1.0, "top_p": 0.95, "seed": 7}' makes every turn a seeded sampled request
(the cursor protocol's sampling object; the same seed in every turn, so turn 3 must still equal turn 4).
SLOT=k runs every turn on slot k (glm_engine --slots N, roadmap #3 phase 0; default 0, a single-slot engine's slot).
  serve_client.py PROMPT1.json PROMPT2.json NEW [serve_tp4.sh args...]"""
import json, os, subprocess, sys, time

p1, p2, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), int(sys.argv[3])
sampling = json.loads(os.environ["SAMPLING"]) if os.environ.get("SAMPLING") else None
slot = int(os.environ.get("SLOT", "0"))
here = os.path.dirname(os.path.abspath(__file__))
# SERVE_CMD replaces serve_tp4.sh (a local fake engine for testing this client)
cmd = os.environ["SERVE_CMD"].split() if os.environ.get("SERVE_CMD") else [here + "/serve_tp4.sh"] + sys.argv[4:]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
seq = 0
def send(doc):
    global seq
    seq += 1
    doc = dict(doc, schema_version=3, sequence=seq)
    proc.stdin.write((json.dumps(doc, separators=(",", ":")) + "\n").encode())
def recv():
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("backend closed")
    return json.loads(line)

ready = recv()
assert ready.get("event") == "backend_ready", ready
caps = ready["capabilities"]
print("backend_ready:", json.dumps(caps)[:300], flush=True)
if "slots" in caps and not 0 <= slot < len(caps["slots"]):
    raise SystemExit("SLOT=%d, the backend has %d slot(s)" % (slot, len(caps["slots"])))
send({"op": "hello", "capabilities": caps})
print(recv(), flush=True)
multi = caps.get("max_output_tokens", 0)
EOS = [154820, 154827, 154829]
if os.environ.get("EXPECT_NO_SAMPLING") == "1":  # the kill switch (MIRAGE_GLM53_SAMPLING=0): no capability, sampled
    send({"op": "begin", "request_id": "ks", "slot": slot, "keep": 0, "keep_digest": "cbf29ce484222325",  # begin refused
          "append": p1[:8], "eos_ids": EOS, "max_new_tokens": 2, "sampling": {"temperature": 1.0, "seed": 1}})
    ev = recv()
    rejected = ev.get("event") == "rejected"
    note = ev.get("message", ev.get("event"))
    while not rejected and ev.get("event") != "done":  # accepted after all: cancel it (as glm_front.py does)
        send({"op": "cancel", "request_id": "ks"})
        ev = recv()
        while ev.get("event") not in ("yield", "done"):
            ev = recv()
    print("kill switch: capabilities.sampling=%s, sampled begin rejected: %s (%s)"
          % (caps.get("sampling"), rejected, note), flush=True)

def digest_of(tokens):  # FNV-1a over each token's 4 little-endian bytes
    d = 0xCBF29CE484222325
    for t in tokens:
        for shift in (0, 8, 16, 24):
            d ^= (t >> shift) & 0xFF
            d = (d * 0x100000001B3) & ((1 << 64) - 1)
    return "%016x" % d

keep, digest = 0, digest_of([])
outs = {}
for turn in (1, 2, 3, 4):
    if turn == 1:
        append = p1
    elif turn == 2:
        append = p2
    elif turn == 3:
        keep, digest, append = len(p1), digest_of(p1), p2
    else:
        keep, digest, append = 0, digest_of([]), p1 + p2
    rid = "t%d" % turn
    begin = {"op": "begin", "request_id": rid, "slot": slot, "keep": keep, "keep_digest": digest, "append": append,
             "eos_ids": EOS, "max_new_tokens": new}
    if sampling is not None:
        begin["sampling"] = sampling
    send(begin)
    print(recv(), flush=True)
    toks, t_first, t_last, t0 = [], None, None, time.time()
    done = None
    while done is None:
        adv = {"op": "advance", "request_id": rid, "max_input_tokens": 4096}
        if multi:
            adv["max_output_tokens"] = multi
        send(adv)
        while True:
            ev = recv()
            e = ev.get("event")
            if e == "token":
                now = time.time()
                t_first = t_first or now
                t_last = now
                toks.append(ev["token"])
            elif e in ("yield",):
                break
            elif e == "done":
                done = ev
                break
            elif e in ("rejected", "error"):
                raise SystemExit(ev)
    n = len(toks)
    rate = (n - 1) / (t_last - t_first) if n > 1 and t_last > t_first else 0
    print("turn %d: prompt %d (keep %d, reused %s), %d tokens, first after %.2f s, decode %.1f tok/s, forward_steps %s, "
          "stop %s" % (turn, len(append), keep, done.get("reused"), n, (t_first or t0) - t0, rate,
                       done.get("forward_steps"), done.get("stop")), flush=True)
    print("  tokens:", toks[:24], flush=True)
    print("RESULT " + json.dumps({"turn": turn, "slot": slot, "prompt": len(append), "keep": keep,
                                  "reused": done.get("reused"), "tokens": toks, "digest": digest_of(toks),
                                  "forward_steps": done.get("forward_steps"),
                                  "stop": done.get("stop"), "sampling": done.get("sampling"),
                                  "first_s": round((t_first or t0) - t0, 3), "decode_tok_s": round(rate, 2)}),
          flush=True)
    outs[turn] = toks
    keep, digest = done["position"], done["digest"]
print("turn 3 (snapshot restore) equals turn 4 (recompute): %s (%d / %d tokens)"
      % (outs[3] == outs[4], len(outs[3]), len(outs[4])), flush=True)
proc.stdin.close()
proc.wait(timeout=120)

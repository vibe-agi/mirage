#!/usr/bin/env python3
"""Sampling's serving contract on glm_engine --serve-session (cursor protocol, schema 3; docs/plans/glm-sampling-design.md
gate 6 and S1), per decoding setting (greedy and seeded sampled ones), on one prompt P:
  A  fresh: keep 0, append P -> tokens a. The prompt's final piece runs as a prefill command that draws the next token
     (kOpPrefill c[2] = 1 when sampled: path 1).
  B  keep |P| - 1, append [P[-1]]: the engine restores the snapshot it took at |P| - 1 and the one-token final piece runs
     as a verify step anchored at the last prompt token (path 2). b must equal a (same position, same logits).
  C  keep |P|, append a[:k]: a continued session feeds the first k tokens as prompt; c must equal a[k:] (a draw depends
     only on the logits, the parameters and the absolute position).
  D  keep 0, append P again (recompute from nothing): d must equal a.
Sampled settings must also differ from the greedy tokens (non-vacuous). Prints one "RESULT {json}" line per request and
"serve_paths: PASS|FAIL ..." at the end (exit 0 iff PASS).
  serve_paths.py PROMPT.json NEW [serve_tp4.sh args...]
  SETTINGS='[{"temperature": 1.0, "top_p": 0.95, "seed": 11}, ...]' replaces the default settings (greedy is always run).
  SLOT=k runs every request on slot k (glm_engine --slots N, roadmap #3 phase 0; default 0)."""
import json, os, subprocess, sys, time

prompt, new = json.load(open(sys.argv[1])), int(sys.argv[2])
here = os.path.dirname(os.path.abspath(__file__))
settings = json.loads(os.environ["SETTINGS"]) if os.environ.get("SETTINGS") else [
    {"temperature": 1.0, "top_p": 0.95, "seed": 11},
    {"temperature": 1.0, "top_p": 1.0, "seed": 12},
    {"temperature": 0.7, "top_p": 0.95, "seed": 13},
    {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 14},
    {"temperature": 1.5, "top_p": 0.9, "seed": 18446744073709551615}]
# SERVE_CMD replaces serve_tp4.sh (a local fake engine for testing this client)
cmd = os.environ["SERVE_CMD"].split() if os.environ.get("SERVE_CMD") else [here + "/serve_tp4.sh"] + sys.argv[3:]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
seq = 0
EOS = [154820, 154827, 154829]
SLOT = int(os.environ.get("SLOT", "0"))


def send(doc):
    global seq
    seq += 1
    proc.stdin.write((json.dumps(dict(doc, schema_version=3, sequence=seq), separators=(",", ":")) + "\n").encode())


def recv():
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("backend closed")
    return json.loads(line)


def digest_of(tokens):
    d = 0xCBF29CE484222325
    for t in tokens:
        for shift in (0, 8, 16, 24):
            d ^= (t >> shift) & 0xFF
            d = (d * 0x100000001B3) & ((1 << 64) - 1)
    return d


ready = recv()
assert ready.get("event") == "backend_ready", ready
caps = ready["capabilities"]
print("backend_ready:", json.dumps(caps)[:300], flush=True)
if not caps.get("sampling"):
    raise SystemExit("serve_paths: the engine advertises no sampling")
send({"op": "hello", "capabilities": caps})
recv()
multi = caps.get("max_output_tokens", 0)
history = []  # the slot's committed history (done.position)


def request(label, keep, append, sampling, n):
    global history
    rid = "%s-%d" % (label, seq)
    doc = {"op": "begin", "request_id": rid, "slot": SLOT, "keep": keep, "keep_digest": "%016x" % digest_of(history[:keep]),
           "append": append, "eos_ids": EOS, "max_new_tokens": n}
    if sampling is not None:
        doc["sampling"] = sampling
    send(doc)
    ev = recv()
    if ev.get("event") != "accepted":
        raise SystemExit("rejected: %s" % ev)
    toks, done, t0 = [], None, time.time()
    while done is None:
        adv = {"op": "advance", "request_id": rid, "max_input_tokens": 4096}
        if multi:
            adv["max_output_tokens"] = multi
        send(adv)
        while True:
            ev = recv()
            e = ev.get("event")
            if e == "token":
                toks.append(ev["token"])
            elif e == "yield":
                break
            elif e == "done":
                done = ev
                break
            elif e in ("rejected", "error"):
                raise SystemExit(ev)
    full = history[:keep] + append + toks
    history = full[:done["position"]]
    print("RESULT " + json.dumps({"label": label, "keep": keep, "append": len(append), "tokens": toks,
                                  "forward_steps": done.get("forward_steps"), "reused": done.get("reused"),
                                  "stop": done.get("stop"), "sampling": done.get("sampling"),
                                  "seconds": round(time.time() - t0, 3)}), flush=True)
    return toks


fails, nonvacuous, k = [], 0, max(1, new // 2)
greedy_a = None
for s in [None] + settings:
    name = "greedy" if s is None else "t%g-p%g-k%d-s%d" % (s["temperature"], s.get("top_p", 1.0), s.get("top_k", 0),
                                                              s.get("seed", 0))
    a = request(name + "-A", 0, prompt, s, new)
    b = request(name + "-B", len(prompt) - 1, prompt[-1:], s, new)
    if len(a) > k:  # a stopped at an EOS before the split: no continuation to check
        c = request(name + "-C", len(prompt), a[:k], s, max(1, new - k))
        ok_c = c == a[k:k + len(c)] and len(c) > 0
    else:
        ok_c = "skipped (eos at %d)" % len(a)
    d = request(name + "-D", 0, prompt, s, new)
    ok_b, ok_d = b == a, d == a
    print("%s: path 1 == path 2 %s, continued == fresh %s, recompute == fresh %s (%d tokens)"
          % (name, ok_b, ok_c, ok_d, len(a)), flush=True)
    if s is None:
        greedy_a = a
    elif a != greedy_a:
        nonvacuous += 1
    if not (ok_b and ok_c is not False and ok_d):
        fails.append(name)
proc.stdin.close()
proc.wait(timeout=180)
ok = not fails and nonvacuous > 0
print("serve_paths: %s (failures %s; %d of %d sampled settings differ from greedy)"
      % ("PASS" if ok else "FAIL", fails, nonvacuous, len(settings)), flush=True)
sys.exit(0 if ok else 1)

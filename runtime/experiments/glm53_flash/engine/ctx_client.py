#!/usr/bin/env python3
"""Roadmap #5 (1M-context validation): the serving phase of a stage window, through the real front (glm_front.py,
OpenAI chat completions, streamed), Python 3 stdlib only. Runs on rank 0's host next to the front; the API key is read
from a file and never printed.

  ctx_client.py BASE KEY_FILE SV_JSON OUT_JSON [--idle-s 360] [--recompute] [--decode-new 600]

SV_JSON is ctx_corpus.py's sv-T.json: a document (the system message) holding three needles (access codes of three
archives at 10 / 50 / 90 % of the prompt) and six distractor notices. Requests, in order, all with thinking off
(chat_template_kwargs enable_thinking false), greedy unless stated:
  probe     a short unrelated question (its answer is the post-gap reference)
  q1        document + question 1 -- the FULL FILL (time to first token = the prefill of the whole window)
  q2, q3    document + questions 2 / 3: the front keeps the document prefix, the engine restores its state snapshot
            at the end of the system block (time to first token: seconds)
  control   document + a question about an archive that is not in it (reported, not scored)
  q1_again  question 1 again: its answer must equal q1's, character for character (restore == the original fill)
  decode_g  document + "continue the ledger", 600 new tokens: decode tok/s at depth (greedy)
  decode_s  the same at temperature 0.7 / top_p 0.95 / seed 1234 (the service's chat default)
  -- idle --idle-s seconds (> the RDMA ring's 300 s progress timeout) with the connection closed --
  q1_idle   question 1 after the gap: equal to q1
  probe2    the probe again: equal to probe (it also drops the document's snapshots: its prompt shares no prefix)
  q1_recompute (--recompute)  question 1 once more, now a full recompute from position 0: equal to q1
Every request's record (answer, time to first token, decode rate, usage, the front's cached-token counter delta)
is written to OUT_JSON after each request, and OUT_JSON.done holds the exit status at the end. The verdicts are
analyze.py's (the rules are pre-registered in the plan); this client only reports.
"""
import argparse, http.client, json, os, sys, time, urllib.parse


def now():
    return time.monotonic()


def host_memory(front_port):
    """MemAvailable of this host (rank 0's) and the front's resident set (the glm_front.py process serving
    --port front_port, found in /proc), in GB; None where unreadable."""
    out = {"mem_available_gb": None, "front_rss_gb": None}
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    out["mem_available_gb"] = round(int(line.split()[1]) * 1024 / 1e9, 3)
    except OSError:
        pass
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as fh:
                argv = fh.read().split(b"\0")
            if not any(a.endswith(b"glm_front.py") for a in argv) or str(front_port).encode() not in argv:
                continue
            with open("/proc/%s/status" % pid) as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        out["front_rss_gb"] = round(int(line.split()[1]) * 1024 / 1e9, 3)
        except OSError:
            continue
    return out


class Front:
    def __init__(self, base, key):
        u = urllib.parse.urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.key = key

    def metric(self, name):
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=30)
            c.request("GET", "/metrics")
            body = c.getresponse().read().decode()
            c.close()
        except OSError:
            return None
        for line in body.splitlines():
            if line.startswith(name + "{") or line.startswith(name + " "):
                try:
                    return float(line.rsplit(" ", 1)[1])
                except ValueError:
                    return None
        return None

    def healthy(self):
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=10)
            c.request("GET", "/healthz")
            ok = c.getresponse().status == 200
            c.close()
            return ok
        except OSError:
            return False

    def chat(self, messages, max_tokens, sampling=None):
        """One streamed chat completion -> a record (no exception escapes: errors are recorded)."""
        body = {"model": "red-snow-5.3-flash-fp8", "messages": messages, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        if sampling:
            body.update(sampling)
        else:
            body["temperature"] = 0.0
        data = json.dumps(body, ensure_ascii=False).encode()
        rec = {"request_bytes": len(data), "content": "", "reasoning": "", "error": None}
        cached0 = self.metric("sglang:cached_tokens_total")
        t0 = now()
        t_first = t_last = None
        chunks = 0
        try:
            c = http.client.HTTPConnection(self.host, self.port, timeout=None)  # a 1M fill takes hours
            c.request("POST", "/v1/chat/completions", body=data,
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
            r = c.getresponse()
            rec["status"] = r.status
            if r.status != 200:
                rec["error"] = "HTTP %d: %s" % (r.status, r.read()[:400].decode(errors="replace"))
                c.close()
                return rec
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data: "):
                    continue
                payload = line[6:]
                if payload == b"[DONE]":
                    break
                ev = json.loads(payload)
                if "error" in ev:
                    rec["error"] = ev["error"]
                    continue
                if ev.get("usage"):
                    rec["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    txt = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if d.get("content"):
                        rec["content"] += d["content"]
                    if d.get("reasoning_content"):
                        rec["reasoning"] += d["reasoning_content"]
                    if txt:
                        t = now()
                        t_first = t_first if t_first is not None else t
                        t_last = t
                        chunks += 1
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
            c.close()
        except Exception as ex:  # recorded; the run goes on with the next request
            rec["error"] = "%s: %s" % (type(ex).__name__, ex)
        t1 = now()
        rec["total_s"] = round(t1 - t0, 3)
        rec["ttft_s"] = round((t_first if t_first is not None else t1) - t0, 3)
        n = (rec.get("usage") or {}).get("completion_tokens") or 0
        rec["completion_tokens"] = n
        rec["prompt_tokens"] = (rec.get("usage") or {}).get("prompt_tokens")
        rec["decode_tok_s"] = round((n - 1) / (t_last - t_first), 2) if n > 1 and t_last and t_last > t_first else None
        rec["chunks"] = chunks
        cached1 = self.metric("sglang:cached_tokens_total")
        rec["cached_tokens"] = cached1 - cached0 if cached0 is not None and cached1 is not None else None
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("key_file")
    ap.add_argument("sv_json")
    ap.add_argument("out_json")
    ap.add_argument("--idle-s", type=float, default=360.0)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--decode-new", type=int, default=600)
    ap.add_argument("--health-wait-s", type=float, default=1800.0)
    ap.add_argument("--front-port", type=int, default=0, help="the front's --port (its RSS from /proc; 0: the BASE port)")
    ap.add_argument("--run-tag", default="", help="recorded only (the window's RUN_ID)")
    a = ap.parse_args()
    with open(a.key_file) as fh:
        key = fh.read().strip()
    with open(a.sv_json, encoding="utf-8") as fh:
        sv = json.load(fh)
    front = Front(a.base, key)
    fport = a.front_port or front.port
    out = {"T": sv["T"], "run_tag": a.run_tag, "memory": {}, "prompt_tokens_q1_measured": sv["prompt_tokens_q1"], "notices": sv["notices"],
           "questions": [{"name": q["name"], "code": q["code"]} for q in sv["questions"]], "requests": {},
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    def save():
        tmp = a.out_json + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, a.out_json)

    def say(msg):
        print(time.strftime("%H:%M:%SZ ", time.gmtime()) + msg, flush=True)

    def mem(when):
        out["memory"][when] = dict(host_memory(fport), at=time.strftime("%H:%M:%SZ", time.gmtime()))
        save()

    def run(name, messages, max_tokens, sampling=None, expect=None):
        say("%s: sending (%d message(s), %d max tokens)" % (name, len(messages), max_tokens))
        rec = front.chat(messages, max_tokens, sampling)
        rec["at"] = time.strftime("%H:%M:%SZ", time.gmtime())
        if expect is not None:
            rec["expect"] = expect
            rec["found"] = expect in rec["content"]
        out["requests"][name] = rec
        save()
        say("%s: %s ttft %.1f s, total %.1f s, %s tokens, %s tok/s, cached %s, prompt %s%s: %r"
            % (name, "ERROR " + str(rec["error"]) if rec["error"] else "ok", rec["ttft_s"], rec["total_s"],
               rec["completion_tokens"], rec["decode_tok_s"], rec["cached_tokens"], rec["prompt_tokens"],
               "" if expect is None else (" FOUND" if rec["found"] else " not found"), rec["content"][:120]))
        return rec

    t_wait = now()
    while not front.healthy():
        if now() - t_wait > a.health_wait_s:
            out["error"] = "the front never became healthy"
            save()
            open(a.out_json + ".done", "w").write("2\n")
            return 2
        time.sleep(5)
    say("front healthy after %.0f s" % (now() - t_wait))
    doc = {"role": "system", "content": sv["system"]}
    probe_msgs = [{"role": "user", "content": "What is 17 times 23? Reply with the number only."}]
    qs = sv["questions"]
    mem("ready")
    run("probe", probe_msgs, 16)
    run("q1", [doc, {"role": "user", "content": qs[0]["q"]}], 48, expect=qs[0]["code"])
    mem("full_depth")
    run("q2", [doc, {"role": "user", "content": qs[1]["q"]}], 48, expect=qs[1]["code"])
    run("q3", [doc, {"role": "user", "content": qs[2]["q"]}], 48, expect=qs[2]["code"])
    run("control", [doc, {"role": "user", "content": sv["control_question"]["q"]}], 48)
    run("q1_again", [doc, {"role": "user", "content": qs[0]["q"]}], 48, expect=qs[0]["code"])
    run("decode_g", [doc, {"role": "user", "content": sv["decode"]}], a.decode_new)
    run("decode_s", [doc, {"role": "user", "content": sv["decode"]}], a.decode_new,
        sampling={"temperature": 0.7, "top_p": 0.95, "seed": 1234})
    mem("after_decode")
    say("idle %.0f s (connection closed)" % a.idle_s)
    out["idle_from"] = time.strftime("%H:%M:%SZ", time.gmtime())
    save()
    time.sleep(a.idle_s)
    out["idle_to"] = time.strftime("%H:%M:%SZ", time.gmtime())
    run("q1_idle", [doc, {"role": "user", "content": qs[0]["q"]}], 48, expect=qs[0]["code"])
    run("probe2", probe_msgs, 16)
    if a.recompute:
        run("q1_recompute", [doc, {"role": "user", "content": qs[0]["q"]}], 48, expect=qs[0]["code"])
    mem("end")
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    open(a.out_json + ".done", "w").write("0\n")
    say("done: %s" % a.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())

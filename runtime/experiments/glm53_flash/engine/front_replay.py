#!/usr/bin/env python3
"""Reasoning and tool-call parsing through the whole glm_front.py (HTTP, the model's tokenizer and chat template, Detok,
StopMatcher, the parsers), CPU only: replay_engine.py streams the tokens of chosen model outputs (parser_parity.py's
TEXTS: thinking blocks, single / multiple / nested / malformed tool calls) and every response is recorded, normalised
only where the front is random (id, created, call_* ids). Run it with the old front in the old image and the new front
in the new image, then compare: the API outputs must be identical (roadmap #6).
  docker run --rm --network none --user 1000:1000 -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -v MODEL:/model:ro \\
    -v DIR:/t:ro -v OUT:/o --entrypoint python3 IMAGE -I /t/front_replay.py run --model /model --front F --out /o/X.json
  front_replay.py compare A.json B.json        exit 0 iff IDENTICAL
F is the glm_front.py under test (its directory must hold its glm_media.py, and glm_parsers.py for a new front);
replay_engine.py, fake_engine.py and parser_parity.py come from this file's directory. The front runs as
glm_service.sh starts it (no LD_PRELOAD, CUDA_VISIBLE_DEVICES empty, offline Hugging Face, --sampling-defaults model);
requests are greedy (temperature 0), so no seed. Nothing of a rendered prompt is printed or stored (the script holds
the outputs' token ids only)."""
import argparse
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "red-snow-5.3-flash-fp8"
CALL_ID = re.compile(r"^call_[0-9a-f]{24}$")


def cases():
    sys.path.insert(0, HERE)
    import parser_parity as pp
    out = []
    sysmsg = {"role": "system", "content": "You are a helpful assistant."}
    for name in sorted(pp.TEXTS):
        text, toolset = pp.TEXTS[name]
        tools = pp.TOOLSETS[toolset or "weather"]
        first = tools[0]["function"]["name"]
        base = {"model": NAME, "temperature": 0, "max_tokens": 4096,
                "messages": [sysmsg, {"role": "user", "content": "Case %s: answer." % name}]}

        def v(tag, **kw):
            out.append({"case": name, "variant": tag, "text": text, "path": "/v1/chat/completions",
                        "body": dict(base, **kw)})
        v("chat")
        v("chat-stream", stream=True, stream_options={"include_usage": True})
        v("nothink-stream", stream=True, chat_template_kwargs={"enable_thinking": False})
        v("nosep", separate_reasoning=False)
        v("tools", tools=tools)
        v("tools-stream", tools=tools, stream=True)
        v("tools-none", tools=tools, tool_choice="none", stream=True)
        v("tools-named", tools=tools, tool_choice={"type": "function", "function": {"name": first}})
        v("tools-stop-stream", tools=tools, stream=True, stop=["@@"])
        # a long stop string: the front holds back its length - 1 characters and releases them at the end in one
        # delta, so the parsers also see multi-token chunks (a whole short call at once)
        v("tools-longstop-stream", tools=tools, stream=True, stop=["<<" + "x" * 62 + ">>"])
        v("tools-nothink", tools=tools, chat_template_kwargs={"enable_thinking": False}, stream=True)
        v("tools-keep-special", tools=tools, skip_special_tokens=False)
    for name in ("think", "call", "unicode", "two-calls"):
        text = pp.TEXTS[name][0]
        for stream in (False, True):
            out.append({"case": name, "variant": "completion" + ("-stream" if stream else ""), "text": text,
                        "path": "/v1/completions", "body": {"model": NAME, "temperature": 0, "max_tokens": 4096,
                                                            "prompt": "Case %s:" % name, "stream": stream}})
    return out


def norm(x):
    """The response with the front's random fields fixed: id, created, call_<24 hex> (checked, then masked)."""
    if isinstance(x, list):
        return [norm(v) for v in x]
    if not isinstance(x, dict):
        return x
    out = {}
    for k, v in x.items():
        if k == "created":
            out[k] = "<int>" if isinstance(v, int) else v
        elif k == "id" and isinstance(v, str) and (v.startswith("chatcmpl-") or v.startswith("cmpl-")):
            out[k] = v.split("-")[0] + "-<id>"
        elif k == "id" and isinstance(v, str) and v.startswith("call_"):
            out[k] = "call_<id>" if CALL_ID.match(v) else "BAD " + v
        else:
            out[k] = norm(v)
    return out


def request(port, method, path, body=None, timeout=120):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request(method, path, json.dumps(body) if body is not None else None,
              {"Content-Type": "application/json"} if body is not None else {})
    r = c.getresponse()
    data = r.read()
    hdr = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    return r.status, hdr, data


def parse_body(hdr, data):
    if hdr.get("content-type", "").startswith("text/event-stream"):
        events = []
        for block in data.decode("utf-8").split("\n\n"):
            if not block.strip():
                continue
            if not block.startswith("data: "):
                events.append(["raw", block])
                continue
            payload = block[len("data: "):]
            events.append(payload if payload == "[DONE]" else norm(json.loads(payload)))
        return {"sse": events}
    try:
        return {"json": norm(json.loads(data))}
    except ValueError:
        return {"raw": data.decode("utf-8", "replace")}


def cmd_run(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    work = tempfile.mkdtemp(prefix="front-replay-")
    cs = cases()
    script = [tok.encode(c["text"], add_special_tokens=False) for c in cs]
    sp = os.path.join(work, "script.json")
    json.dump(script, open(sp, "w"))
    script_sha = hashlib.sha256(json.dumps(script).encode()).hexdigest()
    log = os.path.join(work, "engine.jsonl")
    engine = subprocess.Popen([a.python, "-I", os.path.join(HERE, "replay_engine.py"), "--script", sp, "--port",
                               str(a.engine_port), "--log", log], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    fenv = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}  # as glm_service.sh: env -u LD_PRELOAD
    fenv.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    flog = open(os.path.join(work, "front.log"), "w")
    fargs = ["--model", a.model, "--engine-port", str(a.engine_port), "--host", "127.0.0.1", "--port", str(a.port),
             "--served-model-name", NAME, "--max-context", "32768"] + a.front_args.split()
    if a.sglang_src:  # local only: an old front's sglang imports from the real sources (parser_parity.local_sglang)
        boot = ("import runpy, sys; sys.path.insert(0, %r); import parser_parity; parser_parity.local_sglang(%r); "
                "sys.argv = [%r] + sys.argv[1:]; runpy.run_path(%r, run_name='__main__')"
                % (HERE, a.sglang_src, a.front, a.front))
        cmd = [a.python, "-I", "-c", boot] + fargs
    else:
        cmd = [a.python, a.front] + fargs
    front = subprocess.Popen(cmd, env=fenv, stdout=flog, stderr=subprocess.STDOUT)
    results, ok = [], False
    try:
        t0 = time.time()
        while time.time() - t0 < a.health_timeout and front.poll() is None:
            try:
                if request(a.port, "GET", "/health", timeout=5)[0] == 200:
                    ok = True
                    break
            except OSError:
                pass
            time.sleep(0.5)
        if not ok:
            flog.flush()
            print("front not healthy:\n" + "".join(open(flog.name, errors="replace").readlines()[-15:]))
            return 1
        st, hdr, data = request(a.port, "GET", "/v1/models")
        results.append({"case": "-", "variant": "models", "status": st, "body": parse_body(hdr, data)})
        for c in cs:
            st, hdr, data = request(a.port, "POST", c["path"], c["body"])
            results.append({"case": c["case"], "variant": c["variant"], "status": st,
                            "content_type": hdr.get("content-type"), "seed_header": "x-mirage-seed" in hdr,
                            "body": parse_body(hdr, data)})
        st, hdr, data = request(a.port, "GET", "/metrics")
        metrics = sorted(l for l in data.decode().splitlines() if l and not l.startswith("#") and
                         "seconds" not in l)  # time-dependent sums out
        results.append({"case": "-", "variant": "metrics", "status": st, "body": metrics})
    finally:
        for p in (front, engine):
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        flog.close()
    begins = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    import transformers
    import tokenizers
    import pydantic
    import fastapi
    import uvicorn
    head = {"front_sha256": hashlib.sha256(open(a.front, "rb").read()).hexdigest()[:16],
            "parsers": "glm_parsers" if "from glm_parsers import" in open(a.front).read() else "sglang",
            "script_sha256": script_sha, "requests": len(cs), "engine_begins": len(begins),
            "rejected_begins": sum(1 for b in begins if b.get("rejected")),
            "versions": {"python": sys.version.split()[0], "transformers": transformers.__version__,
                         "tokenizers": tokenizers.__version__, "pydantic": pydantic.VERSION,
                         "fastapi": fastapi.__version__, "uvicorn": uvicorn.__version__}}
    json.dump({"header": head, "results": results}, open(a.out, "w"), ensure_ascii=False, indent=0)
    print("front replay: %d requests through %s (%s parsers), %d engine begins (%d rejected), script %s -> %s"
          % (len(cs), a.front, head["parsers"], len(begins), head["rejected_begins"], script_sha[:16], a.out))
    return 0


def coverage(results):
    n = {"reasoning": 0, "tool_calls": 0, "multi_call": 0, "errors": 0, "streams": 0}
    for r in results:
        b = r.get("body") or {}
        if r.get("status") != 200:
            n["errors"] += 1
        if "json" in b:
            for ch in (b["json"].get("choices") or []):
                m = ch.get("message") or {}
                n["reasoning"] += bool(m.get("reasoning_content"))
                n["tool_calls"] += bool(m.get("tool_calls"))
                n["multi_call"] += len(m.get("tool_calls") or []) > 1
        if "sse" in b:
            n["streams"] += 1
            idx, rsn = set(), False
            for e in b["sse"]:
                for ch in (e.get("choices") or []) if isinstance(e, dict) else []:
                    d = ch.get("delta") or {}
                    rsn |= bool(d.get("reasoning_content"))
                    for t in d.get("tool_calls") or []:
                        idx.add(t.get("index"))
            n["reasoning"] += rsn
            n["tool_calls"] += bool(idx)
            n["multi_call"] += len(idx) > 1
    return n


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    bad = []
    for k in ("script_sha256", "requests"):
        if A["header"][k] != B["header"][k]:
            bad.append("%s differs" % k)
    ra, rb = A["results"], B["results"]
    if len(ra) != len(rb):
        bad.append("%d vs %d results" % (len(ra), len(rb)))
    diffs = [(x, y) for x, y in zip(ra, rb) if x != y]
    for x, y in diffs[:a.show]:
        print("DIFF %s/%s\n  A %s\n  B %s" % (x["case"], x["variant"], json.dumps(x, ensure_ascii=False)[:700],
                                             json.dumps(y, ensure_ascii=False)[:700]))
    print("A %s: %s" % (a.a, json.dumps(A["header"])))
    print("B %s: %s" % (a.b, json.dumps(B["header"])))
    cov = coverage(ra)
    print("coverage (A): %s" % ", ".join("%s %d" % kv for kv in cov.items()))
    if A["header"].get("rejected_begins") or B["header"].get("rejected_begins"):
        bad.append("an engine begin was rejected (replay order unreliable)")
    if not (cov["reasoning"] and cov["tool_calls"] and cov["multi_call"]):
        bad.append("coverage: no reasoning, tool call or multi-call response (inconclusive)")
    v = "front replay: %s (%d results, %d differ%s)" % ("IDENTICAL" if not diffs and not bad else "DIFFER", len(ra),
                                                       len(diffs), "; " + "; ".join(bad) if bad else "")
    print(v)
    return 0 if v.startswith("front replay: IDENTICAL") else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--front", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--port", type=int, default=18977)
    p.add_argument("--engine-port", type=int, default=18998)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--front-args", default="--sampling-defaults model")
    p.add_argument("--health-timeout", type=float, default=240.0)
    p.add_argument("--sglang-src", help="local testing only: the sglang python/ sources an old front imports")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--show", type=int, default=5)
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

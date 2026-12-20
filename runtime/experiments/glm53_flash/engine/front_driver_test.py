#!/usr/bin/env python3
"""CPU tests of glm_front.py's EngineDriver (roadmap #3 phase 1b) against fake_engine.py on loopback, plain Python 3:
uvicorn, fastapi, transformers and sglang are stubbed (a stub FastAPI records the routes, uvicorn.run returns, a fake
tokenizer decodes token t as "[t]"), and the front's own handlers are awaited directly, so the real request path runs:
admission, the driver's scheduling over one engine connection, per-request queues, streaming, /metrics, /healthz.
The checks read the fake engine's command log (begins, advances with their budgets, cancels, media puts, in order),
not wall-clock timing.

  front_driver_test.py [--front F] [--baseline OLD]   -> "front driver: ALL PASS" (exit 0) or the failures (exit 1)
  front_driver_test.py --http [--front F]             the same over real HTTP (fastapi and uvicorn importable, e.g.
                                                      in the service image; only the tokenizer and parsers stubbed)

F: the front under test (default: glm_front.py next to this file). OLD: a front before the driver (e.g. `git show
glm/concurrency:runtime/experiments/glm53_flash/engine/glm_front.py > old.py`): the same sequential requests through
both against a one-slot engine must give identical begins (fields, keep, lengths, sampling) and outputs.
--http runs uvicorn in a thread and checks what depends on the web stack: two streams at once equal their solo runs and
interleave on the engine; 429 carries Retry-After: 5; a queued client that closes its connection is dropped before any
begin (Request.is_disconnected); a live stream whose client closes it is cancelled; the engine's death mid-stream
gives the stream an error event and [DONE], then /healthz 503.
  1. interleaving: 2 and 3 slots, requests at once: each output equals its solo run; on the engine, each newcomer's
     prefill runs back to back (budget 4096) before anything else, then the decode advances (budget 16) go round-robin,
     one per live cursor per round; the streams overlap at the HTTP side;
  2. prefill priority: a newcomer arriving while two requests decode gets every advance until its prompt is consumed,
     then the round-robin covers all three;
  3. admission: S live + 16 queued, the next one 429 with Retry-After: 5; with 10 engine slots, --max-running 8: 8
     live (slots 0-7) + 16 queued, the 25th 429; queued clients that go away are dropped without a begin; the queue
     deadline gives 503; the rejection counters;
  4. cancel: a stream closed mid-decode and one closed mid-prefill are cancelled at their next turn and free their
     slot; a stop string cancels the rest of a request;
  5. engine death: every live (stream: an error event; non-stream: 503) and queued request (503) fails, /healthz 503,
     new requests 503; an engine that goes away while idle turns /healthz 503 with no request; a request the engine
     refuses (its begin, or a terminal rejection mid-request) fails alone with 500 and frees its slot;
  6. slot choice: the longest prefix (>= 64 tokens) among idle slots, a follow-up keeps its whole history, else an
     empty slot, the shortest history, the least recently used; no begin is ever rejected for a stale digest;
  7. one slot (an engine without max_active): one request at a time on slot 0, the begin wire as before;
  8. images (the driver directly): each request's media_put(s) right before its begin, when it gets its slot (not
     while queued), one upload per image and connection; the mailbox bound: a request whose consumer stops reading is
     cancelled and ends with an error;
  9. /metrics: the sglang gauges are the live and queued requests; mirage:slots_*, queue wait, rejections."""
import argparse
import asyncio
import faulthandler
import gc
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--front", default=os.path.join(HERE, "glm_front.py"))
ap.add_argument("--baseline", default=None)
ap.add_argument("--http", action="store_true")
ARGS = ap.parse_args()
faulthandler.dump_traceback_later(600, exit=True)  # a hang fails loudly
WORK = tempfile.mkdtemp(prefix="front-driver-")
failures = []
EOS = 154820  # generation_config's eos (the fake draws below 1000: never reached)


def expect(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL", what, flush=True)
    return ok


# ---------------------------------------------------------------------------------------------- stubs
class HTTPException(Exception):
    def __init__(self, status_code, detail=None, headers=None):
        super().__init__(status_code, detail)
        self.status_code, self.detail, self.headers = status_code, detail, dict(headers or {})


class FastAPI:
    def __init__(self, *a, **k):
        self.routes = {}

    def _route(self, method, path):
        def deco(fn):
            self.routes[(method, path)] = fn
            return fn
        return deco

    def get(self, path, **k):
        return self._route("GET", path)

    def post(self, path, **k):
        return self._route("POST", path)


class Response:
    def __init__(self, content=None, status_code=200, headers=None, media_type=None):
        self.content, self.status_code, self.headers = content, status_code, dict(headers or {})
        self.body_iterator = content


class Passthrough:  # sglang's parsers: no reasoning split, no tools
    def __init__(self, *a, **k):
        pass

    def parse_stream_chunk(self, x):
        return None, x

    def parse_stream_end(self):
        return None, None

    def parse_non_stream(self, full):
        return None, full


ROLE = {"system": 154826, "user": 154827, "assistant": 154828, "observation": 154829}


class FakeTok:
    """Text t -> tokens 1000 + ord(c) % 5000; token t decodes as "[t]" (injective: equal text <=> equal tokens)."""
    unk_token_id = None

    def __call__(self, text):
        return {"input_ids": [1000 + ord(c) % 5000 for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join("[%d]" % i for i in ids)

    def convert_tokens_to_ids(self, t):
        return {"<|user|>": ROLE["user"], "<|assistant|>": ROLE["assistant"],
                "<|observation|>": ROLE["observation"]}.get(t)

    def apply_chat_template(self, messages, tools=None, chat_template=None, add_generation_prompt=True, tokenize=True,
                            **kw):
        ids = []
        for m in messages:
            ids.append(ROLE[m["role"]])
            content = m.get("content") or ""
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for p in parts:
                if p.get("type") == "image":
                    ids += [154830, 154854, 154831]  # <|begin_of_image|> <|image|> <|end_of_image|>
                else:
                    ids += self(p.get("text") or "")["input_ids"]
        return ids + ([ROLE["assistant"]] if add_generation_prompt else [])


APPS = []


def stub_modules():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m

    if ARGS.http:  # the real web stack; uvicorn serves in a thread (main() returns)
        import threading
        import uvicorn
        serve = uvicorn.run
        uvicorn.run = lambda app, **k: (APPS.append(app), threading.Thread(target=serve, args=(app,), kwargs=k,
                                                                         daemon=True).start())
    else:
        mod("uvicorn", run=lambda app, **k: APPS.append(app))
        mod("fastapi", FastAPI=FastAPI, HTTPException=HTTPException, Request=object)
        mod("fastapi.responses", JSONResponse=Response, PlainTextResponse=Response, StreamingResponse=Response)
    mod("transformers", AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path: FakeTok()))
    for name in ("sglang", "sglang.srt", "sglang.srt.entrypoints", "sglang.srt.entrypoints.openai",
                 "sglang.srt.function_call", "sglang.srt.parser"):
        mod(name)
    mod("sglang.srt.entrypoints.openai.protocol", Tool=Passthrough)
    mod("sglang.srt.function_call.function_call_parser", FunctionCallParser=Passthrough)
    mod("sglang.srt.parser.reasoning_parser", ReasoningParser=Passthrough)
    mod("glm_parsers", Tool=Passthrough, FunctionCallParser=Passthrough, ReasoningParser=Passthrough)


stub_modules()
sys.path.insert(0, HERE)
import glm_media as gm  # noqa: E402  (before any front: a baseline elsewhere imports this one)

MODEL = os.path.join(WORK, "model")
os.makedirs(MODEL)
with open(os.path.join(MODEL, "chat_template.jinja"), "w") as f:
    f.write("{# the fake tokenizer renders the messages itself #}")
with open(os.path.join(MODEL, "generation_config.json"), "w") as f:
    json.dump({"eos_token_id": [EOS], "temperature": 0.7, "top_p": 0.95}, f)
_loaded = [0]


def load(path):
    _loaded[0] += 1
    spec = importlib.util.spec_from_file_location("front_%d" % _loaded[0], path)
    m = importlib.util.module_from_spec(spec)
    if os.path.basename(path) == "glm_parsers.py":
        sys.modules[spec.name] = m  # Pydantic resolves deferred annotations by module.
    spec.loader.exec_module(m)
    return m


FRONT_LOG = open(os.path.join(WORK, "front.log"), "a")


# ---------------------------------------------------------------------------------------------- the engine and front
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Engine:
    """fake_engine.py on a free port (env: FAKE_* settings), logging every command (FAKE_LOG_ADVANCES=1)."""

    def __init__(self, tag, **env):
        self.tag, self.port = tag, free_port()
        self.log = os.path.join(WORK, tag + ".engine.jsonl")
        self.err = open(os.path.join(WORK, tag + ".engine.err"), "w")
        e = dict(os.environ, FAKE_LOG_ADVANCES="1", **{k: str(v) for k, v in env.items()})
        self.proc = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "fake_engine.py"), "--port",
                                      str(self.port), "--log", self.log], env=e, stdout=subprocess.DEVNULL,
                                     stderr=self.err)
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", self.port)).close()
                break
            except OSError:
                time.sleep(0.02)
        time.sleep(0.05)  # the probe connection's end reaches the fake before the front connects

    def records(self):
        try:
            return [json.loads(line) for line in open(self.log)]
        except OSError:
            return []

    def begins(self):
        return [r for r in self.records() if "op" not in r and "request_id" in r]

    def protocol_errors(self):
        self.err.flush()
        return open(self.err.name).read().count("connection ended")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait(timeout=10)
        self.err.close()


class Req:
    """The handlers' view of a request: headers, the JSON body, is_disconnected (gone)."""

    def __init__(self, body, headers=None):
        self.body, self.headers, self.gone = body, dict(headers or {}), False

    async def json(self):
        return self.body

    async def is_disconnected(self):
        return self.gone


class Front:
    """The front's main() wired to an Engine (args: extra flags); its routes are awaited directly."""

    def __init__(self, engine, args=(), path=None):
        self.engine = engine
        self.mod = load(path or ARGS.front)
        if hasattr(self.mod, "DISCONNECT_POLL"):
            self.mod.DISCONNECT_POLL = 0.05
        argv = sys.argv
        sys.argv = ["glm_front.py", "--model", MODEL, "--engine-port", str(engine.port), "--host", "127.0.0.1",
                    "--port", "1", "--served-model-name", "fake"] + list(args)
        try:
            self.mod.main()
        finally:
            sys.argv = argv
        self.routes = APPS.pop().routes

    async def call(self, method, path, body=None, req=None):
        """(status, headers, payload): payload is the JSON body, a stream (a Response with body_iterator) or the
        error detail."""
        req = req or Req(body)
        try:
            r = await self.routes[(method, path)](req) if method == "POST" else await self.routes[(method, path)]()
        except HTTPException as ex:
            return ex.status_code, ex.headers, ex.detail
        if isinstance(r, Response):
            return r.status_code, r.headers, r
        return 200, {}, r

    async def healthy(self, timeout=20):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            st, _, _ = await self.call("GET", "/healthz")
            if st == 200:
                return True
            await asyncio.sleep(0.02)
        return False

    async def metrics(self):
        st, _, r = await self.call("GET", "/metrics")
        out = {}
        for line in r.content.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name, value = line.rsplit(" ", 1)
            if 'reason="' in name:
                name = name.split("{")[0] + ":" + name.split('reason="')[1].split('"')[0]
            else:
                name = name.split("{")[0]
            out[name] = float(value)
        return out, r.content


def completion(prompt, max_tokens, stream=False, **extra):
    return dict({"model": "fake", "prompt": prompt, "max_tokens": max_tokens, "stream": stream}, **extra)


def body_text(payload):
    return payload.content["choices"][0]["text"]


async def read_sse(resp, chunks=None, arrivals=None, tag=None):
    """(text, saw [DONE], error, chunks read); chunks: stop (and close the stream) after that many."""
    text, done, error, n = "", False, None, 0
    it = resp.body_iterator
    try:
        async for part in it:
            n += 1
            for line in part.splitlines():
                if not line.startswith("data:"):
                    continue
                p = line[5:].strip()
                if p == "[DONE]":
                    done = True
                    continue
                ev = json.loads(p)
                if "error" in ev:
                    error = ev["error"]
                    continue
                for ch in ev.get("choices", []):
                    d = ch.get("delta") or {}
                    t = (d.get("content") or "") + (ch.get("text") or "")
                    if t and arrivals is not None:
                        arrivals.append(tag)
                    text += t
            if chunks is not None and n >= chunks:
                break
    finally:
        if chunks is not None:
            await it.aclose()
    return text, done, error, n


async def until(cond, timeout=20.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        await asyncio.sleep(0.01)
    return expect(False, "timed out waiting for %s" % what)


def prompt_of(n, base):
    return [base + i for i in range(n)]


def advances(recs, rid):
    return [r for r in recs if r.get("request_id") == rid and r.get("op") == "advance"]


def rid_by_len(eng, n):
    """The request ID of the begin whose prompt (keep + append) had n tokens."""
    ids = [b["request_id"] for b in eng.begins() if b["keep"] + b["append_len"] == n and not b["rejected"]]
    return ids[-1] if ids else None


def schedule(recs):
    """The engine's command sequence: (op, request, max_input_tokens, emitted, done)."""
    return [(r.get("op") or "begin", r.get("request_id"), r.get("max_input_tokens"), r.get("emitted"), r.get("done"))
            for r in recs if r.get("op") in (None, "advance", "cancel") and "request_id" in r]


def check_prefill_then_round_robin(eng, rids, tag):
    """Each begin is followed by its prefill advances (4096) up to its first token, with nothing in between; the
    decode advances (16) then alternate over the live cursors."""
    seq = schedule(eng.records())
    ok = True
    for rid in rids:
        i = next(k for k, s in enumerate(seq) if s[0] == "begin" and s[1] == rid)
        j = i + 1
        while j < len(seq) and seq[j][1] == rid and seq[j][0] == "advance" and not seq[j][3]:
            j += 1
        ok = expect(j < len(seq) and seq[j][1] == rid and seq[j][3] and
                    all(s[2] == 4096 for s in seq[i + 1:j + 1]),
                    "%s: %s's prefill runs back to back from its begin to its first token (4096 each)" % (tag, rid)) and ok
        later = [s for s in seq[j + 1:] if s[1] == rid and s[0] == "advance"]
        ok = expect(all(s[2] == 16 for s in later), "%s: %s's decode advances have budget 16" % (tag, rid)) and ok
    # the decode phase: from the last first-token until the first done or cancel, a strict rotation
    starts = []
    for rid in rids:
        starts.append(next(k for k, s in enumerate(seq) if s[1] == rid and s[0] == "advance" and s[3]))
    k0 = max(starts) + 1
    window = []
    for s in seq[k0:]:
        if s[0] != "advance" or s[4]:
            break
        window.append(s[1])
    n = len(rids)
    rotation = all(window[k] != window[k - 1] for k in range(1, len(window))) and \
        all(window[k] == window[k - n] for k in range(n, len(window)))
    ok = expect(len(window) >= 2 * n and rotation and set(window) == set(rids),
                "%s: decode advances rotate over the %d live cursors (%s)" % (tag, n, window[:12])) and ok
    return ok


# ---------------------------------------------------------------------------------------------- 1. interleaving
async def interleaving(nslots):
    tag = "interleave-%d" % nslots
    reqs = [completion(prompt_of(300, 2000), 120),
            completion(prompt_of(200, 4000), 150, temperature=0.7, seed=7),
            completion(prompt_of(130, 6000), 90, temperature=1.0, top_p=0.9, seed=11)][:nslots]
    # solo: one request at a time (the fake's draws depend on prefix, parameters and position only)
    solo_eng = Engine(tag + "-solo", FAKE_SLOTS=nslots)
    solo = Front(solo_eng)
    try:
        expect(await solo.healthy(), "%s: solo front healthy" % tag)
        solo_out = []
        for b in reqs:
            st, _, p = await solo.call("POST", "/v1/completions", b)
            expect(st == 200, "%s: solo request 200 (%s)" % (tag, st))
            solo_out.append(body_text(p) if st == 200 else None)
    finally:
        solo_eng.stop()
    eng = Engine(tag, FAKE_SLOTS=nslots, FAKE_RUN_TOKENS=64, FAKE_ADVANCE_DELAY=0.002)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        arrivals = []

        async def one(i, b):
            st, hdr, p = await fr.call("POST", "/v1/completions", dict(b, stream=True))
            if not expect(st == 200, "%s: stream %d starts (%s %s)" % (tag, i, st, p)):
                return None
            text, done, error, _ = await read_sse(p, arrivals=arrivals, tag=i)
            expect(done and error is None, "%s: stream %d ends with [DONE], no error (%s)" % (tag, i, error))
            return text
        outs = await asyncio.gather(*(one(i, b) for i, b in enumerate(reqs)))
        for i, (o, s) in enumerate(zip(outs, solo_out)):
            expect(o is not None and o == s, "%s: request %d's stream equals its solo run" % (tag, i))
        last0 = max(k for k, t in enumerate(arrivals) if t == 0)
        first1 = min(k for k, t in enumerate(arrivals) if t == 1)
        expect(first1 < last0, "%s: the streams overlap at the HTTP side" % tag)
        begins = eng.begins()
        expect(len(begins) == nslots and len({b["slot"] for b in begins}) == nslots and
               all(b["keep"] == 0 and not b["rejected"] for b in begins),
               "%s: %d begins on distinct slots, nothing kept, none rejected" % (tag, nslots))
        rids = [rid_by_len(eng, len(b["prompt"])) for b in reqs]
        check_prefill_then_round_robin(eng, rids, tag)
        m, _ = await fr.metrics()
        expect(m.get("mirage:slots_total") == nslots and m.get("mirage:slots_busy") == 0 and
               m.get("sglang:num_running_reqs") == 0 and m.get("sglang:num_queue_reqs") == 0,
               "%s: metrics after the run: %d slots, none busy" % (tag, nslots))
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 2. prefill priority
async def prefill_priority(interleave=False):
    tag = "prefill-interleaved" if interleave else "prefill-priority"
    eng = Engine(tag, FAKE_SLOTS=3, FAKE_RUN_TOKENS=32, FAKE_ADVANCE_DELAY=0.004)
    fr = Front(eng, args=("--prefill-duty", "0.5") if interleave else ())
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        incumbents = []
        for n, base in ((100, 2000), (120, 3000)):
            st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(n, base), 3000, stream=True))
            expect(st == 200, "%s: incumbent %d starts" % (tag, n))
            incumbents.append(asyncio.ensure_future(read_sse(s)))  # consumed in the background
        r1, r2 = rid_by_len(eng, 100), rid_by_len(eng, 120)
        await until(lambda: all(len([a for a in advances(eng.records(), r) if a["emitted"]]) >= 3 for r in (r1, r2)),
                    what="both incumbents decoding")
        st3, _, s3 = await fr.call("POST", "/v1/completions", completion(prompt_of(400, 5000), 64, stream=True))
        expect(st3 == 200, "%s: the newcomer starts" % tag)
        text3, done3, err3, _ = await read_sse(s3)
        expect(done3 and err3 is None, "%s: the newcomer completes" % tag)
        seq = schedule(eng.records())
        r3 = rid_by_len(eng, 400)
        i = next(k for k, s in enumerate(seq) if s[0] == "begin" and s[1] == r3)
        j = next(k for k, s in enumerate(seq) if s[1] == r3 and s[0] == "advance" and s[3])
        between = seq[i + 1:j + 1]
        if interleave:
            turns = [s[1] for s in between[1::2]]
            expect(len(turns) == 12 and set(turns[:2]) == {r1, r2} and turns == turns[:2] * 6,
                   "%s: incumbents alternate between full chunks (%s)" % (tag, turns))
            between = between[::2]
        expect(len(between) == 13 and all(s[1] == r3 and s[2] == 4096 for s in between),
               "%s: from the newcomer's begin to its first token only its 13 prefill advances run (%d)" %
               (tag, len(between)))
        after = [s[1] for s in seq[j + 1:] if s[0] == "advance"][:6]
        expect(set(after[:3]) == {r1, r2, r3} and after[3:6] == after[:3],
               "%s: then the decode round-robin covers the incumbents and the newcomer (%s)" % (tag, after))
        for t in incumbents:
            t.cancel()  # the clients go away: their requests are cancelled
        await asyncio.gather(*incumbents, return_exceptions=True)
        await until(lambda: sum(1 for r in eng.records() if r.get("op") == "cancel") == 2,
                    what="the incumbents cancelled")
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 3. admission
async def admission():
    tag = "admission"
    eng = Engine(tag, FAKE_SLOTS=2, FAKE_ADVANCE_DELAY=0.02)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        live = []
        for k in range(2):
            st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(50 + k, 1000), 4000, stream=True))
            expect(st == 200, "%s: live request %d starts" % (tag, k))
            live.append(s)
        queued_reqs = [Req(completion(prompt_of(60 + k, 1000), 10)) for k in range(16)]
        tasks = [asyncio.ensure_future(fr.call("POST", "/v1/completions", req=r)) for r in queued_reqs]
        m = {}
        for _ in range(200):
            m, _ = await fr.metrics()
            if m.get("sglang:num_queue_reqs") == 16:
                break
            await asyncio.sleep(0.01)
        expect(m.get("sglang:num_running_reqs") == 2 and m.get("sglang:num_queue_reqs") == 16 and
               m.get("mirage:slots_busy") == 2, "%s: 2 running, 16 queued (%s)" % (tag, m))
        st, hdr, detail = await fr.call("POST", "/v1/completions", completion(prompt_of(90, 1000), 10))
        expect(st == 429 and hdr.get("Retry-After") == "5", "%s: the 19th request: 429 with Retry-After 5 (%s %s)" %
               (tag, st, hdr))
        m, text = await fr.metrics()
        expect(m.get("mirage:requests_rejected_total:queue_full") == 1 and
               m.get("mirage:requests_rejected_total:deadline") == 0 and
               text.count("# TYPE mirage:requests_rejected_total") == 1,
               "%s: rejections counted, one TYPE line for the labelled counter" % tag)
        n_begins = len(eng.begins())
        for r in queued_reqs:
            r.gone = True
        results = await asyncio.gather(*tasks)
        expect(all(st == 499 for st, _, _ in results), "%s: queued clients that went away end (499): %s" %
               (tag, sorted({st for st, _, _ in results})))
        m, _ = await fr.metrics()
        expect(m.get("sglang:num_queue_reqs") == 0 and len(eng.begins()) == n_begins == 2,
               "%s: dropped from the queue, never begun (%d begins)" % (tag, len(eng.begins())))
        for s in live:
            await read_sse(s, chunks=1)  # read a little, then the client goes away
        await until(lambda: sum(1 for r in eng.records() if r.get("op") == "cancel") == 2, what="live ones cancelled")
        await asyncio.sleep(0.05)
        m, _ = await fr.metrics()
        expect(m.get("mirage:slots_busy") == 0, "%s: the slots are free again" % tag)
        st, _, p = await fr.call("POST", "/v1/completions", completion(prompt_of(70, 1000), 8))
        expect(st == 200, "%s: a request after all that runs (%s)" % (tag, st))
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()
    # --max-running (default 8) caps the running requests below the engine's slots: 10 advertised, 8 live, 16 queued
    tag = "admission-cap"
    eng = Engine(tag, FAKE_SLOTS=10, FAKE_ADVANCE_DELAY=0.02)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        live = []
        for k in range(8):
            st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(50 + k, 1000), 4000, stream=True))
            expect(st == 200, "%s: live request %d starts" % (tag, k))
            live.append(s)
        queued_reqs = [Req(completion(prompt_of(70 + k, 1000), 10)) for k in range(16)]
        tasks = [asyncio.ensure_future(fr.call("POST", "/v1/completions", req=r)) for r in queued_reqs]
        m = {}
        for _ in range(300):
            m, _ = await fr.metrics()
            if m.get("sglang:num_queue_reqs") == 16:
                break
            await asyncio.sleep(0.01)
        expect(m.get("mirage:slots_total") == 8 and m.get("sglang:num_running_reqs") == 8 and
               m.get("sglang:num_queue_reqs") == 16, "%s: 10 engine slots, --max-running 8: 8 running, 16 queued (%s)" %
               (tag, {k: v for k, v in m.items() if "slots" in k or "reqs" in k}))
        st, hdr, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(99, 1000), 10))
        expect(st == 429 and hdr.get("Retry-After") == "5", "%s: the 25th request: 429 with Retry-After 5 (%s)" % (tag, st))
        expect(sorted(b["slot"] for b in eng.begins()) == list(range(8)),
               "%s: the running requests use slots 0-7 only (%s)" % (tag, sorted(b["slot"] for b in eng.begins())))
        for r in queued_reqs:
            r.gone = True
        await asyncio.gather(*tasks)
        for s in live:
            await read_sse(s, chunks=1)
        await until(lambda: sum(1 for r in eng.records() if r.get("op") == "cancel") == 8, what="the 8 cancelled")
        expect(len(eng.begins()) == 8 and eng.protocol_errors() == 0, "%s: no queued request began; no protocol "
               "failure" % tag)
    finally:
        eng.stop()
    # the queue deadline: one slot held by a long request, a second one waits past --queue-deadline
    tag = "deadline"
    eng = Engine(tag, FAKE_SLOTS=1, FAKE_ADVANCE_DELAY=0.01)
    fr = Front(eng, ["--queue-deadline", "0.4"])
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(40, 1000), 1200, stream=True))
        t0 = time.monotonic()
        st2, _, detail = await fr.call("POST", "/v1/completions", completion(prompt_of(41, 1000), 10))
        waited = time.monotonic() - t0
        expect(st2 == 503 and 0.35 < waited < 5, "%s: a request waiting past the deadline: 503 after %.2f s (%s %s)" %
               (tag, waited, st2, detail))
        m, _ = await fr.metrics()
        expect(m.get("mirage:requests_rejected_total:deadline") == 1 and m.get("mirage:queue_wait_seconds_count") == 1,
               "%s: counted as a deadline rejection; only the admitted request's wait is in the queue wait (%s)" %
               (tag, {k: v for k, v in m.items() if "queue" in k or "rejected" in k}))
        text, done, err, _ = await read_sse(s)
        expect(done and err is None, "%s: the long request completes" % tag)
        expect(len(eng.begins()) == 1, "%s: the expired request never began" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 4. cancel
async def cancels():
    tag = "cancel"
    eng = Engine(tag, FAKE_SLOTS=2, FAKE_RUN_TOKENS=16, FAKE_ADVANCE_DELAY=0.004)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        # mid-decode
        st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(50, 1000), 2000, stream=True))
        await read_sse(s, chunks=3)
        r1 = rid_by_len(eng, 50)
        await until(lambda: any(r.get("op") == "cancel" and r["request_id"] == r1 for r in eng.records()),
                    what="the mid-decode cancel")
        recs = eng.records()
        k = next(i for i, r in enumerate(recs) if r.get("op") == "cancel" and r["request_id"] == r1)
        expect(not any(r.get("request_id") == r1 and r.get("op") == "advance" for r in recs[k + 1:]) and
               any(a["emitted"] for a in advances(recs[:k], r1)), "%s: a stream closed mid-decode is cancelled" % tag)
        # mid-prefill (400 prompt tokens at 16 per advance): a chat stream closed after its role chunk, and a stream
        # whose response never started (dropped unread: the client left first)
        chat = {"model": "fake", "messages": [{"role": "user", "content": "x" * 398}], "max_tokens": 50, "stream": True}
        st, _, s = await fr.call("POST", "/v1/chat/completions", chat)
        text, _, _, n = await read_sse(s, chunks=1)
        expect(st == 200 and n == 1 and text == "", "%s: the chat stream's role chunk comes before any token" % tag)
        st, _, s = await fr.call("POST", "/v1/completions", completion(prompt_of(402, 3000), 50, stream=True))
        del s
        gc.collect()
        for n in (400, 402):
            r = rid_by_len(eng, n)
            await until(lambda: any(x.get("op") == "cancel" and x["request_id"] == r for x in eng.records()),
                        what="the mid-prefill cancel (%d)" % n)
            recs = eng.records()
            c = next(x for x in recs if x.get("op") == "cancel" and x["request_id"] == r)
            expect(c["pending"] > 0 and not any(a["emitted"] for a in advances(recs, r)),
                   "%s: %s mid-prefill is cancelled before its prompt is consumed (%d left)" %
                   (tag, "a chat stream closed" if n == 400 else "a stream never read", c["pending"]))
        await asyncio.sleep(0.05)
        m, _ = await fr.metrics()
        expect(m.get("mirage:slots_busy") == 0, "%s: cancelled requests free their slots" % tag)
        # a stop string: the rest of the request is cancelled
        st, _, p = await fr.call("POST", "/v1/completions", completion(prompt_of(60, 7000), 600))
        full = body_text(p)
        toks = full[1:-1].split("][")
        stop = "[%s]" % toks[40]
        first = full.find(stop)
        st, _, p = await fr.call("POST", "/v1/completions", completion(prompt_of(60, 7000), 600, stop=[stop]))
        r3 = [b["request_id"] for b in eng.begins() if b["keep"] + b["append_len"] == 60][-1]
        expect(st == 200 and body_text(p) == full[:first] and p.content["choices"][0]["finish_reason"] == "stop",
               "%s: a stop string ends the text before it" % tag)
        await until(lambda: any(r.get("op") == "cancel" and r["request_id"] == r3 for r in eng.records()),
                    what="the stop-string cancel")
        emitted = sum(a["emitted"] for a in advances(eng.records(), r3))
        expect(emitted < 600, "%s: the engine stopped after the stop string (%d of 600 tokens)" % (tag, emitted))
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 5. engine death
async def death():
    tag = "death"
    eng = Engine(tag, FAKE_SLOTS=2, FAKE_ADVANCE_DELAY=0.01, FAKE_DIE_AT_ADVANCE=30)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        st1, _, s1 = await fr.call("POST", "/v1/completions", completion(prompt_of(30, 1000), 4000, stream=True))
        nonstream = asyncio.ensure_future(fr.call("POST", "/v1/completions", completion(prompt_of(31, 1000), 4000)))
        await until(lambda: len(eng.begins()) == 2, what="two live")
        queued = asyncio.ensure_future(fr.call("POST", "/v1/completions", completion(prompt_of(32, 1000), 10)))
        await asyncio.sleep(0.05)
        text, done, err, _ = await read_sse(s1)
        expect(err is not None and "engine connection is gone" in err.get("message", "") and done,
               "%s: a live stream ends with an error event and [DONE] (%s)" % (tag, err))
        st, _, detail = await nonstream
        expect(st == 503, "%s: a live non-stream request fails with 503 (%s %s)" % (tag, st, detail))
        st, _, detail = await queued
        expect(st == 503, "%s: a queued request fails with 503 (%s)" % (tag, st))
        st, _, _ = await fr.call("GET", "/healthz")
        expect(st == 503, "%s: /healthz 503" % tag)
        st, _, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(33, 1000), 10))
        expect(st == 503, "%s: a new request: 503" % tag)
    finally:
        eng.stop()
    tag = "death-idle"
    eng = Engine(tag, FAKE_SLOTS=2)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        st, _, p = await fr.call("POST", "/v1/completions", completion(prompt_of(30, 1000), 20))
        expect(st == 200, "%s: a request runs" % tag)
        n = len(eng.records())
        await asyncio.sleep(0.3)
        expect(len(eng.records()) == n, "%s: idle, the driver sends nothing" % tag)
        eng.proc.send_signal(signal.SIGKILL)
        t0 = time.monotonic()
        ok = False
        while time.monotonic() - t0 < 5:
            st, _, _ = await fr.call("GET", "/healthz")
            if st == 503:
                ok = True
                break
            await asyncio.sleep(0.01)
        expect(ok, "%s: the engine gone while idle: /healthz 503 after %.2f s, no request needed" % (tag, time.monotonic() - t0))
    finally:
        eng.stop()


async def refusals():
    """A request the engine refuses fails alone and gives its slot back (with one slot nothing must wedge)."""
    tag = "refusal"
    eng = Engine(tag)  # one slot
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        for stream in (False, True):
            st, _, detail = await fr.call("POST", "/v1/completions", completion([1, 2, 154880, 3], 10, stream=stream))
            expect(st == 500 and "outside the vocabulary" in str(detail),
                   "%s: a begin the engine refuses (%s): 500 before any response (%s %s)" %
                   (tag, "stream" if stream else "non-stream", st, detail))
            m, _ = await fr.metrics()
            expect(m.get("mirage:slots_busy") == 0 and m.get("sglang:num_running_reqs") == 0,
                   "%s: the refused request's slot is free again" % tag)
            st, _, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(50, 1000), 10))
            expect(st == 200, "%s: the next request runs (%s)" % (tag, st))
    finally:
        eng.stop()
    tag = "rejected-advance"
    eng = Engine(tag, FAKE_REJECT_AT_ADVANCE=3)  # the request's third advance: a terminal rejection
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        st, _, detail = await fr.call("POST", "/v1/completions", completion(prompt_of(40, 1000), 100))
        expect(st == 500 and "fake refusal" in str(detail), "%s: a terminal rejection mid-request: 500 (%s %s)" %
               (tag, st, detail))
        m, _ = await fr.metrics()
        expect(m.get("mirage:slots_busy") == 0, "%s: its slot is free again" % tag)
        st, _, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(40, 1000) + prompt_of(5, 2000), 10))
        b = eng.begins()[-1]
        expect(st == 200 and b["keep"] == 0 and not b["rejected"],
               "%s: the next request runs, keeping nothing of the slot whose content is unknown (keep %s)" %
               (tag, b["keep"]))
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 6. slot choice
async def slot_choice():
    tag = "slots"
    eng = Engine(tag, FAKE_SLOTS=3)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)

        async def run(prompt, n):
            st, _, p = await fr.call("POST", "/v1/completions", completion(prompt, n))
            expect(st == 200, "%s: request 200 (%s)" % (tag, st))
            b = eng.begins()[-1]
            return b, (body_text(p) if st == 200 else "")

        def toks(text):
            return [int(x) for x in text[1:-1].split("][")] if text else []
        a, b, c = prompt_of(300, 2000), prompt_of(200, 4000), prompt_of(100, 6000)
        ba, ta = await run(a, 20)
        bb, _ = await run(b, 20)
        bc, _ = await run(c, 20)
        expect([ba["slot"], bb["slot"], bc["slot"]] == [0, 1, 2], "%s: three conversations take the empty slots" % tag)
        # a follow-up: A's whole history (prompt + its output) plus a new turn -> A's slot, everything kept
        a2 = a + toks(ta) + prompt_of(30, 9000)
        b2, ta2 = await run(a2, 20)
        expect(b2["slot"] == 0 and b2["keep"] == 300 + 19, "%s: the follow-up returns to its slot and keeps its whole "
               "history (slot %s keep %s)" % (tag, b2["slot"], b2["keep"]))
        # 30 tokens shared with B: below 64 -> not by prefix: the shortest history (C's, slot 2)
        d = b[:30] + prompt_of(80, 11000)
        bd, _ = await run(d, 20)
        expect(bd["slot"] == 2 and bd["keep"] == 0, "%s: a 30-token match does not choose a slot; the shortest "
               "history does (slot %s keep %s)" % (tag, bd["slot"], bd["keep"]))
        # B's first 200 tokens and more: B's slot by prefix (>= 64), keeping 200
        e = b + prompt_of(10, 12000)
        be, _ = await run(e, 20)
        expect(be["slot"] == 1 and be["keep"] == 200, "%s: a 200-token match chooses B's slot (slot %s keep %s)" %
               (tag, be["slot"], be["keep"]))
        expect(all(not x["rejected"] for x in eng.begins()), "%s: no begin rejected (the mirrors match the engine)" % tag)
    finally:
        eng.stop()
    # equal histories: the least recently used
    tag = "slots-lru"
    eng = Engine(tag, FAKE_SLOTS=3)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        for k in range(3):
            st, _, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(100, 1000 + 200 * k), 10))
        slots = []
        for k in range(3):
            st, _, _ = await fr.call("POST", "/v1/completions", completion(prompt_of(100, 20000 + 200 * k), 10))
            slots.append(eng.begins()[-1]["slot"])
        expect(slots == [0, 1, 2], "%s: equal histories: the least recently used slot first (%s)" % (tag, slots))
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 7. one slot
SEQUENCE = [  # (path, body): sequential requests of every kind (the S = 1 baseline)
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi in three words."}], "max_tokens": 24}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi in three words."}], "max_tokens": 24,
                              "stream": True}),
    ("/v1/completions", {"prompt": list(range(3000, 3300)), "max_tokens": 40}),
    ("/v1/completions", {"prompt": list(range(3000, 3300)) + list(range(1100, 1140)), "max_tokens": 40,
                         "temperature": 0.7, "seed": 42}),
    ("/v1/completions", {"prompt": "The capital of France is", "max_tokens": 12, "stream": True}),
    ("/v1/chat/completions", {"messages": [{"role": "system", "content": "You are terse."},
                                           {"role": "user", "content": "One more?"}], "max_tokens": 30,
                              "temperature": 1.0, "top_p": 0.9, "seed": 3, "stop": ["[5"]}),
]


async def run_sequence(fr, check_cache=False):
    outs = []
    for path, body in SEQUENCE:
        st, hdr, p = await fr.call("POST", path, dict(body, model="fake"))
        if st != 200:
            outs.append((st, None))
        elif body.get("stream"):
            text, done, err, _ = await read_sse(p)
            outs.append((st, text, done, err, hdr.get("x-mirage-seed")))
        else:
            c = p.content["choices"][0]
            usage = dict(p.content["usage"])
            details = usage.pop("prompt_tokens_details", None)
            if check_cache and len(outs) == 3:
                expect(details == {"cached_tokens": 300}, "OpenAI usage includes the engine's 300 reused tokens")
            if body.get("stop"):  # the tokens that arrived before the cancel took effect: timing, in either front
                del usage["completion_tokens"], usage["total_tokens"]
            outs.append((st, c.get("text") or c["message"].get("content"), c["finish_reason"], usage,
                         hdr.get("x-mirage-seed")))
    return outs


async def one_slot():
    tag = "one-slot"
    eng = Engine(tag)  # no FAKE_SLOTS: the legacy capabilities (no max_active)
    fr = Front(eng)
    try:
        expect(await fr.healthy(), "%s: front healthy" % tag)
        m, _ = await fr.metrics()
        expect(m.get("mirage:slots_total") == 1, "%s: an engine without max_active: 1 slot" % tag)
        outs = await run_sequence(fr, check_cache=True)
        expect(all(o[0] == 200 for o in outs), "%s: every request 200" % tag)
        begins = eng.begins()
        expect(all(b["slot"] == 0 and not b["rejected"] for b in begins), "%s: every begin on slot 0" % tag)
        base = ["append", "eos_ids", "keep", "keep_digest", "max_new_tokens", "op", "request_id", "schema_version",
                "sequence", "slot"]
        expect(all(set(base) <= set(b["fields"]) <= set(base) | {"sampling", "rollback_points"} for b in begins),
               "%s: the begin fields as before" % tag)
        expect(begins[1]["keep"] == begins[0]["append_len"] - 1 and begins[3]["keep"] == 300,
               "%s: a repeat keeps its whole prompt but the last token, an extension the shared prompt (%s, %s)" %
               (tag, begins[1]["keep"], begins[3]["keep"]))
        # two at once: the second begins after the first's done
        r = await asyncio.gather(fr.call("POST", "/v1/completions", completion(prompt_of(80, 1000), 100)),
                                 fr.call("POST", "/v1/completions", completion(prompt_of(81, 1000), 100)))
        expect(all(st == 200 for st, _, _ in r), "%s: two at once both complete" % tag)
        seq = schedule(eng.records())
        a, b = rid_by_len(eng, 80), rid_by_len(eng, 81)
        ia = [k for k, s in enumerate(seq) if s[1] == a]
        ib = [k for k, s in enumerate(seq) if s[1] == b]
        expect(max(ia) < min(ib) and seq[max(ia)][4], "%s: one at a time (the second begins after the first's "
               "done)" % tag)
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
        return outs, begins[:len(SEQUENCE)]
    finally:
        eng.stop()


async def baseline(new_outs, new_begins):
    tag = "baseline"
    eng = Engine(tag)
    fr = Front(eng, path=ARGS.baseline)
    try:
        expect(await fr.healthy(), "%s: the old front healthy" % tag)
        outs = await run_sequence(fr)
        diff = [(k, o, n) for k, (o, n) in enumerate(zip(outs, new_outs)) if o != n]
        expect(not diff and len(outs) == len(new_outs), "%s: the same outputs through the old and the new front%s" %
               (tag, "" if not diff else " (request %d: old %.300s, new %.300s)" % diff[0]))

        def norm(b):
            return {k: v for k, v in b.items() if k != "request_id"}
        old = [norm(b) for b in eng.begins()]
        expect(old == [norm(b) for b in new_begins], "%s: identical begins (fields, keep, lengths, sampling)" % tag)
        print("baseline: %d requests, %d begins compared" % (len(outs), len(old)), flush=True)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 8. driver: images, mailbox
class Rgb:
    def __init__(self, data):
        self.data = data

    def tobytes(self):
        return self.data


class FakeCanvas:  # glm_media.Canvas without numpy (as front_media_test.py)
    def __init__(self, h28, w28, seed):
        self.height, self.width = 28 * h28, 28 * w28
        self.tokens = h28 * w28
        self.grid = [1, 2 * h28, 2 * w28]
        data = bytes((i * seed + 7) & 0xFF for i in range(self.height * self.width * 3))
        self.rgb = Rgb(data)
        self.key = gm.canvas_key(self.height, self.width, data)


async def drain(job, timeout=30):
    """A job's events to its terminal: (admitted marker, tokens, terminal)."""
    first, toks = await asyncio.wait_for(job.next(), timeout), []
    while True:
        ev = await asyncio.wait_for(job.next(), timeout)
        if isinstance(ev, tuple):
            return first, toks, ev
        toks.append(ev)


async def warm_followup(*, replay=False):
    """An underestimated continuation yields its priority after the first unfinished prefill chunk."""
    mod = load(ARGS.front)
    eng = Engine("warm-replay" if replay else "warm", FAKE_SLOTS=2, FAKE_RUN_TOKENS=64, FAKE_ADVANCE_DELAY=0.005)
    accepted = {}
    d = mod.EngineDriver(eng.port, protect=mod.Protect(128, 60, .95),
                         report=lambda c, _: accepted.update({c.rid: (c.keep, c.points)}))
    d.start()
    try:
        await until(d.ready, what="warm driver connected")
        loop = asyncio.get_running_loop()
        prefix = list(range(2000, 2200))
        seed = mod.Job(loop, prefix, 1, [EOS])
        d.submit(seed)
        _, emitted, _ = await drain(seed)
        expect(len(emitted) == 1, "warm: seed complete")
        cold = mod.Job(loop, [7200] * 2048, 1, [EOS], hints=mod.Hints(agent="cold"))
        d.submit(cold)
        await until(lambda: rid_by_len(eng, 2048), what="cold admitted")
        # Both the earlier unrelated request and an early edit must leave the protected slot alone.
        other = mod.Job(loop, [4300] * 300, 1, [EOS], hints=mod.Hints(agent="other"))
        early = mod.Job(loop, prefix[:192] + [9600] * 100, 1, [EOS])
        # Both deltas qualify at the front. Only the shorter one fits the fake engine's 64-row advance.
        hot = mod.Job(loop, prefix + emitted + [9000] * (128 if replay else 12), 3, [EOS], points=[10, 205])
        for j in (other, early, hot):
            d.submit(j)
        results = await asyncio.gather(*(drain(j) for j in (cold, other, early, hot)))
        expect(all(r[2][0] == "end" for r in results), "warm: all requests finish")
        recs = eng.records()
        a, b = rid_by_len(eng, 2048), rid_by_len(eng, len(hot.prompt))
        seq = schedule(recs)
        cold_turns = [i for i, s in enumerate(seq) if s[:2] == ("advance", a)]
        hot_turns = [i for i, s in enumerate(seq) if s[:2] == ("advance", b)]
        expect(cold_turns[0] < hot_turns[0] < cold_turns[-1], "warm: continuation gets its first chunk")
        if replay:
            expect(len(hot_turns) >= 3 and hot_turns[1] > cold_turns[-1],
                   f"warm: no second priority chunk during the older prefill (hot {hot_turns}, cold ends {cold_turns[-1]})")
        else:
            expect(hot_turns[-1] < cold_turns[-1], "warm: continuation finishes between cold chunks")
        # The last generated token is pending until the next step. The committed history ends at the prompt.
        expect(eng.begins()[2]["request_id"] == b and eng.begins()[2]["keep"] == len(prefix),
               "warm: only the actual continuation takes the idle slot")
        expect(accepted[b] == (len(prefix), [205]), "warm: report the accepted prefix and only the submitted marks")
        expect(not eng.protocol_errors(), "warm: no stale history or protocol failure")
    finally:
        eng.stop()


async def image_history():
    """The seventeenth small screenshot leaves the previous sixteen intact, within the original row budget."""
    from unittest.mock import patch
    eng = Engine("screens", FAKE_MEDIA=1, FAKE_MEDIA_DIR=os.path.join(WORK, "screens"))
    fr = Front(eng, ["--max-images", "128"])
    try:
        expect(await fr.healthy(), "screens: front healthy")
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AQ=="}}
        canvas = FakeCanvas(3, 6, 42)
        async def count(n):
            body = {"model": "fake", "messages": [{"role": "user", "content": [image] * n}]}
            status, _, result = await fr.call("POST", "/v1/messages/count_tokens", body)
            expect(status == 200, "screens: count_tokens succeeds")
            return result.content["input_tokens"]
        with patch.object(gm, "load_image", return_value=None), patch.object(gm, "canvas_of", return_value=canvas):
            n16, n17 = await count(16), await count(17)
            expect(n17 - n16 == 20, "screens: image 17 adds eighteen rows and two delimiters")
            fr.mod.MEDIA_ROWS = 16 * 18
            expect(await count(17) == n16 + len(fr.mod.UNSUPPORTED_IMAGE), "screens: overflow uses a placeholder")
    finally:
        eng.stop()


async def driver_images():
    tag = "images"
    mod = load(ARGS.front)
    eng = Engine(tag, FAKE_SLOTS=2, FAKE_MEDIA=1, FAKE_MEDIA_DIR=os.path.join(WORK, "media"), FAKE_RUN_TOKENS=64,
                 FAKE_ADVANCE_DELAY=0.002)
    d = mod.EngineDriver(eng.port, max_queue=16, queue_deadline=900)
    d.start()
    try:
        await until(d.ready, what="driver connected")
        loop = asyncio.get_running_loop()
        ids = [10, 11, gm.BEGIN_IMAGE, gm.IMAGE_TOKEN, gm.END_IMAGE, 12, 13]

        def job(seed, h28, n_new, text_len):
            item = gm.MediaItem(FakeCanvas(h28, h28, seed))
            expanded, spans = gm.expand_prompt(ids + list(range(1500, 1500 + text_len)), [item.tokens])
            return mod.Job(loop, expanded, n_new, [EOS], (), None, (spans, [item]))
        ja, jb, jc = job(3, 16, 40, 5), job(5, 12, 40, 6), job(3, 16, 40, 7)  # jc: ja's image again
        for j in (ja, jb):
            expect(d.submit(j) == "queued", "%s: submitted" % tag)
        ra, rb = await asyncio.gather(drain(ja), drain(jb))
        expect(ra[2][0] == "end" and rb[2][0] == "end", "%s: both image requests complete" % tag)
        recs = [r for r in eng.records() if r.get("op") in ("media_put", None, "advance", "cancel")]
        kinds = [("put" if r.get("op") == "media_put" else "begin" if r.get("op") is None else r["op"]) for r in recs]
        # each begin with media is right after its put; the second put comes after the first request's prefill
        b_idx = [k for k, x in enumerate(kinds) if x == "begin"]
        expect(len(b_idx) == 2 and all(kinds[k - 1] == "put" for k in b_idx) and kinds.count("put") == 2,
               "%s: each request's media_put immediately before its begin (%s)" % (tag, kinds[:12]))
        first_tok = next(k for k, r in enumerate(recs) if r.get("op") == "advance" and r["emitted"])
        expect(b_idx[1] - 1 > first_tok, "%s: the second image is uploaded when its request gets a slot, after the "
               "first's prefill (not while queued)" % tag)
        expect(d.submit(jc) == "queued", "%s: submitted again" % tag)
        rc = await drain(jc)
        puts = [r for r in eng.records() if r.get("op") == "media_put"]
        bc = eng.begins()[-1]
        expect(rc[2][0] == "end" and len(puts) == 2 and bc["media_tokens"] == 0 and bc["keep"] == 3 + 256 + 3 + 5,
               "%s: the same image again: no upload, its slot by prefix, kept through the image and the shared text "
               "(keep %s, %s identity tokens sent)" % (tag, bc["keep"], bc["media_tokens"]))
        # the mailbox bound: a consumer that stops reading
        mod.MAILBOX_EVENTS = 40
        jd = mod.Job(loop, list(range(700, 760)), 2000, [EOS])
        expect(d.submit(jd) == "queued", "%s: submitted" % tag)
        await until(lambda: jd.events and isinstance(jd.events[-1], tuple) and len(jd.events) > 1,
                    what="the overflowing job's terminal")
        evs = list(jd.events)
        rd = [b["request_id"] for b in eng.begins()][-1]
        expect(evs[-1][0] == "error" and len(evs) <= 1 + 40 + 1 and
               any(r.get("op") == "cancel" and r["request_id"] == rd for r in eng.records()),
               "%s: past the bound the request is cancelled and ends with an error (%d events kept)" % (tag, len(evs)))
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


# ---------------------------------------------------------------------------------------------- 9. helpers
def unit():
    mod = load(ARGS.front)
    payload = {"row": 6, "filter": {"enabled": True}, "tags": ["汉字"]}
    wire = json.dumps(payload)
    def history(arguments):
        return [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "r1", "content": "ok"}]
    original = history(wire)
    expect(gm.convert_messages(original)[0] == history(payload), "Chat replay renders JSON arguments as objects")
    expect(original == history(wire), "preserve the caller's wire messages")
    expect(gm.convert_messages(history(payload))[0] == history(payload), "keep structured Messages calls")
    for bad in ("[]", "{", "null", '{"n":NaN}'):
        try:
            gm.convert_messages(history(bad))
            expect(False, "reject invalid historical tool arguments")
        except gm.MediaError:
            pass
    result = {"type": "tool_result", "tool_use_id": "tool1", "content": "status_a"}
    request = {"messages": [{"role": "user", "content": [result]}],
               "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
               "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
    chat, _ = mod.anthropic_request(request, False)
    expect(chat["messages"][0]["content"] == "status_a", "leave successful observations unchanged")
    expect(chat["chat_template_kwargs"].get("reasoning_effort") == "low", "keep requested effort")
    expect(chat.get("parallel_tool_calls") is False, "keep serial tool choice")
    for anthropic_effort, expected in (
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "max"),
        ("max", "max"),
    ):
        mapped_chat, _ = mod.anthropic_request({
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": anthropic_effort},
        }, False)
        expect(
            mapped_chat["chat_template_kwargs"].get("reasoning_effort") == expected,
            f"map Anthropic effort {anthropic_effort} -> {expected}",
        )
    for bad_effort in ("invalid", {}, ["medium"], 123):
        for is_count in (False, True):
            bad_chat, _ = mod.anthropic_request({
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": bad_effort},
            }, False, count=is_count)
            expect(
                bad_chat["chat_template_kwargs"].get("reasoning_effort") == bad_effort,
                f"preserve invalid effort {bad_effort!r} (count={is_count}) for 400 validation",
            )
    result["is_error"] = True
    failed, _ = mod.anthropic_request(request, False)
    expect(failed["messages"][0]["content"] == "[ERROR] status_a", "feedback preserves failure state")
    expect(mod.anthropic_request(request, False, count=True)[0] == failed, "counts see the same tool error")
    # The lightweight driver normally stubs the model's parser dependencies.
    # Also exercise the release parser when the serving dependency is installed.
    if importlib.util.find_spec("pydantic"):
        import pydantic
        if hasattr(pydantic, "model_validator"):
            real = load(os.path.join(HERE, "glm_parsers.py"))
            tool = real.Tool.model_validate({"type": "function", "function": {
                "name": "read", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}})
            call = "<tool_call>read<arg_key>n</arg_key><arg_value>4</arg_value></tool_call>"
            pair = call + call.replace(">4<", ">5<")
            for suffix in ("<tool_call>read", "<tool_call>read<arg_key>n</arg_key><arg_value>5"):
                raw = call + suffix
                for width in (0, 1, len(raw)):
                    parser = mod.SerialToolParser(real.FunctionCallParser([tool], "glm47"))
                    try:
                        if width:
                            for i in range(0, len(raw), width):
                                expect(not parser.parse_stream_chunk(raw[i:i + width])[1], "no partial dispatch")
                            parser.parse_stream_end()
                        else:
                            parser.parse_non_stream(raw)
                        expect(False, f"truncated second call must reject the entire serial batch (width {width})")
                    except mod.EngineError as error:
                        expect(error.status == 502, "truncated model output")
            for width in (1, 7, len(pair)):
                builder = mod.MessageBuilder("test", False, Passthrough(), real.FunctionCallParser([tool], "glm47"))
                for i in range(0, len(pair), width):
                    builder.feed(pair[i:i + width])
                builder.end()
                expect([b["input"] for b in builder.content] == [{"n": 4}, {"n": 5}], "ordered pair across chunks")
                parser = mod.SerialToolParser(real.FunctionCallParser([tool], "glm47"))
                try:
                    for i in range(0, len(pair), width):
                        expect(not parser.parse_stream_chunk(pair[i:i + width])[1], "hold unverified calls")
                    parser.parse_stream_end()
                    expect(False, "reject two calls under the serial contract")
                except mod.EngineError as error:
                    expect(error.status == 502, "invalid tool output is a model error")
    points = mod.rollback_points
    expect(points([178, 16069], 179, 16070) == [16067, 16069], "tail edit before the assistant marker")
    expect(points([178, 16069], 16069, 16070) == [16069], "no extra mark on replay")
    expect(points([178, 16069], 179, 16070, media=True) == [16069], "no mark inside an image")
    expect(points(range(1, 19), 0, 20000) == list(range(1, 17)), "preserve the point budget")
    expect(points([], 0, 8193) == [4096], "aligned prompt falls back to the prior full command")
    expect(points([101], 99, 500) == [101], "no extra split on a short edit")
    expect(mod.openai_usage(16070, 16067, 4)["prompt_tokens_details"] == {"cached_tokens": 16067},
           "report restored tokens rather than common prefix length")
    import random
    rng = random.Random(5)
    for _ in range(3000):
        n = rng.randint(0, 3000)
        a = [rng.randint(0, 3) for _ in range(n)]
        b = list(a)
        cut = rng.randint(0, n)
        if cut < n and rng.random() < 0.8:
            b[cut] += 1
        b += [rng.randint(0, 3) for _ in range(rng.randint(0, 5))]
        cap = rng.randint(-1, n + 5)
        naive = 0
        while naive < len(a) and naive < len(b) and naive < cap and a[naive] == b[naive]:
            naive += 1
        if mod.common_prefix(a, b, cap) != naive:
            expect(False, "common_prefix(%d, %d, cap %d) = %d, naive %d" % (len(a), len(b), cap,
                                                                             mod.common_prefix(a, b, cap), naive))
            break
    for bad in (["--prefill-duty", "0.25"], ["--max-queue", "-1"], ["--queue-deadline", "0"], ["--max-running", "0"]):
        ok = True
        sys_argv = sys.argv
        try:
            sys.argv = ["x", "--model", MODEL] + bad
            mod.main()
            ok = False
        except SystemExit:
            pass
        finally:
            sys.argv = sys_argv
        expect(ok, "%s is refused" % " ".join(bad))


async def main():
    unit()
    await warm_followup()
    await warm_followup(replay=True)
    await image_history()
    await interleaving(2)
    await interleaving(3)
    await prefill_priority()
    await prefill_priority(interleave=True)
    await admission()
    await cancels()
    await death()
    await refusals()
    await slot_choice()
    outs, begins = await one_slot()
    if ARGS.baseline:
        await baseline(outs, begins)
    await driver_images()


# ---------------------------------------------------------------------------------------------- --http: the web stack
class Http:
    """The front's main() served by uvicorn (in a thread) against an Engine; requests through http.client."""

    def __init__(self, engine, args=()):
        self.engine, self.port = engine, free_port()
        self.mod = load(ARGS.front)
        self.mod.DISCONNECT_POLL = 0.05
        argv = sys.argv
        sys.argv = ["glm_front.py", "--model", MODEL, "--engine-port", str(engine.port), "--host", "127.0.0.1",
                    "--port", str(self.port), "--served-model-name", "fake"] + list(args)
        try:
            self.mod.main()
        finally:
            sys.argv = argv
        APPS.pop()

    def healthy(self, timeout=30):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            try:
                if self.get("/healthz")[0] == 200:
                    return True
            except OSError:
                pass
            time.sleep(0.05)
        return False

    def get(self, path):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def post(self, body):
        """The connection, the request sent (its response starts once the request has a slot)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        return c

    def metrics(self):
        out = {}
        for line in self.get("/metrics")[1].decode().splitlines():
            if line and not line.startswith("#"):
                name, value = line.rsplit(" ", 1)
                out[name.split("{")[0] + (":" + name.split('reason="')[1].split('"')[0] if 'reason="' in name
                                          else "")] = float(value)
        return out


def sse_payloads(resp):
    while True:
        line = resp.readline()
        if not line:
            return
        line = line.decode().strip()
        if line.startswith("data:"):
            yield line[5:].strip()


def sse_collect(resp):
    """(text, saw [DONE], error) of the rest of a completion stream."""
    text, done, error = "", False, None
    for p in sse_payloads(resp):
        if p == "[DONE]":
            done = True
            break
        ev = json.loads(p)
        if "error" in ev:
            error = ev["error"]
            continue
        for ch in ev.get("choices", []):
            text += ch.get("text") or ""
    return text, done, error


def hang_up(c):  # the client goes away: its connection closes, nothing more is read
    try:
        c.sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    c.close()


def wait_for(cond, timeout=20.0, what="condition"):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.01)
    return expect(False, "timed out waiting for %s" % what)


def http_checks():
    import threading
    tag = "http"
    eng = Engine(tag, FAKE_SLOTS=2, FAKE_RUN_TOKENS=64, FAKE_ADVANCE_DELAY=0.01)
    h = Http(eng, ["--max-queue", "1"])
    try:
        expect(h.healthy(), "%s: the front serves and reports healthy" % tag)
        reqs = [completion(prompt_of(150, 2000), 100), completion(prompt_of(170, 4000), 120, temperature=0.7, seed=7)]
        solo = []
        for b in reqs:
            c = h.post(b)
            r = c.getresponse()
            solo.append(json.loads(r.read())["choices"][0]["text"] if r.status == 200 else None)
            c.close()
        outs = [None, None]

        def stream(i):
            c = h.post(dict(reqs[i], stream=True))
            r = c.getresponse()
            outs[i] = (r.status,) + sse_collect(r)
            c.close()
        threads = [threading.Thread(target=stream, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        expect(all(o is not None and o[0] == 200 and o[1] == s and o[2] and o[3] is None for o, s in zip(outs, solo)),
               "%s: two streams at once equal their solo runs" % tag)
        r1, r2 = rid_by_len(eng, 150), rid_by_len(eng, 170)
        dec = [s[1] for s in schedule(eng.records()) if s[0] == "advance" and s[1] in (r1, r2) and s[2] == 16]
        switches = sum(1 for x, y in zip(dec, dec[1:]) if x != y)
        expect(switches >= 5, "%s: the engine alternated their decode advances (%d switches)" % (tag, switches))
        # admission: two live streams (both slots), one queued (--max-queue 1), then 429
        live = []
        for k in range(2):
            c = h.post(completion(prompt_of(40 + k, 1000), 3000, stream=True))
            r = c.getresponse()
            next(sse_payloads(r))  # it decodes
            live.append((c, r))
        queued = h.post(completion(prompt_of(60, 1000), 10))
        wait_for(lambda: h.metrics().get("sglang:num_queue_reqs") == 1, what="one queued")
        c = h.post(completion(prompt_of(61, 1000), 10))
        r = c.getresponse()
        r.read()
        c.close()
        expect(r.status == 429 and r.getheader("Retry-After") == "5",
               "%s: S live + max-queue queued: 429 with Retry-After: 5 (%s %s)" % (tag, r.status, r.getheader("Retry-After")))
        # the queued client hangs up: dropped (the web stack's is_disconnected); a live stream's client hangs up: cancelled
        hang_up(queued)
        wait_for(lambda: h.metrics().get("sglang:num_queue_reqs") == 0, what="the queued request dropped")
        hang_up(live[0][0])
        ra = rid_by_len(eng, 40)
        wait_for(lambda: any(x.get("op") == "cancel" and x["request_id"] == ra for x in eng.records()),
                 what="the live stream cancelled")
        time.sleep(0.2)  # a slot is free: a request still queued would begin now
        expect(rid_by_len(eng, 60) is None, "%s: the queued request whose client left never began" % tag)
        expect(h.metrics().get("mirage:slots_busy") == 1, "%s: the cancelled stream's slot is free" % tag)
        # the engine dies mid-stream
        eng.proc.kill()
        text, done, err = sse_collect(live[1][1])
        expect(err is not None and "engine connection is gone" in err.get("message", "") and done,
               "%s: a live stream ends with an error event and [DONE] when the engine dies (%s)" % (tag, err))
        expect(h.get("/healthz")[0] == 503, "%s: then /healthz 503" % tag)
        expect(eng.protocol_errors() == 0, "%s: no protocol failure on the engine" % tag)
    finally:
        eng.stop()


real_stderr = sys.stderr
sys.stderr = FRONT_LOG  # the fronts' log lines
try:
    if ARGS.http:
        import http.client
        http_checks()
    else:
        asyncio.run(main())
finally:
    sys.stderr = real_stderr
mode = " (http)" if ARGS.http else ""
if failures:
    print("front driver%s: %d FAILED (logs in %s)" % (mode, len(failures), WORK))
    sys.exit(1)
FRONT_LOG.close()
shutil.rmtree(WORK, ignore_errors=True)
print("front driver%s: ALL PASS" % mode)

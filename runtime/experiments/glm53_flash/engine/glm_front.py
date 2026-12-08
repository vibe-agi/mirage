#!/usr/bin/env python3
"""OpenAI-compatible API for the native GLM engine (glm_engine --serve-session --serve-socket PORT).

Runs in the sglang image and follows the sglang service it stands in for (red-snow-fp8-rankN, launch-node.sh):
the model directory's chat_template.jinja (transformers apply_chat_template) with the server default
chat_template_kwargs {"enable_thinking": true}, sglang's reasoning parser (glm45) and tool-call parser (glm47), special
tokens skipped from the text unless tools are offered, stop strings, usage. n must be 1, no logprobs, and tool calls
are parsed but not grammar-constrained. Requests run on the engine's slots, and each keeps the longest common prefix of
its slot's history (the cursor protocol's keep / keep_digest), so a conversation that extends the previous request only
prefills its new tokens.

Concurrency (roadmap #3 phase 1b, EngineDriver): one thread owns the engine connection and multiplexes the requests'
cursors over it. Up to min(S, --max-running 8) requests run at once (S: the engine's advertised slots; one slot: one
at a time, as before) and --max-queue (16) wait; beyond that 429 with Retry-After: 5 (glm_engine --slots 2: the 19th
request at once, 2 running + 16 queued = 18), and a request that waits --queue-deadline (900 s) for a
slot gets 503. A request takes the idle slot whose history shares the longest prefix with it (>= 64 tokens), else the
cheapest slot to lose. A newcomer's prefill runs back to back (--prefill-duty 1.0, the only value implemented), then
the live requests decode round-robin, one 16-token advance each per round. /metrics: sglang:num_running_reqs /
num_queue_reqs (live / waiting), mirage:slots_total / slots_busy, queue_wait_seconds_sum / _count,
requests_rejected_total{reason="queue_full|deadline"}.

Decoding (sampling_of): temperature / top_p / top_k (an sglang extra) / seed. temperature 0 (or below 1e-5) decodes
greedily, exactly as before sampling existed; otherwise the engine draws with the exact M7 sampler, keyed by
(seed, absolute position), so a seeded request is reproducible and speculation never changes its output. A request
without a seed gets a fresh random 64-bit one, returned in the x-mirage-seed header. --sampling-defaults decides an
omitted temperature: 'greedy' (the default and the deployed setting) decodes greedily as before; 'model' does what
the sglang service did (sglang's --sampling-defaults model): chat requests take generation_config.json's temperature
(0.7), completions 1.0. A sampled request that omits top_p / top_k takes generation_config.json's on chat (top_p
0.95, no top_k) and 1.0 / off on completions, as sglang's request defaults. min_p and the presence / frequency /
repetition penalties are not implemented: ignored and counted (mirage:sampling_ignored_params_total), or rejected with
--strict-sampling. An engine started with MIRAGE_GLM53_SAMPLING=0 (the kill switch) advertises no sampling: requests
then decode greedily and are counted (mirage:sampling_greedy_fallbacks_total).

Images (roadmap #4, vision-design.md §6.9; glm_media.py): chat content parts image_url / input_image with data: URLs
(base64), preprocessed here without torch (Pillow + numpy: EXIF, alpha, the HF canvas, ceil(H/28) * ceil(W/28) tokens
in [16, --max-image-tokens], default 8000 as the processor and the sglang service). Only for an engine that advertises
the cursor protocol's media capability: each image is uploaded once per connection through a file in the engine's
media directory (media_put; the 16 MiB command line never carries pixels) and its <|image|> becomes the engine-assigned
identity tokens, so prefix reuse, digests and snapshots see image identity. Until the native tower exists (phase 2) the
engine takes precomputed tower rows (format embed_bf16, test-only): --media-oracle-dir DIR holds them as
DIR/<canvas key>.bf16 (vision_ref.py). Video parts and non-data URLs are refused (400).

  glm_front.py --model /model --engine-port 18999 --port 18971 --served-model-name NAME [--api-key-file F]
               [--sampling-defaults greedy|model] [--strict-sampling]
               [--max-image-tokens N] [--max-images N] [--media-oracle-dir DIR]
"""
import argparse
import asyncio
import collections
import json
import os
import secrets
import select
import socket
import struct
import sys
import threading
import time
import uuid
import weakref

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # glm_media.py and glm_parsers.py ship next to this file
import glm_media  # noqa: E402
from glm_parsers import FunctionCallParser, ReasoningParser, Tool  # noqa: E402  (sglang's, vendored: roadmap #6)

SEED = 0xCBF29CE484222325
MASK64 = (1 << 64) - 1
DEFAULT_TEMPLATE_KWARGS = {"enable_thinking": True}  # launch-node.sh --default-chat-template-kwargs


def digest_of(tokens):  # session_backend_service.cpp history_digest_push (FNV-1a over the token's 4 LE bytes)
    d = SEED
    for t in tokens:
        v = t & 0xFFFFFFFF
        for shift in (0, 8, 16, 24):
            d ^= (v >> shift) & 0xFF
            d = (d * 0x100000001B3) & MASK64
    return "%016x" % d


GREEDY_BELOW = 1e-5    # temperatures below decode greedily (the M7 sampler clamps T to >= 1e-5; sglang's cut is 1e-6)
MAX_TEMPERATURE = 1000.0  # the cursor protocol's bound (session_wire_fields.hpp sampling_field)
UNSUPPORTED = (("min_p", 0.0), ("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0))


class SamplingError(ValueError):
    """An invalid sampling parameter (HTTP 400)."""


def f32(x):
    """x rounded to float32, as the engine stores sampling parameters (it echoes them as doubles of those floats)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _number(body, name):
    v = body.get(name)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SamplingError("%s must be a number" % name)
    v = float(v)
    if v != v or v in (float("inf"), float("-inf")):
        raise SamplingError("%s must be finite" % name)
    return v


def _integer(body, name):
    v = body.get(name)
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, int):
        raise SamplingError("%s must be an integer" % name)
    return v


def sampling_of(body, gen, mode, chat=True, strict=False, randbits=secrets.randbits):
    """A request's decoding -> (sampling, ignored). sampling: None to decode greedily (nothing is sent to the engine),
    else the cursor protocol's {"temperature", "top_p", "top_k", "seed"}; ignored: the request's non-neutral
    parameters this engine does not implement (raises SamplingError for them when strict). gen: generation_config.json;
    mode: --sampling-defaults (module docstring); chat: /v1/chat/completions (else /v1/completions)."""
    ignored = []
    for name, neutral in UNSUPPORTED:
        v = _number(body, name)
        if v is not None and v != neutral:
            if strict:
                raise SamplingError("%s is not supported by this engine" % name)
            ignored.append(name)
    t = _number(body, "temperature")
    if t is None:
        t = 0.0 if mode == "greedy" else (float(gen.get("temperature", 1.0)) if chat else 1.0)
    if t < 0.0:
        raise SamplingError("temperature must be >= 0")
    if t > MAX_TEMPERATURE:
        raise SamplingError("temperature must be <= %g" % MAX_TEMPERATURE)
    if t < GREEDY_BELOW:
        return None, ignored
    p = _number(body, "top_p")
    if p is None:
        p = float(gen.get("top_p", 1.0)) if chat else 1.0
    if not 0.0 < p <= 1.0:
        raise SamplingError("top_p must be in (0, 1]")
    k = _integer(body, "top_k")
    if k is None:
        k = int(gen.get("top_k") or 0) if chat else 0
    if k < -1:
        raise SamplingError("top_k must be -1, 0 (off) or positive")
    k = min(max(k, 0), 0xFFFFFFFF)  # -1 / 0: no top-k cut; past the vocabulary: no cut either
    s = _integer(body, "seed")
    s = randbits(64) if s is None else s & MASK64
    return {"temperature": t, "top_p": p, "top_k": k, "seed": s}, ignored


def sampling_echo_ok(sent, echo):
    """The engine's done.sampling echo equals what was sent (temperature / top_p compared as float32)."""
    if not isinstance(echo, dict):
        return False
    try:
        return (f32(echo["temperature"]) == f32(sent["temperature"]) and f32(echo["top_p"]) == f32(sent["top_p"])
                and int(echo["top_k"]) == sent["top_k"] and int(echo["seed"]) == sent["seed"])
    except (KeyError, TypeError, ValueError):
        return False


def sampling_label(sampling):
    if sampling is None:
        return "greedy"
    return "t=%g/p=%g/k=%d/seed=%d" % (sampling["temperature"], sampling["top_p"], sampling["top_k"], sampling["seed"])


class EngineRejected(RuntimeError):
    """The engine ended a live request with a rejection (the cursor is gone; the connection is fine)."""


def common_prefix(a, b, cap):
    """The length of the longest common prefix of token lists a and b, at most cap."""
    n, i = max(0, min(len(a), len(b), cap)), 0
    while i < n:
        j = min(n, i + 1024)
        if a[i:j] != b[i:j]:
            while a[i] == b[i]:
                i += 1
            return i
        i = j
    return n


class EngineClient:
    """The cursor protocol (schema 3) over loopback TCP; blocking, used by one thread (the front's EngineDriver)."""

    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile("rwb", buffering=0)
        self.seq = 0
        ready = self.recv()
        assert ready.get("event") == "backend_ready", ready
        self.caps = ready["capabilities"]
        self.multi = self.caps.get("max_output_tokens", 0)
        # media input (cursor protocol capability; absent: the engine takes no images)
        self.media = self.caps.get("media") if isinstance(self.caps.get("media"), dict) else None
        self.media_bases = {}  # canvas key -> engine base: what this connection uploaded (gone with the connection)
        self.uploads = self.upload_hits = 0
        if self.media and self.media.get("dir"):  # one front per engine: nothing of ours is in flight at connect
            stale = glm_media.clean_media_dir(self.media["dir"])
            if stale:
                print("[front] removed %d stale media file(s) from %s" % (stale, self.media["dir"]), file=sys.stderr,
                      flush=True)
        self.send({"op": "hello", "capabilities": self.caps})
        ack = self.recv()
        assert ack.get("event") == "hello_ack", ack
        self.history = []  # the tokens the engine's slot holds (as of the last done event)
        self.broken = False

    def media_formats(self):
        return set(self.media.get("formats") or []) if self.media else set()

    def put_media(self, item, force=False):
        """The engine base of one image (a MediaItem), uploaded unless this connection already did (force: again,
        e.g. after the engine refused a request for an evicted item). The payload goes through a 0600 file in the
        engine's media directory named by its key; the file is removed after the answer."""
        if not force and item.key in self.media_bases:
            self.upload_hits += 1
            return self.media_bases[item.key]
        fmt, payload = item.payload(self.media_formats())
        key = glm_media.media_key(fmt, item.tokens, item.height, item.width, item.grid, payload)
        d = self.media["dir"]
        os.makedirs(d, mode=0o700, exist_ok=True)
        path = os.path.join(d, key)
        tmp = "%s.tmp-%d" % (path, os.getpid())
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, path)
            self.send({"op": "media_put", "media": {"sha256": key, "format": fmt, "tokens": item.tokens,
                                                    "height": item.height, "width": item.width,
                                                    "grid_thw": list(item.grid), "bytes": len(payload)}})
            ev = self.recv()
        finally:
            for f in (tmp, path):
                try:
                    os.unlink(f)
                except OSError:
                    pass
        if ev.get("event") == "media_rejected":
            raise RuntimeError("engine refused an image: %s" % ev.get("message", ev))
        if ev.get("event") != "media_ack" or ev.get("sha256") != key or ev.get("tokens") != item.tokens:
            self.broken = True
            raise ConnectionError("engine media answer out of order: %s" % ev)
        if ev.get("epoch") != self.media.get("epoch"):  # cannot happen within one connection; never trust stale bases
            self.media_bases.clear()
            raise RuntimeError("engine media epoch changed")
        self.uploads += 1
        self.media_bases[item.key] = ev["base"]
        return ev["base"]

    def send(self, doc):
        self.seq += 1
        doc = dict(doc, schema_version=3, sequence=self.seq)
        self.f.write((json.dumps(doc, separators=(",", ":")) + "\n").encode())

    def recv(self):
        line = self.f.readline()
        if not line:
            self.broken = True
            raise ConnectionError("engine closed the connection")
        return json.loads(line)

    def fill(self, prompt, media):
        """`prompt` as the engine takes it. media: None, or (spans, items) of an image prompt: `prompt` holds
        placeholders there, replaced by each item's identity tokens (each image uploaded first, once per connection)."""
        if not media:
            return prompt
        if not self.media:
            raise RuntimeError("this engine takes no images (no media capability)")
        spans, items = media
        return glm_media.fill_identity(prompt, spans, [self.put_media(it) for it in items])

    def open(self, prompt, history, max_new, eos, points=(), sampling=None, media=None, slot=0):
        """Begin a cursor on `slot`, whose committed history is `history`, for `prompt` (filled), keeping their longest
        common prefix (the slot no longer holds it: from the start). Returns (request ID, the prompt as begun: an image
        the engine evicted is uploaded again, same bases, and the begin retried). points: prompt positions other
        requests are likely to share (the engine snapshots its state there). sampling: None (greedy: the request
        carries no sampling field, as before) or the cursor protocol's sampling object (only for an engine that
        advertises capabilities.sampling)."""
        if sampling is not None and not self.caps.get("sampling"):
            raise RuntimeError("this engine does not sample (MIRAGE_GLM53_SAMPLING=0?)")
        keep = common_prefix(history, prompt, len(prompt) - 1)
        reuploaded = False
        for attempt in range(3):
            rid = uuid.uuid4().hex[:16]
            doc = {"op": "begin", "request_id": rid, "slot": slot, "keep": keep,
                   "keep_digest": digest_of(prompt[:keep]), "append": prompt[keep:], "eos_ids": eos,
                   "max_new_tokens": max_new}
            if sampling is not None:
                doc["sampling"] = sampling
            pts = sorted({p for p in points if keep <= p < len(prompt)})[:16]
            if pts:
                doc["rollback_points"] = pts
            self.send(doc)
            ev = self.recv()
            if ev.get("event") == "accepted":
                return rid, prompt
            msg = ev.get("message", "")
            if media and not reuploaded and msg == "token is outside the vocabulary":
                # the engine no longer holds an image's rows (evicted): upload them again (same bases) and retry
                reuploaded = True
                spans, items = media
                prompt = glm_media.fill_identity(prompt, spans, [self.put_media(it, force=True) for it in items])
                continue
            if keep > 0:  # the slot no longer holds that prefix: recompute from the start
                keep = 0
                continue
            break
        raise RuntimeError("engine rejected the request: %s" % ev.get("message", ev))

    def step(self, rid, budget, on_token=None):
        """One advance of live cursor `rid` (budget: its max_input_tokens; None: cancel it) -> (tokens, done,
        consumed): the tokens it emitted (also on_token(id) as each arrives), its done event (None: it yielded),
        whether its prompt is consumed (a prefilled, token or done event). Raises EngineRejected when the engine ended
        the request."""
        if budget is None:
            self.send({"op": "cancel", "request_id": rid})
        else:
            adv = {"op": "advance", "request_id": rid, "max_input_tokens": budget}
            if self.multi:
                adv["max_output_tokens"] = self.multi
            self.send(adv)
        tokens, prefilled = [], False
        while True:
            ev = self.recv()
            if ev.get("request_id", rid) != rid:  # one cursor per command: anything else is a desynchronised stream
                self.broken = True
                raise ConnectionError("engine event of another request during %s's: %s" % (rid, ev))
            e = ev.get("event")
            if e == "token":
                tokens.append(ev["token"])
                if on_token is not None:
                    on_token(ev["token"])
            elif e == "prefilled":
                prefilled = True
            elif e == "yield":
                return tokens, None, prefilled or bool(tokens)
            elif e == "done":
                return tokens, ev, True
            elif e in ("rejected", "error"):
                raise EngineRejected("engine: %s" % ev.get("message", ev))

    def generate(self, prompt, max_new, eos, on_token, cancelled, points=(), sampling=None, media=None):
        """The continuation of `prompt` on slot 0, keeping the longest common prefix of this client's mirror of that
        slot (history): on_token(id) per emitted token; returns (tokens, stop, reused, steps, echo); echo: done's
        sampling echo (or None). One request at a time, every advance with the full prefill budget (the front before
        its EngineDriver; tests and tools). points, sampling: open; media: fill."""
        if sampling is not None and not self.caps.get("sampling"):
            raise RuntimeError("this engine does not sample (MIRAGE_GLM53_SAMPLING=0?)")
        rid, prompt = self.open(self.fill(prompt, media), self.history, max_new, eos, points, sampling, media)
        out, done = [], None
        while done is None:
            tokens, done, _ = self.step(rid, None if cancelled.is_set() else PREFILL_TOKENS, on_token)
            out += tokens
        pos = done.get("position")
        self.history = (prompt + out)[:pos] if isinstance(pos, int) else []
        return out, done.get("stop", "eos"), done.get("reused", 0), done.get("forward_steps", 0), done.get("sampling")


PREFILL_TOKENS = 4096   # an advance's max_input_tokens while its prompt is pending (the engine runs <= 1,024 of them)
DECODE_TOKENS = 16      # a decode advance's (D3 serves min(max_output_tokens, max_input_tokens) tokens per advance)
MIN_REUSE = 64          # the shortest common prefix with a slot's history that chooses the slot
MAILBOX_EVENTS = 16384  # undelivered tokens a request may hold: past that it is cancelled (its client is not reading)
DISCONNECT_POLL = 1.0   # seconds between checks of a queued request's client


class EngineError(RuntimeError):
    """A request the engine could not complete; status: its HTTP status (503: the engine connection is gone)."""

    def __init__(self, message, status=500):
        super().__init__(message)
        self.status = status


class Job:
    """One request for the EngineDriver, from an HTTP handler on `loop`. Its events, oldest first (next): ("admitted",)
    when it has a slot, then token IDs, then one terminal: ("end", stop, completion tokens) or ("error", message, HTTP
    status). The driver never waits for the consumer: past MAILBOX_EVENTS undelivered tokens the job is cancelled and
    ends with an error (a terminal is never dropped). cancel(): a stop string or a client that went away; the driver
    drops a queued job, and cancels a live one at its next turn."""

    def __init__(self, loop, prompt, max_new, eos, points=(), sampling=None, media=None):
        self.loop, self.prompt, self.max_new, self.eos = loop, prompt, max_new, eos
        self.points, self.sampling, self.media = points, sampling, media
        self.t_submit, self.t_queued = time.time(), time.monotonic()
        self.events = collections.deque()
        self.ready = asyncio.Event()
        self.cancelled = self.overflow = False
        self.wake_driver = None

    def _notify(self):
        try:
            self.loop.call_soon_threadsafe(self.ready.set)
        except RuntimeError:  # the loop is closed: nobody is waiting any more
            pass

    def put(self, event):  # the driver thread: the admitted marker or the terminal
        self.events.append(event)
        self._notify()

    def put_token(self, t):  # the driver thread, as each token arrives: bounded, never blocks
        if not self.overflow and len(self.events) >= MAILBOX_EVENTS:
            self.overflow = self.cancelled = True
        if not self.overflow:
            self.events.append(t)
            self._notify()

    def cancel(self):
        if not self.cancelled:
            self.cancelled = True
            if self.wake_driver:
                self.wake_driver()

    async def next(self, timeout=None):
        """The next event (None: none within timeout seconds)."""
        while not self.events:
            self.ready.clear()
            if self.events:
                break
            try:
                await asyncio.wait_for(self.ready.wait(), timeout)
            except asyncio.TimeoutError:
                if not self.events:
                    return None
        return self.events.popleft()


class SlotMirror:
    """The front's view of one engine slot: the tokens it holds (as of its last done event), its live cursor (or
    None), when it was last used."""

    def __init__(self, index):
        self.index, self.history, self.cursor, self.last_use = index, [], None, 0


class Cursor:
    """A live request on a slot: its ID, the prompt as begun (identity tokens filled), the tokens emitted so far; it is
    prefilling until its prompt is consumed (again after a decode advance that emitted nothing: the engine replays)."""

    def __init__(self, job, slot, rid, prompt, seq):
        self.job, self.slot, self.rid, self.prompt, self.seq = job, slot, rid, prompt, seq
        self.out, self.prefilling = [], True


class EngineDriver:
    """Roadmap #3 phase 1b: the one thread that talks to the engine. It connects (retrying, as the front always did),
    then multiplexes the requests' cursors over the engine's one connection (the cursor protocol, schema 3, unchanged:
    begin names the slot, advance / cancel the request).
    - Admission (submit): live requests <= min(S, max_running), S the engine's slots (capabilities.max_active; 1
      without it: one request at a time, as before; the driver uses slots 0 .. live - 1), plus --max-queue waiting
      ones; beyond that submit answers "full" (HTTP 429, Retry-After 5): with glm_engine --slots 2 at 2 running + 16
      queued = 18. A request that waits --queue-deadline seconds for a slot ends with 503.
    - A queued request starts when a slot is free and no other prefill is running: its images are uploaded (media_put,
      over this connection, nothing else sent before its begin), then the slot is chosen by the prompt with identity
      tokens: among idle slots the longest common prefix with a slot's history if >= MIN_REUSE tokens, otherwise an
      empty slot, then the shortest history, then the least recently used. The begin keeps the full common prefix
      with that slot's history (the engine rejects a stale one: then from the start). No fork (phase 2).
    - Each turn advances one cursor: a pending cancel first (no model work; frees the slot), then the oldest prefill
      with the prefill budget (PREFILL_TOKENS), back to back until its prompt is consumed (--prefill-duty 1.0, the
      sglang-like default), then decode round-robin over the live cursors, one advance each per round with
      {max_input_tokens, max_output_tokens} = DECODE_TOKENS (the D3 budget), so the engine's joint verify pairs the
      slots' decode steps. Round-robin is per request, not per session: grouping would give two cursors of one group
      one turn between them and break the pairing.
    - Each slot's history is mirrored from its done event's position and the tokens sent and emitted.
    - A request's refusal (begin, image, a terminal rejection) fails that request only. Any other failure (the
      connection closed or desynchronised, a bug here) fails every live and queued request with 503 and the driver
      stays down (ready() false: /healthz 503).
    - With no request the driver sends nothing (the engine's rank 0 waits in its socket read and heartbeats); it
      watches the connection meanwhile, so an engine that went away turns /healthz 503 at once."""

    def __init__(self, port, max_queue=16, queue_deadline=900.0, report=None, tries=1800, max_running=8):
        self.port, self.max_queue, self.deadline, self.report, self.tries = port, max_queue, queue_deadline, report, tries
        self.max_running, self.advertised = max_running, 0
        self.client, self.slots, self.dead = None, [], None
        self.lock = threading.Lock()  # pending, busy, admitting, dead, counts: shared with the HTTP side
        self.pending = collections.deque()  # jobs waiting for a slot, oldest first
        self.busy = 0  # slots taken: live cursors and a begin in progress
        self.admitting = None  # the job being begun
        self.order = []  # live cursors in round-robin order (this thread only)
        self.seq = self.tick = 0
        self.decode_tokens = DECODE_TOKENS
        self.counts = {"queue_wait_s": 0.0, "queue_waits": 0, "queue_full": 0, "deadline": 0}
        self.wake_r, self.wake_w = os.pipe()
        os.set_blocking(self.wake_r, False)
        os.set_blocking(self.wake_w, False)

    def ready(self):
        c = self.client
        return c is not None and self.dead is None and not c.broken

    def wake(self):
        try:
            os.write(self.wake_w, b"\0")
        except OSError:  # full (it is already readable) or closed
            pass

    def queued(self):  # under the lock: waiting jobs (one whose client left is dropped at the driver's next turn)
        return sum(1 for j in self.pending if not j.cancelled)

    def submit(self, job):
        """Queue a job: "queued", "full" (S live and max_queue queued requests) or "unavailable" (no engine)."""
        with self.lock:
            if not self.ready():
                return "unavailable"
            if self.busy + self.queued() >= len(self.slots) + self.max_queue:
                self.counts["queue_full"] += 1
                return "full"
            job.wake_driver = self.wake
            self.pending.append(job)
        self.wake()
        return "queued"

    def snapshot(self):
        """The driver's gauges and counters for /metrics."""
        with self.lock:
            c = self.client
            return dict(self.counts, slots=len(self.slots), busy=self.busy, queued=self.queued(),
                        uploads=getattr(c, "uploads", 0), upload_hits=getattr(c, "upload_hits", 0))

    def start(self):
        threading.Thread(target=self.run, name="engine-driver", daemon=True).start()

    def run(self):
        for _ in range(self.tries):
            try:
                client = EngineClient(self.port)
                break
            except (ConnectionError, OSError):
                time.sleep(1)
        else:
            return
        caps = client.caps
        self.advertised = max(1, int(caps.get("max_active") or len(caps.get("slots") or ()) or 1))
        self.slots = [SlotMirror(i) for i in range(min(self.advertised, self.max_running))]
        self.decode_tokens = max(DECODE_TOKENS, client.multi)
        self.client = client  # ready from here
        print("[front] engine connected: %d slot(s), %d used (--max-running %d), queue %d, queue deadline %g s"
              % (self.advertised, len(self.slots), self.max_running, self.max_queue, self.deadline),
              file=sys.stderr, flush=True)
        try:
            while True:
                job = self.next_job()
                if job is not None:
                    self.admit(job)
                elif self.order:
                    self.advance(*self.pick())
                else:
                    self.idle()
        except Exception as ex:  # the connection (or this thread) failed: every request ends, the front reports 503
            self.fail_all("%s: %s" % (type(ex).__name__, ex))

    def next_job(self):
        """Expire and drop queued jobs; the oldest one if it may begin now (a free slot, no prefill running)."""
        expired, dropped, job = [], [], None
        with self.lock:
            now = time.monotonic()
            keep = collections.deque()
            for j in self.pending:
                if j.cancelled:
                    dropped.append(j)
                elif now - j.t_queued >= self.deadline:
                    expired.append(j)
                else:
                    keep.append(j)
            self.pending = keep
            self.counts["deadline"] += len(expired)
            if self.pending and self.busy < len(self.slots) and not any(c.prefilling for c in self.order):
                job = self.admitting = self.pending.popleft()
                self.busy += 1
                self.counts["queue_wait_s"] += now - job.t_queued
                self.counts["queue_waits"] += 1
        for j in expired:
            j.put(("error", "no engine slot became free within %g s" % self.deadline, 503))
        for j in dropped:
            j.put(("error", "cancelled while queued", 499))
        return job

    def choose(self, prompt):
        idle = [s for s in self.slots if s.cursor is None]
        reuse, best = max(((common_prefix(s.history, prompt, len(prompt) - 1), s.last_use, -s.index), s) for s in idle)
        if reuse[0] >= MIN_REUSE:
            return best
        return min(idle, key=lambda s: (len(s.history), s.last_use, s.index))

    def admit(self, job):
        c = self.client
        try:
            prompt = c.fill(job.prompt, job.media)  # its uploads, right before its begin
            slot = self.choose(prompt)
            rid, prompt = c.open(prompt, slot.history, job.max_new, job.eos, job.points, job.sampling, job.media,
                                 slot.index)
        except (RuntimeError, glm_media.MediaError) as ex:  # the engine refused the request or one of its images
            with self.lock:
                self.busy -= 1
                self.admitting = None
            job.put(("error", str(ex), 500))
            return
        self.seq += 1
        cur = Cursor(job, slot, rid, prompt, self.seq)
        slot.cursor = cur
        self.order.append(cur)
        with self.lock:
            self.admitting = None
        job.put(("admitted", slot.index))

    def pick(self):
        """(cursor, budget: None to cancel it) of the next turn."""
        for c in self.order:
            if c.job.cancelled:
                return c, None
        pre = [c for c in self.order if c.prefilling]
        if pre:
            return min(pre, key=lambda c: c.seq), PREFILL_TOKENS
        c = self.order.pop(0)
        self.order.append(c)
        return c, self.decode_tokens

    def release(self, c, history):
        c.slot.history = history
        c.slot.cursor = None
        self.tick += 1
        c.slot.last_use = self.tick
        self.order.remove(c)
        with self.lock:
            self.busy -= 1

    def advance(self, c, budget):
        try:  # each token goes to its consumer as it arrives, so a stop string can cancel before the next turn
            tokens, done, consumed = self.client.step(c.rid, budget, c.job.put_token)
        except EngineRejected as ex:  # the engine ended the request; what its slot holds now is unknown
            self.release(c, [])
            c.job.put(("error", str(ex), 500))
            return
        c.out += tokens
        if consumed:
            c.prefilling = False
        elif budget is not None and not c.prefilling:
            c.prefilling = True  # a decode advance that emitted nothing: the engine replays history
        if done is None:
            return
        pos = done.get("position")
        self.release(c, (c.prompt + c.out)[:pos] if isinstance(pos, int) else [])
        if self.report:
            self.report(c, done)
        c.job.put(("error", "the client did not read its stream (%d undelivered tokens): cancelled" % MAILBOX_EVENTS,
                   500) if c.job.overflow else ("end", done.get("stop", "eos"), len(c.out)))

    def idle(self):
        """Nothing to do: send nothing until a request arrives (wake); meanwhile the engine's connection must stay
        silent, and its end is the engine's."""
        sock = self.client.sock
        r, _, _ = select.select([sock, self.wake_r], [], [])
        if self.wake_r in r:
            try:
                os.read(self.wake_r, 4096)
            except BlockingIOError:
                pass
        if sock in r:
            self.client.broken = True
            raise ConnectionError("the engine closed the connection" if not sock.recv(1, socket.MSG_PEEK)
                                  else "the engine sent an event while no request was live")

    def fail_all(self, why):
        print("[front] the engine connection is gone (%s): failing every request" % why, file=sys.stderr, flush=True)
        with self.lock:
            self.dead = why
            jobs = list(self.pending) + ([self.admitting] if self.admitting else []) + [c.job for c in self.order]
            self.pending.clear()
            self.admitting, self.busy = None, 0
        self.order = []
        for s in self.slots:
            s.cursor = None
        if self.client is not None:
            self.client.broken = True
            try:
                self.client.sock.close()
            except OSError:
                pass
        for j in jobs:
            j.put(("error", "the engine connection is gone (%s)" % why, 503))


def _prefill_duty(v):
    v = float(v)
    if v != 1.0:
        raise argparse.ArgumentTypeError("only 1.0 is implemented (a newcomer's prefill runs back to back)")
    return v


def _queue(v):
    v = int(v)
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _deadline(v):
    v = float(v)
    if not v > 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return v


def _running(v):
    v = int(v)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def add_driver_args(ap):
    """The EngineDriver's flags (roadmap #3 phase 1b)."""
    ap.add_argument("--max-running", type=_running, default=8,
                    help="requests running on the engine at once: min(the engine's advertised slots, this); glm_engine "
                         "--slots 2: 2 running, so with --max-queue 16 the 19th request at once gets 429")
    ap.add_argument("--max-queue", type=_queue, default=16,
                    help="requests that may wait for an engine slot (beyond them and the running ones: 429, "
                         "Retry-After 5)")
    ap.add_argument("--queue-deadline", type=_deadline, default=900.0,
                    help="seconds a request may wait for an engine slot before it fails with 503")
    ap.add_argument("--prefill-duty", type=_prefill_duty, default=1.0,
                    help="the share of the engine a newcomer's prefill takes while other requests decode: 1.0 (the "
                         "default, sglang-like) runs its prefill advances back to back, then the decode rounds resume; "
                         "only 1.0 is implemented (a lower duty would interleave decode rounds, roadmap #3)")


class Detok:
    """Incremental detokenization (prefix / read offsets): deltas never end inside a UTF-8 sequence."""

    def __init__(self, tok, skip_special):
        self.tok, self.skip = tok, skip_special
        self.ids, self.prefix, self.read = [], 0, 0

    def push(self, t):
        self.ids.append(t)
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=self.skip)
        now = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=self.skip)
        if len(now) > len(before) and not now.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return now[len(before):]
        return ""


class StopMatcher:
    """Stop strings over the streamed text: holds back the last (longest stop - 1) characters until they cannot start
    a match; push -> (text to emit, matched)."""

    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""

    def push(self, delta):
        self.buf += delta
        if not self.stops:
            out, self.buf = self.buf, ""
            return out, False
        hits = [i for i in (self.buf.find(s) for s in self.stops) if i >= 0]
        if hits:
            out, self.buf = self.buf[:min(hits)], ""
            return out, True
        cut = max(0, len(self.buf) - self.hold)
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out, False

    def flush(self):
        out, self.buf = self.buf, ""
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine-port", type=int, default=18999)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=18971)
    ap.add_argument("--served-model-name", default="red-snow-5.3-flash-fp8")
    ap.add_argument("--api-key-file", default=None)
    ap.add_argument("--max-context", type=int, default=32768, help="the engine's --max-tokens")
    ap.add_argument("--sampling-defaults", choices=("greedy", "model"), default="greedy",
                    help="an omitted temperature: 'greedy' decodes greedily (as before sampling existed); 'model' as "
                         "the sglang service (chat: generation_config.json's temperature, completions: 1.0)")
    ap.add_argument("--strict-sampling", action="store_true",
                    help="reject min_p and the presence / frequency / repetition penalties instead of ignoring them")
    ap.add_argument("--max-image-tokens", type=int, default=glm_media.MAX_TOKENS,
                    help="per-image token budget (the processor's and the sglang service's default 8000; an image part's "
                         "max_image_tokens may only lower it)")
    ap.add_argument("--max-images", type=int, default=16, help="images per request")
    ap.add_argument("--max-image-bytes", type=int, default=32 << 20, help="encoded bytes per image")
    ap.add_argument("--max-image-pixels", type=int, default=64_000_000, help="decoded pixels per image (bomb guard)")
    ap.add_argument("--media-oracle-dir", default=None,
                    help="test mode (engine format embed_bf16): precomputed tower rows DIR/<canvas key>.bf16")
    add_driver_args(ap)  # --max-running, --max-queue, --queue-deadline, --prefill-duty (EngineDriver, roadmap #3 1b)
    a = ap.parse_args()
    if not glm_media.MIN_TOKENS <= a.max_image_tokens <= 16384:
        ap.error("--max-image-tokens must be in [16, 16384]")

    tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.model + "/chat_template.jinja") as fh:  # launch-node.sh --chat-template /model/chat_template.jinja
        template = fh.read()
    with open(a.model + "/generation_config.json") as fh:
        gen_cfg = json.load(fh)  # also the sampling defaults (sampling_of)
    gen_eos = gen_cfg.get("eos_token_id", [])
    gen_eos = gen_eos if isinstance(gen_eos, list) else [gen_eos]
    api_key = None
    if a.api_key_file:
        with open(a.api_key_file) as fh:
            api_key = fh.read().strip()
    limit = a.max_context - 80  # GlmSlot::max_positions = max_tokens - 4 x 16, and a margin
    app = FastAPI()
    # sglang-named counters (the monitor reads this service like the sglang one; the running / queued gauges and the
    # slot, queue and rejection metrics come from the EngineDriver)
    stats = {"requests": 0, "prompt": 0, "cached": 0, "generated": 0, "steps": 0,
             "ttft_sum": 0.0, "ttft_count": 0,
             # decoding: sampled / greedy requests, ignored unsupported parameters, done.sampling echoes that differ
             # from what was sent, sampled requests decoded greedily by an engine without sampling
             "sampled": 0, "greedy": 0, "ignored_params": 0, "sampling_mismatches": 0, "greedy_fallbacks": 0,
             # images: requests' images, their tokens, preprocessing seconds (decode + canvas)
             "images": 0, "image_tokens": 0, "image_prep_s": 0.0}
    stats_lock = threading.Lock()  # the event loop and the driver thread both count

    def bump(**kv):
        with stats_lock:
            for k, v in kv.items():
                stats[k] += v

    def report(cur, done):
        """A finished request (in the driver thread): counters, the sampling echo check, its log line."""
        job = cur.job
        reused, steps, echo = done.get("reused", 0), done.get("forward_steps", 0), done.get("sampling")
        bump(cached=reused, steps=steps)
        if job.sampling is not None and not sampling_echo_ok(job.sampling, echo):
            bump(sampling_mismatches=1)
            print("[front] sampling echo differs: sent %s, engine %s" % (job.sampling, echo), file=sys.stderr,
                  flush=True)
        print("[front] request prompt=%d cached=%d generated=%d steps=%d stop=%s sampling=%s%s slot=%d"
              % (len(job.prompt), reused, len(cur.out), steps, done.get("stop", "eos"), sampling_label(job.sampling),
                 " images=%d" % len(job.media[1]) if job.media else "", cur.slot.index), file=sys.stderr, flush=True)

    driver = EngineDriver(a.engine_port, a.max_queue, a.queue_deadline, report, max_running=a.max_running)

    def check_auth(req):
        if api_key and req.headers.get("authorization", "") != "Bearer " + api_key:
            raise HTTPException(status_code=401, detail="unauthorized")

    def ready():
        return driver.ready()

    @app.get("/health")
    @app.get("/healthz")
    async def health():
        return JSONResponse({"status": "ok" if ready() else "starting"}, status_code=200 if ready() else 503)

    @app.get("/metrics")
    async def metrics():
        lab = '{model_name="%s"}' % a.served_model_name
        d = driver.snapshot()
        rows = [("sglang:num_requests_total", "counter", stats["requests"]),
                ("sglang:prompt_tokens_total", "counter", stats["prompt"]),
                ("sglang:cached_tokens_total", "counter", stats["cached"]),
                ("sglang:generation_tokens_total", "counter", stats["generated"]),
                ("sglang:num_running_reqs", "gauge", d["busy"]),
                ("sglang:num_queue_reqs", "gauge", d["queued"]),
                ("sglang:time_to_first_token_seconds_sum", "counter", stats["ttft_sum"]),
                ("sglang:time_to_first_token_seconds_count", "counter", stats["ttft_count"]),
                ("mirage:sampled_requests_total", "counter", stats["sampled"]),
                ("mirage:greedy_requests_total", "counter", stats["greedy"]),
                ("mirage:sampling_ignored_params_total", "counter", stats["ignored_params"]),
                ("mirage:sampling_mismatches_total", "counter", stats["sampling_mismatches"]),
                ("mirage:sampling_greedy_fallbacks_total", "counter", stats["greedy_fallbacks"]),
                ("mirage:images_total", "counter", stats["images"]),
                ("mirage:image_tokens_total", "counter", stats["image_tokens"]),
                ("mirage:image_preprocess_seconds_sum", "counter", stats["image_prep_s"]),
                ("mirage:media_uploads_total", "counter", d["uploads"]),
                ("mirage:media_upload_hits_total", "counter", d["upload_hits"]),
                # the EngineDriver: engine slots, those a request holds, seconds requests waited for one
                ("mirage:slots_total", "gauge", d["slots"]),
                ("mirage:slots_busy", "gauge", d["busy"]),
                ("mirage:queue_wait_seconds_sum", "counter", d["queue_wait_s"]),
                ("mirage:queue_wait_seconds_count", "counter", d["queue_waits"])]
        text = "".join("# TYPE %s %s\n%s%s %s\n" % (n, t, n, lab, v) for n, t, v in rows)
        text += "# TYPE mirage:requests_rejected_total counter\n" + "".join(  # 429 queue full, 503 queue deadline
            'mirage:requests_rejected_total{model_name="%s",reason="%s"} %s\n' % (a.served_model_name, r, d[r])
            for r in ("queue_full", "deadline"))
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models(req: Request):
        check_auth(req)
        return {"object": "list", "data": [{"id": a.served_model_name, "object": "model", "owned_by": "mirage",
                                            "max_model_len": a.max_context}]}

    role_ids = [i for i in (tok.convert_tokens_to_ids(t) for t in ("<|user|>", "<|assistant|>", "<|observation|>"))
                if isinstance(i, int) and i >= 0 and i != tok.unk_token_id]

    def shared_points(prompt):
        """The end of the system / tools block and of the first user message (before the first two role markers
        after it): boundaries other conversations with the same system prompt and tools share."""
        pts = [i for i, t in enumerate(prompt) if t in role_ids][:2]
        return [p for p in pts if p > 0]

    fallback_warned = []

    def decoding(body, chat):
        """The request's sampling (None: greedy) and its response headers (x-mirage-seed when sampled)."""
        try:
            sampling, ignored = sampling_of(body, gen_cfg, a.sampling_defaults, chat, a.strict_sampling)
        except SamplingError as ex:
            raise HTTPException(status_code=400, detail=str(ex))
        if ignored:
            bump(ignored_params=len(ignored))
        e = driver.client
        if sampling is not None and not (e is not None and e.caps.get("sampling")):
            bump(greedy_fallbacks=1)
            if not fallback_warned:
                fallback_warned.append(1)
                print("[front] the engine advertises no sampling (MIRAGE_GLM53_SAMPLING=0?): sampled requests decode "
                      "greedily", file=sys.stderr, flush=True)
            sampling = None
        bump(**({"sampled": 1} if sampling is not None else {"greedy": 1}))
        return sampling, ({"x-mirage-seed": str(sampling["seed"])} if sampling is not None else {})

    async def client_gone(req):
        try:
            return bool(await req.is_disconnected())
        except Exception:  # no way to tell: assume it is still there
            return False

    async def start(req, prompt, max_new, eos, points=(), sampling=None, media=None):
        """Submit a request to the EngineDriver and wait for its engine slot: the admitted Job, or HTTPException before
        any response is sent: 429 (Retry-After: 5) when every slot and the queue are taken, 503 at the queue deadline
        or without an engine, 500 when the engine refused the request (as before), 499 when the client went away
        while it was queued."""
        job = Job(asyncio.get_running_loop(), prompt, max_new, eos, points, sampling, media)
        verdict = driver.submit(job)
        if verdict == "full":
            raise HTTPException(status_code=429, headers={"Retry-After": "5"},
                                detail="every engine slot is busy and %d requests are queued" % a.max_queue)
        if verdict != "queued":
            raise HTTPException(status_code=503, detail="the engine is not available")
        bump(requests=1, prompt=len(prompt))
        try:
            while True:
                ev = await job.next(DISCONNECT_POLL)
                if ev is not None:
                    break
                if await client_gone(req):  # nothing else watches the client before the response starts
                    job.cancel()
                    raise HTTPException(status_code=499, detail="the client closed the request while it was queued")
        except asyncio.CancelledError:
            job.cancel()
            raise
        if ev[0] == "error":
            raise HTTPException(status_code=ev[2], detail=ev[1])
        return job

    async def generate_text(job, stops, skip_special, eos):
        """An admitted job's text deltas (stop strings applied), then ("end", finish_reason, completion_tokens).
        Raises EngineError (status 503 when the engine connection went away)."""
        detok, stopper = Detok(tok, skip_special), StopMatcher(stops)
        eos_set, n, matched = set(eos), 0, False
        try:
            while True:
                item = await job.next()
                if isinstance(item, tuple):
                    if item[0] == "error":
                        raise EngineError(item[1], item[2])
                    if not matched:
                        rest = stopper.flush()
                        if rest:
                            yield rest
                    finish = "stop" if matched else ("length" if item[1] == "max_new_tokens" else "stop")
                    yield ("end", finish, n)
                    return
                if n == 0:
                    bump(ttft_sum=time.time() - job.t_submit, ttft_count=1)
                n += 1
                bump(generated=1)
                if matched or item in eos_set:
                    continue
                text, matched = stopper.push(detok.push(item))
                if matched:
                    job.cancel()  # the driver cancels it at its next turn
                if text:
                    yield text
        finally:
            job.cancel()  # a no-op after the end; stops the engine when the client went away

    def chat_prompt(body):
        if int(body.get("n") or 1) != 1:
            raise HTTPException(status_code=400, detail="only n = 1 is supported")
        try:  # image parts -> {"type": "image"} for the template (a request without images: unchanged)
            messages, images = glm_media.convert_messages(body.get("messages") or [])
        except glm_media.MediaError as ex:
            raise HTTPException(status_code=400, detail=str(ex))
        tool_choice = body.get("tool_choice", "auto")
        tools_raw = body.get("tools") or None
        if tools_raw and tool_choice == "none":
            tools_raw = None  # sglang renders and parses tools only when tool_choice != "none"
        elif tools_raw and isinstance(tool_choice, dict):
            name = (tool_choice.get("function") or {}).get("name")
            tools_raw = [t for t in tools_raw if (t.get("function") or {}).get("name") == name] or None
        kwargs = dict(body.get("chat_template_kwargs") or {})
        for k, v in DEFAULT_TEMPLATE_KWARGS.items():
            kwargs.setdefault(k, v)
        try:
            ids = tok.apply_chat_template(messages, tools=tools_raw, chat_template=template, add_generation_prompt=True,
                                          tokenize=True, **kwargs)
        except Exception as ex:
            raise HTTPException(status_code=400, detail="chat template: %s" % ex)
        prompt = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        return prompt, tools_raw, kwargs, images

    def prepare_images(ids, images):
        """A request's images (in a worker thread: decoding stays off the event loop) -> (the prompt with each
        <|image|> expanded to its rows' placeholders, (spans, items) for the engine, rollback points at image ends)."""
        e = driver.client
        formats = e.media_formats() if e is not None else set()
        if not formats:
            raise HTTPException(status_code=400, detail="this engine does not accept images")
        if len(images) > a.max_images:
            raise HTTPException(status_code=400, detail="a request may carry at most %d images" % a.max_images)
        engine_cap = int(e.media.get("max_tokens_per_item") or glm_media.MAX_TOKENS)
        t0 = time.time()
        items = []
        try:
            for url, limit in images:
                cap = min(a.max_image_tokens, engine_cap, limit if limit is not None else a.max_image_tokens)
                image = glm_media.load_image(glm_media.decode_data_url(url, a.max_image_bytes), a.max_image_pixels)
                item = glm_media.MediaItem(glm_media.canvas_of(image, cap), a.media_oracle_dir)
                item.check(formats)
                items.append(item)
            expanded, spans = glm_media.expand_prompt(ids, [it.tokens for it in items])
        except glm_media.MediaError as ex:
            raise HTTPException(status_code=400, detail=str(ex))
        bump(images=len(items), image_tokens=sum(it.tokens for it in items), image_prep_s=time.time() - t0)
        return expanded, (spans, items), glm_media.image_end_points(expanded, spans)

    def budget(body, prompt):
        if len(prompt) + 1 >= limit:
            raise HTTPException(status_code=400, detail="the prompt (%d tokens) exceeds the context window (%d)"
                                % (len(prompt), limit))
        asked = body.get("max_completion_tokens") or body.get("max_tokens")
        return max(1, min(int(asked) if asked else limit, limit - len(prompt)))

    def stop_list(body):
        s = body.get("stop") or []
        return [s] if isinstance(s, str) else list(s)

    def eos_list(body):
        return gen_eos + [int(t) for t in (body.get("stop_token_ids") or []) if int(t) not in gen_eos]

    def need_engine():
        if not ready():
            raise HTTPException(status_code=503, detail="the engine is starting")

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        check_auth(req)
        need_engine()
        body = await req.json()
        prompt, tools_raw, kwargs, images = chat_prompt(body)
        media, image_points = None, []
        if images:
            prompt, media, image_points = await asyncio.to_thread(prepare_images, prompt, images)
        max_new = budget(body, prompt)
        sampling, headers = decoding(body, True)
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        tools = [Tool.model_validate(t) for t in tools_raw] if tools_raw else None
        skip_special = bool(body.get("skip_special_tokens", True)) and not tools
        separate = bool(body.get("separate_reasoning", True))
        rparser = ReasoningParser(model_type="glm45", stream_reasoning=True,
                                  force_reasoning=kwargs.get("enable_thinking") is True) if separate else None
        tparser = FunctionCallParser(tools, "glm47") if tools else None
        rid = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        eos = eos_list(body)
        job = await start(req, prompt, max_new, eos, shared_points(prompt) + image_points, sampling, media)
        gen = generate_text(job, stop_list(body), skip_special, eos)

        def usage(n):
            return {"prompt_tokens": len(prompt), "completion_tokens": n, "total_tokens": len(prompt) + n}

        if not stream:
            full, end = "", None
            try:
                async for x in gen:
                    if isinstance(x, tuple):
                        end = x
                    else:
                        full += x
            except RuntimeError as ex:
                raise HTTPException(status_code=getattr(ex, "status", 500), detail=str(ex))
            reasoning, content = rparser.parse_non_stream(full) if rparser else (None, full)
            calls = []
            if tparser and content and tparser.has_tool_call(content):
                content, items = tparser.parse_non_stream(content)
                for i, c in enumerate(items):
                    calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "index": i,
                                  "function": {"name": c.name, "arguments": c.parameters}})
            msg = {"role": "assistant", "content": content or None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = calls
            return JSONResponse({"id": rid, "object": "chat.completion", "created": created,
                                 "model": a.served_model_name,
                                 "choices": [{"index": 0, "message": msg,
                                              "finish_reason": "tool_calls" if calls else end[1]}],
                                 "usage": usage(end[2])}, headers=headers)

        def chunk(delta, finish=None):
            d = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": a.served_model_name,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        async def sse():
            n_calls = 0

            def normal_text(text):
                nonlocal n_calls
                if not text:
                    return []
                if not tparser:
                    return [chunk({"content": text})]
                text, items = tparser.parse_stream_chunk(text)
                out = [chunk({"content": text})] if text else []
                for it in items:
                    tc = {"index": it.tool_index, "function": {"arguments": it.parameters or ""}}
                    if it.name:
                        tc.update({"id": "call_" + uuid.uuid4().hex[:24], "type": "function"})
                        tc["function"]["name"] = it.name
                        n_calls = max(n_calls, it.tool_index + 1)
                    out.append(chunk({"tool_calls": [tc]}))
                return out

            try:
                yield chunk({"role": "assistant", "content": ""})
                async for x in gen:
                    if isinstance(x, tuple):
                        if rparser:
                            r_end, n_end = rparser.parse_stream_end()
                            if r_end:
                                yield chunk({"reasoning_content": r_end})
                            for c in normal_text(n_end):
                                yield c
                        yield chunk({}, "tool_calls" if n_calls else x[1])
                        if include_usage:
                            yield "data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": created,
                                                         "model": a.served_model_name, "choices": [],
                                                         "usage": usage(x[2])}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    reasoning, normal = rparser.parse_stream_chunk(x) if rparser else (None, x)
                    if reasoning:
                        yield chunk({"reasoning_content": reasoning})
                    for c in normal_text(normal):
                        yield c
            except RuntimeError as ex:
                yield "data: " + json.dumps({"error": {"message": str(ex), "type": "engine_error"}}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                job.cancel()  # the stream closed early (also before gen started): the driver cancels the request
                await gen.aclose()

        body_iter = sse()
        weakref.finalize(body_iter, job.cancel)  # a stream never iterated (its client left first) ends its request too
        return StreamingResponse(body_iter, media_type="text/event-stream", headers=headers)

    @app.post("/v1/completions")
    async def completions(req: Request):
        check_auth(req)
        need_engine()
        body = await req.json()
        if int(body.get("n") or 1) != 1:
            raise HTTPException(status_code=400, detail="only n = 1 is supported")
        p = body.get("prompt", "")
        if isinstance(p, list) and len(p) == 1 and isinstance(p[0], str):
            p = p[0]
        if isinstance(p, str):
            prompt = tok(p)["input_ids"]
        elif isinstance(p, list) and all(isinstance(t, int) for t in p):
            prompt = list(p)
        else:
            raise HTTPException(status_code=400, detail="prompt: one string or one token list")
        max_new = budget(body, prompt)
        sampling, headers = decoding(body, False)
        rid = "cmpl-" + uuid.uuid4().hex
        created = int(time.time())
        eos = eos_list(body)
        job = await start(req, prompt, max_new, eos, (), sampling)
        gen = generate_text(job, stop_list(body), bool(body.get("skip_special_tokens", True)), eos)
        if not body.get("stream"):
            text, end = "", None
            try:
                async for x in gen:
                    if isinstance(x, tuple):
                        end = x
                    else:
                        text += x
            except RuntimeError as ex:
                raise HTTPException(status_code=getattr(ex, "status", 500), detail=str(ex))
            return JSONResponse({"id": rid, "object": "text_completion", "created": created,
                                 "model": a.served_model_name,
                                 "choices": [{"index": 0, "text": text, "finish_reason": end[1], "logprobs": None}],
                                 "usage": {"prompt_tokens": len(prompt), "completion_tokens": end[2],
                                           "total_tokens": len(prompt) + end[2]}}, headers=headers)

        async def sse():
            try:
                async for x in gen:
                    fin, text = (x[1], "") if isinstance(x, tuple) else (None, x)
                    d = {"id": rid, "object": "text_completion", "created": created, "model": a.served_model_name,
                         "choices": [{"index": 0, "text": text, "finish_reason": fin, "logprobs": None}]}
                    yield "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"
                yield "data: [DONE]\n\n"
            except RuntimeError as ex:
                yield "data: " + json.dumps({"error": {"message": str(ex), "type": "engine_error"}}) + "\n\n"
                yield "data: [DONE]\n\n"
            finally:
                job.cancel()
                await gen.aclose()

        body_iter = sse()
        weakref.finalize(body_iter, job.cancel)
        return StreamingResponse(body_iter, media_type="text/event-stream", headers=headers)

    driver.start()  # connects to the engine (retrying), then serves every request's cursor
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

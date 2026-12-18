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
cheapest slot to lose. A short continuation on another idle slot may run between prefill chunks. After prefill,
the live requests decode round-robin, one 16-token advance each per round. /metrics: sglang:num_running_reqs /
num_queue_reqs (live / waiting), mirage:slots_total / slots_busy, queue_wait_seconds_sum / _count,
requests_rejected_total{reason="queue_full|deadline"}.

F2, protecting long idle histories (glm-memory.md section 10.3; each flag off by default, and with all of them off the
front behaves exactly as before). --protect-tokens N --protect-idle S --protect-share F: an idle slot whose history
exceeds N tokens is protected for S seconds after its last request, or after the last request of its session that was
queued or live (the main conversation waits on its subagents; meanwhile its clock stands still). Only its own
conversation may take it, or a prompt whose common prefix with it covers F of the prompt that wrote it (a fork: an
auxiliary one too, such as Claude Code's session recap or prompt suggestion). Its own conversation is Claude Code's
X-Claude-Code-Session-Id with x-claude-code-request-class main or compaction, or the same x-claude-code-agent-id, so F2
needs CLAUDE_CODE_GATEWAY_HINT_HEADERS=1. Any other auxiliary request (class auxiliary) never takes it. A slot whose
history a subagent (an agent id) or an auxiliary request wrote is not protected: they never come back. These rules come
before the 64-token one, and a request no idle slot admits waits in the queue: 429 when the queue is full (the slot's
own conversation is still admitted), the deadline as before. When every slot is idle and protected, a request of a
session that one of them belongs to takes that one (it would otherwise wait on another session), unless it is auxiliary.
S must stay below --queue-deadline, which stays at most 1,800 s (Claude Code's first-byte clamp); a queued request has
no response headers, and Claude Code 2.1.325 drops it after about 355 s and sends it again. --side-window W: a
subagent's request (x-claude-code-agent-id, any class but compaction) gets W as its context window and beyond it the 400
"prompt is too long: N tokens > M maximum", so Claude Code compacts the subagent (below --max-context this needs the
class header: without it a subagent's compaction is refused too). --floor-gb G: while MemAvailable (/proc/meminfo of
rank 0's host, where the front runs) is below G x 1e9 bytes, the engine's floor unit, new requests get 529
overloaded_error (the OpenAI paths 503) with Retry-After: 5, never a length error; a queued request is checked again
right before its begin. With these flags /metrics adds mirage:slots_protected and the rejection reasons side_window and
memory_floor.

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

Anthropic Messages API (Claude Code; the DeepSeek service's semantics where they apply): POST /v1/messages, non-stream
and streamed, and /v1/messages/count_tokens; the key from x-api-key or Authorization: Bearer (constant time). A request
becomes the chat body chat_prompt renders (anthropic_request: system text joined, Claude Code's per-request attribution
block dropped, cache_control ignored; tool_result -> tool messages, tool_use -> tool_calls with input objects, thinking
-> reasoning_content; a system-role message, Claude Code's environment and reminders, -> a user message wrapped in
<system-reminder> tags, as the DeepSeek service; documents and unknown blocks as placeholder text) and then takes the
chat path: budget, decoding, the EngineDriver, the glm45 and glm47 parsers (MessageBuilder: thinking, text and tool_use
blocks; a call's input as one input_json_delta of strict JSON once the parser has finished the call). Images degrade
instead of failing (Claude Code resends the whole history every turn: a refused image would fail every later request):
the newest --max-images ones that fit MEDIA_ROWS render as images, every other one (no media capability, a url source,
undecodable, over the byte / pixel caps, older) as '[Unsupported image]' (the DeepSeek service's text), the same in
count_tokens; /v1/chat/completions still refuses such images (400). thinking enabled / adaptive renders
enable_thinking true and returns the reasoning as thinking blocks; disabled, or absent (--messages-thinking off),
renders it false and drops any reasoning. stop_reason: stop_sequence, max_tokens, tool_use, end_turn; usage:
input_tokens + cache_read_input_tokens (the engine's reused prefix) = the prompt's tokens. A stream sends message_start
at admission, the blocks, message_delta (the stop and the exact usage) and message_stop; a ping after 5 s without a
frame, an empty delta after 60 s without any other event (Claude Code's watchdogs), an error event when the request
fails mid-stream. A non-stream request whose client goes away is cancelled (its client is checked every
DISCONNECT_POLL seconds, also while tokens flow). Errors are Anthropic's: 400 (a prompt over
the window: "prompt is too long: N tokens > M maximum"), 401, 404 (--strict-model), 429 rate_limit_error (the queue is
full, Retry-After: 5), 529 overloaded_error (no engine, the queue deadline), 500. Any model name is served.

  glm_front.py --model /model --engine-port 18999 --port 18971 --served-model-name NAME [--api-key-file F]
               [--sampling-defaults greedy|model] [--strict-sampling] [--strict-model] [--messages-thinking off|on]
               [--max-image-tokens N] [--max-images N] [--media-oracle-dir DIR]
               [--protect-tokens N --protect-idle S --protect-share F] [--side-window W] [--floor-gb G]
               (+ the flags of glm_front.args beside this file, when there is one)

glm_front.args (opt-in, ARGS_FILE): flags a deploy turns on without recreating the container whose command line
passes the others. When a file of that name sits beside this file, main() reads it once at start-up, logs its path,
sha256[:16] and tokens ("[front] glm_front.args: ..."), and appends its whitespace-separated tokens to the command line
before parsing. Each flag must be one of the flags above by its full name (--name VALUE or --name=VALUE; no
abbreviation, no -h / --help), named once, and not already on the command line (the file adds flags and never
overrides the container's); anything else, or a file that cannot be read as UTF-8, is refused at start-up with the
usage error (exit 2). Without the file the command line is parsed exactly as before.
"""
import argparse
import asyncio
import collections
import hashlib
import hmac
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


def rollback_points(points, keep, end, *, media=False):
    """Keep a replay point before the turn tip for long text append/edit pairs.

    The engine already checkpoints end - 1. Appending to a message can
    retokenize the last word just before that checkpoint. Use an existing
    16-row span or command boundary without splitting a media sequence.
    """
    pts = sorted({p for p in points if keep <= p < end})[:16]
    tip = end - 1
    if media or len(pts) >= 16 or tip - keep < 1024:
        return pts
    chunk = keep + (tip - keep - 1) // PREFILL_TOKENS * PREFILL_TOKENS
    previous = max((p for p in pts if p < tip), default=keep)
    if tip - previous < 1024:
        return pts
    start = max(chunk, previous)
    aligned = tip - (tip - start) % 16
    point = aligned if start < aligned < tip else start
    if point > keep and point not in pts:
        pts.append(point)
        pts.sort()
    return pts


def openai_usage(prompt_len, reused, generated):
    return {"prompt_tokens": prompt_len, "completion_tokens": generated, "total_tokens": prompt_len + generated,
            "prompt_tokens_details": {"cached_tokens": reused}}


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
        common prefix (the slot no longer holds it: from the start). Returns the request ID, prompt, kept prefix and
        rollback points of the accepted begin, including any retry after eviction. points: prompt positions other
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
            pts = rollback_points(points, keep, len(prompt), media=bool(media))
            if pts:
                doc["rollback_points"] = pts
            self.send(doc)
            ev = self.recv()
            if ev.get("event") == "accepted":
                return rid, prompt, keep, pts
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
        rid, prompt, _, _ = self.open(self.fill(prompt, media), self.history, max_new, eos, points, sampling, media)
        out, done = [], None
        while done is None:
            tokens, done, _ = self.step(rid, None if cancelled.is_set() else PREFILL_TOKENS, on_token)
            out += tokens
        pos = done.get("position")
        self.history = (prompt + out)[:pos] if isinstance(pos, int) else []
        return out, done.get("stop", "eos"), done.get("reused", 0), done.get("forward_steps", 0), done.get("sampling")


PREFILL_TOKENS = 4096   # an advance's max_input_tokens while its prompt is pending
DECODE_TOKENS = 16      # a decode advance's (D3 serves min(max_output_tokens, max_input_tokens) tokens per advance)
MIN_REUSE = 64          # the shortest common prefix with a slot's history that chooses the slot
# Raising the image count for small screenshots must not multiply the old worst-case payload (16 x 8000
# BF16 vision rows at 8192 bytes each on GLM FP8). Never rescale an older image as a function of later turns.
MEDIA_ROWS = 16 * glm_media.MAX_TOKENS
MAILBOX_EVENTS = 16384  # undelivered tokens a request may hold: past that it is cancelled (its client is not reading)
DISCONNECT_POLL = 1.0   # seconds between checks of a queued request's client
BLOCKED_POLL = 1.0      # F2: seconds between the driver's re-checks while queued requests wait for a protected slot
CLOCK = time.monotonic  # F2's clock, for when a slot went idle (tests substitute a simulated one); the queue deadline
                        # and the queue wait keep real time
MEMINFO = "/proc/meminfo"  # the floor guard's MemAvailable: rank 0's host, where the front runs (tests substitute)
ARGS_FILE = "glm_front.args"  # beside this file: flags main() appends to the command line (args_file)
Protect = collections.namedtuple("Protect", "tokens idle share")  # F2's flags --protect-tokens, -idle, -share


def mem_available(path=None):
    """MemAvailable of this host in bytes, or None without such a file or line (the DeepSeek service's
    mem_available)."""
    try:
        with open(path or MEMINFO) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


class Hints:
    """Claude Code's routing headers on a /v1/messages request (F2). Claude Code 2.1 sends X-Claude-Code-Session-Id on
    every request of a session, its subagents' and side queries' too. It sends x-claude-code-agent-id on a subagent's
    requests whatever the hint setting, and x-claude-code-request-class (main, subagent, workflow, compaction,
    auxiliary, side_reply) only with CLAUDE_CODE_GATEWAY_HINT_HEADERS=1."""

    def __init__(self, session=None, agent=None, klass=None):
        self.session, self.agent, self.klass = session, agent, klass

    @classmethod
    def of(cls, headers):
        def get(name):
            v = headers.get(name)
            return v.strip() if isinstance(v, str) and v.strip() else None
        klass = get("x-claude-code-request-class")
        return cls(get("x-claude-code-session-id"), get("x-claude-code-agent-id"), klass.lower() if klass else None)

    @property
    def identity(self):
        """The conversation the request belongs to, or None. A subagent's is its agent id within its session. A
        session's main conversation is known only from the class header, because without it a side query carries the
        same session id and no agent id."""
        if self.agent:
            return ("agent", self.session, self.agent)
        if self.session and self.klass in ("main", "compaction"):
            return ("main", self.session)
        return None

    @property
    def auxiliary(self):  # F2 rule 3: never takes a protected slot
        return self.klass == "auxiliary"

    @property
    def side(self):  # F2 rule 2: gets the side window (a subagent's request that is not its compaction)
        return self.agent is not None and self.klass != "compaction"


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

    def __init__(self, loop, prompt, max_new, eos, points=(), sampling=None, media=None, hints=None):
        self.loop, self.prompt, self.max_new, self.eos = loop, prompt, max_new, eos
        self.points, self.sampling, self.media = points, sampling, media
        self.t_submit, self.t_queued = time.time(), time.monotonic()
        self.events = collections.deque()
        self.ready = asyncio.Event()
        self.cancelled = self.overflow = False
        self.wake_driver = None
        self.reused = 0  # the engine's done.reused (prefix tokens not recomputed), set by report() before the terminal
        self.hints = hints  # F2: Claude Code's routing headers (Hints; None on the OpenAI paths)
        self.identity = hints.identity if hints is not None else None
        self.auxiliary = hints is not None and hints.auxiliary
        self.session = hints.session if hints is not None else None
        self.transient = hints is not None and (hints.agent is not None or hints.auxiliary)  # never comes back
        self.counted = False  # F2: counted among its session's queued or live requests (EngineDriver.hold)
        self.prefixes = {}  # F2, while queued: slot index -> (slot version, uploads known, common prefix)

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
    None), when it was last used. F2 keeps six more fields, only while protection is on:
    - idle_at: when the slot went idle (CLOCK);
    - base: the length of the prompt that wrote it, within its history (the rest is generated output, which the client
      re-renders on its next turn);
    - owners: the identities whose conversation the history extends;
    - durable: a writer of the history was neither a subagent's request nor an auxiliary one, so its conversation comes
      back (only such a slot is protected);
    - sessions: those writers' session ids, whose queued and live requests hold the protection;
    - version: a counter that changes with the history.
    Through a begin that keeps --protect-share of the slot's base (a fork), owners, durable and sessions carry over."""

    def __init__(self, index):
        self.index, self.history, self.cursor, self.last_use = index, [], None, 0
        self.idle_at, self.base, self.owners, self.version = 0.0, 0, set(), 0
        self.durable, self.sessions = False, set()


class Cursor:
    """A live request on a slot: its ID, the prompt as begun (identity tokens filled), the tokens emitted so far; it is
    prefilling until its prompt is consumed (again after a decode advance that emitted nothing: the engine replays)."""

    def __init__(self, job, slot, rid, prompt, seq, keep, points):
        self.job, self.slot, self.rid, self.prompt, self.seq = job, slot, rid, prompt, seq
        self.keep, self.points = keep, points
        self.out, self.prefilling = [], True
        self.followup = False  # a warm continuation admitted between chunks of another slot's prefill
        self.extends = False  # F2: its begin kept >= --protect-share of the slot's base, so the slot's owners stay


class EngineDriver:
    """Roadmap #3 phase 1b: the one thread that talks to the engine. It connects (retrying, as the front always did),
    then multiplexes the requests' cursors over the engine's one connection (the cursor protocol, schema 3, unchanged:
    begin names the slot, advance / cancel the request).
    - Admission (submit): live requests <= min(S, max_running), S the engine's slots (capabilities.max_active; 1
      without it: one request at a time, as before; the driver uses slots 0 .. live - 1), plus --max-queue waiting
      ones; beyond that submit answers "full" (HTTP 429, Retry-After 5): with glm_engine --slots 2 at 2 running + 16
      queued = 18. A request that waits --queue-deadline seconds for a slot ends with 503.
    - A queued request starts when a slot is free and no other prefill is running, except for a warm continuation
      that fits one input chunk on another idle slot (warm_followup). Its images are uploaded (media_put,
      over this connection, nothing else sent before its begin), then the slot is chosen by the prompt with identity
      tokens: among idle slots the longest common prefix with a slot's history if >= MIN_REUSE tokens, otherwise an
      empty slot, then the shortest history, then the least recently used. The begin keeps the full common prefix
      with that slot's history (the engine rejects a stale one: then from the start). No fork (phase 2).
    - Each turn advances one cursor: a pending cancel first (no model work; frees the slot), then the oldest prefill
      with the prefill budget (PREFILL_TOKENS). Between chunks a warm continuation gets up to two advances, only
      one of which can prefill. After prefill, decode round-robin over the live cursors, one advance each per round with
      {max_input_tokens, max_output_tokens} = DECODE_TOKENS (the D3 budget), so the engine's joint verify pairs the
      slots' decode steps. Round-robin is per request, not per session: grouping would give two cursors of one group
      one turn between them and break the pairing.
    - F2 (protect: a Protect, None when off). An idle slot is protected (protected()) while its history exceeds
      protect.tokens, a writer of it was not transient (SlotMirror.durable) and it has been idle less than
      protect.idle seconds (CLOCK). Its idle time counts from when it went idle or when the last queued or live request
      of one of its sessions ended, whichever is later, and stands still while one is queued or live (hold / unhold).
      may_take() decides whether a queued request may take it: one whose identity is among the slot's owners, unless
      it is auxiliary (rule 3), or one whose prompt shares protect.share of the slot's base (rule 1; an auxiliary fork
      too). admissible() gives the idle slots a request may take: may_take's, else, when every slot is idle and none
      admits it, those of its own session (the own-session rule; never for an auxiliary request). next_job admits the
      oldest queued request with an admissible slot, so a later one may pass one that must wait. choose applies its
      rules over the admissible slots, then prefers the job's own protected slot to an empty one (its conversation
      moved on, so what the slot holds is stale). While requests wait so, the driver re-checks every BLOCKED_POLL
      seconds. A request whose identity owns an idle protected slot is queued beyond --max-queue (owner_waits).
    - The floor guard (floor: a function -> the refusal's message while memory is below the floor, else None; None
      when off) is checked again right before a begin: a request that waited in the queue gets 503 with Retry-After 5.
    - Each slot's history is mirrored from its done event's position and the tokens sent and emitted.
    - A request's refusal (begin, image, a terminal rejection) fails that request only. Any other failure (the
      connection closed or desynchronised, a bug here) fails every live and queued request with 503 and the driver
      stays down (ready() false: /healthz 503).
    - With no request the driver sends nothing (the engine's rank 0 waits in its socket read and heartbeats); it
      watches the connection meanwhile, so an engine that went away turns /healthz 503 at once."""

    def __init__(self, port, max_queue=16, queue_deadline=900.0, report=None, tries=1800, max_running=8, protect=None,
                 floor=None, prefill_duty=1.0):
        self.port, self.max_queue, self.deadline, self.report, self.tries = port, max_queue, queue_deadline, report, tries
        self.max_running, self.advertised = max_running, 0
        self.protect = protect  # F2 (a Protect), None: off
        self.floor = floor  # the floor guard at the begin (a function), None: off
        # F2, under the lock: per session id, its queued and live requests, when it last got one with none before
        # (CLOCK), when its last one ended
        self.live, self.since, self.quiet = {}, {}, {}
        self.client, self.slots, self.dead = None, [], None
        self.lock = threading.Lock()  # pending, busy, admitting, dead, counts: shared with the HTTP side
        self.pending = collections.deque()  # jobs waiting for a slot, oldest first
        self.busy = 0  # slots taken: live cursors and a begin in progress
        self.admitting = None  # the job being begun
        self.order = []  # live cursors in round-robin order (this thread only)
        self.seq = self.tick = 0
        self.followup_turns = 0
        self.prefill_duty = prefill_duty
        self.decode_credit = 0.0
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
            if self.busy + self.queued() >= len(self.slots) + self.max_queue and not self.owner_waits(job):
                self.counts["queue_full"] += 1
                return "full"
            job.wake_driver = self.wake
            self.pending.append(job)
            self.hold(job)
        self.wake()
        return "queued"

    def owner_waits(self, job):
        """F2, under the lock: job's identity owns an idle protected slot (rule 1), so the slot takes it at once and the
        queue bound does not apply to it (requests that protection blocks may fill the queue)."""
        if self.protect is None or job.identity is None or job.auxiliary:
            return False
        now = CLOCK()
        return any(s.cursor is None and job.identity in s.owners and self.protected(s, now) for s in self.slots)

    def hold(self, job):
        """F2, under the lock: a queued job of a session counts among its queued and live requests until unhold."""
        if self.protect is None or job.session is None or job.counted:
            return
        job.counted = True
        n = self.live.get(job.session, 0)
        if n == 0:
            self.since[job.session] = CLOCK()
        self.live[job.session] = n + 1

    def unhold(self, job):
        """F2, under the lock: job left the queue or its slot; its session's last one marks when the session went
        quiet. Sessions quiet longer than --protect-idle are forgotten."""
        if not job.counted:
            return
        job.counted = False
        x = job.session
        if self.live[x] > 1:
            self.live[x] -= 1
            return
        del self.live[x]
        del self.since[x]
        now = CLOCK()
        self.quiet[x] = now
        for k in [k for k, t in self.quiet.items() if now - t >= self.protect.idle and k not in self.live]:
            del self.quiet[k]

    def snapshot(self):
        """The driver's gauges and counters for /metrics."""
        with self.lock:
            c = self.client
            d = dict(self.counts, slots=len(self.slots), busy=self.busy, queued=self.queued(),
                     uploads=getattr(c, "uploads", 0), upload_hits=getattr(c, "upload_hits", 0))
            if self.protect is not None:  # the slots read beside the driver thread: a gauge, at worst a moment stale
                now = CLOCK()
                d["protected"] = sum(1 for s in list(self.slots) if self.protected(s, now))
        return d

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
        if self.protect is not None:
            print("[front] F2: idle histories over %d tokens protected for %g s (share %g)" % tuple(self.protect),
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
        """Drop expired jobs and choose the oldest eligible one. Only warm follow-ups may interrupt a prefill."""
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
            for j in expired + dropped:
                self.unhold(j)
            if self.pending and self.busy < len(self.slots):
                if any(c.prefilling for c in self.order):
                    job = self.warm_followup()
                else:
                    job = self.pending[0] if self.protect is None else self.placeable()
                if job is not None:
                    self.pending.remove(job)
                    self.admitting = job
                    self.busy += 1
                    self.counts["queue_wait_s"] += now - job.t_queued
                    self.counts["queue_waits"] += 1
        for j in expired:
            j.put(("error", "no engine slot became free within %g s" % self.deadline, 503))
        for j in dropped:
            j.put(("error", "cancelled while queued", 499))
        return job

    def choose(self, prompt, job=None):
        idle = [s for s in self.slots if s.cursor is None]
        if self.protect is None:
            reuse, best = max(((common_prefix(s.history, prompt, len(prompt) - 1), s.last_use, -s.index), s)
                              for s in idle)
            if reuse[0] >= MIN_REUSE:
                return best
            return min(idle, key=lambda s: (len(s.history), s.last_use, s.index))
        # F2: the same rules over the idle slots the job may take (rule 1 before the >= MIN_REUSE rule); then, before
        # an empty slot, a protected slot of the job's own identity, whose history its conversation no longer extends
        now = CLOCK()
        reuse = {s.index: common_prefix(s.history, prompt, len(prompt) - 1) for s in idle}
        ok = self.admissible(job, now, lambda s: reuse[s.index])
        if not ok:
            return None
        best = max(ok, key=lambda s: (reuse[s.index], s.last_use, -s.index))
        if reuse[best.index] >= MIN_REUSE:
            return best
        own = [s for s in ok if job.identity is not None and job.identity in s.owners and self.protected(s, now)]
        if own:
            return own[0]
        return min(ok, key=lambda s: (len(s.history), s.last_use, s.index))

    def protected(self, s, now):
        """F2 (under the lock, or beside it for the gauge): slot s is idle, its history exceeds --protect-tokens and is
        durable, and it has been idle less than --protect-idle. The idle time starts when the slot went idle or, if
        later, when the last queued or live request of one of its sessions ended; it stands still while one is queued
        or live, so a slot that had expired before that stays expired."""
        p = self.protect
        if p is None or s.cursor is not None or len(s.history) <= p.tokens or not s.durable:
            return False
        start = max([s.idle_at] + [self.quiet.get(x, s.idle_at) for x in s.sessions])
        for x in s.sessions:
            since = self.since.get(x)
            if since is not None and since - start < p.idle:
                return True
        return now - start < p.idle

    def may_take(self, job, s, now, prefix):
        """F2: whether job may take idle slot s (prefix(): the common prefix of its prompt with s's history). An
        unprotected slot: yes. A protected one: for one whose identity is among the slot's owners, except an auxiliary
        request (rule 3), or for one whose prompt shares --protect-share of the prompt that wrote the slot (rule 1),
        an auxiliary fork of the conversation too: it appends to the history instead of prefilling it elsewhere."""
        if not self.protected(s, now):
            return True
        if not job.auxiliary and job.identity is not None and job.identity in s.owners:
            return True
        return prefix() >= self.protect.share * s.base

    def admissible(self, job, now, prefix):
        """F2: the idle slots job may take (prefix(s): its prompt's common prefix with slot s's history): those
        may_take admits; else, when every slot is idle (none will free up) and protected, the ones of the job's own
        session (the own-session rule: its main conversation waits on it, and waiting would end only with another
        conversation's protection), unless the job is auxiliary (rule 3). Among those, the ones its main identity
        does not own come first (a stale history of the session before the main's own)."""
        idle = [s for s in self.slots if s.cursor is None]
        ok = [s for s in idle if self.may_take(job, s, now, lambda s=s: prefix(s))]
        if ok or job.auxiliary or job.session is None or len(idle) < len(self.slots):
            return ok
        own = [s for s in idle if job.session in s.sessions]
        return [s for s in own if ("main", job.session) not in s.owners] or own

    def probe(self, job):
        """A queued job's prompt as its begin will fill it, without uploading anything: an image this connection has
        not uploaded ends it there (no slot history holds that image's identity tokens, so the common prefix with any
        slot is the same as with the filled prompt)."""
        if not job.media:
            return job.prompt
        spans, items = job.media
        bases = []
        for (start, _), item in zip(spans, items):
            base = self.client.media_bases.get(item.key)
            if base is None:
                return glm_media.fill_identity(job.prompt[:start], spans[:len(bases)], bases)
            bases.append(base)
        return glm_media.fill_identity(job.prompt, spans, bases)

    def prefix_of(self, job, s):
        """The common prefix of a queued job's probe with slot s's history, cached per slot version and per upload
        count (the probe grows only with this connection's uploads)."""
        known = len(self.client.media_bases) if job.media else 0
        hit = job.prefixes.get(s.index)
        if hit is not None and hit[0] == s.version and hit[1] == known:
            return hit[2]
        n = common_prefix(s.history, self.probe(job), len(job.prompt) - 1)
        job.prefixes[s.index] = (s.version, known, n)
        return n

    def placeable(self):
        """F2, under the lock: the oldest queued job that an idle slot admits (may_take), else None. With an
        unprotected idle slot, the oldest job."""
        now = CLOCK()
        idle = [s for s in self.slots if s.cursor is None]
        if any(not self.protected(s, now) for s in idle):
            return self.pending[0]
        for j in self.pending:
            if self.admissible(j, now, lambda s, j=j: self.prefix_of(j, s)):
                return j
        return None

    def warm_followup(self):
        """Only continue from the last prompt or later. A rollback before its turn snapshot may replay far more
        than the prompt delta. Probe without uploading queued images or taking a protected slot."""
        if not self.followup_turns or any(c.followup for c in self.order):
            return None
        now = CLOCK()
        for job in self.pending:
            idle = [s for s in self.slots if s.cursor is None] if self.protect is None else self.admissible(
                job, now, lambda s: self.prefix_of(job, s))
            if not idle:
                continue
            keep, _, _, slot = max((self.prefix_of(job, s), s.last_use, -s.index, s) for s in idle)
            if keep >= max(MIN_REUSE, slot.base - 1) and len(job.prompt) - keep <= PREFILL_TOKENS:
                return job
        return None

    def admit(self, job):
        c = self.client
        why = self.floor() if self.floor is not None else None  # the floor guard again: it may have waited
        if why is not None:
            with self.lock:
                self.busy -= 1
                self.admitting = None
                self.unhold(job)
            job.put(("error", why, 503, {"Retry-After": "5"}))
            return
        try:
            prompt = c.fill(job.prompt, job.media)  # its uploads, right before its begin
            slot = self.choose(prompt, job)
            if slot is None:  # F2: no slot it may take (next_job checked the same rules on the same prefixes)
                raise RuntimeError("no engine slot admits the request")
            extends = self.protect is not None and \
                common_prefix(slot.history, prompt, len(prompt) - 1) >= self.protect.share * slot.base
            rid, prompt, keep, points = c.open(prompt, slot.history, job.max_new, job.eos, job.points, job.sampling,
                                               job.media, slot.index)
        except (RuntimeError, glm_media.MediaError) as ex:  # the engine refused the request or one of its images
            with self.lock:
                self.busy -= 1
                self.admitting = None
                self.unhold(job)
            job.put(("error", str(ex), 500))
            return
        self.seq += 1
        cur = Cursor(job, slot, rid, prompt, self.seq, keep, points)
        cur.followup = any(c.prefilling for c in self.order)
        cur.extends = extends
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
            if self.followup_turns:
                for c in self.order:
                    if c.followup:
                        self.followup_turns -= 1
                        return c, PREFILL_TOKENS if c.prefilling else self.decode_tokens
            # Charge advances, never wall time. When another slot is already
            # decoding, allow it a bounded turn between full prefill chunks.
            # A lone reader keeps the original grouped-MoE chunk size.
            if self.prefill_duty < 1 and len(pre) < len(self.order):
                if self.decode_credit >= self.prefill_duty:
                    c = next(c for c in self.order if not c.prefilling)
                    self.order.remove(c)
                    self.order.append(c)
                    self.decode_credit -= self.prefill_duty
                    return c, self.decode_tokens
                self.decode_credit += 1 - self.prefill_duty
            else:
                self.decode_credit = 0.0
            return min(pre, key=lambda c: c.seq), PREFILL_TOKENS
        self.decode_credit = 0.0
        self.followup_turns = 0
        for c in self.order:
            c.followup = False
        c = self.order.pop(0)
        self.order.append(c)
        return c, self.decode_tokens

    def release(self, c, history):
        c.slot.history = history
        c.slot.cursor = None
        self.tick += 1
        c.slot.last_use = self.tick
        c.slot.version += 1
        c.slot.base = min(len(c.prompt), len(history))
        self.followup_turns = 0
        if self.protect is not None:  # F2's view of the slot (new sets: the gauge reads them beside this thread)
            s, j = c.slot, c.job
            mine = {j.identity} if j.identity is not None else set()
            kept = {j.session} if j.session is not None and not j.transient else set()
            s.idle_at = CLOCK()
            if not history:
                s.owners, s.durable, s.sessions = set(), False, set()
            elif c.extends:
                s.owners, s.durable, s.sessions = s.owners | mine, s.durable or not j.transient, s.sessions | kept
            else:
                s.owners, s.durable, s.sessions = mine, not j.transient, kept
        self.order.remove(c)
        with self.lock:
            self.busy -= 1
            self.unhold(c.job)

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
        if c.prefilling:
            # An underestimated replay joins the ordinary prefill queue permanently. The older cursor
            # can grant fresh turns on its next chunk, but this replay must not take them again.
            self.followup_turns = 0 if c.followup else 2
            c.followup = False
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
        wait = BLOCKED_POLL if self.protect is not None and self.pending else None  # F2: requests wait for a slot
        r, _, _ = select.select([sock, self.wake_r], [], [], wait)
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
            for j in jobs:
                self.unhold(j)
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
    if not 0.5 <= v <= 1.0:
        raise argparse.ArgumentTypeError("prefill duty must be in [0.5, 1]")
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


def _share(v):
    v = float(v)
    if not 0.0 < v <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return v


def _positive(v):
    v = float(v)
    if not v > 0:
        raise argparse.ArgumentTypeError("must be > 0")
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
                    help="share of advances for prefill when another slot decodes. 1.0 (default) keeps prefill "
                         "priority, 0.5 alternates one prefill chunk with one decode turn")
    ap.add_argument("--protect-tokens", type=_running, default=None,
                    help="F2 (default off): an idle slot whose history exceeds this many tokens is protected for "
                         "--protect-idle seconds. Only its own conversation (Claude Code's session id with request "
                         "class main or compaction, or its agent id) or a prompt sharing --protect-share of it takes "
                         "it (an auxiliary request only by that share: a fork). A slot written by a subagent or an "
                         "auxiliary request is not protected. A request no idle slot admits waits in the queue. The "
                         "identities need CLAUDE_CODE_GATEWAY_HINT_HEADERS=1: without the class header the main "
                         "conversation keeps its slot only by the share (a turn that rewinds below it goes elsewhere "
                         "or waits). Needs --protect-idle and --protect-share; production: 65536")
    ap.add_argument("--protect-idle", type=_positive, default=None,
                    help="F2: seconds a protected slot stays protected after its last request and the last queued or "
                         "live request of its session; must stay below --queue-deadline, which then stays <= 1800 s "
                         "(Claude Code's first-byte clamp). A request that protection blocks waits until that "
                         "protection ends (it lasts while the protecting session has requests queued or live) or the "
                         "deadline, plus the rest of any busy slot's turn ahead of it; it has no response headers "
                         "meanwhile, and Claude Code 2.1.325 drops such a request after about 355 s and sends it "
                         "again (whatever its timeout settings), so longer waits cost a resend; production: 600 "
                         "(S-F2's idle gap is 330 s)")
    ap.add_argument("--protect-share", type=_share, default=None,
                    help="F2: the share of the prompt that wrote a protected slot that another request's common prefix "
                         "must cover to take it (the slot's generated output is not counted: the client re-renders "
                         "it); production: 0.95, S-F2's reuse bar")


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
    a match; push -> (text to emit, matched). matched: the stop string that matched (the earliest; of the stops that
    match there, the shortest: it completed first), else None."""

    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.matched = None

    def push(self, delta):
        self.buf += delta
        if not self.stops:
            out, self.buf = self.buf, ""
            return out, False
        hits = [(i, len(s), s) for s, i in ((s, self.buf.find(s)) for s in self.stops) if i >= 0]
        if hits:
            i, _, self.matched = min(hits)
            out, self.buf = self.buf[:i], ""
            return out, True
        cut = max(0, len(self.buf) - self.hold)
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out, False

    def flush(self):
        out, self.buf = self.buf, ""
        return out


# ---------------------------------------------------------------------------------------------- the Messages API
MESSAGES_PING_S = 5.0       # a ping after this long without any frame (Claude Code drops a started stream after ~20 s)
MESSAGES_PROGRESS_S = 60.0  # an empty delta (no block open: a no-op message_delta) after this long without any other
                            # event (Claude Code's stream watchdog ignores pings, retries after ~10 minutes)
MESSAGES_IDLE_S = 1.0       # how often a stream wakes while no token arrives (generate_text idle)
MESSAGES_MAX_TOKENS = 8192  # max_tokens when a request omits it (the DeepSeek service's default)
BILLING_HEADER = "x-anthropic-billing-header"  # Claude Code's per-request attribution system block: dropped
UNSUPPORTED_DOCUMENT = "[Unsupported Document]"  # what a document block becomes (the DeepSeek service's text)
UNSUPPORTED_IMAGE = "[Unsupported image]"  # an image rendered as text (the DeepSeek service's UNSUPPORTED_IMAGE)
REMINDER_OPEN, REMINDER_CLOSE = "<system-reminder>\n", "\n</system-reminder>"  # a system-role message's user form
ANTHROPIC_ERRORS = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                    404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error", 500: "api_error",
                    529: "overloaded_error"}


class AnthropicError(Exception):
    """A Messages API error: HTTP status, Anthropic error type, message, response headers (Retry-After)."""

    def __init__(self, status, message, kind=None, headers=None):
        super().__init__(message)
        self.status, self.message, self.headers = status, message, dict(headers or {})
        self.kind = kind or ANTHROPIC_ERRORS.get(status, "api_error" if status >= 500 else "invalid_request_error")

    def body(self):
        return {"type": "error", "error": {"type": self.kind, "message": self.message}}


def anthropic_error_of(status, detail, headers=None):
    """A shared helper's HTTP error (or an EngineError's status) as a Messages API error: the same status, except 503
    (no engine, the queue deadline, the engine gone) -> 529 overloaded_error with Retry-After: 5; 429 (every slot and
    the queue taken) stays 429 rate_limit_error with its Retry-After: 5. Claude Code retries both."""
    headers = dict(headers or {})
    if status == 503:
        status = 529
        headers.setdefault("Retry-After", "5")
    return AnthropicError(status, str(detail), headers=headers)


def _bad(message):
    return AnthropicError(400, message)


def _a_text(block, where):
    t = block.get("text")
    if not isinstance(t, str):
        raise _bad("%s.text must be a string" % where)
    return t


def _a_image(block, where):
    """An image block -> the chat endpoint's image part. base64: its data URL; url: the URL as given, which the
    front then refuses unless it is a data: URL, exactly as on /v1/chat/completions."""
    src = block.get("source")
    if not isinstance(src, dict):
        raise _bad("%s.source must be an object" % where)
    kind = src.get("type")
    if kind == "base64":
        media_type, data = src.get("media_type"), src.get("data")
        if not isinstance(media_type, str) or not isinstance(data, str):
            raise _bad("%s.source: media_type and data must be strings" % where)
        url = "data:%s;base64,%s" % (media_type, data)
    elif kind == "url":
        url = src.get("url")
        if not isinstance(url, str) or not url:
            raise _bad("%s.source.url must be a non-empty string" % where)
    else:
        raise _bad("%s.source.type %r is not supported (base64 or url)" % (where, kind))
    return {"type": "image_url", "image_url": {"url": url}}


class _Images:
    """A Messages request's image blocks in document order, as anthropic_request converts them: each one's URL is
    recorded (urls); it renders as its image part when keep is None or holds its ordinal, else as UNSUPPORTED_IMAGE
    text (anthropic_prompt decides which)."""

    def __init__(self, keep=None):
        self.keep, self.urls = keep, []

    def part(self, part):
        k = len(self.urls)
        self.urls.append(part["image_url"]["url"])
        return part if self.keep is None or k in self.keep else {"type": "text", "text": UNSUPPORTED_IMAGE}


def _a_part(block, where, place, images):
    """A user-side block (of a user message or a tool result) -> a chat content part: text, an image (or its
    placeholder: images), a document as its placeholder text, a tool_reference as the tool's name, another type as
    '[Unsupported <type>]' (the DeepSeek service's rules); assistant-only blocks are refused."""
    if not isinstance(block, dict):
        raise _bad("%s must be an object" % where)
    kind = block.get("type")
    if kind == "text":
        return {"type": "text", "text": _a_text(block, where)}
    if kind == "image":
        return images.part(_a_image(block, where))
    if kind == "document":
        return {"type": "text", "text": UNSUPPORTED_DOCUMENT}
    if kind == "tool_reference":
        name = block.get("tool_name")
        return {"type": "text", "text": name if isinstance(name, str) else ""}
    if kind in ("tool_use", "tool_result", "thinking", "redacted_thinking", "server_tool_use",
                "web_search_tool_result"):
        raise _bad("%s: a %s block is not allowed in %s" % (where, kind, place))
    return {"type": "text", "text": "[Unsupported %s]" % kind}


def _a_content(parts):
    """A user message's content: one text part as its string, else the part list (the template renders the parts,
    as for a /v1/chat/completions request)."""
    if len(parts) == 1 and parts[0]["type"] == "text":
        return parts[0]["text"]
    return list(parts)


def _a_tool_result(block, where, move_images, images):
    """A tool_result block -> (its tool message, the images moved out of it). Content: a string, or blocks whose texts
    are joined with blank lines (an image rendered as its placeholder is text); with images it stays a part list
    (rendered in the tool message), or with move_images the images leave it (for a user message after the results).
    The result body need not describe failure. Preserve the explicit Messages error bit in the model input."""
    tool_id = block.get("tool_use_id")
    if not isinstance(tool_id, str):
        raise _bad("%s.tool_use_id must be a string" % where)
    c, moved = block.get("content"), []
    if c is None:
        content = ""
    elif isinstance(c, str):
        content = c
    elif isinstance(c, list):
        parts = [_a_part(b, "%s.content.%d" % (where, k), "a tool_result", images) for k, b in enumerate(c)]
        if move_images:
            moved = [p for p in parts if p["type"] != "text"]
            parts = [p for p in parts if p["type"] == "text"]
        content = "\n\n".join(p["text"] for p in parts) if all(p["type"] == "text" for p in parts) else parts
    else:
        raise _bad("%s.content must be a string or a list of blocks" % where)
    if block.get("is_error") is True:
        if isinstance(content, list):
            content = [{"type": "text", "text": "[ERROR] "}] + content
        elif not content.startswith("[ERROR]"):
            content = "[ERROR] " + content if content else "[ERROR]"
    return {"role": "tool", "tool_call_id": tool_id, "content": content}, moved


def _a_user(content, where, move_images, images):
    """A user turn -> chat messages in block order: each tool_result a tool message, each run of other blocks one
    user message (images moved out of tool results lead the user message after them)."""
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not content:
        raise _bad("%s.content must not be empty" % where)
    out, parts, moved = [], [], []
    for k, b in enumerate(content):
        w = "%s.content.%d" % (where, k)
        if isinstance(b, dict) and b.get("type") == "tool_result":
            if parts:
                out.append({"role": "user", "content": _a_content(parts)})
                parts = []
            msg, taken = _a_tool_result(b, w, move_images, images)
            out.append(msg)
            moved += taken
        else:
            parts += moved + [_a_part(b, w, "a user message", images)]
            moved = []
    parts += moved
    if parts:
        out.append({"role": "user", "content": _a_content(parts)})
    return out


def _a_system_turn(content, where, images):
    """A system-role message in messages (Claude Code sends its environment and reminders so) -> a user message,
    REMINDER_OPEN + its content + REMINDER_CLOSE (the DeepSeek recipe's rule), or None when it carries nothing (no
    text and no image: e.g. Claude Code's per-turn effort statement, content []). Never refused, whatever its shape: a
    400 here would fail every request of a Claude Code session. Its content: a string, or blocks: text, a
    tool_reference as the tool's name, a document as its placeholder, an image as in a user message (one that is not
    even well-formed: UNSUPPORTED_IMAGE), any other type '[Unsupported <type>]' (the DeepSeek service's
    normalize_text_blocks); joined with blank lines (the DeepSeek recipe's), so a string and the same text as one block
    render alike: Claude Code sends the block, with cache_control, while the message is the last one, and the string
    on later turns. cache_control, clear_at and output_config are ignored."""
    if isinstance(content, str):
        items = [content]
    elif isinstance(content, list):
        items = []
        for k, b in enumerate(content):
            if not isinstance(b, dict):
                continue
            kind = b.get("type")
            if kind == "text":
                if isinstance(b.get("text"), str):
                    items.append(b["text"])
            elif kind == "tool_reference":
                name = b.get("tool_name")
                items.append(name if isinstance(name, str) else "")
            elif kind == "document":
                items.append(UNSUPPORTED_DOCUMENT)
            elif kind == "image":
                try:
                    part = images.part(_a_image(b, "%s.content.%d" % (where, k)))
                except AnthropicError:
                    part = {"type": "text", "text": UNSUPPORTED_IMAGE}
                items.append(part["text"] if part["type"] == "text" else part)
            else:
                items.append("[Unsupported %s]" % kind)
    else:
        return None
    if all(isinstance(x, str) for x in items) and not "".join(items).strip():
        return None
    segments = [REMINDER_OPEN]
    for k, x in enumerate(items):
        segments += (["\n\n"] if k else []) + [x]
    parts = []
    for x in segments + [REMINDER_CLOSE]:
        if not isinstance(x, str):
            parts.append(x)
        elif parts and parts[-1]["type"] == "text":
            parts[-1] = {"type": "text", "text": parts[-1]["text"] + x}
        else:
            parts.append({"type": "text", "text": x})
    return {"role": "user", "content": _a_content(parts)}


def _a_assistant(content, where):
    """An assistant turn -> one chat message: its text blocks joined with blank lines (content; "" when there are
    none, so the template renders only the calls), its thinking the same way (reasoning_content; signatures are not
    checked), its tool_use blocks as tool_calls (arguments: the input object, the form the template iterates);
    redacted_thinking and server-tool blocks are dropped."""
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    texts, thinking, calls = [], [], []
    for k, b in enumerate(content):
        w = "%s.content.%d" % (where, k)
        if not isinstance(b, dict):
            raise _bad("%s must be an object" % w)
        kind = b.get("type")
        if kind == "text":
            texts.append(_a_text(b, w))
        elif kind == "thinking":
            t = b.get("thinking")
            if isinstance(t, str) and t:
                thinking.append(t)
        elif kind == "tool_use":
            name, args = b.get("name"), b.get("input", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                raise _bad("%s: a tool_use block needs a name and an input object" % w)
            calls.append({"id": str(b.get("id") or ""), "type": "function",
                          "function": {"name": name, "arguments": args}})
        elif kind in ("tool_result", "image", "document"):
            raise _bad("%s: a %s block is not allowed in an assistant message" % (w, kind))
    msg = {"role": "assistant", "content": "\n\n".join(texts)}
    if thinking:
        msg["reasoning_content"] = "\n\n".join(thinking)
    if calls:
        msg["tool_calls"] = calls
    return msg


def _a_system(system):
    """The system prompt: a string, or text blocks joined with blank lines (cache_control ignored; Claude Code's
    attribution block, which changes every request, dropped so prefix reuse starts at the first token)."""
    if system is None or isinstance(system, str):
        return system or None
    if not isinstance(system, list):
        raise _bad("system must be a string or a list of text blocks")
    texts = []
    for k, b in enumerate(system):
        if not isinstance(b, dict):
            raise _bad("system.%d must be an object" % k)
        if b.get("type") != "text":
            texts.append("[Unsupported %s]" % b.get("type"))
            continue
        t = _a_text(b, "system.%d" % k)
        if not t.startswith(BILLING_HEADER):
            texts.append(t)
    return "\n\n".join(texts) or None


def _a_tools(tools):
    """Client tools -> the chat endpoint's function tools, in the client's order: {name, description, parameters:
    input_schema}. Server and built-in tool types (web_search_*, ...) are dropped, as the DeepSeek service does."""
    if tools is None:
        return [], set()
    if not isinstance(tools, list):
        raise _bad("tools must be a list")
    out, dropped = [], set()
    for k, t in enumerate(tools):
        if not isinstance(t, dict):
            raise _bad("tools.%d must be an object" % k)
        if t.get("type") not in (None, "custom"):
            dropped.add(t.get("name"))
            continue
        name, schema = t.get("name"), t.get("input_schema")
        if not isinstance(name, str) or not name:
            raise _bad("tools.%d.name must be a non-empty string" % k)
        if not isinstance(schema, dict):
            raise _bad("tools.%d.input_schema must be an object" % k)
        fn = {"name": name}
        if isinstance(t.get("description"), str):
            fn["description"] = t["description"]
        fn["parameters"] = schema
        out.append({"type": "function", "function": fn})
    return out, dropped


def _a_tool_choice(choice, names, dropped):
    """auto -> "auto", any -> "required", tool -> that function, none -> "none" (tools neither rendered nor parsed).
    As on /v1/chat/completions nothing is grammar-constrained: "required" and a named tool only select what the
    template renders. A choice naming a dropped server tool falls back to auto (the DeepSeek service's rule)."""
    if choice is None:
        return "auto"
    if not isinstance(choice, dict):
        raise _bad("tool_choice must be an object")
    kind = choice.get("type")
    if kind in ("auto", "none"):
        return kind
    if kind == "any":
        return "required"
    if kind == "tool":
        name = choice.get("name")
        if name in names:
            return {"type": "function", "function": {"name": name}}
        if name in dropped:
            return "auto"
        raise _bad("tool_choice.name %r is not one of the tools" % (name,))
    raise _bad("tool_choice.type must be auto, any, tool or none")


def anthropic_request(body, default_thinking, move_tool_images=False, count=False, keep_images=None):
    """A Messages API request -> (the /v1/chat/completions body chat_prompt renders, options). Deterministic: the same
    history converts to the same chat messages on every turn, so a conversation's next prompt extends its last one.
    thinking: enabled / adaptive on, disabled off, absent default_thinking; it is the template's enable_thinking and
    decides whether reasoning is returned. keep_images: the ordinals (in document order) of the image blocks that
    render as images, every other one as UNSUPPORTED_IMAGE text (None: all of them as images). options: thinking,
    tool_images (a tool message carries image parts), images (every image block's URL, in document order),
    max_tokens, stops, sampling (the fields sampling_of reads), stream; count (count_tokens): those last four unread."""
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise _bad("messages: at least one message is required")
    out, images = [], _Images(keep_images)
    system = _a_system(body.get("system"))
    if system is not None:
        out.append({"role": "system", "content": system})
    for i, m in enumerate(msgs):
        where = "messages.%d" % i
        if not isinstance(m, dict):
            raise _bad("%s must be an object" % where)
        role, content = m.get("role"), m.get("content")
        if role == "system":  # Claude Code's context in the conversation (its environment, reminders)
            turn = _a_system_turn(content, where, images)
            if turn is not None:
                out.append(turn)
            continue
        if not isinstance(content, (str, list)):
            raise _bad("%s.content must be a string or a list of blocks" % where)
        if role == "user":
            out += _a_user(content, where, move_tool_images, images)
        elif role == "assistant":
            out.append(_a_assistant(content, where))
        else:
            raise _bad("%s.role must be 'user', 'assistant' or 'system'" % where)
    tools, dropped = _a_tools(body.get("tools"))
    choice = _a_tool_choice(body.get("tool_choice"), {t["function"]["name"] for t in tools}, dropped)
    th = body.get("thinking")
    kind = th.get("type") if isinstance(th, dict) else None
    output = body.get("output_config") or {}
    if not isinstance(output, dict):
        raise _bad("output_config must be an object")
    effort = output.get("effort")
    thinking = kind != "disabled" and (kind in ("enabled", "adaptive") or effort is not None or bool(default_thinking))
    chat = {"messages": out, "tools": tools or None, "tool_choice": choice,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if thinking and effort is not None:
        chat["chat_template_kwargs"]["reasoning_effort"] = effort
    if (body.get("tool_choice") or {}).get("disable_parallel_tool_use") is True:
        chat["parallel_tool_calls"] = False
    opts = {"thinking": thinking, "stream": bool(body.get("stream", False)),
            "parallel_tool_calls": chat.get("parallel_tool_calls", True),
            "tool_images": any(m["role"] == "tool" and isinstance(m["content"], list) for m in out),
            "images": images.urls}
    if count:
        return chat, opts
    mt = body.get("max_tokens")
    if isinstance(mt, float) and mt.is_integer():
        mt = int(mt)
    if mt is None:
        mt = MESSAGES_MAX_TOKENS
    elif isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
        raise _bad("max_tokens must be a positive integer")
    stops = body.get("stop_sequences")
    if stops is None:
        stops = []
    elif not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
        raise _bad("stop_sequences must be a list of strings")
    sampling = {k: body[k] for k in ("temperature", "top_p", "top_k", "seed") if body.get(k) is not None}
    opts.update(max_tokens=mt, stops=[s for s in stops if s], sampling=sampling)
    return chat, opts


def _finite(text):
    """json.loads' parse_float for strict JSON: a number that overflows to infinity is refused."""
    v = float(text)
    if v != v or v in (float("inf"), float("-inf")):
        raise ValueError("a number out of range")
    return v


def _no_constant(name):
    raise ValueError("%s is not JSON" % name)


def strict_object(text):
    """text as a JSON object under strict JSON, else None: no NaN / Infinity and no number that overflows to one
    (Python's json.loads takes them; Go's and Claude Code's parsers refuse them)."""
    try:
        value = json.loads(text, parse_constant=_no_constant, parse_float=_finite)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _jsonable(v):
    """A parsed tool argument as JSON can carry it (the glm47 parser's literal_eval fallback gives tuples, sets, bytes,
    non-string keys, non-finite floats): containers recursively, keys as JSON coerces them (a number, bool or None as
    its JSON text, anything else as its str()), every other value without a JSON form as its str()."""
    if isinstance(v, dict):
        return {k if isinstance(k, str) else json.dumps(k) if k is None or isinstance(k, (bool, int, float)) else
                str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else str(v)
    return str(v)


def tool_input(joined, calls, index):
    """A finished tool call's input as strict JSON text (the one input_json_delta; the block's input is its parse):
    the glm47 parser's streamed pieces, joined, when they make a strict JSON object (byte for byte the chat stream's
    arguments); else the parser's own parse of the call (calls: its prev_tool_call_arr, the arguments
    /v1/chat/completions returns without streaming). The streamed pieces pass object, array and boolean values through
    verbatim, so a Python literal (True, {'k': 1}), an empty or a bare value would make the whole input invalid JSON
    and every argument would be lost."""
    if strict_object(joined) is not None:
        return joined
    try:
        args = calls[index].get("arguments")
    except (IndexError, AttributeError, TypeError):
        args = None
    return json.dumps(_jsonable(args if isinstance(args, dict) else {}), ensure_ascii=False, allow_nan=False)


def parsed_tool_chunks(parser, text):
    """GLM47 consumes one complete call per parse, even when a chunk contains several."""
    while True:
        content, items = parser.parse_stream_chunk(text)
        yield content, items
        if not items or parser.detector.current_tool_id <= items[-1].tool_index:
            return
        text = ""  # consume the suffix the detector retained after the completed call


class SerialToolParser:
    """Hold parsed calls until the whole response satisfies the client's limit."""

    def __init__(self, parser):
        self.parser = parser
        self.detector = parser.detector
        self.held = []

    def has_tool_call(self, text):
        return self.parser.has_tool_call(text)

    def parse_non_stream(self, text):
        content, calls = self.parser.parse_non_stream(text)
        if len(calls) > 1:
            raise EngineError("multiple tool calls with parallel_tool_calls=false", 502)
        return content, calls

    def _hold(self, items):
        if any(item.tool_index != 0 for item in items):
            raise EngineError("multiple tool calls with parallel_tool_calls=false", 502)
        self.held.extend(items)

    def parse_stream_chunk(self, text):
        parts = []
        for content, items in parsed_tool_chunks(self.parser, text):
            self._hold(items)
            if content:
                parts.append(content)
        return "".join(parts), []

    def parse_stream_end(self):
        content, items = self.parser.parse_stream_end()
        self._hold(items)
        if self.held and self.detector.current_tool_id < 1:
            raise EngineError("incomplete serial tool response", 502)
        return content, self.held


def tool_parser(tools, parallel):
    if not tools:
        return None
    parser = FunctionCallParser(tools, "glm47")
    return parser if parallel else SerialToolParser(parser)


class MessageBuilder:
    """One Messages API response from the model's text deltas: the glm45 reasoning parser, then the glm47 tool-call
    parser, chained as on the chat stream, into content blocks: thinking (only when the request enabled it; else the
    reasoning is dropped), text, tool_use. feed(delta) and end() return the stream's events (dicts; "type" is the SSE
    event name); content holds the same blocks accumulated, the non-stream message, so a stream and its non-stream
    request agree. A text block opens at its first non-whitespace character (whitespace alone, e.g. between the
    reasoning and a tool call, is dropped); a tool name closes the open block and opens a tool_use block; its input is
    held until the parser has finished the call (its tool index passed), then sent as one input_json_delta of strict
    JSON (tool_input) and the block closed, so the joined input always parses (a call the output cut short, e.g. at
    max_tokens, keeps input {} and gets no delta); a thinking block closes with its signature (the message id; nothing
    verifies it)."""

    def __init__(self, signature, thinking, rparser, tparser):
        self.signature, self.thinking, self.rparser, self.tparser = signature, thinking, rparser, tparser
        self.content, self.kind, self.ws, self.calls = [], None, "", 0
        self.call, self.args = None, []  # the open tool_use block's tool index (the parser's) and its held input

    def _start(self, block):
        evs = self.close()
        self.content.append(dict(block))
        self.kind, self.ws = block["type"], ""
        return evs + [{"type": "content_block_start", "index": len(self.content) - 1, "content_block": block}]

    def _delta(self, delta):
        return {"type": "content_block_delta", "index": len(self.content) - 1, "delta": delta}

    def close(self):
        """Close the open block (if any)."""
        if self.kind is None:
            return []
        evs = []
        if self.kind == "thinking":
            self.content[-1]["signature"] = self.signature
            evs.append(self._delta({"type": "signature_delta", "signature": self.signature}))
        elif self.kind == "tool_use":  # a call the parser has not finished (cut short): its input stays {}
            self.call, self.args = None, []
        self.kind = None
        return evs + [{"type": "content_block_stop", "index": len(self.content) - 1}]

    def reasoning(self, text):
        if not text or not self.thinking:
            return []
        evs = [] if self.kind == "thinking" else self._start({"type": "thinking", "thinking": "", "signature": ""})
        self.content[-1]["thinking"] += text
        return evs + [self._delta({"type": "thinking_delta", "thinking": text})]

    def text(self, text):
        if not text:
            return []
        evs = []
        if self.kind != "text":
            text, self.ws = self.ws + text, ""
            if not text.strip():
                self.ws = text
                return []
            evs = self._start({"type": "text", "text": ""})
        self.content[-1]["text"] += text
        return evs + [self._delta({"type": "text_delta", "text": text})]

    def tool(self, item):
        evs = []
        if item.name:
            evs = self._start({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:24], "name": item.name,
                               "input": {}})
            self.calls += 1
            self.call, self.args = item.tool_index, []
        if item.parameters and self.kind == "tool_use":
            self.args.append(item.parameters)
        return evs

    def finished(self):
        """The open tool_use block's input, then its close, once the parser has finished its call (checked after all
        of a chunk's items: a call's name, last pieces and end can arrive in one chunk)."""
        det = getattr(self.tparser, "detector", None)
        if self.kind != "tool_use" or self.call is None or det is None or det.current_tool_id <= self.call:
            return []
        raw = tool_input("".join(self.args), det.prev_tool_call_arr, self.call)
        self.content[-1]["input"] = json.loads(raw)
        return [self._delta({"type": "input_json_delta", "partial_json": raw})] + self.close()

    def normal(self, text):
        if not text:
            return []
        if self.tparser is None:
            return self.text(text)
        evs = []
        for rest, items in parsed_tool_chunks(self.tparser, text):
            evs += self.text(rest)
            for it in items:
                evs += self.tool(it)
            evs += self.finished()
        return evs

    def feed(self, delta):
        reasoning, normal = self.rparser.parse_stream_chunk(delta)
        return self.reasoning(reasoning) + self.normal(normal)

    def end(self):
        """The parsers' held-back text, then the open block closed."""
        reasoning, normal = self.rparser.parse_stream_end()
        evs = self.reasoning(reasoning) + self.normal(normal)
        if self.tparser is not None:
            rest, items = self.tparser.parse_stream_end()
            evs += self.text(rest)
            for it in items:
                evs += self.tool(it)
            evs += self.finished()
        return evs + self.close()

    def progress(self):
        """An event that changes nothing (the stream watchdog's): an empty delta of the open block, else a no-op
        message_delta (the DeepSeek service's progress events)."""
        if self.kind == "thinking":
            return self._delta({"type": "thinking_delta", "thinking": ""})
        if self.kind == "text":
            return self._delta({"type": "text_delta", "text": ""})
        if self.kind == "tool_use":
            return self._delta({"type": "input_json_delta", "partial_json": ""})
        return {"type": "message_delta", "delta": {"stop_reason": None, "stop_sequence": None},
                "usage": {"output_tokens": 0}}


def anthropic_stop(info, calls):
    """(stop_reason, stop_sequence) from generate_text's info and the tool calls made: a matched stop sequence first,
    then the length limit (max_tokens, also after a tool call: its input may be cut), then tool_use, else end_turn
    (EOS, or a request whose client went away)."""
    if info.get("matched") is not None:
        return "stop_sequence", info["matched"]
    if info.get("stop") == "max_new_tokens":
        return "max_tokens", None
    return ("tool_use" if calls else "end_turn"), None


def anthropic_usage(prompt_len, reused, n):
    """input_tokens (prefilled) + cache_read_input_tokens (the engine's reused prefix) = the prompt's tokens, image
    rows included; output_tokens: the completion tokens (as completion_tokens on the other endpoints)."""
    reused = max(0, min(int(reused or 0), prompt_len))
    return {"input_tokens": prompt_len - reused, "cache_creation_input_tokens": 0, "cache_read_input_tokens": reused,
            "output_tokens": n}


def sse_event(ev):
    """One Messages stream event: 'event: <type>' (the SDKs dispatch on it), its JSON, a blank line."""
    return "event: %s\ndata: %s\n\n" % (ev["type"], json.dumps(ev, ensure_ascii=False, separators=(",", ":")))


def args_file(ap, argv, path):
    """glm_front.args (ARGS_FILE beside this file): the tokens main() appends to the command line argv before parsing,
    or None when there is no such file (main() then parses the command line exactly as before). Read once, at
    start-up, and logged with its sha256[:16]. Each token is a flag of ap by its full registered name (--name VALUE,
    --name=VALUE, or a flag that takes no value alone; no abbreviation, which argparse would accept, and no -h /
    --help), named at most once and not on the command line (the file adds flags, it never overrides the
    container's), with its value when it takes one. Anything else, or a file that cannot be read as UTF-8 (also a
    dangling link or a directory: it fails closed), ends the front with ap's usage error (exit 2) before it starts;
    the values themselves are then checked by argparse and main() as on the command line."""
    if not os.path.lexists(path):
        return None
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        tokens = raw.decode("utf-8").split()
    except (OSError, UnicodeDecodeError) as ex:
        ap.error("%s cannot be read as UTF-8 text (%s: %s)" % (path, type(ex).__name__, ex))
    print("[front] %s: %s (sha256/16 %s): %s" % (ARGS_FILE, path, hashlib.sha256(raw).hexdigest()[:16],
                                                 " ".join(tokens) if tokens else "no tokens"),
          file=sys.stderr, flush=True)
    known = ap._option_string_actions  # every option string the parser registered -> its action

    def on_line(tok):  # the action a command-line token names (argparse also takes a unique prefix of a long flag)
        name = tok.split("=", 1)[0]
        if name in known:
            return known[name]
        hits = {known[o] for o in known if name.startswith("--") and o.startswith(name)}
        return hits.pop() if len(hits) == 1 else None
    given = {on_line(t) for t in argv if t.startswith("-")} - {None}
    seen, k = set(), 0
    while k < len(tokens):
        tok = tokens[k]
        name, eq, _ = tok.partition("=")
        act = known.get(name) if tok.startswith("-") else None
        if act is None or act.dest == "help":
            ap.error("%s: %r is not a flag of this front by its full name (-h / --help are not allowed)" % (path, tok))
        if act in given:
            ap.error("%s: %s is already on the command line (the file adds flags, it never overrides one)"
                     % (path, name))
        if act in seen:
            ap.error("%s: %s is named twice" % (path, name))
        seen.add(act)
        if act.nargs == 0 and eq:
            ap.error("%s: %s takes no value" % (path, tok))
        if act.nargs != 0 and not eq:
            v = tokens[k + 1] if k + 1 < len(tokens) else None
            if v is None or (v.startswith("-") and not v[1:2].isdigit()):
                ap.error("%s: %s needs a value" % (path, name))
            k += 1
        k += 1
    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chat-template", help="explicit protocol template for this release")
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
    ap.add_argument("--strict-model", action="store_true",
                    help="/v1/messages: 404 not_found_error for a model that is neither the served name nor a Claude "
                         "model id (claude-*: Claude Code's small / fast and default models, served by this one); "
                         "default: any name is served (a '[...]' suffix ignored), as the DeepSeek service")
    ap.add_argument("--messages-thinking", choices=("off", "on"), default="off",
                    help="/v1/messages: what an omitted thinking means: off (the default, as the Anthropic API: the "
                         "model reasons only when the request enables thinking) or on")
    ap.add_argument("--max-image-tokens", type=int, default=glm_media.MAX_TOKENS,
                    help="per-image token budget (the processor's and the sglang service's default 8000; an image part's "
                         "max_image_tokens may only lower it)")
    ap.add_argument("--max-images", type=int, default=16, help="images per request, subject to the shared image token budget")
    ap.add_argument("--max-image-bytes", type=int, default=32 << 20, help="encoded bytes per image")
    ap.add_argument("--max-image-pixels", type=int, default=64_000_000, help="decoded pixels per image (bomb guard)")
    ap.add_argument("--media-oracle-dir", default=None,
                    help="test mode (engine format embed_bf16): precomputed tower rows DIR/<canvas key>.bf16")
    ap.add_argument("--side-window", type=int, default=None,
                    help="F2 (default off): the context window of a subagent's /v1/messages request "
                         "(x-claude-code-agent-id, any request class but compaction), as --max-context is the "
                         "others'; beyond it the 400 'prompt is too long: N tokens > M maximum' (Claude Code compacts "
                         "the subagent). At most --max-context; production: --max-context for 2 x 1M. A smaller side "
                         "window needs CLAUDE_CODE_GATEWAY_HINT_HEADERS=1: without the class header a subagent's "
                         "compaction request is refused as well, and the subagent ends with an API error")
    ap.add_argument("--floor-gb", type=_positive, default=None,
                    help="the floor guard (default off): while MemAvailable (/proc/meminfo) is below this many GB "
                         "(1e9 bytes, the engine's floor unit), new requests are refused, /v1/messages with 529 "
                         "overloaded_error, the others with 503, Retry-After: 5")
    add_driver_args(ap)  # --max-running, --max-queue, --queue-deadline, --prefill-duty (EngineDriver, roadmap #3 1b)
    extra = args_file(ap, sys.argv[1:], os.path.join(os.path.dirname(os.path.abspath(__file__)), ARGS_FILE))
    a = ap.parse_args() if extra is None else ap.parse_args(sys.argv[1:] + extra)
    if not glm_media.MIN_TOKENS <= a.max_image_tokens <= 16384:
        ap.error("--max-image-tokens must be in [16, 16384]")
    protect = None
    if a.protect_tokens is not None:  # F2 rule 4: a waiting request gets a slot before its deadline
        if a.protect_idle is None or a.protect_share is None:
            ap.error("--protect-tokens needs --protect-idle and --protect-share")
        if not a.protect_idle < a.queue_deadline <= 1800:
            ap.error("--protect-idle must stay below --queue-deadline, and --queue-deadline at most 1800 s "
                     "(Claude Code's first-byte clamp)")
        protect = Protect(a.protect_tokens, a.protect_idle, a.protect_share)
    elif a.protect_idle is not None or a.protect_share is not None:
        ap.error("--protect-idle and --protect-share need --protect-tokens")
    if a.side_window is not None and not 82 < a.side_window <= a.max_context:
        ap.error("--side-window must be in (82, --max-context]")
    side_limit = a.side_window - 80 if a.side_window is not None else None  # as limit: GlmSlot's margin
    floor = int(round(a.floor_gb * 1e9)) if a.floor_gb is not None else None

    tok = AutoTokenizer.from_pretrained(a.model)
    with open(a.chat_template or a.model + "/chat_template.jinja", encoding="utf-8") as fh:
        template = fh.read()
    print("[front] chat template sha256=%s" % hashlib.sha256(template.encode()).hexdigest(), file=sys.stderr)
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
             "images": 0, "image_tokens": 0, "image_prep_s": 0.0,
             # F2's refusals: a subagent over its side window, a request below the memory floor
             "side_refusals": 0, "floor_refusals": 0}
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
        job.reused = reused  # publish actual reuse to both APIs before the terminal is queued
        if job.sampling is not None and not sampling_echo_ok(job.sampling, echo):
            bump(sampling_mismatches=1)
            print("[front] sampling echo differs: sent %s, engine %s" % (job.sampling, echo), file=sys.stderr,
                  flush=True)
        line = ("[front] request prompt=%d cached=%d generated=%d steps=%d stop=%s sampling=%s%s slot=%d"
                % (len(job.prompt), reused, len(cur.out), steps, done.get("stop", "eos"), sampling_label(job.sampling),
                   " images=%d" % len(job.media[1]) if job.media else "", cur.slot.index))
        if protect is not None:  # F2: the request's class and whether it is a subagent's
            h = job.hints
            line += " class=%s%s" % ((h.klass if h else None) or "-", " agent" if h and h.agent else "")
        # Distinguish a changed prefix from a replay below the accepted keep. No prompt IDs or text.
        line += " seq=%d keep=%d" % (cur.seq, cur.keep)
        if cur.points:
            line += " marks=" + ",".join(map(str, cur.points))
        print(line, file=sys.stderr, flush=True)

    driver = EngineDriver(a.engine_port, a.max_queue, a.queue_deadline, report, max_running=a.max_running,
                          protect=protect, floor=(lambda: below_floor()) if floor is not None else None,
                          prefill_duty=a.prefill_duty)

    def check_auth(req):
        if api_key and req.headers.get("authorization", "") != "Bearer " + api_key:
            raise HTTPException(status_code=401, detail="unauthorized")

    def ready():
        return driver.ready()

    def below_floor():
        """The floor guard (--floor-gb; the DeepSeek service's Rule H guard): the refusal's message while MemAvailable
        is below the floor, else None (also with no reading: never a refusal on a missing value)."""
        if floor is None:
            return None
        avail = mem_available()
        if avail is None or avail >= floor:
            return None
        bump(floor_refusals=1)
        mb = (avail // 10 ** 6, floor // 10 ** 6)
        print("[front] request refused: MemAvailable %d MB below the %d MB floor" % mb, file=sys.stderr, flush=True)
        return "Overloaded: host memory is below the serving floor (%d MB available, %d MB required)" % mb

    def need_memory():
        """The floor guard on the OpenAI paths: 503 with Retry-After: 5."""
        why = below_floor()
        if why is not None:
            raise HTTPException(status_code=503, headers={"Retry-After": "5"}, detail=why)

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
        reasons = ["queue_full", "deadline"]
        if protect is not None:  # F2's rows only with its flags: none otherwise
            rows.append(("mirage:slots_protected", "gauge", d["protected"]))
        if side_limit is not None:
            reasons.append("side_window")
            d["side_window"] = stats["side_refusals"]
        if floor is not None:
            reasons.append("memory_floor")
            d["memory_floor"] = stats["floor_refusals"]
        text = "".join("# TYPE %s %s\n%s%s %s\n" % (n, t, n, lab, v) for n, t, v in rows)
        text += "# TYPE mirage:requests_rejected_total counter\n" + "".join(  # 429 queue full, 503 queue deadline
            'mirage:requests_rejected_total{model_name="%s",reason="%s"} %s\n' % (a.served_model_name, r, d[r])
            for r in reasons)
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

    async def start(req, prompt, max_new, eos, points=(), sampling=None, media=None, hints=None):
        """Submit a request to the EngineDriver and wait for its engine slot: the admitted Job, or HTTPException before
        any response is sent: 429 (Retry-After: 5) when every slot and the queue are taken, 503 at the queue deadline
        or without an engine, 500 when the engine refused the request (as before), 499 when the client went away
        while it was queued. hints: a /v1/messages request's Hints (F2)."""
        job = Job(asyncio.get_running_loop(), prompt, max_new, eos, points, sampling, media, hints)
        verdict = driver.submit(job)
        if verdict == "full":
            raise HTTPException(status_code=429, headers={"Retry-After": "5"},
                                detail="every engine slot is busy%s and %d requests are queued"
                                % (" or protected" if protect is not None else "", a.max_queue))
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
        if ev[0] == "error":  # a fourth field: the refusal's headers (the floor guard at the begin)
            raise HTTPException(status_code=ev[2], detail=ev[1], headers=ev[3] if len(ev) > 3 else None)
        return job

    async def generate_text(job, stops, skip_special, eos, *, idle=None, info=None):
        """An admitted job's text deltas (stop strings applied), then ("end", finish_reason, completion_tokens).
        Raises EngineError (status 503 when the engine connection went away). idle: also None after every idle
        seconds without an event from the engine (the Messages stream's keepalives; the other endpoints pass none);
        info: a dict that gets the engine's stop ("stop") and the stop string that matched ("matched": None if none)
        at the end."""
        detok, stopper = Detok(tok, skip_special), StopMatcher(stops)
        eos_set, n, matched = set(eos), 0, False
        try:
            while True:
                item = await job.next(idle)
                if item is None:  # only with idle: nothing arrived within it
                    yield None
                    continue
                if isinstance(item, tuple):
                    if item[0] == "error":
                        raise EngineError(item[1], item[2])
                    if not matched:
                        rest = stopper.flush()
                        if rest:
                            yield rest
                    if info is not None:
                        info.update(stop=item[1], matched=stopper.matched)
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
        if not isinstance(body.get("parallel_tool_calls", True), bool):
            raise HTTPException(status_code=400, detail="parallel_tool_calls must be a boolean")
        if body.get("reasoning_effort") is not None:
            kwargs["reasoning_effort"] = body["reasoning_effort"]
        if "reasoning_effort" in kwargs:
            if kwargs["reasoning_effort"] not in ("low", "high", "max"):
                raise HTTPException(status_code=400, detail="GLM reasoning_effort must be low, high or max")
            if "reasoning_effort" not in template:
                raise HTTPException(status_code=400, detail="this GLM template does not support reasoning_effort")
        for k, v in DEFAULT_TEMPLATE_KWARGS.items():
            kwargs.setdefault(k, v)
        try:
            ids = tok.apply_chat_template(messages, tools=tools_raw, chat_template=template, add_generation_prompt=True,
                                          tokenize=True, **kwargs)
        except Exception as ex:
            raise HTTPException(status_code=400, detail="chat template: %s" % ex)
        prompt = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        # The upstream template always opens the generation turn with a think
        # marker. Explicit opt-out starts at the assistant boundary instead.
        if kwargs.get("enable_thinking") is False and prompt and prompt[-1] == tok.convert_tokens_to_ids("<think>"):
            prompt.pop()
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
        remaining = MEDIA_ROWS
        try:
            for url, limit in images:
                cap = min(a.max_image_tokens, engine_cap, limit if limit is not None else a.max_image_tokens)
                image = glm_media.load_image(glm_media.decode_data_url(url, a.max_image_bytes), a.max_image_pixels)
                item = glm_media.MediaItem(glm_media.canvas_of(image, cap), a.media_oracle_dir)
                item.check(formats)
                if item.tokens > remaining:
                    raise HTTPException(status_code=400, detail="images exceed the %d-token budget" % MEDIA_ROWS)
                remaining -= item.tokens
                items.append(item)
            expanded, spans = glm_media.expand_prompt(ids, [it.tokens for it in items])
        except glm_media.MediaError as ex:
            raise HTTPException(status_code=400, detail=str(ex))
        bump(images=len(items), image_tokens=sum(it.tokens for it in items), image_prep_s=time.time() - t0)
        return expanded, (spans, items), glm_media.image_end_points(expanded, spans)

    def budget(body, prompt, window=None):
        """max_new_tokens: the request's, clamped to the window (limit; a subagent's side window: F2 rule 2)."""
        window = limit if window is None else window
        if len(prompt) + 1 >= window:
            raise HTTPException(status_code=400, detail="the prompt (%d tokens) exceeds the context window (%d)"
                                % (len(prompt), window))
        asked = body.get("max_completion_tokens") or body.get("max_tokens")
        return max(1, min(int(asked) if asked else window, window - len(prompt)))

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
        need_memory()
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
        tparser = tool_parser(tools, body.get("parallel_tool_calls", True))
        rid = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        eos = eos_list(body)
        job = await start(req, prompt, max_new, eos, shared_points(prompt) + image_points, sampling, media)
        gen = generate_text(job, stop_list(body), skip_special, eos)

        def usage(n):
            return openai_usage(len(prompt), job.reused, n)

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
                try:
                    content, items = tparser.parse_non_stream(content)
                except EngineError as ex:
                    raise HTTPException(status_code=ex.status, detail=str(ex))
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

            def normal_text(text, final=False):
                nonlocal n_calls
                if not text and not (final and tparser):
                    return []
                if not tparser:
                    return [chunk({"content": text})]
                parts = [tparser.parse_stream_end()] if final else parsed_tool_chunks(tparser, text)
                out = []
                for rest, items in parts:
                    if rest:
                        out.append(chunk({"content": rest}))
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
                        for c in normal_text("", final=True):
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
        need_memory()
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
                                 "usage": openai_usage(len(prompt), job.reused, end[2])}, headers=headers)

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

    # ---------------------------------------------------------------- the Anthropic Messages API (Claude Code)
    def anthropic_reply(ex):
        return JSONResponse(ex.body(), status_code=ex.status, headers=ex.headers)

    def anthropic_auth(req):
        """The key from x-api-key or Authorization: Bearer, compared in constant time (no key file: open, as
        check_auth); else 401 authentication_error."""
        if not api_key:
            return
        want = api_key.encode()
        given = [req.headers.get("x-api-key") or ""]
        scheme, _, token = (req.headers.get("authorization") or "").partition(" ")
        if scheme.lower() == "bearer":
            given.append(token.strip())
        ok = False
        for g in given:
            ok |= hmac.compare_digest(g.encode(), want)
        if not ok:
            raise AnthropicError(401, "invalid API key")

    async def anthropic_body(req):
        try:
            body = await req.json()
        except Exception:
            raise _bad("the request body is not valid JSON")
        if not isinstance(body, dict):
            raise _bad("the request body must be a JSON object")
        return body

    def anthropic_model(body):
        """The name a request is answered under: the served one. Any model name is served (its '[...]' suffix, e.g.
        '[1m]', cut), as the DeepSeek service does by default; with --strict-model only the served name and Claude
        model ids (claude-*: Claude Code's small / fast and default models), others 404 not_found_error."""
        name = body.get("model")
        if name is None:
            return a.served_model_name
        if not isinstance(name, str):
            raise _bad("model must be a string")
        base = name.split("[", 1)[0].strip()
        if a.strict_model and base and base != a.served_model_name and not base.startswith("claude-"):
            raise AnthropicError(404, "model: %s is not served here; use %s" % (name, a.served_model_name))
        return a.served_model_name

    def anthropic_media(urls):
        """The images of a /v1/messages request (its image blocks' URLs in document order; in a worker thread) ->
        ([MediaItem or None, one per image], preprocessing seconds): from the newest back, the first --max-images ones
        that fit the total row budget, built as on the chat path (a data: URL within --max-image-bytes that decodes within
        --max-image-pixels, in a format the engine takes); None for every other one (all of them for an engine without
        the media capability), which renders as UNSUPPORTED_IMAGE. Each verdict depends on the image, the caps and the
        engine alone, so a conversation's next request keeps the same images (one more image past the cap turns the
        oldest kept one into its placeholder: a prefill from there)."""
        e = driver.client
        formats = e.media_formats() if e is not None else set()
        items, t0 = [None] * len(urls), time.time()
        if not formats:
            return items, 0.0
        cap = min(a.max_image_tokens, int(e.media.get("max_tokens_per_item") or glm_media.MAX_TOKENS))
        kept, remaining = 0, MEDIA_ROWS
        for k in range(len(urls) - 1, -1, -1):
            if kept >= a.max_images:
                break
            try:
                image = glm_media.load_image(glm_media.decode_data_url(urls[k], a.max_image_bytes),
                                             a.max_image_pixels)
                item = glm_media.MediaItem(glm_media.canvas_of(image, cap), a.media_oracle_dir)
                item.check(formats)
            except (glm_media.MediaError, ValueError, OSError):
                continue
            if item.tokens > remaining:
                break  # keep a contiguous suffix of valid images, newest first
            remaining -= item.tokens
            items[k], kept = item, kept + 1
        return items, time.time() - t0

    async def anthropic_prompt(body, count=False):
        """The prompt of a Messages request -> (prompt with image rows expanded, tools_raw, kwargs, media ((spans,
        items) or None), rollback points at image ends, options, preprocessing seconds). anthropic_media picks the
        image blocks that render as images (the others render as UNSUPPORTED_IMAGE), then the first of these renderings
        whose <|image|> count matches them is taken: as converted; a tool result's images moved to a user message
        after the results (the template does not render them in the tool message: the count differs, or it refuses
        that tool message); every image as its placeholder (the count still differs, e.g. a literal '<|image|>' in the
        text, which the tokenizer gives the image's id: never escaped, as the model must see a file's text as it is).
        Deterministic: the same history takes the same form every turn."""
        default = a.messages_thinking == "on"

        def expanded(prompt, items):  # (the prompt with each image's rows, spans), or None: the count differs
            try:
                return glm_media.expand_prompt(prompt, [it.tokens for it in items])
            except glm_media.MediaError:
                return None

        try:
            chat, opts = anthropic_request(body, default, count=count)  # every image block recorded (opts["images"])
            if not opts["images"]:
                prompt, tools_raw, kwargs, _ = chat_prompt(chat)
                return prompt, tools_raw, kwargs, None, [], opts, 0.0
            items, prep_s = await asyncio.to_thread(anthropic_media, opts["images"])
            keep = frozenset(k for k, it in enumerate(items) if it is not None)
            kept, plan = [items[k] for k in sorted(keep)], None
            if kept:
                chat, opts = anthropic_request(body, default, count=count, keep_images=keep)
                try:
                    prompt, tools_raw, kwargs, _ = chat_prompt(chat)
                    plan = expanded(prompt, kept)
                except HTTPException:
                    if not opts["tool_images"]:
                        raise
                if plan is None and opts["tool_images"]:
                    chat, opts = anthropic_request(body, default, move_tool_images=True, count=count,
                                                   keep_images=keep)
                    prompt, tools_raw, kwargs, _ = chat_prompt(chat)
                    plan = expanded(prompt, kept)
            if plan is None:  # no image the engine takes, or the count still differs: every image as its placeholder
                chat, opts = anthropic_request(body, default, count=count, keep_images=frozenset())
                prompt, tools_raw, kwargs, _ = chat_prompt(chat)
                return prompt, tools_raw, kwargs, None, [], opts, prep_s
        except HTTPException as ex:
            raise anthropic_error_of(ex.status_code, ex.detail, getattr(ex, "headers", None))
        prompt, spans = plan
        return prompt, tools_raw, kwargs, (spans, kept), glm_media.image_end_points(prompt, spans), opts, prep_s

    async def anthropic_admit(req, body):
        """The chat path for a Messages request up to its engine slot -> (job, prompt, rparser, tparser, eos,
        headers, opts). Raises AnthropicError (the shared helpers' HTTP errors translated). F2: Claude Code's hint
        headers go with the job, and a subagent's request (Hints.side) gets the side window."""
        prompt, tools_raw, kwargs, media, image_points, opts, prep_s = await anthropic_prompt(body)
        hints = Hints.of(req.headers)
        try:
            need_engine()
            if media:
                bump(images=len(media[1]), image_tokens=sum(it.tokens for it in media[1]), image_prep_s=prep_s)
            window = limit
            if side_limit is not None and hints.side:  # F2 rule 2, before the main window: its M is the smaller one
                window = side_limit
                if len(prompt) + 1 >= side_limit:
                    bump(side_refusals=1)
                    print("[front] request refused: a subagent's prompt of %d tokens over its side window %d"
                          % (len(prompt), a.side_window), file=sys.stderr, flush=True)
                    raise _bad("prompt is too long: %d tokens > %d maximum" % (len(prompt), side_limit - 2))
            if len(prompt) + 1 >= limit:  # budget()'s bound, worded as Claude Code's reactive compaction expects
                raise _bad("prompt is too long: %d tokens > %d maximum" % (len(prompt), limit - 2))
            max_new = budget({"max_tokens": opts["max_tokens"]}, prompt, window)  # clamped to the window, as on chat
            sampling, headers = decoding(opts["sampling"], True)
            try:
                tools = [Tool.model_validate(t) for t in tools_raw] if tools_raw else None
                tparser = tool_parser(tools, opts["parallel_tool_calls"])
            except Exception as ex:
                raise _bad("tools: %s" % ex)
            rparser = ReasoningParser(model_type="glm45", stream_reasoning=True,
                                      force_reasoning=kwargs.get("enable_thinking") is True)
            eos = eos_list({})
            job = await start(req, prompt, max_new, eos, shared_points(prompt) + image_points, sampling, media, hints)
        except HTTPException as ex:
            raise anthropic_error_of(ex.status_code, ex.detail, getattr(ex, "headers", None))
        return job, prompt, rparser, tparser, eos, headers, opts

    @app.post("/v1/messages")
    async def anthropic_messages(req: Request):
        """POST /v1/messages (also ?beta=true): the request converted to the chat body and run on the chat path
        (module docstring), the answer as Anthropic content blocks (MessageBuilder), non-stream or streamed."""
        try:
            anthropic_auth(req)
            why = below_floor()  # the floor guard first: memory pressure never gives a length error
            if why is not None:
                raise AnthropicError(529, why, headers={"Retry-After": "5"})
            body = await anthropic_body(req)
            model = anthropic_model(body)
            job, prompt, rparser, tparser, eos, headers, opts = await anthropic_admit(req, body)
        except AnthropicError as ex:
            return anthropic_reply(ex)
        msg_id = "msg_" + uuid.uuid4().hex[:24]
        builder = MessageBuilder(msg_id, opts["thinking"], rparser, tparser)
        info, skip_special = {}, tparser is None  # special tokens stay in the text when tools are offered (chat's rule)

        def final(n):
            reason, seq = anthropic_stop(info, builder.calls)
            return {"stop_reason": reason, "stop_sequence": seq}, anthropic_usage(len(prompt), job.reused, n)

        if not opts["stream"]:
            # nothing else watches a non-stream request's client: it is checked every DISCONNECT_POLL seconds (idle
            # while the engine is silent, e.g. a long prefill; else as tokens arrive), and a client that went away
            # cancels the request (Claude Code abandons requests: its slot frees at the driver's next turn)
            gen = generate_text(job, opts["stops"], skip_special, eos, idle=DISCONNECT_POLL, info=info)
            n, polled = 0, time.monotonic()
            try:
                async for x in gen:
                    if time.monotonic() - polled >= DISCONNECT_POLL:
                        polled = time.monotonic()
                        if await client_gone(req):
                            job.cancel()
                            return anthropic_reply(AnthropicError(499, "the client closed the request"))
                    if x is None:
                        continue
                    if isinstance(x, tuple):
                        n = x[2]
                    else:
                        builder.feed(x)
                builder.end()
            except RuntimeError as ex:  # EngineError: 503 (the engine is gone) -> 529, else 500
                return anthropic_reply(anthropic_error_of(getattr(ex, "status", 500), str(ex)))
            except Exception as ex:  # a failure here: an Anthropic error too
                print("[front] /v1/messages failed: %s: %s" % (type(ex).__name__, ex), file=sys.stderr, flush=True)
                return anthropic_reply(AnthropicError(500, "internal error (%s)" % type(ex).__name__))
            finally:
                await gen.aclose()
            stop, usage = final(n)
            return JSONResponse(dict({"id": msg_id, "type": "message", "role": "assistant", "model": model,
                                      "content": builder.content}, **stop, usage=usage), headers=headers)

        gen = generate_text(job, opts["stops"], skip_special, eos, idle=MESSAGES_IDLE_S, info=info)
        opening = {"type": "message_start", "message": {
            "id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": anthropic_usage(len(prompt), 0, 0)}}  # the exact usage: message_delta

        async def sse():
            clock = [0.0, 0.0]  # monotonic time of the last frame, of the last frame that was not a ping

            def emit(events):
                clock[0] = time.monotonic()
                if any(ev["type"] != "ping" for ev in events):
                    clock[1] = clock[0]
                return "".join(sse_event(ev) for ev in events)

            try:
                yield emit([opening, {"type": "ping"}])
                async for x in gen:
                    if isinstance(x, tuple):
                        closing = builder.end()
                        stop, usage = final(x[2])
                        yield emit(closing + [{"type": "message_delta", "delta": stop, "usage": usage},
                                                    {"type": "message_stop"}])
                        return
                    evs = builder.feed(x) if x else []  # x None: no token for MESSAGES_IDLE_S
                    if not evs:
                        now = time.monotonic()
                        if now - clock[1] >= MESSAGES_PROGRESS_S:
                            evs = [builder.progress()]
                        elif now - clock[0] >= MESSAGES_PING_S:
                            evs = [{"type": "ping"}]
                    if evs:
                        yield emit(evs)
            except RuntimeError as ex:  # EngineError mid-stream: an error event (overloaded_error when it is gone)
                yield sse_event(anthropic_error_of(getattr(ex, "status", 500), str(ex)).body())
            except Exception as ex:  # a failure here: an error event too, never a bare connection drop
                print("[front] /v1/messages stream failed: %s: %s" % (type(ex).__name__, ex), file=sys.stderr,
                      flush=True)
                yield sse_event(AnthropicError(500, "internal error (%s)" % type(ex).__name__).body())
            finally:
                job.cancel()  # the stream closed early (also before gen started): the driver cancels the request
                await gen.aclose()

        body_iter = sse()
        weakref.finalize(body_iter, job.cancel)  # a stream never iterated (its client left first) ends its request too
        return StreamingResponse(body_iter, media_type="text/event-stream",
                                 headers=dict(headers, **{"Cache-Control": "no-cache"}))

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(req: Request):
        """The prompt's token count as /v1/messages renders it (anthropic_prompt: the same images, their rows
        included), with no engine slot and no request counters."""
        try:
            anthropic_auth(req)
            body = await anthropic_body(req)
            anthropic_model(body)
            prompt = (await anthropic_prompt(body, count=True))[0]
        except AnthropicError as ex:
            return anthropic_reply(ex)
        return JSONResponse({"input_tokens": len(prompt)})

    driver.start()  # connects to the engine (retrying), then serves every request's cursor
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

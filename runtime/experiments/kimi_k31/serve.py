"""Single-slot Kimi K3.1 server for the Mirage streaming gateway."""

from __future__ import annotations

import argparse
from collections import deque
import hmac
import json
import math
import random
import select
import signal
import socket
import sys
import threading
import time
import uuid
from contextlib import ExitStack, closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chat import OutputError, Prompt, reject_constant
from pipeline import TENSOR_PREFILL, Pipeline, greedy
from structured_json import build_json_constraint
from tokenizer import END, EOS, SEP, Tokenizer
from vision import Vision, VisionError
from worker_pipe import WorkerError

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "deepseek_v41/tp4/miraged")
)
try:
    from reasoning_guard import ENABLED, LOOP_ERROR, RepetitionGuard
    from anthropic_compat import (
        OpenAIToAnthropicStreamAdapter,
        anthropic_to_openai_request,
        openai_error_to_anthropic,
        openai_to_anthropic_response,
    )
finally:
    # Keep the sibling runtime.py out of the global module search path.
    sys.path.pop(0)

MODEL = "kimi-k3.1-pro-jangt" + ("-tensor" if TENSOR_PREFILL else "")
STOPS = (END, EOS)
PREFILL_PROGRESS_S = 60.0


def dump(value):
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def option(request, name, default):
    return default if request.get(name) is None else request[name]


_ANTHROPIC_EFFORT_MAP = {
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}


def messages_request(body):
    """Use one K3 request for token counts and actual generation."""
    req = anthropic_to_openai_request(body, override_model=MODEL, preserve_images=True)
    output_config = body.get("output_config")
    if output_config is not None and not isinstance(output_config, dict):
        raise ValueError("output_config must be an object")
    effort = output_config.get("effort") if isinstance(output_config, dict) else None
    if effort is not None and req.get("chat_template_kwargs", {}).get("enable_thinking") is not False:
        req["reasoning_effort"] = _ANTHROPIC_EFFORT_MAP.get(effort, effort) if isinstance(effort, str) else effort
    return req


class Sampler:
    def __init__(self, request):
        self.temp = float(option(request, "temperature", 0))
        self.k = int(option(request, "top_k", 0))
        self.p = float(option(request, "top_p", 1))
        raw_seed = request.get("seed")
        self.rng = random.Random(raw_seed)
        self.seed = (
            random.Random(raw_seed).getrandbits(64)
            if raw_seed is not None
            else random.SystemRandom().getrandbits(64)
        )
        if not (0 <= self.temp <= 10 and 0 < self.p <= 1 and self.k >= 0):
            raise ValueError("invalid sampling parameters")

    def __call__(self, logits):
        best = greedy(logits)
        if not self.temp:
            return best
        ranks = sorted(range(len(logits)), key=logits.__getitem__, reverse=True)
        if self.k:
            ranks = ranks[: self.k]
        values = [math.exp((logits[i] - logits[best]) / self.temp) for i in ranks]
        cutoff = sum(values) * self.p
        total = 0.0
        for j, w in enumerate(values, 1):
            total += w
            if total >= cutoff:
                break
        return self.rng.choices(ranks[:j], values[:j])[0]


class Engine:
    def __init__(self, tokenizer, model, vision):
        self.tok, self.model, self.vision = tokenizer, model, vision
        self.running = False
        self.prompt_tokens = self.cached = self.generated = 0
        self.ttft = self.count = self.rounds = self.proposed = self.accepted = 0
        self.waiters = deque()
        self.queue_lock = threading.Lock()
        self.queue_seconds = self.queue_admitted = self.queue_cancelled = 0
        self.constrained_requests = 0

    def enqueue(self):
        ready = threading.Event()
        with self.queue_lock:
            if len(self.waiters) >= MAX_QUEUED:
                return None
            if self.running:
                self.waiters.append(ready)
            else:
                self.running = True
                ready.set()
        return ready

    def release(self, ready):
        with self.queue_lock:
            if not ready.is_set():
                self.waiters.remove(ready)
                self.queue_cancelled += 1
            elif self.waiters:
                self.waiters.popleft().set()
            else:
                self.running = False

    @property
    def healthy(self):
        return self.model.healthy and all(s.p.poll() is None for s in self.model.stages)

    def metrics(self):
        status = {
            "mirage_k31_turn_hits_total": getattr(self.model, "turn_hits", 0),
            "mirage_k31_turn_tokens_total": getattr(self.model, "turn_tokens", 0),
            "mirage_k31_turn_writes_total": getattr(self.model, "turn_writes", 0),
            "mirage_k31_turn_misses_total": getattr(self.model, "turn_misses", 0),
            "mirage_k31_prefix_disk_hits_total": self.model.disk_hits,
            "mirage_k31_prefix_disk_tokens_total": self.model.disk_tokens,
            "mirage_k31_prefix_disk_writes_total": self.model.disk_writes,
            "mirage_k31_prefix_disk_errors_total": self.model.disk_failures,
            "mirage_num_running_reqs": int(self.running),
            "mirage_num_queue_reqs": len(self.waiters),
            "mirage_k31_queue_wait_seconds_sum": self.queue_seconds,
            "mirage_k31_queue_wait_seconds_count": self.queue_admitted,
            "mirage_k31_queue_cancellations_total": self.queue_cancelled,
            "mirage_k31_vision_ready": int(
                bool(getattr(self.vision, "ready", False))
                if hasattr(self.vision, "ready")
                else (
                    getattr(self.vision, "pipe", None) is not None
                    and self.vision.pipe.p.poll() is None
                )
            ),
            "mirage_token_usage": len(self.model.history) / self.model.capacity,
            "mirage_time_to_first_token_seconds_sum": self.ttft,
            "mirage_time_to_first_token_seconds_count": self.count,
            "mirage_spec_accept_length": (
                1 + self.accepted / self.rounds if self.rounds else 0
            ),
            "mirage_k31_draft_tokens_total": self.proposed,
            "mirage_k31_accepted_tokens_total": self.accepted,
            "mirage_k31_constrained_json_requests_total": self.constrained_requests,
        }
        status[f'mirage_num_requests_total{{model_name="{MODEL}"}}'] = self.count
        for what, v in (
            ("prompt", self.prompt_tokens),
            ("cached", self.cached),
            ("generation", self.generated),
        ):
            status[f'mirage_{what}_tokens_total{{model_name="{MODEL}"}}'] = v
        return "".join(f"{k} {v}\n" for k, v in status.items()).encode()

    def prepare(self, req, prompt):
        limit = int(
            option(req, "max_completion_tokens", option(req, "max_tokens", 1024))
        )
        size = len(prompt.ids)
        if limit <= 0 or size >= self.model.capacity:
            raise ValueError("empty generation budget or prompt exceeds context")
        limit = min(limit, self.model.capacity - size)
        sampler = Sampler(req)
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, list) or not all(
            isinstance(s, str) and len(s) <= 1024 for s in stops
        ):
            raise ValueError("invalid stop sequence")
        constraint = build_json_constraint(self.tok, req, prompt)
        return limit, sampler, prompt.reply(stops), constraint

    def generate(self, req, prompt, send, progress, prepared=None, *, prefill_progress=None, guard_enabled=False):
        prep = prepared or self.prepare(req, prompt)
        if len(prep) == 4:
            limit, sampler, parser, constraint = prep
        else:
            limit, sampler, parser = prep
            constraint = None
        size = len(prompt.ids)
        serial = req.get("parallel_tool_calls") is False
        held_call = None
        progress("start")
        start = time.monotonic()
        ephemeral_mark = getattr(prompt, "ephemeral_mark", None)
        prefill_kwargs = {"ephemeral_mark": ephemeral_mark} if ephemeral_mark is not None else {}
        cached, logits = self.model.prefill(
            prompt.ids,
            prompt.marks,
            prompt.images,
            prefill_progress or (lambda *_: progress("prefill")),
            **prefill_kwargs,
        )
        usage = {
            "prompt_tokens": size,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": 0,
            "total_tokens": size,
        }
        guard = RepetitionGuard() if guard_enabled else None
        reasoning_chars = 0

        def check_reasoning(delta):
            nonlocal reasoning_chars
            text = delta.get("reasoning_content")
            if text:
                reasoning_chars += len(text)
                hit = guard.observe("thinking", text)
                if hit:
                    raise ReasoningLoop(hit, reasoning_chars, usage)

        send({"role": "assistant"}, None, dict(usage))
        self.prompt_tokens += size
        self.cached += cached
        if constraint is not None:
            self.constrained_requests += 1
            first = constraint.choose(logits, sampler, on_dead_end=OutputError)
            constraint.advance(first, len(logits))
            pending = [first]
        else:
            pending = [sampler(logits)]
        tok = pending[0]
        self.ttft += time.monotonic() - start
        self.count += 1
        supports_sampled_spec = getattr(self.model, "supports_sampled_spec", False)
        speculative = (
            constraint is None
            and self.model.draft
            and (not sampler.temp or supports_sampled_spec)
            and req.get("speculative", True)
        )
        reason = "length"
        for i in range(limit):
            if not pending:
                if constraint is not None:
                    next_logits = self.model.forward([tok])
                    nxt = constraint.choose(next_logits, sampler, on_dead_end=OutputError)
                    constraint.advance(nxt, len(next_logits))
                    pending = [nxt]
                elif speculative:
                    if sampler.temp:
                        pending, accepted, proposed = self.model.verify_sampled(
                            tok, limit - i, STOPS, sampler
                        )
                    else:
                        pending, accepted, proposed = self.model.verify(
                            tok, limit - i, STOPS
                        )
                    if proposed:
                        self.accepted += accepted
                        self.proposed += proposed
                        self.rounds += 1
                elif not sampler.temp:
                    pending = [self.model.greedy_step(tok)]
                elif supports_sampled_spec and hasattr(self.model, "sampled_step"):
                    pending = [self.model.sampled_step(tok, sampler)]
                else:
                    pending = [sampler(self.model.forward([tok]))]
            tok = pending.pop(0)
            usage["completion_tokens"] += 1
            usage["total_tokens"] += 1
            self.generated += 1
            if tok in STOPS:
                reason = "stop"
                break
            delta = parser.push(tok)
            if guard is not None:
                # Two adjacent thinking blocks can have no intervening wire
                # delta. Only the XTML parser sees the actual tag boundary.
                if tok == SEP:
                    guard.reset_block()
                elif delta:
                    check_reasoning(delta)
            if serial and delta.get("tool_calls"):
                # K3 emits one complete call per delta. Don't dispatch a prefix
                # of a batch that would violate the client's single-call limit.
                if held_call is not None:
                    raise OutputError("multiple tool calls with parallel_tool_calls=false")
                held_call = delta
            elif delta:
                send(delta, None, None)
            progress("decode")
            if parser.stopped:
                reason = "stop"
                break
        tail = parser.finish()
        if tail:
            if guard is not None:
                check_reasoning(tail)
            send(tail, None, None)
        if parser.call is not None and reason == "stop":
            raise OutputError("model ended within a tool call")
        if parser.calls and reason == "stop":
            reason = "tool_calls"
        if held_call is not None:
            if reason != "tool_calls" or parser.tag is not None:
                raise OutputError("incomplete serial tool response")
            send(held_call, None, None)
        if len(self.model.history) > size and ephemeral_mark is None:
            self.model.save()
        send({}, reason, usage)


MAX_QUEUED = 8


class ReasoningLoop(Exception):
    """Stop generation between worker operations, without finalizing a partial reply."""

    def __init__(self, reason, chars, usage):
        super().__init__(reason)
        self.stats = {
            "reason": reason, "reasoning_chars": chars,
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage["prompt_tokens_details"]["cached_tokens"],
            "generated_tokens": usage["completion_tokens"],
        }


class ServingServer(ThreadingHTTPServer):
    daemon_threads = True

    def service_actions(self):
        # ExitStack and ExecStopPost release surviving ranks on transport loss.
        # A separate, restartable image worker is not part of this quorum.
        if not self.engine.healthy:
            raise WorkerError("a pipeline stage is unavailable")


class Handler(BaseHTTPRequestHandler):
    server_version = "MirageK31"
    timeout = 30
    guard_requested = False
    guard_enabled = ENABLED

    def log_message(self, *_):
        pass

    def reply(self, code, obj):
        text = isinstance(obj, bytes)
        body = obj if text else dump(obj)
        self.send_response(code)
        self.send_header(
            "Content-Type", "text/plain; charset=utf-8" if text else "application/json"
        )
        self.send_header("Content-Length", str(len(body)))
        if self.guard_requested:
            self.send_header("X-Mirage-Loop-Guard", "1")
        self.end_headers()
        self.wfile.write(body)

    def error(self, code, msg):
        error = {
            "error": {
                "message": msg,
                "type": "invalid_request_error" if code < 500 else "server_error",
            }
        }
        if self.path.startswith("/v1/messages"):
            error = openai_error_to_anthropic(code, dump(error))
        if getattr(self, "streaming", False):
            self.wfile.write(
                (b"event: error\n" if self.path.startswith("/v1/messages") else b"")
                + b"data: "
                + dump(error)
                + b"\n\n"
            )
        else:
            self.reply(code, error)

    def authorized(self):
        auth = self.headers.get("Authorization", "")
        scheme, _, token = auth.partition(" ")
        key = self.headers.get("x-api-key", "")
        if not (
            hmac.compare_digest(key.encode(), self.server.key)
            or (
                scheme.lower() == "bearer"
                and hmac.compare_digest(token.encode(), self.server.key)
            )
        ):
            self.error(401, "valid API key required")
            return False
        return True

    def do_GET(self):
        engine = self.server.engine
        path = self.path.partition("?")[0]
        if path in ("/health", "/healthz"):
            ok = engine.healthy
            self.reply(
                200 if ok else 503,
                {
                    "status": "ok" if ok else "unhealthy",
                    "model": MODEL,
                    "context": engine.model.capacity,
                },
            )
        elif path == "/metrics":
            self.reply(200, engine.metrics())
        elif path == "/v1/models":
            if self.authorized():
                self.reply(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "object": "model",
                                "id": MODEL,
                                "owned_by": "mirage",
                                "context_length": engine.model.capacity,
                            }
                        ],
                    },
                )
        else:
            self.error(404, "unknown endpoint")

    def check_client(self):
        if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(
            1, socket.MSG_PEEK
        ):
            raise ConnectionAbortedError("client disconnected")

    def start_stream(self):
        if self.streaming:
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        if self.guard_requested:
            self.send_header("X-Mirage-Loop-Guard", "1")
        self.send_header("Connection", "close")
        self.end_headers()
        self.streaming = True

    def heartbeat(self, anthropic):
        if self.streaming:
            # Control traffic must not open a message or count as output.
            self.wfile.write(b'event: ping\ndata: {"type":"ping"}\n\n' if anthropic else b": keep-alive\n\n")

    def do_POST(self):
        if not self.authorized():
            return
        path = self.path.partition("?")[0]
        if path not in (
            "/v1/chat/completions",
            "/v1/messages",
            "/v1/messages/count_tokens",
        ):
            self.error(404, "unknown endpoint")
            return
        engine = self.server.engine
        try:
            n = int(self.headers.get("Content-Length", -1))
            if not 0 < n <= 128 << 20:
                raise ValueError("invalid request length")
            req = json.loads(self.rfile.read(n), parse_constant=reject_constant)
            if not isinstance(req, dict):
                raise TypeError("expected JSON object")
            anthropic = path.startswith("/v1/messages")
            if anthropic:
                req = messages_request(req)
            if option(req, "n", 1) != 1:
                raise ValueError("only n=1 is supported")
            count_only = path.endswith("count_tokens")
            prompt = Prompt(
                engine.tok, req, engine.vision, prepare_images=not count_only
            )
            if count_only:
                self.reply(200, {"input_tokens": len(prompt.ids)})
                return
            prepared = engine.prepare(req, prompt)
            self.streaming = False
            policy = self.headers.get("X-Mirage-Loop-Guard")
            self.guard_requested = policy == "1"
            self.guard_enabled = self.guard_requested or (policy != "0" and ENABLED)
            queued_at = time.monotonic()
            adapter = OpenAIToAnthropicStreamAdapter(req_model=MODEL) if anthropic and req.get("stream") else None
            next_progress = queued_at + PREFILL_PROGRESS_S
            ready = engine.enqueue()
            if ready is None:
                self.error(503, "Kimi request queue is full")
                return
            try:
                if not ready.is_set():
                    if req.get("stream"):
                        self.start_stream()
                        self.heartbeat(anthropic)
                    last = time.monotonic()
                    while not ready.wait(timeout=1):
                        self.check_client()
                        now = time.monotonic()
                        if adapter and now >= next_progress:
                            # Cache admission hasn't happened yet. Usage is
                            # unknown until prefill and finalized on completion.
                            for frame in adapter.prefill_progress():
                                self.wfile.write(frame)
                            next_progress = now + PREFILL_PROGRESS_S
                            last = now
                        elif now - last >= 4:
                            self.heartbeat(anthropic)
                            last = now
                self.check_client()
                engine.queue_seconds += time.monotonic() - queued_at
                engine.queue_admitted += 1
                if not engine.healthy:
                    self.error(503, "Kimi worker unavailable")
                    return
                try:
                    if hasattr(engine.model, "cache_scope"):
                        engine.model.cache_scope = (
                            None if self.headers.get("X-Mirage-Learning-Mode") == "off"
                            else self.headers.get("X-Mirage-Tenant", "")
                        )
                    self.chat(req, prompt, anthropic, prepared, adapter=adapter, next_progress=next_progress)
                except FloatingPointError:
                    if engine.model.history:
                        engine.model.reset()
                    raise
            finally:
                engine.release(ready)
        except (
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            OverflowError,
            AttributeError,
        ) as exc:
            self.error(400, str(exc))
        except OutputError as exc:
            self.error(502, str(exc))
        except (VisionError, FloatingPointError) as exc:
            self.error(503, str(exc))
        except WorkerError as exc:
            print(f"WorkerError: {exc}", file=sys.stderr, flush=True)
            engine.model.healthy = False
            self.error(503, str(exc))
        except OSError:
            # Worker pipes convert transport failures before they reach here.
            return

    def chat(self, req, prompt, anthropic, prepared, *, adapter=None, next_progress=None):
        cid = "chatcmpl-" + uuid.uuid4().hex
        header = {"id": cid, "created": int(time.time()), "model": MODEL}
        message = {"role": "assistant", "content": ""}
        parts = {"content": [], "reasoning_content": []}
        engine = self.server.engine
        if adapter is None and anthropic and req.get("stream"):
            adapter = OpenAIToAnthropicStreamAdapter(req_model=MODEL)
        last = time.monotonic()
        if next_progress is None:
            next_progress = last + PREFILL_PROGRESS_S

        def write(data):
            nonlocal last
            for wire in adapter.feed(data) if adapter else [data]:
                self.wfile.write(wire)
            last = time.monotonic()

        def progress(status, cached=None):
            nonlocal last, next_progress
            if status == "start" and req.get("stream"):
                self.start_stream()
            now = time.monotonic()
            heartbeat_due = now - last > 4
            # Only check between completed worker operations. A buffered reply
            # cannot discover cancellation from downstream writes.
            if heartbeat_due or status == "prefill" or (status == "decode" and not self.streaming):
                self.check_client()
            # Claude Code eventually ignores transport pings. Once cache reuse
            # is known, open the native message with accurate input usage.
            if status == "prefill" and self.streaming and adapter and now >= next_progress:
                if not adapter._started:
                    send({"role": "assistant"}, None, {
                        "prompt_tokens": len(prompt.ids),
                        "prompt_tokens_details": {"cached_tokens": cached},
                    })
                else:
                    for wire in adapter.prefill_progress():
                        self.wfile.write(wire)
                last = now
                next_progress = now + PREFILL_PROGRESS_S
            elif heartbeat_due:
                self.heartbeat(anthropic)
                last = time.monotonic()

        def send(delta, reason, usage):
            if self.streaming:
                chunk = {
                    **header,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                }
                if usage and (anthropic or reason):
                    chunk["usage"] = usage
                write(b"data: " + dump(chunk) + b"\n\n")
                if reason:
                    write(b"data: [DONE]\n\n")
                    if adapter:
                        for wire in adapter.finalize():
                            self.wfile.write(wire)
                return
            for key, val in delta.items():
                if key == "tool_calls":
                    message.setdefault(key, []).extend(
                        [{k: v for k, v in tc.items() if k != "index"} for tc in val]
                    )
                elif key in parts:
                    parts[key].append(val)
            if reason:
                message.update({k: "".join(v) for k, v in parts.items() if v})
                obj = {
                    **header,
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": reason}
                    ],
                    "usage": usage,
                }
                self.reply(
                    200,
                    openai_to_anthropic_response(obj, req_model=MODEL)
                    if anthropic
                    else obj,
                )

        # Engine clients with a simple progress(status) callback keep the
        # original contract. Only native streams need the cache hit count.
        report = (lambda keep, *_: progress("prefill", keep)) if adapter else None
        try:
            engine.generate(req, prompt, send, progress, prepared,
                            prefill_progress=report, guard_enabled=self.guard_enabled)
        except ReasoningLoop as exc:
            error = {"error": {"type": "api_error" if self.streaming else "invalid_request_error",
                               "code": "reasoning_loop", "message": LOOP_ERROR}}
            if anthropic:
                error["type"] = "error"
            if self.guard_requested:
                error["mirage_loop"] = exc.stats
            if self.streaming:
                prefix = b"event: error\n" if anthropic else b""
                self.wfile.write(prefix + b"data: " + dump(error) + b"\n\n")
            else:
                self.reply(400, error)


def main():
    global MODEL
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--hosts", nargs=4, required=True)
    p.add_argument("--listen", default="127.0.0.1:18971")
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument(
        "--tp4", action="store_true", help="Use the experimental sharded TP4/EP4 engine"
    )
    p.add_argument(
        "--v2", action="store_true", help="Use the V2 Turbo 1M TP4+DCP4 engine"
    )
    p.add_argument("--context", type=int)
    p.add_argument("--snapshots", type=int, default=4)
    p.add_argument("--dflash", action="store_true")
    p.add_argument(
        "--prefix-cache",
        action="store_true",
        help="Restore exact tool and leading system prefixes from worker-local NVMe",
    )
    p.add_argument("--containers", nargs=4)
    args = p.parse_args()
    if args.tp4 and args.v2:
        p.error("--tp4 and --v2 are mutually exclusive")
    engine = Pipeline
    if args.v2:
        from v2_pipeline import V2Pipeline

        engine = V2Pipeline
        MODEL = "kimi-k3.1-pro-v2"
    elif args.tp4:
        from tp_pipeline import TensorParallel

        engine = TensorParallel
        MODEL = "kimi-k3.1-pro-jangt-tp4"
    if args.context is None:
        args.context = 32768 if args.tp4 else 1 << 20
    key = args.key_file.read_bytes().strip()
    if not key:
        p.error("empty API key file")
    host, port = args.listen.rsplit(":", 1)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with ExitStack() as stack:
        tokenizer = Tokenizer(args.root / "raw")
        model = stack.enter_context(
            closing(
                engine(
                    args.hosts,
                    args.root,
                    args.context,
                    args.snapshots,
                    args.dflash,
                    args.containers,
                    args.prefix_cache,
                )
            )
        )
        vision = stack.enter_context(
            closing(Vision(args.root, args.containers[0] if args.containers else None))
        )
        server = stack.enter_context(ServingServer((host, int(port)), Handler))
        server.key = key
        server.engine = Engine(tokenizer, model, vision)
        print(f"{MODEL} ready, capacity={args.context} draft={args.dflash}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

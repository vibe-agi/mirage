"""Multi-Tenant Streaming LLM API Gateway (`miraged.gateway`).

Transparent zero-dependency HTTP/1.1 reverse proxy sitting in front of Mirage's active
inference frontend (GLM FP8 / GLM NVFP4 / DeepSeek V4.1 / EXL3) providing:
- Multi-tenant API Bearer / `x-api-key` authentication via SHA256 lookup against `tenants`
  (plus optional constant-time master key compatibility mapped to tenant `master`).
- Zero plaintext token persistence or logging.
- Full protocol support: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
  `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`).
- True streaming SSE forwarding (`Transfer-Encoding: chunked`, flushed per chunk) with
  automatic `stream_options.include_usage=true` injection for OpenAI chat streams.
- Exact per-request & per-tenant accounting:
  - Prompt tokens, KV prefix cached tokens (cache hit %), output tokens
  - True TTFT (first content/reasoning/tool delta), TPOT (ms/tok), Decode speed (tok/s),
    Effective Prefill speed (uncached prompt tok/s), Total duration, HTTP status & errors
  - Real-time in-flight request tracking by tenant.
"""
from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import math
import os
import queue
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from .anthropic_compat import (
    OpenAIToAnthropicStreamAdapter,
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    matches_failed_batch,
    openai_error_to_anthropic,
    openai_to_anthropic_response,
    tool_history,
    tool_loop_error,
)
from .evo_pipeline import derive_session_id
from .expert_memory import ExpertMemoryStore
from .reasoning_guard import (
    ENABLED as _LOOP_GUARD_ENABLED,
    LOOP_ERROR as _LOOP_ERROR,
    RepetitionGuard as _RepetitionGuard,
)

MAX_REQ_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB (supports base64 images & 1M-context payloads)
UPSTREAM_TIMEOUT_S = 1800.0            # Socket inactivity, independent of request lifetime
SSE_KEEPALIVE_S = 15.0                 # Emit keepalive & check client disconnect every 15s during silence
STREAM_PROGRESS_S = 60.0              # Parsed Anthropic events during long translated prefills
_HOP_BY_HOP = frozenset({
    "accept-encoding",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "x-mirage-cancel-on-fin",
    "x-mirage-loop-guard",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


def _read_chunked_body(rfile: Any, max_bytes: int) -> bytes:
    """Decode an HTTP/1.1 Transfer-Encoding: chunked request body with size cap."""
    out = bytearray()
    while True:
        size_line = rfile.readline(65536)
        if not size_line:
            raise ValueError("Truncated chunked request body")
        size_tok = size_line.split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_tok, 16)
        except ValueError as exc:
            raise ValueError("Invalid chunk size") from exc
        if chunk_len < 0:
            raise ValueError("Negative chunk size")
        if chunk_len == 0:
            while True:
                trailer = rfile.readline(65536)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            return bytes(out)
        if len(out) + chunk_len > max_bytes:
            raise OverflowError("Request payload too large")
        chunk = rfile.read(chunk_len)
        if len(chunk) != chunk_len:
            raise ValueError("Truncated chunk payload")
        out.extend(chunk)
        rfile.readline(65536)  # trailing CRLF


def _extract_client_token(headers: Any) -> str:
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    xkey = headers.get("x-api-key") or headers.get("X-API-Key") or ""
    if xkey.strip():
        return xkey.strip()
    return ""


def _read_key_file(path: str | None) -> str:
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


_SAMPLING_TRACE_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
)


def _extract_sampling_params(req_json: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(req_json, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _SAMPLING_TRACE_KEYS:
        val = req_json.get(key)
        if val is not None:
            out[key] = val
    return out


class _ClientDisconnected(Exception):
    """Downstream has gone away while the inference server is still working."""


def _client_disconnected(client: socket.socket, *, cancel_on_fin: bool = False) -> bool:
    """After the request body, only opted-in clients use a write FIN to cancel."""
    try:
        if client.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
            return True
        return cancel_on_fin and client.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


def _inference_response(conn: http.client.HTTPConnection, client: socket.socket, *, cancel_on_fin: bool = False):
    """Cancel an upstream blocked in getresponse() or a buffered body read.

    Keep the original socket since HTTPConnection detaches it for Connection:
    close. A timeout on the response's buffered reader would poison later reads.
    """
    upstream = conn.sock
    done = threading.Event()
    aborted = threading.Event()

    def watch() -> None:
        while not done.wait(0.25):
            if _client_disconnected(client, cancel_on_fin=cancel_on_fin):
                aborted.set()
                if upstream is not None:
                    try:
                        upstream.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return

    watcher = threading.Thread(target=watch, name="gw-client-watch", daemon=True)
    watcher.start()
    resp = None
    try:
        resp = conn.getresponse()
        if resp.status < 400 and "text/event-stream" in (resp.getheader("Content-Type") or "").lower():
            return resp, None  # The streaming reader takes over disconnect detection.
        return resp, resp.read()
    finally:
        done.set()
        watcher.join()
        if aborted.is_set():
            if resp is not None:
                resp.close()
            raise _ClientDisconnected("client disconnected while waiting for inference")


class _StreamMetricsTracker:
    """Incrementally parses OpenAI & Anthropic SSE chunks to extract exact usage, TTFT, and spec metrics."""

    MAX_CAPTURE_CHARS = 16384

    def __init__(
        self,
        endpoint: str,
        clock: Callable[[], float] = time.perf_counter,
        *,
        capture_text: bool = False,
        enable_loop_guard: bool = False,
        producer_guard: bool = False,
    ) -> None:
        self.endpoint = endpoint
        self._clock = clock
        self._capture_text = bool(capture_text)
        self._producer_guard = producer_guard
        self._guard = _RepetitionGuard() if enable_loop_guard and not producer_guard else None
        self._buf = bytearray()
        self.model: str = ""
        self.t_first_token: float | None = None
        self.t_last_token: float | None = None
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.generated_tokens: int = 0
        self.has_exact_usage: bool = False
        self._delta_chunks: int = 0
        self.mirage_spec: dict[str, Any] | None = None
        self._text_parts: list[str] = []
        self._text_len: int = 0
        self.reasoning_chars: int = 0
        self.has_answer = False
        self.hit_length_limit = False
        self.timings: dict[str, Any] | None = None
        self.loop_guard_reason: str | None = None
        self._response_part: tuple | None = None
        self.response_sequence = 0
        self.saw_done: bool = False
        self.saw_message_stop: bool = False
        self.response_terminal: str | None = None
        self._ended_with_blank: bool = True
        self._error_event = False
        self.stream_error: str | None = None

    def _append_text(self, text: Any) -> None:
        if isinstance(text, str) and text.strip():
            self.has_answer = True
        if not self._capture_text or not isinstance(text, str) or not text:
            return
        rem = self.MAX_CAPTURE_CHARS - self._text_len
        if rem <= 0:
            return
        frag = text[:rem]
        self._text_parts.append(frag)
        self._text_len += len(frag)

    def _observe_reasoning(self, text: Any) -> None:
        if not isinstance(text, str) or not text:
            return
        self.reasoning_chars += len(text)
        if self._guard is not None and not self.loop_guard_reason:
            hit = self._guard.observe("thinking", text)
            if hit:
                self.loop_guard_reason = hit

    def observe_loop_error(self, obj: dict[str, Any]) -> None:
        """Accept private counters only from a producer that acknowledged the guard."""
        stats = obj.get("mirage_loop")
        err = obj.get("error")
        if not (self._producer_guard and isinstance(stats, dict) and isinstance(err, dict)
                and err.get("code") == "reasoning_loop"):
            return
        reason = stats.get("reason")
        if not isinstance(reason, str) or not reason.startswith("thinking:"):
            return
        if any(type(stats.get(k)) is not int or not 0 <= stats[k] < 2**63
               for k in ("prompt_tokens", "cached_tokens", "generated_tokens", "reasoning_chars")):
            return
        self.prompt_tokens = stats["prompt_tokens"]
        self.cached_tokens = min(self.prompt_tokens, stats["cached_tokens"])
        self.generated_tokens = stats["generated_tokens"]
        self.reasoning_chars = stats["reasoning_chars"]
        self.has_exact_usage = True
        self.loop_guard_reason = reason

    def observe_buffered(self, doc: dict[str, Any]) -> None:
        """Apply the same block boundaries and completion rules to a JSON reply."""
        if self.endpoint == "/v1/messages":
            self.hit_length_limit = doc.get("stop_reason") == "max_tokens"
            for block in doc.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "thinking":
                    if self._guard:
                        self._guard.reset_block()
                    self._observe_reasoning(block.get("thinking"))
                elif block.get("type") == "tool_use" or (
                    block.get("type") == "text" and str(block.get("text") or "").strip()
                ):
                    self.has_answer = True
        elif self.endpoint == "/v1/chat/completions":
            for choice in doc.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                self.hit_length_limit |= choice.get("finish_reason") == "length"
                msg = choice.get("message")
                if not isinstance(msg, dict):
                    continue
                if self._guard:
                    self._guard.reset_block()
                self._observe_reasoning(msg.get("reasoning_content") or msg.get("reasoning"))
                if msg.get("tool_calls") or str(msg.get("content") or "").strip():
                    self.has_answer = True

    @property
    def response_text(self) -> str:
        return "".join(self._text_parts)

    def feed(self, chunk: bytes) -> bytes:
        """Observe full SSE lines and forward only their public fields."""
        self._buf.extend(chunk)
        out = bytearray()
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                return bytes(out)
            raw_line = bytes(self._buf[:idx + 1])
            del self._buf[: idx + 1]
            self._ended_with_blank = not raw_line.strip()
            out.extend(self._handle_line(raw_line))
            if self.loop_guard_reason and self._ended_with_blank:
                self._buf.clear()
                return bytes(out)

    def finalize(self) -> bytes:
        # Dispatch the last event to downstream SSE readers even when EOF
        # replaced the final line ending or the blank frame separator.
        if self._buf:
            return self.feed(b"\n\n")
        return b"" if self._ended_with_blank else self.feed(b"\n")

    def incomplete_reason(self) -> str | None:
        """Return an error reason if an inference SSE stream reached EOF without its protocol terminator."""
        if self.stream_error or self.loop_guard_reason:
            return None
        if self.endpoint == "/v1/messages":
            return None if self.saw_message_stop else "upstream stream incomplete: missing message_stop"
        if self.endpoint == "/v1/responses":
            return None if self.response_terminal else "upstream stream incomplete: missing response terminal event"
        if self.endpoint in ("/v1/chat/completions", "/v1/completions"):
            return None if self.saw_done else "upstream stream incomplete: missing [DONE]"
        return None

    def _mark_first_token(self) -> None:
        self.t_last_token = self._clock()
        if self.t_first_token is None:
            self.t_first_token = self.t_last_token

    def _handle_line(self, raw_line: bytes) -> bytes:
        line = raw_line.strip()
        if not line:
            self._error_event = False
        elif line.startswith(b"event:"):
            self._error_event = line[6:].strip() == b"error"
        if not line.startswith(b"data:"):
            return raw_line
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            if payload == b"[DONE]":
                self.saw_done = True
            return raw_line
        try:
            obj = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError:
            return raw_line
        if not isinstance(obj, dict):
            return raw_line
        self._observe_event(obj)
        private_loop = obj.pop("mirage_loop", None)
        if _strip_spec(obj) or private_loop is not None:
            ending = raw_line[len(raw_line.rstrip(b"\r\n")):]
            return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode() + ending
        return raw_line

    def _observe_event(self, obj: dict[str, Any]) -> None:
        if isinstance(obj.get("timings"), dict):
            self.timings = obj["timings"]
        if obj.get("model") and not self.model:
            self.model = str(obj["model"])

        # Detect in-stream upstream errors (OpenAI or Anthropic SSE).
        if self._error_event or obj.get("type") == "error" or (isinstance(obj.get("error"), dict) and not obj.get("choices")):
            self.observe_loop_error(obj)
            err_obj = obj.get("error")
            if isinstance(err_obj, dict):
                self.stream_error = str(err_obj.get("message") or err_obj.get("type") or "stream error")[:200]
            else:
                self.stream_error = str(err_obj or obj.get("message") or obj.get("code") or "stream error")[:200]
            return

        # --- Anthropic /v1/messages SSE ---
        ev_type = obj.get("type")
        if ev_type == "message_start":
            msg = obj.get("message") or {}
            if isinstance(msg, dict):
                if msg.get("model"):
                    self.model = str(msg["model"])
                self._apply_anthropic_usage(msg.get("usage"))
            return
        if ev_type == "content_block_start":
            if self._guard is not None:
                self._guard.reset_block()
            block = obj.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self.has_answer = True
            return
        if ev_type == "content_block_delta":
            delta = obj.get("delta") or {}
            if isinstance(delta, dict) and any(
                delta.get(k) for k in ("text", "thinking", "partial_json")
            ):
                self._mark_first_token()
                self._delta_chunks += 1
                self._append_text(delta.get("text"))
                self._observe_reasoning(delta.get("thinking"))
                if delta.get("partial_json"):
                    self.has_answer = True
            return
        if ev_type == "message_delta":
            delta = obj.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") == "max_tokens":
                self.hit_length_limit = True
            self._apply_anthropic_usage(obj.get("usage"))
            return
        if ev_type == "message_stop":
            self.saw_message_stop = True
            return

        # --- OpenAI /v1/responses SSE ---
        if self.endpoint == "/v1/responses":
            if type(obj.get("sequence_number")) is int:
                self.response_sequence = obj["sequence_number"] + 1
            if self._guard is not None:
                # Don't join separate items, summary parts or reasoning blocks
                # into a false cycle, even if they arrive in one network read.
                if ev_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                    part = (ev_type, obj.get("item_id"), obj.get("output_index"),
                            obj.get("content_index"), obj.get("summary_index"))
                    if part != self._response_part:
                        self._guard.reset_block()
                        self._response_part = part
                elif ev_type and self._response_part is not None:
                    self._response_part = None
        if ev_type in (
            "response.output_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.function_call_arguments.delta",
        ):
            if obj.get("delta"):
                self._mark_first_token()
                self._delta_chunks += 1
                if ev_type == "response.output_text.delta":
                    self._append_text(obj.get("delta"))
                elif ev_type in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                    self._observe_reasoning(obj.get("delta"))
            return
        if ev_type in (
            "response.completed",
            "response.incomplete",
            "response.done",
            "response.failed",
            "response.cancelled",
        ):
            self.response_terminal = ev_type
            resp = obj.get("response") or {}
            if isinstance(resp, dict):
                if resp.get("model"):
                    self.model = str(resp["model"])
                self._apply_openai_usage(resp.get("usage"))
                if ev_type == "response.failed" and not self.stream_error:
                    r_err = resp.get("error")
                    if isinstance(r_err, dict):
                        self.stream_error = str(r_err.get("message") or r_err.get("code") or "response.failed")[:200]
                    else:
                        self.stream_error = str(r_err or "response.failed")[:200]
            elif ev_type == "response.failed" and not self.stream_error:
                self.stream_error = "response.failed"
            return

        # --- OpenAI /v1/chat/completions & /v1/completions SSE ---
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0] or {}
            if isinstance(c0, dict):
                if c0.get("finish_reason") == "length":
                    self.hit_length_limit = True
                delta = c0.get("delta")
                if isinstance(delta, dict):
                    if (
                        delta.get("content")
                        or delta.get("reasoning_content")
                        or delta.get("reasoning")
                        or delta.get("tool_calls")
                    ):
                        self._mark_first_token()
                        self._delta_chunks += 1
                        self._observe_reasoning(delta.get("reasoning_content") or delta.get("reasoning"))
                        self._append_text(delta.get("content"))
                        if delta.get("tool_calls"):
                            self.has_answer = True
                        if self._guard is not None and (delta.get("content") or delta.get("tool_calls")):
                            self._guard.reset_block()
                elif c0.get("text"):
                    self._mark_first_token()
                    self._delta_chunks += 1
                    self._append_text(c0.get("text"))
        if obj.get("usage"):
            self._apply_openai_usage(obj.get("usage"))

    def _apply_anthropic_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        if any(k in usage for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")):
            inp = max(0, int(usage.get("input_tokens") or 0))
            c_read = max(0, int(usage.get("cache_read_input_tokens") or 0))
            c_create = max(0, int(usage.get("cache_creation_input_tokens") or 0))
            tot_prompt = inp + c_read + c_create
            if tot_prompt >= self.prompt_tokens:
                self.prompt_tokens = tot_prompt
            if c_read >= self.cached_tokens:
                self.cached_tokens = min(self.prompt_tokens, c_read)
            self.has_exact_usage = True
        if "output_tokens" in usage and usage["output_tokens"] is not None:
            out = max(0, int(usage["output_tokens"]))
            if out >= self.generated_tokens:
                self.generated_tokens = out
            self.has_exact_usage = True
        if isinstance(usage.get("mirage_spec"), dict):
            self.mirage_spec = dict(usage["mirage_spec"])

    def _apply_openai_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        if isinstance(usage.get("mirage_spec"), dict):
            self.mirage_spec = dict(usage["mirage_spec"])
        pt = usage.get("prompt_tokens")
        if pt is None:
            pt = usage.get("input_tokens")
        ct = usage.get("completion_tokens")
        if ct is None:
            ct = usage.get("output_tokens")
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        if cached is None:
            cached = usage.get("cached_tokens")
        if pt is not None:
            self.prompt_tokens = max(self.prompt_tokens, max(0, int(pt)))
            self.has_exact_usage = True
        if cached is not None:
            c_val = max(0, int(cached))
            if self.prompt_tokens > 0:
                c_val = min(self.prompt_tokens, c_val)
            self.cached_tokens = max(self.cached_tokens, c_val)
        if ct is not None:
            self.generated_tokens = max(self.generated_tokens, max(0, int(ct)))
            self.has_exact_usage = True


def _extract_json_usage(endpoint: str, payload: dict[str, Any]) -> tuple[str, int, int, int]:
    """Return `(model, prompt_tokens, cached_tokens, generated_tokens)` from a JSON response."""
    model = str(payload.get("model") or "")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return model, 0, 0, 0
    if endpoint.startswith("/v1/messages") or "cache_read_input_tokens" in usage:
        inp = max(0, int(usage.get("input_tokens") or 0))
        c_read = max(0, int(usage.get("cache_read_input_tokens") or 0))
        c_create = max(0, int(usage.get("cache_creation_input_tokens") or 0))
        out = max(0, int(usage.get("output_tokens") or 0))
        tot = inp + c_read + c_create
        return model, tot, min(tot, c_read), out
    pt = usage.get("prompt_tokens")
    if pt is None:
        pt = usage.get("input_tokens") or 0
    ct = usage.get("completion_tokens")
    if ct is None:
        ct = usage.get("output_tokens") or 0
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None:
        cached = usage.get("cached_tokens") or 0
    pt_i = max(0, int(pt))
    return model, pt_i, max(0, min(pt_i, int(cached))), max(0, int(ct))


def _strip_spec(payload: dict[str, Any]) -> bool:
    changed = False
    for obj in (payload, payload.get("message"), payload.get("response")):
        usage = obj.get("usage") if isinstance(obj, dict) else None
        if isinstance(usage, dict) and "mirage_spec" in usage:
            del usage["mirage_spec"]
            changed = True
    return changed


def _extract_mirage_spec(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None
    usage = payload.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("mirage_spec"), dict):
        return dict(usage["mirage_spec"])
    return None


def _extract_json_response_text(endpoint: str, payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return ""
    if endpoint.startswith("/v1/messages") or isinstance(payload.get("content"), list):
        parts = [
            str(blk.get("text") or "")
            for blk in (payload.get("content") or [])
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)[:16384]
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        c0 = choices[0]
        if isinstance(c0, dict):
            msg = c0.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"][:16384]
            if isinstance(c0.get("text"), str):
                return c0["text"][:16384]
    return ""


def _is_mid_conversation(req_json: dict[str, Any] | None) -> bool:
    """Return True if the request already contains assistant/tool turns or >= 3 non-system messages."""
    if not isinstance(req_json, dict):
        return False
    msgs = req_json.get("messages")
    if not isinstance(msgs, list):
        return False
    non_sys = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role in ("assistant", "tool"):
            return True
        if role not in ("system", "developer"):
            non_sys += 1
    return non_sys >= 3


def _sanitize_cache_key(val: Any) -> str:
    """Return a wire-safe printable-ASCII prompt_cache_key (1..256 chars, no CR/LF/NUL/non-ASCII)."""
    if not isinstance(val, str):
        return ""
    s = val.strip()
    if not s:
        return ""
    if all(0x21 <= ord(ch) <= 0x7E for ch in s):
        return s[:256]
    # Non-ASCII or whitespace/control chars: hash deterministically so HTTP headers never fail latin-1/CRLF
    return f"mirage:key:{hashlib.sha256(s.encode('utf-8', errors='replace')).hexdigest()[:24]}"


def derive_head_prefix_cache_key(
    tenant_id: str,
    model_family: str,
    req_json: dict[str, Any] | None,
) -> str:
    """Derive a stable S2.1 head-prefix cache key shared across main agent & spawned subagents.

    Anchors strictly on stable system/developer instructions + tool definitions (never mutates prompt tokens),
    so `dgpp-serve`'s `PrefixCache` + `DiskCache` pin and CoW-share the common system+tools prefix.
    """
    if not isinstance(req_json, dict):
        return ""
    existing = _sanitize_cache_key(req_json.get("prompt_cache_key"))
    if existing:
        return existing
    hasher = hashlib.sha256()
    has_part = False

    def _feed(text: str) -> None:
        nonlocal has_part
        s = text.strip()
        if not s:
            return
        if s.lstrip().startswith("x-anthropic-billing-header:"):
            lines = [ln for ln in s.splitlines() if not ln.lstrip().startswith("x-anthropic-billing-header:")]
            s = "\n".join(lines).strip()
            if not s:
                return
        if has_part:
            hasher.update(b"\n\x1f\n")
        hasher.update(s.encode("utf-8", errors="replace"))
        has_part = True

    # Anthropic `system` or OpenAI /v1/responses `instructions`
    for sk in ("system", "instructions"):
        sv = req_json.get(sk)
        if isinstance(sv, str):
            _feed(sv)
        elif isinstance(sv, list):
            for blk in sv[:32]:
                if isinstance(blk, str):
                    _feed(blk)
                elif isinstance(blk, dict) and isinstance(blk.get("text"), str):
                    _feed(blk["text"])
    # OpenAI system / developer leading messages
    msgs = req_json.get("messages")
    if isinstance(msgs, list):
        for m in msgs[:4]:
            if not isinstance(m, dict):
                continue
            if m.get("role") not in ("system", "developer"):
                break
            mc = m.get("content")
            if isinstance(mc, str):
                _feed(mc)
            elif isinstance(mc, list):
                for blk in mc[:32]:
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                        _feed(blk["text"])
    # Tool definitions (names + parameter schemas are identical across subagents)
    tools = req_json.get("tools") or req_json.get("functions")
    if isinstance(tools, list) and tools:
        try:
            _feed(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        except (TypeError, ValueError):
            _feed(f"tools:{len(tools)}")
    if not has_part:
        return ""
    h = hasher.hexdigest()[:16]
    safe_tid = "".join(c if c.isalnum() or c in "-_." else "_" for c in (tenant_id or "shared"))[:48] or "shared"
    safe_fam = "".join(c if c.isalnum() or c in "-_." else "_" for c in (model_family or "generic"))[:24] or "generic"
    return f"mirage:{safe_tid}:{safe_fam}:{h}"


def _inject_playbook_into_request(endpoint: str, req_json: dict[str, Any], playbook: str) -> bool:
    """Deterministically append a session-pinned Playbook to the system prompt (returns True if mutated)."""
    if not playbook:
        return False
    marker = ExpertMemoryStore.PLAYBOOK_MARKER
    if endpoint in ("/v1/messages", "/v1/messages/count_tokens"):
        sys_val = req_json.get("system")
        if isinstance(sys_val, str):
            if marker in sys_val:
                return False
            req_json["system"] = f"{sys_val}\n\n{playbook}" if sys_val else playbook
            return True
        if isinstance(sys_val, list):
            for blk in sys_val:
                if isinstance(blk, dict) and marker in str(blk.get("text") or ""):
                    return False
                if isinstance(blk, str) and marker in blk:
                    return False
            req_json["system"] = list(sys_val) + [{"type": "text", "text": playbook}]
            return True
        if not sys_val:
            req_json["system"] = playbook
            return True
        return False
    if endpoint == "/v1/chat/completions":
        msgs = req_json.get("messages")
        if not isinstance(msgs, list):
            return False
        if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") in ("system", "developer"):
            c = msgs[0].get("content")
            if isinstance(c, str):
                if marker in c:
                    return False
                new_msgs = list(msgs)
                new_msgs[0] = {**msgs[0], "content": f"{c}\n\n{playbook}" if c else playbook}
                req_json["messages"] = new_msgs
                return True
            if isinstance(c, list):
                for blk in c:
                    if isinstance(blk, dict) and marker in str(blk.get("text") or ""):
                        return False
                new_msgs = list(msgs)
                new_msgs[0] = {**msgs[0], "content": list(c) + [{"type": "text", "text": f"\n\n{playbook}"}]}
                req_json["messages"] = new_msgs
                return True
            return False
        req_json["messages"] = [{"role": "system", "content": playbook}] + list(msgs)
        return True
    return False


def compute_speed_metrics(
    *,
    is_stream: bool,
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    t_start: float,
    t_first_token: float | None,
    t_end: float,
    t_last_token: float | None = None,
    engine_timings: dict[str, Any] | None = None,
    delta_count: int | None = None,
) -> tuple[float | None, float | None, float | None, float | None, float]:
    """Compute `(ttft_s, tpot_ms, decode_tok_s, prefill_tok_s, total_s)` cleanly."""
    total_s = max(1e-6, t_end - t_start)
    ttft_s: float | None = None
    tpot_ms: float | None = None
    decode_tok_s: float | None = None
    prefill_tok_s: float | None = None

    uncached = max(0, prompt_tokens - cached_tokens)
    if is_stream and t_first_token is not None:
        ttft_s = max(1e-4, t_first_token - t_start)
        # A buffered tool call may deliver every token in one delta. The
        # interval until EOF measures transport teardown, not generation.
        decode_s = max(0.0, (t_last_token if t_last_token is not None else t_end) - t_first_token)
        buffered = delta_count is not None and delta_count <= 2 and generated_tokens > delta_count
        if generated_tokens >= 2 and decode_s >= 0.005 and not buffered:
            decode_tok_s = round((generated_tokens - 1) / decode_s, 3)
            tpot_ms = round((decode_s * 1000.0) / (generated_tokens - 1), 3)
        if ttft_s >= 0.005 and uncached >= 8:
            prefill_tok_s = round(uncached / ttft_s, 2)
        ttft_s = round(ttft_s, 4)
    else:
        if generated_tokens <= 1 and generated_tokens > 0:
            ttft_s = round(total_s, 4)
            if total_s >= 0.005 and uncached >= 8:
                prefill_tok_s = round(uncached / total_s, 2)
        if generated_tokens >= 1 and total_s >= 0.005:
            decode_tok_s = round(generated_tokens / total_s, 3)
            tpot_ms = round((total_s * 1000.0) / generated_tokens, 3)

    # dgpp's final usage event carries the time between generated tokens,
    # independent of how tool arguments or other SSE deltas were buffered.
    if engine_timings and engine_timings.get("predicted_n") == generated_tokens and generated_tokens > 1:
        rate = engine_timings.get("predicted_per_second")
        if type(rate) in (float, int) and 0 < rate < math.inf:
            decode_tok_s = round(rate, 3)
            tpot_ms = round(1000.0 / rate, 3)
    return ttft_s, tpot_ms, decode_tok_s, prefill_tok_s, round(total_s, 4)


class GatewayState:
    """Shared thread-safe runtime state for the Multi-Tenant Streaming Gateway."""

    def __init__(
        self,
        daemon: Any,
        *,
        listen_host: str,
        listen_port: int,
        upstream: str,
        upstream_key: str = "",
        upstream_key_file: str | None = None,
        perf_clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.daemon = daemon
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.upstream = upstream.replace("http://", "").replace("https://", "").rstrip("/")
        if ":" in self.upstream:
            u_host, u_port = self.upstream.rsplit(":", 1)
            self.upstream_host = u_host
            self.upstream_port = int(u_port)
        else:
            self.upstream_host = self.upstream
            self.upstream_port = 80
        self._static_key = upstream_key
        self._key_file = upstream_key_file
        self._perf = perf_clock
        self._wall = wall_clock
        self._lock = threading.Lock()
        self._in_flight: dict[str, dict[str, Any]] = {}
        self._loop_fallbacks: dict[bytes, float] = {}
        self.loop_fallback_blocked: int = 0
        self.loop_stream_retries: int = 0
        self.incomplete_streams: int = 0

    def loop_fallback(self, tenant_id: str, recipe_id: str, session: str, body: dict[str, Any] | None,
                      *, record: bool = False) -> bool:
        """Match a confirmed reasoning loop independently of the delivery mode."""
        if not session or not body:
            return False
        if not record:
            with self._lock:
                if not self._loop_fallbacks or max(self._loop_fallbacks.values()) <= self._perf():
                    return False
        # Retain only a digest. Preserve tool and nested argument order and all
        # sampling parameters. No work for ordinary successful streams.
        digest = hashlib.sha256()
        payload = [tenant_id, recipe_id, session, {k: body[k] for k in sorted(body) if k != "stream"}]
        for part in json.JSONEncoder(separators=(",", ":")).iterencode(payload):
            digest.update(part.encode())
        key = digest.digest()
        with self._lock:
            now = self._perf()
            if not record:
                return self._loop_fallbacks.get(key, now) > now
            if len(self._loop_fallbacks) >= 64:
                del self._loop_fallbacks[next(iter(self._loop_fallbacks))]
            self._loop_fallbacks[key] = now + 15
            return False

    def upstream_key(self) -> str:
        if self._static_key:
            return self._static_key
        return _read_key_file(self._key_file)

    def info(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "listen": f"{self.listen_host}:{self.listen_port}",
            "url": f"http://{self.listen_host}:{self.listen_port}",
            "openai_base_url": f"http://{self.listen_host}:{self.listen_port}/v1",
            "anthropic_base_url": f"http://{self.listen_host}:{self.listen_port}",
            "upstream": f"http://{self.upstream_host}:{self.upstream_port}",
            "upstream_key_configured": bool(self.upstream_key()),
        }

    def authenticate(self, raw_token: str) -> tuple[dict[str, Any] | None, int, str]:
        """Validate bearer/x-api-key token -> `(tenant_dict, http_code, err_msg)`."""
        if not raw_token:
            return None, 401, "Missing API key (provide Authorization: Bearer <token> or x-api-key)"
        tenant = self.daemon.tenants.resolve_token(raw_token)
        if tenant is not None:
            if tenant.get("status") != "active":
                return None, 403, f"API token for tenant '{tenant['tenant_id']}' is disabled"
            return tenant, 200, ""
        up_key = self.upstream_key()
        if up_key and hmac.compare_digest(raw_token, up_key):
            return {
                "tenant_id": "master",
                "label": "Cluster Master Key",
                "learning_mode": "off",
                "status": "active",
                "token_fingerprint": "master-key",
            }, 200, ""
        return None, 401, "Invalid API key"

    def track_start(
        self,
        *,
        tenant_id: str,
        tenant_label: str,
        recipe_id: str,
        model: str,
        endpoint: str,
        stream: bool,
        client_ip: str,
        repeated_batches: int = 0,
    ) -> str:
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        with self._lock:
            if self.daemon.switching.is_set():
                return ""
            self._in_flight[req_id] = {
                "req_id": req_id,
                "tenant_id": tenant_id,
                "tenant_label": tenant_label,
                "recipe_id": recipe_id,
                "model": model,
                "endpoint": endpoint,
                "stream": stream,
                "client_ip": client_ip,
                "started_ts": self._wall(),
                "repeated_batches": repeated_batches,
            }
        return req_id

    def track_end(self, req_id: str) -> None:
        with self._lock:
            self._in_flight.pop(req_id, None)

    def list_in_flight(self) -> list[dict[str, Any]]:
        now = self._wall()
        with self._lock:
            items = []
            for v in self._in_flight.values():
                row = dict(v)
                row["elapsed_s"] = round(max(0.0, now - float(v["started_ts"])), 2)
                items.append(row)
        items.sort(key=lambda x: x["started_ts"])
        return items


def make_gateway_server(
    daemon: Any,
    host: str,
    port: int,
    *,
    upstream: str | None = None,
    upstream_key: str = "",
    upstream_key_file: str | None = None,
) -> tuple[ThreadingHTTPServer, GatewayState]:
    """Create a threaded HTTP/1.1 streaming multi-tenant LLM API Gateway server."""
    target_upstream = upstream or str(daemon.cluster.get("frontend") or "127.0.0.1:18971")
    gw = GatewayState(
        daemon,
        listen_host=host,
        listen_port=port,
        upstream=target_upstream,
        upstream_key=upstream_key,
        upstream_key_file=upstream_key_file,
    )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _send_auth_error(self, path: str, code: int, msg: str) -> None:
            if path.startswith("/v1/messages"):
                err_type = "authentication_error" if code == 401 else "permission_error"
                self._send_json(code, {"type": "error", "error": {"type": err_type, "message": msg}})
            else:
                err_type = "authentication_error" if code == 401 else "permission_error"
                self._send_json(code, {"error": {"message": msg, "type": err_type, "code": code}})

        def _send_client_error(self, path: str, code: int, msg: str) -> None:
            if path.startswith("/v1/messages"):
                self._send_json(code, openai_error_to_anthropic(code, json.dumps({"error": {"message": msg}})))
            else:
                self._send_json(code, {"error": {"message": msg, "code": code}})

        def _client_ip(self) -> str:
            return str(self.client_address[0]) if self.client_address else ""

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Allow", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path in ("/health", "/healthz"):
                ov_h = daemon.health.latest if hasattr(daemon, "health") else {}
                self._send_json(200, {
                    "status": "ok",
                    "gateway": gw.info(),
                    "active_recipe_id": daemon.active_recipe_id(),
                    "upstream_health": ov_h.get("status", "unknown"),
                    "in_flight": len(gw.list_in_flight()),
                })
                return
            self._proxy_request("GET")

        def do_POST(self) -> None:
            self._proxy_request("POST")

        def _proxy_request(self, method: str) -> None:
            t_start = gw._perf()
            wall_ts = gw._wall()
            parsed = urllib.parse.urlsplit(self.path)
            endpoint = parsed.path
            raw_token = _extract_client_token(self.headers)
            tenant, auth_code, auth_err = gw.authenticate(raw_token)
            if tenant is None:
                self._send_auth_error(endpoint, auth_code, auth_err)
                return

            body_bytes = b""
            req_json: dict[str, Any] | None = None
            is_stream = False
            req_model = ""
            if method == "POST":
                te = (self.headers.get("Transfer-Encoding") or "").lower()
                if "chunked" in te:
                    try:
                        body_bytes = _read_chunked_body(self.rfile, MAX_REQ_BODY_BYTES)
                    except OverflowError:
                        self._send_client_error(endpoint, 413, "Request payload too large")
                        return
                    except ValueError as exc:
                        self._send_client_error(endpoint, 400, str(exc))
                        return
                else:
                    try:
                        length = int(self.headers.get("Content-Length") or "0")
                    except ValueError:
                        self._send_client_error(endpoint, 400, "Invalid Content-Length")
                        return
                    if length < 0 or length > MAX_REQ_BODY_BYTES:
                        self._send_client_error(endpoint, 413, "Request payload too large")
                        return
                    if length > 0:
                        body_bytes = self.rfile.read(length)
                        if len(body_bytes) < length:
                            self._send_client_error(endpoint, 400, "Incomplete request body")
                            return
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype == "application/json" and body_bytes:
                    try:
                        parsed_body = json.loads(body_bytes.decode("utf-8"))
                        if isinstance(parsed_body, dict):
                            req_json = parsed_body
                            req_model = str(req_json.get("model") or "")
                            is_stream = req_json.get("stream") is True
                    except (UnicodeDecodeError, ValueError):
                        pass

            active_rcp = daemon.detect_active_recipe()
            recipe_id = active_rcp["recipe_id"] if active_rcp else (daemon.active_recipe_id() or "unknown")
            model_family = active_rcp["model_family"] if active_rcp else "generic"
            rprof = (active_rcp.get("runtime_profile") or {}) if isinstance(active_rcp, dict) else {}
            prefer_translate = bool(rprof.get("openai_only")) or rprof.get("anthropic_compat") == "translate"
            served_model = str((active_rcp or {}).get("served_model") or "")
            if not req_model and active_rcp:
                req_model = served_model or recipe_id

            # Resolve canonical base-model aliases (e.g. "ergo", "glm-5.3-flash", "deepseek-v4.1-flash")
            # configured in Studio so clients keep a single stable model name while operators swap quants.
            alias_name, alias_rcp = (
                daemon.resolve_model_alias(req_model) if hasattr(daemon, "resolve_model_alias") else (None, None)
            )
            # Counts use the same model and prompt, without pinning a new
            # Playbook or creating a billable inference request.
            counting = endpoint in ("/v1/chat/completions/count_tokens", "/v1/messages/count_tokens")
            prompt_endpoint = endpoint.removesuffix("/count_tokens") if counting else endpoint
            is_model_endpoint = method == "POST" and prompt_endpoint in (
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/responses",
                "/v1/messages",
            )
            # Fail fast with HTTP 404 instead of silently serving the wrong model when a client
            # requests an alias or explicit registered recipe that is NOT currently active.
            if is_model_endpoint and active_rcp is not None and recipe_id and recipe_id != "unknown":
                if alias_name is not None:
                    target_rid = str(alias_rcp.get("recipe_id") or "") if isinstance(alias_rcp, dict) else ""
                    if not target_rid or target_rid != recipe_id:
                        self._send_client_error(
                            endpoint,
                            404,
                            f"Model alias '{alias_name}' targets recipe '{target_rid or 'missing'}' "
                            f"which is inactive (active: '{recipe_id}'). "
                            f"Switch in Mirage Studio (Models -> Map & Activate) or run 'mirage-ctl use {target_rid}'.",
                        )
                        return
                elif req_model and req_model != recipe_id and req_model != served_model and not req_model.lower().startswith("claude-"):
                    for other in daemon.models.list_recipes():
                        if other.get("status") == "archived":
                            continue
                        orid = str(other.get("recipe_id") or "")
                        osrv = str(other.get("served_model") or "")
                        if orid != recipe_id and req_model in (orid, osrv) and osrv != served_model:
                            self._send_client_error(
                                endpoint,
                                404,
                                f"Model '{req_model}' belongs to inactive recipe '{orid}' "
                                f"(active: '{recipe_id}'). Switch in Mirage Studio or run 'mirage-ctl use {orid}'.",
                            )
                            return

            upstream_model = req_model
            if served_model:
                lm = req_model.lower()
                if alias_name is not None:
                    upstream_model = served_model
                elif prefer_translate and (
                    not req_model
                    or endpoint in ("/v1/messages", "/v1/messages/count_tokens")
                    or lm.startswith("claude-")
                    or req_model == recipe_id
                    or "/" in req_model
                ):
                    upstream_model = served_model
                elif lm.startswith("claude-") or req_model == recipe_id:
                    upstream_model = served_model

            learning_mode = str(tenant.get("learning_mode") or "off").strip().lower()
            eff_tid = "shared" if learning_mode == "shared" else str(tenant.get("tenant_id") or "shared")
            session_id = (
                derive_session_id(eff_tid, req_json)
                if (req_json is not None and method == "POST" and is_model_endpoint)
                else ""
            )

            playbook_used_ids: list[str] = []
            if req_json is not None and method == "POST":
                mutated = False
                if (
                    learning_mode != "off"
                    and prompt_endpoint in ("/v1/chat/completions", "/v1/messages")
                    and hasattr(daemon, "expert_memory")
                    and daemon.expert_memory is not None
                ):
                    try:
                        playbook, used_ids = daemon.expert_memory.playbook_for_session(
                            eff_tid,
                            session_id,
                            is_mid_conversation=_is_mid_conversation(req_json),
                            pin_if_missing=not counting,
                        )
                        if playbook and _inject_playbook_into_request(prompt_endpoint, req_json, playbook):
                            mutated = True
                            playbook_used_ids = used_ids
                    except Exception:
                        pass
                if endpoint in ("/v1/chat/completions", "/v1/completions") and is_stream:
                    sopt = req_json.get("stream_options")
                    if not isinstance(sopt, dict) or "include_usage" not in sopt:
                        req_json["stream_options"] = {**(sopt if isinstance(sopt, dict) else {}), "include_usage": True}
                        mutated = True
                if (
                    is_model_endpoint
                    and upstream_model
                    and req_json.get("model") != upstream_model
                ):
                    req_json["model"] = upstream_model
                    mutated = True
                if mutated:
                    body_bytes = json.dumps(req_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

            is_inference = is_model_endpoint and not counting
            fin_values = self.headers.get_all("X-Mirage-Cancel-On-Fin", ())
            cancel_on_fin = is_inference and len(fin_values) == 1 and fin_values[0].strip(" \t") == "1"
            claude_session = self.headers.get("X-Claude-Code-Session-Id") if endpoint == "/v1/messages" else None
            matched_loop_retry = bool(
                _LOOP_GUARD_ENABLED and is_inference and claude_session
                and gw.loop_fallback(tenant["tenant_id"], recipe_id, claude_session, req_json)
            )
            if matched_loop_retry:
                kind = "stream_retry" if is_stream else "non_stream_retry"
                with gw._lock:
                    gw.loop_fallback_blocked += 1
                    if is_stream:
                        gw.loop_stream_retries += 1
                try:
                    daemon.store.add_request(
                        ts=wall_ts,
                        tenant_id=tenant["tenant_id"],
                        recipe_id=recipe_id,
                        model=served_model or req_model or recipe_id,
                        endpoint=endpoint,
                        stream=is_stream,
                        status="loop_fallback",
                        total_s=round(max(1e-6, gw._perf() - t_start), 4),
                        client_ip=self._client_ip(),
                        error_msg=f"loop_fallback:blocked_{kind}",
                    )
                except Exception:
                    pass
                sys.stderr.write(
                    f"[miraged.gateway] loop_fallback blocked recipe={recipe_id} "
                    f"endpoint={endpoint} stream={is_stream}\n"
                )
                sys.stderr.flush()
                self._send_client_error(endpoint, 400, _LOOP_ERROR)
                return
            translate_anthropic = (
                method == "POST" and endpoint == "/v1/messages" and req_json is not None and prefer_translate
            )

            # Only inject JSON prompt_cache_key into `dgpp-serve` recipes (Ergo & dgpp EXL3 DeepSeek);
            # never pollute vLLM (`glm53_flash`) or Rust `deepseek_v41_agent` slot affinity!
            is_dgpp_engine = bool(
                model_family == "ergo"
                or (isinstance(active_rcp, dict) and (active_rcp.get("deploy") or {}).get("metrics_path") == "/metrics/prometheus")
            )
            count_chat = (is_dgpp_engine and prefer_translate and method == "POST"
                          and endpoint == "/v1/messages/count_tokens" and req_json is not None)
            client_hdr_cache_key = _sanitize_cache_key(self.headers.get("X-Prompt-Cache-Key"))
            has_valid_json_key = (
                isinstance(req_json, dict)
                and isinstance(req_json.get("prompt_cache_key"), str)
                and bool(req_json["prompt_cache_key"].strip())
            )
            auto_cache_key = ""
            client_sampling = _extract_sampling_params(req_json) if is_inference else {}
            # Omitted sampling fields inherit the active model's own defaults.
            if is_inference and req_json is not None:
                auto_cache_key = client_hdr_cache_key or derive_head_prefix_cache_key(eff_tid, model_family, req_json)
                if not translate_anthropic and endpoint in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
                    if (
                        auto_cache_key
                        and is_dgpp_engine
                        and not has_valid_json_key
                        and ("prompt_cache_key" not in req_json or req_json.get("prompt_cache_key") is None)
                    ):
                        req_json["prompt_cache_key"] = auto_cache_key
                        body_bytes = json.dumps(req_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

            def _build_upstream_payload(do_translate: bool) -> tuple[str, bytes]:
                if do_translate and req_json is not None:
                    oai_req = anthropic_to_openai_request(
                        req_json,
                        default_model=served_model or req_model,
                        override_model=upstream_model or served_model,
                    )
                    if auto_cache_key and is_dgpp_engine and not (isinstance(oai_req.get("prompt_cache_key"), str) and oai_req["prompt_cache_key"].strip()):
                        oai_req["prompt_cache_key"] = auto_cache_key
                    if is_dgpp_engine and model_family == "deepseek_v41":
                        output_config = req_json.get("output_config")
                        effort = output_config.get("effort") if isinstance(output_config, dict) else None
                        if effort in ("minimal", "low", "medium", "high", "xhigh", "max") and (
                            oai_req.get("chat_template_kwargs", {}).get("enable_thinking") is not False
                        ):
                            oai_req["reasoning_effort"] = effort
                        for key in ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p"):
                            if key in client_sampling:
                                oai_req[key] = client_sampling[key]
                    return (
                        "/v1/chat/completions/count_tokens" if count_chat else "/v1/chat/completions",
                        json.dumps(oai_req, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    )
                return self.path, body_bytes

            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in _HOP_BY_HOP or kl in ("authorization", "x-api-key", "x-mirage-tenant", "x-mirage-learning-mode", "x-prompt-cache-key"):
                    continue
                fwd_headers[k] = v
            fwd_headers["X-Mirage-Learning-Mode"] = learning_mode
            native_kimi = is_inference and model_family == "kimi_k31" and not translate_anthropic
            if native_kimi:
                fwd_headers["X-Mirage-Loop-Guard"] = "1" if _LOOP_GUARD_ENABLED else "0"
            if learning_mode != "off":
                fwd_headers["X-Mirage-Tenant"] = eff_tid
            if auto_cache_key:
                fwd_headers["X-Prompt-Cache-Key"] = auto_cache_key
            up_key = gw.upstream_key()
            if up_key:
                fwd_headers["Authorization"] = f"Bearer {up_key}"
                fwd_headers["x-api-key"] = up_key
            up_path, up_body = _build_upstream_payload(translate_anthropic or count_chat)
            if method == "POST":
                fwd_headers["Content-Length"] = str(len(up_body))

            req_id = ""
            failed_batch, repeated_batches = (), 0
            if _LOOP_GUARD_ENABLED and is_inference and endpoint == "/v1/messages" and req_json:
                failed_batch, repeated_batches = tool_history(req_json)
            if is_inference:
                req_id = gw.track_start(
                    tenant_id=tenant["tenant_id"],
                    tenant_label=tenant["label"],
                    recipe_id=recipe_id,
                    model=req_model,
                    endpoint=endpoint,
                    stream=is_stream,
                    client_ip=self._client_ip(),
                    repeated_batches=repeated_batches,
                )
                if not req_id:
                    self._send_client_error(endpoint, 503, "Model switch in progress. Please retry shortly.")
                    return

            conn: http.client.HTTPConnection | None = None
            resp: http.client.HTTPResponse | None = None
            status_str = "ok"
            err_msg: str | None = None
            resp_model = req_model
            prompt_toks = 0
            cached_toks = 0
            gen_toks = 0
            t_first_tok: float | None = None
            t_last_tok: float | None = None
            engine_timings: dict[str, Any] | None = None
            delta_count: int | None = None
            reasoning_tokens: int | None = None
            mirage_spec: dict[str, Any] | None = None
            resp_text = ""
            reasoning_chars = 0
            loop_guard_reason: str | None = None
            headers_sent = False
            request_recorded = False
            recorded_decode_tok_s: float | None = None

            def _record_request_once() -> None:
                nonlocal request_recorded, recorded_decode_tok_s
                if request_recorded or not is_inference:
                    return
                request_recorded = True
                t_end = gw._perf()
                ttft_s, tpot_ms, decode_tok_s, prefill_tok_s, total_s = compute_speed_metrics(
                    is_stream=is_stream,
                    prompt_tokens=prompt_toks,
                    cached_tokens=cached_toks,
                    generated_tokens=gen_toks,
                    t_start=t_start,
                    t_first_token=t_first_tok,
                    t_last_token=t_last_tok,
                    t_end=t_end,
                    engine_timings=engine_timings,
                    delta_count=delta_count,
                )
                if status_str != "ok":
                    decode_tok_s = tpot_ms = prefill_tok_s = None
                recorded_decode_tok_s = decode_tok_s
                try:
                    daemon.store.add_request(
                        ts=wall_ts,
                        tenant_id=tenant["tenant_id"],
                        recipe_id=recipe_id,
                        model=served_model or resp_model or req_model or recipe_id,
                        endpoint=endpoint,
                        stream=is_stream,
                        status=status_str,
                        prompt_tokens=prompt_toks,
                        cached_tokens=cached_toks,
                        generated_tokens=gen_toks,
                        prefill_tok_s=prefill_tok_s,
                        decode_tok_s=decode_tok_s,
                        ttft_s=ttft_s,
                        tpot_ms=tpot_ms,
                        total_s=total_s,
                        client_ip=self._client_ip(),
                        error_msg=err_msg,
                    )
                except Exception:
                    pass

            try:
                conn = http.client.HTTPConnection(gw.upstream_host, gw.upstream_port, timeout=UPSTREAM_TIMEOUT_S)
                conn.request(method, up_path, body=up_body if method == "POST" else None, headers=fwd_headers)
                if is_inference:
                    resp, buffered_body = _inference_response(conn, self.connection, cancel_on_fin=cancel_on_fin)
                else:
                    resp, buffered_body = conn.getresponse(), None
                up_status = resp.status

                # Automatic zero-config fallback if upstream (e.g. dgpp-serve) does not expose /v1/messages
                if (
                    not translate_anthropic
                    and method == "POST"
                    and endpoint == "/v1/messages"
                    and req_json is not None
                    and up_status == 404
                ):
                    conn.close()
                    translate_anthropic = True
                    up_path, up_body = _build_upstream_payload(True)
                    fwd_headers["Content-Length"] = str(len(up_body))
                    conn = http.client.HTTPConnection(gw.upstream_host, gw.upstream_port, timeout=UPSTREAM_TIMEOUT_S)
                    conn.request("POST", up_path, body=up_body, headers=fwd_headers)
                    resp, buffered_body = _inference_response(conn, self.connection, cancel_on_fin=cancel_on_fin)
                    up_status = resp.status
                elif (
                    method == "POST"
                    and endpoint == "/v1/messages/count_tokens"
                    and req_json is not None
                    and up_status == 404
                ):
                    # Engines predating chat counts have no such route. Never
                    # turn an explicit model error into a successful estimate.
                    missing = resp.read()
                    if count_chat and b'"model_not_found"' in missing:
                        self._send_json(404, openai_error_to_anthropic(404, missing))
                        return
                    self._send_json(
                        200,
                        {"input_tokens": estimate_anthropic_input_tokens(req_json)},
                        extra_headers={"X-Mirage-Tenant": tenant["tenant_id"], "X-Mirage-Compat": "anthropic-estimate"},
                    )
                    return
                if count_chat and up_status >= 400:
                    self._send_json(up_status, openai_error_to_anthropic(up_status, resp.read()))
                    return

                up_ctype = resp.getheader("Content-Type") or "application/json"
                is_sse_resp = "text/event-stream" in up_ctype.lower()
                producer_guard = (native_kimi and not translate_anthropic and _LOOP_GUARD_ENABLED
                                  and resp.getheader("X-Mirage-Loop-Guard") == "1")

                if up_status >= 400:
                    status_str = f"http_{up_status}"

                if not translate_anthropic:
                    failed_batch = ()
                if is_sse_resp and up_status < 400:
                    tracker = _StreamMetricsTracker(
                        endpoint,
                        clock=gw._perf,
                        capture_text=(learning_mode != "off"),
                        enable_loop_guard=_LOOP_GUARD_ENABLED and is_inference,
                        producer_guard=producer_guard,
                    )
                    adapter = (
                        OpenAIToAnthropicStreamAdapter(req_model=req_model, echo_model=alias_name or "",
                                                       failed_batch=failed_batch)
                        if translate_anthropic
                        else None
                    )
                    self.send_response(up_status)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8" if translate_anthropic else up_ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.send_header("X-Mirage-Tenant", tenant["tenant_id"])
                    self.send_header("X-Mirage-Recipe", recipe_id)
                    if alias_name:
                        self.send_header("X-Mirage-Model-Alias", f"{alias_name}->{recipe_id}")
                    if translate_anthropic:
                        self.send_header("X-Mirage-Compat", "anthropic-to-openai")
                    for hdr in ("x-request-id", "anthropic-request-id"):
                        hv = resp.getheader(hdr)
                        if hv:
                            self.send_header(hdr, hv)
                    self.end_headers()
                    headers_sent = True

                    last_write = gw._perf()
                    next_progress = last_write + STREAM_PROGRESS_S

                    def _write_chunk(data: bytes) -> None:
                        nonlocal last_write, next_progress
                        if not data:
                            return
                        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        last_write = gw._perf()
                        if adapter is not None and not data.startswith((b":", b"event: ping")):
                            next_progress = last_write + STREAM_PROGRESS_S

                    def _emit_sse_error(http_code: int, message: str, *, oai_type: str, resp_code: str) -> None:
                        nonlocal err_msg
                        prefix = b"" if tracker._ended_with_blank else b"\n"
                        # A broken HTTP trailer cannot revoke an SSE terminal event.
                        if tracker.stream_error or (is_inference and tracker.incomplete_reason() is None):
                            err_msg = tracker.stream_error or err_msg
                            ev = prefix
                        elif translate_anthropic or endpoint.startswith("/v1/messages"):
                            env = openai_error_to_anthropic(http_code, json.dumps({"error": {"message": message}}))
                            ev = prefix + b"event: error\ndata: " + json.dumps(env, separators=(",", ":")).encode("utf-8") + b"\n\n"
                        elif endpoint == "/v1/responses":
                            env = {
                                "type": "error",
                                "code": resp_code,
                                "message": message,
                                "param": None,
                                "sequence_number": tracker.response_sequence,
                            }
                            ev = prefix + b"event: error\ndata: " + json.dumps(env, separators=(",", ":")).encode("utf-8") + b"\n\n"
                        else:
                            env = {"error": {"message": message, "type": oai_type}}
                            ev = prefix + b"data: " + json.dumps(env, separators=(",", ":")).encode("utf-8") + b"\n\n"
                        try:
                            _write_chunk(ev)
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except OSError:
                            pass

                    # Dedicated reader thread avoids Python SocketIO permanent timeout poisoning
                    # ("cannot read from timed out object") while supporting zero-latency chunk
                    # forwarding, periodic SSE keepalives, and <=1s client-disconnect cancellation.
                    up_sock = conn.sock
                    if up_sock is None:
                        raw_fp = getattr(resp, "fp", None)
                        raw_io = getattr(raw_fp, "raw", None)
                        up_sock = getattr(raw_io, "_sock", None)

                    chunk_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=32)
                    stop_reader = threading.Event()

                    def _put_item(kind: str, val: Any) -> None:
                        while not stop_reader.is_set():
                            try:
                                chunk_q.put((kind, val), timeout=0.2)
                                return
                            except queue.Full:
                                continue

                    def _read_upstream() -> None:
                        try:
                            while not stop_reader.is_set():
                                data = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                                if not data:
                                    _put_item("eof", None)
                                    return
                                _put_item("data", data)
                        except BaseException as exc:
                            if not stop_reader.is_set():
                                _put_item("err", exc)

                    reader_t = threading.Thread(target=_read_upstream, name="gw-sse-reader", daemon=True)
                    reader_t.start()
                    poll_s = max(0.02, min(SSE_KEEPALIVE_S, STREAM_PROGRESS_S, 1.0))
                    next_check = last_write + poll_s

                    try:
                        while True:
                            # Held tool arguments may keep the upstream queue busy
                            # for minutes without sending any bytes to the caller.
                            now_p = gw._perf()
                            if now_p >= next_check:
                                if _client_disconnected(self.connection, cancel_on_fin=cancel_on_fin):
                                    raise BrokenPipeError("downstream transport failed")
                                next_check = now_p + poll_s
                            if adapter is not None and now_p >= next_progress:
                                for event in adapter.prefill_progress():
                                    _write_chunk(event)  # Never charge progress as model output.
                                self.wfile.flush()
                                next_progress = gw._perf() + STREAM_PROGRESS_S
                            if now_p - last_write >= SSE_KEEPALIVE_S:
                                keepalive = (
                                    b'event: ping\ndata: {"type":"ping"}\n\n'
                                    if (adapter is not None and adapter._started)
                                    else b": keep-alive\n\n"
                                )
                                _write_chunk(keepalive)
                                self.wfile.flush()
                            try:
                                kind, item = chunk_q.get(timeout=poll_s)
                            except queue.Empty:
                                # The reader's socket owns the idle deadline. This
                                # poll only schedules keepalives and cancellation.
                                continue
                            if kind == "eof":
                                break
                            if kind == "err":
                                up_exc = item
                                status_str = "upstream_error"
                                if isinstance(up_exc, (socket.timeout, TimeoutError)):
                                    err_msg = f"upstream stream timed out after {UPSTREAM_TIMEOUT_S:g}s of inactivity"
                                    _emit_sse_error(504, err_msg, oai_type="upstream_timeout", resp_code="upstream_timeout")
                                else:
                                    err_msg = f"upstream stream broken: {str(up_exc)[:180]}"
                                    _emit_sse_error(502, err_msg, oai_type="upstream_error", resp_code="upstream_error")
                                break
                            chunk = item
                            if adapter is not None:
                                for ev in adapter.iter_feed(chunk):
                                    _write_chunk(tracker.feed(ev))
                                    if tracker.loop_guard_reason:
                                        break
                            else:
                                _write_chunk(tracker.feed(chunk))
                            if tracker.loop_guard_reason:
                                # A guard trip is not a token limit. A normal finish can cause
                                # clients to replay or continue the interrupted reasoning.
                                loop_guard_reason = tracker.loop_guard_reason
                                msg = _LOOP_ERROR
                                if is_stream and claude_session:
                                    gw.loop_fallback(tenant["tenant_id"], recipe_id, claude_session,
                                                     req_json, record=True)
                                # The caller's protocol determines the error, regardless
                                # of whether the upstream handled the request natively.
                                if not tracker._ended_with_blank:
                                    _write_chunk(b"\n")
                                if tracker.stream_error:
                                    # The producer already emitted the sole terminal error.
                                    self.wfile.write(b"0\r\n\r\n")
                                    self.wfile.flush()
                                    break
                                if endpoint == "/v1/messages":
                                    envelope = {"type": "error", "error": {"type": "api_error", "message": msg}}
                                    _write_chunk(b"event: error\n")
                                elif endpoint == "/v1/responses":
                                    envelope = {"type": "error", "code": "reasoning_loop", "message": msg,
                                                "param": None, "sequence_number": tracker.response_sequence}
                                    _write_chunk(b"event: error\n")
                                else:
                                    envelope = {"error": {"message": msg, "type": "server_error", "code": "reasoning_loop"}}
                                _write_chunk(b"data: " + json.dumps(envelope, separators=(",", ":")).encode() + b"\n\n")
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                                break
                            self.wfile.flush()
                        if status_str == "ok" and not loop_guard_reason:
                            if adapter is not None:
                                for ev in adapter.finalize():
                                    _write_chunk(tracker.feed(ev))
                                self.wfile.flush()
                            _write_chunk(tracker.finalize())
                            if adapter is not None and adapter.incomplete_stream:
                                with gw._lock:
                                    gw.incomplete_streams += 1
                                sys.stderr.write(
                                    f"[miraged.gateway] incomplete_stream recipe={recipe_id} "
                                    f"endpoint={endpoint} reason={adapter.stream_error}\n"
                                )
                                sys.stderr.flush()
                            s_err_eof = (adapter.stream_error if adapter is not None else None) or tracker.stream_error
                            inc_reason = (
                                tracker.incomplete_reason()
                                if (is_inference and not s_err_eof and not (adapter is not None and adapter.tool_loop))
                                else None
                            )
                            if inc_reason:
                                status_str = "upstream_error"
                                err_msg = inc_reason
                                with gw._lock:
                                    gw.incomplete_streams += 1
                                sys.stderr.write(
                                    f"[miraged.gateway] incomplete_stream recipe={recipe_id} "
                                    f"endpoint={endpoint} reason={inc_reason}\n"
                                )
                                sys.stderr.flush()
                                _emit_sse_error(502, inc_reason, oai_type="upstream_error", resp_code="upstream_incomplete")
                            else:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        status_str = "client_abort"
                        err_msg = "client disconnected mid-stream"
                    finally:
                        stop_reader.set()
                        if up_sock is not None:
                            try:
                                up_sock.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                        try:
                            resp.close()
                        except Exception:
                            pass
                        reader_t.join(timeout=0.5)
                        tracker.finalize()
                        if adapter is not None and adapter.tool_loop:
                            loop_guard_reason = "tool:repeated_failure"
                            tracker._apply_anthropic_usage(adapter._usage)
                        if status_str == "ok" and not loop_guard_reason:
                            s_err = (adapter.stream_error if adapter is not None else None) or tracker.stream_error
                            if s_err:
                                status_str = "upstream_error"
                                err_msg = s_err[:200]
                        if status_str == "ok" and tracker.response_terminal in ("response.incomplete", "response.cancelled"):
                            # Valid terminal events, but neither is a completed answer for learning.
                            status_str = tracker.response_terminal.replace(".", "_")
                        if loop_guard_reason:
                            status_str = "loop_guard"
                            err_msg = (f"loop_guard:{loop_guard_reason} chunks={tracker._delta_chunks} "
                                       f"reasoning_chars={tracker.reasoning_chars}")
                            sys.stderr.write(
                                f"[miraged.gateway] loop_guard triggered recipe={recipe_id} "
                                f"endpoint={endpoint} reason={loop_guard_reason} "
                                f"chunks={tracker._delta_chunks} reasoning_chars={tracker.reasoning_chars}\n"
                            )
                            sys.stderr.flush()
                        if tracker.model:
                            resp_model = tracker.model
                        prompt_toks = tracker.prompt_tokens
                        cached_toks = min(prompt_toks, tracker.cached_tokens) if prompt_toks > 0 else tracker.cached_tokens
                        delta_count = tracker._delta_chunks
                        gen_toks = tracker.generated_tokens if tracker.has_exact_usage else delta_count
                        if loop_guard_reason and not tracker.generated_tokens:
                            # The upstream never got to its usage event. Count delivered
                            # deltas as an estimate, never as a measured decode speed.
                            gen_toks = delta_count
                            err_msg = f"{err_msg} estimated_tokens"
                        if status_str == "ok" and tracker.hit_length_limit and tracker.reasoning_chars and not tracker.has_answer:
                            status_str = "reasoning_limit"
                            err_msg = f"reasoning reached output limit without text or tools ({tracker.reasoning_chars} chars)"
                        if is_dgpp_engine:
                            engine_timings = adapter.timings if adapter is not None else tracker.timings
                        if adapter is not None:
                            reasoning_tokens = adapter.reasoning_tokens
                        t_first_tok = tracker.t_first_token
                        t_last_tok = tracker.t_last_token
                        mirage_spec = (
                            adapter.mirage_spec
                            if (adapter is not None and adapter.mirage_spec is not None)
                            else tracker.mirage_spec
                        )
                        resp_text = tracker.response_text
                        reasoning_chars = tracker.reasoning_chars
                else:
                    raw_body = buffered_body if buffered_body is not None else resp.read()
                    if method == "GET" and endpoint == "/v1/models" and up_status == 200 and raw_body:
                        try:
                            jmodels = json.loads(raw_body.decode("utf-8", errors="replace"))
                            if isinstance(jmodels, dict) and isinstance(jmodels.get("data"), list) and hasattr(daemon, "list_model_aliases"):
                                seen_ids = {str(m.get("id") or "") for m in jmodels["data"] if isinstance(m, dict)}
                                alias_entries = []
                                for al in daemon.list_model_aliases():
                                    aid = str(al.get("alias") or "")
                                    if aid and aid not in seen_ids:
                                        seen_ids.add(aid)
                                        alias_entries.append({
                                            "id": aid,
                                            "object": "model",
                                            "created": int(al.get("updated_ts") or wall_ts),
                                            "owned_by": "mirage-alias",
                                            "mirage_target_recipe": al.get("recipe_id"),
                                            "mirage_target_served_model": al.get("served_model"),
                                            "mirage_active": bool(al.get("is_active")),
                                        })
                                # Present active aliases first so clients immediately spot logical base names.
                                alias_entries.sort(key=lambda x: (not x["mirage_active"], x["id"]))
                                jmodels["data"] = alias_entries + jmodels["data"]
                                raw_body = json.dumps(jmodels, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                up_ctype = "application/json; charset=utf-8"
                        except ValueError:
                            pass
                    elif is_inference and up_status < 400 and raw_body:
                        try:
                            jdoc = json.loads(raw_body.decode("utf-8", errors="replace"))
                            if isinstance(jdoc, dict):
                                if is_dgpp_engine and isinstance(jdoc.get("timings"), dict):
                                    engine_timings = jdoc["timings"]
                                mirage_spec = _extract_mirage_spec(jdoc)
                                if _strip_spec(jdoc) and not translate_anthropic:
                                    raw_body = json.dumps(jdoc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                if learning_mode != "off":
                                    resp_text = _extract_json_response_text(
                                        "/v1/chat/completions" if translate_anthropic else endpoint,
                                        jdoc,
                                    )
                                if translate_anthropic:
                                    jdoc = openai_to_anthropic_response(
                                        jdoc,
                                        req_model=req_model,
                                        echo_model=alias_name or "",
                                    )
                                    raw_body = json.dumps(jdoc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                    up_ctype = "application/json; charset=utf-8"
                                m_out, pt, ct_cached, gt = _extract_json_usage(endpoint, jdoc)
                                if m_out:
                                    resp_model = m_out
                                prompt_toks, cached_toks, gen_toks = pt, ct_cached, gt
                                tracker = _StreamMetricsTracker(endpoint, enable_loop_guard=_LOOP_GUARD_ENABLED,
                                                                producer_guard=producer_guard)
                                tracker.observe_buffered(jdoc)
                                reasoning_chars = tracker.reasoning_chars
                                if tracker.loop_guard_reason:
                                    loop_guard_reason = tracker.loop_guard_reason
                                elif tracker.hit_length_limit and reasoning_chars and not tracker.has_answer:
                                    status_str = "reasoning_limit"
                                    err_msg = f"reasoning reached output limit without text or tools ({reasoning_chars} chars)"
                                elif failed_batch and matches_failed_batch(
                                    failed_batch, [b for b in jdoc["content"] if b.get("type") == "tool_use"]
                                ):
                                    loop_guard_reason = "tool:repeated_failure"
                                    status_str, err_msg = "loop_guard", f"loop_guard:{loop_guard_reason}"
                                    up_status = 400
                                    raw_body = json.dumps(tool_loop_error(), separators=(",", ":")).encode()
                        except ValueError:
                            pass
                    elif up_status >= 400:
                        err_msg = raw_body.decode("utf-8", errors="replace")[:200]
                        if producer_guard and up_status == 400:
                            err_doc = json.loads(raw_body)
                            if isinstance(err_doc, dict) and "mirage_loop" in err_doc:
                                tracker = _StreamMetricsTracker(endpoint, producer_guard=True)
                                tracker.observe_loop_error(err_doc)
                                loop_guard_reason = tracker.loop_guard_reason
                                reasoning_chars = tracker.reasoning_chars
                                prompt_toks, cached_toks = tracker.prompt_tokens, tracker.cached_tokens
                                gen_toks = tracker.generated_tokens
                                del err_doc["mirage_loop"]
                                raw_body = json.dumps(err_doc, separators=(",", ":")).encode()
                        if endpoint.startswith("/v1/messages"):
                            anth_err = openai_error_to_anthropic(up_status, raw_body)
                            raw_body = json.dumps(anth_err, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                            up_ctype = "application/json; charset=utf-8"

                    if loop_guard_reason and loop_guard_reason.startswith("thinking:"):
                        if claude_session:
                            gw.loop_fallback(tenant["tenant_id"], recipe_id, claude_session, req_json, record=True)
                        status_str = "loop_guard"
                        err_msg = f"loop_guard:{loop_guard_reason} reasoning_chars={reasoning_chars}"
                        self._send_client_error(endpoint, 400, _LOOP_ERROR)
                        return

                    self.send_response(up_status)
                    self.send_header("Content-Type", up_ctype)
                    self.send_header("Content-Length", str(len(raw_body)))
                    self.send_header("Connection", "close")
                    self.send_header("X-Mirage-Tenant", tenant["tenant_id"])
                    self.send_header("X-Mirage-Recipe", recipe_id)
                    if alias_name:
                        self.send_header("X-Mirage-Model-Alias", f"{alias_name}->{recipe_id}")
                    if translate_anthropic:
                        self.send_header("X-Mirage-Compat", "anthropic-to-openai")
                    try:
                        self.end_headers()
                        headers_sent = True
                        self.wfile.write(raw_body)
                        self.wfile.flush()
                    except OSError as exc:
                        raise _ClientDisconnected("client disconnected during response delivery") from exc
            except _ClientDisconnected as exc:
                self.close_connection = True
                status_str = "client_abort"
                err_msg = str(exc)
            except Exception as exc:
                status_str = "upstream_error"
                err_msg = str(exc)[:200]
                if not headers_sent:
                    try:
                        if endpoint.startswith("/v1/messages"):
                            self._send_json(502, openai_error_to_anthropic(502, json.dumps({"error": {"message": f"Upstream inference error: {err_msg}"}})))
                        else:
                            self._send_json(502, {"error": {"message": f"Upstream inference error: {err_msg}", "type": "upstream_error"}})
                    except OSError:
                        pass
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if req_id:
                    gw.track_end(req_id)
                if is_inference:
                    _record_request_once()
                    if (
                        status_str == "ok"
                        and not loop_guard_reason
                        and gen_toks > 0
                        and learning_mode != "off"
                        and hasattr(daemon, "on_gateway_request_complete")
                    ):
                        try:
                            daemon.on_gateway_request_complete(
                                tenant=tenant,
                                model_family=model_family,
                                recipe_id=recipe_id,
                                endpoint=endpoint,
                                session_id=session_id,
                                req_json=req_json,
                                response_text=resp_text,
                                reasoning_chars=reasoning_chars,
                                reasoning_tokens=reasoning_tokens,
                                sampling=client_sampling,
                                prompt_tokens=prompt_toks,
                                cached_tokens=cached_toks,
                                generated_tokens=gen_toks,
                                decode_tok_s=recorded_decode_tok_s,
                                mirage_spec=mirage_spec,
                                playbook_used_ids=playbook_used_ids,
                                status=status_str,
                            )
                        except Exception:
                            pass

    class _GatewayHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = _GatewayHTTPServer((host, int(port)), Handler)
    # Bind actual ephemeral port when port=0 in tests
    gw.listen_port = int(server.server_address[1])
    daemon.attach_gateway(gw)
    return server, gw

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

import hmac
import http.client
import json
import os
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
    openai_to_anthropic_response,
)

MAX_REQ_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB (supports base64 images & 1M-context payloads)
UPSTREAM_TIMEOUT_S = 1800.0            # 30 min (supports deep 1M-context prefills)

_HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})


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


class _StreamMetricsTracker:
    """Incrementally parses OpenAI & Anthropic SSE chunks to extract exact usage and TTFT."""

    def __init__(self, endpoint: str, clock: Callable[[], float] = time.perf_counter) -> None:
        self.endpoint = endpoint
        self._clock = clock
        self._buf = bytearray()
        self.model: str = ""
        self.t_first_token: float | None = None
        self.prompt_tokens: int = 0
        self.cached_tokens: int = 0
        self.generated_tokens: int = 0
        self.has_exact_usage: bool = False
        self._delta_chunks: int = 0

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                break
            raw_line = bytes(self._buf[:idx])
            del self._buf[: idx + 1]
            self._handle_line(raw_line)

    def finalize(self) -> None:
        if self._buf:
            self._handle_line(bytes(self._buf))
            self._buf.clear()

    def _mark_first_token(self) -> None:
        if self.t_first_token is None:
            self.t_first_token = self._clock()

    def _handle_line(self, raw_line: bytes) -> None:
        line = raw_line.strip()
        if not line or not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            obj = json.loads(payload.decode("utf-8", errors="replace"))
        except ValueError:
            return
        if not isinstance(obj, dict):
            return

        if obj.get("model") and not self.model:
            self.model = str(obj["model"])

        # --- Anthropic /v1/messages SSE ---
        ev_type = obj.get("type")
        if ev_type == "message_start":
            msg = obj.get("message") or {}
            if isinstance(msg, dict):
                if msg.get("model"):
                    self.model = str(msg["model"])
                self._apply_anthropic_usage(msg.get("usage"))
            return
        if ev_type == "content_block_delta":
            delta = obj.get("delta") or {}
            if isinstance(delta, dict) and any(
                delta.get(k) for k in ("text", "thinking", "partial_json")
            ):
                self._mark_first_token()
                self._delta_chunks += 1
            return
        if ev_type == "message_delta":
            self._apply_anthropic_usage(obj.get("usage"))
            return

        # --- OpenAI /v1/responses SSE ---
        if ev_type in (
            "response.output_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.function_call_arguments.delta",
        ):
            if obj.get("delta"):
                self._mark_first_token()
                self._delta_chunks += 1
            return
        if ev_type in ("response.completed", "response.incomplete", "response.done"):
            resp = obj.get("response") or {}
            if isinstance(resp, dict):
                if resp.get("model"):
                    self.model = str(resp["model"])
                self._apply_openai_usage(resp.get("usage"))
            return

        # --- OpenAI /v1/chat/completions & /v1/completions SSE ---
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0] or {}
            if isinstance(c0, dict):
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
                elif c0.get("text"):
                    self._mark_first_token()
                    self._delta_chunks += 1
        if obj.get("usage"):
            self._apply_openai_usage(obj.get("usage"))

    def _apply_anthropic_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        if any(k in usage for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")):
            inp = int(usage.get("input_tokens") or 0)
            c_read = int(usage.get("cache_read_input_tokens") or 0)
            c_create = int(usage.get("cache_creation_input_tokens") or 0)
            tot_prompt = inp + c_read + c_create
            if tot_prompt >= self.prompt_tokens:
                self.prompt_tokens = tot_prompt
            if c_read >= self.cached_tokens:
                self.cached_tokens = c_read
            self.has_exact_usage = True
        if "output_tokens" in usage and usage["output_tokens"] is not None:
            out = int(usage["output_tokens"])
            if out >= self.generated_tokens:
                self.generated_tokens = out
            self.has_exact_usage = True

    def _apply_openai_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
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
            self.prompt_tokens = max(self.prompt_tokens, int(pt))
            self.has_exact_usage = True
        if cached is not None:
            self.cached_tokens = max(self.cached_tokens, int(cached))
        if ct is not None:
            self.generated_tokens = max(self.generated_tokens, int(ct))
            self.has_exact_usage = True


def _extract_json_usage(endpoint: str, payload: dict[str, Any]) -> tuple[str, int, int, int]:
    """Return `(model, prompt_tokens, cached_tokens, generated_tokens)` from a JSON response."""
    model = str(payload.get("model") or "")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return model, 0, 0, 0
    if endpoint.startswith("/v1/messages") or "cache_read_input_tokens" in usage:
        inp = int(usage.get("input_tokens") or 0)
        c_read = int(usage.get("cache_read_input_tokens") or 0)
        c_create = int(usage.get("cache_creation_input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        return model, inp + c_read + c_create, c_read, out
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
    return model, int(pt), int(cached), int(ct)


def compute_speed_metrics(
    *,
    is_stream: bool,
    prompt_tokens: int,
    cached_tokens: int,
    generated_tokens: int,
    t_start: float,
    t_first_token: float | None,
    t_end: float,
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
        decode_s = max(0.0, t_end - t_first_token)
        if generated_tokens >= 2 and decode_s >= 0.005:
            decode_tok_s = round((generated_tokens - 1) / decode_s, 3)
            tpot_ms = round((decode_s * 1000.0) / (generated_tokens - 1), 3)
        elif generated_tokens >= 1 and total_s >= 0.005:
            decode_tok_s = round(generated_tokens / total_s, 3)
            tpot_ms = round((total_s * 1000.0) / generated_tokens, 3)
        if ttft_s >= 0.005:
            if uncached >= 8:
                prefill_tok_s = round(uncached / ttft_s, 2)
            elif prompt_tokens >= 8:
                prefill_tok_s = round(prompt_tokens / ttft_s, 2)
        ttft_s = round(ttft_s, 4)
    else:
        if generated_tokens <= 1 and generated_tokens > 0:
            ttft_s = round(total_s, 4)
            if total_s >= 0.005:
                if uncached >= 8:
                    prefill_tok_s = round(uncached / total_s, 2)
                elif prompt_tokens >= 8:
                    prefill_tok_s = round(prompt_tokens / total_s, 2)
        if generated_tokens >= 1 and total_s >= 0.005:
            decode_tok_s = round(generated_tokens / total_s, 3)
            tpot_ms = round((total_s * 1000.0) / generated_tokens, 3)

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
                "learning_mode": "shared",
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
    ) -> str:
        req_id = f"req-{uuid.uuid4().hex[:10]}"
        with self._lock:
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
                try:
                    length = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                    return
                if length < 0 or length > MAX_REQ_BODY_BYTES:
                    self._send_json(413, {"error": {"message": "Request payload too large"}})
                    return
                if length > 0:
                    body_bytes = self.rfile.read(length)
                ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype == "application/json" and body_bytes:
                    try:
                        parsed_body = json.loads(body_bytes.decode("utf-8"))
                        if isinstance(parsed_body, dict):
                            req_json = parsed_body
                            req_model = str(req_json.get("model") or "")
                            is_stream = bool(req_json.get("stream"))
                            # Ensure exact usage is always emitted on OpenAI chat streams
                            if endpoint == "/v1/chat/completions" and is_stream:
                                sopt = req_json.get("stream_options")
                                if not isinstance(sopt, dict) or "include_usage" not in sopt:
                                    req_json["stream_options"] = {**(sopt if isinstance(sopt, dict) else {}), "include_usage": True}
                                    body_bytes = json.dumps(req_json, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    except (UnicodeDecodeError, ValueError):
                        pass

            active_rcp = daemon.detect_active_recipe()
            recipe_id = active_rcp["recipe_id"] if active_rcp else (daemon.active_recipe_id() or "unknown")
            model_family = active_rcp["model_family"] if active_rcp else "generic"
            rprof = (active_rcp.get("runtime_profile") or {}) if isinstance(active_rcp, dict) else {}
            prefer_translate = bool(rprof.get("openai_only")) or rprof.get("anthropic_compat") == "translate"
            if not req_model and active_rcp:
                req_model = str(active_rcp.get("served_model") or recipe_id)

            if method == "POST" and endpoint == "/v1/messages/count_tokens" and prefer_translate and req_json is not None:
                self._send_json(
                    200,
                    {"input_tokens": estimate_anthropic_input_tokens(req_json)},
                    extra_headers={"X-Mirage-Tenant": tenant["tenant_id"], "X-Mirage-Compat": "anthropic-estimate"},
                )
                return

            is_inference = method == "POST" and endpoint in (
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/responses",
                "/v1/messages",
            )
            translate_anthropic = (
                method == "POST" and endpoint == "/v1/messages" and req_json is not None and prefer_translate
            )

            def _build_upstream_payload(do_translate: bool) -> tuple[str, bytes]:
                if do_translate and req_json is not None:
                    oai_req = anthropic_to_openai_request(req_json, default_model=req_model)
                    return (
                        "/v1/chat/completions",
                        json.dumps(oai_req, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                    )
                return self.path, body_bytes

            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in _HOP_BY_HOP or kl in ("authorization", "x-api-key"):
                    continue
                fwd_headers[k] = v
            up_key = gw.upstream_key()
            if up_key:
                fwd_headers["Authorization"] = f"Bearer {up_key}"
                fwd_headers["x-api-key"] = up_key
            up_path, up_body = _build_upstream_payload(translate_anthropic)
            if method == "POST":
                fwd_headers["Content-Length"] = str(len(up_body))

            t_start = gw._perf()
            wall_ts = gw._wall()
            req_id = ""
            if is_inference:
                req_id = gw.track_start(
                    tenant_id=tenant["tenant_id"],
                    tenant_label=tenant["label"],
                    recipe_id=recipe_id,
                    model=req_model,
                    endpoint=endpoint,
                    stream=is_stream,
                    client_ip=self._client_ip(),
                )

            conn: http.client.HTTPConnection | None = None
            status_str = "ok"
            err_msg: str | None = None
            resp_model = req_model
            prompt_toks = 0
            cached_toks = 0
            gen_toks = 0
            t_first_tok: float | None = None

            try:
                conn = http.client.HTTPConnection(gw.upstream_host, gw.upstream_port, timeout=UPSTREAM_TIMEOUT_S)
                conn.request(method, up_path, body=up_body if method == "POST" else None, headers=fwd_headers)
                resp = conn.getresponse()
                up_status = resp.status

                # Automatic zero-config fallback if upstream (e.g. dgpp-serve) does not expose /v1/messages
                if (
                    not translate_anthropic
                    and method == "POST"
                    and endpoint == "/v1/messages"
                    and req_json is not None
                    and up_status == 404
                ):
                    resp.read()
                    conn.close()
                    translate_anthropic = True
                    up_path, up_body = _build_upstream_payload(True)
                    fwd_headers["Content-Length"] = str(len(up_body))
                    conn = http.client.HTTPConnection(gw.upstream_host, gw.upstream_port, timeout=UPSTREAM_TIMEOUT_S)
                    conn.request("POST", up_path, body=up_body, headers=fwd_headers)
                    resp = conn.getresponse()
                    up_status = resp.status
                elif (
                    method == "POST"
                    and endpoint == "/v1/messages/count_tokens"
                    and req_json is not None
                    and up_status == 404
                ):
                    resp.read()
                    self._send_json(
                        200,
                        {"input_tokens": estimate_anthropic_input_tokens(req_json)},
                        extra_headers={"X-Mirage-Tenant": tenant["tenant_id"], "X-Mirage-Compat": "anthropic-estimate"},
                    )
                    return

                up_ctype = resp.getheader("Content-Type") or "application/json"
                is_sse_resp = "text/event-stream" in up_ctype.lower()

                if up_status >= 400:
                    status_str = f"http_{up_status}"

                if is_sse_resp and up_status < 400:
                    tracker = _StreamMetricsTracker(endpoint, clock=gw._perf)
                    adapter = OpenAIToAnthropicStreamAdapter(req_model=req_model) if translate_anthropic else None
                    self.send_response(up_status)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8" if translate_anthropic else up_ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self.send_header("X-Mirage-Tenant", tenant["tenant_id"])
                    self.send_header("X-Mirage-Recipe", recipe_id)
                    if translate_anthropic:
                        self.send_header("X-Mirage-Compat", "anthropic-to-openai")
                    for hdr in ("x-request-id", "anthropic-request-id"):
                        hv = resp.getheader(hdr)
                        if hv:
                            self.send_header(hdr, hv)
                    self.end_headers()

                    try:
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(1024)
                            if not chunk:
                                break
                            if adapter is not None:
                                for ev in adapter.feed(chunk):
                                    tracker.feed(ev)
                                    self.wfile.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n")
                                self.wfile.flush()
                            else:
                                tracker.feed(chunk)
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                                self.wfile.flush()
                        if adapter is not None:
                            for ev in adapter.finalize():
                                tracker.feed(ev)
                                self.wfile.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n")
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        status_str = "client_abort"
                        err_msg = "client disconnected mid-stream"
                    finally:
                        tracker.finalize()
                        if tracker.model:
                            resp_model = tracker.model
                        prompt_toks = tracker.prompt_tokens
                        cached_toks = tracker.cached_tokens
                        gen_toks = tracker.generated_tokens if tracker.has_exact_usage else tracker._delta_chunks
                        t_first_tok = tracker.t_first_token
                else:
                    raw_body = resp.read()
                    if is_inference and up_status < 400 and raw_body:
                        try:
                            jdoc = json.loads(raw_body.decode("utf-8", errors="replace"))
                            if isinstance(jdoc, dict):
                                if translate_anthropic:
                                    jdoc = openai_to_anthropic_response(jdoc, req_model=req_model)
                                    raw_body = json.dumps(jdoc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                                    up_ctype = "application/json; charset=utf-8"
                                m_out, pt, ct_cached, gt = _extract_json_usage(endpoint, jdoc)
                                if m_out:
                                    resp_model = m_out
                                prompt_toks, cached_toks, gen_toks = pt, ct_cached, gt
                        except ValueError:
                            pass
                    elif up_status >= 400:
                        err_msg = raw_body.decode("utf-8", errors="replace")[:200]

                    self.send_response(up_status)
                    self.send_header("Content-Type", up_ctype)
                    self.send_header("Content-Length", str(len(raw_body)))
                    self.send_header("Connection", "close")
                    self.send_header("X-Mirage-Tenant", tenant["tenant_id"])
                    self.send_header("X-Mirage-Recipe", recipe_id)
                    if translate_anthropic:
                        self.send_header("X-Mirage-Compat", "anthropic-to-openai")
                    self.end_headers()
                    self.wfile.write(raw_body)
                    self.wfile.flush()
            except Exception as exc:
                status_str = "upstream_error"
                err_msg = str(exc)[:200]
                try:
                    self._send_json(502, {"error": {"message": f"Upstream inference error: {err_msg}", "type": "upstream_error"}})
                except OSError:
                    pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if req_id:
                    gw.track_end(req_id)
                if is_inference:
                    t_end = gw._perf()
                    ttft_s, tpot_ms, decode_tok_s, prefill_tok_s, total_s = compute_speed_metrics(
                        is_stream=is_stream,
                        prompt_tokens=prompt_toks,
                        cached_tokens=cached_toks,
                        generated_tokens=gen_toks,
                        t_start=t_start,
                        t_first_token=t_first_tok,
                        t_end=t_end,
                    )
                    try:
                        daemon.store.add_request(
                            ts=wall_ts,
                            tenant_id=tenant["tenant_id"],
                            recipe_id=recipe_id,
                            model=resp_model or req_model or recipe_id,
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

    class _GatewayHTTPServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    server = _GatewayHTTPServer((host, int(port)), Handler)
    # Bind actual ephemeral port when port=0 in tests
    gw.listen_port = int(server.server_address[1])
    daemon.attach_gateway(gw)
    return server, gw

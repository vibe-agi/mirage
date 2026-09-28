"""Small OpenAI-completions adapter for bounded vLLM route pilots."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .errors import MirageError
from .model import RouteEvent
from .pairing import request_fingerprint
from .trace_io import write_trace
from .vllm_adapter import decode_response_object


@dataclass(frozen=True)
class CaptureSummary:
    requests: int
    events: int
    output: Path


def _load_prompts(path: Path) -> tuple[tuple[str, str], ...]:
    prompts: list[tuple[str, str]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text().splitlines(), 1):
        if not raw.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MirageError(f"{location}: invalid JSON: {exc.msg}") from exc
        if not isinstance(value, dict):
            raise MirageError(f"{location}: prompt row must be an object")
        request_id = value.get("request_id")
        prompt = value.get("prompt")
        if not isinstance(request_id, str) or not request_id:
            raise MirageError(f"{location}: request_id must be a non-empty string")
        if request_id in seen:
            raise MirageError(f"{location}: duplicate request_id {request_id!r}")
        if not isinstance(prompt, str) or not prompt:
            raise MirageError(f"{location}: prompt must be a non-empty string")
        seen.add(request_id)
        prompts.append((request_id, prompt))
    if not prompts:
        raise MirageError(f"{path}: prompt dataset is empty")
    return tuple(prompts)


def _post_json(url: str, payload: dict[str, object], timeout: float) -> object:
    body = json.dumps(payload, ensure_ascii=False).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise MirageError(f"vLLM returned invalid JSON: {exc.msg}") from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read(2048).decode(errors="replace")
            raise MirageError(f"vLLM HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
    raise MirageError(f"vLLM request failed after retries: {last_error}")


def capture_openai_routes(
    prompts_path: Path,
    *,
    endpoint: str,
    model: str,
    layers: tuple[int, ...],
    output: Path,
    raw_dir: Path | None = None,
    timeout: float = 900.0,
) -> CaptureSummary:
    """Capture prompt-only selected routes through vLLM's completions endpoint."""
    if not endpoint.startswith(("http://", "https://")):
        raise MirageError("endpoint must use http:// or https://")
    if not model:
        raise MirageError("model must be non-empty")
    if not layers:
        raise MirageError("layers must be non-empty")
    if timeout <= 0:
        raise MirageError("timeout must be positive")
    url = endpoint.rstrip("/") + "/v1/completions"
    events: list[RouteEvent] = []
    prompts = _load_prompts(prompts_path)
    if raw_dir is not None:
        raw_dir.mkdir(parents=True, exist_ok=True)
    for request_id, prompt in prompts:
        response = _post_json(
            url,
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0,
                "seed": 0,
                "stream": False,
                "request_id": request_id,
            },
            timeout,
        )
        if raw_dir is not None:
            raw_path = raw_dir / f"{request_fingerprint(request_id)}.json"
            raw_path.write_text(
                json.dumps(response, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
        request_events = decode_response_object(
            response,
            source=f"vLLM request {request_id!r}",
            request_id=request_id,
            layers=layers,
        )
        usage = response.get("usage") if isinstance(response, dict) else None
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
        if (
            isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens <= 0
        ):
            raise MirageError(
                f"vLLM request {request_id!r} has no positive usage.prompt_tokens"
            )
        captured_tokens = len({event.key.token_index for event in request_events})
        if captured_tokens != prompt_tokens:
            raise MirageError(
                f"vLLM request {request_id!r} captured {captured_tokens} route "
                f"tokens but usage reports {prompt_tokens} prompt tokens"
            )
        events.extend(request_events)
    write_trace(output, events)
    return CaptureSummary(requests=len(prompts), events=len(events), output=output)

"""Real Anthropic tool/response/SSE gate; never used by the native runtime."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AssertionError(f"HTTP redirect rejected: {code}")


def run(base_url: str, *, api_token: Optional[str] = None) -> dict:
    if api_token is not None and any(char in api_token for char in "\r\n"):
        raise ValueError("API token must fit in one HTTP header")
    base_url = base_url.rstrip("/")
    opener = build_opener(_RejectRedirects())
    with opener.open(base_url + "/healthz", timeout=15) as response:
        health = json.load(response)
    model = "deepseek-v4.1-flash"
    if health.get("status") != "ok" or health.get("model") != model:
        raise AssertionError("unexpected model health")
    capacity = health.get("max_positions")
    if type(capacity) is not int or capacity <= 0:
        raise AssertionError("health capacity must be a positive integer")
    tools = [{"name": "add", "description": "Add two integers.", "input_schema": {
        "type": "object", "properties": {"a": {"type": "integer"},
        "b": {"type": "integer"}}, "required": ["a", "b"],
        "additionalProperties": False}}]
    messages = [{"role": "user", "content": "Use add to calculate 17 plus 25. Then reply with only the result."}]
    request_seconds = []

    def payload(body: dict) -> bytes:
        return json.dumps({"model": model, "max_tokens": 128,
                           "temperature": 0, "thinking": {"type": "disabled"},
                           **body}).encode()

    def post(body: dict, *, stream: bool = False,
             endpoint: str = "/v1/messages", record_timing: bool = True):
        begin = time.monotonic()
        headers = {"Content-Type": "application/json",
                   "anthropic-version": "2023-06-01"}
        if api_token is not None:
            headers["x-api-key"] = api_token
        request = Request(base_url + endpoint, data=payload(body), headers=headers)
        with opener.open(request, timeout=600) as response:
            if stream:
                if not response.headers.get("Content-Type", "").startswith("text/event-stream"):
                    raise AssertionError("SSE response content type differs")
                result = response.read().decode()
            else:
                result = json.load(response)
        if record_timing:
            request_seconds.append(time.monotonic() - begin)
            print(f"request {len(request_seconds)} completed in {request_seconds[-1]:.3f}s",
                  file=sys.stderr, flush=True)
        return result

    # Output budgets are capped by the server. Measure the identical rendered
    # input instead; a proven oversized prompt must fail before GPU admission.
    max_probe_bytes = 8 * 1024 * 1024
    repetitions = min(capacity, 4096)
    for attempt in range(1, 5):
        if repetitions * 2 > max_probe_bytes:
            raise AssertionError("capacity probe exceeds the 8 MiB request bound")
        probe = {"messages": [{"role": "user", "content": " x" * repetitions}],
                 "max_tokens": 1}
        probe_bytes = len(payload(probe))
        if probe_bytes > max_probe_bytes:
            raise AssertionError("capacity probe exceeds the 8 MiB request bound")
        try:
            counted = post(probe, endpoint="/v1/messages/count_tokens", record_timing=False)
        except (ValueError, HTTPError):
            raise AssertionError("capacity token count request failed") from None
        count = counted.get("input_tokens") if isinstance(counted, dict) else None
        if type(count) is not int or count <= 0:
            raise AssertionError("capacity token count must be a positive integer")
        if count >= capacity:
            break
        # Measured growth plus 10% headroom; integers avoid rounding down or
        # allocating a huge next prompt before enforcing the byte bound.
        repetitions = max(repetitions + 1,
                          (repetitions * capacity * 11 + count * 10 - 1) // (count * 10))
    else:
        raise AssertionError("capacity probe did not reach the window in four counts")
    try:
        post(probe, record_timing=False)
    except HTTPError as error:
        if error.code != 400:
            raise AssertionError(f"unexpected capacity rejection: {error.code}") from None
        try:
            detail = json.load(error)
        except ValueError:
            raise AssertionError("invalid capacity rejection envelope") from None
        expected = {"type": "invalid_request_error",
                    "message": f"prompt is too long: {count} tokens > {capacity - 1} maximum"}
        if (not isinstance(detail, dict) or detail.get("type") != "error"
                or detail.get("error") != expected):
            raise AssertionError("unexpected capacity rejection envelope") from None
    else:
        raise AssertionError("oversized request was accepted")

    started = time.monotonic()
    print("requesting a real tool call", file=sys.stderr, flush=True)
    first = post({"tools": tools, "messages": messages,
                  "tool_choice": {"type": "tool", "name": "add"}})
    calls = [block for block in first["content"] if block.get("type") == "tool_use"]
    if first["stop_reason"] != "tool_use" or len(calls) != 1:
        raise AssertionError("expected one real tool_use")
    call = calls[0]
    if call["name"] != "add" or call["input"] != {"a": 17, "b": 25}:
        raise AssertionError("tool arguments differ")
    # Only this allowlisted arithmetic handler executes; no model-generated shell.
    result = call["input"]["a"] + call["input"]["b"]
    print("tool call accepted; returning the computed result", file=sys.stderr, flush=True)
    messages += [{"role": "assistant", "content": first["content"]},
                 {"role": "user", "content": [{"type": "tool_result",
                  "tool_use_id": call["id"], "content": str(result)}]}]
    second = post({"tools": tools, "messages": messages,
                   "tool_choice": {"type": "none"}})
    answer = "".join(b["text"] for b in second["content"] if b.get("type") == "text").strip()
    if second["stop_reason"] != "end_turn" or answer != str(result):
        raise AssertionError("tool result was not consumed correctly")
    print("tool result consumed; checking SSE", file=sys.stderr, flush=True)
    wire = post({"messages": [{"role": "user", "content": "Reply only READY."}],
                 "stream": True, "max_tokens": 32}, stream=True)
    events = [json.loads(line[5:]) for line in wire.splitlines() if line.startswith("data:")]
    types = [event.get("type") for event in events]
    non_ping_types = [kind for kind in types if kind != "ping"]
    if "error" in types:
        raise AssertionError("SSE contains an error")
    if (any(types.count(kind) != 1 for kind in
            ("message_start", "message_delta", "message_stop"))
            or non_ping_types[0] != "message_start" or types[-1] != "message_stop"
            or not types.index("message_start") < types.index("message_delta") < types.index("message_stop")):
        raise AssertionError("invalid SSE lifecycle")
    if events[types.index("message_delta")].get("delta", {}).get("stop_reason") != "end_turn":
        raise AssertionError("SSE final stop reason differs")
    visible = "".join(e.get("delta", {}).get("text", "") for e in events).strip()
    if visible != "READY":
        raise AssertionError("SSE generated text differs")
    return {"kind": "mirage-anthropic-real-agent-roundtrip-v1", "health": health,
            "oversized_request_status": 400,
            "capacity_probe": {"input_tokens": count, "count_attempts": attempt,
                               "request_bytes": probe_bytes},
            "tool_call": first, "tool_result": result, "final_response": second,
            "sse_text": visible, "sse_events": len(events),
            "request_seconds": request_seconds,
            "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--api-token-file", type=Path)
    args = parser.parse_args()
    api_token = None
    if args.api_token_file is not None:
        api_token = args.api_token_file.read_text().strip()
        if not api_token:
            parser.error("API token file must not be empty")
    print(json.dumps(run(args.url, api_token=api_token), indent=2))

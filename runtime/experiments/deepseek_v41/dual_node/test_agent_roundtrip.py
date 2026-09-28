"""Real Anthropic tool/response/SSE gate; never used by the native runtime."""

import argparse
import json
import sys
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def run(base_url: str) -> dict:
    base_url = base_url.rstrip("/")
    with urlopen(base_url + "/healthz", timeout=15) as response:
        health = json.load(response)
    model = "deepseek-v4.1-flash"
    if health.get("status") != "ok" or health.get("model") != model:
        raise AssertionError(f"unexpected model health: {health}")
    tools = [{"name": "add", "description": "Add two integers.", "input_schema": {
        "type": "object", "properties": {"a": {"type": "integer"},
        "b": {"type": "integer"}}, "required": ["a", "b"],
        "additionalProperties": False}}]
    messages = [{"role": "user", "content": "Use add to calculate 17 plus 25. Then reply with only the result."}]
    request_seconds = []

    def post(body: dict, *, stream: bool = False):
        begin = time.monotonic()
        request = Request(base_url + "/v1/messages",
                          data=json.dumps({"model": model, "max_tokens": 128,
                                           "temperature": 0, "thinking": {"type": "disabled"},
                                           **body}).encode(),
                          headers={"Content-Type": "application/json",
                                   "anthropic-version": "2023-06-01"})
        with urlopen(request, timeout=600) as response:
            if stream:
                if not response.headers.get("Content-Type", "").startswith("text/event-stream"):
                    raise AssertionError("SSE response content type differs")
                result = response.read().decode()
            else:
                result = json.load(response)
        request_seconds.append(time.monotonic() - begin)
        print(f"request {len(request_seconds)} completed in {request_seconds[-1]:.3f}s",
              file=sys.stderr, flush=True)
        return result

    # The output budget alone fills the advertised capacity, leaving no room
    # for the rendered prompt. Reject as a caller error, not a retryable 500.
    try:
        post({"messages": [{"role": "user", "content": "Hello"}],
              "max_tokens": health["max_positions"]})
    except HTTPError as error:
        detail = error.read().decode()
        if error.code != 400 or "backend capabilities" not in detail:
            raise AssertionError(f"unexpected capacity rejection: {error.code} {detail}")
    else:
        raise AssertionError("oversized request was accepted")

    started = time.monotonic()
    print("requesting a real tool call", file=sys.stderr, flush=True)
    first = post({"tools": tools, "messages": messages,
                  "tool_choice": {"type": "tool", "name": "add"}})
    calls = [block for block in first["content"] if block.get("type") == "tool_use"]
    if first["stop_reason"] != "tool_use" or len(calls) != 1:
        raise AssertionError(f"expected one real tool_use: {first}")
    call = calls[0]
    if call["name"] != "add" or call["input"] != {"a": 17, "b": 25}:
        raise AssertionError(f"tool arguments differ: {call}")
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
        raise AssertionError(f"tool result was not consumed correctly: {second}")
    print("tool result consumed; checking SSE", file=sys.stderr, flush=True)
    wire = post({"messages": [{"role": "user", "content": "Reply only READY."}],
                 "stream": True, "max_tokens": 32}, stream=True)
    events = [json.loads(line[6:]) for line in wire.splitlines() if line.startswith("data: ")]
    if not events or events[0].get("type") != "message_start" or events[-1].get("type") != "message_stop":
        raise AssertionError(f"incomplete SSE lifecycle: {wire}")
    if any(e.get("type") == "error" for e in events):
        raise AssertionError(f"SSE contains an error: {wire}")
    visible = "".join(e.get("delta", {}).get("text", "") for e in events).strip()
    if visible != "READY":
        raise AssertionError(f"SSE generated text differs: {visible!r}")
    return {"kind": "mirage-anthropic-real-agent-roundtrip-v1", "health": health,
            "oversized_request_status": 400,
            "tool_call": first, "tool_result": result, "final_response": second,
            "sse_text": visible, "sse_events": len(events),
            "request_seconds": request_seconds,
            "elapsed_seconds": time.monotonic() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    print(json.dumps(run(parser.parse_args().url), indent=2))

"""Exercise the real gate against bounded, loopback-only HTTP fixtures."""

import copy
import importlib.util
import json
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "runtime/experiments/deepseek_v41/dual_node/test_agent_roundtrip.py"
SPEC = importlib.util.spec_from_file_location("agent_roundtrip", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)
TOKEN = "local-fixture-credential"
START = {"type": "message_start", "message": {"id": "msg_ready", "role": "assistant"}}
TEXT = {"type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "READY"}}
DELTA = {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
         "usage": {"output_tokens": 1}}
STOP = {"type": "message_stop"}
VALID_EVENTS = [START, TEXT, DELTA, STOP]


@contextmanager
def server(**options):
    state = SimpleNamespace(requests=[], events=copy.deepcopy(VALID_EVENTS),
                            token=None, arguments={"a": 17, "b": 25},
                            answer="42", first_stop="tool_use", final_stop="end_turn",
                            health_status="ok", capacity=128, output_cap=32,
                            capacity_status=400, capacity_body=None, accept_oversized=False,
                            count_value=None, count_body=None, count_status=200,
                            redirect=None, redirect_status=302, redirect_health=False,
                            redirect_path="/v1/messages",
                            sse_prefix=": heartbeat\n\n", sse_suffix="")
    state.__dict__.update(options)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, content_type="application/json", location=None):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if location:
                self.send_header("Location", location)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            state.requests.append((self.command, self.path, dict(self.headers), None))
            if state.redirect_health:
                self.send(state.redirect_status, "", location=state.redirect)
            else:
                self.send(200, {"status": state.health_status,
                                "model": "deepseek-v4.1-flash", "max_positions": state.capacity})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append((self.command, self.path, dict(self.headers), body))
            if state.token and self.headers.get("x-api-key") != state.token:
                self.send(401, {"error": "authentication required"})
            elif state.redirect and self.path == state.redirect_path:
                self.send(state.redirect_status, "", location=state.redirect)
            elif self.path == "/v1/messages/count_tokens":
                count = 8 + len(body["messages"][0]["content"].encode()) // 4
                self.send(state.count_status, state.count_body if state.count_body is not None else
                          {"input_tokens": state.count_value if state.count_value is not None else count})
            elif 8 + len(body["messages"][0]["content"].encode()) // 4 >= state.capacity:
                count = 8 + len(body["messages"][0]["content"].encode()) // 4
                error = {"type": "error", "error": {"type": "invalid_request_error",
                         "message": f"prompt is too long: {count} tokens > {state.capacity - 1} maximum"}}
                if state.accept_oversized:
                    self.send(200, {"content": [{"type": "text", "text": "accepted"}]})
                else:
                    self.send(state.capacity_status,
                              state.capacity_body if state.capacity_body is not None else error)
            elif (8 + len(body["messages"][0]["content"].encode()) // 4
                  + min(body["max_tokens"], state.output_cap) > state.capacity):
                self.send(400, {"type": "error", "error": {"type": "invalid_request_error",
                                "message": "input length and `max_tokens` exceed context limit"}})
            elif body.get("stream"):
                wire = state.sse_prefix + "\n\n".join(
                    "event: " + e["type"] + "\ndata: " + json.dumps(e)
                    for e in state.events) + "\n\n" + state.sse_suffix
                self.send(200, wire, "text/event-stream")
            elif body.get("tool_choice", {}).get("type") == "tool":
                self.send(200, {"id": "msg_tool", "type": "message", "role": "assistant",
                                "stop_reason": state.first_stop, "content": [
                                    {"type": "tool_use", "id": "call_add_1", "name": "add",
                                     "input": state.arguments}]})
            else:
                self.send(200, {"id": "msg_answer", "type": "message", "role": "assistant",
                                "stop_reason": state.final_stop,
                                "content": [{"type": "text", "text": state.answer}]})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    state.url = "http://127.0.0.1:" + str(httpd.server_port)
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def assert_roundtrip(state, report, token=None, sse_events=4):
    assert report["kind"] == "mirage-anthropic-real-agent-roundtrip-v1"
    assert report["health"] == {"status": "ok", "model": "deepseek-v4.1-flash", "max_positions": 128}
    assert report["oversized_request_status"] == 400
    assert report["tool_result"] == 42
    assert report["tool_call"]["content"][0]["id"] == "call_add_1"
    assert report["final_response"]["content"] == [{"type": "text", "text": "42"}]
    assert report["sse_text"] == "READY"
    assert report["sse_events"] == sse_events
    assert len(report["request_seconds"]) == 3
    assert all(seconds >= 0 for seconds in report["request_seconds"])
    assert report["elapsed_seconds"] >= 0
    assert TOKEN not in json.dumps(report)
    assert report["capacity_probe"]["count_attempts"] == 2
    assert report["capacity_probe"]["input_tokens"] >= 128
    assert 0 < report["capacity_probe"]["request_bytes"] <= 8 * 1024 * 1024
    assert len(state.requests) == 7
    assert state.requests[0][0:2] == ("GET", "/healthz")
    assert "X-Api-Key" not in state.requests[0][2]
    for method, path, headers, body in state.requests[1:]:
        assert method == "POST" and path in ("/v1/messages", "/v1/messages/count_tokens")
        assert headers.get("X-Api-Key") == token
        assert TOKEN not in json.dumps(body)
        assert body["model"] == "deepseek-v4.1-flash"
        assert body["thinking"] == {"type": "disabled"}
    assert state.capacity > state.output_cap
    assert state.requests[1][1] == state.requests[2][1] == "/v1/messages/count_tokens"
    assert state.requests[2][3] == state.requests[3][3]
    assert report["capacity_probe"]["request_bytes"] == len(json.dumps(state.requests[3][3]).encode())
    assert state.requests[3][3]["max_tokens"] == 1
    assert len(state.requests[1][3]["messages"][0]["content"]) < len(state.requests[2][3]["messages"][0]["content"])
    first, second = state.requests[4][3], state.requests[5][3]
    assert first["tool_choice"] == {"type": "tool", "name": "add"}
    assert first["tools"][0]["name"] == "add"
    assert first["tools"][0]["input_schema"]["additionalProperties"] is False
    assert second["tool_choice"] == {"type": "none"}
    assert second["messages"][-1] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_add_1", "content": "42"}]}


def test_legacy_anonymous_roundtrip():
    with server() as state:
        assert_roundtrip(state, gate.run(state.url + "/"))


def test_authenticated_roundtrip(capsys):
    with server(token=TOKEN) as state:
        assert_roundtrip(state, gate.run(state.url, api_token=TOKEN), TOKEN)
    output = capsys.readouterr()
    assert TOKEN not in output.out + output.err


def test_initial_and_interleaved_keepalive_pings_are_accepted():
    ping = {"type": "ping"}
    with server(events=[ping, START, ping, TEXT, DELTA, ping, STOP]) as state:
        assert_roundtrip(state, gate.run(state.url), sse_events=7)


INVALID_STREAMS = {
    "missing_reason": [START, TEXT, {"type": "message_delta", "delta": {}}, STOP],
    "wrong_reason": [START, TEXT, {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, STOP],
    "missing_delta": [START, TEXT, STOP],
    "duplicate_start": [START, START, TEXT, DELTA, STOP],
    "duplicate_delta": [START, TEXT, DELTA, DELTA, STOP],
    "duplicate_stop": [START, TEXT, DELTA, STOP, STOP],
    "after_stop": [START, TEXT, DELTA, STOP, {"type": "ping"}, STOP],
    "event_after_terminal": [START, TEXT, DELTA, STOP, {"type": "ping"}],
    "delta_before_start": [DELTA, START, TEXT, STOP],
    "delta_after_stop": [START, TEXT, STOP, DELTA, STOP],
    "missing_stop": [START, TEXT, DELTA],
    "missing_start": [TEXT, DELTA, STOP],
    "non_ping_before_start": [{"type": "content_block_start"}, START, TEXT, DELTA, STOP],
    "error": [START, {"type": "error", "error": {"message": TOKEN}}, TEXT, DELTA, STOP],
    "wrong_text": [START, {"type": "content_block_delta", "delta": {"text": TOKEN}}, DELTA, STOP],
}


@pytest.mark.parametrize("events", INVALID_STREAMS.values(), ids=INVALID_STREAMS)
def test_rejects_invalid_sse(events):
    with server(events=events) as state:
        with pytest.raises(AssertionError) as error:
            gate.run(state.url)
    assert TOKEN not in str(error.value)


@pytest.mark.parametrize("event", [{"type": "ping"}, {"type": "error"}])
def test_no_space_data_after_terminal_is_rejected(event):
    with server(sse_suffix="data:" + json.dumps(event) + "\n\n") as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("path,expected_requests", [("/v1/messages", 4), ("/v1/messages/count_tokens", 2)])
def test_authenticated_post_redirect_never_reaches_second_server(status, path, expected_requests):
    with server() as destination:
        with server(token=TOKEN, redirect=destination.url + "/capture", redirect_status=status,
                    redirect_path=path) as origin:
            with pytest.raises(AssertionError) as error:
                gate.run(origin.url, api_token=TOKEN)
        assert len(origin.requests) == expected_requests
        assert origin.requests[-1][2].get("X-Api-Key") == TOKEN
        assert destination.requests == []
        assert TOKEN not in str(error.value)


def test_health_redirect_is_rejected():
    with server() as destination:
        with server(redirect_health=True, redirect=destination.url + "/healthz") as origin:
            with pytest.raises(AssertionError):
                gate.run(origin.url)
        assert destination.requests == []


@pytest.mark.parametrize("options", [
    {"arguments": {"a": 18, "b": 24}}, {"answer": "41"},
    {"first_stop": "end_turn"}, {"final_stop": "max_tokens"},
    {"health_status": "loading"}, {"capacity_status": 500},
    {"capacity_body": "some other rejection"},
    {"capacity_body": {"type": "error", "error": {"type": "invalid_request_error", "message": "generic 400"}}},
    {"capacity_body": {"type": "error", "error": {"type": "other_error", "message": "prompt is too long: 133 tokens > 127 maximum"}}},
    {"capacity_status": 413}, {"accept_oversized": True},
    {"capacity_body": {}}, {"capacity_body": []},
    {"capacity_body": {"type": "other", "error": {"type": "invalid_request_error", "message": "prompt is too long: 133 tokens > 127 maximum"}}},
    {"capacity_body": {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long: 134 tokens > 127 maximum"}}},
    {"capacity_body": {"type": "error", "error": {"type": "invalid_request_error", "message": "prompt is too long: 133 tokens > 128 maximum"}}},
])
def test_preserves_tool_health_and_capacity_rejections(options):
    with server(**options) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)


def test_capacity_error_does_not_echo_server_body():
    with server(capacity_status=500, capacity_body=TOKEN) as state:
        with pytest.raises(AssertionError) as error:
            gate.run(state.url)
    assert TOKEN not in str(error.value)


@pytest.mark.parametrize("value", [0, -1, True, "128", 1.5])
def test_invalid_counts_never_reach_generation(value):
    with server(count_value=value) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)
        assert all(path != "/v1/messages" for _, path, _, _ in state.requests)


@pytest.mark.parametrize("body", [{}, {"input_tokens": None}, "malformed JSON", []])
def test_malformed_count_response_is_rejected(body):
    with server(count_body=body) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)
        assert len(state.requests) == 2


@pytest.mark.parametrize("status", [400, 401, 413, 500])
def test_count_http_errors_do_not_count_as_capacity_success(status):
    with server(count_status=status, count_body=TOKEN) as state:
        with pytest.raises(AssertionError) as error:
            gate.run(state.url)
        assert TOKEN not in str(error.value)
        assert len(state.requests) == 2


def test_count_requires_auth_before_generation():
    with server(token=TOKEN) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url, api_token="wrong-fixture-token")
        assert len(state.requests) == 2
        assert state.requests[-1][1] == "/v1/messages/count_tokens"


def test_incorrect_count_cannot_qualify_an_accepted_prompt():
    with server(count_value=128) as state:
        with pytest.raises(AssertionError, match="oversized request was accepted"):
            gate.run(state.url)
        assert len(state.requests) == 3
        assert state.requests[-1][3]["max_tokens"] == 1


@pytest.mark.parametrize("capacity", [0, -1, True, "128", 1.5])
def test_invalid_capacity_is_rejected_before_posts(capacity):
    with server(capacity=capacity) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)
        assert len(state.requests) == 1


@pytest.mark.parametrize("options,attempts", [
    ({"count_value": 127}, 4),
    ({"capacity": 1_000_000_000, "count_value": 1}, 1),
    # The content itself fits exactly, but JSON envelope bytes exceed 8 MiB.
    ({"capacity": 1_024_000, "count_value": 1100}, 1),
])
def test_count_probe_bounds_prevent_generation(options, attempts):
    with server(**options) as state:
        with pytest.raises(AssertionError):
            gate.run(state.url)
        assert len(state.requests) == attempts + 1
        assert all(path != "/v1/messages" for _, path, _, _ in state.requests)
        assert all(len(json.dumps(body).encode()) <= 8 * 1024 * 1024
                   for _, _, _, body in state.requests[1:])


@pytest.mark.parametrize("token_file", [False, True])
def test_cli_anonymous_and_token_file(tmp_path, token_file):
    args = []
    if token_file:
        path = tmp_path / "api-token"
        path.write_text(" \n" + TOKEN + "\n ")
        args = ["--api-token-file", str(path)]
    with server(token=TOKEN if token_file else None) as state:
        result = subprocess.run([sys.executable, str(SCRIPT), "--url", state.url, *args],
                                text=True, capture_output=True, timeout=15)
        assert result.returncode == 0, result.stderr
        assert_roundtrip(state, json.loads(result.stdout), TOKEN if token_file else None)
    assert TOKEN not in result.stdout + result.stderr


def test_cli_rejects_empty_token_file_before_any_request(tmp_path):
    path = tmp_path / "empty-token"
    path.write_text(" \n\t")
    with server() as state:
        result = subprocess.run([sys.executable, str(SCRIPT), "--url", state.url,
                                 "--api-token-file", str(path)],
                                text=True, capture_output=True, timeout=15)
        assert result.returncode != 0
        assert "token file must not be empty" in result.stderr.lower()
        assert state.requests == []


def test_invalid_header_token_does_not_appear_in_cli_diagnostics(tmp_path):
    path = tmp_path / "invalid-token"
    path.write_text(TOKEN + "\nsecond-line")
    with server() as state:
        result = subprocess.run([sys.executable, str(SCRIPT), "--url", state.url,
                                 "--api-token-file", str(path)],
                                text=True, capture_output=True, timeout=15)
        assert result.returncode != 0
        assert TOKEN not in result.stdout + result.stderr
        assert state.requests == []

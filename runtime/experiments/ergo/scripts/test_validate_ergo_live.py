#!/usr/bin/env python3
"""Offline unit tests for validate_ergo_live.py (mock OpenAI + Anthropic gateway & Prometheus)."""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_ergo_live as val


class FakeGatewayServer:
    def __init__(self) -> None:
        self.drafts = 100
        self.accepted = 300
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self._json(200, {"status": "ok", "active_recipe_id": "ergo-uncensored-308"})
                elif self.path == "/v1/models":
                    self._json(200, {"data": [{"id": "ergo-uncensored-exl3-3.08bpw"}]})
                elif self.path == "/metrics/prometheus":
                    body = (
                        f"dgpp_kv_cache_usage_perc 0.18\n"
                        f"dgpp_spec_decode_num_drafts_total {outer.drafts}\n"
                        f"dgpp_spec_decode_num_accepted_tokens_total {outer.accepted}\n"
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self._json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                outer.drafts += 10
                outer.accepted += 35

                if self.path == "/v1/messages/count_tokens":
                    self._json(200, {"input_tokens": 12})
                    return

                if self.path == "/v1/messages":
                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        evs = [
                            ("message_start", {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 20, "cache_read_input_tokens": 5}}}),
                            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "思考"}}),
                            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "无交换机环网直接连接相邻节点。"}}),
                            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 16}}),
                            ("message_stop", {"type": "message_stop"}),
                        ]
                        for et, obj in evs:
                            self.wfile.write(f"event: {et}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.005)
                        return
                    if body.get("tools"):
                        self._json(200, {
                            "id": "msg_tool",
                            "type": "message",
                            "stop_reason": "tool_use",
                            "content": [{"type": "tool_use", "id": "tu_1", "name": "get_cluster_temp", "input": {"host": "spark-33bb"}}],
                        })
                        return
                    self._json(200, {
                        "id": "msg_ok",
                        "type": "message",
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "MIRAGE_ANTH_OK"}],
                    })
                    return

                if self.path == "/v1/chat/completions":
                    prompt = str((body.get("messages") or [{}])[-1].get("content") or "")
                    if not body.get("stream"):
                        self._json(200, {"choices": [{"message": {"content": "MIRAGE_OAI_OK"}}]})
                        return
                    if "甲、乙、丙" in prompt:
                        ans = "只有乙说了真话。"
                    elif "merge_intervals" in prompt:
                        ans = "def merge_intervals(intervals):\n    intervals.sort()\n    return intervals"
                    elif "2^100" in prompt:
                        ans = "2^3 ≡ 1 (mod 7), so 2^100 ≡ 2 (mod 7). Answer: 2"
                    else:
                        ans = (
                            "'Keep your head down,' Mara whispered beside the rain-slicked alley door. "
                            "'The precinct captain took two envelopes from the dockyard syndicate last night.' "
                            "'If you file that warrant before dawn, they will bury both of us before sunrise.' "
                            "'Take the ledger copy and disappear until the federal prosecutor lands.'"
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for piece in (ans[: len(ans) // 2], ans[len(ans) // 2 :]):
                        chunk = {"choices": [{"delta": {"content": piece}, "finish_reason": None}]}
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    end_chunk = {
                        "choices": [{"delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 40, "prompt_tokens_details": {"cached_tokens": 10}},
                    }
                    self.wfile.write(f"data: {json.dumps(end_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()

            def _json(self, code, obj):
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.srv.server_address[1]
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


class TestValidateErgoLive(unittest.TestCase):
    def test_live_suite_end_to_end_against_mock(self):
        srv = FakeGatewayServer()
        try:
            url = f"http://127.0.0.1:{srv.port}"
            rep = val.run_live_suite(
                gateway_url=url,
                api_key="sk-test-dummy",
                served_model="ergo-uncensored-exl3-3.08bpw",
                metrics_url=f"{url}/metrics/prometheus",
                max_tokens_bench=64,
                skip_c4=False,
            )
            self.assertTrue(rep["overall_pass"], rep["failures"])
            self.assertEqual(rep["benchmarks"]["c4"]["ok_streams"], "4/4")
            self.assertAlmostEqual(rep["benchmarks"]["c1"]["c1_code"]["spec_tau"], 4.5, places=2)
            self.assertAlmostEqual(rep["benchmarks"]["c1"]["c1_code"]["kv_usage_pct"], 18.0, places=1)
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()

"""K3 protocol and pipeline tests. Pass --raw to include the real BPE table."""

import argparse
import base64
import io
import json
import secrets
import threading
import unittest
import urllib.request
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from chat import Prompt, Reply
from pipeline import HIDDEN, Pipeline
from serve import Engine, Handler, ThreadingHTTPServer, anthropic_to_openai_request
from tokenizer import CLOSE, END, OPEN, SEP, Tokenizer


class Bytes:
    pieces = tuple(bytes([i]) for i in range(256))

    def encode(self, s):
        return list(s.encode())


class Worker:
    def __init__(
        self, host, directory, begin, end, capacity, snapshots, head, draft, container
    ):
        self.end = end
        self.head = head
        self.pos = 0
        self.snaps = {}
        self.p = SimpleNamespace(poll=lambda: None)

    def close(self):
        pass

    def response(self):
        pass

    def call(self, command):
        opcode, *args = command.split()
        if opcode == "R":
            self.pos = 0
            self.snaps.clear()
        elif opcode == "S":
            self.snaps[args[0]] = self.pos
        else:
            self.pos = self.snaps[args[0]]

    def embed(self, ids):
        return b"".join(i.to_bytes(4, "little") + bytes(4 * HIDDEN - 4) for i in ids)

    def propose(self, anchor):
        return [anchor + 1, anchor + 2, 2, 1]

    def forward(self, data, n, pos, mode):
        assert self.pos == pos and 1 <= n <= 4
        self.pos += n
        if mode == "G":
            logits = array("f", [0.0]) * 256
            logits[
                (int.from_bytes(data[(n - 1) * 4 * HIDDEN :][:4], "little") + 1) % 256
            ] = 1.0
            return logits.tobytes()
        return data if mode == "F" else b""


class Checks(unittest.TestCase):
    def setUp(self):
        with patch("pipeline.Stage", Worker):
            self.model = Pipeline(["-"] * 4, ".", 1024, 3, True)
        self.addCleanup(self.model.close)
        self.tok = Bytes()

    def test_verify(self):
        p = self.model
        p.prefill([3, 4, 5], marks=[1])
        self.assertEqual(p.verify(6, 8, []), ([7, 8, 9], 2, 4))
        self.assertEqual(p.history, [3, 4, 5, 6, 7, 8])
        self.assertEqual([s.pos for s in p.stages], [6] * 4)
        self.assertEqual(p.verify(9, 8, [10]), ([10], 1, 4))
        self.assertEqual([s.pos for s in p.stages], [7] * 4)
        self.assertEqual(p.prefill([3, 4, 9])[0], 2)
        self.assertEqual(p.prefill([3, 4, 9])[0], 2)
        self.assertEqual(p.prefill([3, 5, 7])[0], 1)
        self.assertEqual(p.prefill([8, 9])[0], 0)
        self.assertEqual(p.verify(10, 2, []), ([11, 12], 1, 1))

    def test_ragged_prefill(self):
        prompt = list(range(100))
        got, out = self.model.prefill(prompt, marks=(19,))
        self.assertEqual(got, 0)
        self.assertEqual(out.index(max(out)), 100)
        self.assertEqual([s.pos for s in self.model.stages], [100] * 4)
        self.assertEqual(self.model.prefill(prompt[:71] + [47])[0], 19)

    def test_rollback_each_offset(self):
        p = self.model
        for n in range(5):
            guesses = [21, 22, 23, 24]
            if n < 4:
                guesses[n] = 42
            p.stages[-1].propose = lambda _, g=guesses: g
            before = len(p.history)
            tokens, match, _ = p.verify(20, 6, [])
            self.assertEqual(tokens, list(range(21, 22 + n)))
            self.assertEqual(match, n)
            self.assertTrue(
                all(s.pos == before + 1 + n == len(p.history) for s in p.stages)
            )

    def test_xtml(self):
        args = {"a": 0, "b": [1, 2], "x": "中文", "y": True, 'k"': None}
        msg = {
            "role": "assistant",
            "content": "hello",
            "tool_calls": [
                {
                    "id": "abc",
                    "function": {"name": "f&n", "arguments": json.dumps(args)},
                }
            ],
        }
        ids = Prompt(self.tok, {"messages": [msg]}).ids
        r = Reply(self.tok)
        start = ids.index(SEP, ids.index(SEP) + 1) + 1
        events = [r.push(i) for i in ids[start : ids.index(END)]]
        self.assertEqual("".join(d.get("content", "") for d in events), "hello")
        call = next(d["tool_calls"][0]["function"] for d in events if "tool_calls" in d)
        self.assertEqual(call["name"], "f&n")
        self.assertEqual(json.loads(call["arguments"]), args)

    def test_required_call(self):
        req = anthropic_to_openai_request(
            {
                "messages": [{"role": "user", "content": "add"}],
                "tools": [{"name": "add", "input_schema": {"type": "object"}}],
                "tool_choice": {"type": "any"},
            }
        )
        prompt = Prompt(self.tok, req)
        parser = prompt.reply([])
        self.assertEqual(parser.calls, 0)
        self.assertIsNone(parser.channel)
        for tok in [
            OPEN,
            *b'argument key="a" type="number"',
            SEP,
            ord("2"),
            CLOSE,
            *b"argument",
            SEP,
            CLOSE,
            *b"call",
            SEP,
        ]:
            delta = parser.push(tok)
        func = delta["tool_calls"][0]["function"]
        self.assertEqual(func["name"], "add")
        self.assertEqual(json.loads(func["arguments"]), {"a": 2})
        req["tools"].append({"type": "function", "function": {"name": "subtract"}})
        self.assertIsNone(Prompt(self.tok, req).reply([]).call)
        req["tool_choice"] = {"type": "function", "function": {"name": "subtract"}}
        self.assertEqual(Prompt(self.tok, req).reply([]).call[0], "subtract")

    def test_stream(self):
        r = Reply(self.tok, True, ["abc"])
        tokens = [
            *("文".encode()),
            CLOSE,
            *b"think",
            SEP,
            OPEN,
            *b"response",
            SEP,
            *b"xyzabc",
        ]
        deltas = [r.push(t) for t in tokens]
        self.assertTrue(r.stopped)
        self.assertEqual("".join(d.get("content", "") for d in deltas), "xyz")
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "文")

    def test_media(self):
        from PIL import Image

        def image(rgb):
            buf = io.BytesIO()
            Image.new("RGB", (84, 56), rgb).save(buf, format="PNG")
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                },
            }

        red, blue = image("red"), image("blue")
        body = {
            "messages": [
                {"role": "user", "content": [red]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "x", "name": "look", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "x", "content": [blue]}
                    ],
                },
            ]
        }
        text_only = anthropic_to_openai_request(body)
        self.assertIn("image omitted", text_only["messages"][0]["content"])
        req = anthropic_to_openai_request(body, preserve_images=True)
        prompt = Prompt(self.tok, req)
        rows = [v for v in prompt.ids if isinstance(v, tuple)]
        self.assertEqual(len(rows), 12)
        self.assertNotEqual(rows[0], rows[6])
        prompt.images.vision = SimpleNamespace(
            image=lambda h, w, data: bytes(h * w * HIDDEN)
        )
        self.assertEqual(len(prompt.images[rows[6]]), HIDDEN * 4)
        self.model.prefill(rows[:6], images=prompt.images)
        self.assertEqual(self.model.prefill(rows[:6], images=prompt.images)[0], 5)
        self.assertEqual(self.model.prefill(rows[6:], images=prompt.images)[0], 0)

    def test_http(self):
        key = secrets.token_hex(12)
        vision = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None))
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.key = key.encode()
            server.engine = Engine(self.tok, self.model, vision)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()

            def request(path, stream=False):
                payload = {
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 5,
                    "stream": stream,
                }
                q = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_port}/v1/" + path,
                    data=json.dumps(payload).encode(),
                    headers={"x-api-key": key},
                )
                with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    q, timeout=10
                ) as r:
                    return r.read()

            # Feed a known ASCII logit sequence after structural prompt tokens.
            real = self.model.prefill

            def start(*args):
                kept, _ = real(*args)
                return kept, [0.0] * 65 + [1.0]

            self.model.prefill = start
            try:
                count = json.loads(request("messages/count_tokens"))["input_tokens"]
                reply = json.loads(request("messages"))
                self.assertEqual(reply["content"][0]["text"], "ABCDE")
                self.assertEqual(reply["usage"]["input_tokens"], count)
                chat = json.loads(request("chat/completions"))
                self.assertEqual(
                    chat["usage"]["prompt_tokens_details"]["cached_tokens"], count - 1
                )
                self.assertEqual(chat["choices"][0]["message"]["content"], "ABCDE")
                events = request("messages", True)
                self.assertIn(b"event: message_stop", events)
                self.assertIn(b"event: content_block_delta", events)
                self.assertIn(b"[DONE]", request("chat/completions", True))
            finally:
                server.shutdown()
                t.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw")
    opt = p.parse_args()
    if opt.raw:
        tok = Tokenizer(opt.raw)
        assert tok.encode("你好") == [33845]
        assert tok.encode("<|open|>") == [27, 91, 4454, 91, 29]
        assert Prompt(tok, {"messages": [{"role": "user", "content": "1+1="}]}).ids == [
            163587,
            2778,
            6244,
            878,
            2482,
            1,
            163589,
            16,
            10,
            16,
            28,
            163588,
            2778,
            163589,
            163586,
            163587,
            2778,
            6244,
            878,
            69702,
            1,
            163589,
            163587,
            12092,
            163589,
        ]
    unittest.main(argv=["frontend_test"])

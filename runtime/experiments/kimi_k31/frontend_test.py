"""K3 protocol and pipeline tests. Pass --raw to include the real BPE table."""

import argparse
import base64
import hashlib
import http.client
import importlib.util
import io
import json
import os
import secrets
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from chat import OutputError, Prompt, Reply
from pipeline import HIDDEN, Pipeline
from serve import Engine, Handler, ThreadingHTTPServer, anthropic_to_openai_request
from tokenizer import CLOSE, END, EOS, OPEN, SEP, Tokenizer
from vision import VisionError
from worker_pipe import WorkerError, WorkerPipe


class Bytes:
    pieces = tuple(bytes([i]) for i in range(256))

    def encode(self, s):
        return list(s.encode())


class Worker:
    def __init__(
        self, host, directory, begin, end, capacity, snapshots, head, draft, container
    ):
        self.first = begin
        self.end = end
        self.head = head
        self.pos = 0
        self.snaps = {}
        self.disk = {}
        self.modes = []
        self.p = SimpleNamespace(poll=lambda: None)

    def abort(self):
        pass

    def close(self):
        pass

    def response(self):
        pass

    def call(self, command, count=0):
        opcode, *args = command.split()
        if opcode in ("H", "I", "W"):
            assert count == 1
            slot, n, key = args
            if opcode == "W":
                self.disk[slot] = (n, key, True)
            match = self.disk.get(slot, ())[:2] == (n, key)
            if opcode == "I":
                match = match and self.disk[slot][-1]
                self.pos = int(n) if match else 0
                self.snaps.clear()
            return array("f", [float(match)]).tobytes()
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
        assert self.pos == pos and 1 <= n <= 1024
        if mode.upper() == "T":
            assert bool(data) == (self.first == 0)
        self.modes.append((mode, pos, n))
        self.pos += n
        if mode in ("G", "V"):
            logits = array("f", [0.0]) * 256
            logits[
                (int.from_bytes(data[(n - 1) * 4 * HIDDEN :][:4], "little") + 1) % 256
            ] = 1.0
            if mode == "V":
                return array("f", [logits.index(1.0)]).tobytes()
            return logits.tobytes()
        return data if mode.upper() == "F" else b""


class Checks(unittest.TestCase):
    def test_effort_round_trip(self):
        import serve
        messages = [{"role": "user", "content": "read"}]
        low = Prompt(Bytes(), {"messages": messages, "reasoning_effort": "low"})
        self.assertTrue(low.thinking)
        converted = serve.messages_request({"messages": messages, "thinking": {"type": "adaptive"},
                                            "output_config": {"effort": "low"}})
        self.assertEqual(Prompt(Bytes(), converted).ids, low.ids)
        self.assertNotEqual(Prompt(Bytes(), dict(converted, reasoning_effort="max")).ids, low.ids)
        disabled = serve.messages_request({"messages": messages, "thinking": {"type": "disabled"},
                                           "output_config": {"effort": "max"}})
        self.assertFalse(Prompt(Bytes(), disabled).thinking)
        for anthropic_effort, expected in (
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "max"),
            ("max", "max"),
        ):
            mapped = serve.messages_request({
                "messages": messages,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": anthropic_effort},
            })
            self.assertEqual(mapped.get("reasoning_effort"), expected)
            self.assertEqual(
                Prompt(Bytes(), mapped).ids,
                Prompt(Bytes(), {"messages": messages, "reasoning_effort": expected}).ids,
            )
        with self.assertRaises(ValueError):
            Prompt(Bytes(), {"messages": messages, "reasoning_effort": "invalid"})
        for bad_effort in ("invalid", {}, ["medium"], 123):
            with self.assertRaises(ValueError):
                Prompt(Bytes(), serve.messages_request({
                    "messages": messages,
                    "thinking": {"type": "adaptive"},
                    "output_config": {"effort": bad_effort},
                }))
        with self.assertRaises(ValueError):
            serve.messages_request({
                "messages": messages,
                "output_config": ["medium"],
            })

    def test_preserve_history_thinking_isolates_history_from_current_turn(self):
        hist_thought = "checking historical station state"
        messages = [
            {"role": "user", "content": "status?"},
            {
                "role": "assistant",
                "reasoning_content": hist_thought,
                "content": "checked",
            },
            {"role": "user", "content": "next?"},
        ]
        tok = Bytes()

        def decode_bytes(ids):
            return b"".join(tok.pieces[i] if i < len(tok.pieces) else b"|" for i in ids)

        high_vis = Prompt(tok, {"messages": messages, "reasoning_effort": "high"})
        high_hid = Prompt(
            tok,
            {
                "messages": messages,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "thinking_effort": "high", "preserve_history_thinking": False},
            },
        )
        off_hid = Prompt(
            tok,
            {"messages": messages, "chat_template_kwargs": {"enable_thinking": False}},
        )
        off_vis = Prompt(
            tok,
            {
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False, "preserve_history_thinking": True},
            },
        )

        # Current-turn reasoning mode stays strictly decoupled from historical <think> visibility.
        self.assertTrue(high_vis.thinking and high_vis.history_thinking)
        self.assertTrue(high_hid.thinking and not high_hid.history_thinking)
        self.assertFalse(off_hid.thinking or off_hid.history_thinking)
        self.assertTrue(not off_vis.thinking and off_vis.history_thinking)

        # Historical thought text is rendered iff history_thinking is True.
        needle = hist_thought.encode()
        self.assertIn(needle, decode_bytes(high_vis.ids))
        self.assertNotIn(needle, decode_bytes(high_hid.ids))
        self.assertNotIn(needle, decode_bytes(off_hid.ids))
        self.assertIn(needle, decode_bytes(off_vis.ids))

        # Current-turn opening token tag matches self.thinking, never history_thinking.
        self.assertTrue(decode_bytes(high_hid.ids).endswith(b"|think|"))
        self.assertTrue(decode_bytes(off_vis.ids).endswith(b"|response|"))

        # Exact symmetric token delta for historical <think>...</think> across high and off.
        delta_high = len(high_vis.ids) - len(high_hid.ids)
        delta_off = len(off_vis.ids) - len(off_hid.ids)
        self.assertGreater(delta_high, len(needle))
        self.assertEqual(delta_high, delta_off)

        # Default omitted matches explicit None.
        off_none = Prompt(
            tok,
            {
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False, "preserve_history_thinking": None},
            },
        )
        self.assertEqual(off_none.ids, off_hid.ids)

        # Non-boolean values are rejected with ValueError (-> HTTP 400).
        for bad in ("true", 1, 0, [], {}):
            with self.assertRaises(ValueError):
                Prompt(
                    tok,
                    {
                        "messages": messages,
                        "chat_template_kwargs": {"enable_thinking": False, "preserve_history_thinking": bad},
                    },
                )
            with self.assertRaises(ValueError):
                Prompt(
                    tok,
                    {
                        "messages": messages,
                        "chat_template_kwargs": {"enable_thinking": False, "constrained_json": bad},
                    },
                )

        # constrained_json and ephemeral_tail do not alter rendered prompt tokens.
        off_const = Prompt(
            tok,
            {
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False, "constrained_json": True},
            },
        )
        self.assertEqual(off_const.ids, off_hid.ids)
        self.assertIsNone(off_const.ephemeral_mark)

        off_eph = Prompt(
            tok,
            {
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False, "ephemeral_tail": True},
            },
        )
        self.assertEqual(off_eph.ids, off_hid.ids)
        # ephemeral_mark points strictly before the final user message ("next?").
        self.assertIsNotNone(off_eph.ephemeral_mark)
        prefix_bytes = decode_bytes(off_eph.ids[: off_eph.ephemeral_mark])
        tail_bytes = decode_bytes(off_eph.ids[off_eph.ephemeral_mark :])
        self.assertIn(b"checked", prefix_bytes)
        self.assertNotIn(b"next?", prefix_bytes)
        self.assertIn(b"next?", tail_bytes)

        # Single-message prompt has no prior history -> ephemeral_mark remains None.
        single_eph = Prompt(
            tok,
            {
                "messages": [{"role": "user", "content": "only"}],
                "chat_template_kwargs": {"enable_thinking": False, "ephemeral_tail": True},
            },
        )
        self.assertIsNone(single_eph.ephemeral_mark)

        for bad in ("true", 1, 0, [], {}):
            with self.assertRaises(ValueError):
                Prompt(
                    tok,
                    {
                        "messages": messages,
                        "chat_template_kwargs": {"enable_thinking": False, "ephemeral_tail": bad},
                    },
                )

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

    def test_fused_tip(self):
        for length in (1, 2, 7, 16, 17, 31, 128, 129, 130, 385, 386, 512, 513, 514):
            with self.subTest(length=length):
                p = self.model
                p.reset()
                prompt = [i % 190 for i in range(length)]
                _, logits = p.prefill(prompt)
                self.assertEqual(logits.index(max(logits)), prompt[-1] + 1)
                self.assertEqual(p.history, prompt)
                self.assertEqual([s.pos for s in p.stages], [length] * 4)
                if length > 1:
                    slot = p.checkpoints[length - 1]
                    self.assertEqual(
                        [s.snaps[str(slot)] for s in p.stages], [length - 1] * 4
                    )
                keep, replay = p.prefill(prompt)
                self.assertEqual(keep, length - 1)
                self.assertEqual(logits, replay)

    def test_preserve_tools_when_environment_is_last(self):
        def build(question):
            return Prompt(
                self.tok,
                {
                    "tools": [{"type": "function", "function": {"name": "add"}}],
                    "messages": [
                        {"role": "system", "content": "stable"},
                        {"role": "user", "content": question},
                        {"role": "system", "content": "environment"},
                    ],
                },
            )

        first, second = build("1"), build("2")
        self.assertEqual(first.marks, second.marks)
        self.assertEqual(len(first.marks), 2)
        self.assertEqual(first.ids[: first.marks[-1]], second.ids[: second.marks[-1]])
        self.model.slots = 4
        self.model.prefill(first.ids, first.marks)
        for _ in range(6):
            self.model.forward([5])
            self.model.save()
        self.assertEqual(
            self.model.prefill(second.ids, second.marks)[0], first.marks[-1]
        )

    def test_persistent_prefix_quorum(self):
        p = self.model
        p.capacity = 4096
        p.prefix_key = hashlib.sha256(b"fixture")
        prompt = [5] * 1365
        marks = [1280]
        p.prefill(prompt, marks)
        self.assertEqual(p.disk_writes, 1)
        self.assertEqual(
            sum(n for mode, pos, n in p.stages[-1].modes if mode == "p"), 256
        )
        p.reset()
        self.assertEqual(p.prefill(prompt, marks)[0], 1280)
        p.reset()
        bad = p.stages[1].disk
        bad["0"] = (*bad["0"][:2], False)
        self.assertEqual(p.prefill(prompt, marks)[0], 0)
        self.assertEqual(p.disk_failures, 1)
        p.reset()
        bad.clear()
        self.assertEqual(p.prefill(prompt, marks)[0], 0)
        self.assertEqual(p.disk_hits, 1)
        self.assertEqual(p.prefill([3] + prompt[1:], marks)[0], 0)

    def test_overlapped_prefix_boundaries(self):
        p = self.model
        p.capacity = 8192
        p.prefix_key = hashlib.sha256(b"test").copy()
        text = [(i * 41) % 181 for i in range(3491)]
        marks = [1087, 2215]
        keep, logits = p.prefill(text, marks)
        self.assertEqual((keep, p.disk_writes), (0, 2))
        self.assertEqual(logits.index(max(logits)), text[-1] + 1)
        for cut in marks:
            for rank in p.stages:
                self.assertEqual(rank.snaps[str(p.checkpoints[cut])], cut)
        p.reset()
        self.assertEqual(p.prefill(text, marks)[0], marks[-1])
        self.assertEqual(p.disk_hits, 1)
        self.assertEqual(p.disk_writes, 2)

    def test_direct_batches_and_ssh_tail(self):
        p = self.model
        p.capacity = 1 << 20
        p.direct = True
        p.slots = 4
        text = [12] * 12288 + [42]
        cached, logits = p.prefill(text, marks=[4096, 8192])
        self.assertEqual(cached, 0)
        self.assertEqual(logits.index(1.0), 43)
        for stage in p.stages:
            self.assertEqual(
                stage.modes[:-1],
                [(m, t * 1024, 1024) for t, m in enumerate("tttT" * 3)],
            )
            self.assertEqual(stage.modes[-1], ("G" if stage.head else "F", 12288, 1))
        keep, replay = p.prefill(text)
        self.assertEqual((keep, replay), (12288, logits))

    def test_direct_suffix_and_short_checkpoint_tail(self):
        p = self.model
        p.direct = True
        p.capacity = 1 << 20
        p.slots = 4
        text = [3] * 1914 + [18]
        p.prefill(text, marks=[1041])
        modes = p.stages[0].modes
        self.assertEqual([n for m, pos, n in modes], [512, 384, 145, 512, 361, 1])
        self.assertEqual(p.stages[0].snaps[str(p.checkpoints[1041])], 1041)
        self.assertEqual(p.prefill(text[:1041] + [47])[0], 1041)

    def test_tp_partitions_are_complete_and_unchanged(self):
        from tp_pack import layout

        prefix = "language_model.model.layers.1."
        info = {}
        payload = bytearray()

        def add(key, length):
            a = len(payload)
            payload.extend(bytes((a // 4 + j) % 256 for j in range(length)))
            info[prefix + key] = {
                "dtype": "I8",
                "shape": [length],
                "data_offsets": [a, a + length],
            }

        add("self_attn.k_proj.q8_weight", 32)
        add("self_attn.kv_a_proj_with_mqa.q8_weight", 16)
        add("block_sparse_moe.experts.jt_kbits", 896)
        for i in range(896):
            add(f"block_sparse_moe.experts.{i}.w1.jt_packed", 4)
        restored = bytearray()
        for rank in range(4):
            raw, spans, total = layout(info, 1, rank)
            self.assertEqual(struct.unpack("<Q", raw[:8])[0], len(raw) - 8)
            meta = json.loads(raw[8:])
            blob = b"".join(payload[a:b] for a, b in spans)
            self.assertEqual(len(blob), total)

            def tensor(key, meta=meta, blob=blob):
                a, b = meta[prefix + key]["data_offsets"]
                return blob[a:b]

            self.assertEqual(
                tensor("self_attn.k_proj.q8_weight"), payload[8 * rank : 8 * rank + 8]
            )
            self.assertEqual(
                tensor("self_attn.kv_a_proj_with_mqa.q8_weight"), payload[32:48]
            )
            self.assertEqual(
                tensor("block_sparse_moe.experts.jt_kbits"),
                payload[48 + 224 * rank : 48 + 224 * (rank + 1)],
            )
            for i in range(224):
                restored.extend(tensor(f"block_sparse_moe.experts.{i}.w1.jt_packed"))
        self.assertEqual(restored, payload[944:])

    def test_tp_shard_transfer_and_corruption(self):
        import tp_pack as tp

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "raw"
            folder.mkdir()
            f = folder / tp.name(1)
            meta = {
                "language_model.model.layers.1.self_attn.v_proj.q8_weight": {
                    "dtype": "I8",
                    "shape": [16],
                    "data_offsets": [0, 16],
                }
            }
            header = json.dumps(meta).encode()
            f.write_bytes(struct.pack("<Q", len(header)) + header + bytes(range(16)))
            item = {
                "size": f.stat().st_size,
                "lfs": {"sha256": hashlib.sha256(f.read_bytes()).hexdigest()},
            }
            with patch("tp_pack.manifest", return_value={f.name: item}):
                data = io.BytesIO()
                tp.emit(root, 2, [1], data)
                bad = data.getvalue()[:-1] + bytes([data.getvalue()[-1] ^ 1])
                with self.assertRaisesRegex(ValueError, "verification"):
                    tp.receive(root, 2, [1], io.BytesIO(bad))
                dst = tp.target(root, 2, 1)
                self.assertFalse(dst.exists())
                data.seek(0)
                tp.receive(root, 2, [1], data)
                self.assertTrue(tp.ready(dst, 2, 1, item, True))
                self.assertFalse(tp.ready(dst, 1, 1, item))
                self.assertEqual(dst.read_bytes()[-4:], bytes(range(8, 12)))

    def test_tp_recipe_has_distinct_state(self):
        from deploy import recipe, stage_name

        hosts = [f"node-{i}" for i in range(4)]
        tp = recipe(hosts, tp4=True)
        self.assertEqual(tp["recipe_id"], "kimi-k31-jangt-tp4")
        self.assertEqual(tp["runtime_profile"]["max_context"], 32768)
        self.assertNotIn("pipeline_cuts", tp["runtime_profile"])
        self.assertEqual(tp["runtime_profile"]["mem_floor_gib"], 8)
        self.assertEqual(stage_name(False, tp4=True), "k31_tp")
        for old in (recipe(hosts), recipe(hosts, True, True)):
            self.assertNotEqual(old["deploy"]["unit"], tp["deploy"]["unit"])
            self.assertTrue(
                set(old["deploy"]["containers"]).isdisjoint(tp["deploy"]["containers"])
            )

    def test_variants_do_not_share_workers(self):
        from deploy import recipe, stage_name

        hosts = [f"node-{i}" for i in range(4)]
        exact = recipe(hosts)
        fast = recipe(hosts, True)
        direct = recipe(hosts, True, True)
        self.assertEqual(stage_name(True, True), "k31_stage_roce")
        self.assertEqual(direct["runtime_profile"]["prefill_transport"], "roce")
        self.assertNotIn("prefill_transport", fast["runtime_profile"])
        self.assertEqual(exact["recipe_id"], "kimi-k31-jangt")
        self.assertNotEqual(fast["recipe_id"], exact["recipe_id"])
        self.assertNotEqual(fast["served_model"], exact["served_model"])
        self.assertNotEqual(fast["deploy"]["unit"], exact["deploy"]["unit"])
        self.assertFalse(
            set(exact["deploy"]["containers"]) & set(fast["deploy"]["containers"])
        )
        self.assertNotEqual(stage_name(False), stage_name(True))
        self.assertEqual(exact["base_artifact_id"], fast["base_artifact_id"])
        self.assertEqual(exact["drafter_artifact_id"], fast["drafter_artifact_id"])

    def test_cancel_during_stream(self):
        p = self.model
        p.capacity = 4096

        def cancel(*_):
            raise ConnectionAbortedError

        with self.assertRaises(ConnectionAbortedError):
            p.prefill([42] * 1600, progress=cancel)
        self.assertEqual([s.pos for s in p.stages], [0] * 4)
        self.assertTrue(p.healthy)
        self.assertEqual(p.prefill([2, 3, 4])[0], 0)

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

    def test_serial_tool_dispatch_is_atomic(self):
        call = {"function": {"name": "read", "arguments": {"n": 1}}}

        def run(n, serial, output, truncate=False):
            message = {"role": "assistant", "content": "", "tool_calls": [call] * n}
            ids = Prompt(self.tok, {"messages": [message]}).ids
            if truncate:
                starts = [i for i, tok in enumerate(ids) if tok == OPEN and ids[i + 1:i + 6] == list(b"call ")]
                ids = ids[:ids.index(SEP, starts[1]) + 1] + [EOS]
            start = ids.index(SEP, ids.index(SEP) + 1) + 1
            stream = iter(ids[start:])
            self.model.draft = False
            self.model.prefill = lambda *_: (0, [])
            self.model.greedy_step = lambda _: next(stream)
            req = {"messages": [{"role": "user", "content": "read"}], "parallel_tool_calls": not serial}
            with patch("serve.Sampler.__call__", lambda *_: next(stream)):
                Engine(self.tok, self.model, None).generate(
                    req, Prompt(self.tok, req), lambda d, *_: output.extend(d.get("tool_calls", [])), lambda *_: None)

        out = []
        with self.assertRaises(OutputError):
            run(2, True, out)
        self.assertEqual(out, [])
        with self.assertRaises(OutputError):
            run(2, True, out, truncate=True)
        self.assertEqual(out, [])
        run(1, True, out)
        self.assertEqual(len(out), 1)
        run(2, False, out)
        self.assertEqual(len(out), 3)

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

    def test_forced_scalar_argument(self):
        params = {"type": "object", "required": ["row"], "properties": {"row": {"type": "integer"}}}
        fn = {"name": "read_row", "parameters": params}
        req = {"messages": [{"role": "user", "content": "read row 804"}],
               "tools": [{"type": "function", "function": fn}], "tool_choice": "required"}
        parser = Prompt(self.tok, req).reply([])
        self.assertEqual(parser.argument, {"key": "row", "type": "number"})
        for tok in [*b"804", CLOSE, *b"argument", SEP, CLOSE, *b"call", SEP]:
            delta = parser.push(tok)
        call = delta["tool_calls"][0]["function"]
        self.assertEqual(json.loads(call["arguments"]), {"row": 804})
        req["tool_choice"] = "auto"
        self.assertIsNone(Prompt(self.tok, req).reply([]).call)
        req["tool_choice"] = "required"
        params["required"].append("column")
        self.assertIsNone(Prompt(self.tok, req).reply([]).argument)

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

    def test_pipe_failure_is_not_a_client_disconnect(self):
        p = self.model
        failure = patch.object(p.stages[1], "forward", side_effect=BrokenPipeError())
        with failure, self.assertRaises(WorkerError):
            p.prefill([1, 2, 3, 4, 5])
        self.assertFalse(p.healthy)
        self.assertEqual(p.history, [])
        with self.assertRaises(WorkerError):
            p.forward([1])

    def test_no_reply_timeout(self):
        pipe = WorkerPipe([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with self.assertRaises(WorkerError):
                pipe.line(time.monotonic() + 0.05)
        finally:
            pipe.abort()
            pipe.close()

    def test_failed_verify_resets_all_ranks(self):
        p = self.model
        p.prefill([3, 4, 5])
        run = p.stages[-1].forward

        def invalid(*args):
            run(*args)
            return array("f", [float("nan")]).tobytes()

        failure = patch.object(p.stages[-1], "forward", side_effect=invalid)
        with failure, self.assertRaises(FloatingPointError):
            p.verify(6, 5, [])
        self.assertTrue(p.healthy)
        self.assertEqual([s.pos for s in p.stages], [0] * 4)
        self.assertFalse(p.checkpoints)
        self.assertFalse(p.history)
        self.assertEqual(p.prefill([1, 2, 3])[0], 0)

    def test_invalid_generated_calls(self):
        for raw in (b"{}", b"NaN", b"Infinity", b"1e500", b"{oops"):
            r = Reply(self.tok)
            args = [
                OPEN,
                *b'call tool="x"',
                SEP,
                OPEN,
                *b'argument key="a" type="number"',
                SEP,
                *raw,
                CLOSE,
                *b"argument",
                SEP,
                CLOSE,
                *b"call",
                SEP,
            ]
            if raw == b"{}":
                args = [OPEN, *b"call", SEP]
            with self.assertRaises(OutputError):
                for tok in args:
                    r.push(tok)
            self.assertEqual(r.calls, 0)

    def test_historical_result_name_and_index_are_independent(self):
        calls = [
            {"id": key, "function": {"name": key, "arguments": '{"ids":[1,2],"n":1e2}'}}
            for key in ("first", "second")
        ]
        messages = [
            {"role": "assistant", "content": "", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "second", "content": "ok"},
        ]
        prompt = Prompt(self.tok, {"messages": messages})
        rendered = bytes(i for i in prompt.ids if i < 256)
        self.assertIn(b'role="tool" tool="second" index="1"', rendered)
        self.assertIn(b"[1,2]", rendered)
        self.assertIn(b"1e2", rendered)
        self.assertNotIn("tool", messages[1])
        for invalid in ('{"a": 2}junk', '{"a": 2,}', '{"a": NaN}', '[]', []):
            calls[0]["function"]["arguments"] = invalid
            with self.subTest(invalid=invalid), self.assertRaises((ValueError, TypeError)):
                Prompt(self.tok, {"messages": messages})

    def test_developer_and_tool_prefix(self):
        tools = [
            {"type": "function", "function": {"name": v}} for v in ("first", "other")
        ]
        req = {"messages": [{"role": "developer", "content": "hi"}], "tools": tools}
        ordinary = Prompt(self.tok, req)
        req["tool_choice"] = tools[1]
        specific = Prompt(self.tok, req)
        root = ordinary.marks[0]
        self.assertEqual(specific.ids[:root], ordinary.ids[:root])
        self.assertEqual(specific.reply([]).call[0], "other")
        img = {"type": "image"}
        request = anthropic_to_openai_request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            "one",
                            "two",
                            img,
                            {
                                "type": "tool_result",
                                "is_error": True,
                                "content": ["[ERROR] err", "more", img],
                            },
                        ],
                    }
                ]
            },
            preserve_images=True,
        )
        self.assertEqual(
            request["messages"][0]["content"][0]["text"], "[ERROR] err\nmore"
        )
        self.assertEqual(request["messages"][1]["content"][0]["text"], "one\ntwo")

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "image test requires Pillow")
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

            def request(path, stream=False, **kw):
                payload = {
                    "messages": [{"role": "user", "content": "x"}],
                    "max_tokens": 5,
                    "stream": stream,
                    **kw,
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
                if importlib.util.find_spec("PIL"):
                    from PIL import Image

                    b = io.BytesIO()
                    Image.new("RGB", (84, 56), "red").save(b, format="JPEG")

                    def image(data):
                        return [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "data": base64.b64encode(data).decode(),
                                        },
                                    }
                                ],
                            }
                        ]

                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        request("messages", messages=image(b.getvalue()[:-8]))
                    self.assertEqual(caught.exception.code, 400)
                    vision.image = lambda *_: (_ for _ in ()).throw(VisionError("OOM"))
                    with self.assertRaises(urllib.error.HTTPError) as caught:
                        request("messages", messages=image(b.getvalue()))
                    self.assertEqual(caught.exception.code, 503)
                    self.assertTrue(server.engine.healthy)
                reply = json.loads(request("messages"))
                self.assertEqual(reply["content"][0]["text"], "ABCDE")
                self.assertEqual(reply["usage"]["input_tokens"], count)
                chat = json.loads(
                    request(
                        "chat/completions",
                        n=None,
                        temperature=None,
                        max_completion_tokens=None,
                        top_k=None,
                        top_p=None,
                    )
                )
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


class MockV2Rank:
    supports_inchunk_snap = True

    def __init__(
        self, host, root, rank, capacity, slots, draft, container, prefix_cache
    ):
        self.first = self.end = self.rank = rank
        self.pos = 0
        self.last_meta = (0, 0, 0)
        self.snaps = {}
        self.disk = {}
        self.turn_budget = None
        self.turn_peak = 0
        self.fail_w = False
        self.fail_x = False
        self.seen_vision_bytes = 0
        self.commands = []
        self.p = SimpleNamespace(poll=lambda: None)
        # Dual-ring 6-step handshake buffer: 2 rings x (2 non-empty + 1 empty)
        self._hand_step = 0
        self.pipe = self

    def abort(self):
        pass

    def close(self):
        pass

    def line(self, deadline=None):
        step = self._hand_step % 3
        self._hand_step += 1
        return b"link 0" if step == 2 else b"link 4"

    def read(self, n, deadline=None):
        return struct.pack("<I", self.rank) if n == 4 else bytes(n)

    def send(self, data, deadline=None):
        pass

    def response(self, expect_count=0, deadline=None):
        return b""

    def call(self, command, payload=b"", count=0, deadline=None):
        self.commands.append(command)
        parts = command.split()
        op = parts[0]
        if op == "R":
            self.pos = 0
            self.snaps.clear()
            return b""
        if op == "S":
            self.snaps[parts[1]] = self.pos
            return b""
        if op == "L":
            self.pos = self.snaps[parts[1]]
            return b""
        if op == "D":
            slot = parts[1]
            self.disk.pop(slot, None)
            return struct.pack("<i", 1)
        if op in ("X?", "X"):
            s_slot, s_n, s_key, l_slot, l_n, l_key = parts[1:7]
            if op == "X" and self.fail_x:
                return struct.pack("<i", 0)
            cur = self.disk.get(l_slot)
            if not cur or cur[:2] != (l_n, l_key) or not cur[-1]:
                return struct.pack("<i", 0)
            peak = max(int(s_n), int(l_n))
            if self.turn_budget is not None and peak > self.turn_budget:
                return struct.pack("<i", 0)
            if op == "X?":
                return struct.pack("<i", 1)
            self.turn_peak = max(self.turn_peak, peak)
            self.disk.pop(l_slot, None)
            self.disk[s_slot] = (s_n, s_key, True)
            self.pos = int(l_n)
            self.snaps.clear()
            return struct.pack("<i", 1)
        if op in ("H", "I", "W"):
            slot, n, key = parts[1], parts[2], parts[3]
            if op == "W":
                if self.fail_w:
                    return struct.pack("<i", 0)
                if self.turn_budget is not None and slot in ("2", "3"):
                    other = "3" if slot == "2" else "2"
                    other_n = int(self.disk.get(other, ("0",))[0])
                    if int(n) > self.turn_budget or int(n) + other_n > self.turn_budget:
                        self.disk.pop(slot, None)
                        return struct.pack("<i", 0)
                self.disk[slot] = (n, key, True)
                if slot in ("2", "3"):
                    res = sum(int(self.disk[sl][0]) for sl in ("2", "3") if sl in self.disk)
                    self.turn_peak = max(self.turn_peak, res)
            match = self.disk.get(slot, ())[:2] == (n, key)
            if op == "I":
                match = match and self.disk[slot][-1]
                if match and slot in ("2", "3"):
                    self.disk.pop(slot, None)
                self.pos = int(n) if match else 0
                self.snaps.clear()
            return struct.pack("<i", int(match))
        if op in ("P", "F"):
            pos, n = int(parts[1]), int(parts[2])
            assert self.pos == pos
            if len(parts) > 4:
                assert len(parts) == 7 and parts[4] == "SNAP", f"bad SNAP syntax: {command!r}"
                snap_slot, snap_pos = parts[5], int(parts[6])
                assert pos < snap_pos < pos + n
                assert (snap_pos - pos) % 32 == 0
                self.snaps[snap_slot] = snap_pos
            toks = struct.unpack(f"<{n}i", payload[: n * 4])
            extra = payload[n * 4 :]
            n_vis = sum(1 for t in toks if t < 0)
            if n_vis and self.rank == 0:
                assert len(extra) == n_vis * HIDDEN * 4
                self.seen_vision_bytes += len(extra)
            else:
                assert extra == b""
            self.pos += n
            if op == "F" and self.rank == 0:
                from pipeline import VOCAB

                logits = array("f", [0.0]) * VOCAB
                last = toks[-1] if toks[-1] >= 0 else 7
                logits[(last + 1) % VOCAB] = 1.0
                return logits.tobytes()
            return b""
        if op == "A":
            tok = int(parts[1])
            self.pos += 1
            return struct.pack("<i", (tok + 1) % 256)
        if op == "U":
            anchor, max_emit, s0, s1 = map(int, parts[1:5])
            out = []
            cur = anchor
            accepted = 0
            for j in range(min(max_emit, 3)):
                nxt = (cur + 1) % 256
                out.append(nxt)
                if j < 2 and j + 1 < max_emit and nxt not in (s0, s1):
                    accepted += 1
                cur = nxt
                if nxt in (s0, s1):
                    break
            self.pos += len(out)
            self.last_meta = (1, min(4, max_emit - 1), accepted)
            return struct.pack(f"<{len(out)}i", *out)
        raise AssertionError(f"unexpected V2 op {op}")


class V2Checks(unittest.TestCase):
    def setUp(self):
        import v2_pipeline

        with patch.object(v2_pipeline, "V2Rank", MockV2Rank):
            self.model = v2_pipeline.V2Pipeline(["-"] * 4, ".", 1 << 20, 3, True)
        self.addCleanup(self.model.close)

    def test_inchunk_near_multiple_marks_protects_only_the_last_in_two_slots(self):
        m = self.model
        m.slots = 2
        prompt = [5] * 164 + [9] * 360
        m.prefill(prompt, [147, 164], ephemeral_mark=164)
        self.assertEqual(m.roots, {164})
        self.assertEqual(set(m.checkpoints), {164, len(prompt) - 1})
        self.assertEqual(m.prefill(prompt[:164] + [7] * 400, [147, 164], ephemeral_mark=192)[0], 164)

    def test_inchunk_requires_worker_support_before_mutating_any_rank(self):
        m = self.model
        m.stages[-1].supports_inchunk_snap = False
        with self.assertRaisesRegex(ValueError, "SNAP"):
            m.prefill([1] * 773, [193, 210], ephemeral_mark=405)
        self.assertFalse(m.checkpoints)
        self.assertFalse(any(s.commands for s in m.stages))
        self.assertEqual(m.prefill([1] * 773, [193, 210])[0], 0)

    def test_v2_rank_accepts_legacy_and_feature_announcing_startup(self):
        from v2_pipeline import V2Rank

        for extra in (b"", b" SNAP1"):
            rank = object.__new__(V2Rank)
            rank.pipe = SimpleNamespace(
                line=lambda deadline: b"ok 0 0 0.000 0 0 0" + extra
            )
            rank.response()
            self.assertEqual(rank.supports_inchunk_snap, bool(extra))

    def test_non_streaming_disconnect_before_next_worker_step(self):
        for stage in ("prefill", "decode"):
            client, upstream = socket.socketpair()
            with self.subTest(stage=stage), client, upstream:
                def generate(req, prompt, send, progress, prepared, **options):
                    progress("start")
                    client.close()
                    progress(stage)
                    self.fail("continued past a safe boundary after disconnect")

                handler = object.__new__(Handler)
                handler.connection = upstream
                handler.streaming = False
                handler.server = SimpleNamespace(engine=SimpleNamespace(generate=generate))
                with self.assertRaises(ConnectionAbortedError):
                    handler.chat({"stream": False}, None, True, None)

    def test_long_native_prefill_sends_parsed_progress_before_first_token(self):
        req = dict(messages=[dict(role="user", content="A")], stream=True, max_tokens=1)
        prompt = Prompt(Bytes(), req)
        engine = Engine(Bytes(), self.model, None)
        handler = object.__new__(Handler)
        handler.server = SimpleNamespace(engine=engine)
        handler.wfile = io.BytesIO()
        handler.streaming = True
        handler.check_client = lambda: None
        now = 0

        def events():
            return [json.loads(line[6:]) for line in handler.wfile.getvalue().splitlines()
                    if line.startswith(b"data: ")]

        def slow_prefill(ids, marks, images, progress):
            nonlocal now
            for now in range(5, 126, 5):
                progress(3, 3 + now // 5, len(ids))
                if now == 55:
                    self.assertEqual({e["type"] for e in events()}, {"ping"})
            parsed = [e for e in events() if e["type"] != "ping"]
            self.assertEqual([e["type"] for e in parsed], ["message_start", "message_delta"])
            usage = parsed[0]["message"]["usage"]
            self.assertEqual(usage["cache_read_input_tokens"], 3)
            self.assertEqual(usage["input_tokens"], len(ids) - 3)
            self.assertEqual(parsed[1]["usage"]["output_tokens"], 0)
            self.assertIsNone(parsed[1]["delta"]["stop_reason"])
            self.assertEqual((engine.count, engine.generated), (0, 0))
            return 3, [0.] * 65 + [1.]

        self.model.prefill = slow_prefill
        with patch("serve.time", SimpleNamespace(monotonic=lambda: now, time=time.time)):
            handler.chat(req, prompt, True, engine.prepare(req, prompt))
        types = [e["type"] for e in events()]
        self.assertEqual(types.count("message_start"), 1)
        self.assertEqual(types.count("message_stop"), 1)
        self.assertEqual(events()[-2]["usage"]["output_tokens"], 1)
        self.assertEqual((engine.count, engine.generated, engine.ttft), (1, 1, 125))

    def test_prefill_keeps_single_argument_progress_callback(self):
        req = dict(messages=[dict(role="user", content="A")], max_tokens=1)
        events = []

        def prefill(ids, marks, images, report):
            report(0, len(ids), len(ids))
            return 0, [0.] * 65 + [1.]

        self.model.prefill = prefill
        Engine(Bytes(), self.model, None).generate(
            req, Prompt(Bytes(), req), lambda *_: None, events.append,
        )
        self.assertEqual(events[:2], ["start", "prefill"])

    def test_long_queue_and_prefill_share_one_native_message(self):
        req = dict(messages=[dict(role="user", content="Q")], max_tokens=1, stream=True)
        engine = Engine(Bytes(), self.model, None)
        clock = SimpleNamespace(now=0, monotonic=lambda: clock.now, time=time.time)
        handler = object.__new__(Handler)
        handler.path = "/v1/messages"
        handler.authorized = lambda: True
        handler.check_client = lambda: None
        handler.server = SimpleNamespace(engine=engine)
        body = json.dumps(req).encode()
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.start_stream = lambda: setattr(handler, "streaming", True)

        def wait(timeout):
            clock.now += 60
            return clock.now >= 180

        ready = SimpleNamespace(is_set=lambda: False, wait=wait)
        engine.enqueue = lambda: ready
        engine.release = lambda slot: self.assertIs(slot, ready)

        def prefill(ids, marks, images, report):
            queued = handler.wfile.getvalue()
            self.assertEqual(queued.count(b"event: message_start"), 1)
            self.assertIn(b"event: message_delta", queued)
            self.assertNotIn(b"content_block", queued)
            clock.now += 64
            report(4, len(ids), len(ids))
            return 4, [0.] * 65 + [1.]

        self.model.prefill = prefill
        with patch("serve.time", clock):
            handler.do_POST()
        data = handler.wfile.getvalue()
        events = [json.loads(s[6:]) for s in data.splitlines() if s.startswith(b"data: ")]
        self.assertEqual(data.count(b"event: message_start"), 1)
        self.assertEqual(events[-1]["type"], "message_stop")
        self.assertEqual(events[-2]["usage"]["cache_read_input_tokens"], 4)
        self.assertEqual(events[-2]["usage"]["output_tokens"], 1)
        self.assertEqual((engine.queue_seconds, engine.ttft), (180, 64))

    def test_queued_streams_heartbeat_and_admit_in_order(self):
        # Hold the first request at prefill. Later streams must see a
        # keepalive and exactly one response, without entering the worker.
        entered, release = threading.Event(), threading.Event()
        seen = []
        prefill = self.model.prefill

        def gated(ids, *args):
            seen.append(next(x for x in (65, 66, 67) if x in ids))
            if len(seen) == 1:
                entered.set()
                if not release.wait(8):
                    raise TimeoutError()
            keep, _ = prefill(ids, *args)
            return keep, [0.] * 65 + [1.]

        self.model.prefill = gated
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.key = secrets.token_hex(12).encode()
            server.engine = Engine(Bytes(), self.model, None)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def start(text):
                conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                self.addCleanup(conn.close)
                body = dict(messages=[dict(role="user", content=text)], stream=True, max_tokens=2)
                conn.request("POST", "/v1/messages", json.dumps(body), {"x-api-key": server.key})
                return conn.getresponse()

            try:
                first = start("A")
                self.assertTrue(entered.wait(2))
                second = start("B")
                self.assertEqual(second.readline(), b"event: ping\n")
                abandoned = start("A")
                self.assertEqual(abandoned.readline(), b"event: ping\n")
                abandoned.close()
                third = start("C")
                self.assertEqual(third.readline(), b"event: ping\n")
                deadline = time.monotonic() + 2
                while b"mirage_k31_queue_cancellations_total 1\n" not in server.engine.metrics():
                    if time.monotonic() >= deadline:
                        self.fail("disconnected request remained queued")
                    time.sleep(0.02)
                self.assertEqual(seen, [65])
                self.assertIn(b"mirage_num_queue_reqs 2\n", server.engine.metrics())
                release.set()
                for r in (first, second, third):
                    body = r.read()
                    self.assertEqual(body.count(b"event: message_start"), 1)
                    self.assertEqual(body.count(b"event: message_stop"), 1)
                self.assertEqual(seen, [65, 66, 67])
                self.assertIn(b"mirage_num_queue_reqs 0\n", server.engine.metrics())
            finally:
                release.set()
                server.shutdown()
                thread.join()

    def test_v2_alternating_sessions_reuse_their_own_prompt_tips(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 35000 + [2]
        b = [23] * 12000 + [3]
        for prompt, expected in ((a, 0), (b, 0), (a + [19], 35000), (b + [29], 12000)):
            keep, logits = m.prefill(prompt, marks=[2048])
            self.assertEqual(keep, expected)
            self.assertEqual(m.history, prompt)
            self.assertEqual([s.pos for s in m.stages], [len(prompt)] * 4)
            self.assertEqual(logits.index(max(logits)), prompt[-1] + 1)
            m.greedy_step(7)
            m.save()
        self.assertEqual(m.disk_writes, 2)
        self.assertEqual(m.disk_hits, 0)

    def test_v2_mixed_rank_turn_restore_recomputes_the_whole_prompt(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 5000 + [2]
        m.prefill(a)
        m.prefill([32] * 8000)
        # As in the NVMe test, one rank can pass H but fail its import.
        rank = m.stages[2]
        rank.disk["2"] = (*rank.disk["2"][:2], False)
        keep, _ = m.prefill(a + [3])
        self.assertEqual(keep, 0)
        self.assertEqual(m.history, a + [3])
        self.assertEqual([s.pos for s in m.stages], [len(a) + 1] * 4)
        self.assertEqual(m.turn_hits, 0)

    def test_v2_same_length_edit_and_other_tenant_cannot_reuse_turn(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 5000 + [2]
        m.cache_scope = "first"
        m.prefill(a)
        m.prefill([29] * 6000)
        m.cache_scope = "second"
        self.assertEqual(m.prefill(a)[0], 0)
        m.prefill([32] * 6000)
        edited = a.copy()
        edited[3977] = 21
        self.assertEqual(m.prefill(edited)[0], 0)
        self.assertEqual(m.turn_hits, 0)

    def test_v2_live_and_saved_turns_obey_the_same_tenant_boundary(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 5000 + [2]
        m.cache_scope = "first"
        m.prefill(a)
        m.cache_scope = "second"
        self.assertEqual(m.prefill(a + [9])[0], 0)
        m.cache_scope = "first"
        self.assertEqual(m.prefill(a + [11])[0], 5000)
        m.cache_scope = None
        self.assertEqual(m.prefill([21] * 9000)[0], 0)
        before = m.turn_writes
        m.prefill([22] * 9000)
        self.assertEqual(m.turn_writes, before)

    def test_cancelled_prefill_keeps_only_the_incoming_scope(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        original = [17] * 5001
        other = [23] * 9200

        def cancel(*_):
            raise ConnectionAbortedError("interrupted at the first chunk")

        for incoming in ("second", None):
            m.cache_scope = "first"
            m.prefill(original)
            m.cache_scope = incoming
            with self.assertRaises(ConnectionAbortedError):
                m.prefill(other, progress=cancel)
            self.assertEqual(len(m.history), 4096)
            m.cache_scope = "first"
            self.assertEqual(m.prefill(other)[0], 0)
            m.cache_scope = incoming
            with self.assertRaises(ConnectionAbortedError):
                m.prefill([31] * 9200, progress=cancel)
            self.assertEqual(m.prefill([31] * 9200)[0], 4096)
            self.assertEqual([r.pos for r in m.stages], [9200] * 4)

    def test_v2_continuation_and_small_tail_edit_never_park_a_turn(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 12000 + [2]
        m.prefill(a)
        self.assertEqual(m.prefill(a + [4])[0], len(a))
        self.assertEqual(m.prefill(a[:-2] + [7])[0], 8192)
        self.assertEqual(m.turn_writes, 0)

    def test_v2_turn_metrics_are_distinct_from_nvme(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        m.prefill([1] * 6001)
        m.prefill([2] * 6001)
        m.prefill([1] * 6002)
        metrics = Engine(Bytes(), m, None).metrics().decode()
        self.assertIn("mirage_k31_turn_hits_total 1\n", metrics)
        self.assertIn("mirage_k31_turn_tokens_total 6000\n", metrics)
        self.assertIn("mirage_k31_prefix_disk_hits_total 0\n", metrics)

    def test_v2_large_turn_swap_does_not_starve_against_budget(self):
        # Each session uses 9000 tokens (> half of 14000 budget, <= full 14000 budget).
        # Alternating A <-> B must succeed on every swap instead of rejecting W while
        # the incoming slot is still waiting to be taken.
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [17] * 9000 + [2]
        b = [23] * 9000 + [3]
        self.assertEqual(m.prefill(a)[0], 0)
        self.assertEqual(m.prefill(b)[0], 0)
        self.assertEqual(m.prefill(a + [5])[0], 9000)
        self.assertEqual(m.prefill(b + [7])[0], 9000)
        self.assertEqual(m.turn_hits, 2)
        for s in m.stages:
            resident = sum(int(s.disk[sl][0]) for sl in ("2", "3") if sl in s.disk)
            self.assertLessEqual(resident, s.turn_budget)
            self.assertLessEqual(s.turn_peak, s.turn_budget)

    def test_v2_swap_rejection_falls_back_to_import_without_saving_outgoing(self):
        # If all ranks reject X (e.g. tight RAM), gracefully abandon outgoing save
        # while still hitting the intact incoming match slot via I.
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [17] * 9000 + [2]
        b = [23] * 9000 + [3]
        m.prefill(a)
        m.prefill(b)
        for s in m.stages:
            s.fail_x = True
        keep, _ = m.prefill(a + [5])
        self.assertEqual(keep, 9000)
        self.assertEqual(m.turn_hits, 1)
        for s in m.stages:
            self.assertEqual([sl for sl in ("2", "3") if sl in s.disk], [])

    def test_v2_one_rank_short_of_memory_keeps_the_parked_turn(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        a = [17] * 8192 + [2]
        b = [23] * 12288 + [3]
        m.prefill(a)
        m.prefill(b)
        # Only one rank cannot park the larger outgoing image. All ranks
        # should still import A, without overwriting three copies of it.
        m.stages[1].turn_budget = 9000
        keep, logits = m.prefill(a)
        self.assertEqual(keep, 8192)
        self.assertEqual(logits.index(max(logits)), 3)
        self.assertEqual(m.turns, {})
        for stage in m.stages:
            self.assertEqual(stage.pos, len(a))
            self.assertFalse(any(cmd.startswith("X ") for cmd in stage.commands))
            self.assertNotIn("2", stage.disk)
            self.assertNotIn("3", stage.disk)

    def test_v2_partial_rank_swap_failure_resets_and_cleans_all_ranks(self):
        # Ranks 0..2 execute X while rank 3 rejects X: both save_slot and match_slot
        # must be dropped across all 4 ranks and GPU state reset cleanly without divergence.
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [17] * 9000 + [2]
        b = [23] * 9000 + [3]
        m.prefill(a)
        m.prefill(b)
        m.stages[3].fail_x = True
        keep, _ = m.prefill(a + [5])
        m.stages[3].fail_x = False
        self.assertEqual(keep, 0)
        for s in m.stages:
            self.assertEqual([sl for sl in ("2", "3") if sl in s.disk], [])
            self.assertLessEqual(s.turn_peak, s.turn_budget)
            self.assertEqual(s.pos, len(a) + 1)

    def test_v2_partial_rank_write_failure_cleans_orphaned_slots(self):
        # Rank 3 fails W while ranks 0..2 succeed; the failed slot must be dropped
        # on all ranks so orphaned entries cannot deadlock future TurnCache writes.
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [11] * 9000 + [1]
        b = [22] * 9000 + [2]
        c = [33] * 9000 + [3]
        m.prefill(a)
        m.stages[3].fail_w = True
        m.prefill(b)
        m.stages[3].fail_w = False
        for s in m.stages:
            self.assertEqual([sl for sl in ("2", "3") if sl in s.disk], [])
        # Next switch must cleanly park B without being blocked by an orphan on ranks 0..2.
        m.prefill(c)
        self.assertEqual(m.prefill(b + [9])[0], 9000)
        self.assertEqual(m.turn_hits, 1)

    def test_v2_unmatched_large_session_evicts_older_turn_instead_of_dropping_recent(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [11] * 9000 + [1]
        b = [22] * 9000 + [2]
        c = [33] * 9000 + [3]
        m.prefill(a)
        m.prefill(b)  # parks A in slot 2
        m.prefill(c)  # A + B > 14000 -> evict A and park B
        self.assertEqual(m.prefill(b + [4])[0], 9000)
        self.assertEqual(m.turn_hits, 1)

    def test_v2_mixed_rank_import_failure_drops_failed_match_slot(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-fixture")
        for s in m.stages:
            s.turn_budget = 14000
        a = [17] * 9000 + [2]
        b = [23] * 9000 + [3]
        m.prefill(a)
        m.prefill(b)
        m.stages[2].disk["2"] = (*m.stages[2].disk["2"][:2], False)
        keep, _ = m.prefill(a + [3])
        self.assertEqual(keep, 0)
        self.assertEqual(m.turn_hits, 0)
        # Slot 2 (failed import) must have been dropped on all ranks so budget <= 14000.
        for s in m.stages:
            self.assertNotIn("2", s.disk)
            resident = sum(int(s.disk[sl][0]) for sl in ("2", "3") if sl in s.disk)
            self.assertLessEqual(resident, s.turn_budget)

    def test_v2_handshake_and_prefill_vision_rank0_only(self):
        img = struct.pack(f"<{HIDDEN}f", *([0.25] * HIDDEN))
        keep, logits = self.model.prefill([10, ("img", 0), 12], images={("img", 0): img})
        self.assertEqual(keep, 0)
        self.assertEqual(logits.index(max(logits)), 13)
        self.assertEqual([s.pos for s in self.model.stages], [3] * 4)
        self.assertEqual(self.model.stages[0].seen_vision_bytes, HIDDEN * 4)
        self.assertEqual([s.seen_vision_bytes for s in self.model.stages[1:]], [0, 0, 0])

    def test_v2_verify_and_greedy_step_history(self):
        self.model.prefill([3, 4, 5], marks=[1])
        out, accepted, proposed = self.model.verify(6, 8, {99})
        self.assertEqual(out, [7, 8, 9])
        self.assertEqual((accepted, proposed), (2, 4))
        self.assertEqual(self.model.history, [3, 4, 5, 6, 7, 8])
        self.assertEqual([s.pos for s in self.model.stages], [6] * 4)
        # Stop token mid-batch halts cleanly
        out2, _acc2, _prop2 = self.model.verify(9, 8, {10})
        self.assertEqual(out2, [10])
        self.assertEqual(self.model.history, [3, 4, 5, 6, 7, 8, 9])
        # steps < 2 falls back to greedy_step (A command)
        out3, acc3, prop3 = self.model.verify(10, 1, set())
        self.assertEqual((out3, acc3, prop3), ([11], 0, 0))
        self.assertEqual(self.model.history[-1], 10)
        self.assertTrue(any(c.startswith("A 10 1 -1") for c in self.model.stages[0].commands))

    def test_v2_tail_edit_uses_spare_slot_without_splitting_prefill(self):
        m = self.model
        prompt = [10] * 16384

        def turn(ids):
            keep, logits = m.prefill(ids)
            m.greedy_step(logits.index(max(logits)))
            m.save()
            return keep

        self.assertEqual(turn(prompt), 0)
        self.assertEqual(set(m.checkpoints), {12288, 16383, 16385})
        self.assertEqual(
            [c.split()[2] for c in m.stages[0].commands if c.startswith("P ")],
            ["4096", "4096", "4096", "4095"],
        )
        self.assertEqual(turn(prompt), 16383)
        self.assertEqual(turn(prompt[:-4] + [20] * 10), 12288)
        self.assertEqual([s.pos for s in m.stages], [16391] * 4)
        self.assertEqual(m.disk_writes, 0)

    def test_v2_tail_edit_leaves_root_and_turn_slots_alone(self):
        m = self.model
        m.prefill([10] * 16384, marks=[2048])
        m.greedy_step(11)
        m.save()
        self.assertEqual(set(m.checkpoints), {2048, 16383, 16385})
        self.assertEqual(sum(c.startswith("S ") for c in m.stages[0].commands), 3)

    def test_v2_ephemeral_tail_preserves_history_boundary_in_3_slots_with_zero_disk_writes(self):
        m = self.model
        m.prefix_key = hashlib.sha256(b"v2-eph-fixture")
        # Production V2 uses 3 snapshot slots. Simulate a 3-turn 10K ephemeral-planning workflow:
        # root0=147, root1=172, Turn-1 shared history=10862, ephemeral Stage-1 suffix=360 tokens.
        root_prefix = [5] * 147 + [6] * 25
        hist_t1 = root_prefix + [11] * (10862 - len(root_prefix))
        eph_suffix = [90] * 360
        p1 = hist_t1 + eph_suffix

        # Baseline Turn-1 P chunk sequence with ephemeral_mark=None.
        m.prefill(p1, marks=[147, 172], ephemeral_mark=None)
        baseline_p_chunks = [
            (int(c.split()[1]), int(c.split()[2]))
            for c in m.stages[0].commands
            if c.startswith("P ")
        ]
        m.reset()
        m.stages[0].commands.clear()

        # Zero-split in-chunk ephemeral_tail MUST issue the EXACT SAME Turn-1 P chunk shapes!
        keep1, _ = m.prefill(p1, marks=[147, 172], ephemeral_mark=len(hist_t1))
        self.assertEqual(keep1, 0)
        eph_p_chunks = [
            (int(c.split()[1]), int(c.split()[2]))
            for c in m.stages[0].commands
            if c.startswith("P ")
        ]
        self.assertEqual(eph_p_chunks, baseline_p_chunks)
        snap_cmds = [c for c in m.stages[0].commands if " SNAP " in c]
        self.assertEqual(len(snap_cmds), 1)
        # Chunk [8364..11221): 8364 + ((10862 - 8364) // 32) * 32 = 10860 (2 tokens before 10862).
        expected_snap1 = 8364 + ((len(hist_t1) - 8364) // 32) * 32
        self.assertEqual(expected_snap1, 10860)
        self.assertEqual(m.disk_writes, 0)
        self.assertIn(147, m.checkpoints)
        self.assertIn(expected_snap1, m.checkpoints)
        self.assertEqual(m.prompt_tip, expected_snap1)
        self.assertLessEqual(len(m.checkpoints), 3)

        # Turn 2 replaces the ephemeral suffix with Turn-1 tool call + tool result (180 tokens) + ephemeral suffix.
        hist_t2 = hist_t1 + [22] * 180
        p2 = hist_t2 + eph_suffix
        keep2, _ = m.prefill(p2, marks=[147, 172], ephemeral_mark=len(hist_t2))
        self.assertEqual(keep2, expected_snap1)
        expected_snap2 = expected_snap1 + ((len(hist_t2) - expected_snap1) // 32) * 32
        self.assertEqual(m.disk_writes, 0)
        self.assertIn(147, m.checkpoints)
        self.assertIn(expected_snap2, m.checkpoints)
        self.assertEqual(m.prompt_tip, expected_snap2)

        # Turn 3 replaces ephemeral suffix again -> hits Turn 2's aligned history boundary!
        hist_t3 = hist_t2 + [33] * 140
        p3 = hist_t3 + eph_suffix
        keep3, _ = m.prefill(p3, marks=[147, 172], ephemeral_mark=len(hist_t3))
        self.assertEqual(keep3, expected_snap2)
        expected_snap3 = expected_snap2 + ((len(hist_t3) - expected_snap2) // 32) * 32

        # Identical full-prompt retry hits prompt_tip (11541) while STILL preserving expected_snap3 in checkpoints & prompt_tip!
        keep3_full_retry, _ = m.prefill(p3, marks=[147, 172], ephemeral_mark=len(hist_t3))
        self.assertEqual(keep3_full_retry, len(p3) - 1)
        self.assertIn(expected_snap3, m.checkpoints)
        self.assertEqual(m.prompt_tip, expected_snap3)

        # Changed ephemeral suffix on identical history (eph == keep) restores expected_snap3 and keeps it protected.
        p3_alt = hist_t3 + [91] * 360
        keep3_alt, _ = m.prefill(p3_alt, marks=[147, 172], ephemeral_mark=expected_snap3)
        self.assertEqual(keep3_alt, expected_snap3)
        self.assertIn(expected_snap3, m.checkpoints)
        self.assertEqual(m.prompt_tip, expected_snap3)

        # Switching to a DIFFERENT task with the same tool root (147) still hits 147 AND parks expected_snap3 in TurnCache!
        other_task = [5] * 147 + [77] * 5000
        keep_other, _ = m.prefill(other_task, marks=[147])
        self.assertEqual(keep_other, 147)
        self.assertEqual(m.turn_writes, 1)

        # Returning to Task 1 Turn 4 recovers expected_snap3 directly from TurnCache!
        p4 = hist_t3 + [44] * 120 + eph_suffix
        keep4, _ = m.prefill(p4, marks=[147, 172], ephemeral_mark=len(hist_t3) + 120)
        self.assertEqual(keep4, expected_snap3)
        self.assertEqual(m.turn_hits, 1)

    def test_v2_inchunk_snap_preserves_exact_chunks_on_short_cases_and_boundary_edges(self):
        m = self.model
        # Reproduce the exact 3 short Turn-1 shapes that regressed under split-chunk snapshots:
        #   773 tok (root=210, eph=405 -> 562 rows), 904 tok (root=153, eph=536 -> 750 rows),
        #   1204 tok (root=104, eph=836 -> 1099 rows).
        for total_len, root_pos, eph_pos in ((773, 210, 405), (904, 153, 536), (1204, 104, 836)):
            p = [5] * root_pos + [9] * (eph_pos - root_pos) + [88] * (total_len - eph_pos)
            m.reset()
            m.stages[0].commands.clear()
            m.prefill(p, marks=[root_pos], ephemeral_mark=None)
            base_chunks = [(int(c.split()[1]), int(c.split()[2])) for c in m.stages[0].commands if c.startswith("P ")]

            m.reset()
            m.stages[0].commands.clear()
            m.prefill(p, marks=[root_pos], ephemeral_mark=eph_pos)
            eph_chunks = [(int(c.split()[1]), int(c.split()[2])) for c in m.stages[0].commands if c.startswith("P ")]
            self.assertEqual(eph_chunks, base_chunks, f"split changed on len={total_len}")
            expected_aligned = root_pos + ((eph_pos - root_pos) // 32) * 32
            self.assertIn(expected_aligned, m.checkpoints)
            self.assertEqual(m.prompt_tip, expected_aligned)
            # Follow-up turn immediately hits the aligned boundary (within <= 31 tokens of eph_pos).
            p_next = p[:eph_pos] + [17] * 80 + [88] * (total_len - eph_pos)
            keep_next, _ = m.prefill(p_next, marks=[root_pos], ephemeral_mark=eph_pos + 80)
            self.assertEqual(keep_next, expected_aligned)
            self.assertLessEqual(eph_pos - keep_next, 31)

        # Edge case: ephemeral_mark lands 16 tokens past a natural 4096-chunk boundary (8364 -> 8380).
        m.reset()
        m.stages[0].commands.clear()
        p_edge = [5] * 172 + [11] * (8380 - 172) + [90] * 300
        m.prefill(p_edge, marks=[147, 172], ephemeral_mark=8380)
        self.assertIn(8364, m.checkpoints)
        self.assertEqual(m.prompt_tip, 8364)
        self.assertEqual(
            [(int(c.split()[1]), int(c.split()[2])) for c in m.stages[0].commands if c.startswith("P ")],
            [(0, 147), (147, 25), (172, 4096), (4268, 4096), (8364, 315)],
        )

        # Fallback toggle MIRAGE_K31_INCHUNK_SNAP=0 restores legacy exact-boundary split for A/B comparison.
        m.reset()
        m.stages[0].commands.clear()
        with patch.dict(os.environ, {"MIRAGE_K31_INCHUNK_SNAP": "0"}):
            p_fb = [5] * 210 + [9] * (405 - 210) + [88] * (773 - 405)
            m.prefill(p_fb, marks=[210], ephemeral_mark=405)
            self.assertIn(405, m.checkpoints)
            self.assertEqual(
                [(int(c.split()[1]), int(c.split()[2])) for c in m.stages[0].commands if c.startswith("P ")],
                [(0, 210), (210, 195), (405, 367)],
            )

    def test_v2_ephemeral_tail_works_on_short_prompts_and_two_slot_config(self):
        m = self.model
        m.slots = 2
        hist1 = [5] * 147 + [12] * 600
        eph = [88] * 120
        keep1, _ = m.prefill(hist1 + eph, marks=[147, 172], ephemeral_mark=len(hist1))
        self.assertEqual(keep1, 0)
        snap1 = 172 + ((len(hist1) - 172) // 32) * 32
        self.assertIn(snap1, m.checkpoints)
        hist2 = hist1 + [13] * 90
        keep2, _ = m.prefill(hist2 + eph, marks=[147, 172], ephemeral_mark=len(hist2))
        self.assertEqual(keep2, snap1)
        snap2 = snap1 + ((len(hist2) - snap1) // 32) * 32
        self.assertIn(snap2, m.checkpoints)

        # Verify Engine.generate passes ephemeral_mark, preserves unsplit chunks, and skips throwaway reply_end save().
        save_calls = []
        orig_save = m.save
        m.save = lambda: (save_calls.append(len(m.history)), orig_save())
        eng = Engine(Bytes(), m, SimpleNamespace(ready=False))
        req = {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "goal " * 12},
                {"role": "user", "content": "ephemeral"},
            ],
            "max_tokens": 2,
            "chat_template_kwargs": {"enable_thinking": False, "ephemeral_tail": True},
        }
        p = Prompt(Bytes(), req)
        self.assertIsNotNone(p.ephemeral_mark)
        eng.generate(req, p, lambda *_: None, lambda *_: None)
        # No save() call occurred at len(p.ids) + generated (> len(p.ids) - 1).
        self.assertTrue(all(pos < len(p.ids) for pos in save_calls))
        self.assertLessEqual(p.ephemeral_mark - m.prompt_tip, 31)
        self.assertIn(m.prompt_tip, m.checkpoints)

    def test_v2_prefix_cache_disk_hit_and_recovery(self):
        self.model.prefix_key = hashlib.sha256(b"v2-fixture")
        prompt = [5] * 1400
        marks = [1280]
        self.model.prefill(prompt, marks)
        self.assertEqual(self.model.disk_writes, 1)
        self.model.reset()
        keep, _ = self.model.prefill(prompt, marks)
        self.assertEqual(keep, 1280)
        self.assertEqual(self.model.disk_hits, 1)
        # Corrupt rank 1 disk entry -> clean recovery without crash
        self.model.reset()
        self.model.stages[1].disk["0"] = (*self.model.stages[1].disk["0"][:2], False)
        keep2, _ = self.model.prefill(prompt, marks)
        self.assertEqual(keep2, 0)
        self.assertEqual(self.model.disk_failures, 1)

    def test_v2_deploy_recipe_and_alias(self):
        import deploy

        cfg = deploy.recipe(["node-0", "node-1", "node-2", "node-3"], v2=True)
        self.assertEqual(cfg["recipe_id"], "kimi-k31-v2")
        self.assertEqual(cfg["served_model"], "kimi-k3.1-pro-v2")
        self.assertEqual(cfg["deploy"]["unit"], "mirage-k31-v2.service")
        self.assertEqual(
            cfg["deploy"]["containers"],
            ["mirage-k31-v2-r0", "mirage-k31-v2-r1", "mirage-k31-v2-r2", "mirage-k31-v2-r3"],
        )
        rp = cfg["runtime_profile"]
        self.assertEqual(rp["max_context"], 1 << 20)
        self.assertEqual(rp["dcp_parallel_size"], 4)
        self.assertEqual(rp["prefill_math"], "lossless-bf16")
        self.assertTrue(rp["vision"])

    def test_v2_rank_default_deadline(self):
        from v2_pipeline import V2Rank

        seen = []

        class FakePipe:
            def send(self, data, deadline):
                seen.append(("send", data, deadline))

            def line(self, deadline):
                seen.append(("line", deadline))
                return b"ok 7 1 12.345 1 4 3"

            def read(self, size, deadline):
                seen.append(("read", size, deadline))
                return struct.pack("<i", 42)

        rank = V2Rank.__new__(V2Rank)
        rank.rank = 0
        rank.pos = 0
        rank.last_meta = (0, 0, 0)
        rank.pipe = FakePipe()
        raw = rank.call("A 10 1 -1", count=1)
        self.assertEqual(raw, struct.pack("<i", 42))
        self.assertEqual(rank.pos, 7)
        self.assertEqual(rank.last_meta, (1, 4, 3))
        self.assertTrue(all(isinstance(item[-1], float) for item in seen))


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

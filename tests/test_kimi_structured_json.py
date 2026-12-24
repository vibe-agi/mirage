"""Offline tests for Kimi K3.1 exact token-level JSON Schema constrained decoding."""

from __future__ import annotations

from array import array
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

KIMI_DIR = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
if KIMI_DIR not in sys.path:
    sys.path.insert(0, KIMI_DIR)

import chat as kimi_chat  # noqa: E402
import serve as kimi_serve  # noqa: E402
import structured_json as sj  # noqa: E402
from tokenizer import BOS, CLOSE, END, EOS, OPEN, SEP  # noqa: E402

from scripts import decision_execution_compare as dec  # noqa: E402


class RichBpeTokenizer:
    """Synthetic byte-BPE tokenizer with single bytes + merged JSON/UTF-8/XTML tokens + Kimi special IDs."""

    def __init__(self) -> None:
        # Tokens 0..255 cover all single bytes so every UTF-8 / ASCII byte is representable.
        pieces: list[bytes] = [bytes([i]) for i in range(256)]
        extras = [
            b"think",
            b"response",
            b"message",
            b"Here is ",
            b"The answer is ",
            b'{"',
            b'{"e":"',
            b'{"evidence":"',
            b'{"status":"',
            b'","status":"',
            b'completed',
            b'action_required',
            b'","answer":',
            b'","answer":"',
            b'","answer":null,"calls":[',
            b'","calls":[]}',
            b'{"name":"',
            b'inspect_job',
            b'get_reading',
            b'","arguments":{',
            b'"job":"backup"',
            b'"station":5',
            b'}}]}',
            b'}]}',
            b'}\n',
            b'":',
            b'",',
            b', ',
            b' {',
            b' }',
            b'\n{',
            b'   ',
            b'null',
            b'true',
            b'false',
            b'01',
            b'42',
            b'73',
            b'5.5',
            b'\\n',
            b'\\"',
            b'\\u0041',
            b'\\uD83D',
            b'\\uDE00',
            b'abc"\n',
            b'abc\n"',
            b'delta missing->backup',
            b'long_chunk_1234567890',
            "中文".encode("utf-8"),
            "测试".encode("utf-8"),
            "😀".encode("utf-8"),
            b"\xe4\xb8",  # incomplete 3-byte UTF-8 prefix of 中 (\xe4\xb8\xad)
            b"\xad",      # final continuation byte of 中
            b"\xed\xa0\x80",  # illegal UTF-8 surrogate sequence
        ]
        for p in extras:
            if p not in pieces:
                pieces.append(p)
        # Pad with inert ASCII tokens up to BOS only when full_kimi_ids=False; instead keep compact
        # pieces and map special tokens cleanly via a sparse-or-real vocab_len.
        self.pieces: list[bytes] = pieces
        self.by_piece: dict[bytes, int] = {p: i for i, p in enumerate(pieces)}

    def tid(self, piece: bytes) -> int:
        return self.by_piece[piece]

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        out: list[int] = []
        i = 0
        # Greedy longest match so multi-char pieces are exercised in encode() too.
        max_l = max(len(p) for p in self.pieces)
        while i < len(raw):
            for l in range(min(max_l, len(raw) - i), 0, -1):
                hit = self.by_piece.get(raw[i : i + l])
                if hit is not None:
                    out.append(hit)
                    i += l
                    break
        return out


def _vocab_len_with_specials() -> int:
    return SEP + 2


def _make_logits(vocab_len: int, preferred: Sequence[tuple[int, float]], base: float = -10.0) -> array:
    arr = array("f", [base]) * vocab_len
    for tid, val in preferred:
        arr[tid] = val
    return arr


def _assert_allowed_matches_bruteforce(
    constraint: sj.XTMLJsonConstraint,
    tok: RichBpeTokenizer,
    vocab_len: int,
) -> set[int]:
    kind, spec = constraint.allowed_spec(vocab_len)
    if kind == "allow":
        got = set(spec)
    else:
        got = set(range(vocab_len)) - set(spec)

    # Brute-force check over ALL text tokens + all Kimi control tokens.
    expected: set[int] = set()
    for tid in range(len(tok.pieces)):
        if constraint.accepts(tid, vocab_len):
            expected.add(tid)
    for tid in (BOS, EOS, END, OPEN, CLOSE, SEP, SEP + 1):
        if tid < vocab_len and constraint.accepts(tid, vocab_len):
            expected.add(tid)
    # Also ensure no unused gap ID between len(pieces) and BOS is marked allowed.
    for tid in (len(tok.pieces), len(tok.pieces) + 1, BOS - 1):
        if len(tok.pieces) <= tid < BOS:
            assert tid not in got, f"gap id {tid} unexpectedly allowed"
    assert got == expected, (
        f"phase={constraint.phase} mismatch: extra={sorted(got - expected)[:10]} "
        f"missing={sorted(expected - got)[:10]}"
    )
    return got


def test_allowed_spec_matches_bruteforce_oracle_across_all_phases_and_states():
    tok = RichBpeTokenizer()
    vocab_len = _vocab_len_with_specials()
    vocab = sj.VocabIndex(tok.pieces)
    compiled = sj.CompiledSchema(dec.SHORT_EVIDENCE_DECISION_SCHEMA)
    c = sj.XTMLJsonConstraint(vocab, compiled, thinking=True)

    # Walk through: <think> -> </think><response> -> {"e":"中文\n\"","status":"action_required",
    #   "answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"backup","n":42}}]}
    #   -> </response></message><|end_of_msg|>
    seq = [
        tok.tid(b"Here is "),
        CLOSE,
        tok.tid(b"think"),
        SEP,
        OPEN,
        tok.tid(b"response"),
        SEP,
        tok.tid(b'{"e":"'),
        tok.tid(b"\xe4\xb8"),  # mid UTF-8 multibyte lead!
        tok.tid(b"\xad"),      # complete '中'
        tok.tid(b"\\"),        # mid escape!
        tok.tid(b"n"),         # complete '\n'
        tok.tid(b'\\u0041'),   # complete 'A'
        tok.tid(b'\\uD83D'),   # high surrogate!
        tok.tid(b'\\uDE00'),   # low surrogate -> single codepoint!
        tok.tid(b'","status":"'),
        tok.tid(b"action_required"),
        tok.tid(b'","answer":null,"calls":['),
        tok.tid(b'{"name":"'),
        tok.tid(b"inspect_job"),
        tok.tid(b'","arguments":{'),
        tok.tid(b'"job":"backup"'),
        tok.tid(b","),
        tok.tid(b'"'),
        tok.tid(b"n"),
        tok.tid(b'":'),
        tok.tid(b"42"),
        tok.tid(b"}}]}"),
        CLOSE,
        tok.tid(b"response"),
        SEP,
        CLOSE,
        tok.tid(b"message"),
        SEP,
        END,
    ]
    for tid in seq:
        allowed = _assert_allowed_matches_bruteforce(c, tok, vocab_len)
        assert tid in allowed
        c.advance(tid, vocab_len)
    assert c.phase == "finished"


def test_prevents_extra_closing_brace_prose_prefix_maxlength_overflow_and_empty_think_close():
    tok = RichBpeTokenizer()
    vocab_len = _vocab_len_with_specials()
    vocab = sj.VocabIndex(tok.pieces)
    greedy_sampler = kimi_serve.Sampler({"temperature": 0})

    # 1. Extra trailing '}' on EVIDENCE_DECISION_SCHEMA (reproduces missing_field_fallback / unseen_error_recovery_fallback).
    c_ev = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema(dec.EVIDENCE_DECISION_SCHEMA), thinking=False)
    for t in [
        tok.tid(b'{"evidence":"'),
        tok.tid(b"delta missing->backup"),
        tok.tid(b'","status":"'),
        tok.tid(b"completed"),
        tok.tid(b'","answer":"'),
        tok.tid(b"73"),
        tok.tid(b'","calls":[]}'),
    ]:
        c_ev.advance(t, vocab_len)
    # Model strongly prefers an illegal extra '}' (+100) over CLOSE (+5).
    logits_brace = _make_logits(vocab_len, [(tok.tid(b"}"), 100.0), (CLOSE, 5.0), (END, 2.0)])
    picked = c_ev.choose(logits_brace, greedy_sampler)
    assert picked == CLOSE
    assert not c_ev.accepts(tok.tid(b"}"), vocab_len)

    # 2. Prose prefix before JSON (reproduces short_evidence prose failures & jobs3/missing non-JSON).
    c_short = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema(dec.SHORT_EVIDENCE_DECISION_SCHEMA), thinking=False)
    logits_prose = _make_logits(
        vocab_len,
        [(tok.tid(b"Here is "), 100.0), (tok.tid(b"The answer is "), 90.0), (tok.tid(b'{"e":"'), 5.0)],
    )
    picked0 = c_short.choose(logits_prose, greedy_sampler)
    assert picked0 == tok.tid(b'{"e":"')
    c_short.advance(picked0, vocab_len)

    # 3. maxLength=64 enforcement on "e" (reproduces 9/12 short_evidence failures) including CJK & escapes!
    # Emit 3 x 21-char chunks = 63 chars, then 1 CJK char '中' (via split UTF-8 bytes) = 64 chars!
    for _ in range(3):
        c_short.advance(tok.tid(b"long_chunk_1234567890"), vocab_len)  # 21 chars each -> 63
    # At 63 chars, a 2-char CJK token "中文" MUST be rejected, while 1-char "中" (\xe4\xb8 + \xad) MUST be accepted!
    assert not c_short.accepts(tok.tid("中文".encode("utf-8")), vocab_len)
    assert c_short.accepts(tok.tid(b"\xe4\xb8"), vocab_len)
    c_short.advance(tok.tid(b"\xe4\xb8"), vocab_len)
    c_short.advance(tok.tid(b"\xad"), vocab_len)
    # Now at EXACTLY 64 Unicode codepoints: model strongly wants more text (+100), MUST be forced to close '"'!
    logits_overflow = _make_logits(
        vocab_len,
        [
            (tok.tid(b"a"), 100.0),
            (tok.tid(b"long_chunk_1234567890"), 95.0),
            (tok.tid(b"\\n"), 90.0),
            (tok.tid(b'","status":"'), 3.0),
        ],
    )
    picked_close = c_short.choose(logits_overflow, greedy_sampler)
    assert picked_close == tok.tid(b'","status":"')
    _assert_allowed_matches_bruteforce(c_short, tok, vocab_len)

    # 4. Empty-response channel bug in thinking=True (reproduces deploy_rollout_wait 159-tok empty content!).
    c_hi = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema(dec.DECISION_SCHEMA), thinking=True)
    # Model tries to emit END directly inside <think> (+100) -> blocked!
    assert not c_hi.accepts(END, vocab_len)
    assert not c_hi.accepts(EOS, vocab_len)
    # Model emits CLOSE inside <think>, then tries to emit "response" (+100) instead of "think" (+1)!
    c_hi.advance(CLOSE, vocab_len)
    logits_bad_tag = _make_logits(vocab_len, [(tok.tid(b"response"), 100.0), (tok.tid(b"think"), 1.0)])
    assert c_hi.choose(logits_bad_tag, greedy_sampler) == tok.tid(b"think")
    c_hi.advance(tok.tid(b"think"), vocab_len)
    c_hi.advance(SEP, vocab_len)
    c_hi.advance(OPEN, vocab_len)
    c_hi.advance(tok.tid(b"response"), vocab_len)
    c_hi.advance(SEP, vocab_len)
    assert c_hi.phase == "json"


def test_rfc8259_numbers_strings_duplicates_and_oneof_exclusivity():
    tok = RichBpeTokenizer()
    vocab = sj.VocabIndex(tok.pieces)
    vocab_len = _vocab_len_with_specials()

    def accepts_full_json(schema: dict, raw_json: str) -> bool:
        m = sj._JsonMachine(sj.CompiledSchema(schema))
        st = m.step_bytes(m.initial_states(), raw_json.encode("utf-8"))
        return bool(st) and m.is_accepting(st)

    # Numbers: reject leading zeros, trailing dot, incomplete exponent, NaN, float for integer.
    assert accepts_full_json({"type": "integer"}, "0")
    assert accepts_full_json({"type": "integer"}, "-42")
    assert not accepts_full_json({"type": "integer"}, "01")
    assert not accepts_full_json({"type": "integer"}, "1.5")
    assert accepts_full_json({"type": "number"}, "-0.25e+3")
    assert not accepts_full_json({"type": "number"}, "1.")
    assert not accepts_full_json({"type": "number"}, "1e")
    assert not accepts_full_json({"type": "number"}, "NaN")

    # Strings: reject unescaped control chars, lone surrogates, invalid UTF-8 surrogates.
    assert accepts_full_json({"type": "string", "minLength": 1, "maxLength": 2}, '"a\\n"')
    assert not accepts_full_json({"type": "string", "minLength": 1, "maxLength": 2}, '"a\n"')
    assert not accepts_full_json({"type": "string"}, '"\\uD800"')
    assert not accepts_full_json({"type": "string"}, '"\\uDC00"')
    assert accepts_full_json({"type": "string", "minLength": 1, "maxLength": 1}, '"\\uD83D\\uDE00"')
    assert not accepts_full_json({"type": "string", "minLength": 2, "maxLength": 2}, '"\\uD83D\\uDE00"')

    # Objects: reject duplicate keys, missing required keys, unknown keys, trailing comma.
    obj_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["a", "b"],
        "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}},
    }
    assert accepts_full_json(obj_schema, '{"b":true,"a":1}')
    assert not accepts_full_json(obj_schema, '{"a":1,"a":2,"b":true}')
    assert not accepts_full_json(obj_schema, '{"a":1}')
    assert not accepts_full_json(obj_schema, '{"a":1,"b":true,"c":3}')
    assert not accepts_full_json(obj_schema, '{"a":1,"b":true,}')

    # Exact oneOf exclusivity (nested & top-level):
    oneof_num = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    assert not accepts_full_json(oneof_num, "5")      # matches BOTH -> rejected
    assert accepts_full_json(oneof_num, "5.5")        # matches ONLY number -> accepted
    oneof_arr = {"type": "array", "items": oneof_num}
    assert not accepts_full_json(oneof_arr, "[5]")
    assert accepts_full_json(oneof_arr, "[5.5]")

    oneof_str = {"oneOf": [{"type": "string", "minLength": 1}, {"type": "string", "maxLength": 5}]}
    assert not accepts_full_json(oneof_str, '"ab"')      # matches BOTH
    assert accepts_full_json(oneof_str, '""')            # matches ONLY maxLength<=5
    assert accepts_full_json(oneof_str, '"abcdef"')      # matches ONLY minLength>=1

    # Discriminated agent_decision oneOf coupling completed vs action_required.
    disc_schema = {
        "oneOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "answer", "calls"],
                "properties": {
                    "status": {"const": "completed"},
                    "answer": {"type": "string", "minLength": 1},
                    "calls": {"type": "array", "maxItems": 0},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "answer", "calls"],
                "properties": {
                    "status": {"const": "action_required"},
                    "answer": {"type": "null"},
                    "calls": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["name", "arguments"],
                            "properties": {
                                "name": {"const": "inspect_job"},
                                "arguments": {
                                    "type": "object",
                                    "additionalProperties": False,
                                    "required": ["job"],
                                    "properties": {"job": {"type": "string", "minLength": 1}},
                                },
                            },
                        },
                    },
                },
            },
        ]
    }
    assert accepts_full_json(disc_schema, '{"status":"completed","answer":"73","calls":[]}')
    assert not accepts_full_json(disc_schema, '{"status":"completed","answer":"","calls":[]}')
    assert not accepts_full_json(disc_schema, '{"status":"completed","answer":"73","calls":[{"name":"inspect_job","arguments":{"job":"x"}}]}')
    assert accepts_full_json(disc_schema, '{"status":"action_required","answer":null,"calls":[{"name":"inspect_job","arguments":{"job":"backup"}}]}')
    assert not accepts_full_json(disc_schema, '{"status":"action_required","answer":null,"calls":[]}')

    # Rejects unsupported JSON Schema keywords explicitly (never silently falls back!).
    for bad_schema in (
        {"type": "string", "pattern": "^[0-9]+$"},
        {"$ref": "#/defs/foo"},
        {"type": "integer", "minimum": 0},
        {"type": "string", "minLength": 10, "maxLength": 5},
        {"type": "object", "additionalProperties": False, "required": ["missing"], "properties": {}},
    ):
        with pytest.raises(ValueError):
            sj.CompiledSchema(bad_schema)

    # Non-finite logits MUST still raise FloatingPointError even if the NaN is on a disallowed token!
    c = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema(dec.DECISION_SCHEMA), thinking=False)
    bad_logits = _make_logits(vocab_len, [(tok.tid(b'{"'), 5.0), (tok.tid(b"Here is "), float("nan"))])
    with pytest.raises(FloatingPointError):
        c.choose(bad_logits, kimi_serve.Sampler({"temperature": 0}))


def test_stochastic_sampling_matches_exact_masked_renormalized_distribution():
    tok = RichBpeTokenizer()
    vocab = sj.VocabIndex(tok.pieces)
    vocab_len = _vocab_len_with_specials()
    c = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema({"type": "string", "enum": ["completed", "action_required"]}), thinking=False)
    c.advance(tok.tid(b'"'), vocab_len)

    t_comp = tok.tid(b"completed")
    t_act = tok.tid(b"action_required")
    t_illegal = tok.tid(b"Here is ")

    # Put massive illegal logit on t_illegal (+100) and calibrated logits on two legal options (log(3) vs 0 -> 75% vs 25%).
    logits = _make_logits(
        vocab_len,
        [(t_illegal, 100.0), (t_comp, math.log(3.0)), (t_act, 0.0)],
        base=-80.0,
    )
    sampler = kimi_serve.Sampler({"temperature": 1.0, "top_p": 0.99, "seed": 12345})
    counts = {t_comp: 0, t_act: 0}
    n_draws = 4000
    for _ in range(n_draws):
        picked = c.choose(logits, sampler)
        assert picked in (t_comp, t_act), f"unexpected token {picked}"
        counts[picked] += 1
    frac_comp = counts[t_comp] / n_draws
    assert abs(frac_comp - 0.75) < 0.03, f"expected ~0.75, got {frac_comp:.4f}"


def test_serve_engine_end_to_end_constrained_json_and_zero_prompt_diff():
    tok = RichBpeTokenizer()
    vocab_len = _vocab_len_with_specials()

    # Fake model whose unconstrained greedy argmax tries EVERY real failure mode in sequence:
    # prose prefix -> overflow past 64 chars -> extra trailing '}'!
    class AdversarialModel:
        def __init__(self) -> None:
            self.capacity = 4096
            self.draft = True
            self.supports_sampled_spec = True
            self.history: list[int] = []
            self.disk_hits = self.disk_tokens = self.disk_writes = self.disk_failures = 0
            self.forward_calls = 0
            self.greedy_step_calls = 0
            self.verify_calls = 0
            self.step_idx = 0
            self.script = [
                # Step 0: prefers prose (+100) over '{"e":"' (+5)
                [(tok.tid(b"Here is "), 100.0), (tok.tid(b'{"e":"'), 5.0)],
                # Steps 1..3: emit 3x21=63 chars
                [(tok.tid(b"long_chunk_1234567890"), 10.0)],
                [(tok.tid(b"long_chunk_1234567890"), 10.0)],
                [(tok.tid(b"long_chunk_1234567890"), 10.0)],
                # Step 4: prefers 2-char "中文" (+100, would hit 65>64!) over 1-char "!" (+5)
                [(tok.tid("中文".encode("utf-8")), 100.0), (tok.tid(b"!"), 5.0)],
                # Step 5: now at 64 chars! prefers "a" (+100) over '","status":"' (+4)
                [(tok.tid(b"a"), 100.0), (tok.tid(b'","status":"'), 4.0)],
                # Step 6..8: valid action_required call
                [(tok.tid(b"action_required"), 10.0)],
                [(tok.tid(b'","answer":null,"calls":['), 10.0)],
                [(tok.tid(b'{"name":"'), 10.0)],
                [(tok.tid(b"inspect_job"), 10.0)],
                [(tok.tid(b'","arguments":{'), 10.0)],
                [(tok.tid(b'"job":"backup"'), 10.0)],
                [(tok.tid(b"}}]}"), 10.0)],
                # Step 13: JSON finished! prefers extra '}' (+100) over CLOSE (+4)
                [(tok.tid(b"}"), 100.0), (CLOSE, 4.0)],
                [(tok.tid(b"response"), 10.0)],
                [(SEP, 10.0)],
                [(CLOSE, 10.0)],
                [(tok.tid(b"message"), 10.0)],
                [(SEP, 10.0)],
                [(END, 10.0)],
            ]

        def prefill(self, ids, marks=(), images=None, progress=None):
            self.history = list(ids)
            self.step_idx = 0
            return 0, _make_logits(vocab_len, self.script[0])

        def forward(self, ids, logits=True, images=None):
            self.forward_calls += 1
            self.history.extend(ids)
            self.step_idx += 1
            return _make_logits(vocab_len, self.script[self.step_idx])

        def greedy_step(self, token):
            self.greedy_step_calls += 1
            self.history.append(token)
            return END

        def verify(self, anchor, steps, stop_ids):
            self.verify_calls += 1
            return [END], 0, 0

        def save(self):
            pass

    model = AdversarialModel()
    engine = kimi_serve.Engine(tok, model, SimpleNamespace(ready=False))

    base_req = {
        "model": "kimi-k3.1-pro-v2",
        "messages": [{"role": "user", "content": "decide"}],
        "tools": [{"type": "function", "function": {"name": "inspect_job", "parameters": {"type": "object", "required": ["job"], "additionalProperties": False, "properties": {"job": {"type": "string"}}}}}],
        "tool_choice": "none",
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "agent_decision", "strict": True, "schema": dec.SHORT_EVIDENCE_DECISION_SCHEMA},
        },
    }
    req_constrained = json.loads(json.dumps(base_req))
    req_constrained["chat_template_kwargs"]["constrained_json"] = True

    # Prompt token IDs MUST be 100% byte-identical with constrained_json=True vs omitted!
    p_base = kimi_chat.Prompt(tok, base_req)
    p_const = kimi_chat.Prompt(tok, req_constrained)
    assert p_base.ids == p_const.ids

    # Default OFF leaves constrained counter at 0 and uses speculative/greedy path.
    assert sj.build_json_constraint(tok, base_req, p_base) is None

    # Opt-in constrained_json=True routes through forward([tok]) and guarantees strict schema compliance!
    chunks: list[str] = []
    final_reason = None

    def send(delta, reason, _usage):
        nonlocal final_reason
        if delta.get("content"):
            chunks.append(delta["content"])
        if reason is not None:
            final_reason = reason

    engine.generate(req_constrained, p_const, send, lambda _s: None)
    assert final_reason == "stop"
    assert model.verify_calls == 0 and model.greedy_step_calls == 0
    assert model.forward_calls > 0
    assert engine.constrained_requests == 1
    assert b"mirage_k31_constrained_json_requests_total 1\n" in engine.metrics()

    raw_out = "".join(chunks)
    validated = dec.validate_structured_decision(
        raw_out,
        finish_reason=final_reason,
        tools=base_req["tools"],
        stage1_schema="short_evidence",
    )
    assert validated.ok is True, f"validation failed: {validated} on {raw_out!r}"
    assert validated.status == "action_required"
    assert validated.calls == [["inspect_job", {"job": "backup"}]]
    assert validated.evidence is not None and len(validated.evidence) == 64

    # Invalid constrained_json type or tool_choice=required -> ValueError (HTTP 400).
    bad_flag = json.loads(json.dumps(base_req))
    bad_flag["chat_template_kwargs"]["constrained_json"] = "yes"
    with pytest.raises(ValueError, match="constrained_json"):
        kimi_chat.Prompt(tok, bad_flag)
    with pytest.raises(ValueError, match="constrained_json"):
        sj.build_json_constraint(tok, bad_flag, p_base)

    bad_tc = json.loads(json.dumps(req_constrained))
    bad_tc["tool_choice"] = "required"
    with pytest.raises(ValueError, match="tool_choice=required"):
        sj.build_json_constraint(tok, bad_tc, p_const)

    # Env flag MIRAGE_K31_CONSTRAINED_JSON=1 activates by default, while explicit constrained_json=False disables it.
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv("MIRAGE_K31_CONSTRAINED_JSON", "1")
        assert sj.build_json_constraint(tok, base_req, p_base) is not None
        req_opt_out = json.loads(json.dumps(base_req))
        req_opt_out["chat_template_kwargs"]["constrained_json"] = False
        assert sj.build_json_constraint(tok, req_opt_out, p_base) is None
    finally:
        monkeypatch.undo()


def test_serve_engine_end_to_end_thinking_channel_prevents_empty_response_bug():
    tok = RichBpeTokenizer()
    vocab_len = _vocab_len_with_specials()

    # Reproduces deploy_rollout_wait: model thinks freely, tries END inside <think>, then emits
    # CLOSE and tries "response" instead of "think" — constraint keeps thinking intact and guides
    # clean </think><response> transition into valid JSON!
    class ThinkChannelAdversary:
        def __init__(self) -> None:
            self.capacity = 4096
            self.draft = False
            self.history: list[int] = []
            self.disk_hits = self.disk_tokens = self.disk_writes = self.disk_failures = 0
            self.step_idx = 0
            self.script = [
                # In <think>: normal thought token passes unconstrained
                [(tok.tid(b"delta missing->backup"), 10.0)],
                # Still in <think>: model tries END (+100, blocked!) -> picks CLOSE (+4)
                [(END, 100.0), (CLOSE, 4.0)],
                # After CLOSE: model tries "response" (+100, the deploy_rollout_wait bug!) -> forced to "think" (+3)
                [(tok.tid(b"response"), 100.0), (tok.tid(b"think"), 3.0)],
                [(SEP, 10.0)],
                [(OPEN, 10.0)],
                [(tok.tid(b"response"), 10.0)],
                [(SEP, 10.0)],
                # Now in <response> JSON phase: prose blocked -> valid JSON
                [(tok.tid(b"Here is "), 100.0), (tok.tid(b'{"status":"'), 5.0)],
                [(tok.tid(b"completed"), 10.0)],
                [(tok.tid(b'","answer":"'), 10.0)],
                [(tok.tid(b"73"), 10.0)],
                [(tok.tid(b'","calls":[]}'), 10.0)],
                # Extra '}' blocked -> clean XTML close
                [(tok.tid(b"}"), 100.0), (CLOSE, 5.0)],
                [(tok.tid(b"response"), 10.0)],
                [(SEP, 10.0)],
                [(CLOSE, 10.0)],
                [(tok.tid(b"message"), 10.0)],
                [(SEP, 10.0)],
                [(END, 10.0)],
            ]

        def prefill(self, ids, marks=(), images=None, progress=None):
            self.history = list(ids)
            self.step_idx = 0
            return 0, _make_logits(vocab_len, self.script[0])

        def forward(self, ids, logits=True, images=None):
            self.history.extend(ids)
            self.step_idx += 1
            return _make_logits(vocab_len, self.script[self.step_idx])

        def save(self):
            pass

    model = ThinkChannelAdversary()
    engine = kimi_serve.Engine(tok, model, SimpleNamespace(ready=False))
    req = {
        "model": "kimi-k3.1-pro-v2",
        "messages": [{"role": "user", "content": "decide"}],
        "tool_choice": "none",
        "reasoning_effort": "high",
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": True, "thinking_effort": "high", "constrained_json": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "agent_decision", "strict": True, "schema": dec.DECISION_SCHEMA},
        },
    }
    prompt = kimi_chat.Prompt(tok, req)
    assert prompt.thinking is True

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    final_reason = None

    def send(delta, reason, _usage):
        nonlocal final_reason
        if delta.get("reasoning_content"):
            reasoning_parts.append(delta["reasoning_content"])
        if delta.get("content"):
            content_parts.append(delta["content"])
        if reason is not None:
            final_reason = reason

    engine.generate(req, prompt, send, lambda _s: None)
    assert final_reason == "stop"
    assert "".join(reasoning_parts) == "delta missing->backup"
    validated = dec.validate_structured_decision("".join(content_parts), finish_reason=final_reason, tools=[])
    assert validated.ok is True and validated.status == "completed" and validated.answer == "73"


@pytest.mark.parametrize(("schema", "doc", "valid"), [
    ({"oneOf": [{"const": 1}, {"type": "integer"}]}, "1", False),
    ({"oneOf": [{"const": 1}, {"type": "number"}]}, "1.0", False),
    ({"oneOf": [{"type": "string"}, {"oneOf": [{"type": "string"}, {"type": "integer"}]}]}, '"a"', False),
    ({"oneOf": [{"type": "number"}, {"oneOf": [{"type": "integer"}, {"type": "string"}]}]}, "1", False),
    ({"type": "array", "items": {"oneOf": [{"type": "integer"}, {"enum": [2, 3]}]}}, "[2,4]", False),
    ({"type": "integer"}, "100e-2", True),
    ({"type": "integer"}, "1.50e1", True),
    ({"type": "integer"}, "10.01", False),
    ({"enum": [0, 1]}, "-0.0", True),
    ({"type": "integer", "const": 2.0}, "2", True),
    ({"type": "array", "items": {"enum": [0.2]}}, "[20e-2, 0.20]", True),
    ({"type": "object"}, "{} \n\t", True),
    ({"minProperties": 1}, "{}", False),
    ({"minProperties": 1}, "null", True),
    ({"minLength": 1}, "true", True),
])
def test_schema_value_semantics(schema, doc, valid):
    machine = sj._JsonMachine(sj.CompiledSchema(schema))
    states = machine.step_bytes(machine.initial_states(), doc.encode())
    assert machine.is_accepting(states) is valid


def test_mask_reserves_required_slots_and_rejects_impossible_prefixes():
    for schema, good, bad in [
        ({"type": "object", "maxProperties": 1, "required": ["x"]}, b'{"x":1}', b'{"z'),
        ({"type": "object", "properties": {"x": {}, "z": {}}, "additionalProperties": False,
          "maxProperties": 1, "required": ["x"]}, b'{"x":2}', b'{"z'),
        ({"const": 42}, b"420e-1", b"421"),
        ({"type": "integer"}, b"1.2e2", b"1.2e-"),
        ({"type": "string"}, b'"\\uD800\\uDC00"', b'"\\udc'),
        ({"type": "string"}, b'"\\uD83D\\uDE00"', b'"\\uD83D\\u3'),
    ]:
        machine = sj._JsonMachine(sj.CompiledSchema(schema))
        assert not machine.step_bytes(machine.initial_states(), bad)
        assert machine.is_accepting(machine.step_bytes(machine.initial_states(), good))


def test_json_stop_does_not_hide_incomplete_output_or_skip_xtml_closing_tags():
    tok = RichBpeTokenizer()
    req = dict(chat_template_kwargs={"constrained_json": True}, stop=['"'],
               response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}})
    with pytest.raises(ValueError, match="stop"):
        sj.build_json_constraint(tok, req, SimpleNamespace(thinking=False))
    req.pop("stop")
    c = sj.build_json_constraint(tok, req, SimpleNamespace(thinking=False))
    size = _vocab_len_with_specials()
    for seq in (tok.encode("{}"), [CLOSE, tok.tid(b"response"), SEP]):
        for tid in seq:
            c.advance(tid, size)
        allowed = _assert_allowed_matches_bruteforce(c, tok, size)
        assert CLOSE in allowed and not allowed.intersection((END, EOS))
    for tid in [CLOSE, tok.tid(b"message"), SEP]:
        c.advance(tid, size)
    assert c.accepts(END, size)


def test_masked_ties_use_native_token_id_order():
    vocab = sj.VocabIndex([b"!", b"{", b" ", b"["])
    c = sj.XTMLJsonConstraint(vocab, sj.CompiledSchema({}), thinking=False)
    logits = array("f", [100, 2, 2, 2])
    for req in ({"temperature": 0}, {"temperature": 1, "top_k": 1}):
        assert c.choose(logits, kimi_serve.Sampler(req)) == 1

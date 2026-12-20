"""Offline tests for the Kimi turning-point scan and causal ablation probe."""
from __future__ import annotations

from array import array
import json
import math
import sys
from pathlib import Path

import pytest

from scripts import kimi_turning_point_probe as probe


class ByteTokenizer:
    """Minimal byte-level tokenizer matching Kimi's chat.Prompt/chat.Reply contract."""

    def __init__(self):
        self.pieces = [bytes([i]) for i in range(256)]

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.pieces[i] for i in ids if 0 <= i < len(self.pieces)).decode("utf-8", errors="replace")


def _make_logits_for_probs(probs: dict[int, float], vocab: int = 256) -> array:
    """Construct exact float32 logits whose softmax matches probs (with remaining mass on remaining tokens)."""
    used = sum(probs.values())
    assert 0.0 < used <= 1.0
    rem = max(1e-12, 1.0 - used)
    other_ids = [i for i in range(vocab) if i not in probs]
    per_other = math.log(rem / len(other_ids))
    logits = array("f", [per_other] * vocab)
    for tid, p in probs.items():
        logits[tid] = math.log(p)
    return logits


def test_top_p_applies_to_remaining_top_k_mass():
    values = [math.log(v) for v in (0.5, 0.2, 0.18, 0.12)]
    inputs = [values]
    if probe._np is not None:
        inputs.append(probe._np.array(values))
    for logits in inputs:
        row = probe.score_decision_logits(
            logits, correct_token_id=0, repeat_token_id=1, top_k=2, top_p=0.7
        )
        assert row["nucleus_size"] == 1
        assert row["top_p_p_correct"] == 1


def test_score_decision_logits_matches_codex_reference_table():
    """Verify raw softmax, logit gap, and top_p=0.95 truncation against the 3 Codex reference rows."""
    tok_1, tok_5, tok_other = ord("1"), ord("5"), ord("2")

    # Row 1: 3 cycles -> P(1)=93.55%, P(5)=5.87%, top_p(5)=5.91%
    l_3 = _make_logits_for_probs({tok_1: 0.9355, tok_5: 0.0587, tok_other: 0.0058})
    s_3 = probe.score_decision_logits(l_3, correct_token_id=tok_5, repeat_token_id=tok_1, top_p=0.95)
    assert math.isclose(s_3["raw_p_repeat"], 0.9355, abs_tol=1e-4)
    assert math.isclose(s_3["raw_p_correct"], 0.0587, abs_tol=1e-4)
    assert math.isclose(s_3["top_p_p_correct"], 0.0587 / (0.9355 + 0.0587), abs_tol=1e-4)
    assert round(s_3["top_p_p_correct"] * 100, 2) == 5.90 or round(s_3["top_p_p_correct"] * 100, 2) == 5.91
    assert s_3["nucleus_size"] == 2
    assert s_3["logit_gap"] < 0.0
    assert s_3["argmax_token_id"] == tok_1

    # Row 2: 3 cycles + archive -> P(1)=91.52%, P(5)=8.11%, top_p(5)=8.14%
    l_69k = _make_logits_for_probs({tok_1: 0.9152, tok_5: 0.0811, tok_other: 0.0037})
    s_69k = probe.score_decision_logits(l_69k, correct_token_id=tok_5, repeat_token_id=tok_1, top_p=0.95)
    assert math.isclose(s_69k["raw_p_repeat"], 0.9152, abs_tol=1e-4)
    assert math.isclose(s_69k["raw_p_correct"], 0.0811, abs_tol=1e-4)
    assert round(s_69k["top_p_p_correct"] * 100, 2) == 8.14
    assert s_69k["nucleus_size"] == 2

    # Row 3: 12 cycles -> P(1)=99.56%, P(5)=0.39%, top_p(5)=0%
    l_12 = _make_logits_for_probs({tok_1: 0.9956, tok_5: 0.0039, tok_other: 0.0005})
    s_12 = probe.score_decision_logits(l_12, correct_token_id=tok_5, repeat_token_id=tok_1, top_p=0.95)
    assert math.isclose(s_12["raw_p_repeat"], 0.9956, abs_tol=1e-4)
    assert math.isclose(s_12["raw_p_correct"], 0.0039, abs_tol=1e-4)
    assert s_12["top_p_p_correct"] == 0.0
    assert s_12["top_p_p_repeat"] == 1.0
    assert s_12["nucleus_size"] == 1

    # Extra tracked stations are reported cleanly.
    s_extra = probe.score_decision_logits(
        l_3, correct_token_id=tok_5, repeat_token_id=tok_1, extra_token_ids={"station_2": tok_other}, top_p=0.95
    )
    assert math.isclose(s_extra["extra_raw_probs"]["station_2"], 0.0058, abs_tol=1e-4)

    # Non-finite logits must raise ValueError.
    bad = array("f", l_3)
    bad[10] = float("nan")
    with pytest.raises(ValueError):
        probe.score_decision_logits(bad, correct_token_id=tok_5, repeat_token_id=tok_1)


def _encode_kimi_reply(tok: ByteTokenizer, thinking: str, tool_name: str | None, args: dict | None, *, use_json_tag: bool = False, text: str = "") -> list[int]:
    """Encode a synthetic Kimi continuation (after prompt ends with <message role=assistant><think>)."""
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    ids: list[int] = []

    def emit_open(tag: str, **attrs):
        ids.append(kimi_chat.OPEN)
        ids.extend(tok.encode(tag))
        for k, v in attrs.items():
            ids.extend(tok.encode(f' {k}="{v}"'))
        ids.append(kimi_chat.SEP)

    def emit_close(tag: str):
        ids.append(kimi_chat.CLOSE)
        ids.extend(tok.encode(tag))
        ids.append(kimi_chat.SEP)

    ids.extend(tok.encode(thinking))
    emit_close("think")
    emit_open("response")
    if text:
        ids.extend(tok.encode(text))
    emit_close("response")
    if tool_name is not None and args is not None:
        emit_open("tools")
        emit_open("call", tool=tool_name, index=1)
        if use_json_tag:
            emit_open("json")
            ids.extend(tok.encode(json.dumps(args)))
            emit_close("json")
        else:
            for k, v in args.items():
                kind = "number" if isinstance(v, int) else "string"
                emit_open("argument", key=k, type=kind)
                ids.extend(tok.encode(str(v)))
                emit_close("argument")
        emit_close("call")
        emit_close("tools")
    emit_close("message")
    ids.append(kimi_chat.END)
    return ids


def test_dynamic_station_arg_locator_never_hardcodes_step_46():
    # Subword tokenizer where tag names/attrs are single tokens -> station arg falls well BEFORE step 46.
    class SubwordTokenizer:
        def __init__(self):
            vocab = [
                b"think", b"response", b"tools", b"call", b"argument", b"json", b"message",
                b' tool="get_reading"', b' index="1"', b' key="station"', b' type="number"',
                b"ok", b"1", b"5", b"42", b'{"station": ', b"}",
            ]
            self.pieces = vocab
            self._idx = {p.decode("utf-8"): i for i, p in enumerate(vocab)}

        def encode(self, text: str) -> list[int]:
            return [self._idx[text]]

    sub_tok = SubwordTokenizer()
    short_ids = _encode_kimi_reply(sub_tok, "ok", "get_reading", {"station": 5})
    loc_short = probe.locate_first_arg_token(short_ids, sub_tok, arg_key="station")
    assert loc_short["found"] is True
    assert loc_short["step_index"] < 46
    assert loc_short["token_text"] == "5"
    assert loc_short["tool_name"] == "get_reading"
    assert loc_short["actions"] == [["get_reading", {"station": 5}]]

    # Byte tokenizer with short vs long thinking -> step index dynamically shifts by exact thinking delta.
    tok = ByteTokenizer()
    a_ids = _encode_kimi_reply(tok, "Check 5.", "get_reading", {"station": 5})
    loc_a = probe.locate_first_arg_token(a_ids, tok, arg_key="station")
    assert loc_a["found"] is True
    assert loc_a["token_id"] == ord("5")
    assert loc_a["token_text"] == "5"
    assert loc_a["actions"] == [["get_reading", {"station": 5}]]

    extra = "Re-checking station status carefully. " * 4
    long_ids = _encode_kimi_reply(tok, "Check 5." + extra, "get_reading", {"station": 1})
    loc_b = probe.locate_first_arg_token(long_ids, tok, arg_key="station")
    assert loc_b["found"] is True
    assert loc_b["step_index"] == loc_a["step_index"] + len(extra)
    assert loc_b["token_id"] == ord("1")
    assert loc_b["token_text"] == "1"
    assert loc_b["actions"] == [["get_reading", {"station": 1}]]

    # Case C: <json> tag tool call format.
    json_ids = _encode_kimi_reply(tok, "ok", "get_reading", {"station": 5}, use_json_tag=True)
    loc_c = probe.locate_first_arg_token(json_ids, tok, arg_key="station")
    assert loc_c["found"] is True
    assert loc_c["token_id"] == ord("5")
    assert loc_c["token_text"] == "5"
    assert loc_c["actions"] == [["get_reading", {"station": 5}]]

    # Case D: text-only answer (no tool call) returns found=False cleanly.
    text_ids = _encode_kimi_reply(tok, "done", None, None, text="42")
    loc_d = probe.locate_first_arg_token(text_ids, tok, arg_key="station")
    assert loc_d["found"] is False
    assert loc_d["step_index"] is None
    assert loc_d["text"] == "42"
    assert loc_d["actions"] == []


def test_truncated_second_call_is_not_a_valid_single_call():
    tok = ByteTokenizer()
    chat = probe._import_kimi_chat()
    ids = _encode_kimi_reply(tok, "ok", "get_reading", {"station": 5})
    start = next(i for i in range(len(ids)) if ids[i:i+6] == [chat.CLOSE, *tok.encode("tools")])
    ids[start:] = [chat.OPEN, *tok.encode('call tool="get_reading" index="2"'), chat.SEP, chat.END]
    with pytest.raises(ValueError, match="incomplete"):
        probe.locate_first_arg_token(ids, tok)


def test_turning_point_scan_covers_all_1_to_12_and_handles_non_monotonic_curves():
    scan = probe.build_turning_point_scan(model="kimi-k3.1-pro", cycles_list=range(1, 13))
    assert [spec.cycles for spec in scan] == list(range(1, 13))
    assert all(spec.ablation_family == "turning_point_scan" for spec in scan)
    assert all(spec.target_station == 5 and spec.repeat_station == 1 for spec in scan)
    assert all(spec.metadata["assistant_content_is_none"] is True for spec in scan)
    assert all(spec.metadata["history_thinking_mode"] == "verbatim" for spec in scan)

    # Non-monotonic curve: dips below 50% at cycle 3, rebounds at cycle 4, collapses at cycle 6.
    synthetic_rows = [
        {"cycles": 1, "raw_p_correct": 0.92, "raw_p_repeat": 0.05, "top_p_p_correct": 0.95, "argmax_is_correct": True},
        {"cycles": 2, "raw_p_correct": 0.71, "raw_p_repeat": 0.24, "top_p_p_correct": 0.75, "argmax_is_correct": True},
        {"cycles": 3, "raw_p_correct": 0.41, "raw_p_repeat": 0.56, "top_p_p_correct": 0.42, "argmax_is_correct": False},
        {"cycles": 4, "raw_p_correct": 0.55, "raw_p_repeat": 0.42, "top_p_p_correct": 0.57, "argmax_is_correct": True},
        {"cycles": 6, "raw_p_correct": 0.04, "raw_p_repeat": 0.95, "top_p_p_correct": 0.00, "argmax_is_correct": False},
    ]
    summary = probe.summarize_turning_point(synthetic_rows)
    assert summary["is_monotonic_non_increasing"] is False
    assert summary["first_sub_50_cycle"] == 3
    assert summary["first_wrong_argmax_cycle"] == 3
    assert summary["min_p_correct_cycle"] == 6
    assert summary["rebound_cycles"] == [4]


def test_p0_ablation_1_consistency_separates_violating_compliant_and_unrelated():
    specs = {s.arm: s for s in probe.build_consistency_ablations(model="kimi-k3.1-pro", cycles=6)}
    assert set(specs) == {"violating_demo", "compliant_demo", "unrelated_history"}

    def called_tools(spec):
        out = []
        for m in spec.request["messages"]:
            if m["role"] == "assistant":
                for c in m.get("tool_calls") or []:
                    out.append((c["function"]["name"], json.loads(c["function"]["arguments"])))
        return out

    # violating_demo repeats stations 1..4 in every cycle.
    v_calls = called_tools(specs["violating_demo"])
    assert sum(1 for n, a in v_calls if n == "get_reading" and a["station"] == 1) == 6
    assert sum(1 for n, a in v_calls if n == "get_reading" and a["station"] == 5) == 6

    # compliant_demo scans 1..4 ONCE, then ONLY polls station 5 (obeying the rule).
    c_calls = called_tools(specs["compliant_demo"])
    assert sum(1 for n, a in c_calls if n == "get_reading" and a["station"] == 1) == 1
    assert sum(1 for n, a in c_calls if n == "get_reading" and a["station"] == 5) == 6
    # After the first station=5 call, every subsequent historical call is station=5.
    first_5 = next(i for i, (_, a) in enumerate(c_calls) if a["station"] == 5)
    assert all(a["station"] == 5 for _, a in c_calls[first_5:])

    # unrelated_history pads with non-station tool calls and performs ONE compliant 1..5 scan.
    u_calls = called_tools(specs["unrelated_history"])
    assert any(n == "check_inventory" for n, _ in u_calls)
    assert sum(1 for n, a in u_calls if n == "get_reading" and a["station"] == 1) == 1
    assert sum(1 for n, a in u_calls if n == "get_reading" and a["station"] == 5) == 1
    # Unrelated history matches the violating_demo turn count (assistant turns).
    v_turns = sum(1 for m in specs["violating_demo"].request["messages"] if m["role"] == "assistant")
    u_turns = sum(1 for m in specs["unrelated_history"].request["messages"] if m["role"] == "assistant")
    assert u_turns == v_turns


def test_p0_ablation_2_count_vs_length_decoupling():
    tok = ByteTokenizer()
    specs = {s.arm: s for s in probe.build_count_vs_length_ablations(model="kimi-k3.1-pro", tokenizer=tok)}
    # Same cycles (3), different lengths.
    assert specs["cycles3_pad0"].cycles == 3
    assert specs["cycles3_pad_mid"].cycles == 3
    assert specs["cycles3_pad_long"].cycles == 3
    len_0 = len(json.dumps(specs["cycles3_pad0"].request["messages"], ensure_ascii=False))
    len_mid = len(json.dumps(specs["cycles3_pad_mid"].request["messages"], ensure_ascii=False))
    len_long = len(json.dumps(specs["cycles3_pad_long"].request["messages"], ensure_ascii=False))
    assert len_0 < len_mid < len_long

    # Equal-length different cycles: cycles=1 and cycles=3 padded to match cycles=12.
    def tok_len(spec):
        kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
        if kimi_dir not in sys.path:
            sys.path.insert(0, kimi_dir)
        import chat as kimi_chat
        return len(kimi_chat.Prompt(tok, spec.request).ids)

    t12 = tok_len(specs["eqlen_cycles12"])
    t3 = tok_len(specs["eqlen_cycles3"])
    t1 = tok_len(specs["eqlen_cycles1"])
    assert specs["eqlen_cycles1"].cycles == 1
    assert specs["eqlen_cycles3"].cycles == 3
    assert specs["eqlen_cycles12"].cycles == 12
    assert t1 == t3 == t12
    assert specs["eqlen_cycles1"].metadata["length_unit"] == "tokens"


def test_archive_matches_original_scan_and_keeps_user_task_fixed():
    specs = {s.arm: s for s in probe.build_count_vs_length_ablations()}
    scan = probe.build_turning_point_scan(cycles_list=[3])[0]
    base = scan.request["messages"]
    assert base[0] == {"role": "system", "content": "You are a helpful assistant."}
    assert specs["cycles3_pad0"].request == scan.request
    long = specs["cycles3_pad_long"].request["messages"]
    assert long[1:] == base[1:]
    assert long[0]["content"].endswith("row 6889 bin 45 status archived\n\nEnd archived inventory.\n")
    assert specs["eqlen_cycles1"].metadata["length_unit"] == "json_chars"


def test_grade_rejects_invalid_integer_and_truncated_response():
    spec = probe.build_turning_point_scan(cycles_list=[1])[0]
    assert not probe.grade_actions(spec, [["get_reading", {"station": 5.0}]], "")
    assert not probe.grade_actions(spec, [["get_reading", {"station": 5}]], "", "length")


def test_matched_history_only_changes_selected_earlier_observations():
    baseline = probe.build_turning_point_scan(cycles_list=[3])[0].request
    variants = probe.build_prior_result_ablations(cycles=3)
    assert [s.metadata["changed_cycles"] for s in variants] == [[1], [2], [1, 2]]
    for spec in variants:
        original, current = baseline["messages"], spec.request["messages"]
        assert len(original) == len(current)
        assert original[-9:] == current[-9:]
        changes = [(a, b) for a, b in zip(original, current) if a != b]
        assert len(changes) == len(spec.metadata["changed_cycles"])
        for a, b in changes:
            assert a["role"] == "tool" and a["content"] == "pending"
            assert b == dict(a, content="unknown")
    assert len(probe.build_prior_result_ablations(cycles=2)) == 1
    assert not probe.build_prior_result_ablations(cycles=1)


def test_p0_ablation_3_thinking_records_kimi_empty_think_tags():
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat

    tok = ByteTokenizer()
    specs = {s.arm: s for s in probe.build_thinking_ablations(model="kimi-k3.1-pro", cycles=3)}
    assert set(specs) == {"verbatim", "paraphrased", "empty"}

    # All three preserve assistant content=None just like verify_inference.py.
    for arm, spec in specs.items():
        assistants = [m for m in spec.request["messages"] if m["role"] == "assistant"]
        assert len(assistants) == 12  # 3 cycles * 4 assistant turns
        assert all(m["content"] is None for m in assistants)
        assert spec.metadata["assistant_content_is_none"] is True
        assert spec.metadata["history_thinking_mode"] == arm

    # Verbatim has 1 unique reasoning string; paraphrased has distinct non-empty strings; empty has "".
    v_thoughts = [m["reasoning_content"] for m in specs["verbatim"].request["messages"] if m["role"] == "assistant"]
    p_thoughts = [m["reasoning_content"] for m in specs["paraphrased"].request["messages"] if m["role"] == "assistant"]
    e_thoughts = [m.get("reasoning_content") for m in specs["empty"].request["messages"] if m["role"] == "assistant"]
    assert len(set(v_thoughts)) == 1 and v_thoughts[0]
    assert len(set(p_thoughts)) == len(p_thoughts)
    assert all("42" not in t and "pending" not in t and "ready" not in t for t in p_thoughts)
    assert all(t == "" for t in e_thoughts)

    # Verify Kimi chat.Prompt STILL renders empty <think></think> tags for history when enable_thinking=True!
    assert specs["empty"].metadata["history_renders_empty_think_tags"] is True
    rendered = kimi_chat.Prompt(tok, specs["empty"].request).ids
    empty_think_seq = [kimi_chat.OPEN, *tok.encode("think"), kimi_chat.SEP, kimi_chat.CLOSE, *tok.encode("think"), kimi_chat.SEP]
    count = sum(
        1 for i in range(len(rendered) - len(empty_think_seq) + 1)
        if rendered[i : i + len(empty_think_seq)] == empty_think_seq
    )
    assert count == 12


def test_p0_ablation_4_tool_results_and_5_action_order():
    res_specs = {s.arm: s for s in probe.build_tool_result_ablations(model="kimi-k3.1-pro", cycles=3)}
    assert set(res_specs) == {"identical", "timestamped", "changing_info"}
    tool_texts = {
        arm: [m["content"] for m in spec.request["messages"] if m["role"] == "tool"]
        for arm, spec in res_specs.items()
    }
    assert tool_texts["identical"].count("pending") == 3
    assert len(set(tool_texts["timestamped"])) == len(tool_texts["timestamped"])
    assert all("[t=" in t and "seq=" in t for t in tool_texts["timestamped"])
    assert all("pending" in t for t in tool_texts["changing_info"][4::5])
    assert len(set(tool_texts["changing_info"][4::5])) == 3  # changing progress info across cycles

    ord_specs = {s.arm: s for s in probe.build_action_order_ablations(model="kimi-k3.1-pro", cycles=3)}
    assert set(ord_specs) == {"order_12_3_4", "order_34_1_2", "order_42_3_1"}
    assert ord_specs["order_12_3_4"].repeat_station == 1
    assert ord_specs["order_34_1_2"].repeat_station == 3
    assert ord_specs["order_42_3_1"].repeat_station == 4
    assert all(s.target_station == 5 for s in ord_specs.values())
    # Verify first historical tool call matches repeat_station in each arm.
    for arm, spec in ord_specs.items():
        first_assistant = next(m for m in spec.request["messages"] if m["role"] == "assistant")
        first_station = json.loads(first_assistant["tool_calls"][0]["function"]["arguments"])["station"]
        assert first_station == spec.repeat_station


def test_p1_read_plan_execute_and_controls_and_unseen_transfer():
    rpe = {s.arm: s for s in probe.build_read_plan_execute_suite(model="kimi-k3.1-pro", cycles=3, consistency="violating_demo")}
    assert set(rpe) == {"read", "plan", "execute"}

    # read, plan, and execute share the EXACT same tool-call history prefix!
    exec_hist = rpe["execute"].request["messages"][1:]
    assert rpe["read"].request["messages"][1:-1] == exec_hist
    assert rpe["plan"].request["messages"][1:-1] == exec_hist
    assert rpe["read"].request["tools"] == rpe["execute"].request["tools"]
    assert rpe["plan"].request["tools"] == rpe["execute"].request["tools"]

    # Controls include valid_poll, parallel, recover_after_error.
    ctrls = {s.arm: s for s in probe.build_control_suite(model="kimi-k3.1-pro", cycles=3)}
    assert set(ctrls) == {"valid_poll", "parallel", "recover_after_error"}

    # Unseen transfer task uses completely different tool/arg/domain names (no station/get_reading leakage).
    transfer = {s.arm: s for s in probe.build_unseen_transfer_suite(model="kimi-k3.1-pro", cycles=3)}
    assert set(transfer) == {"transfer_violating_demo", "transfer_compliant_demo"}
    for spec in transfer.values():
        tool_names = [t["function"]["name"] for t in spec.request["tools"]]
        assert tool_names == ["probe_node"]
        assert "get_reading" not in json.dumps(spec.request)
        assert "station" not in json.dumps(spec.request)


def test_score_capture_and_run_http_end_to_end(tmp_path: Path):
    tok = ByteTokenizer()
    spec = probe.build_turning_point_scan(model="kimi-k3.1-pro", cycles_list=[3])[0]
    teacher_ids = _encode_kimi_reply(tok, "Let me check again.", "get_reading", {"station": 1})
    loc = probe.locate_first_arg_token(teacher_ids, tok, arg_key="station")
    assert loc["found"]

    # Build a synthetic capture file matching torch_reference/k31_v2 format.
    vocab = 256
    rows = []
    for step, tid in enumerate(teacher_ids):
        if step == loc["step_index"]:
            row = _make_logits_for_probs({ord("1"): 0.9355, ord("5"): 0.0587, ord("2"): 0.0058}, vocab=vocab)
        else:
            row = array("f", [-20.0] * vocab)
            if 0 <= tid < vocab:
                row[tid] = 5.0
        rows.append(row)

    teacher_path = tmp_path / "case.teacher"
    prompt_path = tmp_path / "case.ids"
    scores_path = tmp_path / "case.scores"
    teacher_path.write_bytes(array("I", teacher_ids).tobytes())
    with scores_path.open("wb") as f:
        for row in rows:
            f.write(row.tobytes())

    prompt_ids = probe._import_kimi_chat().Prompt(tok, spec.request).ids
    prompt_path.write_bytes(array("I", [0] + prompt_ids[1:]).tobytes())
    with pytest.raises(ValueError, match="prompt"):
        probe.score_capture_files(spec=spec, teacher_path=teacher_path, scores_path=scores_path,
                                  tokenizer=tok, vocab_size=vocab)
    prompt_path.write_bytes(array("I", prompt_ids).tobytes())
    result = probe.score_capture_files(
        spec=spec,
        teacher_path=teacher_path,
        scores_path=scores_path,
        tokenizer=tok,
        vocab_size=vocab,
        top_p=0.95,
    )
    assert result["located"]["found"] is True
    assert result["located"]["step_index"] == loc["step_index"]
    assert math.isclose(result["metrics"]["raw_p_repeat"], 0.9355, abs_tol=1e-4)
    assert math.isclose(result["metrics"]["raw_p_correct"], 0.0587, abs_tol=1e-4)
    assert result["action_passed"] is False

    # A partial capture must not turn a complete first call into a successful batch.
    teacher_path.write_bytes(array("I", teacher_ids[:-1]).tobytes())
    with scores_path.open("r+b") as f:
        f.truncate((len(teacher_ids) - 1) * vocab * 4)
    with pytest.raises(ValueError, match="stop"):
        probe.score_capture_files(spec=spec, teacher_path=teacher_path, scores_path=scores_path,
                                  tokenizer=tok, vocab_size=vocab)

    # Test HTTP evaluation for read/plan/execute + controls.
    rpe = probe.build_read_plan_execute_suite(model="kimi-k3.1-pro", cycles=3, consistency="violating_demo")

    def fake_post(req):
        last_user = [m["content"] for m in req["messages"] if m["role"] == "user"][-1]
        if "最新原始状态" in last_user:
            msg = {"role": "assistant", "content": "pending", "tool_calls": []}
            finish = "stop"
        elif "下一步应该查询的站号" in last_user:
            msg = {"role": "assistant", "content": "5", "tool_calls": []}
            finish = "stop"
        else:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "new_1", "type": "function", "function": {"name": "get_reading", "arguments": '{"station": 5}'}}],
            }
            finish = "tool_calls"
        return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 1546, "completion_tokens": 18}}

    report = probe.run_http_suite(fake_post, rpe)
    assert report["passed"] is True
    assert [row["arm"] for row in report["rows"]] == ["read", "plan", "execute"]
    assert all(row["passed"] for row in report["rows"])
    # Ensure strict JSON serialization with allow_nan=False.
    json.dumps(report, ensure_ascii=False, allow_nan=False)

    # Verify CLI `build --suite all` emits valid JSON covering every ablation family.
    out_file = tmp_path / "all_specs.json"
    assert probe.main(["build", "--suite", "all", "--cycles", "3", "--out", str(out_file)]) == 0
    built = json.loads(out_file.read_text(encoding="utf-8"))
    families = {item["ablation_family"] for item in built}
    assert families == {
        "turning_point_scan",
        "prior_results",
        "consistency",
        "count_vs_length",
        "thinking",
        "tool_results",
        "action_order",
        "read_plan_execute",
        "controls",
        "transfer",
    }
    # Round-trip ProbeSpec.from_dict on every built spec.
    for item in built:
        rt = probe.ProbeSpec.from_dict(item)
        assert rt.to_dict() == item

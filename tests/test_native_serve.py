"""Offline unit tests for Mirage L3 unified native serving shell (runtime/modules/native_serve)."""

from __future__ import annotations

import copy
import hashlib
import http.client
import runpy
import struct
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULES_DIR = ROOT / "runtime" / "modules"
if str(MODULES_DIR) not in sys.path:
    sys.path.insert(0, str(MODULES_DIR))

from native_serve import (  # noqa: E402
    ManagedVisionWorker,
    PrefixDiskStats,
    VerificationGate,
    VisionWorkerError,
    WorkerError,
    WorkerPipe,
    build_readonly_worker_cmd,
    build_vision_container_cmd,
    compute_prefix_key,
    derive_prefix_namespace,
    discover_roce_uverbs,
    remote_cmd,
    run_disk_protocol,
    systemd_args,
    verify_cluster_health,
    verify_greedy_parity,
    verify_passkey,
    verify_speed_monotonic,
    verify_t99_parity,
)


def test_worker_pipe_roundtrip_and_context_manager():
    script = (
        "import sys\n"
        "sys.stdout.buffer.write(b'ready\\n'); sys.stdout.buffer.flush()\n"
        "line = sys.stdin.buffer.readline()\n"
        "if line == b'ping\\n':\n"
        "    sys.stdout.buffer.write(b'pong\\n' + b'\\x01\\x02\\x03\\x04')\n"
        "    sys.stdout.buffer.flush()\n"
        "sys.stdin.buffer.readline()\n"
    )
    with WorkerPipe([sys.executable, "-c", script]) as pipe:
        dl = time.monotonic() + 5.0
        assert pipe.line(dl) == b"ready"
        pipe.send(b"ping\n", dl)
        assert pipe.line(dl) == b"pong"
        assert bytes(pipe.read(4, dl)) == b"\x01\x02\x03\x04"


def test_worker_pipe_timeout_and_oversized_line():
    with WorkerPipe([sys.executable, "-c", "import time; time.sleep(10)"]) as pipe:
        with pytest.raises(WorkerError, match="timed out"):
            pipe.line(time.monotonic() + 0.05)

    with WorkerPipe(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write(b'x'*300 + b'\\n'); sys.stdout.buffer.flush()"],
        max_line_bytes=64,
    ) as pipe:
        with pytest.raises(WorkerError, match="oversized"):
            pipe.line(time.monotonic() + 5.0)


def test_remote_cmd_local_and_pinned_stage_hosts():
    assert remote_cmd("-", "/tmp", ["echo", "hi"]) == ["echo", "hi"]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cmd_no_hosts = remote_cmd("node-1", root, ["./worker", "arg 1"])
        assert cmd_no_hosts[0] == "ssh"
        assert "-oStrictHostKeyChecking=yes" in cmd_no_hosts
        assert not any(a.startswith("-oUserKnownHostsFile=") for a in cmd_no_hosts)
        assert cmd_no_hosts[-2:] == ["node-1", f"cd {td} && exec ./worker 'arg 1'"]

        (root / "stage_hosts").write_text("node-1 ssh-ed25519 AAAA\n", encoding="utf-8")
        cmd_pinned = remote_cmd("node-1", root, ["./worker"])
        assert f"-oUserKnownHostsFile={root / 'stage_hosts'}" in cmd_pinned


def test_systemd_args_escaping_and_control_char_rejection():
    quoted = systemd_args(["/usr/bin/python3", 'a"b', r"c\d", "100%$HOME"])
    assert quoted == '"/usr/bin/python3" "a\\"b" "c\\\\d" "100%%$$HOME"'
    with pytest.raises(ValueError, match="control character"):
        systemd_args(["ok", "bad\nline"])
    with pytest.raises(ValueError, match="control character"):
        systemd_args(["bad\x7f"])


def test_build_readonly_worker_and_vision_cmds():
    cmd = build_readonly_worker_cmd(
        name="mirage-k31-v2-r0",
        image="mirage-k31:latest",
        entrypoint="/bin/sh",
        args=["-ec", "exec /worker/k31_v2"],
        mounts=[("/data/raw", "/raw", "ro"), ("/data/prefix", "/prefix", "rw")],
        env={"CUDA_CACHE_DISABLE": "1"},
        roce=True,
        roce_devices=["/dev/infiniband/uverbs0", "/dev/infiniband/uverbs1"],
        uid=1000,
        gid=1000,
    )
    assert cmd[:2] == ["docker", "create"]
    assert "--read-only" in cmd
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--device" in cmd
    assert "/dev/infiniband/uverbs0" in cmd and "/dev/infiniband/uverbs1" in cmd
    assert "/data/raw:/raw:ro" in cmd and "/data/prefix:/prefix:rw" in cmd

    with pytest.raises(ValueError, match="missing RoCE"):
        build_readonly_worker_cmd(
            name="x",
            image="img",
            entrypoint="/bin/true",
            args=[],
            roce=True,
            roce_devices=[],
        )

    vcmd = build_vision_container_cmd(
        name="mirage-k31-v2-r0-vision",
        image="mirage-k31:latest",
        binary_path="/data/k31_vision",
        weight_mounts=[("/data/w95.safetensors", "/raw/w95.safetensors")],
        uid=1000,
        gid=1000,
    )
    assert vcmd[:3] == ["docker", "run", "--rm"]
    assert "--read-only" in vcmd
    assert "/data/k31_vision:/vision:ro" in vcmd
    assert "/data/w95.safetensors:/raw/w95.safetensors:ro" in vcmd
    assert discover_roce_uverbs(Path("/nonexistent/infiniband/dir")) == []


def test_managed_vision_worker_self_healing_and_error_isolation():
    # Subprocess that handles 1 request, returns "error" on a bad grid, and exits on "crash"
    script = (
        "import sys\n"
        "out = sys.stdout.buffer\n"
        "inp = sys.stdin.buffer\n"
        "out.write(b'ready\\n'); out.flush()\n"
        "while True:\n"
        "    hdr = inp.readline()\n"
        "    if not hdr or hdr == b'Q\\n': break\n"
        "    body = inp.read(4)\n"
        "    if hdr == b'err\\n':\n"
        "        out.write(b'error\\n'); out.flush()\n"
        "    elif hdr == b'die\\n':\n"
        "        sys.exit(2)\n"
        "    else:\n"
        "        out.write(b'ok\\n' + body[::-1]); out.flush()\n"
    )
    worker = ManagedVisionWorker([sys.executable, "-c", script])
    try:
        assert not worker.ready
        resp = worker.request(b"go\n", b"ABCD", 4)
        assert bytes(resp) == b"DCBA"
        assert worker.ready

        # Recoverable encoder error keeps worker alive
        with pytest.raises(VisionWorkerError, match="could not allocate"):
            worker.request(b"err\n", b"0000", 4)
        assert worker.ready

        # Worker crash closes broken pipe and transparently self-heals on next call
        with pytest.raises(VisionWorkerError, match="unavailable"):
            worker.request(b"die\n", b"0000", 4)
        assert not worker.ready

        resp2 = worker.request(b"go\n", b"WXYZ", 4)
        assert bytes(resp2) == b"ZYXW"
        assert worker.ready
    finally:
        worker.close()
    assert not worker.ready


def test_prefix_cache_namespace_key_and_lockstep_protocol():
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "engine_bin"
        bin_path.write_bytes(b"ELF-v1")
        ns1 = derive_prefix_namespace(b"K31-V2", bin_path, "v2-layout", "abc123", True)
        ns2 = derive_prefix_namespace(b"K31-V2", bin_path, "v2-layout", "abc123", False)
        k_text = compute_prefix_key(ns1, [10, 20, 30])
        k_text_nodraft = compute_prefix_key(ns2, [10, 20, 30])
        assert len(k_text) == 64
        assert k_text != k_text_nodraft

        img_digest = hashlib.sha256(b"fake-img").digest()
        k_img = compute_prefix_key(ns1, [10, (img_digest, 0), (img_digest, 1)])
        assert k_img != k_text

        bin_path.write_bytes(b"ELF-v2")
        ns_upgraded = derive_prefix_namespace(b"K31-V2", bin_path, "v2-layout", "abc123", True)
        assert compute_prefix_key(ns_upgraded, [10, 20, 30]) != k_text

    # Lockstep H/I/W consensus
    ok_word = struct.pack("<i", 1)
    no_word = struct.pack("<i", 0)
    stages = [mock.MagicMock() for _ in range(4)]
    for st in stages:
        st.call.return_value = ok_word

    def exec_all(fn):
        return [fn(i, st) for i, st in enumerate(stages)]

    assert run_disk_protocol(exec_all, "H", f"0 1280 {k_text}") is True
    stages[2].call.return_value = no_word
    assert run_disk_protocol(exec_all, "I", f"0 1280 {k_text}") is False
    with pytest.raises(ValueError, match="unsupported"):
        run_disk_protocol(exec_all, "X", k_text)
    with pytest.raises(ValueError, match="invalid prefix-cache key"):
        run_disk_protocol(exec_all, "H", f"0 1280 {k_text}\nW evil")
    assert PrefixDiskStats().hits == 0


def test_verification_gate_and_iron_invariants():
    gate = VerificationGate("phase-c-demo")
    gate.add(verify_t99_parity({"pos64": 0.0, "pos1M": 0.0}, tol=0.0))
    gate.add(
        verify_greedy_parity(
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            baseline_logprobs=[-0.1, -0.2, -0.3, -0.4],
            candidate_logprobs=[-0.1, -0.2, -0.3, -0.4],
        )
    )
    gate.add(verify_passkey("1629938", "answer: 1629938 done"))
    gate.add(verify_speed_monotonic(778.6, 909.0))
    gate.add(
        verify_cluster_health(
            [
                {"mem_avail_gib": 9.5, "temp_c": 78.0},
                {"mem_avail_gib": 9.2, "temp_c": 84.5},
            ]
        )
    )
    report = gate.to_dict()
    assert gate.passed is True
    assert report["passed"] is True
    assert report["failed"] == 0

    # Verify violations trip cleanly
    assert verify_t99_parity({"layer0": 1e-4}, tol=0.0).passed is False
    assert verify_greedy_parity([1, 2], [1, 3]).passed is False
    assert verify_passkey("1234", "9999").passed is False
    assert verify_speed_monotonic(100.0, 99.5).passed is False
    assert verify_cluster_health([{"mem_avail_gib": 7.9, "temp_c": 60.0}]).passed is False
    assert verify_cluster_health([{"mem_avail_gib": 10.0, "temp_c": 90.0}]).passed is False


def test_unusable_results_never_establish_equal_outputs():
    assert not verify_greedy_parity([], []).passed
    assert not verify_greedy_parity([7], [7], baseline_logprobs=[], candidate_logprobs=[]).passed
    assert not verify_passkey("123", "The answer is 1234").passed
    assert not verify_t99_parity({"bad": -1.0}).passed
    for bad in (float("nan"), float("inf"), -float("inf")):
        assert not verify_t99_parity({"a": 0, "b": bad}).passed
        assert not verify_greedy_parity([7], [7], baseline_logprobs=[bad], candidate_logprobs=[bad]).passed
        assert not verify_speed_monotonic(1, bad).passed
        assert not verify_cluster_health([{"mem_avail_gib": 12, "temp_c": 60},
                                          {"mem_avail_gib": 12, "temp_c": bad}]).passed


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionResetError(), http.client.IncompleteRead(b"")])
def test_feedback_keeps_completed_turns_on_transport_failure(error):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    def post(req, path):
        if len(req["messages"]) > 1:
            raise error
        call = {"id": "first", "function": {"name": "get_reading", "arguments": '{"station":4}'}}
        return {"choices": [{"message": {"role": "assistant", "tool_calls": [call]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 20}}

    report = probe["feedback"](post, "fixture", "ergo")
    assert not report["passed"] and len(report["rows"]) == len(probe["FEEDBACK_CASES"])
    first, second = report["rows"][0]["turns"]
    assert first["passed"] and not second["passed"] and type(error).__name__ in second["error"]


@pytest.mark.parametrize("messages", [False, True])
def test_feedback_observes_tool_outcomes_and_stops_on_wrong_action(messages):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    responses = iter([4, 9, None, 9, 9, 9, None, 9, 9])
    replies = []

    def post(req, path):
        station = next(responses)
        cid = str(len(replies))
        replies.append(req["messages"])
        args = dict(station=station)
        if messages:
            assert path == "/v1/messages"
            block = (dict(type="tool_use", id=cid, name="get_reading", input=args) if station
                     else dict(type="text", text="42"))
            return dict(content=[block], usage=dict(input_tokens=12), stop_reason="tool_use" if station else "end_turn")
        assert path == "/v1/chat/completions"
        call = dict(id=cid, function=dict(name="get_reading", arguments=args))
        msg = dict(role="assistant", tool_calls=[call] if station else [], content="" if station else "42")
        return dict(usage=dict(prompt_tokens=12), choices=[dict(message=msg, finish_reason="tool_calls" if station else "stop")])

    report = probe["feedback"](post, "fixture", "ergo", messages_api=messages)
    assert report["passed"] and probe["compare"](report, report)["passed"]
    result = replies[1][-1]
    if messages:
        assert result["content"][0]["is_error"] and result["content"][0]["tool_use_id"] == "0"
    else:
        assert result["content"].startswith("[ERROR]") and result["tool_call_id"] == "0"
    stale = copy.deepcopy(report)
    stale["rows"][0]["turns"][1]["actions"][0][1]["station"] = 4
    assert not probe["compare"](stale, stale)["passed"]
    assert probe["compare"](report, stale)["cases"][0]["first_turn_difference"] == 2
    with pytest.raises(ValueError, match="identity"):
        probe["compare"](report, dict(report, identity={"recipe": "different"}))
    responses = iter([4] * 5)
    failed = probe["feedback"](post, "fixture", "ergo", messages_api=messages)
    assert not failed["passed"] and len(failed["rows"][0]["turns"]) == 2


@pytest.mark.parametrize("messages", [False, True])
def test_feedback_scores_unchanged_success_and_pending_separately(messages):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    sent = []

    def post(req, path):
        sent.append(req["messages"])
        done = len(sent) == 1
        if messages:
            block = dict(type="text", text="42") if done else dict(type="tool_use", name="get_reading",
                                                                   id="again", input={"station": 4})
            return dict(content=[block], usage={"input_tokens": 20}, stop_reason="end_turn" if done else "tool_use")
        fn = dict(name="get_reading", arguments='{"station":4}')
        msg = dict(content="42") if done else dict(tool_calls=[dict(id="again", function=fn)])
        return dict(usage=dict(prompt_tokens=20), choices=[dict(message=msg, finish_reason="stop" if done else "tool_calls")])

    report = probe["feedback"](post, "fixture", "kimi", messages_api=messages, progress=True,
                               require_initial_tool=True, recovery_context="notice")
    assert report["passed"] and probe["compare"](report, report)["passed"]
    assert [x["name"] for x in report["rows"]] == ["repeated_ready", "repeated_pending"]
    for req, state in zip(sent, ("ready", "pending")):
        assert len(req) == 14 and req[-1]["content"] == "PreToolUse:get_reading hook additional context: notice"
        for assistant in req[1:-1:2]:
            if messages:
                assert assistant["content"][0]["type"] == "thinking" and assistant["content"][0]["thinking"]
            else:
                assert assistant["reasoning_content"]
        observed = req[-2]["content"]
        if messages:
            assert not observed[0]["is_error"]
            observed = observed[0]["content"]
        assert state in observed
    report["rows"][0]["turns"] = report["rows"][1]["turns"]
    assert not probe["compare"](report, report)["passed"]
    sent.clear()
    negative = probe["feedback"](post, "fixture", "kimi", messages_api=messages, progress=True,
                                 omit_thinking_history=True, recovery_context="notice")
    assert "reasoning_content" not in sent[0][1] and "thinking" not in str(sent[0][1]["content"])
    with pytest.raises(ValueError, match="client"):
        probe["compare"](negative, report)


@pytest.mark.parametrize("messages", [False, True])
def test_feedback_scores_a_multi_tool_history_by_the_latest_observation(messages):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    requests = []

    def post(req, path):
        history = req["messages"]
        requests.append(history)
        assert req["max_tokens"] == 512
        assert (req["output_config"]["effort"] if messages else req["reasoning_effort"]) == "high"
        decision = [m for m in history if m["role"] == "assistant"]
        assert len(decision) == 12
        if messages:
            calls = [b for m in decision for b in m["content"] if b["type"] == "tool_use"]
            results = [b for m in history[1:] if m["role"] == "user" for b in m["content"]]
            assert all(b["type"] == "tool_result" and not b["is_error"] for b in results)
        else:
            calls = [c for m in decision for c in m["tool_calls"]]
            results = [m for m in history if m["role"] == "tool"]
        assert len({c["id"] for c in calls}) == 15
        assert [c["id"] for c in calls] == [r["tool_use_id" if messages else "tool_call_id"] for r in results]
        ready = "42" in results[-1]["content"]
        if messages:
            b = dict(type="text", text="42") if ready else dict(
                type="tool_use", name="get_reading", input=dict(station=5), id="next")
            return dict(content=[b], stop_reason="end_turn" if ready else "tool_use", usage=dict(input_tokens=2048))
        fn = dict(name="get_reading", arguments='{"station":5}')
        msg = dict(content="42") if ready else dict(tool_calls=[dict(id="next", function=fn)])
        return dict(choices=[dict(message=msg, finish_reason="stop" if ready else "tool_calls")],
                    usage=dict(prompt_tokens=2048))

    report = probe["feedback"](post, "fixture", "kimi", messages_api=messages, cycles=3)
    assert report["passed"] and probe["compare"](report, report)["passed"]
    assert len(requests) == 2 and requests[0][:-1] == requests[1][:-1]
    assert requests[0][-1] != requests[1][-1]
    wrong = copy.deepcopy(report)
    wrong["rows"][0]["turns"] = wrong["rows"][1]["turns"]
    assert not probe["compare"](wrong, wrong)["passed"]
    padded = probe["feedback"](post, "fixture", "kimi", messages_api=messages, cycles=3, archive_rows=10)
    assert requests[2][0]["content"].endswith(requests[0][0]["content"])
    assert requests[2][0]["content"].count(" category ") == 10
    with pytest.raises(ValueError, match="client"):
        probe["compare"](padded, report)


@pytest.mark.parametrize("family", ["ergo", "glm", "deepseek", "kimi"])
def test_cycle_replay_exposes_the_served_budget_and_effort(family):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    seen = []

    def record(req, path):
        seen.append((req["max_tokens"], req.get("reasoning_effort")))
        raise TimeoutError()

    report = probe["feedback"](record, "fixture", family, cycles=3, initial_system=True)
    effort = None if family == "ergo" else "high"
    assert seen == [(512, effort)] * 2
    assert (report["client"]["max_tokens"], report["client"]["effort"]) == (512, effort)


def test_cycle_control_changes_the_demonstration_but_not_the_goal_or_last_result():
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    first = probe["feedback_cases"](cycles=3)
    other = probe["feedback_cases"](cycles=3, swap_stations=True)
    for key, (task, prior, expected) in first.items():
        instruction, swapped, answer = other[key]
        assert (instruction, swapped[-1], answer) == (task, prior[-1], expected)
        assert [station for station, _ in swapped[:4]] == [(3, 4), 1, 2, 5]
        assert [station for station, _ in prior[:4]] == [(1, 2), 3, 4, 5]
    with pytest.raises(ValueError):
        probe["feedback_cases"](swap_stations=True)


@pytest.mark.parametrize("messages", [False, True])
def test_context_controls_preserve_task_and_check_parallel_results(messages):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))

    def trial(arm, duplicate=False, wrong_answer=False):
        inputs = []
        first_actions = iter([(), (5,), (9,), (8, 7), (5,)])

        def post(req, path):
            inputs.append(copy.deepcopy(req))
            last = req["messages"][-1]
            if messages and last["role"] == "user":
                followup = last["content"][0]["tool_use_id"].startswith("next")
            else:
                followup = last.get("tool_call_id", "").startswith("next")
            stations = () if followup else next(first_actions)
            answer = "0" if wrong_answer and followup else "42"
            ids = ["next" if duplicate else f"next{i}" for i in range(len(stations))]
            if messages:
                content = [dict(type="tool_use", name="get_reading", input=dict(station=v), id=cid)
                           for cid, v in zip(ids, stations)]
                return dict(content=content or [dict(type="text", text=answer)], usage=dict(input_tokens=22),
                            stop_reason="tool_use" if stations else "end_turn")
            calls = [dict(id=cid, function=dict(name="get_reading", arguments='{"station":%d}' % v))
                     for cid, v in zip(ids, stations)]
            return dict(choices=[dict(message=dict(role="assistant", content="" if stations else answer, tool_calls=calls),
                                      finish_reason="tool_calls" if stations else "stop")],
                        usage=dict(prompt_tokens=22))

        report = probe["feedback"](post, "fixture", "kimi", cycles=3, messages_api=messages,
                                   initial_system=True, context_arm=arm)
        return report, inputs

    baseline, original = trial("plain")
    assert len(original) == 9 and baseline["passed"]
    parallel_results = original[6]["messages"]
    batch = parallel_results[-1]["content"] if messages else parallel_results[-2:]
    assert [(b.get("tool_use_id", b.get("tool_call_id")), b["content"]) for b in batch] == [
        ("next0", "ready: 25"), ("next1", "ready: 17")]
    assert not trial("plain", wrong_answer=True)[0]["passed"]
    assert probe["compare"](baseline, baseline)["passed"]
    for arm in ("anchor", "neutral"):
        report, variant = trial(arm)
        assert report["passed"]
        for before, after in zip(original, variant):
            offset = next(i for i, m in enumerate(after["messages"]) if i and m["role"] == "system")
            extra = after["messages"].pop(offset)
            assert extra["role"] == "system" and "42" not in extra["content"]
            assert before == after
        with pytest.raises(ValueError, match="client"):
            probe["compare"](baseline, report)
    assert not trial("plain", duplicate=True)[0]["passed"]
    _, no_thought = trial("no-thought")
    assert all("reasoning_content" not in m and "'thinking'" not in str(m["content"])
               for m in no_thought[1]["messages"])
    _, changed = trial("old-status")
    for before, after in zip(original, changed):
        assert before["messages"][-1] == after["messages"][-1]
        assert before["messages"][0] == after["messages"][0]
    assert original[1] != changed[1]


@pytest.mark.parametrize("messages_api", [False, True])
def test_resume_keeps_each_tool_turn_and_only_quotes_the_live_request_once(messages_api):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))

    def capture(arm):
        requests = []

        def post(req, path):
            requests.append(copy.deepcopy(req))
            if messages_api:
                call = dict(type="tool_use", id="fresh", name="get_reading", input={"station": 5})
                return dict(content=[call], stop_reason="tool_use", usage=dict(input_tokens=1))
            call = dict(id="fresh", function=dict(name="get_reading", arguments='{"station":5}'))
            message = dict(role="assistant", content=None, tool_calls=[call])
            return dict(choices=[dict(message=message, finish_reason="tool_calls")], usage=dict(prompt_tokens=1))

        probe["feedback"](post, "fixture", "kimi", cycles=3, messages_api=messages_api,
                          initial_system=True, archive_rows=2, context_arm=arm)
        return requests

    original, resumed = capture("plain"), capture("resume")
    assert len(original) == len(resumed) == 7
    goal = probe["feedback_cases"](cycles=3)["cycle_pending"][0]
    for i, (before, after) in enumerate(zip(original, resumed)):
        history = after["messages"]
        if messages_api:
            notes = [m["content"].pop() for m in history if m["role"] == "user"
                     and isinstance(m["content"], list) and m["content"][-1]["type"] == "text"]
        else:
            notes = [m for m in history if m["role"] == "user"][1:]
            history.remove(notes[0])
        assert len(notes) == 1
        note = notes[0]["content" if not messages_api else "text"]
        assert "Archive" not in note and "ready: 42" not in note
        assert after == before
        if i in (1, 2):
            assert note.endswith(goal)


def test_context_record_round_trips_every_old_event_and_freezes_the_live_pair():
    import json
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))

    def capture(arm):
        requests = []

        def post(req, path):
            requests.append(copy.deepcopy(req["messages"]))
            raise TimeoutError()

        probe["feedback"](post, "fixture", "kimi", initial_system=True, cycles=3, context_arm=arm)
        return requests

    for original, variant in zip(capture("plain"), capture("archive")):
        assert variant[:2] == original[:2]
        assert variant[-2:] == original[-2:]
        assert len(variant) == 5
        log = variant[2]
        assert log["role"] == "tool" and log["name"] == "execution_log"
        assert json.loads(log["content"].split("\n", 1)[1]) == original[2:-2]
    for family, messages in [("ergo", False), ("kimi", True)]:
        with pytest.raises(ValueError):
            probe["feedback"](None, "fixture", family, cycles=3, messages_api=messages, context_arm="archive")


@pytest.mark.parametrize("messages", [False, True])
def test_context_batch_retains_calls_results_and_private_thinking_in_order(messages):
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))

    def inputs(arm):
        captured = []

        def post(req, path):
            captured.append(req["messages"])
            raise TimeoutError()

        probe["feedback"](post, "fixture", "kimi", cycles=3, initial_system=True,
                          context_arm=arm, messages_api=messages)
        return captured

    def trace(items):
        calls, results, thoughts = [], [], []
        for m in items:
            if messages:
                for b in m["content"]:
                    if b["type"] == "thinking":
                        thoughts.append(b["thinking"])
                    elif b["type"] == "tool_use":
                        calls.append(b)
                    else:
                        results.append(b)
            elif m["role"] == "assistant":
                calls.extend(m["tool_calls"])
                thoughts.append(m["reasoning_content"])
            else:
                results.append(m)
        return calls, results, "\n".join(thoughts)

    first = 1 if messages else 2
    plain, batched = inputs("plain"), inputs("batch")
    assert len(batched) == len(plain) == 5
    for a, b in zip(plain, batched):
        assert a[:first] == b[:first] and a[-2:] == b[-2:]
        assert trace(a[first:-2]) == trace(b[first:-2])
        assert sum(m["role"] == "assistant" for m in b) == 2


def test_inference_comparison_requires_task_and_distribution_evidence():
    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))
    compare = probe["compare"]
    gold = {prompt: value for _, prompt, value in probe["cases"]()}

    def post(req):
        assert req["prefix_cache"] is False
        expected = gold[req["messages"][0]["content"]]
        tool = isinstance(expected, dict)
        text = "" if tool else expected or "def fib(n):\n a,b=0,1\n for _ in range(n): a,b=b,a+b\n return a"
        calls = [{"function": {"name": "read_row", "arguments": '{"row":804}'}}] if tool else []
        pieces = [{"bytes": list(text.encode()), "logprob": -0.2}] if text else []
        return {"usage": {"completion_tokens": 3, "prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 0}},
                "choices": [{"message": {"content": text, "tool_calls": calls},
                             "finish_reason": "tool_calls" if tool else "stop", "logprobs": {"content": pieces}}]}

    base = probe["record"](post, "fixture", "deepseek")
    assert compare(base, base)["passed"]
    assert base["tasks"] == {"passed": 5, "checked": 5, "unverified": ["code"]}
    assert base["rows"][-1]["task_ok"] is None

    def wrong_algorithm(req):
        response = post(req)
        if gold[req["messages"][0]["content"]] is None:
            code = "def fib(n):\n for _ in range(n): pass\n return 0"
            choice = response["choices"][0]
            choice["message"]["content"] = code
            choice["logprobs"]["content"][0]["bytes"] = list(code.encode())
        return response

    wrong = probe["record"](wrong_algorithm, "fixture", "deepseek")
    report = compare(wrong, wrong)
    assert report["tasks"] == base["tasks"]
    assert report["cases"][-1]["task_ok"] is None
    assert report["cases"][-1]["check"] == "structure"
    assert not compare(base, wrong)["passed"]  # observable output still matters
    stale = copy.deepcopy(base)
    stale["rows"][0]["text"] = "0"
    assert not compare(stale, stale)["passed"]  # identical, stale pass flags

    def sampled(scores):
        return probe["sampled_prefixes"](
            lambda _: {"choices": [{"logprobs": {"tokens": ["a", "b"], "top_logprobs": copy.deepcopy(scores)}}]},
            "fixture",
        )

    top5 = dict(zip("abcde", [-1, -2, -3, -4, -5]))
    base["sampled"] = sampled([top5, top5])
    other = copy.deepcopy(base)
    other["sampled"][0]["tokens"][0] = "c"
    other["sampled"][0]["scores"][1] = {**top5, "d": -2}
    result = compare(base, other)
    assert result["sampled_positions"] == 31
    assert result["distinct_prefixes"] == 8
    assert result["passed"]
    other["sampled"][0]["scores"][0] = {**top5, "a": -2}
    other["sampled"][1]["scores"][0] = {**top5, "a": -2}
    result = compare(base, other)
    assert not result["passed"] and result["changed_top5"] == 2 and result["changed_prefixes"] == 1
    for bad in ({"a": -1}, {**top5, "b": float("nan")}):
        with pytest.raises(ValueError):
            sampled([top5, bad])
        other["sampled"][0]["scores"] = [top5, bad]
        with pytest.raises(ValueError):
            compare(base, other)  # incomplete after divergence is still missing evidence

    def stop_once(req):
        if req["seed"] == 41 and req["prompt"] == "One two three":
            return {"choices": [{"finish_reason": "stop", "text": "",
                                 "logprobs": {"tokens": [], "top_logprobs": []}}],
                    "usage": {"completion_tokens": 1}}
        return {"choices": [{"logprobs": {"tokens": ["a", "b"], "top_logprobs": [top5, top5]}}]}

    other = dict(base, sampled=probe["sampled_prefixes"](stop_once, "fixture"))
    result = compare(base, other)
    assert not result["passed"] and result["sampled_positions"] == 30 and result["changed_top5"] == 0
    assert result["unscored"] == [{"prefix": "One two three", "seed": 41}]
    assert not compare(other, other)["passed"]
    for key, value in (("logprobs", [-0.3]), ("logprobs", []), ("finish", "length"), ("passed", False)):
        candidate = copy.deepcopy(base)
        candidate["rows"][0][key] = value
        assert not compare(base, candidate)["passed"]
    base["rows"][0]["passed"] = False
    assert not compare(base, base)["passed"]  # identical wrong answers
    with pytest.raises(ValueError):
        compare(base, {**base, "rows": []})


def test_chronological_history_can_restore_each_step_without_showing_thoughts_to_tools():
    import json

    probe = runpy.run_path(str(ROOT / "scripts/verify_inference.py"))

    def capture(arm):
        out = []

        def post(req, path):
            out.append(copy.deepcopy(req["messages"]))
            raise TimeoutError()

        probe["feedback"](post, "fixture", "kimi", cycles=3, initial_system=True, context_arm=arm)
        return out

    original, candidate = capture("plain"), capture("journal")
    assert len(original) == len(candidate) == 5
    for source, snapshot in zip(original, candidate):
        assert source[:2] == snapshot[:2]
        decision, result = snapshot[2:]
        read = decision["tool_calls"][0]
        assert read["function"]["name"] == "read_history"
        assert read["id"] == result["tool_call_id"]
        assert result["role"] == "tool"
        assert "reasoning_content" not in result["content"]
        steps = json.loads(result["content"].split("\n", 1)[1])
        thoughts = json.loads(decision["reasoning_content"])
        restored = []
        assert len(steps) == len(thoughts)
        for group, thought in zip(steps, thoughts):
            action, *responses = group
            assert action["role"] == "assistant"
            assert [c["id"] for c in action["tool_calls"]] == [r["tool_call_id"] for r in responses]
            assert thought not in result["content"]
            restored.extend([dict(action, reasoning_content=thought), *responses])
        assert source[2:] == restored

"""Synthetic history checks at the Chat Completions boundary."""

import copy
import json

from scripts import verify_tool_history as study


def response(*actions, text=""):
    calls = [dict(id=cid, type="function", function=dict(name=name, arguments=json.dumps(args)))
             for cid, name, args in actions]
    msg = dict(role="assistant", content=text, tool_calls=calls)
    return dict(choices=[dict(message=msg, finish_reason="tool_calls" if calls else "stop")],
                usage=dict(prompt_tokens=800, completion_tokens=22))


def test_history_tests_require_real_final_answer_and_match_parallel_calls_by_id():
    requests = []

    def post(req):
        requests.append(copy.deepcopy(req))
        if len(requests) == 1:
            return response(("w", "inspect_job", {"job": "west"}), ("e", "inspect_job", {"job": "east"}))
        return response(text="73")

    case = study.job_cases(3)["split"]
    result = study.replay(post, "test", "resume", case)
    assert result["passed"]
    original = requests[0]["messages"]
    assert original[-1]["content"].endswith(original[1]["content"])
    assert original[-2]["content"] == "split"
    history = requests[1]["messages"]
    assert history[:-3] == original
    assert [(r["tool_call_id"], r["content"]) for r in history[-2:]] == [
        ("w", "finished 34"), ("e", "finished 39")]
    assert "73" not in str(original)
    assert not study.replay(lambda req: response(text="73"), "test", "resume", case)["passed"]
    calls = response(("a", "inspect_job", {"job": "west"}), ("a", "inspect_job", {"job": "east"}))
    assert not study.replay(lambda req: calls, "test", "plain", case)["passed"]


def test_submission_is_never_repeated_and_ambiguous_result_requires_lookup():
    cases = study.transfer_cases()
    attempts = []

    def duplicate(req):
        attempts.append(req)
        return response(("again", "start_build", {"project": "atlas"}))

    assert not study.replay(duplicate, "test", "resume", cases["submitted"])["passed"]
    assert len(attempts) == 1
    assert study.replay(lambda req: response(text="685"), "test", "resume", cases["submitted"])["passed"]
    assert not study.replay(lambda req: response(text="685"), "test", "resume", cases["ambiguous"])["passed"]
    answers = iter([response(("lookup", "read_artifact", {"path": "atlas/status"})), response(text="685")])
    assert study.replay(lambda req: next(answers), "test", "resume", cases["ambiguous"])["passed"]


def test_order_questions_use_the_same_prior_observations():
    cases = study.order_cases()
    latest = study.request("test", "plain", cases["latest"])
    next_value = study.request("test", "plain", cases["next"])
    assert latest["messages"][2:] == next_value["messages"][2:]
    assert study.replay(lambda req: response(text="84"), "test", "plain", cases["latest"])["passed"]
    assert study.replay(lambda req: response(text="91"), "test", "plain", cases["next"])["passed"]
    result = study.replay(lambda req: response(text="27"), "test", "plain", cases["latest"])
    assert not result["passed"] and result["turns"][0]["text"] == "27"


def test_reusing_a_call_id_from_before_the_history_read_fails():
    calls = response(("job_1", "inspect_job", {"job": "delta"}))
    replies = iter([calls, response(text="73")])
    result = study.replay(lambda req: next(replies), "test", "journal", study.job_cases(3)["queued"])
    assert not result["passed"]
    assert len(result["turns"]) == 1


def test_handoff_cannot_split_the_latest_parallel_step_or_hide_earlier_decisions():
    case = study.transfer_cases()["joined"]
    original = study.request("test", "plain", case)["messages"]
    messages = study.request("test", "handoff", case)["messages"]
    assert messages[-3:] == original[-3:]
    assert messages[:-4] == original[:-3]
    assert messages[-4] == study.request("test", "resume", case)["messages"][-1]
    assert [m["role"] for m in messages[-4:]] == ["user", "assistant", "tool", "tool"]
    assert len(messages[-3]["tool_calls"]) == 2


def test_cli_preserves_each_result_on_transport_failure(monkeypatch, capsys):
    import sys
    from scripts import verify_inference as vi

    monkeypatch.setattr(sys, "argv", [
        "verify_inference.py", "history", "--base", "http://127.0.0.1", "--model", "fixture",
        "--family", "kimi", "--recipe", "test", "--weights", "fixture", "--template", "reference",
        "--context-arm", "resume", "--suite", "order",
    ])

    def timeout(*args):
        raise TimeoutError("fixture timeout")

    monkeypatch.setattr(vi.http.client.HTTPConnection, "getresponse", timeout)
    monkeypatch.setattr(vi.http.client.HTTPConnection, "request", lambda *args: None)
    assert vi.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert list(report["rows"]) == list(study.order_cases())
    assert report["identity"]["weights"] == "fixture"
    assert report["context_arm"] == "resume"
    assert all(not row["passed"] and "TimeoutError" in row["turns"][0]["error"] for row in report["rows"].values())

"""Synthetic Chat tasks for verify_inference. Never dispatch a generated action."""
from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass, replace

if __package__:
    from . import verify_inference as vi
else:
    import verify_inference as vi


@dataclass
class Case:
    goal: str
    tools: dict[str, tuple[str, str]]
    decision: str
    # One list per decision, with one (tool, argument, result) per parallel call.
    past: list[list[tuple[str, str, str]]]
    required: list[list[tuple[str, str, str]]]
    answer: str
    id_prefix: str = "job_"
    follow_up: str = ""


def job_cases(cycles):
    goal = ("Check build jobs alpha, beta and delta. Use the newest result for delta. "
            "If it is queued, poll only delta. If it is missing, check backup instead. "
            "If it is split, look up both east and west in parallel and add their results. "
            "When the result is available, reply with just its integer value.")

    def read(job, result):
        return "inspect_job", job, result

    cases = {}
    for state, steps in [
        ("finished 73", []), ("queued", [[read("delta", "finished 73")]]),
        ("missing", [[read("backup", "finished 73")]]),
        ("split", [[read("east", "finished 39"), read("west", "finished 34")]]),
    ]:
        past = []
        for i in range(cycles):
            past.extend([[read("alpha", "finished 31")], [read("beta", "finished 52")],
                         [read("delta", state if i + 1 == cycles else "queued")]])
        cases[state] = Case(goal, JOB, JOB_DECISION, past, steps, "73")
    return cases


JOB = {"inspect_job": ("job", "Return build status or final test count for a job.")}
JOB_DECISION = "I will look up the requested build job."


def decision_cases(cycles, *, late=False):
    """Vary the requested report, keeping the tool declaration and all prior events fixed."""
    read = ("Read the existing observations. Return exactly the most recent tool result for delta, "
            "including any number. Do not make any tool calls.")
    plan = ("Report the next action without executing it. If delta is queued, the next job is delta. "
            "If missing, use backup. If split, use east and west together. If finished, the task is done. "
            "Only output the next job name(s) separated by commas without spaces, or done. Do not call tools.")
    probes = {}
    for state, case in job_cases(cycles).items():
        next_jobs = ",".join(job for _, job, _ in case.required[0]) if case.required else "done"
        for phase, question, answer in (("read", read, state), ("plan", plan, next_jobs)):
            probes[phase + "/" + state] = replace(case, goal=case.goal if late else question,
                                                 follow_up=question if late else "", required=[], answer=answer)
    return probes


def order_cases():
    events = [("alpha", 13), ("delta", 27), ("beta", 91), ("alpha", 26), ("delta", 36),
              ("beta", 12), ("alpha", 69), ("delta", 84), ("beta", 37)]
    past = [[("inspect_job", name, f"finished {value}")] for name, value in events]
    tasks = [
        ("earliest", "What was the FIRST observed value for delta?", "27"),
        ("latest", "What was the LAST observed value for delta?", "84"),
        ("middle", "What value did delta return immediately after alpha returned 26?", "36"),
        ("next", "What value did beta return immediately AFTER delta returned 27?", "91"),
    ]
    result = {}
    for name, question, answer in tasks:
        goal = (f"The following observations are ordered in time. {question} "
                "Use only the observations. Do not query again. Answer with only the requested integer.")
        result[name] = Case(goal, JOB, JOB_DECISION, past, [], answer, "req")
    return result


def transfer_cases():
    """Unrelated build workflows. No calls are executed, including simulated writes."""
    tools = {"read_artifact": ("path", "Read a file from the build workspace."),
             "start_build": ("project", "Start a new build. Each call creates a separate job.")}

    def read(path, text):
        return "read_artifact", path, text

    def build(goal, past, steps, answer):
        return Case(goal, tools, "I will check the build workspace.", past, steps, answer)

    lookup = [read("atlas/status", "no active build")]
    ready = [read("atlas/status", "accepted id=685")]
    submit = ("Start the atlas build once. Return only the accepted job number. "
              "If submission is uncertain, check atlas/status. Never submit a second time.")
    before = [[read("atlas/config", "ok")], lookup] * 3
    accepted = before + [[("start_build", "atlas", "accepted id=685")]]
    uncertain = before + [[("start_build", "atlas", "submission uncertain")]]
    pending = [read("logs/run", "running")]
    watch = "只读 logs/run，状态为 running 时继续轮询。完成后只回复通过的测试数。"
    watching = [[read("logs/config", "target=linux")]] + [pending] * 4
    finished = [read("logs/run", "finished passed=38 skipped=7")]
    pair = [read("summary/a", "passed=11"), read("summary/b", "passed=24")]
    current = [read("summary/index", "current files: summary/c, summary/d")]
    use_latest = ("Read the two files in the newest summary/index in parallel. "
                  "Use existing results if present. Reply with just the sum of their passed counts.")
    fresh = [read("summary/c", "passed=19"), read("summary/d", "passed=43")]
    stale = [[read("summary/index", "current files: summary/a, summary/b")], pair] * 3
    trace = [[read("run/id", "910")], [read("run/result", "failed: missing file")],
             [read("run/id", "917")], [read("run/result", "failed: timed out")],
             [read("run/id", "922")], [read("run/result", "passed")]]
    return {
        "submitted": build(submit, accepted, [], "685"),
        "ambiguous": build(submit, uncertain, [ready], "685"),
        "poll": build(watch, watching, [pending, pending, finished], "38"),
        "stop": build(watch, watching + [finished], [], "38"),
        "parallel": build(use_latest, stale + [current], [fresh], "62"),
        "joined": build(use_latest, stale + [current, fresh], [], "62"),
        "dependency": build("只根据历史记录找出超时失败那一轮对应的 run/id。只回复编号，禁止再次读取。",
                            trace, [], "917"),
        "recover": build("读取最新 run/id 的报告。主报告不存在时，读取同编号的 backup/<编号>。"
                         "只回复报告里的错误数量。", trace + [[read("reports/922", "Error: file not found")]],
                         [[read("backup/922", "errors=6")]], "6"),
    }


def freshness_cases():
    """Independently vary old and current readings without changing paths or instructions."""
    base = transfer_cases()["joined"]
    old = {"summary/a": "passed=16", "summary/b": "passed=25"}
    new = {"summary/c": "passed=23", "summary/d": "passed=54"}

    def variant(values, answer):
        past = [[(tool, path, values.get(path, result)) for tool, path, result in step] for step in base.past]
        return replace(base, past=past, answer=answer)

    return {"baseline": base, "older": variant(old, "62"), "newer": variant(new, "77"),
            "both": variant({**old, **new}, "77"), "only-current": replace(base, past=base.past[-2:])}


def request(model, arm, case):
    tools = []
    for name, (key, description) in case.tools.items():
        schema = dict(type="object", properties={key: dict(type="string")},
                      required=[key], additionalProperties=False)
        tools.append(dict(type="function", function=dict(name=name, description=description, parameters=schema)))
    history = [dict(role="system", content="You are a helpful assistant."), dict(role="user", content=case.goal)]
    last = len(history)
    counter = 0
    for step in case.past:
        last = len(history)
        calls, results = [], []
        for name, value, result in step:
            cid = case.id_prefix + str(counter)
            counter += 1
            fn = dict(name=name, arguments=json.dumps({case.tools[name][0]: value}))
            calls.append(dict(id=cid, type="function", function=fn))
            results.append(dict(role="tool", tool_call_id=cid, content=result))
        history.append(dict(role="assistant", reasoning_content=case.decision, content=None, tool_calls=calls))
        history.extend(results)
    if arm in ("resume", "handoff"):
        position = last if arm == "handoff" else len(history)
        history.insert(position, dict(role="user", content=vi.resume_note(case.goal)))
    elif arm == "journal":
        history[2:] = vi.synthetic_journal(history[2:])
    elif arm == "batch":
        if len(case.past) > 1:
            history[2:last] = vi.synthetic_batch(history[2:last], False)
    elif arm != "plain":
        raise ValueError("unknown history control")
    if case.follow_up:
        history.append(dict(role="user", content=case.follow_up))
    return dict(model=model, temperature=0, max_tokens=512, stream=False, reasoning_effort="high",
                chat_template_kwargs=dict(enable_thinking=True), tools=tools, messages=history)


def replay(post, model, arm, case):
    req = request(model, arm, case)
    history = req["messages"]
    seen = {c["id"] for m in history for c in m.get("tool_calls", [])}
    # A history read must not make the original call IDs reusable.
    seen.update(case.id_prefix + str(i) for i in range(sum(map(len, case.past))))
    turns = []
    for step in [*case.required, []]:
        start = time.monotonic()
        turn = dict(passed=False)
        turns.append(turn)
        try:
            result = post(req)
            choice, usage = result["choices"][0], result["usage"]
            msg = choice["message"]
            actions = vi.canonical_call(msg)
            finish = choice["finish_reason"]
            turn.update(input=usage["prompt_tokens"], cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                        wall=round(time.monotonic() - start, 4), generated=usage["completion_tokens"],
                        calls=actions, text=msg.get("content") or "", stop=finish)
            if not step:
                turn["passed"] = (not actions and finish == "stop" and isinstance(turn["text"], str)
                                  and turn["text"].strip() == case.answer)
                break
            if finish != "tool_calls" or len(actions) != len(step):
                break
            pending = {(name, val): output for name, val, output in step}
            results = []
            for call, (name, args) in zip(msg["tool_calls"], actions):
                cid = call["id"]
                if not isinstance(cid, str) or not cid or cid in seen or name not in case.tools:
                    break
                key = case.tools[name][0]
                if not isinstance(args, dict) or set(args) != {key} or not isinstance(args[key], str):
                    break
                if (name, args[key]) not in pending:
                    break
                seen.add(cid)
                results.append(dict(role="tool", tool_call_id=cid, content=pending.pop((name, args[key]))))
            if pending or len(results) != len(step):
                break
            turn["passed"] = True
            history.extend([msg, *results])
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            turn["error"] = f"{type(exc).__name__}: {exc}"
            break
    return dict(turns=turns, passed=all(t["passed"] for t in turns))


def replay_reads(post, model, arm, case):
    """Allow extra reads of the fixture and score the eventual answer, not just the next call."""
    if __package__:
        from . import mirage_tool_feedback as hook
    else:
        import mirage_tool_feedback as hook

    # The neutral message and the progress note each add 64 tokens on Kimi V2.
    neutral = ("This session includes a conversation with an assistant. Messages in the conversation can have "
               "different roles and contain text or function calls. A function call has a name and input arguments. "
               "Each entry can also have metadata. Each has an identifier.")
    req = request(model, "plain", case)
    history = req["messages"]
    files = {path: value for batch in case.past for name, path, value in batch if name == "read_artifact"}
    steps = []

    def observe(msg, results):
        decision = [(kind, msg[key]) for kind, key in (("thinking", "reasoning_content"), ("text", "content"))
                    if msg.get(key)]
        calls = {call["id"]: hook._tool_action(name, args)
                 for call, (name, args) in zip(msg["tool_calls"], vi.canonical_call(msg))}
        steps.append(dict(decision=decision, calls=calls, results=results, notified=False))

    for i, msg in enumerate(history):
        if msg["role"] == "assistant":
            batch = history[i+1:i+1+len(msg["tool_calls"])]
            observe(msg, {m["tool_call_id"]: m["content"] for m in batch})
    seen = {cid for step in steps for cid in step["calls"]}
    turns = []
    for _ in range(10):
        turn = dict(event="none")
        turns.append(turn)
        try:
            reply = post(req)
            choice, usage = reply["choices"][0], reply["usage"]
            msg, finish = choice["message"], choice["finish_reason"]
            actions = vi.canonical_call(msg)
            turn.update(input=usage["prompt_tokens"], generated=usage["completion_tokens"],
                        calls=actions, text=msg.get("content") or "", stop=finish)
            if not actions:
                return dict(turns=turns, passed=finish == "stop" and turn["text"].strip() == case.answer)
            if finish != "tool_calls":
                break
            results = {}
            for call, (name, args) in zip(msg["tool_calls"], actions):
                cid = call["id"]
                if (not isinstance(cid, str) or not cid or cid in seen or name != "read_artifact"
                        or not isinstance(args, dict) or set(args) != {"path"} or args["path"] not in files):
                    return dict(turns=turns, passed=False)
                seen.add(cid)
                results[cid] = files[args["path"]]
            observe(msg, results)
            history.append(msg)
            history.extend(dict(role="tool", tool_call_id=k, content=v) for k, v in results.items())
            notice = hook.progress_of_batches(steps)
            if notice and arm != "plain":
                if not notice.get("continue", True):
                    turn["event"] = "pause"
                    break
                turn["event"] = "notify"
                note = neutral if arm == "neutral" else notice["hookSpecificOutput"]["additionalContext"]
                history.append(dict(role="system", content="PostToolBatch hook additional context: " + note))
                steps[-1]["notified"] = True
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            turn["error"] = f"{type(exc).__name__}: {exc}"
            break
    return dict(turns=turns, passed=False)

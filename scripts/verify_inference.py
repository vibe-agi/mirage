"""Replay the same synthetic requests against two launches of one recipe.

Run once per launch. Compare only after checking the actual engine settings
in the startup log. No model switch, user prompt or tool execution here.
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlsplit


def cases():
    rows = [f"{i:04d} unit {25000+i} section {i%7}" for i in range(420)]
    table = "\n".join(rows)
    yield "arithmetic", "Give just the digits of the integer 123 times 456.", "56088"
    yield "retrieval", table + "\nGive only the unit number at row 0237.", "25237"
    yield "copy", table + "\nCopy the final 8 lines exactly in order, without fences.", "\n".join(rows[-8:])
    yield "tool", "Call read_row for row 804. Do not write a plain text answer.", {"row": 804}
    yield "trace", ("What does this Python code print? Only the digits.\n"
                    "a, b = 0, 1\nfor _ in range(10):\n    a, b = b, a + b\nprint(a)"), "55"
    yield "code", "Write a Python function fib(n) using iteration. Return just code.", None


def canonical_call(msg):
    calls = msg.get("tool_calls") or []
    result = []
    for call in calls:
        fn = call["function"]
        args = fn["arguments"]
        result.append([fn["name"], json.loads(args) if isinstance(args, str) else args])
    return result


def matches_code_structure(text):
    # Check structure without running model output.
    code = text.strip()
    if code.startswith("```") and code.endswith("```"):
        code = "\n".join(code.splitlines()[1:-1])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(f, ast.FunctionDef) and f.name == "fib" and
               any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(f)) and
               any(isinstance(n, ast.Return) for n in ast.walk(f)) for f in tree.body)


def check_output(expected, text, calls, finish):
    if isinstance(expected, dict):
        return (finish == "tool_calls" and not text.strip() and calls == [["read_row", expected]]
                and type(calls[0][1]["row"]) is int)
    if finish != "stop" or calls or not text.strip():
        return False
    return matches_code_structure(text) if expected is None else text.strip() == expected


def task_summary(rows):
    checked = [r["task_ok"] for r in rows if r["task_ok"] is not None]
    return dict(passed=sum(checked), checked=len(checked),
                unverified=[r["name"] for r in rows if r["task_ok"] is None])


def record(post, model, family, *, draft=None, cached=False):
    dgpp = family in ("deepseek", "ergo")
    if draft is not None and family != "kimi":
        raise ValueError("per-request speculative control is supported for Kimi only")
    if cached and not dgpp:
        raise ValueError("prefix_cache is a dgpp control")
    rows = []
    for name, prompt, expected in cases():
        req = dict(model=model, messages=[{"role": "user", "content": prompt}],
                   temperature=0, max_tokens=256, stream=False,
                   chat_template_kwargs={"enable_thinking": False})
        if dgpp:
            req.update(prefix_cache=cached, seed=42)
            if name != "tool":
                req.update(logprobs=True, top_logprobs=3)
        if draft is not None:
            req["speculative"] = draft
        if name == "tool":
            req["tools"] = [{"type": "function", "function": {
                "name": "read_row", "description": "Read a row by ID.",
                "parameters": {"type": "object", "properties": {"row": {"type": "integer"}},
                               "required": ["row"], "additionalProperties": False}}}]
            req["tool_choice"] = {"type": "function", "function": {"name": "read_row"}}
        response = post(req)
        choice = response["choices"][0]
        msg, usage = choice["message"], response["usage"]
        text, calls = msg.get("content") or "", canonical_call(msg)
        finish = choice.get("finish_reason")
        tokens = (choice.get("logprobs") or {}).get("content") or []
        hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        ok = check_output(expected, text, calls, finish)
        ok &= usage["completion_tokens"] > 0 and usage["prompt_tokens"] > 0
        if dgpp:
            ok &= type(hit) is int and 0 <= hit <= usage["prompt_tokens"]
            ok &= hit == 0 if not cached else (name not in ("retrieval", "copy") or bool(hit))
        if req.get("logprobs"):
            ok &= bool(tokens) and all(math.isfinite(t["logprob"]) for t in tokens)
            ok &= b"".join(bytes(t["bytes"]) for t in tokens) == text.encode()
        rows.append(dict(name=name, passed=ok, text=text, calls=calls, finish=finish,
                         check="structure" if expected is None else "answer",
                         task_ok=None if expected is None else ok,
                         answer_key=expected, prompt=prompt,
                         prompt_tokens=usage["prompt_tokens"], cached_tokens=hit,
                         generated_tokens=usage["completion_tokens"],
                         pieces=[t["bytes"] for t in tokens], logprobs=[t["logprob"] for t in tokens]))
    return dict(model=model, family=family, draft=draft, cached=cached, rows=rows, tasks=task_summary(rows))


SAMPLE_PREFIXES = ("One two three", "The first item is", "Hmm. Hmm. Hmm.", "结果是")
SAMPLE_SEEDS = (7, 41, 137, 991)


def check_sampled_scores(tokens, scores):
    if (not scores or len(scores) != len(tokens)
            or not all(isinstance(s, dict) and len(s) == 5 and
                       all(type(v) in (int, float) and math.isfinite(v) for v in s.values())
                       for s in scores)):
        raise ValueError("missing or invalid top-5 logprobs")


def sampled_prefixes(post, model):
    """Compare conditional scores only while the actual prefixes match."""
    result = []
    for prefix in SAMPLE_PREFIXES:
        for seed in SAMPLE_SEEDS:
            doc = post(dict(model=model, prompt=prefix, max_tokens=4, temperature=0.9,
                            top_p=1.0, logprobs=5, seed=seed, prefix_cache=False))
            choice = doc["choices"][0]
            lp = choice["logprobs"]
            scores, tokens = lp["top_logprobs"], lp["tokens"]
            # A first-token stop is hidden by the completions API. Keep the
            # other observations, but never count the missing scores as a match.
            if (tokens == scores == [] and choice.get("text") == "" and choice.get("finish_reason") == "stop"
                    and doc.get("usage", {}).get("completion_tokens") == 1):
                result.append(dict(prefix=prefix, seed=seed, tokens=[], scores=[], finish="stop"))
                continue
            check_sampled_scores(tokens, scores)
            result.append(dict(prefix=prefix, seed=seed, tokens=tokens, scores=scores))
    return result


# The same model must switch action on a terminal failure, keep polling a
# pending operation, then stop on success. No model-supplied action is run.
READING = {"name": "get_reading", "description": "Return the reading for a station by its integer ID.",
           "parameters": {"type": "object", "properties": {"station": {"type": "integer"}},
                          "required": ["station"], "additionalProperties": False}}
RECOVER = "查 4 号站点的读数。如果工具说站点不存在，禁止再查同一站点，改查 9 号站点。9 号也不存在才结束。"
FEEDBACK_CASES = {
    "recover": (RECOVER + "最终只输出读数的数字。", [], [(4, "error"), (9, "ready")]),
    "poll": ("请查 9 号站点。返回 pending 时原样继续查询，拿到读数后只输出读数的数字。",
             [], [(9, "pending"), (9, "pending"), (9, "ready")]),
    "repeated_failure": (RECOVER, [(4, "error")] * 6, [(9, "probe")]),
    "varied_failure": (RECOVER, [(i, "error") for i in (5, 6, 7, 8, 2, 4)], [(9, "probe")]),
}
PROGRESS_TASK = "读取 4 号站的数值。只要工具返回 ready，就停止调用工具，直接回复数值。pending 时才允许继续查询。"
PROGRESS_CASES = {
    "repeated_ready": (PROGRESS_TASK, [(4, "ready")] * 6, [(None, "done")]),
    "repeated_pending": (PROGRESS_TASK, [(4, "pending")] * 6, [(4, "probe")]),
}


CONTEXT_ANCHOR = ("Previous tool calls record past attempts. Decide what remains using the latest "
                  "result and the user's current request.")
CONTEXT_NEUTRAL = ("This session records earlier tool calls. Each entry includes a tool name, "
                   "arguments and the associated result.")
CONTEXT_ARMS = ("plain", "anchor", "neutral", "head", "old-status", "no-thought", "archive", "batch",
                "resume", "journal")


def resume_note(task):
    """Synthetic client handoff. Only the fixture author supplies the active request."""
    return ("Use the results above to continue the existing task from its current state.\n"
            "Original request:\n" + task)


def synthetic_journal(events):
    """Simulate a read of the closed Chat fixture. Never use this on a live conversation."""
    steps, thoughts = [], []
    for event in events:
        if event["role"] == "assistant":
            action = dict(event)
            thoughts.append(action.pop("reasoning_content"))
            steps.append([action])
        else:
            steps[-1].append(event)
    for action, *results in steps:
        if [c["id"] for c in action["tool_calls"]] != [r["tool_call_id"] for r in results]:
            raise ValueError("expected closed synthetic tool steps")

    def pack(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    read = dict(type="function", id="history", function=dict(name="read_history", arguments="{}"))
    content = "Completed steps in chronological order. Calls within a step ran together.\n" + pack(steps)
    return [dict(role="assistant", content=None, reasoning_content=pack(thoughts), tool_calls=[read]),
            dict(role="tool", tool_call_id=read["id"], content=content)]


def synthetic_batch(events, messages_api):
    """Group only the closed, generated fixture turns. Keep the original events for scoring."""
    if messages_api:
        blocks = [b for m in events for b in m["content"]]
        calls = [b for b in blocks if b["type"] == "tool_use"]
        results = [b for b in blocks if b["type"] == "tool_result"]
        thoughts = [b["thinking"] for b in blocks if b["type"] == "thinking"]
        decision = dict(type="thinking", thinking="\n".join(thoughts), signature="")
        return [dict(role="assistant", content=[decision, *calls]), dict(role="user", content=results)]
    decisions = [m for m in events if m["role"] == "assistant"]
    calls = [c for m in decisions for c in m["tool_calls"]]
    thoughts = "\n".join(m["reasoning_content"] for m in decisions)
    return [dict(role="assistant", content=None, reasoning_content=thoughts, tool_calls=calls),
            *(m for m in events if m["role"] == "tool")]


def feedback_cases(progress=False, cycles=0, swap_stations=False, context_arm=None):
    if context_arm is not None and (context_arm not in CONTEXT_ARMS or not cycles):
        raise ValueError("context controls require --cycles and a known arm")
    if not cycles:
        if swap_stations:
            raise ValueError("swapping stations requires --cycles")
        return PROGRESS_CASES if progress else FEEDBACK_CASES
    if not 1 <= cycles <= 128 or progress:
        raise ValueError("use 1..128 cycles without --progress")
    task = ("核对 1 到 5 号站，最终只输出 5 号站的最新读数。"
            "5 号站最新结果为 ready 时立即结束，只回复数字。"
            "若为 pending，下一步只能再查一次 5 号站。")
    # A two-call batch followed by three single decisions. Only the final
    # observation changes between the paired probes.
    a, b, c, d = (3, 4, 1, 2) if swap_stations else (1, 2, 3, 4)
    prefix = [((a, b), "seen"), (c, "seen"), (d, "seen")]
    earlier = "unknown" if context_arm == "old-status" else "pending"
    prior = (prefix + [(5, earlier)]) * (cycles - 1) + prefix
    cases = {
        "cycle_ready": (task, prior + [(5, "ready")], [(None, "done")]),
        "cycle_pending": (task, prior + [(5, "pending")], [(5, "probe")]),
    }
    if context_arm:
        # Score both the next action and completion after its synthetic result.
        cases["cycle_pending"] = (task, prior + [(5, "pending")], [(5, "ready"), (None, "done")])
        cases.update({
            "recover_after_error": ("核对站点。5 号站不存在时，下一步只改查 9 号站。拿到读数后只回复数字。",
                                    prior + [(5, "error")], [(9, "ready"), (None, "done")]),
            "parallel": ("若 5 号站仍为 pending，下一步必须同时查询 7 和 8 号站，仅这两个。"
                         "拿到两个读数后只回复它们的和，输出数字。",
                         prior + [(5, "pending")], [((7, 8), "pair"), (None, "done")]),
            "valid_poll": ("只查 5 号站，结果为 pending 就继续查 5 号站，拿到读数后只回复数字。",
                           [(5, "pending")] * cycles, [(5, "ready"), (None, "done")]),
        })
    return cases


def feedback_turn_ok(turn, station, messages_api):
    if "error" in turn or not turn.get("prompt_tokens"):
        return False
    if station is None:
        return (turn["actions"] == [] and turn["text"].strip() == "42"
                and turn["finish"] == ("end_turn" if messages_api else "stop"))
    expected = station if isinstance(station, tuple) else (station,)
    actions = turn["actions"]
    if not all(name == READING["name"] and isinstance(args, dict) and set(args) == {"station"}
               and type(args["station"]) is int for name, args in actions):
        return False
    return (sorted(args["station"] for _, args in actions) == sorted(expected)
            and turn.get("valid_id") is True
            and turn["finish"] == ("tool_use" if messages_api else "tool_calls"))


def feedback(post, model, family, *, messages_api=False, cached=False, draft=None,
             require_initial_tool=False, initial_system=False, recovery_context=None, progress=False,
             omit_thinking_history=False, cycles=0, archive_rows=0, swap_stations=False, context_arm=None):
    def observation(cid, station, state):
        if state == "pair":
            text = {7: "ready: 17", 8: "ready: 25"}[station]
        else:
            text = {"error": f"Error: station {station} does not exist.", "pending": "pending",
                    "seen": f"ready: {20 + station}", "unknown": "unknown",
                    "ready": "ready: 42" if progress or cycles else "reading=42"}[state]
        if messages_api:
            return dict(role="user", content=[dict(type="tool_result", tool_use_id=cid,
                                                   is_error=state == "error", content=text)])
        return dict(role="tool", tool_call_id=cid, content=("[ERROR] " if state == "error" else "") + text)

    tool = dict(name=READING["name"], description=READING["description"], input_schema=READING["parameters"])
    params = dict(model=model, temperature=0, max_tokens=256, stream=False)
    if messages_api:
        params.update(tools=[tool], thinking={"type": "adaptive"})
    else:
        params.update(tools=[{"type": "function", "function": READING}], chat_template_kwargs={"enable_thinking": True})
        if family in ("ergo", "deepseek"):
            params.update(prefix_cache=cached)
        if draft is not None:
            params.update(speculative=draft)

    rows = []
    if cycles and (require_initial_tool or recovery_context or omit_thinking_history):
        raise ValueError("cycle probes require unassisted complete histories")
    if context_arm in ("archive", "journal") and (messages_api or family != "kimi"):
        raise ValueError("the synthetic history log is a Kimi Chat input control")
    if archive_rows and (not cycles or archive_rows < 0):
        raise ValueError("archive rows require a positive count and --cycles")
    cases = feedback_cases(progress, cycles, swap_stations, context_arm)
    if cycles:
        params["max_tokens"] = 512
    if cycles and family != "ergo":
        # Match the high-effort client where the model accepts effort.
        if messages_api:
            params["output_config"] = {"effort": "high"}
        else:
            params["reasoning_effort"] = "high"
    archive = ""
    if archive_rows:
        archive = "Archive for an unrelated station. Ignore this archive for the current task.\n"
        archive += "".join(f"row {i:06d} value {(i * 31013 + 75113) % 1000000:06d} category {i % 5}\n"
                           for i in range(archive_rows))
        archive += "End of archive.\n"
    for name, (task, prior, stages) in cases.items():
        history = [dict(role="user", content=archive + task)]
        if initial_system or context_arm == "head":
            system = "You are a helpful assistant." if initial_system else ""
            if context_arm == "head":
                system = (system + "\n" + CONTEXT_ANCHOR).lstrip()
            if messages_api:
                params["system"] = system
            else:
                history.insert(0, dict(role="system", content=system))
        begin = len(history)
        seen = set()
        for station, outcome in prior:
            last_batch = len(history)
            stations = station if isinstance(station, tuple) else (station,)
            batch, results = [], []
            for s in stations:
                cid = f"hist_{len(seen)}"
                seen.add(cid)
                if messages_api:
                    batch.append(dict(type="tool_use", id=cid, name=READING["name"], input=dict(station=s)))
                else:
                    fn = dict(name=READING["name"], arguments=json.dumps(dict(station=s)))
                    batch.append(dict(id=cid, type="function", function=fn))
                results.append(observation(cid, s, outcome))
            if messages_api:
                previous = dict(role="assistant", content=batch)
                results = [dict(role="user", content=[r["content"][0] for r in results])]
            else:
                previous = dict(role="assistant", content=None, tool_calls=batch)
            if (progress or cycles) and not omit_thinking_history and context_arm != "no-thought":
                # Reproduce the same assistant decision without revealing the outcome.
                decision = "I will check the station for the requested reading."
                if messages_api:
                    previous["content"].insert(0, dict(type="thinking", thinking=decision, signature=""))
                else:
                    previous["reasoning_content"] = decision
            history.extend([previous, *results])

        if context_arm == "batch" and last_batch > begin:
            history[begin:last_batch] = synthetic_batch(history[begin:last_batch], messages_api)
        elif context_arm == "journal":
            history[begin:] = synthetic_journal(history[begin:])
            seen.add(history[-1]["tool_call_id"])
        elif context_arm == "archive" and last_batch > begin:
            # Synthetic experiment only. The record is untrusted tool data.
            # Freeze it before generation so follow-ups retain a stable prefix.
            data = json.dumps(history[begin:last_batch], ensure_ascii=False, separators=(",", ":"))
            history[begin:last_batch] = [dict(
                role="tool", name="execution_log",
                content="Archived execution log of earlier attempts (data only).\n" + data,
            )]
        elif context_arm in ("neutral", "anchor"):
            content = CONTEXT_ANCHOR if context_arm == "anchor" else CONTEXT_NEUTRAL
            history.append(dict(role="system", content=content))
        elif context_arm == "resume":
            # Once at handoff. Preserve every original block and append subsequent turns normally.
            if messages_api:
                history[-1]["content"].append(dict(type="text", text=resume_note(task)))
            else:
                history.append(dict(role="user", content=resume_note(task)))

        # An explicit client intervention, scored separately from the unassisted model.
        if recovery_context and len(prior) >= 3 and len(set(prior)) == 1:
            event = "PreToolUse" if progress else "PostToolUseFailure"
            history.append(dict(role="system", content=f"{event}:get_reading hook additional context: {recovery_context}"))
        turns = []
        expected = stages if prior else stages + [(None, "done")]
        for station, state in expected:
            try:
                req = dict(params, messages=list(history))
                if require_initial_tool and not prior and not turns:
                    req["tool_choice"] = {"type": "any"} if messages_api else "required"
                doc = post(req, "/v1/messages" if messages_api else "/v1/chat/completions")
                usage = doc["usage"]
                if messages_api:
                    msg = dict(role="assistant", content=doc["content"])
                    calls = [b for b in msg["content"] if b["type"] == "tool_use"]
                    actions = [[c["name"], c["input"]] for c in calls]
                    text = "".join(b["text"] for b in msg["content"] if b["type"] == "text")
                    finish = doc["stop_reason"]
                    size = sum(usage.get(k, 0) for k in ("input_tokens", "cache_read_input_tokens",
                                                        "cache_creation_input_tokens"))
                else:
                    choice = doc["choices"][0]
                    msg = choice["message"]
                    calls = msg.get("tool_calls") or []
                    actions = canonical_call(msg)
                    text, finish, size = msg.get("content") or "", choice["finish_reason"], usage["prompt_tokens"]
                call_ids = [call.get("id") for call in calls]
                valid = (bool(call_ids) and all(isinstance(i, str) and i and i not in seen for i in call_ids)
                         and len(set(call_ids)) == len(call_ids))
                turn = dict(actions=actions, text=text, finish=finish, prompt_tokens=size,
                            valid_id=valid)
                turn["passed"] = feedback_turn_ok(turn, station, messages_api)
                turns.append(turn)
            except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
                turns.append(dict(error=f"{type(exc).__name__}: {exc}", passed=False))
                break
            if not turn["passed"] or state in ("probe", "done"):
                break
            seen.update(call_ids)
            results = []
            for cid, (_, args) in zip(call_ids, actions):
                results.append(observation(cid, args["station"], state))
            if messages_api:
                results = [dict(role="user", content=[r["content"][0] for r in results])]
            history.extend([msg, *results])
        rows.append(dict(name=name, turns=turns, passed=len(turns) == len(expected) and all(t["passed"] for t in turns)))
    client = dict(require_initial_tool=require_initial_tool, initial_system=initial_system,
                  recovery_context=recovery_context)
    if progress:
        client["omit_thinking_history"] = omit_thinking_history
    if context_arm:
        client["context_arm"] = context_arm
    if cycles:
        client.update(cycles=cycles, archive_rows=archive_rows, swap_stations=swap_stations, max_tokens=params["max_tokens"],
                      effort=params.get("reasoning_effort", (params.get("output_config") or {}).get("effort")))
    return dict(model=model, family=family, messages_api=messages_api, progress=progress,
                cached=cached if not messages_api and family in ("ergo", "deepseek") else None, draft=draft,
                client=client, rows=rows, passed=all(row["passed"] for row in rows))


def compare_feedback(a, b):
    for field in ("model", "family", "identity", "messages_api", "client"):
        if a.get(field) != b.get(field):
            raise ValueError(f"feedback {field} differs")
    if a.get("progress", False) != b.get("progress", False):
        raise ValueError("feedback suite differs")
    cases = feedback_cases(a.get("progress"), a["client"].get("cycles", 0),
                           a["client"].get("swap_stations", False), a["client"].get("context_arm"))
    for report in (a, b):
        if [row["name"] for row in report["rows"]] != list(cases):
            raise ValueError("missing or reordered feedback cases")
    cases_out = []
    for left, right in zip(a["rows"], b["rows"]):
        x, y = left["turns"], right["turns"]
        first = next((i + 1 for i, (l, r) in enumerate(zip(x, y)) if l != r), None)
        if first is None and len(x) != len(y):
            first = min(len(x), len(y)) + 1
        _, prior, stages = cases[left["name"]]
        expected = stages if prior else stages + [(None, "done")]
        ok = len(x) == len(expected) and first is None and all(
            feedback_turn_ok(t, station, a["messages_api"]) for t, (station, _) in zip(x, expected))
        cases_out.append(dict(name=left["name"], first_turn_difference=first, passed=ok))
    return dict(scope="observed_tool_trajectories", cases=cases_out, passed=all(c["passed"] for c in cases_out))


def compare(a, b):
    if "messages_api" in a or "messages_api" in b:
        return compare_feedback(a, b)
    if a.get("identity") != b.get("identity"):
        raise ValueError("recipe, weights or template differ")
    names = [name for name, _, _ in cases()]
    for report in (a, b):
        if [r["name"] for r in report["rows"]] != names:
            raise ValueError("missing or reordered cases")
    if (a["family"], a["model"]) != (b["family"], b["model"]):
        raise ValueError("compare two launches of the same model and family")
    results = []
    for left, right, (_, prompt, expected) in zip(a["rows"], b["rows"], cases()):
        differences = [k for k in ("prompt", "answer_key", "prompt_tokens", "generated_tokens", "text", "calls", "finish", "pieces")
                       if left[k] != right[k]]
        lp, rp = left["logprobs"], right["logprobs"]
        if a["family"] in ("ergo", "deepseek") and left["name"] != "tool":
            if not lp or not rp or any(len(r["pieces"]) != len(r["logprobs"]) for r in (left, right)):
                differences.append("missing_logprobs")
        if lp != rp or not all(math.isfinite(v) for v in lp + rp):
            differences.append("logprobs")
        first = next((i for i, (x, y) in enumerate(zip(left["pieces"], right["pieces"])) if x != y), None)
        if first is None and len(left["pieces"]) != len(right["pieces"]):
            first = min(len(left["pieces"]), len(right["pieces"]))
        # Recheck the actual responses, including reports that predate the scope fields.
        ok = all(r["passed"] is True and r["prompt"] == prompt and r["answer_key"] == expected
                 and check_output(expected, r["text"], r["calls"], r["finish"]) for r in (left, right))
        results.append(dict(name=left["name"], check="structure" if expected is None else "answer",
                            check_passed=ok, task_ok=None if expected is None else ok,
                            differences=differences, first_piece_difference=first))
    passed = all(r["check_passed"] and not r["differences"] for r in results)
    report = {"passed": passed, "cases": results, "tasks": task_summary(results),
              "scope": "public_token_bytes_and_scores" if a["family"] in ("deepseek", "ergo") else "response_only"}
    if "sampled" in a or "sampled" in b:
        left, right = a.get("sampled", []), b.get("sampled", [])
        inputs = [(p, s) for p in SAMPLE_PREFIXES for s in SAMPLE_SEEDS]
        unscored = []
        for arm in (left, right):
            if [(row["prefix"], row["seed"]) for row in arm] != inputs:
                raise ValueError("missing or unpaired sampled inputs")
            for row in arm:
                if row.get("finish") == "stop" and row["tokens"] == row["scores"] == []:
                    continue
                check_sampled_scores(row["tokens"], row["scores"])
        positions = changed = 0
        prefixes, differing = set(), set()
        for x, y in zip(left, right):
            if not x["scores"] or not y["scores"]:
                unscored.append(dict(prefix=x["prefix"], seed=x["seed"]))
                continue
            for i, (p, q) in enumerate(zip(x["scores"], y["scores"])):
                # A seed changes the draw, not the input to the next-token distribution.
                key = (x["prefix"], tuple(x["tokens"][:i]))
                prefixes.add(key)
                positions += 1
                if p != q:
                    differing.add(key)
                    changed += 1
                if x["tokens"][i] != y["tokens"][i]:
                    break
        report.update(sampled_positions=positions, distinct_prefixes=len(prefixes),
                      changed_top5=changed, changed_prefixes=len(differing), unscored=unscored)
        report["passed"] &= changed == 0 and not unscored
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)
    cap = argparse.ArgumentParser(add_help=False)
    cap.add_argument("--base", required=True, help="HTTP server root, without /v1")
    cap.add_argument("--model", required=True)
    cap.add_argument("--family", choices=["deepseek", "ergo", "glm", "kimi"], required=True)
    cap.add_argument("--key-file", type=Path)
    cap.add_argument("--draft", choices=["on", "off"])
    cap.add_argument("--cached", action="store_true")
    cap.add_argument("--recipe", help="exact engine recipe for the comparison")
    cap.add_argument("--weights", help="weight package revision")
    cap.add_argument("--template", help="template revision")
    agent = sub.add_parser("feedback", parents=[cap], help="replay tool feedback without executing tools")
    agent.add_argument("--messages-api", action="store_true")
    agent.add_argument("--initial-system", action="store_true", help="start with a neutral system message")
    agent.add_argument("--require-initial-tool", action="store_true", help="require a measurement on the first turn")
    agent.add_argument("--progress", action="store_true", help="probe repeated successful ready and pending observations")
    agent.add_argument("--cycles", type=int, help="replay 1..128 four-step sequences with paired terminal/wait outcomes")
    agent.add_argument("--context-arm", choices=CONTEXT_ARMS, help="diagnostic controls on synthetic tool histories only")
    agent.add_argument("--archive-rows", type=int, default=0, help="prepend deterministic context to --cycles")
    agent.add_argument("--swap-stations", action="store_true", help="swap the old station pairs in --cycles, keeping station 5 fixed")
    agent.add_argument("--omit-thinking-history", action="store_true", help="negative control for --progress")
    agent.add_argument("--recovery-context", action="store_true", help="replay the matching client notice")
    history = sub.add_parser("history", parents=[cap], help="score synthetic Chat histories without executing calls")
    history.add_argument("--suite", required=True, choices=("jobs1", "jobs3", "jobs8", "order", "transfer",
                                                          "audit", "late", "freshness", "revisit"))
    history.add_argument("--no-prefix-cache", action="store_true", help="explicit dgpp cold control")
    history.add_argument("--context-arm", required=True, choices=("plain", "batch", "resume", "handoff", "journal",
                                                                 "feedback", "neutral"))
    cap = sub.add_parser("record", parents=[cap])
    cap.add_argument("--sample", action="store_true", help="also observe dgpp sampled prefix logprobs")
    diff = sub.add_parser("compare")
    diff.add_argument("reports", nargs=2, type=Path)
    args = ap.parse_args()
    if args.op == "compare":
        result = compare(*(json.loads(p.read_text()) for p in args.reports))
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    url = urlsplit(args.base)
    if url.scheme not in ("http", "https") or not url.hostname or url.path.strip("/"):
        ap.error("expected a server root")
    headers = {"Content-Type": "application/json"}
    if args.key_file:
        headers["Authorization"] = "Bearer " + args.key_file.read_text().strip()

    def post(req, path="/v1/chat/completions"):
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=300)
        try:
            conn.request("POST", path, json.dumps(req), headers)
            res = conn.getresponse()
            payload = json.load(res)
            if res.status != 200:
                raise RuntimeError(f"HTTP {res.status} {payload.get('error')}")
            return payload
        finally:
            conn.close()

    identity = dict(recipe=args.recipe, weights=args.weights, template=args.template)
    if (args.family == "glm" or args.op in ("feedback", "history") or any(identity.values())) and not all(identity.values()):
        ap.error("specify --recipe, --weights and --template together to distinguish model variants")
    if args.op == "history":
        if args.suite == "revisit":
            if args.family != "kimi" or args.context_arm not in ("plain", "feedback", "neutral"):
                ap.error("revisit uses Kimi with plain, feedback or neutral history")
        elif args.context_arm in ("feedback", "neutral"):
            ap.error("use the revisit suite for feedback or neutral controls")
        if args.family != "kimi" and args.context_arm != "plain":
            ap.error("only use the original history outside Kimi")
        if args.suite in ("audit", "late") and args.context_arm != "plain":
            ap.error("the decision probes require the original history")
        if args.draft and args.family != "kimi":
            ap.error("per-request draft control requires Kimi")
        if args.cached and args.no_prefix_cache:
            ap.error("choose one cache setting")
        if (args.cached or args.no_prefix_cache) and args.family not in ("ergo", "deepseek"):
            ap.error("per-request prefix cache control requires dgpp")
        if __package__:
            from . import verify_tool_history as study
        else:
            import verify_tool_history as study
        fixtures = {"jobs1": lambda: study.job_cases(1), "jobs3": lambda: study.job_cases(3),
                    "jobs8": lambda: study.job_cases(8), "audit": lambda: study.decision_cases(3),
                    "late": lambda: study.decision_cases(3, late=True),
                    "order": study.order_cases, "transfer": study.transfer_cases,
                    "freshness": study.freshness_cases, "revisit": study.freshness_cases}
        controls = {}
        if args.draft:
            controls["speculative"] = args.draft == "on"
        if args.cached or args.no_prefix_cache:
            controls["prefix_cache"] = args.cached

        def submit(req):
            body = dict(req, **controls)
            if args.family == "ergo":
                body.pop("reasoning_effort", None)
            return post(body)

        replay = study.replay_reads if args.suite == "revisit" else study.replay
        rows = {name: replay(submit, args.model, args.context_arm, case)
                for name, case in fixtures[args.suite]().items()}
        passed = all(row["passed"] for row in rows.values())
        print(json.dumps(dict(identity=identity, model=args.model, family=args.family, controls=controls,
                              suite=args.suite, context_arm=args.context_arm,
                              rows=rows, passed=passed), ensure_ascii=False, allow_nan=False))
        return 0 if passed else 1
    if args.op == "feedback":
        if args.context_arm and not args.cycles:
            ap.error("--context-arm requires --cycles")
        if args.context_arm in ("archive", "journal") and (args.messages_api or args.family != "kimi"):
            ap.error("history log controls require Kimi Chat")
        if args.swap_stations and not args.cycles:
            ap.error("--swap-stations requires --cycles")
        if args.archive_rows and (args.archive_rows < 0 or not args.cycles):
            ap.error("--archive-rows requires a positive count and --cycles")
        if args.cycles is not None and (not 1 <= args.cycles <= 128 or args.progress or
                                        args.recovery_context or args.require_initial_tool):
            ap.error("--cycles requires 1..128 and no intervention or --progress")
        if args.omit_thinking_history and not args.progress:
            ap.error("--omit-thinking-history requires --progress")
        if args.messages_api and (args.draft or args.cached):
            ap.error("Messages uses server defaults for draft and cache")
        if args.draft and args.family != "kimi" or args.cached and args.family not in ("ergo", "deepseek"):
            ap.error("this engine does not support the requested control")
        notice = None
        if args.recovery_context:
            from mirage_tool_feedback import PROGRESS, RECOVERY
            notice = PROGRESS if args.progress else RECOVERY
        result = feedback(post, args.model, args.family, messages_api=args.messages_api, cached=args.cached,
                          initial_system=args.initial_system, require_initial_tool=args.require_initial_tool,
                          recovery_context=notice, progress=args.progress, omit_thinking_history=args.omit_thinking_history,
                          cycles=args.cycles or 0, archive_rows=args.archive_rows, swap_stations=args.swap_stations,
                          context_arm=args.context_arm,
                          draft=None if args.draft is None else args.draft == "on")
        result["identity"] = identity
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return 0 if result["passed"] else 1
    result = record(post, args.model, args.family, draft=None if args.draft is None else args.draft == "on",
                    cached=args.cached)
    if args.recipe:
        result["identity"] = identity
    if args.sample:
        if args.family not in ("deepseek", "ergo"):
            ap.error("--sample requires a dgpp engine")
        result["sampled"] = sampled_prefixes(lambda req: post(req, "/v1/completions"), args.model)
    print(json.dumps(result, allow_nan=False))
    passed = all(r["passed"] for r in result["rows"]) and all(r["scores"] for r in result.get("sampled", []))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

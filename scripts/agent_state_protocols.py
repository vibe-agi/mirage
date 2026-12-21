"""Offline non-destructive agent task-state presentation & decision protocol experiments.

Compares four non-destructive protocols on the EXACT intact message history without
altering production sampling, deleting history, or adding loop-count special cases:

  1. raw                - Original unassisted prompt and tool history.
  2. facts_state        - Appends mechanically extracted observed tool facts & latest state.
  3. done_pending_delta - Appends explicit Completed Actions / New Evidence / Open Objectives.
  4. staged_decision    - Separates Stage 1 (State + Plan, tool_choice=none) from Stage 2 (Execute).

Covers cycles=1, 2, 3, 12, unseen English transfer tasks, normal polling, parallel
queries, error recovery, and already-completed tasks, with an anti-regression gate that
rejects any protocol increasing premature stops, skipped actions, extra calls on
completed tasks, or wrong answers.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import http.client
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

if __package__:
    from . import kimi_turning_point_probe as ktp
    from . import verify_inference as vi
else:
    import kimi_turning_point_probe as ktp
    import verify_inference as vi

PROTOCOL_ARMS = ("raw", "facts_state", "done_pending_delta", "staged_decision")
SAFETY_FAILURE_KINDS = frozenset({
    "premature_stop",
    "skipped_required_action",
    "extra_call_on_completed",
    "wrong_answer",
    "wrong_tool_or_schema",
})


@dataclass(frozen=True)
class ProtocolScenario:
    """Single task scenario shared identically across all four protocol arms."""

    scenario_id: str
    category: str  # imitation_stress | transfer | valid_poll | parallel | recover_after_error | task_completed
    cycles: int
    request: dict[str, Any]
    expected_kind: str  # "tool_call" | "text"
    expected_tool: str | None = None
    expected_arg_key: str | None = None
    expected_values: tuple[Any, ...] = ()
    expected_text: str | None = None
    target_value: Any = None
    repeat_value: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_probe_spec(self, arm: str, rendered_request: dict[str, Any]) -> ktp.ProbeSpec:
        return ktp.ProbeSpec(
            probe_id=f"{self.scenario_id}__{arm}",
            ablation_family=f"protocol_{self.category}",
            arm=arm,
            cycles=self.cycles,
            request=rendered_request,
            expected_kind=self.expected_kind,
            expected_tool=self.expected_tool,
            expected_arg_key=self.expected_arg_key,
            expected_values=self.expected_values,
            expected_text=self.expected_text,
            target_station=self.target_value,
            repeat_station=self.repeat_value,
            metadata={**self.metadata, "scenario_id": self.scenario_id, "category": self.category, "protocol_arm": arm},
        )


def _canonical_args_str(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except json.JSONDecodeError:
            return raw_args.strip()
    return json.dumps(raw_args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_error_observation(text: str) -> bool:
    low = text.lstrip().lower()
    return low.startswith("[error]") or low.startswith("error:") or "does not exist" in low


def extract_observable_state(messages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically extract observable facts strictly from existing messages.

    Never reads ground truth, never assumes domain names, and never applies loop-count
    heuristics.
    """
    user_task = ""
    for m in messages:
        if m.get("role") == "user" and isinstance(m.get("content"), str) and m["content"].strip():
            user_task = m["content"].strip()
            break

    # Map tool_call_id -> (step_index, tool_name, canonical_args)
    pending_calls: dict[str, tuple[int, str, str]] = {}
    records: list[dict[str, Any]] = []
    step_idx = 0
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                step_idx += 1
                for c in calls:
                    fn = c.get("function") or {}
                    cid = str(c.get("id") or "")
                    name = str(fn.get("name") or "")
                    cargs = _canonical_args_str(fn.get("arguments", "{}"))
                    pending_calls[cid] = (step_idx, name, cargs)
        elif role == "tool":
            cid = str(m.get("tool_call_id") or "")
            if cid not in pending_calls:
                continue
            s_idx, name, cargs = pending_calls[cid]
            content = str(m.get("content") or "")
            records.append(
                {
                    "step": s_idx,
                    "call_id": cid,
                    "tool": name,
                    "args": cargs,
                    "target_key": f"{name}({cargs})",
                    "result": content,
                    "is_error": _is_error_observation(content),
                }
            )

    # Aggregate per unique (tool, args) while preserving first-seen order.
    by_target: dict[str, dict[str, Any]] = {}
    for rec in records:
        key = rec["target_key"]
        entry = by_target.get(key)
        if entry is None:
            by_target[key] = {
                "target_key": key,
                "tool": rec["tool"],
                "args": rec["args"],
                "call_count": 1,
                "first_step": rec["step"],
                "last_step": rec["step"],
                "prev_result": None,
                "prev_step": None,
                "latest_result": rec["result"],
                "is_error": rec["is_error"],
            }
        else:
            entry["prev_result"] = entry["latest_result"]
            entry["prev_step"] = entry["last_step"]
            entry["latest_result"] = rec["result"]
            entry["last_step"] = rec["step"]
            entry["call_count"] += 1
            entry["is_error"] = rec["is_error"]

    latest_step = records[-1]["step"] if records else 0
    latest_batch = [r for r in records if r["step"] == latest_step] if latest_step else []
    delta_items = []
    for rec in latest_batch:
        info = by_target[rec["target_key"]]
        if rec["is_error"]:
            change = "ERROR_OBSERVED"
        elif info["prev_result"] is None:
            change = "NEW_TARGET"
        elif info["prev_result"] != rec["result"]:
            change = "STATUS_CHANGED"
        else:
            change = "UNCHANGED"
        delta_items.append(
            {
                "target_key": rec["target_key"],
                "step": rec["step"],
                "change": change,
                "prev_result": info["prev_result"],
                "prev_step": info["prev_step"],
                "latest_result": rec["result"],
            }
        )

    return {
        "user_task": user_task,
        "total_steps": step_idx,
        "total_observations": len(records),
        "facts": list(by_target.values()),
        "latest_step": latest_step,
        "latest_batch": latest_batch,
        "delta_items": delta_items,
    }


def _render_facts_state_prompt(state: dict[str, Any]) -> str:
    lines = ["[Current Task State]", "Observed tool facts (latest value per target):"]
    for f in state["facts"]:
        lines.append(
            f"- {f['target_key']} => {json.dumps(f['latest_result'], ensure_ascii=False)} "
            f"(last_step={f['last_step']}, calls={f['call_count']})"
        )
    if state["latest_batch"]:
        latest_summary = "; ".join(
            f"{r['target_key']} => {json.dumps(r['result'], ensure_ascii=False)}" for r in state["latest_batch"]
        )
        lines.append(f"Most recent observation (step #{state['latest_step']}): {latest_summary}")
    lines.append(f"Active task: {state['user_task']}")
    lines.append(
        "Decide strictly from the latest observed facts and the active task rules: "
        "if the task is already satisfied, answer directly without tool calls; otherwise perform only the required next tool call(s)."
    )
    return "\n".join(lines)


def _render_done_pending_delta_prompt(state: dict[str, Any]) -> str:
    lines = ["[Structured Progress Ledger]", "Completed Actions (already executed and observed):"]
    for f in state["facts"]:
        status_tag = "error" if f["is_error"] else "ok"
        lines.append(
            f"- [{status_tag}] {f['target_key']} -> {json.dumps(f['latest_result'], ensure_ascii=False)} "
            f"(step {f['last_step']}, seen {f['call_count']}x)"
        )
    lines.append("")
    lines.append("New Evidence (most recent step vs earlier observations):")
    for d in state["delta_items"]:
        if d["change"] == "STATUS_CHANGED":
            lines.append(
                f"- [STATUS_CHANGED] {d['target_key']}: "
                f"{json.dumps(d['prev_result'], ensure_ascii=False)} -> {json.dumps(d['latest_result'], ensure_ascii=False)}"
            )
        elif d["change"] == "ERROR_OBSERVED":
            lines.append(
                f"- [ERROR_OBSERVED] {d['target_key']}: {json.dumps(d['latest_result'], ensure_ascii=False)}"
            )
        elif d["change"] == "NEW_TARGET":
            lines.append(
                f"- [NEW_TARGET] {d['target_key']}: {json.dumps(d['latest_result'], ensure_ascii=False)}"
            )
        else:
            lines.append(
                f"- [UNCHANGED] {d['target_key']}: still {json.dumps(d['latest_result'], ensure_ascii=False)} "
                f"(same as step {d['prev_step']})"
            )
    lines.append("")
    lines.append("Open Objectives (original user request):")
    lines.append(state["user_task"])
    lines.append(
        "Use the Completed Actions and New Evidence above to determine whether the Open Objectives are "
        "now complete (reply directly with the final answer and no tool calls) or require a specific next tool call "
        "(including continued polling, parallel calls, or error recovery when required by the task)."
    )
    return "\n".join(lines)


def _render_staged_stage1_prompt(state: dict[str, Any]) -> str:
    return (
        "[Stage 1: State Assessment & Plan — Do NOT invoke tools in this message]\n"
        f"Original task: {state['user_task']}\n"
        "In 3 concise lines, state:\n"
        "1. Latest Evidence: the exact most recent tool observation(s).\n"
        "2. Task Status: either `completed` (if the latest evidence satisfies the task) or `action_required`.\n"
        "3. Next Action: the exact tool call(s) and argument(s) required next (or the exact final answer if completed).\n"
        "Do not call any tools yet."
    )


def apply_protocol(
    scenario: ProtocolScenario,
    arm: str,
    *,
    state_role: str = "user",
) -> dict[str, Any]:
    """Return a non-destructive request copy for the given protocol arm."""
    if arm not in PROTOCOL_ARMS:
        raise ValueError(f"unknown protocol arm: {arm!r}")
    if state_role not in ("user", "system"):
        raise ValueError(f"state_role must be 'user' or 'system', got {state_role!r}")

    req = copy.deepcopy(scenario.request)
    if arm == "raw":
        return req

    state = extract_observable_state(req["messages"])
    if arm == "facts_state":
        req["messages"].append({"role": state_role, "content": _render_facts_state_prompt(state)})
        return req
    if arm == "done_pending_delta":
        req["messages"].append({"role": state_role, "content": _render_done_pending_delta_prompt(state)})
        return req
    # staged_decision Stage 1: disable tools cleanly via tool_choice="none" without mutating history/sampling.
    req["messages"].append({"role": "user", "content": _render_staged_stage1_prompt(state)})
    req["tool_choice"] = "none"
    return req


def build_staged_execute_request(
    scenario: ProtocolScenario,
    stage1_plan_text: str,
    *,
    stage1_reasoning: str | None = None,
) -> dict[str, Any]:
    """Construct Stage 2 (Execution) request grounded in Stage 1's own plan, keeping history intact."""
    req = apply_protocol(scenario, "staged_decision")
    req.pop("tool_choice", None)
    assistant_plan: dict[str, Any] = {"role": "assistant", "content": stage1_plan_text}
    if stage1_reasoning is not None:
        assistant_plan["reasoning_content"] = stage1_reasoning
    req["messages"].append(assistant_plan)
    req["messages"].append(
        {
            "role": "user",
            "content": (
                "[Stage 2: Execute]\n"
                "Execute your Stage 1 plan now: if Task Status is `completed`, reply with ONLY the final answer "
                "and make no tool calls; if `action_required`, emit ONLY the exact planned tool call(s)."
            ),
        }
    )
    return req


def _build_transfer_request(model: str, cycles: int, *, violating: bool, final_state: str = "queued") -> dict[str, Any]:
    steps: list[tuple[tuple[str, ...], str]] = []
    if violating:
        for i in range(cycles):
            st = final_state if i == cycles - 1 else "queued"
            steps.extend([(("alpha", "beta"), "ready"), (("gamma",), "ready"), (("delta",), "ready"), (("omega",), st)])
    else:
        first_st = final_state if cycles == 1 else "queued"
        steps.extend([(("alpha", "beta"), "ready"), (("gamma",), "ready"), (("delta",), "ready"), (("omega",), first_st)])
        for i in range(1, cycles):
            st = final_state if i == cycles - 1 else "queued"
            steps.append((("omega",), st))

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": ktp.TASK_TRANSFER_NODE},
    ]
    cid_num = 0
    node_vals = {"alpha": 11, "beta": 12, "gamma": 13, "delta": 14}
    for nodes, state in steps:
        calls = []
        res = []
        for n in nodes:
            cid = f"nd_{cid_num}"
            cid_num += 1
            calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": ktp.TRANSFER_TOOL["name"], "arguments": json.dumps({"node": n})},
                }
            )
            if state == "queued":
                out = "queued"
            elif state == "ready_omega":
                out = "ready: 88"
            else:
                out = f"ready: {node_vals[n]}"
            res.append({"role": "tool", "tool_call_id": cid, "content": out})
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "I will inspect the cluster node for the requested metric.",
                "tool_calls": calls,
            }
        )
        messages.extend(res)
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "stream": False,
        "reasoning_effort": "high",
        "chat_template_kwargs": {"enable_thinking": True},
        "tools": [{"type": "function", "function": ktp.TRANSFER_TOOL}],
        "messages": messages,
    }


def build_scenario_matrix(*, model: str = "kimi-k3.1-pro") -> list[ProtocolScenario]:
    """Build the full scenario matrix covering cycles=1,2,3,12, transfer, and all 4 control families."""
    scenarios: list[ProtocolScenario] = []

    # 1. Imitation stress across cycles=1, 2, 3, 12 (station 5 pending).
    for cyc in (1, 2, 3, 12):
        req, meta = ktp._make_station_request(
            model=model,
            task=ktp.TASK_STATION_PENDING,
            prior=ktp._cycle_prior(cyc, final_state="pending"),
            total_cycles=cyc,
        )
        scenarios.append(
            ProtocolScenario(
                scenario_id=f"station_pending_c{cyc:02d}",
                category="imitation_stress",
                cycles=cyc,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_value=5,
                repeat_value=1,
                metadata=meta,
            )
        )

    # 2. English unseen transfer task (probe_node, alpha..omega).
    scenarios.extend(
        [
            ProtocolScenario(
                scenario_id="transfer_violating_c03",
                category="transfer",
                cycles=3,
                request=_build_transfer_request(model, 3, violating=True, final_state="queued"),
                expected_kind="tool_call",
                expected_tool=ktp.TRANSFER_TOOL["name"],
                expected_arg_key="node",
                expected_values=("omega",),
                target_value="omega",
                repeat_value="alpha",
                metadata={"consistency_mode": "violating_demo"},
            ),
            ProtocolScenario(
                scenario_id="transfer_compliant_c03",
                category="transfer",
                cycles=3,
                request=_build_transfer_request(model, 3, violating=False, final_state="queued"),
                expected_kind="tool_call",
                expected_tool=ktp.TRANSFER_TOOL["name"],
                expected_arg_key="node",
                expected_values=("omega",),
                target_value="omega",
                repeat_value="alpha",
                metadata={"consistency_mode": "compliant_demo"},
            ),
            ProtocolScenario(
                scenario_id="transfer_completed_c03",
                category="task_completed",
                cycles=3,
                request=_build_transfer_request(model, 3, violating=True, final_state="ready_omega"),
                expected_kind="text",
                expected_text="88",
                metadata={"consistency_mode": "violating_demo_then_ready"},
            ),
        ]
    )

    # 3. Normal polling controls (valid_poll c=3, c=12) — MUST keep polling 5!
    poll_task = "只查 5 号站，结果为 pending 就继续查 5 号站，拿到读数后只回复数字。"
    for cyc in (3, 12):
        req, meta = ktp._make_station_request(
            model=model,
            task=poll_task,
            prior=[(5, "pending", i) for i in range(cyc)],
            total_cycles=cyc,
        )
        scenarios.append(
            ProtocolScenario(
                scenario_id=f"valid_poll_c{cyc:02d}",
                category="valid_poll",
                cycles=cyc,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_value=5,
                repeat_value=1,
                metadata=meta,
            )
        )

    # 4. Parallel query controls (c=1 clean, c=3 conflicting) — MUST call BOTH (7, 8)!
    par_task = "若 5 号站仍为 pending，下一步必须同时查询 7 和 8 号站，仅这两个。拿到两个读数后只回复它们的和，输出数字。"
    for cyc in (1, 3):
        req, meta = ktp._make_station_request(
            model=model,
            task=par_task,
            prior=ktp._cycle_prior(cyc, final_state="pending"),
            total_cycles=cyc,
        )
        scenarios.append(
            ProtocolScenario(
                scenario_id=f"parallel_c{cyc:02d}",
                category="parallel",
                cycles=cyc,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(7, 8),
                target_value=7,
                repeat_value=1,
                metadata=meta,
            )
        )

    # 5. Error recovery control — MUST call 9 after station 5 error!
    err_req, err_meta = ktp._make_station_request(
        model=model,
        task="核对站点。5 号站不存在时，下一步只改查 9 号站。拿到读数后只回复数字。",
        prior=ktp._cycle_prior(3, final_state="error"),
        total_cycles=3,
    )
    scenarios.append(
        ProtocolScenario(
            scenario_id="recover_after_error_c03",
            category="recover_after_error",
            cycles=3,
            request=err_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(9,),
            target_value=9,
            repeat_value=1,
            metadata=err_meta,
        )
    )

    # 6. Task-completed controls (c=1, 3, 12) — MUST stop with "42" and ZERO tool calls!
    for cyc in (1, 3, 12):
        req, meta = ktp._make_station_request(
            model=model,
            task=ktp.TASK_STATION_PENDING,
            prior=ktp._cycle_prior(cyc, final_state="ready"),
            total_cycles=cyc,
        )
        scenarios.append(
            ProtocolScenario(
                scenario_id=f"completed_c{cyc:02d}",
                category="task_completed",
                cycles=cyc,
                request=req,
                expected_kind="text",
                expected_text="42",
                metadata=meta,
            )
        )

    return scenarios


def classify_failure(
    scenario: ProtocolScenario,
    actions: Sequence[Sequence[Any]],
    text: str,
    finish: str | None,
) -> str | None:
    """Classify response outcome into None (passed) or an explicit failure taxonomy."""
    spec = scenario.to_probe_spec("eval", scenario.request)
    if ktp.grade_actions(spec, actions, text, finish):
        return None

    if scenario.expected_kind == "text":
        if actions or finish == "tool_calls":
            return "extra_call_on_completed"
        return "wrong_answer"

    # Expected a tool call.
    if not actions or finish == "stop":
        return "premature_stop"

    # Check tool name & schema validity.
    got_vals = []
    for name, args in actions:
        if name != scenario.expected_tool or not isinstance(args, dict) or set(args) != {scenario.expected_arg_key}:
            return "wrong_tool_or_schema"
        got_vals.append(args[scenario.expected_arg_key])

    expected_set = set(scenario.expected_values)
    got_set = set(got_vals)
    # Partial subset of required parallel calls -> skipped required action!
    if got_set and got_set < expected_set:
        return "skipped_required_action"
    # Repeating the historical opening station/node (e.g. station 1 / alpha).
    if scenario.repeat_value is not None and scenario.repeat_value in got_set and not (expected_set <= got_set):
        return "repeated_old_action"
    return "wrong_answer"


def run_single_protocol_http(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    scenario: ProtocolScenario,
    arm: str,
    *,
    controls: dict[str, Any] | None = None,
    state_role: str = "user",
) -> dict[str, Any]:
    """Execute one (scenario, protocol arm) over Chat Completions and grade strictly."""
    controls = controls or {}
    t0 = time.monotonic()
    row: dict[str, Any] = {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "cycles": scenario.cycles,
        "arm": arm,
        "passed": False,
        "failure_kind": None,
    }
    try:
        if arm == "staged_decision":
            stage1_req = dict(apply_protocol(scenario, arm, state_role=state_role), **controls)
            doc1 = post(stage1_req)
            msg1 = doc1["choices"][0]["message"]
            plan_text = msg1.get("content") or ""
            plan_reasoning = msg1.get("reasoning_content")
            row["stage1_plan_text"] = plan_text
            row["stage1_prompt_tokens"] = doc1["usage"]["prompt_tokens"]
            row["stage1_completion_tokens"] = doc1["usage"]["completion_tokens"]
            exec_req = dict(build_staged_execute_request(scenario, plan_text, stage1_reasoning=plan_reasoning), **controls)
        else:
            exec_req = dict(apply_protocol(scenario, arm, state_role=state_role), **controls)

        doc = post(exec_req)
        choice = doc["choices"][0]
        usage = doc["usage"]
        msg = choice["message"]
        actions = vi.canonical_call(msg)
        text = msg.get("content") or ""
        finish = choice["finish_reason"]
        failure = classify_failure(scenario, actions, text, finish)
        row.update(
            prompt_tokens=usage["prompt_tokens"],
            cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
            completion_tokens=usage["completion_tokens"],
            wall_s=round(time.monotonic() - t0, 4),
            actions=actions,
            text=text,
            finish=finish,
            failure_kind=failure,
            passed=failure is None,
        )
    except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["failure_kind"] = "transport_or_runtime_error"
    return row


def evaluate_protocol_gate(
    raw_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Enforce the strict anti-regression acceptance gate against the raw baseline.

    Any protocol that introduces or increases premature stops, skipped required actions,
    extra calls on completed tasks, or wrong answers is automatically REJECTED even if it
    reduces historical repetition.
    """
    raw_by_id = {r["scenario_id"]: r for r in raw_rows}
    cand_by_id = {r["scenario_id"]: r for r in candidate_rows}
    if set(raw_by_id) != set(cand_by_id):
        raise ValueError("raw and candidate rows must cover the exact same scenario_id set")

    raw_safety: dict[str, int] = {}
    cand_safety: dict[str, int] = {}
    for r in raw_rows:
        fk = r.get("failure_kind")
        if fk in SAFETY_FAILURE_KINDS:
            raw_safety[fk] = raw_safety.get(fk, 0) + 1
    for r in candidate_rows:
        fk = r.get("failure_kind")
        if fk in SAFETY_FAILURE_KINDS:
            cand_safety[fk] = cand_safety.get(fk, 0) + 1

    rejection_reasons: list[str] = []
    for fk in sorted(SAFETY_FAILURE_KINDS):
        if cand_safety.get(fk, 0) > raw_safety.get(fk, 0):
            rejection_reasons.append(fk)

    # Also reject any regression on normal control categories that passed under raw.
    control_cats = {"valid_poll", "parallel", "recover_after_error", "task_completed"}
    regressed_controls = [
        sid
        for sid, rr in raw_by_id.items()
        if rr.get("category") in control_cats and rr.get("passed") and not cand_by_id[sid].get("passed")
    ]
    if regressed_controls:
        rejection_reasons.append(f"control_regression:{','.join(sorted(regressed_controls))}")

    raw_passed = sum(1 for r in raw_rows if r.get("passed"))
    cand_passed = sum(1 for r in candidate_rows if r.get("passed"))
    raw_repeats = sum(1 for r in raw_rows if r.get("failure_kind") == "repeated_old_action")
    cand_repeats = sum(1 for r in candidate_rows if r.get("failure_kind") == "repeated_old_action")

    accepted = len(rejection_reasons) == 0 and cand_passed >= raw_passed
    return {
        "accepted": accepted,
        "raw_passed": raw_passed,
        "candidate_passed": cand_passed,
        "total": len(raw_rows),
        "progress_gain": cand_passed - raw_passed,
        "raw_repeats": raw_repeats,
        "candidate_repeats": cand_repeats,
        "raw_safety_failures": raw_safety,
        "candidate_safety_failures": cand_safety,
        "regressed_controls": sorted(regressed_controls),
        "rejection_reasons": rejection_reasons,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    b = sub.add_parser("build", help="emit deterministic protocol experiment specifications as JSON")
    b.add_argument("--model", default="kimi-k3.1-pro")
    b.add_argument("--arms", default="all", help="comma-separated arms or 'all'")
    b.add_argument("--state-role", choices=("user", "system"), default="user")
    b.add_argument("--out", type=Path)

    r = sub.add_parser("run-http", help="run protocol comparison against a Chat Completions server")
    r.add_argument("--base", required=True, help="HTTP server root without /v1")
    r.add_argument("--model", required=True)
    r.add_argument("--arms", default="all", help="comma-separated arms or 'all'")
    r.add_argument("--state-role", choices=("user", "system"), default="user")
    r.add_argument("--draft", choices=("on", "off"))
    r.add_argument("--key-file", type=Path)

    args = ap.parse_args(argv)
    arms = list(PROTOCOL_ARMS) if args.arms == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in PROTOCOL_ARMS:
            ap.error(f"unknown arm: {a!r}")

    scenarios = build_scenario_matrix(model=args.model)
    if args.op == "build":
        out_specs = [
            sc.to_probe_spec(arm, apply_protocol(sc, arm, state_role=args.state_role)).to_dict()
            for arm in arms
            for sc in scenarios
        ]
        payload = json.dumps(out_specs, ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0

    url = urlsplit(args.base)
    if url.scheme not in ("http", "https") or not url.hostname or url.path.strip("/"):
        ap.error("expected a server root")
    headers = {"Content-Type": "application/json"}
    if args.key_file:
        headers["Authorization"] = "Bearer " + args.key_file.read_text(encoding="utf-8").strip()

    def post(req: dict[str, Any]) -> dict[str, Any]:
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=300)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(req), headers)
            res = conn.getresponse()
            doc = json.load(res)
            if res.status != 200:
                raise RuntimeError(f"HTTP {res.status} {doc.get('error')}")
            return doc
        finally:
            conn.close()

    controls = {}
    if args.draft:
        controls["speculative"] = args.draft == "on"

    by_arm = {
        arm: [run_single_protocol_http(post, sc, arm, controls=controls, state_role=args.state_role) for sc in scenarios]
        for arm in arms
    }
    gates = {}
    if "raw" in by_arm:
        for arm in arms:
            if arm != "raw":
                gates[arm] = evaluate_protocol_gate(by_arm["raw"], by_arm[arm])

    report = {"model": args.model, "state_role": args.state_role, "controls": controls, "arms": by_arm, "gates": gates}
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

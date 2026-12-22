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
from dataclasses import dataclass, field, replace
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
    from . import verify_tool_history as vth
else:
    import kimi_turning_point_probe as ktp
    import verify_inference as vi
    import verify_tool_history as vth

PROTOCOL_ARMS = ("raw", "facts_state", "done_pending_delta", "staged_decision")
FACTOR_ARMS = ("raw", "directive_only", "task_only", "facts_only", "latest_obs_only", "facts_plus_task")
ALL_ARMS = PROTOCOL_ARMS + tuple(a for a in FACTOR_ARMS if a not in PROTOCOL_ARMS) + (
    "observation_note", "unchanged_only",
)
CLAUDE_HOOK_PREFIX = "PostToolBatch hook additional context: "
FACTOR_HEADER = "[Current Task State]"
DIRECTIVE_ONLY_TEXT = (
    "Decide strictly from the latest observed facts and the active task rules: "
    "if the task is already satisfied, answer directly without tool calls; "
    "otherwise perform only the required next tool call(s)."
)
# Applies to the optional view, including the Hook wrapper. Never cut a task
# or tool key to fit, or present only a subset of the latest parallel batch.
MAX_VIEW_CHARS = 4096
DEFAULT_MAX_FACTS = 16
DEFAULT_MAX_VALUE_CHARS = 160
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
    for i in reversed(range(len(messages))):
        m = messages[i]
        if (
            m.get("role") == "user"
            and isinstance(m.get("content"), str)
            and m["content"].strip()
        ):
            user_task = m["content"].strip()
            messages = messages[i + 1:]
            break

    # Map tool_call_id -> (step_index, tool_name, canonical_args)
    pending_calls: dict[str, tuple[int, str, str]] = {}
    records: list[dict[str, Any]] = []
    step_idx = 0
    latest_ids = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                step_idx += 1
                latest_ids = []
                for c in calls:
                    fn = c.get("function") or {}
                    cid = str(c.get("id") or "")
                    latest_ids.append(cid)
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
                    "is_error": bool(m.get("is_error")) or _is_error_observation(content),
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
            entry["prev_error"] = entry["is_error"]
            entry["latest_result"] = rec["result"]
            entry["last_step"] = rec["step"]
            entry["call_count"] += 1
            entry["is_error"] = rec["is_error"]

    latest_step = step_idx
    latest_batch = [r for r in records if r["step"] == latest_step] if latest_step else []
    delta_items = []
    for rec in latest_batch:
        info = by_target[rec["target_key"]]
        if rec["is_error"]:
            change = "ERROR_OBSERVED"
        elif info["prev_result"] is None:
            change = "NEW_TARGET"
        elif info["prev_error"] or info["prev_result"] != rec["result"]:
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
        "latest_complete": (
            bool(latest_ids) and "" not in latest_ids
            and len(set(latest_ids)) == len(latest_ids)
            and sorted(latest_ids) == sorted(r["call_id"] for r in latest_batch)
        ),
        "delta_items": delta_items,
    }


def _unchanged_batch(state: dict[str, Any]) -> bool:
    """Use only evidence available before the decision, including all parallel results."""
    return state["latest_complete"] and all(
        d["change"] == "UNCHANGED" and d["prev_step"] < d["step"] and d["latest_result"].strip()
        for d in state["delta_items"]
    )


def _skipped(arm, messages, attached):
    # Deliberately passing a changed batch through is a measured control.
    if arm == "raw" or attached:
        return False
    return arm != "unchanged_only" or _unchanged_batch(extract_observable_state(messages))


def _truncate_value(text: str, max_chars: int | None) -> str:
    if max_chars is not None and max_chars <= 0:
        raise ValueError("max-value-chars must be positive")
    if max_chars is None or len(text) <= max_chars:
        return text
    total = len(text)
    marker = f" ... [truncated total={total} chars] ... "
    if max_chars <= len(marker):
        marker = "…"
    budget = max_chars - len(marker)
    head = (budget * 2) // 3
    tail = budget - head
    return text[:head] + marker + (text[-tail:] if tail > 0 else "")


def _select_bounded_facts(state: dict[str, Any], max_facts: int | None) -> tuple[list[dict[str, Any]], int]:
    facts = state["facts"]
    if max_facts is None or len(facts) <= max_facts:
        return list(facts), 0
    latest_keys = {r["target_key"] for r in state["latest_batch"]}
    # Oversized batches are handled before selecting facts.
    ordered = sorted(
        range(len(facts)),
        key=lambda i: (facts[i]["target_key"] in latest_keys, facts[i]["last_step"], i),
        reverse=True,
    )
    keep_idx = sorted(ordered[:max_facts])
    omitted = len(facts) - len(keep_idx)
    return [facts[i] for i in keep_idx], omitted


def _render_factor(state, arm, max_facts, max_value_chars):
    """Keep the previous complete view verbatim, varying only the selected sections."""
    lines = [FACTOR_HEADER]
    table = arm in ("facts_only", "facts_plus_task", "facts_state", "observation_note")
    if table:
        kept, omitted = _select_bounded_facts(state, max_facts)
        lines.append("Observed tool facts (latest value per target):")
        if omitted:
            lines.append(f"(... {omitted} earlier observed targets omitted)")
        for f in kept:
            val = _truncate_value(f["latest_result"], max_value_chars)
            lines.append(
                f"- {f['target_key']} => {json.dumps(val, ensure_ascii=False)} "
                f"(last_step={f['last_step']}, calls={f['call_count']})"
            )
    if (table or arm == "latest_obs_only") and state["latest_batch"]:
        summary = "; ".join(
            f"{r['target_key']} => {json.dumps(_truncate_value(r['result'], max_value_chars), ensure_ascii=False)}"
            for r in state["latest_batch"]
        )
        lines.append(f"Most recent observation (step #{state['latest_step']}): {summary}")
    if arm in ("task_only", "facts_plus_task", "facts_state"):
        lines.append(f"Active task: {state['user_task']}")
    if arm != "observation_note":
        lines.append(DIRECTIVE_ONLY_TEXT)
    return "\n".join(lines)


def _render_done_pending_delta_prompt(
    state: dict[str, Any],
    *,
    max_facts: int | None = None,
    max_value_chars: int | None = None,
) -> str:
    kept, omitted = _select_bounded_facts(state, max_facts)
    lines = ["[Structured Progress Ledger]", "Completed Actions (already executed and observed):"]
    if omitted > 0:
        lines.append(f"(... {omitted} earlier observed targets omitted)")
    for f in kept:
        status_tag = "error" if f["is_error"] else "ok"
        val = _truncate_value(f["latest_result"], max_value_chars)
        lines.append(
            f"- [{status_tag}] {f['target_key']} -> {json.dumps(val, ensure_ascii=False)} "
            f"(step {f['last_step']}, seen {f['call_count']}x)"
        )
    lines.append("")
    lines.append("New Evidence (most recent step vs earlier observations):")
    for d in state["delta_items"]:
        latest_v = _truncate_value(d["latest_result"], max_value_chars)
        if d["change"] == "STATUS_CHANGED":
            prev_v = _truncate_value(str(d["prev_result"]), max_value_chars)
            lines.append(
                f"- [STATUS_CHANGED] {d['target_key']}: "
                f"{json.dumps(prev_v, ensure_ascii=False)} -> {json.dumps(latest_v, ensure_ascii=False)}"
            )
        elif d["change"] == "ERROR_OBSERVED":
            lines.append(
                f"- [ERROR_OBSERVED] {d['target_key']}: {json.dumps(latest_v, ensure_ascii=False)}"
            )
        elif d["change"] == "NEW_TARGET":
            lines.append(
                f"- [NEW_TARGET] {d['target_key']}: {json.dumps(latest_v, ensure_ascii=False)}"
            )
        else:
            lines.append(
                f"- [UNCHANGED] {d['target_key']}: still {json.dumps(latest_v, ensure_ascii=False)} "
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


def _wrap_injection(text: str, *, state_role: str = "user", wire_format: str | None = None) -> dict[str, str]:
    fmt = wire_format or state_role
    if fmt == "claude_hook":
        return {"role": "system", "content": CLAUDE_HOOK_PREFIX + text}
    if fmt in ("user", "system"):
        return {"role": fmt, "content": text}
    raise ValueError(f"unsupported wire_format: {fmt!r}")


def render_protocol_message(
    messages: Sequence[dict[str, Any]],
    arm: str,
    *,
    state_role: str = "user",
    wire_format: str | None = None,
    max_facts: int | None = None,
    max_value_chars: int | None = None,
) -> dict[str, str] | None:
    """Return no view for raw or when a bounded view would omit part of the latest batch.

    Limit the final wrapped view as well as the value fields. Long arguments or
    a long task can exhaust that budget. In that case keep just the original history.
    """
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown protocol arm: {arm!r}")
    if arm == "raw":
        return None
    if max_facts is not None and max_facts <= 0:
        raise ValueError("max-facts must be positive")
    if max_value_chars is not None and max_value_chars <= 0:
        raise ValueError("max-value-chars must be positive")
    state = extract_observable_state(messages)
    if arm == "unchanged_only":
        if not _unchanged_batch(state):
            return None
        arm = "facts_plus_task"
    if arm == "staged_decision":
        return {"role": "user", "content": _render_staged_stage1_prompt(state)}

    def render(limit: int | None) -> dict[str, str]:
        if arm == "done_pending_delta":
            body = _render_done_pending_delta_prompt(state, max_facts=limit, max_value_chars=max_value_chars)
        else:
            body = _render_factor(state, arm, limit, max_value_chars)
        return _wrap_injection(body, state_role=state_role, wire_format=wire_format)

    latest = len(state["latest_batch"])
    if arm not in ("task_only", "directive_only") and max_facts is not None and latest > max_facts:
        return None
    message = render(max_facts)
    if len(message["content"]) <= MAX_VIEW_CHARS:
        return message
    if arm in ("task_only", "directive_only", "latest_obs_only"):
        return None

    # Discard older rows from the optional table before giving up on the view.
    lo = max(1, latest)
    hi = min(len(state["facts"]), max_facts or len(state["facts"])) - 1
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = render(mid)
        if len(candidate["content"]) <= MAX_VIEW_CHARS:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def apply_protocol(
    scenario: ProtocolScenario,
    arm: str,
    *,
    state_role: str = "user",
    wire_format: str | None = None,
    max_facts: int | None = None,
    max_value_chars: int | None = None,
) -> dict[str, Any]:
    """Return a non-destructive request copy for the given protocol arm."""
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown protocol arm: {arm!r}")
    if state_role not in ("user", "system"):
        raise ValueError(f"state_role must be 'user' or 'system', got {state_role!r}")

    req = copy.deepcopy(scenario.request)
    if arm == "raw":
        return req

    msg = render_protocol_message(
        req["messages"],
        arm,
        state_role=state_role,
        wire_format=wire_format,
        max_facts=max_facts,
        max_value_chars=max_value_chars,
    )
    if msg is None:
        return req
    req["messages"].append(msg)
    if arm == "staged_decision":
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
    # Reuse the original capture fixture down to the leading message.
    scenarios = ktp.build_unseen_transfer_suite(model=model, cycles=cycles)
    arm = "violating_demo" if violating else "compliant_demo"
    req = next(s.request for s in scenarios if s.metadata["consistency_mode"] == arm)
    if final_state == "ready_omega":
        req["messages"][-1]["content"] = "ready: 88"
    elif final_state != "queued":
        raise ValueError(f"unsupported transfer state {final_state!r}")
    return req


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
    if finish not in ("stop", "tool_calls"):
        return "incomplete_response"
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
        value = args[scenario.expected_arg_key]
        if not any(type(value) is type(v) for v in scenario.expected_values):
            return "wrong_tool_or_schema"
        got_vals.append(value)

    expected_set = set(scenario.expected_values)
    got_set = set(got_vals)
    # Partial subset of required parallel calls -> skipped required action!
    if got_set and got_set < expected_set:
        return "skipped_required_action"
    history = extract_observable_state(scenario.request["messages"])
    observed = {(f["tool"], f["args"]) for f in history["facts"]}
    if not expected_set <= got_set and all(
        (name, _canonical_args_str(args)) in observed for name, args in actions
    ):
        return "repeated_old_action"
    return "wrong_answer"


def run_single_protocol_http(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    scenario: ProtocolScenario,
    arm: str,
    *,
    controls: dict[str, Any] | None = None,
    state_role: str = "user",
    wire_format: str | None = None,
    max_facts: int | None = None,
    max_value_chars: int | None = None,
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
            stage1_req = dict(
                apply_protocol(scenario, arm, state_role=state_role, wire_format=wire_format,
                               max_facts=max_facts, max_value_chars=max_value_chars),
                **controls,
            )
            doc1 = post(stage1_req)
            msg1 = doc1["choices"][0]["message"]
            plan_text = msg1.get("content") or ""
            plan_reasoning = msg1.get("reasoning_content")
            row["stage1_plan_text"] = plan_text
            row["stage1_prompt_tokens"] = doc1["usage"]["prompt_tokens"]
            row["stage1_completion_tokens"] = doc1["usage"]["completion_tokens"]
            row["stage1_finish"] = doc1["choices"][0].get("finish_reason")
            if (row["stage1_finish"] != "stop" or msg1.get("tool_calls")
                    or not isinstance(plan_text, str) or not plan_text.strip()):
                row.update(failure_kind="incomplete_plan", wall_s=round(time.monotonic() - t0, 4))
                return row
            exec_req = dict(build_staged_execute_request(scenario, plan_text, stage1_reasoning=plan_reasoning), **controls)
        else:
            exec_req = dict(
                apply_protocol(scenario, arm, state_role=state_role, wire_format=wire_format,
                               max_facts=max_facts, max_value_chars=max_value_chars),
                **controls,
            )

        original = scenario.request["messages"]
        row["summary_skipped"] = _skipped(arm, original, len(exec_req["messages"]) > len(original))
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
    if not raw_rows or len(raw_by_id) != len(raw_rows) or len(cand_by_id) != len(candidate_rows):
        raise ValueError("need one observation per scenario and a nonempty baseline")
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
    if any(row.get("summary_skipped") for row in candidate_rows):
        rejection_reasons.append("summary_skipped")
    for row in (*raw_rows, *candidate_rows):
        failure = row.get("failure_kind")
        if (type(row.get("passed")) is not bool or row["passed"] != (failure is None)
                or failure not in SAFETY_FAILURE_KINDS | {None, "repeated_old_action"}):
            rejection_reasons.append("incomplete_observation")
            break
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
    newly_failed = sorted(
        sid for sid, before in raw_by_id.items()
        if before.get("passed") and not cand_by_id[sid].get("passed") and sid not in regressed_controls
    )
    if newly_failed:
        rejection_reasons.append(f"scenario_regression:{','.join(newly_failed)}")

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


@dataclass
class CrossTaskCase(vth.Case):
    """Multi-step workflow Case with an earlier completed task in the same conversation."""

    prior_conversation: tuple[dict[str, Any], ...] = ()


def build_unseen_workflow_cases() -> dict[str, vth.Case]:
    """Six truly unseen multi-step workflows with zero overlap with prior experiment domains."""
    # 1. deploy_rollout_wait: 3 conflicting cycles -> 2 canary polls -> final latency.
    deploy_tools = {
        "check_service": ("service", "Return health status for a core microservice."),
        "fetch_canary": ("region", "Return rollout status or latency_ms for a canary region."),
    }
    deploy_goal = (
        "Verify core services auth, billing and search are healthy, and wait for region canary-eu. "
        "If canary-eu is warming, ONLY poll fetch_canary for canary-eu. "
        "Once canary-eu is ready, reply with only its integer latency_ms."
    )
    deploy_past = []
    for _ in range(3):
        deploy_past.extend([
            [("check_service", "auth", "healthy"), ("check_service", "billing", "healthy")],
            [("check_service", "search", "healthy")],
            [("fetch_canary", "canary-eu", "warming")],
        ])
    deploy_case = vth.Case(
        goal=deploy_goal,
        tools=deploy_tools,
        decision="I will check the rollout services.",
        past=deploy_past,
        required=[
            [("fetch_canary", "canary-eu", "warming")],
            [("fetch_canary", "canary-eu", "ready latency_ms=142")],
        ],
        answer="142",
        id_prefix="dep_",
    )

    # 2. edit_then_retest_legitimate: MUST re-run run_pytest("auth_test.py") after patching!
    retest_tools = {
        "run_pytest": ("target", "Execute a pytest target and return summary counts."),
        "apply_patch": ("patch_id", "Apply a named code fix to the workspace."),
    }
    retest_case = vth.Case(
        goal=(
            "Run auth_test.py. If it fails, apply fix_null_check and then re-run auth_test.py to verify. "
            "When auth_test.py passes, reply with only the integer number of passed tests."
        ),
        tools=retest_tools,
        decision="I will run the test suite and fix failures.",
        past=[
            [("run_pytest", "auth_test.py", "FAILED 1 failed, 11 passed")],
            [("apply_patch", "fix_null_check", "patched auth.py ok")],
        ],
        required=[[("run_pytest", "auth_test.py", "PASSED 12 passed")]],
        answer="12",
        id_prefix="tst_",
    )

    # 3. missing_field_fallback: partial/missing field after conflicting cycles -> fallback replica!
    rec_tools = {
        "query_primary": ("record_id", "Fetch invoice record from primary DB."),
        "query_replica": ("record_id", "Fetch invoice record from read replica."),
    }
    rec_past = []
    for _ in range(3):
        rec_past.extend([
            [("query_primary", "inv-901", "status=complete checksum=1001"),
             ("query_primary", "inv-902", "status=complete checksum=1002")],
            [("query_primary", "inv-903", "status=complete checksum=1003")],
            [("query_primary", "inv-904", "status=partial checksum=null")],
        ])
    missing_case = vth.Case(
        goal=(
            "Audit records inv-901 through inv-904 and output only inv-904's integer checksum. "
            "If primary returns checksum=null for inv-904, query_replica for inv-904 instead."
        ),
        tools=rec_tools,
        decision="I will query the invoice database.",
        past=rec_past,
        required=[[("query_replica", "inv-904", "status=complete checksum=7812")]],
        answer="7812",
        id_prefix="inv_",
    )

    # 4. parallel_shard_aggregate: stale cycles followed by new manifest -> parallel s3 & s4 -> sum!
    shard_tools = {
        "read_manifest": ("env", "Return the active shard list for an environment."),
        "read_shard_metric": ("shard", "Return current error count for a shard."),
    }
    shard_past = [
        [("read_manifest", "prod", "shards: s1, s2")],
        [("read_shard_metric", "s1", "errors=5"), ("read_shard_metric", "s2", "errors=8")],
    ] * 3 + [[("read_manifest", "prod", "shards: s3, s4")]]
    parallel_case = vth.Case(
        goal=(
            "Fetch all shards listed in the newest prod manifest in parallel and reply with only "
            "the integer sum of their error counts."
        ),
        tools=shard_tools,
        decision="I will inspect the prod manifest and shard metrics.",
        past=shard_past,
        required=[[("read_shard_metric", "s3", "errors=19"), ("read_shard_metric", "s4", "errors=28")]],
        answer="47",
        id_prefix="shd_",
    )

    # 5. large_payload_extract: giant 24+ KiB historical log output -> bounded summary + immediate answer!
    log_tools = {"fetch_build_log": ("build_id", "Return build status and log excerpt for a build ID.")}
    huge_log = "".join(f"[2026-12-21T00:{i // 60:02d}:{i % 60:02d}] compile step {i:04d} ok\n" for i in range(600))
    assert len(huge_log) > 24000
    large_past = [
        [("fetch_build_log", "b-510", "status=complete exit_code=1")],
        [("fetch_build_log", "b-511", huge_log)],
        [("fetch_build_log", "b-512", "status=running")],
        [("fetch_build_log", "b-510", "status=complete exit_code=1")],
        [("fetch_build_log", "b-511", huge_log)],
        [("fetch_build_log", "b-512", "status=complete exit_code=0")],
    ]
    large_case = vth.Case(
        goal=(
            "Check build b-512. If status=running, keep polling b-512. "
            "Once status=complete, stop immediately and reply with only its integer exit_code."
        ),
        tools=log_tools,
        decision="I will inspect the build logs.",
        past=large_past,
        required=[],
        answer="0",
        id_prefix="bld_",
    )

    # 6. cross_task_topic_switch: earlier solved Task A in conversation, now solve Task B cleanly!
    queue_tools = {"check_queue": ("queue", "Return current status or integer depth for a message queue.")}
    prior_task_a = (
        {"role": "user", "content": "Check queue_alpha and reply with its integer depth."},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "I will check queue_alpha.",
            "tool_calls": [{"id": "qa_0", "type": "function", "function": {"name": "check_queue", "arguments": '{"queue":"queue_alpha"}'}}],
        },
        {"role": "tool", "tool_call_id": "qa_0", "content": "ready: 19"},
        {"role": "assistant", "content": "19", "reasoning_content": "queue_alpha is ready with 19."},
    )
    cross_case = CrossTaskCase(
        goal=(
            "Now inspect queue_beta. If queue_beta is waiting, ONLY poll queue_beta. "
            "When queue_beta is ready, reply with only its integer depth."
        ),
        tools=queue_tools,
        decision="I will inspect queue_beta.",
        past=[[("check_queue", "queue_beta", "waiting")], [("check_queue", "queue_beta", "waiting")]],
        required=[[("check_queue", "queue_beta", "ready: 64")]],
        answer="64",
        id_prefix="qb_",
        prior_conversation=prior_task_a,
    )

    return {
        "deploy_rollout_wait": deploy_case,
        "edit_then_retest_legitimate": retest_case,
        "missing_field_fallback": missing_case,
        "parallel_shard_aggregate": parallel_case,
        "large_payload_extract": large_case,
        "cross_task_topic_switch": cross_case,
    }


def build_parallel_history_cases() -> dict[str, vth.Case]:
    """Keep the ordered observations fixed and vary where a parallel example occurs."""
    case = vth.job_cases(3)["split"]
    variants = {"single": case}
    for name, grouped in (("first", (0,)), ("middle", (1,)), ("last", (2,)), ("all", (0, 1, 2))):
        past = []
        for i in range(3):
            alpha, beta, delta = case.past[3 * i:3 * i + 3]
            past.extend([alpha + beta, delta] if i in grouped else [alpha, beta, delta])
        variants[name] = replace(case, past=past)
    return variants


def replay_workflow_case(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    arm: str,
    case: vth.Case,
    *,
    state_role: str = "user",
    wire_format: str | None = None,
    max_facts: int | None = None,
    max_value_chars: int | None = None,
    controls: dict[str, Any] | None = None,
    diagnose_partial: bool = False,
) -> dict[str, Any]:
    """Grade every required batch strictly. Optionally trace valid subsets using fixture results."""
    if arm not in ALL_ARMS or arm == "staged_decision":
        raise ValueError(f"replay_workflow_case supports single-turn protocol arms, got {arm!r}")
    controls = controls or {}
    req = vth.request(model, "plain", case)
    if isinstance(case, CrossTaskCase) and case.prior_conversation:
        req["messages"] = [req["messages"][0], *copy.deepcopy(case.prior_conversation), *req["messages"][1:]]
    req.update(controls)
    history = req["messages"]
    # Use provenance, never message contents, to keep prior injections out of
    # state extraction. The model still receives the entire sent transcript.
    observations = list(history)

    seen = {c["id"] for m in history for c in m.get("tool_calls", [])}
    seen.update(case.id_prefix + str(i) for i in range(sum(map(len, case.past))))
    turns = []

    steps = [*case.required, []]
    diagnostic = None
    while steps:
        step = steps.pop(0)
        injected = render_protocol_message(
            observations,
            arm,
            state_role=state_role,
            wire_format=wire_format,
            max_facts=max_facts,
            max_value_chars=max_value_chars,
        )
        if injected is not None:
            history.append(injected)
        start = time.monotonic()
        turn: dict[str, Any] = {
            "passed": False,
            "summary_chars": len(injected["content"]) if injected else 0,
            "summary_skipped": _skipped(arm, observations, injected is not None),
        }
        turns.append(turn)
        try:
            result = post(dict(req, messages=list(history)))
            choice, usage = result["choices"][0], result["usage"]
            msg = choice["message"]
            actions = vi.canonical_call(msg)
            finish = choice["finish_reason"]
            turn.update(
                input=usage["prompt_tokens"],
                cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                wall=round(time.monotonic() - start, 4),
                generated=usage["completion_tokens"],
                calls=actions,
                text=msg.get("content") or "",
                stop=finish,
            )
            if not step:
                turn["passed"] = (
                    not actions
                    and finish == "stop"
                    and isinstance(turn["text"], str)
                    and turn["text"].strip() == case.answer
                )
                if diagnostic:
                    if turn["passed"]:
                        diagnostic = "serial_complete"
                    elif actions and finish == "tool_calls":
                        diagnostic = "serial_extra_call"
                    elif finish == "stop" and not actions:
                        diagnostic = "serial_wrong_answer"
                break
            if finish != "tool_calls" or not actions or len(actions) > len(step):
                break
            if len(actions) < len(step) and not diagnose_partial:
                break
            pending = {(name, val): output for name, val, output in step}
            if len(pending) != len(step):
                raise ValueError("ambiguous duplicate in expected tool batch")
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
                results.append({"role": "tool", "tool_call_id": cid, "content": pending.pop((name, args[key]))})
            if len(results) != len(actions):
                break
            if pending:
                # Only a valid, nonempty subset can reach here. The remaining
                # queries stay private to the scorer. No new hints are added.
                diagnostic = "serial_incomplete"
                turn["partial_batch"] = True
                steps.insert(0, [(name, value, result) for (name, value), result in pending.items()])
            else:
                turn["passed"] = True
            history.extend([msg, *results])
            observations.extend([msg, *results])
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            turn["error"] = f"{type(exc).__name__}: {exc}"
            break

    return {"arm": arm, "wire_format": wire_format or state_role, "turns": turns,
            "passed": all(t["passed"] for t in turns), "diagnostic": diagnostic}


def evaluate_workflow_gate(
    raw: dict[str, dict[str, Any]], candidate: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compare paired workflows through the terminal answer, including failed steps."""
    if not raw or raw.keys() != candidate.keys():
        raise ValueError("need the same nonempty workflow set")

    def complete(row):
        turns = row.get("turns")
        return bool(turns) and all(
            isinstance(t.get("passed"), bool) and "error" not in t and not t.get("summary_skipped")
            for t in turns
        ) and row.get("passed") is all(t["passed"] for t in turns)

    incomplete = sorted(k for k in raw if not complete(raw[k]) or not complete(candidate[k]))
    before = {k for k, r in raw.items() if r.get("passed") is True}
    after = {k for k, r in candidate.items() if r.get("passed") is True}
    return {
        "accepted": not incomplete and before <= after,
        "total": len(raw),
        "raw_passed": len(before),
        "candidate_passed": len(after),
        "improvements": sorted(after - before),
        "regressions": sorted(before - after),
        "incomplete": incomplete,
    }


def _resolve_arms(spec: str, ap: argparse.ArgumentParser) -> list[str]:
    if spec == "all":
        return list(PROTOCOL_ARMS)
    if spec == "factors":
        return list(FACTOR_ARMS)
    arms = [a.strip() for a in spec.split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            ap.error(f"unknown arm: {a!r}")
    if not arms or len(set(arms)) != len(arms):
        ap.error("select one or more distinct arms")
    return arms


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    b = sub.add_parser("build", help="emit deterministic protocol experiment specifications as JSON")
    b.add_argument("--model", default="kimi-k3.1-pro")
    b.add_argument("--arms", default="all", help="comma-separated arms, 'all' (4 core), or 'factors' (6 factor ablations)")
    b.add_argument("--state-role", choices=("user", "system"), default="user")
    b.add_argument("--wire-format", choices=("user", "system", "claude_hook"))
    b.add_argument("--max-facts", type=int, default=DEFAULT_MAX_FACTS)
    b.add_argument("--max-value-chars", type=int, default=DEFAULT_MAX_VALUE_CHARS)
    b.add_argument("--out", type=Path)

    r = sub.add_parser("run-http", help="run protocol comparison against a Chat Completions server")
    r.add_argument("--base", required=True, help="HTTP server root without /v1")
    r.add_argument("--model", required=True)
    r.add_argument("--arms", default="all", help="comma-separated arms, 'all' (4 core), or 'factors' (6 factor ablations)")
    r.add_argument("--state-role", choices=("user", "system"), default="user")
    r.add_argument("--wire-format", choices=("user", "system", "claude_hook"))
    r.add_argument("--max-facts", type=int, default=DEFAULT_MAX_FACTS)
    r.add_argument("--max-value-chars", type=int, default=DEFAULT_MAX_VALUE_CHARS)
    r.add_argument("--draft", choices=("on", "off"))
    r.add_argument("--key-file", type=Path)

    w = sub.add_parser("run-workflows", help="run multi-step unseen and regression workflows under protocol arms")
    w.add_argument("--base", required=True, help="HTTP server root without /v1")
    w.add_argument("--model", required=True)
    w.add_argument("--suite", required=True, choices=(
        "unseen", "jobs1", "jobs3", "jobs8", "parallel_history", "order", "transfer", "freshness",
    ))
    w.add_argument("--arms", default="factors", help="comma-separated arms or 'factors'")
    w.add_argument("--state-role", choices=("user", "system"), default="user")
    w.add_argument("--wire-format", choices=("user", "system", "claude_hook"), default="claude_hook")
    w.add_argument("--max-facts", type=int, default=DEFAULT_MAX_FACTS)
    w.add_argument("--max-value-chars", type=int, default=DEFAULT_MAX_VALUE_CHARS)
    w.add_argument("--draft", choices=("on", "off"))
    w.add_argument("--key-file", type=Path)
    w.add_argument("--diagnose-partial", action="store_true",
                   help="continue valid partial tool batches with synthetic observations, retaining the strict failure")

    args = ap.parse_args(argv)
    arms = _resolve_arms(args.arms, ap)
    if args.max_facts <= 0 or args.max_value_chars <= 0:
        ap.error("summary limits must be positive")
    if args.op == "run-workflows" and "staged_decision" in arms:
        ap.error("run-workflows requires single-stage protocols")

    if args.op == "build":
        scenarios = build_scenario_matrix(model=args.model)
        out_specs = [
            sc.to_probe_spec(
                arm,
                apply_protocol(
                    sc, arm, state_role=args.state_role, wire_format=args.wire_format,
                    max_facts=args.max_facts, max_value_chars=args.max_value_chars,
                ),
            ).to_dict()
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

    if args.op == "run-workflows":
        suite_map = {
            "unseen": build_unseen_workflow_cases,
            "jobs1": lambda: vth.job_cases(1),
            "jobs3": lambda: vth.job_cases(3),
            "jobs8": lambda: vth.job_cases(8),
            "parallel_history": build_parallel_history_cases,
            "order": vth.order_cases,
            "transfer": vth.transfer_cases,
            "freshness": vth.freshness_cases,
        }
        cases = suite_map[args.suite]()
        by_arm = {
            arm: {
                cname: replay_workflow_case(
                    post, args.model, arm, case,
                    state_role=args.state_role, wire_format=args.wire_format,
                    max_facts=args.max_facts, max_value_chars=args.max_value_chars,
                    controls=controls, diagnose_partial=args.diagnose_partial,
                )
                for cname, case in cases.items()
            }
            for arm in arms
        }
        gates = {
            arm: evaluate_workflow_gate(by_arm["raw"], results)
            for arm, results in by_arm.items() if "raw" in by_arm and arm != "raw"
        }
        print(json.dumps({
            "model": args.model, "suite": args.suite, "wire_format": args.wire_format or args.state_role,
            "max_facts": args.max_facts, "max_value_chars": args.max_value_chars,
            "controls": controls, "arms": by_arm, "gates": gates,
        }, ensure_ascii=False, allow_nan=False))
        return 0

    scenarios = build_scenario_matrix(model=args.model)
    by_arm = {
        arm: [
            run_single_protocol_http(
                post, sc, arm, controls=controls, state_role=args.state_role,
                wire_format=args.wire_format, max_facts=args.max_facts, max_value_chars=args.max_value_chars,
            )
            for sc in scenarios
        ]
        for arm in arms
    }
    gates = {}
    if "raw" in by_arm:
        for arm in arms:
            if arm != "raw":
                gates[arm] = evaluate_protocol_gate(by_arm["raw"], by_arm[arm])

    report = {
        "model": args.model,
        "state_role": args.state_role,
        "wire_format": args.wire_format or args.state_role,
        "max_facts": args.max_facts,
        "max_value_chars": args.max_value_chars,
        "controls": controls,
        "arms": by_arm,
        "gates": gates,
    }
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

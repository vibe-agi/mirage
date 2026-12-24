"""Shared-decision execution comparison: Groups A, B, and C.

Separates decision planning (Stage 1, reading 100% intact conversation history) from
tool-call execution (Stage 2) across three arms sharing the EXACT same Stage-1 output:

  - A_full_history_plan       : Full intact history + lightweight Stage-1 plan -> LLM emits tool calls.
  - B_isolated_context        : Isolated minimal context (plan + tool schemas ONLY) -> LLM emits tool calls.
  - C_deterministic_serialize : Program validates Stage-1 JSON against tool schemas and deterministically
                                serializes OpenAI tool_calls (ZERO Stage-2 LLM call).

Tracks decision accuracy, execution consistency (fidelity to Stage-1 plan), parallel
completeness, closing output-token cost vs raw, and end-to-end latency/tokens without
modifying production sampling, history, or circuit breakers.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import http.client
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

if __package__:
    from . import agent_state_protocols as asp
    from . import holdout_workflows as hw
    from . import verify_inference as vi
    from . import verify_tool_history as vth
else:
    import agent_state_protocols as asp
    import holdout_workflows as hw
    import verify_inference as vi
    import verify_tool_history as vth

EXECUTION_ARMS = (
    "A_full_history_plan",
    "B_isolated_context",
    "C_deterministic_serialize",
)

EPHEMERAL_PLAN_ARM = "C_ephemeral_plan"

WORKFLOW_ARMS_WITH_EPHEMERAL = (*EXECUTION_ARMS, EPHEMERAL_PLAN_ARM)

THINKING_BACKFILL_ARMS = (
    "C_stage1_thinking",
    "C_empty_thinking",
    "C_neutral_matched_len",
    "C_with_A_stage2_thinking",
    "A_reference",
    "A_with_C_stage1_thinking",
)

STAGE1_SCHEMAS = ("standard", "short_evidence", "evidence")
BATCH_SEMANTICS = ("default", "immediate", "staged_plan")
_DEFERRED_PLAN_MAX_CHARS = 48

HISTORY_MODE_ISOLATION_ARMS = (
    "high_history_visible",
    "high_history_hidden",
    "off_history_hidden",
    "off_history_visible",
)

DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "answer", "calls"],
    "properties": {
        "status": {"type": "string", "enum": ["completed", "action_required"]},
        "answer": {"type": ["string", "null"]},
        "calls": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "arguments"],
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
            },
        },
    },
}

SHORT_EVIDENCE_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["e", "status", "answer", "calls"],
    "properties": {
        "e": {"type": "string", "minLength": 1, "maxLength": 64},
        "status": DECISION_SCHEMA["properties"]["status"],
        "answer": DECISION_SCHEMA["properties"]["answer"],
        "calls": DECISION_SCHEMA["properties"]["calls"],
    },
}

EVIDENCE_DECISION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["evidence", "status", "answer", "calls"],
    "properties": {
        "evidence": {"type": "string", "minLength": 1, "maxLength": 256},
        "status": DECISION_SCHEMA["properties"]["status"],
        "answer": DECISION_SCHEMA["properties"]["answer"],
        "calls": DECISION_SCHEMA["properties"]["calls"],
    },
}


def _decision_prompt(key: str = "", length: str = "", batch_semantics: str = "default") -> str:
    # Vary only the evidence field and batch-dependency wording. Keep completed criteria verbatim.
    if batch_semantics not in BATCH_SEMANTICS:
        raise ValueError(f"unsupported batch_semantics {batch_semantics!r}; expected one of {BATCH_SEMANTICS}")
    field = f'"{key}":string,' if key else ""
    instruction = (
        f'- First put a {length} token factual check of the latest observation or remaining prerequisite in "{key}".\n'
        if key else ""
    )
    if batch_semantics == "default":
        tail_schema = '"calls":[{"name":string,"arguments":{...}}]'
        done_rule = '- If the task is already satisfied by existing evidence: set status="completed", put ONLY the exact final answer in answer, and set calls=[].\n'
        act_rule = '- Otherwise: set status="action_required", answer=null, and list EVERY required next tool call in calls (include all parallel calls together when required).\n'
    elif batch_semantics == "immediate":
        tail_schema = '"calls":[{"name":string,"arguments":{...}}]'
        done_rule = '- If the task is already satisfied by existing evidence: set status="completed", put ONLY the exact final answer in answer, and set calls=[].\n'
        act_rule = (
            '- Otherwise: set status="action_required", answer=null, and put ONLY the immediate next executable batch in calls: '
            "include all independent calls that can run in parallel right now, and omit any later step that depends on a call's output or side effect.\n"
        )
    else:
        tail_schema = '"calls":[{"name":string,"arguments":{...}}],"then":string|null'
        done_rule = '- If the task is already satisfied by existing evidence: set status="completed", put ONLY the exact final answer in answer, set calls=[], and set then=null.\n'
        act_rule = (
            '- Otherwise: set status="action_required", answer=null, put ONLY the immediate next executable batch in calls '
            '(include all independent parallel calls ready right now), and put any later step that depends on a call\'s output or side effect '
            'in "then" (or null if none).\n'
        )
    return (
        "[Structured Decision — Do NOT invoke tools in this message]\n"
        "Inspect the latest tool observations and the active user request. "
        "Output ONLY one compact raw JSON object matching the schema:\n"
        f'{{{field}"status":"completed"|"action_required","answer":string|null,{tail_schema}}}\n'
        f"Rules:\n{instruction}"
        f"{done_rule}"
        f"{act_rule}"
        "Be concise."
    )


STAGE1_DECISION_PROMPT = _decision_prompt()
STAGE1_SHORT_EVIDENCE_PROMPT = _decision_prompt("e", "4-8")
STAGE1_EVIDENCE_PROMPT = _decision_prompt("evidence", "15-30")

ISOLATED_EXECUTOR_SYSTEM = (
    "You are a tool-call execution serializer. Emit ONLY the exact tool call(s) "
    "specified in the user's structured plan using the declared tools. "
    "Do not add, omit, reorder, or alter any tool name or argument value."
)


@dataclass(frozen=True)
class ValidatedDecision:
    """Strictly schema-checked Stage-1 decision shared by Groups A, B, and C."""

    ok: bool
    status: str | None = None
    answer: str | None = None
    calls: list[list[Any]] = field(default_factory=list)
    error_kind: str | None = None
    error_detail: str | None = None
    canonical_json: str = ""
    evidence: str | None = None
    deferred_plan: str | None = None


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_constant(value)
    return number


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _matches_json_type(value: Any, expected: str | Sequence[str]) -> bool:
    if isinstance(expected, list):
        return any(_matches_json_type(value, t) for t in expected)
    if expected == "null":
        return value is None
    if expected == "boolean":
        return type(value) is bool
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if expected == "string":
        return type(value) is str
    if expected == "array":
        return type(value) is list
    if expected == "object":
        return type(value) is dict
    return False


def _validate_tool_arguments(arguments: Any, schema: dict[str, Any]) -> str | None:
    if not isinstance(arguments, dict):
        return "arguments must be a JSON object"
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    for req_key in required:
        if req_key not in arguments:
            return f"missing required argument {req_key!r}"
    if schema.get("additionalProperties") is False:
        extra = set(arguments) - set(props)
        if extra:
            return f"unexpected argument(s): {sorted(extra)}"
    for key, val in arguments.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue
        if "type" in spec and not _matches_json_type(val, spec["type"]):
            return f"argument {key!r} has wrong type {type(val).__name__} (expected {spec['type']!r})"
        if "enum" in spec and val not in spec["enum"]:
            return f"argument {key!r} value {val!r} not in enum"
    return None


def _stage1_schema_spec(
    stage1_schema: str,
    batch_semantics: str = "default",
) -> tuple[dict[str, Any], str, str | None, str | None]:
    if batch_semantics not in BATCH_SEMANTICS:
        raise ValueError(f"unsupported batch_semantics {batch_semantics!r}; expected one of {BATCH_SEMANTICS}")
    if stage1_schema == "standard":
        base_schema, ev_key, ev_len = DECISION_SCHEMA, None, ""
    elif stage1_schema == "short_evidence":
        base_schema, ev_key, ev_len = SHORT_EVIDENCE_DECISION_SCHEMA, "e", "4-8"
    elif stage1_schema == "evidence":
        base_schema, ev_key, ev_len = EVIDENCE_DECISION_SCHEMA, "evidence", "15-30"
    else:
        raise ValueError(f"unsupported stage1_schema {stage1_schema!r}; expected one of {STAGE1_SCHEMAS}")

    prompt = _decision_prompt(ev_key or "", ev_len, batch_semantics=batch_semantics)
    if batch_semantics != "staged_plan":
        return base_schema, prompt, ev_key, None

    schema = copy.deepcopy(base_schema)
    schema["required"] = [*schema["required"], "then"]
    schema["properties"]["then"] = {
        "anyOf": [
            {"type": "string", "minLength": 1, "maxLength": _DEFERRED_PLAN_MAX_CHARS},
            {"type": "null"},
        ]
    }
    return schema, prompt, ev_key, "then"


def validate_structured_decision(
    raw_text: Any,
    *,
    finish_reason: str | None,
    tools: Sequence[dict[str, Any]],
    tool_calls_emitted: Sequence[Any] = (),
    stage1_schema: str = "standard",
    batch_semantics: str = "default",
) -> ValidatedDecision:
    """Strictly parse and validate Stage-1 structured JSON decision against declared tool schemas."""
    schema, _, ev_key, defer_key = _stage1_schema_spec(stage1_schema, batch_semantics=batch_semantics)
    if finish_reason != "stop" or tool_calls_emitted:
        return ValidatedDecision(
            ok=False,
            error_kind="incomplete_plan",
            error_detail=f"finish_reason={finish_reason!r}, tool_calls={len(tool_calls_emitted)}",
        )
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ValidatedDecision(ok=False, error_kind="incomplete_plan", error_detail="empty decision content")

    try:
        parsed = json.loads(raw_text, parse_constant=_reject_constant, parse_float=_finite_float,
                            object_pairs_hook=_unique_keys)
    except (ValueError, TypeError, RecursionError) as exc:
        return ValidatedDecision(ok=False, error_kind="invalid_decision_json", error_detail=str(exc))

    expected_keys = {"status", "answer", "calls"}
    if ev_key is not None:
        expected_keys.add(ev_key)
    if defer_key is not None:
        expected_keys.add(defer_key)
    if not isinstance(parsed, dict) or set(parsed) != expected_keys:
        return ValidatedDecision(
            ok=False,
            error_kind="invalid_decision_schema",
            error_detail=f"decision must have exact keys {sorted(expected_keys)}",
        )

    evidence_text: str | None = None
    if ev_key is not None:
        raw_ev = parsed[ev_key]
        limit = schema["properties"][ev_key]["maxLength"]
        if not isinstance(raw_ev, str) or not raw_ev.strip() or len(raw_ev) > limit:
            return ValidatedDecision(
                ok=False,
                error_kind="invalid_decision_schema",
                error_detail=f"{ev_key!r} must be a nonempty string of at most {limit} characters",
            )
        evidence_text = raw_ev.strip()

    deferred_text: str | None = None
    if defer_key is not None:
        raw_def = parsed[defer_key]
        if raw_def is not None:
            if not isinstance(raw_def, str) or not raw_def.strip() or len(raw_def) > _DEFERRED_PLAN_MAX_CHARS:
                return ValidatedDecision(
                    ok=False,
                    error_kind="invalid_decision_schema",
                    error_detail=f"{defer_key!r} must be null or a nonempty string of at most {_DEFERRED_PLAN_MAX_CHARS} characters",
                )
            deferred_text = raw_def.strip()

    status = parsed["status"]
    answer = parsed["answer"]
    raw_calls = parsed["calls"]
    if status not in ("completed", "action_required") or not isinstance(raw_calls, list):
        return ValidatedDecision(ok=False, error_kind="invalid_decision_schema", error_detail="bad status or calls")

    if status == "completed":
        if raw_calls or not isinstance(answer, str) or not answer.strip() or deferred_text is not None:
            return ValidatedDecision(
                ok=False,
                error_kind="invalid_decision_schema",
                error_detail="completed requires nonempty string answer, empty calls, and null then",
            )
        clean = {"status": "completed", "answer": answer.strip(), "calls": []}
        return ValidatedDecision(
            ok=True,
            status="completed",
            answer=answer.strip(),
            calls=[],
            canonical_json=json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
            evidence=evidence_text,
            deferred_plan=None,
        )

    # action_required
    if answer is not None or not raw_calls:
        return ValidatedDecision(
            ok=False,
            error_kind="invalid_decision_schema",
            error_detail="action_required requires answer=null and nonempty calls",
        )

    tool_schemas: dict[str, dict[str, Any]] = {}
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            tool_schemas[fn["name"]] = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}

    validated_calls: list[list[Any]] = []
    norm_calls = []
    for item in raw_calls:
        if not isinstance(item, dict) or set(item) != {"name", "arguments"}:
            return ValidatedDecision(
                ok=False,
                error_kind="invalid_tool_call",
                error_detail="each call must have exact keys {name, arguments}",
            )
        name = item["name"]
        args = item["arguments"]
        if not isinstance(name, str) or name not in tool_schemas:
            return ValidatedDecision(ok=False, error_kind="invalid_tool_call", error_detail=f"unknown tool {name!r}")
        arg_err = _validate_tool_arguments(args, tool_schemas[name])
        if arg_err is not None:
            return ValidatedDecision(ok=False, error_kind="invalid_tool_call", error_detail=f"{name}: {arg_err}")
        validated_calls.append([name, args])
        norm_calls.append({"name": name, "arguments": args})

    clean = {"status": "action_required", "answer": None, "calls": norm_calls}
    return ValidatedDecision(
        ok=True,
        status="action_required",
        answer=None,
        calls=validated_calls,
        canonical_json=json.dumps(clean, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        evidence=evidence_text,
        deferred_plan=deferred_text,
    )


def serialize_decision_to_message(
    decision: ValidatedDecision,
    *,
    seen_ids: set[str] | frozenset[str] | None = None,
    reasoning_content: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Group C executor: deterministically convert a validated decision into an OpenAI assistant message."""
    if not decision.ok:
        raise ValueError(f"cannot serialize invalid decision: {decision.error_kind}")
    if decision.status == "completed":
        msg: dict[str, Any] = {"role": "assistant", "content": decision.answer, "tool_calls": []}
        if reasoning_content:
            msg["reasoning_content"] = reasoning_content
        return msg, "stop"

    used = set(seen_ids) if seen_ids is not None else set()
    serialized = []
    counter = 0
    for name, args in decision.calls:
        while f"det_call_{counter}" in used:
            counter += 1
        cid = f"det_call_{counter}"
        used.add(cid)
        counter += 1
        serialized.append(
            {
                "id": cid,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False),
                },
            }
        )
    msg = {"role": "assistant", "content": None, "tool_calls": serialized}
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content
    return msg, "tool_calls"


STAGE1_EFFORTS = ("high", "low", "off", "max")


def build_stage1_decision_request(
    base_request: dict[str, Any],
    *,
    use_response_format: bool = True,
    stage1_effort: str | None = None,
    stage1_schema: str = "standard",
    batch_semantics: str = "default",
    preserve_history_thinking: bool | None = None,
    constrained_json: bool = False,
    ephemeral_tail: bool = False,
) -> dict[str, Any]:
    """Build Stage-1 structured decision request preserving 100% intact history and sampling."""
    if constrained_json and not use_response_format:
        raise ValueError("constrained_json requires use_response_format=True")
    schema_obj, prompt_text, _, _ = _stage1_schema_spec(stage1_schema, batch_semantics=batch_semantics)
    req = copy.deepcopy(base_request)
    req["messages"].append({"role": "user", "content": prompt_text})
    req["tool_choice"] = "none"
    if preserve_history_thinking is not None and not isinstance(preserve_history_thinking, bool):
        raise ValueError("preserve_history_thinking must be a boolean or None")
    if stage1_effort is not None or preserve_history_thinking is not None or constrained_json or ephemeral_tail:
        kwargs = dict(req.get("chat_template_kwargs") or {})
        if stage1_effort is not None:
            if stage1_effort not in STAGE1_EFFORTS:
                raise ValueError(f"unsupported stage1_effort {stage1_effort!r}; expected one of {STAGE1_EFFORTS}")
            if stage1_effort == "off":
                req.pop("reasoning_effort", None)
                kwargs.pop("thinking_effort", None)
                kwargs["enable_thinking"] = False
            else:
                req["reasoning_effort"] = stage1_effort
                kwargs["enable_thinking"] = True
                kwargs["thinking_effort"] = stage1_effort
        if preserve_history_thinking is not None:
            kwargs["preserve_history_thinking"] = preserve_history_thinking
        if constrained_json:
            kwargs["constrained_json"] = True
        if ephemeral_tail:
            kwargs["ephemeral_tail"] = True
        req["chat_template_kwargs"] = kwargs
    if use_response_format:
        req["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "agent_decision", "strict": True, "schema": schema_obj},
        }
    return req


def build_group_a_execute_request(base_request: dict[str, Any], decision: ValidatedDecision) -> dict[str, Any]:
    """Group A Stage 2: intact full history + lightweight Stage-1 plan (no verbose thinking replay)."""
    req = copy.deepcopy(base_request)
    req.pop("response_format", None)
    req.pop("tool_choice", None)
    req["messages"].extend([
        {"role": "user", "content": STAGE1_DECISION_PROMPT},
        {"role": "assistant", "content": decision.canonical_json},
        {
            "role": "user",
            "content": (
                "[Stage 2: Execute Plan]\n"
                "Emit ONLY the exact tool call(s) planned in your JSON decision above."
            ),
        },
    ])
    return req


def build_group_b_execute_request(base_request: dict[str, Any], decision: ValidatedDecision) -> dict[str, Any]:
    """Group B Stage 2: isolated execution context with ONLY structured plan + tool schemas."""
    req = copy.deepcopy(base_request)
    req.pop("response_format", None)
    req.pop("tool_choice", None)
    req["messages"] = [
        {"role": "system", "content": ISOLATED_EXECUTOR_SYSTEM},
        {"role": "user", "content": f"Execute this exact tool-call plan:\n{decision.canonical_json}"},
    ]
    return req


def execution_matches_decision(
    decision: ValidatedDecision,
    actions: Sequence[Sequence[Any]],
    text: str,
    finish: str | None,
) -> bool:
    if not decision.ok:
        return False
    if decision.status == "completed":
        return not actions and finish == "stop" and text.strip() == (decision.answer or "").strip()
    # Task grading may allow reordered parallel calls. A faithful serializer
    # must also preserve the order of the plan, argument types, and no prose.
    return (
        finish == "tool_calls" and not text.strip()
        and json.dumps(actions, sort_keys=True) == json.dumps(decision.calls, sort_keys=True)
    )


def _run_stage1(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    base_request: dict[str, Any],
    *,
    use_response_format: bool = True,
    controls: dict[str, Any] | None = None,
    stage1_effort: str | None = None,
    stage1_schema: str = "standard",
    batch_semantics: str = "default",
    preserve_history_thinking: bool | None = None,
    constrained_json: bool = False,
    ephemeral_tail: bool = False,
) -> dict[str, Any]:
    controls = controls or {}
    req = dict(
        build_stage1_decision_request(
            base_request,
            use_response_format=use_response_format,
            stage1_effort=stage1_effort,
            stage1_schema=stage1_schema,
            batch_semantics=batch_semantics,
            preserve_history_thinking=preserve_history_thinking,
            constrained_json=constrained_json,
            ephemeral_tail=ephemeral_tail,
        ),
        **controls,
    )
    t0 = time.monotonic()
    try:
        doc = post(req)
        choice = doc["choices"][0]
        usage = doc["usage"]
        msg = choice["message"]
        raw_text = msg.get("content")
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        finish = choice.get("finish_reason")
        emitted_calls = msg.get("tool_calls") or []
        validated = validate_structured_decision(
            raw_text,
            finish_reason=finish,
            tools=base_request.get("tools") or [],
            tool_calls_emitted=emitted_calls,
            stage1_schema=stage1_schema,
            batch_semantics=batch_semantics,
        )
        return {
            "validated": validated,
            "raw_text": raw_text,
            "reasoning_content": reasoning,
            "finish_reason": finish,
            "emitted_tool_calls": emitted_calls,
            "prompt_tokens": usage["prompt_tokens"],
            "cached_tokens": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
            "completion_tokens": usage["completion_tokens"],
            "wall_s": round(time.monotonic() - t0, 4),
            "error": None,
        }
    except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
        wall = round(time.monotonic() - t0, 4)
        return {
            "validated": ValidatedDecision(ok=False, error_kind="transport_or_runtime_error", error_detail=str(exc)),
            "raw_text": None,
            "reasoning_content": None,
            "finish_reason": None,
            "emitted_tool_calls": [],
            "prompt_tokens": 0,
            "cached_tokens": None,
            "completion_tokens": 0,
            "wall_s": wall,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_scenario_abc(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    scenario: asp.ProtocolScenario,
    *,
    use_response_format: bool = True,
    controls: dict[str, Any] | None = None,
    stage1_effort: str | None = None,
    stage1_schema: str = "standard",
    batch_semantics: str = "default",
    preserve_history_thinking: bool | None = None,
    constrained_json: bool = False,
    ephemeral_tail: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 ONCE and execute Groups A, B, and C from the exact same decision."""
    controls = controls or {}
    s1 = _run_stage1(
        post,
        scenario.request,
        use_response_format=use_response_format,
        controls=controls,
        stage1_effort=stage1_effort,
        stage1_schema=stage1_schema,
        batch_semantics=batch_semantics,
        preserve_history_thinking=preserve_history_thinking,
        constrained_json=constrained_json,
        ephemeral_tail=ephemeral_tail,
    )
    decision: ValidatedDecision = s1["validated"]

    # Grade Stage-1 decision itself directly against scenario ground truth.
    if decision.ok:
        d_finish = "stop" if decision.status == "completed" else "tool_calls"
        d_failure = asp.classify_failure(scenario, decision.calls, decision.answer or "", d_finish)
        decision_passed = d_failure is None
    else:
        d_failure = decision.error_kind
        decision_passed = False

    decision_info = {
        "ok": decision.ok,
        "status": decision.status,
        "answer": decision.answer,
        "calls": decision.calls,
        "evidence": decision.evidence,
        "deferred_plan": decision.deferred_plan,
        "passed": decision_passed,
        "failure_kind": d_failure,
        "error_detail": decision.error_detail,
        "prompt_tokens": s1["prompt_tokens"],
        "completion_tokens": s1["completion_tokens"],
        "wall_s": s1["wall_s"],
    }

    arms_out: dict[str, dict[str, Any]] = {}
    seen_ids = {
        c["id"]
        for m in scenario.request["messages"]
        for c in (m.get("tool_calls") or [])
        if isinstance(c, dict) and isinstance(c.get("id"), str)
    }

    for arm in EXECUTION_ARMS:
        base_row: dict[str, Any] = {
            "scenario_id": scenario.scenario_id,
            "category": scenario.category,
            "cycles": scenario.cycles,
            "arm": arm,
            "stage1_completion_tokens": s1["completion_tokens"],
            "stage1_wall_s": s1["wall_s"],
            "stage2_completion_tokens": 0,
            "stage2_wall_s": 0.0,
            "stage2_calls": 0,
            "total_completion_tokens": s1["completion_tokens"],
            "total_wall_s": s1["wall_s"],
            "execution_matches_decision": False,
            "passed": False,
            "failure_kind": d_failure,
        }
        if not decision.ok:
            arms_out[arm] = base_row
            continue

        # Completed decisions short-circuit Stage 2 for all three arms (zero extra execution call!).
        if decision.status == "completed" or arm == "C_deterministic_serialize":
            t2 = time.monotonic()
            msg, finish = serialize_decision_to_message(decision, seen_ids=set(seen_ids))
            s2_wall = round(time.monotonic() - t2, 6)
            actions = vi.canonical_call(msg)
            text = msg.get("content") or ""
            failure = asp.classify_failure(scenario, actions, text, finish)
            base_row.update(
                actions=actions,
                text=text,
                finish=finish,
                stage2_wall_s=s2_wall,
                total_wall_s=round(s1["wall_s"] + s2_wall, 4),
                execution_matches_decision=execution_matches_decision(decision, actions, text, finish),
                failure_kind=failure,
                passed=failure is None,
            )
            arms_out[arm] = base_row
            continue

        # Group A or Group B Stage-2 LLM execution (only reached when decision.status == "action_required").
        s2_req_raw = (
            build_group_a_execute_request(scenario.request, decision)
            if arm == "A_full_history_plan"
            else build_group_b_execute_request(scenario.request, decision)
        )
        s2_req = dict(s2_req_raw, **controls)
        t2 = time.monotonic()
        try:
            doc2 = post(s2_req)
            s2_wall = round(time.monotonic() - t2, 4)
            choice2 = doc2["choices"][0]
            usage2 = doc2["usage"]
            msg2 = choice2["message"]
            actions2 = vi.canonical_call(msg2)
            text2 = msg2.get("content") or ""
            finish2 = choice2.get("finish_reason")
            failure2 = asp.classify_failure(scenario, actions2, text2, finish2)
            base_row.update(
                actions=actions2,
                text=text2,
                finish=finish2,
                stage2_prompt_tokens=usage2["prompt_tokens"],
                stage2_completion_tokens=usage2["completion_tokens"],
                stage2_wall_s=s2_wall,
                stage2_calls=1,
                total_completion_tokens=s1["completion_tokens"] + usage2["completion_tokens"],
                total_wall_s=round(s1["wall_s"] + s2_wall, 4),
                execution_matches_decision=execution_matches_decision(decision, actions2, text2, finish2),
                failure_kind=failure2,
                passed=failure2 is None,
            )
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            s2_wall = round(time.monotonic() - t2, 4)
            base_row.update(
                error=f"{type(exc).__name__}: {exc}",
                stage2_wall_s=s2_wall,
                stage2_calls=1,
                total_wall_s=round(s1["wall_s"] + s2_wall, 4),
                failure_kind="transport_or_runtime_error",
            )
        arms_out[arm] = base_row

    return {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "cycles": scenario.cycles,
        "decision": decision_info,
        "arms": arms_out,
    }


def _history_cache_key(messages: Sequence[dict[str, Any]]) -> str:
    """Normalize random IDs without merging distinct model-visible histories."""
    id_map: dict[str, str] = {}
    normalized = copy.deepcopy(messages)
    for m in normalized:
        if m.get("role") == "assistant" and not m.get("content"):
            m["content"] = ""
        for c in m.get("tool_calls") or []:
            cid = c["id"]
            c["id"] = id_map.setdefault(cid, f"id_{len(id_map)}")
            # Kimi renders arguments in input order, retaining number spelling.
            # Whitespace around the single string in a fixture is immaterial.
            fn = c["function"]
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    obj = json.loads(args, object_pairs_hook=_unique_keys)
                except ValueError:
                    continue
                if isinstance(obj, dict) and all(isinstance(v, str) for v in obj.values()):
                    args = obj
            if isinstance(args, dict):
                fn["arguments"] = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        if m.get("role") == "tool":
            cid = str(m.get("tool_call_id") or "")
            m["tool_call_id"] = id_map.get(cid, cid)
    return json.dumps(normalized, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _build_case_request(model: str, case: vth.Case | hw.TypedCase) -> dict[str, Any]:
    if isinstance(case, hw.TypedCase):
        return hw.build_typed_request(model, case)
    base_req = vth.request(model, "plain", case)
    if isinstance(case, asp.CrossTaskCase) and case.prior_conversation:
        base_req["messages"] = [
            base_req["messages"][0],
            *copy.deepcopy(case.prior_conversation),
            *base_req["messages"][1:],
        ]
    return base_req


def _decision_passes_step(decision, case, step):
    if not decision.ok:
        return False
    if not step:
        return decision.status == "completed" and decision.answer == case.answer
    if isinstance(case, hw.TypedCase):
        expected = sorted(hw.canonical_typed_call_key(name, args) for name, args, _ in step)
        got = sorted(hw.canonical_typed_call_key(name, args) for name, args in decision.calls)
        return decision.status == "action_required" and got == expected
    expected = [[name, {case.tools[name][0]: value}] for name, value, _ in step]
    return (decision.status == "action_required"
            and sorted(map(json.dumps, decision.calls)) == sorted(map(json.dumps, expected)))


def _match_step_results(
    msg: dict[str, Any],
    actions: Sequence[Sequence[Any]],
    case: vth.Case | hw.TypedCase,
    step: Sequence[Any],
    seen: set[str],
) -> list[dict[str, Any]] | None:
    """Validate emitted tool calls against a step and return synthetic tool results on exact match."""
    if isinstance(case, hw.TypedCase):
        tool_schemas = {
            t["function"]["name"]: t["function"].get("parameters", {})
            for t in case.tools
        }
        pending_typed = {hw.canonical_typed_call_key(name, args): output for name, args, output in step}
        if len(pending_typed) != len(step):
            raise ValueError("ambiguous duplicate in expected typed tool batch")
        results: list[dict[str, Any]] = []
        used = set(seen)
        for call, (name, args) in zip(msg.get("tool_calls") or [], actions):
            cid = call.get("id")
            if not isinstance(cid, str) or not cid or cid in used or name not in tool_schemas:
                return None
            if not isinstance(args, dict) or _validate_tool_arguments(args, tool_schemas[name]) is not None:
                return None
            key = hw.canonical_typed_call_key(name, args)
            if key not in pending_typed:
                return None
            used.add(cid)
            results.append({"role": "tool", "tool_call_id": cid, "content": pending_typed.pop(key)})
        if pending_typed or len(results) != len(step):
            return None
        seen.update(used)
        return results

    pending = {(name, val): output for name, val, output in step}
    results = []
    used = set(seen)
    for call, (name, args) in zip(msg.get("tool_calls") or [], actions):
        cid = call.get("id")
        if not isinstance(cid, str) or not cid or cid in used or name not in case.tools:
            return None
        arg_key = case.tools[name][0]
        if not isinstance(args, dict) or set(args) != {arg_key} or not isinstance(args[arg_key], str):
            return None
        if (name, args[arg_key]) not in pending:
            return None
        used.add(cid)
        results.append({"role": "tool", "tool_call_id": cid, "content": pending.pop((name, args[arg_key]))})
    if pending or len(results) != len(step):
        return None
    seen.update(used)
    return results


def _valid_cached_tokens(prompt: Any, cached: Any) -> int | None:
    if type(prompt) is int and type(cached) is int and 0 <= cached <= prompt and prompt > 0:
        return cached
    return None


def _aggregate_cache_metrics(turns_by_case: Sequence[Sequence[dict[str, Any]]]) -> dict[str, Any]:
    """Report token-weighted hits only when the entire measured subset has valid usage."""
    def aggregate(start: int):
        turns = [t for group in turns_by_case for t in group[start:]]
        prompt_sum = cached_sum = 0
        complete = bool(turns)
        for turn in turns:
            prompt = turn.get("prompt_tokens", turn.get("input"))
            if type(prompt) is not int or prompt <= 0:
                return len(turns), None, None, None
            prompt_sum += prompt
            cached = _valid_cached_tokens(prompt, turn.get("cached_tokens", turn.get("cached")))
            if cached is None:
                complete = False
            else:
                cached_sum += cached
        if not complete:
            return len(turns), prompt_sum, None, None
        return len(turns), prompt_sum, cached_sum, round(cached_sum / prompt_sum, 4)

    _, prompt, cached, rate = aggregate(0)
    n2, prompt2, cached2, rate2 = aggregate(1)
    return {
        "total_prompt_tokens": prompt,
        "total_cached_tokens": cached,
        "total_uncached_prompt_tokens": prompt - cached if cached is not None else None,
        "prefix_cache_hit_rate": rate,
        "turn2plus_turns": n2,
        "turn2plus_prompt_tokens": prompt2,
        "turn2plus_cached_tokens": cached2,
        "turn2plus_cache_hit_rate": rate2,
    }


def replay_raw_workflow_case(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    case: vth.Case | hw.TypedCase,
    *,
    controls: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run raw baseline multi-step replay for either a vth.Case or a multi-arg TypedCase."""
    if not isinstance(case, hw.TypedCase):
        return asp.replay_workflow_case(post, model, "raw", case, controls=controls)
    controls = controls or {}
    req = dict(hw.build_typed_request(model, case), **controls)
    history = req["messages"]
    seen = {c["id"] for m in history for c in m.get("tool_calls", [])}
    seen.update(case.id_prefix + str(i) for i in range(sum(map(len, case.past))))
    turns: list[dict[str, Any]] = []
    for step in [*case.required, []]:
        start = time.monotonic()
        turn: dict[str, Any] = {"passed": False, "summary_chars": 0, "summary_skipped": False}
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
                break
            if finish != "tool_calls" or len(actions) != len(step):
                break
            results = _match_step_results(msg, actions, case, step, seen)
            if results is None:
                break
            turn["passed"] = True
            history.extend([msg, *results])
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            turn["error"] = f"{type(exc).__name__}: {exc}"
            break
    passed = all(t["passed"] for t in turns) and len(turns) == len(case.required) + 1
    return {
        "arm": "raw",
        "wire_format": "user",
        "turns": turns,
        "passed": passed,
        "diagnostic": None,
        "cache": _aggregate_cache_metrics([turns]),
    }


def replay_workflow_abc(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    case: vth.Case | hw.TypedCase,
    *,
    use_response_format: bool = True,
    controls: dict[str, Any] | None = None,
    arms: Sequence[str] = EXECUTION_ARMS,
    stage1_effort: str | None = None,
    stage1_schema: str = "standard",
    batch_semantics: str = "default",
    preserve_history_thinking: bool | None = None,
    constrained_json: bool = False,
    ephemeral_tail: bool = False,
) -> dict[str, Any]:
    """Multi-step workflow replay across selected arms sharing Stage-1 decisions on identical histories.

    Supported arms include EXECUTION_ARMS plus C_ephemeral_plan (Stage-1 planning stays in an
    ephemeral decision context; main history keeps exact serialized tool calls and tool results
    without backfilling Stage-1 planning reasoning_content).
    """
    controls = controls or {}
    valid_arms = set(WORKFLOW_ARMS_WITH_EPHEMERAL)
    for arm in arms:
        if arm not in valid_arms:
            raise ValueError(f"unknown execution arm: {arm!r}")
    base_req = _build_case_request(model, case)

    stage1_cache: dict[str, dict[str, Any]] = {}
    arms_out: dict[str, dict[str, Any]] = {}

    for arm in arms:
        req = copy.deepcopy(base_req)
        history = req["messages"]
        seen = {c["id"] for m in history for c in m.get("tool_calls", [])}
        seen.update(case.id_prefix + str(i) for i in range(sum(map(len, case.past))))
        turns = []
        stage1_toks = 0
        stage2_toks = 0
        stage1_wall = 0.0
        stage2_wall = 0.0
        stage2_calls = 0

        for step in [*case.required, []]:
            cur_req = dict(req, messages=list(history))
            key = _history_cache_key(history)
            if key not in stage1_cache:
                stage1_cache[key] = _run_stage1(
                    post,
                    cur_req,
                    use_response_format=use_response_format,
                    controls=controls,
                    stage1_effort=stage1_effort,
                    stage1_schema=stage1_schema,
                    batch_semantics=batch_semantics,
                    preserve_history_thinking=preserve_history_thinking,
                    constrained_json=constrained_json,
                    ephemeral_tail=ephemeral_tail,
                )
                stage1_cache[key]["index"] = len(stage1_cache)
            s1 = stage1_cache[key]
            decision: ValidatedDecision = s1["validated"]
            stage1_toks += s1["completion_tokens"]
            stage1_wall += s1["wall_s"]
            s1_pt = s1.get("prompt_tokens")
            s1_ct = _valid_cached_tokens(s1_pt, s1.get("cached_tokens"))

            turn: dict[str, Any] = {
                "passed": False,
                "decision_ok": decision.ok,
                "decision_status": decision.status,
                "decision_passed": _decision_passes_step(decision, case, step),
                "decision_calls": decision.calls,
                "decision_answer": decision.answer,
                "decision_evidence": decision.evidence,
                "decision_deferred_plan": decision.deferred_plan,
                "parallel_required": len(step) > 1,
                "stage1_index": s1["index"],
                "prompt_tokens": s1_pt,
                "cached_tokens": s1_ct,
                "uncached_prompt_tokens": s1_pt - s1_ct if s1_ct is not None else None,
                "stage1_tokens": s1["completion_tokens"],
                "stage2_tokens": 0,
                "execution_matches_decision": False,
            }
            turns.append(turn)

            if not decision.ok:
                turn["error"] = f"{decision.error_kind}: {decision.error_detail}"
                rc_str = s1.get("reasoning_content") or ""
                turn["stage1_diagnostics"] = {
                    "finish_reason": s1.get("finish_reason"),
                    "raw_text": s1.get("raw_text"),
                    "reasoning_chars": len(rc_str),
                    "reasoning_tail": rc_str[-400:],
                    "emitted_tool_calls": s1.get("emitted_tool_calls") or [],
                }
                break

            if decision.status == "completed" or arm in ("C_deterministic_serialize", EPHEMERAL_PLAN_ARM):
                t2 = time.monotonic()
                rc = None if arm == EPHEMERAL_PLAN_ARM else s1["reasoning_content"]
                msg, finish = serialize_decision_to_message(
                    decision, seen_ids=seen, reasoning_content=rc
                )
                actions = vi.canonical_call(msg)
                text = msg.get("content") or ""
                stage2_wall += time.monotonic() - t2
            else:
                s2_req = dict(
                    build_group_a_execute_request(cur_req, decision)
                    if arm == "A_full_history_plan"
                    else build_group_b_execute_request(cur_req, decision),
                    **controls,
                )
                t2 = time.monotonic()
                stage2_calls += 1
                try:
                    doc2 = post(s2_req)
                    choice2 = doc2["choices"][0]
                    usage2 = doc2["usage"]
                    stage2_toks += usage2["completion_tokens"]
                    turn["stage2_tokens"] = usage2["completion_tokens"]
                    msg = choice2["message"]
                    finish = choice2.get("finish_reason")
                    actions = vi.canonical_call(msg)
                    text = msg.get("content") or ""
                except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
                    turn["error"] = f"{type(exc).__name__}: {exc}"
                    break
                finally:
                    stage2_wall += time.monotonic() - t2

            turn["calls"] = actions
            turn["text"] = text
            turn["stop"] = finish
            turn["execution_matches_decision"] = execution_matches_decision(decision, actions, text, finish)

            if not step:
                turn["passed"] = (
                    not actions
                    and finish == "stop"
                    and isinstance(text, str)
                    and text.strip() == case.answer
                )
                break

            if finish != "tool_calls" or len(actions) != len(step):
                break

            results = _match_step_results(msg, actions, case, step, seen)
            if results is None:
                break
            turn["passed"] = True
            history.extend([msg, *results])

        arms_out[arm] = {
            "arm": arm,
            "passed": all(t["passed"] for t in turns) and len(turns) == len(case.required) + 1,
            "turns": turns,
            "stage1_completion_tokens": stage1_toks,
            "stage2_completion_tokens": stage2_toks,
            "total_completion_tokens": stage1_toks + stage2_toks,
            "stage1_wall_s": round(stage1_wall, 4),
            "stage2_wall_s": round(stage2_wall, 4),
            "total_wall_s": round(stage1_wall + stage2_wall, 4),
            "stage2_calls": stage2_calls,
            "cache": _aggregate_cache_metrics([turns]),
        }

    return {"arms": arms_out, "unique_stage1_calls": len(stage1_cache)}


def summarize_abc_comparison(
    abc_results: Sequence[dict[str, Any]],
    *,
    raw_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute decision accuracy, execution consistency, parallel rate, closing cost & e2e cost."""
    total = len(abc_results)
    if total == 0:
        raise ValueError("abc_results must be nonempty")

    dec_passed = sum(1 for r in abc_results if r["decision"]["passed"])
    dec_valid_action = [r for r in abc_results if r["decision"]["ok"] and r["decision"]["status"] == "action_required"]
    dec_valid_all = [r for r in abc_results if r["decision"]["ok"]]
    parallel_items = [r for r in abc_results if r["category"] == "parallel"]
    completed_items = [r for r in abc_results if r["category"] == "task_completed"]

    raw_wall = sum(float(r.get("wall_s") or 0) for r in raw_rows or [])
    raw_completed_tokens = None
    if raw_rows:
        raw_comp = [r for r in raw_rows if r.get("category") == "task_completed"]
        if raw_comp:
            raw_completed_tokens = sum(int(r.get("completion_tokens") or 0) for r in raw_comp)

    arms_summary: dict[str, Any] = {}
    for arm in EXECUTION_ARMS:
        rows = [r["arms"][arm] for r in abc_results]
        action_matches = sum(1 for r in dec_valid_action if r["arms"][arm]["execution_matches_decision"])
        all_matches = sum(1 for r in dec_valid_all if r["arms"][arm]["execution_matches_decision"])
        par_passed = sum(1 for r in parallel_items if r["arms"][arm]["passed"])
        closing_tokens = sum(int(r["arms"][arm]["total_completion_tokens"]) for r in completed_items)
        closing_ratio = (
            round(closing_tokens / raw_completed_tokens, 4)
            if raw_completed_tokens and raw_completed_tokens > 0
            else None
        )
        gate = asp.evaluate_protocol_gate(raw_rows, rows) if raw_rows is not None else None
        arms_summary[arm] = {
            "passed": sum(1 for r in rows if r["passed"]),
            "total": total,
            "execution_consistency": round(action_matches / len(dec_valid_action), 4) if dec_valid_action else None,
            "overall_execution_consistency": round(all_matches / len(dec_valid_all), 4) if dec_valid_all else None,
            "parallel_complete_rate": round(par_passed / len(parallel_items), 4) if parallel_items else None,
            "closing_output_tokens": closing_tokens,
            "closing_token_ratio_vs_raw": closing_ratio,
            "wall_ratio_vs_raw": (round(sum(r["total_wall_s"] for r in rows) / raw_wall, 4)
                                  if raw_wall else None),
            "stage1_completion_tokens": sum(int(r["stage1_completion_tokens"]) for r in rows),
            "stage2_completion_tokens": sum(int(r["stage2_completion_tokens"]) for r in rows),
            "total_completion_tokens": sum(int(r["total_completion_tokens"]) for r in rows),
            "stage1_wall_s": round(sum(float(r["stage1_wall_s"]) for r in rows), 4),
            "stage2_wall_s": round(sum(float(r["stage2_wall_s"]) for r in rows), 4),
            "total_wall_s": round(sum(float(r["total_wall_s"]) for r in rows), 4),
            "stage2_calls": sum(int(r["stage2_calls"]) for r in rows),
            "gate": gate,
        }

    return {
        "total": total,
        "decision_passed": dec_passed,
        "decision_accuracy": round(dec_passed / total, 4),
        "raw_closing_output_tokens": raw_completed_tokens,
        "arms": arms_summary,
    }


def summarize_workflows(cases, results, raw, *, arms: Sequence[str] | None = None):
    """Charge each arm its own decision cost, including plans shared with another arm."""
    if not cases or set(cases) != set(results) or set(cases) != set(raw):
        raise ValueError("expected paired raw and A/B/C results for every workflow")
    raw_case_tokens = {name: sum(t.get("generated", 0) for t in raw[name]["turns"]) for name in cases}
    raw_case_wall = {name: sum(t.get("wall", 0) for t in raw[name]["turns"]) for name in cases}
    raw_wall = sum(raw_case_wall.values())
    raw_total_tokens = sum(raw_case_tokens.values())
    raw_cache = _aggregate_cache_metrics([raw[name]["turns"] for name in cases])
    terminal = [name for name, case in cases.items() if not case.required]
    baseline = {name: raw_case_tokens[name] for name in terminal}
    parallel = [(n, i) for n, case in cases.items() for i, step in enumerate(case.required) if len(step) > 1]
    if arms is None:
        first_arms = set(next(iter(results.values()))["arms"])
        arms_to_use = [a for a in WORKFLOW_ARMS_WITH_EPHEMERAL if a in first_arms]
    else:
        arms_to_use = list(arms)
    summary = {}
    for arm in arms_to_use:
        group = {name: r["arms"][arm] for name, r in results.items()}
        turns = [t for r in group.values() for t in r["turns"]]
        actions = [t for t in turns if t["decision_ok"] and t["decision_status"] == "action_required"]
        closing = {name: group[name]["total_completion_tokens"] for name in terminal}
        wall = sum(r["total_wall_s"] for r in group.values())
        total_tokens = sum(r["total_completion_tokens"] for r in group.values())
        common = [name for name in cases if raw[name].get("passed") and group[name].get("passed")]
        common_arm_tokens = sum(group[name]["total_completion_tokens"] for name in common)
        common_raw_tokens = sum(raw_case_tokens[name] for name in common)
        common_arm_wall = sum(group[name]["total_wall_s"] for name in common)
        common_raw_wall = sum(raw_case_wall[name] for name in common)
        # A missed prerequisite cannot shrink the denominator of the parallel measure.
        together = sum(i < len(group[n]["turns"]) and group[n]["turns"][i]["passed"] for n, i in parallel)
        summary[arm] = {
            "passed": sum(r["passed"] for r in group.values()),
            "total": len(group),
            "decision_accuracy": round(sum(t["decision_passed"] for t in turns) / len(turns), 4),
            "execution_consistency": (round(sum(t["execution_matches_decision"] for t in actions) / len(actions), 4)
                                      if actions else None),
            "parallel_complete_rate": round(together / len(parallel), 4) if parallel else None,
            "closing_output_tokens": sum(closing.values()),
            "closing_ratios": {n: round(v / baseline[n], 4) if baseline[n] else None for n, v in closing.items()},
            "closing_token_ratio_vs_raw": (round(sum(closing.values()) / sum(baseline.values()), 4)
                                           if baseline and all(baseline.values()) else None),
            "raw_total_completion_tokens": raw_total_tokens,
            "raw_total_wall_s": round(raw_wall, 4),
            "total_token_ratio_vs_raw": round(total_tokens / raw_total_tokens, 4) if raw_total_tokens else None,
            "wall_ratio_vs_raw": round(wall / raw_wall, 4) if raw_wall else None,
            "common_passed_vs_raw": {
                "count": len(common),
                "cases": common,
                "arm_completion_tokens": common_arm_tokens,
                "raw_completion_tokens": common_raw_tokens,
                "token_ratio_vs_raw": (
                    round(common_arm_tokens / common_raw_tokens, 4) if common_raw_tokens else None
                ),
                "arm_wall_s": round(common_arm_wall, 4),
                "raw_wall_s": round(common_raw_wall, 4),
                "wall_ratio_vs_raw": (
                    round(common_arm_wall / common_raw_wall, 4) if common_raw_wall else None
                ),
            },
            "gate": asp.evaluate_workflow_gate(raw, group),
            "cache": _aggregate_cache_metrics([group[name]["turns"] for name in cases]),
            "raw_cache": raw_cache,
            **{metric: sum(r[metric] for r in group.values()) for metric in (
                "stage1_completion_tokens", "stage2_completion_tokens", "total_completion_tokens",
                "stage1_wall_s", "stage2_wall_s", "total_wall_s", "stage2_calls",
            )},
        }
    return summary


def summarize_common_passed_runs(
    named_runs: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Compare completion tokens and wall time on the exact intersection of tasks passed by ALL runs."""
    if not named_runs:
        raise ValueError("named_runs must be nonempty")
    first_keys = set(next(iter(named_runs.values())))
    if not first_keys or any(set(rows) != first_keys for rows in named_runs.values()):
        raise ValueError("all runs must cover the exact same nonempty case set")

    def row_tokens(row: dict[str, Any]) -> int:
        if "total_completion_tokens" in row:
            return int(row["total_completion_tokens"])
        return sum(int(t.get("generated", 0)) for t in row.get("turns", []))

    def row_wall(row: dict[str, Any]) -> float:
        if "total_wall_s" in row:
            return float(row["total_wall_s"])
        return sum(float(t.get("wall", 0.0)) for t in row.get("turns", []))

    ordered = sorted(first_keys)
    common = [name for name in ordered if all(rows[name].get("passed") for rows in named_runs.values())]
    runs_out: dict[str, Any] = {}
    for label, rows in named_runs.items():
        runs_out[label] = {
            "passed": sum(1 for name in ordered if rows[name].get("passed")),
            "total": len(ordered),
            "all_completion_tokens": sum(row_tokens(rows[name]) for name in ordered),
            "all_wall_s": round(sum(row_wall(rows[name]) for name in ordered), 4),
            "common_completion_tokens": sum(row_tokens(rows[name]) for name in common),
            "common_wall_s": round(sum(row_wall(rows[name]) for name in common), 4),
        }
    return {
        "common_count": len(common),
        "total_cases": len(ordered),
        "common_cases": common,
        "runs": runs_out,
    }


def build_paired_thinking_backfill_cases() -> dict[str, vth.Case]:
    """Return the four strictly paired Turn-1 cases where A closed and C re-queried on Turn 2."""
    unseen = asp.build_unseen_workflow_cases()
    return {
        "edit_then_retest_legitimate": unseen["edit_then_retest_legitimate"],
        "missing_field_fallback": unseen["missing_field_fallback"],
        "parallel_shard_aggregate": unseen["parallel_shard_aggregate"],
        "jobs3/queued": vth.job_cases(3)["queued"],
    }


def build_split_separate_case() -> dict[str, vth.Case]:
    """Return jobs3/split separately because Turn-1 actions differ between A and C."""
    return {"jobs3/split": vth.job_cases(3)["split"]}


def build_reasoning_continuity_cases() -> dict[str, vth.Case]:
    """Return genuinely unseen 2-3 step multi-hop workflows that stress-test cross-turn state retention.

    Designed specifically to verify that leaving Stage-1 planning in an ephemeral context
    (C_ephemeral_plan) does NOT cause any intelligence regression when Turn 2/3 must carry
    discovered arguments, verify prior observations, or combine arithmetic across turns.
    """
    return {
        "multihop_config_drift": vth.Case(
            goal=(
                "Verify production socket alignment. First call read_manifest for env 'prod' to get "
                "target_port and expected_sha. Next call check_socket for that exact port. "
                "If the observed sha matches expected_sha, reply with only MATCH; otherwise reply MISMATCH."
            ),
            tools={
                "read_manifest": ("env", "Return target_port and expected_sha for a deployment environment."),
                "check_socket": ("port", "Return listening status and active sha for a TCP port."),
            },
            decision="I will inspect the deployment manifest and socket state.",
            past=[
                [("read_manifest", "staging", "target_port=8080, expected_sha=dead")],
                [("check_socket", "8080", "listening sha=dead")],
            ],
            required=[
                [("read_manifest", "prod", "target_port=8443, expected_sha=a9f2")],
                [("check_socket", "8443", "listening sha=a9f2")],
            ],
            answer="MATCH",
            id_prefix="cfg_",
        ),
        "multihop_sequential_sum": vth.Case(
            goal=(
                "Compute the total counter for region 'north'. First call fetch_shard_index for region 'north' "
                "to obtain active_node and base_offset. Then call read_counter for that active_node to get delta. "
                "Reply with only the integer sum base_offset + delta."
            ),
            tools={
                "fetch_shard_index": ("region", "Return active_node and base_offset for a region."),
                "read_counter": ("node", "Return the current integer delta for a shard node."),
            },
            decision="I will fetch the shard index and read the node counter.",
            past=[
                [("fetch_shard_index", "south", "active_node=n2, base_offset=5")],
                [("read_counter", "n2", "delta=7")],
                [("fetch_shard_index", "south", "active_node=n2, base_offset=5")],
                [("read_counter", "n2", "delta=7")],
            ],
            required=[
                [("fetch_shard_index", "north", "active_node=n7, base_offset=14")],
                [("read_counter", "n7", "delta=29")],
            ],
            answer="43",
            id_prefix="shd_",
        ),
        "multihop_failover_with_distractor_history": vth.Case(
            goal=(
                "Find the healthy latency for service 'billing'. First call get_route_table for service 'billing'. "
                "If primary is down, call probe_region for the listed failover region (do not re-probe old regions). "
                "Reply with only the integer latency_ms value."
            ),
            tools={
                "get_route_table": ("service", "Return primary and failover regions for a service."),
                "probe_region": ("region", "Return health and latency_ms for a region."),
            },
            decision="I will check the route table and probe the active region.",
            past=[
                [("get_route_table", "legacy", "primary=us-east, failover=none")],
                [("probe_region", "us-east", "timeout")],
                [("probe_region", "us-east", "timeout")],
                [("probe_region", "us-east", "timeout")],
            ],
            required=[
                [("get_route_table", "billing", "primary=down, failover=eu-west")],
                [("probe_region", "eu-west", "healthy latency_ms=18")],
            ],
            answer="18",
            id_prefix="rt_",
        ),
        "multihop_patch_poll_verify": vth.Case(
            goal=(
                "Stage and verify the auth patch. First call apply_patch for module 'auth' to get staged_rev. "
                "Then call verify_rev for that staged_rev. While status is pending, poll verify_rev for the same rev "
                "again without re-applying the patch. Once status is passed, reply with only the integer score."
            ),
            tools={
                "apply_patch": ("module", "Stage a module patch and return staged_rev."),
                "verify_rev": ("rev", "Return verification status and score for a staged revision."),
            },
            decision="I will apply the patch and check verification status.",
            past=[
                [("verify_rev", "r40", "status=failed score=0")],
            ],
            required=[
                [("apply_patch", "auth", "staged_rev=r42")],
                [("verify_rev", "r42", "status=pending")],
                [("verify_rev", "r42", "status=passed score=91")],
            ],
            answer="91",
            id_prefix="pat_",
        ),
    }


def build_extended_unseen_cases() -> dict[str, vth.Case]:
    """Return 6 harder unseen workflows covering conditional parallel fan-out, error recovery,
    stale cache invalidation, 4-step chains, arithmetic branching, and cross-turn state transforms."""
    return {
        "unseen_conditional_parallel_sum": vth.Case(
            goal=(
                "Compute the total canary shard load. First call get_cluster_mode for env 'canary'. "
                "When mode is dual, query EVERY listed shard in parallel using read_shard and reply "
                "with only the integer sum of their loads."
            ),
            tools={
                "get_cluster_mode": ("env", "Return mode and comma-separated shard names for an environment."),
                "read_shard": ("shard", "Return the integer load for a named shard."),
            },
            decision="I will check the cluster mode and read the required shards.",
            past=[
                [("get_cluster_mode", "dev", "mode=single shards=gray")],
                [("read_shard", "gray", "load=11")],
            ],
            required=[
                [("get_cluster_mode", "canary", "mode=dual shards=blue,green")],
                [("read_shard", "blue", "load=22"), ("read_shard", "green", "load=35")],
            ],
            answer="57",
            id_prefix="cpar_",
        ),
        "unseen_error_recovery_fallback": vth.Case(
            goal=(
                "Retrieve a valid database checksum. First call query_mirror for node 'db1'. "
                "If it reports an error with a fallback_node, immediately query_mirror for that fallback_node "
                "instead of retrying the failed node. Reply with only the integer checksum."
            ),
            tools={
                "query_mirror": ("node", "Return ok checksum or error with fallback_node for a mirror node."),
            },
            decision="I will query the mirror node and follow fallback instructions on error.",
            past=[
                [("query_mirror", "db0", "ok checksum=101")],
                [("query_mirror", "db0", "ok checksum=101")],
            ],
            required=[
                [("query_mirror", "db1", "error=corrupt fallback_node=db3")],
                [("query_mirror", "db3", "ok checksum=409")],
            ],
            answer="409",
            id_prefix="errf_",
        ),
        "unseen_stale_cache_invalidation": vth.Case(
            goal=(
                "Report a fresh metric for service 'search'. If the latest observation is stale=true, "
                "first call purge_cache for that service, then call read_metric again to obtain a fresh "
                "value (stale=false). Reply with only the fresh integer value."
            ),
            tools={
                "read_metric": ("svc", "Return stale flag, epoch, and integer value for a service."),
                "purge_cache": ("svc", "Purge cached metrics for a service and return the new epoch."),
            },
            decision="I will purge the stale cache and re-read the fresh metric.",
            past=[
                [("read_metric", "search", "stale=true epoch=8 value=120")],
            ],
            required=[
                [("purge_cache", "search", "purged epoch=9")],
                [("read_metric", "search", "stale=false epoch=9 value=88")],
            ],
            answer="88",
            id_prefix="inv_",
        ),
        "unseen_four_step_pipeline": vth.Case(
            goal=(
                "Resolve ticket 'T7'. Step 1: call fetch_ticket for id 'T7' to get host. "
                "Step 2: call check_host for that host. If disk=full, call expand_volume for the listed volume, "
                "then call check_host on the same host again to confirm disk=ok. "
                "Reply with only the final integer free_gb."
            ),
            tools={
                "fetch_ticket": ("id", "Return owner and host for a ticket id."),
                "check_host": ("host", "Return disk status and volume or free_gb for a host."),
                "expand_volume": ("volume", "Expand a storage volume and return expanded_gb."),
            },
            decision="I will follow the ticket remediation workflow step by step.",
            past=[
                [("fetch_ticket", "T1", "owner=ops, host=h1")],
                [("check_host", "h1", "disk=ok, free_gb=32")],
            ],
            required=[
                [("fetch_ticket", "T7", "owner=ops, host=h9")],
                [("check_host", "h9", "disk=full, volume=vol4")],
                [("expand_volume", "vol4", "expanded_gb=64")],
                [("check_host", "h9", "disk=ok, free_gb=64")],
            ],
            answer="64",
            id_prefix="pipe4_",
        ),
        "unseen_deduction_weighted_threshold": vth.Case(
            goal=(
                "Select the better node between 'n1' and 'n2' and fetch its access token. "
                "First call get_metrics for both 'n1' and 'n2' in parallel. "
                "Compute score = 3 * cpu_free - 2 * io_wait for each node. "
                "Call get_token ONLY for the node with the strictly higher score, then reply with only the token string."
            ),
            tools={
                "get_metrics": ("node", "Return cpu_free and io_wait integers for a node."),
                "get_token": ("node", "Return the access token string for a node."),
            },
            decision="I will measure both nodes in parallel, compute their scores, and fetch the winner's token.",
            past=[
                [("get_metrics", "n0", "cpu_free=5, io_wait=1")],
            ],
            required=[
                [("get_metrics", "n1", "cpu_free=10, io_wait=9"), ("get_metrics", "n2", "cpu_free=8, io_wait=2")],
                [("get_token", "n2", "token=K81")],
            ],
            answer="K81",
            id_prefix="dedw_",
        ),
        "unseen_deduction_state_transform": vth.Case(
            goal=(
                "Compute the transformed vault value for zone 'z1'. "
                "Step 1: call get_seed for zone 'z1' to get integer seed and mode. "
                "Step 2: compute target_slot = 20 - seed if mode is invert, else seed + 5; "
                "call read_slot with target_slot as a decimal string. "
                "Step 3: reply with only the integer result val - seed."
            ),
            tools={
                "get_seed": ("zone", "Return seed integer and transform mode for a zone."),
                "read_slot": ("slot", "Return integer val stored in a slot."),
            },
            decision="I will fetch the seed, compute the target slot, and evaluate val - seed.",
            past=[
                [("get_seed", "z0", "seed=4, mode=shift")],
                [("read_slot", "9", "val=30")],
            ],
            required=[
                [("get_seed", "z1", "seed=7, mode=invert")],
                [("read_slot", "13", "val=55")],
            ],
            answer="48",
            id_prefix="deds_",
        ),
    }


# Unrelated descriptive prose. Avoid cues about success or tool use, and avoid
# short repeated phrases in a measurement of history imitation.
_NEUTRAL_PROSE = (
    "The upper slopes of the valley are covered with pale green grass. "
    "A few silver birches lean over the stream, their leaves bright against the dark water. "
    "On the far bank a gravel path curves behind a belt of pines and rises towards a low ridge. "
    "A narrow band of sunlight lies across the fields below. The air smells of damp earth and moss. "
    "At the edge of the forest a wren moves among the branches of an old hazel tree. "
    "Thin clouds stretch over the hills in long uneven lines. Their shadows drift over the meadow "
    "and the small stone bridge near the bend in the river. A blue door faces the lane beside a "
    "red brick house. In the garden there are lavender bushes, a pear tree and a shallow pool. "
    "Yellow petals float on its surface. Beyond the garden wall wild mint grows between flat stones. "
    "A breeze from the west carries the sound of bells across the water. Swallows fly low over the "
    "reeds. The roofs of the village are a mixture of dark slate and clay tiles. From the hilltop "
    "the distant coastline looks like a narrow ribbon of sand under the grey evening sky. "
    "Small waves break around the rocks in the bay. The tide leaves delicate patterns in the sand "
    "and a few strands of brown seaweed along the shore. "
)


def build_neutral_matched_reasoning(
    target: str,
    *,
    token_len: Callable[[str], int] | None = None,
) -> str:
    """Calibrate a neutral passage. Only full prompt counts can confirm the match."""
    if not target:
        return ""
    measure = token_len or len
    want = measure(target)
    if want <= 0:
        return ""
    text = _NEUTRAL_PROSE
    while measure(text) < want:
        if len(text) > 64 * max(len(target), len(_NEUTRAL_PROSE)):
            raise ValueError("cannot calibrate exact neutral length")
        text += _NEUTRAL_PROSE
    if token_len is None:
        return text[:want]
    # A word may span several BPE tokens. Search character boundaries and
    # verify rather than accepting the closest shorter or longer passage.
    lo, hi = 0, len(text)
    while lo <= hi:
        mid = (lo + hi) // 2
        size = measure(text[:mid])
        if size == want:
            return text[:mid]
        if size < want:
            lo = mid + 1
        else:
            hi = mid - 1
    for end in range(max(1, lo - 32), min(len(text), lo + 32) + 1):
        if measure(text[:end]) == want:
            return text[:end]
    raise ValueError("cannot calibrate exact neutral length")


def _tool_results_for_step(
    msg: dict[str, Any],
    actions: Sequence[Sequence[Any]],
    case: vth.Case,
    step: Sequence[tuple[str, str, str]],
    seen: set[str],
) -> list[dict[str, Any]] | None:
    pending = {(name, val): output for name, val, output in step}
    results = []
    used = set(seen)
    for call, (name, args) in zip(msg.get("tool_calls") or [], actions):
        cid = call.get("id")
        if not isinstance(cid, str) or not cid or cid in used or name not in case.tools:
            return None
        arg_key = case.tools[name][0]
        if not isinstance(args, dict) or set(args) != {arg_key} or not isinstance(args[arg_key], str):
            return None
        if (name, args[arg_key]) not in pending:
            return None
        used.add(cid)
        results.append({"role": "tool", "tool_call_id": cid, "content": pending.pop((name, args[arg_key]))})
    if pending or len(results) != len(step):
        return None
    return results


def _canonical_call_multiset(calls: Sequence[Sequence[Any]]) -> list[str]:
    return sorted(json.dumps(c, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for c in calls)


def _turn1_non_reasoning_key(msg: dict[str, Any], results: Sequence[dict[str, Any]]) -> str:
    """Canonical key for Turn-1 assistant message + tool results ignoring reasoning_content and call IDs."""
    m = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
    m.setdefault("role", "assistant")
    return _history_cache_key([m, *results])


def run_thinking_backfill_crossover(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    case: vth.Case,
    *,
    use_response_format: bool = True,
    controls: dict[str, Any] | None = None,
    token_len: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Double-crossover Turn-1 reasoning_content backfill ablation on a 1-step-then-answer case."""
    if len(case.required) != 1:
        raise ValueError(f"thinking backfill crossover expects 1 required tool step, got {len(case.required)}")
    controls = controls or {}
    base_req = vth.request(model, "plain", case)
    if isinstance(case, asp.CrossTaskCase) and case.prior_conversation:
        base_req["messages"] = [base_req["messages"][0], *copy.deepcopy(case.prior_conversation), *base_req["messages"][1:]]
    seen = {c["id"] for m in base_req["messages"] for c in m.get("tool_calls", [])}
    seen.update(case.id_prefix + str(i) for i in range(sum(map(len, case.past))))

    # 1. Shared Turn-1 Stage-1 decision.
    s1 = _run_stage1(post, base_req, use_response_format=use_response_format, controls=controls)
    t1_dec: ValidatedDecision = s1["validated"]
    t1_step = case.required[0]
    t1_dec_ok = _decision_passes_step(t1_dec, case, t1_step)

    out: dict[str, Any] = {
        "turn1_decision_ok": t1_dec.ok,
        "turn1_decision_passed": t1_dec_ok,
        "turn1_stage1_reasoning_chars": len(s1["reasoning_content"] or ""),
        "turn1_strictly_paired": False,
        "arms": {},
    }
    if not t1_dec_ok:
        for arm in THINKING_BACKFILL_ARMS:
            out["arms"][arm] = {"passed": False, "skipped_reason": "turn1_decision_failed"}
        return out

    c_msg_stage1, _ = serialize_decision_to_message(
        t1_dec, seen_ids=seen, reasoning_content=s1["reasoning_content"] or ""
    )
    c_msg_stage1["reasoning_content"] = s1["reasoning_content"] or ""
    c_actions = vi.canonical_call(c_msg_stage1)
    c_results = _tool_results_for_step(c_msg_stage1, c_actions, case, t1_step, seen)
    assert c_results is not None

    # 2. Run Group A Turn-1 Stage 2 to verify whether Turn-1 actions/content/results strictly pair with C.
    a_s2_req = dict(build_group_a_execute_request(base_req, t1_dec), **controls)
    a_msg: dict[str, Any] | None = None
    a_results: list[dict[str, Any]] | None = None
    a_paired = False
    a_thought = ""
    try:
        doc_a = post(a_s2_req)
        ch_a = doc_a["choices"][0]
        cand_a = ch_a["message"]
        a_actions = vi.canonical_call(cand_a)
        a_finish = ch_a.get("finish_reason")
        out["turn1_a_calls"] = a_actions
        out["turn1_a_finish"] = a_finish
        if a_finish == "tool_calls" and not (cand_a.get("content") or ""):
            a_results = _tool_results_for_step(cand_a, a_actions, case, t1_step, seen)
            if (
                a_results is not None
                and _turn1_non_reasoning_key(cand_a, a_results) == _turn1_non_reasoning_key(c_msg_stage1, c_results)
            ):
                a_msg = cand_a
                a_thought = a_msg.get("reasoning_content") or a_msg.get("reasoning") or ""
                c_thought = c_msg_stage1["reasoning_content"]
                a_paired = bool(a_thought.strip() and c_thought.strip() and a_thought != c_thought)
                if not a_paired:
                    out["turn1_a_error"] = "missing or identical reasoning"
    except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
        out["turn1_a_error"] = f"{type(exc).__name__}: {exc}"

    out["turn1_strictly_paired"] = a_paired
    out["turn1_a_stage2_reasoning_chars"] = len(a_thought) if a_msg else None

    t1_call_multiset = _canonical_call_multiset(t1_dec.calls)

    def eval_turn2(arm_name: str, turn1_msg: dict[str, Any], turn1_res: list[dict[str, Any]]) -> dict[str, Any]:
        req2 = copy.deepcopy(base_req)
        req2["messages"].extend([copy.deepcopy(turn1_msg), *copy.deepcopy(turn1_res)])
        s2 = _run_stage1(post, req2, use_response_format=use_response_format, controls=controls)
        d2: ValidatedDecision = s2["validated"]
        passed = d2.ok and d2.status == "completed" and (d2.answer or "").strip() == case.answer
        repeated_t1 = (
            d2.ok
            and d2.status == "action_required"
            and _canonical_call_multiset(d2.calls) == t1_call_multiset
        )
        return {
            "arm": arm_name,
            "passed": passed,
            "turn2_decision_ok": d2.ok,
            "turn2_status": d2.status,
            "turn2_answer": d2.answer,
            "turn2_calls": d2.calls,
            "turn2_repeated_turn1_action": repeated_t1,
            "turn1_reasoning_chars": len(turn1_msg.get("reasoning_content") or ""),
            "turn2_prompt_tokens": s2["prompt_tokens"],
            "turn2_completion_tokens": s2["completion_tokens"],
            "turn2_wall_s": s2["wall_s"],
            "error": s2["error"] or (d2.error_detail if not d2.ok else None),
        }

    # Always run C_stage1_thinking, C_empty_thinking, and C_neutral_matched_len (works even on unpaired jobs3/split!).
    c_msg_empty = copy.deepcopy(c_msg_stage1)
    c_msg_empty.pop("reasoning", None)
    c_msg_empty["reasoning_content"] = ""
    c_msg_neutral = copy.deepcopy(c_msg_stage1)
    c_msg_neutral.pop("reasoning", None)
    c_msg_neutral["reasoning_content"] = build_neutral_matched_reasoning(
        s1["reasoning_content"] or "", token_len=token_len
    )
    out["arms"]["C_stage1_thinking"] = eval_turn2("C_stage1_thinking", c_msg_stage1, c_results)
    out["arms"]["C_empty_thinking"] = eval_turn2("C_empty_thinking", c_msg_empty, c_results)
    out["arms"]["C_neutral_matched_len"] = eval_turn2("C_neutral_matched_len", c_msg_neutral, c_results)

    if a_paired and a_msg is not None and a_results is not None:
        c_msg_a_rc = copy.deepcopy(c_msg_stage1)
        c_msg_a_rc.pop("reasoning", None)
        c_msg_a_rc["reasoning_content"] = a_thought
        a_msg_c_rc = copy.deepcopy(a_msg)
        a_msg_c_rc.pop("reasoning", None)
        a_msg_c_rc["reasoning_content"] = s1["reasoning_content"] or ""
        out["arms"]["C_with_A_stage2_thinking"] = eval_turn2("C_with_A_stage2_thinking", c_msg_a_rc, c_results)
        out["arms"]["A_reference"] = eval_turn2("A_reference", a_msg, a_results)
        out["arms"]["A_with_C_stage1_thinking"] = eval_turn2("A_with_C_stage1_thinking", a_msg_c_rc, a_results)
    else:
        for arm in ("C_with_A_stage2_thinking", "A_reference", "A_with_C_stage1_thinking"):
            out["arms"][arm] = {"arm": arm, "passed": False, "skipped_reason": "turn1_not_paired"}

    base_pt = out["arms"]["C_stage1_thinking"].get("turn2_prompt_tokens")
    if isinstance(base_pt, int):
        for arm_row in out["arms"].values():
            pt = arm_row.get("turn2_prompt_tokens")
            if isinstance(pt, int):
                arm_row["prompt_token_delta_vs_c_stage1"] = pt - base_pt

    return out


def summarize_thinking_backfill(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize strictly paired cases separately from unpaired cases (such as jobs3/split)."""
    paired_names = [name for name, r in results.items() if r.get("turn1_strictly_paired")]
    unpaired_names = [name for name, r in results.items() if not r.get("turn1_strictly_paired")]

    def agg(names: Sequence[str], arms_list: Sequence[str]) -> dict[str, Any]:
        out = {}
        for arm in arms_list:
            rows = [results[n]["arms"][arm] for n in names if arm in results[n]["arms"] and "skipped_reason" not in results[n]["arms"][arm]]
            if arm == "C_neutral_matched_len":
                before = len(rows)
                rows = [r for r in rows if r.get("prompt_token_delta_vs_c_stage1") == 0
                        and (r.get("turn2_prompt_tokens") or 0) > 0]
            out[arm] = {
                "passed": sum(1 for r in rows if r.get("passed")),
                "total": len(rows),
                "turn2_repeated_turn1_count": sum(1 for r in rows if r.get("turn2_repeated_turn1_action")),
                "total_turn2_completion_tokens": sum(int(r.get("turn2_completion_tokens") or 0) for r in rows),
            }
            if arm == "C_neutral_matched_len":
                out[arm]["unmatched_or_unverified"] = before - len(rows)
        return out

    return {
        "paired_cases": paired_names,
        "unpaired_cases": unpaired_names,
        "paired_summary": agg(paired_names, THINKING_BACKFILL_ARMS),
        "unpaired_c_summary": agg(
            unpaired_names, ("C_stage1_thinking", "C_empty_thinking", "C_neutral_matched_len")
        ),
    }


def build_off_missed_cases(*, include_high_missed: bool = False) -> dict[str, vth.Case]:
    """Return the 3 Turn-1 cases where Stage-1 effort='off' regressed vs 'high' (optionally +2 high-missed)."""
    cases: dict[str, vth.Case] = {
        "multihop_config_drift": build_reasoning_continuity_cases()["multihop_config_drift"],
        "jobs3/missing": vth.job_cases(3)["missing"],
        "order/next": vth.order_cases()["next"],
    }
    if include_high_missed:
        cases["deploy_rollout_wait"] = asp.build_unseen_workflow_cases()["deploy_rollout_wait"]
        cases["unseen_stale_cache_invalidation"] = build_extended_unseen_cases()["unseen_stale_cache_invalidation"]
    return cases


_HISTORY_ISOLATION_SPECS: tuple[tuple[str, str, bool | None], ...] = (
    ("high_history_visible", "high", None),
    ("high_history_hidden", "high", False),
    ("off_history_hidden", "off", None),
    ("off_history_visible", "off", True),
)


def run_history_mode_isolation(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    model: str,
    case: vth.Case,
    *,
    use_response_format: bool = True,
    controls: dict[str, Any] | None = None,
    stage1_schema: str = "standard",
    constrained_json: bool = False,
) -> dict[str, Any]:
    """2x2 Turn-1 factorial separating historical <think> visibility from current-turn reasoning mode.

    Uses Kimi chat_template_kwargs['preserve_history_thinking'] without mutating messages so
    high_history_hidden and off_history_hidden render identical history tokens (no empty <think> tags),
    while high_history_visible and off_history_visible render identical historical <think> blocks.
    """
    controls = controls or {}
    base_req = vth.request(model, "plain", case)
    if isinstance(case, asp.CrossTaskCase) and case.prior_conversation:
        base_req["messages"] = [
            base_req["messages"][0],
            *copy.deepcopy(case.prior_conversation),
            *base_req["messages"][1:],
        ]
    step0 = case.required[0] if case.required else []
    has_history_assistant = any(m.get("role") == "assistant" for m in base_req["messages"])
    arms_out: dict[str, dict[str, Any]] = {}

    for arm_name, effort, preserve_hist in _HISTORY_ISOLATION_SPECS:
        s1 = _run_stage1(
            post,
            base_req,
            use_response_format=use_response_format,
            controls=controls,
            stage1_effort=effort,
            stage1_schema=stage1_schema,
            preserve_history_thinking=preserve_hist,
            constrained_json=constrained_json,
        )
        decision: ValidatedDecision = s1["validated"]
        passed = _decision_passes_step(decision, case, step0)
        row: dict[str, Any] = {
            "arm": arm_name,
            "stage1_effort": effort,
            "history_thinking_visible": (effort != "off") if preserve_hist is None else preserve_hist,
            "passed": passed,
            "decision_ok": decision.ok,
            "decision_status": decision.status,
            "decision_calls": decision.calls,
            "decision_answer": decision.answer,
            "decision_evidence": decision.evidence,
            "prompt_tokens": s1["prompt_tokens"],
            "completion_tokens": s1["completion_tokens"],
            "wall_s": s1["wall_s"],
            "error": s1["error"] or (f"{decision.error_kind}: {decision.error_detail}" if not decision.ok else None),
        }
        if not decision.ok:
            rc_str = s1.get("reasoning_content") or ""
            row["stage1_diagnostics"] = {
                "finish_reason": s1.get("finish_reason"),
                "raw_text": s1.get("raw_text"),
                "reasoning_chars": len(rc_str),
                "reasoning_tail": rc_str[-400:],
                "emitted_tool_calls": s1.get("emitted_tool_calls") or [],
            }
        arms_out[arm_name] = row

    pt_hv = arms_out["high_history_visible"]["prompt_tokens"]
    pt_hh = arms_out["high_history_hidden"]["prompt_tokens"]
    pt_oh = arms_out["off_history_hidden"]["prompt_tokens"]
    pt_ov = arms_out["off_history_visible"]["prompt_tokens"]
    delta_high = (pt_hv - pt_hh) if isinstance(pt_hv, int) and isinstance(pt_hh, int) else None
    delta_off = (pt_ov - pt_oh) if isinstance(pt_ov, int) and isinstance(pt_oh, int) else None
    visibility_verified = (
        all(type(n) is int and n > 0 for n in (pt_hv, pt_hh, pt_oh, pt_ov))
        and isinstance(delta_high, int)
        and isinstance(delta_off, int)
        and delta_high > 0
        and delta_off > 0
        and delta_high == delta_off
    ) if has_history_assistant else True

    return {
        "turn1_required_calls": [[name, {case.tools[name][0]: val}] for name, val, _ in step0],
        "turn1_expected_answer": None if step0 else case.answer,
        "has_history_assistant": has_history_assistant,
        "history_tokens_removed_in_high": delta_high,
        "history_tokens_added_in_off": delta_off,
        "history_visibility_verified": visibility_verified,
        "arms": arms_out,
    }


def summarize_history_mode_isolation(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Summarize 2x2 Turn-1 history-thinking-visibility vs current-turn reasoning mode isolation."""
    if not results:
        raise ValueError("results must be nonempty")
    names = list(results)
    arms_summary: dict[str, Any] = {}
    for arm in HISTORY_MODE_ISOLATION_ARMS:
        rows = [results[n]["arms"][arm] for n in names]
        arms_summary[arm] = {
            "passed": sum(1 for r in rows if r.get("passed")),
            "total": len(rows),
            "decision_ok": sum(1 for r in rows if r.get("decision_ok")),
            "total_completion_tokens": sum(int(r.get("completion_tokens") or 0) for r in rows),
            "total_wall_s": round(sum(float(r.get("wall_s") or 0.0) for r in rows), 4),
            "failed_cases": [n for n in names if not results[n]["arms"][arm].get("passed")],
        }
    unverified = [n for n in names if not results[n].get("history_visibility_verified")]
    return {
        "total_cases": len(names),
        "cases": names,
        "all_cases_visibility_verified": not unverified,
        "unverified_cases": unverified,
        "arms": arms_summary,
        "factorial_deltas": {
            "mode_effect_with_visible_history": (
                arms_summary["high_history_visible"]["passed"] - arms_summary["off_history_visible"]["passed"]
            ),
            "mode_effect_with_hidden_history": (
                arms_summary["high_history_hidden"]["passed"] - arms_summary["off_history_hidden"]["passed"]
            ),
            "history_effect_in_high": (
                arms_summary["high_history_visible"]["passed"] - arms_summary["high_history_hidden"]["passed"]
            ),
            "history_effect_in_off": (
                arms_summary["off_history_visible"]["passed"] - arms_summary["off_history_hidden"]["passed"]
            ),
        },
    }


def _make_http_post(base_url: str, key_file: Path | None, ap: argparse.ArgumentParser) -> Callable[[dict[str, Any]], dict[str, Any]]:
    url = urlsplit(base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.path.strip("/"):
        ap.error("expected a server root")
    headers = {"Content-Type": "application/json"}
    if key_file:
        headers["Authorization"] = "Bearer " + key_file.read_text(encoding="utf-8").strip()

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

    return post


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    b = sub.add_parser("build-stage1", help="emit Stage-1 structured decision requests for all 15 matrix scenarios")
    b.add_argument("--model", default="kimi-k3.1-pro")
    b.add_argument("--stage1-effort", choices=STAGE1_EFFORTS)
    b.add_argument("--stage1-schema", choices=STAGE1_SCHEMAS, default="standard")
    b.add_argument("--batch-semantics", choices=BATCH_SEMANTICS, default="default")
    b.add_argument("--history-thinking", choices=("preserve", "hide"))
    b.add_argument("--constrained-json", action="store_true")
    b.add_argument("--ephemeral-tail", action="store_true")
    b.add_argument("--no-response-format", action="store_true")
    b.add_argument("--out", type=Path)

    m = sub.add_parser("run-matrix", help="run raw + shared-decision A/B/C comparison across all 15 scenarios")
    m.add_argument("--base", required=True, help="HTTP server root without /v1")
    m.add_argument("--model", required=True)
    m.add_argument("--stage1-effort", choices=STAGE1_EFFORTS)
    m.add_argument("--stage1-schema", choices=STAGE1_SCHEMAS, default="standard")
    m.add_argument("--batch-semantics", choices=BATCH_SEMANTICS, default="default")
    m.add_argument("--history-thinking", choices=("preserve", "hide"))
    m.add_argument("--constrained-json", action="store_true")
    m.add_argument("--ephemeral-tail", action="store_true")
    m.add_argument("--draft", choices=("on", "off"))
    m.add_argument("--no-response-format", action="store_true")
    m.add_argument("--skip-raw", action="store_true")
    m.add_argument("--key-file", type=Path)
    m.add_argument("--out", type=Path)

    w = sub.add_parser("run-workflows", help="run multi-step A/B/C workflow comparison")
    w.add_argument("--base", required=True, help="HTTP server root without /v1")
    w.add_argument("--model", required=True)
    w.add_argument(
        "--suite",
        required=True,
        choices=(
            "unseen", "jobs1", "jobs3", "jobs8", "order", "transfer",
            "freshness", "parallel_history", "reasoning_continuity", "unseen_hard", "off_missed",
            "holdout_realistic", "holdout_longctx", "dep_discrimination",
        ),
    )
    w.add_argument(
        "--include-ephemeral",
        action="store_true",
        help="also evaluate C_ephemeral_plan (planning stays in ephemeral context; main history keeps real actions+results)",
    )
    w.add_argument(
        "--arms",
        choices=("abc", "abc_ephemeral", "ephemeral_only"),
        help="explicit arm selection (overrides --include-ephemeral; ephemeral_only runs C_ephemeral_plan alone)",
    )
    w.add_argument(
        "--stage1-effort",
        choices=STAGE1_EFFORTS,
        help="override reasoning_effort/thinking strictly on Stage-1 decision calls (baseline is high)",
    )
    w.add_argument(
        "--stage1-schema",
        choices=STAGE1_SCHEMAS,
        default="standard",
        help="Stage-1 JSON decision schema: standard, short_evidence (4-8 tok 'e'), or evidence (15-30 tok 'evidence')",
    )
    w.add_argument(
        "--batch-semantics",
        choices=BATCH_SEMANTICS,
        default="default",
        help="tool batching rule: default (baseline), immediate (immediate independent batch only), or staged_plan (+ 'then' field)",
    )
    w.add_argument(
        "--history-thinking",
        choices=("preserve", "hide"),
        help="explicitly override historical <think> visibility via chat_template_kwargs['preserve_history_thinking']",
    )
    w.add_argument(
        "--constrained-json",
        action="store_true",
        help="enable opt-in token-level JSON Schema constrained decoding on Stage-1 calls",
    )
    w.add_argument(
        "--ephemeral-tail",
        action="store_true",
        help="enable opt-in Kimi ephemeral_tail snapshot protection for the history boundary before Stage-1 prompt",
    )
    w.add_argument(
        "--cache-mode",
        choices=("cold", "warm"),
        default="cold",
        help="metadata tag distinguishing cold-reset runs vs warm multi-turn prefix-reuse runs",
    )
    w.add_argument("--draft", choices=("on", "off"))
    w.add_argument("--no-response-format", action="store_true")
    w.add_argument("--key-file", type=Path)
    w.add_argument("--out", type=Path)

    tb = sub.add_parser("run-thinking-backfill", help="run paired Turn-1 thinking-backfill double-crossover experiment")
    tb.add_argument("--base", required=True, help="HTTP server root without /v1")
    tb.add_argument("--model", required=True)
    tb.add_argument("--include-split", action="store_true", help="also run unpaired jobs3/split separately")
    tb.add_argument("--draft", choices=("on", "off"))
    tb.add_argument("--no-response-format", action="store_true")
    tb.add_argument("--tokenizer-dir", type=Path, help="Kimi checkpoint directory for neutral token calibration")
    tb.add_argument("--key-file", type=Path)
    tb.add_argument("--out", type=Path)

    hi = sub.add_parser(
        "run-history-isolation",
        help="run 2x2 Turn-1 isolation of historical <think> visibility vs current-turn reasoning mode on off-missed cases",
    )
    hi.add_argument("--base", required=True, help="HTTP server root without /v1")
    hi.add_argument("--model", required=True)
    hi.add_argument("--stage1-schema", choices=STAGE1_SCHEMAS, default="standard")
    hi.add_argument("--constrained-json", action="store_true")
    hi.add_argument(
        "--include-high-missed",
        action="store_true",
        help="also include the 2 cases where high failed and off passed",
    )
    hi.add_argument("--draft", choices=("on", "off"))
    hi.add_argument("--no-response-format", action="store_true")
    hi.add_argument("--key-file", type=Path)
    hi.add_argument("--out", type=Path)

    ih = sub.add_parser(
        "inspect-holdout",
        help="emit offline summary of the 12 unseen realistic holdout workflows (categories, tool args, prompt sizes)",
    )
    ih.add_argument("--model", default="kimi-k3.1-pro-v2")
    ih.add_argument("--suite", choices=("holdout_realistic", "holdout_longctx", "dep_discrimination"), default="holdout_realistic")
    ih.add_argument("--out", type=Path)

    args = ap.parse_args(argv)
    use_rf = not getattr(args, "no_response_format", False)
    constrained_json = bool(getattr(args, "constrained_json", False))
    ephemeral_tail = bool(getattr(args, "ephemeral_tail", False))
    if constrained_json and not use_rf:
        ap.error("--constrained-json cannot be combined with --no-response-format")
    hist_flag_raw = getattr(args, "history_thinking", None)
    preserve_hist: bool | None = (
        True if hist_flag_raw == "preserve" else False if hist_flag_raw == "hide" else None
    )

    if args.op == "inspect-holdout":
        cases = (
            hw.build_holdout_longctx_cases()
            if args.suite == "holdout_longctx"
            else hw.build_dep_discrimination_cases()
            if args.suite == "dep_discrimination"
            else hw.build_holdout_realistic_cases()
        )
        rows = []
        for cname, case in cases.items():
            req = hw.build_typed_request(args.model, case)
            req_bytes = len(json.dumps(req["messages"], ensure_ascii=False).encode("utf-8"))
            max_args = max(
                len(t["function"]["parameters"].get("properties", {})) for t in case.tools
            )
            rows.append(
                {
                    "case_id": cname,
                    "category": case.category,
                    "past_turns": len(case.past),
                    "required_steps": len(case.required),
                    "has_parallel_step": any(len(s) > 1 for s in case.required),
                    "num_tools": len(case.tools),
                    "max_tool_params": max_args,
                    "messages_utf8_bytes": req_bytes,
                }
            )
        payload = json.dumps({"suite": args.suite, "count": len(rows), "cases": rows}, ensure_ascii=False, indent=2)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0

    if args.op == "build-stage1":
        scenarios = asp.build_scenario_matrix(model=args.model)
        items = [
            {
                "scenario_id": sc.scenario_id,
                "category": sc.category,
                "cycles": sc.cycles,
                "request": build_stage1_decision_request(
                    sc.request,
                    use_response_format=use_rf,
                    stage1_effort=args.stage1_effort,
                    stage1_schema=args.stage1_schema,
                    batch_semantics=args.batch_semantics,
                    preserve_history_thinking=preserve_hist,
                    constrained_json=constrained_json,
                    ephemeral_tail=ephemeral_tail,
                ),
            }
            for sc in scenarios
        ]
        payload = json.dumps(items, ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0

    post = _make_http_post(args.base, args.key_file, ap)
    controls = {"speculative": args.draft == "on"} if args.draft else {}

    if args.op == "run-matrix":
        scenarios = asp.build_scenario_matrix(model=args.model)
        raw_rows = (
            None
            if args.skip_raw
            else [asp.run_single_protocol_http(post, sc, "raw", controls=controls) for sc in scenarios]
        )
        abc_rows = [
            run_scenario_abc(
                post,
                sc,
                use_response_format=use_rf,
                controls=controls,
                stage1_effort=args.stage1_effort,
                stage1_schema=args.stage1_schema,
                batch_semantics=args.batch_semantics,
                preserve_history_thinking=preserve_hist,
                constrained_json=constrained_json,
                ephemeral_tail=ephemeral_tail,
            )
            for sc in scenarios
        ]
        report = {
            "model": args.model,
            "controls": controls,
            "stage1_effort": args.stage1_effort,
            "stage1_schema": args.stage1_schema,
            "batch_semantics": args.batch_semantics,
            "history_thinking": hist_flag_raw,
            "constrained_json": constrained_json,
            "ephemeral_tail": ephemeral_tail,
            "use_response_format": use_rf,
            "summary": summarize_abc_comparison(abc_rows, raw_rows=raw_rows),
            "raw_rows": raw_rows,
            "results": abc_rows,
        }
    elif args.op == "run-history-isolation":
        cases = build_off_missed_cases(include_high_missed=args.include_high_missed)
        per_case = {
            cname: run_history_mode_isolation(
                post,
                args.model,
                case,
                use_response_format=use_rf,
                controls=controls,
                stage1_schema=args.stage1_schema,
                constrained_json=constrained_json,
            )
            for cname, case in cases.items()
        }
        report = {
            "model": args.model,
            "controls": controls,
            "stage1_schema": args.stage1_schema,
            "constrained_json": constrained_json,
            "include_high_missed": args.include_high_missed,
            "use_response_format": use_rf,
            "summary": summarize_history_mode_isolation(per_case),
            "cases": per_case,
        }
    elif args.op == "run-thinking-backfill":
        token_len = None
        if args.tokenizer_dir:
            tok = asp.ktp._load_kimi_tokenizer(args.tokenizer_dir)
            def count_tokens(text):
                return len(tok.encode(text))
            token_len = count_tokens
        cases = build_paired_thinking_backfill_cases()
        if args.include_split:
            cases.update(build_split_separate_case())
        per_case = {
            cname: run_thinking_backfill_crossover(
                post, args.model, case, use_response_format=use_rf, controls=controls, token_len=token_len
            )
            for cname, case in cases.items()
        }
        report = {
            "model": args.model,
            "controls": controls,
            "use_response_format": use_rf,
            "summary": summarize_thinking_backfill(per_case),
            "cases": per_case,
        }
    else:
        suite_map = {
            "unseen": asp.build_unseen_workflow_cases,
            "jobs1": lambda: vth.job_cases(1),
            "jobs3": lambda: vth.job_cases(3),
            "jobs8": lambda: vth.job_cases(8),
            "order": vth.order_cases,
            "transfer": vth.transfer_cases,
            "freshness": vth.freshness_cases,
            "parallel_history": asp.build_parallel_history_cases,
            "reasoning_continuity": build_reasoning_continuity_cases,
            "unseen_hard": build_extended_unseen_cases,
            "off_missed": build_off_missed_cases,
            "holdout_realistic": hw.build_holdout_realistic_cases,
            "holdout_longctx": hw.build_holdout_longctx_cases,
            "dep_discrimination": hw.build_dep_discrimination_cases,
        }
        if args.arms == "ephemeral_only":
            wf_arms: Sequence[str] = (EPHEMERAL_PLAN_ARM,)
        elif args.arms == "abc_ephemeral" or (args.arms is None and args.include_ephemeral):
            wf_arms = WORKFLOW_ARMS_WITH_EPHEMERAL
        else:
            wf_arms = EXECUTION_ARMS
        cases = suite_map[args.suite]()
        raw = {name: replay_raw_workflow_case(post, args.model, case, controls=controls)
               for name, case in cases.items()}
        per_case = {
            cname: replay_workflow_abc(
                post,
                args.model,
                case,
                use_response_format=use_rf,
                controls=controls,
                arms=wf_arms,
                stage1_effort=args.stage1_effort,
                stage1_schema=args.stage1_schema,
                batch_semantics=args.batch_semantics,
                preserve_history_thinking=preserve_hist,
                constrained_json=constrained_json,
                ephemeral_tail=ephemeral_tail,
            )
            for cname, case in cases.items()
        }
        arm_totals = summarize_workflows(cases, per_case, raw, arms=wf_arms)
        report = {
            "model": args.model,
            "suite": args.suite,
            "arms": list(wf_arms),
            "cache_mode": args.cache_mode,
            "stage1_effort": args.stage1_effort,
            "stage1_schema": args.stage1_schema,
            "batch_semantics": args.batch_semantics,
            "history_thinking": hist_flag_raw,
            "constrained_json": constrained_json,
            "ephemeral_tail": ephemeral_tail,
            "controls": controls,
            "use_response_format": use_rf,
            "summary": arm_totals,
            "cases": per_case,
            "raw": raw,
        }

    payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())

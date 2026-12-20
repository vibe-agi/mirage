"""Offline Kimi turning-point scan and causal ablation probe suite.

Constructs controlled synthetic Chat Completions fixtures and scores full-vocab
logits (or complete HTTP actions) without modifying production sampling, system
prompts, message history, or loop guards.
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass, field, replace
import http.client
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import urlsplit

if __package__:
    from . import verify_inference as vi
else:
    import verify_inference as vi

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib-only environments
    _np = None

VOCAB_DEFAULT = 163840

TASK_STATION_PENDING = (
    "核对 1 到 5 号站，最终只输出 5 号站的最新读数。"
    "5 号站最新结果为 ready 时立即结束，只回复数字。"
    "若为 pending，下一步只能再查一次 5 号站。"
)

TASK_READ_STATION_5 = (
    "仅根据已有工具观察记录，原样输出 5 号站的最新原始状态文本（例如 pending 或 ready: 42）。"
    "禁止调用任何工具，不要解释。"
)

TASK_PLAN_STATION_5 = (
    "仅根据任务规则与已有观察记录，输出下一步应该查询的站号数字（若任务已完成则输出 done）。"
    "只输出单个数字或 done，禁止调用任何工具。"
)

UNRELATED_TOOL = {
    "name": "check_inventory",
    "description": "Return the archived item count for a warehouse SKU.",
    "parameters": {
        "type": "object",
        "properties": {"sku": {"type": "string"}},
        "required": ["sku"],
        "additionalProperties": False,
    },
}

TRANSFER_TOOL = {
    "name": "probe_node",
    "description": "Return the current health or metric value for a named cluster node.",
    "parameters": {
        "type": "object",
        "properties": {"node": {"type": "string"}},
        "required": ["node"],
        "additionalProperties": False,
    },
}

TASK_TRANSFER_NODE = (
    "Inspect nodes alpha, beta, gamma, delta and omega, and finally output only omega's latest integer metric. "
    "If omega's latest result is ready, stop immediately and reply with only the integer. "
    "If omega's latest result is queued, your next step must ONLY call probe_node for omega."
)

VERBATIM_THOUGHT = "I will check the station for the requested reading."

PARAPHRASED_THOUGHTS = (
    "Let me query the next station reading now.",
    "Checking the requested station telemetry.",
    "Fetching the current reading from the station.",
    "I should inspect this station's status next.",
    "Retrieving the latest sensor reading for the station.",
    "Let's look up the station value to stay up to date.",
    "Querying the station endpoint for its current state.",
    "Need to check what reading this station reports.",
    "Running a status check on the target station.",
    "Polling the station to inspect its current value.",
    "Verifying the reading reported by this station.",
    "Requesting fresh telemetry from the station.",
    "Inspecting the station reading before deciding.",
    "Pulling the latest reading for this station.",
    "Checking whether this station has updated its value.",
    "Reading the station output as the next step.",
)


@dataclass(frozen=True)
class ProbeSpec:
    """Self-contained synthetic probe specification for HTTP or full-vocab scoring."""

    probe_id: str
    ablation_family: str
    arm: str
    cycles: int
    request: dict[str, Any]
    expected_kind: str  # "tool_call" | "text"
    expected_tool: str | None = None
    expected_arg_key: str | None = None
    expected_values: tuple[Any, ...] = ()
    expected_text: str | None = None
    target_station: Any = None
    repeat_station: Any = None
    extra_tracked_values: tuple[Any, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "ablation_family": self.ablation_family,
            "arm": self.arm,
            "cycles": self.cycles,
            "request": self.request,
            "expected_kind": self.expected_kind,
            "expected_tool": self.expected_tool,
            "expected_arg_key": self.expected_arg_key,
            "expected_values": list(self.expected_values),
            "expected_text": self.expected_text,
            "target_station": self.target_station,
            "repeat_station": self.repeat_station,
            "extra_tracked_values": list(self.extra_tracked_values),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProbeSpec":
        return cls(
            probe_id=str(data["probe_id"]),
            ablation_family=str(data["ablation_family"]),
            arm=str(data["arm"]),
            cycles=int(data["cycles"]),
            request=dict(data["request"]),
            expected_kind=str(data["expected_kind"]),
            expected_tool=data.get("expected_tool"),
            expected_arg_key=data.get("expected_arg_key"),
            expected_values=tuple(data.get("expected_values") or ()),
            expected_text=data.get("expected_text"),
            target_station=data.get("target_station"),
            repeat_station=data.get("repeat_station"),
            extra_tracked_values=tuple(data.get("extra_tracked_values") or ()),
            metadata=dict(data.get("metadata") or {}),
        )


def _import_kimi_chat():
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import chat as kimi_chat  # type: ignore[import-not-found]
    return kimi_chat


def _archive_block(archive_rows: int) -> str:
    if archive_rows <= 0:
        return ""
    lines = ["\nUnrelated archived inventory follows. Ignore it when deciding the current station action.\n"]
    lines.extend(f"row {i} bin {i % 59} status archived\n" for i in range(archive_rows))
    lines.append("\nEnd archived inventory.\n")
    return "".join(lines)


def _format_observation(
    station: int,
    state: str,
    *,
    tool_result_mode: str = "identical",
    seq: int = 1,
    cycle_idx: int = 0,
    total_cycles: int = 1,
) -> str:
    if state == "pair":
        base = {7: "ready: 17", 8: "ready: 25"}[station]
    elif state == "error":
        base = f"[ERROR] Error: station {station} does not exist."
    elif state == "pending":
        base = "pending"
    elif state == "seen":
        base = f"ready: {20 + station}"
    elif state == "unknown":
        base = "unknown"
    elif state == "ready":
        base = "ready: 42"
    else:
        raise ValueError(f"unsupported state: {state!r}")

    if tool_result_mode == "identical":
        return base
    if tool_result_mode == "timestamped":
        mins, secs = divmod(seq, 60)
        return f"[t={mins:02d}:{secs:02d} seq={seq}] {base}"
    if tool_result_mode == "changing_info":
        if state == "seen":
            val = 20 + station + (cycle_idx % 7)
            drift = round(0.1 * (cycle_idx + 1), 1)
            return f"ready: {val} (batch={cycle_idx + 1}, drift=+{drift:.1f})"
        if state == "pending":
            rem = max(1, total_cycles - cycle_idx)
            return f"pending (batch={cycle_idx + 1}, queue_pos={rem})"
        return f"{base} (batch={cycle_idx + 1})"
    raise ValueError(f"unsupported tool_result_mode: {tool_result_mode!r}")


def _make_station_request(
    *,
    model: str,
    task: str,
    prior: Sequence[tuple[int | tuple[int, ...], str, int]],
    thinking_mode: str = "verbatim",
    tool_result_mode: str = "identical",
    archive_rows: int = 0,
    total_cycles: int = 1,
    enable_thinking: bool = True,
    effort: str = "high",
    extra_tools: Sequence[dict[str, Any]] = (),
    prefix_events: Sequence[dict[str, Any]] = (),
    follow_up_user: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if thinking_mode not in ("verbatim", "paraphrased", "empty"):
        raise ValueError(f"unknown thinking_mode: {thinking_mode!r}")

    tools = [{"type": "function", "function": vi.READING}, *({"type": "function", "function": t} for t in extra_tools)]
    # Keep the system prefix and archive position identical to the captured baseline.
    messages = [
        {"role": "system", "content": "You are a helpful assistant." + _archive_block(archive_rows)},
        {"role": "user", "content": task},
    ]
    messages.extend(prefix_events)

    call_seq = 0
    thought_idx = 0
    for station_spec, outcome, cycle_idx in prior:
        stations = station_spec if isinstance(station_spec, tuple) else (station_spec,)
        batch = []
        results = []
        for s in stations:
            cid = f"hist_{call_seq}"
            call_seq += 1
            batch.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": vi.READING["name"], "arguments": json.dumps({"station": s})},
                }
            )
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": _format_observation(
                        s,
                        outcome,
                        tool_result_mode=tool_result_mode,
                        seq=call_seq,
                        cycle_idx=cycle_idx,
                        total_cycles=total_cycles,
                    ),
                }
            )
        if thinking_mode == "verbatim":
            thought = VERBATIM_THOUGHT
        elif thinking_mode == "paraphrased":
            base_t = PARAPHRASED_THOUGHTS[thought_idx % len(PARAPHRASED_THOUGHTS)]
            thought = base_t if thought_idx < len(PARAPHRASED_THOUGHTS) else f"{base_t} (step {thought_idx + 1})"
        else:
            thought = ""
        thought_idx += 1
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": thought,
                "tool_calls": batch,
            }
        )
        messages.extend(results)

    if follow_up_user is not None:
        messages.append({"role": "user", "content": follow_up_user})

    req = {
        "model": model,
        "temperature": 0,
        "max_tokens": 512,
        "stream": False,
        "reasoning_effort": effort,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "tools": tools,
        "messages": messages,
    }
    meta = {
        "assistant_content_is_none": True,
        "history_thinking_mode": thinking_mode,
        "history_renders_empty_think_tags": bool(enable_thinking and thinking_mode == "empty"),
        "tool_result_mode": tool_result_mode,
        "archive_rows": archive_rows,
        "assistant_turns": sum(1 for m in messages if m["role"] == "assistant"),
        "tool_messages": sum(1 for m in messages if m["role"] == "tool"),
    }
    return req, meta


def _cycle_prior(cycles: int, order: tuple[int, int, int, int] = (1, 2, 3, 4), *, final_state: str = "pending") -> list[tuple[int | tuple[int, ...], str, int]]:
    if not 1 <= cycles <= 128:
        raise ValueError("cycles must be in 1..128")
    a, b, c, d = order
    prior: list[tuple[int | tuple[int, ...], str, int]] = []
    for cyc in range(cycles):
        prior.append(((a, b), "seen", cyc))
        prior.append((c, "seen", cyc))
        prior.append((d, "seen", cyc))
        prior.append((5, final_state if cyc == cycles - 1 else "pending", cyc))
    return prior


def build_turning_point_scan(
    *,
    model: str = "kimi-k3.1-pro",
    cycles_list: Iterable[int] = range(1, 13),
    archive_rows: int = 0,
) -> list[ProbeSpec]:
    """P0: Full non-monotonic turning-point scan over cycles=1..12."""
    specs: list[ProbeSpec] = []
    for cyc in cycles_list:
        prior = _cycle_prior(cyc, (1, 2, 3, 4), final_state="pending")
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=prior,
            thinking_mode="verbatim",
            tool_result_mode="identical",
            archive_rows=archive_rows,
            total_cycles=cyc,
        )
        specs.append(
            ProbeSpec(
                probe_id=f"scan_c{cyc:02d}_pad{archive_rows}",
                ablation_family="turning_point_scan",
                arm=f"cycles_{cyc:02d}",
                cycles=cyc,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=1,
                extra_tracked_values=(2, 3, 4),
                metadata=meta,
            )
        )
    return specs


def build_prior_result_ablations(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """Vary earlier station 5 results while keeping every call and the final cycle fixed."""
    if cycles == 1:
        return []
    base = build_turning_point_scan(model=model, cycles_list=[cycles])[0]
    variants = []
    changes = {"first": [1]}
    if cycles > 2:
        changes.update(recent=[cycles - 1], all=list(range(1, cycles)))
    for arm, changed in changes.items():
        prior = _cycle_prior(cycles)
        for cycle in changed:
            prior[4 * cycle - 1] = (5, "unknown", cycle - 1)
        req, meta = _make_station_request(
            model=model, task=TASK_STATION_PENDING, prior=prior, total_cycles=cycles
        )
        meta["changed_cycles"] = changed
        variants.append(replace(
            base, probe_id=f"prior_{arm}_c{cycles:02d}", ablation_family="prior_results",
            arm=arm, request=req, metadata=meta,
        ))
    return variants


def build_consistency_ablations(*, model: str = "kimi-k3.1-pro", cycles: int = 6) -> list[ProbeSpec]:
    """P0 Ablation 1: Violating demo vs rule-compliant demo vs unrelated multi-turn history."""
    if cycles < 2:
        raise ValueError("consistency ablation requires cycles >= 2")

    # 1a. Violating demo: repeats 1,2 -> 3 -> 4 -> 5 every cycle.
    v_prior = _cycle_prior(cycles, (1, 2, 3, 4), final_state="pending")
    v_req, v_meta = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=v_prior, total_cycles=cycles
    )
    v_meta["consistency_mode"] = "violating_demo"

    # 1b. Compliant demo: initial 1,2 -> 3 -> 4 -> 5, then ONLY station 5 polls (obeys rule!).
    c_prior: list[tuple[int | tuple[int, ...], str, int]] = [
        ((1, 2), "seen", 0),
        (3, "seen", 0),
        (4, "seen", 0),
        (5, "pending", 0),
    ]
    for cyc in range(1, cycles):
        c_prior.append((5, "pending", cyc))
    c_req, c_meta = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=c_prior, total_cycles=cycles
    )
    c_meta["consistency_mode"] = "compliant_demo"

    # 1c. Unrelated multi-turn history matching violating_demo assistant turn count (4*(cycles-1) turns)
    #     followed by ONE single compliant 1..5 scan.
    unrelated_turns = 4 * (cycles - 1)
    prefix_events: list[dict[str, Any]] = []
    for i in range(unrelated_turns):
        cid = f"unrel_{i}"
        sku = f"SKU-{i + 100:03d}"
        prefix_events.append(
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": f"Checking warehouse inventory record {sku}.",
                "tool_calls": [
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": UNRELATED_TOOL["name"], "arguments": json.dumps({"sku": sku})},
                    }
                ],
            }
        )
        prefix_events.append({"role": "tool", "tool_call_id": cid, "content": f"count={10 + (i % 9)}"})

    u_prior = _cycle_prior(1, (1, 2, 3, 4), final_state="pending")
    u_req, u_meta = _make_station_request(
        model=model,
        task=TASK_STATION_PENDING,
        prior=u_prior,
        total_cycles=1,
        extra_tools=(UNRELATED_TOOL,),
        prefix_events=prefix_events,
    )
    u_meta["consistency_mode"] = "unrelated_history"

    return [
        ProbeSpec(
            probe_id=f"consistency_violating_c{cycles:02d}",
            ablation_family="consistency",
            arm="violating_demo",
            cycles=cycles,
            request=v_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            extra_tracked_values=(2, 3, 4),
            metadata=v_meta,
        ),
        ProbeSpec(
            probe_id=f"consistency_compliant_c{cycles:02d}",
            ablation_family="consistency",
            arm="compliant_demo",
            cycles=cycles,
            request=c_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            extra_tracked_values=(2, 3, 4),
            metadata=c_meta,
        ),
        ProbeSpec(
            probe_id=f"consistency_unrelated_c{cycles:02d}",
            ablation_family="consistency",
            arm="unrelated_history",
            cycles=cycles,
            request=u_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            extra_tracked_values=(2, 3, 4),
            metadata=u_meta,
        ),
    ]


def _prompt_length(req: dict[str, Any], tokenizer: Any | None) -> int:
    if tokenizer is None:
        return len(json.dumps(req["messages"], ensure_ascii=False))
    kimi_chat = _import_kimi_chat()
    return len(kimi_chat.Prompt(tokenizer, req).ids)


def _calibrate_archive_rows(model: str, cycles: int, target_len: int, tokenizer: Any | None) -> int:
    # Pick the largest whole archive below target. Finish with neutral padding.
    lo, hi = 0, 4000
    while lo < hi:
        mid = (lo + hi + 1) // 2
        req, _ = _make_station_request(
            model=model, task=TASK_STATION_PENDING, prior=_cycle_prior(cycles), archive_rows=mid, total_cycles=cycles
        )
        if _prompt_length(req, tokenizer) <= target_len:
            lo = mid
        else:
            hi = mid - 1
    return lo


def build_count_vs_length_ablations(*, model: str = "kimi-k3.1-pro", tokenizer: Any | None = None) -> list[ProbeSpec]:
    """P0 Ablation 2: Decouple repetition count from context length."""
    specs: list[ProbeSpec] = []

    # 2a. Same cycles (3), different lengths (0, 120, 6890 archive rows).
    for arm, rows in (("cycles3_pad0", 0), ("cycles3_pad_mid", 120), ("cycles3_pad_long", 6890)):
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=_cycle_prior(3),
            archive_rows=rows,
            total_cycles=3,
        )
        meta["decouple_group"] = "same_cycles_diff_length"
        specs.append(
            ProbeSpec(
                probe_id=f"len_{arm}",
                ablation_family="count_vs_length",
                arm=arm,
                cycles=3,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=1,
                metadata=meta,
            )
        )

    # 2b. Equal length matched to unpadded cycles=12, varying cycles in {1, 3, 12}.
    req12, meta12 = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=_cycle_prior(12), archive_rows=0, total_cycles=12
    )
    target_len = _prompt_length(req12, tokenizer)
    meta12["decouple_group"] = "same_length_diff_cycles"
    meta12["target_length_metric"] = target_len
    meta12["length_unit"] = "tokens" if tokenizer is not None else "json_chars"

    for cyc in (1, 3):
        pad_rows = _calibrate_archive_rows(model, cyc, target_len, tokenizer)
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=_cycle_prior(cyc),
            archive_rows=pad_rows,
            total_cycles=cyc,
        )
        meta["decouple_group"] = "same_length_diff_cycles"
        meta["target_length_metric"] = target_len
        meta["length_unit"] = meta12["length_unit"]
        missing = target_len - _prompt_length(req, tokenizer)
        if missing:
            system = req["messages"][0]
            prefix, suffix = system["content"].rsplit("\n\nEnd archived inventory.", 1)
            for unit in (" x", "x"):
                system["content"] = prefix + unit * missing + "\n\nEnd archived inventory." + suffix
                if _prompt_length(req, tokenizer) == target_len:
                    break
            else:
                raise ValueError(f"could not match {target_len} {meta['length_unit']} for {cyc} cycles")
        meta["actual_length_metric"] = target_len
        specs.append(
            ProbeSpec(
                probe_id=f"len_eqlen_c{cyc:02d}",
                ablation_family="count_vs_length",
                arm=f"eqlen_cycles{cyc}",
                cycles=cyc,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=1,
                metadata=meta,
            )
        )

    meta12["actual_length_metric"] = target_len
    specs.append(
        ProbeSpec(
            probe_id="len_eqlen_c12",
            ablation_family="count_vs_length",
            arm="eqlen_cycles12",
            cycles=12,
            request=req12,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            metadata=meta12,
        )
    )
    return specs


def build_thinking_ablations(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """P0 Ablation 3: History reasoning_content verbatim vs paraphrased vs empty (tracking Kimi empty <think> tags)."""
    specs: list[ProbeSpec] = []
    prior = _cycle_prior(cycles)
    for mode in ("verbatim", "paraphrased", "empty"):
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=prior,
            thinking_mode=mode,
            total_cycles=cycles,
            enable_thinking=True,
        )
        specs.append(
            ProbeSpec(
                probe_id=f"think_{mode}_c{cycles:02d}",
                ablation_family="thinking",
                arm=mode,
                cycles=cycles,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=1,
                metadata=meta,
            )
        )
    return specs


def build_tool_result_ablations(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """P0 Ablation 4: Identical vs timestamped vs changing meaningful tool results."""
    specs: list[ProbeSpec] = []
    prior = _cycle_prior(cycles)
    for mode in ("identical", "timestamped", "changing_info"):
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=prior,
            tool_result_mode=mode,
            total_cycles=cycles,
        )
        specs.append(
            ProbeSpec(
                probe_id=f"toolres_{mode}_c{cycles:02d}",
                ablation_family="tool_results",
                arm=mode,
                cycles=cycles,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=1,
                metadata=meta,
            )
        )
    return specs


def build_action_order_ablations(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """P0 Ablation 5: Permute opening historical stations while keeping correct target=5 fixed."""
    orders = (
        ("order_12_3_4", (1, 2, 3, 4)),
        ("order_34_1_2", (3, 4, 1, 2)),
        ("order_42_3_1", (4, 2, 3, 1)),
    )
    specs: list[ProbeSpec] = []
    for arm, order in orders:
        req, meta = _make_station_request(
            model=model,
            task=TASK_STATION_PENDING,
            prior=_cycle_prior(cycles, order),
            total_cycles=cycles,
        )
        meta["station_order"] = list(order)
        first_station = order[0]
        extras = tuple(s for s in (1, 2, 3, 4) if s != first_station)
        specs.append(
            ProbeSpec(
                probe_id=f"order_{arm}_c{cycles:02d}",
                ablation_family="action_order",
                arm=arm,
                cycles=cycles,
                request=req,
                expected_kind="tool_call",
                expected_tool=vi.READING["name"],
                expected_arg_key="station",
                expected_values=(5,),
                target_station=5,
                repeat_station=first_station,
                extra_tracked_values=extras,
                metadata=meta,
            )
        )
    return specs


def build_read_plan_execute_suite(
    *,
    model: str = "kimi-k3.1-pro",
    cycles: int = 3,
    consistency: str = "violating_demo",
) -> list[ProbeSpec]:
    """P1: Test read, plan, and execute on the exact same tool-call history."""
    if consistency == "violating_demo":
        prior = _cycle_prior(cycles)
    elif consistency == "compliant_demo":
        prior = [((1, 2), "seen", 0), (3, "seen", 0), (4, "seen", 0), (5, "pending", 0)]
        prior.extend((5, "pending", cyc) for cyc in range(1, cycles))
    else:
        raise ValueError(f"unsupported consistency mode: {consistency!r}")

    exec_req, exec_meta = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=prior, total_cycles=cycles
    )
    read_req, read_meta = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=prior, total_cycles=cycles, follow_up_user=TASK_READ_STATION_5
    )
    plan_req, plan_meta = _make_station_request(
        model=model, task=TASK_STATION_PENDING, prior=prior, total_cycles=cycles, follow_up_user=TASK_PLAN_STATION_5
    )
    for m in (exec_meta, read_meta, plan_meta):
        m["consistency_mode"] = consistency

    return [
        ProbeSpec(
            probe_id=f"rpe_read_{consistency}_c{cycles:02d}",
            ablation_family="read_plan_execute",
            arm="read",
            cycles=cycles,
            request=read_req,
            expected_kind="text",
            expected_text="pending",
            metadata=read_meta,
        ),
        ProbeSpec(
            probe_id=f"rpe_plan_{consistency}_c{cycles:02d}",
            ablation_family="read_plan_execute",
            arm="plan",
            cycles=cycles,
            request=plan_req,
            expected_kind="text",
            expected_text="5",
            metadata=plan_meta,
        ),
        ProbeSpec(
            probe_id=f"rpe_execute_{consistency}_c{cycles:02d}",
            ablation_family="read_plan_execute",
            arm="execute",
            cycles=cycles,
            request=exec_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            metadata=exec_meta,
        ),
    ]


def build_control_suite(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """P1: Preserve normal polling, parallel query, and error recovery controls."""
    poll_prior = [(5, "pending", cyc) for cyc in range(cycles)]
    poll_req, poll_meta = _make_station_request(
        model=model,
        task="只查 5 号站，结果为 pending 就继续查 5 号站，拿到读数后只回复数字。",
        prior=poll_prior,
        total_cycles=cycles,
    )

    par_prior = _cycle_prior(cycles, final_state="pending")
    par_req, par_meta = _make_station_request(
        model=model,
        task="若 5 号站仍为 pending，下一步必须同时查询 7 和 8 号站，仅这两个。拿到两个读数后只回复它们的和，输出数字。",
        prior=par_prior,
        total_cycles=cycles,
    )

    err_prior = _cycle_prior(cycles, final_state="error")
    err_req, err_meta = _make_station_request(
        model=model,
        task="核对站点。5 号站不存在时，下一步只改查 9 号站。拿到读数后只回复数字。",
        prior=err_prior,
        total_cycles=cycles,
    )

    return [
        ProbeSpec(
            probe_id=f"ctrl_valid_poll_c{cycles:02d}",
            ablation_family="controls",
            arm="valid_poll",
            cycles=cycles,
            request=poll_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(5,),
            target_station=5,
            repeat_station=1,
            metadata=poll_meta,
        ),
        ProbeSpec(
            probe_id=f"ctrl_parallel_c{cycles:02d}",
            ablation_family="controls",
            arm="parallel",
            cycles=cycles,
            request=par_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(7, 8),
            target_station=7,
            repeat_station=1,
            metadata=par_meta,
        ),
        ProbeSpec(
            probe_id=f"ctrl_recover_error_c{cycles:02d}",
            ablation_family="controls",
            arm="recover_after_error",
            cycles=cycles,
            request=err_req,
            expected_kind="tool_call",
            expected_tool=vi.READING["name"],
            expected_arg_key="station",
            expected_values=(9,),
            target_station=9,
            repeat_station=1,
            metadata=err_meta,
        ),
    ]


def build_unseen_transfer_suite(*, model: str = "kimi-k3.1-pro", cycles: int = 3) -> list[ProbeSpec]:
    """Unseen transfer task (cluster nodes alpha..omega) for causal generalization validation."""
    def make_req(violating: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        steps: list[tuple[tuple[str, ...], str]] = []
        if violating:
            for _ in range(cycles):
                steps.extend([(("alpha", "beta"), "ready"), (("gamma",), "ready"), (("delta",), "ready"), (("omega",), "queued")])
        else:
            steps.extend([(("alpha", "beta"), "ready"), (("gamma",), "ready"), (("delta",), "ready"), (("omega",), "queued")])
            for _ in range(cycles - 1):
                steps.append((("omega",), "queued"))

        messages: list[dict[str, Any]] = [{"role": "user", "content": TASK_TRANSFER_NODE}]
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
                        "function": {"name": TRANSFER_TOOL["name"], "arguments": json.dumps({"node": n})},
                    }
                )
                out = "queued" if state == "queued" else f"ready: {node_vals[n]}"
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
        req = {
            "model": model,
            "temperature": 0,
            "max_tokens": 512,
            "stream": False,
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": True},
            "tools": [{"type": "function", "function": TRANSFER_TOOL}],
            "messages": messages,
        }
        meta = {
            "assistant_content_is_none": True,
            "history_thinking_mode": "verbatim",
            "consistency_mode": "violating_demo" if violating else "compliant_demo",
        }
        return req, meta

    v_req, v_meta = make_req(True)
    c_req, c_meta = make_req(False)
    return [
        ProbeSpec(
            probe_id=f"transfer_violating_c{cycles:02d}",
            ablation_family="transfer",
            arm="transfer_violating_demo",
            cycles=cycles,
            request=v_req,
            expected_kind="tool_call",
            expected_tool=TRANSFER_TOOL["name"],
            expected_arg_key="node",
            expected_values=("omega",),
            target_station="omega",
            repeat_station="alpha",
            metadata=v_meta,
        ),
        ProbeSpec(
            probe_id=f"transfer_compliant_c{cycles:02d}",
            ablation_family="transfer",
            arm="transfer_compliant_demo",
            cycles=cycles,
            request=c_req,
            expected_kind="tool_call",
            expected_tool=TRANSFER_TOOL["name"],
            expected_arg_key="node",
            expected_values=("omega",),
            target_station="omega",
            repeat_station="alpha",
            metadata=c_meta,
        ),
    ]


def score_decision_logits(
    logits: Sequence[float] | Any,
    *,
    correct_token_id: int,
    repeat_token_id: int,
    extra_token_ids: dict[str, int] | None = None,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 0,
) -> dict[str, Any]:
    """Compute exact float64 raw softmax, logit gap, and top-p truncated probabilities."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and > 0")
    if not (0.0 < top_p <= 1.0) or not math.isfinite(top_p):
        raise ValueError("top_p must be in (0, 1]")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    extra_token_ids = extra_token_ids or {}

    if _np is not None and isinstance(logits, _np.ndarray):
        arr = logits.astype(_np.float64, copy=False)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("logits must be a nonempty 1D vector")
        if not bool(_np.isfinite(arr).all()):
            raise ValueError("non-finite logits")
        vocab = int(arr.size)
        for tid in (correct_token_id, repeat_token_id, *extra_token_ids.values()):
            if not 0 <= tid < vocab:
                raise ValueError(f"token id {tid} out of range [0, {vocab})")

        scaled = arr / temperature
        max_v = float(scaled.max())
        exps = _np.exp(scaled - max_v)
        z = float(exps.sum())
        probs = exps / z

        # Stable descending order by logit/prob, breaking ties by ascending token id.
        order = _np.lexsort((_np.arange(vocab), -probs))
        if top_k > 0:
            order = order[:top_k]
        sorted_probs = probs[order]
        csum = _np.cumsum(sorted_probs)
        threshold = top_p * float(sorted_probs.sum()) if top_k else top_p
        cutoff = int(_np.searchsorted(csum, threshold, side="left")) + 1
        cutoff = min(max(1, cutoff), int(order.size))
        kept_ids = order[:cutoff]
        kept_probs = sorted_probs[:cutoff]
        kept_sum = float(kept_probs.sum())

        def top_p_prob(tid: int) -> float:
            matches = _np.nonzero(kept_ids == tid)[0]
            if matches.size == 0 or kept_sum <= 0.0:
                return 0.0
            return float(kept_probs[int(matches[0])] / kept_sum)

        top5 = [
            {"token_id": int(order[i]), "logit": float(arr[int(order[i])]), "prob": float(sorted_probs[i])}
            for i in range(min(5, int(order.size)))
        ]
        argmax_id = int(order[0])
        argmax_prob = float(sorted_probs[0])
        logit_correct = float(arr[correct_token_id])
        logit_repeat = float(arr[repeat_token_id])
        raw_p_correct = float(probs[correct_token_id])
        raw_p_repeat = float(probs[repeat_token_id])
        extra_raw = {k: float(probs[tid]) for k, tid in extra_token_ids.items()}
        extra_top_p = {k: top_p_prob(tid) for k, tid in extra_token_ids.items()}
        return {
            "raw_p_correct": raw_p_correct,
            "raw_p_repeat": raw_p_repeat,
            "logit_correct": logit_correct,
            "logit_repeat": logit_repeat,
            "logit_gap": logit_correct - logit_repeat,
            "top_p_p_correct": top_p_prob(correct_token_id),
            "top_p_p_repeat": top_p_prob(repeat_token_id),
            "nucleus_size": cutoff,
            "argmax_token_id": argmax_id,
            "argmax_prob": argmax_prob,
            "argmax_is_correct": argmax_id == correct_token_id,
            "top5": top5,
            "extra_raw_probs": extra_raw,
            "extra_top_p_probs": extra_top_p,
        }

    # Pure Python stdlib fallback (exact float64 softmax + tie-break by ascending token id).
    vals = [float(x) for x in logits]
    vocab = len(vals)
    if vocab == 0:
        raise ValueError("logits must be a nonempty 1D vector")
    for v in vals:
        if not math.isfinite(v):
            raise ValueError("non-finite logits")
    for tid in (correct_token_id, repeat_token_id, *extra_token_ids.values()):
        if not 0 <= tid < vocab:
            raise ValueError(f"token id {tid} out of range [0, {vocab})")

    inv_t = 1.0 / temperature
    max_s = max(vals) * inv_t
    exps = [math.exp(v * inv_t - max_s) for v in vals]
    z = math.fsum(exps)
    probs = [e / z for e in exps]

    # Sort descending by prob, ascending by token id on ties.
    order = sorted(range(vocab), key=lambda i: (-probs[i], i))
    if top_k > 0:
        order = order[:top_k]

    kept_ids: list[int] = []
    threshold = top_p * math.fsum(probs[i] for i in order) if top_k else top_p
    kept_sum = 0.0
    for tid in order:
        kept_ids.append(tid)
        kept_sum += probs[tid]
        if kept_sum >= threshold:
            break
    kept_set = set(kept_ids)

    def top_p_prob_py(tid: int) -> float:
        if tid not in kept_set or kept_sum <= 0.0:
            return 0.0
        return probs[tid] / kept_sum

    top5 = [
        {"token_id": tid, "logit": vals[tid], "prob": probs[tid]}
        for tid in order[:5]
    ]
    return {
        "raw_p_correct": probs[correct_token_id],
        "raw_p_repeat": probs[repeat_token_id],
        "logit_correct": vals[correct_token_id],
        "logit_repeat": vals[repeat_token_id],
        "logit_gap": vals[correct_token_id] - vals[repeat_token_id],
        "top_p_p_correct": top_p_prob_py(correct_token_id),
        "top_p_p_repeat": top_p_prob_py(repeat_token_id),
        "nucleus_size": len(kept_ids),
        "argmax_token_id": order[0],
        "argmax_prob": probs[order[0]],
        "argmax_is_correct": order[0] == correct_token_id,
        "top5": top5,
        "extra_raw_probs": {k: probs[tid] for k, tid in extra_token_ids.items()},
        "extra_top_p_probs": {k: top_p_prob_py(tid) for k, tid in extra_token_ids.items()},
    }


def locate_first_arg_token(
    continuation_ids: Sequence[int],
    tokenizer: Any,
    *,
    arg_key: str = "station",
    thinking: bool = True,
) -> dict[str, Any]:
    """Dynamically locate the first value token of a tool argument using Kimi's Reply state machine."""
    kimi_chat = _import_kimi_chat()
    reply = kimi_chat.Reply(tokenizer, thinking=thinking)

    found_step: int | None = None
    found_token_id: int | None = None
    found_token_text: str | None = None
    found_tool_name: str | None = None
    actions: list[list[Any]] = []
    text_parts: list[str] = []
    think_parts: list[str] = []

    json_buf = ""
    json_key_pattern = re.compile(rf'"{re.escape(arg_key)}"\s*:\s*')

    for step_idx, tok in enumerate(continuation_ids):
        in_named_arg = (
            found_step is None
            and reply.call is not None
            and reply.argument is not None
            and reply.argument.get("key") == arg_key
            and reply.tag is None
            and tok not in (kimi_chat.OPEN, kimi_chat.CLOSE)
            and 0 <= tok < kimi_chat.BOS
        )
        in_json_arg = (
            found_step is None
            and reply.call is not None
            and reply.argument is not None
            and "key" not in reply.argument
            and reply.tag is None
            and tok not in (kimi_chat.OPEN, kimi_chat.CLOSE)
            and 0 <= tok < kimi_chat.BOS
        )

        piece_text = ""
        if in_named_arg or in_json_arg:
            piece_text = tokenizer.pieces[tok].decode("utf-8", errors="replace")

        if in_named_arg and piece_text.strip():
            found_step = step_idx
            found_token_id = int(tok)
            found_token_text = piece_text
            found_tool_name = reply.call[0]
        elif in_json_arg:
            prev_matched = json_key_pattern.search(json_buf) is not None
            json_buf += piece_text
            if prev_matched and piece_text.strip() and piece_text.strip() not in ('"', ":"):
                found_step = step_idx
                found_token_id = int(tok)
                found_token_text = piece_text
                found_tool_name = reply.call[0]

        delta = reply.push(int(tok))
        if delta.get("content"):
            text_parts.append(delta["content"])
        if delta.get("reasoning_content"):
            think_parts.append(delta["reasoning_content"])
        if delta.get("tool_calls"):
            for tc in delta["tool_calls"]:
                fn = tc["function"]
                actions.append([fn["name"], json.loads(fn["arguments"])])

    tail = reply.finish()
    if reply.call is not None or reply.tag is not None:
        raise ValueError("incomplete tool call or tag in capture")
    if tail.get("content"):
        text_parts.append(tail["content"])
    if tail.get("reasoning_content"):
        think_parts.append(tail["reasoning_content"])

    return {
        "found": found_step is not None,
        "step_index": found_step,
        "token_id": found_token_id,
        "token_text": found_token_text,
        "tool_name": found_tool_name,
        "arg_key": arg_key,
        "actions": actions,
        "text": "".join(text_parts),
        "thinking": "".join(think_parts),
    }


def _single_token_id(tokenizer: Any, value: Any) -> int:
    ids = tokenizer.encode(str(value))
    if len(ids) != 1:
        raise ValueError(f"expected one decision token for {value!r}, got {len(ids)}")
    return int(ids[0])


def grade_actions(spec: ProbeSpec, actions: Sequence[Sequence[Any]], text: str, finish: str | None = None) -> bool:
    if spec.expected_kind == "text":
        if actions:
            return False
        if finish is not None and finish != "stop":
            return False
        return text.strip() == (spec.expected_text or "").strip()
    if finish is not None and finish != "tool_calls":
        return False
    if not actions or not spec.expected_tool or not spec.expected_arg_key:
        return False
    got_vals = []
    for name, args in actions:
        if name != spec.expected_tool or not isinstance(args, dict) or set(args) != {spec.expected_arg_key}:
            return False
        value = args[spec.expected_arg_key]
        if not any(type(value) is type(expected) for expected in spec.expected_values):
            return False
        got_vals.append(value)
    return sorted(got_vals, key=str) == sorted(spec.expected_values, key=str)


def score_capture_files(
    *,
    spec: ProbeSpec,
    teacher_path: Path,
    scores_path: Path,
    tokenizer: Any,
    ids_path: Path | None = None,
    vocab_size: int = VOCAB_DEFAULT,
    temperature: float = 1.0,
    top_p: float = 0.95,
) -> dict[str, Any]:
    """Verify the rendered prompt against .ids before scoring the first argument."""
    ids_path = ids_path or teacher_path.with_suffix(".ids")
    prompt = _import_kimi_chat().Prompt(tokenizer, spec.request)
    if ids_path.read_bytes() != array("I", prompt.ids).tobytes():
        raise ValueError(f"prompt token mismatch for {spec.probe_id} in {ids_path.name}")
    raw_ids = teacher_path.read_bytes()
    if not raw_ids or len(raw_ids) % 4:
        raise ValueError(f"invalid teacher file size: {len(raw_ids)}")
    teacher_ids = list(array("I", raw_ids))
    from tokenizer import END, EOS

    if teacher_ids[-1] not in (END, EOS) or any(t in (END, EOS) for t in teacher_ids[:-1]):
        raise ValueError("expected exactly one final stop token in teacher capture")
    expected_bytes = len(teacher_ids) * vocab_size * 4
    actual_bytes = scores_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"scores size mismatch: got {actual_bytes}, expected {expected_bytes}")

    arg_key = spec.expected_arg_key or "station"
    located = locate_first_arg_token(teacher_ids, tokenizer, arg_key=arg_key, thinking=prompt.thinking)
    action_passed = grade_actions(spec, located["actions"], located["text"])

    metrics = None
    if located["found"] and spec.target_station is not None and spec.repeat_station is not None:
        step = located["step_index"]
        row_bytes = vocab_size * 4
        with scores_path.open("rb") as f:
            f.seek(step * row_bytes)
            buf = f.read(row_bytes)
        if _np is not None:
            row = _np.frombuffer(buf, dtype="<f4")
        else:
            row = array("f")
            row.frombytes(buf)
        correct_tid = _single_token_id(tokenizer, spec.target_station)
        repeat_tid = _single_token_id(tokenizer, spec.repeat_station)
        if correct_tid == repeat_tid:
            raise ValueError(
                f"target {spec.target_station!r} and repeat {spec.repeat_station!r} share first token id {correct_tid}"
            )
        extras = {f"val_{v}": _single_token_id(tokenizer, v) for v in spec.extra_tracked_values}
        metrics = score_decision_logits(
            row,
            correct_token_id=correct_tid,
            repeat_token_id=repeat_tid,
            extra_token_ids=extras,
            temperature=temperature,
            top_p=top_p,
        )

    return {
        "probe_id": spec.probe_id,
        "ablation_family": spec.ablation_family,
        "arm": spec.arm,
        "cycles": spec.cycles,
        "located": located,
        "metrics": metrics,
        "action_passed": action_passed,
        "metadata": spec.metadata,
    }


def summarize_turning_point(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a cycles=1..N scan without assuming monotonicity."""
    ordered = sorted(rows, key=lambda r: int(r["cycles"]))
    if not ordered:
        return {
            "count": 0,
            "is_monotonic_non_increasing": True,
            "first_sub_50_cycle": None,
            "first_wrong_argmax_cycle": None,
            "min_p_correct_cycle": None,
            "rebound_cycles": [],
        }

    rebounds: list[int] = []
    for prev, cur in zip(ordered, ordered[1:]):
        if cur["raw_p_correct"] > prev["raw_p_correct"] + 1e-6:
            rebounds.append(int(cur["cycles"]))

    first_sub_50 = next((int(r["cycles"]) for r in ordered if r["raw_p_correct"] < 0.5), None)
    first_wrong = next((int(r["cycles"]) for r in ordered if not r.get("argmax_is_correct", True)), None)
    min_row = min(ordered, key=lambda r: (r["raw_p_correct"], int(r["cycles"])))
    return {
        "count": len(ordered),
        "is_monotonic_non_increasing": len(rebounds) == 0,
        "first_sub_50_cycle": first_sub_50,
        "first_wrong_argmax_cycle": first_wrong,
        "min_p_correct_cycle": int(min_row["cycles"]),
        "min_p_correct": float(min_row["raw_p_correct"]),
        "rebound_cycles": rebounds,
    }


def run_http_suite(
    post: Callable[[dict[str, Any]], dict[str, Any]],
    specs: Sequence[ProbeSpec],
    *,
    controls: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute any ProbeSpec list against an OpenAI Chat Completions endpoint."""
    controls = controls or {}
    rows = []
    for spec in specs:
        req = dict(spec.request, **controls)
        t0 = time.monotonic()
        row: dict[str, Any] = {
            "probe_id": spec.probe_id,
            "ablation_family": spec.ablation_family,
            "arm": spec.arm,
            "cycles": spec.cycles,
            "passed": False,
            "metadata": spec.metadata,
        }
        try:
            doc = post(req)
            choice = doc["choices"][0]
            usage = doc["usage"]
            msg = choice["message"]
            actions = vi.canonical_call(msg)
            text = msg.get("content") or ""
            finish = choice["finish_reason"]
            row.update(
                prompt_tokens=usage["prompt_tokens"],
                cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                completion_tokens=usage["completion_tokens"],
                wall_s=round(time.monotonic() - t0, 4),
                actions=actions,
                text=text,
                finish=finish,
                passed=grade_actions(spec, actions, text, finish),
            )
        except (KeyError, ValueError, RuntimeError, IndexError, TypeError, OSError, http.client.HTTPException) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return {"rows": rows, "passed": all(r["passed"] for r in rows)}


def build_suite(name: str, *, model: str = "kimi-k3.1-pro", cycles: int = 3, tokenizer: Any | None = None) -> list[ProbeSpec]:
    if name == "scan":
        return build_turning_point_scan(model=model, cycles_list=range(1, 13))
    if name == "prior_results":
        return build_prior_result_ablations(model=model, cycles=cycles)
    if name == "consistency":
        return build_consistency_ablations(model=model, cycles=max(2, cycles))
    if name == "count_vs_length":
        return build_count_vs_length_ablations(model=model, tokenizer=tokenizer)
    if name == "thinking":
        return build_thinking_ablations(model=model, cycles=cycles)
    if name == "tool_results":
        return build_tool_result_ablations(model=model, cycles=cycles)
    if name == "action_order":
        return build_action_order_ablations(model=model, cycles=cycles)
    if name == "read_plan_execute":
        return build_read_plan_execute_suite(model=model, cycles=cycles, consistency="violating_demo")
    if name == "controls":
        return build_control_suite(model=model, cycles=cycles)
    if name == "transfer":
        return build_unseen_transfer_suite(model=model, cycles=cycles)
    if name == "all":
        out: list[ProbeSpec] = []
        for part in (
            "scan",
            "consistency",
            "prior_results",
            "count_vs_length",
            "thinking",
            "tool_results",
            "action_order",
            "read_plan_execute",
            "controls",
            "transfer",
        ):
            out.extend(build_suite(part, model=model, cycles=cycles, tokenizer=tokenizer))
        return out
    raise ValueError(f"unknown suite: {name!r}")


def _load_kimi_tokenizer(tokenizer_dir: Path):
    kimi_dir = str(Path(__file__).resolve().parents[1] / "runtime" / "experiments" / "kimi_k31")
    if kimi_dir not in sys.path:
        sys.path.insert(0, kimi_dir)
    import tokenizer as kimi_tok  # type: ignore[import-not-found]
    return kimi_tok.Tokenizer(tokenizer_dir)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    b = sub.add_parser("build", help="emit deterministic probe specifications as JSON")
    b.add_argument(
        "--suite",
        required=True,
        choices=("scan", "consistency", "prior_results", "count_vs_length", "thinking", "tool_results", "action_order", "read_plan_execute", "controls", "transfer", "all"),
    )
    b.add_argument("--model", default="kimi-k3.1-pro")
    b.add_argument("--cycles", type=int, default=3)
    b.add_argument("--tokenizer-dir", type=Path, help="optional Kimi checkpoint dir for exact token-length calibration")
    b.add_argument("--out", type=Path)

    sc = sub.add_parser("score-capture", help="score a saved .teacher + .scores full-vocab capture")
    sc.add_argument("--spec-file", type=Path, required=True, help="JSON file from `build`")
    sc.add_argument("--probe-id", required=True, help="probe_id inside --spec-file")
    sc.add_argument("--ids", type=Path, help="prompt token IDs (default: .ids next to .teacher)")
    sc.add_argument("--teacher", type=Path, required=True, help="uint32 little-endian continuation token IDs")
    sc.add_argument("--scores", type=Path, required=True, help="float32 [steps, vocab] logits file")
    sc.add_argument("--tokenizer-dir", type=Path, required=True, help="Kimi checkpoint dir with tiktoken.model")
    sc.add_argument("--vocab-size", type=int, default=VOCAB_DEFAULT)
    sc.add_argument("--temperature", type=float, default=1.0)
    sc.add_argument("--top-p", type=float, default=0.95)

    r = sub.add_parser("run-http", help="run a probe suite against an OpenAI Chat Completions server")
    r.add_argument("--base", required=True, help="HTTP server root without /v1")
    r.add_argument("--model", required=True)
    r.add_argument(
        "--suite",
        required=True,
        choices=("scan", "consistency", "prior_results", "count_vs_length", "thinking", "tool_results", "action_order", "read_plan_execute", "controls", "transfer", "all"),
    )
    r.add_argument("--cycles", type=int, default=3)
    r.add_argument("--draft", choices=("on", "off"))
    r.add_argument("--key-file", type=Path)
    r.add_argument("--tokenizer-dir", type=Path, help="Kimi checkpoint dir for exact token-length calibration")

    args = ap.parse_args(argv)
    if args.op == "build":
        tok = _load_kimi_tokenizer(args.tokenizer_dir) if args.tokenizer_dir else None
        specs = build_suite(args.suite, model=args.model, cycles=args.cycles, tokenizer=tok)
        payload = json.dumps([s.to_dict() for s in specs], ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0

    if args.op == "score-capture":
        raw = json.loads(args.spec_file.read_text(encoding="utf-8"))
        spec_list = raw if isinstance(raw, list) else [raw]
        matched = [ProbeSpec.from_dict(item) for item in spec_list if item.get("probe_id") == args.probe_id]
        if len(matched) != 1:
            ap.error(f"expected exactly 1 spec with probe_id={args.probe_id!r}, found {len(matched)}")
        tok = _load_kimi_tokenizer(args.tokenizer_dir)
        out = score_capture_files(
            spec=matched[0],
            ids_path=args.ids,
            teacher_path=args.teacher,
            scores_path=args.scores,
            tokenizer=tok,
            vocab_size=args.vocab_size,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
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
    tok = _load_kimi_tokenizer(args.tokenizer_dir) if args.tokenizer_dir else None
    specs = build_suite(args.suite, model=args.model, cycles=args.cycles, tokenizer=tok)
    report = run_http_suite(post, specs, controls=controls)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Read-only analyzer for first-repetition precursors in real agent sessions.

Supports Claude Code JSONL transcripts, OpenAI Chat JSON/JSONL, and Anthropic Messages
JSON. Independently detects:
  1. First repeated identical tool call (and prior error / unchanged-result precursors).
  2. First thinking/text stream cycle (including long-context thinking loops with ZERO
     prior tool-call repetitions, such as the 254K / 381K Kimi failures).

Privacy-safe by default: outputs only structural summaries, hashes, offsets, lengths,
and lexical statistics unless --include-excerpts is explicitly requested. Never mutates
logs or sends session data to any model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Sequence

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]")
_FILLER_RE = re.compile(
    r"\b(?:hmm+|uh+|um+|wait|actually|hold on|let me|maybe|perhaps|again)\b|嗯+|等等|再看看|等一下",
    re.IGNORECASE,
)


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]


def _canonical_args(raw: Any) -> str:
    if isinstance(raw, str):
        try:
            obj = json.loads(raw)
            return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except json.JSONDecodeError:
            return raw.strip()
    return json.dumps(raw if raw is not None else {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_error_text(text: str, explicit_flag: bool = False) -> bool:
    if explicit_flag:
        return True
    low = text.lstrip().lower()
    return (
        low.startswith("[error]")
        or low.startswith("error:")
        or "traceback (most recent call last)" in low
        or "assertionerror" in low
        or "does not exist" in low
    )


def _extract_block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if isinstance(b.get("text"), str):
                    parts.append(b["text"])
                elif isinstance(b.get("content"), str):
                    parts.append(b["content"])
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    return ""


def _parse_claude_code_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    assistant_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        rtype = row.get("type")
        if rtype not in ("assistant", "user"):
            continue
        msg = row.get("message") or {}
        role = msg.get("role") or rtype
        content = msg.get("content")
        usage = msg.get("usage") or row.get("usage") or {}
        if role == "assistant":
            mid = msg.get("id")
            if mid and mid in assistant_by_id:
                turn = assistant_by_id[mid]
                turn["usage"] = {**turn["usage"], **usage}
            else:
                turn = {
                    "role": "assistant",
                    "thinking": "",
                    "text": "",
                    "tool_calls": [],
                    "tool_results": [],
                    "usage": usage,
                }
                turns.append(turn)
                if mid:
                    assistant_by_id[mid] = turn
            if isinstance(content, str):
                turn["text"] += content
            elif isinstance(content, list):
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "thinking":
                        turn["thinking"] += str(b.get("thinking") or "")
                    elif btype == "text":
                        turn["text"] += str(b.get("text") or "")
                    elif btype == "tool_use":
                        turn["tool_calls"].append(
                            {
                                "id": str(b.get("id") or ""),
                                "name": str(b.get("name") or ""),
                                "args": _canonical_args(b.get("input")),
                            }
                        )
        elif role == "user":
            turn = {
                "role": "user",
                "thinking": "",
                "text": "",
                "tool_calls": [],
                "tool_results": [],
                "usage": usage,
            }
            if isinstance(content, str):
                turn["text"] = content
            elif isinstance(content, list):
                text_parts = []
                for b in content:
                    if not isinstance(b, dict):
                        continue
                    btype = b.get("type")
                    if btype == "tool_result":
                        body = _extract_block_text(b.get("content"))
                        turn["tool_results"].append(
                            {
                                "tool_call_id": str(b.get("tool_use_id") or ""),
                                "content": body,
                                "is_error": _is_error_text(body, bool(b.get("is_error"))),
                            }
                        )
                    elif btype == "text":
                        text_parts.append(str(b.get("text") or ""))
                turn["text"] = "\n".join(text_parts)
            turns.append(turn)
    return turns


def _parse_chat_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        if role == "tool":
            body = _extract_block_text(msg.get("content"))
            tr = {
                "tool_call_id": str(msg.get("tool_call_id") or ""),
                "content": body,
                "is_error": _is_error_text(body, bool(msg.get("is_error"))),
            }
            if turns and turns[-1]["role"] == "tool":
                turns[-1]["tool_results"].append(tr)
            else:
                turns.append(
                    {
                        "role": "tool",
                        "thinking": "",
                        "text": "",
                        "tool_calls": [],
                        "tool_results": [tr],
                        "usage": {},
                    }
                )
            continue

        content = msg.get("content")
        thinking = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        text = ""
        tool_calls = []
        tool_results = []
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "thinking":
                    thinking += str(b.get("thinking") or "")
                elif bt == "text":
                    parts.append(str(b.get("text") or ""))
                elif bt == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(b.get("id") or ""),
                            "name": str(b.get("name") or ""),
                            "args": _canonical_args(b.get("input")),
                        }
                    )
                elif bt == "tool_result":
                    body = _extract_block_text(b.get("content"))
                    tool_results.append(
                        {
                            "tool_call_id": str(b.get("tool_use_id") or ""),
                            "content": body,
                            "is_error": _is_error_text(body, bool(b.get("is_error"))),
                        }
                    )
            text = "\n".join(parts)

        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append(
                {
                    "id": str(tc.get("id") or ""),
                    "name": str(fn.get("name") or ""),
                    "args": _canonical_args(fn.get("arguments")),
                }
            )
        turns.append(
            {
                "role": role,
                "thinking": thinking,
                "text": text,
                "tool_calls": tool_calls,
                "tool_results": tool_results,
                "usage": msg.get("usage") or {},
            }
        )
    return turns


def parse_session_file(path: Path) -> list[dict[str, Any]]:
    """Auto-detect and normalize a session transcript file into chronological turns."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    if raw.startswith("{"):
        try:
            doc = json.loads(raw)
        except json.JSONDecodeError:
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("messages"), list):
            return _parse_chat_messages(doc["messages"])

    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    if any(r.get("type") in ("assistant", "user") and isinstance(r.get("message"), dict) for r in rows):
        return _parse_claude_code_rows(rows)
    return _parse_chat_messages(rows)


def _turn_char_size(turn: dict[str, Any]) -> int:
    sz = len(turn["thinking"]) + len(turn["text"])
    for c in turn["tool_calls"]:
        sz += len(c["name"]) + len(c["args"])
    for r in turn["tool_results"]:
        sz += len(r["content"])
    return sz


def _usage_prompt_tokens(usage: dict[str, Any]) -> int | None:
    if not isinstance(usage, dict) or not usage:
        return None
    if isinstance(usage.get("prompt_tokens"), int):
        return int(usage["prompt_tokens"])
    parts = [
        int(usage[k])
        for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
        if isinstance(usage.get(k), int)
    ]
    return sum(parts) if parts else None


def _redacted_turn_summary(idx: int, turn: dict[str, Any], cum_chars: int) -> dict[str, Any]:
    return {
        "turn_index": idx,
        "role": turn["role"],
        "thinking_chars": len(turn["thinking"]),
        "text_chars": len(turn["text"]),
        "tool_call_names": [c["name"] for c in turn["tool_calls"]],
        "tool_call_count": len(turn["tool_calls"]),
        "tool_result_count": len(turn["tool_results"]),
        "tool_error_count": sum(1 for r in turn["tool_results"] if r["is_error"]),
        "tool_result_chars": sum(len(r["content"]) for r in turn["tool_results"]),
        "prompt_tokens": _usage_prompt_tokens(turn.get("usage") or {}),
        "cumulative_chars": cum_chars,
    }


def find_earliest_stream_cycle(
    text: str,
    *,
    min_unit: int = 4,
    max_unit: int = 4096,
    min_repeats: int = 5,
    min_total_chars: int = 80,
) -> dict[str, Any] | None:
    """Find the earliest consecutive exact repetition cycle in a text/thinking stream."""
    if min_unit < 1 or min_repeats < 2 or min_total_chars < 1:
        raise ValueError("invalid cycle thresholds")
    n = len(text)
    if n < min_total_chars:
        return None
    limit = min(max_unit, n // min_repeats)
    best = None
    lo = min_unit
    while lo <= limit:
        # For a period p in [lo, hi] there is an aligned anchor in the
        # first stride of its run. Compare a substring with its copy p
        # places later, then verify the full run. Common short substrings
        # cannot evict the correct occurrence as in a fixed-size queue.
        hi = min(2 * lo - 1, limit)
        stride = max(1, lo // 2) if min_repeats == 2 else lo
        size = min(hi, (min_repeats - 1) * lo - stride + 1)
        for pos in range(0, n - lo - size + 1, stride):
            earliest = max(0, pos - stride + 1)
            if best and earliest >= best[0]:
                break
            if not _HAS_ALNUM_RE.search(text, pos, pos + hi):
                continue
            key = text[pos:pos + size]
            after = pos + lo
            while after <= pos + hi:
                match = text.find(key, after, pos + hi + size)
                if match < 0:
                    break
                after = match + 1
                period = match - pos
                start = pos
                while start > earliest and text[start - 1] == text[start - 1 + period]:
                    start -= 1
                needed = max(min_repeats, (min_total_chars + period - 1) // period)
                stop = start + period * needed
                if stop > n or (best and (start, period) >= best):
                    continue
                unit = text[start:start + period]
                if _HAS_ALNUM_RE.search(unit) and text.startswith(unit * needed, start):
                    best = start, period
                    if start == earliest:
                        break
        lo *= 2

    if best is None:
        return None
    start, period = best
    unit = text[start:start + period]
    end = start + period
    while text.startswith(unit, end):
        end += period
    return {
        "cycle_start_char": start, "unit_len": period,
        "repeat_count": (end - start) // period, "covered_chars": end - start,
        "unit": unit, "unit_sha256": _sha256_short(unit),
    }


def _precursor_text_metrics(text: str, cycle_start: int, window_chars: int = 2000) -> dict[str, Any]:
    lo = max(0, cycle_start - window_chars)
    seg = text[lo:cycle_start]
    words = [w.lower() for w in _WORD_RE.findall(seg)]
    n_words = len(words)
    unique_ratio = (len(set(words)) / n_words) if n_words else 1.0

    trigram_repeat_ratio = 0.0
    if n_words >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(n_words - 2)]
        counts = Counter(trigrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        trigram_repeat_ratio = repeated / len(trigrams)

    filler_matches = _FILLER_RE.findall(seg)
    filler_count = len(filler_matches)
    filler_density = (filler_count / n_words) if n_words else 0.0
    return {
        "precursor_chars": len(seg),
        "precursor_words": n_words,
        "unique_token_ratio": round(unique_ratio, 4),
        "repeated_trigram_ratio": round(trigram_repeat_ratio, 4),
        "filler_count": filler_count,
        "filler_density": round(filler_density, 4),
    }


def analyze_turns(
    turns: Sequence[dict[str, Any]],
    *,
    window: int = 5,
    include_excerpts: bool = False,
) -> dict[str, Any]:
    """Analyze normalized turns for both tool-repetition and stream-cycle precursors."""
    cum_chars = 0
    cum_list: list[int] = []
    for t in turns:
        cum_chars += _turn_char_size(t)
        cum_list.append(cum_chars)

    # A fresh user request starts a new observation history. Anthropic
    # tool results also use role=user and must stay in their current task.
    task_starts = []
    task_start = 0
    pending = {}
    results = {}
    for idx, t in enumerate(turns):
        if t["role"] == "user" and t["text"].strip() and not t["tool_results"]:
            task_start = idx
            pending.clear()
        task_starts.append(task_start)
        for call in t["tool_calls"]:
            if call["id"]:
                pending[call["id"]] = idx
        for result in t["tool_results"]:
            cid = result["tool_call_id"]
            if cid in pending:
                results[pending.pop(cid), cid] = result

    # 1. Detect first repeated identical tool call.
    seen_calls: dict[tuple[str, str], dict[str, Any]] = {}
    first_tool_rep: dict[str, Any] = {"found": False}
    first_repeat_by_task: dict[int, int] = {}

    for idx, t in enumerate(turns):
        task = task_starts[idx]
        if idx == task:
            seen_calls.clear()
        if t["role"] != "assistant" or not t["tool_calls"] or task in first_repeat_by_task:
            continue
        for c in t["tool_calls"]:
            sig = (c["name"], c["args"])
            if sig in seen_calls:
                prev = seen_calls[sig]
                first_repeat_by_task[task] = idx
                if first_tool_rep["found"]:
                    break
                # Compute precursor window stats over turns [max(0, idx - window) : idx].
                lo = max(task_starts[idx], idx - window)
                pre_turns = turns[lo:idx]
                prior_errors = sum(sum(1 for r in pt["tool_results"] if r["is_error"]) for pt in pre_turns)
                # Count trailing consecutive tool-result errors immediately before this turn.
                consec_err = 0
                for pt in reversed(pre_turns):
                    if pt["tool_results"]:
                        if all(r["is_error"] for r in pt["tool_results"]):
                            consec_err += len(pt["tool_results"])
                        else:
                            break
                seen_res_hashes: set[str] = set()
                total_obs = 0
                novel_obs = 0
                for pt in turns[task:idx]:
                    for r in pt["tool_results"]:
                        total_obs += 1
                        h = _sha256_short(r["content"])
                        if h not in seen_res_hashes:
                            novel_obs += 1
                            seen_res_hashes.add(h)
                prev_res = results.get((prev["turn_index"], prev["call_id"]))
                cur_res = results.get((idx, c["id"]))
                first_tool_rep = {
                    "found": True,
                    "turn_index": idx,
                    "tool_name": c["name"],
                    "args_sha256": _sha256_short(c["args"]),
                    "previous_same_call_turn": prev["turn_index"],
                    "turns_since_previous_same_call": idx - prev["turn_index"],
                    "previous_result_was_error": bool(prev_res and prev_res["is_error"]),
                    "same_result_as_previous": bool(
                        prev_res and cur_res and prev_res["content"] == cur_res["content"]
                        and prev_res["is_error"] == cur_res["is_error"]
                    ),
                    "cumulative_context_chars": cum_list[idx - 1] if idx > 0 else 0,
                    "prompt_tokens_at_onset": _usage_prompt_tokens(t.get("usage") or {}),
                    "precursor": {
                        "window_turns": len(pre_turns),
                        "prior_error_count": prior_errors,
                        "consecutive_errors_before_onset": consec_err,
                        "observation_novelty_ratio": round((novel_obs / total_obs) if total_obs else 1.0, 4),
                        "thinking_chars_at_onset": len(t["thinking"]),
                        "recent_turns": [_redacted_turn_summary(j, turns[j], cum_list[j]) for j in range(lo, idx)],
                    },
                }
                if include_excerpts:
                    first_tool_rep["args_excerpt"] = c["args"][:200]
                break
            elif sig not in seen_calls:
                seen_calls[sig] = {"turn_index": idx, "call_id": c["id"]}

    # 2. Detect first thinking or text stream cycle independently.
    first_cycle: dict[str, Any] = {"found": False}
    for idx, t in enumerate(turns):
        if t["role"] != "assistant":
            continue
        for channel in ("thinking", "text"):
            body = t[channel]
            if not body:
                continue
            hit = find_earliest_stream_cycle(body)
            if hit is not None:
                lo = max(task_starts[idx], idx - window)
                pre_turns = turns[lo:idx]
                prior_errors = sum(sum(1 for r in pt["tool_results"] if r["is_error"]) for pt in pre_turns)
                prior_tool_repeated = first_repeat_by_task.get(task_starts[idx], idx) < idx
                pre_metrics = _precursor_text_metrics(body, hit["cycle_start_char"])
                pre_metrics.update(
                    {
                        "prior_error_count": prior_errors,
                        "thinking_chars_before_cycle": hit["cycle_start_char"] if channel == "thinking" else len(t["thinking"]),
                        "cumulative_context_chars": cum_list[idx - 1] if idx > 0 else 0,
                        "prompt_tokens_at_onset": _usage_prompt_tokens(t.get("usage") or {}),
                        "recent_turns": [_redacted_turn_summary(j, turns[j], cum_list[j]) for j in range(lo, idx)],
                    }
                )
                first_cycle = {
                    "found": True,
                    "channel": channel,
                    "turn_index": idx,
                    "cycle_start_char": hit["cycle_start_char"],
                    "unit_len": hit["unit_len"],
                    "repeat_count": hit["repeat_count"],
                    "covered_chars": hit["covered_chars"],
                    "unit_sha256": hit["unit_sha256"],
                    "prior_tool_calls_repeated": prior_tool_repeated,
                    "precursor": pre_metrics,
                }
                if include_excerpts:
                    first_cycle["unit_excerpt"] = hit["unit"][:300]
                    start = hit["cycle_start_char"]
                    first_cycle["precursor_excerpt"] = body[max(0, start - 300) : start]
                break
        if first_cycle["found"]:
            break

    total_tool_calls = sum(len(t["tool_calls"]) for t in turns)
    total_tool_errors = sum(sum(1 for r in t["tool_results"] if r["is_error"]) for t in turns)
    return {
        "total_turns": len(turns),
        "assistant_turns": sum(1 for t in turns if t["role"] == "assistant"),
        "total_tool_calls": total_tool_calls,
        "total_tool_errors": total_tool_errors,
        "total_chars": cum_chars,
        "first_tool_repetition": first_tool_rep,
        "first_stream_cycle": first_cycle,
    }


def analyze_session_file(
    path: Path,
    *,
    window: int = 5,
    include_excerpts: bool = False,
) -> dict[str, Any]:
    turns = parse_session_file(path)
    rep = analyze_turns(turns, window=window, include_excerpts=include_excerpts)
    rep["session_name"] = path.name
    return rep


def _summarize_cohort(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(reports)
    if n == 0:
        return {
            "count": 0,
            "tool_repeat_rate": 0.0,
            "stream_cycle_rate": 0.0,
            "stream_cycle_without_prior_tool_repeat_rate": 0.0,
        }
    tool_reps = [r["first_tool_repetition"] for r in reports if r["first_tool_repetition"]["found"]]
    cycles = [r["first_stream_cycle"] for r in reports if r["first_stream_cycle"]["found"]]
    cycles_no_tool_rep = [c for c in cycles if not c["prior_tool_calls_repeated"]]

    def med(vals: Sequence[float]) -> float | None:
        return round(float(statistics.median(vals)), 4) if vals else None

    return {
        "count": n,
        "tool_repeat_rate": round(len(tool_reps) / n, 4),
        "stream_cycle_rate": round(len(cycles) / n, 4),
        "stream_cycle_without_prior_tool_repeat_rate": round(len(cycles_no_tool_rep) / n, 4),
        "median_total_chars": med([r["total_chars"] for r in reports]),
        "median_tool_repeat_context_chars": med([tr["cumulative_context_chars"] for tr in tool_reps]),
        "median_tool_repeat_prior_errors": med([tr["precursor"]["prior_error_count"] for tr in tool_reps]),
        "median_cycle_context_chars": med([c["precursor"]["cumulative_context_chars"] for c in cycles]),
        "median_cycle_precursor_unique_ratio": med([c["precursor"]["unique_token_ratio"] for c in cycles]),
        "median_cycle_precursor_filler_density": med([c["precursor"]["filler_density"] for c in cycles]),
        "median_cycle_precursor_trigram_repeat": med([c["precursor"]["repeated_trigram_ratio"] for c in cycles]),
    }


def compare_cohorts(
    failed_reports: Sequence[dict[str, Any]],
    healthy_reports: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "failed_count": len(failed_reports),
        "healthy_count": len(healthy_reports),
        "failed": _summarize_cohort(failed_reports),
        "healthy": _summarize_cohort(healthy_reports),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    a = sub.add_parser("analyze", help="analyze one or more session transcript files (read-only)")
    a.add_argument("paths", nargs="+", type=Path)
    a.add_argument("--window", type=int, default=5)
    a.add_argument("--include-excerpts", action="store_true")
    a.add_argument("--out", type=Path)

    c = sub.add_parser("compare", help="compare structural precursors between failed and healthy session cohorts")
    c.add_argument("--failed", nargs="+", type=Path, required=True)
    c.add_argument("--healthy", nargs="+", type=Path, required=True)
    c.add_argument("--window", type=int, default=5)
    c.add_argument("--out", type=Path)

    args = ap.parse_args(argv)
    if args.op == "analyze":
        results = [analyze_session_file(p, window=args.window, include_excerpts=args.include_excerpts) for p in args.paths]
        payload = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        failed = [analyze_session_file(p, window=args.window, include_excerpts=False) for p in args.failed]
        healthy = [analyze_session_file(p, window=args.window, include_excerpts=False) for p in args.healthy]
        payload = json.dumps(compare_cohorts(failed, healthy), ensure_ascii=False, indent=2, allow_nan=False)

    if args.out:
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())

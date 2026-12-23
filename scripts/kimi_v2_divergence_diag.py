"""Controlled numerical divergence diagnostic for Kimi V2 on the 1,177-token fixture.

Reconstructs the `parallel_history["first"]` Turn-2 input (expected SHA-256 prefix
`32edbb887ab9f193` on Kimi's tokenizer) directly from repository fixtures and executes
six controlled paths on the SAME `V2Pipeline` worker instance:

  1. cold_marked            - Cold prefill cut at template marks (87, 172) + last token F.
  2. cold_unsplit           - Single unsplit cold prefill [0..1176) + last token F.
  3. cold_split_1120        - Cold prefill cut at (87, 172, 1120), giving tail n=56 (<64 MoE
                              ep_col_rs threshold & <256 AttnRes SP threshold & WY-32 boundary).
  4. cold_split_1112_n64    - Cold prefill cut at (87, 172, 1112), giving tail n=64 (>=64 MoE
                              ep_col_rs=true). Moving this cut also changes WY alignment.
  5. resident_decode_reuse  - Turn-1 prefill up to 1,032 + 88 single-token AR decode steps
                              (1,032..1,119 -> pos=1,120) + in-memory continuation P 1120 56
                              + F 1176 1 (ZERO snapshot restore).
  6. forced_snapshot_restore - Same as resident_decode_reuse up to pos=1,120, then save()
                              snapshot, advance with dummy tokens, restore(1120), and continue
                              P 1120 56 + F 1176 1.

Never modifies production weights, configs, sampling, or live serving containers.
"""
from __future__ import annotations

import argparse
from array import array
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

if __package__:
    from . import agent_state_protocols as asp
    from . import verify_tool_history as vth
else:
    import agent_state_protocols as asp
    import verify_tool_history as vth

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib-only environments
    _np = None

EXPECTED_SHA256_PREFIX = "32edbb887ab9f193"
VOCAB_DEFAULT = 163840

DIAG_ARMS = (
    "cold_marked",
    "cold_unsplit",
    "cold_split_1120",
    "cold_split_1112_n64",
    "resident_decode_reuse",
    "forced_snapshot_restore",
)

# Code-audited numerical thresholds in runtime/experiments/kimi_k31/k31_v2.cu & v2_prefill.cuh.
KIMI_V2_AUDIT_CONSTANTS = {
    "kda_wy_chunk": 32,
    "moe_ep_col_rs_min_n": 64,
    "attnres_sp_min_n": 256,
    "pipe2s_min_n": 1024,
    "pf_overlap_min_n": 1024,
    "dsa_sparse_window": 2048,
    "dsa_replicated_kv_max_ctx": 65536,
}


def build_turn1_request(*, model: str = "kimi-k3.1-pro") -> dict[str, Any]:
    """Reconstruct Turn 1 of `parallel_history["first"]` deterministically from repo fixtures."""
    case = asp.build_parallel_history_cases()["first"]
    return vth.request(model, "plain", case)


def build_turn2_fixture(*, model: str = "kimi-k3.1-pro") -> dict[str, Any]:
    """Recreate the archived reply and its two results using the fixture's own wording."""
    case = asp.build_parallel_history_cases()["first"]
    return vth.request(model, "plain", replace(case, past=case.past + case.required, required=[]))


def build_turn2_request(
    turn1_request: dict[str, Any],
    turn1_assistant_msg: dict[str, Any],
) -> dict[str, Any]:
    """Append Turn-1 parallel east/west assistant call + synthetic fixture results for Turn 2."""
    calls = turn1_assistant_msg.get("tool_calls") or []
    step = asp.build_parallel_history_cases()["first"].required[0]
    if len(calls) != len(step):
        raise ValueError("expected the complete parallel batch")
    seen = {c["id"] for m in turn1_request["messages"] for c in m.get("tool_calls") or []}
    tool_msgs = []
    for c, (tool, job, result) in zip(calls, step):
        cid = c.get("id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError("invalid or repeated tool call ID")
        seen.add(cid)
        fn = c.get("function") or {}
        if fn.get("name") != tool:
            raise ValueError(f"unexpected tool in Turn 1: {fn.get('name')!r}")
        raw_args = fn.get("arguments")
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        if args != {"job": job}:
            raise ValueError(f"expected {job!r} in Turn 1")
        tool_msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
    req = copy.deepcopy(turn1_request)
    req["messages"].append(copy.deepcopy(turn1_assistant_msg))
    req["messages"].extend(tool_msgs)
    return req


def prompt_ids_sha256(ids: Sequence[int]) -> str:
    return hashlib.sha256(array("I", ids).tobytes()).hexdigest()


def _prefill_cuts(pipe: Any, prompt_ids: Sequence[int], cuts: Sequence[int]) -> None:
    """Feed prompt_ids[0 : cuts[-1]] using exact explicit chunk endpoints."""
    pos = len(pipe.history)
    for end in cuts:
        if end <= pos:
            continue
        pipe.forward(list(prompt_ids[pos:end]), logits=False)
        pos = end


def _argmax_token(logits: Any) -> int:
    if _np is not None and isinstance(logits, _np.ndarray):
        return int(_np.argmax(logits))
    best_i = 0
    best_v = float(logits[0])
    for i in range(1, len(logits)):
        v = float(logits[i])
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def _copy_logits_f32(logits: Any) -> array:
    if _np is not None and isinstance(logits, _np.ndarray):
        out = array("f")
        out.frombytes(logits.astype("<f4", copy=False).tobytes())
        return out
    return array("f", logits)


def _decode_from_first_logits(
    pipe: Any,
    first_logits: Any,
    *,
    max_decode_steps: int,
    eos_ids: frozenset[int],
) -> tuple[list[int], list[array]]:
    toks: list[int] = []
    rows: list[array] = []
    cur_logits = first_logits
    for step in range(max_decode_steps):
        row = _copy_logits_f32(cur_logits)
        if len(row) != len(first_logits) or not all(map(math.isfinite, row)):
            raise ValueError(f"invalid vocabulary size or non-finite logits at step {step}")
        rows.append(row)
        nxt = _argmax_token(cur_logits)
        toks.append(nxt)
        if nxt in eos_ids or step + 1 >= max_decode_steps:
            break
        cur_logits = pipe.forward([nxt], logits=True)
    return toks, rows


def run_controlled_arms(
    pipe: Any,
    tok: Any = None,
    *,
    prompt_ids: Sequence[int] | None = None,
    template_marks: Sequence[int] = (87, 172),
    turn1_prompt_len: int = 1033,
    reuse_pos: int = 1120,
    max_decode_steps: int = 64,
    max_tokens: int | None = None,
    eos_ids: frozenset[int] = frozenset(),
    vocab_size: int = VOCAB_DEFAULT,
    dummy_tokens: Sequence[int] = (1, 2, 3, 4),
) -> dict[str, dict[str, Any]]:
    """Run all six controlled arms on the SAME V2Pipeline worker and capture per-step logits."""
    if tok is not None:
        if prompt_ids is not None:
            raise ValueError("provide the fixture tokenizer or explicit prompt IDs")
        chat = asp.ktp._import_kimi_chat()
        first = chat.Prompt(tok, build_turn1_request())
        second = chat.Prompt(tok, build_turn2_fixture())
        prompt_ids = second.ids
        template_marks = second.marks
        if (not prompt_ids_sha256(prompt_ids).startswith(EXPECTED_SHA256_PREFIX)
                or first.ids != prompt_ids[:turn1_prompt_len] or list(template_marks) != [87, 172]):
            raise ValueError("tokenized input does not match the archived Kimi fixture")
        if not eos_ids:
            from tokenizer import END, EOS
            eos_ids = frozenset((END, EOS))
    if prompt_ids is None:
        raise ValueError("prompt IDs are required")
    if max_tokens is not None:
        max_decode_steps = max_tokens
    if max_decode_steps < 1 or not dummy_tokens:
        raise ValueError("need a positive decode limit and a nonempty restore probe")
    n_total = len(prompt_ids)
    if not (0 < turn1_prompt_len <= reuse_pos < n_total):
        raise ValueError(f"invalid positions: turn1={turn1_prompt_len}, reuse={reuse_pos}, total={n_total}")
    last_idx = n_total - 1
    clean_marks = tuple(sorted(m for m in template_marks if 0 < m < last_idx))
    split_n64 = last_idx - 64
    if split_n64 <= (clean_marks[-1] if clean_marks else 0):
        split_n64 = max(1, reuse_pos - 8)

    arm_results: dict[str, dict[str, Any]] = {}

    def record_arm(name: str, run_prefix_fn) -> None:
        t0 = time.monotonic()
        if hasattr(pipe, "ops") and isinstance(pipe.ops, list):
            ops_start = len(pipe.ops)
        else:
            ops_start = None
        pipe.reset()
        run_prefix_fn()
        if list(pipe.history) != list(prompt_ids[:last_idx]):
            raise RuntimeError(f"arm {name}: expected pos {last_idx} before final F, got {len(pipe.history)}")
        first_logits = pipe.forward([prompt_ids[last_idx]], logits=True)
        if len(first_logits) != vocab_size:
            raise ValueError(f"arm {name}: expected vocab {vocab_size}, got {len(first_logits)}")
        gen_toks, logit_rows = _decode_from_first_logits(
            pipe, first_logits, max_decode_steps=max_decode_steps, eos_ids=eos_ids
        )
        wall = round(time.monotonic() - t0, 4)
        entry: dict[str, Any] = {
            "arm": name,
            "prompt_len": n_total,
            "prompt_ids": prompt_ids,
            "generated_tokens": gen_toks,
            "logits": logit_rows,
            "wall_s": wall,
        }
        if ops_start is not None:
            entry["ops"] = list(pipe.ops[ops_start:])
        arm_results[name] = entry

    # 1. cold_marked: standard template marks + single remaining chunk.
    record_arm("cold_marked", lambda: _prefill_cuts(pipe, prompt_ids, (*clean_marks, last_idx)))

    # 2. cold_unsplit: single unsplit prefill [0..last_idx).
    record_arm("cold_unsplit", lambda: _prefill_cuts(pipe, prompt_ids, (last_idx,)))

    # 3. cold_split_1120: explicit cut at reuse_pos (tail n=56 < 64 MoE threshold).
    marks_lt_reuse = tuple(m for m in clean_marks if m < reuse_pos)
    record_arm("cold_split_1120", lambda: _prefill_cuts(pipe, prompt_ids, (*marks_lt_reuse, reuse_pos, last_idx)))

    # 4. cold_split_1112_n64: explicit cut at last_idx - 64 (tail n=64 >= 64 MoE threshold).
    marks_lt_n64 = tuple(m for m in clean_marks if m < split_n64)
    record_arm("cold_split_1112_n64", lambda: _prefill_cuts(pipe, prompt_ids, (*marks_lt_n64, split_n64, last_idx)))

    # 5. resident_decode_reuse: Turn-1 prefill up to turn1_prompt_len-1, then single-token F
    #    stepping through [turn1_prompt_len-1 .. reuse_pos-1] (exact AR path), then in-memory P [reuse_pos..last_idx).
    def resident_prefix() -> None:
        t1_last = turn1_prompt_len - 1
        t1_marks = tuple(m for m in clean_marks if m < t1_last)
        _prefill_cuts(pipe, prompt_ids, (*t1_marks, t1_last))
        for pos in range(t1_last, reuse_pos):
            pipe.forward([prompt_ids[pos]], logits=True)
        pipe.save()

    def run_resident() -> None:
        resident_prefix()
        _prefill_cuts(pipe, prompt_ids, (last_idx,))

    record_arm("resident_decode_reuse", run_resident)

    # 6. forced_snapshot_restore: same as resident_decode_reuse up to reuse_pos, then save(),
    #    mutate state via dummy tokens, force restore(reuse_pos), then continue P [reuse_pos..last_idx).
    def run_forced_snapshot() -> None:
        resident_prefix()
        pipe.forward(list(dummy_tokens), logits=False)
        restored = pipe.restore(reuse_pos)
        if restored != reuse_pos:
            raise RuntimeError(f"forced restore expected {reuse_pos}, got {restored}")
        _prefill_cuts(pipe, prompt_ids, (last_idx,))

    record_arm("forced_snapshot_restore", run_forced_snapshot)

    return arm_results


def _row_diff_stats(a: array, b: array) -> tuple[float, float]:
    """Return (max_abs_diff, tv_distance) between two FP32 full-vocab logit rows."""
    if _np is not None:
        va = _np.frombuffer(a, dtype="<f4").astype(_np.float64)
        vb = _np.frombuffer(b, dtype="<f4").astype(_np.float64)
        max_abs = float(_np.max(_np.abs(va - vb)))
        pa = _np.exp(va - float(va.max()))
        pa /= float(pa.sum())
        pb = _np.exp(vb - float(vb.max()))
        pb /= float(pb.sum())
        tv = 0.5 * float(_np.abs(pa - pb).sum())
        return max_abs, tv

    n = len(a)
    max_abs = 0.0
    ma = max(a)
    mb = max(b)
    ea = [math.exp(float(x) - float(ma)) for x in a]
    eb = [math.exp(float(x) - float(mb)) for x in b]
    za = math.fsum(ea)
    zb = math.fsum(eb)
    tv_sum = 0.0
    for i in range(n):
        d = abs(float(a[i]) - float(b[i]))
        if d > max_abs:
            max_abs = d
        tv_sum += abs(ea[i] / za - eb[i] / zb)
    return max_abs, 0.5 * tv_sum


def _compare_pair(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    l_rows: list[array] = left["logits"]
    r_rows: list[array] = right["logits"]
    l_toks: list[int] = left["generated_tokens"]
    r_toks: list[int] = right["generated_tokens"]
    common = min(len(l_rows), len(r_rows))

    first_logit_diff = None
    first_argmax_div = None
    max_tv = 0.0
    step0_max_abs = 0.0
    step0_tv = 0.0

    for step in range(common):
        mabs, tv = _row_diff_stats(l_rows[step], r_rows[step])
        if step == 0:
            step0_max_abs = mabs
            step0_tv = tv
        if tv > max_tv:
            max_tv = tv
        if first_logit_diff is None and mabs > 0.0:
            first_logit_diff = step
        if first_argmax_div is None and l_toks[step] != r_toks[step]:
            first_argmax_div = step
            break

    if first_argmax_div is None and len(l_toks) != len(r_toks):
        first_argmax_div = min(len(l_toks), len(r_toks))

    return {
        "left": left["arm"],
        "right": right["arm"],
        "step0_max_abs_diff": round(step0_max_abs, 8),
        "step0_tv_distance": round(step0_tv, 8),
        "max_tv_distance_before_diverge": round(max_tv, 8),
        "first_logit_diff_step": first_logit_diff,
        "first_argmax_diverge_step": first_argmax_div,
        "same_greedy_sequence": l_toks == r_toks,
        "left_len": len(l_toks),
        "right_len": len(r_toks),
    }


def compare_arm_runs(arms: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare paths. A changed batch shape can affect multiple kernels at once."""
    pair_specs = [
        ("forced_snapshot_restore", "resident_decode_reuse"),
        ("resident_decode_reuse", "cold_split_1120"),
        ("cold_split_1120", "cold_split_1112_n64"),
        ("cold_split_1120", "cold_marked"),
        ("cold_marked", "cold_unsplit"),
        ("resident_decode_reuse", "cold_marked"),
    ]
    pairs: dict[str, dict[str, Any]] = {}
    for left, right in pair_specs:
        if left in arms and right in arms:
            pairs[f"{left}_vs_{right}"] = _compare_pair(arms[left], arms[right])

    hints: list[str] = []
    snapshot = pairs.get("forced_snapshot_restore_vs_resident_decode_reuse", {})
    if snapshot.get("first_logit_diff_step") is not None:
        hints.append("snapshot_logits_changed")
    if not snapshot.get("same_greedy_sequence", True):
        hints.append("snapshot_save_restore_mismatch")
    if not pairs.get("resident_decode_reuse_vs_cold_split_1120", {}).get("same_greedy_sequence", True):
        hints.append("turn1_ar_decode_vs_prefill_shift")
    if not pairs.get("cold_split_1120_vs_cold_split_1112_n64", {}).get("same_greedy_sequence", True):
        hints.append("tail_chunk_n56_vs_n64_moe_or_wy_shift")
    if not pairs.get("cold_split_1120_vs_cold_marked", {}).get("same_greedy_sequence", True):
        hints.append("prefill_cut_at_1120_shift")
    if not pairs.get("cold_marked_vs_cold_unsplit", {}).get("same_greedy_sequence", True):
        hints.append("template_marks_87_172_shift")

    per_arm = {
        name: {
            "prompt_len": data["prompt_len"],
            "generated_len": len(data["generated_tokens"]),
            "wall_s": data["wall_s"],
        }
        for name, data in arms.items()
    }
    return {
        "audit_constants": dict(KIMI_V2_AUDIT_CONSTANTS),
        "arms": per_arm,
        "pairs": pairs,
        "attribution_hints": hints,
    }


def save_arm_artifacts(out_dir: Path, prompt_ids: Sequence[int], arms: dict[str, dict[str, Any]]) -> None:
    """Save prompt.ids and per-arm .teacher / .scores files compatible with torch_reference.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prompt.ids").write_bytes(array("I", prompt_ids).tobytes())
    for name, data in arms.items():
        if list(data["prompt_ids"]) != list(prompt_ids):
            raise ValueError("capture prompt mismatch")
        (out_dir / f"{name}.teacher").write_bytes(array("I", data["generated_tokens"]).tobytes())
        with (out_dir / f"{name}.scores").open("wb") as f:
            for row in data["logits"]:
                f.write(row.tobytes())
        # torch_reference.py --work <arm> --compare <arm> uses numeric slots.
        work = out_dir / name
        work.mkdir(exist_ok=True)
        for alias, src in (("prompt.ids", "prompt.ids"), ("target.ids", f"{name}.teacher"),
                           ("0.ids", "prompt.ids"), ("0.teacher", f"{name}.teacher"),
                           ("0.scores", f"{name}.scores")):
            dst = work / alias
            if dst.is_symlink():
                dst.unlink()
            dst.symlink_to(Path("..") / src)


def _bf16_bytes_to_floats(raw: bytes) -> array:
    if len(raw) % 2 != 0:
        raise ValueError(f"odd BF16 byte length: {len(raw)}")
    u16 = array("H")
    u16.frombytes(raw)
    u32 = array("I", (v << 16 for v in u16))
    f32 = array("f")
    f32.frombytes(u32.tobytes())
    return f32


def compare_layer_taps(
    left_bin: Path,
    right_bin: Path,
    *,
    hidden_size: int = 7168,
    sig_rel_l2: float = 1e-3,
) -> dict[str, Any]:
    """Diff two MIRAGE_K31_LAYER_TAP_OUT binary + .jsonl dumps to locate the first diverging layer/sublayer."""
    left_meta_path = Path(f"{left_bin}.jsonl")
    right_meta_path = Path(f"{right_bin}.jsonl")
    left_meta = [json.loads(line) for line in left_meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    right_meta = [json.loads(line) for line in right_meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(left_meta) != len(right_meta):
        raise ValueError(f"tap row count mismatch: {len(left_meta)} vs {len(right_meta)}")
    if not left_meta or hidden_size <= 0 or not math.isfinite(sig_rel_l2) or sig_rel_l2 <= 0:
        raise ValueError("expected nonempty taps and positive hidden size and threshold")
    pos = left_meta[0].get("pos")
    if type(pos) is not int or pos < 0 or any(row.get("pos") != pos for row in left_meta + right_meta):
        raise ValueError("compare one matching token position at a time")
    if len({(m["layer"], m["stage"]) for m in left_meta}) != len(left_meta):
        raise ValueError("multiple captures appended to a tap file")

    row_widths: list[int] = []
    for idx, (lm, rm) in enumerate(zip(left_meta, right_meta)):
        if (lm.get("layer"), lm.get("stage"), lm.get("kind")) != (rm.get("layer"), rm.get("stage"), rm.get("kind")):
            raise ValueError(f"tap metadata mismatch at row {idx}: {lm} vs {rm}")
        le = lm.get("elems", hidden_size)
        re_ = rm.get("elems", hidden_size)
        if type(le) is not int or le <= 0 or le != re_:
            raise ValueError(f"tap width mismatch at row {idx}: {le!r} vs {re_!r}")
        row_widths.append(le)

    expected_bytes = sum(w * 2 for w in row_widths)
    left_raw = left_bin.read_bytes()
    right_raw = right_bin.read_bytes()
    if len(left_raw) != expected_bytes or len(right_raw) != expected_bytes:
        raise ValueError("tap binary size does not match metadata row widths")

    rows: list[dict[str, Any]] = []
    first_nonzero: dict[str, Any] | None = None
    first_significant: dict[str, Any] | None = None
    byte_off = 0
    for idx, (lm, rm, width) in enumerate(zip(left_meta, right_meta, row_widths)):
        row_bytes = width * 2
        lb = left_raw[byte_off : byte_off + row_bytes]
        rb = right_raw[byte_off : byte_off + row_bytes]
        byte_off += row_bytes
        lu = array("H")
        ru = array("H")
        lu.frombytes(lb)
        ru.frombytes(rb)
        bit_diffs = sum(1 for a, b in zip(lu, ru) if a != b)
        lf = _bf16_bytes_to_floats(lb)
        rf = _bf16_bytes_to_floats(rb)
        max_abs = 0.0
        diff_sq = 0.0
        ref_sq = 0.0
        for a, b in zip(lf, rf):
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError(f"non-finite tap value at row {idx}")
            d = abs(a - b)
            if d > max_abs:
                max_abs = d
            diff_sq += d * d
            ref_sq += b * b
        rel_l2 = math.sqrt(diff_sq / ref_sq) if ref_sq > 0.0 else math.sqrt(diff_sq)
        entry = {
            "row": idx,
            "pos": lm.get("pos"),
            "layer": lm["layer"],
            "stage": lm["stage"],
            "kind": lm["kind"],
            "elems": width,
            "bit_diffs": bit_diffs,
            "max_abs_diff": round(max_abs, 8),
            "rel_l2_diff": round(rel_l2, 8),
            "left_fnv1a64": lm.get("fnv1a64"),
            "right_fnv1a64": rm.get("fnv1a64"),
        }
        rows.append(entry)
        if first_nonzero is None and bit_diffs > 0:
            first_nonzero = entry
        if first_significant is None and rel_l2 >= sig_rel_l2:
            first_significant = entry

    return {
        "rows_compared": len(rows),
        "sig_rel_l2_threshold": sig_rel_l2,
        "first_nonzero_diff": first_nonzero,
        "first_significant_diff": first_significant,
        "rows": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)

    insp = sub.add_parser("inspect-fixture", help="emit Turn-1 fixture JSON and code-audited Kimi V2 thresholds")
    insp.add_argument("--model", default="kimi-k3.1-pro")
    insp.add_argument("--out", type=Path)

    ct = sub.add_parser("compare-taps", help="diff two MIRAGE_K31_LAYER_TAP_OUT binary+.jsonl dumps")
    ct.add_argument("--left", type=Path, required=True)
    ct.add_argument("--right", type=Path, required=True)
    ct.add_argument("--hidden-size", type=int, default=7168)
    ct.add_argument("--sig-rel-l2", type=float, default=1e-3)
    ct.add_argument("--out", type=Path)

    args = ap.parse_args(argv)
    if args.op == "inspect-fixture":
        payload = json.dumps(
            {
                "expected_turn2_sha256_prefix": EXPECTED_SHA256_PREFIX,
                "audit_constants": KIMI_V2_AUDIT_CONSTANTS,
                "arms": list(DIAG_ARMS),
                "turn1_request": build_turn1_request(model=args.model),
                "turn2_request": build_turn2_fixture(model=args.model),
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0
    if args.op == "compare-taps":
        report = compare_layer_taps(
            args.left, args.right, hidden_size=args.hidden_size, sig_rel_l2=args.sig_rel_l2
        )
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

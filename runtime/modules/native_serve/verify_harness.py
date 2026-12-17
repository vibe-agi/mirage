"""Unified model-agnostic verification gate for T99 parity, greedy exactness, NiH, speed & health."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


@dataclass
class GateCheck:
    name: str
    passed: bool
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)


def verify_t99_parity(
    checkpoints: Mapping[str, float],
    *,
    tol: float = 0.0,
    name: str = "t99_parity",
) -> GateCheck:
    """Verify per-checkpoint max absolute error against tolerance (0.0 = bit-exact)."""
    if not math.isfinite(tol) or tol < 0:
        return GateCheck(name, False, "invalid error tolerance")
    if not checkpoints:
        return GateCheck(name, False, "no checkpoints recorded")
    worst_name = ""
    worst_err = -1.0
    for ckpt, err in checkpoints.items():
        val = float(err)
        if not math.isfinite(val) or val < 0:
            return GateCheck(name, False, f"invalid absolute error at {ckpt}")
        if val > worst_err:
            worst_err = val
            worst_name = ckpt
    passed = worst_err <= tol
    detail = (
        f"{len(checkpoints)} checkpoints passed (worst={worst_name} {worst_err:.2e} <= {tol:.2e})"
        if passed
        else f"checkpoint {worst_name} error {worst_err:.2e} exceeds {tol:.2e}"
    )
    return GateCheck(
        name=name,
        passed=passed,
        detail=detail,
        metrics={"checkpoints": len(checkpoints), "worst_ckpt": worst_name, "max_err": worst_err, "tol": tol},
    )


def verify_greedy_parity(
    baseline_tokens: Sequence[int],
    candidate_tokens: Sequence[int],
    *,
    baseline_logprobs: Optional[Sequence[float]] = None,
    candidate_logprobs: Optional[Sequence[float]] = None,
    logprob_tol: float = 0.0,
    name: str = "greedy_parity",
) -> GateCheck:
    """Verify exact token parity (and optional logprob parity) between baseline and candidate outputs."""
    if not len(baseline_tokens) or not len(candidate_tokens):
        return GateCheck(name, False, "missing token evidence")
    if len(baseline_tokens) != len(candidate_tokens):
        return GateCheck(
            name,
            False,
            f"token length mismatch: baseline={len(baseline_tokens)} candidate={len(candidate_tokens)}",
            {"baseline_len": len(baseline_tokens), "candidate_len": len(candidate_tokens)},
        )
    for idx, (a, b) in enumerate(zip(baseline_tokens, candidate_tokens)):
        if a != b:
            return GateCheck(
                name,
                False,
                f"token mismatch at index {idx}: baseline={a} candidate={b}",
                {"first_diff_idx": idx, "baseline": a, "candidate": b},
            )
    max_lp_diff = 0.0
    if baseline_logprobs is not None or candidate_logprobs is not None:
        if baseline_logprobs is None or candidate_logprobs is None:
            return GateCheck(name, False, "logprob sequence missing on one side")
        if not math.isfinite(logprob_tol) or logprob_tol < 0:
            return GateCheck(name, False, "invalid logprob tolerance")
        if len(baseline_logprobs) != len(baseline_tokens) or len(candidate_logprobs) != len(candidate_tokens):
            return GateCheck(name, False, "logprob length mismatch")
        for idx, (la, lb) in enumerate(zip(baseline_logprobs, candidate_logprobs)):
            diff = abs(float(la) - float(lb))
            if not math.isfinite(diff):
                return GateCheck(name, False, f"non-finite logprob at index {idx}")
            if diff > max_lp_diff:
                max_lp_diff = diff
            if diff > logprob_tol:
                return GateCheck(
                    name,
                    False,
                    f"logprob mismatch at index {idx}: |{la} - {lb}| = {diff:.3e} > {logprob_tol:.3e}",
                    {"first_diff_idx": idx, "max_lp_diff": diff},
                )
    return GateCheck(
        name=name,
        passed=True,
        detail=f"{len(candidate_tokens)}/{len(baseline_tokens)} tokens exact (max_lp_diff={max_lp_diff:.2e})",
        metrics={"tokens": len(candidate_tokens), "max_lp_diff": max_lp_diff},
    )


def verify_passkey(expected: str, output: str, *, name: str = "passkey_nih") -> GateCheck:
    """Verify Needle-in-a-Haystack passkey extraction."""
    ok = bool(expected.strip()) and re.search(r"(?<![a-zA-Z0-9_])" + re.escape(expected) + r"(?![a-zA-Z0-9_])", output) is not None
    return GateCheck(
        name=name,
        passed=ok,
        detail=f"passkey {'found' if ok else 'MISSING'} ({expected!r})",
        metrics={"expected": expected, "matched": ok},
    )


def verify_speed_monotonic(
    baseline_tps: float,
    candidate_tps: float,
    *,
    min_ratio: float = 1.0,
    name: str = "monotonic_speed",
) -> GateCheck:
    """Enforce Mirage Iron Invariant #2: candidate throughput >= min_ratio * baseline."""
    if not all(math.isfinite(x) and x > 0 for x in (baseline_tps, candidate_tps, min_ratio)):
        return GateCheck(name, False, "invalid throughput or ratio")
    ratio = float(candidate_tps) / float(baseline_tps)
    passed = ratio >= min_ratio
    pct = (ratio - 1.0) * 100.0
    return GateCheck(
        name=name,
        passed=passed,
        detail=f"{baseline_tps:.2f} -> {candidate_tps:.2f} tok/s ({ratio:.3f}x, {pct:+.1f}%)",
        metrics={"baseline_tps": baseline_tps, "candidate_tps": candidate_tps, "ratio": ratio},
    )


def verify_cluster_health(
    host_stats: Iterable[Mapping[str, Any]],
    *,
    min_mem_gib: float = 8.0,
    max_temp_c: float = 89.0,
    name: str = "cluster_health",
) -> GateCheck:
    """Enforce Mirage Iron Invariant #3: MemAvailable >= 8 GiB and board temp <= 89C on every rank."""
    stats = list(host_stats)
    if not stats:
        return GateCheck(name, False, "empty host_stats")
    if not all(s.get(k) is not None and math.isfinite(float(s[k])) for s in stats for k in ("mem_avail_gib", "temp_c")):
        return GateCheck(name, False, "missing or non-finite host readings")
    min_mem = min(float(s["mem_avail_gib"]) for s in stats)
    max_temp = max(float(s["temp_c"]) for s in stats)
    passed = (min_mem >= min_mem_gib) and (max_temp <= max_temp_c)
    return GateCheck(
        name=name,
        passed=passed,
        detail=f"min_mem={min_mem:.2f} GiB (>= {min_mem_gib:.1f}), max_temp={max_temp:.1f}C (<= {max_temp_c:.1f})",
        metrics={"ranks": len(stats), "min_mem_gib": min_mem, "max_temp_c": max_temp},
    )


class VerificationGate:
    """Aggregates named GateCheck results into a structured acceptance report."""

    def __init__(self, suite: str) -> None:
        self.suite = suite
        self.checks: List[GateCheck] = []

    def add(self, check: GateCheck) -> GateCheck:
        self.checks.append(check)
        return check

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite": self.suite,
            "passed": self.passed,
            "total": len(self.checks),
            "failed": sum(1 for c in self.checks if not c.passed),
            "checks": [asdict(c) for c in self.checks],
        }

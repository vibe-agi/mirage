"""D1: draft acceptance of a drafter on the W2 hold-out, batched, and the ship decision (offline).

What production measures: the TP4 serve drafts **greedily** (the drafter's own argmax chain) for
greedy and sampled requests alike (production runs without ``MIRAGE_V41_DSPARK_COUPLED``), and the
verify keeps the leading drafts equal to the target's own tokens. So on a hold-out trace,
greedy or sampled, a drafter's accepted drafts at anchor P are the leading rows i whose draft equals
``tokens[P + 2 + i]``, the realized stream (dspark_reference.accepted_drafts). Under the
confidence cap (dspark_reference.confidence_k, conf 0.1) the verified k is ``min(accepted, k_conf)``.
Tokens per verify = 1 + accepted (the target's own token always lands).

``record`` runs the drafter over every anchor of every hold-out trace with the trainer's batched
forward (dspark_train.DraftTrainer.forward, own Markov chain, no gradient): the reference
recorder's arithmetic for many anchors at once (dspark_train.py ``check`` measures the remaining gap
to the official-kernel recorder; it is the same for both arms, so the paired comparison stands).
``compare`` pairs two recordings (the current H8 drafter and a candidate), anchor by anchor, per
hold-out group (w2_convert's meta["group"]), and applies the ship rule:

    ship  iff  sampled hold-out: tokens/verify (capped) gain >= 3 %   (production samples)
          and  greedy hold-out:  tokens/verify (capped) candidate >= base (no drop)

Per group it reports tokens/verify at k = 5 and capped, the first-draft hit rate, per-row
acceptance P(row i accepted | rows < i accepted) and the survival curve, and the paired change with
two standard errors: per anchor (iid) and per trace (clustered; anchors of one trace are
correlated, so the clustered one is the honest one).

    python3 dspark_holdout_eval.py record --official DIR --checkpoint DIR --holdout holdout.json \
        [--weights overrides.pt] --output arm.pt [--kernel-override stub.py] [--batch 64]
    python3 dspark_holdout_eval.py compare base.pt candidate.pt --output decision.json

Everything but ``record`` is torch-free (tests/test_deepseek_v41_d1_finetune.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ROWS = 5
CONFIDENCE_CAP = 0.1  # dspark_reference.CONFIDENCE_CAP
MIN_SAMPLED_GAIN = 0.03
SAMPLED_GROUP = "holdout_sampled"
GREEDY_GROUP = "holdout"


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


# ---- per-anchor metrics (torch-free) -----------------------------------------------------------

def accepted_counts(drafts: list[list[int]], anchors: list[int], tokens: list[int]) -> list[int]:
    """Leading drafts equal to the realized stream: row i of anchor P drafts position P + 2 + i."""
    out = []
    for row, anchor in zip(drafts, anchors):
        count = 0
        for i, draft in enumerate(row):
            position = anchor + 2 + i
            if position >= len(tokens) or tokens[position] != draft:
                break
            count += 1
        out.append(count)
    return out


def confidence_k(confidence: list[float], threshold: float = CONFIDENCE_CAP) -> int:
    """dspark_reference.confidence_k: the largest k with prod_{i<k} sigmoid(c_i) >= threshold."""
    survival, k = 1.0, 0
    for value in confidence:
        survival *= 1.0 / (1.0 + math.exp(-value)) if value > -700 else 0.0
        if survival < threshold:
            break
        k += 1
    return k


def arm_counts(arm: dict, tokens: list[int]) -> tuple[list[int], list[int]]:
    """(accepted at k = 5, accepted under the confidence cap) per anchor of one recorded trace."""
    accepted = accepted_counts(arm["drafts"], arm["anchors"], tokens)
    capped = [min(a, confidence_k(c)) for a, c in zip(accepted, arm["confidence"])]
    return accepted, capped


def row_acceptance(accepted: list[int], rows: int = ROWS) -> dict:
    """Per row i: P(row i accepted | rows < i accepted) and the survival P(accepted > i)."""
    n = len(accepted)
    reached = [sum(a >= i for a in accepted) for i in range(rows + 1)]
    return {"conditional": [reached[i + 1] / reached[i] if reached[i] else None for i in range(rows)],
            "survival": [reached[i + 1] / n if n else None for i in range(rows)]}


def summarize(accepted: list[int], capped: list[int]) -> dict:
    n = len(accepted)
    require(n > 0 and n == len(capped), "no anchors")
    return {"anchors": n,
            "tokens_per_verify_k5": 1 + sum(accepted) / n,
            "tokens_per_verify_capped": 1 + sum(capped) / n,
            "first_draft_hit_rate": sum(a > 0 for a in accepted) / n,
            "rows": row_acceptance(accepted)}


def paired(a: list[int], b: list[int], clusters: list[int]) -> dict:
    """Paired change b - a of per-anchor counts: mean, the iid standard error and the standard error
    clustered by trace (``clusters``: the trace index of each anchor; the ratio estimator's
    linearization over traces)."""
    n = len(a)
    require(n > 1 and n == len(b) == len(clusters), "paired recordings differ in length")
    d = [y - x for x, y in zip(a, b)]
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    totals: dict[int, list[float]] = {}
    for c, x in zip(clusters, d):
        t = totals.setdefault(c, [0.0, 0])
        t[0] += x
        t[1] += 1
    k = len(totals)
    resid = [s - mean * m for s, m in totals.values()]
    se_trace = math.sqrt(sum(r * r for r in resid) * k / (k - 1)) / n if k > 1 else float("nan")
    return {"anchors": n, "traces": k, "differing": sum(x != 0 for x in d), "mean_delta": mean,
            "se_anchor": math.sqrt(var / n), "se_trace": se_trace}


def compare_groups(base: dict, cand: dict, tokens: dict[str, list[int]]) -> dict:
    """Per group (and ``all``): both arms' summaries and the paired changes. ``base`` / ``cand``:
    the ``traces`` maps of two recordings (name -> {group, anchors, drafts, confidence});
    ``tokens``: name -> the trace's tokens."""
    require(set(base) == set(cand), "the recordings cover different traces")
    pools: dict[str, dict[str, list]] = {}
    for index, name in enumerate(sorted(base)):
        a, b = base[name], cand[name]
        require(a["anchors"] == b["anchors"] and a.get("group") == b.get("group"), f"{name}: anchors differ")
        acc_a, cap_a = arm_counts(a, tokens[name])
        acc_b, cap_b = arm_counts(b, tokens[name])
        for group in (a.get("group") or "ungrouped", "all"):
            pool = pools.setdefault(group, {"acc_a": [], "cap_a": [], "acc_b": [], "cap_b": [], "cluster": []})
            pool["acc_a"] += acc_a
            pool["cap_a"] += cap_a
            pool["acc_b"] += acc_b
            pool["cap_b"] += cap_b
            pool["cluster"] += [index] * len(acc_a)
    out = {}
    for group, pool in sorted(pools.items()):
        sa, sb = summarize(pool["acc_a"], pool["cap_a"]), summarize(pool["acc_b"], pool["cap_b"])
        out[group] = {
            "base": sa, "candidate": sb,
            "gain_capped": sb["tokens_per_verify_capped"] / sa["tokens_per_verify_capped"] - 1,
            "gain_k5": sb["tokens_per_verify_k5"] / sa["tokens_per_verify_k5"] - 1,
            "paired_capped": paired(pool["cap_a"], pool["cap_b"], pool["cluster"]),
            "paired_k5": paired(pool["acc_a"], pool["acc_b"], pool["cluster"]),
        }
    return out


def decide(groups: dict, sampled: str = SAMPLED_GROUP, greedy: str = GREEDY_GROUP,
           min_gain: float = MIN_SAMPLED_GAIN, metric: str = "tokens_per_verify_capped") -> dict:
    """The D1 ship rule (module docstring) on compare_groups' output."""
    require(sampled in groups and greedy in groups, f"needs groups {sampled!r} and {greedy!r}, has {sorted(groups)}")
    s, g = groups[sampled], groups[greedy]
    sampled_gain = s["candidate"][metric] / s["base"][metric] - 1
    greedy_delta = g["candidate"][metric] - g["base"][metric]
    checks = {
        "sampled_gain": {"value": sampled_gain, "threshold": min_gain, "pass": sampled_gain >= min_gain,
                         "base": s["base"][metric], "candidate": s["candidate"][metric]},
        "greedy_no_drop": {"value": greedy_delta, "pass": greedy_delta >= 0.0,
                           "base": g["base"][metric], "candidate": g["candidate"][metric]},
    }
    ship = all(c["pass"] for c in checks.values())
    noise = {"sampled_se_trace": s["paired_capped"]["se_trace"], "greedy_se_trace": g["paired_capped"]["se_trace"]}
    return {"ship": ship, "metric": metric, "checks": checks, "noise_tokens_per_verify": noise,
            "rule": f"{sampled} {metric} gain >= {min_gain:.0%} and {greedy} {metric} does not drop"}


# ---- recording (torch) --------------------------------------------------------------------------

def record_trace(trainer, sequence, batch: int = 64, limit: int | None = None) -> dict:
    """Drafts and confidence at every anchor of one trace (the trainer's batched forward, own
    Markov chain): {anchors, drafts [S][5], confidence [S][5]} as lists."""
    import torch

    device = trainer.m.head.weight.device
    win = trainer.args.window_size
    anchors_all = [q for q in range(sequence.prefill - 1, sequence.positions)]
    if limit is not None:
        anchors_all = anchors_all[:limit]
    drafts, confidence = [], []
    with torch.no_grad():
        for i in range(0, len(anchors_all), batch):
            anchors = anchors_all[i:i + batch]
            first = max(0, min(anchors) - win + 1)
            windows = trainer.window_kv(sequence.rows(first, max(anchors)).to(device), first)
            inputs = torch.tensor([sequence.tokens[p + 1] for p in anchors], device=device)
            _, conf, out = trainer.forward(windows, first, torch.tensor(anchors, device=device), inputs, None)
            drafts += out.tolist()
            confidence += conf.float().tolist()
    return {"anchors": anchors_all, "drafts": drafts, "confidence": confidence}


def _cli_record(ns) -> int:
    import hashlib

    import torch

    import dspark_train as dt

    manifest = json.loads(ns.holdout.read_text())
    require(manifest.get("kind") == "mirage.d4.dspark-holdout" and manifest.get("traces"), "not a hold-out manifest")
    paths = [Path(e["path"]) for e in manifest["traces"]]
    modules = dt._load_modules(ns)  # checkpoint + --weights overrides + the H8 head numerics
    trainer = dt.DraftTrainer(modules)
    traces = {}
    for index, path in enumerate(paths):
        sequence = dt.load_sequence(path)
        name = f"{index:03d}-{path.stem}"
        recorded = record_trace(trainer, sequence, ns.batch, ns.limit)
        recorded.update({"path": str(path), "group": sequence.meta.get("group"),
                         "request_id": sequence.meta.get("request_id")})
        traces[name] = recorded
        accepted, capped = arm_counts(recorded, sequence.tokens)
        print(json.dumps({"trace": name, "group": recorded["group"], **{
            k: v for k, v in summarize(accepted, capped).items() if k != "rows"}}), flush=True)
    sha = (lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    value = {"kind": "mirage.d1.holdout-recording", "schema": 1, "traces": traces,
             "provenance": {"holdout": str(ns.holdout), "holdout_sha256": sha(ns.holdout),
                            "weights": str(ns.weights) if ns.weights else None,
                            "weights_sha256": sha(ns.weights) if ns.weights else None,
                            "checkpoint": str(ns.checkpoint), "head_numerics": ns.head_numerics,
                            "kernels": "CPU-override" if ns.kernel_override else "official-kernels",
                            "forward": "dspark_train.DraftTrainer.forward (batched)", "device": ns.device,
                            "limit": ns.limit, "torch": torch.__version__}}
    ns.output.write_text(json.dumps(value))
    return 0


def _tokens_of(recording: dict) -> dict[str, list[int]]:
    """Each recorded trace's token stream (torch.load of its trace; only ``compare`` needs it)."""
    import torch

    out = {}
    for name, entry in recording["traces"].items():
        value = torch.load(entry["path"], map_location="cpu", weights_only=True)
        out[name] = [int(t) for t in value["tokens"].tolist()]
    return out


def _cli_compare(ns) -> int:
    base = json.loads(ns.base.read_text())
    cand = json.loads(ns.candidate.read_text())
    for value in (base, cand):
        require(value.get("kind") == "mirage.d1.holdout-recording", "not a hold-out recording")
    require(base["provenance"]["holdout_sha256"] == cand["provenance"]["holdout_sha256"],
            "the recordings used different hold-out manifests")
    groups = compare_groups(base["traces"], cand["traces"], _tokens_of(base))
    decision = decide(groups, ns.sampled_group, ns.greedy_group, ns.min_gain)
    result = {"kind": "mirage.d1.holdout-decision", "decision": decision, "groups": groups,
              "base": base["provenance"], "candidate": cand["provenance"]}
    ns.output.write_text(json.dumps(result, indent=1))
    print(json.dumps({"ship": decision["ship"], "checks": decision["checks"],
                      "noise": decision["noise_tokens_per_verify"]}, indent=1))
    return 0 if decision["ship"] else 10


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("record", help="drafts + confidence at every hold-out anchor")
    rec.add_argument("--official", type=Path, required=True)
    rec.add_argument("--checkpoint", type=Path, required=True)
    rec.add_argument("--holdout", type=Path, required=True, help="w2_convert's holdout.json")
    rec.add_argument("--weights", type=Path, help="dspark_train.py overrides (none: the current drafter)")
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--device", default="cuda")
    rec.add_argument("--kernel-override", type=Path)
    rec.add_argument("--head-numerics", default="fp8:32x32:ue8m0", help="the serving head (H8)")
    rec.add_argument("--max-seq-len", type=int, default=1 << 17)
    rec.add_argument("--batch", type=int, default=64)
    rec.add_argument("--limit", type=int, help="anchors per trace (smoke runs)")
    cmp = sub.add_parser("compare", help="paired comparison and the ship decision (exit 0 ship, 10 not)")
    cmp.add_argument("base", type=Path)
    cmp.add_argument("candidate", type=Path)
    cmp.add_argument("--output", type=Path, required=True)
    cmp.add_argument("--sampled-group", default=SAMPLED_GROUP)
    cmp.add_argument("--greedy-group", default=GREEDY_GROUP)
    cmp.add_argument("--min-gain", type=float, default=MIN_SAMPLED_GAIN)
    ns = parser.parse_args(argv)
    if ns.command == "record":
        return _cli_record(ns)
    return _cli_compare(ns)


if __name__ == "__main__":
    raise SystemExit(main())

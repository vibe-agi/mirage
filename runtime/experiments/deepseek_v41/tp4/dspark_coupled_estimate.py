#!/usr/bin/env python3
"""V2 coupled drafts: offline estimate of DSpark acceptance on SAMPLED requests,
greedy drafts vs coupled drafts (docs/plans/deepseek-v41-dspark-drafter.md §5.7).

Inputs: the M1 reference recordings (dspark_reference.py record: per anchor the
drafter's top-32 biased logits of each of the 5 rows, the greedy drafts) and the
trace they were recorded on (trace.pt: the target's GREEDY token stream). The
traces carry no target logits, so the target's distribution at each drafted
position is MODELLED, never measured:

  p = softmax(z_q + sigma_i * eps) over the drafter's top-32 ids, eps ~ N(0, 1)
  iid, conditioned on argmax(p) == the target's greedy token at that position
  (rejection sampling; the minimal edit "raise that token to the top" when it
  does not occur), sigma_i calibrated per draft row i so that the model's
  greedy agreement P(argmax p == argmax q) equals the trace's measured
  agreement of row i (tested only where rows < i matched, as the recorder's
  accepted_drafts counts them).

For each modelled p and the drafter's q, with the request's sampling rule
(temperature, top-p nucleus over the 32 ids, renormalized; the target's
id-ordered inverse CDF with ONE shared uniform per position, sampler.hpp):
  greedy draft  : accepted with probability p(argmax q);
  coupled draft : accepted with probability sum_v |I_p(v) & I_q(v)| (the
                  overlap of the two id-ordered CDF intervals of each token).
Expected accepted drafts at k = 5 per anchor: sum_j prod_{i<j} a_i (rows
treated as conditionally independent given the recorded greedy-chain logits;
past the first row whose greedy draft left the trace, the target's greedy token
is unknown and p is drawn from the unconditioned model).
Second model, "row-0 proxy" (rows >= 1, no noise): the target at A + 2 + i is
stood in for by the drafter's row 0 of anchor A + i (same context when rows < i
matched): real distribution shapes, per-row conditional acceptance.
Also reported: the "self" bound (p = q exactly: coupled = 1, greedy = q's own
argmax mass) and the greedy-request numbers the trace measures exactly.

Throughput: the throughput k rule on the mean survival curve with the live
T_ms curve (V1 production: T(0..5) = 38.0, 46.7, 52.1, 55.9, 63.1, 65.3 ms,
draft step 5.9 ms) -- a rough projection, not a measurement.

  python3 dspark_coupled_estimate.py --drafts code-drafts.pt --trace code-trace.pt \
      [--temperature 1 --top-p 0.95] [--samples 64] [--seed 0] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

T_MS = [38.0, 46.7, 52.1, 55.9, 63.1, 65.3]
DRAFT_MS = 5.9


def load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


def nucleus_probs(logits: np.ndarray, temperature: float, top_p: float) -> np.ndarray:
    """softmax(logits / T), cut to the smallest prefix (by prob desc, ties by
    position = the recorded topk order) reaching top_p, renormalized."""
    z = logits / max(temperature, 1e-5)
    z = z - z.max()
    w = np.exp(z)
    p = w / w.sum()
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, top_p * cum[-1] - 1e-12) + 1) if top_p < 1.0 else len(p)
    keep = np.zeros_like(p, dtype=bool)
    keep[order[:n]] = True
    out = np.where(keep, p, 0.0)
    return out / out.sum()


def coupled_overlap(p: np.ndarray, q: np.ndarray, ids: np.ndarray) -> float:
    """P(F_p^-1(U) == F_q^-1(U)) for the id-ordered inverse CDFs (one shared U)."""
    order = np.argsort(ids, kind="stable")
    pp, qq = p[order], q[order]
    hp, hq = np.cumsum(pp), np.cumsum(qq)
    lp, lq = hp - pp, hq - qq
    overlap = np.clip(np.minimum(hp, hq) - np.maximum(lp, lq), 0.0, None)
    return float(overlap[(pp > 0) & (qq > 0)].sum())


def model_targets(zq: np.ndarray, target_index: int, sigma: float, samples: int, rng) -> list[np.ndarray]:
    """Posterior samples of target logits given argmax == target_index."""
    out = []
    for _ in range(samples):
        zp = None
        for _attempt in range(64):
            cand = zq + sigma * rng.standard_normal(zq.shape)
            if int(np.argmax(cand)) == target_index:
                zp = cand
                break
        if zp is None:  # the minimal edit
            zp = zq + sigma * rng.standard_normal(zq.shape)
            others = np.delete(zp, target_index)
            zp[target_index] = max(zp[target_index], others.max() + 1e-3)
        out.append(zp)
    return out


def agreement_model(zq_rows: list[np.ndarray], sigma: float, rng, draws: int = 16) -> float:
    hits = 0
    total = 0
    for zq in zq_rows:
        top = int(np.argmax(zq))
        for _ in range(draws):
            hits += int(np.argmax(zq + sigma * rng.standard_normal(zq.shape)) == top)
            total += 1
    return hits / max(total, 1)


def calibrate(zq_rows: list[np.ndarray], target: float, rng) -> float:
    if not zq_rows:
        return 0.0
    if target >= 0.999:
        return 0.0
    lo, hi = 0.0, 16.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if agreement_model(zq_rows, mid, rng) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def k_rule(survival: list[float]) -> tuple[int, float]:
    best_k, best = 0, 1.0 / (T_MS[0] + DRAFT_MS)
    for k in range(1, 6):
        rate = (1.0 + sum(survival[:k])) / (T_MS[k] + DRAFT_MS)
        if rate > best:
            best_k, best = k, rate
    return best_k, best * 1000.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--drafts", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    d = load(a.drafts)
    tokens = [int(t) for t in load(a.trace)["tokens"].tolist()]
    anchors = d["anchors"].numpy()
    drafts = d["drafts"].numpy()
    values = d["logits_top_values"].double().numpy()  # [S, 5, 32]
    ids = d["logits_top_ids"].numpy()
    steps, block = drafts.shape
    # Greedy requests (exact, from the trace): leading greedy drafts equal to the stream.
    greedy_accept = []
    for s in range(steps):
        n = 0
        for i in range(block):
            pos = int(anchors[s]) + 2 + i
            if pos >= len(tokens) or tokens[pos] != int(drafts[s, i]):
                break
            n += 1
        greedy_accept.append(n)
    # Per-row measured agreement (tested where rows < i matched) for the calibration.
    tested = [0] * block
    agreed = [0] * block
    rows_for_cal = [[] for _ in range(block)]
    for s in range(steps):
        for i in range(block):
            pos = int(anchors[s]) + 2 + i
            if pos >= len(tokens):
                break
            tested[i] += 1
            rows_for_cal[i].append(values[s, i])
            if tokens[pos] != int(drafts[s, i]):
                break
            agreed[i] += 1
    measured = [agreed[i] / tested[i] if tested[i] else 0.0 for i in range(block)]
    sigma = [calibrate(rows_for_cal[i], measured[i], rng) for i in range(block)]
    # Sampled requests under the model.
    a_greedy = np.zeros((steps, block))
    a_coupled = np.zeros((steps, block))
    a_self_greedy = np.zeros((steps, block))
    outside = 0
    for s in range(steps):
        matched = True  # rows < i equal the trace: the trace token is the target's greedy here
        for i in range(block):
            pos = int(anchors[s]) + 2 + i
            zq, row_ids = values[s, i], ids[s, i]
            q = nucleus_probs(zq, a.temperature, a.top_p)
            top = int(np.argmax(zq))
            a_self_greedy[s, i] = q[top]
            if pos >= len(tokens):
                continue
            if matched:
                where = np.nonzero(row_ids == tokens[pos])[0]
                if len(where) == 0:
                    outside += 1  # the target's greedy token is not in the drafter's top 32: both 0
                    matched = False
                    continue
                targets = model_targets(zq, int(where[0]), sigma[i], a.samples, rng)
            else:
                # The drafted prefix left the greedy trace: the target's context is
                # the drafted one, whose greedy token the trace does not show (prior).
                targets = [zq + sigma[i] * rng.standard_normal(zq.shape) for _ in range(a.samples)]
            g, c = 0.0, 0.0
            for zp in targets:
                p = nucleus_probs(zp, a.temperature, a.top_p)
                g += p[top]
                c += coupled_overlap(p, q, row_ids)
            a_greedy[s, i] = g / a.samples
            a_coupled[s, i] = c / a.samples
            matched = matched and tokens[pos] == int(drafts[s, i])
    # Second model ("row-0 proxy", rows >= 1 only, no noise model): the target at
    # position A + 2 + i is stood in for by the drafter's own best-informed
    # prediction of it, row 0 of anchor A + i (the trace context), where rows < i of
    # anchor A matched the trace (so both see the same context). Real distribution
    # shapes, agreement ~ the drafter's horizon gap; per-row conditional means.
    by_anchor = {int(anchors[s]): s for s in range(steps)}
    proxy = [[[], []] for _ in range(block)]
    for s in range(steps):
        for i in range(1, block):
            if any(int(anchors[s]) + 2 + j >= len(tokens) or tokens[int(anchors[s]) + 2 + j] != int(drafts[s, j])
                   for j in range(i)):
                break
            t = by_anchor.get(int(anchors[s]) + i)
            if t is None:
                break
            ids_q, ids_p = ids[s, i], ids[t, 0]
            union = np.union1d(ids_q, ids_p)
            zq = np.full(len(union), -np.inf)
            zp = np.full(len(union), -np.inf)
            zq[np.searchsorted(union, ids_q)] = values[s, i]
            zp[np.searchsorted(union, ids_p)] = values[t, 0]
            q = nucleus_probs(zq, a.temperature, a.top_p)
            p = nucleus_probs(zp, a.temperature, a.top_p)
            proxy[i][0].append(float(p[int(np.argmax(zq))]))
            proxy[i][1].append(coupled_overlap(p, q, union))
    proxy_rows = {"rows": list(range(1, block)),
                  "greedy_drafts": [float(np.mean(proxy[i][0])) if proxy[i][0] else None for i in range(1, block)],
                  "coupled_drafts": [float(np.mean(proxy[i][1])) if proxy[i][1] else None for i in range(1, block)],
                  "positions": [len(proxy[i][0]) for i in range(1, block)]}

    def expected(acc: np.ndarray) -> tuple[float, list[float]]:
        surv = np.cumprod(acc, axis=1)
        return float(surv.sum(axis=1).mean()), [float(x) for x in surv.mean(axis=0)]

    eg, sg = expected(a_greedy)
    ec, sc = expected(a_coupled)
    es, ss = expected(a_self_greedy)
    greedy_req = float(np.mean(greedy_accept))
    greedy_surv = [float(np.mean([n > i for n in greedy_accept])) for i in range(block)]
    kg, rg = k_rule(sg)
    kc, rc = k_rule(sc)
    kq, rq = k_rule(greedy_surv)
    result = {
        "label": "MODEL ESTIMATE (target distribution modelled, see the docstring)",
        "drafts": a.drafts, "trace": a.trace, "steps": int(steps),
        "sampling": {"temperature": a.temperature, "top_p": a.top_p},
        "greedy_request": {"accepted_k5": greedy_req, "survival": greedy_surv, "k_rule": kq, "tok_s": rq},
        "measured_row_agreement": measured, "sigma": sigma,
        "target_outside_top32": outside,
        "sampled_greedy_drafts": {"accepted_k5": eg, "per_row_mean": [float(x) for x in a_greedy.mean(axis=0)],
                                  "survival": sg, "k_rule": kg, "tok_s": rg},
        "sampled_coupled_drafts": {"accepted_k5": ec, "per_row_mean": [float(x) for x in a_coupled.mean(axis=0)],
                                   "survival": sc, "k_rule": kc, "tok_s": rc},
        "row0_proxy_conditional_acceptance": proxy_rows,
        "self_bound_greedy_drafts": {"accepted_k5": es, "survival": ss},
        "self_bound_coupled_drafts": {"accepted_k5": float(block)},
        "gain_accepted_k5": ec - eg,
        "gain_tok_s": rc - rg,
    }
    print(json.dumps(result, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())

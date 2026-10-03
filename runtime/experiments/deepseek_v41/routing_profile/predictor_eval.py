#!/usr/bin/env python3
"""Early-Router predictor for V4.1 decode prefetch, evaluated on traced Router inputs (V10).

Capture windows record each token's Router input (post-norm FFN input, BF16) at every layer.
The official Router of layer L is sqrt(softplus(x @ W_L^T)) + b_L, top-6 (gate_temp 1; the bias
only selects). The early-Router predictor for layer L+1 applies W_{L+1}, b_{L+1} to layer L's
Router input, which is known about one layer ahead; it ranks all 384 Experts and prefetches the
top k.

Checks and metrics (JSON + markdown):
  * self-consistency gate: Router_L(input_L) must reproduce the traced layer-L routes;
  * precision@k = |top-k ∩ actual| / k and recall@k = |top-k ∩ actual| / 6, for k = 6, 8, 10,
    over layers 1..39, for decode steps and prompt rows, plus a per-layer recall curve;
  * the free baseline "previous token's Experts at the same layer", alone and in union with
    early-Router top-k;
  * miss coverage: the V7 LRU is replayed over each capture window's decode steps (prewarm from
    the other sessions' popularity, per owner). Reported: the share of misses at layers 1..39 that
    the prediction contains (prefetchable), and the extra reads per decode step (predicted keys that
    were neither cached nor used).
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

import arena_replay as ar
import trace_data as td

L, E, OE = td.LAYERS, td.EXPERTS, td.OWNER_EXPERTS
KS = (6, 8, 10)


def load_router(checkpoint: Path, index: Path):
    import torch  # noqa: F401  (safetensors "pt" handles BF16)
    from safetensors import safe_open

    weight_map = json.loads(index.read_text())["weight_map"]
    weights, biases = [], []
    handles = {}
    for layer in range(L):
        tensors = []
        for name in (
            f"layers.{layer}.ffn.gate.weight",
            f"layers.{layer}.ffn.gate.bias",
        ):
            shard = weight_map[name]
            if shard not in handles:
                handles[shard] = safe_open(str(checkpoint / shard), framework="pt")
            tensors.append(handles[shard].get_tensor(name).float().numpy())
        weights.append(tensors[0])
        biases.append(tensors[1])
    return np.stack(weights), np.stack(biases)  # [40, 384, 5120], [40, 384]


def router_rank(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Experts by descending selection score (sqrt(softplus(x W^T)) + bias); x [n, 5120]."""
    scores = np.sqrt(np.logaddexp(0.0, x @ weight.T)) + bias
    return np.argsort(-scores, axis=1, kind="stable")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="official V4.1 safetensors shards",
    )
    parser.add_argument(
        "--index", type=Path, required=True, help="model.safetensors.index.json"
    )
    parser.add_argument(
        "--slots",
        type=int,
        default=4096,
        help="per-owner arena for the miss-coverage replay",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    windows = td.load_windows(args.trace, args.windows)
    capture = [w for w in windows if w.ffn is not None]
    if not capture:
        raise SystemExit("no capture windows traced yet")
    weight, bias = load_router(args.checkpoint, args.index)
    segments = td.session_segments(windows)
    report = {
        "capture_windows": len(capture),
        "tokens": int(sum(len(w.roles) for w in capture)),
    }
    self_ok = self_total = 0
    hits = {(phase, k): 0 for phase in ("decode", "prompt") for k in KS}
    rows = {"decode": 0, "prompt": 0}
    layer_recall = np.zeros((L, len(KS)))
    layer_rows = np.zeros(L)
    prev_hits = {"decode": 0, "prompt": 0}
    union_hits = {(phase, k): 0 for phase in ("decode", "prompt") for k in KS}
    union_size = {(phase, k): 0 for phase in ("decode", "prompt") for k in KS}
    coverage = {k: [0, 0] for k in KS}  # covered misses, misses (layers 1..39)
    extra = {k: 0 for k in KS}
    decode_steps = 0
    for w in capture:
        x = td.bf16_to_f32(np.asarray(w.ffn))  # [n, 40, 5120]
        routes = w.routes
        n = len(w.roles)
        valid = np.arange(n) >= w.body_offset if w.bos else np.ones(n, bool)
        roles = w.roles[w.body_offset :] if w.bos else w.roles
        dmask_body = td.decode_mask(roles)
        dmask = np.zeros(n, bool)
        dmask[w.body_offset :] = dmask_body
        ranks = {}
        for layer in range(L):
            order = router_rank(x[:, layer], weight[layer], bias[layer])
            top6 = np.sort(order[:, :6], axis=1)
            same = (top6 == np.sort(routes[:, layer], axis=1)).all(axis=1)
            self_ok += int(same[valid].sum())
            self_total += int(valid.sum())
            if layer + 1 < L:
                ranks[layer + 1] = router_rank(
                    x[:, layer], weight[layer + 1], bias[layer + 1]
                )
        for t in range(n):
            if not valid[t]:
                continue
            phase = "decode" if dmask[t] else "prompt"
            for layer in range(1, L):
                actual = set(routes[t, layer].tolist())
                rows[phase] += 1
                layer_rows[layer] += 1
                prev = (
                    set(routes[t - 1, layer].tolist())
                    if t > 0 and valid[t - 1]
                    else set()
                )
                prev_hits[phase] += len(actual & prev)
                for i, k in enumerate(KS):
                    pred = set(ranks[layer][t, :k].tolist())
                    got = len(actual & pred)
                    hits[(phase, k)] += got
                    layer_recall[layer, i] += got / 6
                    union = pred | prev
                    union_hits[(phase, k)] += len(actual & union)
                    union_size[(phase, k)] += len(union)
        # Miss coverage under the V7 policy (prewarm from the other sessions).
        train = [s for s in segments if s.session != w.session]
        body_routes = routes[w.body_offset :]
        for owner in (0, 1):
            order = ar.profile_order(ar.popularity(train, owner, "all"))
            capacity = args.slots - ar.RING
            lru = OrderedDict((key, None) for key in reversed(order[:capacity]))
            keys = ar.owner_keys(body_routes, owner)
            for t in range(len(keys)):
                if not dmask_body[t]:
                    continue  # prefill rows never change the LRU (ring promotion ignored here)
                if owner == 0:
                    decode_steps += 1
                for layer in range(L):
                    new = []
                    for key in keys[t][layer]:
                        if key in lru:
                            lru.move_to_end(key)
                        else:
                            new.append(key)
                    if layer >= 1:
                        for k in KS:
                            pred = {
                                layer * E + int(e)
                                for e in ranks[layer][t + w.body_offset, :k]
                                if (e >= OE) == (owner == 1)
                            }
                            coverage[k][1] += len(new)
                            coverage[k][0] += len(pred.intersection(new))
                            extra[k] += len(
                                [
                                    p
                                    for p in pred
                                    if p not in lru and p not in keys[t][layer]
                                ]
                            )
                    for key in new:
                        lru[key] = None
                        if len(lru) > capacity:
                            lru.popitem(last=False)
    report["self_consistency"] = self_ok / max(1, self_total)
    metrics = {}
    for phase in ("decode", "prompt"):
        for k in KS:
            metrics[f"{phase}:recall@{k}"] = hits[(phase, k)] / max(1, 6 * rows[phase])
            metrics[f"{phase}:precision@{k}"] = hits[(phase, k)] / max(
                1, k * rows[phase]
            )
            metrics[f"{phase}:union_prev_recall@{k}"] = union_hits[(phase, k)] / max(
                1, 6 * rows[phase]
            )
            metrics[f"{phase}:union_prev_size@{k}"] = union_size[(phase, k)] / max(
                1, rows[phase]
            )
        metrics[f"{phase}:prev_token_recall@6"] = prev_hits[phase] / max(
            1, 6 * rows[phase]
        )
        metrics[f"{phase}:rows"] = rows[phase]
    report["metrics"] = metrics
    report["recall_by_layer"] = {
        str(k): (layer_recall[:, i] / np.maximum(1, layer_rows)).tolist()
        for i, k in enumerate(KS)
    }
    report["miss_coverage"] = {
        str(k): {
            "covered_share": coverage[k][0] / max(1, coverage[k][1]),
            "misses": coverage[k][1],
            "extra_reads_per_decode_step": extra[k] / max(1, decode_steps),
        }
        for k in KS
    }
    report["miss_coverage_slots"] = args.slots
    report["decode_steps"] = decode_steps
    args.out.write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "recall_by_layer"}, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

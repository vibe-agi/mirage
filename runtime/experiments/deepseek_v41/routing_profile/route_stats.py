#!/usr/bin/env python3
"""Routing statistics of V4.1 on Claude-Code-like traffic (V10): popularity, concentration,
stability, locality and context sensitivity, from native_main --route-trace outputs.

Reported (JSON + markdown on stdout):
  * volume: windows, tokens by role (S prefix, M/U/T prompt, A assistant/decode);
  * concentration: share of accesses covered by the most popular C keys of an owner (in-sample
    static bound) for C = S - 192 at the slot counts, for all tokens and for decode steps;
    per-layer effective Expert count exp(entropy);
  * stability: top-C overlap between sessions and between prompt-side and decode-side popularity;
  * locality: for decode steps, the share of accesses already used by the previous 1/4/16/64 tokens
    (same layer), i.e. what a tiny recency cache would catch;
  * context sensitivity: partner windows repeat 255 session tokens with a context shorter by 256;
    route agreement (|A ∩ B| / 6) by the shorter context length. This bounds how far 512-token
    windows are from routes under the real (15K+) context.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import trace_data as td

L, E, OE = td.LAYERS, td.EXPERTS, td.OWNER_EXPERTS


def key_counts(routes: np.ndarray) -> np.ndarray:
    keys = routes.astype(np.int64) + (np.arange(L, dtype=np.int64) * E)[None, :, None]
    return np.bincount(keys.ravel(), minlength=L * E).astype(np.float64)


def owner_view(counts: np.ndarray, owner: int) -> np.ndarray:
    grid = counts.reshape(L, E)
    return grid[:, owner * OE : (owner + 1) * OE].ravel()


def coverage(counts_train: np.ndarray, counts_test: np.ndarray, capacity: int) -> float:
    """Share of test accesses on the top-`capacity` keys ranked by train counts (ties by key)."""
    order = np.lexsort((np.arange(len(counts_train)), -counts_train))
    return float(counts_test[order[:capacity]].sum() / max(1.0, counts_test.sum()))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--trace", type=Path, action="append", required=True)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--slots", default="3072,4096,4840,5632")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    slots = [int(s) for s in args.slots.split(",")]
    windows = td.load_windows(args.trace, args.windows)
    segments = td.session_segments(windows)
    report = {"windows": len(windows), "segments": len(segments)}
    role_tokens = {}
    for w in windows:
        for code in set(w.roles):
            role_tokens[code] = role_tokens.get(code, 0) + w.roles.count(code)
    report["role_tokens"] = role_tokens
    report["elapsed_s_per_window"] = (
        float(np.mean([w.elapsed_ms for w in windows]) / 1000) if windows else None
    )
    report["faults_per_window"] = (
        float(np.mean([w.faults for w in windows])) if windows else None
    )
    # Popularity by phase.
    all_counts = np.zeros(L * E)
    decode_counts = np.zeros(L * E)
    prompt_counts = np.zeros(L * E)
    prefix_counts = np.zeros(L * E)
    per_session = {}
    for seg in segments:
        dmask = td.decode_mask(seg.roles)
        roles = np.frombuffer(seg.roles.encode("ascii"), dtype=np.uint8)
        c_all = key_counts(seg.routes)
        c_dec = key_counts(seg.routes[dmask]) if dmask.any() else np.zeros(L * E)
        c_pre = (
            key_counts(seg.routes[roles == ord("S")])
            if (roles == ord("S")).any()
            else np.zeros(L * E)
        )
        all_counts += c_all
        decode_counts += c_dec
        prompt_counts += c_all - c_dec
        prefix_counts += c_pre
        slot = per_session.setdefault(seg.session, [np.zeros(L * E), np.zeros(L * E)])
        slot[0] += c_all
        slot[1] += c_dec
    report["decode_steps"] = int(decode_counts.sum() // td.TOP_K // L)
    conc = []
    for owner in (0, 1):
        for name, counts in (
            ("all", all_counts),
            ("decode", decode_counts),
            ("prompt", prompt_counts),
        ):
            view = owner_view(counts, owner)
            row = {"owner": owner, "tokens": name}
            for s in slots:
                row[str(s)] = coverage(view, view, s - 192)
            conc.append(row)
        # prompt-side popularity predicting decode-side accesses (out-of-phase static bound)
        row = {"owner": owner, "tokens": "prompt->decode"}
        for s in slots:
            row[str(s)] = coverage(
                owner_view(prompt_counts, owner),
                owner_view(decode_counts, owner),
                s - 192,
            )
        conc.append(row)
        row = {"owner": owner, "tokens": "prefix->decode"}
        for s in slots:
            row[str(s)] = coverage(
                owner_view(prefix_counts, owner),
                owner_view(decode_counts, owner),
                s - 192,
            )
        conc.append(row)
    report["concentration"] = conc
    grid = decode_counts.reshape(L, E)
    eff = []
    for layer in range(L):
        p = grid[layer] / max(1.0, grid[layer].sum())
        nz = p[p > 0]
        eff.append(float(math.exp(-(nz * np.log(nz)).sum())) if len(nz) else 0.0)
    report["decode_effective_experts_per_layer"] = eff
    # Leave-one-session-out static coverage of decode accesses (profile = other sessions, all tokens).
    loso = []
    names = sorted(per_session)
    for name in names:
        if per_session[name][1].sum() == 0:
            continue
        train_all = sum(
            (per_session[n][0] for n in names if n != name), np.zeros(L * E)
        )
        train_dec = sum(
            (per_session[n][1] for n in names if n != name), np.zeros(L * E)
        )
        if train_all.sum() == 0:
            continue
        for owner in (0, 1):
            row = {"session": name, "owner": owner}
            for s in slots:
                row[f"all:{s}"] = coverage(
                    owner_view(train_all, owner),
                    owner_view(per_session[name][1], owner),
                    s - 192,
                )
                row[f"decode:{s}"] = coverage(
                    owner_view(train_dec, owner),
                    owner_view(per_session[name][1], owner),
                    s - 192,
                )
                row[f"self:{s}"] = coverage(
                    owner_view(per_session[name][1], owner),
                    owner_view(per_session[name][1], owner),
                    s - 192,
                )
            loso.append(row)
    report["loso_static_coverage"] = loso
    # Temporal locality of decode accesses (same layer, previous k tokens of the same segment).
    lookback = (1, 4, 16, 64)
    hit = {k: 0 for k in lookback}
    total = 0
    for seg in segments:
        dmask = td.decode_mask(seg.roles)
        for t in np.flatnonzero(dmask):
            for layer in range(L):
                current = set(seg.routes[t, layer].tolist())
                total += len(current)
                for k in lookback:
                    past = seg.routes[max(0, t - k) : t, layer].ravel().tolist()
                    hit[k] += len(current.intersection(past))
    report["decode_locality"] = {str(k): hit[k] / max(1, total) for k in lookback}
    # Context sensitivity: partner (start + 256) vs its base window (start).
    by_id = {(w.session, w.start): w for w in windows}
    agree = np.zeros(256)
    count = np.zeros(256)
    exact_layers = []
    for w in windows:
        if w.kind != "partner":
            continue
        base = by_id.get((w.session, w.start - 256))
        if base is None:
            continue
        for pos_b in range(w.body_offset, len(w.roles)):
            session_index = w.start + pos_b - w.body_offset
            pos_a = session_index - base.start + base.body_offset
            if not (base.body_offset <= pos_a < len(base.roles)):
                continue
            a, b = base.routes[pos_a], w.routes[pos_b]
            same = np.array(
                [
                    len(set(a[layer].tolist()) & set(b[layer].tolist())) / 6
                    for layer in range(L)
                ]
            )
            context = (
                pos_b - w.body_offset
            )  # session tokens of context in the shorter (partner) window
            if context < 256:
                agree[context] += same.mean()
                count[context] += 1
                exact_layers.append(same)
    if count.sum():
        bands = [(0, 16), (16, 64), (64, 128), (128, 192), (192, 256)]
        report["context_agreement"] = {
            f"{a}-{b}": float(agree[a:b].sum() / max(1, count[a:b].sum()))
            for a, b in bands
        }
        report["context_agreement_by_layer"] = np.mean(exact_layers, axis=0).tolist()
    args.out.write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in (
                    "decode_effective_experts_per_layer",
                    "loso_static_coverage",
                    "context_agreement_by_layer",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

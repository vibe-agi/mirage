#!/usr/bin/env python3
"""Expert-cache replay of V4.1 decode on Claude-Code-like traffic (V10).

Per owner (owner 0 = Experts 0-191, owner 1 = 192-383 of every layer; 7,680 keys each) the store
has an arena of S slots = an LRU of S - 192 slots plus a 192-slot streaming ring (one owned layer),
following the V7 Expert-store policy (design §3.3):
  * startup prewarm fills the LRU with the first S - 192 keys of the profile order (least popular at
    the cold end);
  * prefill (prompt rows, layer-major) never changes the LRU: LRU hits keep their recency, cold
    Experts stream through the ring, which afterwards holds the last layer's cold set;
  * a decode step (assistant tokens and the last prompt token of each prefill block, which serving
    runs as a normal decode step) touches LRU hits to the MRU end, promotes ring hits to the MRU end
    without a read, and reads a miss into the MRU end, evicting the LRU tail.
h = (LRU hits + ring promotions) / decode accesses, per owner.

Variants: v7 (the policy above), admit-prefill (prefill misses also enter the LRU: plain LRU over
all traffic), static (prewarm only, decode misses bypass the cache), cold (no prewarm), and opt
(Belady with the same prewarm: the floor for any demand-paging replacement).
--promote-k adds "v7+K" runs of V7's end-of-prefill admission: while each layer's prefill blocks
are still in the ring, the blocks routed by the LAST K prompt rows move to the LRU MRU end (ring blocks
without a read, cached ones touched; each insertion evicts one LRU tail page), oldest row first; then
decode-only admission as in v7. Reported with the misses of the first 16 decode steps of each turn.
Prewarm profiles are cross-validated leave-one-session-out ("all" = every traced token of the other
sessions, "decode" = their decode steps only); "self" uses the test session's own decode popularity
(an in-sample static bound).

Timing model (design §4.1, P1): decode ms/token = 61 + 1.6 x sum over layers of max(owner-0 misses,
owner-1 misses) (both ranks read their misses in parallel; each layer waits for the slower rank).
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import statistics
from collections import OrderedDict
from pathlib import Path

import numpy as np

import trace_data as td

L, E, OE = td.LAYERS, td.EXPERTS, td.OWNER_EXPERTS
RING = 192
MAX_PROMOTE_ROWS = 64


def owner_keys(routes: np.ndarray, owner: int):
    """Per token, per layer: sorted owned keys (layer * 384 + expert) as Python lists."""
    base = (np.arange(L, dtype=np.int64) * E)[None, :, None]
    keys = routes.astype(np.int64) + base
    owned = (routes >= OE) if owner else (routes < OE)
    out = []
    for t in range(routes.shape[0]):
        out.append(
            [sorted(keys[t, layer][owned[t, layer]].tolist()) for layer in range(L)]
        )
    return out


def events(
    routes: np.ndarray, dmask: np.ndarray, owner: int, context: np.ndarray | None = None
):
    """Cache-independent event list of one segment for one owner, in order:
    ("prefill", [40 sorted unique owned keys of the block], rows, tail) for each run of prompt rows
    (layer-major), where tail[layer] lists the sorted owned keys of each of the block's last
    MAX_PROMOTE_ROWS rows (oldest first), and ("decode", [40 sorted owned keys], context, None) for each
    decode step, where context is the in-window context the traced route had (-1 when unknown)."""
    base = (np.arange(L, dtype=np.int64) * E)[None, :, None]
    keys = routes.astype(np.int64) + base
    owned = (routes >= OE) if owner else (routes < OE)
    out = []
    t, n = 0, len(dmask)
    while t < n:
        if dmask[t]:
            out.append(
                (
                    "decode",
                    [
                        sorted(keys[t, layer][owned[t, layer]].tolist())
                        for layer in range(L)
                    ],
                    int(context[t]) if context is not None else -1,
                    None,
                )
            )
            t += 1
            continue
        end = t
        while end < n and not dmask[end]:
            end += 1
        block_keys, block_owned = keys[t:end], owned[t:end]
        tail_start = max(t, end - MAX_PROMOTE_ROWS)
        out.append(
            (
                "prefill",
                [
                    np.unique(block_keys[:, layer][block_owned[:, layer]]).tolist()
                    for layer in range(L)
                ],
                end - t,
                [
                    [
                        sorted(keys[row, layer][owned[row, layer]].tolist())
                        for row in range(tail_start, end)
                    ]
                    for layer in range(L)
                ],
            )
        )
        t = end
    return out


def popularity(segments, owner: int, weight: str) -> np.ndarray:
    counts = np.zeros(L * E, dtype=np.float64)
    base = (np.arange(L, dtype=np.int64) * E)[None, :, None]
    for seg in segments:
        mask = (
            np.ones(len(seg.roles), bool)
            if weight == "all"
            else td.decode_mask(seg.roles)
        )
        if not mask.any():
            continue
        keys = (seg.routes[mask].astype(np.int64) + base).ravel()
        counts += np.bincount(keys, minlength=L * E)
    lo, hi = owner * OE, owner * OE + OE
    owned = np.zeros(L * E, bool)
    for layer in range(L):
        owned[layer * E + lo : layer * E + hi] = True
    return np.where(owned, counts, -1.0)


def profile_order(counts: np.ndarray) -> list[int]:
    """Owned keys by descending count; ties by key (layer, expert) ascending."""
    owned = np.flatnonzero(counts >= 0)
    order = sorted(owned.tolist(), key=lambda k: (-counts[k], k))
    return order


def replay(event_lists, order, slots: int, variant: str, promote_k: int = 0):
    """event_lists: per segment, events() output. Returns stats + per-decode-step layer misses.

    Each per-step row is [40 layer misses, turn, accesses, context, turn-started-by-a-prefill]."""
    capacity = max(0, slots - RING)
    lru: OrderedDict[int, None] = OrderedDict()
    if variant != "cold":
        for key in reversed(order[:capacity]):  # least popular first -> cold end
            lru[key] = None
    ring: set[int] = set()
    accesses = hits = promotions = misses = 0
    step_misses = []  # per decode step: see the docstring
    turn = 0
    after_prefill = False
    prefill_blocks = []  # per prefill block: (rows, touched keys, cold keys, promotion insertions)
    for event_list in event_lists:
        turn += 1  # a segment starts a new turn; it counts as post-prefill only if a prefill opens it
        after_prefill = False
        for kind, layers, rows, tail in event_list:
            if kind == "decode":
                step_context = rows
            if kind == "prefill":
                # layer-major prefill: the LRU is untouched (hits keep their recency) unless admit-prefill
                # or end-of-prefill promotion; cold Experts stream through the ring, which ends up
                # holding the last layer's cold set
                cold = []
                touched = cold_total = inserted = 0
                promoted = set()
                for layer, layer_keys in enumerate(layers):
                    cold = [key for key in layer_keys if key not in lru]
                    touched += len(layer_keys)
                    cold_total += len(cold)
                    if variant == "admit-prefill":
                        for key in cold:
                            lru[key] = None
                            if len(lru) > capacity:
                                lru.popitem(last=False)
                    if promote_k and variant == "v7":
                        promoted = set()
                        for row_keys in tail[layer][-promote_k:]:  # oldest row first
                            for key in row_keys:
                                if key in lru:
                                    lru.move_to_end(key)
                                else:  # still in the ring: moved without a read
                                    lru[key] = None
                                    inserted += 1
                                    if len(lru) > capacity:
                                        lru.popitem(last=False)
                                promoted.add(key)
                ring = set() if variant == "admit-prefill" else set(cold) - promoted
                prefill_blocks.append((rows, touched, cold_total, inserted))
                turn += 1
                after_prefill = True
                continue
            per_layer = []
            for layer_keys in layers:
                miss_count = 0
                new = []
                for key in layer_keys:
                    accesses += 1
                    if key in lru:
                        hits += 1
                        if variant != "static":
                            lru.move_to_end(key)
                    elif key in ring and variant != "static":
                        promotions += 1
                        ring.discard(key)
                        new.append(key)
                    else:
                        misses += 1
                        miss_count += 1
                        new.append(key)
                if variant != "static":
                    for key in new:
                        lru[key] = None
                        if len(lru) > capacity:
                            lru.popitem(last=False)
                per_layer.append(miss_count)
            per_layer.append(turn)
            per_layer.append(sum(len(k) for k in layers))
            per_layer.append(step_context)
            per_layer.append(int(after_prefill))
            step_misses.append(per_layer)
    return {
        "accesses": accesses,
        "hits": hits,
        "promotions": promotions,
        "misses": misses,
        "h": (hits + promotions) / accesses if accesses else float("nan"),
        "prefill_blocks": prefill_blocks,
    }, step_misses


def belady(event_lists, order, slots: int):
    """OPT demand paging over the decode accesses, same prewarm (prefill ignored)."""
    capacity = max(0, slots - RING)
    seq = []
    for event_list in event_lists:
        for kind, layers, _, _ in event_list:
            if kind == "decode":
                for layer_keys in layers:
                    seq.extend(layer_keys)
    next_use = [0] * len(seq)
    last = {}
    for i in range(len(seq) - 1, -1, -1):
        next_use[i] = last.get(seq[i], math.inf)
        last[seq[i]] = i
    cache = {}
    heap = []
    for key in order[:capacity]:
        nu = last.get(key, math.inf)  # first use in seq (or never)
        cache[key] = nu
        heapq.heappush(heap, (-nu, key))
    misses = 0
    for i, key in enumerate(seq):
        nu = next_use[i]
        if key in cache:
            cache[key] = nu
            heapq.heappush(heap, (-nu, key))
            continue
        misses += 1
        if capacity == 0:
            continue
        if len(cache) >= capacity:
            while True:
                neg, victim = heapq.heappop(heap)
                if victim in cache and cache[victim] == -neg:
                    del cache[victim]
                    break
        cache[key] = nu
        heapq.heappush(heap, (-nu, key))
    return {
        "accesses": len(seq),
        "misses": misses,
        "h": 1 - misses / len(seq) if seq else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--trace",
        type=Path,
        action="append",
        required=True,
        help="route-trace output dir",
    )
    parser.add_argument(
        "--windows", type=Path, required=True, help="make_windows.py windows.jsonl"
    )
    parser.add_argument("--slots", default="3072,4096,4840,5632")
    parser.add_argument("--variants", default="v7,admit-prefill,static,cold,opt")
    parser.add_argument("--profiles", default="all,decode,self")
    parser.add_argument("--allhit-ms", type=float, default=61.0)
    parser.add_argument("--miss-ms", type=float, default=1.6)
    parser.add_argument(
        "--prefix-session",
        default="",
        help="prepend this session's traced system/tools prefix (role S) as a prefill block to "
        "every test session (the ~15K first-request prefill before decode)",
    )
    parser.add_argument(
        "--promote-k",
        default="",
        help="comma list of K for V7 end-of-prefill admission runs (variant 'v7+K', profile 'all')",
    )
    parser.add_argument("--out", type=Path, required=True, help="results JSON")
    args = parser.parse_args()
    slots = [int(s) for s in args.slots.split(",")]
    variants = args.variants.split(",")
    promote_ks = [int(k) for k in args.promote_k.split(",")] if args.promote_k else []
    if any(k < 0 or k > MAX_PROMOTE_ROWS for k in promote_ks):
        parser.error(f"--promote-k values must be in [0, {MAX_PROMOTE_ROWS}]")
    profiles = args.profiles.split(",")
    windows = td.load_windows(args.trace, args.windows)
    segments = td.session_segments(windows)
    sessions = sorted({s.session for s in segments})
    by_session = {name: [s for s in segments if s.session == name] for name in sessions}
    decode_tokens = {
        name: int(sum(td.decode_mask(s.roles).sum() for s in segs))
        for name, segs in by_session.items()
    }
    test_sessions = [name for name in sessions if decode_tokens[name] > 0]
    print(
        f"{len(windows)} windows, {len(segments)} segments, {len(sessions)} sessions, "
        f"{len(test_sessions)} with decode steps, {sum(decode_tokens.values())} decode steps"
    )
    keys_cache = {}

    prefix_routes = None
    if args.prefix_session:
        parts = [
            s.routes[np.frombuffer(s.roles.encode("ascii"), dtype=np.uint8) == ord("S")]
            for s in by_session.get(args.prefix_session, [])
        ]
        parts = [p for p in parts if len(p)]
        prefix_routes = np.concatenate(parts) if parts else None
        print(
            f"prefix prefill block: {0 if prefix_routes is None else len(prefix_routes)} tokens"
        )

    def seg_keys(name, owner):
        if (name, owner) not in keys_cache:
            items = [
                events(s.routes, td.decode_mask(s.roles), owner, s.context)
                for s in by_session[name]
            ]
            if prefix_routes is not None and name != args.prefix_session:
                items.insert(
                    0, events(prefix_routes, np.zeros(len(prefix_routes), bool), owner)
                )
            keys_cache[(name, owner)] = items
        return keys_cache[(name, owner)]

    results = []
    prefill_io = {}  # (owner, slots) -> [(rows, touched, cold)] under v7 with the "all" profile
    for name in test_sessions:
        train = [s for s in segments if s.session != name]
        test = by_session[name]
        step_misses = {}
        for owner in (0, 1):
            orders = {}
            for profile in profiles:
                if profile == "self":
                    orders[profile] = profile_order(popularity(test, owner, "decode"))
                else:
                    orders[profile] = profile_order(popularity(train, owner, profile))
            keys = seg_keys(name, owner)
            for profile, order in orders.items():
                for slot in slots:
                    for variant in variants:
                        if profile != "all" and variant in ("cold",):
                            continue
                        if variant == "opt":
                            stats = belady(keys, order, slot)
                            per_step = None
                        else:
                            stats, per_step = replay(keys, order, slot, variant)
                            blocks = stats.pop("prefill_blocks")
                            if variant == "v7" and profile == "all":
                                prefill_io.setdefault((owner, slot), []).extend(blocks)
                        results.append(
                            {
                                "session": name,
                                "owner": owner,
                                "profile": profile,
                                "slots": slot,
                                "variant": variant,
                                **stats,
                            }
                        )
                        if per_step is not None:
                            step_misses[(owner, profile, slot, variant)] = per_step
                    if profile != "all":
                        continue
                    for k in promote_ks:
                        stats, per_step = replay(keys, order, slot, "v7", promote_k=k)
                        blocks = stats.pop("prefill_blocks")
                        stats["prefill_rows"] = sum(b[0] for b in blocks)
                        stats["prefill_blocks"] = len(blocks)
                        stats["prefill_cold"] = sum(b[2] for b in blocks)
                        stats["promotion_inserts"] = sum(b[3] for b in blocks)
                        results.append(
                            {
                                "session": name,
                                "owner": owner,
                                "profile": profile,
                                "slots": slot,
                                "variant": f"v7+{k}",
                                **stats,
                            }
                        )
                        step_misses[(owner, profile, slot, f"v7+{k}")] = per_step
        for (owner, profile, slot, variant), per_step in list(step_misses.items()):
            if owner != 0 or (1, profile, slot, variant) not in step_misses:
                continue
            other = step_misses[(1, profile, slot, variant)]
            steps0, steps1 = np.asarray(per_step), np.asarray(other)
            turns = steps0[:, L]
            access = steps0[:, L + 1] + steps1[:, L + 1]
            ctx = steps0[:, L + 2]
            miss_total = steps0[:, :L].sum(axis=1) + steps1[:, :L].sum(axis=1)
            context_bins = {}
            for lo, hi in ((0, 64), (64, 128), (128, 256), (256, 512)):
                sel = (ctx >= lo) & (ctx < hi)
                context_bins[f"{lo}-{hi}"] = [
                    int(miss_total[sel].sum()),
                    int(access[sel].sum()),
                ]
            both = steps0[:, :L], steps1[:, :L]
            max_sum = np.maximum(both[0], both[1]).sum(axis=1)
            first = np.zeros(
                len(turns), bool
            )  # first 16 decode steps of each post-prefill turn
            for k in np.unique(turns):
                idx = np.flatnonzero((turns == k) & (steps0[:, L + 3] == 1))
                first[idx[:16]] = True
            first16 = {
                "steps": int(first.sum()),
                "misses": int(miss_total[first].sum()),
                "max_misses": int(max_sum[first].sum()),
                "turns": int(len({int(t) for t in turns[first]})),
            }
            turn_ms = [
                float(args.allhit_ms + args.miss_ms * max_sum[turns == k].mean())
                for k in np.unique(turns)
                if (turns == k).sum() >= 8
            ]
            results.append(
                {
                    "session": name,
                    "owner": "both",
                    "profile": profile,
                    "slots": slot,
                    "variant": variant,
                    "decode_steps": len(per_step),
                    "misses_per_step_o0": float(both[0].sum(axis=1).mean()),
                    "misses_per_step_o1": float(both[1].sum(axis=1).mean()),
                    "max_misses_per_step": float(max_sum.mean()),
                    "ms_per_token_p1": float(
                        args.allhit_ms + args.miss_ms * max_sum.mean()
                    ),
                    "ms_per_token_p1_p90": float(
                        args.allhit_ms + args.miss_ms * np.percentile(max_sum, 90)
                    ),
                    "turn_ms_p1": turn_ms,
                    "context_bins": context_bins,
                    "first16": first16,
                    "misses_total": int(miss_total.sum()),
                }
            )
        print(f"{name}: {decode_tokens[name]} decode steps done", flush=True)
    bins = [(1, 16), (17, 64), (65, 256), (257, 1024), (1025, 1 << 30)]
    prefill_summary = []
    for (owner, slot), blocks in sorted(prefill_io.items()):
        for lo, hi in bins:
            chosen = [b for b in blocks if lo <= b[0] <= hi]
            if chosen:
                prefill_summary.append(
                    {
                        "owner": owner,
                        "slots": slot,
                        "rows": f"{lo}-{hi}",
                        "blocks": len(chosen),
                        "mean_rows": statistics.mean(b[0] for b in chosen),
                        "touched_per_layer": statistics.mean(b[1] for b in chosen) / L,
                        "cold_per_layer": statistics.mean(b[2] for b in chosen) / L,
                    }
                )
    args.out.write_text(
        json.dumps(
            {
                "slots": slots,
                "variants": variants,
                "profiles": profiles,
                "sessions": test_sessions,
                "decode_steps": decode_tokens,
                "prefill_io": prefill_summary,
                "results": results,
            },
            indent=1,
        )
    )
    print("\nh by in-window context of the decode step (both owners; profile all):")
    print(
        "| variant | slots/owner | "
        + " | ".join(f"ctx {b}" for b in ("0-64", "64-128", "128-256", "256-512"))
        + " |"
    )
    print("|---|---:|" + "---:|" * 4)
    for variant in variants:
        for slot in slots:
            rows = [
                r
                for r in results
                if r["owner"] == "both"
                and r["profile"] == "all"
                and r["variant"] == variant
                and r["slots"] == slot
            ]
            if not rows:
                continue
            cells = []
            for b in ("0-64", "64-128", "128-256", "256-512"):
                m = sum(r["context_bins"][b][0] for r in rows)
                a = sum(r["context_bins"][b][1] for r in rows)
                cells.append(f"{1 - m / a:.3f} ({a // 240})" if a else "-")
            print(f"| {variant} | {slot} | " + " | ".join(cells) + " |")
    print(
        "\nprefill blocks (v7, profile all): owned Experts per layer touched / cold (streamed), by block rows"
    )
    print("| owner | slots | rows | blocks | mean rows | touched/layer | cold/layer |")
    print("|---:|---:|---|---:|---:|---:|---:|")
    for row in prefill_summary:
        print(
            f"| {row['owner']} | {row['slots']} | {row['rows']} | {row['blocks']} | {row['mean_rows']:.0f} | "
            f"{row['touched_per_layer']:.1f} | {row['cold_per_layer']:.1f} |"
        )
    if promote_ks:
        print(
            "\nV7 end-of-prefill admission (profile all, LOSO prewarm; both owners): h pooled, per-session "
            "range, misses per decode step (both owners) over all steps and over the first 16 steps of each "
            "post-prefill turn, P1 ms for those 16 steps, prefill cold reads per layer and promotion "
            "insertions per prefill block"
        )
        print(
            "| slots/owner | K | h | per-session h (min / median / max) | misses/step all | "
            "misses/step first 16 | P1 ms first 16 | prefill cold/layer | inserts/block |"
        )
        print("|---:|---:|---:|---|---:|---:|---:|---:|---:|")
        for slot in slots:
            for k in promote_ks:
                variant = f"v7+{k}"
                rows = [
                    r for r in results if r["variant"] == variant and r["slots"] == slot
                ]
                own = [r for r in rows if r["owner"] in (0, 1)]
                both = [r for r in rows if r["owner"] == "both"]
                if not own or not both:
                    continue
                h = 1 - sum(r["misses"] for r in own) / sum(r["accesses"] for r in own)
                per_session = sorted(
                    1
                    - sum(r["misses"] for r in own if r["session"] == name)
                    / sum(r["accesses"] for r in own if r["session"] == name)
                    for name in {r["session"] for r in own}
                )
                steps = sum(r["decode_steps"] for r in both)
                all_m = sum(r["misses_total"] for r in both) / steps
                f_steps = sum(r["first16"]["steps"] for r in both)
                f_m = sum(r["first16"]["misses"] for r in both) / max(1, f_steps)
                f_ms = args.allhit_ms + args.miss_ms * sum(
                    r["first16"]["max_misses"] for r in both
                ) / max(1, f_steps)
                blocks = sum(r["prefill_blocks"] for r in own)
                cold = sum(r["prefill_cold"] for r in own) / max(1, blocks) / L * 2
                inserts = sum(r["promotion_inserts"] for r in own) / max(1, blocks) * 2
                print(
                    f"| {slot} | {k} | {h:.4f} | {per_session[0]:.3f} / {statistics.median(per_session):.3f} / "
                    f"{per_session[-1]:.3f} | {all_m:.2f} | {f_m:.2f} | {f_ms:.1f} | {cold:.1f} | {inserts:.0f} |"
                )
    # Summary: pooled over sessions (access-weighted) and the per-session spread.
    print(
        "\n| profile | variant | slots/owner | h o0 | h o1 | per-session h (min / median / max) | "
        "max-owner misses/token | P1 ms/token | P1 tok/s | P1 per-turn tok/s p50 |"
    )
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for profile in profiles:
        for variant in variants:
            for slot in slots:
                rows = [
                    r
                    for r in results
                    if r["profile"] == profile
                    and r["variant"] == variant
                    and r["slots"] == slot
                ]
                if not rows:
                    continue
                own = {o: [r for r in rows if r["owner"] == o] for o in (0, 1)}
                h = {
                    o: sum(r["accesses"] - r["misses"] for r in own[o])
                    / max(1, sum(r["accesses"] for r in own[o]))
                    for o in (0, 1)
                }
                per_session = sorted(
                    statistics.mean(
                        [
                            r["h"]
                            for r in rows
                            if r["session"] == s and r["owner"] in (0, 1)
                        ]
                    )
                    for s in {r["session"] for r in rows}
                )
                both = [r for r in rows if r["owner"] == "both"]
                if both:
                    steps = sum(r["decode_steps"] for r in both)
                    mx = (
                        sum(r["max_misses_per_step"] * r["decode_steps"] for r in both)
                        / steps
                    )
                    ms = args.allhit_ms + args.miss_ms * mx
                    turn_rates = sorted(1000 / t for r in both for t in r["turn_ms_p1"])
                    p50 = statistics.median(turn_rates) if turn_rates else float("nan")
                    extra = f"{mx:.1f} | {ms:.1f} | {1000 / ms:.1f} | {p50:.1f}"
                else:
                    extra = "- | - | - | -"
                print(
                    f"| {profile} | {variant} | {slot} | {h[0]:.3f} | {h[1]:.3f} | "
                    f"{per_session[0]:.3f} / {statistics.median(per_session):.3f} / {per_session[-1]:.3f} | {extra} |"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

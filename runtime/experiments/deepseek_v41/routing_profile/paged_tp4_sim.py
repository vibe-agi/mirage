#!/usr/bin/env python3
"""Replay of a paged TP4 rank's Expert pool (S1, docs/plans/2026-10-27-a4-paged-experts.md "S1").

At TP4 every rank routes every token identically and holds its colsplit4 quarter of all 384
Experts, so one rank's pool is the whole story: a cache of S blocks (15,360 keys = 40 layers x 384)
plus a FIFO stream ring of R slots (384 = one layer, or 768 = two). The k = 4 / m rank processes of
one Spark (A3) share one NVMe drive and miss on the same keys, so one logical miss costs k reads of
5,050,368 B (``read_ms`` per read, 0.84 ms at 6 GB/s) on that drive.

Input: the opt-in route log of rank 0 (serve/v41_serve.cpp, ``MIRAGE_V41_ROUTE_LOG=DIR`` and, for
the lookahead Routers, ``MIRAGE_V41_ROUTER_INPUT_LOG=1``), read by ``prefetch_eval.read_route_log``.
Because routing does not depend on residency, the 4-Spark production service's log *is* a paged
rank's trace. Lookahead predictions are the official Routers of layers L+1 / L+2 applied to layer L's
Router input (``prefetch_eval.lookahead_scores``: needs ``--checkpoint``/``--index`` or a scores
cache). ``--synthetic`` writes a toy log (a random Router over drifting inputs) that only exercises
the code: its hit rates are not a forecast.

Store model (package_runtime.hpp / expert_store.cpp, as the serve runs a paged rank):
  * prewarm: the first P keys in layer-major key order (A4's default) fill the cache;
  * decode (one row per step): the layer's 6 blocks; cache hits are touched (LRU) or scored (decayed
    LFU, half-life in decode tokens, prior 1 / (1 + rank / 64) over the prewarm order); a ring hit is
    promoted to the cache without a read; a miss is a demand read into the cache (evicting the LRU
    tail / the lowest LFU score, never one of the layer's own blocks);
  * speculation (``PackageRuntime::speculate``): after the layer's demand set is acquired (the serve
    posts it after ``acquire``), candidates in priority order, skipping resident and in-flight keys,
    at most ``cap`` reads started per layer, each into a free or recyclable ring slot (oldest
    unpinned first), never evicting the cache; a guess whose layer passed while still queued is
    dropped unread; landed unused guesses are recycled (wasted);
  * prefill run (kind-2 marker + kind-3 per-layer touched sets): cache hits keep their place (and add
    ``prefill_lfu`` x weight to their LFU score), cold blocks stream through the ring (not admitted to
    the cache); a whole-layer prefetched pass (kind 3 with on_demand = 0) streams every block of the
    layer that is not cached.

Timing (per token, all layers in sequence): layer L's Router decides at t + attn; its misses are read
on the drive (``prefetch_eval.SharedNvme``: demand ahead of speculation, a speculative part in flight
shares the drive at ``share``); the FFN runs ``ffn`` ms after the last block is ready. Prefill time per
layer pass: reads (misses x k x read_ms) and compute (rows x ``prefill_ms_per_krow`` / 1000); a
one-layer ring serializes them (layer L+1's prefetch waits for L's ring slots), a two-layer ring
overlaps L+1's reads with L's compute.

    paged_tp4_sim.py --log DIR [--checkpoint C --index I | --scores-cache F] --out OUT.json
    paged_tp4_sim.py --synthetic DIR --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

import prefetch_eval as pe

L, E, TOP_K = pe.L, pe.E, pe.TOP_K
KEYS = L * E
LAYER_BLOCKS = E
READ_MS = 5_050_368 / 6e9 * 1e3  # one colsplit4 block at 6 GB/s: 0.842 ms
PREDICTORS = ("none", "previous", "lookahead", "both", "oracle")


@dataclass
class Policy:
    slots: int  # cache slots (the profile's slot_count)
    ring: int = LAYER_BLOCKS  # stream ring slots: 384 (one layer) or 768 (two)
    evict: str = "lru"  # "lru" or "lfu"
    half_life: float = 128.0
    prefill_lfu: float = 0.0
    prewarm: int | None = None  # None: every slot (A4's default), layer-major key order
    predictor: str = "none"
    cap: int = 4  # speculative reads started per layer
    k: int = 6  # lookahead ids per depth
    depths: tuple = (1, 2)
    ranks_per_drive: int = 2  # k = 4 / m rank processes per Spark
    read_ms: float = READ_MS
    share: float = 0.53
    chunks: int = 1
    attn_ms: float = 0.5  # per layer: Router decision after the layer starts
    ffn_ms: float = 0.5  # per layer: Expert FFN + collectives after the blocks are ready
    prefill_ms_per_krow: float = 23.0  # per layer and 1,000 prefill rows (2 Sparks: ~2 x the 4-Spark rate)

    def label(self) -> str:
        return (f"S={self.slots} R={self.ring} {self.evict}" + (f"+pf{self.prefill_lfu:g}" if self.prefill_lfu else "")
                + f" {self.predictor}" + (f" cap={self.cap}" if self.predictor != "none" else ""))


@dataclass
class Result:
    policy: dict
    decode_steps: int = 0
    lookups: int = 0
    cache_hits: int = 0
    ring_hits: int = 0  # promoted ring blocks: prefill leftovers and landed guesses
    demand_reads: int = 0
    late_guesses: int = 0  # a guess was demanded before it landed (waited for the rest)
    spec_issued: int = 0
    spec_used: int = 0
    spec_wasted: int = 0  # read, then recycled unused
    spec_dropped: int = 0  # still queued when its layer passed: never read
    stall_ms: list = field(default_factory=list)
    compute_ms: float = 0.0
    prefill_runs: int = 0
    prefill_lookups: int = 0
    prefill_cache_hits: int = 0
    prefill_reads: int = 0
    prefill_ms_one_layer_ring: float = 0.0
    prefill_ms_policy_ring: float = 0.0
    predictor_hits: dict = field(default_factory=dict)  # source -> true ids predicted (layer L+1)
    predictor_layers: dict = field(default_factory=dict)

    def summary(self) -> dict:
        steps = max(1, self.decode_steps)
        stall = statistics.mean(self.stall_ms) if self.stall_ms else 0.0
        token_ms = self.compute_ms / steps + stall
        recall = {name: self.predictor_hits[name] / (TOP_K * max(1, self.predictor_layers[name]))
                  for name in self.predictor_hits}
        return {
            "label": Policy(**self.policy).label(), "decode_steps": self.decode_steps,
            "hit_rate": (self.cache_hits + self.ring_hits) / max(1, self.lookups),
            "cache_hit_rate": self.cache_hits / max(1, self.lookups),
            "demand_reads_per_token": self.demand_reads / steps,
            "late_guesses_per_token": self.late_guesses / steps,
            "spec_issued_per_token": self.spec_issued / steps,
            "spec_used_per_token": self.spec_used / steps,
            "spec_wasted_per_token": self.spec_wasted / steps,
            "spec_dropped_per_token": self.spec_dropped / steps,
            "stall_ms_per_token": stall,
            "stall_p90_ms": float(np.percentile(self.stall_ms, 90)) if self.stall_ms else 0.0,
            "ms_per_token": token_ms, "tok_per_s": 1000.0 / token_ms if token_ms > 0 else 0.0,
            "recall_next_layer": recall,
            "prefill_runs": self.prefill_runs,
            "prefill_hit_rate": self.prefill_cache_hits / max(1, self.prefill_lookups),
            "prefill_reads": self.prefill_reads,
            "prefill_ms_one_layer_ring": self.prefill_ms_one_layer_ring,
            "prefill_ms": self.prefill_ms_policy_ring,
        }


class Pool:
    """One rank's cache + ring (keys layer * 384 + expert)."""

    def __init__(self, policy: Policy):
        if policy.evict not in ("lru", "lfu"):
            raise ValueError("evict must be lru or lfu")
        if not LAYER_BLOCKS <= policy.slots <= KEYS or policy.ring not in (LAYER_BLOCKS, 2 * LAYER_BLOCKS):
            raise ValueError("slots must be 384..15,360 and the ring one or two layers")
        self.p = policy
        self.cache: OrderedDict = OrderedDict()  # LRU order (oldest first); membership for LFU too
        self.score = np.zeros(KEYS)
        self.resident = np.zeros(KEYS, dtype=bool)
        self.weight = 1.0
        self.growth = 2.0 ** (1.0 / policy.half_life)
        prewarm = policy.slots if policy.prewarm is None else policy.prewarm
        if not 0 <= prewarm <= policy.slots:
            raise ValueError("prewarm must be 0..slots")
        for rank, key in enumerate(range(prewarm)):  # layer-major key order (A4's default profile)
            self.cache[key] = None
            self.resident[key] = True
            self.score[key] = 1.0 / (1.0 + rank / 64.0)
        # ring: key -> {"spec": bool, "layer": int, "used": bool}; FIFO (oldest first)
        self.ring: OrderedDict = OrderedDict()

    def new_token(self) -> None:
        if self.p.evict == "lfu":
            self.weight *= self.growth
            if self.weight > 1e100:
                self.score /= self.weight
                self.weight = 1.0

    def touch(self, key: int) -> None:
        if self.p.evict == "lru":
            self.cache.move_to_end(key)
        else:
            self.score[key] += self.weight

    def admit(self, key: int, pinned: set) -> None:
        """A demand read or a ring promotion into the cache (evicting one unpinned victim when full)."""
        if len(self.cache) >= self.p.slots:
            if self.p.evict == "lru":
                victim = next(k for k in self.cache if k not in pinned)
            else:
                masked = np.where(self.resident, self.score, np.inf)
                for k in pinned:
                    masked[k] = np.inf
                victim = int(np.argmin(masked))
            del self.cache[victim]
            self.resident[victim] = False
        self.cache[key] = None
        self.resident[key] = True
        if self.p.evict == "lfu":
            self.score[key] += self.weight

    def ring_slot(self, loading=lambda key: False) -> int | None:
        """-1: a free ring slot; else the oldest recyclable block's key (landed, unpinned); None: none."""
        if len(self.ring) < self.p.ring:
            return -1
        for key, info in self.ring.items():
            if not (info["spec"] and not info["used"] and loading(key)):
                return key
        return None


def _candidates(policy: Policy, layer: int, step: dict, prev: np.ndarray | None, look) -> list[tuple[int, str]]:
    """The serve's candidate order (paged_prefetch.hpp Planner): lookahead L+1 (first k by score),
    previous token's L+1, lookahead L+2; de-duplicated (keys with their source)."""
    out, seen = [], set()

    def add(target: int, ids, source: str) -> None:
        if target >= L or ids is None:
            return
        for e in ids:
            key = target * E + int(e)
            if key not in seen:
                seen.add(key)
                out.append((key, source))

    name = policy.predictor
    if name == "oracle":
        for d in policy.depths:
            if layer + d < L:
                add(layer + d, step["routes"][layer + d], "oracle")
        return out
    def ranked(depth: int):
        ids = look(layer, depth) if look is not None and depth in policy.depths else None
        return None if ids is None else ids[: policy.k]

    lookahead = name in ("lookahead", "both")
    if lookahead:
        add(layer + 1, ranked(1), "lookahead")
    if name in ("previous", "both") and prev is not None and layer + 1 < L:
        add(layer + 1, prev[layer + 1], "previous")
    if lookahead:
        add(layer + 2, ranked(2), "lookahead")
    return out


def simulate(stream: pe.Stream, policy: Policy, lookahead=None, measure_from: int = 0) -> Result:
    """``lookahead(index, layer, depth)`` -> ranked expert ids, or None (no lookahead available)."""
    pool = Pool(policy)
    nvme = pe.SharedNvme(policy.read_ms * policy.ranks_per_drive, policy.chunks, policy.share)
    result = Result(policy=asdict(policy))
    for source in ("previous", "lookahead", "union"):
        result.predictor_hits[source] = 0
        result.predictor_layers[source] = 0
    t = 0.0
    decode = -1
    prev: np.ndarray | None = None
    for index, kind in enumerate(stream.kinds):
        if kind == "p":
            t += 5000.0  # the tool call and the prefill: the drive drains
            nvme.advance(t)
            for key, info in list(pool.ring.items()):  # queued guesses never run
                if info["spec"] and not info["used"] and nvme.drop(key):
                    result.spec_dropped += 1
                    del pool.ring[key]
            _prefill(pool, policy, stream, index, result)
            nvme.free_at = max(nvme.free_at, t)
            continue
        decode += 1
        measuring = decode >= measure_from
        routes = stream.routes[index].astype(np.int64)
        step = {"routes": routes}
        pool.new_token()
        start, stall_total = t, 0.0
        look = (lambda layer, depth: lookahead(index, layer, depth)) if lookahead is not None else None
        for layer in range(L):
            decide = t + policy.attn_ms
            keys = [layer * E + int(e) for e in routes[layer]]
            pinned = set(keys)
            ready = decide
            misses = 0
            # Predictor recall for this layer (what was guessed for it one layer earlier).
            if measuring and layer > 0:
                truth = set(routes[layer].tolist())
                guesses = {"previous": set(prev[layer].tolist()) if prev is not None else None,
                           "lookahead": (set(np.asarray(look(layer - 1, 1)[: policy.k]).tolist())
                                         if look is not None and look(layer - 1, 1) is not None else None)}
                union = set()
                for source, guess in guesses.items():
                    if guess is not None:
                        result.predictor_layers[source] += 1
                        result.predictor_hits[source] += len(truth & guess)
                        union |= guess
                if any(guess is not None for guess in guesses.values()):
                    result.predictor_layers["union"] += 1
                    result.predictor_hits["union"] += len(truth & union)
            for key in keys:
                if measuring:
                    result.lookups += 1
                if key in pool.cache:
                    pool.touch(key)
                    if measuring:
                        result.cache_hits += 1
                    continue
                info = pool.ring.get(key)
                if info is not None:
                    if info["spec"]:
                        done = nvme.ready(key, decide)
                        if done > decide and measuring:
                            result.late_guesses += 1
                        ready = max(ready, done)
                        if measuring and not info["used"]:
                            result.spec_used += 1
                        info["used"] = True
                    if measuring:
                        result.ring_hits += 1
                    del pool.ring[key]
                    pool.admit(key, pinned)
                    continue
                misses += 1
                if measuring:
                    result.demand_reads += 1
                pool.admit(key, pinned)
            if misses:
                ready = max(ready, nvme.demand(decide, misses))
            stall = ready - decide
            stall_total += stall
            # Guesses for this layer that are still queued are dropped unread (their layer passed).
            for key, info in list(pool.ring.items()):
                if info["spec"] and not info["used"] and info["layer"] <= layer and not nvme.complete(key):
                    if nvme.drop(key):
                        result.spec_dropped += 1
                    del pool.ring[key]
            # Speculation after the acquire (the serve posts after dispatch).
            issued = 0
            if policy.predictor != "none" and policy.cap:
                for key, _ in _candidates(policy, layer, step, prev, look):
                    if issued >= policy.cap:
                        break
                    if key in pool.cache or key in pool.ring:
                        continue
                    slot = pool.ring_slot(lambda k: not nvme.complete(k))
                    if slot is None:
                        break
                    if slot >= 0:
                        old = pool.ring.pop(slot)
                        if old["spec"] and not old["used"]:
                            if nvme.drop(slot):
                                result.spec_dropped += 1
                            else:
                                result.spec_wasted += 1
                    pool.ring[key] = {"spec": True, "layer": key // E, "used": False}
                    nvme.issue(key, ready)
                    issued += 1
                    if measuring:
                        result.spec_issued += 1
            t = ready + policy.ffn_ms
        prev = routes
        if measuring:
            result.decode_steps += 1
            result.stall_ms.append(stall_total)
            result.compute_ms += L * (policy.attn_ms + policy.ffn_ms)
        del start
    return result


def _prefill(pool: Pool, policy: Policy, stream: pe.Stream, index: int, result: Result) -> None:
    records = stream.prefill_routes.get(index, [])
    if not records:
        return
    result.prefill_runs += 1
    rows = stream.prefill_rows[index]
    read_ms = policy.read_ms * policy.ranks_per_drive
    compute = rows * policy.prefill_ms_per_krow / 1000.0
    serial = overlapped = 0.0
    previous_compute = 0.0
    for layer, on_demand, ids, _counts in records:
        touched = range(E) if not on_demand else ids.tolist()
        misses = 0
        stamped = set()
        for e in touched:
            key = layer * E + int(e)
            result.prefill_lookups += 1
            if key in pool.cache:
                result.prefill_cache_hits += 1
                if policy.evict == "lfu" and policy.prefill_lfu and key not in stamped:
                    pool.score[key] += policy.prefill_lfu * pool.weight
                    stamped.add(key)
                continue
            if key in pool.ring and not pool.ring[key]["spec"]:
                continue  # still streamed in from an earlier pass
            misses += 1
            slot = pool.ring_slot()
            if slot is not None and slot >= 0:
                del pool.ring[slot]
            pool.ring.pop(key, None)
            pool.ring[key] = {"spec": False, "layer": layer, "used": True}
        result.prefill_reads += misses
        reads = misses * read_ms
        serial += reads + compute
        if on_demand:
            # Read after the layer's own Router (prefill_plan.cpp: no whole-set prefetch below
            # prefetch_min_rows): nothing to overlap, whatever the ring.
            overlapped += previous_compute + reads
        else:
            # Prefetched pass: a two-layer ring reads it during the previous pass's compute.
            overlapped += max(reads, previous_compute)
        previous_compute = compute
    overlapped += previous_compute
    result.prefill_ms_one_layer_ring += serial
    result.prefill_ms_policy_ring += overlapped if policy.ring >= 2 * LAYER_BLOCKS else serial


def lookahead_from_scores(stream: pe.Stream, scores, row_of: dict, depths=(1, 2)):
    depth_index = {d: i for i, d in enumerate(depths)}

    def look(index: int, layer: int, depth: int):
        row = row_of.get(stream.steps[index])
        if row is None or layer + depth >= L or depth not in depth_index:
            return None
        return pe.ranked(np.asarray(scores[row, depth_index[depth], layer], dtype=np.float32), 12)

    return look


def write_synthetic_log(directory: Path, decode_steps: int = 400, turn: int = 100, hidden: int = 64,
                        seed: int = 0) -> pe.Router:
    """``prefetch_eval.write_synthetic_log`` plus kind-3 prefill records (each prefill run touches
    the routes of up to 256 toy tokens per layer; every second run is scaled to a long prompt whose
    passes are whole-layer prefetched, from 3,072 rows). For tests only."""
    router = pe.write_synthetic_log(directory, decode_steps=decode_steps, hidden=hidden, seed=seed, turn=turn)
    rng = np.random.default_rng(seed + 1)
    data = (directory / "routes.bin").read_bytes()
    out, offset, runs = bytearray(), 0, 0
    while offset < len(data):
        head = np.frombuffer(data, dtype=pe.HEADER, count=1, offset=offset)[0]
        kind, rows = int(head["kind"]), int(head["rows"])
        size = pe.HEADER.itemsize + (rows * TOP_K * 2 if kind == 1 else 12)
        record = bytearray(data[offset:offset + size])
        if kind == 2:
            prompt = int(np.frombuffer(data, dtype="<u4", count=1, offset=offset + pe.HEADER.itemsize)[0])
            runs += 1
            if prompt != 2 and runs % 2 == 1:  # not the warm-up: a long prompt
                prompt *= 16
                record[pe.HEADER.itemsize:pe.HEADER.itemsize + 4] = np.array([prompt], dtype="<u4").tobytes()
        out += record
        if kind == 2:
            for layer in range(L):
                x = rng.standard_normal((min(prompt, 256), hidden)).astype(np.float32)
                s = router.scores(layer, x)
                ids = np.unique(np.argpartition(-s, TOP_K, axis=1)[:, :TOP_K])
                on_demand = prompt < 3072
                if not on_demand:
                    ids = np.arange(E)
                pairs = np.stack([ids, np.ones_like(ids)], axis=1).astype("<u2")
                out += np.array([(3, layer, len(ids), int(head["step"]))], dtype=pe.HEADER).tobytes()
                out += np.array([0], dtype="<u2").tobytes() + bytes([int(on_demand), 0]) + pairs.tobytes()
        offset += size
    (directory / "routes.bin").write_bytes(bytes(out))
    return router


def sweep(stream: pe.Stream, base: dict, grid: list[dict], lookahead=None, measure_from: int = 0) -> list[dict]:
    rows = []
    for change in grid:
        policy = Policy(**{**base, **change})
        look = lookahead if policy.predictor in ("lookahead", "both") else None
        if policy.predictor in ("lookahead", "both") and lookahead is None:
            continue
        rows.append(simulate(stream, policy, look, measure_from).summary())
    return rows


def default_grid(slots: int, ring_alternative: bool = True) -> list[dict]:
    grid = [dict(slots=slots, evict="lru"), dict(slots=slots, evict="lfu"),
            dict(slots=slots, evict="lfu", prefill_lfu=1.0)]
    for predictor in ("previous", "lookahead", "both", "oracle"):
        for cap in (2, 4, 8, 12):
            grid.append(dict(slots=slots, evict="lfu", prefill_lfu=1.0, predictor=predictor, cap=cap))
    for cap in (4, 12):
        grid.append(dict(slots=slots, evict="lru", predictor="both", cap=cap))
    if ring_alternative:  # a two-layer ring costs one layer of cache
        grid.append(dict(slots=slots - LAYER_BLOCKS, ring=2 * LAYER_BLOCKS, evict="lfu", prefill_lfu=1.0))
        grid.append(dict(slots=slots - LAYER_BLOCKS, ring=2 * LAYER_BLOCKS, evict="lfu", prefill_lfu=1.0,
                         predictor="both", cap=4))
    return grid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", type=Path, help="route log directory (routes.bin [, router_inputs.*])")
    source.add_argument("--synthetic", type=Path, help="write a toy log here and replay it (tests only)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--scores-cache", type=Path, help="lookahead scores cache (.npy) of prefetch_eval")
    parser.add_argument("--topology", choices=("2spark", "1spark"), default="2spark")
    parser.add_argument("--slots", type=int, help="cache slots (default: 6,143 on 2 Sparks, 1,410 on 1)")
    parser.add_argument("--attn-ms", type=float, default=0.5)
    parser.add_argument("--ffn-ms", type=float, default=0.5)
    parser.add_argument("--read-ms", type=float, default=READ_MS)
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--measure-from", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    router = None
    if args.synthetic:
        router = write_synthetic_log(args.synthetic)
        directory = args.synthetic
        hidden = 64
    else:
        directory, hidden = args.log, 5120
    stream = pe.read_route_log(directory, hidden=hidden)
    if args.checkpoint and args.index:
        router = pe.load_router(args.checkpoint, args.index)
    lookahead = None
    found = pe.lookahead_scores(stream, router, (1, 2), args.scores_cache)
    if found is not None:
        lookahead = lookahead_from_scores(stream, found[0], found[1])
    ranks = 2 if args.topology == "2spark" else 4
    slots = args.slots or (6143 if args.topology == "2spark" else 1410)
    base = dict(ranks_per_drive=ranks, attn_ms=args.attn_ms, ffn_ms=args.ffn_ms, read_ms=args.read_ms,
                chunks=args.chunks, prefill_ms_per_krow=23.0 if ranks == 2 else 46.0)
    rows = sweep(stream, base, default_grid(slots), lookahead, args.measure_from)
    document = {"source": str(directory), "synthetic": bool(args.synthetic), "topology": args.topology,
                "decode_steps": stream.decode_count, "lookahead": lookahead is not None,
                "router_self_consistency": found[2] if found is not None else None, "rows": rows}
    args.out.write_text(json.dumps(document, indent=2) + "\n")
    for row in rows:
        print(f"{row['label']:<48} h={row['hit_rate']:.3f} demand/tok={row['demand_reads_per_token']:6.2f} "
              f"spec/tok={row['spec_issued_per_token']:5.2f} used={row['spec_used_per_token']:5.2f} "
              f"stall={row['stall_ms_per_token']:7.1f} ms tok/s={row['tok_per_s']:5.2f} "
              f"prefill={row['prefill_ms'] / 1000:6.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

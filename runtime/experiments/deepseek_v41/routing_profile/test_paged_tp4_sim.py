"""CPU tests for the paged TP4 pool replay (S1; synthetic route logs; run with pytest or python)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paged_tp4_sim as sim  # noqa: E402
import prefetch_eval as pe  # noqa: E402

_CACHE: dict = {}


def _stream():
    if "stream" not in _CACHE:
        directory = Path(tempfile.mkdtemp(prefix="paged-tp4-sim-"))
        router = sim.write_synthetic_log(directory, decode_steps=80, turn=40)
        stream = pe.read_route_log(directory, hidden=64)
        scores, row_of, _ = pe.lookahead_scores(stream, router, (1, 2))
        _CACHE["stream"] = stream
        _CACHE["lookahead"] = sim.lookahead_from_scores(stream, scores, row_of)
    return _CACHE["stream"], _CACHE["lookahead"]


def _run(lookahead=None, **change):
    stream, _ = _stream()
    return sim.simulate(stream, sim.Policy(**change), lookahead).summary()


def test_full_pool_never_misses():
    stream, _ = _stream()
    assert stream.decode_count >= 60 and stream.prefill_routes  # decode steps and kind-3 records
    row = _run(slots=sim.KEYS)
    assert row["hit_rate"] == 1.0 and row["demand_reads_per_token"] == 0 and row["stall_ms_per_token"] == 0


def test_lru_and_lfu_bounded_pool():
    lru, lfu = _run(slots=1410, evict="lru"), _run(slots=1410, evict="lfu")
    for row in (lru, lfu):
        assert 0 < row["hit_rate"] < 1 and row["demand_reads_per_token"] > 0
    big = _run(slots=6143, evict="lru")
    assert big["hit_rate"] >= lru["hit_rate"]


def test_oracle_prefetch_is_bounded_and_never_wasted():
    base = _run(slots=1410)
    oracle = _run(slots=1410, predictor="oracle", cap=6)
    assert oracle["demand_reads_per_token"] < base["demand_reads_per_token"]
    assert oracle["spec_wasted_per_token"] == 0
    # cap bounds the reads started per layer
    assert oracle["spec_issued_per_token"] <= 6 * sim.L
    capped = _run(slots=1410, predictor="oracle", cap=1)
    assert capped["spec_issued_per_token"] <= sim.L


def test_lookahead_prefetch_converts_misses():
    _, lookahead = _stream()
    base = _run(slots=1410)
    row = _run(lookahead, slots=1410, predictor="lookahead", cap=4)
    assert row["demand_reads_per_token"] < base["demand_reads_per_token"]
    assert 0 < row["recall_next_layer"]["lookahead"] <= 1


def test_previous_token_guesses_are_already_resident_under_lru():
    # The previous token's blocks of L+1 are the most recently used: an LRU pool larger than one
    # token's 240 blocks still holds them, so the predictor starts (almost) no reads.
    row = _run(slots=6143, evict="lru", predictor="previous", cap=12)
    assert row["spec_issued_per_token"] < 1.0


def test_two_layer_ring_overlaps_prefetched_prefill_passes():
    one = _run(slots=6143)
    two = _run(slots=6143, ring=768)
    assert two["prefill_ms_one_layer_ring"] == one["prefill_ms_one_layer_ring"] == one["prefill_ms"]
    assert two["prefill_ms"] < one["prefill_ms"]


def test_candidate_order_matches_the_planner():
    policy = sim.Policy(slots=1410, predictor="both", k=3)
    routes = np.tile(np.arange(6), (sim.L, 1))
    prev = np.tile(np.array([2, 7, 8, 9, 10, 11]), (sim.L, 1))

    def look(layer, depth):
        return np.array([5, 2, 1, 0]) if depth == 1 else np.array([3, 4, 5, 6])

    keys = [key for key, _ in sim._candidates(policy, 10, {"routes": routes}, prev, look)]
    assert keys == [11 * 384 + e for e in (5, 2, 1)] + [11 * 384 + e for e in (7, 8, 9, 10, 11)] + \
        [12 * 384 + e for e in (3, 4, 5)]
    # the last layer has nothing ahead; layer 38 only L+1
    assert sim._candidates(policy, 39, {"routes": routes}, prev, look) == []
    assert all(key // 384 == 39 for key, _ in sim._candidates(policy, 38, {"routes": routes}, prev, look))


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function()
            print("ok", name)

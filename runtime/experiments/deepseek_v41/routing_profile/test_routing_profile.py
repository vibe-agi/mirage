"""CPU tests for the V10 routing-profile tools (synthetic traces; run with pytest or python)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arena_replay as ar  # noqa: E402
import prefetch_eval as pe  # noqa: E402
import trace_data as td  # noqa: E402
import write_profile as wp  # noqa: E402


def synthetic_trace(root: Path, windows, seed=0):
    """windows: list of (id, session, start, bos, kind, roles, capture). Writes a trace dir + windows.jsonl."""
    rng = np.random.default_rng(seed)
    trace = root / "trace"
    trace.mkdir()
    routes_end = ffn_end = 0
    popular = rng.permutation(td.EXPERTS)
    with (
        (trace / "routes.i32").open("wb") as routes_out,
        (trace / "ffn_input.bf16").open("wb") as ffn_out,
        (trace / "index.jsonl").open("w") as index,
        (root / "windows.jsonl").open("w") as meta,
    ):
        for wid, session, start, bos, kind, roles, capture in windows:
            n = len(roles)
            block = np.empty((n, td.LAYERS, td.TOP_K), np.int32)
            for t in range(n):
                for layer in range(td.LAYERS):
                    # skewed: mostly from the first 96 "popular" experts of a fixed permutation
                    pick = rng.choice(
                        96 if rng.random() < 0.8 else td.EXPERTS,
                        size=td.TOP_K,
                        replace=False,
                    )
                    block[t, layer] = popular[pick]
            routes_out.write(block.tobytes())
            routes_end += block.nbytes
            if capture:
                data = rng.integers(
                    0, 2**16, size=(n, td.LAYERS, td.HIDDEN), dtype=np.uint16
                )
                ffn_out.write(data.tobytes())
                ffn_end += data.nbytes
            index.write(
                json.dumps(
                    {
                        "window": wid,
                        "tokens": n,
                        "capture": capture,
                        "routes_end": routes_end,
                        "ffn_end": ffn_end,
                        "elapsed_ms": 1.0,
                        "faults": 0,
                    }
                )
                + "\n"
            )
            meta.write(
                json.dumps(
                    {
                        "id": wid,
                        "slice": 1,
                        "session": session,
                        "start": start,
                        "bos": bos,
                        "capture": capture,
                        "kind": kind,
                        "tokens": n,
                        "roles": roles,
                    }
                )
                + "\n"
            )
    return trace, root / "windows.jsonl"


def roles_run(n, bos, rng):
    out = "B" if bos else ""
    while len(out) < n:
        out += rng.choice("TTU") * rng.randint(5, 40) + "A" * rng.randint(5, 40)
    return out[:n]


def test_segments_decode_mask_and_replay():
    rng = random.Random(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        windows = [
            ("a@100", "a", 100, True, "early", roles_run(64, True, rng), False),
            ("a@163", "a", 163, True, "early", roles_run(64, True, rng), False),
            ("a@1000", "a", 1000, True, "mid", roles_run(64, True, rng), True),
            ("a@1256", "a", 1256, True, "partner", roles_run(64, True, rng), False),
            ("b@0", "b", 0, False, "prefix", "S" * 64, False),
        ]
        trace, meta = synthetic_trace(root, windows)
        loaded = td.load_windows([trace], meta)
        assert (
            len(loaded) == 5
            and loaded[2].ffn is not None
            and loaded[2].ffn.shape == (64, 40, 5120)
        )
        segments = td.session_segments(loaded)
        # a@100 (tokens 100..162) and a@163 (163..225) merge; a@1000 separate; partner excluded; b@0 alone
        spans = sorted((s.session, s.start, len(s.roles)) for s in segments)
        assert spans == [("a", 100, 126), ("a", 1000, 63), ("b", 0, 64)], spans
        mask = td.decode_mask("TTAAATTA")
        assert mask.tolist() == [False, True, True, True, True, False, True, True]
        seg_keys = [
            ar.events(s.routes, td.decode_mask(s.roles), 0)
            for s in segments
            if s.session == "a"
        ]
        order = ar.profile_order(ar.popularity(segments, 0, "all"))
        assert len(order) == 7680 and len(set(order)) == 7680
        full = ar.replay(seg_keys, order, 7680 + ar.RING, "v7")[0]
        assert full["misses"] == 0 and full["h"] == 1.0  # every owned key prewarmed
        cold = ar.replay(seg_keys, order, 400, "cold")[0]
        static = ar.replay(seg_keys, order, 400, "static")[0]
        v7 = ar.replay(seg_keys, order, 400, "v7")[0]
        opt = ar.belady(seg_keys, order, 400)
        assert (
            cold["accesses"] == static["accesses"] == v7["accesses"] == opt["accesses"]
        )
        assert opt["misses"] <= v7["misses"] and opt["misses"] <= static["misses"]


def test_lru_semantics_small():
    # one layer-0 key sequence: decode steps only, owner 0, capacity 2 (+ ring)
    def token(*experts):
        routes = (
            np.zeros((1, td.LAYERS, td.TOP_K), np.int32) + 383
        )  # owner-1 filler for other slots
        routes[0, 0, : len(experts)] = experts
        routes[0, 1:, :] = 383
        return routes

    routes = np.concatenate([token(1), token(2), token(1), token(3), token(2)])
    keys = [ar.events(routes, np.ones(5, bool), 0)]
    stats, per_step = ar.replay(keys, [1, 2], 2 + ar.RING, "v7")
    # prewarm {1, 2}: hit 1, hit 2, hit 1, miss 3 (evicts 2, the LRU tail), miss 2
    assert (stats["accesses"], stats["misses"]) == (5, 2), stats
    assert [sum(step[: td.LAYERS]) for step in per_step] == [0, 0, 0, 1, 1]


def test_end_of_prefill_promotion():
    # prompt rows use layer-0 experts 5 then 6; decode then uses 6 and 5; prewarm {1, 2}, LRU of 2
    def token(expert):
        routes = np.full((1, td.LAYERS, td.TOP_K), 383, np.int32)  # owner-1 filler
        routes[0, 0, 0] = expert
        return routes

    routes = np.concatenate([token(5), token(6), token(6), token(5)])
    keys = [ar.events(routes, np.array([False, False, True, True]), 0)]
    expected = {
        0: (2, 0),
        1: (1, 1),
        2: (0, 2),
    }  # K -> (decode misses, promotion inserts)
    for k, (misses, inserts) in expected.items():
        stats, per_step = ar.replay(keys, [1, 2], 2 + ar.RING, "v7", promote_k=k)
        assert stats["misses"] == misses, (k, stats)
        assert sum(block[3] for block in stats["prefill_blocks"]) == inserts, (k, stats)
        assert all(
            step[td.LAYERS + 3] == 1 for step in per_step
        )  # both steps follow a prefill


def test_profile_schema():
    rng = random.Random(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        trace, meta = synthetic_trace(
            root, [("s@0", "s", 0, False, "prefix", roles_run(48, False, rng), False)]
        )
        segments = td.session_segments(td.load_windows([trace], meta))
        profile = wp.build(
            segments, "all", {"windows": 1}, {"owner0": 4096, "owner1": 4096}
        )
        assert profile["schema"] == "mirage-expert-profile-v1"
        for owner in profile["owners"]:
            weights = owner["weight"]
            assert len(owner["order"]) == 7680 and all(
                a >= b for a, b in zip(weights, weights[1:])
            )
            begin, end = owner["expert_id_begin"], owner["expert_id_end"]
            assert all(begin <= e < end for _, e in owner["order"])


def test_shared_nvme():
    # one speculative Block in flight from t=0; a demand read at 0.5 shares the drive with it
    d = pe.SharedNvme(1.75, chunks=1, share=0.5)
    d.issue("a", 0.0)
    end = d.demand(0.5, 1)
    assert (
        abs(end - (0.5 + 1.25 / 0.5 + 0.5)) < 1e-9
    )  # spec part ends at 3.0, then demand alone
    assert abs(d.ready("a", 3.5) - 3.0) < 1e-9
    # chunked: a demand arriving mid-Block shares with one part only, and the rest waits
    d = pe.SharedNvme(2.0, chunks=4, share=0.5)
    d.issue("b", 0.0)
    end = d.demand(0.25, 1)  # part 1 has 0.25 left -> 0.5 shared, then 1.75 alone
    assert abs(end - (0.25 + 0.5 + 1.75)) < 1e-9
    assert not d.complete("b")
    # a decode needing "b" now reads its 3 remaining parts as demand
    assert abs(d.ready("b", end) - (end + 1.5)) < 1e-9
    # dropping between parts: nothing more is read
    d = pe.SharedNvme(2.0, chunks=2)
    d.issue("c", 0.0)
    d.advance(0.5)
    assert d.drop("c") is False
    d.advance(10.0)
    assert not d.complete("c") and not d.pending


def test_route_log_prefill_layer_records():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log"
        pe.write_synthetic_log(log, decode_steps=12, hidden=32, seed=5, turn=40)
        before = pe.read_route_log(log, 32)
        # Append one prefill run with two kind-3 layer records, then one decode step.
        marker = np.array([(2, 0, 0, 900)], dtype=pe.HEADER).tobytes()
        marker += np.array([300], dtype="<u4").tobytes() + np.array([77], dtype="<u8").tobytes()
        records = b""
        for layer, pairs, on_demand in ((0, [(3, 40), (17, 260)], 1), (1, [(191, 300)], 0)):
            records += np.array([(3, layer, len(pairs), 900)], dtype=pe.HEADER).tobytes()
            records += np.array([0], dtype="<u2").tobytes() + bytes([on_demand, 0])
            records += np.array(pairs, dtype="<u2").tobytes()
        step = b"".join(
            np.array([(1, layer, 1, 901)], dtype=pe.HEADER).tobytes()
            + np.arange(6, dtype="<u2").tobytes()
            for layer in range(40)
        )
        with (log / "routes.bin").open("ab") as routes:
            routes.write(marker + records + step)
        stream = pe.read_route_log(log, 32)
        assert stream.decode_count == before.decode_count + 1
        index = len(stream.kinds) - 2
        assert stream.kinds[index] == "p" and stream.prefill_rows[index] == 300
        got = stream.prefill_routes[index]
        assert [(layer, on_demand) for layer, on_demand, _, _ in got] == [(0, True), (1, False)]
        assert got[0][2].tolist() == [3, 17] and got[0][3].tolist() == [40, 260]
        assert got[1][2].tolist() == [191] and got[1][3].tolist() == [300]
        assert all(i < index for i in before.prefill_routes) and not before.prefill_routes


def test_prefetch_eval_on_synthetic_log():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "log"
        router = pe.write_synthetic_log(
            log, decode_steps=90, hidden=32, seed=3, turn=40
        )
        stream = pe.read_route_log(log, 32)
        # the service warm-up (2-row prefill + 2 one-row steps) is dropped; 90 decode steps remain
        assert (
            stream.kinds[0] == "p"
            and stream.decode_count == 90
            and len(stream.inputs) == 92
        )
        cache = Path(tmp) / "look.npy"
        scores, rows, consistency = pe.lookahead_scores(stream, router, (1, 2), cache)
        assert (
            scores.shape == (90, 2, 40, 384) and len(rows) == 90 and consistency == 1.0
        )
        # A valid cache serves a copy of the log without inputs and without the Router.
        bare = Path(tmp) / "bare"
        bare.mkdir()
        for name in ("routes.bin", "router_inputs.idx"):
            (bare / name).write_bytes((log / name).read_bytes())
        replay = pe.read_route_log(bare, 32)
        assert replay.inputs is None and replay.input_row == stream.input_row
        again, rows_again, consistency_again = pe.lookahead_scores(
            replay, None, (1, 2), cache
        )
        assert np.array_equal(again, scores) and rows_again == rows
        assert consistency_again == 1.0
        assert pe.lookahead_scores(replay, None, (1,), cache) is None  # other depths
        # BF16 Router weights (uint16 bits) score like their FP32 values.
        bits = (router.weight.view(np.uint32) >> 16).astype(np.uint16)
        half = pe.Router(bits, router.bias)
        x = np.random.default_rng(0).standard_normal((3, 32)).astype(np.float32)
        assert np.allclose(
            half.scores(5, x), pe.Router(pe.bf16_to_f32(bits), router.bias).scores(5, x)
        )
        orders = pe.profile_orders(None, stream, 30)
        base = pe.simulate(stream, orders, 1024, pe.Predictor(), measure_from=30)
        oracle = pe.simulate(
            stream,
            orders,
            1024,
            pe.Oracle(stream, (2,)),
            pe.Budget("top", 6),
            measure_from=30,
        )
        for totals in (base, oracle):
            assert (
                totals.would_miss
                == totals.hidden_full + totals.hidden_partial + totals.demand
            )
            assert totals.steps == 60 and len(totals.stall_ms) == 60
        assert base.prefetch_issued == 0 and oracle.prefetch_issued > 0
        assert sum(oracle.stall_ms) < sum(base.stall_ms)
        # V7 A/B options: a per-token read cap and decayed-LFU eviction.
        capped = pe.simulate(
            stream,
            orders,
            1024,
            pe.Oracle(stream, (2,)),
            pe.Budget("top", 6),
            measure_from=30,
            cap_per_token=3,
        )
        assert 0 < capped.prefetch_issued <= 3 * capped.steps
        lfu = pe.simulate(
            stream, orders, 1024, pe.Predictor(), measure_from=30, evict="lfu"
        )
        assert lfu.would_miss == lfu.demand and lfu.steps == 60
        for chunks in (1, 4):
            shared = pe.simulate(
                stream,
                orders,
                1024,
                pe.Oracle(stream, (2,)),
                pe.Budget("top", 6),
                measure_from=30,
                device="share",
                chunks=chunks,
            )
            assert (
                shared.would_miss
                == shared.hidden_full + shared.hidden_partial + shared.demand
            )
            assert sum(shared.stall_ms) < sum(base.stall_ms)
        look = pe.top_budget(pe.Lookahead(stream, scores, rows, {1: 0, 2: 1}, (1,)), 8)
        totals = pe.simulate(
            stream, orders, 1024, look, pe.Budget("top", 8), measure_from=30
        )
        summary = pe.summarize(totals, base)
        assert (
            summary["prefetch_reads_per_token"]
            >= summary["wasted_reads_per_token"]
            >= 0
        )
        assert 0 <= summary["ring_mean"] <= 192
        rate = np.full((40, 384), 6 / 384)
        model = pe.Factorized(rate, stream, scores, rows, {1: 0, 2: 1})
        accuracy = pe.recall_precision(stream, model, ks=(6, 12), measure_from=30)
        assert 0 < accuracy["d1:recall@6"] <= accuracy["d1:recall@12"] <= 1
        prewarm = pe.simulate(
            stream, orders, 1024, pe.Predictor(), prewarm=64, measure_from=30
        )
        assert prewarm.prewarm_reads > 0 and prewarm.prefetch_issued == 0


if __name__ == "__main__":
    test_segments_decode_mask_and_replay()
    test_lru_semantics_small()
    test_end_of_prefill_promotion()
    test_profile_schema()
    test_shared_nvme()
    test_prefetch_eval_on_synthetic_log()
    print("ok")

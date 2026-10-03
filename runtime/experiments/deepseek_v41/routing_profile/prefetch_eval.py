#!/usr/bin/env python3
"""Decode Expert-prefetch predictors for V4.1, evaluated offline on route logs (V10).

Input: the opt-in route log of the TP2 service (serve/v41_serve.cpp, MIRAGE_V41_ROUTE_LOG):
  routes.bin          per routed dispatch: u8 kind=1, u8 layer, u16 rows, u32 step, rows x 6 u16 ids;
                      per prefill run:     u8 kind=2, u8 0, u16 0, u32 step, u32 rows, u64 position
                      per prefill FFN layer (after its run's marker; owner 0's Experts):
                                           u8 kind=3, u8 layer, u16 n, u32 step, u16 first owned id,
                                           u8 on_demand, u8 0, n x (u16 id, u16 rows)
  router_inputs.bf16  (optional) BF16 [40][hidden] Router inputs of each one-row step
  router_inputs.idx   (optional) u32 step number of each input block
A one-row step with 40 dispatches is a decode step (the last prompt token included, as served).

Cache model per rank (V7 store, design §3.3): LRU of S - 192 slots prewarmed in profile order,
decode-only admission, plus the 192-slot ring prefetches land in (FIFO; a decode hit promotes the
block to the LRU MRU end, evicting the LRU tail; a block that leaves the ring unused was a wasted
read unless it was still queued). A prefill run drains the device and clears the ring.

Event-time model per decode step, both ranks in lockstep: layer L's Router decides at
T_L = t + attn; a rank's misses are read back to back at `read_ms` per block (bandwidth-bound NVMe;
demand reads go ahead of queued prefetches, the read in service is not preempted); the layer waits
for the slower rank, then runs `ffn` ms. Predictions made at T_L queue their reads at T_L, so a
layer L+1 prediction has attn + ffn of lead time and a layer L+2 one twice that. "stall" is the
time a step waits for Expert reads; the baseline runs without prefetching.

Predictors (each returns a ranking per target layer; the budget takes the first k entries
("top") or the first k that are not resident ("fill"), or every entry with p >= theta):
  oracle      the true routes of layers L+1 / L+2 (upper bound of what timing allows)
  lookahead   Router of layer L+d applied to layer L's Router input, d = 1 and/or 2
  factorized  online logistic model per (layer, expert) for layer L+1 over: lookahead z-score (when
              inputs exist), fast and slow decode EWMA frequency, cross-layer co-activation
              log-odds (counts with a Dirichlet prior towards the base rate, from layer L's chosen
              experts to L+1), persistence (same layer, previous 1, 2, 3-4 tokens) and the base
              rate; prequential (predict, then learn from the step's true routes)
  prewarm     at each prefill boundary (the idle gap of a tool call) read the top-M keys of the
              slow decode EWMA that are not resident into the LRU (MRU or cold end)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

L, E, OE, TOP_K = 40, 384, 192, 6
READ_MS = [1.75]  # set from --read-ms; used by summarize()


# ------------------------------------------------------------------------------- input


@dataclass
class Stream:
    """Decode steps and prefill boundaries in execution order."""

    kinds: list = field(default_factory=list)  # "d" decode step or "p" prefill run
    routes: list = field(default_factory=list)  # decode: int16 [40, 6]; prefill: None
    steps: list = field(default_factory=list)  # logged step number of each event
    prefill_rows: list = field(default_factory=list)
    # event index of a prefill run -> [(layer, on_demand, ids uint16, rows uint16)] (kind 3 records)
    prefill_routes: dict = field(default_factory=dict)
    hidden: int = 0
    inputs: np.ndarray | None = None  # BF16 bits [blocks, 40, hidden]
    input_row: dict = field(default_factory=dict)  # step -> block of `inputs`

    @property
    def decode_count(self) -> int:
        return sum(1 for kind in self.kinds if kind == "d")


HEADER = np.dtype([("kind", "<u1"), ("layer", "<u1"), ("rows", "<u2"), ("step", "<u4")])


def read_route_log(directory: Path, hidden: int = 5120) -> Stream:
    data = (directory / "routes.bin").read_bytes()
    stream = Stream(hidden=hidden)
    offset = 0
    step_id, layers = None, []

    def close_step():
        if step_id is None or not layers:
            return
        if all(rows == 1 for _, rows, _ in layers) and [
            layer for layer, _, _ in layers
        ] == list(range(L)):
            stream.kinds.append("d")
            stream.routes.append(
                np.asarray([ids for _, _, ids in layers], dtype=np.int16)
            )
            stream.steps.append(step_id)
            stream.prefill_rows.append(0)

    while offset < len(data):
        head = np.frombuffer(data, dtype=HEADER, count=1, offset=offset)[0]
        offset += HEADER.itemsize
        kind, rows, step = int(head["kind"]), int(head["rows"]), int(head["step"])
        if kind == 1:
            ids = np.frombuffer(data, dtype="<u2", count=rows * TOP_K, offset=offset)
            offset += rows * TOP_K * 2
            if step != step_id:
                close_step()
                step_id, layers = step, []
            layers.append((int(head["layer"]), rows, ids[:TOP_K].astype(np.int16)))
        elif kind == 2:
            close_step()
            step_id, layers = None, []
            prefill_rows = int(
                np.frombuffer(data, dtype="<u4", count=1, offset=offset)[0]
            )
            offset += 12
            stream.kinds.append("p")
            stream.routes.append(None)
            stream.steps.append(step)
            stream.prefill_rows.append(prefill_rows)
        elif kind == 3:
            close_step()
            step_id, layers = None, []
            on_demand = bool(data[offset + 2])
            offset += 4
            pairs = np.frombuffer(data, dtype="<u2", count=rows * 2, offset=offset).reshape(rows, 2)
            offset += rows * 4
            if stream.kinds and stream.kinds[-1] == "p":
                stream.prefill_routes.setdefault(len(stream.kinds) - 1, []).append(
                    (int(head["layer"]), on_demand, pairs[:, 0].copy(), pairs[:, 1].copy())
                )
        else:
            raise ValueError(
                f"routes.bin: unknown record kind {kind} at byte {offset - HEADER.itemsize}"
            )
    close_step()
    if stream.kinds and stream.kinds[0] == "p" and stream.prefill_rows[0] == 2:
        # The service's warm-up (prompt 0, 671, 4787: a 2-row prefill, a greedy and a sampled step,
        # then a reset) precedes the first request: drop it up to the next prefill marker.
        cut = next(
            (i for i in range(1, len(stream.kinds)) if stream.kinds[i] == "p"),
            len(stream.kinds),
        )
        for name in ("kinds", "routes", "steps", "prefill_rows"):
            setattr(stream, name, getattr(stream, name)[cut:])
        stream.prefill_routes = {
            index - cut: records
            for index, records in stream.prefill_routes.items()
            if index >= cut
        }
    inputs, index = directory / "router_inputs.bf16", directory / "router_inputs.idx"
    if index.exists() and index.stat().st_size:
        # Without the .bf16 (e.g. a copy of the log for replay against a lookahead cache) the
        # index alone still says which steps have inputs.
        steps = np.fromfile(index, dtype="<u4")
        count = len(steps)
        if inputs.exists():
            count = min(count, inputs.stat().st_size // (L * hidden * 2))
            stream.inputs = np.memmap(
                inputs, dtype="<u2", mode="r", shape=(count, L, hidden)
            )
        stream.input_row = {int(s): i for i, s in enumerate(steps[:count])}
    return stream


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


# ------------------------------------------------------------------------------ router


@dataclass
class Router:
    weight: (
        np.ndarray
    )  # float32 [40, 384, hidden], or uint16 BF16 bits (converted per call)
    bias: np.ndarray  # float32 [40, 384]
    source_dtype: str = "float32"  # checkpoint dtype of the gate weight (a BF16 copy predicts identically)

    def scores(self, layer: int, x: np.ndarray) -> np.ndarray:
        """Official selection scores sqrt(softplus(x W^T)) + b (gate_temp 1); x [n, hidden]."""
        w = self.weight[layer]
        if w.dtype == np.uint16:
            w = bf16_to_f32(w)
        return np.sqrt(np.logaddexp(0.0, x @ w.T)) + self.bias[layer]


def load_router(checkpoint: Path, index: Path) -> Router:
    import torch  # noqa: F401  (safetensors "pt" handles BF16)
    from safetensors import safe_open

    weight_map = json.loads(index.read_text())["weight_map"]
    handles, weights, biases = {}, [], []
    dtype = ""
    for layer in range(L):
        tensors = []
        for name in (
            f"layers.{layer}.ffn.gate.weight",
            f"layers.{layer}.ffn.gate.bias",
        ):
            shard = weight_map[name]
            if shard not in handles:
                handles[shard] = safe_open(str(checkpoint / shard), framework="pt")
            tensor = handles[shard].get_tensor(name)
            dtype = dtype or str(tensor.dtype)
            tensors.append(tensor.float().numpy())
        weights.append(tensors[0])
        biases.append(tensors[1])
    return Router(
        np.stack(weights).astype(np.float32),
        np.stack(biases).astype(np.float32),
        dtype.replace("torch.", ""),
    )


def lookahead_scores(
    stream: Stream,
    router: Router | None,
    depths=(1, 2),
    cache: Path | None = None,
    chunk: int = 256,
):
    """float16 [n, len(depths), 40, 384]: entry (d, L) scores layer L+d from layer L's Router input
    (zeros where L+d > 39), for every decode step that has an input; plus step -> row and the
    Router self-consistency (share of (step, layer) whose Router(input) top-6 is the logged set),
    computed in the same pass. A valid cache (same steps and depths) needs neither inputs nor
    Router; returns None when there is neither."""
    rows = [
        i
        for i, kind in enumerate(stream.kinds)
        if kind == "d" and stream.steps[i] in stream.input_row
    ]
    row_of = {stream.steps[i]: n for n, i in enumerate(rows)}
    steps = np.asarray([stream.steps[i] for i in rows], dtype=np.int64)
    # The cache is only valid for the same decode steps and depths (.steps.npy and .meta.json).
    sidecar = cache.with_suffix(".steps.npy") if cache is not None else None
    meta = cache.with_suffix(".meta.json") if cache is not None else None
    if cache is not None and cache.exists() and sidecar.exists() and meta.exists():
        cached = np.load(cache, mmap_mode="r")
        if np.array_equal(np.load(sidecar), steps) and cached.shape[1] == len(depths):
            return (
                cached,
                row_of,
                json.loads(meta.read_text())["router_self_consistency"],
            )
    if router is None or stream.inputs is None or not rows:
        return None
    shape = (len(rows), len(depths), L, E)
    # On disk when cached (61 KB per decode step for two depths), so long logs stay within memory caps.
    scores = (
        np.lib.format.open_memmap(cache, mode="w+", dtype=np.float16, shape=shape)
        if cache is not None
        else np.zeros(shape, dtype=np.float16)
    )
    good = total = 0
    for start in range(0, len(rows), chunk):
        part = rows[start : start + chunk]
        # BF16 bits of the chunk; one layer at a time in FP32 keeps the working set small.
        bits = np.stack(
            [stream.inputs[stream.input_row[stream.steps[i]]] for i in part]
        )
        truth = np.sort(
            np.stack([stream.routes[i] for i in part]).astype(np.int64), axis=2
        )
        for layer in range(L):
            x = bf16_to_f32(bits[:, layer])
            s = router.scores(layer, x)
            top = np.sort(np.argpartition(-s, TOP_K, axis=1)[:, :TOP_K], axis=1)
            good += int(np.all(top == truth[:, layer], axis=1).sum())
            total += len(part)
            for di, d in enumerate(depths):
                if layer + d < L:
                    scores[start : start + len(part), di, layer] = router.scores(
                        layer + d, x
                    )
    consistency = good / max(1, total)
    if cache is not None:
        scores.flush()
        np.save(sidecar, steps)
        meta.write_text(json.dumps({"router_self_consistency": consistency}))
    return scores, row_of, consistency


# -------------------------------------------------------------------------- predictors


def ranked(scores: np.ndarray, limit: int = 32) -> np.ndarray:
    top = np.argpartition(-scores, limit)[:limit]
    return top[np.argsort(-scores[top], kind="stable")]


class Predictor:
    """predict(event, layer) -> {target layer: (ranked expert ids, probabilities or None)}."""

    name = "none"

    def predict(self, index: int, layer: int) -> dict:
        return {}

    def observe(self, index: int, routes: np.ndarray) -> None:
        pass


class Oracle(Predictor):
    def __init__(self, stream: Stream, depths: tuple):
        self.stream, self.depths = stream, depths
        self.name = f"oracle d={'+'.join(map(str, depths))}"

    def predict(self, index, layer):
        routes = self.stream.routes[index]
        return {
            layer + d: (routes[layer + d].astype(np.int64), None)
            for d in self.depths
            if layer + d < L
        }


class Lookahead(Predictor):
    def __init__(
        self, stream: Stream, scores, row_of: dict, depth_index: dict, depths: tuple
    ):
        self.stream, self.scores, self.row_of = stream, scores, row_of
        self.depth_index, self.depths = depth_index, depths
        self.name = f"lookahead d={'+'.join(map(str, depths))}"

    def predict(self, index, layer):
        row = self.row_of.get(self.stream.steps[index])
        if row is None:
            return {}
        out = {}
        for d in self.depths:
            if layer + d < L:
                s = np.asarray(
                    self.scores[row, self.depth_index[d], layer], dtype=np.float32
                )
                out[layer + d] = (ranked(s), None)
        return out


class Factorized(Predictor):
    """Online logistic model over factorized per-(layer, expert) evidence for layer L+1."""

    FEATURES = (
        "lookahead_z",
        "log_fast_ewma",
        "log_slow_ewma",
        "coactivation_llr",
        "prev_1",
        "prev_2",
        "prev_3_4",
        "log_base_rate",
    )

    def __init__(
        self,
        base_rate: np.ndarray,
        stream: Stream,
        scores=None,
        row_of=None,
        depth_index=None,
        lr: float = 0.05,
        prior: float = 20.0,
    ):
        self.p0 = np.clip(
            base_rate / TOP_K, 1e-4, 0.5
        )  # per-expert selection probability per layer
        self.stream, self.scores, self.row_of = stream, scores, row_of or {}
        self.di = (depth_index or {}).get(1)
        self.use_look = scores is not None
        self.lr, self.alpha = lr, prior
        self.fast = np.zeros((L, E))
        self.slow = np.zeros((L, E))
        self.co = np.zeros((L - 1, E, E))
        self.co_n = np.zeros((L - 1, E))
        self.hist: deque = deque(maxlen=4)
        # Starting weights: z-scores of the selected experts sit ~2-3 SD high; base rate in log space.
        self.w = np.array([2.0, 0.3, 0.3, 0.5, 1.0, 0.5, 0.3, 1.0])
        self.b = -1.0
        self.g2 = np.full(
            len(self.w) + 1, 1e-6
        )  # AdaGrad accumulators (weights, then the bias)
        self.layer_bias = np.zeros((L, E))
        self.pending: dict = {}
        self.name = "factorized" + ("+lookahead" if self.use_look else "")

    def features(self, index: int, layer: int) -> np.ndarray:
        target = layer + 1
        f = np.zeros((E, len(self.FEATURES)))
        if self.use_look:
            row = self.row_of.get(self.stream.steps[index])
            if row is not None:
                s = np.asarray(self.scores[row, self.di, layer], dtype=np.float64)
                f[:, 0] = (s - s.mean()) / (s.std() + 1e-6)
        f[:, 1] = np.log(self.fast[target] + 1e-3)
        f[:, 2] = np.log(self.slow[target] + 1e-4)
        chosen = self.stream.routes[index][layer].astype(np.int64)
        p = self.p0[target]
        counts = self.co[layer, chosen]
        n = self.co_n[layer, chosen][:, None]
        f[:, 3] = (
            np.log((counts + self.alpha * p) / (n + self.alpha)) - np.log(p)
        ).sum(axis=0) / TOP_K
        if self.hist:
            f[self.hist[-1][target], 4] = 1.0
        if len(self.hist) > 1:
            f[self.hist[-2][target], 5] = 1.0
        for older in list(self.hist)[:-2]:
            f[older[target], 6] = 1.0
        f[:, 7] = np.log(p)
        return f

    def predict(self, index, layer):
        if layer + 1 >= L:
            return {}
        f = self.features(index, layer)
        z = f @ self.w + self.layer_bias[layer + 1] + self.b
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        self.pending[layer + 1] = (f, prob)
        return {layer + 1: (ranked(prob), prob)}

    def observe(self, index, routes):
        if self.pending:
            grad_w = np.zeros_like(self.w)
            grad_b = 0.0
            for target, (f, prob) in self.pending.items():
                y = np.zeros(E)
                y[routes[target]] = 1.0
                err = prob - y
                grad_w += err @ f
                grad_b += err.sum()
                self.layer_bias[target] -= self.lr * err
            grad = np.append(grad_w, grad_b) / (E * len(self.pending))
            self.g2 += grad * grad
            step = self.lr * grad / np.sqrt(self.g2)
            self.w -= step[:-1]
            self.b -= step[-1]
            self.pending = {}
        hit = np.zeros((L, E))
        hit[np.arange(L)[:, None], routes] = 1.0
        self.fast = 0.9 * self.fast + 0.1 * hit
        self.slow = 0.995 * self.slow + 0.005 * hit
        for layer in range(L - 1):
            self.co[layer][np.ix_(routes[layer], routes[layer + 1])] += 1.0
            self.co_n[layer, routes[layer]] += 1.0
        self.hist.append(routes.astype(np.int64))


# -------------------------------------------------------------------------- simulation


class Nvme:
    """One rank's NVMe: back-to-back block reads (bandwidth-bound); demand reads go ahead of queued
    prefetches. Non-preemptive by default (a demand read waits for the read in service); with
    `preempt` it starts at once and pushes every unfinished prefetch back by its own duration (the
    optimistic bound of a device that serves demand first)."""

    def __init__(self, read_ms: float, preempt: bool = False):
        self.read_ms = read_ms
        self.preempt = preempt
        self.demand_free_at = 0.0
        self.free_at = 0.0
        self.pending: deque = deque()  # (key, queue time) of prefetches not started
        self.done: dict = {}  # key -> completion time of started prefetches
        self.busy_ms = 0.0

    def advance(self, now: float) -> None:
        while self.pending:
            key, queued = self.pending[0]
            start = max(self.free_at, queued)
            if start > now:
                return
            self.pending.popleft()
            self.free_at = start + self.read_ms
            self.busy_ms += self.read_ms
            self.done[key] = self.free_at

    def demand(self, now: float, count: int) -> float:
        self.advance(now)
        duration = count * self.read_ms
        self.busy_ms += duration
        if not self.preempt:
            self.free_at = max(now, self.free_at) + duration
            return self.free_at
        done = max(now, self.demand_free_at) + duration
        self.demand_free_at = done
        if self.free_at > now:
            self.free_at += duration
        for key, finish in self.done.items():
            if finish > now:
                self.done[key] = finish + duration
        return done

    def ready(self, key, now: float) -> float:
        """Completion time of a prefetched key needed at `now`; a still-queued one becomes a demand read."""
        self.advance(now)
        if key in self.done:
            return self.done.pop(key)
        self.pending = deque(item for item in self.pending if item[0] != key)
        return self.demand(now, 1)

    def drop(self, key) -> bool:
        """Forget a prefetch leaving the ring; True when it was still queued (never read)."""
        self.done.pop(key, None)
        before = len(self.pending)
        self.pending = deque(item for item in self.pending if item[0] != key)
        return len(self.pending) != before

    def issue(self, key, at: float) -> None:
        self.pending.append((key, at))

    def complete(self, key) -> bool:
        """The prefetch of `key` has been fully read (or will be, once started, in FIFO mode)."""
        return key in self.done


class SharedNvme:
    """One rank's NVMe as a bandwidth-shared device (v7h): demand reads run back to back and share
    the drive with at most one speculative part in flight (each then progresses at `share` of full
    speed; 1.75 / 3.3 = 0.53 calibrated on int9la: two concurrent 18.8 MB reads take 3.3 ms against
    1.75 ms alone). A speculative Block is read as `chunks` sequential parts; a part starts only when
    no demand read is active (queued behind demand again). When a decode needs a Block that is not
    complete, its unread remainder (including the rest of a part in flight) is read as demand.
    `drop` stops a speculative read after the part in flight."""

    def __init__(self, read_ms: float, chunks: int = 1, share: float = 0.53):
        self.read_ms, self.chunks, self.share = read_ms, chunks, share
        self.part_ms = read_ms / chunks
        self.t = 0.0  # speculative timeline: progress simulated up to here
        self.cur = None  # [key, remaining ms at full speed, parts left after this one, dropped]
        self.pending: deque = deque()  # [key, parts, queued time]
        self.done: dict = {}
        self.busy_ms = 0.0
        self.demand_end = 0.0

    @property
    def free_at(self) -> float:
        return self.t

    @free_at.setter
    def free_at(self, value: float) -> None:
        self.advance(value)
        self.t = max(self.t, value)

    def issue(self, key, at: float) -> None:
        self.pending.append([key, self.chunks, at])

    def advance(self, now: float) -> None:
        while self.t < now:
            if self.cur is None:
                if not self.pending:
                    self.t = now
                    return
                key, parts, queued = self.pending[0]
                start = max(self.t, queued)
                if start >= now:
                    self.t = now
                    return
                self.pending.popleft()
                self.cur = [key, self.part_ms, parts - 1, False]
                self.t = start
            finish = self.t + self.cur[1]
            if finish > now:
                self.cur[1] -= now - self.t
                self.busy_ms += now - self.t
                self.t = now
                return
            self.busy_ms += self.cur[1]
            self.t = finish
            key, _, left, dropped = self.cur
            self.cur = None
            if dropped:
                continue
            if left == 0:
                self.done[key] = finish
            else:
                self.pending.appendleft(
                    [key, left, finish]
                )  # the Block's next part goes first

    def demand_ms(self, now: float, work: float) -> float:
        """Completion time of `work` ms (at full speed) of demand reads issued at `now`."""
        now = max(now, self.demand_end)  # behind demand reads still in progress
        self.advance(now)
        self.busy_ms += work
        if self.cur is None or work <= 0:
            end = now + work
        else:
            r = self.cur[1]
            if r <= work:  # the speculative part finishes first, then demand runs alone
                end = now + r / self.share + (work - r)
                self.busy_ms += r
                key, _, left, dropped = self.cur
                self.cur = None
                if not dropped:
                    if left == 0:
                        self.done[key] = now + r / self.share
                    else:
                        self.pending.appendleft([key, left, now + r / self.share])
            else:
                end = now + work / self.share
                self.cur[1] = r - work
                self.busy_ms += work
        # no speculative part starts while demand is active
        self.t = max(self.t, end)
        self.demand_end = end
        return end

    def demand(self, now: float, count: int) -> float:
        return self.demand_ms(now, count * self.read_ms)

    def ready(self, key, now: float) -> float:
        self.advance(now)
        if key in self.done:
            return self.done.pop(key)
        work = 0.0
        if self.cur is not None and self.cur[0] == key and not self.cur[3]:
            work += self.cur[1] + self.cur[2] * self.part_ms
            self.cur = None
        for item in list(self.pending):
            if item[0] == key:
                work += item[1] * self.part_ms
                self.pending.remove(item)
        if work == 0.0:
            work = self.read_ms  # never issued or dropped: a plain demand read
        return self.demand_ms(now, work)

    def drop(self, key) -> bool:
        """Stop a speculative read after the part in flight; True when nothing of it was read."""
        self.done.pop(key, None)
        never = False
        for item in list(self.pending):
            if item[0] == key:
                never = item[1] == self.chunks
                self.pending.remove(item)
        if self.cur is not None and self.cur[0] == key:
            self.cur[3] = True
            never = False
        return never

    def complete(self, key) -> bool:
        return key in self.done


@dataclass
class Totals:
    steps: int = 0
    accesses: int = 0
    would_miss: int = 0  # accesses not in the LRU: ring hits + demand reads
    hidden_full: int = 0
    hidden_partial: int = 0
    demand: int = 0
    demand_rank: list = field(default_factory=lambda: [0, 0])
    own_stall_rank: list = field(
        default_factory=lambda: [0.0, 0.0]
    )  # each rank's own wait
    stall_ms: list = field(default_factory=list)
    prefetch_issued: int = 0
    prefetch_never_read: int = 0
    prefetch_used: int = 0
    capacity_evicted: int = 0  # read prefetches pushed out of a full ring before use
    expired_partial: int = (
        0  # share device: dropped at the target layer after some parts were read
    )
    ring_samples: list = field(default_factory=list)
    prewarm_reads: int = 0
    prewarm_used: int = 0
    decode_ms: float = 0.0
    busy_ms: float = 0.0


@dataclass
class Budget:
    mode: str = "top"  # "top", "fill" or "theta"
    k: int = 8
    theta: float = 0.3

    def label(self) -> str:
        return (
            f"theta={self.theta}" if self.mode == "theta" else f"{self.mode} k={self.k}"
        )


def simulate(
    stream: Stream,
    orders,
    slots: int | tuple[int, int],
    predictor: Predictor,
    budget: Budget | None = None,
    prewarm: int = 0,
    prewarm_end: str = "mru",
    read_ms: float = 1.75,
    attn_ms: float = 0.95,
    ffn_ms: float = 0.575,
    ring_slots: int = 192,
    measure_from: int = 0,
    preempt: bool = False,
    issue_delay_ms: float = 0.0,
    evict: str = "lru",
    half_life: float = 128.0,
    cap_per_token: int | None = None,
    cap_per_layer: int | None = None,
    device: str = "fifo",
    chunks: int = 1,
    share: float = 0.53,
) -> Totals:
    """evict: "lru" (V7) or "lfu" (decayed access count, half-life in decode tokens, profile-rank
    prior 1 / (1 + rank / 64)). cap_per_token: speculative reads issued per decode step, both ranks;
    cap_per_layer: per rank and layer."""
    budget = budget or Budget()
    if evict not in ("lru", "lfu") or (evict == "lfu" and prewarm):
        raise ValueError("evict must be lru or lfu (lfu without prewarm)")
    # Per owner: LRU + ring slots (one value for both, or rank 0's and rank 1's arena_slots).
    capacity = [
        s - ring_slots for s in ((slots, slots) if isinstance(slots, int) else slots)
    ]
    lru = [OrderedDict(), OrderedDict()]
    for r in (0, 1):
        for key in reversed(orders[r][: capacity[r]]):
            lru[r][key] = None
    # LFU state: decayed counts as growing increments w = 2^(token / half_life), renormalized.
    freq = np.zeros(L * E)
    resident = [np.zeros(L * E, dtype=bool), np.zeros(L * E, dtype=bool)]
    weight = [1.0]
    if evict == "lfu":
        for r in (0, 1):
            for rank, key in enumerate(orders[r][: capacity[r]]):
                resident[r][key] = True
                freq[key] = 1.0 / (1.0 + rank / 64.0)
    ring = [OrderedDict(), OrderedDict()]
    if device == "share":
        # v7h semantics: bandwidth-shared drive, chunked speculative reads, and a speculative read
        # whose target layer has passed is dropped (between parts) and leaves the ring.
        nvme = [SharedNvme(read_ms, chunks, share), SharedNvme(read_ms, chunks, share)]
    else:
        nvme = [
            Nvme(read_ms, preempt or device == "preempt"),
            Nvme(read_ms, preempt or device == "preempt"),
        ]
    prewarmed = [set(), set()]
    slow = [np.zeros(L * E), np.zeros(L * E)]
    layer_base = (np.arange(L, dtype=np.int64) * E)[:, None]
    totals = Totals()
    t = 0.0
    decode_index = -1

    def admit(r: int, key: int) -> None:
        lru[r][key] = None
        if evict == "lfu":
            resident[r][key] = True
            if len(lru[r]) > capacity[r]:
                masked = np.where(resident[r], freq, np.inf)
                masked[key] = np.inf  # never evict the block just admitted
                victim = int(np.argmin(masked))
                del lru[r][victim]
                resident[r][victim] = False
                prewarmed[r].discard(victim)
            return
        if len(lru[r]) > capacity[r]:
            victim, _ = lru[r].popitem(last=False)
            prewarmed[r].discard(victim)

    for index, kind in enumerate(stream.kinds):
        if kind == "p":
            t += 5000.0  # the tool call and the prefill: the device drains; V8 reuses the ring
            for r in (0, 1):
                nvme[r].advance(t)
                for key, counted in list(ring[r].items()):
                    if nvme[r].drop(key) and counted:
                        totals.prefetch_never_read += 1
                ring[r].clear()
                if prewarm:
                    score = slow[r].copy()
                    score[list(lru[r])] = -1.0
                    chosen = [
                        key
                        for key in np.argsort(-score)[:prewarm].tolist()
                        if score[key] > 0
                    ]
                    if prewarm_end != "mru":
                        # Make room first, so the cold-end inserts do not evict each other.
                        while lru[r] and len(lru[r]) + len(chosen) > capacity[r]:
                            victim, _ = lru[r].popitem(last=False)
                            prewarmed[r].discard(victim)
                    for key in chosen:
                        if prewarm_end == "mru":
                            admit(r, key)
                        else:
                            lru[r][key] = None
                            lru[r].move_to_end(key, last=False)
                        prewarmed[r].add(key)
                        totals.prewarm_reads += 1
                nvme[r].free_at = max(nvme[r].free_at, t)
            continue
        decode_index += 1
        routes = stream.routes[index]
        measuring = decode_index >= measure_from
        start = t
        step_stall = 0.0
        step_issued = 0
        if evict == "lfu":
            weight[0] *= 2.0 ** (1.0 / half_life)
            if weight[0] > 1e100:
                freq /= weight[0]
                weight[0] = 1.0
        for layer in range(L):
            decide = t + attn_ms
            ready_all = decide
            ids = routes[layer]
            for r in (0, 1):
                missing = 0
                ready = decide
                for e in ids[(ids >= OE) == (r == 1)].tolist():
                    key = layer * E + e
                    if measuring:
                        totals.accesses += 1
                    if evict == "lfu":
                        freq[key] += weight[0]
                    if key in lru[r]:
                        lru[r].move_to_end(key)
                        if key in prewarmed[r]:
                            prewarmed[r].discard(key)
                            if measuring:
                                totals.prewarm_used += 1
                        continue
                    if measuring:
                        totals.would_miss += 1
                    if key in ring[r]:
                        done = nvme[r].ready(key, decide)
                        counted = ring[r].pop(key)
                        if counted:
                            totals.prefetch_used += 1
                        if measuring:
                            if done <= decide:
                                totals.hidden_full += 1
                            else:
                                totals.hidden_partial += 1
                        ready = max(ready, done)
                    else:
                        missing += 1
                        if measuring:
                            totals.demand += 1
                            totals.demand_rank[r] += 1
                    admit(r, key)
                if missing:
                    ready = max(ready, nvme[r].demand(decide, missing))
                if measuring:
                    totals.own_stall_rank[r] += ready - decide
                ready_all = max(ready_all, ready)
            stall = ready_all - decide
            step_stall += stall
            if device == "share":
                for r in (0, 1):
                    for key in [k for k in ring[r] if k // E == layer]:
                        if not nvme[r].complete(key):
                            counted = ring[r].pop(key)
                            if nvme[r].drop(key) and counted:
                                totals.prefetch_never_read += 1
                            elif counted:
                                totals.expired_partial += 1
            issued = [0, 0]
            for target, (order, prob) in predictor.predict(index, layer).items():
                for e in np.asarray(order).tolist():
                    r = 1 if e >= OE else 0
                    if cap_per_token is not None and step_issued >= cap_per_token:
                        break
                    if cap_per_layer is not None and issued[r] >= cap_per_layer:
                        continue
                    if budget.mode == "theta":
                        if prob is None or prob[e] < budget.theta:
                            break
                    elif budget.mode == "fill" and issued[r] >= budget.k:
                        continue
                    key = target * E + e
                    if key in lru[r] or key in ring[r]:
                        continue
                    if len(ring[r]) >= ring_slots:
                        victim, counted = ring[r].popitem(last=False)
                        if nvme[r].drop(victim):
                            if counted:
                                totals.prefetch_never_read += 1
                        elif counted:
                            totals.capacity_evicted += 1
                    ring[r][key] = measuring  # value: issued while measuring
                    # The prediction's own latency (e.g. a CPU-side GEMV) delays the read.
                    nvme[r].issue(key, decide + issue_delay_ms)
                    issued[r] += 1
                    step_issued += 1
                    if measuring:
                        totals.prefetch_issued += 1
            t = decide + stall + ffn_ms
        predictor.observe(index, routes)
        keys = (routes.astype(np.int64) + layer_base).ravel()
        owner = (routes.ravel() >= OE).astype(int)
        for r in (0, 1):
            slow[r] *= 0.99
            np.add.at(slow[r], keys[owner == r], 0.01)
        if measuring:
            totals.steps += 1
            totals.stall_ms.append(step_stall)
            totals.decode_ms += t - start
            totals.ring_samples.extend(len(ring[r]) for r in (0, 1))
    for r in (0, 1):
        totals.busy_ms += nvme[r].busy_ms
    return totals


def top_budget(predictor: Predictor, k: int) -> Predictor:
    """'top' budget: keep the first k of every ranking (resident ones are then skipped)."""

    class Top(Predictor):
        name = f"{predictor.name} top k={k}"

        def predict(self, index, layer):
            return {
                t: (order[:k], prob)
                for t, (order, prob) in predictor.predict(index, layer).items()
            }

        def observe(self, index, routes):
            predictor.observe(index, routes)

    return Top()


def summarize(totals: Totals, baseline: Totals | None) -> dict:
    steps = max(1, totals.steps)
    stall = statistics.mean(totals.stall_ms) if totals.stall_ms else 0.0
    reads = totals.prefetch_issued - totals.prefetch_never_read
    out = {
        "decode_steps": totals.steps,
        "would_miss_per_token": totals.would_miss / steps,
        "demand_reads_per_token": totals.demand / steps,
        "demand_reads_per_token_by_rank": [d / steps for d in totals.demand_rank],
        "own_stall_ms_per_token_by_rank": [w / steps for w in totals.own_stall_rank],
        "hidden_full_pct": 100 * totals.hidden_full / max(1, totals.would_miss),
        "hidden_partial_pct": 100 * totals.hidden_partial / max(1, totals.would_miss),
        "stall_ms_per_token": stall,
        "stall_p90_ms": float(np.percentile(totals.stall_ms, 90))
        if totals.stall_ms
        else 0.0,
        "prefetch_reads_per_token": reads / steps,
        "wasted_reads_per_token": (reads - totals.prefetch_used) / steps,
        "ring_capacity_evicted_per_token": totals.capacity_evicted / steps,
        "expired_partial_per_token": totals.expired_partial / steps,
        "nvme_busy_ms_per_token": totals.busy_ms / steps,
        "ring_mean": statistics.mean(totals.ring_samples)
        if totals.ring_samples
        else 0.0,
        "ring_max": max(totals.ring_samples) if totals.ring_samples else 0,
        "prewarm_reads": totals.prewarm_reads,
        "prewarm_used": totals.prewarm_used,
        "nvme_busy_pct": 100
        * (totals.demand + reads)
        * READ_MS[0]
        / max(1e-9, 2 * totals.decode_ms),
    }
    if baseline is not None:
        base = statistics.mean(baseline.stall_ms) if baseline.stall_ms else 0.0
        out["stall_saved_ms_per_token"] = base - stall
        out["demand_reads_saved_pct"] = (
            100 * (baseline.demand - totals.demand) / max(1, baseline.demand)
        )
    return out


def recall_precision(
    stream: Stream, predictor: Predictor, ks=(6, 8, 10, 12), measure_from: int = 0
) -> dict:
    """Recall/precision at k of each target depth against the true next-layer routes (decode steps)."""
    hits = {}
    count = {}
    decode_index = -1
    for index, kind in enumerate(stream.kinds):
        if kind != "d":
            continue
        decode_index += 1
        routes = stream.routes[index]
        for layer in range(L):
            for target, (order, _) in predictor.predict(index, layer).items():
                if decode_index < measure_from:
                    continue
                truth = set(routes[target].tolist())
                d = target - layer
                for k in ks:
                    hits[(d, k)] = hits.get((d, k), 0) + len(
                        truth.intersection(np.asarray(order[:k]).tolist())
                    )
                count[d] = count.get(d, 0) + 1
        predictor.observe(index, routes)
    out = {}
    for (d, k), h in sorted(hits.items()):
        out[f"d{d}:recall@{k}"] = h / (TOP_K * count[d])
        out[f"d{d}:precision@{k}"] = h / (k * count[d])
    return out


# -------------------------------------------------------------------------- synthetic


def write_synthetic_log(
    directory: Path,
    decode_steps: int = 600,
    hidden: int = 64,
    seed: int = 0,
    turn: int = 150,
) -> Router:
    """A route log with the service's layout from a toy model whose Router inputs drift slowly
    across layers and tokens (so lookahead and persistence carry signal); for tests."""
    rng = np.random.default_rng(seed)
    router = Router(
        (rng.standard_normal((L, E, hidden)) / np.sqrt(hidden)).astype(np.float32),
        (0.05 * rng.standard_normal((L, E))).astype(np.float32),
    )
    directory.mkdir(parents=True, exist_ok=True)
    state = rng.standard_normal(hidden)
    step = 0
    with (
        (directory / "routes.bin").open("wb") as routes,
        (directory / "router_inputs.bf16").open("wb") as inputs,
        (directory / "router_inputs.idx").open("wb") as index,
    ):

        def marker(rows: int, position: int):
            routes.write(np.array([(2, 0, 0, step)], dtype=HEADER).tobytes())
            routes.write(
                np.array([rows], dtype="<u4").tobytes()
                + np.array([position], dtype="<u8").tobytes()
            )

        marker(2, 0)  # the service's warm-up records
        for n in range(decode_steps + 2):
            if n >= 2 and (n - 2) % turn == 0:
                marker(int(rng.integers(20, 2000)), n)
            step += 1
            state = 0.85 * state + 0.53 * rng.standard_normal(hidden)
            x = np.empty((L, hidden), dtype=np.float32)
            x[0] = state
            for layer in range(1, L):
                x[layer] = x[layer - 1] + 0.3 * rng.standard_normal(hidden)
            bits = (x.view(np.uint32) >> 16).astype("<u2")
            x = bf16_to_f32(bits)
            for layer in range(L):
                s = router.scores(layer, x[layer][None])[0]
                ids = np.sort(np.argpartition(-s, TOP_K)[:TOP_K]).astype("<u2")
                routes.write(
                    np.array([(1, layer, 1, step)], dtype=HEADER).tobytes()
                    + ids.tobytes()
                )
            inputs.write(bits.tobytes())
            index.write(np.array([step], dtype="<u4").tobytes())
    return router


# --------------------------------------------------------------------------- CPU cost


def cpu_cost_us(router: Router | None, hidden: int, repeats: int = 200) -> dict:
    """Single-thread numpy cost of one predictor step for one layer and one token (CPU proxy)."""
    rng = np.random.default_rng(0)
    out = {}
    if router is not None:
        x = rng.standard_normal(hidden).astype(np.float32)
        w, b = router.weight[1], router.bias[1]
        start = time.perf_counter()
        for _ in range(repeats):
            s = np.sqrt(np.logaddexp(0.0, w @ x)) + b
            np.argpartition(-s, 12)[:12]
        out["lookahead_router_us_per_layer_and_depth"] = (
            (time.perf_counter() - start) / repeats * 1e6
        )
        out["router_weight_bytes_per_layer_fp32"] = int(w.nbytes)
        out["router_checkpoint_dtype"] = router.source_dtype
    stream = Stream(
        kinds=["d"],
        routes=[rng.integers(0, E, size=(L, TOP_K)).astype(np.int16)],
        steps=[0],
    )
    model = Factorized(np.full((L, E), TOP_K / E), stream)
    loops = max(2, repeats // 20)
    start = time.perf_counter()
    for _ in range(loops):
        for layer in range(L - 1):
            model.predict(0, layer)
        model.observe(0, stream.routes[0])
    out["factorized_us_per_layer"] = (
        (time.perf_counter() - start) / loops / (L - 1) * 1e6
    )
    return out


# ------------------------------------------------------------------------------- main


def profile_orders(path: Path | None, stream: Stream, measure_from: int):
    if path is not None:
        profile = json.loads(path.read_text())
        return [
            [layer * E + expert for layer, expert in owner["order"]]
            for owner in profile["owners"]
        ]
    counts = np.zeros(L * E)
    seen = 0
    for kind, routes in zip(stream.kinds, stream.routes):
        if kind != "d":
            continue
        if seen >= measure_from:
            break
        seen += 1
        counts += np.bincount(
            (routes.astype(np.int64) + (np.arange(L) * E)[:, None]).ravel(),
            minlength=L * E,
        )
    return [
        sorted(
            (k for k in range(L * E) if (k % E >= OE) == (r == 1)),
            key=lambda k: (-counts[k], k),
        )
        for r in (0, 1)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--log", type=Path, required=True, help="MIRAGE_V41_ROUTE_LOG directory"
    )
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument(
        "--profile",
        type=Path,
        help="mirage-expert-profile-v1 prewarm order (default: "
        "popularity of the warm-up steps)",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="official V4.1 safetensors (lookahead Router)"
    )
    parser.add_argument("--index", type=Path, help="model.safetensors.index.json")
    parser.add_argument(
        "--router-npz",
        type=Path,
        help="Router weights (weight [40,384,hidden], bias) instead",
    )
    parser.add_argument(
        "--slots",
        default="4096,4840",
        help="comma-separated slots per owner (LRU + ring); R0/R1 gives each rank its own",
    )
    parser.add_argument(
        "--warmup", type=int, default=256, help="decode steps before measuring"
    )
    parser.add_argument("--read-ms", type=float, default=1.75)
    parser.add_argument(
        "--jobs", type=int, default=1, help="worker processes (one per slots value)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        help="lookahead score cache (default: OUT with suffix .lookahead.npy)",
    )
    args = parser.parse_args()
    READ_MS[0] = args.read_ms
    t0 = time.perf_counter()
    stream = read_route_log(args.log, args.hidden)
    print(
        f"{stream.decode_count} decode steps, {stream.kinds.count('p')} prefill runs, "
        f"{0 if stream.inputs is None else len(stream.inputs)} Router-input blocks",
        flush=True,
    )
    router = None
    if args.router_npz:
        data = np.load(args.router_npz)
        router = Router(
            data["weight"].astype(np.float32), data["bias"].astype(np.float32)
        )
    elif args.checkpoint and args.index:
        router = load_router(args.checkpoint, args.index)
    depths = (1, 2)
    depth_index = {d: i for i, d in enumerate(depths)}
    scores = row_of = None
    report: dict = {
        "decode_steps": stream.decode_count,
        "prefill_runs": stream.kinds.count("p"),
    }
    look = lookahead_scores(
        stream, router, depths, args.cache or args.out.with_suffix(".lookahead.npy")
    )
    if look is not None:
        scores, row_of, report["router_self_consistency"] = look
        print(
            f"[{time.perf_counter() - t0:.0f} s] lookahead scores ready; Router "
            f"self-consistency {report['router_self_consistency']:.4f}",
            flush=True,
        )
    orders = profile_orders(args.profile, stream, args.warmup)
    base_rate = np.zeros((L, E))
    for kind, routes in zip(stream.kinds, stream.routes):
        if kind == "d":
            base_rate[np.arange(L)[:, None], routes] += 1.0
    base_rate = base_rate / max(1, stream.decode_count) + 1e-3

    def make(family: str, depth=(1,)) -> Predictor:
        if family == "oracle":
            return Oracle(stream, depth)
        if family == "lookahead":
            return Lookahead(stream, scores, row_of, depth_index, depth)
        if family == "factorized+lookahead":
            return Factorized(base_rate, stream, scores, row_of, depth_index)
        return Factorized(base_rate, stream)

    accuracy = {}
    families = ["factorized"]
    if scores is not None:
        families = [
            "lookahead d=1",
            "lookahead d=2",
            "factorized+lookahead",
            "factorized",
        ]
    for family in families:
        if family.startswith("lookahead"):
            predictor = make("lookahead", (int(family[-1]),))
        else:
            predictor = make(family)
        accuracy[family] = recall_precision(stream, predictor, measure_from=args.warmup)
        print(
            family,
            json.dumps({k: round(v, 3) for k, v in accuracy[family].items()}),
            flush=True,
        )
    report["accuracy"] = accuracy
    print(f"[{time.perf_counter() - t0:.0f} s] accuracy table done", flush=True)
    _CTX.update(stream=stream, orders=orders, args=args, make=make, scores=scores)
    slot_list = [
        int(s) if "/" not in s else tuple(int(v) for v in s.split("/"))
        for s in args.slots.split(",")
    ]
    if args.jobs > 1 and len(slot_list) > 1:
        import multiprocessing

        with multiprocessing.get_context("fork").Pool(
            min(args.jobs, len(slot_list))
        ) as pool:
            per_slots = pool.map(_run_slots, slot_list)
    else:
        per_slots = [_run_slots(slots) for slots in slot_list]
    results = [row for rows in per_slots for row in rows]
    print(f"[{time.perf_counter() - t0:.0f} s] simulations done", flush=True)
    report["results"] = results
    report["cpu_cost_us"] = cpu_cost_us(router, args.hidden)
    print(json.dumps(report["cpu_cost_us"]))
    args.out.write_text(json.dumps(report, indent=1))
    return 0


_CTX: dict = {}  # main()'s inputs, inherited by forked --jobs workers


def _run_slots(slots: int | tuple[int, int]) -> list[dict]:
    """Baseline and every predictor configuration at one LRU+ring size per owner."""
    stream, orders, args, make, scores = (
        _CTX[k] for k in ("stream", "orders", "args", "make", "scores")
    )
    started = time.perf_counter()
    tag = slots if isinstance(slots, int) else "/".join(map(str, slots))
    results = []
    baseline = simulate(
        stream,
        orders,
        slots,
        Predictor(),
        read_ms=args.read_ms,
        measure_from=args.warmup,
    )
    results.append({"slots": tag, "predictor": "none", **summarize(baseline, None)})
    print(
        f"{tag} baseline stall {results[-1]['stall_ms_per_token']:.2f} ms/token, "
        f"{results[-1]['demand_reads_per_token']:.2f} demand reads/token",
        flush=True,
    )
    configs = [
        ("oracle d=1", make("oracle", (1,)), Budget("top", 6), 0),
        ("oracle d=2", make("oracle", (2,)), Budget("top", 6), 0),
    ]
    if scores is not None:
        for depth in ((1,), (2,), (1, 2)):
            for k in (6, 8, 10, 12):
                configs.append(
                    (
                        f"lookahead d={'+'.join(map(str, depth))}",
                        top_budget(make("lookahead", depth), k),
                        Budget("top", k),
                        0,
                    )
                )
        for k in (2, 4):
            configs.append(
                ("lookahead d=1", make("lookahead", (1,)), Budget("fill", k), 0)
            )
        for budget in (
            Budget("top", 8),
            Budget("top", 12),
            Budget("theta", theta=0.2),
            Budget("theta", theta=0.4),
        ):
            predictor = make("factorized+lookahead")
            if budget.mode == "top":
                predictor = top_budget(predictor, budget.k)
            configs.append(("factorized+lookahead", predictor, budget, 0))
    for budget in (
        Budget("top", 8),
        Budget("top", 12),
        Budget("theta", theta=0.2),
        Budget("theta", theta=0.4),
    ):
        predictor = make("factorized")
        if budget.mode == "top":
            predictor = top_budget(predictor, budget.k)
        configs.append(("factorized", predictor, budget, 0))
    for m in (64, 128, 256):
        configs.append(("prewarm", Predictor(), Budget(), m))
    # The optimistic device (demand reads preempt prefetches) for the oracle and k = 6/8 runs.
    preempt_base = simulate(
        stream,
        orders,
        slots,
        Predictor(),
        read_ms=args.read_ms,
        measure_from=args.warmup,
        preempt=True,
    )
    for family, predictor, budget, m in configs:
        # (device, issue delay ms, baseline): the default FIFO device, the optimistic preempting one,
        # and the prediction latency of a CPU-thread implementation (0.3 / 0.6 ms after the Router).
        runs = [(False, 0.0, baseline)]
        if (
            m == 0
            and budget.mode == "top"
            and budget.k in (6, 8)
            and not family.startswith("factorized")
        ):
            runs.append((True, 0.0, preempt_base))
            runs += [(False, delay, baseline) for delay in (0.3, 0.6)]
        for preempt, delay, base in runs:
            totals = simulate(
                stream,
                orders,
                slots,
                predictor,
                budget,
                prewarm=m,
                read_ms=args.read_ms,
                measure_from=args.warmup,
                preempt=preempt,
                issue_delay_ms=delay,
            )
            label = f"prewarm M={m}" if m else budget.label()
            results.append(
                {
                    "slots": tag,
                    "family": family,
                    "budget": label,
                    "device": ("preempt" if preempt else "fifo")
                    + (f"+{delay}ms" if delay else ""),
                    "issue_delay_ms": delay,
                    **summarize(totals, base),
                }
            )
            row = results[-1]
            print(
                f"{tag} {row['device']:12s} {family:22s} {label:11s} stall {row['stall_ms_per_token']:6.2f} "
                f"ms/token (saved {row.get('stall_saved_ms_per_token', 0):5.2f}) hidden "
                f"{row['hidden_full_pct']:4.0f}%+{row['hidden_partial_pct']:3.0f}% partial  reads "
                f"{row['prefetch_reads_per_token']:5.1f}/token wasted {row['wasted_reads_per_token']:5.1f}  "
                f"ring {row['ring_mean']:.0f}/{row['ring_max']}  "
                f"[{time.perf_counter() - started:.0f} s]",
                flush=True,
            )
    return results


if __name__ == "__main__":
    raise SystemExit(main())

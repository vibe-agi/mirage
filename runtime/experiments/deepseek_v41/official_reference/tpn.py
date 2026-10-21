"""Official tensor parallelism at world_size N (2 or 4) on one device: every rank's arithmetic.

Each rank owns its own official modules, constructed with ``model.world_size = N`` and
``model.rank = r`` so every parameter has exactly the shape of that rank's shard.  The N
ranks run the *unmodified* official ``forward`` code in N threads that are scheduled
cooperatively: only one thread executes Python at a time, rank 0 runs until its next
collective, then rank 1 runs to the same collective, ..., rank N-1 arrives, the collective
is applied to all ranks' tensors, and rank 0 continues.  All threads enqueue on the same
CUDA stream, so kernels execute strictly one after another in that order.

``model.dist`` is replaced by ``EmulatedDist`` (the only official uses are ``all_reduce``
with SUM and ``all_gather``).  The SUM all-reduce is **R4** (plan deepseek-v41-tp4-dspark.md
section 1), the rank-ordered left fold of the partials x0..x{N-1} in the tensor's dtype:

* FP32: ``fl(fl(fl(x0 + x1) + x2) + x3)``, IEEE round-to-nearest-even per add;
* BF16: every add in FP32, rounded to BF16 after every add (``reduce_pair`` applied left to
  right).  The value-plus-zeros all-reduces of ``ParallelEmbedding`` and
  ``ParallelEngramEmbedding`` therefore turn -0 into +0 at every N.

At N = 2 R4 is ``reduce_pair(x0, x1)``: today's TP2 arithmetic (= NCCL's two-rank result;
the sum of two values is commutative).  ``all_gather`` concatenates in rank order.

``model.shared_attn`` (the cross-layer channel of V4.1 attention) is replaced by a
thread-local object, so each rank has its own ``compress_kv/index_k/topk_idxs/candidates``.
"""

from __future__ import annotations

import threading
import traceback
from typing import Callable

TIMEOUT_SECONDS = 1800.0
WORLD_SIZES = (2, 4)


class RankFailure(RuntimeError):
    pass


class ThreadLocalSharedAttention(threading.local):
    """Per-rank ``SharedAttentionRuntime`` (same four fields as the official class)."""

    def __init__(self):
        self.compress_kv = None
        self.index_k = None
        self.topk_idxs = None
        self.candidates = None


class EmulatedDist:
    """The ``torch.distributed`` surface model.py uses, backed by a ``RankWorld``."""

    def __init__(self, world: "RankWorld"):
        self.world = world

    def all_reduce(self, tensor, op=None, group=None, async_op=False):
        if op is not None and str(op).split(".")[-1].upper() not in (
            "SUM",
            "REDOPTYPE.SUM",
        ):
            raise RankFailure(f"unsupported reduction {op}")
        self.world.collective("all_reduce", tensor)

    def all_gather(self, tensor_list, tensor, group=None, async_op=False):
        self.world.collective("all_gather", (tensor_list, tensor))

    def get_world_size(self, group=None):
        return self.world.size

    def get_rank(self, group=None):
        return self.world.current_rank()

    def is_initialized(self):
        return True


def reduce_pair(torch, a, b):
    """The 2-rank SUM all-reduce result (see module docstring); one step of R4."""
    if a.dtype != b.dtype or a.shape != b.shape:
        raise RankFailure(
            f"all_reduce operands differ: {a.dtype}{tuple(a.shape)} "
            f"vs {b.dtype}{tuple(b.shape)}"
        )
    if a.dtype == torch.float32:
        return a + b
    if a.dtype == torch.bfloat16:
        return (a.float() + b.float()).bfloat16()
    raise RankFailure(f"all_reduce dtype {a.dtype} is not used by model.py")


def reduce_ordered(torch, parts):
    """R4: the rank-ordered left fold of the N >= 2 partials (a new tensor)."""
    if len(parts) < 2:
        raise RankFailure("an all-reduce needs at least two ranks")
    result = reduce_pair(torch, parts[0], parts[1])
    for part in parts[2:]:
        result = reduce_pair(torch, result, part)
    return result


def expert_owner(expert: int, n_experts: int, world: int) -> int:
    """MoE at world N: rank r owns experts [E/N r, E/N (r + 1)) (model.py MoE.__init__)."""
    return expert // (n_experts // world)


def expert_group_sums(torch, expert_ids, outputs, *, n_experts: int, world: int) -> list:
    """The routed MoE partials of one row at world N, as an executable statement.

    ``outputs[k]`` is the BF16 output of routed expert ``expert_ids[k]`` (its route weight
    already applied inside ``Expert.forward``).  Rank g's official partial is
    ``y = torch.zeros(fp32); y += out`` over its owned experts in ascending expert id
    (``MoE.forward``'s loop; one row has each expert at most once, so ascending
    (expert id, ordinal) is ascending expert id), i.e. G_g = sequential FP32 adds from +0
    over the routes with expert in [E/N g, E/N (g + 1)).  The routed output is then
    ``reduce_ordered(G_0..G_{N-1})`` (R4 FP32), then ``+ shared`` in FP32, then BF16.

    At N = 4, E = 384 these are exactly colsplit4's group sums (plan section 3.1): G_g over
    experts [96 g, 96 g + 96), folded ((G0 + G1) + G2) + G3 locally.  A column of the
    routed output does not depend on which rank computes it, only on these sums: the native
    side must start each G_g from +0 (an empty group is +0; -0 outputs become +0).
    """
    groups = [torch.zeros(outputs[0].shape, dtype=torch.float32) for _ in range(world)]
    for expert, value in sorted(zip(expert_ids, outputs), key=lambda pair: pair[0]):
        g = expert_owner(expert, n_experts, world)
        groups[g] = groups[g] + value.float()
    return groups


class RankWorld:
    """``size`` rank threads on one device; ``run`` executes one SPMD region on all."""

    def __init__(self, torch, device, *, size: int = 2, timeout: float = TIMEOUT_SECONDS):
        if size not in WORLD_SIZES:
            raise RankFailure(f"world size {size} is not one of {WORLD_SIZES}")
        self.torch, self.device, self.timeout, self.size = torch, device, timeout, size
        self.cond = threading.Condition()
        self.turn = 0
        self.tasks: list = [None] * size
        self.results: list = [None] * size
        self.done = [True] * size
        self.slots: list = [None] * size
        self.kinds: list = [None] * size
        self.error: BaseException | None = None
        self.error_trace = ""
        self.collectives = 0
        self.observer = None  # observer(kind, [part_0..part_{N-1}], result) before write-back
        self.local = threading.local()
        self.threads = [
            threading.Thread(
                target=self._worker, args=(rank,), daemon=True, name=f"tp{size}-rank{rank}"
            )
            for rank in range(size)
        ]
        for thread in self.threads:
            thread.start()

    def current_rank(self) -> int:
        return getattr(self.local, "rank", -1)

    # -- scheduling (all under self.cond)
    def _wait_for(self, predicate) -> None:
        if not self.cond.wait_for(
            lambda: predicate() or self.error is not None, self.timeout
        ):
            self.error = self.error or RankFailure(
                f"TP{self.size} emulation timed out (collective mismatch?)"
            )
            self.cond.notify_all()
        if self.error is not None:
            raise RankFailure("another rank failed") from self.error

    def _fail(self, error: BaseException, trace: str = "") -> None:
        # Keep the first genuine error; "another rank failed" is secondary.
        if self.error is None or (
            isinstance(self.error, RankFailure) and not isinstance(error, RankFailure)
        ):
            self.error, self.error_trace = error, trace or self.error_trace
        self.cond.notify_all()

    def _finish(self, rank: int, *, pass_turn: bool) -> None:
        self.tasks[rank] = None
        self.done[rank] = True
        if pass_turn and rank + 1 < self.size:
            self.turn = rank + 1
        self.cond.notify_all()

    def _worker(self, rank: int) -> None:
        torch = self.torch
        self.local.rank = rank
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.tasks[rank] is not None)
                task = self.tasks[rank]
                if task == "exit":
                    return
                # Rank r starts only after rank r - 1 handed the baton over.
                try:
                    self._wait_for(lambda: self.turn == rank)
                except RankFailure:
                    self._finish(rank, pass_turn=False)
                    continue
            try:
                with torch.device(self.device), torch.inference_mode():
                    result = task()
            except BaseException as error:  # noqa: BLE001 - reported to the caller
                with self.cond:
                    self._fail(error, traceback.format_exc())
                    self._finish(rank, pass_turn=False)
                continue
            with self.cond:
                self.results[rank] = result
                waiting = [r for r in range(rank) if self.kinds[r] is not None]
                if waiting and self.error is None:
                    self._fail(
                        RankFailure(
                            f"ranks {waiting} wait in a {self.kinds[waiting[0]]} "
                            f"rank {rank} never ran"
                        )
                    )
                self._finish(rank, pass_turn=True)

    def run(self, *tasks: Callable) -> tuple:
        """Run ``tasks[r]`` on rank r (rank 0 first); returns all results in rank order."""
        if len(tasks) != self.size:
            raise RankFailure(f"{len(tasks)} tasks for a world of {self.size} ranks")
        with self.cond:
            if self.error is not None:
                raise RankFailure("the rank world is in a failed state") from self.error
            self.turn = 0
            self.results = [None] * self.size
            self.done = [False] * self.size
            self.kinds = [None] * self.size
            self.slots = [None] * self.size
            self.tasks = list(tasks)
            self.cond.notify_all()
            if not self.cond.wait_for(lambda: all(self.done), self.timeout * 2):
                self._fail(RankFailure(f"TP{self.size} region timed out"))
            if self.error is not None:
                # The error stays set until every rank has unwound, then it is cleared.
                self.cond.wait_for(lambda: all(self.done), 60)
                error, trace = self.error, self.error_trace
                self.error, self.error_trace = None, ""
                raise RankFailure(
                    f"TP{self.size} region failed: {error}\n{trace}"
                ) from error
            return tuple(self.results)

    def close(self) -> None:
        with self.cond:
            self.tasks = ["exit"] * self.size
            self.cond.notify_all()
        for thread in self.threads:
            thread.join(timeout=10)

    # -- collectives (called from inside the rank tasks)
    def collective(self, kind: str, payload) -> None:
        rank = self.current_rank()
        if not 0 <= rank < self.size:
            raise RankFailure("collective outside a rank task")
        with self.cond:
            differ = [r for r in range(rank) if self.kinds[r] != kind]
            if differ:
                error = RankFailure(
                    f"collective mismatch: rank {differ[0]} {self.kinds[differ[0]]} "
                    f"rank {rank} {kind}"
                )
                self._fail(error)
                raise error
            self.slots[rank] = payload
            self.kinds[rank] = kind
            if rank + 1 < self.size:
                self.turn = rank + 1
                self.cond.notify_all()
                # Resume once the last rank applied the collective and the turn is back.
                self._wait_for(lambda: self.kinds[rank] is None and self.turn == rank)
                return
            self._apply(kind)
            self.collectives += 1
            self.slots = [None] * self.size
            self.kinds = [None] * self.size
            self.turn = 0
            self.cond.notify_all()
            self._wait_for(lambda: self.turn == rank)

    def _apply(self, kind: str) -> None:
        if kind == "all_reduce":
            parts = list(self.slots)
            result = reduce_ordered(self.torch, parts)
            if self.observer is not None:
                self.observer(kind, parts, result)
            for part in parts:
                part.copy_(result)
        elif kind == "all_gather":
            for out, _ in self.slots:
                if len(out) != self.size:
                    raise RankFailure("all_gather list size differs")
            for out, _ in self.slots:
                for rank, (_, tensor) in enumerate(self.slots):
                    out[rank].copy_(tensor)
        else:  # pragma: no cover - guarded by EmulatedDist
            raise RankFailure(f"unknown collective {kind}")


def install(official, world: RankWorld) -> None:
    """Point model.py's module globals at the emulated world."""
    official.dist = EmulatedDist(world)
    official.shared_attn = ThreadLocalSharedAttention()

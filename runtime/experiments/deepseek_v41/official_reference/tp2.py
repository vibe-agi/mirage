"""Official TP2 (world_size = 2) on one GPU: both ranks' arithmetic, unmodified modules.

Each rank owns its own official modules, constructed with ``model.world_size = 2`` and
``model.rank = r`` so every parameter has exactly the shape of that rank's shard.  The two
ranks run the *unmodified* official ``forward`` code in two threads that are scheduled
cooperatively: only one thread executes Python at a time, rank 0 runs until its next
collective, then rank 1 runs to the same collective, the collective is applied to both
ranks' tensors, and rank 0 continues.  Both threads enqueue on the same CUDA stream, so
kernels execute strictly one after another in that order.

``model.dist`` is replaced by ``EmulatedDist`` (the only official uses are ``all_reduce``
with SUM and ``all_gather``).  For two ranks NCCL's result is ``a + b`` on both ranks:

* FP32: ``a + b`` (IEEE addition is commutative, so the rank order is irrelevant);
* BF16: ``bf16(fp32(a) + fp32(b))``, which equals NCCL's ``__hadd`` (RN of the exact sum of
  two BF16 values).  The value-plus-zero all-reduces of ``ParallelEmbedding`` and
  ``ParallelEngramEmbedding`` therefore turn -0 into +0 exactly as the real collective does.

``model.shared_attn`` (the cross-layer channel of V4.1 attention) is replaced by a
thread-local object, so each rank has its own ``compress_kv/index_k/topk_idxs/candidates``.
"""

from __future__ import annotations

import threading
import traceback
from typing import Callable

TIMEOUT_SECONDS = 1800.0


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
        return 2

    def get_rank(self, group=None):
        return self.world.current_rank()

    def is_initialized(self):
        return True


def reduce_pair(torch, a, b):
    """The 2-rank SUM all-reduce result (see module docstring)."""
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


class RankWorld:
    """Two rank threads on one device; ``run`` executes one SPMD region on both."""

    def __init__(self, torch, device, *, timeout: float = TIMEOUT_SECONDS):
        self.torch, self.device, self.timeout = torch, device, timeout
        self.cond = threading.Condition()
        self.turn = 0
        self.tasks: list = [None, None]
        self.results: list = [None, None]
        self.done = [True, True]
        self.slots: list = [None, None]
        self.kinds: list = [None, None]
        self.error: BaseException | None = None
        self.error_trace = ""
        self.collectives = 0
        self.observer = None  # observer(kind, [rank0, rank1], result) before write-back
        self.local = threading.local()
        self.threads = [
            threading.Thread(
                target=self._worker, args=(rank,), daemon=True, name=f"tp2-rank{rank}"
            )
            for rank in (0, 1)
        ]
        for thread in self.threads:
            thread.start()

    def current_rank(self) -> int:
        return getattr(self.local, "rank", -1)

    # -- scheduling
    def _wait_for(self, predicate) -> None:
        if not self.cond.wait_for(
            lambda: predicate() or self.error is not None, self.timeout
        ):
            self.error = self.error or RankFailure(
                "TP2 emulation timed out (collective mismatch?)"
            )
            self.cond.notify_all()
        if self.error is not None:
            raise RankFailure("the other rank failed") from self.error

    def _worker(self, rank: int) -> None:
        torch = self.torch
        self.local.rank = rank
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.tasks[rank] is not None)
                task = self.tasks[rank]
                if task == "exit":
                    return
                # Rank 1 starts only after rank 0 handed the baton over.
                try:
                    self._wait_for(lambda: self.turn == rank)
                except RankFailure:
                    self.tasks[rank] = None
                    self.done[rank] = True
                    self.cond.notify_all()
                    continue
            try:
                with torch.device(self.device), torch.inference_mode():
                    result = task()
            except BaseException as error:  # noqa: BLE001 - reported to the caller
                with self.cond:
                    # Keep the first genuine error; "the other rank failed" is secondary.
                    if self.error is None or (
                        isinstance(self.error, RankFailure)
                        and not isinstance(error, RankFailure)
                    ):
                        self.error = error
                        self.error_trace = traceback.format_exc()
                    self.tasks[rank] = None
                    self.done[rank] = True
                    self.cond.notify_all()
                continue
            with self.cond:
                self.results[rank] = result
                self.tasks[rank] = None
                self.done[rank] = True
                other = 1 - rank
                if self.kinds[other] is not None and self.error is None:
                    self.error = RankFailure(
                        f"rank {other} waits in a collective rank {rank} never ran"
                    )
                if rank == 0:
                    self.turn = 1
                self.cond.notify_all()

    def run(self, task0: Callable, task1: Callable) -> tuple:
        """Run ``task_r`` on rank r (rank 0 first); returns both results."""
        with self.cond:
            if self.error is not None:
                raise RankFailure("TP2 emulation is in a failed state") from self.error
            self.turn = 0
            self.results = [None, None]
            self.done = [False, False]
            self.kinds = [None, None]
            self.tasks = [task0, task1]
            self.cond.notify_all()
            finished = self.cond.wait_for(lambda: all(self.done), self.timeout * 2)
            if not finished:
                self.error = RankFailure("TP2 region timed out")
                self.cond.notify_all()
            if self.error is not None:
                error, trace = self.error, self.error_trace
                self.error, self.error_trace = None, ""
                self.cond.wait_for(lambda: all(self.done), 60)
                raise RankFailure(f"TP2 region failed:\n{trace}") from error
            return tuple(self.results)

    def close(self) -> None:
        with self.cond:
            self.tasks = ["exit", "exit"]
            self.cond.notify_all()
        for thread in self.threads:
            thread.join(timeout=10)

    # -- collectives (called from inside the rank tasks)
    def collective(self, kind: str, payload) -> None:
        rank = self.current_rank()
        if rank not in (0, 1):
            raise RankFailure("collective outside a rank task")
        with self.cond:
            self.slots[rank] = payload
            self.kinds[rank] = kind
            if rank == 0:
                self.turn = 1
                self.cond.notify_all()
                self._wait_for(lambda: self.kinds[0] is None)
            else:
                if self.kinds[0] != kind:
                    self.error = RankFailure(
                        f"collective mismatch: rank0 {self.kinds[0]} rank1 {kind}"
                    )
                    self.cond.notify_all()
                    raise self.error
                self._apply(kind)
                self.collectives += 1
                self.slots = [None, None]
                self.kinds = [None, None]
                self.turn = 0
                self.cond.notify_all()
                self._wait_for(lambda: self.turn == 1)

    def _apply(self, kind: str) -> None:
        torch = self.torch
        if kind == "all_reduce":
            a, b = self.slots
            result = reduce_pair(torch, a, b)
            if self.observer is not None:
                self.observer(kind, [a, b], result)
            a.copy_(result)
            b.copy_(result)
        elif kind == "all_gather":
            (list0, tensor0), (list1, tensor1) = self.slots
            for out in (list0, list1):
                if len(out) != 2:
                    raise RankFailure("all_gather list size differs")
                out[0].copy_(tensor0)
                out[1].copy_(tensor1)
        else:  # pragma: no cover - guarded by EmulatedDist
            raise RankFailure(f"unknown collective {kind}")


def install(official, world: RankWorld) -> None:
    """Point model.py's module globals at the emulated world."""
    official.dist = EmulatedDist(world)
    official.shared_attn = ThreadLocalSharedAttention()

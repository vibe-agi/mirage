"""Production V2 Turbo TP4 + DCP4 pipeline for Kimi K3.1 on four DGX Sparks."""

from __future__ import annotations

import hashlib
import struct
import time
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fetch import MANIFEST_SHA256
from pipeline import DRAFT, HIDDEN, VOCAB, Pipeline, Stage, remote_cmd
from worker_pipe import WorkerError, WorkerPipe

WORLD = 4
V2_CONTEXT = 1 << 20
V2_PREFILL_CHUNK = 4096
V2_LAYOUT = "v2-tp4-dcp4-bf16-1"


class V2Rank(Stage):
    def __init__(
        self, host, root, rank, capacity, slots, draft, container, prefix_cache
    ):
        self.first = self.end = rank
        self.rank = rank
        self.pos = 0
        self.last_meta = (0, 0, 0)
        geometry = f"{rank} {capacity} {slots} {int(draft)}"
        if container:
            args = (
                ["docker", "start", "-ai", container]
                if rank == 0
                else ["docker", "attach", container]
            )
        else:
            args = ["env", "CUDA_CACHE_DISABLE=1"]
            if prefix_cache:
                args.append(f"MIRAGE_K31_PREFIX_DIR={root}/prefix-cache-v2")
            args += [
                "./experiments/kimi_k31/k31_v2",
                f"tp4/rank{rank}",
                f"tp4_v2_col/rank{rank}",
                f"tp4_v2_exp/rank{rank}",
                *geometry.split(),
            ]
        self.pipe = WorkerPipe(
            remote_cmd(host, root, args), cwd=root if host == "-" else None
        )
        self.p = self.pipe.p
        if container:
            try:
                self.pipe.send((geometry + "\n").encode("ascii"), time.monotonic() + 25)
            except BaseException:
                self.close()
                raise

    def response(self, expect_count=0, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 300
        line = self.pipe.line(deadline)
        parts = line.split()
        if len(parts) < 3 or parts[0] != b"ok":
            raise WorkerError(f"unexpected V2 rank {self.rank} reply: {line!r}")
        self.pos = int(parts[1])
        count = int(parts[2])
        if expect_count is not None and count != expect_count:
            raise WorkerError(
                f"unexpected V2 rank {self.rank} payload count: {count} != {expect_count}"
            )
        if len(parts) >= 7:
            self.last_meta = (int(parts[4]), int(parts[5]), int(parts[6]))
        else:
            self.last_meta = (0, 0, 0)
        return self.pipe.read(count * 4, deadline) if count else b""

    def call(self, command, payload=b"", count=0, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 300
        self.pipe.send((command + "\n").encode("ascii") + payload, deadline)
        return self.response(expect_count=count, deadline=deadline)


class V2Pipeline(Pipeline):
    def __init__(
        self,
        hosts,
        root,
        capacity=V2_CONTEXT,
        snapshots=3,
        draft=True,
        containers=None,
        prefix_cache=False,
    ):
        root = Path(root)
        if len(hosts) != WORLD or not 1 <= capacity <= V2_CONTEXT or not 2 <= snapshots <= 4:
            raise ValueError(
                "expected four hosts, 1..1048576 positions and 2..4 snapshots"
            )
        self.capacity, self.slots, self.draft = capacity, snapshots, draft
        self.history = []
        self.checkpoints = {}
        self.roots = set()
        self.prefix_key = None
        self.direct = False
        self.disk_hits = self.disk_tokens = self.disk_writes = self.disk_failures = 0
        if prefix_cache:
            binary = hashlib.sha256(
                (root / "experiments/kimi_k31/k31_v2").read_bytes()
            ).digest()
            self.prefix_key = hashlib.sha256(
                b"K31-V2"
                + binary
                + V2_LAYOUT.encode("ascii")
                + MANIFEST_SHA256.encode("ascii")
                + bytes([int(draft)])
            )
        if containers and len(containers) != WORLD:
            raise ValueError("expected four V2 containers")
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in hosts]
        self.stages = []
        self.healthy = self.busy = False
        try:
            for i, host in enumerate(hosts):
                self.stages.append(
                    V2Rank(
                        host,
                        root,
                        i,
                        capacity,
                        snapshots,
                        draft,
                        containers[i] if containers else None,
                        prefix_cache,
                    )
                )
            self._connect_v2()
            self.healthy = True
        except BaseException:
            self.abort()
            self.close()
            raise

    def _connect_v2(self):
        deadline = time.monotonic() + 480
        # Dual V2 Turbo rings (decode_ring + bulk_ring): 2 rings x 3 rounds = 6 link exchanges.
        for _ring in range(2):
            for step in range(3):
                data = bytearray()
                for stage in self.stages:
                    header = stage.pipe.line(deadline).split()
                    if (
                        len(header) != 2
                        or header[0] != b"link"
                        or not header[1].isdigit()
                    ):
                        raise WorkerError(f"invalid V2 handshake on rank {stage.rank}")
                    size = int(header[1])
                    if size > 65536 or (size == 0) != (step == 2):
                        raise WorkerError(f"invalid V2 bootstrap size {size}")
                    data.extend(struct.pack("<I", size))
                    if size:
                        data.extend(stage.pipe.read(size, deadline))
                for stage in self.stages:
                    stage.pipe.send(data, deadline)
        for stage in self.stages:
            stage.response(expect_count=0, deadline=deadline)

    def _exec_all(self, fn):
        with self.transaction():
            futures = [
                worker.submit(fn, i, stage)
                for i, (worker, stage) in enumerate(zip(self.workers, self.stages))
            ]
            for fut in as_completed(futures):
                fut.result()
            return [fut.result() for fut in futures]

    def _disk(self, op, key):
        answers = self._exec_all(
            lambda _i, stage: stage.call(f"{op} {key}", count=1)
        )
        return all(raw == struct.pack("<i", 1) for raw in answers)

    def _run(self, ids, logits=True, images=None, verify=False):
        if verify:
            raise ValueError("V2Pipeline uses native U/A decode commands")
        pos = len(self.history)
        n = len(ids)
        if not 1 <= n <= V2_PREFILL_CHUNK or pos + n > self.capacity:
            raise ValueError("invalid V2 batch")
        tokens = []
        rows = bytearray()
        for t in ids:
            if isinstance(t, int):
                if not 0 <= t < VOCAB:
                    raise ValueError("invalid V2 token")
                tokens.append(t)
            else:
                if images is None:
                    raise ValueError("missing V2 image")
                row = images[t]
                if len(row) != HIDDEN * 4:
                    raise ValueError("invalid V2 visual row")
                tokens.append(-1)
                rows.extend(row)
        mode = "F" if logits else "P"
        payload = struct.pack(f"<{n}i", *tokens)
        answers = self._exec_all(
            lambda i, stage: stage.call(
                f"{mode} {pos} {n} {V2_PREFILL_CHUNK}",
                payload + rows if rows and i == 0 else payload,
                count=VOCAB if logits and i == 0 else 0,
            )
        )
        if any(stage.pos != pos + n for stage in self.stages):
            raise WorkerError("V2 ranks diverged")
        return [array("f", answers[0])] if logits else [array("f")]

    def _stream_text(self, prompt, point, progress, finish, marks=(), keys=None):
        for target in sorted({point, *marks}):
            while len(self.history) < target:
                start = len(self.history)
                end = min(target, start + V2_PREFILL_CHUNK)
                self.forward(prompt[start:end], False)
                if progress:
                    progress(end)
            if finish or target < point:
                self.save()
                if keys and target in keys:
                    if self._disk("W", keys[target]):
                        self.disk_writes += 1
                    else:
                        self.disk_failures += 1
        return self.forward(prompt[point : point + 1]) if finish else None

    def greedy_step(self, token):
        if not isinstance(token, int) or not 0 <= token < VOCAB:
            raise ValueError("invalid V2 token")
        if len(self.history) >= self.capacity:
            raise ValueError("V2 context limit exceeded")
        target_pos = len(self.history) + 1
        answers = self._exec_all(
            lambda _i, stage: stage.call(f"A {token} 1 -1", count=1)
        )
        if any(stage.pos != target_pos for stage in self.stages):
            raise WorkerError("V2 ranks diverged on greedy_step")
        chosen = struct.unpack("<i", answers[0])[0]
        if not 0 <= chosen < VOCAB:
            self.reset()
            raise FloatingPointError("invalid V2 target token")
        self.history.append(token)
        return chosen

    def verify(self, anchor, steps, stop_ids):
        if (
            not self.draft
            or steps < 2
            or len(self.history) + DRAFT + 1 > self.capacity
        ):
            return [self.greedy_step(anchor)], 0, 0
        if not isinstance(anchor, int) or not 0 <= anchor < VOCAB:
            raise ValueError("invalid V2 anchor token")
        stops = [int(s) for s in sorted(stop_ids)] if stop_ids else []
        s0 = stops[0] if len(stops) >= 1 else -1
        s1 = stops[1] if len(stops) >= 2 else -1
        max_emit = min(int(steps), DRAFT + 1)
        old_pos = len(self.history)
        answers = self._exec_all(
            lambda _i, stage: stage.call(
                f"U {anchor} {max_emit} {s0} {s1}", count=None
            )
        )
        raw0 = answers[0]
        count = len(raw0) // 4
        if not 1 <= count <= max_emit or len(raw0) != count * 4:
            raise WorkerError(f"invalid V2 verify output length: {len(raw0)}")
        out = list(struct.unpack(f"<{count}i", raw0))
        if not all(0 <= t < VOCAB for t in out):
            self.reset()
            raise FloatingPointError("invalid V2 verify target token")
        if any(stage.pos != old_pos + count for stage in self.stages):
            raise WorkerError("V2 ranks diverged on verify")
        _rounds, proposed, accepted = self.stages[0].last_meta
        self.history.extend([anchor, *out[:-1]])
        return out, accepted, proposed

"""Experimental Kimi TP4 + EP4 on the four-Spark RoCE ring."""

from __future__ import annotations

import hashlib
import struct
import time
from array import array
from concurrent.futures import ThreadPoolExecutor

from fetch import MANIFEST_SHA256
from pipeline import DRAFT, HIDDEN, VOCAB, Pipeline, Stage, remote_cmd
from tp_pack import LAYOUT, WORLD
from worker_pipe import WorkerError, WorkerPipe


class Rank(Stage):
    def __init__(
        self, host, root, rank, capacity, slots, draft, container, prefix_cache
    ):
        self.first = self.end = rank
        self.pos = 0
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
                args.append(f"MIRAGE_K31_PREFIX_DIR={root}/prefix-cache-tp4")
            args += [
                "./experiments/kimi_k31/k31_tp",
                f"tp4/rank{rank}",
                "raw",
                *geometry.split(),
            ]
        self.pipe = WorkerPipe(
            remote_cmd(host, root, args), cwd=root if host == "-" else None
        )
        self.p = self.pipe.p
        if container:
            try:
                self.pipe.send((geometry + "\n").encode(), time.monotonic() + 25)
            except BaseException:
                self.close()
                raise


class TensorParallel(Pipeline):
    def __init__(
        self,
        hosts,
        root,
        capacity=32768,
        snapshots=3,
        draft=True,
        containers=None,
        prefix_cache=False,
    ):
        if len(hosts) != WORLD or not 1 <= capacity <= 65536 or not 2 <= snapshots <= 4:
            raise ValueError(
                "expected four hosts, 1..65536 positions and 2..4 snapshots"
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
                (root / "experiments/kimi_k31/k31_tp").read_bytes()
            ).digest()
            self.prefix_key = hashlib.sha256(
                b"K31-TP4"
                + binary
                + LAYOUT.encode()
                + MANIFEST_SHA256.encode()
                + bytes([draft])
            )
        if containers and len(containers) != WORLD:
            raise ValueError("expected four TP containers")
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in hosts]
        self.stages = []
        self.healthy = self.busy = False
        try:
            for i, host in enumerate(hosts):
                self.stages.append(
                    Rank(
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
            self._connect_tp()
            self.healthy = True
        except BaseException:
            self.abort()
            self.close()
            raise

    def _connect_tp(self):
        deadline = time.monotonic() + 360
        for i in range(3):
            data = bytearray()
            for stage in self.stages:
                header = stage.pipe.line(deadline).split()
                if len(header) != 2 or header[0] != b"link" or not header[1].isdigit():
                    raise WorkerError("invalid TP4 handshake")
                size = int(header[1])
                if size > 65536 or (size == 0) != (i == 2):
                    raise WorkerError("invalid TP4 bootstrap size")
                data.extend(struct.pack("<I", size))
                data.extend(stage.pipe.read(size, deadline))
            for stage in self.stages:
                stage.pipe.send(data, deadline)
        for stage in self.stages:
            stage.response(deadline=deadline)

    def _run(self, ids, logits=True, images=None, verify=False):
        pos = len(self.history)
        n = len(ids)
        if not 1 <= n <= (DRAFT + 1 if verify else 512) or pos + n > self.capacity:
            raise ValueError("invalid TP4 batch")
        tokens = []
        rows = bytearray()
        for t in ids:
            if isinstance(t, int):
                if not 0 <= t < VOCAB:
                    raise ValueError("invalid TP4 token")
                tokens.append(t)
            else:
                if verify or images is None:
                    raise ValueError("missing TP4 image")
                row = images[t]
                if len(row) != HIDDEN * 4:
                    raise ValueError("invalid TP4 visual row")
                tokens.append(-1)
                rows.extend(row)
        mode = "V" if verify else "G" if logits else "P"
        count = n if verify else VOCAB if logits else 0
        payload = struct.pack(f"<{n}i", *tokens)
        with self.transaction():
            jobs = [
                worker.submit(
                    stage.call,
                    f"{mode} {pos} {n}",
                    payload + rows if rows and i == WORLD - 1 else payload,
                    count if i == WORLD - 1 else 0,
                )
                for i, (worker, stage) in enumerate(zip(self.workers, self.stages))
            ]
            answers = [job.result() for job in jobs]
            if any(stage.pos != pos + n for stage in self.stages):
                raise WorkerError("TP4 ranks diverged")
            values = array("f", answers[-1])
            return [array("f", [v]) for v in values] if verify else [values]

    def _stream_text(self, prompt, point, progress, finish, marks=(), keys=None):
        for target in sorted({point, *marks}):
            while len(self.history) < target:
                start = len(self.history)
                end = min(target, start + 512)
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

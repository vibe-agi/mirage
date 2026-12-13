"""Drive the resident CUDA workers in model order over local or SSH pipes."""

from __future__ import annotations

import math
import shlex
import struct
import time
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from worker_pipe import WorkerError, WorkerPipe

HIDDEN = 7168
VOCAB = 163840
LAYERS = 93
TAPS = (8, 24, 52, 68, 84, 92)
DRAFT = 4
CUTS = (0, 24, 48, 72, LAYERS)


def frame_width(layer, draft=False):
    return (
        1 + (layer + 11) // 12 + (sum(i < layer for i in TAPS) if draft else 0)
    ) * HIDDEN


def greedy(logits):
    best = max(logits)
    if not math.isfinite(best) or not all(map(math.isfinite, logits)):
        raise FloatingPointError("non-finite target logits")
    return logits.index(best)


def remote_cmd(host, directory, cmd):
    if host == "-":
        return cmd
    known = Path(directory) / "stage_hosts"
    keys = ["-oUserKnownHostsFile=" + str(known)] if known.is_file() else []
    return [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=10",
        "-oServerAliveCountMax=3",
        "-oStrictHostKeyChecking=yes",
        *keys,
        "--",
        host,
        f"cd {shlex.quote(str(directory))} && exec {shlex.join(cmd)}",
    ]


class Stage:
    def __init__(
        self,
        host,
        directory,
        first,
        end,
        capacity,
        snapshots,
        head,
        draft=False,
        container=None,
    ):
        self.draft = draft
        self.first, self.end, self.pos = first, end, 0
        cmd = [
            "./experiments/kimi_k31/k31_stage",
            "raw",
            str(first),
            str(end),
            str(capacity),
            str(snapshots),
            str(int(head)),
            str(int(draft)),
        ]
        remote = host != "-"
        if container:
            init = " ".join(cmd[2:]) + "\n"
            cmd = (
                ["docker", "start", "-ai", container]
                if first == 0
                else ["docker", "attach", container]
            )
        cmd = remote_cmd(host, directory, cmd)
        self.pipe = WorkerPipe(cmd, cwd=None if remote else directory)
        self.p = self.pipe.p
        if container:
            try:
                self.pipe.send(init.encode("ascii"), time.monotonic() + 25)
            except BaseException:
                self.close()
                raise

    def response(self, count=0, deadline=None):
        if deadline is None:
            deadline = time.monotonic() + 300
        line = self.pipe.line(deadline).split()
        if (
            len(line) != 3
            or line[0] != b"ok"
            or not line[1].isdigit()
            or line[2] != str(count).encode()
        ):
            raise WorkerError(
                f"stage {self.first}..{self.end} protocol error, header={line!r}"
            )
        self.pos = int(line[1])
        return self.pipe.read(count * 4, deadline)

    def call(self, cmd, payload=b"", count=0):
        deadline = time.monotonic() + 90
        self.pipe.send((cmd + "\n").encode("ascii"), deadline)
        if payload:
            self.pipe.send(payload, deadline)
        return self.response(count, deadline)

    def embed(self, ids):
        return self.call(
            f"E {len(ids)}", struct.pack(f"<{len(ids)}i", *ids), HIDDEN * len(ids)
        )

    def propose(self, anchor):
        raw = self.call(f"D {anchor}", count=DRAFT)
        ids = array("f", raw)
        if not all(0 <= i < VOCAB and i.is_integer() for i in ids):
            raise RuntimeError("invalid draft token")
        return list(map(int, ids))

    def forward(self, data, n, pos, mode):
        if len(data) != frame_width(self.first, self.draft) * n * 4:
            raise ValueError("input activation size mismatch")
        size = {"F": frame_width(self.end, self.draft) * n, "G": VOCAB, "P": 0}[mode]
        out = self.call(f"{mode} {pos} {n}", data, size)
        if self.pos != pos + n:
            raise RuntimeError("stage position diverged")
        return out

    def abort(self):
        self.pipe.abort()

    def close(self):
        self.pipe.close()


class Pipeline:
    """Single active conversation. KDA can roll back only to an actual checkpoint."""

    def __init__(
        self,
        hosts,
        directory,
        capacity=1 << 20,
        snapshots=4,
        draft=False,
        containers=None,
    ):
        if len(hosts) != 4 or not 1 <= capacity <= 1 << 20 or not 2 <= snapshots <= 16:
            raise ValueError("expected four ranks, valid context and 2..16 snapshots")
        self.draft = draft
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in hosts]
        self.capacity = capacity
        self.slots = snapshots
        self.checkpoints = {}
        self.history = []
        self.stages = []
        self.healthy = False
        self.busy = False
        try:
            for i, host in enumerate(hosts):
                self.stages.append(
                    Stage(
                        host,
                        directory,
                        CUTS[i],
                        CUTS[i + 1],
                        capacity,
                        snapshots + (DRAFT if draft else 0),
                        i == 3,
                        draft,
                        containers[i] if containers else None,
                    )
                )
            for stage in self.stages:
                stage.response()
            self.healthy = True
        except BaseException:
            self.close()
            raise

    def abort(self):
        self.healthy = False
        for stage in self.stages:
            stage.abort()
        for worker in self.workers:
            worker.shutdown(wait=False, cancel_futures=True)

    def close(self):
        # Terminate subprocesses first. EOF releases any thread in pipe I/O.
        if self.busy or not self.healthy:
            self.abort()
        self.healthy = False
        for stage in self.stages:
            stage.close()
        for worker in self.workers:
            worker.shutdown(wait=True, cancel_futures=True)

    @contextmanager
    def transaction(self):
        if not self.healthy:
            raise WorkerError("pipeline unavailable")
        self.busy = True
        try:
            yield
        except Exception as exc:
            self.abort()
            for worker in self.workers:
                worker.shutdown(wait=True, cancel_futures=True)
            raise WorkerError(f"pipeline interrupted: {exc}") from exc
        finally:
            self.busy = False

    def all(self, cmd, pos):
        with self.transaction():
            tasks = [w.submit(s.call, cmd) for w, s in zip(self.workers, self.stages)]
            for stage, task in zip(self.stages, tasks):
                task.result()
                if stage.pos != pos:
                    raise WorkerError("inconsistent checkpoint position")

    def reset(self):
        self.all("R", 0)
        self.history.clear()
        self.checkpoints.clear()

    def restore(self, limit):
        if len(self.history) <= limit:
            return len(self.history)
        pos = max((n for n in self.checkpoints if n <= limit), default=0)
        self.all(f"L {self.checkpoints[pos]}" if pos else "R", pos)
        del self.history[pos:]
        self.checkpoints = {k: v for k, v in self.checkpoints.items() if k <= pos}
        return pos

    def save(self):
        pos = len(self.history)
        if not pos or pos in self.checkpoints:
            return
        if len(self.checkpoints) == self.slots:
            # Retain the first shared boundary and the latest checkpoints.
            del self.checkpoints[sorted(self.checkpoints)[1]]
        used = set(self.checkpoints.values())
        slot = next(i for i in range(self.slots) if i not in used)
        self.all(f"S {slot}", pos)
        self.checkpoints[pos] = slot

    def _run(self, ids, logits=True, images=None, verify=False):
        n = len(ids)
        pos = len(self.history)
        if not 1 <= n <= 256 or pos + n > self.capacity:
            raise ValueError("context or batch limit exceeded")
        text_ids = [i if isinstance(i, int) else 0 for i in ids]
        with self.transaction():
            data = self.stages[-1].embed(text_ids)
        if images:
            data = bytearray(data)
            for j, tok in enumerate(ids):
                if not isinstance(tok, int):
                    row = images[tok]
                    if len(row) != HIDDEN * 4:
                        raise ValueError("wrong image row width")
                    data[j * HIDDEN * 4 : (j + 1) * HIDDEN * 4] = row
        if not images and len(text_ids) != sum(isinstance(t, int) for t in ids):
            raise ValueError("image embeddings missing")

        # A single ordered queue per device. Each row can advance as soon as its
        # previous partition is ready, without reordering KDA or sharing a pipe.
        stride = 4 if not verify and n >= 16 else 1

        def run_row(stage, previous, row):
            count = min(n - row, stride)
            mode = (
                "F"
                if stage.end < LAYERS
                else ("G" if verify or (logits and row + count == n) else "P")
            )
            buf = (
                previous.result()
                if previous is not None
                else data[row * HIDDEN * 4 : (row + count) * HIDDEN * 4]
            )
            value = stage.forward(buf, count, pos + row, mode)
            if verify and row + 1 < n:
                stage.call(f"S {self.slots + row}")
            return value

        with self.transaction():
            results = []
            for row in range(0, n, stride):
                prev = None
                for worker, stage in zip(self.workers, self.stages):
                    prev = worker.submit(run_row, stage, prev, row)
                results.append(prev)
            return [array("f", v.result()) for v in results]

    def forward(self, ids, logits=True, images=None):
        out = self._run(ids, logits, images)
        self.history.extend(ids)
        return out[-1]

    def verify(self, anchor, steps, stop_ids):
        # The input anchor has already been emitted. A rejected row and all its
        # successors are discarded, including their recurrent and draft states.
        if not self.draft or steps < 2 or len(self.history) + DRAFT + 1 > self.capacity:
            return [greedy(self.forward([anchor]))], 0, 0
        with self.transaction():
            guesses = self.stages[-1].propose(anchor)[: steps - 1]
        inputs = [anchor, *guesses]
        rows = self._run(inputs, verify=True)
        out = []
        matched = 0
        for j, row in enumerate(rows):
            try:
                tok = greedy(row)
            except FloatingPointError:
                self.reset()
                raise
            out.append(tok)
            if j == len(guesses) or tok != guesses[j]:
                break
            matched += 1
            if tok in stop_ids:
                break
        count = len(out)
        if count < len(inputs):
            self.all(f"L {self.slots + count - 1}", len(self.history) + count)
        self.history.extend(inputs[:count])
        return out, matched, len(guesses)

    def prefill(self, prompt, marks=(), images=None, progress=None):
        if not prompt or len(prompt) > self.capacity:
            raise ValueError("invalid prompt length")
        common = 0
        for old, new in zip(self.history, prompt):
            if old != new:
                break
            common += 1
        end = len(prompt)
        keep = self.restore(min(common, end - 1))
        for point in sorted({end - 1, end, *marks}):
            if not keep < point <= end:
                continue
            while len(self.history) < point:
                pos = len(self.history)
                # Longer windows reduce pipeline drain bubbles on tool prompts.
                stop = min(point, pos + 128)
                logits = self.forward(prompt[pos:stop], stop == end, images)
                if progress is not None:
                    progress(keep, stop, end)
            if point < end:
                self.save()
        return keep, logits

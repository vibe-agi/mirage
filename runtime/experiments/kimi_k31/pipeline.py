"""Drive the resident CUDA workers in model order over local or SSH pipes."""

from __future__ import annotations

import hashlib
import math
import os
import shlex
import struct
import time
from array import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from worker_pipe import WorkerError, WorkerPipe
from native_serve.deploy_utils import remote_cmd

TENSOR_PREFILL = os.environ.get("MIRAGE_K31_TENSOR") == "1"
ROCE_PREFILL = TENSOR_PREFILL and os.environ.get("MIRAGE_K31_ROCE") == "1"
STAGE_BINARY = (
    "k31_stage_roce"
    if ROCE_PREFILL
    else "k31_stage_tensor"
    if TENSOR_PREFILL
    else "k31_stage"
)
HIDDEN = 7168
VOCAB = 163840
LAYERS = 93
TAPS = (8, 24, 52, 68, 84, 92)
DRAFT = 4
DRAFT_WINDOW = 1024
PREFILL_BATCH = 4
LONG_BATCH = 32
BULK_BATCH = 512
DIRECT_BATCH = 1024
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
            f"./experiments/kimi_k31/{STAGE_BINARY}",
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
        capture = self.draft and mode.isupper()
        incoming = frame_width(self.first, capture) * n * 4
        if self.first and mode.upper() == "T":
            incoming = 0
        if len(data) != incoming:
            raise ValueError("input activation size mismatch")
        size = {
            "F": frame_width(self.end, capture) * n,
            "G": VOCAB,
            "V": 1,
            "P": 0,
            "T": 0,
        }[mode.upper()]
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
        prefix_cache=False,
    ):
        if len(hosts) != 4 or not 1 <= capacity <= 1 << 20 or not 2 <= snapshots <= 16:
            raise ValueError("expected four ranks, valid context and 2..16 snapshots")
        self.draft = draft
        self.workers = [ThreadPoolExecutor(max_workers=1) for _ in hosts]
        self.direct = ROCE_PREFILL and capacity == 1 << 20
        self.capacity = capacity
        self.slots = snapshots
        self.checkpoints = {}
        self.roots = set()
        self.prefix_key = None
        self.disk_hits = self.disk_tokens = self.disk_writes = self.disk_failures = 0
        if prefix_cache:
            from fetch import MANIFEST_SHA256

            binary = Path(directory) / "experiments/kimi_k31" / STAGE_BINARY
            identity = hashlib.sha256(binary.read_bytes()).digest()
            self.prefix_key = hashlib.sha256(
                b"K31-P1" + identity + MANIFEST_SHA256.encode("ascii") + bytes([draft])
            )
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
            if self.direct:
                self._connect()
            self.healthy = True
        except BaseException:
            self.close()
            raise

    def _connect(self):
        deadline = time.monotonic() + 30
        for rank, stage in enumerate(self.stages):
            stage.pipe.send(f"N {rank}\n".encode("ascii"), deadline)
        # First exchange the active RoCE addresses, then the RC endpoints.
        for _ in range(2):
            frames = bytearray()
            for stage in self.stages:
                fields = stage.pipe.line(deadline).split()
                if (
                    len(fields) != 2
                    or fields[0] != b"link"
                    or not fields[1].isdigit()
                    or not 1 <= int(fields[1]) <= 65536
                ):
                    raise WorkerError("invalid RoCE setup response")
                n = int(fields[1])
                frames.extend(struct.pack("<I", n))
                frames.extend(stage.pipe.read(n, deadline))
            for stage in self.stages:
                stage.pipe.send(frames, deadline)
        for stage in self.stages:
            stage.response(deadline=deadline)

    def abort(self):
        self.healthy = False
        for stage in self.stages:
            stage.abort()
        for worker in self.workers:
            worker.shutdown(wait=False, cancel_futures=True)

    def close(self):
        # Terminate subprocesses before joining worker threads so EOF releases
        # any blocked pipe I/O, and only close Python pipe FDs after threads exit.
        if self.busy or not self.healthy:
            self.abort()
        self.healthy = False
        for worker in self.workers:
            worker.shutdown(wait=True, cancel_futures=True)
        for stage in self.stages:
            stage.close()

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

    def _reserve_slot(self):
        if len(self.checkpoints) == self.slots:
            # Leave space for the generation prompt tip and the completed reply.
            victim = min(k for k in self.checkpoints if k not in self.roots)
            del self.checkpoints[victim]
        used = set(self.checkpoints.values())
        return next(i for i in range(self.slots) if i not in used)

    def save(self):
        pos = len(self.history)
        if not pos or pos in self.checkpoints:
            return
        slot = self._reserve_slot()
        self.all(f"S {slot}", pos)
        self.checkpoints[pos] = slot

    def _submit(
        self, buf, pos, count, logits, *, snap=None, skip_draft=False, compact=False
    ):
        # One FIFO per rank preserves KDA order while other ranks run earlier rows.
        direct = self.direct and not logits and count >= 64 and pos + count <= 65536

        def run(stage, previous):
            if direct:
                # Post receives before waiting on the producer. Each rank's
                # FIFO still owns every forward and checkpoint in order.
                result = stage.forward(
                    buf if previous is None else b"",
                    count,
                    pos,
                    "t" if skip_draft else "T",
                )
                if previous is not None:
                    previous.result()
                return result
            mode = (
                "F"
                if stage.end < LAYERS
                else ("V" if compact else "G" if logits else "P")
            )
            data = previous.result() if previous is not None else buf
            out = stage.forward(data, count, pos, mode.lower() if skip_draft else mode)
            if snap is not None:
                stage.call(f"S {snap}")
            return out

        prev = None
        for worker, stage in zip(self.workers, self.stages):
            prev = worker.submit(run, stage, prev)
        return prev

    def _run(self, ids, logits=True, images=None, verify=False):
        n = len(ids)
        pos = len(self.history)
        if not 1 <= n <= 256 or pos + n > self.capacity:
            raise ValueError("context or batch limit exceeded")
        text = [i if isinstance(i, int) else 0 for i in ids]
        with self.transaction():
            data = self.stages[-1].embed(text)
        if not all(isinstance(t, int) for t in ids):
            if not images:
                raise ValueError("image embeddings missing")
            data = bytearray(data)
            for j, t in enumerate(ids):
                if isinstance(t, int):
                    continue
                row = images[t]
                if len(row) != HIDDEN * 4:
                    raise ValueError("wrong image row width")
                data[j * HIDDEN * 4 : (j + 1) * HIDDEN * 4] = row
        stride = PREFILL_BATCH if not verify and n >= 16 else 1
        with self.transaction():
            results = []
            for row in range(0, n, stride):
                count = min(n - row, stride)
                buf = data[row * HIDDEN * 4 : (row + count) * HIDDEN * 4]
                snap = self.slots + row if verify and row + 1 < n else None
                results.append(
                    self._submit(
                        buf,
                        pos + row,
                        count,
                        verify or (logits and row + count == n),
                        snap=snap,
                        compact=verify,
                    )
                )
            return [array("f", f.result()) for f in results]

    def _stream_text(self, prompt, point, progress, finish, marks=(), keys=None):
        """Stream across checkpoints. Only the owning FIFO touches a rank's state."""
        start = len(self.history)
        n = point - start
        stride = LONG_BATCH if n >= 384 else (PREFILL_BATCH if n >= 16 else 1)
        if n >= 1024 and point <= 65536:
            if self.direct:
                # Balance the three extra stages needed to fill/drain the
                # pipeline against the fixed cost of loading each layer.
                # Round to complete 128-row tiles so small suffixes do not
                # repeatedly pay for padding (e.g. 160 -> 256 rows).
                tiles = round(math.sqrt(n / 128))
                stride = min(DIRECT_BATCH, 128 * tiles)
            else:
                stride = min(BULK_BATCH, max(128, n // 12 // 32 * 32))
        blocksize = max(stride, 128)
        pending_saves = {}

        def save_here(stage, slot, boundary, key):
            if stage.pos != boundary:
                raise WorkerError("prefill checkpoint position diverged")
            stage.call(f"S {slot}")
            return key is None or stage.call("W " + key, count=1) == struct.pack(
                "<f", 1
            )

        def checkpoint(pos):
            slot = self._reserve_slot()
            self.checkpoints[pos] = slot
            key = keys.get(pos) if keys else None
            pending_saves[pos] = [
                w.submit(save_here, s, slot, pos, key)
                for w, s in zip(self.workers, self.stages)
            ]

        logits = None
        queue = deque()
        pending_error = None
        completed = start

        def consume():
            nonlocal pending_error, completed, logits
            end, f = queue.popleft()
            out = f.result()
            if end in pending_saves:
                saved = [job.result() for job in pending_saves.pop(end)]
                if keys and end in keys:
                    if all(saved):
                        self.disk_writes += 1
                    else:
                        self.disk_failures += 1
            if end > point:
                logits = array("f", out)
            self.history.extend(prompt[len(self.history) : end])
            if (
                progress
                and pending_error is None
                and (end - completed >= 32 or end == point)
            ):
                completed = end
                try:
                    progress(end)
                except OSError as exc:
                    # Drain the submitted rows before propagating client cancellation.
                    pending_error = exc

        # Embeddings share the final worker with the draft and head. Queue
        # them on its FIFO, never read that pipe from a second thread.
        with self.transaction():

            def regions():
                first = start
                for target in sorted({point, *marks}):
                    while first < target:
                        stop = min(target, first + blocksize)
                        if self.direct and blocksize >= 256 and 0 < target - stop < 64:
                            # Keep the last chunk on the bulk path without
                            # crossing the next checkpoint or its draft window.
                            stop -= 128
                        yield first, stop, target
                        first = stop

            blocks = regions()
            ahead = deque()

            def prefetch():
                section = next(blocks, None)
                if section is not None:
                    first, stop, _ = section
                    if finish and stop == point:
                        stop += 1
                    job = self.workers[-1].submit(
                        self.stages[-1].embed, prompt[first:stop]
                    )
                    ahead.append((section, job))

            for _ in range(5 if stride > 32 else 2):
                prefetch()
            while ahead:
                (block, stop, target), job = ahead.popleft()
                data = memoryview(job.result())
                prefetch()
                pos = block
                while pos < stop:
                    count = min(stride, stop - pos)
                    if count >= 64 and not self.direct:
                        count -= count % 32
                    offset = (pos - block) * HIDDEN * 4
                    buf = data[offset : offset + count * HIDDEN * 4]
                    # The draft only sees the last 1024 positions. A checkpoint
                    # must always have a complete window, even on very long prompts.
                    skip = self.draft and pos + count <= target - DRAFT_WINDOW
                    task = self._submit(buf, pos, count, False, skip_draft=skip)
                    queue.append((pos + count, task))
                    # Finish the forward before saving locally; the next rank
                    # can start using this result without waiting for NVMe.
                    if pos + count == target and (finish or target < point):
                        checkpoint(target)
                    if finish and pos + count == point:
                        last = data[(point - block) * HIDDEN * 4 :]
                        queue.append((point + 1, self._submit(last, point, 1, True)))
                    pos += count
                    if len(queue) >= (5 if stride > 32 else 8):
                        consume()
                    if pending_error is not None:
                        break
                if pending_error is not None:
                    for _, waiting in ahead:
                        waiting.result()
                    break
            while queue:
                consume()
        if pending_error is not None:
            # A discarded draft window is never made available for generation.
            if (
                len(self.history) < point
                and self.draft
                and point - start > DRAFT_WINDOW
            ):
                self.restore(
                    max(
                        [start]
                        + [p for p in self.checkpoints if p <= len(self.history)]
                    )
                )
            raise pending_error
        return logits

    def forward(self, ids, logits=True, images=None):
        out = self._run(ids, logits, images)
        self.history.extend(ids)
        return out[-1]

    def _targets(self, inputs):
        rows = self._run(inputs, verify=True)
        if not all(
            len(r) == 1 and r[0].is_integer() and 0 <= r[0] < VOCAB for r in rows
        ):
            self.reset()
            raise FloatingPointError("invalid target logits")
        return [int(r[0]) for r in rows]

    def greedy_step(self, token):
        chosen = self._targets([token])[0]
        self.history.append(token)
        return chosen

    def verify(self, anchor, steps, stop_ids):
        # The input anchor has already been emitted. A rejected row and all its
        # successors are discarded, including their recurrent and draft states.
        if not self.draft or steps < 2 or len(self.history) + DRAFT + 1 > self.capacity:
            return [self.greedy_step(anchor)], 0, 0
        with self.transaction():
            guesses = self.stages[-1].propose(anchor)[: steps - 1]
        inputs = [anchor, *guesses]
        rows = self._targets(inputs)
        out = []
        matched = 0
        for j, tok in enumerate(rows):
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

    def _prefix_keys(self, prompt, boundaries):
        if self.prefix_key is None:
            return {}
        keys = {}
        for slot, point in enumerate(boundaries[:2]):
            if point < 1024 or point > 32768:
                continue
            tokens = prompt[:point]
            if not all(isinstance(v, int) for v in tokens):
                continue
            sha = self.prefix_key.copy()
            sha.update(struct.pack(f"<{point}I", *tokens))
            keys[point] = f"{slot} {point} {sha.hexdigest()}"
        return keys

    def _disk(self, op, key):
        with self.transaction():
            jobs = [
                w.submit(s.call, f"{op} {key}", count=1)
                for w, s in zip(self.workers, self.stages)
            ]
            ok = [job.result() == struct.pack("<f", 1) for job in jobs]
            return all(ok)

    def _resume(self, prompt, keys, keep):
        for point, key in sorted(keys.items(), reverse=True):
            if point <= keep:
                break
            if not self._disk("H", key):
                continue
            if not self._disk("I", key) or not all(s.pos == point for s in self.stages):
                # A failed read can have overwritten part or all of a prefix.
                self.reset()
                self.disk_failures += 1
                keep = 0
                continue
            self.history = prompt[:point]
            self.checkpoints.clear()
            self.save()
            self.disk_hits += 1
            self.disk_tokens += point
            return point
        return keep

    def _restore_prompt(self, prompt, limit):
        return self.restore(limit)

    def prefill(self, prompt, marks=(), images=None, progress=None, *, ephemeral_mark=None):
        if not prompt or len(prompt) > self.capacity:
            raise ValueError("invalid prompt length")
        common = 0
        for old, new in zip(self.history, prompt):
            if old != new:
                break
            common += 1
        end = len(prompt)
        keep = self._restore_prompt(prompt, min(common, end - 1))
        root_boundaries = sorted({p for p in marks if 0 < p < end})
        eph = (
            ephemeral_mark
            if (isinstance(ephemeral_mark, int) and not isinstance(ephemeral_mark, bool) and 0 < ephemeral_mark < end - 1)
            else None
        )
        boundaries = sorted({*root_boundaries, eph}) if eph is not None else root_boundaries
        self.roots = set(root_boundaries[: max(0, self.slots - 2)])
        if eph is not None:
            self.roots.add(eph)
        keys = self._prefix_keys(prompt, root_boundaries)
        keep = self._resume(prompt, keys, keep)

        def report(pos):
            if progress:
                progress(keep, pos, end)

        if end - keep >= 1024 and all(
            isinstance(prompt[j], int) for j in range(keep, end)
        ):
            marks = [p for p in boundaries if keep < p < end - 1]
            return keep, self._stream_text(prompt, end - 1, report, True, marks, keys)
        for point in sorted({end - 1, end, *boundaries}):
            if not keep < point <= end:
                continue
            start = len(self.history)
            finish = (
                point == end - 1 and point not in keys and isinstance(prompt[-1], int)
            )
            if (
                point < end
                and (finish or point - start >= 16)
                and all(isinstance(prompt[j], int) for j in range(start, point))
            ):
                result = self._stream_text(prompt, point, report, finish)
                if finish:
                    return keep, result
            while len(self.history) < point:
                pos = len(self.history)
                stop = min(point, pos + 128)
                logits = self.forward(prompt[pos:stop], stop == end, images)
                report(stop)
            if point < end:
                self.save()
                if point in keys:
                    if self._disk("W", keys[point]):
                        self.disk_writes += 1
                    else:
                        self.disk_failures += 1
        return keep, logits

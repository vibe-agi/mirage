"""Drive the resident CUDA workers in model order over local or SSH pipes."""

from __future__ import annotations

import shlex
import struct
import subprocess
from array import array

HIDDEN = 7168
VOCAB = 163840
LAYERS = 93
CUTS = (0, 23, 47, 71, LAYERS)


def frame_width(layer):
    return (1 + (layer + 11) // 12) * HIDDEN


class Stage:
    def __init__(self, host, directory, first, end, capacity, snapshots, head):
        self.first, self.end, self.pos = first, end, 0
        cmd = [
            "./experiments/kimi_k31/k31_stage",
            "raw",
            str(first),
            str(end),
            str(capacity),
            str(snapshots),
            str(int(head)),
        ]
        remote = host != "-"
        if remote:
            cmd = [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oConnectTimeout=10",
                "--",
                host,
                f"cd {shlex.quote(str(directory))} && exec {shlex.join(cmd)}",
            ]
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=None if remote else directory,
        )

    def response(self, count=0):
        line = self.p.stdout.readline().split()
        if len(line) != 3 or line[0] != b"ok" or int(line[2]) != count:
            raise RuntimeError(
                f"stage {self.first}..{self.end} protocol error, header={line!r}"
            )
        self.pos = int(line[1])
        data = self.p.stdout.read(count * 4)
        if len(data) != count * 4:
            raise EOFError(f"stage {self.first} failed during transfer")
        return data

    def call(self, cmd, payload=b"", count=0):
        self.p.stdin.write((cmd + "\n").encode("ascii"))
        if payload:
            self.p.stdin.write(payload)
        self.p.stdin.flush()
        return self.response(count)

    def embed(self, ids):
        return self.call(
            f"E {len(ids)}", struct.pack(f"<{len(ids)}i", *ids), HIDDEN * len(ids)
        )

    def forward(self, data, n, pos, mode):
        if len(data) != frame_width(self.first) * n * 4:
            raise ValueError("input activation size mismatch")
        size = {"F": frame_width(self.end) * n, "G": VOCAB, "P": 0}[mode]
        out = self.call(f"{mode} {pos} {n}", data, size)
        if self.pos != pos + n:
            raise RuntimeError("stage position diverged")
        return out

    def close(self):
        if self.p.poll() is None:
            try:
                self.p.stdin.write(b"Q\n")
                self.p.stdin.close()
                self.p.wait(timeout=15)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()
        self.p.stdout.close()


class Pipeline:
    """Single active conversation. KDA can roll back only to an actual checkpoint."""

    def __init__(self, hosts, directory, capacity=1 << 20, snapshots=4):
        if len(hosts) != 4 or not 1 <= capacity <= 1 << 20 or not 2 <= snapshots <= 16:
            raise ValueError("expected four ranks, valid context and 2..16 snapshots")
        self.capacity = capacity
        self.slots = snapshots
        self.checkpoints = {}
        self.history = []
        self.stages = []
        self.healthy = False
        try:
            for i, host in enumerate(hosts):
                self.stages.append(
                    Stage(
                        host,
                        directory,
                        CUTS[i],
                        CUTS[i + 1],
                        capacity,
                        snapshots,
                        i == 3,
                    )
                )
            for stage in self.stages:
                stage.response()
            self.healthy = True
        except BaseException:
            self.close()
            raise

    def close(self):
        self.healthy = False
        for stage in self.stages:
            stage.close()

    def all(self, cmd, pos):
        for stage in self.stages:
            stage.call(cmd)
            if stage.pos != pos:
                raise RuntimeError("inconsistent checkpoint position")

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

    def forward(self, ids, logits=True, images=None):
        n = len(ids)
        pos = len(self.history)
        if not 1 <= n <= 256 or pos + n > self.capacity:
            raise ValueError("context or batch limit exceeded")
        text_ids = [i if isinstance(i, int) else 0 for i in ids]
        data = self.stages[-1].embed(text_ids)
        if images:
            data = bytearray(data)
            for j, tok in enumerate(ids):
                if not isinstance(tok, int):
                    row = images[tok]
                    if len(row) != HIDDEN * 4:
                        raise ValueError("wrong image row width")
                    data[j * HIDDEN * 4 : (j + 1) * HIDDEN * 4] = row
        for s in self.stages:
            mode = "F" if s.end < LAYERS else ("G" if logits else "P")
            data = s.forward(data, n, pos, mode)
        self.history.extend(ids)
        return array("f", data)

    def prefill(self, prompt, marks=(), images=None):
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
                stop = min(point, pos + 16)
                logits = self.forward(prompt[pos:stop], stop == end, images)
            if point < end:
                self.save()
        return keep, logits

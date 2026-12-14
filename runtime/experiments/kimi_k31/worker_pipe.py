"""Deadline-bound pipe transactions shared by local, Docker and SSH workers."""

from __future__ import annotations

import os
import select
import subprocess
import time


class WorkerError(RuntimeError):
    pass


class WorkerPipe:
    def __init__(self, cmd, *, cwd=None, env=None):
        self.p = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=cwd,
            env=env,
            bufsize=0,
        )
        self.reader = self.p.stdout.fileno()
        self.writer = self.p.stdin.fileno()
        os.set_blocking(self.reader, False)
        os.set_blocking(self.writer, False)

    def wait(self, deadline, write):
        remaining = deadline - time.monotonic()
        if remaining > 0:
            ready = select.select(
                [] if write else [self.reader],
                [self.writer] if write else [],
                [],
                remaining,
            )
            if ready[0] or ready[1]:
                return
        raise WorkerError("worker pipe timed out")

    def send(self, data, deadline):
        view = memoryview(data)
        while view:
            self.wait(deadline, True)
            try:
                n = os.write(self.writer, view)
            except BlockingIOError:
                continue
            except OSError as e:
                raise WorkerError("worker pipe write failed") from e
            if not n:
                raise WorkerError("short worker write")
            view = view[n:]

    def read(self, size, deadline):
        data = bytearray(size)
        buf = memoryview(data)
        while buf:
            self.wait(deadline, False)
            try:
                n = os.readv(self.reader, [buf])
            except BlockingIOError:
                continue
            except OSError as e:
                raise WorkerError("worker pipe read failed") from e
            if not n:
                raise WorkerError("worker exited during transfer")
            buf = buf[n:]
        return data

    def line(self, deadline):
        buf = bytearray()
        while len(buf) < 160:
            b = self.read(1, deadline)
            if b == b"\n":
                return bytes(buf)
            buf += b
        raise WorkerError("oversized worker reply")

    def abort(self):
        if self.p.poll() is None:
            self.p.kill()

    def close(self):
        try:
            if self.p.poll() is None:
                try:
                    self.send(b"Q\n", time.monotonic() + 0.25)
                    self.p.wait(timeout=2)
                except (OSError, WorkerError, subprocess.TimeoutExpired):
                    self.abort()
                    try:
                        self.p.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            for stream in (self.p.stdin, self.p.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass

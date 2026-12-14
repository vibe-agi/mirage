"""Deadline-bound non-blocking pipe transactions shared by local, Docker, and SSH workers."""

from __future__ import annotations

import os
import select
import subprocess
import time
from typing import Mapping, Optional, Sequence, Union


class WorkerError(RuntimeError):
    """Raised when a worker subprocess times out, exits unexpectedly, or violates protocol."""


class WorkerPipe:
    """Non-blocking binary/line pipe wrapper with strict per-operation monotonic deadlines."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
        env: Optional[Mapping[str, str]] = None,
        max_line_bytes: int = 160,
    ) -> None:
        self.max_line_bytes = int(max_line_bytes)
        self.p = subprocess.Popen(
            list(cmd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            bufsize=0,
        )
        assert self.p.stdout is not None and self.p.stdin is not None
        self.reader = self.p.stdout.fileno()
        self.writer = self.p.stdin.fileno()
        os.set_blocking(self.reader, False)
        os.set_blocking(self.writer, False)

    def __enter__(self) -> WorkerPipe:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def wait(self, deadline: float, write: bool) -> None:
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

    def send(self, data: Union[bytes, bytearray, memoryview], deadline: float) -> None:
        view = memoryview(data)
        while view:
            self.wait(deadline, True)
            try:
                n = os.write(self.writer, view)
            except BlockingIOError:
                continue
            except OSError as exc:
                raise WorkerError("worker pipe write failed") from exc
            if not n:
                raise WorkerError("short worker write")
            view = view[n:]

    def read(self, size: int, deadline: float) -> bytearray:
        data = bytearray(size)
        buf = memoryview(data)
        while buf:
            self.wait(deadline, False)
            try:
                n = os.readv(self.reader, [buf])
            except BlockingIOError:
                continue
            except OSError as exc:
                raise WorkerError("worker pipe read failed") from exc
            if not n:
                raise WorkerError("worker exited during transfer")
            buf = buf[n:]
        return data

    def line(self, deadline: float) -> bytes:
        buf = bytearray()
        while len(buf) < self.max_line_bytes:
            b = self.read(1, deadline)
            if b == b"\n":
                return bytes(buf)
            buf += b
        raise WorkerError("oversized worker reply")

    def abort(self) -> None:
        if self.p.poll() is None:
            self.p.kill()

    def close(self) -> None:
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

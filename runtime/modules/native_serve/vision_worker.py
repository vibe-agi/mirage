"""Lazy-starting, self-healing persistent vision subprocess manager over WorkerPipe."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

from .worker_pipe import WorkerError, WorkerPipe


class VisionWorkerError(RuntimeError):
    """Raised when the isolated vision subprocess fails to process an image or crashes."""


class ManagedVisionWorker:
    """Thread-safe, self-healing manager for an isolated local or containerized vision worker."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Optional[Union[str, os.PathLike[str]]] = None,
        env: Optional[Mapping[str, str]] = None,
        container_name: Optional[str] = None,
        ready_token: bytes = b"ready",
        start_timeout_s: float = 60.0,
        request_timeout_s: float = 120.0,
    ) -> None:
        self.cmd = list(cmd)
        self.cwd = Path(cwd).resolve() if cwd is not None else None
        self.env = dict(env) if env is not None else {**os.environ, "CUDA_CACHE_DISABLE": "1"}
        self.container_name = container_name
        self.ready_token = ready_token
        self.start_timeout_s = float(start_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self._lock = threading.Lock()
        self.pipe: Optional[WorkerPipe] = None

    @property
    def ready(self) -> bool:
        with self._lock:
            return self.pipe is not None and self.pipe.p.poll() is None

    def _start_locked(self) -> None:
        self.pipe = WorkerPipe(self.cmd, cwd=self.cwd, env=self.env)
        if self.pipe.line(time.monotonic() + self.start_timeout_s) != self.ready_token:
            raise WorkerError("vision initialization failed")

    def start(self) -> None:
        with self._lock:
            self._start_locked()

    def request(
        self,
        header: bytes,
        payload: bytes,
        expect_bytes: int,
        *,
        ok_token: bytes = b"ok",
        err_token: bytes = b"error",
        timeout_s: Optional[float] = None,
    ) -> bytearray:
        """Send one framed vision request; auto-starts on first call and self-heals on crash."""
        wait_s = self.request_timeout_s if timeout_s is None else float(timeout_s)
        with self._lock:
            try:
                if self.pipe is None or self.pipe.p.poll() is not None:
                    self._close_locked()
                    self._start_locked()
                assert self.pipe is not None
                deadline = time.monotonic() + wait_s
                self.pipe.send(header, deadline)
                self.pipe.send(payload, deadline)
                status = self.pipe.line(deadline)
                if status == err_token:
                    raise VisionWorkerError(
                        "image encoder could not allocate or process this image"
                    )
                if status != ok_token:
                    raise WorkerError("invalid image reply")
                return self.pipe.read(expect_bytes, deadline)
            except (WorkerError, OSError) as exc:
                self._close_locked()
                raise VisionWorkerError("vision worker unavailable") from exc

    def _close_locked(self) -> None:
        if self.pipe is not None:
            pipe, self.pipe = self.pipe, None
            try:
                pipe.close()
            finally:
                if self.container_name and pipe.p.returncode != 0:
                    subprocess.run(
                        ["docker", "stop", "-t", "3", self.container_name],
                        timeout=10,
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )

    def close(self) -> None:
        with self._lock:
            self._close_locked()

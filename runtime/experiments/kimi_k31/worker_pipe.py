"""Deadline-bound pipe transactions — delegates to shared runtime/modules/native_serve."""

from __future__ import annotations

import sys
from pathlib import Path

_MODULES_DIR = str(Path(__file__).resolve().parents[2] / "modules")
if _MODULES_DIR not in sys.path:
    sys.path.insert(0, _MODULES_DIR)

from native_serve.worker_pipe import WorkerError, WorkerPipe

__all__ = ["WorkerError", "WorkerPipe"]

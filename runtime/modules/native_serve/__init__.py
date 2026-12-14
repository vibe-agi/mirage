"""Mirage L3 Unified Native Serving Shell (pure Python stdlib >= 3.9).

Shared serving infrastructure for native multi-node CUDA engines (Kimi K3.1 V2,
GLM-5.3-Flash, and future models):
  - worker_pipe:    deadline-bound non-blocking pipe transport
  - deploy_utils:   pinned stage_hosts SSH, hardened read-only Docker & systemd builders
  - vision_worker:  lazy-starting, self-healing isolated vision subprocess manager
  - prefix_cache:   binary/manifest-scoped worker-local NVMe prefix cache protocol (H/I/W)
  - verify_harness: unified T99, greedy parity, passkey, speed & thermal/memory gate
"""

from __future__ import annotations

from .deploy_utils import (
    build_readonly_worker_cmd,
    build_vision_container_cmd,
    discover_roce_uverbs,
    remote_cmd,
    systemd_args,
)
from .prefix_cache import (
    PrefixDiskStats,
    compute_prefix_key,
    derive_prefix_namespace,
    run_disk_protocol,
)
from .verify_harness import (
    GateCheck,
    VerificationGate,
    verify_cluster_health,
    verify_greedy_parity,
    verify_passkey,
    verify_speed_monotonic,
    verify_t99_parity,
)
from .vision_worker import ManagedVisionWorker, VisionWorkerError
from .worker_pipe import WorkerError, WorkerPipe

__all__ = [
    "GateCheck",
    "ManagedVisionWorker",
    "PrefixDiskStats",
    "VerificationGate",
    "VisionWorkerError",
    "WorkerError",
    "WorkerPipe",
    "build_readonly_worker_cmd",
    "build_vision_container_cmd",
    "compute_prefix_key",
    "derive_prefix_namespace",
    "discover_roce_uverbs",
    "remote_cmd",
    "run_disk_protocol",
    "systemd_args",
    "verify_cluster_health",
    "verify_greedy_parity",
    "verify_passkey",
    "verify_speed_monotonic",
    "verify_t99_parity",
]

"""Mirage Control Plane (`miraged`) — unified industrial AI serving & self-evolution OS.

Zero-dependency Python 3.12 stdlib control plane for 4× NVIDIA DGX Spark GB10 clusters:
- Unified SQLite WAL state & telemetry store (`store.py`)
- Per-Spark zero-install probe & live telemetry collectors (`probe.py`, `telemetry.py`)
- Priority cluster GPU lease & preemption manager with T_CEIL give-back (`leases.py`)
- Content-addressed artifact registry, composable Recipes, Rule-H static admission (`models.py`)
- Atomic multi-Spark Recipe runtime activator with rollback (`runtime.py`)
- Unified SQLite async job engine with disk logs & SSE EventBus (`jobs.py`)
- Fail-closed gate verification ledger (`gates.py`)
- Self-evolving speculative drafter OS with 85/15 split & 24h watchdog (`evolution.py`)
- Unified REST + SSE API (`http_api.py`), Mirage Studio SPA (`ui/`), CLI (`cli.py`), boot restorer (`autorestore.py`)
"""
from __future__ import annotations

__version__ = "2.0.0"

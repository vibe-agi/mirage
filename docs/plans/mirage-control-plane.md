# Mirage Control Plane & Studio OS (`miraged`)

**Branch:** `local/control-plane` (local-only, branched off `local/engine-switch` `57178834`; never pushed to public `main`).
**Design Mandate:** Zero backward-compatibility baggage. Built cleanly from first principles as the single unified, orthogonal, industrial AI serving and self-evolution OS for 4× NVIDIA DGX Spark GB10 (512 GB unified memory, TP4 RoCEv2).

---

## 1. Core Architectural Choices

1. **Zero Exotic Dependencies (Pure Python 3.12 Stdlib):**
   - Runs directly on `/usr/bin/python3` inside `miraged.service` (`Nice=10`, `MemoryMax=300M`) on the hub Spark (`spark-33bb`).
   - Heavy operations (model downloads, verification, packing, switching, drafter training) execute asynchronously via `JobEngine` with disk-streamed logs (`/data/mirage/miraged/logs/<job_id>.log`).
2. **One Unified SQLite WAL Database (`miraged.db`):**
   - Telemetry (`series`, `t0`, `t1`, `t2`, `requests`, `token_counts`) and control-plane state (`meta`, `audit_log`, `leases`, `tenants`, `artifacts`, `recipes`, `effort_tiers`, `jobs`, `job_steps`, `gates`, `evo_samples`, `evo_runs`, `watchdogs`) live in one atomic WAL store (`miraged/store.py`).
3. **One Orthogonal REST + SSE API (`/api/*`):**
   - Single write guard: `Content-Type: application/json` + `X-Mirage-Control: 1`, `<= 64 KiB`, no `OPTIONS`.
   - Real-time Server-Sent Events at `GET /api/events` eliminate polling lag across Mirage Studio and CLI consumers.
4. **One Unified Execution Path for Model Switching & Recovery:**
   - Studio UI, `mirage-ctl`, and `miraged.autorestore` all activate serving Recipes through `POST /api/recipes/<id>/activate` -> `JobEngine` (`recipe_switch`, `OPERATOR_SWITCH=80` GPU lease, automatically preempting any lower-priority `IDLE_EVOLUTION=20` training) -> static Rule-H 4-Spark admission -> `ClusterRuntime.activate` (preflight -> stop -> drop_caches + MemAvailable reclaim -> start -> health wait -> automatic rollback) -> durable `desired_serving` intent persisted for boot recovery.

---

## 2. Module Layout (`runtime/experiments/deepseek_v41/tp4/miraged/`)

```text
miraged/
├── __init__.py          # Package metadata
├── __main__.py          # CLI entrypoint: `python3 -m miraged serve|plan|ctl`
├── config.py            # Cluster topology & remote SSH argv builder
├── store.py             # Unified SQLite WAL store (telemetry + control plane + rollups + audit)
├── probe.py             # Zero-install per-Spark stdin probe (GPU, governor, temps, CPU, mem, NVMe, RDMA, docker, units, procs, gpu.lock, intake)
├── telemetry.py         # HostDeriver, HostProbeStream, HealthPoller (JSON & Prometheus), AlertEvaluator
├── leases.py            # Priority GPU Lease Manager (USER_SERVING > OPERATOR_SWITCH > GATE_WINDOW > PACK_BUILD > IDLE_EVOLUTION), preemption, T_CEIL give-back guard, desired_serving intent
├── models.py            # Content-addressed Artifact Registry (incl. exl3_weights), Composable Recipes, Rule-H 4-Spark static admission
├── exl3.py              # Native EXL3 (QTIP Bitshift Trellis + Block-128 Hadamard) zero-copy safetensors inspector, TP4 manifest packer, giant-model 4-Spark Rule-H estimator
├── effort_tiers.py      # Effort-bound precision tiering (max=Full/FP8, xhigh=EXL3 4bpw, giant 1.1T EXL3 3.08/3.5bpw) + per-tenant overrides & unified headers
├── tenants.py           # Multi-tenant API token SHA256 registry, learning_mode (off|isolated|shared), zero-restart per-tenant LoRA adapter routing
├── runtime.py           # Atomic 4-Spark Recipe Activator (with rollback) + deterministic FakeCluster simulator
├── jobs.py              # Unified SQLite Job Queue (concurrent CPU/net + lease-serialized GPU with active preemption, disk logs, EventBus)
├── gates.py             # Fail-closed Gate Verdict Ledger (clock validity, twin equality, sub-gates, approval guard)
├── evolution.py         # Tenant-isolated Self-Evolving Drafter OS (85/15 split, Replay Buffer, idle trigger + preemption resume, double-exam gate, 24h watchdog & lockout)
├── evo_pipeline.py      # 5 real self-learning data-plane modules: TraceVault, IdleEvolutionScheduler, DSpark/DFlash2 Adapters, PairedReplayEvaluator, live Watchdog feeder
├── daemon.py            # Top-level MirageDaemon coordinator wiring all subsystems + background scheduler loop
├── http_api.py          # Unified REST + SSE ThreadingHTTPServer + static SPA server
├── cli.py               # Standalone operator CLI (`python3 -m miraged ctl ...`)
├── autorestore.py       # Clean boot-time restorer driven by `desired_serving`
├── install.sh           # Systemd user-unit installer (supports side-by-side testing on port 18981 before cutting over 18980)
└── ui/
    ├── index.html       # Clean semantic SPA shell (zero inline scripts)
    ├── app.css          # Dark industrial theme
    ├── app.js           # Unified 5-view Mirage Studio SPA (Overview, Models & Recipes, Jobs & Gates, Evolution Lab, Cluster Ops)
    └── vendor/          # Vendored uPlot
```

---

## 3. Side-by-Side Live Testing & Cutover Plan (Post GLM Campaign)

1. Run full offline verification suite (`pytest tests/test_miraged.py tests/test_exl3.py`) — zero network/GPU dependency, deterministic `FakeCluster`, bit-exact C++20 <-> Python EXL3 parity.
2. Compile and run `runtime/experiments/exl3/exl3_test.cu` on `spark-2a59` (`make -C runtime/experiments/exl3 test-cuda`, `nvcc -arch=sm_121`) to verify GB10 GPU kernel parity (`< 1e-4`).
3. Dry-run exact 4-Spark switch plans offline:
   `python3 -m miraged plan --cluster runtime/experiments/deepseek_v41/tp4/ops/cluster.ours.json --from deepseek-v41-1017 --to glm53-fp8`
4. Deploy side-by-side on `spark-33bb` port `18981` (`--read-only` first) while existing monitor stays on `18980`, verify live 4-Spark probe telemetry, governor readings, Effort routing, EXL3 inspection, and uPlot charts.
5. Obtain explicit operator approval, switch `mirage-monitor.service` off, cut over `miraged.service` + `miraged-autorestore.service` onto port `18980`.

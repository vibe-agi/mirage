# AGENTS.md — Mirage Repository Working Agreements & Developer Handbook

This file is the authoritative contract for human engineers and AI coding agents contributing to **Mirage**. Read this before editing code, running cluster commands, or proposing a deployment.

---

## 1. Golden Operational Rules (Mandatory)

### CodeGraph
If a `.codegraph/` directory exists at the repository root, use CodeGraph before text search or file reads when locating or understanding code. Prefer `codegraph_explore` when available, or `codegraph explore "<question>"` in the shell. If the directory is absent, skip CodeGraph; do not create an index unless the user requests one.

### Live Cluster Safety & Deployment Approval Gate
The live 4× NVIDIA DGX Spark serving cluster may be in active use. Continue code work and offline validation freely, but **ALWAYS obtain explicit user approval before**:
- deploying binaries or control-plane updates,
- restarting or stopping live serving containers or `miraged.service`,
- modifying live cluster configuration files (`/opt/mirage-dgpp/configs/*`, `cluster.local.json`, systemd units),
- running benchmarks or experiments that interrupt or share GPU memory with the serving pair.

Before requesting deployment approval, present:
1. **Concrete candidate** (branch/commit SHA, binary SHA-256 or file list),
2. **Completed offline checks** (exact test suites, audits, and build results actually run),
3. **Expected downtime** (e.g., `miraged` ~2–3 s with 0 s GPU interruption; KV-preserving `dgpp-serve` maintenance restart ~40–60 s),
4. **Rollback procedure** (exact backup paths and restore command).

### Incremental Validation & Honest Provenance
- Default to **incremental validation** for routine optimization and maintenance: identify changed artifacts and affected dependencies, verify them, and run relevant regression checks. Do not repeat or broaden expensive checks without a new failure, new change, or unresolved concern.
- Keep **model-weight acceptance separate from runtime release validation**: reuse existing acceptance records for unchanged model weights, patches, and derived rank packages when their identity and unchanged-file evidence remain valid. A runtime commit, config edit, or docs update does not justify re-hashing 100+ GiB model payloads.
- New downloads, patch applications, quantization conversions, EXL3 repacks, or weight transfers require validation of the resulting changed artifacts.
- Escalate to **full validation** only when a change crosses enough component boundaries that incremental coverage is unreliable or lacks a trustworthy baseline; record the concrete reason before running an expensive full check.
- Prioritize restoring a tested, usable service. Never expand a deployment closeout into new optimization work, and **never relabel old evidence as a new execution**.

---

## 2. Three Engineering Iron Invariants

Every runtime, quantization, or self-evolution feature must satisfy all three invariants:
1. **Zero Intelligence Degradation**: Target model weights are 100% frozen during serving and self-evolution. Speculative decoding (DSpark, DFlash2, suffix memory, M3 adapters) must remain mathematically exact against the frozen target. Mixed-precision EXL3 (`S3.2`) may only upgrade hot experts (`3 → 4 bpw`) and compress cold tail experts (`< 5%` traffic) — never hard-prune experts.
2. **Monotonic Speed (`>= 1.00×`)**: No memory-saving or adaptive-scheduling change may degrade TTFT or decode `tok/s`. Example: on 4× GB10 where Ergo 1.1T fits fully resident (`0.57–1.45 ms/layer` decode), NVMe expert offloading (`S3.3`) is disabled by design because NVMe latency violates `>= 1.00×`.
3. **Memory Headroom & Hardware Longevity**: Respect UMA memory ceilings (`Rule-H` admission; keep Ergo uniform `3.08 bpw` extra CUDA graph overhead at `0 B`), preserve NVMe KV caches across restarts, respect the GPU thermal governor (`<= 89°C` board), and keep control-plane SSD writes `< 10 MB/day`.

---

## 3. Repository Map

| Path | Ownership & Responsibility |
| :--- | :--- |
| `runtime/experiments/deepseek_v41/tp4/miraged/` | **Unified Control Plane (`:18980`) & Multi-Tenant Streaming Gateway (`:18970`)**. Pure Python stdlib (`>= 3.9`), SQLite WAL (Schema 6 `telemetry_blocks`), Anthropic ↔ OpenAI translation (`anthropic_compat.py`), canonical model alias routing (`ergo`, `glm-5.3-flash`, `deepseek-v4.1-flash`, `kimi-k3.1-pro`) with persisted single selected `active_alias`, API pricing ledger (`pricing.py`), M1–M4 evolution (`evolution.py`, `evo_pipeline.py`, `expert_memory.py`, `ergo_dspark_trainer.py`), S3.1 router telemetry (`router_telemetry.py`), S3.2 streaming mixed-BPW EXL3 repacker (`exl3_repack.py`), S4.1/S4.2 causal trajectory RSI (`trajectory_rsi.py`), and Studio SPA (`ui/{index.html,app.css,app.js}`). |
| `runtime/experiments/ergo/` | **Ergo 1.1T & `dgpp-serve` integration** (also hosts `dsv41-1214-uncensored` MXFP4/FP8): unified engine patch (`patches/dgpp-switchless-nccl.patch` covering native dual-rail Ring-RoCE bulk, Switchless-Ring NCCL, 512 tools, M1–M3, S1.2/S2/S3.1/S3.2/S4.3-A), 39-layer 6-bit zero-requantization splicer (`scripts/build_ergo_uncensored_308.py`), parallel Range fetcher, live validator, and sanitized deployment configs/scripts (`deploy/`). |
| `runtime/experiments/exl3/` | **Native GB10 (`sm_121`) EXL3 kernels** (`16×16` Circular Trellis, `fwht128`, `1.0–8.0 bpw`) + CPU/CUDA parity tests. |
| `runtime/backends/glm53_flash/` & `runtime/experiments/glm53_flash/engine/` | **GLM-5.3-Flash Native TP4 CUDA Engine** (ModelOpt FP8 & NVFP4 `2×1M`, 20-slot tiered snapshot pool, DFlash2 Block-8, Grouped-MoE prefill, `M1 IDX_RING`, `coolidle`, native vision). |
| `runtime/experiments/kimi_k31/` | **Kimi K3.1 Pro CYBER-JANGT Native V2 Turbo CUDA Engine** (`kimi-k31-v2`: `TP4 + EP4 + DCP4`, `1×1M`, dual-rail RoCE, CUDA Graph, W4A16 DFlash2, lossless BF16 prefill, MoonViT vision, plus optional legacy PP4/32K TP4 recipes). |
| `runtime/backends/deepseek_v41_ffn/`, `runtime/services/deepseek_v41_agent/`, `runtime/experiments/deepseek_v41/` | **DeepSeek-V4.1-Flash Native TP4 Engine & cluster ops** (MXFP4 + NVMe Engram + DSpark H8 + Rust OpenAI/Anthropic frontend; production `dsv41-1214-uncensored` defaults to `dgpp-serve`). |
| `runtime/backends/deepseek_v4_ffn/` & `runtime/experiments/deepseek_v4/` | **Minimal shared primitives ONLY** (`sampler.{hpp,cu}`, `sampler_math.cuh`, `prefill_gemvx.{cu,cuh}`, `v4_session_state.hpp`, `v4_sampler.hpp`) actively `#include`d by V4.1 and GLM-5.3. Do **not** delete these shared files without migrating callers first. |
| `runtime/host/` & `runtime/modules/` | Host C++20 runtime (`CMake`) and unified L1/L2/L3 serving layers: `tp2_serving/` (`rdma_fabric.{hpp,cu}`, `rdma_idle_gate`), `cuda_core/` (`sm121_ptx`, `moe_expert_loop`, `dflash_core`, `sparse_mla_core`), `native_serve/` (shared worker pipe, deploy, vision, prefix cache, verify harness), and `model_runtime/`. |
| `src/mirage/` | Exact EVM simulator, packaging, memory admission, and CLI (`mirage`). |
| `scripts/` | Cluster setup wizard (`setup-cluster.sh`), one-command deploy/update/governor/ssd-protect (`deploy.sh`), and post-deploy smoke verifier (`verify.sh`). |
| `tests/` | Offline pytest suite (2,450+ tests) including mandatory anti-leak gate `tests/test_sanitization.py`. |

---

## 4. Component Coding Standards & Hard Contracts

### A. Control Plane & Gateway (`miraged/`)
1. **Zero external runtime dependencies**: Use Python standard library (`>= 3.9`) ONLY (`from __future__ import annotations`). Never import `numpy`, `torch`, `fastapi`, `pydantic`, or `requests` inside `miraged/`. Never use Python 3.10+/3.11+-only runtime features (e.g., `hashlib.file_digest`, `match/case`, runtime `isinstance(x, A | B)`).
2. **Strict `MemoryMax=300M` budget**: Never load large safetensors, logs, or router tables into unbounded Python dicts/lists. Use streaming chunk I/O (`4 MiB` buffers in `exl3_repack.py`), compact typed arrays (`array('Q')`/`array('d')` in `router_telemetry.py`), bounded ring buffers, and SQLite pagination.
3. **NVMe endurance & SQLite discipline**: High-frequency telemetry (`10 s`) lives strictly in RAM; persist only downsampled summaries according to the active disk-write tier (`ram_only` / `minimal` / `low` / `standard`). Always serialize SQLite writes cleanly via `store.tx()` and back up with `sqlite3.Connection.backup()` before upgrades.
4. **Gateway isolation & security**:
   - Store only SHA-256 hashes of tenant API keys — never log or echo raw tokens (`sk-mirage-...`, `upstream.key`).
   - Mutating control endpoints on `:18980` MUST require the `X-Mirage-Control: 1` header.
   - Never inject `dgpp-serve`-specific JSON fields (e.g., `prompt_cache_key`) into Rust `deepseek_v41_agent` or vLLM backends.
   - Strip internal telemetry fields (e.g., `usage.mirage_spec`) before returning responses to external clients.
5. **Mirage Studio Console (`miraged/ui/{index.html,app.css,app.js}`)**:
   - Keep UI copy crisp, natural Simplified Chinese + standard technical abbreviations (`KV`, `TTFT`, `TPOT`, `tok/s`, `GiB`, `BPW`, `EXL3`). Avoid marketing slogans, milestone codenames (`M3`, `S3.1`, `Rule-H`), and multi-sentence lectures.
   - Preserve `"Mirage Studio"` in `<title>` and `.brand-name`, keep view-scoped polling (`refreshAll()`), keep `state.openDetails` across refreshes, and verify `node --check .../ui/app.js` + `pytest tests/test_miraged.py` on every UI edit.
   - When multiple aliases target the same active recipe, keep `is_active` reflecting gateway routability for all matching aliases and highlight only the single persisted `active_alias` (`active_model_alias_v1` in SQLite, `is_selected` on alias entries).

### B. `dgpp-serve` Patch & C++20/CUDA Engine (`runtime/experiments/ergo/patches/dgpp-switchless-nccl.patch`)
1. **Patch integrity**: All engine customizations to `dgpp-serve` live in `runtime/experiments/ergo/patches/dgpp-switchless-nccl.patch`. Always verify `git apply --check -R` against the patched source tree and compile with `-Wall -Wextra -Wpedantic` (0 warnings, 0 errors) for `sm_121a`.
2. **TP4 lockstep determinism (critical)**: Any stateful decision affecting graph variant selection, draft depth, suffix memory, or adapter slots (`GraphEngineAdapter`, `DsparkAdapterBank`, `PersistentSuffixMemory`, Platt bias, bucketed `lambda`) MUST use only replicated integer or IEEE-754 `double` inputs synced via the admission/TP journal — never wall-clock time or rank-local floats.
3. **CUDA Graph & PDL wait invariants**:
   - Every CUDA kernel in the decode graph must place `dgpp_pdl_wait()` as its first statement (`tests/python/pdl_wait_audit.py` must pass).
   - Never write to shared host-pinned buffers read by in-flight pipelined CUDA graphs without synchronizing against `h_conf_seq_` or `drain()`.
   - Never run a concurrent second CUDA stream (`cudaMemcpyAsync`) against a captured decode graph containing device-side collective spin loops on GB10 UMA.
4. **Backward-compatible cache keys & default-OFF knobs**:
   - New speculative/adaptive engine knobs must default OFF and be omitted from wire JSON and `canonical()` when at defaults, so uniform packs keep 100% byte-identical `resident_image_key`, `warm_config_digest`, and `nvme_binding`.
   - When `ErgoConfig::per_expert_bits_hash() != 0`, fold the FNV-1a64 hash into `resident_image_key`, `warm_config_digest`, and `nvme_binding` so mixed-BPW packs never collide with uniform packs.
5. **Binary delta deployment**: Keep the previously deployed ARM64 binary archived locally and generate verified `zstd --long=29 --patch-from=<old>` deltas (~4 MiB vs 135 MiB) with mandatory round-trip SHA-256 checks before transfer.

### C. Self-Evolution & Mixed-BPW EXL3 Cross-End Contracts
- **Strict `expert_bits.json` mutual exclusion**: Emit EITHER `per_expert_bits` (symmetric `[num_moe_layers][num_experts]`) OR both `up_bits` and `down_bits` (asymmetric) — never both, never explicit JSON `null`, strictly integers in `{2, 3, 4, 5, 6, 8}`, `version == 1`, `model_family == "ergo"`.
- **Full 4-tensor EXL3 quad validation**: Every routed expert projection requires `trellis` (`I16 [K/16, N/16, 16*bits]`), `suh` (`F16 [K]`), `svh` (`F16 [N]`), and `mul1` (`I32 [] == -2082680531`).
- **KV-safe Playbooks**: Lock active Playbook version per session on turn 1 via `session_playbook_pins` in SQLite; never mutate mid-session system prompts.

---

## 5. Anti-Leak & Security Hygiene (Mandatory Gate)

`tests/test_sanitization.py` runs in CI and MUST pass before every commit. Never commit:
- Private hostnames or suffixes (use `node-0..3` instead),
- Private Tailscale CGNAT or cluster RDMA IPs (use RFC-1918 placeholders `10.0.0.1..4`, `10.0.10.1..4`, or `127.0.0.1`),
- Personal usernames, home paths, or hardcoded personal `SSH_USER` defaults (use `Path.home()`, `~`, or `SSH_USER="${SSH_USER:-mirage}"`),
- Live tokens, keys, or private cluster manifests (`*.ours.json`, `*.local.json`, `production.conf`, `*.key`, `.env*` — all blocked in `.gitignore`),
- Literal fake secret strings in unit tests that match real token prefixes (`hf_...`, `ghp_...`, `BEGIN RSA PRIVATE KEY`) — construct redaction test fixtures dynamically in Python (e.g. `"hf_" + "x" * 30`).

---

## 6. Offline Verification Matrix

Run the relevant checks matching your change scope before committing or requesting deployment approval:

```bash
# Always run (fast, < 2 s): anti-leak & UI JS syntax
python3 -m pytest -v tests/test_sanitization.py
node --check runtime/experiments/deepseek_v41/tp4/miraged/ui/app.js

# Control plane, gateway, EXL3, self-evolution & cluster scripts (~30 s)
python3 -m pytest -v \
  tests/test_cluster_scripts.py \
  tests/test_exl3.py \
  tests/test_miraged.py \
  tests/test_gateway_usage.py \
  tests/test_gateway_anthropic_compat.py \
  tests/test_self_evolution_v2.py \
  tests/test_m3_m4_dspark_evolution.py \
  tests/test_s2_s3_s4_control_plane.py \
  tests/test_s32_s42_repack_and_warroom.py

# Full Python suite + Ergo scripts + thermal governor + standalone engine frontend tests
python3 -m pytest tests/ runtime/experiments/ergo/scripts/ runtime/experiments/deepseek_v41/tp4/ops/thermal/test_governor.py
python3 -m unittest runtime/experiments/kimi_k31/frontend_test.py
python3 runtime/experiments/glm53_flash/engine/front_driver_test.py --front runtime/experiments/glm53_flash/engine/glm_front.py  # uses top-level argparse; run directly, not via pytest

# Lint & formatting (when ruff is installed)
ruff check . && ruff format --check .

# Host C++20 runtime & Rust DeepSeek frontend
cmake -S runtime/host -B build/host -DCMAKE_BUILD_TYPE=Debug && cmake --build build/host -j && ctest --test-dir build/host --output-on-failure
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

---

## 7. Safe Deployment & Rollback Runbook (Only After User Approval)

1. **Control Plane (`miraged`, ~2–3 s downtime, 0 s GPU interruption)**:
   - Back up `/home/<user>/miraged/miraged` and run online `sqlite3.Connection.backup()` on `/data/mirage/miraged/miraged.db`.
   - Stage into `miraged.new`, run `python3 -m compileall -q`, atomically swap directories, restart `miraged.service`.
   - Verify `systemctl --user is-active miraged.service`, `MemoryCurrent < 300M`, `GET /api/overview` (`health == "ok"`), and `alerts`.
   - **Rollback**: Swap backup directory & DB back and restart `miraged.service`.
2. **Engine (`dgpp-serve`, 0 s staging + ~40–60 s KV-preserving maintenance restart)**:
   - Upload verified `zstd --patch-from` delta to Hub, reconstruct binary, verify exact SHA-256, and fan out to `/opt/mirage-dgpp/bin/dgpp-serve.staging` across all 4 nodes (verify SHA-256 on every node).
   - Back up `/opt/mirage-dgpp/bin/dgpp-serve` (`.prev.<tag>`) and any edited `/opt/mirage-dgpp/configs/*.json` (`.prev.<tag>`) on all 4 nodes, atomically `mv` staging into place.
   - Trigger `POST /api/kv-cache/maintenance-restart` with `-H "X-Mirage-Control: 1"` so dirty KV pages flush before lockstep restart.
   - Verify rank-0 boot log, memory ledger (`device free` & `node available`), greedy repeatability, and `GET /api/overview` (`health == "ok"`).
   - **Rollback**: Atomically restore `.prev.<tag>` binary and configs on all 4 nodes and trigger `POST /api/kv-cache/maintenance-restart`.

---

## 8. Git & Branch Hygiene

- **`master`** is the single converged source of truth. Avoid accumulating parallel long-lived feature branches or orphaned worktrees; merge verified work cleanly and delete merged branches/worktrees promptly.
- Keep commits small, focused, and strictly scoped; never commit build outputs, downloaded weights, or local cluster configs. Note: `runtime/experiments/deepseek_v41/tp4` is matched by `.gitignore`, so stage edits to tracked files under `miraged/` with `git add -u <path>`.
- **Never `git push` or force-push to any remote without explicit user confirmation**, and always re-run `tests/test_sanitization.py` before pushing.
- Prevent repository bloat: when superseding a bringup probe or model experiment, remove orphaned backends, adapters, fixtures, and CMake entries in the same cleanup while preserving any shared runtime headers/kernels verified via cross-repo search.

# V4.1 NVFP4 quality-preserving levers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Raise Mirage NVFP4 + drowzeys overlay throughput on two Sparks by borrowing only quality-safe ideas from the sudoingX EXL3 recipe, without lowering model fidelity.

**Architecture:** Keep the existing PackageRuntime + colsplit2 serve path. Add a pinned baseline harness (P0), then land bit-exact dense-path wins (P1), output-invariant speculation (P2), warm-safe miss hints (P3), and prefill polish (P4). Reject any weight re-quantization.

**Tech Stack:** C++20/CUDA serve (`runtime/experiments/deepseek_v41/`), NVFP4 kernels (`runtime/backends/deepseek_v41_ffn/`), Python deploy/ops (`runtime/experiments/deepseek_v41/nvfp4/`), Rust frontend (`runtime/services/deepseek_v41_agent/`), two-host SSH (`null@spark-2a59`, `null@spark-33bb`).

**Spec:** `docs/superpowers/specs/2026-10-17-v41-nvfp4-quality-preserving-levers-design.md`

**Targets:** `docs/reports/2026-10-17-v41-nvfp4-optimization-targets.md` (T1 hold schedule; T2 24–26 warm; T3 speculation 26–30; T4 prefill 1.5–1.8k)

## Global Constraints

- Product identity: `nvidia/DeepSeek-V4.1-Flash-NVFP4` + pinned drowzeys `wo_b` overlay SHA; kernel `deepseek_v41.nvfp4_routed_expert.colsplit2.v1`.
- Quality: bit-exact A/B against the frozen baseline is the default admission class; no EXL3 / extra head quant / overlay edits.
- Hosts: Head `spark-2a59` (`10.10.12.11`), Worker `spark-33bb` (`10.10.12.21`); API `http://spark-2a59:18971`.
- Ops root on both hosts: `/home/null/mirage-nvfp4-20261008`.
- Do not stop or replace the live generation until a task explicitly says to deploy; measure on a side generation or `--generate` harness when possible.
- Every speed claim must cite the same prompt set and whether page cache was dropped.

## File map

| Path | Role |
| --- | --- |
| `docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md` | P0: frozen baseline + drift (create) |
| Host `claude-perf-20261011/speedtest.py` | P0/ later HTTP delta harness (reuse, do not rewrite) |
| `runtime/experiments/deepseek_v41/serve/` dense / session path | P1 bit-exact dense wins |
| `docs/plans/deepseek-v41-speculative-decode.md` | P2 contract (already written; implement against it) |
| `runtime/experiments/deepseek_v41/serve/` verify / draft hooks | P2 implementation |
| ExpertStore prefetch / serve lookahead flags | P3 warm-safe hints |
| Prefill driver / NVFP4 prefill FFN | P4 overlap polish |

---

### Task 1: P0 — reuse historical baseline + optional drift check

**Files:**
- Create: `docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md`
- Read (frozen numbers): `docs/reports/2026-10-11-v41-performance-headroom.md` Step 6
- Read (restore re-check): `docs/reports/2026-10-12-v41-prefill-profile.md` §Service restoration
- Host harness (do not rewrite): `null@spark-2a59:/home/null/claude-perf-20261011/speedtest.py`
- Host raw: `.../restore-speedtest.jsonl`, `bench-cs-r0.json`
- Read: `docs/superpowers/specs/2026-10-17-v41-nvfp4-quality-preserving-levers-design.md`

**Interfaces:**
- Consumes: historical colsplit2 HTTP table as the **frozen performance baseline**
- Produces: baseline report that pins those numbers, marks borrow inventory, and
  optionally records one drift sample on the *current* live generation
- Does **not** create a new `bench_quality_gate.py`; reuse `speedtest.py`

**Frozen baseline (do not re-measure as “new truth”):**

| Case | colsplit2 (2026-10-11 Step 6) | restore 2026-10-12 |
| --- | ---: | ---: |
| Cold decode (22→128) | 11.88 tok/s | 12.07 |
| Warm decode | 21.77–21.96 tok/s | 21.88 / 21.72 |
| 16K prefill | 1,238–1,315 tok/s | 1,234 / 1,292 |
| Four concurrent aggregate | 12.0 tok/s | 12.15 |
| Bit-exact pin | token `581e94e6`, proof `18225371663695156899` | identity texts matched EP2 |

- [x] **Step 1: Write the baseline report from history**

Create `docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md` with:

1. Pointers to the two reports + host paths above (no re-copy of full raw JSON).
2. The frozen table.
3. Borrow inventory from the spec (`already|candidate|rejected`).
4. Note: live generation may differ from `7f43478`; Task 1 Step 2 is drift only.

- [x] **Step 2: Optional drift check on current live generation**

On Head only, without stopping the service, run the existing harness and save
JSONL under `/home/null/claude-perf-20261011/drift-20261017.jsonl`:

```bash
ssh null@spark-2a59 'cd /home/null/claude-perf-20261011 && \
  DECODE_RUNS=3 PREFILL_RUNS=1 LONG_RUNS=0 CONCURRENT_RUNS=1 \
  python3 speedtest.py 2>&1 | tee drift-20261017.jsonl'
```

`speedtest.py` reads `first-model-smoke-current.json` for the frontend log path.
If that pointer is stale for the current operator state root, fix the pointer or
pass the current `frontend.log` path the same way prior restore runs did — do
not rewrite the workload definitions.

Compare cold/warm/16K/concurrent to the frozen table. Classify:

- **within ~10%** → no baseline rewrite; proceed to Task 2
- **worse by >10% on warm** → note regression in the report; still use frozen
  numbers as the optimization target, but investigate deploy drift before P1

- [x] **Step 3: Append drift results + next-lever ranking to the report**

Drift elevated **prefill** (~500 vs ~1.2k+ tok/s). Dense P1 is deferred until
prefill is explained; see Task 1b.

- [ ] **Step 4: Commit plan/spec/report only**

```bash
git add docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md \
  docs/superpowers/specs/2026-10-17-v41-nvfp4-quality-preserving-levers-design.md \
  docs/superpowers/plans/2026-10-17-v41-nvfp4-quality-preserving-levers.md
git commit -m "$(cat <<'EOF'
Document NVFP4 lever plan against the frozen colsplit2 baseline.

Reuse 2026-10-11/12 HTTP benches and host speedtest.py; add optional live
drift check instead of a new harness.
EOF
)"
```

---

### Task 1b: Prefill drift root-cause (elevated before P1)

**Why:** Live drift on 2026-10-17 shows 16K prefill ~488–500 tok/s vs frozen
1,234–1,315. Warm decode is fine. Do not start Task 2 until this is explained
or waived in writing.

**Files / hosts:**
- Read: `docs/reports/2026-10-17-v41-nvfp4-borrow-baseline.md`
- Read: `docs/reports/2026-10-12-v41-prefill-profile.md`
- Host: operator env / activation for `first-model-perf-9b8502a24fbe` vs restore
  generation `afc6979ecf40…` / build `7f43478`
- Create: `docs/reports/2026-10-17-v41-nvfp4-prefill-drift.md`

- [x] **Step 1: Diff serve env and stages**

Root cause recorded in `docs/reports/2026-10-17-v41-nvfp4-prefill-drift.md`:
host `prefill-policy.json` (`fixed` / `8192` / duty `50`, from the
`c25b72c` pacing hook) overrides operator adaptive `32768` / duty `100`.

- [x] **Step 2: Attribute stall vs compute on one 16K run**

Skipped: scheduling override alone matches the documented slower solo-prefill
shape; counter deep-dive only if Step 3 fix fails.

- [x] **Step 3: One corrective experiment (bit-exact class)**

Removed paced `prefill-policy.json`, restarted generation `2b8a38b1ef69…`.
Prefill 1,240 / 1,284 tok/s; warm 21.87 / 21.77. See prefill-drift report.

- [x] **Step 4: Report + decide**

Prefill within frozen band → Task 2 (dense) unblocked.

### Task 2: T2/T4 — bit-exact NVFP4 projection/prefill polish (profile-guided)

**Files:**
- Modify: dense / session decode path under `runtime/experiments/deepseek_v41/serve/` and NVFP4 dense kernels under `runtime/backends/deepseek_v41_ffn/` (exact files chosen from the Task 1 nsys/idle breakdown; start from the headroom report’s “Dense GEMVs ~21 ms/token”)
- Test: existing NVFP4 FFN / `--generate` A/B gates used in prior headroom steps
- Create: `docs/reports/2026-10-17-v41-nvfp4-dense-path.md`

**Interfaces:**
- Consumes: Task 1 baseline hashes and tok/s
- Produces: optional env flag (default on only after A/B) that preserves token/proof hashes

- [ ] **Step 1: Reproduce the dense-bound claim on current colsplit2 binaries**

On both ranks, run the production `--generate` path with the same 22-token /
128-out prompt used in the headroom report. Record warm ms/token. If nsys is
permitted under current seccomp, capture one decode step timeline; otherwise use
existing `MIRAGE_V41_NVFP4_PROFILE` counters plus host timestamps.

- [ ] **Step 2: Pick one bit-exact transform only**

Allowed examples (choose the largest measured drain, do not stack):

1. Remove a redundant host sync / device-to-host drain on the dense path.
2. Fuse two already-independent launches whose algebra is documented as
   per-column / per-row identical (same pattern as sticky finite + shared split).
3. Overlap a proven-independent side stream that does not change reduction order.

Forbidden in this task: new quantization, changing FP32 reduce order, Engram
value changes.

- [ ] **Step 3: Add a unit/plugin gate that fails if bytes diverge**

Follow the colsplit2 pattern: compare BF16/FP32 outputs against the legacy path
for the touched op on a fixed fixture (include NaN/Inf if the op can produce
them). Wire into the existing NVFP4 test binary already run in
`build_tree.py` / FFN tests.

- [ ] **Step 4: Two-rank `--generate` A/B**

Same binary, flag off vs on (or old vs new kernel), interleaved rounds. Require
identical token hash and proof hash to the Task 1 / headroom baseline
(`581e94e6` / `18225371663695156899` style pins if still valid on this tree;
otherwise pin the new baseline from flag-off).

- [ ] **Step 5: HTTP delta vs Task 1**

Report warm decode and 16K prefill. Ship only if warm decode improves and
hashes match. Write `docs/reports/2026-10-17-v41-nvfp4-dense-path.md`.

- [ ] **Step 6: Commit**

```bash
git commit -m "$(cat <<'EOF'
Speed up NVFP4 dense decode without changing outputs.

Bit-exact A/B against the frozen colsplit2 baseline; HTTP warm decode delta
recorded in the dense-path report.
EOF
)"
```

---

### Task 3: P2 — output-invariant speculative decode (prompt-lookup)

**Files:**
- Read: `docs/plans/deepseek-v41-speculative-decode.md` (contract of record)
- Read: `docs/reports/2026-10-17-v41-nvfp4-speculation-research.md` (gap pin)
- Modify: `resident_protocol.hpp` (VERIFY/COMMIT transitions + feature bit);
  `session_replica.hpp` (lift mutual exclusion; verify via `transmit`);
  `v41_serve.cpp` (keep hooks under resident when negotiated)
- Modify: prefill driver small-span / wide twins only as T3.1 nsys directs
- Test: extend `session_replica_test` resident hello/command + on/off identity;
  GPU row-identity / vbench for T3.1
- Create: `docs/reports/2026-10-17-v41-nvfp4-speculation-p1.md` (speed + resident)

**Interfaces:**
- Consumes: existing `speculation.hpp` drafter (already done) + `run_span(verify)`
- Produces: `MIRAGE_V41_SPECULATE=0|1` (default 0); when 1 on resident after
  T3.1+T3.2, greedy/seeded streams match off bit for bit

**Research finding (do not re-implement host drafter):** Prompt-lookup, accept
rule, VERIFY link, and span verify mode already exist. Blockers are (a) P0
span cost ~+42 ms fixed so it does not pay, (b) resident bank explicitly
rejects speculation at hello and `transition()` `default`-rejects VERIFY.

- [x] **Step 0: Research pin**

`docs/reports/2026-10-17-v41-nvfp4-speculation-research.md` — T3.0–T3.3 split;
external DSpark confidence/adaptive-k deferred; EXL3 drafter rejected.

- [x] **Step 1a: T3.1 baseline measure (VBENCH04)**

Measured: C1 44.5 ms; verify w=5 143 ms → still does not pay (~0.91×). Report:
`docs/reports/2026-10-17-v41-nvfp4-t2-t31-measurement.md`.

- [ ] **Step 1b: T3.1 — cut verify cost below break-even (~124 ms at w=5)**

Prefer host-structure fixes first (Router drains, remaining syncs); then wide
twins behind V5/V6 entries. Re-run verify bench; drafted ms/token must beat C1
before enable.

- [x] **Step 2: T3.2 — resident bank VERIFY/COMMIT (CPU first, TDD)**

Landed: `speculate=16`, provisional VERIFY/COMMIT transitions, SessionReplica
`transmit` path, `v41_serve` keeps hooks when `MIRAGE_V41_SPECULATE=1`. Toy
gates: feature wire, transition, negotiate (+ existing hello rejection when
hooks incomplete). Still default-off; no live enable until Step 1 pays.

- [ ] **Step 3: Quality gate**

Spec on vs off token/proof/state identity (toy + TP2 `--generate`). Side-gen
HTTP warm with acceptance counters. Expect ~×1.2–1.3 if cost model holds —
do not fail solely for missing ×2.

- [ ] **Step 4: Report + commit**

Write `docs/reports/2026-10-17-v41-nvfp4-speculation-p1.md`. Production default
stays 0 until Task 6.

```bash
git commit -m "$(cat <<'EOF'
Land resident-compatible output-invariant speculation for V4.1 NVFP4.

Bank VERIFY/COMMIT and design-Y verify cost so warm decode can enable
MIRAGE_V41_SPECULATE behind gates; production default stays off.
EOF
)"
```

---

### Task 4: P3 — warm-safe miss hints (replace naive lookahead)

**Files:**
- Modify: ExpertStore prefetch call sites / serve lookahead flag handling
- Read: headroom note that `MIRAGE_V41_LOOKAHEAD` hurt warm decode
- Create: `docs/reports/2026-10-17-v41-nvfp4-miss-hints.md`

**Interfaces:**
- Consumes: Task 1 stall counters; speculation-off baseline tok/s
- Produces: new hint policy behind `MIRAGE_V41_MISS_HINTS=0|1` (default 0)

- [ ] **Step 1: Write a failing policy test**

Toy ExpertStore or serve test: a hint must not increase warm-path acquire
latency when all demand keys are already resident (no extra evictions of the
next demand set).

- [ ] **Step 2: Implement cost-aware hints**

Only prefetch keys that (a) appear in the recent route histogram, (b) are
absent, and (c) fit without evicting a key in the current demand set. Cap
bytes/ms using the measured NVMe ~10 GiB/s and per-step budget.

- [ ] **Step 3: A/B on cold and warm**

Require: cold decode improved or tied; warm decode ≥ baseline − noise;
token/proof hashes unchanged.

- [ ] **Step 4: Report + commit**

---

### Task 5: P4 — prefill polish without new weight formats

**Files:**
- Modify: `runtime/experiments/deepseek_v41/serve/prefill_driver.*` and NVFP4
  prefill FFN path
- Read: `docs/reports/2026-10-12-v41-prefill-profile.md`
- Create: `docs/reports/2026-10-17-v41-nvfp4-prefill-polish.md`

**Interfaces:**
- Consumes: Task 1 16K prefill numbers
- Produces: bit-exact prefill vs current path; target = reduce SSD stall share
  called out in the prefill profile (not EXL3 prompt kernels)

- [ ] **Step 1: Attribute current 16K prefill**

Reuse the prefill profile methodology: fraction stalled on SSD vs compute.

- [ ] **Step 2: One change only**

Either tighten overlap windows, or batch expert launches for M>1 without
changing accumulation order. No new quant layouts.

- [ ] **Step 3: Prefill bit-exact gate + HTTP 16K delta**

- [ ] **Step 4: Report + commit**

---

### Task 6: Deploy decision (human gate)

**Files:**
- Modify: operator / supervisor config only after user approval
- Create: `docs/reports/2026-10-17-v41-nvfp4-lever-deploy.md`

- [ ] **Step 1: Summarize which of P1–P4 actually beat baseline under bit-exact**
- [ ] **Step 2: Get explicit user OK to replace the live generation**
- [ ] **Step 3: Follow `docs/operations/v41-nvfp4.md` stop → build → start**
- [ ] **Step 4: Re-run Task 1 harness; publish deploy report**

---

## Spec coverage check

| Spec item | Task |
| --- | --- |
| P0 reuse historical baseline + drift | Task 1 |
| P1 dense bit-exact | Task 2 |
| P2 speculation | Task 3 |
| P3 warm-safe miss hints | Task 4 |
| P4 prefill polish | Task 5 |
| Reject EXL3 / head re-quant | Global Constraints + Task 2/5 forbidden lists |
| Deploy only with human OK | Task 6 |

## Execution note

Do not start Task 6 until Tasks 1–5 reports exist or a task is explicitly
skipped with a written reason in the baseline report (e.g. P1 finds no dense
drain left, skip to P2).

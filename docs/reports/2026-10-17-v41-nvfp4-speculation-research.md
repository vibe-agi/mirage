# V4.1 NVFP4 speculation research — 2026-10-17

Product path: resident TP2 serve (`state_snapshot` bank) on NVFP4 + overlay.
Contract: `docs/plans/deepseek-v41-speculative-decode.md` (output-invariant).
Targets: `docs/reports/2026-10-17-v41-nvfp4-optimization-targets.md` T3 (26–30 warm).

## External inventory (sudoingX / DSpark / vLLM)

Sources: [sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41),
DSpark paper / vLLM PR #47808, christopherowen/spark-ds41f notes.

| Technique | Their stack | Mirage borrow? |
| --- | --- | --- |
| EXL3 drafter + target | Lossy EXL3 pack | **Reject** (product identity) |
| DSpark trained 5-token block + confidence head | Checkpoint-native drafter | **Defer** until prompt-lookup pays |
| Adaptive verify depth / cost table | Schedules k under load | **Later** (ops lever on top of exact verify) |
| Prompt / n-gram style drafting | Not their primary | **Ours** (already in `speculation.hpp`) |
| Wide decode kernels for verify | `exl3_mrow` / MoE batch | **Analogue:** design §8 P1 wide twins |
| Skip experts on low-survival draft rows | Confidence-gated | Partial: resident-only rows ≥1 + invalid mask |

Fair KPI reminder: their ~103 tok/s = EXL3 + DSpark; their ~45 tok/s = EXL3 no-spec.
Our hold is ~22 warm NVFP4 with Expert Fault I/O. Do not chase 103.

## What Mirage already has

| Piece | Status | Location |
| --- | --- | --- |
| Prompt-lookup drafter + accept rule | Done (CPU) | `tp2_serving/speculation.hpp`, `speculation_test.cpp` |
| VERIFY / COMMIT link + pending serve | Done (legacy non-resident) | `session_replica.hpp` `verify` / `resolve` / `take_pending` |
| Env switches | Done, default off | `MIRAGE_V41_SPECULATE`, `_SPEC_K`, `_SPEC_NMIN` |
| Prefill-driver span + verify mode | Done (P0) | `PrefillDriver::run_span` / `span_ffn` / `rollback_span` |
| Serve glue (verify draws + commit) | Done, then cleared | `replica_hooks` sets verify/commit; resident clears them |
| Span FFN fence (no per-layer sync) | Done in span path | `span_ffn` → `fence` / `wait_fence` / `release_set` |
| Joint multi-row (concurrent slots) | Resident only | Separate from speculation |

## Why production cannot enable speculation today

Four hard exclusions, all intentional:

1. **`v41_serve.cpp` (resident branch):** when `resident`, sets
   `hooks.verify/commit = {}` and `max_verify_rows = 0` after building
   `replica_hooks`.
2. **`can_speculate()`:** requires `!hooks_.state_snapshot`.
3. **`SessionReplica::verify`:** `require(!hooks_.state_snapshot, "resident bank excludes speculation")`.
4. **Resident hello (`initial_bank` + protocol tests):**
   - `require(!verify && !commit && max_verify_rows == 0)`
   - Toy gate `resident_hello_rejections` fault `"speculation"` (max_verify_rows=2)
   - Command gate rejects `session_verify` / `session_commit` on the bank path

So enabling `MIRAGE_V41_SPECULATE=1` on today’s live generation fails closed:
`"needs the verify path (this build has none)"`.

## Why P0 alone does not pay (design §8)

Measured int11 vbench (context 0, all-hit): C1 decode ~50.1 ms; M-row span
w=1/3/5 ≈ 92 / 124 / 145 ms → ~+42 ms fixed + ~13 ms/extra row. With V10
acceptance, drafted steps ≈ 53 ms/token vs 50 — **net loss**.

Span path already removed end-of-layer `synchronize` in FFN (fence). Remaining
P1 cost is still attributed to:

1. **Driver / host structure** — Router host drains, per-Expert store mutexes,
   begin_chunk/embed/setup; `PrefillSession::span` still `cuCtxSynchronize`s
   before the span (decode→prefill stream handoff).
2. **Small-M kernel shapes** — attention/FFN/LM-head at M≤5 vs m1 twins.

Design recommendation stands: **Y first** (decode-structured small-span
executor + drop-in wide twins), not Plan capacity-8 (X).

## Ordered T3 work (quality-preserving)

### T3.0 — Research pin (this doc)

Done. Numeric goal unchanged: warm **26–30** tok/s with bit-identical streams;
default env remains 0 until gates pass.

### T3.1 — Pay for verify without resident yet (design Y speed)

Goal: make `run_span(verify)` cheaper than w×C1 so P0→P1 cost model flips
positive on a **non-resident** or harness path (side generation / vbench).

1. nsys one all-hit w=3/5 verify vs C1 (maintenance window): split fixed cost
   into host sync vs small-M kernels.
2. If host-dominated: collapse remaining Router/host drains in verify mode;
   keep row identity gates.
3. If kernel-dominated: land wide twins behind existing V5/V6 entries
   (FP8 GEMV m≤5, NVFP4 expert union, LM head / wo_a rows) with per-row
   bit-exact gates vs m1.
4. Re-measure: drafted ms/token must beat sequential before production enable.

### T3.2 — Resident-compatible speculation (protocol + glue)

Goal: production resident bank can negotiate **and** run VERIFY/COMMIT.

Requires a deliberate protocol extension (not a silent hello change):

1. New bank feature bit (e.g. `speculate = 16`) and/or bank version 3 that
   allows `max_verify_rows ≥ 2` with `state_snapshot` present.
2. `transition()` / encode must accept `session_verify` / `session_commit` and
   update per-slot generation/position / last_drawn like sequential steps.
3. Lift `can_speculate` / `verify` / `initial_bank` mutual exclusion only when
   the feature bit is negotiated on **both** ranks.
4. `v41_serve` keeps verify/commit hooks under resident when
   `MIRAGE_V41_SPECULATE=1` and both ranks advertise the feature; else clear
   (fail closed).
5. Interact with joint decode: speculation stays single-stream; joint warmup
   and cursor stdio still require speculation off
   (`MIRAGE_V41_CURSOR_STDIO=1` already requires `!speculation`).
6. Toy gates: extend `resident_hello_rejections` / command tests; add
   resident+speculate token-stream identity (on vs off) mirroring
   `session_replica_test` speculation cases.

### T3.3 — Production enablement (human gate)

Only after T3.1 pays and T3.2 gates pass:

- Side generation HTTP warm with SPECULATE=1; report acceptance, invalid-row
  truncations, tok/s.
- Token/proof identity vs SPECULATE=0.
- Operator recipe default stays 0 until Task 6 deploy OK.

## Parallel bit-exact work (does not wait on T3.2)

Still the near-term decode/prefill lever while GPUs are busy:

| Item | Status |
| --- | --- |
| Fused large `nvfp4_project_gathered` workspace clear | Source landed; Spark side-tree rebuilt; **GPU gate deferred** |
| Batch projection/quant launches across experts | Next after fuse gate (prefill profile §Next #2) |
| Warm-safe miss hints | Task 4 after T3 or if T3.1 blocked |

## Explicit non-borrows this cycle

- Shipping EXL3 / DSpark drafter weights
- Confidence-head adaptive k before exact verify pays
- Claiming 103 tok/s as acceptance
- Skipping resident protocol versioning (would break hello fail-closed tests)

## T3.2 protocol sketch (provisional rows)

Resident `transmit()` wraps opcodes in `session_bank_command` via
`encode`→`transition`. Today’s `SessionReplica::verify` uses raw
`send_long(session_verify)` and would desync a banked peer. Required shape:

1. Feature bit `speculate = 16` on the hello. **Done.**
2. `transition(session_verify/commit)` with `Bank::provisional_rows`. **Done.**
3. Rank 0 verify/resolve use `transmit`. **Done.**
4. `initial_bank` / `can_speculate` / `v41_serve` keep verify hooks when
   `MIRAGE_V41_SPECULATE=1` (else clear). **Done** (toy negotiate green;
   production default still 0).

## T3.1 measurement (2026-10-17, VBENCH04)

Context 0, all-hit, colsplit2 NVFP4: C1 **44.5 ms**; verify w=1/3/5 **80 / 116 /
143 ms**. Projected with V10 acceptance ≈ **48.7 ms/token** (slower than C1).
Break-even verify ≲ **124 ms**. Detail:
`docs/reports/2026-10-17-v41-nvfp4-t2-t31-measurement.md`.

## Next concrete actions

1. Reduce verify fixed ~36 ms (Router/host drains, then wide twins); re-run
   `MIRAGE_V41_VERIFY_BENCH` until ms/token &lt; C1.
2. Optional: resident+speculate token-stream identity toy before side-gen HTTP.
3. Keep SPECULATE default 0; T1 adaptive prefill hold.

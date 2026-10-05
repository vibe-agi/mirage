# Cached First-Token Latency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Let a cached single-token continuation reach its first scalar operation during a prefill pacing wait while preserving bounded replay, fairness and the currently usable service.

**Architecture:** Add a narrowly classified first scalar Advance to the existing Rust resident actor. The operation uses the native cursor's existing input budget and normal round-robin; unknown replay receives only one input token before returning to paced scheduling. No protocol, CUDA or native arithmetic changes.

**Tech Stack:** Existing Rust/Tokio paused-clock tests, schema3 cursor protocol and existing CPU C++/HTTP integration fixtures.

**Spec:** [Cached first-token requirements](../specs/2026-10-05-v41-cached-first-token.md), extending the approved [delivery route](2026-10-04-v41-delivery.md). Its execution method, local merges and subsequent optimization branches are already authorized; current user service availability and no new long soak remain constraints.

## Global Constraints

- Current live frontend15759422/source2f6d9d6/nativeff1 remains unchanged; no SSH/model requests/service restart by the implementer or reviewer.
- Native `Advance.max_input_tokens=1` is the sole unpaced bootstrap budget. No new setting, protocol field, model math, ownership change or dependency.
- Eligible only at duty<100, after acceptance, before preparation, with zero emitted tokens, keep>0, prompt_len=keep+1, no source fork and no cancellation.
- Keep existing deadline and independent prefill turn unchanged for this scalar operation. State-loss replay after its first Yield is paced.
- Preserve duty100 behavior, writer/read leases, one pinned physical exchange, finite normal round-robin, cancellation and failure semantics.
- No GPU speed, thermal,1M or deployment claim from CPU tests. No24h workload. The task produces a reviewed local candidate, not a replacement of the live service.

## Review Focus

- Logical keep can coexist with lost device state: test a first1-token replay Yield then require pacing for the remainder.
- A burst of cached arrivals can starve a global timer if it is recharged: test unchanged deadline and bounded progress of already eligible long work.
- Forks may require preparation and source leases: test that they keep the ordinary paced budget/path.
- A new1-token budget cannot be validated against4096: test rejection of a reported position beyond keep+1 while preserving legitimate lower replay snapshots.
- Cancellation or timeout while a scalar operation is in flight must retain the single pinned exchange: extend the existing controlled transport tests only where the new path is uncovered.

### Task 1: Implement and prove the bounded cached first operation

**Files:**
- Modify: `runtime/services/deepseek_v41_agent/src/resident_scheduler.rs`.
- Test: `runtime/services/deepseek_v41_agent/src/resident_scheduler/tests.rs`.
- Existing integration references: `runtime/services/deepseek_v41_agent/tests/cxx_interop.rs`, `tests/resident_http.rs` under that crate.

**Interfaces:** Keep public `ResidentConfig`, `ResidentStatus`, `CursorCommand`, native protocol and HTTP contracts unchanged. Add one private eligibility predicate on `Active` (for example `cached_first_step(&self) -> bool`) and consistently use the selected work class for dispatch budget, prefill-turn rotation and pacing accounting. Pass the actual operation budget into the actor's response bound validation; Begin/Cancel have no input advance budget. A different private signature is acceptable only when it preserves that explicit information flow.

- [x] Add paused-time regression `duty_cached_first_step_runs_during_wait`: populate an idle cached slot, perform a timed long prefill on another slot to close the gate, admit a cached one-token suffix, and require an immediate Advance budget1 and first output without advancing simulated time to the gate deadline. Assert the long request still has its original wake time. Run the focused test and preserve its pre-change failure.
- [x] Add `duty_cached_probe_replay_returns_to_pacing`, `duty_cached_probe_does_not_starve_prefill`, `duty_cached_probe_excludes_fork_cold_and_long_suffix`, `duty_cached_probe_validates_actual_budget`, and `duty_cached_probe_retains_pinned_cancel_semantics`. Use actual controlled cursor replies/clock advancement; verify the behaviors in Review Focus rather than mirroring private predicate code. Include duty100's unchanged budget in an existing or focused behavioral test.
- [x] Implement the smallest private actor change satisfying the spec. Keep ordinary prefill classification for prepared replay. Do not alter native files, public health settings, existing request fixtures or arithmetic comparators.
- [x] Run focused scheduler tests through the existing offline locked Cargo build, then the crate's full relevant CPU suite and explicit ignored real-C++ interoperability case once after green. Use the already available build cache; no dependency installation or unrelated CUDA suite. Record commands, exact counts and existing ignored cases. Run `git diff --check`.
- [x] Commit only the scoped source/tests, write the implementation report and obtain independent task review. Record any speculative timing/thermal limitation explicitly; no remote staging.

### Task 2: Close the local candidate and prepare measured follow-up

**Files:** This plan, its SDD ledger, and a concise `docs/research/2026-10-05-v41-cached-first-token.md` evidence note.

**Interfaces:** Consume Task1's reviewed commit/tests. Record final source identity, actual old trace pointers, remaining short-GPU comparison requirements, and the unchanged live frontend identity. Root owns all future service windows separately.

- [x] Reconcile the implementation with raw existing latency evidence. State the demonstrated CPU scheduling change and keep GPU benefit/thermal effect NOT RUN. Identify a short matched warm-cache/long-prefill/cancellation comparison using unchanged input bodies, at least3 repetitions per configuration; do not launch it here.
- [x] Obtain final whole-branch review, archive reports and rulings, merge passing candidate into local main under existing authorization, and remove only this owned branch/worktree. Verify product delta is limited to the reviewed scheduler/tests; the running service stays on its qualified binary.

## Self-review

All requirements map to Task1's behavior tests and Task2's evidence boundary. Eligibility is explicit and the issued budget reaches validation. Pacing debt is neither forgiven nor reset by scalar bootstraps, preventing both unsafe chunk replay and starvation. The single native input token is already supported; no guessed protocol extension is needed. The new branch has one implementation gate and a scoped delivery gate; no long test or operational framework is added.

## Closure

Completed 2026-10-05. Product commit `3c5ca10109b990fe9028bd9323c2fc7bbf03d671`; evidence/plan commit `867faf053fc5de862e4e86aa985f65a7751897b3`. Both task reviews and the independent final whole-branch review approved C0/I0/M0. Final evidence:199 CPU passes,0 failures,10 existing opt-in ignores; the real C++ cursor opt-in additionally passed once. The focused old-source RED is preserved.

Local main fast-forwarded to the reviewed branch. Its complete runtime tree `ec8a0d4a18ed3f11ecc98982e2107be24f846b54` matches the tested product commit; no source change required repeating those suites. The owned `codex/v41-cached-first-token-20261005` branch and worktree were removed after preserving their ignored evidence. Other worktrees were left intact; no remote push occurred.

Review/log/ledger archive: `/home/developer/.cache/mirage-ops/v41-delivery-20261004/reviews/cached-first-token-final-20261005/2026-10-05-v41-cached-first-token/`. The ledger explicitly resolves all four final declined judgments: candidate GPU performance, heat/frequency, hardware exactness and new capacity/endurance remain unmeasured. The live1M service stays on frontend15759422; no model request, deployment or restart was introduced by this local plan. A separate short matched comparison remains the next runtime step, as described in the [evidence note](../../research/2026-10-05-v41-cached-first-token.md).

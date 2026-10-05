# HTTP Native Concurrency Admission Check Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for implementation and independent review. Steps use checkboxes.

**Goal:** Replace a timing-dependent concurrency precondition with explicit, observed native admission so ARM validation can reliably gate the cached-first performance comparison.

**Architecture:** A test-only gate holds one real C++ exchange response while the scheduler accepts the second application request. The positive and deliberately delayed-admission cases share the actual HTTP/SSE workload and retain bounded native command/event evidence; product scheduling is untouched.

**Tech Stack:** Rust/Tokio test support, existing C++ arithmetic child, loopback HTTP, offline ARM cargo tests.

**Spec:** [Admission contract](../specs/2026-10-05-v41-http-admission-check.md).

## Global Constraints

- Keep real loopback HTTP, real C++ child, distinct4096-character prompts,64outputs, quantum32,duty100, default preprocessing1 and existing SSE checks.
- Positive: both submitted before first Advance, both actual Begins before first Advance, two native producers before firstDone. No weaker assertion or timing sleeps.
- Delayed counterexample: first token-free Yield position3072, second submitted before release, both Begins before firstDone, alternating eligible Advances, both streams complete, only one native producer before firstDone.
- Test support only; no product/native arithmetic/configuration changes, dependencies, GPUrequest, service stop, fill/soak/model swap or push. Root alone stages/runs ARM CPU commands.
- Preserve original failing gate and both passing instrumented observations. Do not claim the untraced original run's exact cause proved, a GPU speed win, or alternate-weight quality from these checks.

## Review Focus

- A gate waiting for a second native Begin deadlocks a single transport lane: release on actual application admission, bounded, then verify native order from trace.
- A lost notification or failure must not leave a child indefinitely held: bounded state-bearing synchronization and explicit shutdown handling.
- Public buffering cannot prove native concurrency: retain token/Done native assertions independently of both SSE streams finishing.
- Head-start counterexample must not be trivially sequential: prove second Begin before firstDone and alternation while both eligible.
- Test wrapper changes must not silently gate other consumers: default constructor behavior unchanged; existing interop tests remain applicable.

### Task 1: Implement deterministic real-HTTP admission gates

**Files:** Modify `runtime/services/deepseek_v41_agent/tests/cursor_common/mod.rs` and `runtime/services/deepseek_v41_agent/tests/resident_http.rs` only.

**Interfaces:** Existing `TracedCpp::new` and tuple trace consumers remain compatible. Add explicit opt-in first-request gate modes (Accepted / token-free Yield position3072), bounded gate-entered/release control and command metadata sufficient to check Begin/Advance/native Done order. Use public `Engine::resident_status()` to establish the second application submission, without production hooks. Tests are `http_sse_concurrent_progress` and `http_sse_late_admission_explains_missing_native_overlap`.

- [x] Preserve failure-first evidence: implement the delayed-admission diagnostic with unchanged native-progress requirement and demonstrate its failure, then retain it as an explicit counterexample asserting the observed admission/round-robin/one-producer facts. Root performs ARM runs if local toolchain cannot execute actual child.
- [x] Gate the existing positive test before any Advance, explicitly verify two submitted requests and two native Begins before advancing; retain its two-native-producer assertion and SSE semantics. Bound all waits; do not sleep or expand workloads.
- [x] Run relevant local tests if an existing CPU toolchain is available; otherwise compile/run only through root-owned staged ARM checks. Record RED/GREEN, source/harness hashes and limits. Commit scoped test files, obtain independent task review; any issue is fixed before Task2 acceptance.

### Task 2: Validate on ARM and close with evidence

**Files:** This plan, `docs/research/2026-10-05-v41-http-admission-check.md`, `docs/research/2026-10-05-v41-drowzeys-overlay.md` and relevant performance-report status.

**Interfaces:** Consume reviewed Task1 and saved scratch traces under `/home/developer/.cache/mirage-ops/v41-cached-first-measure-20261005/cpu-diagnostic`. Root stages exact source/test hashes in an isolated CPU tree; production service and original failed artifacts remain unchanged.

- [x] Root runs changed HTTP cases and actual-C++ interop on ARM once after final fix. Verify source product tree unchanged, childSHA4785924ee378b2ae15b57f0dfe112b2f67aad5f19f93702b956ba5b123ed3a9e; no model load. Missing or timed-out case is not PASS.
- [x] Publish native ordering/head-start evidence and what it establishes; retain original failure and targeted/group instrumented passes. Explain how the fixed prerequisite will be used by the next short comparison without manufacturing a passing original build receipt.
- [x] Record complete drowzeys native artifact download,1091589280bytes/fullSHA5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5/header52layouts, isolated path and no runtime/quality claim; update research status after the terminal maintenance windows.
- [x] Obtain final independent review, merge passing owned test/docs work locally, archive evidence and remove only this branch/worktree. Prepare the next short GPU comparison from reviewed gates; do not rerun long workloads.

## Self-review

Task1 owns only test synchronization/trace and its causal evidence. Task2 consumes exact source and gates remote execution without production changes. Positive and delayed cases independently reject the most important false concurrency conclusions. All waits, single-lane dependencies, ordinary wrapper consumers and evidence boundaries are assigned checks. Existing baseline tests are reused from the unchanged parent; the observed ARMfailure is the explicit issue being investigated, not a green baseline claim. Continued implementation/localmerge follows existing user authorization.

## Closure

Final whole-branch review d3bb389..a08abfa: C0/I0/M0, ready to merge. Exact tested implementation remains1e036b8; subsequent changes are documentation only. Full local200PASS/10existingignored and actualARM10PASS evidence apply to the unchanged source. Root accepts each explicit review boundary below without extending qualification. Review and ledger archive: `/home/developer/.cache/mirage-ops/v41-delivery-20261004/reviews/http-admission-check-final-20261005`. The next bounded GPU attempt consumes these checks separately; no GPU outcome follows from this merge.

# V4.1 Concurrency Balance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for fresh task implementation and independent review. Root alone executes SSH/service/model effects. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Separate active request concurrency from retained histories and measure the first useful concurrency balance without presuming eight is best.

**Architecture:** Add one optional frontend admission limit while keeping native slots, arithmetic and the selected four-history package fixed. Reuse the accepted diverse workload and compare active 1/2/3/4 before designing an upper-range memory/capacity change. Preserve actual queue, history and operating evidence.

**Tech Stack:** Rust/Tokio scheduler and tests; existing Python operations/analyzers; Markdown/JSON. No new dependencies or downloads.

**Spec:** docs/superpowers/specs/2026-10-06-v41-concurrency-balance.md

## Global Constraints

- Eight is the exploration ceiling, never a fixed target. This plan measures active1/2/3/4 on four1048576-position histories; native5..8 and the global balance remain OPEN.
- Optional MIRAGE_CURSOR_MAX_ACTIVE resolves against actual native capability; unset preserves behavior. No arithmetic, protocol, package, dependency or generic-default changes.
- Only Root performs remote/build/service/model effects; agents are local CPU/source/review only. Prior frozen evidence and private SDD archives are immutable; private SDD files never enter git.
- Hardware fixes overlap0/threshold3072/q4096/duty50/workspace32768/stream192, selected drowzeys overlay and accepted native build. Below85C, at least8GiB available, no new thermal/boot/link/OOM.
- No new full1M fill, ultra-long round, soak, int12 restoration, download, push, reboot, firmware, power or clock change. Public deployment defaults to the official model. Qualification gaps remain explicit.

## Review Focus

- A cancelled but unacknowledged native cursor still consumes the cap; test held cancellation before a waiting Begin can occur.
- Lowering active concurrency must not delete histories or exclude higher slot indices; test four owners retained and reused with limit one.
- A frontend admitted-count reduction must also bound body/tokenizer reservations and receiver-retained permits; test overload, terminal-before-drain and direct Engine validation.
- Queued owner/lease conflicts, deadlines or transport loss must not stall an otherwise eligible request or release native ownership early; drive actual controlled operations under a cap.
- Asynchronous admission order, early EOS or an unclosed rank must not create a false speed winner; negative analyzer fixtures cover ordering/attribution, actual useful work, missing latency and incomplete closure.

### Task 1: Implement and verify independent active concurrency

**Files:** Modify `runtime/services/deepseek_v41_agent/src/resident_scheduler.rs`, `src/serving_config.rs` and `src/main.rs` (the latter two relative to the same service); modify `runtime/services/deepseek_v41_agent/src/resident_scheduler/tests.rs`; create `runtime/services/deepseek_v41_agent/src/resident_scheduler/tests/active_limit.rs`; modify `docs/operations/v41-cursor-serving.md`. Any other compile-required ResidentConfig literal update must be narrow and reported.

**Interfaces:** Consume existing native `CursorCapabilities.max_active` and slots. Produce `ResidentConfig.max_active: Option<usize>`, crate-visible `resolve_active_limit(&self, native_max_active: usize) -> Result<usize, String>`, env `MIRAGE_CURSOR_MAX_ACTIVE`, health `ResidentStatus.active_limit: usize`, checked `active_limit + EngineConfig.max_queue` admission, and cap-aware Actor admission/fairness with unchanged allocated histories. No fixed value eight in this generic API.

- [x] **Step 1:** Add focused tests in the new child test module using existing fixture/job/Harness helpers. Test `active_limit_bounds_live_begins_and_admission` (four slots, cap2, queue2: four admissions, fifth overloaded, two native live before retirement); `cancelling_cursor_holds_active_limit_until_ack`; `active_limit_retains_all_idle_histories` (cap1, four owners, reuse the high-index slot); and retirement/queue/deadline/failure/lease/receiver-drain cases from the spec. Add environment/direct-construction/status tests for unset, explicit1/2/3/4, zero, empty, negative, malformed, overflow and above-native values; serial ignores the new setting. Reuse existing tests when they already prove an invariant at a lower cap instead of duplicating them.
- [x] **Step 2:** Run the focused Rust tests and capture RED. Missing API compile failure is valid first RED; once it compiles, the held-command behavior tests must be observed to exercise the cap. Use the installed cached Rust toolchain and dependencies; no installation or network.
- [x] **Step 3:** Implement the exact interfaces. Validate through both `CursorModeConfig::validate_backend` and direct Engine construction; resolve/store one effective limit for status, admission and Actor. Check live count before Begin and bound Begin fairness by that limit. Preserve one pinned exchange, protected owner/source leases and authoritative cancellation retirement; keep all slot mirrors. Document the new setting and admission formula with queue-inclusive latency and no unmeasured default claim.
- [x] **Step 4:** Run focused tests GREEN, then the service's applicable CPU suite once using its existing CPU backend fixture where required; report any unchanged ignored/environment-dependent cases accurately. Check formatting/diff and self-review. Do not rerun unrelated native/GPU suites.
- [x] **Step 5:** Commit source/tests/operator docs, record commands/results and limitations in the paired private report. Independent task review must approve spec compliance and quality before Task2 freezes a source identity.

Task1 complete: source `bfad90b8738298eca40ad003e5e0f8dd8d9c519a` plus comment fix `dee802a7f0df3d2d0e1526fca31f74d9c88119a7`; 63 scheduler tests and the configuration test passed, applicable CPU suite207 passed/0 failed/10 unchanged ignored. Independent task review and scoped fix review approved C0/I0/M0. Hardware measurements, lower-cap public HTTP qualification and native5..8 remain open; no speed recommendation has been made.

### Task 2: Freeze the finite concurrency measurement and frontend build

**Files:** Create owned operations inputs under `/home/developer/.cache/mirage-ops/v41-concurrency-balance-20261006`: `deployment-recipe.json`, `build-frontend.sh`, `analyze-concurrency-balance.py`, `test-concurrency-balance.py`, `task2-operations-manifest.json`, `commands.md` and only required adapted helpers/fixtures from `/home/developer/.cache/mirage-ops/v41-prefill-overlap-20261006`. Update this plan's progress. Do not modify prior inputs.

**Interfaces:** Consume Task1 reviewed source, existing accepted native/model/tokenizer identities and `initial-pair-observation.json`. Produce exact source/frontend build and load bindings, retained4 slots plus effective active-limit checks, fresh cases `balance-ref`, `balance-screen-4`, `balance-screen-1`, `balance-screen-3`, `balance-screen-2`, `balance-confirm-1`, `balance-confirm-2`, `balance-confirm-3`, `balance-confirm-4`, ports19201..19209 and remote root `/home/null/mirage-concurrency-balance-20261006`. All case limits are immutable; only the lower confirmation case authorized by the completed screen may run, followed by confirm4. Root approval receipts bind all effects/analyzers. Keep expected frontend source/tree/archive/build-script identity in the frozen recipe; actual build output is a separate `frontend-build-accepted.json` receipt checked against that recipe and independently observed executable hash before any load, not a placeholder hash or an edited recipe. Analyzer CLI `--reference`, `--case CASE`, `--screen`, `--confirm` emits exclusive proof-bound receipts, validates predecessors and never executes remote actions. No new native build is needed.

- [x] **Step 1:** Hash/reuse immutable diverse bodies and accepted arithmetic/model/profile; prepare offline ARM frontend build source bundle and exact command sequence. Reuse existing build tooling only after checking source/toolchain/input ownership; staging/build/service commands remain unexecuted. All controller launches use an absolute script path from the outset. Maintain exact paused legacy-guard and owned-pair stop prerequisites.
- [x] **Step 2:** Add RED tests for wrong effective cap/slot count, default-versus-explicit4 equivalence, cap including cancellation, missing/contradictory native timing/order, changed useful work/cache identity, missing rank closure/terminal, early-EOS actual counts and no-content timing, overload misreported as throughput, and decision/confirmation/predecessor failures. Use bounded post-stop `docker logs --timestamps` with exact event-body correspondence to collected bare stdout and native accepted/refused/terminal ordering; no new inline performance observer. Public monotonic timings include queueing; Docker timestamps are capture observations, not pure queue or GPU timing. Do not treat barrier release as frozen order or same physical slot as same logical cache.
- [x] **Step 3:** Adapt the accepted reference/40-request measurement and finite controller minimally, preserving exact outputs/history/stops and operating acceptance before successors. `balance-ref` runs the accepted bounded reference using explicit cap4 and the new frontend, comparing with accepted overlap0 references. Screening order4/1/3/2 and conditional selected/4 confirmation, scoring, elapsed/fairness bounds, EOS and failure policy are exactly those in the spec. Keep cap1 queue waits within existing deadlines; do not change work or pacing per cap.
- [x] **Step 4:** Run focused analyzer/helper tests GREEN and compile changed Python helpers; freeze safe regular-member archives, diff/origins, every input hash and executable commands. Record remaining actual-run obligations. Independent task review precedes Root approvals and any build/staging; source tests do not qualify model operation.

Task 2 local preparation frozen at frontend source `d61563e0bc5d8a9daecb166fc8ce83aee25bacb2` (tree `d11dbf4220818f4a8b020e2ed3dd2fe6bb1000eb`). Focused CPU contracts and reuse of prior evidence validate preparation only. Independent task review, Root approvals, actual offline ARM frontend build/CPU checks, new reference, screening and conditional confirmation remain unexecuted. The new executable identity must come from the later proof-bound build receipt; no hardware result or lower-limit recommendation is claimed.

Task 2 fix1 addresses the independent review’s C0/I3/M0 findings: frozen reference-name/kind entry checks, separately pinned collection-receipt reopening with unchanged member coverage, and complete manifest/member approval checks at the shared stage/build entry before effects. Nine focused producer/consumer/entry regressions pass; preserved reviewed inputs are immutable. Corrected operations are refrozen for scoped re-review; Root effects, approval receipts and all actual build/measurement obligations remain unexecuted.

Task 2 build correction: Root staged both ranks, then invalidated the first ARM frontend build before any model start because copied Cargo artifacts returned the old executable and omitted the new active-limit tests. An additive build2 package now prepares owned-package-only offline cleaning/recompilation, seven required listed/passing tests, independent changed executable validation, preserved original receipts/binary, explicit supersession and narrowly gated unchanged consumer commands. Eleven targeted correction tests pass; original frozen inputs/approvals/first-attempt evidence remain immutable. Scoped review, actual corrected build/publication and all reference/measurement obligations remain pending.

### Task 3: Execute, report and integrate the measured result

**Files:** Root receipts in the owned operations root; create `docs/reports/2026-10-06-v41-concurrency-balance.md` and `.metrics.json`; update this plan's progress and only evidence-supported interpretation in `docs/operations/v41-cursor-serving.md`.

**Interfaces:** Root consumes Task2 reviewed immutable recipes; emits actual frontend build/load/reference/case/selection/stop receipts. Fresh reporter derives sanitized public results from these proofs, distinguishes lower-range recommendation from untested upper range and keeps remaining goal gates OPEN.

- [ ] **Step 1:** Root approves exact reviewed files, rechecks current guard/pair, stages/builds the frontend, verifies actual identities and runs the finite reference. Stop on any correctness, ownership or operating failure; collect the same case and preserve evidence.
- [ ] **Step 2:** Root measures four screening cases once, enforcing each acceptance before its successor. Evaluate only the complete screen; if it selects a lower cap, run the single candidate/4 confirmation pair. No retry for a winner and no additional knob or workload. Actual failures or missing evidence yield rejected/inconclusive status rather than fabricated metrics.
- [ ] **Step 3:** Fresh reporter publishes actual aggregate/per-request speed, phase and queue-inclusive latency, stream gaps, cache/replay work, admission order, error counts and both-rank operating ranges. Report fixed allocated capacity and actual active cap separately. Choose only the prescribed tested lower-range recommendation; explicitly state 5..8 untested, no filled1M/soak/client-overlap qualification, and the evidence needed for the subsequent native-capacity comparison.
- [ ] **Step 4:** Independent task and whole-branch reviews, actionable fixes, authorized local integration, private evidence/ruling archive and cleanup of only this owned branch/worktree. Overall goal remains active.

## Self-review

The runtime control is independently useful and testable. Task2 consumes its exact env/status/API semantics without requiring a native change; Task3 supplies actual evidence that source tests cannot provide. All five review-focus conditions have named behavioral or negative analyzer coverage. The spec deliberately isolates lower-range scheduling from the optional eight-history memory tradeoff, preserves the user's ceiling and does not claim an optimum over untested counts. Existing continuous authorization and selected SDD/local-merge workflow apply without another approval round.

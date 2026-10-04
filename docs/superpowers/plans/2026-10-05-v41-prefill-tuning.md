# V4.1 Concurrent Prefill Tuning Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for any resulting product implementation; controller-only experiments below use existing reviewed configuration. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recover useful long-context prefill speed while keeping each concurrent main/child/independent session's actual 1M capacity, exact outputs and bounded progress.

**Architecture:** Keep the reviewed one-lane resident engine and HTTP scheduler. First measure existing quantum and prefill I/O switches one variable at a time. Product changes require a separately scoped implementation task and independent review; do not mix them into this configuration experiment.

**Tech Stack:** Existing C++/CUDA/Rust TP2 binaries, controller-owned HTTP fixtures, native traces and paired host telemetry; no dependency changes.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections5/9; `docs/superpowers/plans/2026-10-04-v41-delivery.md`. This follows the approved HTTP concurrency plan and continuous performance-optimization authorization.

## Global Constraints

- Each actual Plan remains1048576, physical lane1; preserve exact arithmetic, speculationoff and resident state ownership. No aggregate-capacity claims.
- No production promotion, main merge, model replacement download or hardware clock/power changes during experiments. Current int12 rollback capture remains intact; client setting131072 until qualification.
- Change one existing setting per experiment. Fresh model process, same bodies, output budget, sampling, two-slot expert budgets, placement and fixture order; record remaining cache/temperature variability. One pass selects candidates, repeated matched trials establish performance.
- Stop the pair at85C, available memory below8GiB, new thermal counters, boot/link/health loss; preserve incomplete/failing evidence. Do not disguise paced runs as continuous acceptance.
- Native token IDs, completion position/digest, public content and per-request progress must match the256baseline. Faster aggregate throughput cannot replace short-request latency measurement.

## Review Focus

- Bigger prefill blocks may monopolize the lane: compare short-request P95/P99/max token gaps and first token, not just long TTFT.
- Enabling prefetch may increase I/O, temperature or temporary memory: measure both hosts and retain high-water data.
- A chunk boundary may alter checkpoint/CED behavior: exact native/public output comparison is mandatory.
- Short bodies cannot prove filled history: rerun two independent512K/1M histories using the selected configuration.
- Historical int12 settings differ: use the current256candidate as the controlled baseline; prior int12 timings are context only.

## Task1: Identify and measure existing configuration choices

**Files:** Read-only product source; create experiment receipts under `/home/developer/.cache/mirage-ops/v41-http-concurrency-20261005/`, including `PREFILL_INVESTIGATION.md`, named gate directories and configuration manifests.

**Interfaces:** Inputs are reviewed runtimeff1a019, immutable16053/38-token HTTP bodies and256baseline traces. Outputs are exactness/operating verdicts, TTFT, token gaps, phase timings and selected configuration with stated tradeoffs.

- [x] Record the256baseline: mixed TTFT42.523s, isolated51.848s, no prompt reuse, exact isolated/concurrent output; first actual two-history32768checkpoint216.485s. Stop that incomplete long attempt to investigate before continuing1M.
- [x] Trace quantum through Advance, layer prefill, checkpoints and I/O. Independent read-only investigation finds256 below3072 prefetch threshold and63 vs4 calls for16053input at256 vs4096. Work-count estimates are not measured speedup.
- [x] Run `http2-quantum4096` with only `MIRAGE_CURSOR_QUANTUM=4096`, phasesisolated/flush/concurrent. Preserve the256input bodies byte-for-byte and compare cross-configuration native outputs, as well as within-run exactness/interleave.
- [ ] If the quantum experiment remains exact and materially faster, at fixed selected quantum test `MIRAGE_V41_PREFILL_OVERLAP=1`; then separately `MIRAGE_V41_PREFILL_LOOKAHEAD=1`. Each switch needs its own named receipts and comparison. Skip an option only with a recorded reason.
- [ ] Repeat the selected configuration and baseline sufficiently to report variability; include decode/short-turn costs. If existing configuration is insufficient, write the smallest evidence-backed product task with RED/GREEN test and independent review before changing code.

## Task2: Complete business-capacity acceptance and handoff

**Files:** Current HTTP plan, execution ledger, `PERFORMANCE_REPORT.md`, actual capacity fixture and gate results.

**Interfaces:** Consumes the exact, measured configuration fromTask1; produces genuine two-history512K/1M checkpoints and overflow/replay evidence, or an explicit failing result with retained partial histories.

- [ ] Fill two actual independent growing HTTP histories through524288 and1048576 total tokens per history, with exact tokenizer counts and16output reserved. Check native positions, outputs and progress; no deliberate cooling sleeps in the continuous attempt.
- [ ] Refuse one-token output-budget overflow without damaging the other full history; verify main/child full-history replay and exact final state. Distinguish role replay from an additional independent full fill.
- [ ] Restore original int12 after the window, verify binary/environment identity and real HTTP generation under paired telemetry; publish the actual offline interval. Do not claim the candidate is production-ready before the remaining delivery gates.
- [ ] Update the HTTP plan's merge gate using actual evidence, archive all reviews/rulings before own cleanup, then continue real Claude Code, quality, matched performance and2h/24h delivery acceptance on fresh optimization branches as needed.

## Self-Review

This plan covers the newly measured prefill bottleneck without resuming parkedS0 or changing the accepted1M/concurrency goal. Existing user authorization covers controlled service windows and continuous optimization; execution remains the selected controller plus delegated implementation/review method. Configuration trials do not change product source. Actual filled capacity and service restoration remain explicit requirements, and incomplete long runs cannot satisfy them.

## Experiment Checkpoint — 2026-10-05 07:14 SGT

4096quantum passes within/cross-config exactness; isolated/mixed16K TTFT17.014/16.476s versus256baseline51.848/42.523s, but maxshortgap4.064s versus1.461s. Overlap1 also passes,17.207/15.838s and4.089s maxgap; benefit not established beyond one trial. Lookahead1 startup trial FAILED after Head unexpectedly rebooted; last Head sample56C with zero thermal counters, cause unknown. Candidate pair is stopped; originalint12 restored and actual32-tokenHTTP checked, bothSM2405MHz/no new throttling. Preserve failure; do not repeat unchanged lookahead. Continue filled capacity in a fresh window with already tested plain4096quantum and lookahead0. Matched repetitions and remaining stability gates stay unfinished.

## Task3: Qualify the existing real-client scenarios against equal resident slots

**Files:** Modify only the owned qualification copy `/home/developer/.cache/mirage-ops/v41-prefill-capacity-20261005/claude-harness/v41_e2e.py`; create `resident_checks.py` and focused `test_resident_checks.py` there if that keeps the check logic separate. Preserve the original `/home/developer/.cache/mirage-ops/v41_e2e.py` and product source. The existing copied proxy changes only upstream credential injection from process environment; client prompts and six-session business assertions remain fixed.

**Interfaces:** Existing `check_subagents(reqs,last,note)`, `check_long1m(reqs,last,note)`, `check_bigsub(reqs,last,note)` consume recorded HTTP/service rows plus initial `SERVICE` health. For `SERVICE.resident` use actual equal-capacity resident checks; legacy service checks remain unchanged. Native trace receipts may be supplied to a separate post-run validator without altering request payloads.

- [ ] Pin negative/positive fixtures before adapting checks: dynamic valid slot IDs must pass; missing agent work/wrong answer/HTTP failure/out-of-range slot must fail; serialized execution must not count as proven concurrency. A resident child past128K should continue without the legacy128K refusal/compaction expectation. Legacy check outcomes remain unchanged.
- [ ] Implement resident-specific checks without demanding fixed main slot0, child slots>=1, or guaranteed fork hit for an active source. Preserve correct answers, real three-agent/required-turn evidence, full reported capacity, and cache-resume evidence where the workload guarantees residency. Separate native interleave proof from business pass when trace is unavailable; never infer concurrency from connection count. Long client scenarios are~180–200K, not a claim of actual1M input.
- [ ] Run focused fixture tests locally, record exact changes/provenance and receive independent scoped review. No remote/model requests during the ongoing capacity gate.
- [ ] After capacity acceptance, run the six actual Claude Code scenarios (`cc-report`, `cc-bugfix`, `cc-resume`, `cc-aux`, `cc-subagents`, `cc-20turn`) plus revised long main/child scenarios in fresh isolated workspaces/homes. Record real client version, outcomes, prompts/tokens/tool calls, per-request timing and native/public correlation under paired GPU telemetry.

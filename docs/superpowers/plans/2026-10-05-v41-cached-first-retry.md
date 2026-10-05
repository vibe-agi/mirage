# Cached-first Hardware Comparison Continuation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for independent task and final review. Root alone implements operational adapters and executes SSH/service actions, as in the prior approved hardware plan. Steps use checkboxes.

**Goal:** Complete the six frozen short GPU comparisons and determine whether the reviewed cached-first candidate improves useful latency without correctness or cancellation regressions.

**Architecture:** Reuse the reviewed measurement, paired controller and handoff helpers. A narrowly reviewed root preparation script archives the terminal attempt and publishes the existing build with explicit composite CPU qualification; current service remains running until a fresh capture starts a bounded measurement window.

**Tech Stack:** Existing Python SSH/receipt tooling, ARM Rust release, native TP2 backend, fixed HTTP/SSE/native traces.

**Spec:** [Continuation contract](../specs/2026-10-05-v41-cached-first-retry.md), incorporating the unchanged original workload/threshold specification.

## Global Constraints

- Original case order A1,B1,B2,A2,A3,B3; all six required for a comparison verdict. No retry or discarded failed sample.
- Each window1500seconds, restoration reserve450seconds, complete-case admission480seconds; at least930seconds remaining to admit a case. No long fill/soak or automatic promotion.
- Official weights/nativeff1a019,4x1048576,q4096,duty50 and frozen inputs remain unchanged. Candidate product3c5ca10; fixed CPU test source1e036b8.
- Preserve original failed build exit101; separate qualified binary SHA1cddd6f4455b781911c22366453831d00e412cc94ea648856fd5c572cf4e55a2.
- Root only remote mutations; no credentials in public logs, no source change in reviewed runtime helpers.

## Review Focus

- A successful release followed by a failed test must not become a forged successful build receipt: Task1 joins exact product hashes and separately retained new checks.
- A partial authority archive must not erase restoration evidence or invite blind re-execution: Task1 exclusive paths, hashes, fsync and explicit terminal receipts.
- A used case/epoch must not be reused: Task1 checks exact containers, directories/intents and active helpers; Task2 preserves each terminal sample.
- Case preparation and cleanup count toward admission: Task2 uses480seconds derived from actual subprocess bounds, preserves reserve and records actual elapsed time.
- Unknown test-rank cleanup cannot overlap a baseline restart: Task2 uses unchanged `Handoff.restore` ownership/stop checks and leaves explicit recovery-pending if they fail.

### Task 1: Prepare reviewed authority renewal and CPU-qualified candidate

**Files:** Operations directory `/home/developer/.cache/mirage-ops/v41-cached-first-retry-20261005` (PP): `prepare-window3.py`, `restored-reference-window3.py`, `EXECUTION.md`, review/hash records; this plan/spec. Existing operations root (OP) `/home/developer/.cache/mirage-ops/v41-cached-first-measure-20261005` remains the immutable helper/case location.

**Interfaces:** Consume archived admission final review, actual ARM source/hash/trace records and OP's terminal window2 receipts. Produce `preparation-completion.json`, archived authority, a separate remote `frontends/B/frontend-build-manifest.json`, fresh `Handoff.capture()` authority and adapter-input hash receipts. Existing `Handoff.pause/restore/resume` and `compare.assess_run/compare_runs` are unchanged.

- [x] Write exact root preparation/operation recipe; syntax-check scripts and embedded remote payload, verify frozen helper and source/log hashes. Correct the saved-reference generator/list wrapper without changing the request or expected result.
- [x] Obtain independent review of preparation script, composite CPU evidence and execution recipe before any remote publication/archive or service action. Findings are fixed together and scoped reviewed.
- [x] Root executes preparation once, inspects both terminal receipts, then captures fresh running service authority and verifies adapter launch inputs byte-for-byte against that capture. Record private-file hashes without contents; no model request or service stop in this step.

### Task 2: Measure, restore and publish the actual outcome

**Files:** `docs/reports/2026-10-05-v41-cached-first-comparison.md`, final business report status, this plan, SDD ledger and PP/OP raw receipts.

**Interfaces:** Consume approved Task1 hashes and fresh capture; use unchanged `run-http-gate.py CASE cached-first 180`. Each terminal case supplies seven raw operating artifacts copied under its `cached-first/operating/`, a hashed `operating.json` and pure saved-evidence assessment. Public reference uses the fixed Task1 wrapper. Performance verdict requires all original coverage and thresholds.

- [x] Root checks fresh identity/idle and starts a new monotonic1500-second window before the first guard pause attempt. Stop only the captured pair after pause proof, then execute eligible unused cases in order while retaining the450-second restoration reserve.
- [x] Inspect each case's exit, native/HTTP exactness and operating assessment before admitting another. A timeout polls the same live handle; do not start a replacement. Preserve every failure and used epoch.
- [x] Restore the captured1M/four-slot service even after a performance win, verify the frozen reference, resume the same guard and confirm fresh checked telemetry. Record actual outage, remaining coverage and any recovery limit.
- [x] Once all six samples exist, run the unchanged pure comparison and report sample/median metrics and tradeoffs. If coverage is partial, publish it as partial and prepare a distinct bounded continuation without changing acceptance.
- [x] Independent final branch/evidence review; merge passing owned docs locally and archive/clean only this owned worktree. Candidate promotion or overlay deployment requires its own business evidence.

## Self-review

Task1 owns every new operational mutation and its concrete recipe; Task2 reuses reviewed lifecycle/client/assessment primitives and consumes exact receipts. Each review focus maps to a named check or actual runtime observation. Existing local200/ARM10 and prior unchanged product groups are not rerun just for documentation. User authorization and selected SDD execution method remain in force.

## Execution outcome and user steering

Task1 executed and verified; Task2 runtime is complete. Window3 A1/B1/B2 and window4 A2/A3/B3 all pass. Unchanged compare_runs returns correctness/operating/performance PASS; no deployment. Windows843.342s/970.963s restored/reference/resumed. Exact pre-completion approved plan/spec bytes are preserved in PP/closed-execution-inputs with matching hashes; original approval records remain historical execution evidence and must not be reused after this plan closure. Final branch review C0/I0/M0 passed for a838cbc..0cb4b00; local merge and owned-worktree cleanup follow.

User now explicitly permits continuous maintenance and does not require repeated original-service restoration. Next plan prioritizes deploying drowzeys native overlay, qualifying this frontend with it, then deeper1M/concurrency/prefill/decode/expert/two-rank optimization and productizable open-source deployment; public/default deployment documentation targets official original. This updates future work, not the thresholds or evidence for the completed six cases.

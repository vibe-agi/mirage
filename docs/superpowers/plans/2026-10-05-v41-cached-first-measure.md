# Cached First-Token Hardware Comparison Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for implementation and independent task review. Root alone performs remote operations. Track steps with checkboxes.

**Goal:** Measure the reviewed cached-first-operation candidate on both Sparks using a short reproducible workload, then restore the usable1M service.

**Architecture:** A focused client/assessor composes frozen existing HTTP/native qualification helpers. A minimal identity-aware handoff pauses and resumes the current passive controller around existing per-case guarded GPU runs. Product code/native arithmetic remain frozen.

**Tech Stack:** Python standard library, existing HTTP/SSE/native trace helpers, offline Rust ARM build, Docker/SSH and pidfds.

**Spec:** [Short hardware comparison](../specs/2026-10-05-v41-cached-first-measure.md), implementing the approved [candidate follow-up](../../research/2026-10-05-v41-cached-first-token.md).

## Global Constraints

- Baseline frontend15759422/source2f6d9d6, candidate product3c5ca10, nativeff1a019, official weights/tokenizer,4x1048576 states,q4096,duty50,speculation/overlap/lookahead off.
- Three repetitions/version, order A1,B1,B2,A2,A3,B3; identical frozen bodies/cache preparation. Missing coverage or any failed repetition is not PASS.
- Win: all exactness/coverage/operating checks; median warm TTFT>=20% lower; median long elapsed<=10% higher; cancellation retirement<=1s. Preserve every sample.
- All remote effects belong to root after helper review. No implementation/review agent SSH, model request, service signal, dependency installation or subagent dispatch.
- Fresh current1M capture is the rollback authority. Suspend/resume only the identity-pinned existing monitor; never terminate it into itsint12 fallback. Restore the captured1M baseline after the comparison, including after a win.
- Window<=1500s with explicit restoration reserve. No full1M fill,2h/24hsoak, weight payload download, reboot, firmware/power/clock change, automatic promotion or remote push.

## Review Focus

- A short request merely submitted during long work can still be processed afterward: use native admission/Yield evidence and fail uncovered cases.
- Cache loss or a fork can resemble a warm continuation: require actual cached prefix and first native-token path, never infer from affinity alone.
- Missing/duplicated native joins or partial SSE must fail exactness; cancelled requests must use the actual completed/retired statistic semantics.
- PID reuse, stopped guard, lost SSH reply or already-restored baseline must not signal the wrong process, overlap native instances or overwrite the only old identity record.
- Every case/error/deadline must leave a known restoration state; an unknown running rank or new thermal event prevents a false healthy resume.

### Task 1: Build the focused client and result assessor

**Files:**
- Create `runtime/experiments/deepseek_v41/cached_first/compare.py`.
- Create `tests/test_v41_cached_first_compare.py`.
- Operational copies/frozen fixtures are under root-owned `/home/developer/.cache/mirage-ops/v41-cached-first-measure-20261005/`, not live BR files.

**Interfaces:** `compare.py run --root ROOT --case CASE` uses ROOT's frozen `measure-http-cursors.py`, `observe-cursor-stdout.py` and owned `gate-CASE/native-trace.jsonl`/`frontend.log` against loopback18972. ROOT/cached-first-fixtures/manifest.json pins short,long,flush-long,cancel-short bodies and expected prompt counts; body filenames are relative and hashed. Emit exclusive gate-CASE/cached-first/ with raw per-phase results/SSE, a complete result.json and preserved failures. `assess_run(path: Path) -> dict` validates one case; `compare_runs(paths: list[Path]) -> dict` validates all six and calculates the predeclared comparison. A separate CLI `assess RUN... --out FILE` uses saved evidence only. Root supplies the immutable helper files and case version/repetition metadata.

- [x] Add meaningful offline tests for warm admission after first long Yield, wrong/missing reuse, replay-before-token, late admission, SSE errors/missing/duplicate joins, output/token/position/digest mismatch, cancellation completion semantics, missing repetitions and threshold calculation. Prove the tests fail before implementing their checks.
- [x] Implement bounded sequential warm/isolated preparation, native-Yield-triggered mixed submission, and two-active-stream cancellation using existing measurement/parser conventions. Match all public/native/service IDs, preserve raw evidence and fail closed on uncovered prerequisites.
- [x] Implement pure saved-evidence assessment and six-run comparison; distinguish CPU fixture tests, real run correctness, performance win and deployment status. Request/schema/command budgets are unchanged.
- [x] Run `python3 -m unittest discover -s tests -p 'test_v41_cached_first_compare.py' -v` once after focused GREEN, plus `git diff --check`; record commands, raw logs, counts and remaining runtime limits. Commit scoped files and obtain independent task review.

### Task 2: Prepare and review the bounded1M handoff

**Files:**
- Create `runtime/experiments/deepseek_v41/cached_first/handoff.py`.
- Create `tests/test_v41_cached_first_handoff.py`.
- Root-owned staged adapters: `http-gate-host.py`, `http-measure-host.py`, `run-http-gate.py`, `build-frontend.sh`, source/fixture/hash/epoch manifests in the new operations root. Preserve originals and inspect explicit diffs.

**Interfaces:** A fresh protected capture contains both retained container identities, current frontend/launcher provenance and environment files, passive-controller PID/startticks/source hash and thermal/boot baseline. `handoff.py` exposes explicit `capture`, `pause`, `restore`, `resume` actions with an operations root; local pause/resume and remote rank actions must be distinguished, import must have no side effect. Use dependency-injected process/SSH calls for CPU tests. Root alone stages/calls the reviewed helper. Restoration emits new frontend identity and verified baseline health; resume requires those receipts and actual current identities, not a success boolean alone.

- [x] Add failure-first tests for stale PID/source/boot, missing or changing current service, active user work, controller not actually paused, capture secrecy, unknown/live test rank, partial stop, restoration retry, atomic identity replacement preserving old evidence, failed1Mhealth/newthermal and resume only after verified restore.
- [x] Implement the minimum handoff needed by the spec using existing identity-safe stop/sample patterns. Retain original container IDs and baseline argv/environment; do not add a daemon or replace the passive controller. Document unavoidable controller-loss limits honestly.
- [x] Root prepares source archive and copied native/runtime/config inputs, frozen exact request bodies, case epochs and version manifests. Add only case-selected frontend identity and cached-first phase dispatch to the reused test adapters; keep native factory, thresholds and paired cleanup unchanged. Review changed adapter diffs with the handoff, including failed prepare/stop handling.
- [x] Run the focused CPU handoff suite and no-model adapter checks, record exact sources/hashes, and obtain independent review before any pause/stop/stage-execute action. A new helper edit invalidates its approval until reviewed.

### Task 3: Run the short comparison and close with evidence

**Files:** This plan, SDD ledger, `docs/reports/2026-10-05-v41-cached-first-comparison.md`, operations receipts/raw evidence.

**Interfaces:** Consume approved Task1/Task2 artifacts and fresh capture. Root owns all service operations and interprets their scoped acceptance. Existing live service is available until the explicitly bounded window begins.

- [x] Verify fresh guard/service identities, unchanged reviewed source/helper hashes, paired readiness and idle admission; record window deadline/restoration reserve. Pause the captured guard with pidfd verification and stop both captured1M ranks. Retain all original metadata and binaries.
- [x] Build the candidate ARM frontend offline from the frozen source, preserve baseline, run the relevant scheduler/protocol/real-C++/HTTP ARM checks once. Build failure aborts measurement and restores baseline.
- [x] Execute A1,B1,B2,A2,A3,B3 under the existing paired per-case guard and total budget. Inspect each terminal case before starting another; preserve incomplete/failing cases rather than restart on a polling timeout. Stop if safety/correctness fails or the restoration reserve is reached.
- [x] Restore captured1M worker/frontend, verify current identities and exact1M/four-slot health plus one bounded original-route reference request, then resume the old monitor and verify its live healthy observation. If a stop/identity/safety condition is unknown, retain explicit recovery-pending state.
- [x] Assess all retained results with Task1's frozen analyzer, publish sample/median comparison and hardware/availability limits. Independently review the evidence and branch, merge passing owned harness/docs locally, archive reports and clean only this branch/worktree. Performance FAIL does not become a source-test failure or a speed claim; no automatic candidate promotion.

## Terminal runtime disposition

Window1 aborted before build/cases; window2 built the ARM candidate but failed the required resident_http concurrent-progress check. Per the predeclared abort rule, all six GPU cases were skipped (0/6, no speed or candidate-correctness qualification). The checked execution item records enforcement of that rule, not completed measurement. Both windows restored the captured1M baseline and same passive monitor, with original-route reference output exact. Window2 took387.753s. Rootwrapper errors and saved-evidence correction are retained. Task3 final whole-branch review approved local harness/docs merge (C0/I0/M1); unexpected telemetry rank handling remains a recorded nonblocking hardening item. A separate CPU-only root-cause investigation precedes any new GPU comparison.

## Self-review

Task1 owns workload and evidence semantics; Task2 owns identity-safe handoff and reviewed adapter integration; Task3 consumes both without changing their rules mid-run. Global limits, coverage, cache loss, cancellation accounting, PID/SSH uncertainty and restoration are assigned explicit tests or real receipts. Existing product CPU evidence remains valid on unchanged3c5ca10; no duplicate baseline Rust suite or new long test is needed for plan setup. Subsequent execution and local merge follow the user's already selected method and authorization.

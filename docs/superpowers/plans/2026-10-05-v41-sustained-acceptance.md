# V4.1 Sustained Mixed Acceptance Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for the owned qualification harness; controller alone runs SSH/model windows. Steps use checkbox syntax.

**Goal:** Measure the final reviewed V4.1 frontend under a persistent mixed concurrent workload through 30-minute, 2-hour and 24-hour checkpoints, preserving every failure and source identity.

**Architecture:** Reuse the already executed HTTP measurement client, request bodies, native observer and paired process/telemetry controller. An owned qualification client alternates state wash, two-request mixed prefill/decode, four independent short requests and parent/child work. It keeps bounded per-phase evidence and validates exact outputs against isolated references from the same process. The existing controller supplies identity-checked startup, guards and cleanup; no product changes.

**Tech Stack:** Python standard library, existing JSON/SSE/native trace artifacts, current Rust/C++/CUDA service. No dependencies.

**Spec:** `docs/superpowers/plans/2026-10-04-v41-delivery.md`, qualification conditions; `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections5/9. Product final source review is complete at b942ea5; frozen build source b200c30 differs only in plan progress.

## Global Constraints

- User authorization covers continuous testing, service windows and local work; no push, reboot, firmware/driver/clock/power changes or replacement-model download.
- Production source and current frozen b308 experiment files remain unchanged. Implementation occurs only in the new owned artifact worktree; no SSH/GPU/model calls by implementer or reviewer.
- Four equal1048576 slots, one physical lane, quantum4096, duty50, overlap0/lookahead0, speculationoff. Final binary must pass its ARM and controlled short/mixed acceptance before this workload runs.
- Existing paired guards remain:85C,8GiB floor, new thermal counters, boot/health/telemetry loss, both links down. Observe and report single-link loss too; do not weaken a guard to finish a run.
- No injected cooling sleeps. Each completed cycle immediately starts the next while time remains. Service pacing is part of all latency measurements. One persistent process pair spans checkpoints; restarting creates a new run, never a seamless continuation.
-30m/2h checkpoints are partial evidence. Overall stable qualification needs actual24h observation; an interrupted run stays incomplete. No extrapolated uptime, memory slope or error-free duration.
- Real filled dual1M capacity and real Claude business receipts remain separate. These synthetic mixed histories do not prove four filled1M histories or natural-language1M quality.

## Review Focus

- Empty/partial loops, shortened duration or missing native evidence must fail, even if HTTP returned200.
- Repeated cached bodies can make a soak idle in practice: retain explicit state washes and require each measured16K request to report native reused0.
- Growing traces must not be reparsed or retained in full on every phase; per-phase consumption is bounded and offset/hash provenance remains available.
- A wrong token/digest, nonfinite metric, duplicate terminal or malformed observation fails the run; original strict public-overlap failures remain visible.
- Failure or controller interruption must clean only the pinned candidates; stage/checkpoint reports must never claim promotion or successful restoration without actual evidence.

### Task 1: Owned bounded mixed-workload client and controller integration

**Files:** In `/home/developer/.cache/mirage-ops/v41-sustained-acceptance-20261005/worktree`, create `mixed_soak.py`, focused `test_mixed_soak.py`, `README.md`, and a scoped copy `run-sustained-gate.py` of the frozen controller if needed. Frozen inputs live in `reference/` and `fixtures/` and are read-only. Implementation may add small separate analysis helpers when required for boundedness. Do not modify any other operations root or product source.

**Interfaces:** `mixed_soak.py --root <owned remote window> --case <http4-name> --seconds {1800,7200,86400}` runs on Head using the pinned candidate at loopback18972 and existing `measure-http-cursors.py`. Read the protected upstream key using the existing environment contract without printing it. Output exclusive-create `gate-CASE/soak/` with `cycles.jsonl`, checkpoint receipts and a final `result.json`; records include duration, complete request/native/service accounting, measurements, hashes and limits. Controller invocation `run-sustained-gate.py CASE SECONDS` keeps the existing paired guard, identity pinning and cleanup, extends the whole-case deadline to requested duration plus1800seconds for setup/final bounded work, and supports staged receipts at1800/7200/86400 seconds when applicable. It must read its own prepared window root, never hard-code a production PID.

- [x] Add meaningful RED tests using temporary recorded SSE/native/health fixtures and an injected measurement/clock seam: zero cycles, short elapsed time, failed HTTP, missing/duplicate/rejected terminal, changed token/digest, missing native yield, cache-only16K, malformed/truncated trace, unchanged/failing checkpoint accounting and no duplicate checkpoint overwrite. Include a positive complete mixed cycle and partial-versus-final duration boundary. Tests must exercise verdicts, not merely check source text.
- [x] Implement a fixed workload from the frozen bodies: isolated references for two mixed requests and four short requests before the timed loop; then each cycle wash all four stable owners using small disjoint prompts, run mixed16K/38-token pair concurrently, wash all four owners again, run four independent short requests, and run the same four short bodies with parent/child ownership. Preserve body bytes, output128 and seed. Record washes/setup separately from measured phases. Ensure the long request actually prefills with native reused0 each cycle; if that fails, preserve failure instead of silently counting cached replay as prefill load.
- [x] Join each phase's public message IDs to complete native accepted/prefilled/token/yield/done events and request-local service logs. Require matching body/content/output/stop plus native token IDs/position/digest versus its isolated reference; compare two/four actual requests with one native lease each and at least two yields before the first selected completion. Retain the original public-overlap verdict. The existing P8 exception applies only to mixed prefill/short-decode public-overlap absence; all other comparator failures are fatal and four-short/family still require public overlap. Do not infer concurrency from open sockets.
- [x] Stream new native trace bytes using bounded lines and per-phase offsets rather than repeatedly reading a growing whole-run trace. Per-phase jobs are fully joined before advancing; permit only a bounded final-write wait and fail on missing/truncated evidence. Persist raw offsets, byte counts and SHA256 plus per-phase receipt paths. Keep in-memory request arrays limited to the current phase/cycle. Check cumulative health completed/generated/failure/desync counters against the complete phase records, including setup/washes; record memory samples through the existing controller.
- [x] A checkpoint is written only after a complete validated cycle at or beyond its actual elapsed threshold; include the actual duration and count, never round up or replace a failed earlier run. Stop starting new cycles once the requested duration has elapsed; complete the current bounded cycle, validate final accounting and report observed duration. Nonfinite/missing/incomplete evidence fails explicitly even under `python -O`. The controller must preserve run_error and cleanup results, fetch complete evidence with bounded transfer, and never silently restore or promote production.
- [x] Run RED/GREEN locally, exercise the owned copied controller with fake subprocess/telemetry fixtures where its control flow changes, and self-review. Commit only the owned artifact worktree. Receive independent task review before copying any changed file to the final operations window. Report tests and remaining real-machine limits; no synthetic test proves24h.

### Task 2: Actual guarded execution and reporting

**Files:** Final operations root, reviewed frozen harness, original raw measurements, performance/stability/availability report and plan ledger.

- [ ] After final ARM and short/mixed/cancel gates, stage the reviewed harness with exact commit/hash pins; use a fresh named case and existing rollback capture verified against the current boot/PIDs. Run the persistent24h case with30m/2h checkpoints; stop at any guard or verdict failure. Controller may first choose a bounded1800/7200case if new measured evidence warrants it, recording the choice; no shortened case qualifies24h.
- [ ] At each actual checkpoint summarize requests/errors, native/public concurrency, per-request TTFT/gaps/throughput, paired temperatures/clocks/new-throttle counters, available-memory time series and boot/link continuity. Derive memory drift from observed samples and state collection gaps; do not turn a single low-water sample into a leak verdict. Record every offline interval and actual stop/restore outcome separately from workload success.
- [ ] If failure occurs, preserve its traces and partial duration, restore the pinned int12 only after identity verification, and diagnose the measured trigger before new optimization work. Passing stages do not erase historical host losses or establish their causes.
- [ ] Complete the report with explicit PASS/FAIL/NOT RUN and version/configuration scopes. Only after full qualification evaluate the compatible complete-weight Hugging Face derivative. Archive reviews/rulings; follow the authorized local merge/own-branch cleanup workflow, without push.

## Self-review and preflight

| Pair/task | Producer and consumer | Decision |
| --- | --- | --- |
| Existing measurement→Task1 | Frozen HTTP/native/reference formats→new duration loop | Reuse request bytes, observer and comparison semantics; new duration/accounting code gets negative fixtures and scoped review. |
| Task1→Task2 | Reviewed artifact commit, CLI and exclusive receipts→actual controller | No model run until review and final frontend acceptance. Existing paired guards and auth handling remain authoritative. |
| Task1 | Continuous workload versus bounded evidence | Phase-local traces avoid whole-run rescans; setup/washes count in global accounting but are separately reported. |
| Task2 | Partial checkpoints versus final qualification | Actual30m/2h are milestones only;24h needs elapsed evidence on one persistent pair. |

Ruling: Prepare the sustained harness locally while the already reviewed matched trials finish — independent files and no model calls avoid extending the active measurement window — if its integration changes a shared controller contract, re-review that delta and retain the current frozen runner until approval.

This plan serves the existing delivery stability gate after demonstrated1M and actual concurrency; it does not resume parkedS0 or add a new operations platform. All requested capacity/client proofs retain their original identities and limitations.

Ruling: Extend only the owned sustained observer/host helper because the original128MiB short-test trace cap cannot support the planned24h record — preserve frame/byte forwarding and use an explicit4GiB trace cap plus8GiB free-disk stop; stream file hashes and bounded log tails, derive ROOT from the owned helper path, and refuse optimized Python startup rather than refactor all existing assertions — reaching a bound fails the actual run and costs another measured window, never silent evidence loss. Frozen reference files remain unchanged and all new integration receives scoped review.

Task1 checkpoint: implementation a5b59b2205215b0950e9184a4f2a4311a4c483da,28/28 normal and optimized tests,29 frozen inputs unchanged; independent review in progress. FinalARM and actual2/4 slot product gates have passed at frontend9a6c26a5…. No changed harness files have been staged and actual30m/2h/24h remain NOT RUN.

Task1 complete after scopedfix58d7b4e:30/30normal and optimized tests, duplicate yield evidence rejected; taskreviewI1addressed with no newissues, M1testcoverage deferred to single final artifactreview. Task2 started2026-10-05 12:20SGT, casehttp4-sustained-24h, requested86400s in fresh sustained-window root;35staged files verified on both hosts, frontend9a6c26a5, productioncapturePID1977070/boots unchanged. No checkpoint has passed yet. One persistent pair will span actual30m/2h/24h; any failure remains its own receipt.

Actual first attempt failed before the timedloop: both setup requests completed HTTP200/128output, but validate_public rejected a leading legitimateSSEping. Finalreview also confirmed native budget stop is max_new_tokens (not length), and done.position commits prompt+output-1 with the last emitted token pending. Preserve originalFAIL/cycles0; use actual rawrecord offline replay for the complete finalfixwave, with missing/duplicate terminal, wrongstop and wrongposition still rejected. Production restored12:24:49SGT; interval275.437s, originalbinary/environment verified. Freshretrywindow captured currentfrontend1996118 while int12 running.

Final source review completedC0/I3/M1. The single finalfixwave addresses F1leadingping/F2native stop/F3pendingtokenposition and M1fourrequestnegativecoverage together, adding bounded unchanged-value recorded-runtime fixtures outside frozen inputs. FinalTask2 execution remains pending that fix and scopedre-review; firstfailure is preserved and no short duration is credited.

Finalfix840113c approved by exactlyone scopedre-review: F1/F2/F3/M1alladdressed,0open/0newC/I/M. Fouractualunnormalizedphases and39/39normal+optimizedtestsPASS;29frozenfilesunchanged. R2window stages35runtimefiles with identicalhashesbothhosts. Productfrontend9a6c26a5 unchanged. Originalfirstattempt remainsFAILwith0timedcycles.

R2firstcompletecycle actualPASS:125.744s timedloop, cumulative24requests/2056output including setup6, wash8 and measured10. Longmixed native reused0 and actualadvances2/127; strictmixedpublic-overlapFAIL retained underP8. Fourshort/family strictpublic/native/exactPASS. Snapshot13:00SGT max70/73C,minSM2398/2398MHz,minfree13.57/13.29GiB,newthermal0,boot/linkunchanged. Firstcycle is not30m/2h/24h qualification; persistent session13110 continues.

R2terminatedFAIL13:01:25SGT, two completecycles252.007s then failedthirdfamily; total timedloop382.072s. Allobserved60HTTP200/4632output, failedphaseexactbutparent0advances beforechilddone, queued18670ms. Max72/73C,thermal0,boots/linksame,bothExit0proof4697/steps4634/failed0. int12restored13:07:12.973SGT frontend2089946,originalconfig/binaryverified; conservativeoffline880.273s. Actual30m/2h/24hremainFAIL/incomplete. Productrepair now tracked by docs/superpowers/plans/2026-10-05-v41-owner-admission.md in isolated owner-admission worktree; harness840113cunchanged.

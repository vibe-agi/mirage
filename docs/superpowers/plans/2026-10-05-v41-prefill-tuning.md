# V4.1 Concurrent Prefill Tuning Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for any resulting product implementation; controller-only experiments below use existing reviewed configuration. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recover useful long-context prefill speed while keeping each concurrent main/child/independent session's actual 1M capacity, exact outputs and bounded progress.

**Architecture:** Keep the reviewed one-lane resident engine and HTTP scheduler. First measure existing quantum and prefill I/O switches one variable at a time. The measured thermal failure now adds a scoped, opt-in frontend prefill duty control inTask4, independently implemented/reviewed; native math and binaries remain fixed.

**Tech Stack:** Existing C++/CUDA/Rust TP2 binaries, controller-owned HTTP fixtures, native traces and paired host telemetry; no dependency changes.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections5/9; `docs/superpowers/plans/2026-10-04-v41-delivery.md`. This follows the approved HTTP concurrency plan and continuous performance-optimization authorization.

## Global Constraints

- Each actual Plan remains1048576, physical lane1; preserve exact arithmetic, speculationoff and resident state ownership. No aggregate-capacity claims.
- No production promotion, main merge, model replacement download or hardware clock/power changes during experiments. Current int12 rollback capture remains intact; client setting131072 until qualification.
- Change one existing setting per experiment. Fresh model process, same bodies, output budget, sampling, two-slot expert budgets, placement and fixture order; record remaining cache/temperature variability. One pass selects candidates, repeated matched trials establish performance.
- Stop the pair at85C, available memory below8GiB, new thermal counters, boot/link/health loss; preserve incomplete/failing evidence. Do not disguise paced runs as continuous acceptance.
- Native token IDs, completion position/digest, public content and per-request progress must match the256baseline. Faster aggregate throughput cannot replace short-request latency measurement.

## Review Focus

- Pacing must not block decode, cancellation, deadlines or new submissions; a timer must never spin while a native exchange is in flight. Task4 pins these cases with paused-clock actor tests.

- Bigger prefill blocks may monopolize the lane: compare short-request P95/P99/max token gaps and first token, not just long TTFT.
- Enabling prefetch may increase I/O, temperature or temporary memory: measure both hosts and retain high-water data.
- A chunk boundary may alter checkpoint/CED behavior: exact native/public output comparison is mandatory.
- Short bodies cannot prove filled history: rerun two independent512K/1M histories using the selected configuration.
- Historical int12 settings differ: use the current256candidate as the controlled baseline; prior int12 timings are context only.

### Task 1: Identify and measure existing configuration choices

**Files:** Read-only product source; create experiment receipts under `/home/developer/.cache/mirage-ops/v41-http-concurrency-20261005/`, including `PREFILL_INVESTIGATION.md`, named gate directories and configuration manifests.

**Interfaces:** Inputs are reviewed runtimeff1a019, immutable16053/38-token HTTP bodies and256baseline traces. Outputs are exactness/operating verdicts, TTFT, token gaps, phase timings and selected configuration with stated tradeoffs.

- [x] Record the256baseline: mixed TTFT42.523s, isolated51.848s, no prompt reuse, exact isolated/concurrent output; first actual two-history32768checkpoint216.485s. Stop that incomplete long attempt to investigate before continuing1M.
- [x] Trace quantum through Advance, layer prefill, checkpoints and I/O. Independent read-only investigation finds256 below3072 prefetch threshold and63 vs4 calls for16053input at256 vs4096. Work-count estimates are not measured speedup.
- [x] Run `http2-quantum4096` with only `MIRAGE_CURSOR_QUANTUM=4096`, phasesisolated/flush/concurrent. Preserve the256input bodies byte-for-byte and compare cross-configuration native outputs, as well as within-run exactness/interleave.
- [x] If the quantum experiment remains exact and materially faster, at fixed selected quantum test `MIRAGE_V41_PREFILL_OVERLAP=1`; then separately `MIRAGE_V41_PREFILL_LOOKAHEAD=1`. Each switch needs its own named receipts and comparison. Skip an option only with a recorded reason. Overlap passed; lookahead startup failed with an unexplained Head reboot and is excluded.
- [x] Repeat the selected configuration and baseline sufficiently to report variability; include decode/short-turn costs. If existing configuration is insufficient, write the smallest evidence-backed product task with RED/GREEN test and independent review before changing code.

### Task 2: Complete business-capacity acceptance and handoff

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

### Task 3: Qualify the existing real-client scenarios against equal resident slots

**Files:** Modify only the owned qualification copy `/home/developer/.cache/mirage-ops/v41-prefill-capacity-20261005/claude-harness/v41_e2e.py`; create `resident_checks.py` and focused `test_resident_checks.py` there if that keeps the check logic separate. Preserve the original `/home/developer/.cache/mirage-ops/v41_e2e.py` and product source. The existing copied proxy changes only upstream credential injection from process environment; client prompts and six-session business assertions remain fixed.

**Interfaces:** Existing `check_subagents(reqs,last,note)`, `check_long1m(reqs,last,note)`, `check_bigsub(reqs,last,note)` consume recorded HTTP/service rows plus initial `SERVICE` health. For `SERVICE.resident` use actual equal-capacity resident checks; legacy service checks remain unchanged. Native trace receipts may be supplied to a separate post-run validator without altering request payloads.

- [x] Pin negative/positive fixtures before adapting checks: dynamic valid slot IDs must pass; missing agent work/wrong answer/HTTP failure/out-of-range slot must fail; serialized execution must not count as proven concurrency. A resident child past128K should continue without the legacy128K refusal/compaction expectation. Legacy check outcomes remain unchanged.
- [x] Implement resident-specific checks without demanding fixed main slot0, child slots>=1, or guaranteed fork hit for an active source. Preserve correct answers, real three-agent/required-turn evidence, full reported capacity, and cache-resume evidence where the workload guarantees residency. Separate native interleave proof from business pass when trace is unavailable; never infer concurrency from connection count. Long client scenarios are~180–200K, not a claim of actual1M input.
- [x] Run focused fixture tests locally, record exact changes/provenance and receive independent scoped review. No remote/model requests during the ongoing capacity gate.
- [x] After the changed frontend passes short exactness/operating checks, run the six actual Claude Code scenarios (`cc-report`, `cc-bugfix`, `cc-resume`, `cc-aux`, `cc-subagents`, `cc-20turn`) plus revised long main/child scenarios in fresh isolated workspaces/homes. Record real client version, outcomes, prompts/tokens/tool calls, per-request timing and native/public correlation under paired GPU telemetry.

## Capacity checkpoint — 2026-10-05 07:38 SGT

Plain4096 continuous two-history run completed229376 total tokens per history, then Worker reached85C. Both candidates exited0 with identical successful shutdown proof; no boot/link change or new thermal counter. This is a failing512K/1M acceptance, not a capacity pass. Originalint12 restored with verified identities and actualHTTP200/32output, TTFT0.698s,total2.743s; paired18s telemetry max49/51C and minimumSM2405MHz, thermal increments0. Existing expert-store limiter controls NVMe read contention, not GPU heat. Next adjustment must address sustained prefill load; retain all exactness and full-capacity requirements.

### Task 4: Add opt-in prefill duty control at existing safe yield boundaries

**Files:** Modify `runtime/services/deepseek_v41_agent/src/resident_scheduler.rs`, its `resident_scheduler/tests.rs`, `serving_config.rs`, existing serving configuration tests in `src/main.rs`, and `docs/operations/v41-cursor-serving.md`. Do not change native/kernel/protocol code or dependencies. A small helper module is allowed only if it keeps timing arithmetic isolated and tested.

**Interfaces:** `ResidentConfig.prefill_duty_percent: usize`, default100, parsed from `MIRAGE_CURSOR_PREFILL_DUTY_PERCENT`, valid1..100 only. Expose the configured value in `ResidentStatus`/health. Keep `SessionBackend`, `CursorCommand`, existing request schema and native transport unchanged. One global scheduler timestamp controls when the next prefill-class Advance is eligible.

**Design and evidence:** Plain4096 continuous two-history fill reached229376 each then Worker85C; prior single-history externally paced1M stayed below81C. Hypothesis: inserting service-owned gaps between complete prefill Advances can bound sustained prefill load while retaining capacity. This is an operator-set duty control, not a temperature sensor, a guarantee against overheating, or a measured speedup. Begin/cancel and already-prefilled scalar decode stay eligible. All client requests remain continuously submitted; delays are part of reported service latency.

- [x] Add failing paused-clock actor/config tests: default100 preserves existing schedule;50 percent makes a100ms prefill exchange require100ms before another prefill; two long requests share one global wait; completed prefill's wait also applies to a newly admitted long request and naturally expires during genuine idle. Decode in another group and the same group can continue during that wait; all eligible requests preserve finite round-robin progress. Sender drop/request timeout/shutdown must cancel during the wait. Invalid0/101/negative/text settings fail, serial mode remains unchanged.
- [x] Implement the config field, health field and global next-prefill timestamp. Classify an Advance before exchange as prefill work if no Prefilled event has yet been observed, or authoritative position is more than one token behind `prompt_len + emitted` (replay after state loss). After a successful prefill-class exchange lastingT, set the next permitted prefill time to completion plus `T * (100-duty) / duty`. At100 do not schedule a wait. Checked timing arithmetic must never panic or wrap. Charge once per actual physical exchange, including the final prefill; do not add waits to cached decode tokens. Add a focused replay-classification test.
- [x] Modify dispatch to skip temporarily ineligible prefill while visiting at most the existing bounded group/request round-robin search domain, retaining group fairness for eligible work. With no command eligible, select on new submission, cancellation notifications, request/queue/cancel deadlines and the future pacing timestamp. Do not include an expired pacing timer in the in-flight exchange select. Keep the existing single pinned exchange, source/writer leases, admission cap and cancellation ownership intact.
- [x] Run the RED tests, implement, then run focused scheduler/config tests and relevant actual C++ cursor/HTTP integration tests using the existing CPU harness. Record commands/results, self-review and commit only task-owned files. Independent task review is required before remote use; preserve all existing exactness and lifecycle contracts.

### Task 5: Measure service-paced long capacity and real clients

**Files:** Controller-owned named experiment roots, existing capacity/client fixtures, reports and this plan. Product source read-only afterTask4 review.

**Interfaces:** The reviewed frontend supports the new explicit duty setting; unchanged native sourceff1a019/stripped binary7639fd55d3997608a04dd2f5f65082b59725ace7cfbebfd862c31eaddc7f3ecc remains pinned. Existing actual token/native/public validators and paired85C/memory/boot/link guards remain in force.

- [x] Build the changed ARM frontend and run its relevant tests. Start a fresh capture/rollback window using current verified int12 identities, never stale PIDs or previous boot captures. First test50 percent with quantum4096/overlap0/lookahead0 on the same short/mixed fixtures and compare native/public exactness with duty100. Record service delay and short decode token gaps; no client-injected cooling sleeps. Mixed exactness/native progress passed with public overlap explicitly false; the separate four-short strict native/public gate passed (P8).
- [x] After the short gate, run Task3’s six actual Claude Code business scenarios on four equal1M slots with full transcripts and separate native concurrency proof; do this before the long capacity run so business failures surface early. Actual run completed; reviewed Task6 recheck6/6 business PASS, strictthreechild native FAIL preserved and supplementary Task7 pending.
- [x] If exact and healthy, run two actual independent histories through512K and1M each, then output-budget overflow and full main/child replay. Report configured duty, wall time, useful throughput, continuous submitted workload and actual operating limits separately from the earlier duty100 failure. Stop cleanly and preserve failure if85C or any existing guard trips; do not silently lower promised capacity or raise the guard.
- [x] Run Task3's longer main/child cases on the accepted configuration; combine with the actual six-session results with separate business/native verdicts and full CLI transcripts. Use actual slot count appropriate to three children plus main; capacity evidence for two histories does not prove four filled histories.
- [ ] Continue matched performance and mixed stability acceptance, restoreint12 until promotion is justified, and update report/merge gates from actual results.

## Amendment self-review — 2026-10-05

The only new product surface is frontend scheduling time; no GPU arithmetic, native ABI, model capacity, slot ownership or hardware setting changes. Task4 independently proves timer/cancellation/fairness behavior beforeTask5 consumes it; Task3 local artifact review is independent. Task2's unpaced failure stays visible and cannot become a pass retroactively. The measured thermal failure makes this an S4 workload-delivery optimization under the standing user authorization, not a resumption of parkedS0. Unknowns remain explicit:50 percent has not yet been measured, decode workload can still heat the device, and a configured duty is not thermal failover. The existing paired monitor protects experiments; final production qualification still requires actual sustained operation.

## Task4/5 checkpoint — 2026-10-05

Task4 b3087c6 complete after independent review and fix reviewC0/I0/M0.37scheduler/config1/C++1+HTTP7 passed. ARM frontendbuild36.04s passed, actual source frozenb308. Task5 mixed50percent outputs/native state exact vs100; long native positions4096/8192 and short38..164 progressed beforefirstterminal. Strict oldpublictokenoverlapcheck failed because shortcompleted15.249s beforelongTTFT28.655s; preserve that receipt and label the scopedmixednative-progress evidence explicitly. The separate four-short-stream strict native/public gate passed, max63/67C, no thermal increments, clean paired exit0. The first CC6 launch failed before any model request: inherited controller HTTP proxy returned403 for the loopback tunnel. An owned local probe confirmed explicit loopback NO_PROXY/no_proxy fixes routing; fresh case http4-duty50-cc-loopback is running with unchanged product/frozen client harness. No filled512K/1M or sustained thermal qualification claim yet.

### Task 6: Correct resident cache assertions using request-local evidence

**Files:** Modify only the owned qualification repository's `v41_e2e.py`, `resident_checks.py` and `test_resident_checks.py` under `/home/developer/.cache/mirage-ops/v41-prefill-capacity-20261005/claude-harness/`, base07add46. Preserve original/frozen harnesses, raw run evidence, product source, prompts, runners and native concurrency validator.

**Interfaces:** `resident_checks.cache_preserved(row, suffix_limit) -> bool` consumes recorded request-local prompt/cached token counts using the existing `prompt_of`/`cached_of` accessors. Resident `check_session` branches for cc-aux/cc-20turn consume this predicate; legacy behavior remains unchanged. This proves logical retained prefix, not exact physical checkpoint replay work; leave unavailable `recomputed` metrics unset.

**Measured trigger:** Real CC6 completed60 HTTP200 records (59 generation rows plus one non-generation record). All client invocations exited0; five business checks passed. cc-aux alone failed because its old checker requires `recomputed`, absent under P7's correct `--no-health-trace` setting. The first resumed main request's service/native evidence is prompt14982/cached14915, valid slot3, matching successful response; original raw result remains FAIL. cc-20turn also treats missing `recomputed` as0 and does not make cache loss fail its resident business verdict. Its actual later logical suffixes are40..162, but missing evidence must not pass future runs.

- [x] Add RED fixtures: resident cc-aux with request-local prompt14982/cached14915 and `recomputed=None` passes while wrong answer, missing/zero/noninteger/boolean/negative cached count, cached>prompt, suffix>=1024, invalid slot or HTTP/service failure fails. Pin positive nonzero dynamic slots and unchanged legacy outcomes.
- [x] Add RED cc-20turn fixtures with existing business assertions satisfied: all post-first main logical suffixes<4096 with positive cache pass; missing/zero cache, invalid counts, suffix>=4096, or HTTP/service failure make the resident verdict fail. Preserve unrelated task prompts, tests and legacy branch behavior.
- [x] Implement the shared strict predicate and resident-only checks. Require integer nonboolean counts, cached>0, cached<=prompt and prompt-cached<suffix_limit. Auxiliary requires the first main request of invocation2; cc-20turn requires every main request after the first and enough requests to establish continuation. Run relevant local fixture tests, record RED/GREEN and commit only owned files.
- [x] Receive independent task review. Re-evaluate a separate copy of the existing real records/transcripts with the reviewed checker; retain the original5/6 result and old strict three-child native FAIL. Do not alter concurrency criteria, invent missing replay counters, change prompts, rerun GPU work or claim an actual1M history from these short cases.

## Task6 preflight and execution ruling

Task3→6 shares request-local row accessors and resident/legacy routing; Task6 extends two previously unchanged cache predicates after actual evidence exposed their dependency on disabled global deltas. Task6→5 changes only the interpretation of recorded cache evidence, not product execution. Its checks explicitly distinguish logical retained prefix from physical replay work and require negative fixtures. Product/fixtures remain frozen, so the controller may run independent filled-capacity acceptance while this local correction is implemented/reviewed. A failing recheck blocks overall qualification and promotion, but need not idle the GPUs during an independent capacity test. Three-child strict interleave remains a separate unpassed gate; the four-short strict native/public pass remains scoped to that workload.

## Reviewed real-client checkpoint

Task6 artifact74d983e approved C0/I0/M0;31 local tests passed. Reviewed recheck of a separate copy of the same real run is6/6 business PASS. Original5/6, requests/transcripts/native trace and strictthreechildFAIL are SHA256-preserved; no new model/client run is claimed. Cache evidence proves logical retained prefix, not physical replay work. P11 controller measurement scope also independently accepted C0/I0/M0, explicitly excluding filled-history public decode concurrency. The fresh dualcapacity trial continues; actual512K/1M, full-history decode concurrency, long clients, matched performance and sustained stability are pending.


### Task 7: Add a sustained real three-child workload without changing existing verdicts

**Files:** Only the owned qualification repository `/home/developer/.cache/mirage-ops/v41-prefill-capacity-20261005/claude-harness/v41_e2e.py` and `test_resident_checks.py`, base74d983ef7cf031f140f8a7e0a4176b862c5e902b. Preserve all existing session prompts, sets, run machinery, native validator, original/frozen harnesses and raw evidence. No product changes or model requests in the implementation task.

**Interfaces:** Add one opt-in session `cc-subagents-report` to `SESSIONS`, dispatched through the existing `run_claude_session`. Route its business check to the existing `check_subagents` unchanged. Do not add it to the existing default sets. The unchanged native validator accepts `--session cc-subagents-report` and explicit one-operation-per-real-child selection; any proof must cover all three children and satisfy the same two-yields-before-first-terminal rule.

**Measured trigger and scope:** In the original six-session run, three short children completed correct tool work but streamed dispatch staggered their arrivals; all eight possible one-turn-per-child native selections failed the strict overlap criterion. This supplementary workload asks for longer real reports so sustained overlap can be measured, without rewriting the original failure, delaying requests in the proxy, inventing progress or weakening any validator. A report prompt is an offered workload, not proof that the model obeyed it or that concurrency passed.

- [x] Add a new prompt that asks the real Claude Code main to dispatch three general-purpose foreground Agent tasks in parallel in one batch, with brief dispatch descriptions. Preserve the existing three fact questions: word count from data/words.txt, relay port from NOTES.md, git commit count. Each child must use actual tools and deliver a 350–450-word factual audit report including its numeric answer, command or source used, observed evidence and limits; main then returns one line combining the three numeric answers. Reports must not invent source evidence. Add a distinct session tag. Leave the old short prompt byte-for-byte unchanged.
- [x] Add focused RED fixtures proving the new session cannot fall through to generic nonempty-answer success: correct three-child tool work plus answer and retained main passes; wrong answer, missing child/tool work, invalid slot or HTTP failure fails. Use existing fixtures/validators rather than copying their implementation. Existing session behavior and strict native checks remain unchanged.
- [x] Implement only the new session definition and explicit business-check routing; run the affected fixture tests and record RED/GREEN commands/results. No mock-script expansion or unrelated cleanup is required for this explicitly selected actual-model workload. If the existing mock path cannot run the new scenario, document that scope rather than claiming mock coverage.
- [x] Obtain independent scoped review, freeze the resulting harness, then controller runs this supplementary session under the same four-slot duty50 service and paired guards. Record actual per-child output lengths, HTTP/service joins, main cache, CLI results and raw native selection evidence. Business PASS alone cannot satisfy concurrency. If no one-operation-per-child selection passes unchanged native validation, retain FAIL and investigate the actual scheduling trace.

## Task7 preflight and ruling

| Pair/task | Interface | Finding |
| --- | --- | --- |
| 3/6→7 | Existing session business routing, corrected cache checks and unchanged native validator | New opt-in workload reuses established checks; existing six sessions and their receipts remain untouched. |
| 5→7 | Controller GPU windows and frozen harness | Local implementation/review is independent of the live capacity run; actual requests wait for its clean completion. |
| Task7 | Prompt, business assertions and native proof | Longer requested reports create an opportunity for overlap; only actual traces determine whether concurrency passed. |

P12 Ruling: Add an explicitly separate sustained three-child real-client workload after the short actual workload failed strict overlap — asynchronous streamed dispatch and short outputs left no common three-child execution interval; a longer offered workload can measure the intended concurrent service behavior without weakening the validator — if the workload still serializes, retain its FAIL and diagnose the observed schedule; neither business success nor requested report length can qualify concurrency.

## Live capacity checkpoint — 2026-10-05 09:52 SGT

Both actual histories passed524272input+16output, final native position524287, with13/25advances beforefirstterminal and actual public overlap observed. This512K checkpoint is a partial milestone in the still-running dual1M case, not a completed whole-case qualification. Through the recorded snapshot both hostsmax73C, minimumSM2398MHz, no new thermal counters, boot/link unchanged. Raw receipt is in gate-http2-duty50-capacity-native/checkpoint-snapshots/20261005T015252Z-512k-receipt.json. The earlier duty100 failure remains unchanged.


### Task 8: Close the final review's paced-idle failure notification gap

**Files:** `runtime/services/deepseek_v41_agent/src/cursor_backend.rs`, `resident_scheduler.rs`, `resident_scheduler/tests.rs`, and the existing stdio/HTTP integration test helpers or fixtures needed for the regression. Keep native/CUDA/protocol/schema/Plan/configuration defaults unchanged. Touch `main.rs`/`server.rs` only if the verified existing shutdown interface truly requires it; a failure-notification integration should normally suffice.

**Interface and trigger:** Final whole-branch review I1 at `resident_scheduler.rs:1114` finds that the transport's private stop watch detects child death, protocol failure or explicit shutdown but cannot wake an actor idling for prefill pacing. With duty1 and a2s prefill exchange, that gap is198s, exceeding the130s HTTP shutdown drain bound. Active SSE responses retain Engine, so direct Engine-drop tests do not cover application shutdown.

- [x] Reproduce I1 with RED regressions after a validated nonterminal prefill boundary during a long pacing wait. Preserve a live response and queued same-owner work, with no new submission, receiver drop or advance to the pacing deadline as the wake cause. Exercise observed child/transport failure and explicit backend shutdown; assert prompt terminal failure of active/queued work, invalid mirrors, released actor-owned accounting, no extra control operation and no duplicate terminal. Include an actual application shutdown with a live paced SSE stream; use existing owned CPU/stdio fixtures, no GPU requests.
- [x] Expose an actor-visible sticky backend failure/closure signal and select on it independently of prefill eligibility, routing through the existing lane-failure path. Handle already-failed and racing notification states without losing wakeups or spinning. Preserve exactly one pinned exchange, transport-owned operation timeouts, mailbox/admission lifetime rules, and the distinction between actor-owned resources and unread response reservations. Do not poll only after the pacing timer or dispatch another operation to discover a known failure.
- [x] Run the new regressions RED/GREEN, affected transport/scheduler/config tests and relevant actual C++/HTTP integration checks using the established local harness. Record exact commands/output, self-review and commit only task-owned files. No repeated unaffected numerical/native tests or remote changes are part of implementation.
- [x] Receive exactly one scoped final fix-wave re-review for the complete final finding list (I1 only; C0/I1/M0); controller adjudicates any residual findings per the final-review workflow. I1 addressed, C0/I0/M0, no residuals.
- [x] Build the final ARM frontend and run affected controlled acceptance at its pinned identity. Preserve completed b308 dual1M and live-client evidence with its actual identity; do not relabel it as a new binary run. Update merge eligibility separately from pending repeated performance and2h/24h promotion gates.

## Final review disposition and Task8 preflight

| Pair/task | Interface | Finding |
| --- | --- | --- |
| HTTP transport→Task4/8 | Sticky transport stop signal→idle actor select | Missing propagation caused I1; new signal must not compete with the single exchange or create a second command path. |
| Task4→8 | Existing pacing timestamp/fairness→failure while idle | Healthy pacing order/default100 remain unchanged; terminal failure is independent of next-prefill eligibility. |
| Task5/7→8 | Frozen b308 live GPU evidence→final source identity | Current guarded tests continue on b308; final frontend receives affected acceptance after review/build, prior measurements keep their original source identity. |
| Task8 | Tests versus lifetime contract | Keep responses alive to cover the actual shutdown composition; actor accounting and response reservations have distinct lifetimes. |

Final whole-branch review: C0/I1/M0, not ready to merge until Task8 and remaining actual client acceptance. All six Declined-to-judge items are explicitly retained: new tenant-auth model; unrelated schema2 redesign; independent whole external-harness review; parkedS0/reset diagnosis/hardware or deployment recovery; S5/batching/graphs/speculation/other models/dependencies; production/four-filled/performance guarantees. They are outside this product fix, while the applicable delivery gates remain pending and are not waived.

P14 Ruling: Perform the single final fix wave for I1 locally while current guarded real-client measurements continue on frozenb308 — the confirmed error-propagation gap affects backend failure/shutdown, and does not invalidate normal-path dual1M evidence; product-source changes cannot mutate the already running pinned executable — if the fix changes healthy scheduling or native behavior, repeat affected capacity/exactness rather than inheriting it; final binary identity and live acceptance stay explicit before merge/promotion.

## Completed capacity/client and final source checkpoint — 2026-10-05

Frozenb308 with nativeff1 completed all32dual-history increments through1048560input+16output each; nativeposition1048575, overflow400 without trace mutation, exact full parent/child replay. Full replay produced12/15native tokens beforefirstdone. Paired5674samples each,max73/73C,minSM2398/2398MHz,zero thermal increments,pairedExit0/proof1773/steps1074/failed0. Capacity workload93.237minutes,notone-shot1Mlatency or2h/24h proof.

Actual long main/child passed2/2,23/23generation/service/native joins,2942output,19 full-file Read calls verified withoutoffset/limit orcompaction. Mainpeak196358,childpeak174631; finalanswerssierra-0491/lima-2572. Pairedmax67/71C,minSM2398/2405MHz,zero thermal increments,Exit0/proof3075/steps2967/failed0. This proves actual business past128K,not1M-filled natural-language quality.

Task7 actual supplementary cc-subagents-report passed business and strict final-report operation overlap:3real agents,15/15generation/service/native joins,6725output; finalreports405/437/449words. All72valid one-operation-per-child selections were evaluated;8passed. Deterministic final-report selection passed with168/762/476native token events beforefirstterminal. Default first-operation selection stillFAIL,originalshortworkloadFAILpreserved. Pairedmax67/72C,minSM2398/2405MHz,zero thermal increments,Exit0/proof6769/steps6742/failed0. Receiptsgate-http4-duty50-{longcc,sustained}/qualification-result.json andnative-concurrency-assessment.json retain scope andhashes.

Task8 productb942ea5 fixes the final I1, with fiveREDregressions andGREENscheduler41/transport10/config1/C++1/HTTP8. Exactlyone finalscopedre-reviewI1ADDRESSED,C0/I0/M0. Native/healthy scheduling unchanged; b308capacity evidence retains originalidentity andscope. FinalARMfrontend controlledacceptance andlocalmerge remainpending. Matchedquantum performance runs nowstarted onfrozenb308;2h/24h andproduction remainpending.

P15 Ruling: Complete the six already prepared matched quantum256/4096 measurements on frozenb308, in their predefined alternating order, before building/replacing the final frontend — this keeps the capacity/client/performance evidence bound to one real tested identity and avoids silently substituting binaries in reviewed analyzer provenance; the final I1 fix concerns failure notification, with normal-path applicability subject to independent review and affected final-binary acceptance — if final healthy behavior differs, repeat affected performance/capacity and do not claim b308 timings were measured on b942.

## Matched performance and restored window checkpoint

Allsixpredefined alternating trials completed with scoped exact/native/operating PASS onb308; original strict publicoverlapFAILs retained. Three-run medians: quantum256→4096 isolated16KTTFT99.516→30.347s, mixed16KTTFT79.669→28.658s, shortTTFT0.903→0.906s, shorttotal14.006→15.364s, shortmaxnative-observergap1.448→3.866s, aggregateusefuloutput2.952→7.175token/s includingprefill/wait. Maximum64/68C,minimumSM2398/2405MHz,thermalincrements0. Selection remains4096/duty50 with explicit tail-latency cost; not an int12 speed claim. Aggregate receipt v41-prefill-duty-20261005/matched-prefill-result.json.

Originalint12 was restored with exact binary/environment identities, HTTP200/32output at11:41:10SGT,pairedSM2405MHz/no thermalincrements. Conservative offline interval until this successful generation was08:17:43.985–11:41:10.399SGT (12206.413s). A fresh final window captures newfrontendPID1899993 andHeadcontainer0fdc5d7a7061; oldDROOT capture is nowhistorical and must not be used for another restore. Finalwindowroot v41-final-frontend-20261005, sourceb200c30 (productb942ea5),archive25c981f775c41f2813df6c7ba95610072c61537829610c397b3fed6d13b76745,1891filesverified. Finalwindow stoppedint12 at11:45:38.971SGT; ARM build/testing running. Remaining sustained acceptance is specified by2026-10-05-v41-sustained-acceptance.md; local owned-harnessimplementation runs without touching livehelpers.

Task8 final acceptance complete: finalARM frontend9a6c26a5… on b200c30/productb942; actual2slot mixed/owners/disconnect and4slot independent/family gates PASS within stated scopes. Four-slot cross-b308 token/content/position/digest comparisons both PASS; before first native terminal independent50/37/75/127 yields and family42/127/100/125. Max60/69C, minimumSM2398/2405MHz, no new throttle/boot/link changes. Paired final4 shutdown proof1551/steps1538/failed0, Exit0. Actual2slot disconnect retired0.216735s afterclose; unread141native tokens beforeclose did not trigger full-mailbox cancellation, so thatGPU claim remains unproven.

Disposition: Task2 duty100 capacity attempt remains FAIL at229376/85C. Task5 duty50 supersedes it with measured dual1M, realclients and matchedsix trials; prior DROOT restoredint12 and realHTTP verification complete. Product merge is now eligible; ongoing mixed30m/2h/24h acceptance is owned by the dedicated sustained plan, and neither local merge nor short acceptance promotes production.

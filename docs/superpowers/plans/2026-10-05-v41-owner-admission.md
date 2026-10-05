# V4.1 Owner Admission Repair Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for Task 1; controller alone runs paired service windows. Steps use checkbox syntax.

**Goal:** Fix the child-first admission failure observed in sustained run R2 so an old cached owner does not block a different live owner, while preserving actual writers and fork-source leases.

**Architecture:** Keep the single resident actor and physical lane. Distinguish a cached mirror's historical owner from its current writer and source readers when choosing a slot. A child should preserve its idle parent's cached history when an alternative idle target exists; this preference must not reserve unused capacity indefinitely.

**Tech Stack:** Existing Rust/Tokio resident scheduler and deterministic fake cursor backend; unchanged Rust HTTP frontend interfaces and C++/CUDA runtime.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections 1, 5 and 9. Existing delivery/sustained plans retain all broader qualification requirements.

## Global Constraints

- Four equal 1048576-token states, one physical lane, one writer per live owner; idle fork-source versions remain leased until native acknowledgement.
- No active/read-leased target eviction, stale source fork, duplicate public terminal, altered token arithmetic, or weaker comparator. Preserve same-owner FIFO and group fairness.
- The R2 failure and its partial duration remain FAIL. Passing a CPU regression cannot turn it into a sustained pass.
- Product changes are confined to this isolated branch. No GPU/SSH/model calls by implementation/review agents; no native kernel, protocol, default configuration, dependency or harness changes.
- User authorization already covers fresh branches, implementation/review, guarded service stops and local merge of passing work. No push or promotion before qualification; int12 stays restored during offline work.

## Review Focus

- A different owner's writer occupying a historical owner's slot must not block that historical owner from using an available idle slot.
- A real source-reader lease must still block its owner from rewriting elsewhere, including cancellation before native acknowledgement.
- Child-first arrival with all cached slots occupied should preserve the parent's cache when another idle target is available.
- Parent and child arrival in either order, repeated ownership replacement, and unrelated groups must continue to make progress without a same-owner overlap.
- Refused begin or cancellation must leave the cache mirror and ownership valid; preferring a parent cache must not deadlock the only usable slot.

### Task 1: Repair cached-owner versus live-lease admission

**Files:**
- Modify: `runtime/services/deepseek_v41_agent/src/resident_scheduler.rs`
- Test: `runtime/services/deepseek_v41_agent/src/resident_scheduler/tests.rs`

**Interfaces:** Consume `Actor::choose_slot(&self, p: &Pending) -> Option<usize>`, `Mirror::{owner,writer,readers,idle}`, and `Active::owner`; retain those external contracts. All source-version protections remain under the actor. No HTTP header or native protocol changes.

- [x] Add deterministic RED regressions using the existing fake cursor fixture. Seed at least two cached owners, let a different owner acquire the oldest slot, then submit its historical owner with another idle slot available; require Begin and multiple advances before the first writer finishes. Do not use sleeps or rely on Tokio arrival order.
- [x] Add a child-first four-slot case mirroring R2: seed parent plus three independent owners, submit a new child before its parent, and require separate leases, parent cache retention when an alternative idle target exists, and both parent/child progress. Exercise both parent-first and child-first orders.
- [x] Run only the new regressions and preserve the expected failing commands/output. Confirm failures arise from admission/cache selection, not malformed fake responses.
- [x] Repair `choose_slot` with explicit live-writer/source-reader semantics and a bounded parent-cache preference. Do not publish a new committed mirror owner before native state is prepared. If refusal creates more than one cached version for an owner, choose valid reusable state deliberately rather than relying on accidental order.
- [x] Cover refusal/cancellation after target reassignment, real source-reader blocking through cancellation, same-owner exclusion, and the one-usable-slot fallback. Reuse existing meaningful tests where they already exercise the unchanged contract; add focused cases only for new behavior.
- [x] Run focused RED/GREEN, then the resident scheduler and existing HTTP/protocol/transport suites once. Self-review, commit, and provide logs/commands in the task report. Receive independent task and final branch review before staging a new binary.

### Task 2: Actual acceptance and return to sustained delivery

**Files:** Fresh operations root, immutable source/build manifests, original R2 failure, performance report, this plan and the sustained plan ledger.

- [x] Pin the reviewed source, build/test the changed frontend on ARM and verify native binary identity remains unchanged. Capture the currently running int12 identities into a fresh rollback root; historical captures must never be reused.
- [x] Run final two/four-slot exactness and lifecycle gates, plus an actual child-first parent-resume case with matching native IDs and progress before first completion. Retain original R2 FAIL, compare all outputs and committed digests to isolated references.
- [ ] Restart the unchanged reviewed sustained harness in a fresh case, with 30m/2h/24h checkpoints on one process pair and existing 85C/8GiB/thermal/boot/link guards. No stitched duration or altered verdicts.
- [ ] Update the performance/stability/availability report and local branch status with measured outcomes. Merge locally only after applicable review/tests; actual 24h qualification and later Hugging Face selection remain delivery gates.

## Self-review and preflight

| Pair/task | Producer and consumer | Decision |
| --- | --- | --- |
| Spec → 1 | Live owner writer and version-source protection → slot admission | Historical cache metadata alone is not a live writer. Source readers still protect the historical version. |
| 1 | Parent cache preference versus finite capacity | Prefer another idle target, but do not reserve the only usable slot indefinitely. Actual owner locks remain authoritative. |
| 1 → 2 | Reviewed Rust source → ARM frontend | Native arithmetic and harness stay pinned; new source requires a new binary identity and actual admission proof. |
| 2 → sustained | New source/case → duration evidence | R2 retains two complete cycles and a failed third family phase; every duration checkpoint restarts from zero. |

Ruling: Treat R2's third-family failure as a product admission regression, not a harness exception — the raw native trace shows the parent accepted only after the child terminal despite four slots and only three live requests — a wrong diagnosis must fail the deterministic regression rather than cost another blind GPU window.

Ruling: Include the directly related idle-parent cache preference in the same bounded scheduler repair — child-first LRU selection caused both the stall and loss of parent reuse, which is material for a 1M parent — the cost is a small cache-selection policy change that must preserve capacity fallback and independent-owner progress.

Baseline: local main49d0038, product source unchanged from accepted final frontend9a6c26a5; existing resident42 and ARM HTTP/transport suites passed in the prior final window. No unchanged full baseline rerun is needed; the new RED tests establish the observed defect. R2 restored int12 at 13:07:12.973SGT, actual HTTP200/32output, original binary/environment verified.

Ruling: Reuse the unchanged sustained harness840113c and record an actual child-first arrival from the short gate or first sustained cycles — deterministic CPU tests enforce arrival order and the native trace independently establishes real arrival/progress, without adding a second measurement client — until such a cycle is observed the hardware child-first check remains NOT RUN. Every failed cycle still stops the run; no comparator exception is added.

Task1 implementation checkpoint: d770b79, deterministic RED4failures/2controls then GREEN48resident+143other applicable tests;10preexisting opt-in ignores. Seven new regressions and two strengthened source-lease tests. Actual C++ transport/resident HTTP included. Independent task review in progress; final source review and Task2 hardware remain pending.

Task1 independent review complete: specPASS/qualityAPPROVED,C0/I0/M0 at d770b79. Task1 complete; final whole-branch source review pending before any product staging. Runtime acceptance remains incomplete.

ActualTask2 checkpoint: ARM74PASS; http2-owner-mixed scopedPASS and http4-owner-short strictPASS, exactvsisolated andpreviousfrontend. Newpersistentcasehttp4-owner-sustained-24h/session60422 firstcompletecycle128.693196s,24requests/2056output inclsetup; four/family strictPASS,parentreuse236,forks0. Firstcycleparent-first, so R2warmchild-first proof still pending. Max73/70C,newthermal0,boot/linkunchanged. No30m/2h/24h qualification; int12paused since13:36:25SGT.

Actual child-first regression PASS in persistentcycle4: childaccepted5499,parent5502 beforefirstdone5903; parent51distinctadvances,allfourpublic/native/exactPASS,forks0. Parentoldslot0 is acquired by independentrequestD5500; parentrunsinidle3 withoutwaitingforDdone, directlyexercising the historical-owner repair. Parentqueuems1,firstcontent12.486s,reused0: directchildparentavoidanceworked(childslot1),but independentLRUevictedparentcache. Cachecompetitioncostremainsreported; no all-family-cache-retention promise.

Ruling: Merge the source repair locally after independent task/final review,191CPU/74ARM checks and actual2/4/child-first acceptance — source/runtime admission criteria are met, while the separate sustained delivery gate remains active on the exact built source — main membership is not production promotion or24h qualification; retain originalR2FAIL and cache-competition limitation.


User steering2026-10-05 14:22SGT: “先暂时不要跑超长轮，我着急用呢”. Controller1271573 received identity-checkedSIGINT at14:22:25.214823. Persistent60422 ended intentionally incomplete; do not restart ultra-long tests or open another service-interrupting window while user needs service. Offline work only until this constraint changes. Existing30mcheckpointPASS1807.582907s/14cycles/258requests18800outputs; last complete15cycles1932.666183s/276requests20088outputs. Original controller/remote partial errors retained; no24h qualification. BothExit0/OOMfalse,proof20810/steps20505/failed0; complete hash-verified evidence exported. Restore Worker1 thenHead0 fromcurrentcapture only, identities verified, actualHTTP200/32outputs at14:23:52.852SGT;TTFT0.771940,total2.881501s. Newfrontend2541979,Headf5ab66f5…,Worker9b00b0…. Entirewindowoffline2847.147263s; capture2089946nowhistorical. Report andCURRENT reconciled; source/runtime unchanged.

Ruling: Preserve the completed30m milestone and defer2h/24h plus affected final-source long capacity/client repeats in response to the user's immediate availability request — intentionally interrupted duration is not a spontaneous runtime defect or a fullPASS — local documentation and analysis continue without restarting model tests or changing production. The overall testing/optimization goal remains incomplete; do not mark it qualified or download a replacement model.

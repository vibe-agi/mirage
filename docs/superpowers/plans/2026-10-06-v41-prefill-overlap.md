# Prefill Arrival-Order Overlap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for task implementation and independent review. Root alone executes SSH/service/model effects. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether existing arrival-order expert compute speeds the ablated model's real-code/text prefill without hurting cached or mixed-request progress.

**Architecture:** Reuse accepted5a2f78c native binaries, existing four-state serving and the reviewed routed-prefill harness. Change only the overlap flag; preserve frozen inputs and per-case correctness/closure contracts. Keep all operational effects in a new owned directory.

**Tech Stack:** Existing C++ environment options; Python operations and offline acceptance; Markdown/JSON reports. No dependencies or downloads.

**Spec:** docs/superpowers/specs/2026-10-06-v41-prefill-overlap.md

## Global Constraints

- Only MIRAGE_V41_PREFILL_OVERLAP0/1 differs on both ranks; threshold3072, same native/model/profile, four1048576 states,192stream slots,q4096/duty50,workspace32768, other optional paths off.
- Reuse frozen16057-token four-source corpus and shorts/boundaries unchanged; reference18/policy, performance40/process, ABBAON then conditional oneOFF pair. Actual ARM count/every-request exactness/cache/terminal/closed-metric acceptance precedes successors.
- Primary cold4 long-TTFT median improves>=5% in bothpairs; all individual long and mixedlong medians<=5%regression; cached4elapsed<=5%; shortTTFT/content-SSEp95/max increase<=max(5%,0.2s). No lower-byte requirement. Allactualcount/EOS semantics preserved.
- Rootremoteownership, <85C/>=8GiB and no new thermal/boot/link/OOM; no new full1Mfill/soak, int12restore,push,reboot,power/clock,download or productionqualification. Public default remains official model.

## Review Focus

- Wrong or missing overlap on either rank must fail effective-env acceptance, even if threshold/model match.
- Reused corpus/source or cache condition changes must fail before interpreting performance.
- A fast cold median with one long or cached/mixed short regression must fail the prescribed public gate.
- Missing native terminals, stopped-pair evidence or either metric closure must block a successor.
- Lower bytes alone must not qualify overlap; samebytes with realpublicspeed/fairness improvement can pass. Tests distinguish the new hypothesis from the rejected threshold gate.

### Task 1: Freeze the minimal harness/decision delta

**Files:** Create /home/developer/.cache/mirage-ops/v41-prefill-overlap-20261006 using reviewed helpers from /home/developer/.cache/mirage-ops/v41-routed-prefill-20261006; freeze deployment-recipe.json, analyze-prefill-overlap.py, test-prefill-overlap.py, task1-operations-manifest.json, commands.md. Adapt only required paths/cases/treatment/gates; preserve originals. Runtime source unchanged. Internal SDD reports/reviews stay ignored and outside git; never force-add them.

**Interfaces:** Consume acceptedbuild2, prior stoppedA2receipt plus Root's fresh exact-owned-pair/paused-guard observation, immutable corpus and approved parser/lifecycle contracts. Produce bound recipes/files, executable command sequence and offline receipts for fresh cases http4-overlap-{a-ref,b-ref,a1,b1,b2,a2,a-off,b-off}, ports19181–19188, remote root `/home/null/mirage-prefill-overlap-20261006`. analyzer --reference, --case CASE, defaultABBA and --include-off retain per-case prerequisite checks and exclusive receipts; decisions name retained0, conditionalOFF or adopted1 explicitly.

- [x] **Step 1:** Reuse and hash the exact corpus/reference bodies and accepted runtime/model identity; map fresh roots/cases/ports/epochs and independently observed stop prerequisite. Do not rerun unchanged token preparation or mutate previous evidence.
- [x] **Step 2:** Add focused RED tests for either-rank wrongoverlap/fixedthreshold, corpus/cache change, missing terminal/metricclosure, output/EOS mismatch, fastcold with individual/fairnessregression, and bytesunchanged versus latencybased decision. Preserve existing predecessor/A1/conditionalOFF acceptance coverage. Run `python3 -m unittest -v test-prefill-overlap.py` and record expected failures.
- [x] **Step 3:** Adapt approved helpers and pure analyzers only as needed. Apply the spec's coldmedian/mixed/individual/fairness rules, removing the old10%-bytes and universal5%-mixed-improvement criteria. Run focused tests GREEN, compile changedhelpers, inspect scoped operationaldiff; no unrelated suite reruns.
- [x] **Step 4:** Freeze allreviewfile/fixture hashes and safe stagingarchive, write exact Rootcommands, self-review and report. Independent taskreview precedes Rootapprovals/staging; sourcepreparationPASS cannot stand for actualrunPASS. Commit planprogress.

Task1 source preparation complete: focused RED/GREEN29 tests, changed-helper compile and offline81-review-input/55-regular-member staging checks recorded in `/home/developer/.cache/mirage-ops/v41-prefill-overlap-20261006`. Independent review passed C0/I0/M0 with spec compliance and task quality approved. Root froze two82-pin approvals binding manifest `1213da70f9f885f1808ff230e513bb43324aba497f1b8a8a19d8dd2af374a5fc`; all seven actual-run/reporting checks remain explicit Task2 obligations, not hardware qualification. Actual remote measurements are next.


### Task 2: Run the finite comparison and publish its measured disposition

**Files:** Root actualreceipts in the operationsroot; create docs/reports/2026-10-06-v41-prefill-overlap.md and .metrics.json; narrow docs/operations/v41-cursor-serving.md interpretation only if supported; thisplanprogress.

**Interfaces:** Root consumes Task1immutable commandsequence/manifest and emits actual loaded/reference/ABBA/per-case/conditionalOFF proofs. Fresh reporter consumes completed hardware evidence, derives sanitized public results and states adopted/rejected/inconclusive with remaining OPEN productgates.

- [x] **Step 1:** Root freezes reviewedapprovals/stages safe inputs; confirms guard and currentpairedstop, actualloaded flags/model/source and ARMcounts; runs and accepts both18-request references.
- [x] **Step 2:** Root runs A1/B1/B2/A2 once; each40request case must close/collect and passcompletecorrectness/operating acceptance before successor. Evaluate allprescribed gates only at fullABBA.
- [x] **Step 3:** Run oneOFFA/B pair only ifactualdiagnosticdecision authorizes it; otherwise retainoverlap0 and markOFF NOTRUN. Never retryforawinningresult or addanotherknob.
- [x] **Step 4:** Fresh reporter publishes allphase/request/ranknumbers and operatinglimits with sanitizedprovenance; verifies against bound actualevidence; keeps exactness, descriptiveperformance and productqualificationdistinct, and identifies the next evidence-backed optimization.
- [x] **Step 5:** Independent task and wholebranchreviews, fix actionablefindings, authorizedlocalmerge, archiveledger/reviews/rulings and removeonlyownedbranch/worktree. Productgoal remainsactive.

## Self-Review

Both tasks share frozenrecipe/corpus/decision contracts; Task1owns allfive negativeclasses and successorblocking, Task2supplies actual evidence. The one treatment and fixedquantum/duty avoid conflating overlappingreads with larger chunks or lookahead. New byte-independent gate targets the actual overlap hypothesis while retaining public fairness and exactness. Alllongcapacity/client/stability/productdeployment gaps remain explicit. Existinguserauthorization chooses SDD/localintegration withoutanother permissionround. The preceding reviewed branch is integrated at `e7acdb9`; this plan is materialized on its own branch before implementation.

Completion: both task gates, additive command correction review and whole-branch review passed C0/I0/M0. Reviewed tip `49f3e0dd4f5f047de1a5c7775bcf20a5c125724b` was integrated into local main; all23 private SDD artifacts were archived and hash-verified before removal of only the owned branch/worktree. All91 accumulated rulings, including the superseding eight-as-ceiling clarification, are retained. Actual decision retains overlap0/threshold3072 and OFF NOTRUN; no runtime or generic deployment default changed. Product goal remains active, with measured concurrency balance next and full-capacity/client/stability/deployment qualifications still OPEN.

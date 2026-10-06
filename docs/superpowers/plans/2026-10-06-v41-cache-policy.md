# V4.1 Cache Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for fresh task implementation and independent review. Root alone performs SSH/staging/model/service effects. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure whether the existing LFU policy, with four or eight retained1Mhistories and four active requests, gives repeatable user-visible benefit over the fresh four-bank LRU control.

**Architecture:** A new finite operations package adopts the already tested native/frontend builds and accepted4/8-bank profiles, observes effective policy on both ranks, reuses the exact bounded workload and applies prospective paired gates. Preparation and pure/behavioral CPU tests are one coherent deliverable; actual effects and the evidence report follow its independent review. No runtime/model edit or rebuild is planned.

**Tech Stack:** Python3 standard-library operations/tests; existing native CUDA/TP2 runtime and Rust frontend; JSON proof records and Markdown report.

**Spec:** `docs/superpowers/specs/2026-10-06-v41-cache-policy.md`

## Global Constraints

- Each bank has1,048,576positions. Active cap4, duty50, quantum4096, overlap0, prefetch threshold3072, native workspace32768 and stream192 remain fixed. Shared-expert forks ON; lookahead, speculation, parked side slots and auxiliary positions OFF. Preserve checkpoints8 plus auxiliary checkpoints4 per extra bank.
- A: four banks, explicitLRU/half-life128/prefill0, cache4141/4188. B: four banks, LFU128/prefill1, same cache. C: eight banks, LFU128/prefill1, cache3654/3705. Exact accepted profiles and external allowances remain unchanged.
- Root alone performs SSH, staging, model/service effects and actual hardware measurements. Other agents perform local code, CPU tests, review or reporting. No child agents from implementers/reviewers. At most one implementation agent is active.
- No new full1M fill, ultralong request/round, long soak, download, dependency installation, power/clock/firmware/reboot change, push/pull or int12 restoration. The paused legacy guard must not be signalled: its termination restores int12.
- Existing O/A/S packages, inputs, accepted receipts and original reference8 FAIL remain immutable. Use new case identities/approvals; adopt actual build evidence without rewriting receipts or claiming a new compilation. No native/frontend/model source edit or unchanged-suite rerun.
- Complete admission precedes effects; independently pinned owned cleanup remains available after unrelated input failure. Exact both-rank/frontend closure precedes successors. Fresh processes per case; no inline performance observer. Preserve primary, cleanup and collection errors.
- Sampled temperature<85C, MemAvailable>=8GiB, unchanged boot/link/thermal state, no OOM/health incident and zero Expert I/O failures. Existing workload1800s/controller2400s/readiness330s limits remain; no extensions or retries.
- Every case uses the full same48-lifecycle schedule:24measured requests/3072measured outputs and3096outputs overall. Logical outputs/histories/counts remain exact; legal replay savings count as benefit and must be exposed, not divided away or misattributed to I/O.
- Prospective gates: phase<=1.10control; each request TTFT additive allowance `min(max(.10*control,.25),2.00)` seconds; p95/max-gap allowance `min(max(.10*control,.25),.50)` seconds; G>=1.03 and T<=.97control. Apply to cold too. Use unrounded values and existing nearest-rank/empty-interval semantics.
- A1→B1→C1, then selected X2→A2 only if eligible; at most five actual cases. Prefer B within1%of the best eligible G. Valid performance rejection permits the next scheduled screen; invalid/operational/correctness failure stops successors. Both pairs pass independently; no runner-up rescue.
- Public examples remain official-model examples. Reports are sanitized and distinguish finite configuration benefit from full1M, long stability, isolated GPU/I/O speed and broad product qualification.

## Review Focus

- A prepared recipe saysLFU while one rank still runsLRU, or the eight-bank candidate uses a four-bank profile: test both-rank observed effective values/profile/build joins, reject before workload.
- Old accepted builds are relabelled as newly compiled under a different recipe: test immutable provenance plus explicit adoption and fresh observation, with negative mismatched source/binary/profile cases.
- A performance-only rejection is mistaken for invalid execution, or invalid execution permits confirmation: test actual predecessor dispatch for both paths, wrong finalist, duplicate attempts and reversed-pair order.
- A large baseline authorizes excessive individual waits or replay savings hide missing work: test capped metric boundaries, every cold label, missing/nonmonotonic data, useful-history mismatch and valid unequal replay.
- Corrupted non-cleanup input, partial prepare, forged launch log or collector failure disables owned shutdown/masks the initial error: exercise the actual new runner/controller/service entry paths with fake transport and exact ownership assertions.

---

## Execution context

New branch starts at reviewed main`2b0d979`. Private `OPS=/home/developer/.cache/mirage-ops/v41-cache-policy-20261006`; remote owned root`/home/null/mirage-cache-policy-20261006`. Prior O is`/home/developer/.cache/mirage-ops/v41-upper-capacity-20261006`; prior S is`/home/developer/.cache/mirage-ops/v41-upper-capacity-successor-v1-20261006`; prior A is`/home/developer/.cache/mirage-ops/v41-upper-capacity-reference-v1-20261006`. All three are read-only. Existing remote bundles/profiles under`/home/null/mirage-upper-capacity-20261006` may be reused at those original paths after actual verification. Native/frontend source remains`b22664b` with matching current runtime/src trees.

### Task 1: Prepare the complete finite policy window

**Files:** Create under OPS: `policy_compare.py`, `policy_contracts.py`, `policy_controller.py`, `policy_window.py`, `policy_analysis.py`, `policy_evidence.py`, `deployment-recipe.json`, `operations-manifest.json`, `measurement-stage-files.json`, `measurement-stage.tar`, `root-commands.md`, `tests/test_policy_compare.py`, `tests/test_policy_lifecycle.py`, `tests/test_policy_preparation.py`. Copy/adapt only necessary existing service/observer/measurement/collector/parser helpers into OPS with their existing descriptive basenames; record every original hash and diff in `helper-provenance.json`. Exact resulting file allowlist belongs in the manifest. No executable changes under runtime/src.

**Interfaces:**
- `policy_compare.pair_result(control: dict, candidate: dict) -> dict`: consumes validated case results with the prior public phase/request structure; returns eligibility, G, total-time ratio, complete named gates/thresholds/margins and work-attribution classification. It must validate its own measurement shape/numbers rather than trusting a serialized `passed` flag.
- `policy_compare.select_screen(a: dict, b: dict, c: dict) -> dict`: returns selected`A|B|C`, declared decision and both paired results, using the exact spec rule.
- `policy_compare.confirm_result(screen: dict, candidate: dict, control: dict) -> dict`: binds the selected finalist and both independently passing pairs; returns the final bounded decision with no pooled rescue.
- `policy_contracts.approved(evidence=None) -> dict`, `cleanup_recipe() -> dict`, `predecessor(case: str, evidence=None, new_attempt=True, launch_token=None)`: new explicit recipe/adoption/ownership authority. Preserve independent cleanup and authenticate a real reserved runner log; no historical identity substitution.
- Root CLI: `python3 OPS/policy_window.py stage`; `python3 OPS/policy_window.py run CASE`; `python3 OPS/policy_window.py stop CASE`. Analyzer CLI: `python3 OPS/policy_analysis.py --case CASE`, `--screen`, `--confirm`. CLI/import paths must work from a foreign CWD. No agent invokes these effectful commands.
- Frozen cases/ports and configurations are the exact table in the spec. Per-case acceptance means factual validity/exactness/operating/closure; comparative performance decisions are separate. New receipts bind all consumed raw inputs and actual new controller/runner/analyzer identity, and are independently reopenable.

- [ ] **Step 1:** Write behavioral RED tests before implementation. Comparator tests independently construct exact-boundary fixtures for G1.03, total ratio.97, phase1.10, TTFT2.00s/gap.50s caps, all cold labels, nearest-rank and empty gaps; reject absent/duplicate/nonfinite/nonmonotonic values and logical-history mismatches; accept valid unequal replay with honest attribution. Cover B/C eligibility,1%tie preference, first-stage rejection, reversed confirmation and failed-pair non-rescue.
- [ ] **Step 2:** Write actual-entry-path admission/lifecycle/preparation tests using fake transport. Assert wrong effective policy/rank/profile/build/adoption, incomplete manifests, foreign CWD, changed input before observer/workload, partial prepare, duplicate/forged launch reservation, unselected confirmation, operational failure and cleanup/collector error precedence. Full-admission corruption must prohibit new effects but preserve exact-owned shutdown. Run focused tests and record expected RED failures; keep historical RED artifacts outside green discovery.
- [ ] **Step 3:** Implement the minimal new policy package and explicit build/profile adoption. Preserve reviewed S lifecycle corrections; reuse or copy named helper functions only with their actual dependencies/root assumptions accounted for. Use original profile paths or accurately derive new path-bound metadata without altering published files or budget values. Bind effective environment by observing the running process, not only container creation intent. Collect full logical/replay/metrics evidence and apply the spec's validity/performance distinction.
- [ ] **Step 4:** Run `python3 -B -m unittest discover -s OPS/tests -p 'test_*.py' -v` once after focused GREEN. Validate safe regular-member stage allowlist, complete origins/diffs/pins, no effects on import and foreign-CWD CLI admission failures with absent Root approval. Inspect changed-file whitespace. Freeze operations snapshots of spec/plan and original inputs outside the worktree, so later progress edits do not invalidate receipts. Write exact Root commands and expected evidence; no fake approval, receipt, live observation or runtime result.
- [ ] **Step 5:** Return full report with files/origins, focused/final test commands/output, manifest hashes, reusable artifact identities, unresolved concerns and explicit no-effects status. Root creates a manifest-bound review package including private new files and origin diffs; independent task review must approve before Root stages or runs any case.

### Task 2: Execute, report and integrate the measured policy decision

**Files:** Root receipts under OPS; create`docs/reports/2026-10-06-v41-cache-policy.md` and`.metrics.json`; update this plan. Only evidence-supported operator policy interpretation may be added to`docs/operations/v41-cursor-serving.md`; retain public default and official model unless a separately reviewed change is justified.

**Interfaces:** Root consumes the independently approved Task1 package and actual prior build/model/reference provenance. A fresh reporter consumes accepted raw case/decision/operating/closure inputs; it may not reconstruct missing measurements from recipe intent. The report binds chosen configuration, all rejected/NOTRUN outcomes and both paired comparisons.

- [ ] **Step 1:** Root independently approves exact Task1 input hashes, reobserves stopped pair/paused guard/boots/memory/links and adopted binary/profile/dependency identities, stages the new package and verifies both remote copies. No ARM build. Bind existing applicable4/8reference evidence with originalFAIL/reanalysis ancestry intact.
- [ ] **Step 2:** Run A1→B1→C1 with actual effective policy observations,48request accounting and exact closure after each. A valid performance rejection leaves the next planned screen eligible; any invalid/operational/correctness failure stops. Apply the frozen selector; if eligible, run exactly selected X2→A2 and evaluate both pairs independently. Stop at the declared terminal result, at most five cases; retain all failures and NOTRUNs.
- [ ] **Step 3:** Fresh reporter publishes actual per-phase rates, per-request TTFT/gaps and all gate margins, complete logical/output/history/replay accounting, both-rank host/cache/read/wait counters and operating/closure observations. Distinguish cache-only versus combined configuration attribution, smaller expert cache at eight banks, fixed-order uncertainty and remaining business gates. Independently review the report; do not present selected bounded configuration as automatic production qualification.
- [ ] **Step 4:** Whole-branch review, any single combined fix wave and scoped re-review, authorized local main merge, complete human evidence/Ruling archive and owned cleanup. Reopen final receipts after cleanup. Keep the nine-part goal active and use actual costs/failures to choose later prefill/decode/loading work.

## Self-review

The spec maps to one independently testable preparation package and one measured/reporting deliverable. Task1 covers each of the five review-focus risks with actual entry-path or independent comparator fixtures; Task2 supplies effective-policy, exact model work, actual paired performance and finite operating evidence. The same case names, port table, result functions, CLI forms and validity/performance distinction connect both tasks. No unchanged runtime suite, generic benchmark framework, hidden rebuild, extra policy sweep or unmeasured qualification is introduced. Standing continuous-execution/local-merge authorization preserves the selected fresh-implementer/independent-review method without another permission round.

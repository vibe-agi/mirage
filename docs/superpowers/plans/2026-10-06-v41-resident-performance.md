# Resident Performance Measurement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for implementation and independent review. Root alone executes reviewed SSH/service/model effects. Steps use checkboxes.

**Goal:** Export useful cumulative counters from the actual resident TP2 path, measure their overhead and locate the next prefill/decode/expert-loading optimization with short matched hardware cases.

**Architecture:** A small CPU-only capped sampler owns per-rank JSONL diagnostics. Native serving calls it at existing completed-forward/prefill boundaries and clean close, using existing thread-safe pool/Engram snapshots. No resident protocol/scheduler/kernel changes. Root performs bounded matched old/new-disabled/new-enabled cases and retains open model-client gates.

**Tech Stack:** C++20, existing nlohmann JSON/ExpertStore/Engram APIs, existing CMake tests, pinned ARM/CUDA build and owned TP2 measurement helpers; no newdependencies.

**Spec:** docs/superpowers/specs/2026-10-06-v41-resident-performance.md, under the nine-target product spec.

## Global Constraints

- Same pinned drowzeys overlay/model metadata and readonly original/inherited files; no requantization, tensor math change, profile change or new modeldownload in this plan.
- Preserve actual4x1048576state allocation,expert/stream/I/O budgets,q4096/duty50, no side/speculation/overlap/lookahead.1/2/4means active-request load at the same four-statebank;8states is separatefuturework.
- No per-request attribution of cumulative interleaved counters; no GPU/communication exclusive-time claim from host-call elapsed time; no new synchronizations/collectives/threads.
- Diagnostics disabled by default. Exclusive boundedregularfiles; no credentials/prompts/tokenIDs in metrics. Failure to log cannot alter inference or conceal modelerrors.
- No full1Mfill/longsoak,officialrestore,push,reboot,firmware/power/clocks. Root owns remoteeffects and exact serving controllers; stop onlyownedpair on realoperatingfailure. Current native-overlay runtimegate remainsOPEN.

## Review Focus

- Interleaving can make serial deltas false: cumulative scope and no requestID attribution are tested/documented inTask1.
- Logging could change output/error or block forever on a new worker: Task1 uses existing safe boundaries/no thread and tests return/exception preservation, cap and fail-disable behavior.
- Counter sampling/flush can perturb throughput: Task2 compares identical newbinary loggingoff/on, separate from old/newdisabledcorrectness.
- Stage/timer names can be mistaken for kernels or output tokens: Task1 uses one-row-forward/prefillhost names, Task2 joins actualpublic/native outputcounts independently.
- Snapshot/shutdown lifetime or stale evidence could mislead: Task1 tests exactlyonceclose/failuremarkers; Task2 binds each rank log to its own binary/CID/model/case and rejects partial collection for delta claims.

### Task1: Implement opt-in cumulative resident diagnostics

**Files:** Create runtime/experiments/deepseek_v41/serve/resident_metrics.hpp and tests/resident_metrics_test.cpp; modify serve/CMakeLists.txt, serve/v41_serve.cpp and docs/operations/v41-cursor-serving.md. Keep CUDA dependencies out of the pure-host component/test. Reuse counters_json and existing snapshot methods; do not duplicate46-field bookkeeping.

**Interfaces:** A typed config carries dir/interval/maxbytes/rank; a snapshot provider supplies current Expert/Engram JSON from existing APIs. The sampler accepts completed one-row-forward/prefill work with elapsedhosttime/inputrows, emits at minimuminterval plus initial/cleanclose, and exposes disabled/failed/cappedstatus without throwing through modelwork. Keep clock/provider/writer seams minimal and injectable for deterministichosttests; names may follow existingstyle. v41_serve wraps completed hooks without changing order/results/exceptionpropagation, and owns sampler lifetime before poolteardown.

- [ ] Read exact current hook/snapshot/lifecycle seams and write meaningful failing CPU cases: disabled no work; cumulative interleaved input updates/timed eligibility; invalidconfig/existingfile/symlink refusal; cap leaves onlycompleteJSONlines; provider/writefailure reported and disables once; successful/failed modelreturn preserved; cleanclose recorded once and resource lifetime safe. No artificial source-string tests.
- [ ] Implement the scoped sampler and native hook integration; native maths/protocol unchanged. Include start/interval/close semantics and the exact scope/units/limits fromspec. Sample interval computation must avoid unsignedunderflow/overflow and replay duplicateclosing.
- [ ] Run RED/GREEN targetedtest, relevant existing host serving/replica tests only, and whitespace/build checks. Use `cmake -S runtime/host -B /home/developer/.cache/mirage-ops/v41-resident-performance-20261006/cpu-build -DCMAKE_BUILD_TYPE=Debug -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/home/developer/.cache/mirage-ops/hardening-20261003/integration-main/host-build/_deps/nlohmann_json-src`, then build/run the new `mirage_deepseek_v41_resident_metrics_test` target and relevant existing replica targets. Reuse the already present pinned JSON source; no downloads. Document envsetup and how to interpret counters without exposing machinepaths or variant as publicdefault. Commit onlytaskfiles, supply report and independent taskreview. No SSH/GPU/service/build-dependency effects byimplementer.

### Task2: Build and obtain actual matched performance evidence

**Files:** Root-owned operations /home/developer/.cache/mirage-ops/v41-resident-performance-20261006, source-pinned exact recipes/fixtures/analyzer; docs/reports/2026-10-06-v41-resident-performance.md and thisplan.

**Interfaces:** Consume Task1 source/testreview, current native-overlay live owner receipts and same-weight references. Produce bothARMnativebuildidentities, percase loadedmodelproof/tokenexactness, bounded diagnostics, matched userlatency/throughput/operatingdata and one justified nextoptimization choice. This does not close inherited clientquality/native-final-overlap failures byitself.

- [ ] Root prepares actual sourcebuild/owned-handoff/case/collectionrecipe and independent review beforeeffects. Recheck both currentowners/pausedlegacyguard; preserve original/native-overlay artifacts and all failedoutcomes. The nextcandidate is another selected-model experiment, not a qualifiedproductionpromotion.
- [ ] Build on bothmachines using pinnedexistingimage/toolchain, run relevantARM checks and verifybinary/source/modelidentities. In fresh ownedprocesses compare old versus newloggingdisabled on sameweightfrozen shortrefs, including concurrent/cancel isolation. Any output/ownership/operatingfailure is retained and diagnosed beforefurthercases.
- [ ] Define exact16K/128out and shortcached/mixed active1/2/4request corpus, order, seeds, cachepreconditions and trialsequence beforemeasurements. Run bounded loggingoff/on matchedrepetitions with samebinary/packages/budgets. Collectbothrankmetrics without full1Mfills/soaks; retain dataavailability/caps/errors/samplingcost, not justsuccessfulsamples.
- [ ] Report publicTTFT/elapsed/true outputtoken rates andnativeprogress separately from cumulativeforward/prefill/cache/SSD/Engramcounters. Quantifyloggingoverhead and remainingconfounders. Select one nextbackendoptimization supportedbydominantmeasuredcost; if counters do not distinguish GPU/communication, state that and prepare the minimum needed separate measurement.
- [ ] PublishactualPASS/FAIL/NOTRUN and pendingmodelclientgates, independentwholebranchreview, authorizedlocalmerge/ownedcleanup. Keep overallgoalactive and proceed to the evidence-backedoptimization on a newbranch; no umbrella performance/readinessclaim.

## Authorization and self-review

Existing user authorization covers SDD, continuousmaintenance and localmerges. This plan makes missing resident backend measurements concrete; it neither replays the rejected clientprompt nor weakens its assertions. Two tasks have separate CPU/source and actualhardware deliverables. Diagnostic overhead and scope are explicit; operatingguards remain85C/8GiB/no newthermal/boot/link/OOM. Root will review concreteoperationalcommands only afteractualTask1artifactfacts areavailable, withoutanotherpermissionround.

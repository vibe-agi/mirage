# V4.1 adaptive prefill scheduling

## Purpose and evidence

Improve useful output throughput and concurrent response latency on the two Spark machines running the selected drowzeys V4.1 Flash overlay. Preserve the broader goals: 1,048,576 positions per conversation, an efficient concurrency within 1..8, faster prefill/decode and expert loading, correct TP2 operation, stability and reproducible open source deployment. Public model examples continue to use the official model. This change addresses scheduling; joint decode execution and the remaining quality/deployment qualifications remain subsequent work.

The [completed cache-policy report](../../reports/2026-10-06-v41-cache-policy.md) retained four histories/four active/LRU. Its baseline cached aggregate rate was14.607 output tokens/s; all three configurations experienced roughly six-second stream gaps during prefill. Eight relevant largest gaps coincided with one completed3768/4096-position prefill lasting5.47–6.43s in sampled host counters. This is observational timing evidence, not an exclusive GPU decomposition.

`resident_scheduler.rs` holds one cursor exchange until its authoritative reply. Its configured4096-token quantum therefore blocks later decode advances for the duration of a large prefill. Duty50 then reserves a nominal equally long interval before another prefill; scalar work can occupy it, but prefill-only work can leave the lane idle. Smaller native advances already exist and preserve the cursor/protocol contract. Actual numerical equality under a different chunk shape still requires model validation.

## Global Constraints

- Preserve 1,048,576-position target capacity per conversation and negotiated active limits1..8; do not shrink context or add state banks, model allocations, quantization, dependencies, protocol versions or physical lanes.
- Keep fixed scheduling as the public default, with existing quantum256/duty100 defaults and unchanged fixed-mode behavior. Adaptive scheduling is explicit opt-in; the measured comparator remains quantum4096/duty50/four histories/four active/LRU.
- Preserve owner/source leases, cached-first/replay classification, digest/output validation, one pinned exchange, bounded admission/fairness, mailboxes and request/cancel/transport deadlines. No preemption or hard latency guarantee is claimed.
- Keep model/tokenizer/native artifacts, expert cache4141/4188, prefetch threshold3072, overlap0, shared expert forks on and speculation/lookahead off during this comparison. Root alone performs remote, native/ARM build, service and model effects.
- No new filled1M run, ultralong request or long soak; no dependency download/install, push/pull, reboot, power/clock change or int12 restoration. Agents work locally, one implementer at a time, with no child agents.
- Require exact generated tokens, logical counts, normal stops and authoritative terminal history fingerprints; preserve every failure. Performance gates are fixed before measurement and cannot be loosened after results.
- All nine user objectives remain active. This finite scheduling comparison does not establish filled-ablated1M quality, natural-client collaboration quality, long stability/recovery or independent OSS deployment.

## Interface and defaults

Add public `PrefillScheduling::{Fixed, Adaptive}`, deriving Clone, Copy, Debug, Default, PartialEq, Eq and Serialize; Fixed is default, serialized values are `fixed`/`adaptive`. `ResidentConfig.prefill_scheduling` and `ResidentStatus.prefill_scheduling` use this type. Re-export it from `resident_scheduler` if implemented in a private policy module.

Parse `MIRAGE_CURSOR_PREFILL_SCHEDULING`: absent means fixed; only exact `fixed` and `adaptive` values are accepted in resident mode. Empty, whitespace, case variants or unknown text fail startup. Serial mode ignores this resident setting as it does existing cursor settings.

Expose `ResidentStatus.adaptive_prefill: Option<AdaptivePrefillStatus>`, None in fixed mode, with effective positive `min_tokens`, `bulk_max_tokens`, `contended_max_tokens`, and `target_ms=1500` in adaptive mode. These are policy bounds, not the last dispatch size or an SLA. This small status addition permits actual deployment verification without a new telemetry subsystem.

Use `resident_scheduler/prefill_policy.rs` for the enum, serializable policy status and the bounded duration estimator. Keep actor integration in the existing scheduler. No unrelated file restructuring.

## Adaptive behavior

One fixed algorithm, with no extra tuning flags:

- Bulk ceiling is `min(config.quantum, 4096)`; existing validation already requires quantum at most the negotiated native maximum.
- Contended ceiling is `min(bulk ceiling, 1024)`; minimum is `min(bulk ceiling, 256)`.
- Seed whole-exchange cost is3,000,000ns per committed input position. Target is1,500ms. A contended budget is `floor(target_ns / cost_ns)`, rounded down to a multiple of256, then clamped to minimum/contended ceiling. For quantum below256, use that positive quantum.
- Update cost using actual committed rows: `sample = max(1, ceil(elapsed_ns / rows))`; `new_cost = max(sample, floor((7*old_cost + sample)/8))`. Checked integer arithmetic must not panic or wrap; errors fail the scheduler through its existing failure path. No floating point and no per-token retained state.

At each dispatch, scalar demand means an accepted, noncancelled active cursor that either is decode-ready under the existing authoritative replay predicate or qualifies for the existing one-time cached-first probe. Pending arrivals also request a contended input budget, even when they cannot yet acquire an owner/slot; they do not by themselves impose a pacing wait.

Maintain independent prefill rotation for adaptive mode at every duty, including100. Adaptive prefill is eligible when the existing global duty opening has arrived **or** no noncancelled scalar work is runnable. Only the next independent prefill turn may use this eligibility. Normal group/request rotation, cancellation turns and the bounded begin/refusal budget remain. Cached probes do not rotate the prefill turn. This avoids strict decode priority that could starve long work.

For a selected actual prefill, use the contended budget when scalar demand or pending arrivals exist, otherwise the bulk ceiling. For adaptive scalar decode and cached-first probes send budget1, including duty100. This bounds newly discovered lost-state replay in an apparently scalar operation; the lower authoritative reply reclassifies subsequent work normally. Fixed mode retains its existing budgets and duty100 semantics.

After each successful actual prefill, compute the existing global duty opening from complete exchange elapsed time. A following prefill-only turn can bypass that wait. Recompute from the latest prefill; unused scalar reservation does not accumulate. With scalar demand, honor the opening. Begin, cancel, receive, expire and sticky failure behavior remain unchanged. A decoder arriving during an already launched bulk operation waits for that operation; no in-flight work is interrupted or duplicated.

Train the estimator only after `apply` accepts a successful nonterminal Yield: the operation was prefill with a contended budget, the cursor was already prepared before dispatch, was not cancelled before or during the exchange, produced no Token observation, and advanced authoritative position by a positive count at most both its sent budget and1024. Capture required values before `apply` can release a terminal cursor. Exclude first preparation, cached probes, scalar advances, bulk samples, final prefill/decode, terminal replies, lower/unchanged positions and rejected/malformed batches. Also exclude a token-free Yield whose resulting position exhausts its prior prefill deficit: target is `prompt_len` before initial prefill, or `prompt_len.saturating_add(emitted).saturating_sub(1)` after prefilled; position≥target cannot train even without a Prefilled observation. This is estimator admission only and does not reject a valid reply or alter replay classification. Observe actual position delta, never requested budget. Zero elapsed time is valid and its cost sample is clamped to1ns. An invalid batch must not train the estimator or expose corrupt output.

## Verification and finite comparison

CPU tests use the existing Controlled backend and paused Tokio time to prove dispatch behavior, not just arithmetic helpers. Cover fixed compatibility; adaptive cold work without clock advancement at active1/4/8; mixed demand, independent turns and sustained arrivals; scalar/probe budget1; replay recovery and sample exclusions; in-flight arrivals/cancellation with no second exchange; deadlines/source leases; bounded adaptation and configuration/status. Add an actual C++ child interoperability check for adaptive histories and cap handling using the already built unchanged CPU backend. No model computation is needed to test near1M admission bounds.

The model comparison uses the same selected four-bank allocation, model, native executables and corpus on both arms. Only the rebuilt frontend policy differs. Reuse the existing finite48-lifecycle workload (24 measured requests×128 outputs,16 resets,8 primes) with its exact original four phases and request bodies. This holds the logical work constant and provides16,057-token cold inputs, short cached requests, mixed/queued callers and replaying followups; it includes no filled1M request. All exactness/accounting checks run before accepting any speed result. Boundary sizes and injected late arrivals are covered precisely by CPU/actual-child tests; model-capture evidence must show actual adaptive budgets and correct subsequent output/history. No separate duplicate GPU reference corpus is required for this frontend-only change.

Run fixed A1 → adaptive B1. If B1 is valid and passes the frozen gates, run adaptive B2 → fixed A2; otherwise end the comparison and retain A. Maximum four full cases. Each pair must independently pass every gate; no repeated failed arm, rescue parameter sweep or result-dependent cohort definition. The original old-case verdicts remain untouched. A new model/reference, transport, correctness or operating failure ends the window after owned cleanup; performance-only rejection terminates selection without pretending a runtime failure.

Freeze cohorts by measured phase, prompt-length class and submitted cache intent before execution. Existing names map cold4 to one long-cold cohort, cached4 to one short-cached cohort, and mixed8/followup8 to separate long/short intent cohorts according to the fixed fixture schedule. Publish every request label, actual reuse and timing. Compare sorted per-request metric vectors within a cohort, never regroup by observed candidate reuse.

For each pair, candidate must have measured-phase total T≤A/1.05 (equivalent useful output rate≥1.05), every phase elapsed≤1.10A, cached4 elapsed≤1.05A, and full workload elapsed including setup≤1.05A. Mixed8 cohort-wide maximum content gap must be≤0.75A; other phase maxima≤A+max(0.10A,0.5s). For every sorted cohort element, TTFT/completion latency≤A+max(0.10A,2s), p95/max content gap≤A+max(0.10A,0.5s). Also each request's cumulative stall burden (sum of content intervals>1s) must be≤its baseline cohort maximum+max(10% of that maximum,1s). Singletons retain individual comparison. Sorted-vector upper bounds already bound every request by the cohort worst-case bound. Nearest-rank p95 and empty-vector zero match the existing analyzer; decisions use unrounded values. Cohort comparisons permit an equivalent caller's stall to move while rejecting increased worst delay, affected-user count or accumulated stalls. These are relative experimental gates, not an absolute latency SLA or statistical significance claim.

Both ranks must remain below85°C, MemAvailable at least8GiB, with unchanged boots/physical links/thermal counters, no active thermal slowdown/OOM/expert-I/O failure, complete capture and exact owned closure. Preserve1800s workload,2400s controller and330s readiness limits. Work conservation can increase sustained load; these finite gates qualify only the observed windows.

The validation preparation must independently bind the new frontend executable and tests to its exact source, distinguish it from reused native source/binaries, and verify the loaded mode/status before each workload. Reuse the existing controller/fixtures/checks where applicable; do not rebuild an unchanged native stack or invent a generic operations framework. Report frontend/native identities, logical/replayed work, useful aggregate rates, TTFT/gaps/stall burden, whole-case time, both-rank counters and operating observations, including all failed gates.

## Deferred architecture and completion boundary

True multi-row decode remains the next direct throughput project: negotiated batch operations and ordered distinct cursor descriptors; per-row bank/position/sampling state; jointly executed dense/shared/experts; per-history attention/Engram/compressor addressing; rank0-ordered TP2 messages; per-row exact outputs/history and scalar fallback; workspace within the existing1M memory budget. Existing same-history multi-row kernels do not establish this support. Layer-level prefill suspension likewise requires durable intermediate activations and a new state boundary.

This plan completes only when the implementation and evidence are independently reviewed, the finite comparison is reported honestly, and sound work is merged to local main with its owned branch cleaned up. A failing performance candidate remains disabled. The broader nine-goal objective remains open.

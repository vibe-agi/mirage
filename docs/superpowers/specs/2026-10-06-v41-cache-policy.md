# V4.1 expert-cache and history-retention experiment

The user's objective remains fast useful output, fast prefill/decode, accurate expert loading, 1M per conversation, an efficient balance within eight concurrent requests, reliable TP2, stability and reproducible open-source deployment. The measured model is the pinned drowzeys V4.1 ablated overlay; public deployment examples continue to use the official model. This finite experiment addresses expert-cache policy and retained histories. It does not complete filled-1M quality, natural real-client overlap, long stability or independent deployment qualification.

## Evidence and choice

The completed upper-capacity plan at `2b0d979` retained four banks/four active requests. Its eight-bank/four-active diagnostic reduced followup elapsed from 198.591 to 84.958 seconds, with uncached input falling from65,230 to8; cold elapsed increased11.48%, cached3.68% and mixed3.08%. The diagnostic remains excluded from that completed selector.

Compare three fresh configurations, then confirm only the eligible preferred candidate in reversed order. A four-bank-only LFU comparison would be cheaper by one case but would leave the observed retention opportunity unanswered. An eight-bank LRU arm, prewarm changes, faster victim selection, duty changes and policy sweeps are separate work. The current combined candidate cannot isolate LFU's causal effect at eight banks.

| Configuration | Allocated banks | Active cap | Eviction | Half-life | Prefill score | Rank0/rank1 expert cache slots |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| A | 4 | 4 | `lru` | 128 | 0 | 4141/4188 |
| B | 4 | 4 | `lfu` | 128 | 1 | 4141/4188 |
| C | 8 | 4 | `lfu` | 128 | 1 | 3654/3705 |

Use explicit `MIRAGE_V41_EVICT`, `MIRAGE_V41_LFU_HALF_LIFE` and `MIRAGE_V41_PREFILL_LFU` values. The existing runtime implements these knobs; no native/frontend/model source change or rebuild belongs to this plan. Preserve its global layer-wrap score decay, all-slot LFU victim selection, pin/readiness behavior and prefill scoring semantics.

## Global constraints

- Each bank has1,048,576positions. Active cap4, duty50, quantum4096, overlap0, prefetch threshold3072, native workspace32768 and stream192 remain fixed. Shared-expert forks ON; lookahead, speculation, parked side slots and auxiliary positions OFF. Preserve checkpoints8 plus auxiliary checkpoints4 per extra bank.
- Preserve both-rank accepted four/eight-bank profiles, fixed effective external allowances, model/tokenizer/official prewarm publications, I/O engine/registration, numerical kernels and sampling. Observe actual effective policy, executable and profile independently on both ranks before workload. Configuration values in the recipe alone are insufficient.
- Root alone performs SSH, staging, model/service effects and actual hardware measurements. Other agents perform local code, CPU tests, review or reporting. No child agents from implementers/reviewers. At most one implementation agent is active.
- No new full1M fill, ultralong request/round, long soak, download, dependency installation, power/clock/firmware/reboot change, push/pull or int12 restoration. The paused legacy guard must not be signalled: its termination restores int12.
- Existing O/A/S packages, inputs, accepted receipts and original reference8 FAIL remain immutable. Use a new owned namespace and unique case identities; previous approvals do not authorize new cases. Reuse actual builds through explicit adoption of their original evidence and fresh file/process observations, never by rewriting an old recipe/build receipt or inventing a new compiled result.
- Complete admission precedes stage/prepare/start/observer/workload. Owned shutdown uses separately pinned minimal ownership authority and must still work after an unrelated workload/input check fails. No successor may start before exact both-rank/frontend closure. Preserve primary errors alongside cleanup/collection errors.
- Every case uses fresh native/frontend processes and the same existing prewarm/warmup/readiness procedure. No inline native observer during performance; capture native traces after owned stop. No result-driven warmup, deadline extension, knob adjustment or retry.
- Sampled temperatures must stay below85C, MemAvailable at least8GiB, both physical links up, unchanged boot identity and thermal counters, no active thermal slowdown/OOM/health incident, zero Expert I/O failures, complete metrics and exact owned closure. These are finite observations, not long-term qualification.
- Existing finite limits remain: workload1800s, controller2400s, readiness330s inside a360s runner wait; cleanup/controller-wait/collector limits remain those of the reviewed predecessor. An identity/admission/correctness/operating/timeout failure stops the experiment.
- Public reports contain no credentials, private request bodies, machine process/container identities or private absolute paths. Public deployment examples remain official-model examples. Model provenance and bounded measurement limitations remain explicit.

## Work and correctness

Use the identical existing request bodies and fixed phase schedule: cold-4, cached-4, mixed-8, followup-8, with its reset and prime operations. Long inputs are16,057tokens and short inputs237/334/430/525tokens. Each measured request generates128greedy tokens. Each case has48accepted lifecycles:24measured requests/3,072measured outputs,16single-output resets and8single-output primes, totaling3,096outputs.

All48logical requests must match the accepted native/public comparator by label: generated token IDs, authoritative terminal position/digest, logical input/output counts and normal completion, joined to identical fixture/request bodies. The accepted parser exposes these history fingerprints, not a separate raw native token-history array or KV-state reconstruction; preserve that evidence boundary. Require legal state ownership, no dropped/duplicate lifecycle, early EOS, HTTP/native error or relaxed numerical tolerance. Cached-4 must retain236/333/429/524positions, with one uncached position each and zero creation. Physical slot IDs and legal order may differ.

Logical work must match; executed replay need not. Preserve each request's actual input/cache/creation/output use, native reused/prefilled/progress positions and raw history/terminal evidence. Reconcile logical history and reuse/replay through the unchanged parser. Unknown missing logical work or inconsistent history is invalid. Preserve both ranks' raw first/last counters and deltas, including prefill positions/runs, one-row calls and expert lookups. Counter differences must be reported with their observed setup/warmup/replay scope; overlapping cumulative counters are not required to equal an invented per-request decomposition.

Valid replay savings count toward end-to-end business benefit, including scheduling-mediated savings at four banks. Unequal executed work is not automatically rejected. It prevents attributing the whole benefit solely to faster expert loading. Matching aggregate counts alone also does not establish equal call order or isolated I/O causality. Do not normalize away saved replay or label logical reads as physical SSD bandwidth or host counters as exclusive GPU time.

## Prospective performance decision

For a candidate/control pair use measured client phase times `t[p]`, actual measured output rates `r[p]`, and `T=sum(t[p])` across the four phases. Setup/reset/prime are excluded from T and must be reported separately in full-case duration. A candidate is eligible only when valid and all these checks pass, without rounding before comparison:

1. Each phase elapsed is at most1.10times control, including cold.
2. Every same-label measured request in every phase, including cold, satisfies `TTFT_candidate <= TTFT_control + min(max(0.10*TTFT_control,0.25),2.00)` in seconds.
3. Its nearest-rank p95 content gap and maximum content gap each satisfy `candidate <= control + min(max(0.10*control,0.25),0.50)` in seconds, using that metric's own control value.
4. Equal-phase geometric rate gain `G=exp(mean(log(r_candidate/r_control))) >=1.03` and total measured-phase elapsed `T_candidate <=0.97*T_control`.

TTFT is submission to first nonempty content. Gaps are between nonempty content chunks, not tokens. Preserve the existing empty-interval convention, report interval counts, and do not interpret a single chunk as smooth decode. Missing/malformed/nonmonotonic data is invalid, not zero. Report every threshold and margin, including passing requests. These chosen relative guards are not an absolute business SLA; existing mixed/followup waits approaching three minutes remain visible.

Cases and ports are fixed prospectively:

| Case | Configuration | HTTP/TP2 ports | Condition |
| --- | --- | --- | --- |
| `cache-screen-a` | A | 19321/48021 | first fresh control |
| `cache-screen-b` | B | 19322/48022 | valid A and exact closure |
| `cache-screen-c` | C | 19323/48023 | valid B and exact closure, even if B fails performance |
| `cache-confirm-b` | B | 19324/48024 | B selected after screen |
| `cache-confirm-c` | C | 19325/48025 | C selected after screen |
| `cache-confirm-a` | A | 19326/48026 | selected confirmation valid and exactly closed |

Run A1→B1→C1. A case is valid when identity, exact work, operating and closure checks pass; failing only comparative speed/latency thresholds is `REJECTED_PERFORMANCE` and permits the next already planned screening case. Operational/correctness/invalid evidence yields `STOP_OPERATIONAL_OR_INVALID` and no successor.

If neither candidate is eligible, finish `RETAIN_A_NO_ELIGIBLE_CANDIDATE` after three cases. If one is eligible, select it. If both qualify, choose B when `G_B >=0.99*max(G_B,G_C)`, otherwise C. The1% neighborhood is a resource preference, not statistical equivalence.

Run only the selected X2 and then A2, both fresh and using the full48-request workload. X1/A1 and X2/A2 must independently pass all gates. Do not compare X2's performance with stale A1 before A2, pool away a failed pair, select the runner-up after failed confirmation or add another repeat. Valid confirmation rejection gives `RETAIN_A_CONFIRMATION_REJECTED`; success gives `SELECT_B_BOUNDED` or `SELECT_C_BOUNDED`. At most five actual cases,240accepted lifecycles,120measured requests,15,360measured outputs and15,480total outputs. No automatic deployment follows the bounded decision.

## Implementation and proof boundaries

Implement only a compact new operations recipe/driver/comparator over named reused helpers, adopted actual builds and existing profiles. Keep original modules/files immutable; do not monkeypatch historical identity/approval checks to make a new case appear old. Copy/adapt a helper into the new package when it needs different roots or behavior, record its exact origin and diff, and review the actual executable path. Freeze source/build/model/profile/workload/helper pins and safe regular-file stage membership before Root effects. Bind the actual new controller/runner identity, exclusive launch reservation, predecessor decisions and effective policy.

The new manifest should pin durable operations snapshots of spec/plan and stable prior evidence, rather than mutable checkout paths. Freeze those snapshots with the preparation package before independent review and Root approval; keep later plan progress outside accepted inputs. A changed local working tree must not silently change the running recipe. Historical RED reproductions remain outside ordinary green discovery in this new mutable package.

Offline tests must exercise actual dispatch/admission/cleanup paths with fake transport and independently constructed comparison fixtures, including boundaries and invalid cases. Test reuse of old build provenance without fabricating a new build, both-rank policy/profile mismatch, new case/port identity, foreign working directory, corrupted full-admission input after ownership exists, launch-reservation authentication, collector error precedence, performance rejection versus invalid stop and conditional/reversed confirmation. Do not run unchanged runtime suites or real remote fault injection for this environment-only experiment.

After independent preparation review, Root observes fresh physical prerequisites, stages only new helpers/authority, verifies adopted artifacts and executes the finite order. A fresh reporter publishes the decision, all per-request timing/work/gates, actual memory/thermal/SM samples and both-rank counter limitations. Independently review that report and the complete branch, merge locally under existing authorization and preserve evidence before owned cleanup. The overall nine-part goal stays active.

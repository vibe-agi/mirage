# V4.1 bounded prefill-overlap comparison — 2026-10-06

**Reject overlap=1 and retain `MIRAGE_V41_PREFILL_OVERLAP=0` at threshold 3072 for this tested drowzeys model/profile.** Cold long-request median first-content delay improved 6.518% in A1/B1 but only 4.652% in A2/B2, below the required 5%. Pair 2 also failed the individual cold and mixed4 long-A regression limits. Pair 1 passes all 36 gates; pair 2 passes 33/36. Mixed-long medians and all short-request fairness and cached elapsed gates pass both pairs. The repeatability/fairness contract rejects the treatment despite descriptive phase speed improvements.

References, all four per-case correctness/accounting acceptances, both-rank operating bounds, clean diagnostic closure, shutdown and collection are **PASS**. The final diagnostic analyzer exit 1 is a prospective performance rejection with `errors=[]` and `policy_equivalence=true`. Diagnostics-OFF confirmation is **NOTRUN**. Runtime/product qualification remains **OPEN**; all six owned cases stopped, no service is left by this window, and no historical service was restored. Public deployment default remains official V4.1.

The [sanitized metrics](2026-10-06-v41-prefill-overlap.metrics.json) retain unrounded phase/request/rank values, all 72 prescribed gate Booleans and margins, exactness signatures, loaded-policy/stop/collection results and bound proof hashes. Markdown rounds to three decimals; gates use unrounded evidence.

## Fixed treatment and portable provenance

Only `MIRAGE_V41_PREFILL_OVERLAP=0` (A) versus `1` (B) changes, explicitly loaded on both ranks. Threshold 3072, quantum 4096, duty 50%, native workspace 32768 and selected native packages/profile stay fixed. Existing build2 binaries are reused; no arithmetic, kernel, build or generic deployment default changes. Baseline already has automatic expert waves and I/O/compute overlap opportunities; overlap1 changes explicit arrival scheduling, launching ready experts and bounded miss batches. Fixed output/history equality supplies no fresh proof of every GPU intermediate bit.

| Fixed item | Actual value |
| --- | --- |
| Model | drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed |
| Revision | 87bb9850e6f49fd20ad9c8516b7817215cbbf5fc+native.bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643 |
| Native runtime source | 5a2f78c6db07415feda8f49913e7a2b6eae38fa7 |
| Frontend source | 3c5ca10109b990fe9028bd9323c2fc7bbf03d671 |
| Frontend executable SHA256 | 1cddd6f4455b781911c22366453831d00e412cc94ea648856fd5c572cf4e55a2 |
| Reporting BASE | 6052f4dc31939d2deaa92107b1352e28707812af |
| Model content manifest SHA256 | bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643 |
| Tokenizer SHA256 | c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b |
| Expert profile SHA256 | 3cf9061adf82f4ce79da6e4ebc63929f09cf3537a9f8a543e294642702be1b5f |
| Capacity | 4 × 1048576 positions allocated; physical sessions 1; 192 stream slots/rank |
| Switches | side/speculation/decode and prefill lookahead OFF |
| Performance diagnostics | ON; 1000ms minimum interval; 16MiB/rank cap |

Native raw executable hashes: rank0 `7848a119a89bf1f0f02d96bbc2a47dfe2e28f86eccff27570d82654525fcefb7`; rank1 `8a087c8759ec30532434181e549668f91a10b68e040f6fb55da373b47e74af13`. Both stripped binaries hash to `20b59c21a3cd1ad5a699faff0905fdcf6fb7cb49b055b950f4dd4e5084dba935`. JSON separates runtime binary/source, model pack/index/publication/profile, and documentation identities. Native source is distinct from documentation HEAD.

The initial [spec](../superpowers/specs/2026-10-06-v41-prefill-overlap.md) and [plan](../superpowers/plans/2026-10-06-v41-prefill-overlap.md) are pinned at `0abbcc03483e4d61b8c5104b8b7e681fa96cc2f3`; JSON `initial_spec_plan` binds original blobs. Plan progress changes current bytes. The Task1 source manifest binds 81 original files; both original 82-pin approvals remain immutable. Additive command erratum/approval is separate. Evidence names in JSON are portable relative labels; source hashes expose no raw inputs or model outputs.

| Bound actual proof | SHA256 |
| --- | --- |
| root-execution-handoff.json | 0f1b357f27dde6086d33d3b6a050422f562f53bfdbdb32c60024d00333ad165c |
| prefill-overlap-diagnostic-analysis.json | 9946d96cad333aa6d0db2d418f78142e3f2b4a5866c2e5df11af1e2ec08835d0 |
| native-reference-acceptance.json | efb8eded5dae14946f42df77c2ab5e934b377dce383b5cfd7a5b7a747fdda88e |
| deployment-recipe.json | ee8292448d15d5431a235fecdda8e0b51b17ae8ccaa77269a2472d6cf03c6744 |
| task1-operations-manifest.json | 1213da70f9f885f1808ff230e513bb43324aba497f1b8a8a19d8dd2af374a5fc |
| measurement-recipe-approval.json | f7beb611ca25733c65126d76e3e667b8640fa81911c7325ec751f6c07e3f1914 |
| performance-analyzer-approval.json | 6a8f4863a4707069fb7643747285cb59f9371ea7d3d6cb2322397c990f6ff5a7 |
| command-erratum-approval.json | 383afecc0d3e151da3c949e0f509eaf724746ec1d4cc04848adb777348054477 |
| root-a-ref-stop-authority-resolution.json | 18920ec03aa811f55750c0ebfcc16e7621a2af9cdcb3e8819c40fb723a0db095 |

Aref's first normal stop rejected a relative controller argv before effects. Root verified exact identity/cwd/source/recipe and used the existing ordinary stop-request. The independently reviewed additive absolute-path command erratum preserved frozen sources, original approvals and completed Aref evidence. Subsequent absolute-argv stops completed normally. No measurement was rerun.

## Frozen substantive corpus and actual exactness

Four distinct committed real-code/text bundles at `bca66b58106ea02325a99e5d3eb636f91e7c6cb1` were reused byte-for-byte, with no repetition padding or downloads. Actual ARM frontend/tokenizer recount confirms 16057 input tokens each; short A/B/C/D inputs are 237/334/430/525. JSON retains source-file/excerpt/body hashes and exact zero-based half-open UTF-8/character ranges.

| Long | Kind | Selected committed sources / UTF-8 ranges | Input tokens |
| --- | --- | --- | --- |
| A | code | runtime/backends/deepseek_v41_ffn/src/plugin.cpp [0,53768) | 16057 |
| B | code | runtime/services/deepseek_v41_agent/src/engine.rs [0,63589) | 16057 |
| C | technical_text | docs/plans/runtime-performance-todos.md [0,56831) | 16057 |
| D | technical_text | docs/research/vllm-serving-seams-20260921.md [0,53032); docs/research/prior-art-expert-virtual-memory.md [0,11850) | 16057 |

Code B selects engine.rs only; its recorded scheduler excerpt is empty/unselected. Text D spans two documents. “Cold” resets application history and gives no OS/SSD cold-cache guarantee.

Aref/Bref each accepted 18 requests: 17 normal plus one intentional cancellation. Original 14 requests and sequential boundaries 4095/4096/4097/16057 passed. All 17 normal native output sequences, ending positions/history, public contents, stops and actual counts match between policies; cancellation isolation passes. Cancellation timing is outside those normal signatures.

| Reference | Normal / cancelled / accepted terminal | Actual outputs | Cancel retirement s |
| --- | --- | --- | --- |
| A-REF | 17 / 1 / 18 | 1868 | 0.223 |
| B-REF | 17 / 1 / 18 | 1866 | 0.225 |

Each fresh performance process runs cold4 → cached4 → mixed2 → mixed4: 16 measured  + 16 resets  + 8 primes = 40 accepted normal terminal requests. Each measured request actually emits 128 tokens, stop `max_tokens`; no early EOS occurs here. Each phase emits 512; each case emits 2048 measured  + 24 setup = 2072 actual outputs. Four cases total 160 terminals, 8192 measured outputs and8288 outputs including setup. With references:196 accepted terminals = 194 normal  + 2 intentional cancellations; reference outputs total 3734. Actual output counts, rather than budgets, determine rates.

Outputs/history/stops/public/cache signatures match A1 across B1/B2/A2, and all four acceptance receipts have `errors=[]`. Cached short inputs leave cache-read 236/333/429/524 plus one uncached input token, cache-creation 0. Mixed uses long A + cached short B + long C + cached short D; long cache-read 0, short 333/524. Owners reset before each phase; setup remains outside measured phase elapsed.

## Public elapsed, actual outputs and first-content latency

Execution is A1 → B1 → B2 → A2, diagnostics ON. First-content delay is HTTP content-SSE timing including queue/scheduling/transport, not a native first-token timestamp. Phase elapsed spans earliest measured HTTP start to latest end including batch gaps, prefill and duty pacing. SSE chunks are not tokens. Per-request gap p95 is nearest-rank 95.

| Phase | Case | Actual outputs | Elapsed s | Output tok/s |
| --- | --- | --- | --- | --- |
| cold-4 | A1 | 512 | 198.845 | 2.575 |
| cold-4 | B1 | 512 | 188.658 | 2.714 |
| cold-4 | B2 | 512 | 189.407 | 2.703 |
| cold-4 | A2 | 512 | 197.049 | 2.598 |
| cached-4 | A1 | 512 | 35.248 | 14.526 |
| cached-4 | B1 | 512 | 35.067 | 14.601 |
| cached-4 | B2 | 512 | 35.260 | 14.521 |
| cached-4 | A2 | 512 | 35.227 | 14.534 |
| mixed-2 | A1 | 512 | 98.059 | 5.221 |
| mixed-2 | B1 | 512 | 93.869 | 5.454 |
| mixed-2 | B2 | 512 | 93.610 | 5.470 |
| mixed-2 | A2 | 512 | 98.199 | 5.214 |
| mixed-4 | A1 | 512 | 96.833 | 5.287 |
| mixed-4 | B1 | 512 | 92.611 | 5.529 |
| mixed-4 | B2 | 512 | 90.945 | 5.630 |
| mixed-4 | A2 | 512 | 96.856 | 5.286 |

| Case | Measured phase elapsed sum s | Measured outputs / phase-sum tok/s | Whole case outputs incl setup |
| --- | --- | --- | --- |
| A1 | 428.985 | 4.774 | 2072 |
| B1 | 410.205 | 4.993 | 2072 |
| B2 | 409.222 | 5.005 | 2072 |
| A2 | 427.331 | 4.793 | 2072 |

The phase-sum rate excludes reset/prime/load/idle; it is not whole 40-request wall throughput or GPU decode speed. JSON also retains every measured request completion elapsed and actual input/output/cache accounting.

| Long phase | Label | A1 first-content s | B1 first-content s | B2 first-content s | A2 first-content s |
| --- | --- | --- | --- | --- | --- |
| cold-4 | long-a | 153.757 | 154.750 | 155.603 | 140.263 |
| cold-4 | long-b | 165.412 | 165.929 | 166.720 | 163.094 |
| cold-4 | long-c | 177.197 | 132.621 | 133.356 | 151.585 |
| cold-4 | long-d | 142.049 | 143.615 | 144.436 | 174.866 |
| mixed-2 | long-a | 41.618 | 39.090 | 38.932 | 41.487 |
| mixed-2 | long-c | 37.962 | 36.060 | 35.767 | 38.161 |
| mixed-4 | long-a | 73.670 | 69.827 | 79.881 | 73.721 |
| mixed-4 | long-c | 85.112 | 80.467 | 69.329 | 85.000 |

| Short phase | Label | A1 TTFT/p95/max s | B1 TTFT/p95/max s | B2 TTFT/p95/max s | A2 TTFT/p95/max s |
| --- | --- | --- | --- | --- | --- |
| cached-4 | short-a | 0.354/0.341/0.369 | 0.062/0.319/0.422 | 0.223/0.337/0.411 | 0.058/0.333/0.456 |
| cached-4 | short-b | 0.301/0.342/0.376 | 0.228/0.329/0.389 | 0.168/0.334/0.401 | 0.167/0.339/0.403 |
| cached-4 | short-c | 0.055/0.335/0.378 | 0.173/0.332/0.386 | 0.114/0.334/0.389 | 0.112/0.345/0.411 |
| cached-4 | short-d | 0.248/0.339/0.364 | 0.119/0.328/0.377 | 0.060/0.336/0.390 | 0.221/0.332/0.428 |
| mixed-2 | short-b | 0.059/0.056/5.620 | 0.058/0.056/5.237 | 0.057/0.056/5.321 | 0.059/0.056/5.545 |
| mixed-2 | short-d | 0.057/0.080/5.514 | 0.057/0.081/5.237 | 0.058/0.081/5.268 | 0.060/0.082/5.546 |
| mixed-4 | short-b | 0.134/0.141/5.601 | 0.080/0.144/5.394 | 0.056/0.143/5.352 | 0.140/0.141/5.667 |
| mixed-4 | short-d | 0.081/0.141/5.595 | 0.141/0.144/5.407 | 0.194/0.144/5.352 | 0.083/0.141/5.656 |

## Both preregistered ordered pairs and every gate

Pair1 is A1 → B1; pair2 compares A2/B2 with B2 actually run before A2. Both pairs must pass. No scene, document or winning pair is selected. Small fixed ABBA and phase-order samples with evolving caches/temperatures are descriptive and establish no population-tail guarantee.

| Pair / actual order | Cold median improvement % | Mixed2 / mixed4 median regression % | Passed gates / decision |
| --- | --- | --- | --- |
| 1 / A1 → B1 | 6.518 | -5.567 / -5.346 | 36/36 / PASS |
| 2 / B2 → A2 | 4.652 | -6.215 / -5.993 | 33/36 / FAIL |

Every gate below uses baseline A: cold median B/A≤0.95; long individual, mixed-long median and cached4 elapsed B/A≤1.05. Each short first-content/p95/max increase must be≤max(5% of baseline,0.2s). Delivered bytes and cumulative stalls are descriptive, with no byte-reduction adoption gate. JSON retains all values and short margins.

| Prescribed gate | Pair1 | Pair2 |
| --- | --- | --- |
| cached-4/short-a_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-a_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-a_first_content_s_within_fairness_margin | PASS | PASS |
| cached-4/short-b_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-b_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-b_first_content_s_within_fairness_margin | PASS | PASS |
| cached-4/short-c_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-c_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-c_first_content_s_within_fairness_margin | PASS | PASS |
| cached-4/short-d_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-d_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| cached-4/short-d_first_content_s_within_fairness_margin | PASS | PASS |
| cached4_elapsed_regression_at_most_5pct | PASS | PASS |
| cold-4/long-a_first_content_regression_at_most_5pct | PASS | FAIL |
| cold-4/long-b_first_content_regression_at_most_5pct | PASS | PASS |
| cold-4/long-c_first_content_regression_at_most_5pct | PASS | PASS |
| cold-4/long-d_first_content_regression_at_most_5pct | PASS | PASS |
| cold-4_long_median_improvement_at_least_5pct | PASS | FAIL |
| mixed-2/long-a_first_content_regression_at_most_5pct | PASS | PASS |
| mixed-2/long-c_first_content_regression_at_most_5pct | PASS | PASS |
| mixed-2/short-b_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| mixed-2/short-b_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| mixed-2/short-b_first_content_s_within_fairness_margin | PASS | PASS |
| mixed-2/short-d_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| mixed-2/short-d_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| mixed-2/short-d_first_content_s_within_fairness_margin | PASS | PASS |
| mixed-2_long_median_regression_at_most_5pct | PASS | PASS |
| mixed-4/long-a_first_content_regression_at_most_5pct | PASS | FAIL |
| mixed-4/long-c_first_content_regression_at_most_5pct | PASS | PASS |
| mixed-4/short-b_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| mixed-4/short-b_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| mixed-4/short-b_first_content_s_within_fairness_margin | PASS | PASS |
| mixed-4/short-d_content_sse_max_gap_s_within_fairness_margin | PASS | PASS |
| mixed-4/short-d_content_sse_p95_gap_s_within_fairness_margin | PASS | PASS |
| mixed-4/short-d_first_content_s_within_fairness_margin | PASS | PASS |
| mixed-4_long_median_regression_at_most_5pct | PASS | PASS |

| Pair2 failed individual long gate | A2 s | B2 s | Regression % |
| --- | --- | --- | --- |
| cold-4/long-a | 140.263 | 155.603 | 10.937 |
| mixed-4/long-a | 73.721 | 79.881 | 8.355 |

The cold median improves 4.652%, missing the required ≥5%. All cached elapsed, mixed median and 24 short fairness gates pass each pair. References, native/public/cache exactness, terminal accounting, operating limits and both-rank close/stop/collection pass all cases. Diagnostic-OFF is NOTRUN because the complete ON decision rejects; no winning retry or extra knob was added.

The client release barrier does not fix concurrent arrival, admission or prefill order. Existing bound receipts show different native admission orders between cases: in cold4, B2 admits C/D/A/B while A2 admits A/C/B/D; in mixed4, B2 admits short B/long C/short D/long A while A2 admits long A/short D/long C/short B. ABBA fixes case order only. These order differences limit exclusive causal attribution of the observed individual long-A regressions to overlap, without changing the frozen public-gate rejection. Native first-progress order has no independent timestamp or GPU attribution. JSON records the additive read-only observation and proof hash.

## Whole-case rank counters and interpretation

Each rank has 131910 actual prefill input tokens and 57 runs. Start→close deltas include subsequent warmup/reset/prime and interleaved work, excluding pre-start snapshot counts. Rank times overlap host work and Expert I/O and cannot be summed into exclusive GPU time or physical SSD bandwidth, or attributed to individual documents. Delivered bytes are logical Expert reads. Clean diagnostic close precedes store teardown, without proof every outstanding prefetch retired. Rank 1 has no Engram row service (N/A).

| Case | Rank | Prefill bytes | Bytes/input token | Bytes/run | Host prefill s | Acquisition stall s | Used/prefetched % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 1835732090880 | 13916549.851 | 32205826155.789 | 209.115 | 115.056 | 86.678 |
| A1 | 1 | 1810877644800 | 13728130.125 | 31769783242.105 | 209.100 | 88.441 | 87.065 |
| B1 | 0 | 1835168071680 | 13912274.063 | 32195931082.105 | 193.456 | 116.642 | 86.556 |
| B1 | 1 | 1812344094720 | 13739247.174 | 31795510433.684 | 193.433 | 89.713 | 86.952 |
| B2 | 0 | 1835055267840 | 13911418.906 | 32193952067.368 | 193.715 | 118.962 | 86.552 |
| B2 | 1 | 1812212490240 | 13738249.490 | 31793201583.158 | 193.675 | 91.788 | 86.946 |
| A2 | 0 | 1834434846720 | 13906715.539 | 32183067486.316 | 208.079 | 111.643 | 86.610 |
| A2 | 1 | 1810746040320 | 13727132.441 | 31767474391.579 | 208.044 | 91.149 | 87.058 |

| Case | Rank | Prefill tokens | Runs | Host ms/token | Host s/run | Stall ms/token | Stall s/run |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 131910 | 57 | 1.585 | 3.669 | 0.872 | 2.019 |
| A1 | 1 | 131910 | 57 | 1.585 | 3.668 | 0.670 | 1.552 |
| B1 | 0 | 131910 | 57 | 1.467 | 3.394 | 0.884 | 2.046 |
| B1 | 1 | 131910 | 57 | 1.466 | 3.394 | 0.680 | 1.574 |
| B2 | 0 | 131910 | 57 | 1.469 | 3.399 | 0.902 | 2.087 |
| B2 | 1 | 131910 | 57 | 1.468 | 3.398 | 0.696 | 1.610 |
| A2 | 0 | 131910 | 57 | 1.577 | 3.651 | 0.846 | 1.959 |
| A2 | 1 | 131910 | 57 | 1.577 | 3.650 | 0.691 | 1.599 |

| Case | Rank | Decode lookups | Hits | Misses | Hit % | Decode stall s | Expert I/O busy union s | Engram fill wait ms | Engram capacity waits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 237190 | 230136 | 6644 | 97.026 | 18.575 | 188.436 | 119.291 | 0 |
| A1 | 1 | 260570 | 253641 | 6495 | 97.341 | 16.257 | 179.060 | N/A | N/A |
| B1 | 0 | 237190 | 229978 | 6771 | 96.959 | 18.479 | 186.658 | 190.034 | 0 |
| B1 | 1 | 260570 | 253442 | 6677 | 97.264 | 16.592 | 178.820 | N/A | N/A |
| B2 | 0 | 237190 | 230272 | 6500 | 97.083 | 17.961 | 186.978 | 132.248 | 0 |
| B2 | 1 | 260570 | 253785 | 6353 | 97.396 | 15.657 | 179.118 | N/A | N/A |
| A2 | 0 | 237190 | 230039 | 6733 | 96.985 | 18.256 | 186.389 | 134.789 | 0 |
| A2 | 1 | 260570 | 253551 | 6588 | 97.306 | 16.834 | 180.073 | N/A | N/A |

Logical bytes remain nearly equal between settings; increased cumulative acquisition stalls coexist with lower host prefill time. Neither reduced delivered bytes nor reduced stall totals explain this descriptive public speed improvement. Scheduling/overlapping counter semantics limit causal interpretation. Used/prefetched is descriptive; no mechanism counter overrides failed public gates. Decode hits/lookups excludes separate ring hits, so hits+misses need not equal lookups. JSON includes all counter deltas, one-row host calls/times, limiter and Engram metrics; one-row calls are not generated-token counts.

## Finite operating evidence and remaining qualification

Limits are <85°C,≥8 GiB MemAvailable and no new thermal/boot/link/OOM events. Observed intervals include load/idle/run/stop; bounds below are sampled extrema.

| Case | Rank | Running samples | Sampled span s | Load/idle/run/stop span s | Max °C | Min MemAvailable bytes | Min SM MHz | HW/SW thermal Δµs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-REF | 0 | 154 | 401.196 | 420.902 | 66 | 14463180800 | 2398 | 0/0 |
| A-REF | 1 | 154 | 401.193 | 421.531 | 69 | 14250758144 | 2405 | 0/0 |
| B-REF | 0 | 141 | 366.125 | 373.307 | 68 | 14447263744 | 2398 | 0/0 |
| B-REF | 1 | 141 | 366.193 | 374.278 | 72 | 14249594880 | 2398 | 0/0 |
| A1 | 0 | 217 | 564.955 | 572.101 | 71 | 14436175872 | 2398 | 0/0 |
| A1 | 1 | 217 | 564.931 | 573.055 | 70 | 14204682240 | 2405 | 0/0 |
| B1 | 0 | 305 | 791.106 | 798.435 | 72 | 14404345856 | 2398 | 0/0 |
| B1 | 1 | 305 | 791.083 | 799.264 | 70 | 14254350336 | 2405 | 0/0 |
| B2 | 0 | 204 | 531.002 | 538.129 | 65 | 14420705280 | 2398 | 0/0 |
| B2 | 1 | 204 | 530.958 | 539.049 | 69 | 14246928384 | 2405 | 0/0 |
| A2 | 0 | 249 | 647.768 | 654.801 | 64 | 14476718080 | 2398 | 0/0 |
| A2 | 1 | 249 | 647.731 | 655.686 | 68 | 14231826432 | 2405 | 0/0 |

All six cases pass operating/terminal accounting and both-rank stop/collection. All eight performance rank logs have start, contiguous records and clean closed terminals. Boot/link/thermal counters stay unchanged and no OOM is observed. This finite sample establishes no continuous transient detection, long-soak stability or production availability.

**OPEN/deferred:** inherited actual Claude Code final-report overlap and concise quality failures; ablated full 1M natural-language quality; four simultaneously filled 1M histories; long stability; independent third-party deployment; useful concurrency selection. Four allocated 1M states do not prove four filled histories or full-context quality. No full 1Mfill/soak occurs in this plan.

## Next measured optimization: concurrency balance

The next direction is measured concurrency balance within an exploration ceiling of eight, with no predetermined eight-state target/default or promised speedup. Fixed four here controls the overlap comparison, not the final concurrency choice. Start with informative low/moderate counts and refine near observed saturation or retention/queueing benefits. Hold total useful work and request input/output identities fixed; measure aggregate output rate, per-request first-content/completion/gaps, useful cache reuse versus replay, queue-inclusive latency, memory/thermal behavior, stability and actual-client task completion. Prefer lower load when extra throughput is negligible or usability worsens.

Distinguish active generation, queued HTTP requests and allocated resident histories. Current cross-layer capabilities support 1/2/4 resident slots; offering 8 HTTP requests can queue and proves no eight-way active progress. Four-bank priming of eight owners cannot promise all eight histories remain resident: report actual eviction/replay/reuse, rather than requiring false identical cache signatures. A larger-bank extension is an enabling option if supported counts leave the balance unresolved, and requires coherent native/TP2/frontend/activation/budget validation. It is not mandatory for recommending a measured lower count. No global optimum is claimed across untested active counts, and no extension/deployment/full 1Mfill/soak is implemented by this report.

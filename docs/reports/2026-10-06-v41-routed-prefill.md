# V4.1 routed-prefill: retain 3072 after the ablated diverse-corpus comparison

2026-10-06, Singapore time. **REJECT `3072 → 32769`; retain `MIRAGE_V41_PREFETCH_MIN_ROWS=3072` for this tested drowzeys model/profile.** Both ranks delivered 12.88–13.47% fewer normalized prefill bytes, but cold long-request median TTFT regressed 12.05% / 12.96%, mixed long medians regressed 14.89–15.71%, and every mixed short-request maximum content-SSE gap failed the fairness margin in both ordered pairs. Lower logical delivered bytes did not establish a speedup.

Actual reference exactness, all four per-case acceptances, accounting, clean collection/shutdown and finite operating gates are **PASS**. Both instrumented performance decisions are **FAIL**; diagnostics-OFF A/B confirmation is **NOTRUN**, as required after an ON rejection. The diagnostic analyzer exit 1 records this prospective performance/fairness rejection with `errors=[]` and `policy_equivalence=true`. Runtime qualification remains **OPEN**. No service is left running in the authorized continuous maintenance window; this is no production promotion or old-service restoration. The public deployment default remains official V4.1.

The [sanitized metrics](2026-10-06-v41-routed-prefill.metrics.json) retain exact values, all 76 prospective Boolean gates, per-request accounting, both-rank cumulative counters and complete bound proof hashes. Markdown values below round to three decimals; gate decisions use the unrounded evidence.

## Fixed treatment and immutable provenance

A=3072 keeps existing whole-set next-layer prefetch; B=32769 exceeds the 32768 native super-chunk cap and uses the existing routed touched-expert path. No kernel, arithmetic, binary, generic default or model content changed. Both actual loaded rank environments explicitly matched the policy threshold before performance acceptance. Existing build receipts were reused; no new build is claimed.

| Fixed item | Actual value |
| --- | --- |
| Model | drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed |
| Model revision | 87bb9850e6f49fd20ad9c8516b7817215cbbf5fc+native.bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643 |
| TP2 states | 4 × 1,048,576 positions allocated; 192 stream slots per rank |
| Frontend / native prefill | quantum 4096 / duty 50%; native workspace 32768 |
| Other switches | side, speculation, overlap and lookahead OFF |
| Diagnostic performance cases | ON, 1000ms minimum interval, 16MiB cap per rank |
| Native runtime source | 5a2f78c6db07415feda8f49913e7a2b6eae38fa7 |
| Frontend source | 3c5ca10109b990fe9028bd9323c2fc7bbf03d671 |
| Frontend service runtime tree | 0082448a8db62c7cb2154a5e54a0174f89fd3cfb |
| Frontend executable SHA256 | 1cddd6f4455b781911c22366453831d00e412cc94ea648856fd5c572cf4e55a2 |
| Reporting worktree base | 778b4d0a8ce18aeabb05c8343c77fd06c74e2114 |
| Model content manifest SHA256 | bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643 |
| Tokenizer SHA256 | c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b |
| Expert profile SHA256 | 3cf9061adf82f4ce79da6e4ebc63929f09cf3537a9f8a543e294642702be1b5f |

Native raw executable SHA256: rank 0 `7848a119a89bf1f0f02d96bbc2a47dfe2e28f86eccff27570d82654525fcefb7`; rank 1 `8a087c8759ec30532434181e549668f91a10b68e040f6fb55da373b47e74af13`. They differ; both stripped files have SHA256 `20b59c21a3cd1ad5a699faff0905fdcf6fb7cb49b055b950f4dd4e5084dba935`. JSON records full rank pack/index/publication, native bundle manifest, frontend archive and reused-build hashes. Native runtime source is separate from the documentation worktree revision.

The initial [spec](../superpowers/specs/2026-10-06-v41-routed-prefill.md) and [plan](../superpowers/plans/2026-10-06-v41-routed-prefill.md) are pinned to immutable commit `5fcedc7721ebb3cb15e9f7ffd7301cb3d33f4dde`; their original SHA256/byte sizes are in JSON `initial_spec_plan`. Plan progress changes its bytes, so the initial plan hash is not a claim about mutable HEAD. Actual evidence is bound by diagnostic-analysis SHA256 `ce3e56bde1bc3773e3cb38de6011ede842d135d49a5dfbabff495f8c8222d8fc`, execution-handoff SHA256 `71752421455fa0e16117b14194d59868133b5aa8fb4b7aa6931917ec117c5f09`, deployment-recipe SHA256 `b985258b95e8ad31c5c5798617687c688a20aa7012b7efc3b6b12232be3d2954` and accepted preparation-manifest SHA256 `86a5519e240aed2a6eab47a9c546fc51b36097fa21e72ddfd66ccfec8af206fb`. Both 87-pin approvals and all bound actual receipts/logs are indexed in JSON `proof_files`; names are relative evidence labels.

## Diverse corpus, exactness and complete accounting

Four distinct source bundles come from committed local content at `bca66b58106ea02325a99e5d3eb636f91e7c6cb1`, with no repetition padding, private input or downloads. Actual checkpoint tokenizer and frontend rendering produce **16057 input tokens each**. Source file/content/excerpt/body hashes and exact zero-based half-open character/UTF-8 ranges are in JSON `corpus`; immutable source-file and excerpt hashes were verified.

| Long label | Kind | Selected committed source | UTF-8 byte excerpt | Actual input tokens |
| --- | --- | --- | --- | --- |
| A | code | runtime/backends/deepseek_v41_ffn/src/plugin.cpp | [0,53768) | 16057 |
| B | code | runtime/services/deepseek_v41_agent/src/engine.rs | [0,63589) | 16057 |
| C | technical_text | docs/plans/runtime-performance-todos.md | [0,56831) | 16057 |
| D | technical_text | docs/research/vllm-serving-seams-20260921.md; docs/research/prior-art-expert-virtual-memory.md | [0,53032); [0,11850) | 16057 |

Code B uses engine.rs only; the recorded scheduler source has an empty, unselected excerpt. Text D is one distinct bundle spanning the two listed documents. The prior repetition-corpus measurements are a different workload and are not reused as timings for this comparison. “Cold” means reset resident application history, without an OS/SSD cold-cache guarantee.

References run A-ref then B-ref, each **18 accepted = 17 normal + 1 intentional cancellation**. The original 14 short/concurrent/family/cancellation requests plus four sequential 4095/4096/4097/16057-token boundaries passed. All 17 normal full native sequences, ending positions, history digests, stops, public contents and actual output counts match across policies. Each reference has 1868 generated tokens; cancellation retires in 0.224 / 0.224s and leaves the other session intact. No measured performance case was admitted before the reference gate.

Each fresh performance process executes **cold4 → cached4 → mixed2 → mixed4**: 16 measured + 16 owner resets + 8 primes = **40 accepted/terminal requests**, all normal. Measured requests each actually emit 128 tokens, stop `max_tokens` (no early EOS here), so each phase emits 512 and each case emits 2048 measured +24 setup = **2072 actual output tokens**. All four cases total 160 accepted/terminal,8192 measured outputs,8288 outputs including setup. Together with references:196 accepted/terminal, including two intended cancellations. No output budget substitutes for actual output. Full outputs/history/stops/cache conditions match A1 across A2/B1/B2; all four acceptance receipts have `errors=[]`.

Cached short A/B/C/D actual rendered input lengths are 237/334/430/525; prime leaves cache-read 236/333/429/524 and one uncached input token, cache-creation 0. Mixed uses long A + cached short B + long C + cached short D; long cache-read 0, short cache-read 333/524. Every owner is reset before each phase; setup stays outside measured phase elapsed.

## Actual public latency and rates

Processes execute **A1 → B1 → B2 → A2**, all diagnostic ON. TTFT is HTTP first content-SSE delay, including queue/scheduler/transport. Phase elapsed spans the earliest measured HTTP start to the latest end, including real batch gaps, prefill and duty 50 pacing. Rates use actual outputs. Content-SSE gaps are client content chunk intervals, not native per-token times; p95 uses the approved nearest-rank 95th percentile. No performance stdout timing observer was added.

| Phase | Case | Actual outputs | Elapsed s | Output tok/s |
| --- | --- | --- | --- | --- |
| cold-4 | A1 | 512 | 197.484 | 2.593 |
| cold-4 | B1 | 512 | 217.043 | 2.359 |
| cold-4 | B2 | 512 | 218.001 | 2.349 |
| cold-4 | A2 | 512 | 197.641 | 2.591 |
| cached-4 | A1 | 512 | 34.529 | 14.828 |
| cached-4 | B1 | 512 | 35.600 | 14.382 |
| cached-4 | B2 | 512 | 34.967 | 14.642 |
| cached-4 | A2 | 512 | 35.441 | 14.447 |
| mixed-2 | A1 | 512 | 98.928 | 5.175 |
| mixed-2 | B1 | 512 | 111.451 | 4.594 |
| mixed-2 | B2 | 512 | 110.278 | 4.643 |
| mixed-2 | A2 | 512 | 98.631 | 5.191 |
| mixed-4 | A1 | 512 | 97.504 | 5.251 |
| mixed-4 | B1 | 512 | 109.851 | 4.661 |
| mixed-4 | B2 | 512 | 109.299 | 4.684 |
| mixed-4 | A2 | 512 | 97.069 | 5.275 |

| Case | Four measured phase elapsed sum s | Measured outputs / phase sum tok/s | Whole case outputs including setup |
| --- | --- | --- | --- |
| A1 | 428.445 | 4.780 | 2072 |
| B1 | 473.945 | 4.321 | 2072 |
| B2 | 472.545 | 4.334 | 2072 |
| A2 | 428.782 | 4.776 | 2072 |

The phase-sum rate excludes resets, primes, load and idle; it is not whole 40-request case wall-clock throughput or GPU decode speed.

| Long request | Document | A1 TTFT s | B1 TTFT s | B2 TTFT s | A2 TTFT s |
| --- | --- | --- | --- | --- | --- |
| cold-4 | long-a | 175.829 | 158.215 | 158.953 | 175.639 |
| cold-4 | long-b | 140.982 | 183.964 | 198.690 | 152.688 |
| cold-4 | long-c | 164.208 | 171.010 | 185.500 | 164.116 |
| cold-4 | long-d | 152.583 | 197.247 | 172.363 | 141.012 |
| mixed-2 | long-a | 41.826 | 48.825 | 47.836 | 41.305 |
| mixed-2 | long-c | 38.458 | 43.901 | 43.747 | 38.407 |
| mixed-4 | long-a | 74.494 | 85.933 | 85.431 | 73.879 |
| mixed-4 | long-c | 85.868 | 99.021 | 98.419 | 85.007 |

| Short request | Label | A1 TTFT/p95/max s | B1 TTFT/p95/max s | B2 TTFT/p95/max s | A2 TTFT/p95/max s |
| --- | --- | --- | --- | --- | --- |
| cached-4 | short-a | 0.224/0.327/0.383 | 0.179/0.339/0.398 | 0.222/0.332/0.375 | 0.058/0.335/0.442 |
| cached-4 | short-b | 0.170/0.320/0.385 | 0.115/0.349/0.398 | 0.168/0.325/0.361 | 0.172/0.343/0.389 |
| cached-4 | short-c | 0.059/0.320/0.357 | 0.223/0.338/0.415 | 0.112/0.327/0.351 | 0.116/0.342/0.400 |
| cached-4 | short-d | 0.115/0.323/0.379 | 0.060/0.341/0.406 | 0.057/0.327/0.361 | 0.228/0.338/0.415 |
| mixed-2 | short-b | 0.060/0.056/5.716 | 0.060/0.056/6.678 | 0.058/0.056/6.468 | 0.056/0.057/5.623 |
| mixed-2 | short-d | 0.057/0.078/5.601 | 0.058/0.080/6.360 | 0.057/0.080/6.324 | 0.060/0.081/5.633 |
| mixed-4 | short-b | 0.081/0.144/5.777 | 0.060/0.141/6.604 | 0.057/0.146/6.627 | 0.058/0.144/5.698 |
| mixed-4 | short-d | 0.137/0.144/5.797 | 0.210/0.142/6.604 | 0.126/0.143/6.619 | 0.206/0.145/5.697 |

## Preregistered ordered decisions

Pair 1 compares A1/B1 in that temporal order. Pair 2 compares A2/B2 **with B2 run before A2**. No winning scene or pair is selected. Fixed ABBA process order, fixed phase order, two descriptive pairs and evolving cache/temperature do not establish population effects or overall tail guarantees.

| Pair | Actual temporal order | rank 0/rank 1 bytes reduction % | Cold/mixed2/mixed4 median TTFT regression % | Decision |
| --- | --- | --- | --- | --- |
| 1 | A1 → B1 | 12.956/12.880 | 12.053 / 15.497 / 15.336 | FAIL |
| 2 | B2 → A2 | 13.470/13.376 | 12.960 / 14.891 / 15.712 | FAIL |

| Prospective gate | Pair 1 | Pair 2 |
| --- | --- | --- |
| Both ranks normalized delivered bytes ≥10% reduction | PASS | PASS |
| Cold and mixed-long median TTFT ≥5% improvement | FAIL | FAIL |
| Every long TTFT regression ≤5% | FAIL | FAIL |
| Cached4 phase elapsed regression ≤5% | PASS | PASS |
| Cached/mixed short TTFT and p95 gap within max(5%,0.2s) | PASS | PASS |
| Cached/mixed short max gap within max(5%,0.2s) | FAIL | FAIL |
| Reference and all-case exactness/cache/accounting | PASS | PASS |
| Operating bounds, closure and both-rank shutdown | PASS | PASS |
| Diagnostic-OFF confirmation | NOTRUN | NOTRUN |

Long >5% regressions: Pair 1 cold B/D and both mixed A/C; Pair 2 cold B/C/D and both mixed A/C. Cold A improved in both pairs, but that does not override the failed median and other documents. Cached4 elapsed passes in both pairs. Every mixed2/mixed4 short B/D max-gap gate fails: pair 1 increases 0.759–0.962s against allowed 0.280–0.290s; pair 2 increases 0.691–0.929s against allowed 0.281–0.285s. All short TTFT/p95 gates and cached max-gap gates pass. JSON preserves each actual value, margin and all gate Booleans.

## Whole-case native counters and residual cost

These are whole 40-request **per-rank cumulative start→close deltas**, including subsequent warmup/reset/prime/interleaved work; the initial pre-start snapshot counts are excluded. Each case/rank has 131910 actual prefill input tokens and 57 runs. Normalize against those denominators, never the four source lengths alone. Rank host times run concurrently and overlap Expert I/O/other waits; they cannot be summed into exclusive GPU time, disjoint case time or individual-document attribution. Delivered bytes are logical Expert reads, not physical SSD bytes/bandwidth. Clean diagnostic close precedes Expert/Engram teardown and does not mean all outstanding prefetch work was exhaustively retired.

| Case | Rank | Prefill delivered bytes | Bytes/input token | Bytes/run | Prefill host s | Acquisition stall s | Prefetch used/issued % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 1830674718720 | 13878210.285 | 32117100328.421 | 209.327 | 114.085 | 86.589 |
| A1 | 1 | 1809110384640 | 13714732.656 | 31738778677.895 | 209.307 | 90.353 | 87.023 |
| B1 | 0 | 1593485844480 | 12080098.889 | 27955892008.421 | 234.536 | 142.904 | 100.000 |
| B1 | 1 | 1576095252480 | 11948262.091 | 27650793903.158 | 234.499 | 139.735 | 100.000 |
| B2 | 0 | 1585664778240 | 12020807.962 | 27818680320.000 | 233.668 | 142.277 | 100.000 |
| B2 | 1 | 1569176616960 | 11895812.425 | 27529414332.632 | 233.643 | 139.649 | 100.000 |
| A2 | 0 | 1832498380800 | 13892035.333 | 32149094400.000 | 208.744 | 113.291 | 86.631 |
| A2 | 1 | 1811479265280 | 13732690.966 | 31780337987.368 | 208.714 | 90.463 | 87.080 |

| Case | Rank | Host ms/input token | Host s/run | Stall ms/input token | Stall s/run |
| --- | --- | --- | --- | --- | --- |
| A1 | 0 | 1.587 | 3.672 | 0.865 | 2.001 |
| A1 | 1 | 1.587 | 3.672 | 0.685 | 1.585 |
| B1 | 0 | 1.778 | 4.115 | 1.083 | 2.507 |
| B1 | 1 | 1.778 | 4.114 | 1.059 | 2.451 |
| B2 | 0 | 1.771 | 4.099 | 1.079 | 2.496 |
| B2 | 1 | 1.771 | 4.099 | 1.059 | 2.450 |
| A2 | 0 | 1.582 | 3.662 | 0.859 | 1.988 |
| A2 | 1 | 1.582 | 3.662 | 0.686 | 1.587 |

| Case | Rank | Decode lookups | Hits | Misses | Hit % | Decode stall s | Expert I/O busy union s | Engram fill wait ms | Engram capacity waits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0 | 237190 | 230248 | 6531 | 97.073 | 17.583 | 187.588 | 126.163 | 0 |
| A1 | 1 | 260570 | 253796 | 6346 | 97.400 | 16.304 | 180.183 | N/A | N/A |
| B1 | 0 | 237190 | 230003 | 6776 | 96.970 | 18.209 | 161.496 | 93.795 | 0 |
| B1 | 1 | 260570 | 253562 | 6591 | 97.311 | 16.396 | 157.353 | N/A | N/A |
| B2 | 0 | 237190 | 230087 | 6661 | 97.005 | 18.276 | 159.756 | 157.151 | 0 |
| B2 | 1 | 260570 | 253554 | 6569 | 97.307 | 16.284 | 158.056 | N/A | N/A |
| A2 | 0 | 237190 | 230083 | 6692 | 97.004 | 18.675 | 187.390 | 79.894 | 0 |
| A2 | 1 | 260570 | 253585 | 6550 | 97.319 | 16.024 | 178.829 | N/A | N/A |

Decode hit fraction uses hits/lookups; ring hits are a separate counter, so hits+misses need not equal lookups. Rank1 explicitly has no Engram row service; its waits are N/A, not fabricated zero. JSON also retains one-row calls/host time, limiter and relevant Expert/Engram deltas. One-row calls include non-output work and are not generated-token counts. B achieves 100% used/issued and fewer bytes, while prefill acquisition stalls and host time rise. This is evidence against this routed-only speed hypothesis, not a proof of one document’s underlying kernel bottleneck.

## Finite operating evidence and OPEN qualifications

| Case | Rank | Running samples | Running sampled span s | Idle/load/run/stop observed span s | Max °C | Min MemAvailable bytes | Min SM MHz | HW/SW thermal Δµs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-REF | 0 | 150 | 384.905 | 391.690 | 65 | 14411759616 | 2398 | 0/0 |
| A-REF | 1 | 150 | 384.883 | 392.542 | 69 | 14238265344 | 2405 | 0/0 |
| B-REF | 0 | 129 | 330.508 | 337.275 | 69 | 14454587392 | 2398 | 0/0 |
| B-REF | 1 | 129 | 330.500 | 338.194 | 70 | 14257758208 | 2405 | 0/0 |
| A1 | 0 | 256 | 654.476 | 661.098 | 69 | 14470041600 | 2398 | 0/0 |
| A1 | 1 | 256 | 654.478 | 661.917 | 66 | 14243278848 | 2405 | 0/0 |
| B1 | 0 | 305 | 783.856 | 790.629 | 63 | 14493257728 | 2398 | 0/0 |
| B1 | 1 | 305 | 783.824 | 791.533 | 66 | 14278701056 | 2405 | 0/0 |
| B2 | 0 | 238 | 615.818 | 622.746 | 63 | 14415986688 | 2398 | 0/0 |
| B2 | 1 | 238 | 615.793 | 623.627 | 66 | 14270816256 | 2405 | 0/0 |
| A2 | 0 | 229 | 595.283 | 602.132 | 65 | 14389403648 | 2398 | 0/0 |
| A2 | 1 | 229 | 595.287 | 602.968 | 67 | 14257369088 | 2405 | 0/0 |

Every measured/reference process passed the <85°C / ≥8GiB rules. Both ranks show unchanged observed boot/link/thermal counters and no OOM; frontend failures/desyncs/sampling errors remained absent, all accepted requests reached the intended normal/cancelled terminals, and independent stop/collection receipts confirm both processes stopped. All eight diagnostic rank logs have start, contiguous sequence and clean closed terminal records. These finite running plus load/idle/stop intervals are sampled evidence, not a long soak, continuous transient detection or availability guarantee.

**OPEN/deferred:** real Claude Code final-report overlap and quality (inherited from the prior report); ablated full 1M natural-language quality; four filled 1M histories; native 8-state support; long stability; clean third-party deployment. Fixed-prompt numerical exactness does not resolve real-client quality or final-report interleaving. Four allocated 1M states are not four filled 1M qualification. This plan adds no full 1M fill or soak.

## Next bounded hypothesis

The preferred next prefill comparison is **arrival-order `MIRAGE_V41_PREFILL_OVERLAP=0→1` at retained 3072**, with the same quantum 4096/duty 50/corpus/four-state bank. The existing path can launch ready experts before waiting on an unavailable earlier expert; actual cumulative stalls here justify testing whether it hides those waits. This targets latency/stall overlap, so lower delivered bytes would not be a required mechanism gate. Full policy references, exactness, both-rank operating/closure checks, useful rates and short fairness must still be measured. No next-plan run, implementation, adoption or speedup is claimed here.

Prior official-model single-trial overlap established no repeatable speedup and cannot substitute for this ablated diverse-corpus evidence. The separate PREFILL_LOOKAHEAD trial had an unexplained Head reboot; it is a distinct switch and is not an unchanged retry recommendation. Larger/adaptive quantum, decode lookahead, eight states and batching remain separate further choices. Root’s read-only notes are preparation, not implemented/benchmarked features. Eight states require coherent budget/protocol/native admission work and roughly 12.63GiB/rank or 722 Expert slots at current other budget terms; no claim that eight will be faster follows.

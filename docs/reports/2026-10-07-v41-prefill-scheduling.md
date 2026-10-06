# V4.1 prefill scheduling: retain fixed

**RETAIN_FIXED.** Both actual cases are VALID under the appended corrected checker, but adaptive B1 failed **32 of 130** prospective performance gates. Its aggregate useful-output rate gained 4.3124511704%, below the required 5%. Mixed-short and followup latency and stall failures also disqualify it. Cold-request elapsed and TTFT improved substantially; this result does not justify adaptive promotion.

Actual remote workloads ran on 2026-10-06 UTC (2026-10-07 Singapore time); this is the Singapore-dated report. Exact case workload bounds are preserved in metrics, separately from native sampling/startup and later offline analysis.

The selected measured setting is fixed scheduling, quantum 4,096, duty 50%, four retained history banks and four active requests, with 1,048,576 allocated positions per bank and the original expert cache/prefetch policy. Public fixed/256/100 defaults and official-model deployment examples are unchanged. The frontend and both native ranks were intentionally stopped after complete owned closure. All nine user objectives remain active; broader runtime qualification remains OPEN.

The [metrics companion](2026-10-07-v41-prefill-scheduling.metrics.json) preserves all 24 measured labels and all 48 logical lifecycles per actual case, six prospective cohorts, exact counts/fingerprints, actual reuse/replay, every lifecycle's observed command-budget distribution, all 130 unrounded gates, per-label and sorted cohort latency vectors, both-rank first/last/delta/interval host counters, sampled operating extrema and provenance hashes. Narrative performance tables round to nine decimals; the gate appendix and metrics retain unrounded values.

## Cases, controls and checker correction

A1 executed once in fixed mode under the original P local runner/controller. B1 executed once in adaptive mode under the independently reviewed Q local correction authority. B2 then A2 were conditional confirmations and are **NOTRUN**, because B1 failed the frozen screen. They are neither executed failures nor missing attempted measurements. No extra model request, repeated A1 GPU execution, rescue arm, full 1M workload or long soak was added.

The original A1 receipt remains FAILED with `STOP_OPERATIONAL_OR_INVALID`: its checker rejected ten legal fixed cached-first probes emitted with budget 1. After observing A1, an append-only correction also reconciled adaptive replay checking with the frontend's emitted-prefix semantics. Independent review authorized complete offline A1 reanalysis and the never-run B1; corrected A1 and B1 validate the full 48-lifecycle corpus. The original package, original failed receipt and raw evidence remain immutable. Frontend/native/model payloads, remote service/capture/workload, recipe and all performance gates remained byte-identical. The local runner/controller identity changed explicitly, so A1 is not relabeled as a Q execution. A separate buffered review-artifact hash bookkeeping correction changed no package or code.

| Case | Mode | Actual local authority | Validity | Performance |
| --- | --- | --- | --- | --- |
| schedule-a1 | fixed | P original | VALID | NOT_COMPARED |
| schedule-b1 | adaptive | Q correction | VALID | REJECTED_PERFORMANCE |

The actual new ARM frontend is source `23791ec749d6f28006d95f01aaccea55e7f6e74b`, executable SHA256 `f291e4529764c78b67f182d72583b9d6d177eeb8c7ef6d2f2436c68d7774cc6a`. It passed 226 package tests, with 0 failures and 10 existing ignored tests, including six real C++ cursor-child tests. Those children use a CPU harness, not the GPU model. No unchanged Rust/native suite was rerun for this report. Native adoption retained source `b22664b44b4f68f88bc09ebb73859c31eabbb997` and previously observed binaries:

| Rank | Raw executable SHA256 | Shared stripped SHA256 |
| --- | --- | --- |
| 0 | 9e52d98f1ca1d0fea7ef51d072123e6de41635306ceb8729f8b15bd7169f6d32 | 9eff8efacfffba861ec52079d7dfb1faa22c63f16754bb3278add60890153350 |
| 1 | 031ccc9a68bb84c1ea3c16f57e22bb8726daf5ab43911bf754879d47b17a4f9e | 9eff8efacfffba861ec52079d7dfb1faa22c63f16754bb3278add60890153350 |

| Case | Actual runner source SHA256 | Actual controller source SHA256 | Actual authority manifest SHA256 |
| --- | --- | --- | --- |
| schedule-a1 | 2d214f433eceaa0571944af77ba7c18dcfcb941e39cc4e1448a09c89efc2962b | 53d73fbee53e56cc88914acf976a53cd17f9d3f36b2fe2b167e3cd99859e2086 | fb05500b72c1d04cf29d1ca7635a38c0708ed923e4c8db10226b41b02ba1331f |
| schedule-b1 | 5fbac2238a9c01240768f0895a5fa646b2981ee9bb013bf9e482d9073bc66258 | 68515c003c8c9c3598536d3dd3a5c73323c41e6ff1c65091d51bedfde9cbc16f | b431678d929f5f274511a052d7d3a9b02485518f3243d4e73100ed26647512a4 |

The corrected analyzer SHA256 is `f60d94ff90d148dd453a6249cd4492914d125a95006dbe7628371db7b1a4544b`; original failed A1 receipt SHA256 is `ad44a68ff353cac758d22d462fe564fb788923ff65d144f5e698badf91ebf954`. Receipt and authority hashes bind evidence, without exposing private control identities or commands.

## Phase and aggregate performance

| Phase | Outputs per case | A1 seconds / tokens/s | B1 seconds / tokens/s | B1/A1 elapsed |
| --- | --- | --- | --- | --- |
| cold-4 | 512 | 197.948857431 / 2.586526675 | 146.320296752 / 3.499172783 | 0.739182325 |
| cached-4 | 512 | 34.517770312 / 14.832939537 | 35.383555438 / 14.469998666 | 1.025082302 |
| mixed-8 | 1024 | 216.802727801 / 4.723187805 | 219.128090690 / 4.673065862 | 1.010725709 |
| followup-8 | 1024 | 185.066885066 / 5.533134681 | 207.279776759 / 4.940182858 | 1.120026290 |

| Case | Measured T seconds | Aggregate useful outputs/T | Remote full wall seconds | Root full monotonic seconds | Reset + prime group seconds |
| --- | --- | --- | --- | --- | --- |
| schedule-a1 | 634.336240610 | 4.842857468 | 690.851306433 | 691.321271229 | 56.392470853 |
| schedule-b1 | 608.111719639 | 5.051703331 | 640.067955722 | 640.545343041 | 31.830149149 |

Measured throughput is **3,072/T**, with T the sum of four measured client phase spans. It is not the sum of per-request rates or the cached decode rate. Cached phase rates include scheduling/prefill/protocol and are not pure kernel throughput. Full remote workload includes token counting, resets, primes and between-group work; Root monotonic time also includes transport. Startup/readiness/prewarm lie outside measured T and are not inferred from workload elapsed. The result applies to this identically instrumented service.

The frozen gates require measured T ≤A/1.05; full workload ≤1.05A; cached phase ≤1.05A and other phases ≤1.10A. Mixed phase maximum content gap must be ≤0.75A; other phase maxima ≤A+max(0.10A,0.5s). Within each declared cohort, independently sorted TTFT/completion/p95-gap/max-gap vectors compare rank-for-rank, preserving both labels: limits are A+max(0.10A,2s) for TTFT/completion and A+max(0.10A,0.5s) for gaps. Each candidate label’s cumulative gaps strictly >1s must be ≤the cohort’s worst A burden+max(0.10×that burden,1s). These are prospective relative guards, not an absolute latency SLA. p95 is nearest rank; empty gaps are zero. SSE chunks are not tokens.

| Failed guard group | Count |
| --- | --- |
| followup-8/elapsed | 1 |
| followup-8/long-followup/completion | 2 |
| followup-8/long-followup/p95gap | 1 |
| followup-8/long-followup/stall | 1 |
| followup-8/long-followup/ttft | 2 |
| followup-8/short-followup/completion | 3 |
| followup-8/short-followup/p95gap | 1 |
| followup-8/short-followup/stall | 3 |
| followup-8/short-followup/ttft | 3 |
| measured_time | 1 |
| mixed-8/long-cold/completion | 1 |
| mixed-8/long-cold/ttft | 1 |
| mixed-8/short-primed/completion | 4 |
| mixed-8/short-primed/maxgap | 1 |
| mixed-8/short-primed/p95gap | 3 |
| mixed-8/short-primed/stall | 3 |
| mixed-8/short-primed/ttft | 1 |

Fixed A1 also contains long waits and stalls. Adaptive’s cold gain coexists with slower mixed/followup phases and severe individual regressions; rejection is not just a rounding boundary at 5%. A single fixed-then-adaptive screen leaves order and variation unresolved; no statistical significance or reversed confirmation estimate is claimed.

## Every measured label and prospective cohort

| Case / label | Cohort | TTFT s | Completion s | p95 gap s | Max gap s | Cumulative gaps >1s s |
| --- | --- | --- | --- | --- | --- | --- |
| schedule-a1 / cached-4/short-a | cached-4/short-cached | 0.061974323 | 34.336701095 | 0.317379862 | 0.424188825 | 0.000000000 |
| schedule-a1 / cached-4/short-b | cached-4/short-cached | 0.225497556 | 34.516825482 | 0.311392405 | 0.385390541 | 0.000000000 |
| schedule-a1 / cached-4/short-c | cached-4/short-cached | 0.116643835 | 34.395217266 | 0.316294316 | 0.390913005 | 0.000000000 |
| schedule-a1 / cached-4/short-d | cached-4/short-cached | 0.171640888 | 34.456872059 | 0.315883720 | 0.380230271 | 0.000000000 |
| schedule-a1 / cold-4/long-a | cold-4/long-cold | 164.211608978 | 195.950079976 | 0.263017740 | 6.250457974 | 6.250457974 |
| schedule-a1 / cold-4/long-b | cold-4/long-cold | 141.050456187 | 176.635552701 | 0.335701681 | 6.257009684 | 17.985561062 |
| schedule-a1 / cold-4/long-c | cold-4/long-cold | 152.695163883 | 190.630504821 | 0.267791384 | 6.271985382 | 12.208029423 |
| schedule-a1 / cold-4/long-d | cold-4/long-cold | 176.033896314 | 197.948729349 | 0.256885847 | 0.408377486 | 0.000000000 |
| schedule-a1 / followup-8/long-a | followup-8/long-followup | 3.083219129 | 45.509886392 | 0.304456295 | 5.738922316 | 11.730065641 |
| schedule-a1 / followup-8/long-b | followup-8/long-followup | 127.219289509 | 143.509351092 | 0.149407835 | 5.357528606 | 5.357528606 |
| schedule-a1 / followup-8/long-c | followup-8/long-followup | 171.659862106 | 185.065951037 | 0.185497390 | 0.208580883 | 0.000000000 |
| schedule-a1 / followup-8/long-d | followup-8/long-followup | 160.305492950 | 179.870446706 | 0.188529840 | 5.739357388 | 5.739357388 |
| schedule-a1 / followup-8/short-a | followup-8/short-followup | 64.336056893 | 83.524317059 | 0.083137037 | 5.528166283 | 10.991499196 |
| schedule-a1 / followup-8/short-b | followup-8/short-followup | 14.688194805 | 49.025243475 | 0.294017503 | 5.742475155 | 5.742475155 |
| schedule-a1 / followup-8/short-c | followup-8/short-followup | 2.921283115 | 39.642762149 | 0.295102778 | 3.228016708 | 5.974511395 |
| schedule-a1 / followup-8/short-d | followup-8/short-followup | 8.993894658 | 48.043799935 | 0.300841300 | 5.726914742 | 8.482065566 |
| schedule-a1 / mixed-8/long-a | mixed-8/long-cold | 199.730631909 | 216.801382949 | 0.204797777 | 0.229325020 | 0.000000000 |
| schedule-a1 / mixed-8/long-b | mixed-8/long-cold | 132.773094214 | 149.425387992 | 0.162562768 | 5.599908533 | 5.599908533 |
| schedule-a1 / mixed-8/long-c | mixed-8/long-cold | 177.247472635 | 203.041459039 | 0.214571228 | 5.788031249 | 11.390273361 |
| schedule-a1 / mixed-8/long-d | mixed-8/long-cold | 188.527876477 | 213.965618867 | 0.218386898 | 5.777125448 | 5.777125448 |
| schedule-a1 / mixed-8/short-a | mixed-8/short-primed | 0.286657208 | 33.926771652 | 0.228573639 | 5.677692094 | 5.677692094 |
| schedule-a1 / mixed-8/short-b | mixed-8/short-primed | 0.229808522 | 33.862031001 | 0.229920270 | 5.667661838 | 5.667661838 |
| schedule-a1 / mixed-8/short-c | mixed-8/short-primed | 0.175246798 | 33.802162884 | 0.230164671 | 5.661454980 | 5.661454980 |
| schedule-a1 / mixed-8/short-d | mixed-8/short-primed | 0.059984204 | 28.080625432 | 0.228828180 | 0.233912930 | 0.000000000 |
| schedule-b1 / cached-4/short-a | cached-4/short-cached | 0.227305807 | 35.383351249 | 0.340575355 | 0.396277786 | 0.000000000 |
| schedule-b1 / cached-4/short-b | cached-4/short-cached | 0.116359779 | 35.267094743 | 0.345067446 | 0.407885226 | 0.000000000 |
| schedule-b1 / cached-4/short-c | cached-4/short-cached | 0.171032774 | 35.324981880 | 0.332866110 | 0.387705767 | 0.000000000 |
| schedule-b1 / cached-4/short-d | cached-4/short-cached | 0.060064938 | 35.206357073 | 0.342022534 | 0.370481701 | 0.000000000 |
| schedule-b1 / cold-4/long-a | cold-4/long-cold | 61.964543271 | 78.082450786 | 0.114355346 | 2.981567529 | 5.954253025 |
| schedule-b1 / cold-4/long-b | cold-4/long-cold | 135.755605692 | 146.319872730 | 0.149681333 | 0.240790917 | 0.000000000 |
| schedule-b1 / cold-4/long-c | cold-4/long-cold | 83.755093272 | 95.384517384 | 0.088540063 | 3.108540890 | 3.108540890 |
| schedule-b1 / cold-4/long-d | cold-4/long-cold | 112.906842281 | 129.379067810 | 0.123385803 | 3.731331279 | 7.172308408 |
| schedule-b1 / followup-8/long-a | followup-8/long-followup | 198.478174815 | 207.279457801 | 0.095411719 | 0.124734101 | 0.000000000 |
| schedule-b1 / followup-8/long-b | followup-8/long-followup | 2.780944236 | 42.979933642 | 1.763715957 | 3.405238671 | 20.035479215 |
| schedule-b1 / followup-8/long-c | followup-8/long-followup | 154.615415944 | 170.956241515 | 0.117432882 | 3.700687679 | 6.576958121 |
| schedule-b1 / followup-8/long-d | followup-8/long-followup | 175.824375146 | 192.466373767 | 0.128963242 | 3.587559350 | 7.147391739 |
| schedule-b1 / followup-8/short-a | followup-8/short-followup | 2.590108874 | 42.651490174 | 1.755701649 | 3.412709852 | 19.996192045 |
| schedule-b1 / followup-8/short-b | followup-8/short-followup | 64.543035760 | 88.628722358 | 0.157312165 | 3.168302779 | 11.467713621 |
| schedule-b1 / followup-8/short-c | followup-8/short-followup | 24.238035656 | 53.494025622 | 0.248286612 | 3.162304362 | 14.655685637 |
| schedule-b1 / followup-8/short-d | followup-8/short-followup | 72.637958654 | 98.862018779 | 0.165562868 | 3.145084924 | 14.378270113 |
| schedule-b1 / mixed-8/long-a | mixed-8/long-cold | 192.285993149 | 204.588872209 | 0.093887279 | 3.733031038 | 3.733031038 |
| schedule-b1 / mixed-8/long-b | mixed-8/long-cold | 208.866076181 | 219.127820054 | 0.146879455 | 0.244433570 | 0.000000000 |
| schedule-b1 / mixed-8/long-c | mixed-8/long-cold | 173.416681730 | 185.930867728 | 0.084030888 | 3.860884182 | 3.860884182 |
| schedule-b1 / mixed-8/long-d | mixed-8/long-cold | 149.678861594 | 167.863844717 | 0.135636369 | 3.799279718 | 7.585963968 |
| schedule-b1 / mixed-8/short-a | mixed-8/short-primed | 0.174695936 | 42.202768740 | 2.851840863 | 3.476851878 | 22.047348728 |
| schedule-b1 / mixed-8/short-b | mixed-8/short-primed | 0.120051724 | 42.140970024 | 2.852625566 | 3.475723758 | 22.047272330 |
| schedule-b1 / mixed-8/short-c | mixed-8/short-primed | 63.515811072 | 76.383274847 | 0.058968665 | 3.217123991 | 5.944846374 |
| schedule-b1 / mixed-8/short-d | mixed-8/short-primed | 0.059178514 | 42.081177315 | 2.852754296 | 3.474021855 | 22.042504060 |

All 24 measured labels per case produced 128 greedy tokens each (3,072 useful outputs); the separate 16 one-output resets and eight one-output primes yield 3,096 total outputs per case. Across A1/B1: 96 accepted lifecycles, 48 measured lifecycles, 6,144 useful outputs and 6,192 total outputs. Long-a/b/c/d each contain 16,057 input tokens; short-a/b/c/d contain 237/334/430/525; reset inputs contain 15. Every same-label body, exact output token sequence, normal stop, input/output/completion count and authoritative terminal position/history digest matched A1/B1 and the frozen accepted same-label ancestry. No dropped/duplicated/early-stop or HTTP/native error lifecycle was accepted; native capture ordering observed at most four active requests.

The metrics publish SHA256 hashes instead of raw text or token IDs. Output-sequence hashes use the ASCII compact JSON integer array (comma/colon separators, ensure_ascii=true). Body hashes are SHA256 of exact HTTP request bytes. Content hashes use UTF-8 `json.dumps(content, sort_keys=True, ensure_ascii=False)` with default separators; terminal-history digests are authoritative 16-hex native fingerprints, not a disclosed full history or reconstructed KV state. Every reset/prime label, HTTP usage, timing offset and native retained/replay/progress/terminal count remains separately available.

| Case / phase | Uncached input positions | Reused input positions |
| --- | --- | --- |
| schedule-a1 / cold-4 | 64228 | 0 |
| schedule-a1 / cached-4 | 4 | 1522 |
| schedule-a1 / mixed-8 | 64232 | 1522 |
| schedule-a1 / followup-8 | 49698 | 16056 |
| schedule-b1 / cold-4 | 64228 | 0 |
| schedule-b1 / cached-4 | 4 | 1522 |
| schedule-b1 / mixed-8 | 64661 | 1093 |
| schedule-b1 / followup-8 | 49698 | 16056 |

Legal reuse/replay can differ despite identical logical work. These savings are part of end-to-end behavior and do not establish equal executed prefill work or isolated loading acceleration. All public cache-creation counts are zero. Submitted callers, active cap and retained banks are distinct; eight submitted requests use an active cap of four, with no true multi-row joint decode demonstrated.

## Observed scheduling budgets

| Case / mode | Budget | Prefill work | Cached probe | Already prefilled | Boundary | Commands |
| --- | --- | --- | --- | --- | --- | --- |
| schedule-a1 / fixed | 1 | True | True | False | done | 1 |
| schedule-a1 / fixed | 1 | True | True | False | yield | 9 |
| schedule-a1 / fixed | 4096 | False | False | True | done | 24 |
| schedule-a1 / fixed | 4096 | False | False | True | yield | 3024 |
| schedule-a1 / fixed | 4096 | True | False | False | done | 23 |
| schedule-a1 / fixed | 4096 | True | False | False | yield | 48 |
| schedule-b1 / adaptive | 1 | False | False | True | done | 24 |
| schedule-b1 / adaptive | 1 | False | False | True | yield | 3024 |
| schedule-b1 / adaptive | 1 | True | True | False | yield | 8 |
| schedule-b1 / adaptive | 256 | True | False | False | done | 3 |
| schedule-b1 / adaptive | 256 | True | False | False | yield | 51 |
| schedule-b1 / adaptive | 4096 | True | False | False | done | 21 |
| schedule-b1 / adaptive | 4096 | True | False | False | yield | 45 |

These distributions come from byte-transparent captured native input joined from private request IDs to the 48 logical labels. The metrics preserve each lifecycle’s distribution, mode and corresponding reply boundary. Fixed ordinary advances use 4,096, with legal initial cached probes at 1. Adaptive emitted 4,096 and 256 for ordinary prefill, and 1 for cached probes/scalar continuation. Configured adaptive bounds are min 256, contended maximum 1,024, bulk maximum 4,096, target 1,500ms; observed commands, rather than intended configuration alone, establish what ran.

## Both-rank host counters and operating evidence

| Case / rank | Prefill input / runs | Prefill host s | One-row calls / host s | Decode hits / misses | Expert reads / bytes | I/O busy / bulk s |
| --- | --- | --- | --- | --- | --- | --- |
| schedule-a1 / 0 | 181394 / 72 | 285.184727804 | 3098 / 210.274924103 | 345478 / 10575 | 148519 / 2792252252160 | 257.602357244 / 234.619127518 |
| schedule-a1 / 1 | 181394 / 72 | 285.149005540 | 3098 / 209.283899820 | 375837 / 10225 | 145926 / 2743502192640 | 248.224305879 / 227.459919935 |
| schedule-b1 / 0 | 181837 / 121 | 424.128722566 | 3098 / 208.987788164 | 345875 / 10099 | 203313 / 3822414520320 | 348.682823069 / 326.572163073 |
| schedule-b1 / 1 | 181837 / 121 | 424.094439390 | 3098 / 208.034409067 | 376047 / 9947 | 199925 / 3758717952000 | 336.149377858 / 315.840822076 |

These are cumulative rank host diagnostic observations over the captured first-to-last interval, including subsequent warmup/reset/prime/shared replay. First snapshots already retain activation/pre-start work; every first/last/delta map and adjacent interval, sample times and snapshot-only cost remain in metrics. They are not per-request causality, exclusive GPU durations or pure decode speed. I/O busy is the union of engine-active read intervals; bulk-busy is its overlapping streamed/prewarm subset. Both can overlap forward/prefill and stall time and must not be added as disjoint wall time. Logical read bytes are not physical SSD bandwidth. Clean diagnostics close precedes Expert/Engram teardown, so observed totals do not assert exhaustive retirement of outstanding speculative/prefetch work. Rank 1 Engram is unavailable rather than measured zero.

| Case / rank | Max °C / margin below 85 | Min MemAvailable bytes / margin above 8GiB | Min SM MHz | Controller samples / span s | Full observed s | SW/HW thermal delta µs |
| --- | --- | --- | --- | --- | --- | --- |
| schedule-a1 / 0 | 69 / 16 | 13976739840 / 5386805248 | 2398 | 279 / 728.936426295 | 739.647143313 | 0 / 0 |
| schedule-a1 / 1 | 73 / 12 | 14161223680 / 5571289088 | 2398 | 279 / 728.890822719 | 742.371883615 | 0 / 0 |
| schedule-b1 / 0 | 72 / 13 | 14462439424 / 5872504832 | 2398 | 260 / 679.556304958 | 691.072592377 | 0 / 0 |
| schedule-b1 / 1 | 75 / 10 | 14162034688 / 5572100096 | 2392 | 260 / 679.523726437 | 694.291584482 | 0 / 0 |

Both-rank sampled temperature/memory limits passed; boot/link continuity was observed, thermal counters did not increase, and no OOM or native Expert I/O failure was observed. Baseline and closure are included in extrema, with idle/load observations; these finite windows and stopped-state idle temperatures establish no sustained thermal/stability result. Both cases had complete owned frontend and native shutdown, clean counters and exit code zero.

## Model scope, public provenance and remaining objectives

The actual measured model is `drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed`, composite revision `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc+native.bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`, with tokenizer SHA256 `c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b`. The model-publication identity uses sorted compact JSON SHA256 `bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`; exact file hashes are distinct. Source, model, binary, accepted ancestry, corrected case/screen/terminal and original failed receipt hashes are allowlisted in the companion. The report reopened and verified all 827 frozen files and reproduced all gates with pure local parsing/comparison; it ran no service, model, build, analyzer CLI or new acceptance operation.

Filled ablated 1M quality, multiple filled 1M conversations, natural real-client collaboration quality/overlap, long stability/recovery and independent reproducible deployment remain **OPEN**. Allocation and mocked near-1M admission, short real inputs, CPU child tests and older official-model capacity evidence do not satisfy them. All nine user objectives remain active. This finite selected-setting decision changes no public default or production deployment.

Public artifacts use explicit field projection: logical labels, counts/history/token-sequence hashes, timing, numeric host/operating observations, source/model/configuration and evidence hashes. They exclude private prompt/response text and token IDs, addresses, process/container/boot/request/control identities, credentials, private paths and private command/payload content. Raw receipt input maps remain private.

## All prospective gates (unrounded)

Margin is threshold minus candidate; nonnegative passes. Labels on sorted gates identify the independently sorted control and candidate cohort members. Stall gates compare against the worst control cohort burden.

| Gate | Control | Candidate | Threshold | Margin | Result | Control label / candidate label |
| --- | --- | --- | --- | --- | --- | --- |
| cached-4/elapsed | 34.517770312 | 35.383555438 | 36.24365882760001 | 0.8601033896000061 | PASS |  /  |
| cached-4/maxgap | 0.424188825 | 0.407885226 | 0.924188825 | 0.516303599 | PASS |  /  |
| cached-4/short-cached/completion/0 | 34.336701095 | 35.206357073 | 37.7703712045 | 2.5640141315000022 | PASS | cached-4/short-a / cached-4/short-d |
| cached-4/short-cached/completion/1 | 34.395217266 | 35.267094743 | 37.8347389926 | 2.5676442496000007 | PASS | cached-4/short-c / cached-4/short-b |
| cached-4/short-cached/completion/2 | 34.456872059 | 35.32498188 | 37.9025592649 | 2.577577384899996 | PASS | cached-4/short-d / cached-4/short-c |
| cached-4/short-cached/completion/3 | 34.516825482 | 35.383351249 | 37.9685080302 | 2.5851567811999985 | PASS | cached-4/short-b / cached-4/short-a |
| cached-4/short-cached/maxgap/0 | 0.380230271 | 0.370481701 | 0.8802302710000001 | 0.5097485700000001 | PASS | cached-4/short-d / cached-4/short-d |
| cached-4/short-cached/maxgap/1 | 0.385390541 | 0.387705767 | 0.885390541 | 0.49768477400000005 | PASS | cached-4/short-b / cached-4/short-c |
| cached-4/short-cached/maxgap/2 | 0.390913005 | 0.396277786 | 0.890913005 | 0.494635219 | PASS | cached-4/short-c / cached-4/short-a |
| cached-4/short-cached/maxgap/3 | 0.424188825 | 0.407885226 | 0.924188825 | 0.516303599 | PASS | cached-4/short-a / cached-4/short-b |
| cached-4/short-cached/p95gap/0 | 0.311392405 | 0.33286611 | 0.811392405 | 0.478526295 | PASS | cached-4/short-b / cached-4/short-c |
| cached-4/short-cached/p95gap/1 | 0.31588372 | 0.340575355 | 0.81588372 | 0.47530836499999995 | PASS | cached-4/short-d / cached-4/short-a |
| cached-4/short-cached/p95gap/2 | 0.316294316 | 0.342022534 | 0.816294316 | 0.47427178200000003 | PASS | cached-4/short-c / cached-4/short-d |
| cached-4/short-cached/p95gap/3 | 0.317379862 | 0.345067446 | 0.817379862 | 0.472312416 | PASS | cached-4/short-a / cached-4/short-b |
| cached-4/short-cached/stall/cached-4/short-a | 0 | 0 | 1 | 1 | PASS |  /  |
| cached-4/short-cached/stall/cached-4/short-b | 0 | 0 | 1 | 1 | PASS |  /  |
| cached-4/short-cached/stall/cached-4/short-c | 0 | 0 | 1 | 1 | PASS |  /  |
| cached-4/short-cached/stall/cached-4/short-d | 0 | 0 | 1 | 1 | PASS |  /  |
| cached-4/short-cached/ttft/0 | 0.061974323 | 0.060064938 | 2.061974323 | 2.001909385 | PASS | cached-4/short-a / cached-4/short-d |
| cached-4/short-cached/ttft/1 | 0.116643835 | 0.116359779 | 2.116643835 | 2.000284056 | PASS | cached-4/short-c / cached-4/short-b |
| cached-4/short-cached/ttft/2 | 0.171640888 | 0.171032774 | 2.1716408879999998 | 2.000608114 | PASS | cached-4/short-d / cached-4/short-c |
| cached-4/short-cached/ttft/3 | 0.225497556 | 0.227305807 | 2.225497556 | 1.998191749 | PASS | cached-4/short-b / cached-4/short-a |
| cold-4/elapsed | 197.948857431 | 146.320296752 | 217.74374317410002 | 71.42344642210003 | PASS |  /  |
| cold-4/long-cold/completion/0 | 176.635552701 | 78.082450786 | 194.2991079711 | 116.2166571851 | PASS | cold-4/long-b / cold-4/long-a |
| cold-4/long-cold/completion/1 | 190.630504821 | 95.384517384 | 209.6935553031 | 114.30903791909999 | PASS | cold-4/long-c / cold-4/long-c |
| cold-4/long-cold/completion/2 | 195.950079976 | 129.37906781 | 215.5450879736 | 86.1660201636 | PASS | cold-4/long-a / cold-4/long-d |
| cold-4/long-cold/completion/3 | 197.948729349 | 146.31987273 | 217.74360228389997 | 71.42372955389999 | PASS | cold-4/long-d / cold-4/long-b |
| cold-4/long-cold/maxgap/0 | 0.408377486 | 0.240790917 | 0.908377486 | 0.667586569 | PASS | cold-4/long-d / cold-4/long-b |
| cold-4/long-cold/maxgap/1 | 6.250457974 | 2.981567529 | 6.8755037714 | 3.8939362424 | PASS | cold-4/long-a / cold-4/long-a |
| cold-4/long-cold/maxgap/2 | 6.257009684 | 3.10854089 | 6.8827106524 | 3.7741697624 | PASS | cold-4/long-b / cold-4/long-c |
| cold-4/long-cold/maxgap/3 | 6.271985382 | 3.731331279 | 6.8991839202000005 | 3.1678526412000005 | PASS | cold-4/long-c / cold-4/long-d |
| cold-4/long-cold/p95gap/0 | 0.256885847 | 0.088540063 | 0.756885847 | 0.668345784 | PASS | cold-4/long-d / cold-4/long-c |
| cold-4/long-cold/p95gap/1 | 0.26301774 | 0.114355346 | 0.76301774 | 0.648662394 | PASS | cold-4/long-a / cold-4/long-a |
| cold-4/long-cold/p95gap/2 | 0.267791384 | 0.123385803 | 0.767791384 | 0.644405581 | PASS | cold-4/long-c / cold-4/long-d |
| cold-4/long-cold/p95gap/3 | 0.335701681 | 0.149681333 | 0.835701681 | 0.686020348 | PASS | cold-4/long-b / cold-4/long-b |
| cold-4/long-cold/stall/cold-4/long-a | 17.985561062 | 5.954253025 | 19.784117168199998 | 13.829864143199998 | PASS |  /  |
| cold-4/long-cold/stall/cold-4/long-b | 17.985561062 | 0 | 19.784117168199998 | 19.784117168199998 | PASS |  /  |
| cold-4/long-cold/stall/cold-4/long-c | 17.985561062 | 3.10854089 | 19.784117168199998 | 16.675576278199998 | PASS |  /  |
| cold-4/long-cold/stall/cold-4/long-d | 17.985561062 | 7.172308408 | 19.784117168199998 | 12.611808760199999 | PASS |  /  |
| cold-4/long-cold/ttft/0 | 141.050456187 | 61.964543271 | 155.1555018057 | 93.1909585347 | PASS | cold-4/long-b / cold-4/long-a |
| cold-4/long-cold/ttft/1 | 152.695163883 | 83.755093272 | 167.96468027129998 | 84.20958699929999 | PASS | cold-4/long-c / cold-4/long-c |
| cold-4/long-cold/ttft/2 | 164.211608978 | 112.906842281 | 180.6327698758 | 67.7259275948 | PASS | cold-4/long-a / cold-4/long-d |
| cold-4/long-cold/ttft/3 | 176.033896314 | 135.755605692 | 193.6372859454 | 57.88168025340002 | PASS | cold-4/long-d / cold-4/long-b |
| cold-4/maxgap | 6.271985382 | 3.731331279 | 6.8991839202000005 | 3.1678526412000005 | PASS |  /  |
| followup-8/elapsed | 185.066885066 | 207.279776759 | 203.57357357260003 | -3.7062031863999607 | FAIL |  /  |
| followup-8/long-followup/completion/0 | 45.509886392 | 42.979933642 | 50.0608750312 | 7.0809413891999995 | PASS | followup-8/long-a / followup-8/long-b |
| followup-8/long-followup/completion/1 | 143.509351092 | 170.956241515 | 157.8602862012 | -13.095955313799976 | FAIL | followup-8/long-b / followup-8/long-c |
| followup-8/long-followup/completion/2 | 179.870446706 | 192.466373767 | 197.8574913766 | 5.391117609600002 | PASS | followup-8/long-d / followup-8/long-d |
| followup-8/long-followup/completion/3 | 185.065951037 | 207.279457801 | 203.57254614069998 | -3.7069116603000225 | FAIL | followup-8/long-c / followup-8/long-a |
| followup-8/long-followup/maxgap/0 | 0.208580883 | 0.124734101 | 0.708580883 | 0.583846782 | PASS | followup-8/long-c / followup-8/long-a |
| followup-8/long-followup/maxgap/1 | 5.357528606 | 3.405238671 | 5.8932814665999995 | 2.4880427955999993 | PASS | followup-8/long-b / followup-8/long-b |
| followup-8/long-followup/maxgap/2 | 5.738922316 | 3.58755935 | 6.3128145476 | 2.7252551976000006 | PASS | followup-8/long-a / followup-8/long-d |
| followup-8/long-followup/maxgap/3 | 5.739357388 | 3.700687679 | 6.3132931268000005 | 2.6126054478000005 | PASS | followup-8/long-d / followup-8/long-c |
| followup-8/long-followup/p95gap/0 | 0.149407835 | 0.095411719 | 0.649407835 | 0.553996116 | PASS | followup-8/long-b / followup-8/long-a |
| followup-8/long-followup/p95gap/1 | 0.18549739 | 0.117432882 | 0.68549739 | 0.568064508 | PASS | followup-8/long-c / followup-8/long-c |
| followup-8/long-followup/p95gap/2 | 0.18852984 | 0.128963242 | 0.68852984 | 0.559566598 | PASS | followup-8/long-d / followup-8/long-d |
| followup-8/long-followup/p95gap/3 | 0.304456295 | 1.763715957 | 0.804456295 | -0.959259662 | FAIL | followup-8/long-a / followup-8/long-b |
| followup-8/long-followup/stall/followup-8/long-a | 11.730065641 | 0 | 12.903072205099999 | 12.903072205099999 | PASS |  /  |
| followup-8/long-followup/stall/followup-8/long-b | 11.730065641 | 20.035479215000002 | 12.903072205099999 | -7.132407009900003 | FAIL |  /  |
| followup-8/long-followup/stall/followup-8/long-c | 11.730065641 | 6.5769581210000005 | 12.903072205099999 | 6.3261140840999985 | PASS |  /  |
| followup-8/long-followup/stall/followup-8/long-d | 11.730065641 | 7.147391739 | 12.903072205099999 | 5.755680466099999 | PASS |  /  |
| followup-8/long-followup/ttft/0 | 3.083219129 | 2.780944236 | 5.083219129 | 2.302274893 | PASS | followup-8/long-a / followup-8/long-b |
| followup-8/long-followup/ttft/1 | 127.219289509 | 154.615415944 | 139.9412184599 | -14.674197484100006 | FAIL | followup-8/long-b / followup-8/long-c |
| followup-8/long-followup/ttft/2 | 160.30549295 | 175.824375146 | 176.336042245 | 0.5116670989999932 | PASS | followup-8/long-d / followup-8/long-d |
| followup-8/long-followup/ttft/3 | 171.659862106 | 198.478174815 | 188.8258483166 | -9.652326498399987 | FAIL | followup-8/long-c / followup-8/long-a |
| followup-8/maxgap | 5.742475155 | 3.700687679 | 6.3167226705 | 2.6160349915 | PASS |  /  |
| followup-8/short-followup/completion/0 | 39.642762149 | 42.651490174 | 43.6070383639 | 0.9555481899 | PASS | followup-8/short-c / followup-8/short-a |
| followup-8/short-followup/completion/1 | 48.043799935 | 53.494025622 | 52.8481799285 | -0.6458456935000001 | FAIL | followup-8/short-d / followup-8/short-c |
| followup-8/short-followup/completion/2 | 49.025243475 | 88.628722358 | 53.9277678225 | -34.7009545355 | FAIL | followup-8/short-b / followup-8/short-b |
| followup-8/short-followup/completion/3 | 83.524317059 | 98.862018779 | 91.8767487649 | -6.985270014099996 | FAIL | followup-8/short-a / followup-8/short-d |
| followup-8/short-followup/maxgap/0 | 3.228016708 | 3.145084924 | 3.728016708 | 0.5829317840000003 | PASS | followup-8/short-c / followup-8/short-d |
| followup-8/short-followup/maxgap/1 | 5.528166283 | 3.162304362 | 6.0809829113 | 2.9186785492999996 | PASS | followup-8/short-a / followup-8/short-c |
| followup-8/short-followup/maxgap/2 | 5.726914742 | 3.168302779 | 6.2996062162 | 3.1313034372 | PASS | followup-8/short-d / followup-8/short-b |
| followup-8/short-followup/maxgap/3 | 5.742475155 | 3.412709852 | 6.3167226705 | 2.9040128185 | PASS | followup-8/short-b / followup-8/short-a |
| followup-8/short-followup/p95gap/0 | 0.083137037 | 0.157312165 | 0.583137037 | 0.42582487199999997 | PASS | followup-8/short-a / followup-8/short-b |
| followup-8/short-followup/p95gap/1 | 0.294017503 | 0.165562868 | 0.7940175030000001 | 0.6284546350000001 | PASS | followup-8/short-b / followup-8/short-d |
| followup-8/short-followup/p95gap/2 | 0.295102778 | 0.248286612 | 0.795102778 | 0.5468161659999999 | PASS | followup-8/short-c / followup-8/short-c |
| followup-8/short-followup/p95gap/3 | 0.3008413 | 1.755701649 | 0.8008413 | -0.9548603489999999 | FAIL | followup-8/short-d / followup-8/short-a |
| followup-8/short-followup/stall/followup-8/short-a | 10.991499196 | 19.996192045 | 12.0906491156 | -7.905542929400001 | FAIL |  /  |
| followup-8/short-followup/stall/followup-8/short-b | 10.991499196 | 11.467713621 | 12.0906491156 | 0.6229354946000001 | PASS |  /  |
| followup-8/short-followup/stall/followup-8/short-c | 10.991499196 | 14.655685637 | 12.0906491156 | -2.5650365213999997 | FAIL |  /  |
| followup-8/short-followup/stall/followup-8/short-d | 10.991499196 | 14.378270113000001 | 12.0906491156 | -2.2876209974000012 | FAIL |  /  |
| followup-8/short-followup/ttft/0 | 2.921283115 | 2.590108874 | 4.921283115 | 2.331174241 | PASS | followup-8/short-c / followup-8/short-a |
| followup-8/short-followup/ttft/1 | 8.993894658 | 24.238035656 | 10.993894658 | -13.244140998 | FAIL | followup-8/short-d / followup-8/short-c |
| followup-8/short-followup/ttft/2 | 14.688194805 | 64.54303576 | 16.688194805000002 | -47.85484095499999 | FAIL | followup-8/short-b / followup-8/short-b |
| followup-8/short-followup/ttft/3 | 64.336056893 | 72.637958654 | 70.7696625823 | -1.8682960717000014 | FAIL | followup-8/short-a / followup-8/short-d |
| full_workload | 690.851306433 | 640.067955722 | 725.39387175465 | 85.32591603265007 | PASS |  /  |
| measured_time | 634.33624061 | 608.111719639 | 604.1297529619047 | -3.9819666770952153 | FAIL |  /  |
| mixed-8/elapsed | 216.802727801 | 219.12809069 | 238.48300058110001 | 19.35490989110002 | PASS |  /  |
| mixed-8/long-cold/completion/0 | 149.425387992 | 167.863844717 | 164.3679267912 | -3.4959179258000006 | FAIL | mixed-8/long-b / mixed-8/long-d |
| mixed-8/long-cold/completion/1 | 203.041459039 | 185.930867728 | 223.3456049429 | 37.414737214899986 | PASS | mixed-8/long-c / mixed-8/long-c |
| mixed-8/long-cold/completion/2 | 213.965618867 | 204.588872209 | 235.3621807537 | 30.7733085447 | PASS | mixed-8/long-d / mixed-8/long-a |
| mixed-8/long-cold/completion/3 | 216.801382949 | 219.127820054 | 238.48152124389998 | 19.353701189899965 | PASS | mixed-8/long-a / mixed-8/long-b |
| mixed-8/long-cold/maxgap/0 | 0.22932502 | 0.24443357 | 0.72932502 | 0.48489145 | PASS | mixed-8/long-a / mixed-8/long-b |
| mixed-8/long-cold/maxgap/1 | 5.599908533 | 3.733031038 | 6.159899386299999 | 2.4268683482999993 | PASS | mixed-8/long-b / mixed-8/long-a |
| mixed-8/long-cold/maxgap/2 | 5.777125448 | 3.799279718 | 6.354837992799999 | 2.555558274799999 | PASS | mixed-8/long-d / mixed-8/long-d |
| mixed-8/long-cold/maxgap/3 | 5.788031249 | 3.860884182 | 6.366834373900001 | 2.5059501919000007 | PASS | mixed-8/long-c / mixed-8/long-c |
| mixed-8/long-cold/p95gap/0 | 0.162562768 | 0.084030888 | 0.662562768 | 0.57853188 | PASS | mixed-8/long-b / mixed-8/long-c |
| mixed-8/long-cold/p95gap/1 | 0.204797777 | 0.093887279 | 0.704797777 | 0.610910498 | PASS | mixed-8/long-a / mixed-8/long-a |
| mixed-8/long-cold/p95gap/2 | 0.214571228 | 0.135636369 | 0.7145712280000001 | 0.5789348590000001 | PASS | mixed-8/long-c / mixed-8/long-d |
| mixed-8/long-cold/p95gap/3 | 0.218386898 | 0.146879455 | 0.718386898 | 0.571507443 | PASS | mixed-8/long-d / mixed-8/long-b |
| mixed-8/long-cold/stall/mixed-8/long-a | 11.390273361 | 3.733031038 | 12.5293006971 | 8.7962696591 | PASS |  /  |
| mixed-8/long-cold/stall/mixed-8/long-b | 11.390273361 | 0 | 12.5293006971 | 12.5293006971 | PASS |  /  |
| mixed-8/long-cold/stall/mixed-8/long-c | 11.390273361 | 3.860884182 | 12.5293006971 | 8.6684165151 | PASS |  /  |
| mixed-8/long-cold/stall/mixed-8/long-d | 11.390273361 | 7.585963968 | 12.5293006971 | 4.9433367291 | PASS |  /  |
| mixed-8/long-cold/ttft/0 | 132.773094214 | 149.678861594 | 146.0504036354 | -3.6284579586000234 | FAIL | mixed-8/long-b / mixed-8/long-d |
| mixed-8/long-cold/ttft/1 | 177.247472635 | 173.41668173 | 194.97221989850001 | 21.55553816850002 | PASS | mixed-8/long-c / mixed-8/long-c |
| mixed-8/long-cold/ttft/2 | 188.527876477 | 192.285993149 | 207.38066412470002 | 15.094670975700012 | PASS | mixed-8/long-d / mixed-8/long-a |
| mixed-8/long-cold/ttft/3 | 199.730631909 | 208.866076181 | 219.70369509990002 | 10.837618918900006 | PASS | mixed-8/long-a / mixed-8/long-b |
| mixed-8/maxgap | 5.788031249 | 3.860884182 | 4.3410234367500005 | 0.4801392547500005 | PASS |  /  |
| mixed-8/short-primed/completion/0 | 28.080625432 | 42.081177315 | 30.8886879752 | -11.192489339799998 | FAIL | mixed-8/short-d / mixed-8/short-d |
| mixed-8/short-primed/completion/1 | 33.802162884 | 42.140970024 | 37.1823791724 | -4.9585908516 | FAIL | mixed-8/short-c / mixed-8/short-b |
| mixed-8/short-primed/completion/2 | 33.862031001 | 42.20276874 | 37.248234101099996 | -4.954534638900007 | FAIL | mixed-8/short-b / mixed-8/short-a |
| mixed-8/short-primed/completion/3 | 33.926771652 | 76.383274847 | 37.3194488172 | -39.0638260298 | FAIL | mixed-8/short-a / mixed-8/short-c |
| mixed-8/short-primed/maxgap/0 | 0.23391293 | 3.217123991 | 0.73391293 | -2.4832110609999996 | FAIL | mixed-8/short-d / mixed-8/short-c |
| mixed-8/short-primed/maxgap/1 | 5.66145498 | 3.474021855 | 6.227600478 | 2.753578623 | PASS | mixed-8/short-c / mixed-8/short-d |
| mixed-8/short-primed/maxgap/2 | 5.667661838 | 3.475723758 | 6.234428021799999 | 2.7587042637999994 | PASS | mixed-8/short-b / mixed-8/short-b |
| mixed-8/short-primed/maxgap/3 | 5.677692094 | 3.476851878 | 6.2454613034 | 2.7686094253999998 | PASS | mixed-8/short-a / mixed-8/short-a |
| mixed-8/short-primed/p95gap/0 | 0.228573639 | 0.058968665 | 0.7285736389999999 | 0.669604974 | PASS | mixed-8/short-a / mixed-8/short-c |
| mixed-8/short-primed/p95gap/1 | 0.22882818 | 2.851840863 | 0.72882818 | -2.123012683 | FAIL | mixed-8/short-d / mixed-8/short-a |
| mixed-8/short-primed/p95gap/2 | 0.22992027 | 2.852625566 | 0.72992027 | -2.122705296 | FAIL | mixed-8/short-b / mixed-8/short-b |
| mixed-8/short-primed/p95gap/3 | 0.230164671 | 2.852754296 | 0.730164671 | -2.122589625 | FAIL | mixed-8/short-c / mixed-8/short-d |
| mixed-8/short-primed/stall/mixed-8/short-a | 5.677692094 | 22.047348728 | 6.677692094 | -15.369656633999998 | FAIL |  /  |
| mixed-8/short-primed/stall/mixed-8/short-b | 5.677692094 | 22.04727233 | 6.677692094 | -15.369580235999997 | FAIL |  /  |
| mixed-8/short-primed/stall/mixed-8/short-c | 5.677692094 | 5.944846374 | 6.677692094 | 0.7328457200000003 | PASS |  /  |
| mixed-8/short-primed/stall/mixed-8/short-d | 5.677692094 | 22.042504060000002 | 6.677692094 | -15.364811966000001 | FAIL |  /  |
| mixed-8/short-primed/ttft/0 | 0.059984204 | 0.059178514 | 2.059984204 | 2.00080569 | PASS | mixed-8/short-d / mixed-8/short-d |
| mixed-8/short-primed/ttft/1 | 0.175246798 | 0.120051724 | 2.175246798 | 2.055195074 | PASS | mixed-8/short-c / mixed-8/short-b |
| mixed-8/short-primed/ttft/2 | 0.229808522 | 0.174695936 | 2.229808522 | 2.055112586 | PASS | mixed-8/short-b / mixed-8/short-a |
| mixed-8/short-primed/ttft/3 | 0.286657208 | 63.515811072 | 2.286657208 | -61.229153864 | FAIL | mixed-8/short-a / mixed-8/short-c |

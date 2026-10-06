# V4.1 cache policy: retain four-bank LRU

The finite selector retains **A: four banks, four active requests, LRU, half-life 128, prefill scoring 0, expert cache 4,141/4,188 slots**. B and C completed exact work and operating/closure checks, but both failed the frozen performance guards. C cut followup elapsed by 50.65% and measured-phase total by 9.93%; its cold phase grew 15.48% and individual latency regressions disqualified it. No confirmation or production promotion followed. Public defaults and official-model deployment examples remain unchanged.

This planned UTC-dated report covers remote workloads on **2026-10-06 16:23:47–17:01:25 UTC**, or **2026-10-07 00:23:47–01:01:25 Singapore time**. The terminal receipt was recorded at 17:06:44 UTC. These are different boundaries: workload timestamps exclude earlier preparation/readiness and later analysis. All three cases used the already built source `b22664b44b4f68f88bc09ebb73859c31eabbb997`; adoption was read-only, with no new native/frontend compilation.

The [metrics companion](2026-10-06-v41-cache-policy.metrics.json) contains every lifecycle, request timing sample, history fingerprint, public usage count, native reuse/progress/terminal observation, all 156 unrounded screening gates, both-rank first/last/delta counter maps, sampled operating data, closure results and receipt hashes. Values in the tables below are rounded for readability; decisions use the unrounded values.

## Configurations and terminal decision

| Case/configuration | Banks / active cap | Eviction / half-life / prefill score | Expert slots rank 0 / 1 | Validity | Performance |
| --- | --- | --- | --- | --- | --- |
| cache-screen-a / A | 4 / 4 | LRU / 128 / 0 | 4,141 / 4,188 | VALID | NOT_COMPARED |
| cache-screen-b / B | 4 / 4 | LFU / 128 / 1 | 4,141 / 4,188 | VALID | REJECTED_PERFORMANCE |
| cache-screen-c / C | 8 / 4 | LFU / 128 / 1 | 3,654 / 3,705 | VALID | REJECTED_PERFORMANCE |

Both ranks independently exposed the effective policy and exact accepted profile before each workload. Every bank allocated 1,048,576 positions; allocation is not proof of a filled 1M conversation. Duty 50%, quantum 4,096, overlap 0, prefetch threshold 3,072, native workspace 32,768 and stream 192 stayed fixed. Shared-expert forks were on; lookahead, speculation, parked side slots and auxiliary positions were off. Checkpoints 8 and auxiliary checkpoints 4 per extra bank were preserved. Accepted external allowances and numerical/model/tokenizer publications stayed fixed.

| Comparison with A1 | Geometric phase rate gain G | Measured total T / A1 | Failed gates | Decision |
| --- | --- | --- | --- | --- |
| B1 / A1 | 0.949962343 | 1.047882145 | 20/78 | REJECTED_PERFORMANCE |
| C1 / A1 | 1.144594017 | 0.900749178 | 19/78 | REJECTED_PERFORMANCE |

Terminal result: `RETAIN_A_NO_ELIGIBLE_CANDIDATE`, selected A. `cache-confirm-b`, `cache-confirm-c` and `cache-confirm-a` are **NOTRUN**, because neither screening candidate was eligible. The reversed X2/A2 confirmation pair has no measurements and no verdict. The order was exactly A1 → B1 → C1, with exact closure before successors. A valid performance rejection allowed the already scheduled C screen; there was no retry, runner-up rescue, threshold adjustment or extra arm. Both native ranks and the frontend were stopped at closure; the terminal receipt records all model services stopped.

## Phase performance and individual stalls

| Phase | Measured requests / outputs | A seconds / aggregate tokens/s | B seconds / aggregate tokens/s | C seconds / aggregate tokens/s | B / A elapsed | C / A elapsed |
| --- | --- | --- | --- | --- | --- | --- |
| cold-4 | 4 / 512 | 197.794 / 2.589 | 204.173 / 2.508 | 228.406 / 2.242 | 1.032 | 1.155 |
| cached-4 | 4 / 512 | 35.052 / 14.607 | 36.377 / 14.075 | 38.283 / 13.374 | 1.038 | 1.092 |
| mixed-8 | 8 / 1024 | 221.742 / 4.618 | 209.538 / 4.887 | 207.566 / 4.933 | 0.945 | 0.936 |
| followup-8 | 8 / 1024 | 159.085 / 6.437 | 192.968 / 5.307 | 78.509 / 13.043 | 1.213 | 0.494 |

Rates are actual measured output tokens divided by client monotonic phase wall time. They aggregate all requests and include prefill, scheduling and protocol; they are neither per-user nor isolated GPU throughput. TTFT is submission to first nonempty content. Gaps are intervals between nonempty SSE content chunks, not tokens. The nearest-rank p95 and empty-interval convention are retained; a zero gap from one content chunk does not demonstrate smooth decode. All measured requests here have 127 content intervals.

| Phase | Maximum request TTFT, A / B / C seconds | Maximum request content gap, A / B / C seconds |
| --- | --- | --- |
| cold-4 | 175.432 / 174.891 / 197.013 | 6.251 / 5.894 / 6.675 |
| cached-4 | 0.220 / 0.226 / 0.236 | 0.400 / 0.416 / 0.443 |
| mixed-8 | 199.536 / 199.265 / 190.436 | 5.940 / 5.864 / 6.465 |
| followup-8 | 149.474 / 183.338 / 36.257 | 5.937 / 5.668 / 0.778 |

A also stalled: its worst cold gap was 6.250637101 s on long-c, mixed gap 5.939848156 s on long-b, and followup gap 5.936927094 s on short-d. C improved the followup worst gap to 0.778323195 s. These whole-phase maxima do not replace same-label relative gates: C still failed several followup p95/max-gap checks and the long-a TTFT check.

| Illustrative same-label gate | A control | Candidate | Frozen threshold | Margin (threshold − candidate) | Result |
| --- | --- | --- | --- | --- | --- |
| B / cold-4/long-a/maxgap | 0.294 | 5.894 | 0.544 | -5.350 | FAIL |
| C / cold-4/long-a/maxgap | 0.294 | 6.675 | 0.544 | -6.131 | FAIL |
| B / mixed-8/short-c/ttft | 0.171 | 143.451 | 0.421 | -143.029 | FAIL |
| C / followup-8/long-a/ttft | 3.163 | 36.170 | 3.480 | -32.691 | FAIL |
| C / followup-8/long-d/maxgap | 0.157 | 0.670 | 0.407 | -0.263 | FAIL |

The prospective guards require each phase ≤1.10×A; every TTFT ≤A plus `min(max(0.10×A, 0.25), 2.00)` seconds; each p95/max gap ≤its own A metric plus `min(max(0.10×A, 0.25), 0.50)` seconds; G≥1.03; and T≤0.97×A. Cold is included. T sums only the four measured phases. B failed 10 TTFT, 6 max-gap, 1 p95-gap, 1 phase, G and T checks. C failed 7 TTFT, 8 max-gap, 3 p95-gap and the cold-phase check, despite passing G and T. C cold elapsed exceeded its 217.5732109529 s limit by 10.8330886951 s. Passing gates and exact margins remain visible in the metrics; none were relabeled after observing the data.

These chosen relative guards are not an absolute latency SLA. The baseline includes mixed TTFT approaching 200 seconds. Fixed A/B/C order and one screen per configuration leave order and run variation unresolved; there is no statistical significance claim or confirmation estimate.

## Exact work, histories and retained replay

Each case accepted exactly 48 lifecycles: 24 measured requests ×128 greedy outputs =3,072 measured outputs, 16 one-output resets, and 8 one-output primes, totaling 3,096 outputs. Across three cases: **144 accepted lifecycles, 72 measured requests, 9,216 measured outputs and 9,288 outputs overall**. Per case, the repeated logical input total was 200,554 tokens, including 197,262 measured inputs and 3,292 reset/prime inputs. Long inputs were 16,057 tokens; short-a/b/c/d were 237/334/430/525. Reset bodies were 15 tokens.

Every same-label body, generated-token sequence, normal completion, logical input/output count and authoritative terminal position/digest matched the accepted comparator. The metrics preserve SHA256 fingerprints and counts instead of private text or token sequences. The accepted parser establishes terminal/history fingerprints; it does not expose a separate raw full token-history array or reconstruct KV state. All 48 labels have actual public input/cache-read/cache-creation/output usage and native prefilled/reused/progress/terminal counts. No dropped, duplicated, early-EOS or HTTP/native-error lifecycle was accepted; capture ordering observed at most four active native requests.

| Cached request | Logical input | Retained / uncached / creation | Terminal position | History digest |
| --- | --- | --- | --- | --- |
| short-a | 237 | 236 / 1 / 0 | 364 | 7f73b8156494ed0c |
| short-b | 334 | 333 / 1 / 0 | 461 | f1f3a9b08f1c497f |
| short-c | 430 | 429 / 1 / 0 | 557 | 8c469c382c52ee29 |
| short-d | 525 | 524 / 1 / 0 | 652 | 8c301c3c26402a9b |

The cached values above matched across A/B/C. Legal retention differed elsewhere:

| Phase | A uncached / reused | B uncached / reused | C uncached / reused |
| --- | --- | --- | --- |
| cold-4 | 64228 / 0 | 64228 / 0 | 64228 / 0 |
| cached-4 | 4 / 1522 | 4 / 1522 | 4 / 1522 |
| mixed-8 | 64232 / 1522 | 65421 / 333 | 64232 / 1522 |
| followup-8 | 49698 / 16056 | 65754 / 0 | 8 / 65746 |

All public cache-creation counts were zero. Over all 48 lifecycles, public uncached/reused totals were A 181,440/19,114, B 198,699/1,855 and C 131,764/68,790. C followup reused 65,746 positions and needed only eight uncached input positions; A reused 16,056 and B none. These legal replay savings count as business benefit and are not divided away. They also prevent attributing the whole end-to-end change to faster expert loading. Even B at four banks had different legal replay; matching logical output does not establish equal executed work or call order.

B compares four-bank eviction plus prefill scoring against A. C combines eight-bank history retention, LFU/prefill scoring and smaller expert caches (487/483 fewer slots). There was no eight-bank LRU arm, so C does not isolate LFU at eight banks. Its faster followup and slower cold/cached phases must be interpreted together.

## Timing scopes and host/cache/I/O counters

| Case | Measured T seconds | Remote full-workload wall seconds | Root full-workload monotonic seconds | Reset + prime seconds | First sampled readiness seconds |
| --- | --- | --- | --- | --- | --- |
| A | 613.672 | 669.620 | 670.037 | 55.827 | 30.051 |
| B | 643.056 | 689.567 | 689.993 | 46.387 | 31.955 |
| C | 552.764 | 608.287 | 608.755 | 55.398 | 32.749 |

Reset/prime durations are concurrent client-group spans, not sums of request durations. The metrics give each group’s start/end relative to the first client lifecycle and each request’s submission/content/terminal offsets. Remote full workload also includes token counting and between-group work. Root full workload additionally includes transport overhead. Readiness is the first sampled healthy observation relative to the first controller sample, not exact startup latency; activation/prewarm and forward warmup are separately visible in native cumulative counters. No exclusive prewarm duration is inferred. Existing 1,800 s workload, 2,400 s controller and 330 s readiness limits were retained without extension.

| Case / rank | Prefill input / runs | One-row calls / host seconds | Prefill cache hits / lookups | Decode hits / misses | Expert reads / logical TiB | I/O busy / bulk-busy seconds |
| --- | --- | --- | --- | --- | --- | --- |
| A / 0 | 181394 / 72 | 3098 / 212.329 | 189333 / 307399 | 344967 / 11077 | 148994 / 2.548 | 257.140 / 233.328 |
| A / 1 | 181394 / 72 | 3098 / 211.512 | 193305 / 310149 | 375082 / 10899 | 147343 / 2.519 | 249.775 / 227.597 |
| B / 0 | 198653 / 80 | 3098 / 223.624 | 219712 / 341111 | 342739 / 13325 | 154807 / 2.647 | 269.543 / 240.498 |
| B / 1 | 198653 / 80 | 3098 / 222.825 | 224218 / 344119 | 372907 / 13137 | 153922 / 2.632 | 262.881 / 236.130 |
| C / 0 | 131718 / 57 | 3098 / 240.664 | 128666 / 225351 | 337065 / 19031 | 131006 / 2.240 | 230.831 / 192.069 |
| C / 1 | 131718 / 57 | 3098 / 239.378 | 132294 / 227526 | 367617 / 18536 | 128339 / 2.194 | 220.125 / 183.925 |

| Case / rank | Prefill host seconds | Prefill waits / stall seconds | Decode waits / stall seconds |
| --- | --- | --- | --- |
| A / 0 | 284.307 | 16531 / 150.666 | 10069 / 28.912 |
| A / 1 | 284.278 | 16725 / 127.876 | 9891 / 26.458 |
| B / 0 | 300.354 | 16591 / 154.933 | 11954 / 35.827 |
| B / 1 | 300.313 | 16826 / 128.050 | 11790 / 32.750 |
| C / 0 | 227.325 | 12760 / 134.279 | 16534 / 47.037 |
| C / 1 | 227.293 | 12353 / 103.819 | 16216 / 42.786 |

These are first-to-last **whole-case host diagnostic deltas**, including subsequent warmup, resets, primes and replay. First snapshots already contain activation/prewarm work; complete first/last numeric maps and prewarm counters are preserved in metrics. The 3,098 one-row calls per rank are a different scope from 3,096 scheduled outputs. Prefill cache hits, readiness/inflight, used/prefetched/read/wait and decode hit/ring-hit/miss counters retain their original separate semantics; they are not an invented disjoint hit/miss decomposition. Rank 1 Engram is unavailable because it is not the owner, rather than measured zero.

I/O busy is the union of engine-active read intervals; bulk-busy is an overlapping streamed/prewarm subset. Both can overlap host forward/prefill work and stall counters. They cannot be added as disjoint wall time or labeled exclusive GPU time. Byte counters describe logical Expert reads, not physical SSD bandwidth. Diagnostics clean close precedes Expert/Engram teardown, so the counters describe observed work through close, not exhaustive retirement of outstanding prefetch. C’s lower aggregate reads coexist with more decode misses and longer one-row host work; retention saved prefill work without establishing isolated I/O acceleration.

## Finite operating and closure observations

| Case / rank | Max °C | Min MemAvailable GiB | Min SM MHz | Controller samples / span seconds | Full observed seconds |
| --- | --- | --- | --- | --- | --- |
| A / 0 | 71 | 13.433 | 2398 | 268 / 701.850 | 709.913 |
| A / 1 | 75 | 13.229 | 2398 | 268 / 701.854 | 711.283 |
| B / 0 | 71 | 13.423 | 2398 | 275 / 725.010 | 732.882 |
| B / 1 | 72 | 13.186 | 2398 | 275 / 725.014 | 734.233 |
| C / 0 | 65 | 9.196 | 2398 | 246 / 643.230 | 651.158 |
| C / 1 | 70 | 8.862 | 2405 | 246 / 643.231 | 652.555 |

All sampled temperatures stayed below 85°C and MemAvailable above 8 GiB. Both physical links on each rank remained up; boot identities and thermal counters stayed unchanged, with no active thermal slowdown or OOM. Rank 0 thermal counters remained 0 µs; rank 1’s pre-existing software thermal counter remained 235,324 µs, with hardware counter 0 µs. Expert I/O failures were zero on both ranks. The controller included idle/load and startup readiness observations; initial pre-readiness health unavailability is not counted as a workload health failure. All workload health samples and measured phase before/after health checks were healthy. Samples and extrema have different scopes, with baseline and closure included in extrema.

Capture and collection were complete; each case had normal exact work, clean both-rank diagnostics closure, exact owned native shutdown and frontend stop. No inline performance observer was used, and native capture was collected after stop. These receipts support availability only for the completed finite windows. They do not establish a long-run SLA or real automatic failover.

## Methods, ancestry and remaining gates

Two preparation defects remain part of the record. First, the generated collector payload had an indentation defect; the static body was dedented and both exact emitted rank payloads were compiled and checked through fake transport. Second, the initial validator confused the historical accepted expert-cache cap with eight-bank published allocation. Root’s first full-admission attempt failed with `original accepted profile/path/cache differs` **before staging, service start or any model case**. That failed receipt is preserved. The correction reconciled caps 4,141/4,188 with recorded Rule H ceilings and actual eight-bank slots 3,654/3,705, without changing the profiles, budgets or gates. The corrected manifest and fresh Root approval preceded execution.

Preparation evidence consists of the original 26-test CPU suite plus focused four-test checks for each correction. Those focused checks are not a fresh full-suite or GPU test count. Reporting used local arithmetic, raw-to-receipt reconciliation, immutable hash and sanitization checks only; it did not execute admission/acceptance, the runtime suite or model workloads.

The original four-bank reference PASS and eight-bank reference **FAIL** remain immutable. The latter rejected first-terminal interleave for heterogeneous requests. A separately approved offline `heterogeneous-reference-v1` reanalysis of that same existing run passed observed-sharing checks for 34 lifecycles/3,916 generated outputs and 17 shared four/eight-bank signatures. It neither reran the model nor erased the FAIL, and supplies no absolute latency, bounded-fairness or parallel-GPU proof. The metrics bind both original reference hashes and reanalysis ancestry. Actual cache-policy cases have their own VALID receipts.

The measured model combines the official base `deepseek-ai/DeepSeek-V4.1-Flash` at revision `dba1be0a40aa45a94ad051997016db3960a90277` with the patch repository `drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed` at revision `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`. The native-publication identity is the shared overlay manifest’s sorted compact JSON SHA256 `bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`; the accepted composite serving revision remains `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc+native.bca328eac32b1c4f946258b1eb1b6c61ed19893b7af3e3b05954c65527c9b643`. This measured overlay is not an official-model quality result. Public deployment examples continue to use the official model. **Filled ablated 1M and multiple filled 1M quality, natural real-client overlap/quality, long stability, and independent OSS deployment remain OPEN.** This retained-baseline decision does not complete the broader objective or justify a runtime/operator/default change.

Public data uses an explicit allowlist: logical labels, counts/fingerprints, relative timing, numerical counters/operating observations and source/model/receipt hashes. Private bodies, response text/token sequences, credentials, machine addresses, process/container/boot/message/request identities and private absolute paths are excluded.

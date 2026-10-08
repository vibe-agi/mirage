# Native NVFP4 prefill batching: bounded synthetic measurements, 2026-10-08

Batching reduced the synthetic M1025 route/expert/partial median wall time from 121.480970 to 2.865591 ms on Head and from 121.828742 to 2.810435 ms on Worker (42.39× and 43.35×). Both hosts passed exact-byte native correctness and the affected legacy gates after the packed-W2 alignment fix. M1 Head wall time regressed by 1.30%; its repeats and every other measurement are retained below. Scoped independent re-review approved the fix and this report, including validation of all 91 retained evidence-file digests and all measured timing rows.

This measures one resident owned expert with precomputed routing, distinct BF16 rows and differing positive non-unit route weights. The shared expert uses zero legacy MXFP4 weights. No SSD input, TP2 collective or model execution occurs. The result establishes a bounded component effect; whole-model performance, token throughput, filled-capacity operation and long stability remain unmeasured.

Baseline source is `f8a1a0ad4c2ace704452f7cb499100f1d2f947c6`; corrected source is `8d34457de76396ecd2483ba03608464813b757fb`. Rejected intermediate source `262b51c5a5f415722f60c237c1ad875a1e5107fe` is retained with both-host failed receipts. [Machine-readable metrics](2026-10-08-v41-nvfp4-prefill-batching.metrics.json) contain every measured and priming sample, complete fixture hashes, source/build identities, exact commands, guard results, stdout/stderr, raw telemetry and a SHA256 manifest of 91 retained evidence files.

Each of M1/16/128/256/512/1025 has one fixed priming operation followed by three measured repetitions. Every before/after fixture and expected-output hash matches across phases and hosts. All 72 measured and 24 priming samples passed with zero mismatches and actual output hash equal to the admitted reference hash. No measured repetition was removed. Medians and ratios below exclude only the explicitly marked priming run; the metrics preserve its timings and status.

The wall timer covers `route_with` → `expert` → `partial` followed by device synchronization, including submitted side-stream shared completion. Caller-stream CUDA events delimit the same calls through caller-stream partial completion and include host publication/launch gaps and stream waits. These are separate completion scopes, so event elapsed time is not isolated kernel time. Allocation, scalar reference, D2H copies, comparison, hashing and finish are outside both timers. Each operation starts after synchronization and finishes/drains before reuse.

**Synchronized wall results (ms).** Repeat order is the retained measured order 0, 1, 2. Speedup is baseline median / corrected median. Head is `spark-2a59`; Worker is `spark-33bb`.

| Host | Rows | Baseline repeats | Corrected repeats | Baseline median | Corrected median | Ratio |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Head | 1 | 0.342640, 0.232048, 0.236864 | 0.357874, 0.239938, 0.231890 | 0.236864 | 0.239938 | 0.99× |
| Head | 16 | 2.203422, 2.187071, 2.202783 | 0.274610, 0.260978, 0.265378 | 2.202783 | 0.265378 | 8.30× |
| Head | 128 | 15.679785, 15.685128, 15.682233 | 0.500676, 0.515060, 0.508821 | 15.682233 | 0.508821 | 30.82× |
| Head | 256 | 33.893648, 40.101965, 33.034321 | 0.745302, 0.757222, 0.758070 | 33.893648 | 0.757222 | 44.76× |
| Head | 512 | 62.881299, 61.905956, 62.301235 | 1.207370, 1.308906, 1.909279 | 62.301235 | 1.308906 | 47.60× |
| Head | 1025 | 121.480970, 129.015159, 120.508554 | 2.881816, 2.844839, 2.865591 | 121.480970 | 2.865591 | 42.39× |
| Worker | 1 | 0.341979, 0.238999, 0.235064 | 0.345673, 0.236704, 0.238048 | 0.238999 | 0.238048 | 1.00× |
| Worker | 16 | 2.076513, 1.962830, 1.968686 | 0.283821, 0.280941, 0.276493 | 1.968686 | 0.280941 | 7.01× |
| Worker | 128 | 16.278530, 16.294386, 17.190719 | 0.508621, 0.503454, 0.502174 | 16.294386 | 0.503454 | 32.37× |
| Worker | 256 | 30.457378, 39.616818, 30.382272 | 0.756269, 0.768429, 0.762156 | 30.457378 | 0.762156 | 39.96× |
| Worker | 512 | 63.153081, 63.134041, 63.130745 | 1.207391, 1.356437, 1.826341 | 63.134041 | 1.356437 | 46.54× |
| Worker | 1025 | 121.828742, 130.227390, 121.762916 | 2.797956, 2.848257, 2.810435 | 121.828742 | 2.810435 | 43.35× |

**Caller-stream event results (ms).** All three before/after repetitions use the event scope described above.

| Host | Rows | Baseline repeats | Corrected repeats | Baseline median | Corrected median | Ratio |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Head | 1 | 0.256288, 0.162880, 0.161248 | 0.279904, 0.160128, 0.160704 | 0.162880 | 0.160704 | 1.01× |
| Head | 16 | 2.148224, 2.130176, 2.141600 | 0.215552, 0.196544, 0.208320 | 2.141600 | 0.208320 | 10.28× |
| Head | 128 | 15.585376, 15.588288, 15.584032 | 0.400160, 0.413088, 0.411392 | 15.585376 | 0.411392 | 37.88× |
| Head | 256 | 33.888577, 40.097889, 33.025791 | 0.740704, 0.752096, 0.753408 | 33.888577 | 0.752096 | 45.06× |
| Head | 512 | 62.875774, 61.891422, 62.294273 | 1.199232, 1.301632, 1.740320 | 62.294273 | 1.301632 | 47.86× |
| Head | 1025 | 121.475937, 129.010300, 120.503967 | 2.877024, 2.840096, 2.860416 | 121.475937 | 2.860416 | 42.47× |
| Worker | 1 | 0.258496, 0.174464, 0.162912 | 0.263680, 0.158976, 0.162336 | 0.174464 | 0.162336 | 1.07× |
| Worker | 16 | 2.016000, 1.902016, 1.910144 | 0.216960, 0.210016, 0.209568 | 1.910144 | 0.210016 | 9.10× |
| Worker | 128 | 16.181313, 16.191711, 17.088160 | 0.405344, 0.399808, 0.400864 | 16.191711 | 0.400864 | 40.39× |
| Worker | 256 | 30.447744, 39.607487, 30.374369 | 0.748352, 0.760928, 0.752768 | 30.447744 | 0.752768 | 40.45× |
| Worker | 512 | 63.142689, 63.123074, 63.119648 | 1.199616, 1.342272, 1.808128 | 63.123074 | 1.342272 | 47.03× |
| Worker | 1025 | 121.820000, 130.218567, 121.754173 | 2.793376, 2.843744, 2.806048 | 121.820000 | 2.806048 | 43.41× |

M1 wall median changed by +1.30% on Head and −0.40% on Worker; three repeats do not establish a useful M1 improvement. The first measured M1 repetition is visibly slower in both baseline and candidate despite the fixed priming operation. Corrected M512 wall repeats span 1.207370–1.909279 ms on Head and 1.207391–1.826341 ms on Worker. That spread remains in the table and metrics. Large-row gains are measured for this fixture without attributing them to individual W1/W2/SwiGLU kernels, which were not timed separately.

**Identical fixtures and storage.** Hidden width is 5120, intermediate width 2304, owner/expert is 0, output ring and wave target are 1024 pairs, and small-path setting is 1. The expert payload FNV-1a64 hash is `23ba61daa1eae4f6` for every case. Inputs are individually distinct; route weights are individually distinct and non-unit; the W2 second half contributes. Hashes below are byte-identity diagnostics, with separate SHA256 source/build/raw receipt identities in the metrics.

| Rows | Workspace bytes, both phases | Input hash | Route IDs hash | Route weights hash | Reference/output hash |
| ---: | ---: | --- | --- | --- | --- |
| 1 | 38496256 | `95e757b9c3ca6775` | `4b86238c25e7cd01` | `34baee1b02637c09` | `4e87bebfd5c46325` |
| 16 | 39198464 | `502584714d7973c2` | `88cf9824ce73e525` | `101c6b9eda5cfa97` | `d71d31544d2b4b25` |
| 128 | 44446976 | `7e78be9e1b02e63c` | `2b7ff9f1c2003325` | `92f8628fa0578bb7` | `02b8a2653ce28325` |
| 256 | 50446592 | `bec8d4473ffc4877` | `e2619b0d62de4325` | `1a22ecabf1d59357` | `04e0de922a3f5b25` |
| 512 | 62445824 | `e11f1c604699f8b1` | `42a303afcd9a6325` | `79b1c131b0f08bec` | `362a0ec60efc4b25` |
| 1025 | 86493184 | `0069bad29399d133` | `dd50092658084d01` | `c285b5507cb33a3a` | `797f7b4cc4f81b25` |

The native dispatcher now consumes each expert’s contiguous pair/row/weight slices in batches bounded by 512 rows and the contiguous output-ring remainder. It applies each route weight in weighted SwiGLU before W2 quantization and preserves canonical FP32 expert combine. Gate/up/hidden/scratch storage, package layout, scales and completion/admission fences are unchanged; no request-path weight copy, repacking or allocation was added. Workspace bytes above are identical before/after for each workload.

The rejected intermediate exposed a physical format constraint: the 6,635,528-byte packed projection span is 8 modulo 16, making W2 weight/block-scale pointers end in `008`. The M>16 TMA collective could not initialize its descriptors, and both default GPU gates aborted with exit −6 and no guard stop before benchmark or legacy execution. This failed candidate supplies no timing result. The corrected source uses the admitted native MMA atom in independent ≤16-row tiles when weight or scale base lacks 16-byte alignment, using actual batch row coordinates for activation scales and output. Aligned large W1/W3 retain the collective; M≤16 retains its prior atom behavior and ascending K64 arithmetic.

**Actual gates and build identities.** Controller runs used CUDA 13.0, GB10 SM121/SM121a native code, CUTLASS `0b55a2f691d69981583568fd9eb69687b1f0de8a`, and the `mirage-build-env:20260914` image tag. The exact Docker mount/command arrays are preserved in the metrics; no image digest is claimed. Builds were incremental in the isolated `prefill-batch-gate` copies.

```sh
cmake --build /workspace/build --target mirage_deepseek_v41_nvfp4_ffn_test mirage_deepseek_v41_prefill_ffn_test mirage_deepseek_v41_fp4_gemv_test -j4
/workspace/build/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_ffn_test
/workspace/build/backends/deepseek_v41_ffn/mirage_deepseek_v41_nvfp4_ffn_test --benchmark-prefill
/workspace/build/backends/deepseek_v41_ffn/mirage_deepseek_v41_fp4_gemv_test
/workspace/build/backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_ffn_test
```

The native/default test includes complete scalar/reference owner-partial comparisons, weighted primitive/odd-width checks, M16/17/512/513/1025 routing, both expert arrival orders, two 513-pair experts whose second slice splits 511+2 at the ring, repeated reuse and NaN/Inf rejection. Explicit projection tests compare aligned, weight-only +8, scale-only +8 and both +8 views at M1/16/17/128/512, with distinct rows/scales, reversed gathers, repeated execution and poisoning checks. Assertions remain enabled. The legacy script invokes FP4 GEMV then unmodified default 2K prefill; it does not pass a smaller unsupported row count.

| Corrected check | Head | Worker |
| --- | --- | --- |
| Build, native default, six-case benchmark | PASS | PASS |
| Legacy FP4 GEMV + default 2K prefill | PASS; 977,356,007 prefill values, 0 mismatches | PASS; 977,356,007 prefill values, 0 mismatches |
| Native default guard elapsed, seconds | 0.539170 | 1.080370 |
| Whole benchmark guard elapsed, seconds | 1.137662 | 1.135616 |
| Legacy guard elapsed, seconds | 11.557601 | 12.093786 |
| Max sampled temperature, all corrected gates | 56 C | 59 C |
| Observed SM clock, all corrected gates | 2398–2405 MHz | 2405 MHz |
| Minimum reported available memory, all corrected gates | 119,572,246,528 bytes | 118,773,620,736 bytes |
| HW/SW thermal status samples | Not Active | Not Active |
| Guard stop / child remains running | None / no | None / no |

Each GPU gate had a 60-second controller guard with an outer 90-second timeout. Gate elapsed seconds include executable setup/teardown and guard overhead; they are not prefill latency metrics. Baseline maximum sampled temperature was 50/52 C with SM 2405 MHz. Corrected benchmark-only samples were 50–51/52–53 C with SM 2405 MHz; the 56/59 C maxima and Head 2398 MHz observation occur in the combined corrected checks including legacy. Raw telemetry is retained with unavailable values represented as unavailable, not converted into zero counters.

The corrected native test executable is byte-identical across these two inherited build trees: SHA256 `5313609093017f8eec355f81497dd2d36c41680275edf4b4e2be2f204f2c2681`. Corrected native and prefill static libraries also match across hosts. Baseline native executables and incremental legacy executables differ; all hashes are retained. This observation does not establish byte-identical full release artifacts or a reproducible release build.

Raw build receipt SHA256 values identify the before, rejected and corrected runs. The metrics contain each exact receipt plus a digest/byte-length manifest for every retained raw file, including test stdout/stderr, identity/result JSON, launch commands and telemetry.

| Host | Baseline build receipt SHA256 | Rejected build receipt SHA256 | Corrected build receipt SHA256 |
| --- | --- | --- | --- |
| Head | `7f40b96394ddc6b872378508c8c464e4d567c558d8d6dc03ba0c82c97fde7ba1` | `e0b0c0e5c5ae4d8e329a94e886441b20685b8eaf8d4471c4c8e72cf2c92bcdd8` | `b2f893203c4e9ad8e851795b4a69d17a68cbb5919d0f9ae9aedb6bba1e812d0d` |
| Worker | `6f4b7e9847b64b2150c6eae5e656147a0caac1183557abb606e57c85d4dd6d3d` | `747663cde003653628a86ba216a9f93de0446cf9e79546753937699c2da70860` | `ea676be004949586c447716f439bd51ddeda97193ebb93717ad0e66879f5c625` |

These bounded checks establish exact bytes for the admitted scalar/reference fixtures and preserve the failed TMA result as part of the audit trail. They provide no scheduled/TP2/full-model execution evidence, model quality or integration promotion, SSD pipeline measurement, eight-way throughput, long soak or stability qualification. Task 9 whole-model comparison and release provenance remain separate. Services were not started for this work.

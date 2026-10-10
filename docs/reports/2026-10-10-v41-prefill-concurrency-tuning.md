# NVFP4 prefill and concurrent decode tuning

Follow-up: 2026-10-10 UTC. Real NVIDIA NVFP4 plus the drowzeys overlay on the same two DGX Sparks. This extends the [earlier performance report](2026-10-09-v41-nvfp4-performance.md); it is an exploratory screen, not release qualification or an MXFP4 comparison. [Raw requests, timings, CUDA controls, builds and final snapshots](data/2026-10-10-v41-prefill-concurrency-tuning.json) retain both useful and unsuccessful experiments.

## Retained setting and result

The current diagnostic service uses adaptive scheduling with **idle quantum32768 and explicit contended quantum8192**. This keeps the large idle exchange while allowing an existing decode to progress between smaller prefill exchanges. Four independent1M histories, active4, joint width4, RoCE, device resident weights, prefill overlap, W2 staging and the existing temperature/memory/lease guards remain enabled. Native small-M operand prefetch and scalar owner batching remain off; NCCL retains its original channel cap16.

Endpoint: `http://spark-2a59:18971`, bound to `0.0.0.0:18971`. Generation: `62bdf7582e7ff5c8d26c14721ea43154d6cd865f7d586cbdc4547a2692f0a8ad`. Frontend source: `bf160e04a7fe9ac81405fe5ff7c66d0b3ea441c4`. Both frontend binaries have SHA256 `90293117ab49a32ea0caacd2a567f42f71a6d8d7dd6ff080ef8aa0c996e20773`.

- Warm isolated decode: **11.53 /11.67tok/s**; no demonstrated decode speedup this round.
- Idle8197-input prefill: **1001 /1021tok/s** with zero history reuse.
- Idle16380-input prefill: **1320tok/s in one uncached sample**,12.405s frontend prefill. A separate cached sample is reported below.
- Four128-output requests: **9.94 /10.57 aggregate output tok/s**, including prefill, with all eight responses matching the previous joint configuration.
- The mixed16K request and streaming decode completed in28.827s. Maximum inter-text-chunk gap was8.379s, compared with12.040s in the prior fixed32768 screen; the16K request itself became slower,12.821→17.423s. This is a configurable responsiveness/throughput tradeoff, not a universal speedup.

## Mixed workload exposes the cost of tiny chunks

Every mixed run starts the same greedy128-output hash-table answer. After eight text chunks, a second request supplies the same16380-input source-code fixture and requests`READY` (two output tokens). All five long requests reused zero history tokens and all five decode texts match. Timing comes from monotonic client observations; gaps are between text chunks, not a claim that arbitrary SSE events are tokens. Each stream had128 text chunks and reported128 output tokens.

| Policy | 16K request wall time | Final decode completion from run start | Maximum text gap | Median text gap | Gaps over3s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed32768, prior service | 12.821s | 25.105s | 12.040s | 0.0888s | 1 |
| Adaptive idle32768, estimator256–1024 | 238.403s | 244.353s | 4.206s | 3.3729s | 64 |
| Fixed8192 | 17.415s | 28.886s | 8.464s | 0.0886s | 2 |
| Fixed8192, NCCL channel cap1 | 17.645s | 28.922s | 8.584s | 0.0866s | 2 |
| **Adaptive idle32768, explicit contended8192** | **17.423s** | **28.827s** | **8.379s** | **0.0874s** | **2** |

The small estimator-driven chunks failed the performance screen despite producing correct outputs. A smaller maximum gap concealed almost continuous stalling and an approximately19-fold increase in long-request time. Repeated layer/expert passes are costly for this offloaded model; splitting into tiny chunks does not amortize them well. The explicit8192 option avoids that behavior without changing the default estimator for existing configurations.

Relative to the fixed32768 sample, the retained setting shortens the maximum gap by30.4%, while increasing the long-request duration by35.9% and combined completion time by14.8%. These are single sequential screens. The prior fixed32768 run followed more prefill priming; subsequent fresh generations ran three isolated decode samples before the mixed request. Expert-cache warmth therefore differs. This does not establish statistical latency bounds, p95, or a universal optimum. An idle exchange already in flight remains nonpreemptible; an arrival can still wait for it to finish.

## Idle throughput, cache reuse and business checks

After the mixed case, two8197-input requests had zero history reuse, taking8.187/8.025s frontend prefill. The first16380-input request then reused16379 history tokens and finished in0.276s client wall time. **That cached result is not pure prefill throughput.** The next16380-input request reused no history, taking12.405s prefill and12.596s client time. All four returned`READY`.

These observations confirm that the idle large-exchange path remains effective. They are not a matched claim that scheduling increased the earlier747–882/1180–1270tok/s rates: the fixture order and expert-cache warmth differ. The uncached16K result has sample sizeone.

Three isolated22-input/128-output requests took19.392/11.844/11.715s client time, with server decode7.26/11.53/11.67tok/s. The first was relatively cold. All12 isolated outputs in this continuation, spanning the four new generations, have the same serialized content SHA256 as the prior39 samples: `fa8375913f256ed3dffa7a87fe15a3248bc40ac1cb6971c92a72e1b41ee1181d`.

Four simultaneous short English, JSON, Python and Chinese requests completed in12.001s, with all five semantic checks passing. The real tool call`add(17,25)` returned42; its two client turns took9.272/4.218s. These are direct HTTP workflows, not the deferred six real Claude Code sessions.

The two four-request128-output repetitions took51.510/48.424s, yielding9.940/10.573 aggregate output tok/s. Every response generated128 tokens, and all eight content hashes match the prior joint/W2-on screen. Each repetition used128 width4 joint calls for512 rows. The first reused zero history tokens; the second reused23 across the four requests. The previous service measured10.00/10.79 aggregate tok/s: this round does not show an aggregate throughput improvement.

## Decode experiments that were not retained

An opt-in two-register-bundle operand prefetch loads the next valid K64 slice before consuming the current slice, preserving ascending accumulation order, scales and BF16 output. Both the initial loop and unroll4 variant passed the full fixture on each host with the flag off and on. The actual three-expert placement control used identical59,731,968-byte source data, separate off/on/on/off processes, two warmups and six samples per placement/cache condition. Each of the four complete20,480-byte FP32 outputs was identical per host; both hosts and both variants shared SHA256 `aa37a5eb79e152ab7f450b6f9f5925a01690d802000d9055d71ac8038b6720c7`.

| Variant | Head mapped cold off/on mean | Worker mapped cold off/on mean |
| --- | --- | --- |
| Initial register prefetch | 0.829487 /0.828963ms | 0.830685 /0.833321ms |
| Unroll4 register prefetch | 0.827458 /0.828360ms | 0.827150 /0.827987ms |

Neither variant provided a timing benefit. The flag remains off and no whole-model flag-on speedup is claimed. Test binary full hashes differ across hosts for unroll4; equality above describes actual output bytes, not byte-identical builds.

A separate whole-model control changed only NCCL's maximum channel count from16 to1 while retaining Simple/IB and fixed8192. Both-host process environment and NET/IB logs confirm the requested setting. Warm decode11.56/11.62tok/s versus11.44/11.44 in the preceding control falls within the range of the other short screens, and mixed completion did not improve. The original channel cap16 is retained. GDR was disabled in the observed logs; this experiment does not establish its hardware capability or test a GDR change.

## Public configuration and validation

The resident frontend accepts the following explicit settings:

```sh
export MIRAGE_CURSOR_PREFILL_SCHEDULING=adaptive
export MIRAGE_CURSOR_QUANTUM=32768
export MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM=8192
export MIRAGE_CURSOR_PREFILL_DUTY_PERCENT=100
```

These are **server settings**, not Claude Code client variables. For public NV diagnostic manifests, set`scheduling.prefill_mode="adaptive"`, `quantum=32768`, `duty_percent=100` and optional`contended_quantum=8192`. See [deployment instructions](../operations/v41-nvfp4.md) and [cursor configuration](../operations/v41-cursor-serving.md). The override must be a positive integer no greater than the validated quantum. Fixed/serial mode rejects it. Health exposes`adaptive_prefill.fixed_contended_tokens`; deployment verifies the actual value. With the override, the displayed estimator`target_ms=1500` is inactive and is not a latency guarantee. Omitting the override preserves existing behavior; candidate qualification manifests remain unchanged.

Validation:204 deployment tests passed locally. On **each Spark**, pinned offline Rust tests passed184 library tests and6 binary tests, with one ignored test in each suite; release builds succeeded and frontend hashes match. Both-host CUDA correctness/placement controls passed. Independent task reviews and combined source review found no blockers. An initial staging helper failed before compiler execution because the inherited source export lacked a Python path; parent creation was corrected and the failed staging directories retained. This was not a model crash or a Rust test failure.

Final current-generation health records24 requests,24 completed,0 failed and0 desynchronizations. Final idle snapshots were52C/54C, SM2405MHz on both hosts, hardware thermal slowdown inactive and counters0; available memory was14.35/12.52GB. Boot identities remained unchanged. These are final snapshots and a short request screen, not load maxima or a stability soak. Four allocated1M histories are confirmed; filled1M, actual eight-bank GPU behavior, long soaks, complete business/calibration qualification and clean-checkout release reproduction remain outside this screen.

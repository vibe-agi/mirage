# NVFP4 performance work on two DGX Sparks

Date: 2026-10-09 UTC. These are short, exploratory measurements of the real NVIDIA NVFP4 model plus the drowzeys overlay. They are not a comparison against the previous MXFP4 model or a production qualification.

## Result

This report preserves the first performance screen. The [2026-10-10 follow-up](2026-10-10-v41-prefill-concurrency-tuning.md) identifies the current service, mixed-load tradeoff and subsequent decode experiments.

**Setting at the end of this screen:** real NVIDIA NVFP4 plus drowzeys, four1M histories, joint width4, RoCE, device resident weights, prefill overlap and aligned W2 staging. Fixed prefill duty100/quantum32768 is retained for this throughput experiment; long exchanges can delay arriving concurrent work. Endpoint`http://spark-2a59:18971`, listening on`0.0.0.0:18971`; generation`45d9f2dc051530a55cf8799597a4307792054730d9cceefadbe01380530829f6`.

**Rates in this screen:** 16,380-input-token prefill **1,180–1,270tok/s**, 8,197-input-token prefill **747–882tok/s**, isolated warm decode **11.52–11.59tok/s**, and four128-output requests **10.00–10.79 aggregate output tok/s** including prefill. The eight concurrent samples and functional/tool checks all completed, with observed outputs matching the preceding joint build. Decode still needs improvement; NVFP4 has not been proven faster than the old MXFP4 target.

With the same 22-input-token prompt and 128 generated tokens, warmed isolated decode increased from **8.80–9.03 to 11.58–11.64 tok/s**. The mean of the two warm samples increased 30.2%; whole-request client time fell from 15.54 to 11.80 seconds on average. The relatively cold first sample improved from 6.22 to 7.27 tok/s. Cold and warm samples are reported separately.

The useful changes were RoCE transport for TP2 collectives, device placement of resident weights, adaptive prefill scheduling and overlapping expert reads with prefill computation. A new batched scalar owner path passed the GPU correctness fixtures but slowed the complete model by about 3%; it remains off. Trying a different NCCL protocol selection also produced no material gain.

The service retains four independent histories, each with 1,048,576-position capacity, and active admission four. The actual test histories are short. Full 1M fills and long soaks remain deferred as requested.

## Controlled isolated samples

Each row below used the same model/overlay, four history banks, additional 8 GiB host reserve, greedy sampling, thinking disabled and exactly 128 generated tokens. No history tokens were reused by these isolated decode samples. The first request in each fresh generation had a relatively cold expert cache; the next two repeated the same request. These are a small sequential screen, not an interleaved statistical trial.

| Configuration | First decode tok/s | Warm decode tok/s, two samples | Warm 22-token prefill, ms |
| --- | ---: | --- | --- |
| Socket transport, mapped resident, owner timer off | 6.22 | 8.80 / 9.03 | 1166 / 1187 |
| Socket transport, mapped resident, owner timer on | 6.04 | 8.52 / 8.40 | 1186 / 1186 |
| RoCE, mapped resident, timer on | 6.74 | 10.14 / 10.21 | 1115 / 1113 |
| RoCE, device resident, timer on | 7.27 | 11.66 / 11.50 | 1074 / 1092 |
| Same, allow LL alongside Simple | 7.27 | 11.68 / 11.46 | 1072 / 1065 |
| RoCE/device, adaptive prefill, timer on | 7.13 | 11.52 / 11.54 | 1075 / 1074 |
| Same, batched scalar owner on | 7.21 | 11.17 / 11.14 | 1066 / 1076 |
| RoCE/device/adaptive, prefill overlap, timer on | 7.23 | 11.52 / 11.46 | 754 / 758 |
| **Retained scalar configuration, timer off** | **7.27** | **11.58 / 11.64** | **784 / 773** |

All 39 isolated 128-token responses across this table and the subsequent joint/chunk/W2 controls have the same serialized content SHA256: `fa8375913f256ed3dffa7a87fe15a3248bc40ac1cb6971c92a72e1b41ee1181d`. This establishes observed token-output consistency for these requests; it does not substitute for full numerical goldens or quality evaluation.

Owner timing uses CUDA events and is explicitly opt-in. Comparisons attributing gains to transport/device placement used the same timer setting. The overall 30.2% comparison uses timer-off measurements at both ends.

## Prefill

A real source-code request tokenizes to 1295 input tokens, asks for `READY`, and generates two tokens under a four-token cap. Reported prefill includes frontend scheduling wait.

| Configuration | First prefill | Repeated prefill |
| --- | ---: | ---: |
| RoCE/device, fixed duty50, timer on | 7.707 s | 13.861 s |
| RoCE/device, adaptive, timer on | 7.610 s | 7.130 s |
| Same, batched scalar owner on | 7.594 s | 7.342 s |
| RoCE/device/adaptive/overlap, timer on | 6.541 s | 6.340 s |
| Retained scalar configuration, timer off | 6.631 s | 6.365 s |

Fixed duty scheduling inserted avoidable idle time on the repeated request despite no competing decode work. The existing adaptive policy removed that wait. Prefill overlap then reduced the matched timer-on first/repeated prefill by about 14%/11%. This is a 1295-token result, not an extrapolation to 1M.

Rank counters observed roughly 56–59 GB of expert reads per host for this prefill workload and approximately 4.5–5.3 seconds of acquisition wait before overlap. Host acquisition wait can overlap queued GPU work; subtracting all of it from request time would overstate the achievable gain.

## Larger real-code prefill and historical comparison

The user recalled prefill above1000tok/s. The [2026-10-01 V4.1 record](../plans/deepseek-v41-agent-design.md#45-measured-status-2026-10-01-real-tp2-head-gpu-clock-fixed) indeed reports1066prefilltok/s for14880inputs on the then128K service. It separately reports17.6sTTFT and10.6–13.8serverdecodetok/s; these scopes should not be mixed. Historical all-hit decode profiles and other versions are not matched baselines for the current four1M NVFP4 target.

To check larger inputs directly, four requests used a frozen corpus from this repository's deployment, guard and scheduler source, requested`READY` and generatedtwo tokens each. Actual inputs were8197 and16380tokens, with no reused history. The adaptive4K screen followed the earlier request sequence. A fresh fixed-duty100/quantum32768 generation tested the same corpus immediately after startup; expert warmth therefore differs, although repeated samples support the same direction.

| Input tokens | Adaptive4K prefill, first/repeat | Rate, first/repeat | Fixed100/quantum32768 prefill, first/repeat | Rate, first/repeat |
| ---: | --- | --- | --- | --- |
| 8197 | 13.911 /13.594s | 589 /603tok/s | 12.049 /11.493s | 680 /713tok/s |
| 16380 | 26.495 /26.143s | 618 /627tok/s | 18.071 /17.857s | 906 /917tok/s |

Larger native exchanges reduce repeated layer/expert passes. On the repeated16K sample, per-rank logical expert prefill bytes fell from237/225GB to79.7/80.0GB and native prefill calls fromfour toone. Attention still subchunks inside that exchange. This is a real improvement in the diagnostic configuration, but a large nonpreemptible exchange can delay a new concurrent decode/cancel request. It has not yet replaced adaptive scheduling as the recommended concurrent setting.

Packed W2 alignment was the next concrete compute cost: the6,635,528-byte projection span puts W2 at8mod16, sending all batch sizes through the16-row fallback. Optional W2 staging now copies that projection into already-dead gate/up scratch after SwiGLU, on the same stream, then invokes the existing aligned large-M CUTLASS kernel. Weights/scales, total workspace and package format remain unchanged. The switch defaults off; it was on in the service measured here.

Both hosts built final source`6dd7808` and passed the default exactness fixture, including mapped write-combined expert sources, small-row fallback, repeated ring reuse and nonfinite rejection. A six-size synthetic one-expert benchmark includes copying in its timing. M512 median wall time changed1.237→0.983ms on Head and1.203→0.994ms on Worker; this component result is separate from the complete model below.

Fresh generations then ran the **same new binaries**, same large-chunk settings and same fixed workload order, changing only`MIRAGE_V41_NVFP4_STAGE_W2` from0 to1. Every prefill had zero history reuse and produced the same two-token response. The two runs per size are descriptive samples; no statistical confidence or mixed-long-request latency qualification is claimed.

| Actual input tokens | W2 off prefill, first/repeat | W2 on prefill, first/repeat | W2 on rate, first/repeat |
| ---: | --- | --- | --- |
| 8197 | 11.837 /11.446s | 10.979 /9.294s | 747 /882tok/s |
| 16380 | 18.204 /17.731s | 13.883 /12.901s | 1180 /1270tok/s |

At16K, staging reduced prefill by23.7%/27.2% with copying included. Combined with larger exchanges, this workload improved from618–627 to1180–1270tok/s, approximately doubling throughput. The latest warm scalar decode remained11.52/11.59tok/s; small-M owner work is unchanged by this W2 optimization.

## Concurrent requests and tools

The optimized scalar generation completed four simultaneous English, JSON, Python and Chinese requests in 13.262 seconds, producing 31, 11, 16 and 20 tokens. They occupied four distinct slots; semantic checks passed. A real tool-use round trip called `add(17,25)`, accepted result42 and returned the correct final answer. Its two client turns took 9.221 and 4.299 seconds.

The fixed-output concurrency screen uses distinct hash-table, B+tree, event-loop and TCP prompts. Every request is greedy, thinking disabled and capped at128 generated tokens. All scalar requests generated the full128 tokens. The first two prompts supply the two-request case. Run order is isolated decode, prefill, short functional/tool workflow, four-request repetitions, then two-request repetitions.

| Scalar concurrent requests | Run | Generated tokens total | All-complete wall time | Aggregate output tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 512 | 57.154 s | 8.958 |
| 4 | 2 | 512 | 53.595 s | 9.553 |
| 2 | 1 | 256 | 26.174 s | 9.781 |
| 2 | 2 | 256 | 23.777 s | 10.767 |

These figures include prefill and scheduling. They must not be equated with the isolated decode-only rate. Expert-cache contents differ across prompts, and the scheduler reused partial prompt histories in some repeated requests; the raw data records that reuse. Four admitted requests do not imply four independent physical model lanes or higher aggregate throughput.

Joint decode was then enabled with width4 in both ranks and the frontend, using the same native binaries and following the same workload order. Its isolated warm decode remained11.57/11.50tok/s. Short functional and tool checks passed. All12 concurrent request pairs (two/four requests, two repetitions each) have identical response content across scalar and joint execution.

| Concurrent requests | Run | Scalar seconds | Joint seconds | Scalar aggregate tok/s | Joint aggregate tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 57.154 | 51.626 | 8.958 | 9.917 |
| 4 | 2 | 53.595 | 46.488 | 9.553 | 11.014 |
| 2 | 1 | 26.174 | 25.535 | 9.781 | 10.026 |
| 2 | 2 | 23.777 | 23.489 | 10.767 | 10.899 |

Four-request throughput improved10.7%/15.3% in this screen. The second scalar run reused47 prompt tokens while joint reused90, so its entire difference cannot be attributed to joint math. The first four-request run had zero history cache reuse in both modes. In the second joint run,128 width4 calls processed all512 generated rows; the first used130 joint calls/506 rows and6 scalar singleton rows. This proves real joint execution. Both two-request joint runs used128 width2 calls/256 rows; their small1.2–2.5% improvement is not a convincing throughput gain from these samples.

The screen retained joint width4: singleton requests automatically use scalar decode; ready concurrent requests can combine without waiting to fill a batch. This is a useful measured setting, not a universal optimal concurrency claim. Two concurrent requests finish sooner per request; four accommodate more simultaneous work with similar total output rate. That comparison used joint generation`bcea4ee74ad570f1c81e75ced2ce034860764fadb209ff9c415de352f9deb316`; the final generation for this screen is identified at the top of this report.

The latest W2-on/large-chunk service additionally completed four128-output requests in51.203/47.442s (10.00/10.79tok/s total). All eight responses match the preceding joint4 comparison. Its four short business requests completed in11.886s; tool turns took9.152/4.169s and returned42. This final check confirms short concurrent business operation after the prefill optimization; it does not measure mixed long-prefill fairness.

## Measured costs and unsuccessful attempts

- Warm isolated baseline decode had no expert-cache misses and no Engram reads/waits. This ruled out SSD prediction as the primary cause of that particular slow sample.
- Short-history scalar decode performs about84 TP2 collectives per output token. Moving from Socket to the actual NCCL NET/IB path on one200Gbps link improved matched timer-on warm decode by about20%. NIC traffic was only about15MB/s: collective latency, rather than link bandwidth saturation, matters here. GDR remains0.
- Moving the 6.47GB resident image into CUDA device memory improved matched timer-on warm decode by another14%. The source allocation was released, avoiding a permanent duplicate. Routed expert storage remains host-mapped.
- Warm NVFP4 routed-owner work measured about0.96ms per nonempty layer, approximately38ms across40 layers. A finite-result flag read cost about0.006ms/layer. Removing that small copy would not address the main owner cost.
- Batched owner submission reduced host enqueue time from about0.08 to0.025ms/layer, but GPU owner time stayed near0.96ms. The real-model result regressed, so the switch stays off.
- A separate actual-weight probe used three layer0 experts, 59,731,968 bytes, comparing host-mapped write-combined and device memory. With L2 explicitly evicted before timing, mean owner time changed from0.833 to0.678ms on Head and0.811 to0.714ms on Worker. All timed output bytes matched. Ingestion/device-copy cost is excluded; this suggests a useful memory-placement experiment, not a measured full-model speedup. No full-cache device copy was deployed.

## Identity, validation and stability limits

Weights are NVIDIA `nvidia/DeepSeek-V4.1-Flash-NVFP4` revision `3431dde3247c13b5957f682b1e3c6fcae2566079`. Overlay is drowzeys revision `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`, patch SHA256 `5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`. Quantization metadata and weights were not recalibrated or requantized for these tests.

Initial optimization measurements used Head ELF`d17869306fe1d23576d1b992a07a7100a93d787b282ea0e552157897cf25d354` and Worker`021d055139efc27122e32ba8efe701d02e8ebf2bb303788c94b5ecc6b38a05ba`. The final W2-off/on comparison and current service use Head`5d77f495a846915fff51d82cf9a9c417c95111a43dc780374f8292134e3d1e0a` and Worker`6ea3d0327b3653a764fab7ddf7029297b7a3aff5000f6f5dadc227289b13b4f0`. Complete ELF hashes differ. The new owner GPU fixtures passed on both hosts, and the actual expert-memory probe plus the default test passed on both hosts. Python deployment policy changes received focused tests and independent review.

Independent ownership leases, 85°C GPU threshold and 8GiB MemAvailable floor remained active. Running a CUDA build concurrently with the model triggered the memory guard on Worker; subsequent builds were done with the model stopped. A stale stop-record overwrite was diagnosed using exact old process/container identities, then experiments used a fresh owner namespace; original failure records remain. One optimized startup stopped with a generic controller error despite safe sampled telemetry; its exact cause is unresolved, and a repeat with the same configuration succeeded. These failures preclude claiming complete lifecycle stability.

No host reboot was observed during these performance runs. Temperature/clock snapshots and completed requests are not a long-duration stability certification. Filled1M, eight-bank GPU operation, six complete real Claude Code sessions, calibration/quality gates, reboot-persistent serving and clean-checkout public deployment reproduction remain incomplete. Existing Task8 work is preserved outside the deployed source.

## Evidence

- [Isolated request data](data/2026-10-09-v41-performance-samples.json): exact prompts, token counts, timings, configuration labels, output hashes and rank counter intervals. Counters are sampled cumulatively at roughly one-second intervals; some intervals include neighboring request tails.
- [Actual expert placement data](data/2026-10-09-v41-expert-placement.json): both hosts, payload identity, all measured placements and exactness results.
- [Concurrent and functional data](data/2026-10-09-v41-concurrency.json): every request, response hash, usage, server timing, actual joint width counters, health accounting and endpoint GPU snapshots.
- [W2 staging component data](data/2026-10-09-v41-w2-staging.json): full off/on repeats at all six sizes, output hashes, staged-copy counters and both-host telemetry.
- [First deployment report](2026-10-09-v41-nvfp4-first-model.md) records the earlier startup milestone and its failures.

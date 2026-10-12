# V4.1 NVFP4 generality and performance headroom — 2026-10-11

Scope: the deployed DeepSeek-V4.1-Flash-NVFP4 + drowzeys service on the two
Sparks (release `7a51420831d8`, source `dd6e5c0`). This is an assessment
with component measurements and one kernel prototype. It is not a
qualification, and it changes no deployed code. Raw data and benchmark
sources are in [data/2026-10-11-v41-owner-kernel](data/2026-10-11-v41-owner-kernel/).

## Generality

The engine core is model-independent. That covers the plugin ABI, the
PackageRuntime (expert arena, page table, faults and io_uring NVMe reads),
ModelRuntime/Plan, the session and cursor protocols, the TP2 replica/link,
the sampler, and the offline package formats and validator.

The served product is one model on one topology. The gaps, ranked by how
much each blocks a new model or new hardware:

1. **No generic serve composition.** `serve/v41_serve.cpp` is a hand-written
   DeepSeek-V4.1 `main`. It hardcodes hidden 5120, vocab, top-6, 384 experts,
   Engram, and 512K/1M plans. Qwen3 and GLM have backends but no serving path.
2. **DeepSeek-shaped serving internals.** These include the state store,
   layer-major prefill and the owner store. Three copies of the two-host
   ClusterStore exist.
3. **DeepSeek-only Rust frontend.** It has three compiled-in cards, a
   hand-ported chat encoding, DSML tools and V4.1 token constants. V4.1 NVFP4
   provenance is also hardcoded inside generic C++ (`session_backend_service.cpp`).
4. **GB10 hardware assumptions.** The NVFP4 kernels are sm_121a-only, the
   binary checks for 48 SMs, the arena is host-mapped unified memory, and it
   uses device 0 only.
5. **Fixed topology.** NCCL world is 2, with one GPU per host.

On the offline side, the generic adapter registry contains only GLM; the
production DeepSeek builds use one-off scripts. Context length (1M for NVFP4)
and quantization are code changes, not configuration. Compositions may only
replace `wo_b`.

API gaps:
- no stop sequences;
- `cache_control` is accepted but ignored (automatic prefix reuse instead);
- server tools are dropped;
- a queued request that waits longer than `MIRAGE_CURSOR_QUEUE_S` (5 s as
  deployed) fails with "queue deadline exceeded". It is not a retryable 429.

The deployed decode depends on NCCL over RoCE. The diagnostic operator injects
that outside the public `network_env` whitelist (`NCCL_NET=IB`, the HCA and the
RDMA mounts). The public `deploy.py` path uses sockets, which the 10-09 report
measured as about 20% slower decode. This is the plan's open item "integrate
diagnostic launch adjustments into public deployment commands".

## Measurements

| Quantity | Value | Source |
| --- | --- | --- |
| GPU streaming read, cudaMalloc | 230–255 GB/s | `read_bandwidth_bench.cu` |
| GPU streaming read, cudaHostAlloc Mapped+WriteCombined (arena mode) | 250–263 GB/s | same |
| GPU streaming read, cudaHostRegister / pageable ATS | ~165 GB/s | same |
| NVMe O_DIRECT, 1–16 readers | 9.6–10 GiB/s | `dd` on the expert pack |
| Warm decode, 22-token prompt, 128 tokens | 84.0 ms/token (11.9 tok/s) | `--generate`, both ranks |
| Cold decode (3,021 faults, 60 GB) | 139.5 ms/token | same |
| Owner path GPU time, CUDA events | 0.90 / 0.99 ms per layer, 2.88 / 3.21 routes | `MIRAGE_V41_NVFP4_PROFILE=1`, rank 0 / rank 1 |
| Owner effective bandwidth | ~64 GB/s, i.e. ~38–40 ms/token on the slower rank | derived |
| Live decode misses (one 22K session) | 9.1% miss rate, ~213 MB/token/rank, ~24 ms/token stall | production counters |
| Live prefill | 11.1 of 35.0 s stalled on SSD; I/O ≈ compute ≈ 23–24 s | production counters |

The `--generate` runs used the production containers, packages and
environment, with these differences: resident states 0, arena 4,198 slots
instead of 4,094, and no page-cache drop. The warm result matches the
production report to within 2 ms.

Estimated, not profiled (an nsys timeline was not permitted in this session):
- the rest of each step is ~45 ms, against an estimated ~22 ms
  bandwidth floor for ~5.4 GB of dense reads per token per rank;
- the overall bandwidth floor is ~32 ms/token.

## Owner kernel prototype

`small_mma` (the M≤16 NVFP4 projection) keeps very little in flight. It uses
72 CTAs × 128 threads issuing 4-byte loads, and launches each expert's
projections serially. The prototype keeps the arithmetic byte-identical: the
same `SM120_16x8x64_TN_VS` atom and operands, the same ascending K64 order and
the same epilogue. It changes only how the operands arrive:

- Each CTA's four warps take the same 8-column tile from each of the four
  32-column scale groups. The block-scale words for every K step are then one
  fully used 128-B span.
- Weights, weight scales, the valid A rows and the A scales are staged in
  K1024 chunks (16 steps, 2 stages) with `cp.async.ca`.
- Gate+up of all of a layer's experts go in one launch, and their W2 in a
  second.

`cp.async.cg` on write-combined mapped memory was the hidden limiter in this
pattern. The weight-only copy rate rose from 143 GB/s with `.cg` to 264 GB/s
with `.ca`. Load-only and no-MMA diagnostics showed that neither the MMA chain
nor the A loads were the limit. The MMA's dependent latency is ~29 cycles,
and one can issue every 4 cycles per SM.

Results use 24 distinct experts (478 MB, larger than L2) in arena-like
write-combined memory, with packed W2 at its real 8-mod-16 offset:

| Variant, one 3-expert layer (59.7 MB) | Time | Throughput |
| --- | ---: | ---: |
| Production `small_mma`, 9 launches | 0.686 ms | 87 GB/s |
| Prototype kernel, same 9-launch structure | 0.324 ms | 184 GB/s |
| Prototype kernel, 2 batched launches | 0.275 ms | 217 GB/s |

Exactness: 288 of 288 cases (rows 1/2/4/16 × 24 experts × W1/W3/W2) produce
byte-identical BF16 output to `small_mma`. The repository's projection test
already pins every row count from 1 to 512 to the M=1 bytes, so the prototype
stays inside the existing numerics contract.

Projected decode impact (estimate): the projections drop from ~0.69 to
~0.28 ms per layer on the slower rank, which saves ~16 ms of the 84 ms token.
That gives ~68 ms, ~14.7 tok/s (+24%). Fusing the remaining owner ops
(quantize, SwiGLU, accumulate, memsets, finite check) and removing the
per-layer finite-flag sync could add more. None of this has been measured in
the full model.

## Next steps, in order

1. Integrate the prototype as the body of the existing batched M1 owner path,
   `nvfp4_owner_batch_m1`, behind `MIRAGE_V41_NVFP4_BATCHED_OWNER`, plus the
   joint M=2..4 path. Pass the existing FFN/projection tests on both hosts, then
   do a same-target whole-model comparison against `fa8375913f25…`.
2. Fuse the remaining owner ops and replace the per-layer finite-flag sync with
   a per-step sticky flag.
3. Reduce real-session expert misses with lookahead prefetch or eviction
   policy. They cost ~24 ms/token at 22K context.
4. Dense path: an nsys timeline first, then cut host drains and launches, and
   decide whether to de-replicate the shared expert and Engram `wkv`. That
   changes reduction order.
5. Prefill: perfect SSD/compute overlap is worth at most ~31%. Each full
   expert pass is ~71 GB/rank, so a 22K prompt cannot drop below ~7 s with the
   current arena.

## Deployed result (commit `6c1c84b`)

The grouped kernel replaced the default `small_mma` launch, with
`MIRAGE_V41_NVFP4_GROUPED_MMA=0` as the legacy escape hatch. It was built on
both Sparks from `git archive` of `6c1c84b`, reusing the `dd6e5c0` build trees:
- serve binaries: rank 0 `4b967f38c3b0…`, rank 1 `f0211b920732…`;
- frontend unchanged (`bcabadd509cb…`).

Checks:
- `mirage_deepseek_v41_nvfp4_ffn_test` passed on both GPUs.
- The production `nvfp4_project` API gave 168/168 output hashes identical to
  the legacy path.
- In the full model, `--generate`'s generated tokens and proof hash equal the
  `dd6e5c0` baseline.

Running generation: `5aa368df0d82…`, release `c1c23e059c20…`. It was started
with `latest-6c1c84bc407e-operator.py start`; that operator also pins the
rebuilt FFN test binary.

Same harness, same 22-token prompt, 128 tokens:

| `--generate`, both ranks | Before (`dd6e5c0`) | After (`6c1c84b`) |
| --- | ---: | ---: |
| Warm decode median | 84.0 ms/token | 64.1 ms/token |
| Cold decode median | 139.5 ms/token | 120.6 ms/token |
| Owner GPU per layer, rank 0 / 1 | 0.898 / 0.987 ms | 0.545 / 0.591 ms |

The HTTP service uses the reports' workloads. "Before" is the 10-09/10-10
reports' numbers for the same configuration:

| Workload | Before | After |
| --- | ---: | ---: |
| 22-token prompt, 128 tokens, warm decode | 11.53–11.67 tok/s | 14.95 / 15.14 tok/s |
| Same, client time | 11.7–11.8 s | 9.26 / 9.14 s |
| Same, first (cold) request | 7.26–7.27 tok/s | 8.54 tok/s |
| 16K uncached prefill (16,393 / 16,397 tokens) | 1,180–1,320 tok/s | 1,282 / 1,330 tok/s |
| Four concurrent 128-token requests, aggregate | 9.94–10.79 tok/s | 12.15 / 12.18 tok/s |

Prefill is unchanged, as expected: more than 16 rows use the CUTLASS path. The
remaining decode items in the next-steps list above still apply.

## Step 2: batched M1 owner on the grouped kernel (commit `0dc60a4`)

`nvfp4_owner_batch_m1` now runs its gate/up and W2 projections through the
grouped body. The operator sets `MIRAGE_V41_NVFP4_BATCHED_OWNER=1`; the
earlier default was 0.

Correctness:
- A 3-route owner layer takes 0.314 ms, versus 0.395 ms per-route and
  0.751 ms legacy.
- FP32 partials match the per-route path byte-for-byte (58/58 cases, 1–6
  routes; `batched_owner_check.cu`).
- The FFN gate passed on both GPUs.
- `--generate` tokens and proof hash are unchanged from `dd6e5c0`.

Running generation: `cafc8e9f1cf6…`, release `897f588076fe…`.

| Measurement | `dd6e5c0` | `6c1c84b` | `0dc60a4` |
| --- | ---: | ---: | ---: |
| `--generate` warm decode median | 84.0 ms | 64.1 ms | 58.5 ms |
| Owner GPU per layer, slower rank | 0.987 ms | 0.591 ms | 0.487 ms |
| HTTP warm decode, 22-token prompt, 128 tokens | 11.53–11.67 tok/s | 14.95 / 15.14 tok/s | 15.98 / 16.32 tok/s |
| HTTP 16K uncached prefill | 1,180–1,320 tok/s | 1,282 / 1,330 tok/s | 1,327 / 1,370 tok/s |
| HTTP four concurrent 128-token requests | 9.94–10.79 tok/s | 12.15 / 12.18 tok/s | 12.15 / 12.38 tok/s |

Joint decode (2–4 rows) still runs its experts one at a time through the
gathered projections. Batching it the same way is the next owner-path step.
The per-layer finite-flag sync is retained: deferring it would let a
nonfinite layer feed later layers or a sampled token before detection.

## Step 3: measurement round and NCCL setting

Diagnostics added, all opt-in and off by default:
- `MIRAGE_RUNTIME_STEP_TIMING=1|2`: per-step host phases; level 2 adds per-node drains.
- `MIRAGE_V41_COLLECTIVE_TIMING=1`: GPU and host time of the decode routed FP32 and `wo_b` BF16 all-reduces.
- Production runs `0dc60a4` without them.

Warm step attribution (`--generate`, ~58–62 ms):

| Phase | Time |
| --- | --- |
| Routed dispatch (owner work and its sync) | 19–21 ms |
| Waits at drains | 37–38 ms |
| Host enqueue | 2.5–5 ms |

Collectives:
- The `wo_b` BF16 all-reduce costs 0.023–0.031 ms per layer, so NCCL latency over RoCE is ~25–30 µs.
- The routed FP32 all-reduce costs 0.26–0.45 ms per layer of GPU time, but its host call takes 5 µs.
- That time is the wait for the slower rank. Each layer's six routed experts split unevenly between the two owner ranks, so every layer runs at the slower rank's owner time. The measured waits imply ~0.5 ms mean imbalance, i.e. ~0.25 ms per layer and ~10 ms per token.
- With the shared-expert fork disabled the routed wait was unchanged (0.34–0.38 ms). Contention with the shared expert is not the cause.

Rejected or neutral, all with identical generated tokens:

| Change | Result |
| --- | --- |
| Lookahead expert prefetch (`MIRAGE_V41_LOOKAHEAD`, owned K3) | Cold decode 111 → 94–98 ms, but warm +1.5–4 ms. HTTP warm 15.8–16.0 vs 16.3 tok/s; long-context decode inconclusive. Kept off. |
| Joint decode width 0 vs 4 | Four-request aggregate unchanged (11.5–12.2 vs 11.8–12.9 tok/s). Expert bytes per token, not row batching, bound concurrency. |
| Pinning ranks to the Cortex-X925 cores | No gain. |
| `NCCL_NET_GDR_LEVEL=SYS` + `NCCL_DMABUF_ENABLE=1` | GPU Direct RDMA stays disabled on this HCA. |

Adopted: `NCCL_PROTO=^LL128`, `NCCL_MAX_NCHANNELS=2`. Each arm is one fresh generation with four warm samples:

| NCCL setting | Warm decode, mean | Samples (tok/s) |
| --- | ---: | --- |
| Baseline | 16.31 tok/s | 16.15 / 16.10 / 16.59 / 16.40 |
| LL only | 16.38 tok/s | — |
| LL + 1 channel | 16.50 tok/s | — |
| LL + 2 channels | 16.75 tok/s | 16.80 / 16.69 / 16.84 / 16.65 |

The production generation with LL + 2 channels measured 16.45–16.92 tok/s warm decode, 1,295–1,380 tok/s for a 16K prefill and 11.9–12.3 tok/s for four concurrent requests.

Operations note:
- A stop whose Worker confirmation missed the guard's fixed 130 s window left generation `cafc8e9f1cf6` permanently `stop_unconfirmed` on the Worker. The container was verified absent and no process remained.
- The guard then refused any new generation in that state root ("previous generation is not confirmed stopped"), and the deadline only resets after a reboot.
- Generations since then use a fresh state root, `first-model-perf-owners-v3`. The unconfirmed records are kept intact in `-v2`.

## Remaining levers (each needs a decision)

1. **Tensor-parallel experts instead of expert-owner split (largest).** Split every routed expert's intermediate dimension across both ranks, as Mia's EP=1 does.
   - Gains: it removes the ~10 ms/token imbalance wait, and each cache miss would be served by both SSDs in parallel at half size.
   - Costs: both 152 GB expert packs need rebuilding in a new layout, and decode and prefill kernels need changes.
   - Numerics: it changes the FP32 summation order of W2, so outputs stop being bit-identical to the current contract.
2. **Speculative decoding.** Mia's 4-node numbers rely on DSpark (6-token verify window).
   - Mirage's prompt-lookup design measured P0 at 53 vs 50 ms per drafted token.
   - With only ~53% of experts resident per rank, a 6-row verify touches up to 36 experts per layer, mostly paged.
   - Worth an investigation, not an assumption.
3. **Dense path (~20 ms above floor).** Step 4's `nsys` timeline puts dense GEMVs at ~21 ms/token, bandwidth-bound; the shared expert (step 5) was the replicated part of it.

## Step 4: sticky non-finite check (commit `e75d5aa`, deployed as `2f9d092`)

An `nsys` pass (production seccomp kept) showed a host sync after every layer's owner projection. It existed only to check that the routed partial was finite.
- The finite kernel now writes a sticky device flag without a sync.
- `OwnerStore::complete_step` reads and clears the flag once per step, so a non-finite partial still fails the step.
- `MIRAGE_V41_NVFP4_SYNC_FINITE=1` restores the per-layer sync.
- Output bytes are unchanged: the A/B token hash and proof matched the baseline.

Harness warm decode improved from ~57 to 49.3 ms/token.

`2f9d092` also adds an opt-in high-priority session stream (`MIRAGE_RUNTIME_STREAM_PRIORITY=1`). Its gain measured negligible, so it is off in production.

Production HTTP measurements on generation `d468979a1a8c`:

| Case | Result |
|---|---|
| Warm decode (22-token prompt, 128 tokens) | 18.61–18.66 tok/s (first, cold request 9.6) |
| 16K prefill | 1,313–1,363 tok/s |
| 16K prompt then 128 tokens decode | 12.6 tok/s |
| Four concurrent requests, aggregate | 12.1–12.6 tok/s |

Remaining timeline at 51 ms/token under `nsys`:
- Dense GEMVs: ~21 ms, bandwidth-bound.
- Owner projections: 11.7 ms.
- NCCL waits: 5.7 ms, from expert-owner imbalance.
- Idle: 7.3 ms, mostly the shared expert's side stream sharing bandwidth, plus about 55 µs/layer on the router-to-owner host path.

The next bit-exact lever is shared-expert N-split de-replication across ranks, estimated at about 3 ms/token.

## Step 5: TP2 column-split shared expert (commits `3ca0403`, `a0d5bcd`, `601c46c`, `76c5cbd`)

Before this step, each rank read the whole FP8 shared expert, ~35 MB per layer, on a side stream. That stream competed with the routed owner for bandwidth.

With `MIRAGE_V41_SHARED_SPLIT=1`, a one-token shared expert is split by output column:
- Rank r computes gate/up columns `[1152 r, 1152 r + 1152)`, then SwiGLU and the per-32 act quant of that half.
- A side communicator gathers the FP8 activations and their scales.
- Rank r then computes down columns `[2560 r, 2560 r + 2560)`, followed by a gather of the BF16 output.

Why the bits are unchanged:
- Every output column runs the same twin arithmetic as the full launch (`fp8_gemv_m1.cu` computes each column independently), and act quant works per 32-column block.
- No weights are repacked: the halves are pointer offsets into the resident operands.
- The FP8 GEMV gate also launches the two halves against the cubin: zero mismatches over 12 cases per shape, including NaN, Inf and subnormal outputs.
- The 2-rank `--generate` A/B reproduces the baseline token hash and proof (`581e94e6`, `18225371663695156899`).

Prefill and joint decode (tokens > 1) keep the replicated node.

Two deployment fixes were needed:
- **Container `/dev/shm` is now 256 MB.** Each NCCL communicator keeps a ~34 MB proxy pool there, so Docker's 64 MB default fits only one.
  - The second communicator failed with ENOSPC ("unhandled system error").
  - `ncclCommSplit` with `splitShare` still allocates its own pool, so it did not help.
- **Lease renewals tolerate a transient failure (`601c46c`, `76c5cbd`).** A supervisor restart failed once: rank 0's renew call overran its 4 s timeout while the rank placed its device copy.
  - The controller loop did not catch that renewal's error (`controller-failure.json`: `TimeoutExpired`), so it unwound and stopped the starting generation. The later renew errors only followed that stop.
  - The controller now gives up only after a rank's renewals have failed for half the 30 s lease. The operator's heartbeat thread retries the same way.
  - The guard accepts any strictly newer authenticated sequence within 16 steps, so retries after a lost renewal don't desynchronize.
  - The renew timeout is 8 s.
  - With the final operator, a stop without the pause file recovered unattended in 92–103 s.

| Measurement | Before (sticky flag) | After |
|---|---|---|
| `--generate` warm decode | 49.30–49.38 ms/token | 45.13–45.25 ms/token |
| `--generate` cold decode | 104–110 ms/token | 100–101 ms/token |
| HTTP warm decode (22-token prompt, 128 tokens) | 18.6 tok/s | 20.3 tok/s |
| HTTP 16K prompt then 128 tokens | 12.6 tok/s | 13.0–16.9 tok/s |
| HTTP 16K prefill | 1,313–1,363 tok/s | 1,310–1,371 tok/s |
| HTTP four concurrent, aggregate | 12.1–12.6 tok/s | 11.8–12.3 tok/s |

Over the day, warm decode went from 11.6 to 20.3 tok/s, with outputs bit-identical throughout.

## Step 6: routed-expert column split (colsplit2, deployed 2026-10-12)

Design: `docs/superpowers/plans/2026-10-12-v41-expert-column-split.md`; branch `claude/v41-colsplit`, deployed from `7f43478`.

Both ranks now compute every routed expert:
- Rank r computes W1/W3 rows `[1152 r, +1152)` and W2 rows `[2560 r, +2560)` of a half-block (9,957,376 B).
- An in-place all-gather of the BF16 SwiGLU halves runs before the unchanged W2 quantization.
- The routed sum is `__fadd_rn(A, B)`: A over experts < 192 and B over the rest, each in today's order, so it equals the EP2 `y0 + y1`.

The packages are literal byte cuts of the verified EP2 blocks:
- An independent verifier re-derived all 15,360 blocks per rank: `verified: true` on both ranks.
- The arenas keep EP2's bytes and its 50.8% coverage (rank 0: 7,803 + 384 slots, 81.52 GB).

Gates:
- **GPU decode:** byte-identical to the EP2 owner path for 0..6 routes per subset and NaN/Inf/subnormal/overflow inputs, through both the kernels and the plugin entry.
- **GPU prefill:** byte-identical to EP2 `y0 + y1` and `finish()` for rows 1..4096, joint rows, skips, any arrival order, with and without `STAGE_W2`.
- **Two-rank `--generate` A/B** (same binary, EP2 stages against colsplit2 stages, two interleaved rounds): token hash `581e94e6` and proof `18225371663695156899` identical.

| `--generate` (22-token prompt, 128 tokens) | EP2 | colsplit2 |
|---|---|---|
| Cold decode (expert misses) | 102.0 / 100.4 ms/token | 85.4 / 87.9 ms/token (-15%) |
| Warm decode | 44.63 / 44.66 ms/token | 43.2 / 41.7 ms/token (-3..-7%) |

HTTP benchmark, each generation fresh after dropping the page cache:

| Case | EP2 | colsplit2 |
|---|---|---|
| First (cold) request decode | 9.86 tok/s | 11.88 tok/s (+20%) |
| Warm decode | 20.50-20.58 tok/s | 21.77-21.96 tok/s (+6%) |
| 16K prefill | 1,305-1,390 tok/s | 1,238-1,315 tok/s (-5%) |
| Decode after a fresh 16K prompt, four runs | 12.9 / 17.0 / 17.6 / 15.3 (mean 15.7) | 15.0 / 15.5 / 19.0 / 20.2 (mean 17.4, +11%) |
| Four concurrent, aggregate | 11.9 tok/s | 12.0 tok/s |

Expert-store counters over that benchmark:
- **Decode stall per rank is unchanged:** EP2 14.8 / 13.7 s over 6.6 K / 6.4 K misses; colsplit2 16.0 / 13.9 s over 12.8 K / 12.4 K half-misses.
- **Each half-miss costs ~56%** of a full miss (1.25 vs 2.24 ms).
- **The gain is overlap:** both ranks now stall on the same misses at the same time, instead of one rank stalling while the other waits at the routed collective.
- **So it is largest for sparse misses,** as in real sessions (0.17 misses per rank and layer), and smallest right after a long prefill, where misses are dense on both ranks anyway.

Prefill stall is also unchanged (16.8 vs 17.6 / 14.4 s). The initial hypothesis
attributed the -5% prefill to the per-wave all-gather of BF16 halves (~38 MB per
wave and rank). The [matched prefill profiles](2026-10-12-v41-prefill-profile.md)
show additional quantization/clearing/launch work and replacement of the old
routed all-reduce, so all-gather time alone does not explain the regression.
The earlier communication proposals remain unmeasured candidates:
- overlap wave w's gather with wave w+1's W1/W3 on the side communicator;
- or gather the quantized halves (FP4 + scales, -72% bytes; the W2 error flag must then be OR-ed across ranks).

Operational findings (fixed or documented):
- **Page cache at startup.** A large page cache (15-31 GB after builds) made every start fail with `telemetry_stale`: pinning the 81 GB arena stalled NVML past the guard's 2 s query and 5 s grace.
  - The guard now uses a 20 s grace and a 5 s query (`7f43478`).
  - Drop the cache (`/data/mirage/dropcache.sh`) before starts that follow big copies.
- **Host reserve.** The colsplit2 recipe at first profiled without production's 8 GiB host reserve, so the arena grew ~8.6 GB and the guard stopped on `mem_available`. The recipe now passes `--host-reserve-gib` (default 8, `b0dca40`).

Further checks on the deployed colsplit2:
- **Prefill identity with real weights.** The `--generate` A/B feeds the prompt one token per step, so it never runs the batched V6 prefill. Greedy HTTP outputs were therefore compared directly: two fixed 16,411-token prompts (fresh prefills, `cache_read_input_tokens` 0, 128 output tokens each) and one short prompt are text-identical between EP2 and colsplit2.
- **Unattended recovery under the failure condition.** With the page cache filled to 112-114 GB on both hosts (an EP2 pack read through the cache after a stop), the supervisor restarted `llc2-7f43478ed55f-operator.py` unattended. It was healthy after 100 s; before the telemetry change, every start with 15-31 GB of cache failed.
- **Profiles rewritten in place.** The deployed stages' `activation.json`, `memory-budget.json` and `nvfp4-profile.json` were re-derived in place with the 8 GiB host reserve, through `prepare_nvfp4_profile` and both stage validators. The stages' `publication.json` (Head) and `destination-completion.json` (Worker) predate those three documents. The committed recipe now produces the same documents directly.

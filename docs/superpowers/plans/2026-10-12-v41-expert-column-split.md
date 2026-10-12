# V4.1 routed-expert column split (TP2, bit-exact)

Status: implemented and deployed as `7f43478`; same-build EP2/colsplit prefill
profiling completed on both Sparks with `ca84312`, 2026-10-12. The design below
records the original contract. See the
[deployment results](../../reports/2026-10-11-v41-performance-headroom.md) and
[prefill attribution](../../reports/2026-10-12-v41-prefill-profile.md).

## Goal

Today each TP2 rank owns 192 routed experts (EP2) and computes them whole. A cache miss is read by
one rank's SSD while the other rank waits at the routed all-reduce, and per-layer load imbalance
between the ranks costs a further ~3-5 ms/token.

In split mode, both ranks compute **every** routed expert, each rank its half of the output
columns:
- Each miss is read by both SSDs at once, at half size.
- The routed work is balanced by construction.

Live counters from real Claude CLI sessions (generation 220e4d83ca12) show:
- 5.5% of decode expert lookups miss;
- ~15 ms/token of SSD stall on each rank, which is ~25-30 ms/token on the critical path.

Expected effect: real-session decode ~13 → ~16 tok/s, and warm decode 20.3 → ~22 tok/s.

The output bits must be identical to today's EP2 result.

## Bit-exact contract

Today, for a token with routes sorted by (expert id, ordinal):
- rank r's partial is `P_r = ((+0 + o_1) + o_2) + ...`, using `__fadd_rn`, over the routes whose expert is in
  `[192 r, 192 r + 192)`. Each `o_e` is the BF16 W2 output of expert e (route weight already applied in SwiGLU,
  before W2 quantization), widened to FP32.
- The routed output is `fl(P_0 + P_1)`, the NCCL two-rank FP32 sum, which is commutative.

Split mode, on rank r, for output columns `C_r = [2560 r, 2560 r + 2560)`:
- `A` = the same sequential sum over routes with expert < 192;
- `B` = the same sum over routes with expert >= 192;
- `y = __fadd_rn(A, B)`.

The halves are all-gathered. Empty sums are +0, exactly as today's memset.

Each `o_e(c)` is unchanged, for these reasons:
- W1/W3 rows `[1152 r, +1152)` are 9 tiles of 128 and W2 rows `[2560 r, +2560)` are 20 tiles, so every column keeps
  its position inside its 128-column tile (same CTA, warp and lane mapping), and K order is unchanged. There is no
  split-K and there are no atomics.
- The hidden-input quantization is per 16 elements with the static per-projection `input_scale`, computed on the
  full replicated hidden row, so its error flags are identical on both ranks.
- SwiGLU and the route weight are elementwise.
- The **BF16 activation halves are gathered before W2 quantization**, so both ranks quantize the full 2304-element
  row exactly as today. This keeps the codes, the scales and the W2 error flag, which forces NaN on all W2 columns,
  identical on both ranks.

Finite check: today each rank checks its own `P_r` before the reduce. Split mode checks `A` and `B` on the local
half, which keeps the acceptance identical: an `A + B` overflow passes, as today.

## Data: split expert package (repacked)

- Kernel id `deepseek_v41.nvfp4_routed_expert.colsplit2.v1`; the quantization id is unchanged.
- Layout id `mirage.nvfp4.cutlass.sm121.colsplit2.v1`, the half-shaped version of today's layout:
  - Per projection, a span of **3,317,768 B**:
    - weight `[N_h, K/2]` row-major at +0 (2,949,120 B);
    - block scale (same swizzle formula, N_h rows) at +2,949,120 (368,640 B);
    - `weight_scale_2` at +3,317,760;
    - `input_scale` at +3,317,764.
  - Projections w1, w2, w3 at block offsets 0, 3,317,768 and 6,635,536. The payload is 9,953,304 B, the slot
    **9,957,376 B** (2431 × 4096), with 4,072 B of zero padding.
  - W1/W3 have `N_h = 1152`, `K = 5120`; W2 has `N_h = 2560`, `K = 2304`.
  - Every view's alignment mod 16 equals today's (W1/W3 0, W2 8), so the kernels' copy widths are unchanged.
- Rank r's half is a contiguous sub-range of today's tensors:
  - weight rows `[N_h r, N_h r + N_h)`;
  - permuted-scale tiles `[9 r, +9)` for W1/W3 and `[20 r, +20)` for W2. Each 128-row tile is one contiguous run of
    `(K/64)·512` B.
- Rank r's package holds all 384 experts × 40 layers = 15,360 blocks in (layer, expert) order, with owner `rank{r}`,
  half r of every expert, and pack size 152,945,295,360 B.
- It is built by the existing compiler with a column-half parameter. Its sources are row sub-ranges of the
  checkpoint tensors, so provenance and verification stay intact.
- The stream ring is 384 slots, because the widest layer has 384 blocks. Arena slots come from Rule H with the new
  slot size (about twice today's count, for the same bytes). Queue depth is slots + 384.

## Runtime

### Collectives
- A new hook, `all_gather_group_fp32(opaque, void* const* outputs, const size_t* counts, size_t n, stream)`, runs
  in-place all-gathers (`send = out + rank·count`) as one NCCL group on the **main** communicator, since it sits on
  the routed critical path, in stream order with the other main-communicator ops.
- `SpmdCollective`, `LoopbackCollective` and `ActivationInput` get this hook.

### Serve (`OwnerStore`)
Split mode is selected by the expert package kernel id. In split mode:
- It owns all 384 experts and acquires every demanded expert.
- The plugin gets all routes, plus the rank.
- It replaces the routed `all_reduce_fp32` with an in-place `all_gather_fp32` of the 2560-float halves. With
  tokens > 1 the halves are interleaved per token, so it either runs one gather per token or stages the halves
  rank-major and permutes them.
- Lookahead `owns()` covers all experts (lookahead is off in production).

### Plugin decode, one token, batched owner path
- Views use the colsplit layout.
- `batch_grouped<true>` runs on grid 36 (1152/32). Gate/up output goes to `route·2304 + 1152 r`.
- `batch_swiglu` runs over `[1152 r, +1152)`.
- A group of 6 in-place activation gathers follows: 576 floats each, at byte `1152·2·r` of the route's 2304-element
  BF16 row.
- `batch_quantize<false>` is **unchanged** and runs over full rows.
- `batch_grouped<false>` runs on grid 80. Down output goes to `route·5120 + 2560 r`.
- `batch_combine` runs over `C_r` with `A`/`B` split at `split`, the count of routes with expert < 192.
- The finite check runs on A and B.
- tokens > 1 (if any caller reaches it) is a per-token loop of the same procedure.

### Prefill and joint decode (V6 `launch_nv_wave`)
- `kOwned`: all 384 experts are local.
- **Deterministic waves.** Every wave now contains a collective, so both ranks must launch identical waves. Waves
  are consecutive runs of experts in ascending id, cut at `max_wave_pairs` from the routing counts, which are
  identical on both ranks. A wave launches once all of its experts have arrived on this rank.
- **Phase 1.** For every expert piece of the wave, W1/W3 run at N = 1152, followed by row-weighted SwiGLU into a
  rank-major staging buffer `S[r][pair][1152]`. One in-place all-gather follows, then a permute into full hidden
  rows.
- **Phase 2.** W2 runs at N = 2560 into the pair-output ring (local half).
- **Combine.** Per row, `y_A` sums experts < 192 and `y_B` sums experts >= 192, in ascending id. The final
  `y = y_A + y_B` covers the local half.
- **Finite check** on `y_A` and `y_B`.
- **Output.** The rank-major halves are all-gathered and permuted into `[rows][5120]`, replacing `all_reduce_fp32`.

## Gates
1. **GPU unit, decode.** From full blocks, build both half blocks. Run split M1 for r = 0 and r = 1 with a loopback
   gather, and compare to EP: `fl(P_0 + P_1)`, where `P_r` is today's owner path. It must be byte-identical for
   random data and edge cases (NaN/Inf/subnormal, error flags), for 0..6 routes per rank.
2. **GPU unit, prefill/joint.** The same comparison for rows 1..4096, and joint rows 2..8.
3. **Python.** The compiler's split halves (tiny synthetic checkpoint) and the package/stage/prepare path.
4. **End to end.**
   - The 2-rank `--generate` A/B must give token hash `581e94e6` and proof `18225371663695156899`.
   - A decode-heavy long-context A/B for speed.
   - An HTTP speed test.

## Rollout
1. Code and local checks only. No host builds, containers or I/O while the service is in use.
2. One maintenance window:
   - build both ranks;
   - run the GPU gates;
   - build both split packs on the Head (it holds the checkpoint and has 440 GB free) and copy rank 1's to the
     Worker (2.7 TB free);
   - stage and release;
   - run the A/B;
   - deploy;
   - run the speed tests.
   Estimate: 2-3 h of downtime.

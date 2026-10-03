# DeepSeek-V4-Flash-0731 prefill: FFN side (module M4)

Status 2026-09-29. Part of `deepseek-v4-0731-agent-serving.md` (module M4: Router, shared
Expert, routed MoE and FFN combine for M tokens). Code: `runtime/backends/deepseek_v4_ffn/src/
prefill_ffn.{hpp,cuh,cu}`; the four FFN seams of the chunked prefill (`PrefillChunkV1`) in
`router_plugin.cu`, `plugin.cpp` (`launch_tp_shard_rows`) and `shared_plugin.cpp` call it; gate
and benchmark `tests/prefill_ffn_test.cu` (CTest `mirage_deepseek_v4_prefill_ffn_test`, built
when `MIRAGE_V4_B12X_AOT_DIR` is set). The decode path, the generic runtime and ABI v1 are
unchanged; `PrefillChunkV1` gains one workspace field pair, the CMake change is one appended
block.

## 0. Adopted contract

**Contract R (decode-equivalent)**, lead decision 2026-09-29
(`deepseek-v4-0731-prefill-contract.md` §0, §2.4, §3): row i of any M-row prefill launch equals
the frozen M = 1 decode result (M-v1) bit for bit. For the FFN this is **option D** of the
history table (§8): a per-row exact twin of the frozen B12X W4A16 M = 1 routed arithmetic,
the Router in the cuBLAS M = 1 order, the shared Expert's TP halves as the decode runs them,
and the decode's two-step BF16 combine. The official-numerics M-row kernels of phase 1
(options A/C) were removed.

## 1. What M-v1 computes per token and rank

| step (decode node) | M-v1 (serving decode, TP2) | M-row twin |
| --- | --- | --- |
| Router logits (Router) | `router_plugin.cu`: `input_fp32`, cuBLAS SGEMM `T,N` m=256 n=1 k=4096 (PEDANTIC, 4 MiB workspace) = gemvx: lane t chains `fma` over k = t, t+32, …, halving tree, `fma(1,s,0)+0` | `router_logits_rows` |
| selection (Router) | `learned_route.cuh` (top-6 of sqrt(softplus)+bias, lower ID first, a missing ID −1 / weight 0, weights s/(sum+1e-20)·1.5) or `hash_route` (tid2eid, s/sum·1.5, trap on invalid input), sum ((s0+s4)+s2)+((s1+s5)+s3) | `select_learned` / `select_hash` |
| route check (routed) | `checked_routes`: IDs 0..255, distinct, finite weights, status word clean; else IDs 0..5, weight 0, status bit | `checked_routes` (status snapshot at launch) |
| routed Experts (routed) | frozen B12X 0.15.3 W4A16 fused MoE, M = 1 instance (grid 144, `moe_block_size` 8, direct top-k routes, tile 128 × 64, 4 warps, `e8m0_k32`, SiLU limit 10, fast math) on the rank's packed I = 1024 shard | `group_routes`, `routed_fc1`, `routed_activation`, `routed_fc2` (§2) |
| Top-K sum (routed) | `W4A16TopKSumKernel`: acc = 0, acc += fc2 of route 0..5, BF16; FP32 partials: `bf16_to_fp32` | `routed_sum` |
| shared Expert (shared) | `shared_plugin.cpp` TP2 branch: act_quant(x), fp8_gemm on [w1_r] and [w3_r] (or one [w1_r; w3_r]), glue SwiGLU, act_quant (1024), fp8_gemm on w2_r (K = 1024) | `act_quant_rows`, M3's `mirage_deepseek_v4_prefill_fp8_gemm`, `swiglu_quant_rows` |
| local combine (combine) | `ffn_add_shared_bf16`: bf16(float(routed_r) + float(shared_r)) | `add_shared_rows` (or fused into `routed_sum`) |
| TP reduce (combine) | `all_reduce_bf16` hook (NCCL BF16 sum): y = bf16(local_0 + local_1) | the same hook once over M rows |

Every step except the Router SGEMM and B12X is row-local in the frozen kernels (TileLang
act_quant / fp8_gemm take a runtime M and are row-invariant; the glue, check and combine kernels
are elementwise), so their M-row versions only need the same per-row arithmetic. A BF16 sum of
two values rounds once whatever the reduction's size or schedule, so one all-reduce of M rows
equals M one-row all-reduces.

## 2. The routed twin

### 2.1 The frozen per-element arithmetic

Read from b12x 0.15.3 `kernel.py` / `fp4.py` (sha `28872ab5…`, the admitted source) and the
frozen SASS. Per pair p = (token, route slot s), N tile j (128 columns), with W the packed
weights and x the pair's BF16 input row (fc1: the token's FFN input; fc2: its activated row):

* **Dequant** (`packed_dequant_e2m1x4_to_bfloat2x2`, `packed_dequant_e8m0x4_to_bfloat2x2`,
  `_scaled_dequant_b_fragment`): one packed int32 word is a lane's whole 16 (N) × 16 (K) MMA
  A fragment; E2M1 → BF16 · 2^-126 by bit moves, E8M0 byte b → BF16 2^(b−120) (b ≥ 248 → Inf,
  255 → NaN), `mul.bf16x2` of the two; A = {b0_0, b1_0, b0_1, b1_1}.
* **MMA**: `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`, A = weights (N rows), B = up to 8
  route rows (columns).
* **Stripes**: `_run_persistent_gemm` splits each (slot, N tile) over 144 CTAs into k-tile
  slices (64 K each); fc1 (N 2048, K 4096, 96 mn tiles): 43 k-tiles per CTA, 52 tiles with 2
  slices and 44 with 3; fc2 (N 4096, K 1024, 192 mn tiles): 22 per CTA, 70 tiles with 1 slice
  and 122 with 2. Inside a slice K warp 0 chains the k16 blocks 4kt+0, 4kt+1 and K warp 1 the
  blocks 4kt+2, 4kt+3 over ascending kt, each from +0 (W0, W1); the CTA fold is P = W0 + W1.
* **Split-K merge** (lock order = slice index): c = P0; c = P1 + c; c = P2 + c. For these
  shapes slice 0 is the last k range (reverse k order).
* **fc1 epilogue**: bf16_rn(c · RN(w13_global[e] · 2^119)) → fc1[p][2048] (gate | up).
* **Activation** (`_run_activation`, as the SASS executes it): g = min.NaN(gate, 10);
  u = max.NaN(min.NaN(up, 10), −10); e = ex2.approx.ftz(g · −log2 e); silu = g / (e + 1) (IEEE);
  out = bf16(bf16(silu) · bf16(u)) (F2FP pack, HMUL2.BF16).
* **fc2 epilogue**: y = bf16_rn(c); topk = cvt.rn.satfinite.bf16x2(w_p · RN(w2_global[e] ·
  2^119)); out = mul.bf16x2(y, topk) → fc2[p][4096].
* **Top-K sum**: bf16((((((0 + f0) + f1) + f2) + f3) + f4) + f5) in slot order.

### 2.2 Why a per-row twin is exact

An MMA output element depends only on its A row, its B column and its C input. B12X's M = 1
instance puts the token in one B column of an 8-row route block per slot; the twin puts many
pairs of one (Expert, slot) group into the 8 columns of up to four MMA column groups. Each pair
still sees the same A fragments (same words, same lane, same instructions), the same k16 chain
per K warp, the same slices of its (slot, N tile), the same fold and merge order and the same
epilogues — so its outputs are bit-identical to the M = 1 instance, independent of the other
rows. The slice table is a literal constexpr port of `_run_persistent_gemm` (grid 144, direct
routes: route block = slot) with compile-time coverage and histogram checks. The fixed PTX of
the frozen kernel (dequant, `mul.bf16x2`, `cvt.rn.satfinite.bf16x2`, `min/max.NaN`,
`ex2.approx.ftz`, `mul.rn.bf16`) is issued verbatim; FP32 adds/multiplies use `_rn` intrinsics
(no contraction). The gate (§5) confirms it on ≈ 200 M values, pairs in every MMA column.

### 2.3 Kernels

* `group_routes`: counts per (Expert, slot) group g = 6e + s (atomics), one-CTA scan to pair
  offsets and a tile list (≤ 32 pairs per tile, ascending g = Expert-major), atomic placement.
  The order inside a group only picks MMA columns and cannot change a bit.
* `routed_fc1` / `routed_fc2`: grid (N tiles, tiles); CTA = one tile × one 128-column N tile,
  B12X's own warp layout (4 warps: N warp w & 1 owns units 0-3 of its 64-column run, K warp
  w >> 1 its k16 blocks), for all of the tile's MMA column groups, so one dequantized fragment
  feeds up to four MMAs; 3-stage cp.async ring per 64-K step (packed weights 4 KB, scales
  256 B, pair rows 4 KB XOR-swizzled for `ldmatrix`); slices walked in merge order; at a slice
  end the K warps exchange half of their chains through the stage just consumed (K warp 0
  merges column groups 0-1, K warp 1 groups 2-3); BF16 staging and 16-byte row stores. The
  tile body is instantiated per column-group count (1-4), so a small group issues no MMA for
  absent columns. 168 registers, 25 KB shared, 3 CTAs per SM. Earlier layouts (8 warps of 2
  units, 16 warps per SM) issued ~17 instructions per HMMA and were issue-bound at ~45 % of the
  125 TFLOPS BF16 HMMA peak (measured on GB10); this one issues ~11.
* `routed_activation`: elementwise B12X SiLU·up, 8 columns per thread.
* `routed_sum`: Top-K sum into BF16 or FP32 rows, or fused with the local combine.

## 3. Router, shared half, combine

* `router_logits_rows`: 64 rows × 16 Experts per CTA, weight and row slices staged through a
  cp.async ring, lane t of a warp keeps the gemvx chain of k = t, t+32, … per (row, Expert),
  then the gemvx halving tree and `fma(1, s, 0) + 0`: equal to cuBLAS at M = 1.
* `select_learned` / `select_hash`: one block / warp per row, exactly what the decode Router
  writes, including learned_route's −1 for a missing ID and hash_route's trap on invalid input.
* `checked_routes`: the decode check per row against the status word's value at launch (decode
  checks each token against the word earlier tokens may have set; that only differs on a path
  that already failed the request).
* Shared half: `act_quant_rows` (or the caller's `ffn_fp8`/`ffn_scale`), M3's FP8 GEMM twin
  (the admitted `fp8_gemm` per row) for gate/up (ldc 2048) and down (K = 1024 on the TP2 w2
  plane), `swiglu_quant_rows` (glue SwiGLU + act_quant 1024). Rank offsets as
  `shared_plugin.cpp`.

## 4. Integration

### 4.1 The chunked-prefill seams (M3b wiring, `PrefillChunkV1`)

M3b stages a chunk in `PrefillChunkV1` and runs the FFN nodes of every layer once per chunk.
Their per-row loops of the M = 1 kernels are replaced by the M-row twins, keeping every
function signature (row r of each buffer = position `chunk.position + r`):

| seam | before | now |
| --- | --- | --- |
| `router_plugin.cu` launch, chunk branch | `route()` per row | `mirage_deepseek_v4_prefill_router_rows` → `chunk.route_ids / route_weights` |
| `plugin.cpp` `launch_tp_shard_rows` | `launch_tp_shard` (B12X M = 1) per row | `mirage_deepseek_v4_prefill_routed_rows` (checked routes vs the device status word, twin, Top-K sum → `chunk.routed`, BF16 or widened FP32) |
| `shared_plugin.cpp` shared node, chunk branch | `launch_shared` per row | TP2 layouts: `mirage_deepseek_v4_prefill_shared_rows` → `chunk.shared`, then the BF16 reduction of the rows unless deferred to the combine and the layer-0 trace of the last row; other layouts keep the row loop |
| `shared_plugin.cpp` combine node, chunk branch | `combine_row` (add + all-reduce) per row | BF16 partials: `mirage_deepseek_v4_prefill_combine_rows` → `chunk.branch` and one `all_reduce_bf16` of rows × 4096; FP32 partials keep the admitted add kernel per row |

Scratch: `PrefillChunkV1::ffn_workspace` / `ffn_workspace_bytes`, allocated by the harness
arena (`v4_prefill_chunk.hpp`) as `mirage_deepseek_v4_prefill_ffn_workspace(capacity)` (78 KB
per row: the BF16 pair buffers fc1/fc2 48 KB and activated 12 KB dominate). The seams run on
the node's stream without host synchronisation.

### 4.2 Layer entry and row entries (`src/prefill_ffn.hpp`, plain C)

```c
unsigned long long mirage_deepseek_v4_prefill_ffn_workspace(int rows);
cudaError_t mirage_deepseek_v4_prefill_ffn_prepare();            // once, outside capture
cudaError_t mirage_deepseek_v4_prefill_ffn(const MirageV4PrefillFfnV1*, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_router_rows(...);         // Router node, M rows
cudaError_t mirage_deepseek_v4_prefill_routed_rows(...);         // routed node, M rows
cudaError_t mirage_deepseek_v4_prefill_shared_rows(...);         // shared node (TP2), M rows
cudaError_t mirage_deepseek_v4_prefill_combine_rows(...);        // BF16 combine, M rows
```

`MirageV4PrefillFfnV1` runs one layer's FFN for M rows in one call: `ffn_input` (BF16 [M][4096],
M3's `ffn_input`), optional `ffn_fp8`/`ffn_scale`, `tokens` (hash layers), output `y`, the
Router operands, the rank's `MirageV4RoutedShardV1` (`PackedTpLayer`), the shared node's
operands with both rank planes and the rank (`MirageV4SharedHalfV1`), `status`, `workspace`,
and the TP hook `all_reduce_bf16` + `tp_opaque` (the decode hook type `MirageV4AllReduceBf16`,
called once in place with count = M × 4096; null = this rank's local partial). It fuses the
local combine into the Top-K sum (one pass less than the seams' node sequence, same bits).

## 5. Gate

`mirage_deepseek_v4_prefill_ffn_test` (CTest), all zero tolerance, per token against the frozen
decode artifacts: the routed twin against the frozen B12X M = 1 fused + Top-K sum AOT launched
per token as `launch_tp_shard` does (fc1, activated, fc2, sum; two random full packed shards
plus one with E8M0 edge bytes 0/1/2/64/100/127/140/200/247/248/254/255 and zero/tiny/huge
global scales; uniform, skewed and single-group routing with groups of 1 … 512 pairs; x with
zeros, huge/tiny values, Inf/NaN; route weights 0, subnormal, 1e30, negative), rows of M vs the
same tokens as a reversed 16-row launch; the shared half against the admitted act_quant /
fp8_gemm / glue / quant_swiglu_tp2 / shared_down_tp2 cubins at M = 1 (both ranks, both
layouts); Router rows against cuBLAS M = 1 and `learned_route` / `hash_route` (ties, NaN/−inf,
a missing ID); `checked_routes` rows against the decode kernel (bad IDs, duplicates, NaN/Inf
weights, clean and dirty status); every seam entry (router / routed BF16+FP32 / shared both
layouts / combine rows) against its one-token decode node per row; the layer entry per rank
against the per-token decode chain (cuBLAS Router, learned/hash route, checked routes, B12X,
shared cubins, `ffn_add_shared_bf16`) and three rows re-run at M = 1.

Result (Worker, 2026-09-29, final build): **0 mismatches in ≈ 240 M compared values per
round**; the final run (`--rounds=2`, the delivered build) compared ≈ 475 M values, including
every seam entry; ~10 s per round.

## 6. Performance

`--bench` (Worker, one rank, one layer, full-size random packed shard, Router-driven
routing ≈ uniform, page cache dropped, median of 3-5, ms; the TP2 all-reduce of y is not
included):

| M | Router | group | fc1 | SwiGLU | fc2 | shared | sum+combine | entry | µs / token-layer |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0.17 | 0.01 | 5.68 | 0.02 | 3.58 | 0.20 | 0.11 | 10.15 | 19.8 |
| 2048 | 0.59 | 0.02 | 7.07 | 0.34 | 4.66 | 0.67 | 0.56 | 14.06–14.17 | 6.9 |
| 8192 | 2.27 | 0.04 | 13.94 | 1.33 | 8.57 | 3.61 | 2.32 | 32.37–32.44 | 3.96 |
| 16384 | 4.53 | 0.06 | 24.93 | 2.65 | 15.43 | 8.62 | 4.64 | 60.62–60.80 | 3.71 |

FFN-only throughput of the two ranks (they run in parallel), 43 layers: ~1,170 tok/s at
M = 512, ~3,400 at 2048, ~5,900 at 8192, ~6,300 at 16384 (target ≥ ~4,500 at 8192, ≤ ~5 µs per
token-layer: met).
For reference, vLLM's whole-model prefill on the same pair: 1,598 tok/s at 2K, 2,166 at 8K.
The BF16 all-reduce of y adds 8 KB per token and layer (≈ 0.5 µs per token-layer at 15 GB/s if
not overlapped with the next layer's attention side).

Routed twin history at M = 8192 / 2048 (entry ms, same bench, interleaved runs): 8 warps × 2
units, 2 CTAs/SM: 37.1 / 19.5; the same with 3 CTAs/SM: 38.1 / 19.7 (issue-bound, see §2.3);
B12X's 4-warp layout: 33.4 / 16.9; plus per-group-count instances: 32.4 / 14.1 (adopted). A side
stream for the shared half gave nothing (the twin already fills the SMs) and was dropped.

Where the rest is (M = 8192): fc1 and fc2 (70 %) run at ~52 % and ~43 % of the 125 TFLOPS BF16
HMMA peak — the dequantization (~13 ALU instructions per 16×16 fragment, B12X's exact
sequence) feeds at most four MMAs because a tile holds one (Expert, slot) group of ≤ 32 pairs;
the Top-K sum (7 %) and SwiGLU (4 %) are DRAM-bound passes over the BF16 pair buffers; the
Router rows (7 %) run at ~25 % of the FP32 FMA peak; the shared half (11 %) is M3's FP8 GEMM
twin. Small chunks are dominated by streaming and dequantizing each Expert's weights once per
route slot (six times per chunk). What would close more: a cross-slot CTA (one dequantized
fragment for all six slots, with shared-memory stashes for the per-slot split-K partials),
fusing SwiGLU into fc1 (gate and up N tiles in one CTA), a faster Router rows kernel, and
overlapping the all-reduce of y with the next layer.

## 7. Open items

* **M0 / main session**: M3b's TP2 gate (chunked vs scalar prefill on the p256 Package) on the
  combined build; the arena must allocate `ffn_workspace` (done in `v4_prefill_chunk.hpp`).
* **M1**: nothing new for the reference — under R the prefill FFN equals M-v1 per token; the
  stepwise reference covers it.
* Performance headroom: see §6 (cross-slot weight reuse for small chunks, SwiGLU fusion into
  fc1, Router rows, the shared FP8 GEMM).

## 8. History: phase-1 analysis (official numerics)

Before the contract decision M4 implemented and gated (0 mismatches, ≈ 167 M values) the
official `start_pos == 0` MoE at M rows (TileLang fp4/fp8 GEMMs, cuBLAS Router). Findings that
led to R: the official Router SGEMM has twelve numeric classes over M (cuBLAS kernel choice,
identical in DEFAULT and PEDANTIC math), so the official prefill Router depends on the prompt
length's class; `router_logits_rows` in the M = 1 order was already bit-identical to cuBLAS at
M = 1 (512/512 rows). The decode path (B12X packed TP2 + stage-1 FP8 shared + two-step BF16
combine) is a frozen provider reference, not the official numerics, and the resident packed
TP2 layout splits the official K = 2048 down chain across the ranks:

| option | numerics | extra TP2 traffic per token per layer | notes |
| --- | --- | --- | --- |
| A official, chain transfer | = official world 2 | 6 × 16 KB FP32 chain states + 8 KB shared + 8 KB y | link-bound (~6.4 µs per token-layer at 15 GB/s) |
| B official, EP resident layout | = official world 2 | 16 KB FP32 all-reduce | decode needs an official M = 1 owner path instead of B12X |
| E official, w13 packed + w2 by owner | = official world 2 | ~3 KB + 16 KB | decode loses B12X |
| F official, extra owner-layout w2 | = official world 2 | ~3 KB + 16 KB | +23.4 GB per rank |
| C per-shard provider | new frozen reference | 16 KB FP32 all-reduce | needed a new reference |
| **D decode-consistent (adopted)** | = M-v1 (B12X decode) | as decode (BF16 all-reduce of y) | twin of the B12X M = 1 stripes per (slot, N tile); this document |

Phase-1 per-layer timings of the official path (one rank, ms): M = 2048: up 5.15, down 3.02,
shared 1.26, Router (M = 1 order) 0.585; M = 8192: 8.68 / 6.20 / 5.16 / 2.30; M = 16384:
17.12 / 11.80 / 9.72 / 4.59 — an FP8-activation path that R does not allow.

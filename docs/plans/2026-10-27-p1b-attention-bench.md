# P1b: prefill attention micro-benchmark, cost model and window plan (2026-10-27)

Context: M0 (docs/plans/2026-10-27-optimization-round.md) measured attention (sparse MLA-style attention, Indexer,
compressor, their gathers) at ≈ 50 % of cold 4-Spark prefill, and real Claude CLI text costing ×2.0–2.8 per row
of synthetic text in layers 20–39. This note covers the offline part of lever (b): a benchmark that replays one
TP4 rank's prefill attention of one layer with realistic Indexer selections, a cost model of every stage from the
code, the eligible (output-bit-preserving) fixes, and the commands for the GPU window. Nothing here has run on a
GPU yet. Checks done offline: the test TU compiles with `-Wall -Wextra -Werror` under nvcc 13.0 (CUDA 13.0 devel
image, stub cubin headers, sm_121), the serve TU passes `g++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror`, and
the selection generators were checked on the host (sorted, distinct, inside `[0, c)`, newest block pinned and
last, 0 bad rows over 5 modes × 3 layer kinds × 4 positions).

## 1. What was built

**Bench: `mirage_deepseek_v41_prefill_attention_test --bench-attention`** (tests/v41_prefill_attention_test.cu,
namespace `p1b`). It is a mode of the existing test binary, not a separate executable: that binary is already the
CMake target with the real V4 Indexer ops, the TP4 shard shapes, the synthetic weights / state builders and the
`mark_stage` hook, so a new binary would duplicate ~1,000 lines of setup. No serve, no NCCL, one GPU.

Per case (layer, p0, R rows, selection mode), one rank (`--attn-rank`, default 0) of world 4:

- **Selections set by the bench** (the only text-dependent input of the kernels' traffic; KV and index caches are
  random):
  - reuse layers (3–7, 9–13, 15–19, 21–23, 25–27, …) read `lists`: written for every row before each call;
  - 24 / 28 / 32 / 36 score inside layer 20's candidate blocks: written for every row before each call;
  - index sources compute the owned rows' lists; the other three owners' rows arrive through an **emulated lists
    all-gather** (the S5 hook contract: the first gather of the call whose part size is the lists', filled from the
    bench's rank-major packing; the WO-B partial gathers stay no-ops). Every row of the sparse attention therefore
    gathers a real 512-entry list.
- **Modes** (`--attn-lists=a,b,…` is a matrix): `uniform` (512 distinct rows of `[0, c)` per row, independent:
  the spread case), `local` (the newest 512 rows / 2,048 blocks: maximal reuse), `drift:K` (each row keeps 512 − K
  list entries of the previous row's set; candidate blocks replace K of their 2,047, so `drift:512` is uniform for
  the lists only), `stale` (the old `--bench-prefill` lists: the rank's own rows uniform, the other owners' rows
  out of range as its no-op gather leaves them, no-op gather; candidate blocks as `uniform`), `recorded:DIR` (the
  serve's dump, below; p0 and R come from the files).
- **Output per case**: plain stream time (median of `--attn-reps`, no marks, PDL intact); marked per-stage times
  (CUDA events at every `mark_stage`; marks break PDL overlap, the plain time is the truth); per-stage launch
  census from one CUDA-graph capture of the call (kernel names, count, grid, threads, shared bytes); a FLOP / byte
  model per stage with achieved TFLOPS and GB/s and the floor against `--peak-bf16` (125, measured on GB10),
  `--peak-fp8` (250, *assumed* 2× BF16), `--peak-fp32` (31, nominal), `--dram` (236 GB/s); selection statistics
  (entries per row, distinct KV rows touched = working set, adjacent-row overlap, same for candidate blocks); a
  check of the lists the call left (other owners' rows = injected, owned rows a valid top-512 inside their
  candidates); and a digest of what the call wrote (HC rows, FFN input, lists).
- **Soft spots**: the census attributes graph nodes to stages by `cudaGraphGetNodes` order (creation order in
  practice; if not, the per-stage lists are wrong but the totals are right); the FP8 peak is assumed and the FP32
  peak nominal; `recorded` needs `--attn-rank` equal to the dumping rank (rank 0 by default); the digest is per
  command line (KV-source cases write the shared KV cache, so case order matters).
- **Deterministic**: fixed weight / state seeds, host `mt19937_64` selections (`--attn-seed`), window ring, ratio-2
  tails, HC / pre rows and selections restored before every call; L2 is flushed (96 MB memset) before every call
  unless `--attn-warm-l2`. Same command line → same digest lines. A kernel change that keeps the arithmetic order
  must reproduce the digests of the unchanged binary (a cheap first gate before the full private gate).

**Opt-in dump in the serve: `MIRAGE_V41_INDEXER_DUMP=DIR`** (experiments/deepseek_v41/serve/prefill_bindings.cpp,
`IndexerDump`; off by default: one null-pointer branch per attention call). After each prefill attention call
(span > 16 rows, never a verify span) at a listed index source (`MIRAGE_V41_INDEXER_DUMP_LAYERS`, default `20,24`)
the rank synchronizes its stream and writes `DIR/indexer_r{rank}_l{layer}_p{position}_n{rows}.bin`: 40-byte
header (`MV41IDX1`, world, rank, layer, rows, u64 position of the first full row, owner block, has_candidates),
`int32 lists[rows][512]` (every full row, after the gather), and at layer 20 `int32 candidates[rows][2048]` (valid
on the rows this rank owns). Cap `MIRAGE_V41_INDEXER_DUMP_MAX_MB` (default 4096). The same position in a later
request overwrites its file: move DIR between replays. Arithmetic and outputs are unchanged (a stream synchronize
and D2H copies of buffers the call already wrote); TTFT is not representative while it is on. The existing
MIRAGE_V41_PREFILL_TRACE and MIRAGE_V41_ROUTE_LOG record neither lists nor candidates.

## 2. Finding: the 10-26 `--bench-prefill` under-measures the sparse gather

It passes a no-op all-gather. The Indexer then unpacks "the other ranks' parts" from the score staging region:
three quarters of the span's rows get stale score bytes as lists (BF16 pairs read as int32: almost all out of
range or negative), and `sparse_rows` loads zero rows for those entries. Its MMA work is measured, ~3/4 of its KV
gather is not; reuse layers in that chain (21) read the same lists. `--attn-lists=stale` reproduces it for the
comparison. The 10-26 per-stage numbers for `sparse` should not be used for ranking.

## 3. Cost model (one rank, TP4, R = 4,096 rows, 1,024 owned Indexer rows, per layer call)

Shapes: 16 local heads × 512, 2 o-groups, 8 index heads per rank (each owner computes all 32 for its rows),
`index_topk` 512, 2,048 candidate blocks × 8. Floors: max(FLOP / peak, bytes / 236 GB/s); "fp8" = the tensor-core
twin of the TileLang fp8_gemm cubins; "fp32" = CUDA-core FMA chains (the cuBLAS gemvx order contract).

Every layer:

| Stage | Work | Bytes (min) | Floor ms |
| --- | --- | --- | --- |
| window_kv.gemm (wkv) | 21 GFLOP fp8 | 28 MB | 0.12 |
| q.q_a | 54 GFLOP fp8 | 38 MB | 0.21 |
| q.q_b | 86 GFLOP fp8 | 83 MB | 0.35 |
| wo_a (`gemvx_fp8`, FP32 FMA chains) | 69 GFLOP fp32 | 59 MB | **2.22** |
| wo_b | 86 GFLOP fp8 | 61 MB | 0.34 |
| mHC mixes, both sides | 8 GFLOP fp32 | 336 MB | 1.42 |
| hc_pre_norm ×2, hc_post | — | 0.5–0.8 GB (P2 chunks re-read from L2) | 2.1–3.4 |
| sparse (CSA2 twin), L = 640 | 86 GFLOP bf16 | 2.8 GB gathered | 0.69 if L2-resident; **≈ 9–12** if every compressed row comes from DRAM |

Index sources and KV sources add:

| Stage | p0 = 4,096 | p0 = 16,384 | p0 = 49,152 |
| --- | --- | --- | --- |
| L20 dense scores (`batch_scores_kernel<8,4>`) | 52 GFLOP, 0.42 ms @125 | 155 GFLOP, 1.24 ms | 430 GFLOP, 3.44 ms (≈ 9.8 ms at the 44 TFLOPS a similar scorer reached in V4-0731) |
| L20 selection (block max + dense top-512) | 34 MB, 0.14 ms | 168 MB, 0.71 ms | 436 MB, 1.85 ms (three passes over a 109 MB score tile) |
| L24/28/32/36 candidate scores (`candidate_scores_kernel<8,4>`) | 52 GFLOP; 1.6 GB of key gathers | 137 GFLOP; 4.3 GB | 137 GFLOP; 4.3 GB |
| compressor (KV sources; FP32 chains) | ratio 1: 22 GFLOP, 0.71 ms; ratio 2: 43 GFLOP, 1.39 ms | same | same |
| Index q + weights_proj (owned rows) | 11 GFLOP fp8, < 0.1 ms | same | same |

Working sets against GB10's 24 MB L2: compressed KV (ratio 1, 1 KB / position) 8 / 20 / 53 MB at the three
positions; index keys (256 B / position) 2 / 5 / 14 MB; ratio-2 KV half of the ratio-1 size. So:

- **Which kernels dominate.** At 4K everything is L2-resident and the weight side + mHC (≈ 7 ms floor; WO-A on CUDA
  cores alone 2.2 ms) dominate; the 40-layer call is shape-bound and text-independent. At 16K the ratio-1 KV is
  about the size of L2; the candidate scorer (layers 24–36, 2,048 blocks from c > 16,384 on) and the layer-20 dense
  scorer grow. At 50K the ratio-1 KV is 2× L2: **sparse attention becomes a DRAM gather** (up to ≈ 9 ms of
  compressed rows per layer with spread lists, against 0.7 ms of its MMA) in each of layers 20–39, plus the dense
  scorer at layer 20 (3.4–10 ms) and the candidate scorer at 24–36 (137 GFLOP and 4.3 GB of key gathers each).
- **Why real text costs more in layers 20–39.** Kernel shapes and FLOPs are identical for real and synthetic
  text at the same position (2,048 blocks, 512 entries per row either way). What differs is reuse: repetitive
  synthetic code gives neighbouring rows nearly the same lists / blocks (local-like, L2 hits), real text spreads
  them (uniform-like, DRAM). The model predicts exactly the observed shape: no difference in layers 0–19 at the
  probe sizes (ratio-2 KV ≤ ~26 MB), a large one in 20–39. The bench tests this directly: `local` vs `uniform`
  vs `recorded` per stage. Hypothesis to confirm, not a measurement.
- **Cross-check with M0.** M0's attention phase at 16.8K rows was ≈ 3.3 s per rank including ≈ 1.06 s of
  `gather_attention` collectives → ≈ 2.2 s of kernels ≈ 13 ms per layer call at 4,096 rows; the floors above sum
  to ≈ 8–10 ms per layer at that size with L2-friendly selections. Kernels are within ~1.5× of their floors on
  synthetic text there; the real-text penalty sits on top. The bench's plain times give the per-kind split.

## 4. Inefficiencies and eligibility (✔ keeps every element's arithmetic order; ✘ changes it)

Rule (plan, "Prefill exactness"): only ✔ items are candidates; each still needs the full private gate.

**sparse_rows** (prefill_sparse_v41.cu; text-sensitive, dominant at long context):
- One CTA per query (16 heads), 86 KB shared → one CTA (8 warps) per SM; each 64-row tile is loaded with plain
  global loads into shared memory, then `__syncthreads`, then QK / softmax / PV: load and compute never overlap,
  and in the DRAM regime the SM idles on `long_scoreboard`. The list index is re-read from global per 16-byte
  chunk (L1 hits; minor).
  - ✔ L2 prefetch (`prefetch.global.L2` / `cp.async.bulk.prefetch`) of the next tile's rows while the current tile
    computes: no arithmetic change.
  - ✔ split-phase tile load: the QK k-loop consumes dims in `ki >> 2` order, so dims 0–255 can be waited for
    before dims 256–511 (cp.async groups); same instructions on the same operands in the same order.
  - ✘ a different tile size or two queries sharing a tile: the online softmax rescales per 64-entry tile and the
    tile composition is per query; changing either changes bits. Two CTAs per SM would need < 50 KB of shared
    memory, i.e. a smaller tile: ✘.
- Rows are 1 KB contiguous: the gathers are coalesced; the cost is locality and exposed latency, not coalescing.

**candidate_scores_kernel<8,4>** (indexer_score_v41.cu; layers 24–36):
- Grid (256, owned rows) = 262,144 CTAs per call at c > 16K, each 64 keys × 32 heads (0.5 MFLOP): issue the 16 KB
  key gather, wait, 8 MMA chains, products to shared memory, `__syncthreads`, `head_sum`, fold. Pure latency chain
  at 2 CTAs / SM; q fragments and weights (8 KB per query) are reloaded by every one of a query's 256 CTAs (2 GB of
  L2 reads per call). Index keys at 50K (14 MB) fit L2, so this is L2-latency / issue bound rather than DRAM bound
  (to be confirmed: `lts__t_sector_hit_rate`).
  - ✔ several 64-key tiles per CTA with a cp.async double buffer and the query's fragments loaded once: each
    (key, head) element keeps its eight MMAs from +0, its BF16 rounding, the count-dependent head-sum order and the
    rank fold (the file's header states the chain is independent of tiling).
  - ✔ head sums from registers (`head_sum8_registers`, same documented order) instead of the shared-memory pass:
    gate with the scores' bytes.
  - ✘ FP8 / FP4 MMA for the logits: different MMA arithmetic; would need its own exactness proof.

**batch_scores_kernel<8,4> + selection** (layer 20 dense; layers 2/8/14 at ratio 2):
- 8 queries per CTA (32 heads × 128 BF16 each staged in shared memory), so the key array is streamed 128× per call
  from L2; the score tile (109 MB at 50K) goes to DRAM and is read back by the block selection and three passes of
  the dense top-512 (1,024 queries, one CTA each, memset + hist_hi + hist_lo + collect + finalize).
  - ✔ re-tiling (keys resident, queries streamed; more queries per CTA): per-element chain unchanged.
  - ✔ fusing the block max (8 consecutive keys = one block) and the first histogram pass into the scorer's
    epilogue: the selections are set-defined (key desc, index asc), so any schedule that yields the same sets
    keeps the bits; gate on lists / candidates bytes.
  - ✘ as above for lower-precision MMAs.

**Weight GEMMs** (fp8_gemm_tile twins: wkv, q_a, q_b, wo_b, index q; plus `transpose_scales` per call):
- 128 × 128 CTA tiles, one CTA per SM: wkv is 128 CTAs (2.7 waves on 48 SMs), q_a 320 (6.7), index q 256 (5.3) →
  wave-quantization tails of 5–11 %.
  - ✔ other CTA tile shapes / persistent scheduling: each output keeps the per-K-block MMA from +0, FMUL, FFMA in
    ascending K.
  - ✔ wkv and q_a in one launch (same activations, N = 512 + 1280 = 14 tiles).
  - ✘ split-K or stream-K (changes the accumulation order).

**WO-A on CUDA cores** (`gemvx_fp8`): 69 GFLOP per call as FP32 FMA chains (Tx 32 chains, halving tree, the decode's
cuBLAS gemvx order) on the BF16 fold of the E4M3 weights: ≥ 2.2 ms per call at the nominal FP32 rate, ≈ 90 ms per
4,096-row chunk over 40 layers. ✔ schedule / tiling of the chains; ✘ moving it to tensor cores (the decode's
contract is the FMA chain). Same for the compressor and weights_proj (FP32 chains, ✔ tiling only).

**mHC and HC passes**: the 40 KB HC row is read by the attention-side mixes and hc_pre_norm, read and written by
hc_post, read by the FFN-side mixes and hc_pre_norm. P2 already chunks them by 256 rows so the re-reads hit L2.
✔ fusing hc_post + FFN mix + FFN hc_pre_norm per chunk (data movement only, the per-element operations unchanged).

**Launch counts**: ≈ 110–150 launches per layer call (≈ 84 of them the P2 mHC chunks: 16 × (2 + 3) + 4 finish),
≈ 5,000 per 4,096-row chunk; with PDL most boundaries overlap (~2 µs each exposed at worst ≈ 1–2 % of the chunk).
Not a first-order lever; the census gives the exact list. Small grids: `store_tails` (4 CTAs), ring copy / commit
(32 / 128 CTAs), mHC finish (rows / 8), wkv (128).

**FP32 where BF16 is the contract**: none found on the TP4 prefill attention path. The FP32 operands present are
the official contract (mHC fn / mixes, ratio-2 compressor weights and tails, the gemvx FP32 chains); the WO-B
partials already travel as BF16 (P1 gather + fold).

**Recomputation across chunks**: none inside the kernels (each chunk scores only its own queries against the
appended caches; each Indexer row is computed once, on its owner). Across ranks, the replicated q_a / wkv /
compressor / mHC / hc passes run on all four ranks for every row; the A1d column split (bits proven equal for
verify spans) would remove 3/4 of q_a + wkv but needs a 15 MB all-gather per layer call: only with lever (a)'s
RDMA path (✔ arithmetic, ✘ economics today).

## 5. Window commands

Preconditions (AGENTS.md / memory): build only with the service stopped; ncu only in a bench container; restarting
the serve with the dump env is a live configuration change and needs the user's approval. Paths below use
`<build>` for the mirage-build-env build tree and `/data/mirage/p1b` for outputs (persistent; /tmp is wiped).

0. Build (one `-k` build in mirage-build-env, service stopped): `cmake --build <build> -k --target
   mirage_deepseek_v41_prefill_attention_test` (+ the serve target only if step 3 runs). Drop the page cache and
   compact (`/data/mirage/dropcache.sh`) before timing.
1. Sanity (≈ 2 min), twice, digests must match and `lists check ok`:
   ```
   BIN=<build>/backends/deepseek_v41_ffn/mirage_deepseek_v41_prefill_attention_test
   $BIN --bench-attention --attn-layers=20,21,24 --attn-p0=16384 --attn-reps=2 | tee /data/mirage/p1b/sanity-1.log
   ```
2. Synthetic matrix (≈ 5 min; 3 layers × 3 positions × 4 modes, 5 reps):
   ```
   $BIN --bench-attention --attn-layers=20,21,24 --attn-p0=4096,16384,49152 \
        --attn-lists=uniform,local,drift:32,stale | tee /data/mirage/p1b/synthetic.log
   $BIN --bench-attention --attn-layers=2,3 --attn-p0=4096,16384,49152 \
        --attn-lists=uniform,local | tee /data/mirage/p1b/synthetic-ratio2.log
   ```
3. Recorded selections (needs approval: serve restart on rank 0 with the env, then a verified restore). On rank 0
   only: `MIRAGE_V41_INDEXER_DUMP=/data/mirage/p1b/dump-<replay>` and `MIRAGE_V41_INDEXER_DUMP_LAYERS=20,24`; replay
   btool-19 (27K) and edit-00 (38K) cold, one per dump directory; restart without the env; check the restored
   service. Then:
   ```
   $BIN --bench-attention --attn-layers=20,21,24 --attn-lists=recorded:/data/mirage/p1b/dump-edit-00 \
        | tee /data/mirage/p1b/recorded-edit-00.log
   ```
   (rank 0's layer-20 files carry its own candidate rows; `--attn-rank` must stay 0 for those dumps.)
4. ncu (bench container; ≈ 20 min). One call per case is enough (the warm-up call's kernels; ncu flushes caches
   per kernel by default, `--cache-control all`, and serializes launches, so PDL overlap is absent):
   ```
   # The first call's attention kernels: <= ~25 matches per call (the GEMMs, gemvx tiles, scorer, selects, sparse).
   K='regex:sparse_rows|candidate_scores_kernel|batch_scores_kernel|fp8_gemm_tile|tile_kernel|gemvx|select_'
   for case in "24 49152 uniform" "24 49152 local" "20 49152 uniform" "21 49152 uniform" "21 49152 local" "21 4096 uniform"; do
     set -- $case
     ncu --set full -k "$K" -c 30 -o /data/mirage/p1b/ncu-l$1-p$2-$3 \
       $BIN --bench-attention --attn-layers=$1 --attn-p0=$2 --attn-lists=$3 --attn-reps=1 --attn-no-census
   done
   # mHC / HC passes separately (80 launches per call: profile the first chunk's kernels only).
   ncu --set full -k 'regex:mhc_mix_rows|hc_pre_norm_rows|hc_post_rows' -c 5 -o /data/mirage/p1b/ncu-l21-mhc \
     $BIN --bench-attention --attn-layers=21 --attn-p0=16384 --attn-reps=1 --attn-no-census
   ncu --import /data/mirage/p1b/ncu-l21-p49152-uniform.ncu-rep --page details --csv > /data/mirage/p1b/ncu-l21-p49152-uniform.csv
   ```
   Sections of interest (all in `full`): Speed Of Light, Memory Workload Analysis (DRAM / L2 bytes and hit rates),
   Compute Workload Analysis (tensor pipe), Occupancy, Warp State Statistics (stall reasons), Launch Statistics.

What to compare:

- **Per layer kind** (plain ms): layer 21 ≈ the common cost; 20 and 24 minus 21 = the Indexer's cost. Weighted over
  40 layers (2 × L0, 3 × L2, 15 × L3, 1 × L20, 4 × L24, 15 × L21) against M0's ≈ 13 ms per layer call of kernels.
- **local vs uniform vs recorded per stage**: the gap in `sparse` and `indexer_scores` is the text sensitivity;
  where `recorded` falls between them (with its overlap / working-set line) tells which synthetic mode to use as the
  standing benchmark. If the gap is small, the ×2.5 lives elsewhere (Experts' routing spread, M0 (c)).
- **stale vs uniform**: the size of the 10-26 bench's error in `sparse`.
- **Achieved vs floor per stage** (the bench's model columns), then rank stages by (ms − floor).
- **ncu**: `dram__bytes_read.sum` vs the model bytes; L2 hit rate of `candidate_scores_kernel` and `sparse_rows`;
  stall reasons of `sparse_rows` (long_scoreboard = exposed gather latency, barrier = the tile sync); tensor pipe
  utilization of `batch_scores_kernel` (vs 125 TFLOPS); waves / tail of `fp8_gemm_tile`; achieved FP32 rate of
  `tile_kernel` (WO-A, compressor).

Decision rules for the first P1 kernel change (each ✔, one change per keep/discard, TTFT keep threshold ≥ 3 % at
20K and 50K cold):
`sparse_rows` uniform/recorded ≥ 25 % of a layer-21 call and long_scoreboard-dominated → L2 prefetch, then
split-phase loading. `candidate_scores_kernel` ≥ 3 ms per call → multi-tile CTAs (+ register head sums). Layer-20
dense scorer below ~60 TFLOPS at 49K → re-tile + fused selection. WO-A FP32 chains below ~20 TFLOPS → its tile
schedule. Everything else (launches, waves) only after these.

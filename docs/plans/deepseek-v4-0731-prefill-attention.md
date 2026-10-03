# DeepSeek-V4-Flash-0731 prefill: attention side (M3)

Status 2026-09-29. Module M3 of `deepseek-v4-0731-agent-serving.md`: the attention side of
one layer for a chunk of M prompt tokens (HC, projections, norms/RoPE/quant, window KV,
Compressor, Indexer, sparse attention, WO-A/WO-B, all-reduce, hc_post + the FFN-side HC).
All code is additive: new `src/prefill_*` files, two new tests, one CMake block.

## 1. Contract and the decode path it reproduces

Prefill contract R (`deepseek-v4-0731-prefill-contract.md`, M1): after any chunking of a
prompt, every output row and every state byte equals what the serving decode path leaves
when the same tokens are fed one at a time. The decode path reproduced here is:

- the TP2 serving attention node of `layer0_plugin.cpp` (cand9): fused QKV-A TileLang
  FP8 GEMM, graph_glue.cu decode twins (HC dot/reduce + scale/Sinkhorn, hc_pre +
  RMSNorm(4096) + act_quant, q_norm + act_quant, head rms + RoPE, kv norm + RoPE +
  quant_kv), the grouped gemvx twin for the Compressor/Indexer projections, the
  pedantic cuBLAS weights_proj, frozen Triton WO-A quant + DeepGEMM WO-A, quant_m1 +
  DeepGEMM WO-B per rank, contiguous KV state;
- with the position semantics of contract R-idx, the default decode of every Package
  since M2 (`deepseek-v4-0731-long-context.md`, `indexer_score.h`): official window index
  order (oldest first), official list length `(p == 0 ? 1 : 128) + count`, the pinned
  Indexer score (its head-sum tree a function of each query's own `c = (p + 1) / 4`) and
  the decode's own list kernel for the `torch.topk` selection/order. The prefill calls
  the decode's scorer (`mirage_v4_indexer_prefill_scorer`) and list kernel
  (`mirage_v4_indexer_list`) themselves.

The pre-R-idx p16/p256 lists (window order `[0..127]` for p >= 128, row-descending ties,
sequential head sum on per-query cuBLAS logits) stay selectable in the decode for A/B
diagnosis (`MIRAGE_V4_LEGACY_INDEX_LISTS`, variant bit 262144); `legacy = 1` reproduces
them (§6).

## 2. Entry points (plain C ABI, `src/prefill_layer.hpp`)

| Function | Use |
| --- | --- |
| `mirage_deepseek_v4_prefill_attention(const MirageV4PrefillAttentionV1*, stream)` | attention side of one layer for M rows at positions `p0 .. p0+M-1`; in: `hc_state` [M][4][4096]; out: `ffn_input` [M][4096] (+ act_quant FP8/UE8M0), `residual` [M][4][4096], `ffn_post` [M][4], `ffn_comb` [M][16]; state updated in place |
| `mirage_deepseek_v4_prefill_attention_node(const MirageV4PrefillNodeV1*, stream)` | the same from the Plugin's prepare-node operands/state (layer0_plugin layout, rank offsets applied as the decode does) — the multi-token run entry for `SlotModel::run(tokens)` |
| `mirage_deepseek_v4_prefill_attention_workspace(ratio, M, capacity, 32)` | workspace bytes: 243 / 302 / 252 MiB at M = 2048 for ratio 0 / 4 / 128 (+ Indexer score blocks capped at 64 MiB) |
| `..._fp8_gemm_prepare`, `..._wo_prepare`, `..._sparse_attention_prepare` | shared-memory opt-in; call once outside graph capture |
| `MirageV4IndexScorer index_scorer` (struct field) | contract option P: the Indexer scorer is a call; null = the decode's scorer for `legacy` (0: M2's pinned `mirage_v4_indexer_prefill_scorer`; 1: the built-in legacy one) |
| `mirage_deepseek_v4_prefill_index_lists(...)` | ratio-4 compressed list entries of a block of queries from their scores: `legacy` 0 = the decode's `mirage_v4_indexer_list` over all queries + the chunk key-space shift, 1 = legacy top rows |

Stage order: HC(attn) linear -> fused HC coeff/Sinkhorn/hc_pre/norm/quant -> QKV-A ->
q_norm -> WQ-B -> head norm+RoPE, KV norm+RoPE+quant -> [Compressor gemvx -> pooled rows
+ state] -> [Indexer compressor, query, weights_proj, scores, top-k] -> decode lists ->
sparse attention -> window commit -> WO-A -> WO-B -> all-reduce hook -> hc_post ->
HC(ffn) linear -> fused HC(ffn) coeff/pre/norm/quant.

## 3. Ops: M-row implementation and why each row is the decode row

| Op | Decode (M = 1) kernel | Prefill kernel | Exactness argument | Gate (tests/prefill_attention_test.cu) |
| --- | --- | --- | --- | --- |
| HC `F.linear` 24 x 16384 | `hc_dot_bf16` + reduce (cuBLAS dot/reduce_1Block twin) | `hc_dot_rows` (fn in registers, 32 rows/CTA) + `hc_reduce_rows` | per row the same 18 x 128 virtual-thread chains, 64..2 tree (shuffles for 16..1 are the same additions), reduce_1Block lanes | vs decode per row, M = 1/3/37 |
| HC scale + Sinkhorn + hc_pre + RMSNorm(4096) + act_quant | `hc_coeff_fused` + `hc_pre_norm_quant` | `hc_coeff_pre_norm_rows` (one read of the row) | both decode kernels map thread t to float4 vectors t + 256 s; the fused CTA keeps those registers, every rounding unchanged | vs decode per row (also the unfused pair) |
| QKV-A fused (1536 x 4096), WQ-B (16384 x 1024), Indexer WQ-B | TileLang `fp8_gemm` cubins at M = 1 | `prefill_fp8_gemm` (BM 32/64/128) | TileLang order is per element: 4 chained `mma.m16n8k32.e4m3` per 128-K block from 0, `fma(p, sa*sb, acc)` | vs AOT row alone and AOT grid.y, M = 1..300, 5 shapes |
| q_norm + act_quant; KV norm + RoPE + quant_kv | graph_glue `q_norm_quant` (256 lanes), `kv_norm_rope_quant` (128 active lanes) | `norm_rows<1024,256>`, `norm_rows<512,128>` | same lanes/tree per row | vs decode per row, YaRN table and base-10000 window RoPE |
| Q head rms + RoPE | `head_norm_rope` (BF16 intermediates) | `head_norm_rope_decode` | same 128-lane tree per head | vs decode, table and window |
| Compressor / Indexer projections (1024, 512, 256 rows) | grouped gemvx twin (Tx 16/32) | `gemvx_rows` (32 tokens x 16/32 outputs per CTA) | each (token, output) keeps the gemvx chains and shuffle tree | vs decode twin per row |
| Pooled rows: softmax pool, norm, RoPE at `g*ratio`, quant_kv / Hadamard + FP4 | `ratio4_store` + glue `ratio4_pool_norm` / `ratio128_pool` + rope + quant_kv (+ index_rope, glue Hadamard, FP4 cubin) + commit | `compressed_rows_decode` | same formulas per completed group; rows of groups open at p0 read from the state | vs the decode store/pool/commit loop run token by token, 6 cases (mid-group starts, p0 = 0) |
| Compressor/Indexer state after the chunk | store/commit kernels | `compressor_state` | writes exactly the decode bytes, incl. stale slots and the p = 0 `-inf` score reset | all state bytes vs the decode loop |
| Window KV | `commit_kv` before attention | chunk rows addressed in place (index 128 + i), ring commit after the chunk | the sparse kernel reads the same rows | chunk-invariance gate |
| Indexer query RoPE + Hadamard + FP4 | index_rope + glue `hadamard128` + FP4 cubin | `index_query_rows` | per head | vs decode per row |
| weights_proj (64 x 4096, BF16) | pedantic cuBLAS GemmEx | `gemvx_rows` Tx 32, BF16 out | cuBLAS's gemvx chains | vs cuBLAS per row |
| Indexer scores | R-idx `mirage_v4_indexer_scores` (one query, `decode_scores_kernel`) | the same library's multi-query entry `mirage_v4_indexer_prefill_scorer` (`batch_kernel`) through the `index_scorer` hook; kept for comparison: the first built-in scorer (BF16 MMA logits, torch head-sum tree) | R-idx pins every logit to one MMA chain per element (independent of c, tile, batch) and the head sum to each query's c | vs the decode scorer per query, any operands (5 cases, ties forced); the built-in one vs cuBLAS logits + torch head sum (FP4 operands gated, plain BF16 report) |
| Indexer top-k (k = min(512, c)) | R-idx `mirage_v4_indexer_list` (one query) | the same kernel over all queries of the chunk (one CTA per query, reads only its row) + `shift_compressed_entries` (row t -> chunk key 128 + M + t) | same code, same per-query inputs | vs the decode list per query: bitonic (c <= 32), stable (33..512) and radix-select (c > 512) orders, ties forced |
| Sparse lists and lengths | R-idx `mirage_deepseek_v4_lc_indices` (window, ratio-128 rows) | `decode_lists` | official order mapped to ring slot / chunk row / compressed row | vs the official rule and vs `lc_indices` per query (mapped back), 5 cases |
| Sparse attention | admitted `sparse_tp2` cubin at grid (1, 1), length L | `prefill_sparse_attention` v3 (per-query L) | cubin order per 16-key chunk | fork test: 0 of 1.2 G bytes differ; pipeline gate vs the cubin per query |
| WO-A | Triton quant (tokens = 1) + DeepGEMM `woa.cubin` (n = 1) | Triton quant at tokens = M + `wo_gemm` twin (block-scaled `mma...kind::mxf8f6f4`, ascending k32, the cubin's scale lanes) | quant programs are per (token, head); GEMM element chain independent of n | quant M == per token; twin == cubin n = 1 per token |
| WO-B | `quant_m1` + `wob.cubin` | `wo_quant_rows` + `wo_gemm` | same | vs cubins per token |
| TP2 all-reduce | `all_reduce_bf16` hook | same hook, M x 4096 | — | — |
| hc_post | glue `deepseek_v4_hc_post` | `hc_post_rows` | elementwise | vs glue per row |
| whole attention side | — | — | — | one M-row chunk == M one-token chunks (outputs + every state byte), ratio 0 / 4 (p0 0 and 600) / 128 (M = 260), with the twin and with the cubin |

`tests/prefill_attention_test.cu`: 439/439 gated comparisons exact on GB10 (Head), with the
R-idx scorer/list gates, the legacy-list gates and the chunk gates of both semantics.
`tests/prefill_sparse_attention_test.cu` (sparse twin): 301 cases x 3 schedules exact.

## 4. Measured per-layer time (one GB10, TP2 rank-local shapes, random weights)

Median of 7 runs, one rank, no network; microseconds per token per layer.

| p0 | M | window | ratio 4 | ratio 128 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 128 | 4.93 | 9.90 | 7.81 |
| 0 | 512 | 3.28 | 6.49 | 4.56 |
| 0 | 2048 | 3.47 | 7.27 | 4.63 |
| 32,768 | 2048 | — | 10.89 | 5.16 |
| 131,072 | 2048 | — | 20.40 | 6.50 |

M = 2048, p0 = 0, ratio 4 (14.9 ms): Compressor gemvx 3.69 ms, sparse attention 1.76,
hc_post + HC(ffn) 1.62, Indexer compressor 1.26, WO-A 1.14 (0.47 of it the Triton quant
pass over 64 MiB), WQ-B 0.82, WO-B 0.80, Indexer weights_proj + scores 0.73, head/KV norm
0.59, Indexer query 0.60, HC linear 0.51, fused HC coeff/norm 0.40. With depth the
Indexer dominates: at p0 = 32K scores 6.6 ms (M x c x 64 x 128 BF16 MMA, ~44 TFLOPS) and
top-k 0.5 ms; at p0 = 128K scores + top-k ~25 ms of 41.8 ms (the score buffer is split
into 64 MiB row blocks there, so the two stage columns of the benchmark mix), sparse
attention 4.8 ms (ratio 4, L = 640) and 4.4 ms (ratio 128, L = 128 + 1,040).

TP2 projection at M = 2048 (per rank; compressor rows split across ranks as the decode's
`MIRAGE_V4_SPLIT_COMPRESSOR`, + ~0.45 ms all-gather for ratio 4; attention all-reduce of
16 MiB per layer ~0.7 ms, not overlapped): ratio 4 ~6.6, ratio 128 ~4.6, window ~3.8
us/token/layer -> weighted over 21 + 20 + 2 layers ~5.6 us/token/layer, i.e. ~240 us per
token for the 43 attention sides, ~4,200 tok/s attention-only. With an FFN side of
similar cost this lands at ~2,000 tok/s end to end, the vLLM range (1,598 @2K, 2,166 @8K).

## 5. Known costs and next steps (none changes numerics)

1. Indexer scores at long context (the prefill bottleneck beyond ~32K): the built-in
   scorer reloads q per 64-column tile and runs at ~44 TFLOPS of the measured 125 TFLOPS
   BF16 MMA peak; a query-resident tiling should reach ~2x. With serving operands (FP4
   grid x power-of-two block scales, dot products exact in FP32) FP8/FP4 MMAs give the
   same logits at 2-4x the rate, given a range guard. This belongs in the shared option-P
   scorer (M2), which the prefill calls through `index_scorer` (multi-query entry needed).
2. Q head norm could move into the sparse kernel's Q load (saves 2 x 64 MiB per layer at
   M = 2048, ~0.45 ms); the WO-A quant into the sparse epilogue (another 2 x 64 MiB).
3. Compressor gemvx (CUDA-core FP32 chains, 9.6 TFLOPS): tiling for more reuse.
4. WO-A/WO-B twins reach 60/86 TFLOPS; tile tuning.

## 6. Wiring (M3b): chunked prefill through the unchanged Plan

The p16/p256 Packages admit one token per step (1-row Plan ports, Expert contract
`workspace_max_tokens = 1`), so a chunk does not enlarge the Plan. Instead:

- **Runtime** (generic, one method): `ModelSession::run_state_only_chunk(n)` executes the
  state-only Plan prefix once, eagerly, with one-token launches at position p0, and
  commits n positions (p0 + n afterwards). The Runtime interprets nothing else; the next
  decode step replays the CUDA graph at p0 + n through the device cursor as usual.
- **Chunk arena** (`native::PrefillChunkV1`, referenced by the Plugins' `ActivationInput`;
  harness `v4_prefill_chunk.hpp`, `MIRAGE_V4_PREFILL_CHUNK=M`): M-row buffers for token
  ids, hidden [M][4][4096] (layer input, overwritten by each layer's output), ffn_input,
  residual, post, comb, shared, route ids/weights, routed, branch, the attention
  workspace (max over ratios for M rows) and, for p16/p256 Plans, the per-query logits of
  the pre-R-idx lists. While `rows != 0` every V4 node of the step works on these rows
  instead of its one-token ports:

| Node | Chunk behaviour | Exactness |
| --- | --- | --- |
| embedding | glue `embedding_expand` per row | decode kernel per row |
| L.prepare (serving TP2: fused QKV-A, FP8 WO-A, local WO-B, contiguous KV; p256 and long-context nodes) | `mirage_deepseek_v4_prefill_attention_node` with the node decode's index-list semantics: R-idx (default: the decode's scorer and list kernel) or, when the Plugin runs the pre-R-idx lists, `legacy = 1` with the decode's pedantic cuBLAS GemmEx per query + the scored-indices epilogue (`prefill_chunk.cpp`) | §3 gates (R-idx and legacy) |
| L.shared | `launch_shared` per row, main stream (no side-stream fork) | decode kernels per row |
| L.router | the one-token route per row | decode kernels per row |
| L.experts | `SpmdTpStore::submit` -> `native::launch_tp_shard_rows`: `launch_tp_shard` (B12X M = 1) per row, device routes | decode kernels per row |
| L.ffn_combine | add + TP2 BF16 all-reduce per row | decode kernels per row |
| L.finish | `mirage_deepseek_v4_prefill_hc_post` over M rows | glue hc_post per row |

  The FFN rows are the stopgap of contract R (M = 1 kernels in a loop), one
  self-contained row loop per FFN node, all in the Plugin library: `router_plugin.cu`
  (the `route` lambda per row), `shared_plugin.cpp` (`launch_shared` per row;
  `combine_row` per row) and `plugin.cpp` `launch_tp_shard_rows` (B12X M = 1 per row; the
  harness Expert store only calls it). M4's decode-equivalent M-row FFN (option D is per
  node: Router rows in the M = 1 order, the B12X M = 1 twin per rank, the TP-split shared
  Expert, add + one M-row BF16 all-reduce) replaces each loop with the node's M-row
  kernel, reading and writing the same arena rows (`ffn_input`, `token_ids` ->
  `route_ids`/`route_weights`, `routed`, `shared` -> `branch`).
- **Index-list semantics.** Every Package's decode runs contract R-idx by default (M2):
  the prefill uses `legacy = 0` and the decode's own scorer and list kernel. A p16/p256
  node whose decode keeps the pre-R-idx lists (`MIRAGE_V4_LEGACY_INDEX_LISTS`, A/B bit
  262144; long-context nodes never do) is prefilled with `legacy = 1`: window list in
  ring-slot order (slot s = the latest position <= p with position % 128 == s), ratio-4
  scores from the decode's cuBLAS logits with the sequential head sum and fmaxf relu, ties
  by descending row (glue `deepseek_v4_ratio4_scored_indices`). Lengths are
  (p == 0 ? 1 : 128) + count in both.
- **Harness** (`layer0_ffn_model_runtime.cpp`): the last prompt token of a prompt always
  runs as an ordinary one-token step (graph replay when prepared), so the first greedy
  token comes from the unchanged decode path. `--generate` with
  `MIRAGE_V4_PROMPT_LENGTHS=L1,..` and `MIRAGE_V4_PREFILL_CHUNKS=1,C2,..` is the prompt
  gate (synthetic prompt per length, every chunk size against the scalar reference: first
  token, 16 generated tokens and per-step final-hidden hashes); `--prefill-scalar` with
  `MIRAGE_V4_PREFILL_CHUNK` times a chunked prefill. `--serve-session`:
  `V4SlotModel::max_run_tokens()` = M; `run(tokens)` sends `session_chunk` (opcode 8,
  the chunk's ids) to rank 1 and runs the chunk, then the last token as the usual
  `session_run` when a greedy token is due; rank 1 replays the same chunks.

## 7. Integration needs

- Plan/runtime (serving at scale): the arena above replaces Plan-level M-row ports; the
  layer shell admits it for p256 and long-context serving nodes alike (R-idx lists), but
  only the p256 Package has been gated end to end (TP2 prompt gate).
- Long-context Plan (M2): operand indices for the N-position RoPE/cos-sin tables are the
  adapter's `op(28)`/`op(24)`/`op(legacy + 1)` (unchanged by M2's Package); update the
  adapter if the Plan changes them. The decode's list kernel runs one CTA per query
  without the scorer's histogram, so c > 512 queries take its single-CTA select.
- FFN (M4): consumes `ffn_input` (+ FP8/scales) and the token ids; its output y feeds
  `hc_post(y, residual, ffn_post, ffn_comb)` (`mirage_deepseek_v4_prefill_hc_post`).
- Build: `src/prefill_wo.cu` is an sm_121a-only object library (block-scaled MMA).

## 8. Performance (M3c)

Every change keeps each row's arithmetic: work only moves between ranks, streams and
launches, or a kernel is replaced by one gated byte for byte against it (and so, by §3,
against the decode). Gates: `tests/prefill_attention_test.cu` (all sections, now incl.
`--only split`), the per-kernel gates `tests/prefill_{gemvx,hc,indexer,gemm,woa_quant,
sparse_attention}_test.cu` (CTest), and the TP2 chunked-vs-scalar prompt gate
(`scratchpad/m3c_gate.sh`, main session).

### 8.1 TP2 token split of the replicated prologue

Both ranks used to run the whole per-token prologue for every row (HC(attn), QKV-A,
q_norm / KV norm, the Compressor and Indexer-compressor projections and pooled rows, the
Indexer query / weights_proj / scores / top-k); only WQ-B onward is head-parallel. With
`MirageV4PrefillAttentionV1::all_gather` (the layer shell passes the decode's side
communicator, `ActivationInput::side_all_gather_fp32`, present with
`MIRAGE_V4_SPLIT_COMPRESSOR`), a chunk of at least `split_min_rows` rows (512;
`MIRAGE_V4_PREFILL_SPLIT_MIN`; `MIRAGE_V4_PREFILL_SPLIT=0` off) is divided at the first
multiple of 128 at or after its midpoint (`mirage_deepseek_v4_prefill_split`):

- rank 0 owns rows [0, rows0), rank 1 [rows0, M); each runs the prologue for its own rows;
- no ratio-128 group straddles the boundary; for ratio 4 rank 1 also projects the 4 halo
  rows of the overlapped group before its first group, and rank 1 projects at least the
  last state-depth rows (8 for ratio 4, 128 for ratio 128), so the chunk's final
  Compressor / Indexer-compressor states come out of rank 1 alone exactly as the unsplit
  chunk leaves them (every state slot's last position lies in that range);
- exchange 1 (on a side stream, beside the rank's own WQ-B + head-norm rows): HC post/comb,
  Q latents FP8 + scales, KV rows, the rank's Compressor and Indexer cache rows and (rank 1)
  the final states, which rank 0 copies into its own; exchange 2 (ratio 4, beside the
  rank's own queries' sparse Attention): the complete list rows. Lengths / window entries
  are written locally for every row.

Every value a rank does not compute arrives as a byte copy of what the other rank computed
with the same kernels on the same inputs. Gate `--only split`: two emulated ranks (host
threads, streams, own state copies, NCCL-like stream semantics) with and without the
stream overlaps == the unsplit chunk, every output and state byte, ratio 0 / 4 / 128,
legacy lists, halo / state-depth edge cases (212 comparisons).

### 8.2 Overlapped attention all-reduce

With `reduce_stream` (the layer shell creates one; `MIRAGE_V4_PREFILL_REDUCE_OVERLAP=0`
off), WO-A GEMM, WO-B quant + GEMM, the BF16 all-reduce and the FFN-side HC run in row
slices of `reduce_slice_rows` (512; `MIRAGE_V4_PREFILL_REDUCE_SLICE`): slice i's all-reduce
runs on the reduce stream while slice i + 1's GEMMs run; slice i's HC follows once it is
reduced. A 2-rank BF16 sum is one IEEE addition per element whatever the message size, so
slicing cannot change a value (gated with slices of 4..512 rows in `--only split`; on TP2
by the prompt gate). The persistent kernels that run beside an in-flight collective (the
WO GEMMs and the FFN-side HC beside the reduce slices, the rank's own WQ-B rows beside
exchange 1) are capped at 44 / 40 of the 48 SMs, since a persistent CTA keeps its SM until
the kernel ends and NCCL's kernels would otherwise wait for it.

### 8.3 Kernels (M3c helpers; each gated against what it replaces)

| Stage | Kernel (file) | Speed, M = 2048, one GPU |
| --- | --- | --- |
| Compressor / Indexer-compressor projections | `mirage_deepseek_v4_prefill_gemvx_pair` (+ `_fast`, `_prepare`; `prefill_gemvx.cu`): the decode's gemvx chain order (template policy `StridedHalving<Tx, V>`, so a changed decode order is a one-struct edit), FP32 operands staged by TMA, two chains per thread, both projections of one x in one launch | ratio-4 pair 3523 -> 2091 us, ratio-128 pair 1853 -> 1047, Indexer pair 1243 -> 647, weights_proj 196 -> 141 |
| HC(attn); hc_post + HC(ffn) + ffn_norm | `mirage_deepseek_v4_prefill_hc_attn`, `mirage_deepseek_v4_prefill_hc_post_ffn` (`prefill_hc.cu`): the decode's HC linear, coefficients and pre/norm/quant (and hc_post) as one pipelined persistent launch each, reading each row once; `max_ctas` 40 while an overlapped all-reduce runs (the kernel owns every SM it runs on) | 912 -> 552 us; 1631 -> 933 us (1047 in 512-row slices) |
| Indexer scores + top-k (R-idx) | `mirage_v4_prefill_indexer_fused` (`prefill_indexer.cu`): M2's pinned logit chain with query-resident B fragments and a cp.async key pipeline, relu / weight / head sum in registers in M2's order, lists from the scorer's histogram in one warp per query | 32K: 5.59 -> 3.45 ms; 128K: 20.7 -> 13.0 ms (lists identical) |
| QKV-A, WQ-B, Indexer WQ-B; WO-A, WO-B GEMMs | `prefill_fp8_gemm.cu`, `prefill_wo.cu` (same entries + `_tuned` knobs): persistent TMA kernels, same per-element MMA sequences and promotion; beside an overlapped collective the layer caps them at 44 CTAs | the five GEMMs 2695 -> 1792 us |
| Sparse Attention + WO-A input quant | `prefill_sparse_attention.cu` v4 (same entry) and `mirage_deepseek_v4_prefill_sparse_attention_woa`: the frozen Triton WO-A quant's arithmetic (read off its SASS, `prefill_woa_quant.cuh`) in the sparse epilogue, so the BF16 attention output never goes to memory; `prefill_woa_quant.cu` is the standalone replica | sparse + quant, L = 128: 1484 -> 900 us; L = 640: 2821 -> 2384; L = 1152: 4530 -> 4084; L = 640 at 128K: 4630 -> 3045 (sparse alone) |

### 8.4 Result: per-rank attention side (m3c v1, one GPU, us / token / layer)

`prefill_attention_bench --split-rank R` times rank R's share of a split chunk (its
all-gathers are no-ops there; the untimed first run is unsplit so the other rank's list
rows are real); the table takes the slower rank. The all-reduce and the exchanges run
overlapped on TP2 and are not included (5.0 / 2.6 / 2.1 MiB per rank per layer at M = 2048
for ratio 4 / 128 / window; the all-reduce is 16 MiB). Head GB10, CMake build of the patch.

| p0 | M | window | ratio 4 | ratio 128 | weighted (2 / 21 / 20 layers) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0, M3 kernels, unsplit | 2048 | 3.47 | 7.13 | 4.47 | 5.72 |
| 0, m3c kernels, unsplit | 2048 | 2.21 | 4.42 | 2.95 | 3.63 |
| 0, m3c | 2048 | 2.22 | 3.39 | 2.56 | **2.95** |
| 0, m3c | 8192 | 1.98 | 3.65 | 2.36 | **2.97** |
| 32K, M3 kernels, unsplit | 2048 | 3.47 | 9.96 | 4.85 | 7.28 |
| 32K, m3c (rank 0) | 2048 | 2.2 | 4.48 | 2.80 | 3.59 |
| 32K, m3c (rank 0) | 8192 | 2.0 | 4.36 | 2.71 | 3.48 |
| 128K, M3 kernels, unsplit | 2048 | 3.47 | 18.04 | 6.44 | 11.97 |
| 128K, m3c (rank 0) | 2048 | 2.2 | 7.11 | 4.23 | 5.54 |
| 128K, m3c (rank 0) | 8192 | 2.0 | 7.00 | 3.91 | 5.33 |

Remaining large stages at M = 2048 per rank: WQ-B + Q head norm (the head norm is a
128 MiB memory pass that could move into the sparse kernel's Q load), sparse Attention,
the FFN-side HC (replicated on both ranks), WO-A / WO-B, the ratio-4 Compressor pair. At
128K: the Indexer (~5 ms of the ratio-4 layer per rank) and sparse Attention (ratio 4:
L2-missing gathers from a 32 MiB compressed cache; ratio 128: L = 1152).

### 8.5 Next steps (numerics unchanged)

1. Ratio-128 sparse Attention at long context: every query of a chunk walks the same
   compressed 16-key chunks in the same order (list positions 128.. are compressed rows
   0 .. count - 1), so a tile of queries can share each key chunk (MMA M = queries x 32
   heads) with per-(query, head) online-softmax state unchanged; ratio 4 at 128K needs L2
   locality (CTA order by shared compressed rows).
2. WO-A input quant into the sparse epilogue; Q head norm into the sparse Q load.
3. Sequence-parallel layer: with a reduce-scatter of the attention output instead of the
   all-reduce, each rank runs the FFN-side HC and the layer-output hc_post for its own rows
   only (all-gather of `ffn_input` for the FFN, reduce-scatter of the FFN output), removing
   the last replicated per-token work (~0.9 ms + the finish node per layer at M = 2048);
   needs the FFN (M4) interface to accept split rows.

### 8.6 Chunk size and workspace

Per-token cost of the attention side is flat from M = 2048 to 8192 (8.4); the FFN side is
not (M4: 6.9 us / token-layer at 2048, 3.96 at 8192), so chunks of 8192 rows are the better
policy for long prompts. Attention workspace (`mirage_deepseek_v4_prefill_attention_workspace`,
max over ratios): 307 / 1247 MiB at M = 2048 / 8192 (p0 = 0), 368 / 1271 MiB at 128K (the
Indexer score buffer is capped at 64 MiB per row block); the arena's row buffers add
~105 KB / row and M4's FFN workspace 78 KB / row, so an 8192-row chunk needs ~2.8 GB per
rank and a 16384-row chunk ~5.5 GB (on top of the Resident weights and the KV state, which
is ~7 GB per rank at 1M positions).

### 8.7 Switches (all default on)

`MIRAGE_V4_PREFILL_SPLIT=0` (no token split), `MIRAGE_V4_PREFILL_SPLIT_MIN=R` (split from R
rows; 512), `MIRAGE_V4_PREFILL_REDUCE_OVERLAP=0` (no reduce stream: unsliced WO + all-reduce
+ HC, exchanges in order), `MIRAGE_V4_PREFILL_REDUCE_SLICE=R` (512),
`MIRAGE_V4_PREFILL_SPARSE_VARIANT=3` (the M3 sparse kernel; v4 is ~7 % slower on short
ratio-128 lists and up to 1.5x faster on long ones). The split needs the side communicator
(`MIRAGE_V4_SPLIT_COMPRESSOR=1`, cand9 final).

# DeepSeek-V4.1-Flash: long-context decode to 1M positions (module V4)

Date: 2026-09-30. Parent design: `deepseek-v41-agent-design.md` (sections 1.1, 3.6, 3.7, 5.1 row V4).
Official semantics: `inference/model.py` of revision `dba1be0a…` (sha256 `4e9ae236…`), read on the Head.
Reference environment for every probe: `mirage-build-env:20260914` (torch 2.13.0+cu130, nvcc 13.0.88), GB10.

This module delivers the per-rank long-context machinery of one decode step (TP2, 16 Indexer heads and
32 attention heads per rank) as a C ABI, compiled into the V4.1 Plugin library and into
`libmirage_deepseek_v41_long_context.so` (static CUDA runtime, for the official-reference hook):

| File | Content |
| --- | --- |
| `cuda/indexer_score_v41.cu`, `include/…/indexer_score_v41.h` | Contract R-idx scorer: pinned logits, rank partial scores and both-ranks-fused scores (decode / M-row tiles / candidate positions), BF16 all-reduce emulation, V1 hook |
| `cuda/candidates_v41.cu`, `include/…/candidates_v41.h` | Layer-20 candidate blocks (`select_candidate_blocks`) |
| `cuda/long_context_v41.cu`, `include/…/long_context_v41.h` | Top-512 lists (dense and candidate-compact), attention lists, layer map, state layout + checkpoint, decode workspace, RoPE tables |
| `cuda/sparse_attention_v41.cu`, `include/…/sparse_attention_v41.h` | Multi-CTA twin of the admitted CSA2 sparse_attn cubin (bit for bit), one KV base or two (window ring + compressed KV in separate buffers) |
| `cuda/decode_layer_v41.cu`, `include/…/decode_layer_v41.h` | One layer's decode step over the rank-local Plan's state, in two phases around the caller's all-reduce: the integration surface for the TP2 decode runtime (section 9) |
| `cuda/topk_v41.cuh`, `cuda/lc_common_v41.cuh` | Exact torch.topk selection sets (multi-CTA and fused one-CTA), shared PTX helpers |
| `tests/v41_long_context_test.cu`, `tests/v41_long_context_layer_test.cu` | Zero-tolerance CTest gates, CSA2 order gate, twin trap matrix, layer oracles, decode helper gate, `--only=bench`, `--only=prefill`, `--only=rows` |
| `runtime/experiments/deepseek_v41/long_context/check_official.py` | Gate against the official torch functions (ctypes) |
| `runtime/experiments/deepseek_v41/long_context/check_v1_oracle.py` | Gate on V1's official-reference layer oracles (Mirage kernels on the dumped official inputs) |

## 1. Official decode semantics (what is reproduced)

For the query at position p of a layer with compress ratio r (layers 2–19: r = 2; 20–39: r = 1):

- **Visible compressed rows** `c = (p + 1) // r`. The step that completes group g (ratio 2: p = 2g + 1; ratio 1:
  p = g) writes compressed KV row g and index-K row g *before* the Indexer runs, so row g is visible at p.
- **Indexer** (index sources 2, 8, 14, 20, 24, 28, 32, 36; 16 local heads of 32, head dim 128):
  `weights = weights_proj(x) * (128^-0.5 * 32^-0.5)` (= 2^-6 exactly after the float32 cast),
  `index_score = (relu_(einsum(q, index_k[:c])) * weights[..., None]).sum(dim=2)`, then a BF16 `all_reduce`.
- **Layer 20** (`candidate_source_layer`): `select_candidate_blocks(index_score, c, 2048, 8)` = block amax over 8
  positions (−inf padding), the newest block `(c − 1) // 8` pinned at +inf, `topk(min(2048, blocks))`,
  keep the selected blocks whose value is > −inf. Its own top-k is over the unmasked scores.
- **Layers 24/28/32/36**: `index_score.masked_fill(~candidates, -inf)` with layer 20's mask of the same step.
- **Top-k**: `index_score.topk(min(512, c), sorted=False).indices.sort()`, then `+ offset` (offset = 128, or 1 at
  p = 0 where the prefill branch runs with one window row).
- **Reuse layers** take the previous index source's list and compressed KV, with their own window ring.
- **Index-key source of layers 2/8/14 ("R-own", lead decision pending V1's confirmation).** The official
  `Indexer.forward` publishes `shared_attn.index_k` only when its compressor emitted a latent but always reads it,
  so at even p a ratio-2 owner scores against the last published cache — layer 20's keys of the previous step
  (found by V1; it changes the selection once (p + 1) // 2 > 512, i.e. at even p ≥ 1,026). Mirage uses each
  owner's own index keys at every position; every gate in this document follows that owner policy. The scorer
  is policy-neutral (it takes a `keys` pointer), so the official variant is layer 20's cache with the same rows.
- **Window list** (`get_window_topk_idxs`, decode): p = 0 → `[0]`; 1 ≤ p < 127 → `[-1]*(127-p) + [0..p]`
  (the −1 entries come first); p ≥ 127 → `[(p%128)+1 .. 127, 0 .. p%128]` (oldest first).
- **sparse_attn** (TileLang, block 64, running max from −1e30, admitted as the `csa2.cubin` 16-head launch):
  the list is `cat(window, compressed + offset)`, at most 128 + 512 = 640 entries.
- **RoPE**: layers 2–39 use `precompute_freqs_cis(64, N, 65536, 160000, 16, 32, 1)` (YaRN) for q, window KV,
  index q (row p) and for compressed KV / index K of group j (row j·r); layers 0–1 use θ = 10,000 without YaRN.

## 2. Contract R-idx for V4.1 and the derived rules

**Pinned logit** (the one declared substitution, identical to V4-0731 R-idx/1):
`logit[s][h][t] = cvt.rn.bf16(D)`, D = eight chained `mma.m16n8k16.row.col.f32.bf16.bf16.f32` over k-blocks
0..7 from +0. It depends only on (q[s][h], k[t]) — not on c, tiling, batch or head count — so decode, M-row
prefill (V5) and the reference hook (V1) share it. On the FP4 grid (the real inputs: `fp4_act_quant` output) the
chain is the exact dot rounded once; measured: **pinned == torch.einsum in all 2,096,000 logits at c = 131,000**
(and 0 differences at c = 1 … 16,392), i.e. with real FP4 inputs R-idx does not change the official bits.

**Everything after the logit is official torch arithmetic**, with the rules derived for 16 heads and probed on
GB10 (the probe scripts are in the program scratchpad, `v4mod/probe/rule_probe*.py`, not in the repository;
`check_official.py` re-gates every rule from the repository by running the official torch functions on the same
inputs as the Mirage kernels):

| Rule | Result | Evidence |
| --- | --- | --- |
| head sum, c = 1 | lane tree: s_h = 0 + x_h; s_h += s_{h+8}; += s_{h+4}; += s_{h+2}; s_0 + s_1 | 3,000 tie-targeted launches: 0 mismatches (ilp4 model: 739) |
| head sum, c ≥ 2 | 4 accumulators acc_i = (((0 + x_i) + x_{i+4}) + x_{i+8}) + x_{i+12}, ((acc0 + acc1) + acc2) + acc3 | > 3.7M tie-targeted columns, t = 2 … 1,048,576: 0 mismatches (lane tree: 255K at t = 1M) |
| products | x = bf16(relu(logit) · bf16(w · 2^-6)), relu keeps NaN | torch `relu_`, `mul` with opmath float |
| all-reduce | bf16(float(a) + float(b)) = the exact sum rounded once (2 ranks) | NCCL bf16 sum; double rounding is innocuous for bf16 via fp32 |
| top-k set | key desc, then index asc for ties (TopKTypeConfig<bf16>: NaN highest, −inf lowest); the final list is sorted by position, so only the set matters | 40 tie-heavy vectors c = 513 … 1,048,001 incl. −inf: 0 mismatches |
| candidate blocks | same set rule over block keys; NaN blocks are selected and then dropped (NaN > −inf is false) | official `select_candidate_blocks`, tie/NaN/±inf stress |

The existing Plugin reduction (`deepseek_v41_reduce_index_scores`, sequential over heads with `fmaxf` relu)
matches the official order only by accident of the data; it must be replaced by these kernels.

## 3. Kernels (C ABI, all asynchronous, capture-safe, allocation-free)

Per decode step of an index-source layer (both ranks run the same code on their own GPU):

```
mirage_v41_indexer_partial_scores          rank partial, 16 heads, c rows      (layers 2, 8, 14, 20)
  or ..._partial_scores_candidates         candidate rows only (<= 16,384)     (layers 24, 28, 32, 36)
NCCL bf16 all-reduce (single GPU: mirage_v41_indexer_add_partials)
mirage_v41_candidate_blocks                                                    (layer 20)
mirage_v41_index_topk                      ascending positions, count = min(512, c)
mirage_v41_attention_list                  per layer (sources and reuse layers), translated rows
mirage_v41_sparse_attention (the CSA2 twin, 32 heads in one call) or the CSA2 cubin (2 x 16 heads);
                                           topk = the exact list length
```

On the rank-local Plan's state (every array in its own buffer) `mirage_v41_decode_layer_scores` and
`mirage_v41_decode_layer_attend` run this sequence for one layer around the caller's all-reduce, with the
two-base twin (sections 5 and 9).

- Scoring, decode: 64-row key tiles (8 warps = 4 m-tiles × 2 head n-tiles), query fragments in registers,
  double-buffered `cp.async`; memory-bound at ~210 GB/s (1M rows: 256 MB in 1.2 ms).
- Scoring, M rows (prefill, V5): a CTA stages 16 queries (8 when fused) in shared memory and streams 4 key tiles;
  every warp runs the same pinned chain and reduces its 16 heads in registers (warp shuffles in the official order),
  so no product tile is materialized: 35–38 TFLOPS per rank, 38–43 fused (section 7).
- **Both ranks fused** (`mirage_v41_indexer_scores[_candidates]`): both ranks' partial sums and their BF16 add in
  one pass over the keys, bit for bit `add_partials(partial(r0), partial(r1))`. It lets one GPU produce the
  all-reduced score of any slice of rows or queries (section 8).
- Selection (`topk_v41.cuh`): ≤ 16,384 elements (by capacity) → one fused CTA (keys in shared memory, one
  launch); larger → radix select over up to 96 CTAs (high-byte histogram, low-byte histogram, collect, finalize
  with an ordered merge and a bitonic sort). Candidate-compact selection handles the pathological "fewer than k
  finite candidates" case (implicit −inf positions filled by position), exactly as the masked official vector.
- Lists: `mirage_v41_attention_list(topk, …, window_row_offset, compressed_row_offset, …)` emits the official order
  as physical row indices relative to the `kv` pointer given to the attention kernel (see section 5).

## 4. Per-rank state (design 3.6) and Rule H3

`mirage_v41_state_layout(N)`: one allocation, offsets multiples of 4096, KV rows 1024 B:

| Region | Shape | N = 131,072 | N = 1,048,576 |
| --- | --- | ---: | ---: |
| window rings, layers 0–39 | 40 × [128, 512] bf16 | 5.24 MB | 5.24 MB |
| compressor tails, sources 2/8/14 | kv, score [2, 512] fp32 each | 24.6 KB | 24.6 KB |
| compressed KV 2/8/14 + 20 | [N/2, 512] × 3 + [N, 512] bf16 | 335.5 MB | 2.68 GB |
| index K 2/8/14 + 20 | [N/2, 128] × 3 + [N, 128] bf16 | 83.9 MB | 671 MB |
| **total** | 3,200 B per position | **0.42 GB** | **3.36 GB** |

- Rings: position q at slot q % 128. Tails: `kv_state`/`score_state` (reset 0 / −inf, `mirage_v41_state_reset`).
- KV and index K are **append-only**: row g is written once by the step completing group g and depends only on
  tokens < (g + 1)·r. Truncation to P = `set_position(P)`; a **checkpoint is the first 5,267,456 bytes**
  (rings + tails, contiguous: `mirage_v41_state_checkpoint` / `_restore` are one copy each).
- Decode workspace (`mirage_v41_decode_workspace`): scores 2 B/position (capped: 2 MiB at 1M), candidate compact
  32 KiB, lists, fixed selection scratch and the twin's 80 KiB: **3.3 MiB at 1M**, allocated once per session slot.
- H3 caps (header): Indexer score tile ≤ 256 MiB, block maxima ≤ 64 MiB (2 B per block and query: prefill tiles
  of ≤ 256 queries at 1M). No kernel allocates.

## 5. Sparse attention: the frozen CSA2 cubin, its twin and list translation

**Slot-order gate** (`v41_long_context_layer_test --only=order`, 32 heads = 2 launches, 640 entries):

| List variant vs the official order | identical |
| --- | ---: |
| compressed part reversed | 0 / 12 |
| shuffled inside 64-blocks | 1 / 12 |
| shuffled across all entries | 0 / 12 |
| window `[0..127]` (the V4-0731 legacy order) | 0 / 6 |
| window with −1 entries last (p < 127) | 3 / 6 |
| −1 padding after the list, topk = 640 | 12 / 12 |

The cubin is **not** slot-order invariant (despite the `get_window_topk_idxs` docstring): lists must be exactly
the official order, which `mirage_v41_attention_list` produces (checked element for element against the
official `get_window_topk_idxs` + sorted top-k and against V1's oracles). Padding after the list is exact in every
test, but a padded block turns an accumulator that is exactly −0 into +0, so the exact length is the contract (it
is host-known in P1).

**Row translation (no concatenation copy).** The cubin reads `kv + idx·512` with 64-bit arithmetic and only
checks `0 ≤ idx < n`; its arithmetic depends on the gathered rows and the −1 pattern, not on index values. With
the state layout above, a layer passes `kv = its ring`, `window_row_offset = 0` and
`compressed_row_offset = mirage_v41_state_row_offset(layout, layer)` (= (KV_source − ring_layer) / 1024); `n` =
offset + c. The layer oracle proves that this equals the official `cat([window; compressed])` data flow byte for
byte at every tested position up to 1,048,575, and V1's oracles confirm it on official data.

**The twin** (`cuda/sparse_attention_v41.cu`, `mirage_v41_sparse_attention`). The cubin runs one CTA per 16-head
launch and loads its 64-key blocks with 32 threads, so a 640-entry list takes ~59 µs per launch (118.6 µs per
rank-layer, 4.5 ms per token). Its generated source and SASS fix every rounding step: the 32-step score chain
seeded 0/−inf, `FMUL` by 0x3d3504f3, FMNMX maxima from −1e30, the libdevice expf (`fma.sat`, `fma.rm`, add, two
`fma`, `ex2.approx`, final `FMUL`), the 64-value sum tree of `tl::AllReduce<Sum,256,32>` then `<Sum,4,1>`,
`l = FFMA(scale, l, sum)`, the P·V chain over 4 k16 chunks per block, the sink as `FFMA(2^k, ex2, l)` and IEEE
division. The twin issues the same sequence per element and only changes the schedule: kernel 1 computes the
32-head scores of each 64-key block on its own CTA, kernel 2 (8 column slices × 2 head groups) rebuilds the
running maxima as exact prefix maxima, the block sums with the cubin's tree, and P·V for its 64 columns. Note the
cubin's two row predicates: the seed is 0 unless `idx == -1`, the row is zero unless `idx != -1 && 0 ≤ idx < n`.
Gate: 864 of 864 trap cases byte-identical (every list length 0–640, all −1, out-of-range and negative indices,
duplicates, ±0 / NaN / ±inf in q, kv and sink, huge score jumps, 1–5 queries per call), twin == cubin at every
layer oracle position, twin == V1's official `sparse_out` on every oracle row. **33.5 µs per rank-layer
(3.5× faster): 4.51 → 1.27 ms per token.**

**Two KV bases** (`mirage_v41_sparse_attention_split(sink, window_kv, split, compressed_kv, c, …)`). The
rank-local Plan keeps every state array in its own 256-aligned buffer, so the single-base row translation above
(which needs the compressed rows at a non-negative multiple of 1024 bytes after the ring) does not apply there.
The two-base entry reads entry idx < split from `window_kv + idx·512` and split ≤ idx < split + c from
`compressed_kv + (idx − split)·512`: the official list (window + split + positions, split = 1 at p = 0, else 128)
over the official concatenation, without building it and wherever the two buffers are (64-bit addressing per
base). Only the row address changes; every value and predicate is the cubin's (`n = split + c`). Gate: the 864
trap cases again with the rows split over two separately allocated, NaN-poisoned buffers (the compressed one
allocated first), split ∈ {0, 1, 64, 128, n}: 864 of 864 byte-identical to the cubin. Re-benched after this
change (`--only=bench`, 1 query, 640 entries): 32.5 µs per rank-layer for both entries, cubin 120.5 µs.

**Many queries** (`--only=rows`, prefill spans, 640 entries per query, warm): the twin's schedule is built for
one query and loses to one CTA per (query, head group), which is the cubin's schedule and V5's prefill twin:

| Queries | cubin | twin, compressed rows shared / independent |
| ---: | ---: | ---: |
| 512 | 1.18 / 3.00 ms | 3.9 / 5.05 ms |
| 4,096 | 9.4 / 23.9 ms | 31.7 / 40.4 ms (7.7–9.9 µs per row-layer) |

So prefill keeps V5's gated per-(query, group) twin (2.0 µs per row-layer). The end state is one API with
two schedules, both gated against the cubin by the same trap matrix: this multi-CTA schedule for few queries,
and a per-(query, group) schedule with per-query list lengths and two bases for many.

## 6. Gates (all zero tolerance)

| Gate | Result |
| --- | --- |
| `mirage_deepseek_v41_long_context_test` (CTest): logits vs an independent naive MMA chain (8 row counts × 3 head counts, specials), row/batch invariance, bf16(exact dot) on the FP4 grid; partial scores vs CPU (FP4 and wide-exponent data, ratios 1/2, p = 0 … 131,000, cursor/host, tiles, M-row batches incl. c = 1 rows, candidate rows); fused == partial + partial (decode, M rows, candidates); all-reduce; dense top-k (c = 1 … 1,048,001, 6 tie kinds, fused/multi-CTA/batch); candidate top-k incl. deficit; candidate blocks (c = 1 … 1,048,001, NaN/−inf blocks); lists; state; RoPE row invariance | 916 checks, 0 failures; `--negative` (perturbed sum order, tie order, pinning) is detected |
| `mirage_deepseek_v41_long_context_layer_test` (CTest): CSA2 order gate; twin vs cubin trap matrix (864 cases) and the same 864 cases with two KV bases; layer oracles for layers 2, 3, 20, 21, 24 at p ∈ {0, 1, 2, 3, 126, 127, 128, 1,026, 16,392, 65,540, 131,000, 1,048,000} (+ 1,048,575): top-k sets vs CPU model, candidates vs CPU, layer 24 compact vs dense-masked, lists vs official translated, attention bytes Mirage-state vs official concatenation, twin vs cubin; `--only=decode`: the Plan-state helper on separate buffers, both ranks emulated, layers 0, 2, 3, 20, 21, 24, 25 at p ∈ {0, 1, 2, 126, 127, 128, 511, 512, 513, 1,023, 1,024, 1,025, 1,026, 16,392, 65,540, 131,000, 1,048,000, 1,048,575}: all-reduce counts, rank partials == the raw entry, top-k and candidate states == CPU model, layer-24 compact == dense, attention bytes == the cubin over the official concatenation with the official list; `--only=split`: the S5 prefill query split (section 10) == the unsplit partial + all-reduce path, spans at p0 = 1,044,000 / 16,000 / 131,000 / 0 with CED suffixes mid-block and a rank without rows | 731 checks, 0 failures (order 2, twin 4 incl. two bases, layers 299, split 13, decode helper 413) |
| `check_official.py` (official torch functions, ctypes): layers 2/3/20/21/24 at p ∈ {0 … 4, 126, 127, 128, 511, 512, 513, 1,025, 1,026, 16,392, 65,540, 131,000, 1,048,000}: scores (both ranks, official ops on pinned logits) bit-exact, also from the fused two-rank scorer (dense and candidate rows, S5), candidates, top-k, lists; fused M-row spans (64 / 48 / 24 queries ending at 16,392 / 131,000 / 1,048,000, ratios 1 and 2) == the official decode step of every query; tie stress to c = 1,048,001; RoPE tables | PASSED; RoPE: 0 differing words of 2^20 × 64 for both kinds |
| `check_v1_oracle.py` on V1's official-reference oracles (`/data/mirage/oracles/v41/v1/long-position/v4c-*`, owner policy, 3 decode steps from p, tie fraction 0.5): layers 2–3 and 20–24 at p ∈ {1,026, 16,392, 65,540, 131,000, 1,048,000}, R-idx and einsum runs, repeats, plus layer 14: rank partials, all-reduced scores, candidates, top-k, lists, twin on V1's gathered rows, gathered rows of the Mirage list over the rebuilt state, end-to-end attention bytes | every owner run PASS (54 checks per layers-2/3 run, 132 per layers-20–24 run, 33 per layer-14 run); the official stale-read runs differ only on layer 2's even rows, as expected |

On FP4-grid inputs the pinned logits equal the official einsum, so the einsum oracles pass too: R-idx does not
change the official bits of real (FP4-simulated) Indexer inputs.

## 7. Cost per token and per prefill tile (one rank, GB10)

Decode (`--only=bench`, L2-cold medians, non-graph; NCCL not included):

| Context | scores 2/8/14 | top-k 2/8/14 | scores 20 | cand. 20 | top-k 20 | scores 24.. | top-k 24.. | list | **long-context part** | attention: cubin → **twin** (38 layers) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16K | 3 × 24 µs | 3 × 16 | 44 | 8 | 20 | 4 × 44 | 4 × 22 | 38 × 3.8 | **0.60 ms** | 4.51 → **1.27 ms** |
| 64K | 3 × 79 | 3 × 37 | 139 | 35 | 37 | 4 × 46 | 4 × 22 | 38 × 4.0 | **0.98 ms** | 4.50 → **1.27 ms** |
| 128K | 3 × 138 | 3 × 37 | 213 | 45 | 37 | 4 × 45 | 4 × 22 | 38 × 3.8 | **1.23 ms** | 4.50 → **1.27 ms** |
| 1M | 3 × 643 | 3 × 53 | 1,243 | 68 | 78 | 4 × 47 | 4 × 22 | 38 × 3.8 | **3.90 ms** | 4.51 → **1.27 ms** |

With the twin the whole attention side costs 1.9 / 2.3 / 2.5 / 5.2 ms per token at 16K / 64K / 128K / 1M
(3.2 ms less than with the cubin). Estimated NCCL all-reduce of the scores (Worker down, not measured): 1 + 1 + 1
+ 2 MB + 4 × 32 KB at 1M ≈ 0.25 ms of bandwidth + 8 × ~25 µs latency ≈ 0.45 ms/token (0.2 ms at 128K). The
long-context part stays inside the design budget (+1.5 ms at 64K, +3 ms at 128K, +12 ms at 1M).

Prefill tiles (`--only=prefill`, warm, ratio 1; FLOP = 2 · T · (rows − T/2) · 16 · 128 per rank):

| T queries | rows | 1 rank | fused (2 ranks) | top-k (T queries) | candidate blocks (T queries) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 8,192 | 2.96 ms (34.9 TFLOPS) | 5.42 ms (38.0) | 1.19 ms | 0.34 ms |
| 4,096 | 32,768 | 13.9 ms (37.0) | 26.6 ms (38.7) | 5.31 ms | 2.48 ms |
| 1,024 | 131,072 | 14.7 ms (37.3) | 25.5 ms (43.0) | 4.75 ms | 1.50 ms |
| 128 | 1,048,576 | 14.6 ms (37.8) | 25.5 ms (43.1) | 5.91 ms | 2.09 ms |

## 8. Options (numerics unchanged)

1. **Use the twin** for every sparse-attention call (decode and M-row): gated byte for byte against the cubin and
   against V1's official outputs; saves 3.2 ms per token. *Adopted (lead, 2026-09-30): the decode kernel of V3
   and the per-row instance wherever V5 runs the same op.*
2. **Split the Indexer across the ranks instead of all-reducing scores** (*approved for 1M context: the prefill
   query split of section 10; the decode key split is deferred*). The BF16 score all-reduce moves
   Σ_p c_p × 2 bytes per index source: in prefill that is ≈ 2.5 · N² bytes per prompt (layer 20: N², layers 2/8/14:
   N²/2 each) — 41 GB at 128K (≈ 1.9 s over RoCE) and 2.75 TB at 1M (≈ 125 s). With both ranks' Indexer heads on
   each rank (replicate the index `wq_b` and `weights_proj`: ≈ 5.5 MB per index source, 44 MB per rank; or exchange
   index q + weights, 4 KB per query and rank), each rank computes the *all-reduced* score of half of the queries
   with `mirage_v41_indexer_scores` (the same bits) and the ranks all-gather only the top-k lists (2 KB per query):
   ≈ 0.25 s instead of 1.9 s at 128K. In decode the same entry scores half of the columns per rank and the halves
   are all-gathered: half the index-K reads (1M: 3.1 → 1.55 ms per token).
3. **FP4 index-K storage** (E2M1 + E8M0 per 32, lossless because index keys are FP4-simulated): 3.8× fewer
   index-K bytes (1M: ~2.3 ms per token), a state-layout change for V2/V5/V11.

## 9. Integration notes (V2, V3, V5, V11)

- V3 (seam `launch_attention_tp2`, decided by the lead: mandatory): for every attention layer 0–39 fill a
  `MirageV41DecodeLayer` from the Plan's buffers and run

  ```
  mirage_v41_decode_layer_scores(&layer, &buffer, &count, stream);
  if (count > 0) activation.all_reduce_bf16(buffer, buffer, count, stream);   // in place
  mirage_v41_decode_layer_attend(&layer, stream);                             // -> layer.out
  ```

  It replaces `deepseek_v41_tp2_index_scores` / `score_index_513` + `reduce_index_scores` (sequential 16-head
  sums: not torch's order), `launch_index_logits`, `reindex_topk_513`, `full_topk`, the `combined_kv` copies and
  the two cubin launches, and it has no position limit up to the Plan's N. Inputs: the window slot of step p and
  (kv sources completing a group) compressed KV / index-K row g already written; q after RoPE; on index sources
  the index q after RoPE and `quant_index_k_inplace` (the FP4 simulation) and the **raw** `weights_proj` output
  (the 2^-6 is applied inside: no `scale_index_weights`); `out` is before the inverse RoPE. State: `window_kv` =
  the layer's ring, `compressed_kv` / `index_k` = the kv source's arrays, `topk` = the index source's
  `index_topk` [1, 512] (reuse layers read it in the same step), `candidates` = `state.layer.20.candidates`,
  int32 [1, 2049] in V2's v2b Plans = blocks[2048] + count, the helper's layout. Workspace:
  `mirage_v41_decode_layer_workspace_bytes(N)` = 389,376 B at N = 65,536, 635,136 B at 131,072 and 3,486,464 B
  at 1,048,576; the v2b Plans declare 8 MiB for every attention kernel at every capacity (4 MiB BLAS + ~224 KiB
  of V3's own buffers without `combined_kv` + the 1M helper), so the Plugin's `small_attention_workspace` is
  8 MiB too. Index q and weights are read only when an index source selects (c > 512); below that the caller
  may skip the index q GEMM and the `weights_proj` gemv.
  Rotate compressed row g with table row g·r (= p + 1 − r at the completing step). Gate:
  `v41_long_context_layer_test --only=decode`.
- V5: every M-row entry takes per-query positions (`position + s`) and reproduces the decode step of each row
  (c_s, head-sum rule of c_s, candidates of that row); tile queries × columns within the H3 caps; the fused entry
  removes the score all-reduce in S5 (section 10). Sparse attention over spans stays on V5's per-(query, group)
  twin: at many queries it is ~3.4× faster than the decode twin's schedule (section 5). Moving it behind
  `mirage_v41_sparse_attention_split` as the many-query schedule (per-query list lengths, two bases) is a
  post-S3 follow-up.
- V2: the Plan's separate state buffers work as they are with the helper (the single-allocation layout of section
  4 is optional); done in v2b: 8 MiB attention workspace at every capacity and `state.layer.20.candidates` as
  int32 [1, 2049]; the YaRN literal can also be generated on the device (`mirage_v41_rope_table`, byte-exact).
- V11: checkpoint = rings + tails (5,267,456 B; with the Plan's separate buffers: the 40 rings and 6 tails); the
  candidate set and every list are per-step scratch.

## 10. S5: the prefill Indexer split across the ranks (approved 2026-10-01, for 1M context)

**Why.** Every index source all-reduces its BF16 score vector: per decode token Σ c × 2 B (1M: 1 + 1 + 1 + 2 MB
+ 4 × 32 KB ≈ 5.1 MB, ≈ 0.45 ms with latency) and per prompt ≈ 2.5 · N² bytes in prefill (15K: 0.56 GB ≈ 26 ms;
64K: 10.7 GB ≈ 0.5 s; 128K: 41 GB ≈ 1.9 s; 1M: 2.75 TB ≈ 125 s). The prefill term is what 1M context cannot
afford; the decode term is ~0.5% of a token and stays.

**Principle.** The fused scorer (`mirage_v41_indexer_scores[_candidates]`) produces the all-reduced score from
both ranks' 16-head inputs in one pass, bit for bit `bf16(partial(r0) + partial(r1))` (gated, and gated against
the official functions, section 6). A rank that holds both ranks' index q and weights computes the official
all-reduced score of any row locally; only selections (positions) cross the link, never scores, so the
collective carries no arithmetic.

**Invariant (CED-safe).** A full row at absolute position p is scored by rank **owner(p) = (p / 2048) mod 2**, at
every layer and in every span. Layer 20's candidate blocks are never exchanged, and under CED the full rows of a
layer are a per-layer suffix (layer 20's cone ~2,414 rows, layer 24's ~1,906, ...), so a split by "half of this
layer's full rows" would hand a row to different ranks at layers 20 and 24 and read stale candidates. With the
position rule the rank that scores row p at layer 24 is the one that computed its layer-20 candidates; each rank's
rows are contiguous runs (at most two per span of ≤ 4,096 rows, at most 2,048 rows per rank and span).

**Data flow per index source and span** (V5, `prefill_indexer_v41.cu`):

1. The owned rows: the full rows with owner(p) == rank (one or two runs; possibly none).
2. Per run: index q and raw weights for **both** halves (heads 0–15 with rows [0, 2048) of `wq_b`, heads 16–31
   with rows [2048, 4096); the FP8 GEMM twin, index RoPE and FP4 simulation once per half, gemvx once per half),
   as two separate [rows][16][128] / [rows][16] arrays (the fused ABI's per-query stride is 16 heads); then the
   fused scorer over the run's tiles, [layer 20: `candidate_blocks`], [24/28/32/36: candidate rows of the same
   rank], `index_topk` into the lists.
3. Pack the owned rows' lists at `data + rank · part_bytes`, part_bytes = max(n0, n1) · 2,048 (both ranks know
   n0, n1 from the positions); one in-place byte all-gather (`MirageV41AllGather`, V8's
   `CollectivePort::all_gather`); unpack the other rank's rows into the lists. Attention (32 heads per rank)
   then runs on every full row as before; the WO-B all-reduce is unchanged.

**Package (V2, v2d).** The 8 index sources (2, 8, 14, 20 `full`; 24, 28, 32, 36 `reindex`) bind one full
replicated view per tensor instead of the `.rank{r}` halves: `resident.layers.L.attn.indexer.wq_b.weight` e4m3
[4096, 1280], `.wq_b.scale` ue8m0 [128, 40] (32 × 32 blocks), `.weights_proj.weight` bf16 [32, 5120] (raw), all
in the official head order; +22,302,720 B per rank (44.6 MB of index projections per rank). Their attention
kernels become `deepseek_v41.attention.{full,reindex}.tp2_local_h16x2_index32.v1` (old ids deleted). The decode
(V3) reads only its own half at `wq_b + r·2,621,440 B`, `scale + r·2,560 B`, `weights_proj + r·163,840 B`, so its
bits do not change; the decode keeps its per-layer score all-reduce (no key split, below).

| Owner | Change | Gate |
| --- | --- | --- |
| V2 | v2d Plan/Packages as above (no Expert or Engram rebuild) | Plan tests; rank audit = official shard + the other halves |
| V3 | the `index32` ids, full-shape validation, own-half offsets; `LoopbackCollective::capacity_words` = 2^21 (a 1M decode score all-reduce is 2^20 elements, a list-gather part up to 2^20 words; NCCL is unaffected) | C1 frozen bits, generation16, W2 92eecee1/18524 on v2d |
| V5 | the query split above; `MirageV41IndexerOps` partial → fused entries; `MirageV41PrefillAttentionV1.rank`, `.all_gather` | prefill rows == decode steps with the split on, two ranks emulated: long positions, a span with two runs on one rank, a CED suffix starting mid-block (n0 ≠ n1), layers 20 → 24 |
| V8 | bindings of the full views, `rank`, the `attention_gather` hook, port comments (v8d, reviewed) | layer-major == scalar stepwise with the split on, loopback (16384:4096 with CED: layer 24's cone lies in one block, n0 = 0), then TP2 |
| V4 | `check_official.py`: fused == official all-reduced scores at the 17 positions to 1,048,000 (dense and candidate rows) and fused M-row spans == the official decode step of every query (to p = 1,048,000); `v41_long_context_layer_test --only=split`: the split (owner rule, runs, rank-local candidates with the other rank's copies poisoned, gathered lists) == the unsplit partial + all-reduce path at spans up to p = 1,048,095, CED suffixes mid-block, a rank without rows; `check_v1_oracle.py` (its scores check is the fused scorer) on V1's 32 long-position sets; review of every module patch | all PASSED (2026-10-01); check_v1_oracle: every owner run PASS |

**Decode key split: deferred.** Exact (S ⊆ top-k(H0) ∪ top-k(H1) for the total order key desc, position asc, and
the same over block keys with a split at a multiple of 8), but it needs merge kernels, a second exchange per
index layer and a V3 restructure, for ≈ 2 ms per token at 1M (index-K reads 3.1 → 1.55 ms, all-reduce ≈ 0.45 ms)
out of 75–90 ms.

**What 1M cold prefill costs afterwards (per rank, both ranks in parallel).**

| Term | Before | After |
| --- | ---: | ---: |
| BF16 score all-reduce (2.5 · N² B over RoCE) | ≈ 2.75 TB ≈ 125 s | — |
| top-k list gathers (8 sources × N rows × 2 KB, half per direction) | — | ≈ 8 GB per direction ≈ 0.4 s |
| Indexer scoring compute (scores written as they are computed): 1.25 · N² (query, key) pairs over both ranks (layer 20: N²/2, sources 2/8/14: N²/4 each) × 8,192 FLOP, half per rank, at the fused 43 TFLOPS | ≈ 130 s | ≈ 130 s |
| candidate / top-k passes over the score tiles (≈ 1.4 TB read per rank) + selection | ≈ 10–25 s | ≈ 10–25 s |

So the Indexer costs **≈ 140–155 s per 1M cold prompt** after the split (≈ 265–280 s before), on top of the
linear per-row work (projections, sparse attention, Experts, the 32,768-row super-chunk Expert passes), which is
≈ 8× a 128K cold prompt. With the design's 128K estimates (P1 ≈ 84 s, P2 ≈ 45 s; replace them with the measured
128K TTFT) that is **≈ 8 × 84 + 150 ≈ 820 s ≈ 14 min** for a 1M cold prompt with CED off. With CED on (P2) layer
20's and layers 24–36's Indexers score only the cone rows, so the O(N²) term shrinks to the ratio-2 encoder
sources (0.75 · N² pairs: ≈ 80 s + ≈ 10 s), **≈ 8 × 45 + 90 ≈ 450 s ≈ 7.5 min**. Later turns pay only their new
tokens (prefix reuse). The remaining O(N²) term is compute; the next lever is an exact FP8/FP4 tensor-core
scorer (the inputs are on the FP4 grid), which needs a per-element exactness proof and is its own item.

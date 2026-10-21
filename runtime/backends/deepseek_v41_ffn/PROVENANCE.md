# DeepSeek-V4.1 native artifacts

- Target: `deepseek-ai/DeepSeek-V4.1-Flash`
- Revision: `dba1be0a40aa45a94ad051997016db3960a90277`
- GPU contract: `sm_121`, NVIDIA GB10
- FP4 and FP8 GEMM/quantize cubins: frozen from the admitted TileLang-generated
  sources under `reports/deepseek-v41-flash-admission-20260919`.
- Layer-24 Indexer query GEMM: frozen from the same pinned official kernel;
  its generated-source and combined AOT receipts are under
  `native-layer24-reindex/aot`.
- Glue and Reindex kernels: Mirage-owned CUDA sources in `cuda/glue.cu` and
  `cuda/reindex.cu`, compiled AOT during build.
- TileLang license: copied into the build output as
  `LICENSES/TileLang-Apache-2.0.txt`.

Every imported cubin is SHA-256 gated by `CMakeLists.txt`; the online Plugin
loads embedded ELF cubins only and performs no JIT or weight repack.

2026-09-22: the Mirage-owned base-RoPE kernel now follows the pinned provider's
FP32 positive-pow, reciprocal, then position-multiply order. This replaces the
algebraically equivalent negative-pow expression without importing source or
changing the Plugin ABI. The [continuation evidence](../../../reports/deepseek-v41-flash-admission-20260919/prefill-decode-state/README.md)
records the provider/cubin identities, first divergent element and regression gates.

Historical fixed-two-chunk artifact: `cuda/glue_c16.cu` admitted C16 at
position 16: absolute causal indices and candidate masks, without changing
the original position-zero arithmetic. Two independent sm_121 AOT builds
produce SHA-256
`27a00a00150342a6776b61fd346cda197243e7ae1bea751a102ac4798efa3694`
(30,416 bytes, one ELF, no PTX). The private Plugin appends window/compressed
state and reuses the no-longer-live MHC `flat` scratch on the same stream;
workspace and Package/Plugin ABI v1 remain unchanged. This artifact identity
is not itself numerical qualification of repeated chunks.

2026-09-23: the aligned-C16 candidate supports every aligned start within the
existing 512-position implementation limit. It stages old ring rows before
commit and keeps per-query window index order. Its block-level candidate mask
matches the pinned provider's partial-newest-block rule. The new CMake-gated
34,272-byte sm_121 ELF has SHA-256
`b73fdc0c387fd4f0e059ea7aeab3df526a117cb46f9d72ce5b54d8f6e79e6bfa`;
two independent compilations agree, with no PTX and four expected CUDA entries.
This is Mirage-owned glue; upstream operators and licenses are unchanged.
[The aligned evidence](../../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/README.md)
separates passed primitive/native-replay checks from pending full-model gates.

2026-09-24: the model-private C16 Owner subset now groups rows with the same
Expert ID and passes their original FP8/FP4 operands to the already-admitted
up/down cubins with `M≤16`; C1/C2 keep the prior path. Mirage-owned glue packs
rows, applies the same weighted SwiGLU arithmetic, and scatters FP32 partials
in ascending Expert-ID order. No Package/Plugin ABI or online repack changed.
The `glue.cu` source SHA-256 is
`8b664120979a684d9878cddca28f49ded9a9017022ddfd170754912c38cd885b`;
two independent `sm_121` cubins match at
`7b27f3de25d722965adbfc79a155a58dd6b42fce962c9b450749ef94808f1053`
(one ELF, no PTX). The Owner-subset C1/C2/C16 Oracle, OwnerExecutor C16 gate,
CUDA memcheck and complete 40-layer C16 final-output hashes pass. Full details
and the measured end-to-end gain are in the
[performance evidence](../../../reports/deepseek-v41-flash-admission-20260919/aligned-prefill/grouped-state-only-performance.md).

2026-09-24: Mirage-owned `cuda/reindex.cu` source SHA-256
`f3a3f87c81aa062bcfd9401a165ca0044f40f925a2b8bb903b56f2a16be23532`
adds a bounded count/stride reduction entry for 512+1 Indexer scoring.
Two independent fixed-toolchain `sm_121` cubins are byte-identical at
`b81b30876ec5f46b7f4f7e334321e23249a531673a9dd7ed8a41bc7b919cb135`;
the CMake-generated cubin and embedded header match that hash. The ELF has
four expected CUDA entries and no PTX. Worker directly loaded the new cubin
and reproduced the pinned layer-24 global BF16 score byte-for-byte with
512+1 reduction. The separate full-model candidate SHA-256
`ed13c5d3e203e5a13b25ed177f9e046450bbb8e1945dfc2c543a9d96fddb45ef`
also passed the fixed 513-input cold/reset numerical gate: its full native
diagnostic directories are byte-for-byte equal to the prior candidate and
the position-512 official reference artifacts are exact. Its own complete
cold/reset CUDA memory gate exited 0 with zero errors, zero leaked bytes and
sanitized numerical outputs byte-for-byte equal to the ordinary run. This
bounded result still does not grant arbitrary long-context admission.

2026-09-29: Mirage-owned `cuda/fp8_gemv_m1.cu` (source SHA-256
`6d6da49f3ca1704621683a84529dfb58f845d908bc773aa9e7a57474fb2ddd7b`) is an
M=1 twin of the eight admitted `fp8_gemm_kernel__kernel` cubins (shared_up,
shared_down, q_a, q_b, kv, wo_b, index_q, engram_wkv). Their SASS is one
template: per 32-wide K block a zero-accumulator `QMMA.16832.F32.E4M3.E4M3`,
`t = FMUL(sa, C)`, `acc = FFMA(sb, t, acc)`, then `F2F.BF16.F32`; the twin
issues the same instruction sequence per column with the same fragment slots
and only changes the schedule (8-column warp tiles, deep `cp.async` rings,
optional K split with an in-order per-column FFMA chain). It is compiled into
the Plugin library (no embedded cubin) and used for `tokens == 1` on exactly
those eight (N, K) shapes unless `MIRAGE_V41_AOT_FP8_GEMM` is set; prefill,
other shapes and misaligned pointers keep the admitted cubins.
`tests/v41_fp8_gemv_test.cu` loads the SHA-256-pinned cubins from this
evidence tree and requires every BF16 output bit to match on random, edge
encoding, outlier, zero/subnormal, cancellation and extreme-scale inputs
(NaN/Inf/zero/subnormal outputs included), plus a shared-expert Plugin A/B
with and without the environment switch. Full-model regression gates with the
twin enabled are still to be run.

2026-09-29: Mirage-owned `cuda/fp4_gemv_m1.cu` (source SHA-256
`0db018be143b927402be0e7db2e3b1bd6058435475b51a4376a763e202e9adfb`, header
`cuda/fp4_gemv_m1.cuh` `eadfcef8e30e8eb41da78d889b3b0032522c5a7ce8438648d0261922719aee04`)
is an M=1 twin of the admitted routed-expert `fp4_gemm_kernel__kernel`
cubins `gemm_up` (N=2304, K=5120) and `gemm_down` (N=5120, K=2304). Their
SASS: FP4 E2M1 codes widened through half/float to FP8 E4M3
(`F2FP.SATFINITE`, exact, -0 -> 0x80), per 32-wide K block a zero-accumulator
`QMMA.16832.F32.E4M3.E4M3` with the token in A row 0, UE8M0 -> float as
e<<23 with e=0 -> 0x00400000 and e=255 -> 0x7fff0000, `t = FMUL(sa, C)`,
`acc = FFMA(sb, t, acc)` in K order from +0 without FTZ, then `F2F.BF16.F32`.
The twin issues the same MMA with the same fragment slots and the same
scalar sequence; it only changes the schedule (one warp per 8 columns over
the whole K, 128 B per row per step loaded to registers two steps ahead and
transposed through shared memory, activation staged per CTA). One launch
computes all 12 gate/up GEMVs of a token, another all 6 down GEMVs together
with the Plugin's memset + ascending-expert `add_bf16_to_fp32` into rank 0 /
rank 1 + `add_fp32`. The cubin is built from source with the glue flags and
pinned by `MIRAGE_V41_FP4_GEMV_CUBIN_SHA256`
(`65fcbacbfa3bd53fb55885a933efbeb1b29422c4bc53a2bc842632b4b144ae93`); the
routed Plugin uses it for `tokens == 1` without per-expert traces unless
`MIRAGE_V41_AOT_FP4_GEMM` is set (quant_hidden, weighted SwiGLU and
quant_swiglu stay the admitted kernels; quant_swiglu runs once with rows=6).
`tests/v41_fp4_gemv_test.cu` checks the SHA-256 of every admitted cubin it
loads and requires every output bit to match the admitted gemm_up /
gemm_down / glue / quant sequence (single, batched, combine and the whole
routed stage) on random, outlier, zero/subnormal-input, underflow, overflow,
special-scale and NaN-activation data, with a negative control. Full-model
regression gates with the twin enabled are still to be run.
The dual-node owner-subset entry (`launch_routed_owner_subset`) uses the
same twin sequence for `tokens == 1` (0-6 routes of one owner, ascending
expert id, weighted-SwiGLU slot `ordinal % 6`, one FP32 partial: the
combine's final `rank0 + (+0)` returns rank0 bit for bit because rank0,
built by FADD from +0 without FTZ, is never -0) unless
`MIRAGE_V41_AOT_FP4_GEMM` is set; the test compares the partial bytes of
both instances for both owners and every route count.

2026-09-30: Mirage-owned Engram row service `src/engram_rows.cpp` with header
`include/mirage/backends/deepseek_v41_ffn/engram_rows.hpp` (module V9). It adds
no kernel and no cubin: rows are read unmodified from the two official
safetensors shards (layer 1: `model-00047-of-00048`, layer 14:
`model-00048-of-00048`) with io_uring O_DIRECT reads of the 512 B-aligned span
around each 256 B weight row and 8 B scale row, and are copied into the Engram
node's existing staging layout. Hash IDs come from a CPU twin of the pinned
`inference/engram.py` `NgramHashState` (text tokens). `tests/engram_rows_gate.cu`
feeds the service's rows through the admitted `glue.cu` cubin
(`deepseek_v41_engram_dequantize_rows`, SHA-256
`7b27f3de25d722965adbfc79a155a58dd6b42fce962c9b450749ef94808f1053`) and adds
rank 1's +0 with the BF16 adder, then compares every element with the pinned
`model.py` `ParallelEngramEmbedding` run verbatim per emulated TP2 rank
(reference generator `tests/engram_official_fixture.py`, which also runs the real
two-process gloo `all_reduce`). The value + (+0) rule (-0 -> +0) is also checked
exhaustively over all 65,536 BF16 patterns.

2026-09-30: M-row prefill Engram `src/prefill_engram_v41.cpp` (C ABI
`include/mirage/backends/deepseek_v41_ffn/prefill_engram_v41.h`, module V9). It
adds no kernel: it launches the admitted `glue.cu` Engram dequant and gate
kernels (gate at the C1 geometry, 128 threads per (row, copy), in place), the
admitted Engram act_quant cubin and the admitted Engram wkv cubin with runtime M
(grid 200 x ceil(M / 32)). `tests/prefill_engram_gate.cu` requires every row to
equal the C1 decode step (both the M=1 FP8 twin and the admitted cubin at M=1) in
dequantized rows, kv, gates and output, at M in {1, 17, 256, 4096}, on real rows
and weights of layers 1 and 14.

2026-09-30: long-context decode (module V4; contract and gates in
`docs/plans/deepseek-v41-long-context.md`). Mirage-owned CUDA sources, compiled
into the Plugin library and into `libmirage_deepseek_v41_long_context.so`
(static CUDA runtime, for the official-reference hook); no cubin is embedded:
`cuda/indexer_score_v41.cu` (contract R-idx: the V4-0731 R-idx/1 pinned logit,
then the official relu / 2^-6 weights / 16-head torch sum order / BF16
all-reduce), `cuda/candidates_v41.cu` (select_candidate_blocks),
`cuda/long_context_v41.cu` (top-512 sets, attention lists, state layout,
decode workspace, RoPE tables), `cuda/sparse_attention_v41.cu` (multi-CTA twin
of the admitted `csa2.cubin` sparse_attn: the same instruction sequence per
element read off its generated source and SASS -- libdevice expf, the
tl::AllReduce sum trees, the FFMA l recurrence, IEEE division -- scheduled over
64-key blocks and 64-column slices), `cuda/topk_v41.cuh`, `cuda/lc_common_v41.cuh`.
The 16-head sum order and the top-k tie set were probed on GB10 with torch
2.13.0+cu130 (mirage-build-env:20260914); `check_official.py` gates every entry
against the pinned `inference/model.py` functions and `check_v1_oracle.py`
against V1's official-reference layer oracles. The admitted CSA2 cubin is
unchanged; `tests/v41_long_context_layer_test.cu` gates its slot-order
(in)variance, the twin against it (trap matrix, zero byte differences) and the
zero-copy row translation over the state layout. The twin's two-base entry
(window ring and compressed KV in separate buffers) changes only row addresses
and passes the same trap matrix; `cuda/decode_layer_v41.cu` composes these
entries into one layer's decode step over the rank-local Plan's state (no new
arithmetic; gated by `--only=decode` against the cubin over the official
concatenation).

2026-09-30: `cuda/router_top6.cuh` (the parallel Router the Plugin embeds and
the prefill FFN compiles) now orders the six Experts as CUDA
`torch.topk(k=6, sorted=True)` does, per module V1's derivation
(`runtime/experiments/deepseek_v41/official_reference/indexer_order.py`
`router_order`): radix-key selection (strictly greater keys in ascending id,
then ties in ascending id) and the SortUtils `bitonicSort<32>` with
`GTOp<float, true>`, so tied selection scores no longer come out lower id first
(the order is the FP32 order of the weight-normalisation sum; the p513 route
swaps at positions 463/511). Scores, selection scores and the weight arithmetic
are the admitted glue kernel's; -inf selection scores are now selectable as in
torch, NaN stays never selected (fail closed). The source-built cubin is pinned:
`MIRAGE_V41_ROUTER_TOP6_CUBIN_SHA256`
`939cf082e6b72a3a50dbb24f776b1512dfaddc1603f84350b74dd2185730b1e9`
(mirage-build-env:20260914, two independent builds agree).
`tests/v41_router_top6_test.cu` compares ids and weights with a CPU model of
torch's topk on 145,408 rows (87,608 with ties: all-equal rows, 2..7-way ties
at the cut, twin Experts, two-value alphabets, +0 ties, -inf biases), and scores,
selection scores, the selected set and same-order weights with the admitted
kernel; tie-heavy GPU rows were also checked with V1's `router_order` itself
(3,584 rows, 0 mismatches).

2026-09-30: M-row prefill FFN side (module V6), `cuda/prefill_ffn_v41.{cu,cuh}`,
Mirage-owned, compiled into `mirage_deepseek_v41_prefill_ffn` (no cubin
embedded; -O3 without fast math like the glue). Every row equals the C1 decode
FFN of that row: the Router logits are the V4-0731 decode-order gemvx twin
(`backends/deepseek_v4_ffn/src/prefill_gemvx.cu`, compiled into this TU with
renamed C entries; the V4.1 decode's `cublasGemmEx(T, N, 384, 1, 5120, BF16,
BF16, FP32, COMPUTE_32F_PEDANTIC)` was probed on GB10 to be the Tx = 32 chain
for workspaces 0 / 4 MiB / 32 MiB) and the selection `router_top6.cuh`; the
Experts are a W4A8 grouped GEMM with the admitted `fp4_gemm_kernel` per-element
chain (FP4 -> E4M3 by the decode twin's table, a zero-accumulator
`QMMA.16832.F32.E4M3.E4M3` per 32-wide K block, `t = FMUL(C, sa)`,
`acc = FFMA(t, sb, acc)` in K order, BF16), the glue weighted SwiGLU (same source
and flags: the `1.0F + expf(-g)` contraction into the exp's final FFMA is
checked in SASS), the TileLang `act_quant_kernel` arithmetic (1x32, UE8M0) and
the owner-subset decode's ascending-id FP32 accumulation; the shared Expert uses
the same chain on FP8 weights (32x32 blocks) and the unweighted glue SwiGLU;
finish is the glue `ffn_finish` arithmetic. The A-row / B-column MMA slot
invariance the grouping relies on was probed on GB10 (4,096 cases x 128 slot
placements with edge codes and NaN / Inf neighbours, 0 differences).
`tests/v41_prefill_ffn_test.cu` compares per row with the decode path (cuBLAS
n = 1 + the embedded Router cubin, `launch_routed_owner_subset` with
tokens = 1 for both owners and 0..6 local routes, the Resident shared-Expert
node, the admitted quant / glue cubins, all 65,536 BF16 gate codes of the
SwiGLU): 0 mismatches over ~3e8 values per two rounds.

2026-10-01: the V6 prefill FFN accepts the owned Experts in arrival order
(`expert()` in any order, `launch()` per arrival batch): BF16 down outputs wait
in a ring of `max_wave_pairs` pair slots and y is still combined per row in
ascending Expert id from +0 (a pair is launched only inside the window above
the first uncombined pair), so no arithmetic changed; the test's arrival gate
compares y and the finish branch byte for byte against ascending order in one
launch (random / reverse orders, held-back low Experts, rings smaller than the
layer and than one hot Expert).

2026-10-02: small spans (verify, tiny prefill turns): `route_async` publishes the
counts, the route check status and the route ids of <= 8 rows to mapped host
memory behind a sequence flag (`route_poll` reads it without a host sync;
`route()` waits on the same publication), and `expert(id, NULL)` skips an
Expert by writing +0 into its pairs' ring slots, so the ordered combine adds
exactly +0 (partial sums from +0 are never -0). Gated byte for byte: polled
against blocking routing for 1..8-row spans, and a skipped Expert against the
same layer with its routes moved to the other owner.

2026-10-02: small-M path of the V6 prefill FFN (verify spans, tiny prefill
turns). Layers whose owned Experts hold <= 16 pairs each run `rows_gemm_kernel`
instead of the grouped GEMM, and shared Experts of <= 16 rows do the same. The
kernel uses the decode twins' schedule (`fp4_gemv_m1.cu` warp_columns,
`fp8_gemv_m1.cu`; those files are unchanged): one warp per 8 output columns
over the whole K, weights two 8-block steps ahead. The piece's pairs sit in
MMA A rows 0..r-1 (a0/a2 rows 0-7, a1/a3 rows 8-15), the rows the twins zero,
so every output element keeps the twins' products, k slots and
`FFMA(FMUL(C, sa), sb, acc)` chain. The SwiGLU / act_quant epilogue is the
grouped kernel's arithmetic. Layers of <= 16 rows also fold expand / validate /
scan / place / zero-rows / publish into one planning CTA and combine on the
caller's stream. The path is chosen per layer from its counts only. The test
compares it with the grouped path (y, branch, every pair's gate / up / h, pair
bookkeeping, path-taken checks) and with the decode twins row by row for
w = 1..16, including one Expert in every row (A rows 8-15 from w = 9).

2026-09-30: M-row prefill attention side of one TP rank, `cuda/prefill_{attention,mhc,
compressor,indexer,sparse,wo,fp8_gemm,gemvx}_v41.cu` (C ABI `cuda/prefill_v41.hpp`,
build `prefill_v41.cmake`, module V5). It launches the admitted, SHA-pinned cubins
embedded for the Plugin wherever they are row-invariant at runtime M: glue
`deepseek_v41_hc_pre` / `deepseek_v41_rmsnorm`, `hc_split_sinkhorn`, the act_quant
cubins (hidden, q_lora, o_lora, kv in place) and the FP4 quant cubins (compressed KV,
index K). Everything else is a twin that replays, per row, the instruction sequence
of the decode kernel it replaces and only changes the schedule: the `fp8_gemm_kernel`
cubins (q_a, q_b, kv, wo_b, index q: per 32-wide K block a zero-accumulator
`QMMA.16832.F32.E4M3.E4M3`, `t = FMUL(c, sa)`, `acc = FFMA(t, sb, acc)` in K order,
UE8M0 0 -> 0x00400000 and 255 -> 0x7fff0000), the cuBLAS 13.1.1 kernels of the
decode's n = 1 calls identified with nsys and absorption-structured operands
(`dot_kernel<float,128,0>` + `reduce_1Block` for the mHC mixes; gemvx Tx 32 V 1 for
the ratio-2 Compressor, weights_proj and the batch-4 wo_a call; Tx 16 V 1 for the
ratio-1 wkv; Tx 32 V 16 for index wk), the glue `scale_mhc`, `hc_post`, RoPE and
`compressor_pool_norm` kernels, and the CSA2 `sparse_attn` cubin (same swizzles,
MMAs, butterflies, `expf` and division; two KV bases, the window ring and the
compressed cache, because GB10 allocations can be more than 2^31 rows apart). The
Indexer scorer and selection are the decode's own functions (module V4, passed as
`MirageV41IndexerOps`). `tests/v41_prefill_attention_test.cu` checks every twin
against the kernel or cuBLAS call it replaces (with the Plugin's handle state),
anchors its composed decode reference to the real Plugin C1 attention and
ffn_prepare nodes, and requires the M-row span to equal M composed C1 decode steps
of both emulated TP ranks, outputs and every state byte, for layer chains {0}, {1},
{2, 3}, {14}, {20, 21, 24} at p0 in {0, 1,000, 1,001, 20,000} and M in {1, 17, 256,
4,096}, plus split spans and CED project rows (2,494 checks, 0 mismatches).

2026-09-30: Mirage-owned `cuda/tp2_local.cu` (source SHA-256
`1f703d6fc39bcc29202140652913d6eea9a461f5cad39751380906e7245457af`) holds the rank-local half of
the embedding for the TP2 rank-local execution mode (the `*.tp2_local*` kernel
ids; design D1): `deepseek_v41_tp2_embedding` is one vocabulary half of glue.cu
`deepseek_v41_embedding_expand` (rows outside the half are +0, so the BF16
all-reduce of both ranks returns value + 0). The cubin is built from source
with the glue flags and pinned by `MIRAGE_V41_TP2_LOCAL_CUBIN_SHA256`
(`ffb0a23e3b2bd55b6b438dbc3c7d261730eab8c4de4b6f64b14731c7a7b72d35`).
`tests/v41_tp2_local_test.cu` requires every output bit of the kernel, of the
host-emulated two-rank BF16/FP32 sums and of the vocabulary-split FP32 LM head
(two M=64,640 halves against the M=129,280 GEMM) to match the admitted central
kernels. The rank-local attention runs V4's decode-layer helper
(`cuda/decode_layer_v41.cu`) for the Indexer, top-k, lists and sparse
attention. Whole-model TP2 runs of the rank-local Packages (both ranks on one
GPU, host-emulated NCCL arithmetic) reproduce the frozen C1 outputs, the
generation16 tokens and the W2 digest `92eecee1` bit for bit.

2026-10-01: S5 Indexer query split in the M-row prefill attention side (module
V5b, docs/plans/deepseek-v41-long-context.md section 10). No new kernel and no
new cubin. The full row at position p is scored by rank (p / 2048) % 2. That
rank computes the index q and raw weights of both ranks' 16 heads, each half
with that rank's decode arithmetic (the fp8_gemm twin at N = 2048, gemvx Tx 32
at m = 16), from the replicated v2d views. It then runs V4's fused two-rank
scorer (`mirage_v41_indexer_scores[_candidates]`: bit for bit the decode's BF16
all-reduce of the two partials), layer 20's candidate blocks and the top-512
lists for those rows. Finally the ranks all-gather the int32 lists; layer 20's
candidate rows stay on their owner. `tests/v41_prefill_attention_test.cu`
requires every row of two emulated ranks to equal the decode steps (each rank's
partial scores plus the emulated all-reduce), including the positions 131,000
and 1,048,000, spans with two runs on one rank and CED suffixes that start
mid-block.

2026-10-01 (V3, v3i): programmatic dependent launch (`cuda/pdl_v41.cuh`,
`cuda/pdl_launch_v41.hpp`). Every kernel of the four cubins below starts with
`MIRAGE_V41_PDL_ENTRY` (`griddepcontrol.launch_dependents` then
`griddepcontrol.wait`), so it reads nothing before its predecessor in the
stream has completed; the Plugin launches only these modules' kernels (and the
FP8 twin and V4's twin_scores / twin_pv / attention_list / topk_prefix
kernels, which carry the same entry) with programmatic stream serialization.
No arithmetic changes. New pins:
- glue (`cuda/glue.cu`): `1ce80665aab623d5fd951ea018077b4c65820e8fe0f62b0c1e46a995d3b5fed0` (was `7b27f3de…`).
- parallel Router (`cuda/router_top6.cu`): `7bdb0bb54ffba42cd76978d9aa7180ada7457d6e829251c281606f2c3aeab8e2` (was `939cf082…`).
- rank-local TP2 (`cuda/tp2_local.cu`): `ad9d69cb3bba4144afc2b719cc1da8ef4970f395cc65e488e8d3a66de3f34b0f` (was `ffb0a23e…`).
- FP4 twin (`cuda/fp4_gemv_m1.cu`): `d5186471a1e50f9be63f9df2cf584b3941b712a1c1d2b4d2e1d121fa457e127c` (was `65fcbacb…`).
The cubins are reproducible from any source path (the old glue source rebuilds
`7b27f3de…` byte for byte). MIRAGE_V41_PDL=0 restores ordinary launches.

2026-10-01 (V3, v3j): decode twins `cuda/decode_twins_v41.cu` (C ABI
`include/.../decode_twins_v41.h`), compiled into the Plugin library; no new
cubin. `mirage_v41_act_quant[_inplace]` replays the admitted act_quant cubins
(hidden, q_lora, o_lora, swiglu; kv in place) with the arithmetic of
`cuda/prefill_ffn_v41.cu`'s act_quant (V6); `mirage_v41_mhc_dot` replays the
decode's `cublasGemmEx(T, N, 24, 1, 20480)` FP32 PEDANTIC (cuBLAS 13.1.1
dot_kernel + reduce_1Block_kernel on GB10, the schedule of
`cuda/prefill_mhc_v41.cu`) in one launch whose last CTA reduces. Both start with
`MIRAGE_V41_PDL_ENTRY` and are programmatic dependent launches.
`tests/v41_decode_twins_test.cu` requires byte equality with the admitted
cubins and cuBLAS (Gaussian data, every BF16 code, zero / negative-zero /
floor / outlier / Inf / NaN blocks; rows 1-33). MIRAGE_V41_DECODE_TWINS=0 keeps
the admitted kernels.

2026-10-01 (V3, v3k): S5 storage pair. The rank-local Plan stores the checkpoint's
own dtypes (plan v2f, V2): the LM head's BF16 rows (`resident.head.weight.rank<r>`,
bf16 [64640][5120]; ParallelHead's FP32 promotion is their exact widening) and wo_a's
E4M3 weights with their UE8M0 32 x 32 block scales (`attn.wo_a.weight.rank<r>`
[4096][4096], new operand `attn.wo_a.scale.rank<r>` [128][128]; the package's former
BF16 fold `BF16_RN(float(q) * 2^(s - 127))` is exact). New kernel ids
`deepseek_v41.lm_head.tp2_local.v2` (workspace 0) and
`deepseek_v41.attention.{window,reuse}.tp2_local_h16x2.v2` /
`{full,reindex}.tp2_local_h16x2_index32.v2` (the v1 ids are gone). The decode
runs `cuda/decode_gemvx_v41.cu` (C ABI `include/.../decode_gemvx_v41.h`, no
cubin): M = 1 twins of the cuBLAS 13.1.1 gemvx kernels the replaced calls ran on
GB10 (LM head: `cublasGemmEx` FP32 PEDANTIC, gemvx<float, 6> block (16, 4),
Tx 16; wo_a: the batch-4 `cublasGemmStridedBatchedEx` COMPUTE_32F, gemvx<bf16, 7>
block (32, 4), Tx 32), in the order pinned by module V5 (Tx chains, V 1, FMA
from +0 in ascending k, halving tree, `fma(1, s, 0) + 0`) on the narrow storage,
with a shared-memory staged schedule (32 rows per CTA, coalesced 16-byte cp.async
chunks, the first ones issued before `griddepcontrol.wait`). GB10, back to back:
LM head 3.27 ms (cuBLAS FP32 5.70 ms), wo_a 82.7 us (cuBLAS BF16 143.2 us). The M-row
prefill widens wo_a to a BF16 scratch with the same fold before its gemvx twin
(`cuda/prefill_wo_v41.cu`, +33,554,432 B of attention workspace).
`tests/v41_gemvx_storage_twins_test.cu` requires bit equality with the replaced
cuBLAS calls (Gaussian, log-uniform, sparse +-0, absorption-structured rows,
every finite E4M3 code, extreme scales); `--probe` shows other gemvx orders'
mismatches, `--time` the speeds.

2026-10-21 (TP4 module M3, branch tp4/m3-attention): the rank-local attention side,
embedding, Engram and LM head at `tensor_parallel_world` 2 or 4 (plan
docs/plans/deepseek-v41-tp4-dspark.md section 3). No new cubin. New kernel ids
`deepseek_v41.embedding.tp4_local.v1`, `deepseek_v41.engram_streamed.tp4_local.v1`,
`deepseek_v41.lm_head.tp4_local.v2`, `deepseek_v41.attention.{window,reuse}.tp4_local_h16x1.v2`,
`deepseek_v41.attention.{full,reindex}.tp4_local_h16x1_index32.v2`; views `.rank<r>`, r < 4.
A TP4 rank: vocab rows [32,320 r, +32,320) (embedding: masked rows then the BF16 all-reduce;
LM head: BF16 rows, FP32 logits at 32,320 r, FP32 all-gather), 16 heads (one CSA2 group),
2 wo_a groups, wo_b K = 2,048 with the FP32 R4 all-reduce of the widened BF16 partial (at
two ranks the BF16 sum equals it; at four it does not), 8 index heads (decode) of the whole
Indexer projections (S5), the index score in torch's 8-head order (header
include/.../indexer_score_v41.h) then the BF16 all-reduce, Engram rows from rank 0 with
+0 from the other ranks through the BF16 all-reduce. World 2 keeps its ids, operand shapes,
collective calls and arithmetic; its SASS against 27e463e (cuobjdump, parameter offsets
and encodings normalized): decode/candidate/batch scorers <16, 1>, twin_pv, gemvx LM head /
wo_a, FP8 M=1 twins, act_quant twins and the mHC twin identical; twin_scores differs by a
predicate-register swap; the fused <16, 2> scorers and the 2..8-token wo_a twin differ in
scheduling and addressing only (their gates below cover them). AOT shapes:
aot/tp4_shapes.md (wo_b K = 2,048 has no admitted cubin; generation step there).

Gates (GPU, main session; B = the build's backends/deepseek_v41_ffn):
- `$B/mirage_deepseek_v41_long_context_test --only=partial8` (8-head scorer vs the CPU
  model, four ranks fused == R4 fold), `--only=reduce`, and `--only=partial8 --negative`
  (must FAIL: a perturbed head-sum order is detected);
- `$B/mirage_deepseek_v41_long_context_layer_test --only=decode4` (four emulated ranks,
  decode-layer helper vs the cubin over the official concatenation) and `--only=decode`;
- `$B/mirage_deepseek_v41_gemvx_storage_twins_test` (TP4: LM head at 32,320 rows vs cuBLAS,
  wo_a with 2 groups vs cuBLAS batch 2; `--only-tp4` for just these);
- `$B/mirage_deepseek_v41_fp8_gemv_test --cubins=$B/resident-aot/cubins` (TP4: q_b /
  index_q at N / 2, wo_b K = 2,048 vs the masked K = 4,096 cubin);
- `$B/mirage_deepseek_v41_tp2_local_test` (embedding quarters + R4 fold);
- `$B/mirage_deepseek_v41_prefill_attention_test --quick` (TP4 WO-A/WO-B rows == the TP4
  decode sequence; weights_proj gemvx at m = 8 vs cuBLAS);
- official 8-head rule on GB10: M1's `probe_row_invariance.py --groups rules`
  (head_sum_rule_h8);
- G1 attention side vs M1: `reference.py MODEL OUT-ridx --world 4 --indexer-score-lib
  $B/libmirage_deepseek_v41_long_context.so --layers 2-3 (or 20-24) --start-position P
  --decode 3 --dump-layers all --detail --record-scores`, then
  `python3 runtime/experiments/deepseek_v41/long_context/check_v1_oracle.py --library
  $B/libmirage_deepseek_v41_long_context.so --checkpoint-index MODEL/model.safetensors.index.json
  --shards MODEL OUT-ridx...`.

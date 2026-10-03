// Prefill (many-query) Indexer of a ratio-4 layer, contract R-idx: the same
// scores and index lists as src/indexer_score.cu (M2) bit for bit, faster.
//
//  * Scores: one warp per query keeps the query's 64 x 128 BF16 values as MMA
//    B fragments in registers; the CTA (4 queries) streams 64-key tiles through
//    a cp.async double buffer. Every logit is still the pinned chain (eight
//    mma.sync.m16n8k16 bf16 -> f32 over k16 blocks 0..7 in order from +0, keys
//    as A with M2's k layout); only the head -> MMA column assignment differs
//    (column 2r + (j & 1) of n-tile j / 2 holds head 4j + r), so lane t4 = r of
//    a quad holds the 16 heads h = r (mod 4) that torch's head-sum tree adds
//    first: relu / weight / sum run in registers in M2's exact order and three
//    shuffles finish the (c-dependent) tree. No products tile in shared memory.
//  * Lists (torch.topk order of min(512, c) rows, M2's decode list): one warp
//    per query; c > 512: the high-byte histogram (from the scorer epilogue when
//    fused), one low-byte pass, one ordered collect pass (stops once 512 rows
//    are found) and a register bitonic sort of (key desc, row asc); c <= 512:
//    all rows sorted, c <= 32: M2's replica of torch's unstable bitonic network.
//
// All pointers are device memory; every call is asynchronous on `stream` and
// capture-safe. Shapes as in indexer_score.h: q bf16 [rows][64][128] (row r at
// position position_base + r), weights bf16 [rows][64] (raw weights_proj
// output, not modified), cache bf16 [columns][128]; c_r = min((p + 1) / 4, columns).
#pragma once

#include <cuda_runtime.h>

extern "C" {

// MirageV4IndexScorer (prefill_layer.hpp): writes exactly what
// mirage_v4_indexer_prefill_scorer writes (scores [rows][score_stride], columns
// c_r .. columns - 1 = -inf 0xff80, nothing else). rows == 1 forwards to it (M2's
// one-query decode kernel); few rows split each query group's keys over CTAs.
cudaError_t mirage_v4_prefill_indexer_scorer(void* opaque, const void* q, void* weights,
                                             const void* cache, void* scores, int score_stride,
                                             int columns, int position_base, int rows,
                                             cudaStream_t stream);

// Same contract as mirage_deepseek_v4_prefill_index_lists (prefill_layer.cu):
// entries 0..127 = the decode window list, 128 + i = row0 + (i-th top row),
// i < min(512, c_r); nothing else written. legacy != 0 forwards to
// mirage_deepseek_v4_prefill_index_lists.
cudaError_t mirage_v4_prefill_indexer_lists(const void* scores, int score_stride, int columns,
                                            int position_base, int rows, void* lists, int width,
                                            int row0, int legacy, cudaStream_t stream);

// Scorer + lists in one kernel (legacy 0 only): scores as the scorer above
// (the buffer doubles as the kernel's scratch: the lists are built from it),
// lists as mirage_v4_prefill_indexer_lists. Replaces the scorer call and the
// list call of one row block in mirage_deepseek_v4_prefill_attention.
// scratch: null (one CTA per 4 queries scores all their keys) or
// mirage_v4_prefill_indexer_fused_scratch_bytes(rows) bytes of device memory
// (any contents; cleared on the stream): the keys of a group are split over
// several CTAs, the last one to finish builds the lists (needed for good
// occupancy when rows is small, e.g. 128-row blocks at 1M capacity).
unsigned long long mirage_v4_prefill_indexer_fused_scratch_bytes(int rows);
cudaError_t mirage_v4_prefill_indexer_fused(const void* q, const void* weights, const void* cache,
                                            int columns, int position_base, int rows, void* scores,
                                            int score_stride, void* lists, int width, int row0,
                                            void* scratch, cudaStream_t stream);

// General list form (mirage_v4_indexer_list's contract without histogram and
// scratch, any number of queries): list [queries][list_stride], entries 0..127
// the window list, 128 + i = entry_offset + row (M2's list: entry_offset 128),
// -1 in [max(length, 128), pad_to), length [queries] (may be null).
cudaError_t mirage_v4_prefill_indexer_list_ex(const void* scores, int score_stride, int queries,
                                              int rows, int position, void* list, int list_stride,
                                              void* length, int pad_to, int entry_offset,
                                              cudaStream_t stream);

}  // extern "C"

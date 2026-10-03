/* DeepSeek-V4.1 layer-20 candidate blocks (the first level of the two-level
 * top-k), exactly as inference/model.py select_candidate_blocks for one query:
 *
 *   scores  = pad(index_score[:c], -inf to a multiple of 8).unflatten(8).amax(-1)
 *   scores[(c - 1) // 8] = +inf                  (the newest block is pinned)
 *   top     = scores.topk(min(2048, blocks))      (torch: key desc, block asc)
 *   keep    = top.values > -inf                   (NaN and -inf blocks dropped)
 *
 * index_score is the all-reduced BF16 score of the candidate-source layer
 * (layer 20, ratio 1): scores bf16 [queries][score_stride], entries t < c_s,
 * c_s = min((p_s + 1) / ratio, rows). The result is the ascending list of kept
 * blocks: blocks int32 [queries][block_stride >= 2048], counts int32
 * [queries]. Layers 24, 28, 32 and 36 of the same step score only positions
 * 8 b .. 8 b + 7 (< c) of these blocks
 * (mirage_v41_indexer_partial_scores_candidates) and treat every other
 * position as -inf, which is the official masked_fill(~candidates, -inf).
 *
 * One query runs the multi-CTA radix select (up to 96 CTAs); several queries
 * (prefill rows) run one CTA each. The scratch holds the per-query
 * histograms, selection lists and block maxima: mirage_v41_candidate_scratch_bytes
 * (Rule H3: 2 B per block and query, <= 256 KiB per query at 1M positions;
 * callers tile queries so that queries * that stays <= 64 MiB).
 * Asynchronous on `stream`, capture-safe (device cursor), no allocation.
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_CANDIDATES_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_CANDIDATES_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Scratch bytes for `queries` queries whose visible count is <= max_rows. */
unsigned long long mirage_v41_candidate_scratch_bytes(int queries, int max_rows);

cudaError_t mirage_v41_candidate_blocks(const void* scores, int score_stride, int queries,
                                        int rows, int ratio, const void* cursor,
                                        long long position, void* scratch,
                                        unsigned long long scratch_bytes, void* blocks,
                                        int block_stride, void* counts, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_CANDIDATES_V41_H_

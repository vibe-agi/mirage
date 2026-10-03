/* Contract "R-idx": the pinned DeepSeek-V4 Indexer score and the official
 * decode-path index list of a ratio-4 layer (GB10, sm_121).
 *
 * One implementation (src/indexer_score.cu) serves the decode Plugin, the
 * prefill layer (as its MirageV4IndexScorer) and the official-reference hook
 * (ctypes on the shared library mirage_deepseek_v4_indexer_score).
 *
 * Pinned logit (replaces the official BF16 einsum, whose cuBLAS kernel -- and
 * so whose bits -- change with the row count c):
 *   logit[s][h][t] = cvt.rn.bf16.f32(D), D = eight chained
 *     mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32 over the k-blocks
 *     [16i, 16i + 16), i = 0..7 in this order, accumulator from +0.0.
 *   Each element depends only on q[s][h][:] and k[t][:]: not on c, the tile,
 *   the batch or the number of queries.
 * Everything after the logit is official (inference/model.py, torch 2.11):
 *   x[h]     = bf16(relu(logit[h]) * bf16(w[h] * fl(128^-0.5 * 64^-0.5)))
 *   score[t] = bf16(sum_h x[h]) in torch's reduction order for c
 *   list     = 128 window entries (get_window_topk_idxs, decode order) then
 *              128 + score.topk(min(512, c)) in torch.topk order,
 * with c = min((p + 1) / 4, rows) for the query at position p.
 * Details: docs/plans/deepseek-v4-0731-long-context.md.
 *
 * All tensors are device memory; q bf16 [queries][64][128], keys bf16
 * [rows][128] (row stride 128), weights bf16 [queries][64] = the raw
 * weights_proj output (the scale above is applied here, inputs unchanged).
 * The position of query s is (cursor ? *(const uint64_t*)cursor : position) + s.
 * Every call is asynchronous on `stream` and capture-safe. An empty problem
 * (no queries, or no rows and nothing to mask) returns cudaSuccess without
 * touching memory, whatever its pointers (torch passes null for empty tensors).
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V4_FFN_INDEXER_SCORE_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V4_FFN_INDEXER_SCORE_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* "R-idx/1 ..." -- a one-line statement of the pinned arithmetic for receipts. */
const char* mirage_v4_indexer_contract(void);

/* Pinned logits: logits bf16 [queries][64][rows]. */
cudaError_t mirage_v4_indexer_logits(const void* q, int queries, const void* keys, int rows,
                                     void* logits, cudaStream_t stream);

/* The official-reference hook (official_reference/reference.py): the pinned
 * einsum("bshd,btd->bsht") for one sequence with any head count: q bf16
 * [queries][heads][128], kv bf16 [rows][128], out bf16 [queries][heads][rows];
 * returns the cudaError_t value (0 = success). */
int mirage_v4_indexer_score(const void* q, const void* kv, void* out, int queries, int heads,
                            int rows, void* cuda_stream);

/* Scores: scores bf16 [queries][score_stride]; entries t < c_s are the scores,
 * entries c_s <= t < mask_to are -inf (0xff80), others are not written.
 * histogram: null, or uint32 [queries][256] (zeroed by the caller) receiving
 * the count of TopKTypeConfig<bf16> keys >> 8 of the c_s scores; it lets
 * mirage_v4_indexer_list skip one pass when c_s > 512. */
cudaError_t mirage_v4_indexer_scores(const void* q, const void* weights, int queries,
                                     const void* keys, int rows, const void* cursor,
                                     int position, void* scores, int score_stride, int mask_to,
                                     void* histogram, cudaStream_t stream);

/* Index lists: list int32 [queries][list_stride]: entries 0..127 the window
 * list, then 128 + the top-k rows in torch.topk order, then -1 up to pad_to
 * (pad_to <= list_stride; entries >= max(list length, pad_to) untouched).
 * length: null, or int32 [queries] = (p == 0 ? 1 : 128) + min(512, c_s).
 * histogram: as produced by mirage_v4_indexer_scores, or null.
 * scratch: null, or mirage_v4_indexer_list_scratch_bytes() of device memory;
 * with one query, rows > 512 and the histogram it runs the select passes on
 * many CTAs (the result is the same). */
unsigned long long mirage_v4_indexer_list_scratch_bytes(void);
cudaError_t mirage_v4_indexer_list(const void* scores, int score_stride, const void* histogram,
                                   int queries, int rows, const void* cursor, int position,
                                   void* list, int list_stride, void* length, int pad_to,
                                   void* scratch, cudaStream_t stream);

/* MirageV4IndexScorer (prefill_layer.hpp): query r at position_base + r,
 * c_r = min((p + 1) / 4, columns); scores [rows][score_stride] with columns
 * c_r..columns-1 set to -inf. `weights` is not modified. */
cudaError_t mirage_v4_indexer_prefill_scorer(void* opaque, const void* q, void* weights,
                                             const void* cache, void* scores, int score_stride,
                                             int columns, int position_base, int rows,
                                             cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V4_FFN_INDEXER_SCORE_H_

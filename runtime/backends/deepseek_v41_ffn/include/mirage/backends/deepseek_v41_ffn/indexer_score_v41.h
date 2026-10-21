/* Contract "R-idx" for DeepSeek-V4.1-Flash (GB10, sm_121): the pinned Indexer
 * score of one TP rank (world 2: 16 index heads; world 4: 8). One
 * implementation (cuda/indexer_score_v41.cu) serves
 * decode, the M-row prefill (every row equals its decode step) and the
 * official-reference hook (ctypes on libmirage_deepseek_v41_long_context.so).
 *
 * Official decode path (inference/model.py, Indexer.forward, 32 / world local heads):
 *   weights     = weights_proj(x) * (softmax_scale * n_heads^-0.5)   (= * 2^-6)
 *   index_score = einsum("bshd,btd->bsht", q, index_k[:c])            <- R-idx
 *   index_score = (relu_(index_score) * weights[..., None]).sum(dim=2)
 *   all_reduce(index_score)                                          (BF16, world ranks)
 * with c = (p + 1) // ratio for the query at position p.
 *
 * Pinned logit (replaces the einsum, whose cuBLAS kernel and bits change with
 * c): logit[s][h][t] = cvt.rn.bf16.f32(D), D = eight chained
 *   mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32 over the k-blocks
 *   [16i, 16i + 16), i = 0..7 in this order, accumulator from +0.0.
 * Each element depends only on q[s][h][:] and k[t][:] (not on c, the tile, the
 * batch or the head count). This is bit for bit the V4-0731 "R-idx/1" logit.
 * Everything after the logit is the official arithmetic (torch 2.13, GB10):
 *   w'[h]   = bf16(float(w[h]) * 2^-6)
 *   x[h]    = bf16(relu(logit[h]) * w'[h])          (relu keeps NaN)
 *   part[t] = bf16(sum over the rank's H heads) in torch's reduction order for
 *             a contiguous [1, 1, H, c] BF16 tensor summed over dim 2
 *             (ATen/native/cuda/Reduce.cuh, vt0 = 4, float accumulation):
 *             H = 16 (world 2):
 *               c == 1: lane tree  s_h = 0 + x_h; s_h += s_{h+8}; += s_{h+4};
 *                       += s_{h+2}; s_0 += s_1
 *               c >= 2: four accumulators acc_i = (((0 + x_i) + x_{i+4}) +
 *                       x_{i+8}) + x_{i+12}; ((acc0 + acc1) + acc2) + acc3
 *             H = 8 (world 4), the same two schedules at 8 inputs per output:
 *               c == 1: block_x_reduce over 8 lanes (decreasing offsets):
 *                       s_h = 0 + x_h; s_h += s_{h+4}; += s_{h+2}; s_0 += s_1
 *               c >= 2: one thread per output, vt0 = 4 accumulators over 8
 *                       inputs: acc_i = (0 + x_i) + x_{i+4};
 *                       ((acc0 + acc1) + acc2) + acc3
 *   score   = the BF16 all-reduce of the world's partials in rank order with
 *             one rounding after every FP32 add (R4: v = bf16(v + part_r) from
 *             v = part_0); at world 2 bf16(part_rank0 + part_rank1), the exact
 *             sum rounded once, what NCCL's bf16 sum returns for 2 ranks
 * Derivation and GPU probes (16 heads): docs/plans/deepseek-v41-long-context.md.
 * 8 heads, derived with the same method from torch's reduction (torch 2.14.1
 * ATen/native/cuda/Reduce.cuh, sum_functor<bf16, float> with vt0 = 4): the
 * product tensor is contiguous [b, s, H, c]; at c == 1 the reduced dim is the
 * fastest one, setup_reduction_config gives block_width = last_pow2(8) = 8,
 * step_input = 8, so each lane holds 0 + x_h (its other three accumulators
 * stay +0 and combine exactly) and block_x_reduce shuffles with offsets
 * dim_x / 2 = 4, 2, 1 (the non-ROCm decreasing loop); at c >= 2 block.x runs
 * over the c outputs, values_per_thread = 8 < min(16 * block_height, 256) so
 * no warp split, and thread_reduce_impl loads inputs 0..3 then 4..7 into its
 * four accumulators. The 16-head rules above are the same derivation at 16
 * inputs and are GPU-probed; the 8-head rules still need the same probe
 * (official torch functions on tie-targeted inputs, v41_long_context_test).
 *
 * Tensors are device memory. q bf16 [queries][H][128] (after RoPE and FP4
 * simulation), weights bf16 [queries][H] (raw weights_proj output: the 2^-6
 * scale is applied here, inputs are not modified), keys bf16 [rows][128] (the
 * index-K array of the source layer, row g = compressed group g).
 * The position of query s is (cursor ? *(const uint64_t*)cursor : position) + s,
 * its visible count c_s = min((p + 1) / ratio, rows), ratio 1 or 2.
 * Calls are asynchronous on `stream`, capture-safe and allocation-free; an empty
 * problem returns cudaSuccess without touching memory, whatever its pointers.
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_INDEXER_SCORE_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_INDEXER_SCORE_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* "R-idx/v41 ..." -- one line stating the pinned arithmetic, for receipts. */
const char* mirage_v41_indexer_contract(void);

/* Official-reference hook: the pinned einsum("bshd,btd->bsht") for one
 * sequence and any head count: q bf16 [queries][heads][128], kv bf16
 * [rows][128] -> out bf16 [queries][heads][rows]. Returns the cudaError_t value
 * (0 = success). Same signature as mirage_v4_indexer_score (V4-0731). */
int mirage_v41_indexer_score(const void* q, const void* kv, void* out, int queries, int heads,
                             int rows, void* cuda_stream);

/* Rank-local partial scores over a column tile (dense index sources: layers
 * 2, 8, 14 and 20; decode and prefill): out bf16 [queries][out_stride],
 * out[s][t - col_begin] for col_begin <= t < col_end; entries t < c_s hold the
 * partial score, entries t >= c_s are -inf (0xff80). Decode: queries = 1,
 * col_begin = 0, col_end = c (or a capacity; the rest is masked). */
cudaError_t mirage_v41_indexer_partial_scores(const void* q, const void* weights, int queries,
                                              const void* keys, int rows, int ratio,
                                              const void* cursor, long long position,
                                              int col_begin, int col_end, void* out,
                                              int out_stride, cudaStream_t stream);
/* The same for a rank of `heads` index heads: 16 (world 2, the entry above) or
 * 8 (world 4). */
cudaError_t mirage_v41_indexer_partial_scores_heads(int heads, const void* q, const void* weights,
                                                    int queries, const void* keys, int rows,
                                                    int ratio, const void* cursor,
                                                    long long position, int col_begin,
                                                    int col_end, void* out, int out_stride,
                                                    cudaStream_t stream);

/* Rank-local partial scores of the candidate positions only (layers 24, 28,
 * 32 and 36; ratio 1): blocks int32 [queries][block_stride] = the ascending
 * candidate block list of query s (mirage_v41_candidate_blocks), block_counts
 * int32 [queries]. out bf16 [queries][out_stride] (out_stride >= 8 *
 * max_blocks): out[s][8 j + r] = partial score of position 8 blocks[s][j] + r,
 * or -inf when that position is >= c_s (it does not exist for the query; the
 * top-k skips it). The head-sum order follows the official width c_s. */
cudaError_t mirage_v41_indexer_partial_scores_candidates(
    const void* q, const void* weights, int queries, const void* keys, int rows, int ratio,
    const void* cursor, long long position, const void* blocks, int block_stride,
    const void* block_counts, int max_blocks, void* out, int out_stride, cudaStream_t stream);
cudaError_t mirage_v41_indexer_partial_scores_candidates_heads(
    int heads, const void* q, const void* weights, int queries, const void* keys, int rows,
    int ratio, const void* cursor, long long position, const void* blocks, int block_stride,
    const void* block_counts, int max_blocks, void* out, int out_stride, cudaStream_t stream);

/* Single-GPU emulation of the BF16 all-reduce of two ranks:
 * out[i] = bf16(float(a[i]) + float(b[i])), i < count (out may alias a or b). */
cudaError_t mirage_v41_indexer_add_partials(const void* a, const void* b, void* out,
                                            long long count, cudaStream_t stream);
/* ... of 2 to 4 ranks (R4): v = parts[0][i]; v = bf16(float(v) + float(parts[r][i]))
 * for r = 1 .. ranks - 1; out may alias parts[0]. */
cudaError_t mirage_v41_indexer_fold_partials(const void* const* parts, int ranks, void* out,
                                             long long count, cudaStream_t stream);

/* Both ranks fused: the all-reduced score in one pass over the keys, bit for
 * bit add_partials(partial(q0, w0), partial(q1, w1)) (q0/w0 = rank 0's 16 heads,
 * q1/w1 = rank 1's). A rank that holds both ranks' index q and weights (4 KB +
 * 32 B per query and rank, exchanged before scoring) can score a slice of the
 * columns (decode: half the index-K reads per rank, then an all-gather) or of
 * the queries (prefill: no O(N^2) score all-reduce at all) with the official
 * bits. Same arguments and tiling rules as the partial entries. */
cudaError_t mirage_v41_indexer_scores(const void* q0, const void* w0, const void* q1,
                                      const void* w1, int queries, const void* keys, int rows,
                                      int ratio, const void* cursor, long long position,
                                      int col_begin, int col_end, void* out, int out_stride,
                                      cudaStream_t stream);
cudaError_t mirage_v41_indexer_scores_candidates(
    const void* q0, const void* w0, const void* q1, const void* w1, int queries, const void* keys,
    int rows, int ratio, const void* cursor, long long position, const void* blocks,
    int block_stride, const void* block_counts, int max_blocks, void* out, int out_stride,
    cudaStream_t stream);
/* Every rank fused at world 2 (the entries above) or 4: q[r] / w[r] are rank r's
 * 32 / world heads ([queries][32 / world][128] / [queries][32 / world]); bit for
 * bit fold_partials(partial(q[0], w[0]), ..., partial(q[world - 1], w[world - 1])). */
cudaError_t mirage_v41_indexer_scores_world(int world, const void* const* q, const void* const* w,
                                            int queries, const void* keys, int rows, int ratio,
                                            const void* cursor, long long position,
                                            int col_begin, int col_end, void* out,
                                            int out_stride, cudaStream_t stream);
cudaError_t mirage_v41_indexer_scores_candidates_world(
    int world, const void* const* q, const void* const* w, int queries, const void* keys,
    int rows, int ratio, const void* cursor, long long position, const void* blocks,
    int block_stride, const void* block_counts, int max_blocks, void* out, int out_stride,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_INDEXER_SCORE_V41_H_

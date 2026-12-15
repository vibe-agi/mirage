// GLM-5.3-Flash DSA indexer with k-pool compression (one query, newest position). Contract: cuda/indexer.cu.
#pragma once

#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pool keys of complete pools first_pool .. first_pool + pools - 1 from the packed cache [T][257] BF16 and the
// pool APE [4][128] BF16, into pool_keys_out [P][128] BF16 (row p at p * 128).
cudaError_t mirage_glm53_indexer_pool_keys(const void* packed, const void* ape, int first_pool, int pools,
                                           void* pool_keys_out, cudaStream_t stream);
// Prefill #4: direct pool keys of `pools` complete contiguous pools starting at output index `first_pool`, reading
// directly from prefill chunk buffers key [4*pools][128] BF16 and gate [4*pools][128] BF16 (avoiding the 256x16-row
// entry-ring loop on interior complete pools). Bitwise identical FP chain to pool_key_step / pool_key_ring.
cudaError_t mirage_glm53_pool_key_direct(const void* key, const void* gate, const void* ape, int first_pool, int pools,
                                         void* pool_keys_out, cudaStream_t stream);
// Scores of the tokens / 4 complete pools for q [32][128] / w [32] BF16, the top index_topk / 4 (ties: lower pool
// first), their tokens then the tail tokens, -1 padded to index_topk + 3 entries in topk_out. scores_scratch:
// tokens / 4 floats.
cudaError_t mirage_glm53_indexer_select(const void* q, const void* w, const void* pool_keys, int tokens,
                                        int index_topk, float* scores_scratch, int* topk_out, cudaStream_t stream);

// The verify / joint rows' pool scores (indexer_select_rows): with live_only (1, the default, unless
// MIRAGE_GLM53_POOL_LIVE=0) a CTA none of whose warps has a pool of the live context returns before staging the query
// (the grid is sized for --max-tokens); the scores are the same. The setter (tests) overrides the environment.
void mirage_glm53_set_pool_live(int on);
int mirage_glm53_pool_live();

// The exact-order many-row twins (cuda/indexer_exact.cu; fast prefill phase 1): the same arguments and outputs as
// indexer_select_rows (q [rows][32][128] / w [rows][32] BF16, the rows' scores in scores_scratch (row stride
// max_pools, the pools of each row's live context), their top-k in topk_out (row stride index_topk + 3), rows past
// *active skipped), bit for bit, plus `ws`: mirage_glm53_indexer_exact_ws_bytes(max_pools) bytes per row, row r at
// ws + r * that (the joint step offsets it per bank as it offsets the scores). Six launches on `stream`.
size_t mirage_glm53_indexer_exact_ws_bytes(int max_pools);
cudaError_t mirage_glm53_indexer_select_rows_exact(const void* q, const void* w, const void* pool_keys_in,
                                                   const int* state, int rows, int max_pools, int index_topk,
                                                   float* scores_scratch, int* topk_out, const int* active, void* ws,
                                                   cudaStream_t stream);
// Test entry: the exact selection alone on caller-written scores (index_topk >= 4), its histograms zeroed first.
cudaError_t mirage_glm53_indexer_select_scores_exact(const float* scores, const int* state, int rows, int max_pools,
                                                     int index_topk, int* topk_out, const int* active, void* ws,
                                                     cudaStream_t stream);
#ifdef __cplusplus
}
#endif

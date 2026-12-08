// Decode-step glue for the captured GLM-5.3-Flash step (cuda/step.cu); `state` = device {token, position}.
#pragma once

#include <cuda_runtime.h>

extern "C" {
cudaError_t mirage_glm53_embed_streams(const void* embed, const int* state, int h, int hc, void* streams,
                                       cudaStream_t s);
cudaError_t mirage_glm53_to_bf16(const float* x, int n, void* y, cudaStream_t s);
cudaError_t mirage_glm53_write_at_pos(const void* src, int n, const int* state, void* dst, long long ld,
                                      cudaStream_t s);
cudaError_t mirage_glm53_indexer_entry(const void* key, const void* gate, const int* state, void* packed,
                                       cudaStream_t s);
cudaError_t mirage_glm53_pool_key_step(const void* packed, const void* ape, const int* state, void* pool_keys,
                                       cudaStream_t s);
cudaError_t mirage_glm53_hc_mean(const void* streams, int h, int hc, void* out, cudaStream_t s);
cudaError_t mirage_glm53_logits_summary(const float* logits, int n, int index_base, const int* state,
                                        const int* teacher, int teacher_len, float* cand4, cudaStream_t s);
cudaError_t mirage_glm53_advance(const float* cands, int world, int* state, const int* teacher, int teacher_len,
                                 int* out_argmax, float* out_lp, float* out_forced_lp, cudaStream_t s);
// Span (R-row) variants: rows r = 0 .. rows - 1 at positions state[1] + r (step.cu).
cudaError_t mirage_glm53_embed_rows(const void* embed, const int* tok, int rows, int h, int hc, void* streams,
                                    cudaStream_t s);
// The same with media rows: tok[r] = -(1 + s) reads row s of `slab` ([rows][h] BF16) instead of the embedding table
// (the vision tower's rows; nullptr: no media, as mirage_glm53_embed_rows). Every prefill path embeds through this.
cudaError_t mirage_glm53_embed_rows_media(const void* embed, const void* slab, const int* tok, int rows, int h, int hc,
                                          void* streams, cudaStream_t s);
// Two banks of `bank` rows (src rows [0, 2 bank)): bank b's rows to dst_b at state_b[1] in one launch (== one
// write_at_pos_rows per bank, bitwise).
cudaError_t mirage_glm53_write_at_pos2(const void* src, int bank, int n, const int* state0, void* dst0,
                                       const int* state1, void* dst1, long long ld, cudaStream_t s);
cudaError_t mirage_glm53_write_at_pos_rows(const void* src, int rows, int n, const int* state, void* dst, long long ld,
                                           cudaStream_t s);
cudaError_t mirage_glm53_indexer_entry_rows(const void* key, const void* gate, int rows, const int* state,
                                            void* packed, cudaStream_t s);
cudaError_t mirage_glm53_pool_key_rows(const void* packed, const void* ape, int rows, const int* state,
                                       void* pool_keys, cudaStream_t s);
cudaError_t mirage_glm53_hc_mean_rows(const void* streams, int rows, int h, int hc, void* out, cudaStream_t s);
cudaError_t mirage_glm53_logits_summary_rows(const float* logits, int rows, int n, int index_base, const int* state,
                                             const int* teacher, int teacher_len, float* cand4, cudaStream_t s);
cudaError_t mirage_glm53_advance_rows(const float* cands, int world, int rows, int* state, const int* teacher,
                                      int teacher_len, int* out_argmax, float* out_lp, float* out_forced_lp, int* tok,
                                      int* n_pend, cudaStream_t s);
// Greedy linear-chain verify (step.cu advance_verify) and the oracle test drafter. active (nullable): only rows
// < *active verify (the drafter's cutoff); dlog (nullable): [4096][16], row stats[0] % 4096 gets [0] = accepted
// drafts, [15] = active rows.
cudaError_t mirage_glm53_advance_verify(const float* cands, int world, int rows, int* state, int* out_argmax,
                                        float* out_lp, int* tok, int* n_pend, int* stats, const int* active,
                                        float* dlog, cudaStream_t s);
cudaError_t mirage_glm53_oracle_draft(const int* oracle, int oracle_len, int corrupt, const int* state, int rows,
                                      int* tok, cudaStream_t s);
// indexer.cu per span row (scores_scratch rows * max_pools floats, topk_out [rows][index_topk + 3]).
// active (nullable): rows past *active are skipped (a verify's rows past the drafter's cutoff).
cudaError_t mirage_glm53_indexer_select_rows(const void* q, const void* w, const void* pool_keys, const int* state,
                                             int rows, int max_pools, int index_topk, float* scores_scratch,
                                             int* topk_out, const int* active, cudaStream_t s);
cudaError_t mirage_glm53_fp8_to_bf16(const void* w, long long n, float scale, void* out, cudaStream_t s);
// indexer.cu with the token count read from state (tokens = position + 1); scores_scratch >= max_pools floats.
cudaError_t mirage_glm53_indexer_select_dev(const void* q, const void* w, const void* pool_keys, const int* state,
                                            int max_pools, int index_topk, float* scores_scratch, int* topk_out,
                                            cudaStream_t s);
}

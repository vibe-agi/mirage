// DFlash2 draft model kernels (cuda/dflash.cu has the contract). Rings: [layers][ring][kv heads][128] BF16, slot =
// position & (ring - 1); `state` = the engine's device {token, position, ...} (position = state[1]).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

extern "C" {
// rows x k BF16 -> E4M3 with a per-row scale (max |row| / 448), for w8a16 GEMVs (load time).
cudaError_t mirage_glm53_rows_to_fp8(const void* w, int rows, int k, void* q, float* scale, cudaStream_t s);
cudaError_t mirage_glm53_aux_capture(const void* streams, int rows, int h, void* x, long long ldx, int slot,
                                     cudaStream_t s);
// res == nullptr: y = rmsnorm(x); else res <- bf16(x + res), y = rmsnorm(FP32 sum). n <= 4096.
cudaError_t mirage_glm53_rmsnorm1(const void* x, void* res, const void* w, int rows, int n, float eps, void* y,
                                  cudaStream_t s);
cudaError_t mirage_glm53_ctx_kv_write(const void* kv, int rows, int layers, const void* k_norm, const int* state,
                                      float eps, float theta, int ring, void* kring, void* vring, cudaStream_t s);
cudaError_t mirage_glm53_qk_norm_rope(const void* qkv, int rows, int qh, int kh, const void* q_norm, const void* k_norm,
                                      const int* state, float eps, float theta, int ring, int layer, void* q_out,
                                      void* kring, void* vring, cudaStream_t s);
size_t mirage_glm53_draft_attn_scratch_bytes(int rows, int qh, int window);
cudaError_t mirage_glm53_draft_attn(const void* q, int rows, int qh, int kh, const int* state, int window, int ring,
                                    int layer, const void* kring, const void* vring, void* scratch, void* out,
                                    cudaStream_t s);
// gconv over rows / bank banks of `bank` rows in one launch: row r mixes row r - 1 only inside its bank (== one gconv
// per bank on its rows, bitwise).
cudaError_t mirage_glm53_gconv_banked(const void* z, int rows, int h, const void* coeff, int side, const void* base,
                                      void* out, int bank, cudaStream_t s);
cudaError_t mirage_glm53_gconv(const void* z, int rows, int h, const void* coeff, int side, const void* base, void* out,
                               cudaStream_t s);
cudaError_t mirage_glm53_silu_mul(const void* gu, int rows, int inter, void* out, cudaStream_t s);
cudaError_t mirage_glm53_sum_gathered(const float* gathered, int world, long long n, void* out, cudaStream_t s);
cudaError_t mirage_glm53_draft_embed(const void* embed, const int* anchor, int mask_token, int rows, int h, void* out,
                                     cudaStream_t s);
// Floats per candidate record (out of cand_topk, the all-gathered input of cand_merge).
int mirage_glm53_cand_record_floats(void);
// out [rows][record]: the 16 best bf16(logit) values (descending, ties: lower id), their global ids (int bits), then
// the shard's softmax normalizer of the bf16 values: max m and sum exp(v - m).
cudaError_t mirage_glm53_cand_topk(const float* logits, int rows, int n, int id_base, float* out, cudaStream_t s);
// gathered [world][rows][record] -> U [rows][16] (FP32), cand [rows][16], lse [rows] (log-sum-exp, whole vocabulary).
cudaError_t mirage_glm53_cand_merge(const float* gathered, int world, int rows, float* U, int* cand, float* lse,
                                    cudaStream_t s);
// hp [slots][256] BF16; the walk starts from tok[0] and writes tok[1 .. slots]. With lse: *limit (nullable) = the
// verify rows worth running (1 + the longest prefix of picks whose confidence product stays >= tau; conf_mode 0:
// the drafter's probability of the pick, 1: the candidates' mass x the pick's share of the selector scores);
// dlog (nullable) [4096][16]: row stats[0] % 4096 gets [1 + s] = drafter probability, [8 + s] = selector confidence.
cudaError_t mirage_glm53_selector_walk(const void* hp, const float* U, const int* cand, const void* pred_codebook,
                                       const void* succ_codebook, int slots, int* tok, const float* lse, float tau,
                                       int conf_mode, int* limit, float* dlog, const int* stats, cudaStream_t s);
}

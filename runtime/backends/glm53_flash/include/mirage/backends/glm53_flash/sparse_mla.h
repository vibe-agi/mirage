// GLM-5.3-Flash sparse NoPE MLA attention, one query, absorbed form, one rank's heads. Contract: cuda/sparse_mla.cu.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t mirage_glm53_sparse_mla_scratch_bytes(int heads, int max_tokens);
// q [heads][256] BF16, kv_b [*][512] BF16 (rows of head h at (head0 + h) * 512), latent [T][512] BF16,
// tokens [n] int32 (-1 skipped) -> out [heads][256] BF16. heads <= 16.
cudaError_t mirage_glm53_sparse_mla(const void* q, int heads, const void* kv_b, int head0, const void* latent,
                                    const int* tokens, int n, void* scratch, void* out, cudaStream_t stream);
// `rows` query rows: q [rows][heads][256], tokens [rows][n], scratch rows * scratch_bytes(heads, n), out [rows][heads][256].
// fma != 0: the FP32-FMA attend kernel (the default is the BF16-MMA one; MIRAGE_GLM53_MLA_FMA=1 selects FMA).
// active (nullable): rows past *active are skipped (a verify's rows past the drafter's cutoff; out keeps stale rows).
cudaError_t mirage_glm53_sparse_mla_rows_impl(const void* q, int rows, int heads, const void* kv_b, int head0,
                                              const void* latent, const int* tokens, int n, void* scratch, void* out,
                                              int fma, const int* active, cudaStream_t stream);
cudaError_t mirage_glm53_sparse_mla_rows(const void* q, int rows, int heads, const void* kv_b, int head0,
                                         const void* latent, const int* tokens, int n, void* scratch, void* out,
                                         const int* active, cudaStream_t stream);

// Fast prefill phase 2e: the sparse MLA of `rows` (any) query rows, per row the bytes sparse_mla_rows gives per 16-row
// group: the absorb and output projections once over the rows (q_lat_c / o_lat_c: [rows][heads][512] FP32 each),
// attend + combine per 16-row group on `scratch` (16 * sparse_mla_scratch_bytes(heads, n)). tokens [rows][n].
cudaError_t mirage_glm53_sparse_mla_chunk(const void* q, int rows, int heads, const void* kv_b, int head0,
                                          const void* latent, const int* tokens, int n, void* scratch,
                                          float* q_lat_c, float* o_lat_c, void* out, cudaStream_t stream);

// Track P2 compatibility (IDX_OWNER=1 + MLA_CHUNK=1): sparse_mla_chunk reading each 16-row sub-span's token list
// directly from the row-owner cyclic all-gathered `c_lists` buffer `[world][s4][16][n]`: sub-span `ss = ss0 + gi`
// reads `c_lists + ((ss % world) * s4 + ss / world) * 16 * n`, with zero extra copies and bit-identical output to
// calling sparse_mla_rows per sub-span on the same lists.
cudaError_t mirage_glm53_sparse_mla_chunk_owner(const void* q, int rows, int heads, const void* kv_b, int head0,
                                                const void* latent, const int* c_lists, int n, int ss0, int world,
                                                int s4, void* scratch, float* q_lat_c, float* o_lat_c, void* out,
                                                cudaStream_t stream);

// Prefill #4: split q_absorb from attend+combine+uv_proj so q_absorb for group 0 can overlap with bulk RDMA
// `gather_lists` on bulk_stream (q_absorb reads only q and kv_b, completely data-independent of c_lists).
cudaError_t mirage_glm53_sparse_mla_q_absorb(const void* q, int rows, int heads, const void* kv_b, int head0,
                                             float* q_lat_c, cudaStream_t stream);
cudaError_t mirage_glm53_sparse_mla_chunk_owner_after_absorb(int rows, int heads, const void* kv_b, int head0,
                                                             const void* latent, const int* c_lists, int n, int ss0,
                                                             int world, int s4, void* scratch, const float* q_lat_c,
                                                             float* o_lat_c, void* out, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

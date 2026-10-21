/* Multi-CTA twin of the admitted DeepSeek-V4.1 CSA2 sparse_attn cubin
 * (reports/.../native-csa2-mhc/cubins/csa2.cubin, entry sparse_attn_kernel__kernel:
 * TileLang block 64, 16 heads per launch, one CTA per query), bit for bit.
 *
 * Per head h, per 64-entry block t of the list, the cubin computes (read off
 * its generated source and SASS; every step is replayed with the same
 * instruction in cuda/sparse_attention_v41.cu):
 *   S[j]  = chain of 32 mma.m16n8k16.row.col.f32.bf16.bf16.f32 over dims
 *           16ki..16ki+15 (q as A, the key row as B), seeded 0 (idx != -1) or
 *           -inf (idx == -1); the key row is zero unless idx != -1 and
 *           0 <= idx < n; then S[j] = S[j] * 0x3d3504f3 (FMUL)
 *   m_t   = max(m_{t-1}, max over the block)  (FMNMX, m_{-1} = -1e30; order-free)
 *   scale = expf(m_{t-1} - m_t), p[j] = expf(S[j] - m_t)  (libdevice expf:
 *           fma.sat, fma.rm, add, 2 x fma, ex2.approx, final FMUL)
 *   e_t   = sum tree of the 64 p (fp32): per (warp w, lane t4) s = (0 + p[8w+2t4])
 *           + p[8w+2t4+1]; warps ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)); lanes
 *           (c0+c2)+(c1+c3)                     (tl::AllReduce<Sum,256,32>, <Sum,4,1>)
 *   l     = fma(scale, l, e_t);  O[d] = O[d] * scale, then 4 chained
 *           mma(P = bf16(p) [keys 16c..16c+15], V) for c = 0..3
 *   final l = fma(2^k, ex2(r), l) for expf(sink - m) (the contracted FFMA),
 *         out[d] = bf16(O[d] / l)                (IEEE division)
 * The twin computes all S blocks in parallel (kernel 1), the recurrence from
 * the exact prefix maxima, and P V for 64-column slices (kernel 2).
 *
 * One TP2 rank: q bf16 [queries][32][512] (both 16-head groups), attn_sink fp32
 * [32], kv bf16 rows (row idx at kv + idx * 512), list int32 [queries][topk]
 * (the cubin's topk_idxs), out bf16 [queries][32][512] = exactly the two
 * 16-head cubin launches. topk <= MIRAGE_V41_SPARSE_MAX_TOPK. scratch:
 * mirage_v41_sparse_attention_scratch_bytes(queries, topk) bytes (fp32 scores of
 * 32 heads; enough for every head count),
 * 256-byte aligned. Asynchronous on `stream`, capture-safe, allocation-free.
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_SPARSE_ATTENTION_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_SPARSE_ATTENTION_V41_H_

#include <cuda_runtime_api.h>

#define MIRAGE_V41_SPARSE_MAX_TOPK 640

#ifdef __cplusplus
extern "C" {
#endif

unsigned long long mirage_v41_sparse_attention_scratch_bytes(int queries, int topk);
cudaError_t mirage_v41_sparse_attention(const void* sink, const void* kv, void* out, const void* q,
                                        const void* list, int n, int topk, int queries,
                                        void* scratch, unsigned long long scratch_bytes,
                                        cudaStream_t stream);

/* Two KV bases (state kept in separate buffers, e.g. the rank-local Plan's
 * window ring and the kv source's compressed KV): entry idx < split reads
 * window_kv + idx * 512, split <= idx < split + compressed_rows reads
 * compressed_kv + (idx - split) * 512; bit for bit the cubin over the
 * concatenation [window_kv[0, split); compressed_kv[0, compressed_rows)] with
 * n = split + compressed_rows, i.e. the official kv = cat(window, compressed)
 * with the official topk_idxs (decode: split = 1 at p = 0, else 128). No
 * constraint on where the two buffers are. */
cudaError_t mirage_v41_sparse_attention_split(const void* sink, const void* window_kv, int split,
                                              const void* compressed_kv, int compressed_rows,
                                              void* out, const void* q, const void* list,
                                              int topk, int queries, void* scratch,
                                              unsigned long long scratch_bytes,
                                              cudaStream_t stream);

/* The same for one rank of `heads` attention heads: 32 (world 2, two 16-head
 * cubin launches, the entry above) or 16 (world 4, one launch: q / out
 * [queries][16][512], sink [16]). Each 16-head group is computed exactly as
 * before; only the number of groups changes. */
cudaError_t mirage_v41_sparse_attention_split_heads(int heads, const void* sink,
                                                    const void* window_kv, int split,
                                                    const void* compressed_kv,
                                                    int compressed_rows, void* out, const void* q,
                                                    const void* list, int topk, int queries,
                                                    void* scratch,
                                                    unsigned long long scratch_bytes,
                                                    cudaStream_t stream);

/* Sets the twin kernels' shared-memory attributes (the entries also do it on
 * first use); call once at activation, outside any stream capture. */
cudaError_t mirage_v41_sparse_attention_prepare(void);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_SPARSE_ATTENTION_V41_H_

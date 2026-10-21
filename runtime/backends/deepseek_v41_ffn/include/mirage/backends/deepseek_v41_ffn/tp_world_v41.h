/* World-generic element kernels of the rank-local V4.1 decode (TP2 and TP4;
 * cuda/tp_world_v41.cu). Asynchronous on `stream`, capture-safe,
 * allocation-free; count 0 is a no-op whatever the pointers.
 *
 * TP4 needs them where world 2 relied on an exact two-rank identity:
 *   - Engram rows (official ParallelEngramEmbedding: every rank but the row's
 *     owner contributes +0 and the BF16 all-reduce returns value + 0 + ... ):
 *     rank 0 reads every row, applies the +0 rule once (v = bf16(float(v) + 0),
 *     which turns -0 into +0 and leaves every other value, NaN payloads
 *     included, as the R4 fold of value and zeros does), and broadcasts.
 *   - wo_b (RowParallelLinear: y.float(), FP32 all-reduce, type_as): at two
 *     ranks the BF16 sum of the BF16 partials equals it, at four it does not, so
 *     TP4 widens, all-reduces in FP32 (R4) and narrows (cvt.rn).
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* x[i] = bf16_rn(float(x[i]) + 0.0f) in place (bf16 [count]). */
cudaError_t mirage_v41_bf16_plus_zero(void* x, long long count, cudaStream_t stream);
/* out[i] = float(in[i]) (bf16 -> fp32, exact). */
cudaError_t mirage_v41_bf16_widen(const void* in, float* out, long long count, cudaStream_t stream);
/* out[i] = bf16_rn(in[i]) (torch .to(bfloat16)). */
cudaError_t mirage_v41_fp32_narrow(const float* in, void* out, long long count, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_

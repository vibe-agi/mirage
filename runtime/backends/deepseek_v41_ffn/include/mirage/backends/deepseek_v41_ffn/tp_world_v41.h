/* World-generic element kernels of the rank-local V4.1 decode (TP2 and TP4;
 * cuda/tp_world_v41.cu). Asynchronous on `stream`, capture-safe,
 * allocation-free; count 0 is a no-op whatever the pointers.
 *
 * TP4 needs them where world 2 relied on an exact two-rank identity: wo_b
 * (RowParallelLinear: y.float(), FP32 all-reduce, type_as). At two ranks the
 * BF16 sum of the BF16 partials equals it, at four it does not, so TP4 widens,
 * all-reduces in FP32 (R4) and narrows (cvt.rn).
 */
#ifndef MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_
#define MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_

#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* out[i] = float(in[i]) (bf16 -> fp32, exact). */
cudaError_t mirage_v41_bf16_widen(const void* in, float* out, long long count, cudaStream_t stream);
/* out[i] = bf16_rn(in[i]) (torch .to(bfloat16)). */
cudaError_t mirage_v41_fp32_narrow(const float* in, void* out, long long count, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // MIRAGE_BACKENDS_DEEPSEEK_V41_FFN_TP_WORLD_V41_H_

// WO-A / WO-B of the V4.1 attention side for M rows of one TP rank; each row
// equals the C1 decode (src/plugin.cpp):
//   wo_a_bf16 = BF16_RN(float(E4M3 wo_a) * 2^(s - 127)) per 32 x 32 block, the
//             BF16 the package stored before the S5 storage pair (the decode's
//             mirage_v41_wo_a_fp8 widens every element the same way); the gemvx
//             tile dequantizes the E4M3 blocks while staging (gemvx_fp8), so
//             wo_a is read once as E4M3 and never widened in memory
//   o_lora  = cublasGemmStridedBatchedEx(T, N, 1024, 1, 4096, wo_a[g], o[g]) per
//             local group g (bf16 out, COMPUTE_32F): the decode's batch-4 call
//             runs gemvx Tx 32, which the twin matches bit for bit; a batch-1
//             call of the same shape takes another order and does not, so the
//             decode must keep the grouped call
//   o_fp8   = quant_o_lora cubin (act_quant 1 x 32, UE8M0)
//   partial = wo_b cubin (fp8_gemm_kernel__kernel, K = 4096 = this rank's slice)
//   out     = bf16(fp32 sum over the ranks of fp32(partial))   (official
//             RowParallelLinear: y.float(), all_reduce, type_as; the C1
//             central Plugin: glue sum_bf16_pair = bf16(fadd(l, r)))
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

namespace mirage_v41_prefill {
namespace {

__global__ void widen(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __bfloat162float(in[i]);
}
__global__ void narrow(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __float2bfloat16_rn(in[i]);
}

}  // namespace

cudaError_t bf16_to_fp32(const void* in, float* out, long long count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  widen<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(in), out,
                                                                        count);
  return cudaGetLastError();
}
cudaError_t fp32_to_bf16(const float* in, void* out, long long count, cudaStream_t stream) {
  if (count <= 0) return cudaSuccess;
  narrow<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(in, static_cast<__nv_bfloat16*>(out),
                                                                         count);
  return cudaGetLastError();
}

cudaError_t wo(const MirageV41Prefill& k, const WoArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return cudaSuccess;
  cudaError_t status = cudaSuccess;
  const auto* o = static_cast<const __nv_bfloat16*>(a.o);
  const auto* wo_a = static_cast<const std::uint8_t*>(a.wo_a);
  const auto* wo_a_scale = static_cast<const std::uint8_t*>(a.wo_a_scale);
  auto* o_lora = static_cast<__nv_bfloat16*>(a.o_lora);
  for (int g = 0; g < 4; ++g) {  // group g: W rows 1024 g .. (scale rows 32 g ..)
    const __nv_bfloat16* x = o + (static_cast<std::size_t>(g / 2) * a.rows * 8192) + (g % 2) * 4096;
    status = gemvx_fp8(x, 8192, wo_a + static_cast<std::size_t>(g) * 1024 * 4096,
                       wo_a_scale + static_cast<std::size_t>(g) * 32 * 128, 128, o_lora + g * 1024, 4096, a.rows,
                       1024, 4096, stream);
    if (status != cudaSuccess) return status;
  }
  if ((status = act_quant(k.act_o_lora, a.o_lora, a.o_fp8, a.o_scale, 128, a.rows, stream)) != cudaSuccess ||
      (status = fp8_gemm_rows(a.o_fp8, a.o_scale, a.wo_b, a.wo_b_scale, a.partial, 5120, 5120, 0, a.rows, 5120, 4096,
                              a.gemm_scratch, stream)) != cudaSuccess)
    return status;
  const long long count = static_cast<long long>(a.rows) * 5120;
  if ((status = bf16_to_fp32(a.partial, a.partial32, count, stream)) != cudaSuccess) return status;
  if (a.all_reduce != nullptr &&
      !a.all_reduce(a.collective, a.partial32, static_cast<std::size_t>(count), 1, stream))
    return cudaErrorLaunchFailure;
  return fp32_to_bf16(a.partial32, a.out, count, stream);
}

}  // namespace mirage_v41_prefill

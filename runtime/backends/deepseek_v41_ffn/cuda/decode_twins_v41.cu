// Decode twins of the last admitted AOT / cuBLAS kernels between the V4.1
// decode's source-built, PDL-launched kernels (V3 v3j, 2026-10-01). They only
// change the schedule: every value is computed by the same operations in the
// same order as the kernel each replaces, so outputs are bit-identical
// (tests/v41_decode_twins_test.cu: zero tolerance against the admitted cubins
// and cuBLAS). They start with MIRAGE_V41_PDL_ENTRY and are launched as
// programmatic dependent launches, so the decode's kernel boundaries before
// them overlap like the others' (cuda/pdl_v41.cuh).
//
// act_quant: the admitted TileLang act_quant_kernel (1 x 32, UE8M0), exactly
// the arithmetic of cuda/prefill_ffn_v41.cu's act_quant (V6, gated against the
// same cubins): amax of the 32 BF16 values; s = 2^ceil(log2(max(amax, 1e-4) /
// 448)) by bit manipulation; q = E4M3_satfinite(clamp(x / s, +-448)); scale
// byte = E8M0(s), round to +inf. In place: x = BF16(float(q) * s) (official
// act_quant(inplace=True)).
//
// mHC dot: cublasGemmEx(T, N, 24, 1, 20480, fn, flat) FP32 PEDANTIC, i.e.
// cuBLAS's dot_kernel<float, 128, 0> grid (18, 1, 24) + reduce_1Block_kernel
// <float, 128, 7> (identified on GB10, cuda/prefill_mhc_v41.cu): per output j,
// virtual thread g of 18 x 128 keeps acc0 / acc1 over e = 2g + 4608 i and
// e + 1 (fma(fn, x, acc) from +0); per block (0 + acc0) + acc1, shared tree
// 64, warp tree 32 .. 1; four lanes add partial slots l, l + 4, .. (0-padded
// to 32) from +0, ((((0 + r0) + r1) + r2) + r3), y = fma(sum, 1, 0) + 0. Here
// one CTA per (block, output) as cuBLAS's grid, and the last of the 432 CTAs
// does the reduction (one launch instead of two).
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float bf16_bits_to_float(unsigned bits16) {
  return __uint_as_float(bits16 << 16);
}

// ---- act_quant (cuda/prefill_ffn_v41.cu act_quant_*) ----------------------
// The admitted source's literals 0x1.a36e2eb1c432dp-14f (1e-4) and
// 0x1.2492492492492p-9f (1/448) as the floats they round to.
__device__ __forceinline__ float act_quant_scale(float amax) {
  const float v = fmaxf(amax, __uint_as_float(0x38d1b717U)) * __uint_as_float(0x3b124925U);
  const unsigned bits = __float_as_uint(v);
  const int biased =
      static_cast<int>(((bits >> 23) & 255U) - 127U + ((bits & 0x7fffffU) != 0U ? 1U : 0U)) + 127;
  return __int_as_float(biased << 23);
}
__device__ __forceinline__ unsigned act_quant_pair(float a, float b, float scale) {
  const float2 clamped = make_float2(fminf(fmaxf(__fdiv_rn(a, scale), -448.0F), 448.0F),
                                     fminf(fmaxf(__fdiv_rn(b, scale), -448.0F), 448.0F));
  return __nv_cvt_float2_to_fp8x2(clamped, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned act_quant_byte(float scale) {
  return __nv_cvt_float_to_e8m0(scale, __NV_SATFINITE, cudaRoundPosInf);
}
// E4M3 code -> float (exact).
__device__ __forceinline__ float e4m3_to_float(unsigned code) {
  __nv_fp8_e4m3 value;
  value.__x = static_cast<__nv_fp8_storage_t>(code & 0xffU);
  return static_cast<float>(value);
}

// One thread = 4 consecutive BF16 of a row; 8 consecutive lanes = one 32-wide
// block (columns % 32 == 0 keeps every block inside one warp's 8-lane group).
// In place, x_out == x: each thread reads its four values before writing them.
template <bool Inplace>
__global__ void __launch_bounds__(256) act_quant_rows(const __nv_bfloat16* x, std::uint8_t* fp8,
                                                      std::uint8_t* scale_bytes,
                                                      __nv_bfloat16* x_out, int rows,
                                                      int columns) {
  MIRAGE_V41_PDL_ENTRY();
  const int quads = columns / 4;
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool active = index < static_cast<long long>(rows) * quads;
  const long long row = active ? index / quads : 0;
  const int quad = active ? static_cast<int>(index % quads) : 0;
  uint2 raw = make_uint2(0U, 0U);
  if (active) raw = *reinterpret_cast<const uint2*>(x + row * columns + 4LL * quad);
  const float v[4]{bf16_bits_to_float(raw.x & 0xffffU), bf16_bits_to_float(raw.x >> 16),
                   bf16_bits_to_float(raw.y & 0xffffU), bf16_bits_to_float(raw.y >> 16)};
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int distance = 4; distance != 0; distance /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, distance));
  const float scale = act_quant_scale(amax);
  const unsigned byte = act_quant_byte(scale);
  const unsigned word = act_quant_pair(v[0], v[1], scale) | (act_quant_pair(v[2], v[3], scale) << 16);
  if (!active) return;
  if constexpr (Inplace) {
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = mul_rn(e4m3_to_float(word >> (8 * i)), scale);
    const uint2 out = make_uint2(
        static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(w[0]))) |
            (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(w[1]))) << 16),
        static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(w[2]))) |
            (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(w[3]))) << 16));
    *reinterpret_cast<uint2*>(x_out + row * columns + 4LL * quad) = out;
  } else {
    *reinterpret_cast<unsigned*>(fp8 + row * columns + 4LL * quad) = word;
  }
  if ((quad & 7) == 0) scale_bytes[row * (columns / 32) + quad / 8] = static_cast<std::uint8_t>(byte);
}

// ---- mHC dot (cuBLAS dot_kernel + reduce_1Block_kernel at n = 1) ----------
constexpr int kHcK = 20480;
constexpr int kHcBlocks = 18;
constexpr int kHcSteps = 5;    // ceil(20480 / 4608)
constexpr int kHcOutputs = 24;
constexpr int kHcCtas = kHcBlocks * kHcOutputs;  // one output per CTA, as cuBLAS's grid (18, 1, 24)

__global__ void __launch_bounds__(128) mhc_dot_m1(const float* __restrict__ fn,
                                                 const float* __restrict__ flat,
                                                 float* __restrict__ partial,
                                                 float* __restrict__ mixes,
                                                 unsigned* __restrict__ counter) {
  MIRAGE_V41_PDL_ENTRY();
  __shared__ float red[128];
  __shared__ bool last;
  const int b = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y);
  const int t = static_cast<int>(threadIdx.x);
  const int g = b * 128 + t;
  const float* f = fn + static_cast<std::size_t>(j) * kHcK;
  float acc0 = 0.0F, acc1 = 0.0F;
#pragma unroll
  for (int i = 0; i < kHcSteps; ++i) {
    const int e = 2 * g + 4608 * i;
    if (e < kHcK) {
      acc0 = fma_rn(f[e], flat[e], acc0);
      acc1 = fma_rn(f[e + 1], flat[e + 1], acc1);
    }
  }
  red[t] = add_rn(add_rn(0.0F, acc0), acc1);
  __syncthreads();
  if (t < 64) red[t] = add_rn(red[t], red[t + 64]);
  __syncthreads();
  if (t < 32) {
    float v = add_rn(red[t], red[t + 32]);
#pragma unroll
    for (int h = 16; h > 0; h >>= 1) v = add_rn(v, __shfl_down_sync(0xffffffffU, v, h));
    if (t == 0) partial[j * kHcBlocks + b] = v;
  }
  // The last of the 18 x 24 CTAs reduces the 18 partials of every output.
  __threadfence();
  __syncthreads();
  if (t == 0) last = atomicAdd(counter, 1U) == kHcCtas - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (t < 24) {
    const float* p = partial + t * kHcBlocks;
    float lane[4];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      float v = 0.0F;
      for (int j = l; j < 32; j += 4) v = add_rn(j < kHcBlocks ? __ldcg(p + j) : 0.0F, v);
      lane[l] = v;
    }
    float sum = add_rn(0.0F, lane[0]);
    sum = add_rn(sum, lane[1]);
    sum = add_rn(sum, lane[2]);
    sum = add_rn(sum, lane[3]);
    mixes[t] = add_rn(fma_rn(sum, 1.0F, 0.0F), 0.0F);
  }
  if (t == 0) *counter = 0U;  // the next launch on this stream starts from zero
}

}  // namespace

extern "C" cudaError_t mirage_v41_act_quant(const void* x, void* fp8, void* scale_bytes, int rows,
                                            int columns, cudaStream_t stream) {
  if (x == nullptr || fp8 == nullptr || scale_bytes == nullptr || rows < 1 || rows > 65536 ||
      columns < 32 || columns % 32 != 0 || reinterpret_cast<std::uintptr_t>(x) % 8 != 0 ||
      reinterpret_cast<std::uintptr_t>(fp8) % 4 != 0)
    return cudaErrorInvalidValue;
  const long long threads = static_cast<long long>(rows) * (columns / 4);
  return mirage_v41_pdl_launch(act_quant_rows<false>, dim3(static_cast<unsigned>((threads + 255) / 256)),
                               dim3(256), 0, stream, static_cast<const __nv_bfloat16*>(x),
                               static_cast<std::uint8_t*>(fp8), static_cast<std::uint8_t*>(scale_bytes),
                               static_cast<__nv_bfloat16*>(nullptr), rows, columns);
}

extern "C" cudaError_t mirage_v41_act_quant_inplace(void* x, void* scale_bytes, int rows, int columns,
                                                    cudaStream_t stream) {
  if (x == nullptr || scale_bytes == nullptr || rows < 1 || rows > 65536 || columns < 32 ||
      columns % 32 != 0 || reinterpret_cast<std::uintptr_t>(x) % 8 != 0)
    return cudaErrorInvalidValue;
  const long long threads = static_cast<long long>(rows) * (columns / 4);
  return mirage_v41_pdl_launch(act_quant_rows<true>, dim3(static_cast<unsigned>((threads + 255) / 256)),
                               dim3(256), 0, stream, static_cast<const __nv_bfloat16*>(x),
                               static_cast<std::uint8_t*>(nullptr), static_cast<std::uint8_t*>(scale_bytes),
                               static_cast<__nv_bfloat16*>(x), rows, columns);
}

extern "C" cudaError_t mirage_v41_attention_input_quant(void* attended, void* temporary_scale_bytes,
                                                        int rows, std::uint32_t profile,
                                                        cudaStream_t stream) {
  return mirage_v41_attention_input_quant_heads(attended, temporary_scale_bytes, rows, 32, profile,
                                                stream);
}

extern "C" cudaError_t mirage_v41_attention_input_quant_heads(void* attended,
                                                              void* temporary_scale_bytes, int rows,
                                                              int heads, std::uint32_t profile,
                                                              cudaStream_t stream) {
  using namespace mirage::backends::deepseek_v41_ffn;
  if (!valid_attention_profile(static_cast<V41AttentionProfile>(profile))) return cudaErrorInvalidValue;
  if (rows < 1 || rows > 65536 || (heads != 32 && heads != 16)) return cudaErrorInvalidValue;
  if (profile == static_cast<std::uint32_t>(V41AttentionProfile::september_v1)) return cudaSuccess;
  return mirage_v41_act_quant_inplace(attended, temporary_scale_bytes, rows, heads * 512, stream);
}

extern "C" cudaError_t mirage_v41_mhc_dot(const float* fn, const float* flat, float* partial,
                                          float* mixes, unsigned* counter, cudaStream_t stream) {
  if (fn == nullptr || flat == nullptr || partial == nullptr || mixes == nullptr || counter == nullptr)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(mhc_dot_m1, dim3(kHcBlocks, kHcOutputs), dim3(128), 0, stream, fn, flat,
                               partial, mixes, counter);
}

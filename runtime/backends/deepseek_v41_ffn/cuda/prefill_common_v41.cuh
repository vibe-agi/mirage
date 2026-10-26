// Shared device helpers of the DeepSeek-V4.1 prefill (M-row) kernels. Every
// rounding step is explicit PTX or an _rn intrinsic, so nvcc contraction cannot
// change it; library functions (expf, rsqrtf, powf, sincosf) are called exactly
// as the admitted glue.cu does, and the prefill objects are compiled with the
// same flags (no fast math).
#pragma once

#include "pdl_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage_v41_prefill {

__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sub_rn(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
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
__device__ __forceinline__ float bf(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ float bf_lo(unsigned word) { return __uint_as_float(word << 16); }
__device__ __forceinline__ float bf_hi(unsigned word) { return __uint_as_float(word & 0xffff0000U); }
__device__ __forceinline__ unsigned short bf16_bits(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ unsigned pack_bf16(float low, float high) {
  return static_cast<unsigned>(bf16_bits(low)) | (static_cast<unsigned>(bf16_bits(high)) << 16);
}
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float pos_inf() { return __int_as_float(0x7f800000); }

}  // namespace mirage_v41_prefill

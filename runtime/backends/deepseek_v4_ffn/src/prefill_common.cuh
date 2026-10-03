// Shared device helpers of the V4 prefill (M-row) kernels. Every rounding step
// is explicit PTX or an _rn intrinsic so nvcc contraction cannot change it.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <cuda_fp4.h>
#pragma GCC diagnostic pop
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage_v4_prefill {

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
__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float bf(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ float bf(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ unsigned short bf16_bits(float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float round_bf16(float x) { return bf(bf16_bits(x)); }
__device__ __forceinline__ unsigned pack_bf16(float low, float high) {
  return static_cast<unsigned>(bf16_bits(low)) | (static_cast<unsigned>(bf16_bits(high)) << 16);
}
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }

// The admitted TileLang act_quant scale: amax clamp 1e-4, UE8M0 round-up of
// amax * fl(1/448).
__device__ __forceinline__ float act_quant_scale(float amax) {
  const float v = fmaxf(amax, 0x1.a36e2eb1c432dp-14f) * 0x1.2492492492492p-9f;
  const unsigned bits = __float_as_uint(v);
  const int biased =
      static_cast<int>(((bits >> 23) & 255U) - 127U + ((bits & 0x7fffffU) != 0U ? 1U : 0U)) + 127;
  return __int_as_float(biased << 23);
}
__device__ __forceinline__ float warp_amax(float amax) {
#pragma unroll
  for (int distance = 16; distance != 0; distance /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, distance));
  return amax;
}
__device__ __forceinline__ unsigned quant_pair(float a, float b, float scale) {
  const float2 clamped = make_float2(fminf(fmaxf(__fdiv_rn(a, scale), -448.0F), 448.0F),
                                     fminf(fmaxf(__fdiv_rn(b, scale), -448.0F), 448.0F));
  return __nv_cvt_float2_to_fp8x2(clamped, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned fake_quant_pair(float a, float b, float scale) {
  const __half2_raw raw = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(quant_pair(a, b, scale)), __NV_E4M3);
  const float2 value = __half22float2(__half2(raw));
  return pack_bf16(__fmul_rn(value.x, scale), __fmul_rn(value.y, scale));
}
__device__ __forceinline__ std::uint8_t ue8m0(float scale) {
  return __nv_cvt_float_to_e8m0(scale, __NV_SATFINITE, cudaRoundPosInf);
}
// act_quant of one 128-column block held by one warp, 4 values per lane.
__device__ __forceinline__ void quant_block4(const float (&value)[4], unsigned* fp8_word,
                                             std::uint8_t* scale_byte, int lane) {
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(value[i]));
  const float scale = act_quant_scale(warp_amax(amax));
  *fp8_word = quant_pair(value[0], value[1], scale) | (quant_pair(value[2], value[3], scale) << 16);
  if (lane == 0) *scale_byte = ue8m0(scale);
}

// torch block_x_reduce for a group of BW threads (shared tree over offsets
// BW/2 .. 32, then shfl_down 16..1); `row` is the group's scratch of BW floats.
// All threads of the CTA must call it (it synchronizes when BW > 32).
template <int BW>
__device__ __forceinline__ float block_x_sum(float value, float* row, int x) {
  if constexpr (BW > 32) {
    row[x] = value;
#pragma unroll
    for (int offset = BW / 2; offset >= 32; offset /= 2) {
      __syncthreads();
      if (x < offset) {
        value = add_rn(value, row[x + offset]);
        row[x] = value;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    value = add_rn(value, __shfl_down_sync(0xffffffffU, value, offset));
  return value;
}

__device__ __forceinline__ void ldsm_x4_b16(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// RoPE angle of `pair` at `position`: the layer's fp32 [positions][32][2] table,
// or (window layers, table null) base 10000 computed exactly as the decode
// kernels do (graph_glue.cu rope / fused_rope_tail).
__device__ __forceinline__ void rope_angle(const float* table, int position, int pair,
                                           float& cosine, float& sine) {
  if (table) {
    cosine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2];
    sine = table[(static_cast<std::size_t>(position) * 32 + pair) * 2 + 1];
  } else {
    const float frequency = 1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
    sincosf(__fmul_rn(static_cast<float>(position), frequency), &sine, &cosine);
  }
}

// Hadamard (128, butterflies in fp32: exact) times fl(128^-0.5) rounded to
// BF16, then the TileLang fp4_act_quant (block 32, inplace) for one 128-wide
// row held by a warp, lane = columns 4 lane .. 4 lane + 3 (block 32 = lanes
// 8b .. 8b + 7): amax clamp 6 * 2^-126, scale = 2^ceil(log2(amax * fl(1/6))),
// E2M1 RN of clamp(x / scale, -6, 6), times scale. hadamard = false skips it.
__device__ __forceinline__ void hadamard_fp4_lane(float (&v)[4], int lane, bool hadamard) {
  if (hadamard) {
#pragma unroll
    for (int stride = 1; stride < 4; stride <<= 1)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (!(i & stride)) {
          const float a = v[i], b = v[i + stride];
          v[i] = __fadd_rn(a, b);
          v[i + stride] = __fsub_rn(a, b);
        }
#pragma unroll
    for (int stride = 4; stride < 128; stride <<= 1) {
      const int mask = stride >> 2;
      const bool upper = (lane & mask) != 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float other = __shfl_xor_sync(0xffffffffU, v[i], mask);
        v[i] = upper ? __fsub_rn(other, v[i]) : __fadd_rn(v[i], other);
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = round_bf16(mul_rn(v[i], 0x1.6a09e6p-4F));
  }
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(v[i]));
#pragma unroll
  for (int d = 4; d != 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, d));
  amax = fmaxf(amax, 6.0F * 0x1p-126F);
  const unsigned bits = __float_as_uint(mul_rn(amax, 0x1.555556p-3F));
  const int exponent = static_cast<int>((bits >> 23) & 255U) - 127 + ((bits & 0x7fffffU) != 0U ? 1 : 0);
  const float scale = __int_as_float((exponent + 127) << 23);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float q = fminf(fmaxf(__fdiv_rn(v[i], scale), -6.0F), 6.0F);
    const __nv_fp4_storage_t f = __nv_cvt_float_to_fp4(q, __NV_E2M1, cudaRoundNearest);
    const __half_raw h = __nv_cvt_fp4_to_halfraw(f, __NV_E2M1);
    v[i] = mul_rn(__half2float(__half(h)), scale);
  }
}

__device__ __forceinline__ unsigned smem_u32(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

}  // namespace mirage_v4_prefill

// CUDA replica of the frozen serving WO-A input quant (Triton cubin
// woa-native/quant-aot/quant.cubin, entry _fused_inv_rope_fp8_quant_per_head):
// inverse RoPE of the rope tail (dims 448..511) at each token's position, then
// per (token, head, 128-dim block) FP8 E4M3 quantization with a UE8M0 scale.
// The arithmetic (prefill_woa_quant.cuh) is the cubin's instruction for
// instruction; the only change is the schedule: one CTA per token, a warp per
// head, a lane per 16 contiguous dims (16-byte loads and stores, all of a
// warp's loads in flight at once). tests/prefill_woa_quant_test.cu compares it
// with the cubin byte for byte (FP8 bytes and the whole padded scale array).
#include "prefill_woa_quant.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

using namespace mirage_woa;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ uint4 load16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// One head row of 512 dims: lane l holds dims 16l .. 16l + 15 (block l / 8).
// Rope lanes (l >= 28) get the pair cos/sin c[p], s[p] of pairs 8 (l - 28) + p.
// Returns the 16 FP8 bytes of the lane and the head's packed scale word (valid
// in every lane).
__device__ __forceinline__ uint4 quant_row16(const uint4 (&v)[2], int lane, const float (&c)[8],
                                             const float (&s)[8], unsigned& word) {
  float x[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const unsigned w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      x[8 * i + 2 * k] = bf16_to_f32(static_cast<unsigned short>(w[k] & 0xffffu));
      x[8 * i + 2 * k + 1] = bf16_to_f32(static_cast<unsigned short>(w[k] >> 16));
    }
  }
  if (lane >= 28) {
#pragma unroll
    for (int p = 0; p < 8; ++p) inv_rope(x[2 * p], x[2 * p + 1], c[p], s[p]);
  }
  float a = 0.0F;
#pragma unroll
  for (int i = 0; i < 16; ++i) a = fabs_max(a, x[i]);
  a = fmax_(a, __shfl_xor_sync(0xffffffffu, a, 1));
  a = fmax_(a, __shfl_xor_sync(0xffffffffu, a, 2));
  a = fmax_(a, __shfl_xor_sync(0xffffffffu, a, 4));
  const float scale = block_scale(a);
  const Divisor d = divisor(scale);
  unsigned q[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) q[k] = quant_pair(x[2 * k], x[2 * k + 1], d);
  // Block b's byte comes from lane 8b; byte b of the word.
  const unsigned byte = scale_byte(scale) << (8 * (lane >> 3));
  unsigned sum = byte;
  sum |= __shfl_xor_sync(0xffffffffu, sum, 8);
  sum |= __shfl_xor_sync(0xffffffffu, sum, 16);
  word = sum;
  return make_uint4(q[0] | (q[1] << 16), q[2] | (q[3] << 16), q[4] | (q[5] << 16), q[6] | (q[7] << 16));
}

template <int kHeadsPerWarp>
__global__ void __launch_bounds__(kThreads) woa_quant_kernel(
    const unsigned short* __restrict__ in, const long long* __restrict__ positions,
    const float* __restrict__ cos_sin, unsigned char* __restrict__ fp8, int* __restrict__ scales, int tokens,
    long long o_token, long long o_head, long long cs_stride, long long x_group, long long x_token,
    long long s_group, long long s_k) {
  const int t = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  if (t >= tokens) {  // padded token: its scale words are 0 (the cubin's pad stores)
    for (int h = static_cast<int>(threadIdx.x); h < kHeadsPerWarp * kWarps; h += kThreads)
      scales[(h >> 3) * s_group + (h & 7) * s_k + t] = 0;
    return;
  }
  uint4 v[kHeadsPerWarp][2];
#pragma unroll
  for (int i = 0; i < kHeadsPerWarp; ++i) {
    const int h = warp + kWarps * i;
    const unsigned short* row = in + t * o_token + h * o_head + 16 * lane;
    v[i][0] = load16(row);
    v[i][1] = load16(row + 8);
  }
  float c[8], s[8];
  if (lane >= 28) {
    const float* row = cos_sin + positions[t] * cs_stride + 8 * (lane - 28);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      c[p] = __ldg(row + p);
      s[p] = __ldg(row + 32 + p);
    }
  } else {
#pragma unroll
    for (int p = 0; p < 8; ++p) c[p] = s[p] = 0.0F;
  }
#pragma unroll
  for (int i = 0; i < kHeadsPerWarp; ++i) {
    const int h = warp + kWarps * i;
    unsigned word;
    const uint4 q = quant_row16(v[i], lane, c, s, word);
    *reinterpret_cast<uint4*>(fp8 + (h >> 3) * x_group + t * x_token + (h & 7) * 512 + 16 * lane) = q;
    if (lane == 0) scales[(h >> 3) * s_group + (h & 7) * s_k + t] = static_cast<int>(word);
  }
}

}  // namespace

// Replica of the Triton WO-A quant launch at grid (padded_tokens, heads): the
// same parameters (strides in elements of their arrays; the cubin's
// cache_pos = cs_stride, sin at +32 floats of a position's cos/sin row) and
// the same bytes: fp8[(h >> 3) * x_group + t * x_token + (h & 7) * 512 + d],
// scale word [(h >> 3) * s_group + (h & 7) * s_k + t] for t < tokens, and 0 in
// the scale words of the padded tokens tokens .. padded_tokens - 1. heads must
// be 8, 16 or 32; the input rows and the FP8 rows must be 16-byte aligned
// (o_token, o_head multiples of 8; x_group, x_token multiples of 16).
extern "C" cudaError_t mirage_deepseek_v4_prefill_woa_quant(
    const void* input, const long long* positions, const float* cos_sin, void* fp8, int* scales, int tokens,
    int padded_tokens, int heads, int o_token, int o_head, int cs_stride, int x_group, int x_token, int s_group,
    int s_k, cudaStream_t stream) {
  if (!input || !positions || !cos_sin || !fp8 || !scales || tokens < 0 || padded_tokens < tokens ||
      (heads != 8 && heads != 16 && heads != 32) || o_token % 8 || o_head % 8 || x_group % 16 || x_token % 16 ||
      reinterpret_cast<std::uintptr_t>(input) % 16 || reinterpret_cast<std::uintptr_t>(fp8) % 16)
    return cudaErrorInvalidValue;
  if (padded_tokens == 0) return cudaSuccess;
  const auto* in = static_cast<const unsigned short*>(input);
  auto* out = static_cast<unsigned char*>(fp8);
  if (heads == 32)
    woa_quant_kernel<4><<<padded_tokens, kThreads, 0, stream>>>(in, positions, cos_sin, out, scales, tokens, o_token,
                                                                 o_head, cs_stride, x_group, x_token, s_group, s_k);
  else if (heads == 16)
    woa_quant_kernel<2><<<padded_tokens, kThreads, 0, stream>>>(in, positions, cos_sin, out, scales, tokens, o_token,
                                                                 o_head, cs_stride, x_group, x_token, s_group, s_k);
  else
    woa_quant_kernel<1><<<padded_tokens, kThreads, 0, stream>>>(in, positions, cos_sin, out, scales, tokens, o_token,
                                                                 o_head, cs_stride, x_group, x_token, s_group, s_k);
  return cudaGetLastError();
}

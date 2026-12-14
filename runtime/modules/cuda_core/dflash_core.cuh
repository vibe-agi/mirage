// Mirage L2 Shared DFlash2 Speculative Decoding Primitives.
//
// Provides shared GQA KV-reuse attention tile helpers and confidence-cutoff math
// shared by GLM-5.3-Flash and Kimi K3.1 V2 graph-closed DFlash2 drafters.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

namespace mirage::cuda_core {

#if defined(__CUDACC__)
#define MIRAGE_DFLASH_HD __host__ __device__ __forceinline__
#else
#define MIRAGE_DFLASH_HD inline
#endif

// Number of KV chunks of size `chunk_k` covering [max(0, pos0 - window), pos0 + rows).
MIRAGE_DFLASH_HD int dflash_kv_chunks(int pos0, int rows, int window, int chunk_k) noexcept {
  const int first = pos0 > window ? pos0 - window : 0;
  const int last = pos0 + rows;
  const int span = last > first ? (last - first) : 0;
  return (span + chunk_k - 1) / chunk_k;
}

// Ring buffer slot for absolute position `pos` in a power-of-two ring of length `ring`.
MIRAGE_DFLASH_HD int dflash_ring_slot(int pos, int ring) noexcept { return pos & (ring - 1); }

#if defined(__CUDACC__)
// Warp-level FP32 max & sum reductions (deterministic butterfly order).
__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, off));
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
  return v;
}
#endif

#undef MIRAGE_DFLASH_HD

}  // namespace mirage::cuda_core

// Mirage L2 Shared Sparse MLA & DCP=4 (Distributed Context Parallel) Primitives.
//
// Shared across Kimi K3.1 V2 (1M context DCP=4 FP8 MLA) and GLM-5.3-Flash (Sparse MLA).
// Provides deterministic DCP=4 64-token block ownership/slot mapping and online softmax merge helpers.
#pragma once

#include <cstdint>

namespace mirage::cuda_core {

#if defined(__CUDACC__)
#define MIRAGE_MLA_HD __host__ __device__ __forceinline__
#else
#define MIRAGE_MLA_HD inline
#endif

inline constexpr int kDcp4Block = 64;
inline constexpr int kDcp4World = 4;
inline constexpr int kDcp4Cycle = kDcp4Block * kDcp4World;  // 256 tokens per full 4-rank cycle

// Rank [0..3] owning absolute token position `pos` under contiguous 64-token DCP=4 sharding.
MIRAGE_MLA_HD int dcp4_owner(int pos) noexcept { return (pos >> 6) & 3; }

// Local KV slot index on owning rank for absolute token position `pos`.
MIRAGE_MLA_HD int dcp4_local_slot(int pos) noexcept { return ((pos >> 8) << 6) | (pos & 63); }

// Maximum local slots required per rank for total context capacity `cap_tokens`.
MIRAGE_MLA_HD int dcp4_local_capacity(int cap_tokens) noexcept {
  return ((cap_tokens + kDcp4Cycle - 1) / kDcp4Cycle) * kDcp4Block;
}

// Count of positions in [0, total_tokens) owned by `rank`.
MIRAGE_MLA_HD int dcp4_owned_count(int total_tokens, int rank) noexcept {
  if (total_tokens <= 0 || rank < 0 || rank >= kDcp4World) return 0;
  const int full_cycles = total_tokens / kDcp4Cycle;
  const int rem = total_tokens - full_cycles * kDcp4Cycle;
  const int r_start = rank * kDcp4Block;
  int extra = rem - r_start;
  if (extra < 0) extra = 0;
  if (extra > kDcp4Block) extra = kDcp4Block;
  return full_cycles * kDcp4Block + extra;
}

#undef MIRAGE_MLA_HD

}  // namespace mirage::cuda_core

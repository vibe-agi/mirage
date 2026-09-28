#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace mirage::backends::qwen3_moe_resident::embedded {

// Private compile-time facts emitted only after offline artifact admission.
// This is not an online receipt parser or a new public Package/Plugin ABI.
struct TmaRecipe {
  std::array<std::uint64_t, 2> dimensions;
  std::array<std::uint32_t, 2> box;
  std::uint64_t outer_stride_bytes;
  std::uint32_t element_bytes;
  std::uint32_t swizzle_bytes;
};
struct GemmArtifact {
  const unsigned char* cubin;
  const char* entry;
  std::uint32_t n, k, smem_bytes;
  std::array<TmaRecipe, 5> tma;
  std::uint32_t grid_x{48}, threads{384};
};

}  // namespace mirage::backends::qwen3_moe_resident::embedded

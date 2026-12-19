#pragma once

namespace mirage::k31::v2 {

// All four ranks exchange one row per token. RDMA strides are in BF16
// words, whereas the router projection's output stride is in floats.
template <typename BF, int Latent, int Experts>
struct alignas(16) RouterRow {
  static_assert(sizeof(BF) == 2 && sizeof(float) == 4);
  static_assert(Latent % 8 == 0 && Experts % 8 == 0);
  static constexpr int words = Latent + 2 * Experts;
  static constexpr int float_stride = words / 2;
  BF latent[Latent];
  float logits[Experts];
};

}  // namespace mirage::k31::v2

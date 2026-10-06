#pragma once

#include <cstdint>

namespace mirage::model_service {

// Generic sampling parameters of one request (protocol v2 "sampling"). The
// default (temperature 0) is greedy decoding. How a target turns them into a
// token is its own exact definition, but the draw for the token at absolute
// position p may depend only on the logits, these parameters and p, so a
// continued session draws what a fresh run of the same prompt draws.
struct SamplingParams final {
  float temperature{0.0F};
  float top_p{1.0F};
  std::uint32_t top_k{0};  // 0 = no top-k cut
  std::uint64_t seed{0};
  [[nodiscard]] bool greedy() const noexcept { return !(temperature > 0.0F); }
  friend bool operator==(const SamplingParams&, const SamplingParams&) = default;
};

}  // namespace mirage::model_service

#pragma once

#include <cstdint>

namespace mirage::backends::deepseek_v41_ffn {

// Model arithmetic, selected by authenticated target admission. Keep this
// independent of CUDA and of performance opt-outs.
enum class V41AttentionProfile : std::uint32_t { september_v1 = 0, flash_1017_v1 = 1 };

[[nodiscard]] constexpr bool valid_attention_profile(V41AttentionProfile profile) noexcept {
  return profile == V41AttentionProfile::september_v1 || profile == V41AttentionProfile::flash_1017_v1;
}

}  // namespace mirage::backends::deepseek_v41_ffn

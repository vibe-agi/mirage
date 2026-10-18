#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cstdint>
#include <type_traits>

using namespace mirage::backends::deepseek_v41_ffn;

static_assert(std::is_same_v<std::underlying_type_t<V41AttentionProfile>, std::uint32_t>);
static_assert(static_cast<std::uint32_t>(V41AttentionProfile::september_v1) == 0);
static_assert(static_cast<std::uint32_t>(V41AttentionProfile::flash_1017_v1) == 1);
static_assert(std::is_aggregate_v<ActivationInput>);
static_assert(valid_attention_profile(V41AttentionProfile::september_v1));
static_assert(valid_attention_profile(V41AttentionProfile::flash_1017_v1));
static_assert(!valid_attention_profile(static_cast<V41AttentionProfile>(2)));
static_assert(!valid_attention_profile(static_cast<V41AttentionProfile>(UINT32_MAX)));

int main() {
  // Existing aggregate callers retain the September arithmetic by default.
  ActivationInput activation{};
  return activation.attention_profile == V41AttentionProfile::september_v1 ? 0 : 1;
}

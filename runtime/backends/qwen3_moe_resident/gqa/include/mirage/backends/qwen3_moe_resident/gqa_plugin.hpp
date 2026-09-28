#pragma once
#include "mirage/kernel_plugin.hpp"
#include <memory>

namespace mirage::backends::qwen3_moe_resident {
struct GqaActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};
// C1 decode or C1024 causal rows, 32/4 GQA, D128, BF16 NHD packed-KV.
// Valid T is1..capacity and position+T<=8192; T1 retains swapped split decode.
// Own CUDA computation is only append/metadata; attention uses pinned FA2
// device functions. Native numerical qualification is separate from this ID.
const ResidentKernelPluginV1& gqa_plugin() noexcept;
inline constexpr std::size_t gqa_workspace_bytes = 374016;
}  // namespace mirage::backends::qwen3_moe_resident

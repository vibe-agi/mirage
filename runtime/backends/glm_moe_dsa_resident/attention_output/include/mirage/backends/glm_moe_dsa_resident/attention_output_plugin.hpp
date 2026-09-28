#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Fixed M=1 native FP8 o-projection. Activation owns/preloads its current CUDA
// context; Runtime supplies and drains every borrowed buffer/stream, including
// after partially submitted failures, before destroying the Plugin.
struct AttentionOutputActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& attention_output_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

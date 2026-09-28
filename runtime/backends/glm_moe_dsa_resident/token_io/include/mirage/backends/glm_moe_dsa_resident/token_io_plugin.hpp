#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

struct TokenIoActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Private sm_121 BF16 embedding (M=1..5) and M=1 greedy operation; no workspace. Create
// retains the supplied CUDA context owner and prepares both AOT kernels with
// that context current. Runtime drains all streams before destroying instances.
// Invalid device token IDs or any nonfinite logit trap before output writes.
// Completion observes a context-fatal CUDA error: retire the activation and
// rebuild its context, never attempt recovery through ModelSession::reset().
[[nodiscard]] const ResidentKernelPluginV1& token_io_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

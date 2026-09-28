#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// create requires the owned SM121/48-SM context to be current. It prepares one
// cuBLAS handle and completes both fixed-shape warmups before publication.
// launch borrows Runtime-owned streams and buffers only during submission;
// all submitted work must drain before releasing them or destroying the instance,
// including after a partially submitted failure. No checkpoint layouts are read
// or repacked: both Kernel IDs consume the finalized contiguous Resident views.
struct LatentBmmActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& latent_bmm_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

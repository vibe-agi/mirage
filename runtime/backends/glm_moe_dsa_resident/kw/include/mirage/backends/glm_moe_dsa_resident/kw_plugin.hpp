#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// create requires the owned SM121/48-SM context to be current. It prepares one
// native cuBLAS handle and drains every T=1..selected-capacity warmup before
// returning. The v1 descriptor admits only C=1/C=2 and launch requires
// 1<=T<=C. Launch borrows Runtime buffers/stream only during submission;
// Runtime must drain all submitted work before releasing those buffers or
// destroying the instance, including after a partially submitted failure.
struct KwActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

[[nodiscard]] const ResidentKernelPluginV1& kw_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

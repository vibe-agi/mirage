#pragma once

#include "mirage/kernel_plugin.hpp"

#include <cstdint>

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Experiment-private scheduling seam. It is deliberately outside the generic
// Runtime and every public Plugin ABI: a two-node Store may notify one native
// coordinator after its local Owner has completed, while the remote Owner is
// still in flight.
class LocalOwnerTailHook {
 public:
  virtual ~LocalOwnerTailHook() = default;
  [[nodiscard]] virtual KernelStatusV1 begin(
      std::uint32_t layer, const ResidentLaunchV1&) noexcept = 0;
};

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

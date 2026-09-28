#pragma once

#include "mirage/kernel_plugin.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Full/shared-indexer C1 or C2: respectively 128 or 2112 linear physical
// slots and the Plan's separate Q/KV/KPE buffers (plus index-K only for full).
// create preloads all selected descriptor variants and requires this owned CUDA context current;
// launch requires it current too and only enqueues on the caller's stream.
// The caller must keep all buffers alive and drain submitted work before
// destroy, including after a failed submission. Cleanup failure terminates.
struct NormRopeActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
};

// Caller precondition: for every active row r, inputs[3]'s device int64 is
// launch.position + r. It also supplies slot_mapping: physical slot equals
// that position, with no padding. This Plugin checks the complete host-side
// position/tokens bounds and metadata/addresses, NOT device token values.
// It does not bind or clear TopK: the downstream full-indexer TopK node owns
// initialization; shared-indexer nodes have no TopK write port. Numerical
// qualification of each variant/position is tracked separately from admission.
[[nodiscard]] const ResidentKernelPluginV1& norm_rope_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

#pragma once

#include "mirage/backends/glm_moe_dsa_resident/driver_shared_bundle.hpp"

#include <memory>

namespace mirage::backends::glm_moe_dsa_resident {

// Register as immutable Plugin-private activation input. The context owner
// keeps expected_context alive; create copies that owner and
// borrows the paths/descriptors only for the call. No source path reaches run().
struct SharedExpertActivationInput final {
  SharedExpertBundlePaths bundle_paths;
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  // Optional acceptance tap. The callback and owner are supplied together;
  // owner.get() is its state. Capture storage must be preallocated and isolated
  // for each observed stream. Both owners survive until drained destruction.
  SharedExpertOutputObserver observe_shared{};
  std::shared_ptr<const void> observer_owner{};
};

// Separate from the Router-only target. One instance owns one shared Driver
// for every selected node. Both create and launch require expected_context to
// be current; launch never changes contexts. All buffers remain Runtime-owned.
// The caller drains every launch, including failures, before destroy. Destroy
// retires the Driver before releasing its context owner. No callback throws.
[[nodiscard]] const ResidentKernelPluginV1& shared_expert_plugin() noexcept;

}  // namespace mirage::backends::glm_moe_dsa_resident

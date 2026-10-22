#pragma once

#include "model_runtime.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace mirage::model_runtime_candidate {

// Internal activation-only customization, after complete local catalog/FD/
// provenance/Plan admission. The callback must own the admitted pool (not
// reopen it); it may borrow Plan only during this call. Additional allocations
// are reserved against the same activation ceiling before anything is loaded.
// This is not a JSON schema, Plugin ABI, or permission to bypass local checks.
struct ExpertStoreFactory {
  std::size_t additional_allocation_bytes{};
  std::function<std::shared_ptr<ExpertStorePort>(
      std::unique_ptr<PackageRuntime>, const PlanSpec&, std::size_t pool_index)> activate;
};

// Optional activation-time placement of an already verified Resident image.
// The callback must copy bytes unchanged and return owned storage, not model
// logic. The source/FD owner is retained independently by the loader. Its extra
// allocations must fit the declared bound, reserved before any native memory.
struct ResidentImageFactory {
  std::size_t additional_allocation_bytes{};
  std::function<ResidentImage(std::span<const std::byte>, std::size_t alignment)> activate;
  // After a successful placement the verified mapped-host source image is dead
  // weight (the bound FDs stay open regardless). Opt in to release it so a
  // device copy does not double the Resident footprint for the Runtime lifetime.
  bool release_source_after_placement{false};
};

// Model-specific immutable files admitted by the generic Package/Binding
// boundary. The callback may retain owner and the FD value through it; the
// span itself is borrowed only for this call. It prepares already-registered
// Plugin activation input before any Plugin create callback runs.
struct BoundModelArtifact {
  std::string artifact_id;
  std::string role;
  int fd{-1};
  std::uint64_t bytes{};
  std::string sha256;
  std::shared_ptr<const void> owner;
};

struct ModelArtifactFactory {
  std::size_t additional_allocation_bytes{};
  std::function<void(std::span<const BoundModelArtifact>)> activate;
};

// Native activation boundary. Opens the v1 Model Package and local Binding,
// verifies the same FDs used to load the Resident image, and admits its Plan
// through the existing ModelRuntime. No source checkpoint/config parser is used.
// The caller keeps one device/context current through activation and sessions.
// Optional bank payload admission reserves states.max_reserved_bytes plus
// physical arena alignment slack; ModelRuntime checks its exact payload.
// `shared`: the bindings of the Plan operands the root index declares under
// shared_operands (another ModelRuntime's export_operand of this process);
// the declared set and the bound set must be equal, descriptors must match.
[[nodiscard]] std::unique_ptr<ModelRuntime> activate_model_package(
    const std::filesystem::path& activation_manifest, KernelRegistry& kernels,
    std::shared_ptr<ExecutionPlatform> platform,
    const ExpertStoreFactory* expert_store_factory = nullptr,
    const ResidentImageFactory* resident_image_factory = nullptr,
    const ModelArtifactFactory* artifact_factory = nullptr,
    ConversationStateConfig states = {},
    std::span<const SharedOperandBinding> shared = {});

}  // namespace mirage::model_runtime_candidate

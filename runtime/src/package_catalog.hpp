#pragma once

#include "mirage/kernel_plugin.hpp"
#include "mirage/package_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mirage::detail {

// One bounded Expert-index capacity for standalone and retained-FD admission.
// Full execution packages can legitimately exceed 64 MiB of tensor/source
// metadata. This is a private reader limit, not a model dimension or a new ABI.
inline constexpr std::size_t expert_index_metadata_limit_bytes = 512U * 1024U * 1024U;

class UniqueFd {
 public:
  UniqueFd() noexcept = default;
  explicit UniqueFd(int descriptor) noexcept : descriptor_(descriptor) {}
  ~UniqueFd();

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  UniqueFd(UniqueFd&& other) noexcept;
  UniqueFd& operator=(UniqueFd&& other) noexcept;

  [[nodiscard]] int get() const noexcept { return descriptor_; }

 private:
  int descriptor_{-1};
};

struct OwnedTensorView {
  std::string role;
  std::size_t offset;
  std::size_t bytes;
  ScalarType dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> element_strides;

  friend bool operator==(const OwnedTensorView&, const OwnedTensorView&) = default;
};

struct KernelContract {
  std::string kernel_id;
  std::string target_sm;
  std::string quantization_id;
  std::size_t alignment;
  std::size_t slot_bytes;
  std::size_t workspace_bytes_per_token;
  std::size_t max_tokens;
  std::vector<OwnedTensorView> views;
  std::shared_ptr<const void> activation_input;
  LaunchExpert launch_expert{nullptr};
  CreateRoutedKernelV1 create_routed{nullptr};
  DestroyRoutedKernelV1 destroy_routed{nullptr};
  ValidateRoutedNodeV1 validate_routed_node{nullptr};
  LaunchRoutedExpertV1 launch_routed{nullptr};
  ResidentRoutedKernelV1 resident_routed{};
};

struct BoundPackage {
  std::string owner;
  std::string package_identity;
  std::string pack_sha256;
  std::filesystem::path pack_path;
  std::uint64_t pack_bytes;
  UniqueFd descriptor;
};

struct ExpertRecord {
  ExpertKey key;
  std::size_t page_index;
  std::size_t file_index;
  std::uint64_t offset;
  std::size_t bytes;
  std::string sha256;
};

enum class IoMode : std::uint8_t {
  direct_pread,
  io_uring_direct,
};
enum class BufferRegistration : std::uint8_t { required, preferred, disabled };
enum class FaultIntegrity : std::uint8_t { retained_fd, sha256 };

struct ActivationSettings {
  std::size_t arena_slots;
  std::size_t demand_slots;
  std::size_t queue_depth;
  std::size_t prewarm_blocks;
  IoMode io_mode;
  bool register_files;
  BufferRegistration register_buffers;
  FaultIntegrity fault_integrity;
};

struct TargetIdentity {
  std::string model_id;
  std::string revision;
  std::string source_layout_sha256;
  std::string target_sm;
};

// Activation-only, owning input. The caller has checked its local Binding;
// admission independently checks index identity and the actual retained FD.
// Neither metadata nor pack is reopened by pathname on this seam.
struct RetainedPackageInput {
  std::string index_payload;
  BoundPackage pack;
};

struct PackageCatalog {
  std::string model_id;
  std::string revision;
  std::string source_layout_sha256;
  KernelContract kernel;
  ActivationSettings settings;
  std::vector<BoundPackage> packages;
  std::vector<ExpertRecord> experts;
};

[[nodiscard]] PackageCatalog admit_package_catalog(
    TargetIdentity target, ActivationSettings settings,
    std::vector<RetainedPackageInput> packages, KernelRegistry& kernels);

// Internal factory: shared with the legacy manifest entrance, including
// prewarm and exception cleanup. Not a new public Runtime/Plugin ABI.
struct PackageRuntimeActivation {
  [[nodiscard]] static std::unique_ptr<PackageRuntime> activate(PackageCatalog catalog);
  [[nodiscard]] static std::uint64_t known_allocation_bytes(const PackageCatalog& catalog);
};

[[nodiscard]] PackageCatalog load_package_catalog(
    const std::filesystem::path& activation_manifest,
    KernelRegistry& kernels);

}  // namespace mirage::detail

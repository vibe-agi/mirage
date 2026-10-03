#pragma once

#include "mirage/kernel_plugin.hpp"
#include "mirage/package_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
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
  ~UniqueFd() {
    if (descriptor_ >= 0) ::close(descriptor_);
  }

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;
  UniqueFd(UniqueFd&& other) noexcept : descriptor_(std::exchange(other.descriptor_, -1)) {}
  UniqueFd& operator=(UniqueFd&& other) noexcept {
    if (this != &other) {
      if (descriptor_ >= 0) ::close(descriptor_);
      descriptor_ = std::exchange(other.descriptor_, -1);
    }
    return *this;
  }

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
  std::size_t arena_slots;  // LRU cache slots
  std::size_t demand_slots;
  std::size_t queue_depth;
  std::size_t prewarm_blocks;
  IoMode io_mode;
  bool register_files;
  BufferRegistration register_buffers;
  FaultIntegrity fault_integrity;
  std::size_t stream_slots{0};  // scan-resistant streaming ring slots
  // Owner filter: only Expert IDs in [begin, end) of every layer are admitted.
  std::uint64_t expert_id_begin{0};
  std::uint64_t expert_id_end{std::uint64_t{1} << 32U};
};

// Bounded I/O rule shared by both Activation entrances: one demand wave may
// fault every slot, so the queue must cover min(cache + ring slots, 65536).
[[nodiscard]] inline std::size_t required_queue_depth(
    const ActivationSettings& settings) noexcept {
  const auto slots = settings.arena_slots + settings.stream_slots;
  return slots < (std::size_t{1} << 16U) ? slots : (std::size_t{1} << 16U);
}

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
  std::vector<ExpertRecord> experts;  // admitted (owner-filtered), by key
  std::vector<ExpertKey> prewarm_order;  // popularity profile order, or empty
};

// Prewarm popularity profile (schema mirage-expert-profile-v1, written by the
// routing-profile tools). The owners[] entry whose [expert_id_begin,
// expert_id_end) equals the pool's admitted ID range supplies `order`, most
// popular first. Rejects another model/revision, a missing entry, an ID
// outside the range or a duplicate key; other fields are informational.
[[nodiscard]] std::vector<ExpertKey> parse_expert_profile(
    std::string_view payload, std::string_view model_id, std::string_view revision,
    std::uint64_t expert_id_begin, std::uint64_t expert_id_end);
// The admitted Expert-ID range of a catalog: the owner filter when set,
// otherwise [smallest, largest + 1) of its Expert IDs.
[[nodiscard]] std::pair<std::uint64_t, std::uint64_t> admitted_expert_ids(
    const PackageCatalog& catalog) noexcept;
// Reads the profile (bounded) and sets catalog.prewarm_order.
void load_prewarm_profile(PackageCatalog& catalog, const std::filesystem::path& profile);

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

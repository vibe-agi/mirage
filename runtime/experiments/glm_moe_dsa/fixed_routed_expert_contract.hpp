#pragma once

#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace mirage::experiments::glm_moe_dsa {

inline constexpr std::size_t fixed_route_count = 8;

enum class EvidenceGate {
  bounded_eight_distinct_experts,
  weak_single_block_alias,
};

class HarnessContractError final : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct SelectionRequest {
  std::uint32_t layer_id;
  std::array<std::uint32_t, fixed_route_count> route_expert_ids;
  std::optional<std::uint32_t> weak_alias_source_expert;
};

struct SelectedRouteBlock {
  std::size_t route_index;
  std::uint32_t route_expert_id;
  std::uint32_t source_expert_id;
  std::uint64_t pack_offset;
  std::size_t block_bytes;
  std::string block_sha256;
  std::size_t unique_block_index;
};

struct PackageSelection {
  std::filesystem::path package_root;
  std::filesystem::path pack_path;
  std::string package_index_sha256;
  std::string pack_sha256;
  std::uint64_t pack_bytes;
  std::uint32_t layer_id;
  EvidenceGate gate;
  std::size_t distinct_block_count;
  std::array<SelectedRouteBlock, fixed_route_count> routes;
};

struct FixedInputPayload {
  std::array<std::uint16_t, 6'144> hidden_bf16;
  std::array<std::int32_t, fixed_route_count> route_ids;
  std::array<float, fixed_route_count> route_weights;
  std::string hidden_sha256;
  std::string route_ids_sha256;
  std::string route_weights_sha256;
};

// Owns every array referenced by the public v1 descriptors. This type is
// intentionally immovable so those internal pointers cannot become stale.
class FixedDescriptorBundle final {
 public:
  explicit FixedDescriptorBundle(std::uint32_t layer_id) noexcept;

  FixedDescriptorBundle(const FixedDescriptorBundle&) = delete;
  FixedDescriptorBundle& operator=(const FixedDescriptorBundle&) = delete;
  FixedDescriptorBundle(FixedDescriptorBundle&&) = delete;
  FixedDescriptorBundle& operator=(FixedDescriptorBundle&&) = delete;

  [[nodiscard]] const PackageKernelDescriptor& package() const noexcept {
    return package_;
  }
  [[nodiscard]] const ResidentNodeDescriptorV1& node() const noexcept {
    return node_;
  }
  [[nodiscard]] const RoutedDomainDescriptorV1& domain() const noexcept {
    return domain_;
  }

 private:
  std::array<TensorViewDescriptor, 4> package_views_{};
  PackageKernelDescriptor package_{};
  std::array<RuntimeTensorDescriptorV1, 3> inputs_{};
  std::array<RuntimeTensorDescriptorV1, 1> outputs_{};
  ResidentNodeDescriptorV1 node_{};
  RoutedDomainDescriptorV1 domain_{};
};

[[nodiscard]] const char* evidence_gate_name(EvidenceGate gate) noexcept;

[[nodiscard]] PackageSelection validate_and_select_package(
    const nlohmann::json& index, const std::filesystem::path& package_root,
    const std::string& package_index_sha256,
    std::uint64_t observed_pack_bytes, const SelectionRequest& request);

[[nodiscard]] PackageSelection load_and_select_package(
    const std::filesystem::path& package_root,
    const SelectionRequest& request);

[[nodiscard]] FixedInputPayload make_fixed_input(
    const SelectionRequest& request);

void verify_pack_integrity(const PackageSelection& selection);

}  // namespace mirage::experiments::glm_moe_dsa

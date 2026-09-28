#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace mirage::backends::deepgemm_aot::routed {

class RoutedReceiptError final : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct RoutedArtifact final {
  std::string role;
  std::string file;
  std::uint64_t bytes{};
  std::string sha256;
};

struct ProjectionBundleReference final {
  std::filesystem::path root;
  std::string receipt_sha256;
  std::string launch_recipe_sha256;
};

struct GlueKernelReceipt final {
  std::string role;
  std::string symbol;
  std::array<std::uint32_t, 3> grid{};
  std::array<std::uint32_t, 3> block{};
  std::uint32_t dynamic_smem_bytes{};
};

struct RoutedTargetReceipt final {
  std::string binary_arch;
  std::string elf_arch;
  bool embedded_ptx{};
  std::uint32_t compute_capability_major{};
  std::uint32_t compute_capability_minor{};
  std::uint32_t num_sms{};
};

struct RoutedToolchainReceipt final {
  std::string nvcc_version;
  std::uint32_t cuda_toolkit_version{};
  std::uint32_t driver_version_at_build{};
  std::uint32_t online_minimum_driver_version{};
  std::string compiler_command_sha256;
};

struct RoutedOracleReceipt final {
  std::uint32_t layer_id{};
  std::array<std::uint32_t, 8> expert_ids{};
  std::string package_index_sha256;
  std::string pack_sha256;
  std::string fixed_input_id;
};

struct RoutedNumericalGate final {
  double cosine_min{};
  double normalized_rmse_max{};
};

struct RoutedM1Receipt final {
  std::filesystem::path bundle_root;
  ProjectionBundleReference w13;
  ProjectionBundleReference w2;
  RoutedTargetReceipt target;
  RoutedToolchainReceipt toolchain;
  std::vector<RoutedArtifact> artifacts;
  std::vector<GlueKernelReceipt> glue_kernels;
  std::size_t workspace_bytes{};
  std::size_t workspace_alignment{};
  RoutedOracleReceipt oracle;
  RoutedNumericalGate numerical_gate;
  std::string launch_recipe_sha256;
};

// Hashes the canonical root subset that determines the complete routed launch.
// The receipt's launch_recipe_sha256 and numerical evidence are excluded.
[[nodiscard]] std::string compute_routed_launch_recipe_sha256(
    const nlohmann::json& receipt_json);

// Verifies the root receipt and all root-local evidence artifacts. Child
// projection receipt byte identities are verified here. Offline qualification
// must additionally call load_and_validate_bundle for each child to validate
// its full evidence. DriverKernelBundle instead validates each child's launch
// and executable artifact contracts without reading numerical witnesses.
[[nodiscard]] RoutedM1Receipt load_and_validate_routed_receipt(
    const std::filesystem::path& bundle_root);

// Execution admission for an offline-authenticated thin export. All metadata,
// fixed extents and child receipt byte identities retain the full validator's
// checks. Only glue source/cubin and licenses are read, never Oracle tensors or
// build logs. Child execution contracts are still checked by their Drivers.
// This entry is not an offline evidence qualification or a new receipt pin.
[[nodiscard]] RoutedM1Receipt load_and_validate_routed_execution_receipt(
    const std::filesystem::path& bundle_root);

// Re-reads and hashes one artifact. Activation passes these exact verified
// bytes to cuModuleLoadData, closing the pathname race.
[[nodiscard]] std::vector<std::byte> read_verified_routed_artifact(
    const RoutedM1Receipt& receipt, std::string_view role);

}  // namespace mirage::backends::deepgemm_aot::routed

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

namespace mirage::backends::deepgemm_aot {

class ReceiptError final : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Artifact final {
  std::string role;
  std::string file;
  std::uint64_t bytes{};
  std::string sha256;
};

enum class ProjectionKind : std::uint8_t { w13, w2 };

struct Operation final {
  ProjectionKind projection{};
  std::uint32_t logical_m{};
  std::uint32_t logical_n{};
  std::uint32_t logical_k{};
  std::uint32_t effective_m{};
  std::uint32_t effective_n{};
  std::uint32_t effective_k{};
  std::uint32_t gran_k_a{};
  std::uint32_t gran_k_b{};
};

struct Target final {
  std::string binary_arch;
  std::string elf_arch;
  bool embedded_ptx{};
  std::uint32_t compute_capability_major{};
  std::uint32_t compute_capability_minor{};
  std::uint32_t num_sms{};
  std::uint32_t tc_util{};
};

struct Toolchain final {
  std::string nvcc_version;
  std::uint32_t cuda_toolkit_version{};
  std::uint32_t driver_version_at_build{};
  std::uint32_t online_minimum_driver_version{};
  std::string compiler_command_sha256;
};

struct KernelConfig final {
  std::uint32_t block_m{};
  std::uint32_t block_n{};
  std::uint32_t block_k{};
  std::uint32_t load_block_m{};
  std::uint32_t load_block_n{};
  std::uint32_t store_block_m{};
  std::uint32_t num_stages{};
  std::uint32_t swizzle_a_bytes{};
  std::uint32_t swizzle_b_bytes{};
  std::uint32_t swizzle_cd_bytes{};
};

struct LaunchGeometry final {
  std::uint32_t grid_x{};
  std::uint32_t grid_y{};
  std::uint32_t grid_z{};
  std::uint32_t block_x{};
  std::uint32_t block_y{};
  std::uint32_t block_z{};
  std::uint32_t dynamic_smem_bytes{};
  std::uint32_t cluster_x{};
  std::uint32_t cluster_y{};
  std::uint32_t cluster_z{};
  bool programmatic_stream_serialization{};
};

struct Kernel final {
  std::string symbol;
  KernelConfig config;
  LaunchGeometry launch;
  std::string launch_recipe_sha256;
};

struct TmaRecipe final {
  std::string name;
  std::string dtype;
  std::array<std::uint64_t, 2> global_dimensions{};
  std::array<std::uint64_t, 1> global_strides_bytes{};
  std::array<std::uint32_t, 2> box_dimensions{};
  std::array<std::uint32_t, 2> element_strides{};
  std::string interleave;
  std::string swizzle;
  std::string l2_promotion;
  std::string oob_fill;

  friend bool operator==(const TmaRecipe&, const TmaRecipe&) = default;
};

struct ExpertView final {
  std::string role;
  std::uint64_t offset{};
  std::uint64_t bytes{};
  std::array<std::uint64_t, 2> shape{};
  std::array<std::uint64_t, 2> element_strides{};
  std::string dtype;
};

struct ExpertBlock final {
  std::uint64_t bytes{};
  std::uint64_t alignment{};
  ExpertView weight;
  ExpertView scale;
  std::string oracle_model_id;
  std::string oracle_revision;
  std::uint32_t oracle_layer_id{};
  std::uint32_t oracle_expert_id{};
  std::string oracle_block_sha256;
};

struct NumericalGate final {
  double cosine_min{};
  double max_abs_max{};
};

struct BundleReceipt final {
  std::filesystem::path bundle_root;
  Operation operation;
  Target target;
  Toolchain toolchain;
  std::vector<Artifact> artifacts;
  Kernel kernel;
  std::vector<TmaRecipe> tma;
  ExpertBlock expert_block;
  NumericalGate numerical_gate;
};

// Hashes the canonical JSON subset that fully determines the online launch.
// The receipt's launch_recipe_sha256 field is deliberately excluded.
[[nodiscard]] std::string compute_launch_recipe_sha256(
    const nlohmann::json& receipt_json);

// Reads receipt.json once, verifies receipt.sha256 over those exact bytes,
// validates one fixed w13-or-w2/M=1 shape and every referenced artifact, and
// returns a normalized launch receipt. Validation occurs before CUDA is
// touched.
[[nodiscard]] BundleReceipt load_and_validate_bundle(
    const std::filesystem::path& bundle_root);

// Execution admission for an offline-authenticated thin export. Validates the
// SAME receipt metadata, recipe, provenance and padded operand extents, but
// reads only kernel source/cubin and licenses. Numerical witnesses and build
// logs remain offline; their descriptors are validated without opening files.
// This does not replace the full evidence validation above or qualify a new
// receipt. Deployment must bind the previously qualified receipt identity.
[[nodiscard]] BundleReceipt load_and_validate_execution_bundle(
    const std::filesystem::path& bundle_root);

// Computes the five recipes used by pinned DeepGEMM after its small-M A/B
// swap.  This is exposed so host tests can prove the CUDA descriptor plan
// without a GPU or CUDA headers.
[[nodiscard]] std::vector<TmaRecipe> expected_tma_recipes(
    const BundleReceipt& receipt);

// Re-reads and hashes one receipt artifact.  Driver activation uses the bytes
// returned by this function directly with cuModuleLoadData, closing the
// validate/load pathname race.
[[nodiscard]] std::vector<std::byte> read_verified_artifact(
    const BundleReceipt& receipt, std::string_view role);

}  // namespace mirage::backends::deepgemm_aot

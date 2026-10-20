#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <functional>
#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"
#include <optional>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {
// Historical type name retained; read_target_manifest admits exact schemas1/2/3.
struct TargetManifestV1 final {
  std::string source_revision, overlay_sha256, build_id, layout_sha256;
  std::array<std::string, 2> package_sha256{}, activation_sha256{};
  std::string model_id, kernel_id, target_sm, code_arch, quantization_id, served_model;
  std::uint64_t block_bytes{}, workspace_bytes_per_token{};
  std::uint32_t schema_version{};
  // Schema2 ordered-pair release label; byte authentication belongs to release qualification.
  std::optional<std::string> release_build_id{};
  // Schema3; an empty overlay_sha256 represents the required JSON null.
  std::optional<std::string> architecture_profile{}, composition_sha256{}, source_layout_sha256{};
};
void validate_composition_package(const std::filesystem::path& stage,
                                  const TargetManifestV1& target, std::uint32_t rank);
using V41AttentionProfile = mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
V41AttentionProfile attention_profile_for(const TargetManifestV1& target);
// Call only after the owning target schema has admitted its architecture.
V41AttentionProfile attention_profile_for_architecture(std::string_view architecture);
std::array<std::byte,32> native_target_connection(
    const std::array<std::byte,32>& nonce, const TargetManifestV1& target);
// CUDA-independent admission boundary; the callback creates/registers plugins
// only after the stage and selected attention profile have been admitted.
void admit_rank_execution(const std::filesystem::path& activation,
    const std::optional<TargetManifestV1>& target, std::uint32_t rank,
    const char* expert_backend,
    const std::function<void(V41AttentionProfile)>& create_plugins);
TargetManifestV1 read_target_manifest(const std::filesystem::path& path);
}

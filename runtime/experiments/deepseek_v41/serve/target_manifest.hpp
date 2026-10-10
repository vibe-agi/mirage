#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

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
TargetManifestV1 read_target_manifest(const std::filesystem::path& path);
}

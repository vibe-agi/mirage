#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace mirage::experiments::deepseek_v41::serve {
struct TargetManifestV1 final {
  std::string source_revision, overlay_sha256, build_id, layout_sha256;
  std::array<std::string, 2> package_sha256{}, activation_sha256{};
  std::string model_id, kernel_id, target_sm, code_arch, quantization_id, served_model;
  std::uint64_t block_bytes{}, workspace_bytes_per_token{};
  std::uint32_t schema_version{};
  // Schema2 ordered-pair release label; byte authentication belongs to release qualification.
  std::optional<std::string> release_build_id{};
};
TargetManifestV1 read_target_manifest(const std::filesystem::path& path);
}

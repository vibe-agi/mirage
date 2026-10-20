#pragma once

#include "target_manifest.hpp"
#include "../../../modules/expert_transport/transport.hpp"
#include <nlohmann/json.hpp>
#include <memory>

namespace mirage::experiments::deepseek_v41::serve {
// These contractual bounds include existing authenticated expert framing.
inline constexpr std::uint64_t pipeline_boundary_row_bytes=40976;
inline constexpr std::uint32_t pipeline_boundary_max_rows=256;
inline constexpr std::uint64_t pipeline_descriptor_bytes=96;
inline constexpr std::uint64_t pipeline_boundary_staging_bytes=
    ((pipeline_boundary_row_bytes*pipeline_boundary_max_rows+pipeline_descriptor_bytes+
      mirage::expert_transport::wire_header_bytes+255)/256)*256;
struct PipelineStageSpec final {
  std::uint32_t stage{}, tp_rank{}, layer_begin{}, layer_end{};
};
struct PipelineAdmissionFiles;
struct PipelineTarget final {
  nlohmann::json document;
  std::string sha256;
  std::shared_ptr<PipelineAdmissionFiles> retained_files;
};
// Read-only admitted metadata; never supplied independently by activation callers.
struct PipelineActivationProjection final {
  std::filesystem::path activation_manifest;
  std::string source_model_id, source_revision, source_layout_sha256;
  nlohmann::json profile;
  std::uint64_t budget_term(std::string_view name) const;
};
struct AdmittedPipelineRank final {
  PipelineStageSpec spec;
  std::uint32_t global_rank{};
  V41AttentionProfile attention_profile{V41AttentionProfile::flash_1017_v1};
  std::uint64_t cache_slots{}, stream_slots{};
  bool full_expert_residency{};
  std::string target_sha256, package_sha256, activation_sha256, profile_sha256, subset_sha256;
  std::shared_ptr<PipelineAdmissionFiles> retained_files;
  // Call immediately before resource/plugin activation. The returned object
  // owns all verified metadata and payload descriptors until activation ends.
  void verify_unchanged() const;
  const PipelineActivationProjection& activation() const;
};
PipelineTarget read_pipeline_target(const std::filesystem::path& path);
AdmittedPipelineRank admit_pipeline_rank(const PipelineTarget&, std::uint32_t global_rank,
                                        const std::filesystem::path& activation_path);
// Pure arithmetic validation, deliberately conferring no payload authority.
void validate_pipeline_profile(const nlohmann::json& profile);
}

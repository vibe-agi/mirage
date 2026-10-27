// One tensor-parallel group of the official 1017 checkpoint at world 4
// (docs/plans/deepseek-v41-tp4-dspark.md): the closed target every rank of
// the group admits before NCCL and again at plugin registration, and the
// independent C++ Rule H ledger of each rank's package.
//
// The world-2 pair keeps target_manifest.hpp (schemas 1/2/3) unchanged; the
// TP2xPP2 pipeline keeps pipeline_target.hpp.
//
// Target document (kind "mirage.v41.tp-group-target", schema 1, exactly these
// 20 fields): schema_version, kind, tp_world (4), architecture_profile,
// model_id, source_revision, source_layout_sha256, served_model,
// build_plan_sha256 (the frozen TP4 Build plan), kernel_id, layout_id,
// layout_sha256, quantization_id, target_sm, code_arch, block_bytes,
// package_sha256[tp_world] (model/model.index.json bytes),
// activation_sha256[tp_world] (activation.json bytes),
// profile_sha256[tp_world] (tp4-profile.json self digest), release_build_id.
// Optional overlay pins the 1017 wo_b patch and each resulting resident pack.
//
// Optional "pipeline" (module A2, docs/plans/2026-10-27-tp-world-n.md):
// {"stages": P, "stage": s, "layer_begin": a, "layer_end": b}, P >= 2. The
// group is then stage s of a P-stage pipeline and each rank stage holds only
// layers [a, b) (pipeline_stage.hpp validate_pipeline_placement: [0,20) and
// [20,40) today). Absent: the whole model, P = 1, exactly as before (the
// document, its digest and every admission check unchanged).
//
// Stage packages (module A1's builder) differ from the P = 1 rank packages
// only where the layer range forces it; admission derives every count from
// the range (TpGroupStageGeometry):
//   * Plan identity graph_variant tp4::stage_graph_variant(P, s, r); the
//     routed domains, attention and routed-expert nodes of [a, b) only; the
//     embedding node and both Engram nodes on stage 0 only, the LM head on the
//     last stage only.
//   * Expert index, activation pool (slots, prewarm, I/O queue), profile
//     block/slot counts, budget maximum_slots and Rule H: (b - a) x 384
//     colsplit4 blocks, layer_id a + i / 384.
//   * Engram row artifacts and the engram_row_cache term: rank 0 of stage 0.
//   * control.json and tp4-profile.json carry the same "pipeline" object.
//   * dspark_drafter_reserve: optional (speculation is off across stages);
//     when present it must be the pinned value, as at P = 1.
#pragma once

#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"
#include "pipeline_stage.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace mirage::experiments::deepseek_v41::serve {

struct TpGroupTarget final {
  std::uint32_t tp_world{};
  std::string architecture_profile, model_id, source_revision, source_layout_sha256, served_model;
  std::string build_plan_sha256, kernel_id, layout_id, layout_sha256, quantization_id;
  std::string target_sm, code_arch, release_build_id;
  std::string overlay_sha256;
  std::vector<std::string> overlay_resident_sha256;
  std::uint64_t block_bytes{};
  std::vector<std::string> package_sha256, activation_sha256, profile_sha256;
  // The "pipeline" object; stages == 1 when absent (the whole model).
  struct Pipeline final {
    std::uint32_t stages{1}, stage{0}, layer_begin{0}, layer_end{40};
    friend bool operator==(const Pipeline&, const Pipeline&) = default;
  } pipeline;
  std::string sha256;  // canonical (sorted, compact) digest of the document

  [[nodiscard]] bool pipelined() const noexcept { return pipeline.stages > 1; }
};

// Every count admission and activation derive from the target's layer range.
struct TpGroupStageGeometry final {
  std::uint32_t layer_begin{}, layer_end{};
  std::uint64_t expert_blocks{};             // (layer_end - layer_begin) x 384
  bool embedding{}, lm_head{};               // stage 0 / the last stage
  std::uint32_t engram_nodes{};              // Engram layers in the range
  [[nodiscard]] std::uint32_t layers() const noexcept { return layer_end - layer_begin; }
};
[[nodiscard]] TpGroupStageGeometry tp_group_stage_geometry(const TpGroupTarget& target);
// Rank `rank` of the target's stage (validate_pipeline_placement holds).
[[nodiscard]] PipelinePlacement tp_group_placement(const TpGroupTarget& target, std::uint32_t rank);

inline constexpr char tp_group_target_kind[] = "mirage.v41.tp-group-target";

// True when the JSON document at `path` declares the TP group target kind
// (the caller then reads it with read_tp_group_target; anything else stays
// with read_target_manifest).
[[nodiscard]] bool is_tp_group_target(const std::filesystem::path& path);
[[nodiscard]] TpGroupTarget read_tp_group_target(const std::filesystem::path& path);

// Every session link of the group derives from this base identity
// (tp2_serving::star_links): SHA-256("mirage.v41.tp-group-connection.v1\0" ||
// nonce || target digest).
[[nodiscard]] std::array<std::byte, 32> tp_group_connection(const std::array<std::byte, 32>& nonce,
                                                            const TpGroupTarget& target);

// One rank's Rule H (rule_h.derive_rule_h, recomputed here and required to
// equal the profile's): every one of the 15,360 colsplit4 blocks is resident,
// or (A4, a paged profile: full_expert_residency false) expert_slots of them
// with prewarm_blocks read at start and misses read from the rank's pack.
struct TpGroupRankBudget final {
  std::uint32_t rank{};
  std::uint64_t mem_total_bytes{}, os_floor_bytes{}, external_baseline_bytes{}, available_bytes{};
  std::uint64_t fixed_steady_state_bytes{}, outside_loader_bytes{}, expert_slots{}, stream_slots{};
  std::uint64_t slot_bytes{}, expert_arena_bytes{}, headroom_bytes{}, cuda_uma_ceiling_bytes{};
  std::uint64_t collectives_bytes{};         // the declared cuda_context_collectives term
  std::uint64_t mem_available_floor_bytes{}; // 16 GiB: OS floor + additional host reserve
  std::uint64_t expert_blocks{};             // the stage's colsplit4 blocks (15,360 at P = 1)
  std::uint64_t resident_states{};           // admitted resident banks (3 at P = 1; a stage or a paged rank (A3): 1..3)
  bool full_expert_residency{true};           // A4: false = a paged (bounded) Expert pool
  std::uint64_t prewarm_blocks{};             // the activation's prewarm (15,360 when full)
};

// Admits rank `rank`'s stage (activation.json's directory) against the
// target, the host's MemTotal (at least the profile's) and the rank's
// independent Rule H, then calls `create_plugins` with every consumed
// document's descriptor retained (a replaced or rewritten file rejects).
// Pass an empty callback for the pre-collective check.
TpGroupRankBudget admit_tp_group_rank(const std::filesystem::path& activation, const TpGroupTarget& target,
                                      std::uint32_t rank, std::uint64_t host_mem_total_bytes,
                                      const std::function<void(mirage::backends::deepseek_v41_ffn::V41AttentionProfile)>&
                                          create_plugins = {});

// /proc/meminfo MemTotal in bytes.
[[nodiscard]] std::uint64_t host_mem_total_bytes();

}  // namespace mirage::experiments::deepseek_v41::serve

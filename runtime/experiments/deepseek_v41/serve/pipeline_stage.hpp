// Pipeline execution ranges.
//
// StageSpec / validate_stage_spec: the TP2 x PP2 pipeline (pipeline_target.hpp),
// global rank 2 * stage + tp_rank, unchanged.
//
// PipelinePlacement (module A2, docs/plans/2026-10-27-tp-world-n.md): one rank
// of a P-stage pipeline whose every stage is a TP group of `tp_world` ranks
// (the TP4 group target's optional "pipeline" object). Global rank is
// stage * tp_world + tp_rank. Rank r of stage s talks to rank r of s - 1 and
// s + 1 only: the residual (hc) stream after a layer is replicated on every
// rank of a TP group, so each lane carries identical bytes and no extra
// collective is needed on either side of a boundary.
//
// Legal layer splits follow the checkpoint, not a free choice:
//   * Layers 2..39 read a compressed KV / index cache produced by the first
//     layer of their source group (2, 8, 14, 20; prefill_state_binding.hpp),
//     and layer 20 also owns the candidates scratch of the cross-decoder
//     layers 20..39. A stage must therefore start at a KV source layer
//     (pipeline_stage_starts), otherwise its first layers would read a cache
//     another process holds.
//   * The Engram layers (1, 14) run on stage 0, where the Engram row service
//     (rank 0) and the token stream live.
// With 40 layers this leaves exactly one multi-stage split: [0,20) + [20,40).
// More stages need the layer-20 KV rows forwarded across stages (not built).
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mirage::experiments::deepseek_v41::serve {

struct StageSpec final {
  std::uint32_t stage;
  std::uint32_t tp_rank;
  std::uint32_t layer_begin;
  std::uint32_t layer_end;
};

inline void validate_stage_spec(StageSpec spec) {
  if (spec.stage > 1 || spec.tp_rank > 1 ||
      spec.layer_begin != 20 * spec.stage || spec.layer_end != 20 * (spec.stage + 1)) {
    throw std::invalid_argument(
        "pipeline stage requires stage 0 [0,20) or stage 1 [20,40), TP rank 0/1");
  }
}

inline constexpr std::uint32_t pipeline_model_layers = 40;
inline constexpr std::uint32_t pipeline_max_tp_world = 4;
// Layers whose own projections start a KV source group (0 and 1 read none).
inline constexpr std::array<std::uint32_t, 5> pipeline_stage_starts{0, 2, 8, 14, 20};
inline constexpr std::array<std::uint32_t, 2> pipeline_engram_layers{1, 14};
// The boundary rows (activation.layer.{b-1}.output and .ffn_pre): the four
// hc streams in BF16 and the four FP32 pre-mix weights of one position.
inline constexpr std::uint64_t pipeline_boundary_hidden_bytes = 4 * 5120 * 2;
inline constexpr std::uint64_t pipeline_boundary_pre_mix_bytes = 4 * 4;

struct PipelinePlacement final {
  std::uint32_t stages{1}, stage{0};
  std::uint32_t tp_world{4}, tp_rank{0};
  std::uint32_t layer_begin{0}, layer_end{pipeline_model_layers};

  [[nodiscard]] bool pipelined() const noexcept { return stages > 1; }
  [[nodiscard]] bool first() const noexcept { return stage == 0; }
  [[nodiscard]] bool last() const noexcept { return stage + 1 == stages; }
  // Stage 0 embeds and runs the Engram layers; the last stage runs the head.
  [[nodiscard]] bool has_embedding() const noexcept { return first(); }
  [[nodiscard]] bool has_head() const noexcept { return last(); }
  [[nodiscard]] bool imports_boundary() const noexcept { return !first(); }
  [[nodiscard]] bool exports_boundary() const noexcept { return !last(); }
  [[nodiscard]] std::uint32_t layers() const noexcept { return layer_end - layer_begin; }
  [[nodiscard]] bool holds(std::uint32_t layer) const noexcept {
    return layer >= layer_begin && layer < layer_end;
  }
  [[nodiscard]] std::uint32_t global_rank() const noexcept { return stage * tp_world + tp_rank; }
  // The layer this rank's upstream / downstream boundary sits before.
  [[nodiscard]] std::uint32_t upstream_boundary() const noexcept { return layer_begin; }
  [[nodiscard]] std::uint32_t downstream_boundary() const noexcept { return layer_end; }
  // The same rank in the TP2 x PP2 StageSpec shape (pipeline_serving's seam).
  [[nodiscard]] StageSpec spec() const noexcept { return {stage, tp_rank, layer_begin, layer_end}; }
  friend bool operator==(const PipelinePlacement&, const PipelinePlacement&) = default;
};

inline bool pipeline_stage_start(std::uint32_t layer) noexcept {
  for (const auto start : pipeline_stage_starts)
    if (layer == start) return true;
  return false;
}

// One rank's placement on its own: every check that does not need the other
// stages' documents. Stage-to-stage agreement (stage s ends where s + 1
// begins) is bound by the link identity (tp_stage_link_identity), which
// includes the boundary layer: a mismatched neighbour cannot authenticate.
inline void validate_pipeline_placement(const PipelinePlacement& p) {
  const auto fail = [&](const std::string& why) {
    throw std::invalid_argument("pipeline placement stage " + std::to_string(p.stage) + "/" +
                                std::to_string(p.stages) + " rank " + std::to_string(p.tp_rank) + " [" +
                                std::to_string(p.layer_begin) + "," + std::to_string(p.layer_end) + "): " + why);
  };
  if (p.stages < 1 || p.stage >= p.stages) fail("stage outside the pipeline");
  if (p.tp_world != 2 && p.tp_world != pipeline_max_tp_world) fail("TP world must be 2 or 4");
  if (p.tp_rank >= p.tp_world) fail("TP rank outside the group");
  if (p.layer_begin >= p.layer_end || p.layer_end > pipeline_model_layers) fail("layer range empty or outside the model");
  if (p.first() != (p.layer_begin == 0)) fail("stage 0 and only stage 0 starts at layer 0");
  if (p.last() != (p.layer_end == pipeline_model_layers)) fail("the last stage and only it ends at layer 40");
  if (!pipeline_stage_start(p.layer_begin)) fail("a stage must start at a KV source layer (0, 2, 8, 14, 20)");
  if (p.exports_boundary() && !pipeline_stage_start(p.layer_end)) fail("a stage must end at a KV source layer");
  for (const auto layer : pipeline_engram_layers)
    if (!p.first() ? p.holds(layer) : !p.holds(layer)) fail("the Engram layers (1, 14) belong to stage 0");
  // Each further stage needs at least one more KV source; with the Engram
  // layers on stage 0 the next start is 20, so stages <= 2.
  if (p.stages > 2) fail("more than two stages need the layer-20 KV rows forwarded (not built)");
}

}  // namespace mirage::experiments::deepseek_v41::serve

#include "../pipeline_stage.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>

using mirage::experiments::deepseek_v41::serve::StageSpec;
using mirage::experiments::deepseek_v41::serve::validate_stage_spec;

static_assert(std::is_same_v<decltype(StageSpec::stage), std::uint32_t>);
static_assert(std::is_same_v<decltype(StageSpec::tp_rank), std::uint32_t>);
static_assert(std::is_same_v<decltype(StageSpec::layer_begin), std::uint32_t>);
static_assert(std::is_same_v<decltype(StageSpec::layer_end), std::uint32_t>);

int main() {
  try {
    for (const auto spec : std::array{
             StageSpec{0, 0, 0, 20}, StageSpec{0, 1, 0, 20},
             StageSpec{1, 0, 20, 40}, StageSpec{1, 1, 20, 40}}) {
      validate_stage_spec(spec);
    }
    for (const auto spec : std::array{
             StageSpec{0, 0, 20, 40}, StageSpec{1, 0, 0, 20},
             StageSpec{0, 0, 0, 19}, StageSpec{1, 1, 19, 40},
             StageSpec{0, 0, 20, 0}, StageSpec{1, 1, 40, 20},
             StageSpec{2, 0, 40, 60}, StageSpec{0, 2, 0, 20},
             StageSpec{1, 2, 20, 40},
             StageSpec{std::numeric_limits<std::uint32_t>::max(), 0, 0, 20},
             StageSpec{0, std::numeric_limits<std::uint32_t>::max(), 0, 20}}) {
      bool rejected = false;
      try {
        validate_stage_spec(spec);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected) throw std::runtime_error("invalid pipeline stage admitted");
    }
    // Module A2: TP-group placements. Admitted: the whole model at TP2/TP4
    // and both stages of the (4,2) and (2,2) pipelines.
    using mirage::experiments::deepseek_v41::serve::PipelinePlacement;
    using mirage::experiments::deepseek_v41::serve::validate_pipeline_placement;
    std::size_t admitted = 0;
    for (const std::uint32_t world : {2U, 4U})
      for (std::uint32_t rank = 0; rank < world; ++rank) {
        const PipelinePlacement whole{1, 0, world, rank, 0, 40};
        validate_pipeline_placement(whole);
        if (whole.pipelined() || !whole.first() || !whole.last() || whole.imports_boundary() || whole.exports_boundary())
          throw std::runtime_error("whole-model placement predicates differ");
        for (std::uint32_t stage = 0; stage < 2; ++stage) {
          const PipelinePlacement p{2, stage, world, rank, 20 * stage, 20 * stage + 20};
          validate_pipeline_placement(p);
          const auto spec = p.spec();
          if (!p.pipelined() || p.first() != (stage == 0) || p.last() != (stage == 1) ||
              p.has_embedding() != (stage == 0) || p.has_head() != (stage == 1) || p.imports_boundary() != (stage == 1) ||
              p.exports_boundary() != (stage == 0) || p.layers() != 20 || p.global_rank() != stage * world + rank ||
              p.holds(19) != (stage == 0) || p.holds(20) != (stage == 1) || spec.stage != stage || spec.tp_rank != rank ||
              spec.layer_begin != 20 * stage || spec.layer_end != 20 * stage + 20)
            throw std::runtime_error("pipeline placement predicates differ");
          if (world == 2) validate_stage_spec(spec);  // the TP2 x PP2 rows are the same set
          ++admitted;
        }
      }
    if (admitted != 12) throw std::runtime_error("placement inventory differs");
    for (const auto p : std::array{
             PipelinePlacement{2, 0, 4, 0, 0, 14},   // Engram layer 14 off stage 0
             PipelinePlacement{2, 1, 4, 0, 14, 40},  // stage 1 holds Engram layer 14
             PipelinePlacement{2, 0, 4, 0, 0, 21},   // ends off a KV source layer
             PipelinePlacement{2, 1, 4, 0, 21, 40},  // starts off a KV source layer
             PipelinePlacement{2, 1, 4, 0, 24, 40},  // layer 24 reads layer 20's KV
             PipelinePlacement{3, 0, 4, 0, 0, 20},   // three stages (layer-20 KV forwarding not built)
             PipelinePlacement{2, 2, 4, 0, 20, 40},  // stage outside the pipeline
             PipelinePlacement{2, 0, 4, 4, 0, 20},   // rank outside the group
             PipelinePlacement{2, 0, 3, 0, 0, 20},   // TP world 3
             PipelinePlacement{2, 0, 8, 0, 0, 20},   // TP world 8 (track B)
             PipelinePlacement{2, 0, 4, 0, 0, 40},   // stage 0 of two holds everything
             PipelinePlacement{2, 1, 4, 0, 20, 41},  // past the model
             PipelinePlacement{1, 0, 4, 0, 0, 20},   // a single stage that is not the whole model
             PipelinePlacement{0, 0, 4, 0, 0, 40},   // no stages
             PipelinePlacement{2, 1, 4, 0, 40, 40}}) {  // empty range
      bool rejected = false;
      try {
        validate_pipeline_placement(p);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      if (!rejected) throw std::runtime_error("invalid pipeline placement admitted");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL pipeline stage: %s\n", error.what());
    return 1;
  }
  std::puts("PASS pipeline stage: four admitted rows and invalid ranges; TP-group placements");
  return 0;
}

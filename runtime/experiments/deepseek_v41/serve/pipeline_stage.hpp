// Pure TP2 x PP2 execution range. Global rank is 2 * stage + tp_rank.
#pragma once

#include <cstdint>
#include <stdexcept>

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

}  // namespace mirage::experiments::deepseek_v41::serve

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
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL pipeline stage: %s\n", error.what());
    return 1;
  }
  std::puts("PASS pipeline stage: four admitted rows and invalid ranges");
  return 0;
}

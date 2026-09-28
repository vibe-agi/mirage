#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

constexpr std::size_t kExperts = 256;
constexpr std::size_t kTopK = 8;
constexpr float kScale = 2.5F;

struct Route final {
  std::array<std::int32_t, kTopK> ids{};
  std::array<float, kTopK> weights{};
};

void require(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

float sigmoid_accurate(const float value) {
  return 0.5F * std::tanh(0.5F * value) + 0.5F;
}

Route reference_route(const std::array<float, kExperts>& logits,
                      const std::array<float, kExperts>& bias) {
  struct Candidate final {
    float selection;
    float unbiased;
    std::int32_t id;
  };
  std::array<Candidate, kExperts> candidates{};
  for (std::size_t index = 0; index < kExperts; ++index) {
    candidates[index] = {-std::numeric_limits<float>::infinity(), 0.0F,
                         static_cast<std::int32_t>(index)};
    if (std::isfinite(logits[index]) && std::isfinite(bias[index])) {
      candidates[index].unbiased = sigmoid_accurate(logits[index]);
      candidates[index].selection = candidates[index].unbiased + bias[index];
      if (candidates[index].selection == 0.0F) {
        candidates[index].selection = 0.0F;
      }
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Candidate& lhs, const Candidate& rhs) {
                     return lhs.selection > rhs.selection ||
                            (lhs.selection == rhs.selection &&
                             lhs.id < rhs.id);
                   });
  Route result;
  float sum = 0.0F;
  std::size_t selected = 0;
  for (std::size_t slot = 0; slot < kTopK; ++slot) {
    result.ids[slot] = candidates[slot].id;
    if (candidates[slot].selection !=
        -std::numeric_limits<float>::infinity()) {
      result.weights[slot] = candidates[slot].unbiased;
      sum += result.weights[slot];
      ++selected;
    }
  }
  if (selected == 0) {
    result.weights.fill(1.0F / static_cast<float>(kTopK));
    return result;
  }
  for (auto& weight : result.weights) {
    weight *= kScale / (sum + 1.0e-20F);
  }
  return result;
}

void test_bias_selects_but_does_not_become_weight() {
  std::array<float, kExperts> logits{};
  std::array<float, kExperts> bias{};
  logits.fill(-4.0F);
  for (std::size_t index = 0; index < kTopK; ++index) {
    const auto expert = 40 + index;
    bias[expert] = 10.0F - static_cast<float>(index);
    logits[expert] = static_cast<float>(index) - 3.0F;
  }
  const auto route = reference_route(logits, bias);
  float sum = 0.0F;
  for (std::size_t slot = 0; slot < kTopK; ++slot) {
    require(route.ids[slot] == static_cast<std::int32_t>(40 + slot),
            "route order must follow corrected selection score");
    sum += route.weights[slot];
  }
  require(std::fabs(sum - kScale) < 1.0e-6F,
          "normalized unbiased weights must sum to routing scale");
  require(route.weights[0] < route.weights[7],
          "weights must use original sigmoid scores, not correction bias");
}

void test_ties_choose_smaller_expert_ids() {
  std::array<float, kExperts> logits{};
  std::array<float, kExperts> bias{};
  const auto route = reference_route(logits, bias);
  for (std::size_t slot = 0; slot < kTopK; ++slot) {
    require(route.ids[slot] == static_cast<std::int32_t>(slot),
            "equal scores must choose the smaller Expert ID first");
    require(std::fabs(route.weights[slot] - 0.3125F) < 1.0e-7F,
            "equal finite scores must normalize then scale");
  }
}

void test_all_invalid_matches_fused_fallback() {
  std::array<float, kExperts> logits{};
  std::array<float, kExperts> bias{};
  logits.fill(std::numeric_limits<float>::quiet_NaN());
  const auto route = reference_route(logits, bias);
  for (std::size_t slot = 0; slot < kTopK; ++slot) {
    require(route.ids[slot] == static_cast<std::int32_t>(slot),
            "invalid-score fallback must remain deterministic");
    require(route.weights[slot] == 1.0F / static_cast<float>(kTopK),
            "all-invalid fallback is uniform and intentionally unscaled");
  }
}

}  // namespace

int main() {
  test_bias_selects_but_does_not_become_weight();
  test_ties_choose_smaller_expert_ids();
  test_all_invalid_matches_fused_fallback();
  std::cout << "glm_moe_dsa Router semantic tests passed\n";
  return 0;
}

// Deterministic waves of the column-split (colsplit2) V6 FFN. Every colsplit
// wave contains a TP2 collective (the all-gather of the SwiGLU column halves
// between its up and down projections), so both ranks must launch exactly the
// same waves in the same order, whatever order their Expert reads complete in.
// The waves are therefore a pure function of the layer's routing, which both
// ranks share: pairs (row, Expert) are numbered by (Expert, row) as the V6
// planner numbers them, and wave w is the pair range [w * T, (w + 1) * T),
// with T = wave_pairs(...) (also the same on both ranks). A wave becomes
// launchable once every Expert holding one of its pairs has arrived on this
// rank; waves launch strictly in order. Host code only (CUDA-independent, CPU
// tested in tests/v41_prefill_colsplit_waves_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

namespace v41_prefill {

class ColsplitWaves {
 public:
  // Pairs per wave: the V6 automatic launch target (about four launches per
  // layer, at least 2048 pairs each) or the configured one, never more than
  // the pair ring (max_wave_pairs) and at least one pair.
  [[nodiscard]] static int wave_pairs(int total_pairs, int max_wave_pairs, int wave_target) {
    const int target = wave_target != 0 ? wave_target : std::max(2048, (total_pairs + 3) / 4);
    return std::max(1, std::min(max_wave_pairs, target));
  }

  // offsets[0 .. experts]: non-decreasing pair offsets (Expert e holds pairs
  // [offsets[e], offsets[e + 1])); the array must outlive the layer.
  void reset(const int* offsets, int experts, int pairs_per_wave) {
    offsets_ = offsets;
    experts_ = experts;
    total_ = experts > 0 ? offsets[experts] : 0;
    per_wave_ = std::max(1, pairs_per_wave);
    next_ = 0;
  }

  [[nodiscard]] int total_pairs() const { return total_; }
  [[nodiscard]] int pairs_per_wave() const { return per_wave_; }
  [[nodiscard]] int waves() const { return (total_ + per_wave_ - 1) / per_wave_; }
  [[nodiscard]] int begin(int wave) const { return wave * per_wave_; }
  [[nodiscard]] int end(int wave) const { return std::min(total_, (wave + 1) * per_wave_); }
  // The next wave to launch (== waves() once every wave was taken).
  [[nodiscard]] int next() const { return next_; }

  // The Expert holding `pair` (0 <= pair < total_pairs()).
  [[nodiscard]] int expert_of(int pair) const {
    const int* found = std::upper_bound(offsets_, offsets_ + experts_ + 1, pair);
    return static_cast<int>(found - offsets_) - 1;
  }
  // Experts with pairs in wave w: [first_expert(w), last_expert(w)] (Experts
  // in between without pairs hold none of the wave's pairs).
  [[nodiscard]] int first_expert(int wave) const { return expert_of(begin(wave)); }
  [[nodiscard]] int last_expert(int wave) const { return expert_of(end(wave) - 1); }

  // True when every Expert with pairs in wave w has arrived (arrived[e]).
  [[nodiscard]] bool ready(int wave, const bool* arrived) const {
    for (int e = first_expert(wave), last = last_expert(wave); e <= last; ++e)
      if (offsets_[e + 1] != offsets_[e] && !arrived[e]) return false;
    return true;
  }
  // The next wave if it is ready (it is then taken), else -1.
  [[nodiscard]] int take(const bool* arrived) {
    if (next_ >= waves() || !ready(next_, arrived)) return -1;
    return next_++;
  }

 private:
  const int* offsets_{};
  int experts_{}, total_{}, per_wave_{1}, next_{};
};

}  // namespace v41_prefill

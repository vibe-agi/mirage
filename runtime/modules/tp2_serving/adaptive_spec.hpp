// Adaptive speculation controller (C′): EMA of accept length drives draft k;
// SPEC_FAULT=all only when multi-token accept is likely, or during a bounded
// discovery probe after sustained first-draft hits. Host-only; mirrors
// vLLM DynamicProposer / Elastic Speculation hysteresis, plus a Mirage MoE
// fault gate (expert demand-page cost).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mirage::tp2_serving {

struct AdaptiveSpecConfig final {
  bool enabled{false};
  std::size_t k_min{1};
  std::size_t k_max{5};
  // EMA of accepted rows per verify (bound from accepted_rows, ≥ 1).
  double ema_alpha{0.25};
  // Raise k when EMA accepted rows ≥ this; lower when ≤ demote.
  double promote_accept{2.5};
  double demote_accept{1.35};
  // Normal FAULT=all admission; discovery probes may bypass the EMA gate.
  // Every automatic all decision still requires k >= fault_k_min.
  std::size_t fault_k_min{3};
  double fault_promote_accept{2.0};
  double fault_demote_accept{1.2};
  // row0 can censor every observation at one accepted row. Consecutive
  // first-draft hits earn a short all-row probe; its EMA uses real accepts.
  std::size_t probe_hit_streak{4};
  std::size_t probe_verifies{3};
};

class AdaptiveSpec final {
 public:
  explicit AdaptiveSpec(AdaptiveSpecConfig config = {}) : config_(config) {
    if (config_.k_min < 1) config_.k_min = 1;
    if (config_.k_max < config_.k_min) config_.k_max = config_.k_min;
    if (!std::isfinite(config_.ema_alpha) || config_.ema_alpha <= 0.0 || config_.ema_alpha > 1.0)
      config_.ema_alpha = 0.25;
    config_.fault_k_min = std::max<std::size_t>(3, config_.fault_k_min);
    config_.probe_hit_streak = std::max<std::size_t>(1, config_.probe_hit_streak);
    config_.probe_verifies = std::max<std::size_t>(1, config_.probe_verifies);
    // Start conservative: small k, row0 fault (avoid cold verify×k with usable=1).
    k_ = std::min<std::size_t>(2, config_.k_max);
    if (k_ < config_.k_min) k_ = config_.k_min;
    ema_accept_ = 1.0;
  }

  [[nodiscard]] const AdaptiveSpecConfig& config() const noexcept { return config_; }
  [[nodiscard]] bool enabled() const noexcept { return config_.enabled; }
  [[nodiscard]] std::size_t k() const noexcept { return k_; }
  [[nodiscard]] bool fault_all() const noexcept { return fault_all_; }
  [[nodiscard]] double ema_accept() const noexcept { return ema_accept_; }
  [[nodiscard]] bool probing() const noexcept { return probe_left_ != 0; }

  // `accepted`: rows kept by the acceptance rule (≥ 1). `drafted`: draft
  // tokens proposed this verify (inputs.size() - 1).
  // `draft_hit`: the first proposed token equals row 0's draw, even if row 1
  // was unusable. No wall time, rank-local miss counts or request stop length
  // enters this policy: both replicas observe the same verified prefix.
  void observe(std::size_t accepted, std::size_t drafted, bool draft_hit = false) noexcept {
    if (!config_.enabled || drafted == 0) return;
    // The serving wrapper uses row0 below the fault gate. A matched prefix
    // that short cannot evaluate all-row utility. Expire a discovery probe
    // anyway, so permanently short lookup drafts cannot leave it stuck on.
    // A row-0 mismatch still provides real negative evidence at any width.
    if (fault_all_ && drafted < config_.fault_k_min && (draft_hit || accepted > 1)) {
      if (probe_left_ && --probe_left_ == 0) fault_all_ = false;
      return;
    }
    if (accepted == 0) accepted = 1;
    if (accepted > drafted && accepted - drafted > 1) accepted = drafted + 1;
    ema_accept_ = (1.0 - config_.ema_alpha) * ema_accept_ + config_.ema_alpha * static_cast<double>(accepted);

    // k=1 has a maximum measured accept of 2. Its promotion threshold must
    // be reachable, including after a chat-like stretch demoted us to one.
    const auto promote = std::min(config_.promote_accept, static_cast<double>(k_) + 0.5);
    if (ema_accept_ >= promote && k_ < config_.k_max) ++k_;
    else if (!probing() && ema_accept_ <= config_.demote_accept && k_ > config_.k_min) --k_;

    if (probing()) {
      // Allow the probe's measured EMA to settle, but never fabricate a high
      // initial accept length. A failed probe must earn a fresh hit streak.
      if (--probe_left_ == 0 && ema_accept_ < config_.fault_promote_accept) fault_all_ = false;
      hit_streak_ = 0;
    } else if (fault_all_) {
      if (k_ < config_.fault_k_min || ema_accept_ <= config_.fault_demote_accept) fault_all_ = false;
      hit_streak_ = 0;
    } else {
      if (accepted == 1 && draft_hit) {
        if (hit_streak_ < config_.probe_hit_streak) ++hit_streak_;
      } else hit_streak_ = 0;
      if (k_ >= config_.fault_k_min && ema_accept_ >= config_.fault_promote_accept) {
        fault_all_ = true;
        hit_streak_ = 0;
      } else if (hit_streak_ >= config_.probe_hit_streak && config_.k_max >= config_.fault_k_min) {
        k_ = std::max(k_, config_.fault_k_min);
        fault_all_ = true;
        probe_left_ = config_.probe_verifies;
        hit_streak_ = 0;
      }
    }
  }

 private:
  AdaptiveSpecConfig config_;
  std::size_t k_{2};
  double ema_accept_{1.0};
  bool fault_all_{false};
  std::size_t hit_streak_{}, probe_left_{};
};

}  // namespace mirage::tp2_serving

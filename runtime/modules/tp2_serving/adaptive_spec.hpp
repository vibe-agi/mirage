// Adaptive speculation controller (C′): EMA of accept length drives draft k;
// SPEC_FAULT=all only when multi-token accept is likely, or during a bounded
// discovery probe after sustained first-draft hits. Host-only; mirrors
// vLLM DynamicProposer / Elastic Speculation hysteresis, plus a Mirage MoE
// fault gate (expert demand-page cost).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>

namespace mirage::tp2_serving {

// ---- DSpark k rule (docs/plans/deepseek-v41-dspark-drafter.md §5.4) ----------
// Throughput-optimal draft length at batch size 1, DeepInfer's MTPVarlen::
// schedule being the reference shape: the drafter's confidence logits c_i (for
// draft d_{i+1}) give the acceptance probabilities p_i = sigmoid(clamp(c_i / T,
// ±60)) and the survival of the prefix of j drafts a_j = prod_{i<j} p_i; the
// rule picks k in 0..k_max maximising the expected committed tokens per unit of
// time, (1 + sum_{j<=k} a_j) / T(k), with T(k) the serve's own step time at
// k + 1 rows (k = 0: the plain decode step), self-measured per k as an EMA and
// seeded from constants until observed. T(k) always includes the draft step
// that follows the committed rows. k never includes a draft whose prefix
// survival is below `min_survival` (the former 0.1 cap as a sanity bound), nor
// a draft at or beyond the first negative one (the Markov kernel emits -1 on
// an invalid token). Rank 0 only: T(k) is wall time, so followers never
// recompute k; they check the drafted tokens rank 0 sends.
struct DsparkScheduleConfig final {
  // D2: up to 15 drafts (the verify span's 16 rows): DSpark proposes at most 5,
  // the suffix drafts (serve/suffix_drafter.hpp) up to 15.
  std::size_t k_max{15};
  double min_survival{0.1};
  double confidence_clamp{60.0};
  double temperature{1.0};
  // T(k) seeds in ms (k = 0..15): the W0/W1 phase split of 2026-10-22 (decode
  // step ~30 ms, verify span 60-85 ms at 2..6 rows) plus the draft step seed;
  // k >= 6 continue the +6 ms per row of the seeds (D1, D2; the measured
  // rows 9..16 curve replaces them: docs/plans/deepseek-v41-d2-span16.md).
  std::array<double, 16> step_seed_ms{30.0,  60.0,  66.0,  72.0,  79.0,  85.0,  91.0,  97.0,
                                      103.0, 109.0, 115.0, 121.0, 127.0, 133.0, 139.0, 145.0};
  double draft_seed_ms{5.0};
  double ema_alpha{0.1};
  // false: T(k) stays at the seeds (observations are dropped; deterministic tests).
  bool measure{true};
  // M9c: while another slot did token work within the last `concurrent_window`
  // token events (the engine interleaves requests), k <= concurrent_k (0: the
  // plain step). Round-robin interleaving makes each request's rate
  // 1 / (sum of every request's time per token), so the per-request optimum
  // (this rule) is also the interleaved optimum once switches keep accepted
  // rows (carry): the default does not cap.
  std::size_t concurrent_k{15};
  std::size_t concurrent_window{8};
  // Tuning A/B (2026-10-22): > 0 drafts exactly min(fixed_k, cap) tokens every
  // step (no throughput rule, no survival bound); 0 = the rule.
  std::size_t fixed_k{0};
};

class DsparkSchedule final {
 public:
  static constexpr std::size_t max_k = 15;
  static_assert(DsparkScheduleConfig{}.step_seed_ms.size() == max_k + 1);

  explicit DsparkSchedule(DsparkScheduleConfig config = {}) : config_(config) {
    if (config_.k_max > max_k) config_.k_max = max_k;
    if (!std::isfinite(config_.min_survival) || config_.min_survival < 0.0 || config_.min_survival > 1.0)
      config_.min_survival = 0.1;
    if (!std::isfinite(config_.confidence_clamp) || config_.confidence_clamp <= 0.0) config_.confidence_clamp = 60.0;
    if (!std::isfinite(config_.temperature) || config_.temperature <= 0.0) config_.temperature = 1.0;
    if (!std::isfinite(config_.ema_alpha) || config_.ema_alpha <= 0.0 || config_.ema_alpha > 1.0)
      config_.ema_alpha = 0.1;
    for (auto& seed : config_.step_seed_ms)
      if (!std::isfinite(seed) || seed <= 0.0) seed = 30.0;
    if (!std::isfinite(config_.draft_seed_ms) || config_.draft_seed_ms < 0.0) config_.draft_seed_ms = 5.0;
    if (config_.concurrent_k > max_k) config_.concurrent_k = max_k;
    if (config_.concurrent_window == 0) config_.concurrent_window = 1;
    draft_ms_ = config_.draft_seed_ms;
  }

  [[nodiscard]] const DsparkScheduleConfig& config() const noexcept { return config_; }

  // p_i of one confidence logit.
  [[nodiscard]] double accept_probability(double logit) const noexcept {
    if (!std::isfinite(logit)) return 0.0;
    const auto x = std::clamp(logit / config_.temperature, -config_.confidence_clamp, config_.confidence_clamp);
    return 1.0 / (1.0 + std::exp(-x));
  }

  // The step time estimate at k + 1 rows (ms), draft step included. Unobserved
  // k >= 1: the nearest observed verify k's estimate scaled by the seeds' ratio
  // (the slope correction; a ratio, so a uniformly faster or slower serve keeps
  // the seeds' shape and the rule still explores), else the seed; unobserved
  // k = 0: the seed (the plain step is another Plan).
  [[nodiscard]] double time_ms(std::size_t k) const noexcept {
    if (k > max_k) k = max_k;
    return step_ms(k) + draft_ms_;
  }
  [[nodiscard]] double draft_ms() const noexcept { return draft_ms_; }
  [[nodiscard]] std::uint64_t observations(std::size_t k) const noexcept {
    return k <= max_k ? observed_[k] : 0;
  }

  // k for the drafts `drafts` with confidences `confidence` (c_i belongs to
  // drafts[i]), capped at `k_cap` (the replica's row caps minus one).
  [[nodiscard]] std::size_t choose(std::span<const std::int64_t> drafts, std::span<const float> confidence,
                                   std::size_t k_cap) const noexcept {
    auto limit = std::min({k_cap, config_.k_max, drafts.size(), confidence.size()});
    for (std::size_t i = 0; i < limit; ++i)
      if (drafts[i] < 0) { limit = i; break; }
    if (config_.fixed_k > 0) return std::min(limit, config_.fixed_k);
    std::size_t best = 0;
    double best_rate = 1.0 / time_ms(0), survival = 1.0, expected = 1.0;
    for (std::size_t k = 1; k <= limit; ++k) {
      survival *= accept_probability(confidence[k - 1]);
      if (survival < config_.min_survival) break;
      expected += survival;
      const auto rate = expected / time_ms(k);
      if (rate > best_rate) { best_rate = rate; best = k; }
    }
    return best;
  }

  // Rank 0's measurements: the wall of one step at k + 1 rows (verify + its
  // commit, or the plain decode step at k = 0), without the draft step; and
  // the wall of one draft step.
  void observe_step(std::size_t k, double ms) noexcept {
    if (!config_.measure || k > max_k || !std::isfinite(ms) || ms <= 0.0) return;
    if (observed_[k] == 0) step_ms_[k] = ms;
    else step_ms_[k] = (1.0 - config_.ema_alpha) * step_ms_[k] + config_.ema_alpha * ms;
    ++observed_[k];
  }
  void observe_draft(double ms) noexcept {
    if (!config_.measure || !std::isfinite(ms) || ms < 0.0) return;
    if (drafts_observed_ == 0) draft_ms_ = ms;
    else draft_ms_ = (1.0 - config_.ema_alpha) * draft_ms_ + config_.ema_alpha * ms;
    ++drafts_observed_;
  }

  void describe(std::ostream& out) const {
    out << "T_ms=[";
    for (std::size_t k = 0; k <= max_k; ++k) out << (k ? "," : "") << time_ms(k);
    out << "] T_n=[";
    for (std::size_t k = 0; k <= max_k; ++k) out << (k ? "," : "") << observed_[k];
    out << "] draft_ms=" << draft_ms_;
  }

 private:
  [[nodiscard]] double step_ms(std::size_t k) const noexcept {
    if (observed_[k] != 0) return step_ms_[k];
    // Nearest observed k of the same kind, scaled by the seed ratio: a verify
    // (k >= 1, the span path) only from verifies (the lower one on a tie), the
    // plain decode step (k = 0, another Plan) only from itself. M9c: T(1) was
    // taken from T(0) x 60/30 (the tie with k = 2 went to the lower k), twice
    // the plain step, so k = 1 never won and never got measured.
    if (k == 0) return config_.step_seed_ms[0];
    std::size_t nearest = 0;
    for (std::size_t j = 1; j <= max_k; ++j) {
      if (observed_[j] == 0) continue;
      const auto distance = j > k ? j - k : k - j;
      if (nearest == 0 || distance < (nearest > k ? nearest - k : k - nearest)) nearest = j;
    }
    if (nearest == 0) return config_.step_seed_ms[k];
    return step_ms_[nearest] * (config_.step_seed_ms[k] / config_.step_seed_ms[nearest]);
  }

  DsparkScheduleConfig config_;
  std::array<double, max_k + 1> step_ms_{};
  std::array<std::uint64_t, max_k + 1> observed_{};
  double draft_ms_{};
  std::uint64_t drafts_observed_{};
};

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

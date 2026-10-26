// Host-testable serving policy shared by resident and legacy sessions.
// Both ranks must use identical environment settings, including the fault cap
// and lock. SPECULATE and SPEC_ADAPT default off; SPEC_K (1..7, default 3)
// is the lookup drafter's fixed depth or adaptive ceiling, and SPEC_NMIN
// (1..5, default 2) is the shortest lookup n-gram. DRAFTER (lookup|dspark)
// picks the drafter: dspark by default when MIRAGE_V41_DSPARK=1 loads the
// DSpark drafter (docs/plans/deepseek-v41-dspark-drafter.md §5), lookup
// otherwise; dspark without the drafter fails closed. DSPARK_K (1..max_k = 15,
// default 15; DSpark drafts at most 5, suffix drafts up to 15) caps the DSpark k
// rule; DSPARK_CONCURRENT_K (0..15, default 15 = no extra
// cap) caps it while requests interleave (0: plain steps then). SPEC_CARRY
// (0/1, default 1): a switch to another request keeps the verify rows the
// interrupted request will consume (SessionReplica::set_carry; rank 0 only,
// the wire is unchanged). FOLLOWER_AHEAD (0/1, default 0; M14): every rank
// runs a DSpark verify's draft step right after the verify instead of after
// rank 0's COMMIT (ReplicaHooks::draft_ahead, bank feature draft_ahead: every
// rank must set it alike or the hello fails closed); needs the DSpark drafter
// when speculation is on. DSPARK_COUPLED (0/1, default 0; V2): a sampled
// request's DSpark drafts are drawn with the request's sampling rule at the
// draft's own position (coupled drafts; ReplicaHooks::draft_coupled, bank
// feature dspark_coupled: every rank must set it alike or the hello fails
// closed); needs the DSpark drafter when speculation is on. Malformed values
// fail closed.
#pragma once

#include "../../../modules/tp2_serving/session_replica.hpp"

#include <charconv>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {

inline std::size_t speculation_number(const char* name, std::size_t fallback,
                                      std::size_t lo, std::size_t hi) {
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  std::size_t value{};
  const std::string_view view(text);
  const auto [end, error] = std::from_chars(view.data(), view.data() + view.size(), value);
  if (error != std::errc{} || end != view.data() + view.size() || value < lo || value > hi)
    throw std::runtime_error(std::string(name) + " must be an integer in [" + std::to_string(lo) + ", " +
                             std::to_string(hi) + "]");
  return value;
}

// MIRAGE_V41_DSPARK_COUPLED (0/1, default 0): also read by the FFN plugin (the
// coupled exchange's scratch) and by the serve (the drafter's sampling channel).
inline bool dspark_coupled_from_environment() {
  return speculation_number("MIRAGE_V41_DSPARK_COUPLED", 0, 0, 1) == 1;
}

inline tp2_serving::SpeculationConfig speculation_from_environment() {
  tp2_serving::SpeculationConfig config;
  config.enabled = speculation_number("MIRAGE_V41_SPECULATE", 0, 0, 1) == 1;
  config.draft.k = speculation_number("MIRAGE_V41_SPEC_K", 3, 1, 7);
  config.draft.nmin = speculation_number("MIRAGE_V41_SPEC_NMIN", 2, 1, 5);
  config.draft.nmax = 5;
  const bool dspark_loaded = speculation_number("MIRAGE_V41_DSPARK", 0, 0, 1) == 1;
  if (const char* drafter = std::getenv("MIRAGE_V41_DRAFTER"); drafter != nullptr && *drafter != '\0') {
    const std::string_view name(drafter);
    if (name == "dspark") config.drafter = tp2_serving::DrafterKind::dspark;
    else if (name == "lookup") config.drafter = tp2_serving::DrafterKind::lookup;
    else throw std::runtime_error("MIRAGE_V41_DRAFTER must be lookup or dspark");
  } else config.drafter = dspark_loaded ? tp2_serving::DrafterKind::dspark : tp2_serving::DrafterKind::lookup;
  if (config.enabled && config.drafter == tp2_serving::DrafterKind::dspark && !dspark_loaded)
    throw std::runtime_error("MIRAGE_V41_DRAFTER=dspark needs MIRAGE_V41_DSPARK=1 (the drafter on every rank)");
  constexpr std::size_t max_k = tp2_serving::DsparkSchedule::max_k;  // 15 since D2 (verify spans of 16 rows)
  config.dspark.k_max = speculation_number("MIRAGE_V41_DSPARK_K", max_k, 1, max_k);
  config.dspark.concurrent_k = speculation_number("MIRAGE_V41_DSPARK_CONCURRENT_K", max_k, 0, max_k);
  // Tuning knobs (A/B without rebuilds): a fixed draft length, the confidence
  // temperature (x100) and the survival floor (x100).
  config.dspark.fixed_k = speculation_number("MIRAGE_V41_DSPARK_FIXED_K", 0, 0, max_k);
  config.dspark.temperature = static_cast<double>(speculation_number("MIRAGE_V41_DSPARK_TEMP_PCT", 100, 10, 1000)) / 100.0;
  config.dspark.min_survival = static_cast<double>(speculation_number("MIRAGE_V41_DSPARK_MIN_SURV_PCT", 10, 0, 100)) / 100.0;
  config.carry = speculation_number("MIRAGE_V41_SPEC_CARRY", 1, 0, 1) == 1;
  config.follower_ahead = speculation_number("MIRAGE_V41_FOLLOWER_AHEAD", 0, 0, 1) == 1;
  if (config.enabled && config.follower_ahead && !dspark_loaded)
    throw std::runtime_error("MIRAGE_V41_FOLLOWER_AHEAD=1 needs the DSpark drafter (MIRAGE_V41_DSPARK=1)");
  config.dspark_coupled = dspark_coupled_from_environment();
  // V4b: rank 0 runs the early draft step after the yield's write (opt-out 0).
  config.defer_draft = speculation_number("MIRAGE_V41_DRAFT_DEFER", 1, 0, 1) == 1;
  // G1: the next verify's go word over the TP collective (opt-in; needs FOLLOWER_AHEAD=1).
  config.go_word = speculation_number("MIRAGE_V41_GO_WORD", 0, 0, 1) == 1;
  if (config.enabled && config.go_word && !(dspark_loaded && config.follower_ahead))
    throw std::runtime_error("MIRAGE_V41_GO_WORD=1 needs MIRAGE_V41_DSPARK=1 and MIRAGE_V41_FOLLOWER_AHEAD=1");
  if (config.enabled && config.dspark_coupled &&
      !(dspark_loaded && config.drafter == tp2_serving::DrafterKind::dspark))
    throw std::runtime_error("MIRAGE_V41_DSPARK_COUPLED=1 needs DSpark drafts (MIRAGE_V41_DSPARK=1, drafter dspark)");
  const bool adapt = speculation_number("MIRAGE_V41_SPEC_ADAPT", 0, 0, 1) == 1;
  config.adapt.enabled = config.enabled && adapt;
  if (config.adapt.enabled) {
    config.adapt.k_max = config.draft.k;
    config.controller = std::make_shared<tp2_serving::AdaptiveSpec>(config.adapt);
  }
  return config;
}

struct SpecFaultSettings final {
  bool all{}, locked{};
  std::size_t cap{std::numeric_limits<std::size_t>::max()};
};

inline SpecFaultSettings spec_fault_from_environment() {
  const char* text = std::getenv("MIRAGE_V41_SPEC_FAULT");
  const std::string_view mode = text ? text : "";
  if (!mode.empty() && mode != "row0" && mode != "all")
    throw std::runtime_error("MIRAGE_V41_SPEC_FAULT must be row0 or all");
  SpecFaultSettings settings{mode == "all", !mode.empty()};
  text = std::getenv("MIRAGE_V41_SPEC_FAULT_MAX");
  if (text && *text) {
    const bool automatic = !settings.locked &&
        speculation_number("MIRAGE_V41_SPECULATE", 0, 0, 1) == 1 &&
        speculation_number("MIRAGE_V41_SPEC_ADAPT", 0, 0, 1) == 1;
    if (!settings.all && !automatic)
      throw std::runtime_error("MIRAGE_V41_SPEC_FAULT_MAX needs SPEC_FAULT=all or SPECULATE=1 with SPEC_ADAPT=1");
    settings.cap = speculation_number("MIRAGE_V41_SPEC_FAULT_MAX", settings.cap, 0, settings.cap - 1);
  }
  return settings;
}

// Call on both ranks before constructing the replica, outside resident-only
// wiring. The controller and setters belong to this rank's serial session
// thread. The existing verify hook remains the sole model-failure handler.
template <class SetFault>
void configure_speculation(tp2_serving::ReplicaHooks& hooks,
                           const tp2_serving::SpeculationConfig& config,
                           const SpecFaultSettings& fault, SetFault set_fault) {
  if (!config.enabled) {
    hooks.verify = {};
    hooks.commit = {};
    hooks.max_verify_rows = 0;
    // A loaded DSpark drafter without speculation is not advertised either (the
    // drafter hooks need the verify path): no feature bit, no state pairing.
    hooks.draft = {};
    hooks.draft_truncate = {};
    hooks.draft_fork = {};
    hooks.draft_clear = {};
    hooks.draft_save = {};
    hooks.draft_restore = {};
    hooks.draft_ahead = false;
    hooks.draft_coupled = false;
    hooks.go_word = false;
    return;
  }
  // M14: early draft steps need the drafter's hooks (DrafterBridge::install).
  hooks.draft_ahead = config.follower_ahead;
  if (hooks.draft_ahead && !(hooks.draft && hooks.draft_save && hooks.draft_restore))
    throw std::runtime_error("MIRAGE_V41_FOLLOWER_AHEAD=1 needs the DSpark drafter's hooks on this rank");
  // V2: coupled drafts need the drafter's hooks and the sampler.
  hooks.draft_coupled = config.dspark_coupled;
  // G1: the go word needs the early draft steps and the serve's word hooks.
  hooks.go_word = config.go_word;
  if (hooks.go_word && !(hooks.draft_ahead && hooks.word_begin && hooks.word_ready))
    throw std::runtime_error("MIRAGE_V41_GO_WORD=1 needs FOLLOWER_AHEAD=1 and the TP collective's word hooks on this rank");
  if (hooks.draft_coupled && !(hooks.draft && hooks.draw))
    throw std::runtime_error("MIRAGE_V41_DSPARK_COUPLED=1 needs the DSpark drafter's hooks and the sampler on this rank");
  if (!config.controller || !config.adapt.enabled || !hooks.verify || !hooks.commit || hooks.max_verify_rows < 2)
    return;
  const auto adapt = config.controller;
  auto previous_stats = std::move(hooks.on_verify_stats);
  hooks.on_verify_stats = [adapt, locked = fault.locked, previous_stats = std::move(previous_stats)](
                             std::size_t accepted, std::size_t rows, bool hit) {
    if (previous_stats) previous_stats(accepted, rows, hit);
    // A locked row0 policy cannot probe; a locked all policy already supplies
    // uncensored acceptance. Neither needs draft-hit discovery.
    adapt->observe(accepted, rows > 0 ? rows - 1 : 0, hit && !locked);
  };
  if (!fault.locked) set_fault(adapt->fault_all());
  auto inner_verify = std::move(hooks.verify);
  hooks.verify = [adapt, locked = fault.locked, set_fault = std::move(set_fault),
                  inner_verify = std::move(inner_verify)](
                     std::span<const std::int64_t> inputs,
                     const std::optional<tp2_serving::SamplingWords>& words) {
    // Check actual width too: lookup, checkpoints and capacity can shorten k.
    if (!locked) set_fault(adapt->fault_all() && inputs.size() > adapt->config().fault_k_min);
    return inner_verify(inputs, words);
  };
}

}  // namespace mirage::experiments::deepseek_v41::serve

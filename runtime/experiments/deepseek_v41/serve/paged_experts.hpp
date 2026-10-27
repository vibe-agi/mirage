// A4 (docs/plans/2026-10-27-a4-paged-experts.md): the serve-side policy of a
// TP4 rank whose routed-Expert pool is paged: a bounded cache of `slots` <
// 15,360 colsplit4 blocks, admitted by tp_group_target.cpp from a profile with
// full_expert_residency false (deepseek_v41_tp_profile.py
// expert_residency="paged"). Host-only: no CUDA.
//
// Such a rank prepares no device-routed Windows. Its decode takes the
// host-routed path that MIRAGE_V41_TP4_WINDOWS=0 runs today (OwnerStore::
// dispatch_routed: the Runtime drains the stream, reads the layer's Router ids,
// the store acquires them, reading misses from the rank's Expert pack, and
// launch_mxfp4_colsplit4 runs the same colsplit4 arithmetic with the same two
// all-gathers as the Window), so it interoperates with Window ranks. Verify
// spans take the Lease-set path (MIRAGE_V41_SPAN_WINDOWS=0), which handles
// misses; every rank of the group must then run that path, which
// span_mode_connection makes a connect-time condition. DSpark (and with it the
// joint verify) needs span Windows and is refused.
#pragma once

#include "mirage/package_runtime.hpp"
#include "sha256.hpp"
#include "tp4_expert_format.hpp"
#include "tp_group_target.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve::paged_experts {

// The prewarm the activated pool must plan: every block of a full pool, else
// the admitted activation's prewarm_blocks (0 .. slots).
[[nodiscard]] inline std::uint64_t expected_prewarm(const TpGroupRankBudget& budget) noexcept {
  // Full: every block of the rank's stage (15,360 for the whole model).
  return budget.full_expert_residency ? budget.expert_blocks : budget.prewarm_blocks;
}

// Why a paged rank cannot start in this environment; empty: it can.
// `span_windows`: MIRAGE_V41_SPAN_WINDOWS (must be "0", set explicitly on every
// rank); `dspark`: the DSpark drafter switch.
[[nodiscard]] inline std::string refusal(const char* span_windows, bool dspark) {
  if (span_windows == nullptr || std::string_view(span_windows) != "0")
    return "a paged TP4 Expert pool runs verify spans on the Lease-set path: set MIRAGE_V41_SPAN_WINDOWS=0 on every "
           "rank of the group";
  if (dspark)
    return "MIRAGE_V41_DSPARK=1 needs the device-routed span Windows of a fully resident Expert pool (A4: a paged "
           "pool runs without DSpark)";
  return {};
}

// Demand slots the verify-span Lease sets leave to the decode and the Windows
// (prefill_bindings.cpp span_sets: sets = demand_slots - reserved - 1). Prepared
// Windows hold one slot each (40: three sets of the 44). A paged rank prepares
// none and reserves as many, so its span mode keeps the same three live sets
// (<= 3 x 96 pinned blocks) instead of 43 that could pin a whole small cache.
[[nodiscard]] inline std::size_t reserved_demand_slots(bool paged, std::size_t windows) noexcept {
  return paged ? static_cast<std::size_t>(tp4::layers) : windows;
}

// MIRAGE_V41_PAGED_REPORT_STEPS: a paged rank's paging line (hit rate, misses,
// read MB, stall) every that many completed steps; unset: 256, "0": off.
// Anything but an integer in [0, 1e9] is refused.
[[nodiscard]] inline std::uint64_t report_steps(const char* text) {
  if (text == nullptr || *text == '\0') return 256;
  std::uint64_t value = 0;
  for (const char* at = text; *at != '\0'; ++at) {
    if (*at < '0' || *at > '9' || value > 100'000'000) {
      value = 1'000'000'001;
      break;
    }
    value = value * 10 + static_cast<std::uint64_t>(*at - '0');
  }
  if (value > 1'000'000'000) throw std::invalid_argument("MIRAGE_V41_PAGED_REPORT_STEPS must be an integer in [0, 1e9]");
  return value;
}

// The paging line of `steps` completed steps (counters `now` minus `last`):
// decode unique-block lookups, hits (cache + ring), misses, hit rate, read MB,
// stall ms per step; prefill lookups, streamed MB, stall ms.
[[nodiscard]] inline std::string paging_line(std::uint32_t rank, std::uint64_t steps,
                                             const mirage::ExpertStoreCounters& now,
                                             const mirage::ExpertStoreCounters& last) {
  const auto d = [](std::uint64_t a, std::uint64_t b) { return a >= b ? a - b : 0; };
  const auto lookups = d(now.decode_lookups, last.decode_lookups);
  const auto hits = d(now.decode_hits, last.decode_hits) + d(now.decode_ring_hits, last.decode_ring_hits);
  const auto misses = d(now.decode_misses, last.decode_misses);
  const auto stall_ns = d(now.decode_stall_ns, last.decode_stall_ns);
  const auto fixed = [](double value) {
    const auto scaled = static_cast<std::uint64_t>(value * 1000.0 + 0.5);
    std::string text = std::to_string(scaled / 1000) + ".";
    const auto fraction = std::to_string(scaled % 1000);
    return text + std::string(3 - fraction.size(), '0') + fraction;
  };
  return "[v41-paged-experts] rank=" + std::to_string(rank) + " steps=" + std::to_string(steps) +
         " decode lookups=" + std::to_string(lookups) + " hits=" + std::to_string(hits) +
         " misses=" + std::to_string(misses) +
         " hit_rate=" + fixed(lookups == 0 ? 1.0 : static_cast<double>(hits) / static_cast<double>(lookups)) +
         " miss_mb=" + std::to_string(d(now.decode_miss_bytes, last.decode_miss_bytes) / 1'000'000) +
         " stall_ms_per_step=" + fixed(steps == 0 ? 0.0 : static_cast<double>(stall_ns) / 1e6 / static_cast<double>(steps)) +
         " | prefill lookups=" + std::to_string(d(now.prefill_lookups, last.prefill_lookups)) +
         " stream_mb=" + std::to_string(d(now.prefill_bytes, last.prefill_bytes) / 1'000'000) +
         " stall_ms=" + std::to_string(d(now.prefill_stall_ns, last.prefill_stall_ns) / 1'000'000) +
         " (since the previous line)";
}

// A rank's wire connection identity with its span mode folded in when that
// differs from production (span Windows effectively off: MIRAGE_V41_SPAN_WINDOWS=0
// or MIRAGE_V41_TP4_WINDOWS=0, or no Windows at all): ranks whose verify spans would
// run different collectives (Window gathers vs the Lease-set path) then fail
// at connect instead of hanging at the first span. Production (span Windows
// on) keeps the identity unchanged.
[[nodiscard]] inline std::array<std::byte, 32> span_mode_connection(const std::array<std::byte, 32>& connection,
                                                                   bool span_windows) {
  if (span_windows) return connection;
  mirage::detail::Sha256 hash;
  constexpr char domain[] = "mirage.v41.tp-group-span-mode.v1";
  constexpr char mode[] = "lease-set-spans";
  hash.update(reinterpret_cast<const std::byte*>(domain), sizeof(domain));
  hash.update(connection.data(), connection.size());
  hash.update(reinterpret_cast<const std::byte*>(mode), sizeof(mode));
  return hash.finish();
}

}  // namespace mirage::experiments::deepseek_v41::serve::paged_experts

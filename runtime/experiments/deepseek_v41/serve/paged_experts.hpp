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

#include "sha256.hpp"
#include "tp4_expert_format.hpp"
#include "tp_group_target.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve::paged_experts {

// The prewarm the activated pool must plan: every block of a full pool, else
// the admitted activation's prewarm_blocks (0 .. slots).
[[nodiscard]] inline std::uint64_t expected_prewarm(const TpGroupRankBudget& budget) noexcept {
  return budget.full_expert_residency ? tp4::expert_blocks : budget.prewarm_blocks;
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

// A rank's wire connection identity with its span mode folded in when that
// differs from production (span Windows off): ranks whose verify spans would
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

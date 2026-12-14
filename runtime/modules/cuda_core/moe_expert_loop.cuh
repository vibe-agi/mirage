// Mirage L2 Shared Grouped-MoE L2-Resident Expert-Loop Tile Scheduler.
//
// Zero-allocation, lock-free reverse-order tile-leader election over a sorted `group_expert[0..ng_tot-1]`
// layout (routed experts ascending in [0, n_routed), shared expert (-1) in [n_routed, ng_tot)):
//   - Maps `blockIdx.y` in reverse so the large shared expert runs FIRST across all SMs in parallel
//     (zero tail straggler, stays hot in GB10 24 MiB L2).
//   - Partitions every expert's contiguous group span [exp_start, exp_end) into disjoint tiles of
//     <= `max_grp_per_cta` 16-row groups so each CTA loads expert weights ONCE per BG-group sub-batch
//     and keeps the expert hot in L2 across sub-batches, cutting DRAM weight reads by 4x-256x while
//     preserving 100% bit-exact per-(token, expert) MMA order.
//
// Compiles cleanly on both host C++20 (for unit tests) and CUDA device code.
#pragma once

#include <cstdint>

namespace mirage::cuda_core {

#if defined(__CUDACC__)
#define MIRAGE_HD __host__ __device__ __forceinline__
#else
#define MIRAGE_HD inline
#endif

struct MoeExpertTile final {
  int expert{};   // routed expert id (>= 0) or -1 for shared expert
  int g_start{};  // inclusive group index in [0, ng_tot)
  int g_end{};    // exclusive group index in (g_start, ng_tot]
};

// Elect whether `block_y` (`0 <= block_y < max_groups`) is a tile leader.
// Returns true and populates `out` iff this CTA owns `[out.g_start, out.g_end)` for `out.expert`.
// Every group `0 .. ngroups[0] - 1` is covered by exactly one leader CTA.
MIRAGE_HD bool moe_elect_expert_tile(int block_y, const int* group_expert, const int* ngroups,
                                     int max_grp_per_cta, MoeExpertTile& out) noexcept {
  const int ng_tot = ngroups[0];
  if (block_y < 0 || block_y >= ng_tot || max_grp_per_cta <= 0) return false;
  const int n_routed = ngroups[1];
  // Reverse scheduling: shared expert [n_routed, ng_tot) launches first across SMs (zero tail straggler).
  const int g = (ng_tot - 1) - block_y;
  const int e = group_expert[g];
  if (e < 0) {
    // Shared expert spans [n_routed, ng_tot): O(1) leader check!
    if (((g - n_routed) % max_grp_per_cta) != 0) return false;
    const int ge = g + max_grp_per_cta;
    out = MoeExpertTile{e, g, ge < ng_tot ? ge : ng_tot};
    return true;
  }
  // Routed expert: fast O(1) rejection for interior groups within the first tile.
  if (g > 0 && group_expert[g - 1] == e) {
    if (g < max_grp_per_cta || group_expert[g - max_grp_per_cta] != e) return false;
    // Binary search for lower_bound(e) in [0, g] (<= 11 iterations for 4096-token chunks).
    int lo = 0, hi = g;
    while (lo < hi) {
      const int mid = lo + ((hi - lo) >> 1);
      if (group_expert[mid] < e) lo = mid + 1;
      else hi = mid;
    }
    if (((g - lo) % max_grp_per_cta) != 0) return false;
  }
  int g_end = g + 1;
  const int lim = (g + max_grp_per_cta < n_routed) ? (g + max_grp_per_cta) : n_routed;
  while (g_end < lim && group_expert[g_end] == e) ++g_end;
  out = MoeExpertTile{e, g, g_end};
  return true;
}

#undef MIRAGE_HD

}  // namespace mirage::cuda_core

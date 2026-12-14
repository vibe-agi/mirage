// Host C++20 unit tests for mirage::cuda_core shared L2 compute helpers:
//   - moe_elect_expert_tile exact disjoint coverage, shared-first scheduling, and split bounds
//   - dcp4_owner / dcp4_local_slot / dcp4_owned_count bijectivity up to 1M context
//   - dflash_kv_chunks / dflash_ring_slot arithmetic
#include "dflash_core.cuh"
#include "moe_expert_loop.cuh"
#include "sm121_ptx.cuh"
#include "sparse_mla_core.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace mirage::cuda_core;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_moe_tile_election() {
  // Test multiple skewed expert histograms (including 0-group experts, 1-group, 16-group, 37-group, and 256-group shared)
  const std::vector<std::vector<int>> cases = {
      {1},
      {0, 1, 0, 16, 17, 32, 33, 0, 5},
      {1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
      {45, 0, 16, 31, 64, 1, 2, 15, 17},
  };
  for (const auto& hist : cases) {
    for (int shared_groups : {1, 4, 16, 17, 64, 256}) {
      for (int max_grp : {4, 8, 16}) {
        std::vector<int> group_expert;
        for (int e = 0; e < static_cast<int>(hist.size()); ++e)
          for (int k = 0; k < hist[static_cast<std::size_t>(e)]; ++k) group_expert.push_back(e);
        const int n_routed = static_cast<int>(group_expert.size());
        for (int s = 0; s < shared_groups; ++s) group_expert.push_back(-1);
        const int ng_tot = static_cast<int>(group_expert.size());
        const int ngroups[2] = {ng_tot, n_routed};

        std::vector<int> covered(static_cast<std::size_t>(ng_tot), 0);
        int first_routed_by = ng_tot;
        int last_shared_by = -1;
        for (int by = 0; by < ng_tot + 8; ++by) {
          MoeExpertTile tile{};
          if (!moe_elect_expert_tile(by, group_expert.data(), ngroups, max_grp, tile)) continue;
          check(tile.g_start >= 0 && tile.g_start < tile.g_end && tile.g_end <= ng_tot, "tile bounds");
          check(tile.g_end - tile.g_start <= max_grp, "tile length <= max_grp");
          for (int g = tile.g_start; g < tile.g_end; ++g) {
            check(group_expert[static_cast<std::size_t>(g)] == tile.expert, "uniform expert in tile");
            covered[static_cast<std::size_t>(g)]++;
          }
          if (tile.expert < 0) last_shared_by = by;
          else if (first_routed_by == ng_tot) first_routed_by = by;
        }
        for (int g = 0; g < ng_tot; ++g)
          check(covered[static_cast<std::size_t>(g)] == 1, "every group covered exactly once");
        check(last_shared_by < first_routed_by, "shared expert tiles scheduled before routed tiles");
      }
    }
  }
}

void test_dcp4_mapping() {
  constexpr int cap = 1 << 20;
  check(dcp4_local_capacity(cap) == 262144, "1M local cap == 262144");
  for (int total : {0, 1, 63, 64, 65, 128, 255, 256, 257, 1000, 21832}) {
    int sum = 0;
    for (int r = 0; r < 4; ++r) {
      int actual = 0;
      for (int p = 0; p < total; ++p) {
        if (dcp4_owner(p) == r) {
          check(dcp4_local_slot(p) == actual, "local slot monotonic per owner");
          ++actual;
        }
      }
      check(dcp4_owned_count(total, r) == actual, "dcp4_owned_count exact");
      sum += actual;
    }
    check(sum == total, "owned counts partition total tokens");
  }
}

void test_dflash_helpers() {
  check(dflash_kv_chunks(0, 8, 1024, 64) == 1, "pos0=0 chunks=1");
  check(dflash_kv_chunks(64, 8, 1024, 64) == 2, "pos0=64 chunks=2");
  check(dflash_kv_chunks(4096, 8, 1024, 64) == 17, "pos0=4096 window=1024 chunks=17");
  check(dflash_ring_slot(2049, 2048) == 1, "ring wrap");
}

}  // namespace

int main() {
  test_moe_tile_election();
  test_dcp4_mapping();
  test_dflash_helpers();
  std::printf("cuda_core_host_test: PASS\n");
  return 0;
}

// CPU gate for the column split's deterministic V6 waves
// (cuda/prefill_colsplit_waves_v41.hpp): every rank must launch the same waves
// in the same order whatever order its Expert reads complete in, because each
// wave carries a TP2 all-gather. Checks, over random routings and arrival
// orders: the launched wave sequence is identical for every arrival order and
// on both "ranks"; waves tile [0, total) contiguously with at most T pairs; a
// wave launches only once all Experts holding its pairs have arrived; and
// wave_pairs() follows the V6 launch target bounded by the pair ring.
#include "prefill_colsplit_waves_v41.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

constexpr int kExperts = 384;

std::vector<int> offsets_of(const std::vector<int>& counts) {
  std::vector<int> offsets(counts.size() + 1, 0);
  for (std::size_t e = 0; e < counts.size(); ++e) offsets[e + 1] = offsets[e] + counts[e];
  return offsets;
}

// Delivers the Experts with pairs in `arrival` order, launching every ready wave
// after each arrival (as expert() does); returns the waves in launch order and
// checks readiness at each launch.
std::vector<std::pair<int, int>> run(const std::vector<int>& offsets, int per_wave, const std::vector<int>& arrival) {
  v41_prefill::ColsplitWaves waves;
  waves.reset(offsets.data(), kExperts, per_wave);
  bool arrived[kExperts]{};
  std::vector<std::pair<int, int>> launched;
  for (const int expert : arrival) {
    arrived[expert] = true;
    for (int wave; (wave = waves.take(arrived)) >= 0;) {
      const int begin = waves.begin(wave), end = waves.end(wave);
      // Every Expert holding a pair of this wave has arrived.
      for (int pair = begin; pair < end; ++pair) expect(arrived[waves.expert_of(pair)], "wave launched before its Expert");
      launched.emplace_back(begin, end);
    }
  }
  expect(waves.next() == waves.waves(), "every wave launched once all Experts arrived");
  return launched;
}

void check_tiling(const std::vector<std::pair<int, int>>& launched, int total, int per_wave) {
  int at = 0;
  for (const auto& [begin, end] : launched) {
    expect(begin == at, "waves are contiguous and in order");
    expect(end > begin && end - begin <= per_wave, "wave sizes within T");
    at = end;
  }
  expect(at == total, "waves cover every pair");
}

void test_expert_of() {
  // Experts 0 and 2 empty; pairs [0, 5) Expert 1, [5, 8) Expert 3, [8, 9) Expert 383.
  std::vector<int> counts(kExperts, 0);
  counts[1] = 5;
  counts[3] = 3;
  counts[383] = 1;
  const auto offsets = offsets_of(counts);
  v41_prefill::ColsplitWaves waves;
  waves.reset(offsets.data(), kExperts, 4);
  expect(waves.total_pairs() == 9 && waves.waves() == 3, "wave count");
  expect(waves.expert_of(0) == 1 && waves.expert_of(4) == 1, "pairs of Expert 1");
  expect(waves.expert_of(5) == 3 && waves.expert_of(7) == 3, "pairs of Expert 3");
  expect(waves.expert_of(8) == 383, "pair of the last Expert");
  expect(waves.first_expert(1) == 1 && waves.last_expert(1) == 3, "wave 1 spans Experts 1..3");
  bool arrived[kExperts]{};
  arrived[3] = true;
  expect(!waves.ready(1, arrived), "wave 1 waits for Expert 1");
  arrived[1] = true;
  expect(waves.ready(1, arrived), "the empty Expert 2 is not awaited");
  expect(waves.take(arrived) == 0 && waves.take(arrived) == 1 && waves.take(arrived) == -1,
         "waves 0 and 1 launch in order, wave 2 waits for Expert 383");
  arrived[383] = true;
  expect(waves.take(arrived) == 2 && waves.take(arrived) == -1, "the last wave");
}

void test_wave_pairs() {
  using W = v41_prefill::ColsplitWaves;
  expect(W::wave_pairs(48, 16384, 0) == 2048, "small layers: one 2048-pair target");
  expect(W::wave_pairs(100000, 16384, 0) == 16384, "the ring bounds a wave");
  expect(W::wave_pairs(24576, 16384, 0) == 6144, "about four waves per layer");
  expect(W::wave_pairs(24576, 16384, 1000) == 1000, "a configured target");
  expect(W::wave_pairs(24576, 1024, 5000) == 1024, "a configured target within the ring");
  expect(W::wave_pairs(0, 16384, 0) == 2048, "an empty layer");
}

void test_random_routings() {
  std::mt19937_64 random(0x5eedULL);
  for (int round = 0; round < 200; ++round) {
    // Rows routed to 6 distinct Experts each (as the Router does), skewed toward
    // a few hot Experts.
    const int rows = 1 + static_cast<int>(random() % 3000);
    std::vector<int> counts(kExperts, 0);
    for (int row = 0; row < rows; ++row) {
      int ids[6];
      for (int s = 0; s < 6;) {
        const int id = random() % 4 == 0 ? static_cast<int>(random() % 8) : static_cast<int>(random() % kExperts);
        if (std::find(ids, ids + s, id) == ids + s) ids[s++] = id;
      }
      for (const int id : ids) ++counts[id];
    }
    const auto offsets = offsets_of(counts);
    const int total = offsets[kExperts];
    const int per_wave = v41_prefill::ColsplitWaves::wave_pairs(total, 1024 + static_cast<int>(random() % 4) * 1024,
                                                               round % 3 == 0 ? 0 : 1 + static_cast<int>(random() % 900));
    std::vector<int> present;
    for (int e = 0; e < kExperts; ++e)
      if (counts[e] != 0) present.push_back(e);
    // Ascending arrival (the driver's default order) is the reference.
    const auto reference = run(offsets, per_wave, present);
    check_tiling(reference, total, per_wave);
    for (int order = 0; order < 4; ++order) {
      auto arrival = present;
      std::shuffle(arrival.begin(), arrival.end(), random);
      if (order == 0) std::reverse(arrival.begin(), arrival.end());
      expect(run(offsets, per_wave, arrival) == reference, "the same waves for every arrival order");
    }
  }
}

}  // namespace

int main() {
  test_expert_of();
  test_wave_pairs();
  test_random_routings();
  if (failures != 0) {
    std::fprintf(stderr, "v41_prefill_colsplit_waves_test: %d failures\n", failures);
    return 1;
  }
  std::printf("v41_prefill_colsplit_waves_test: PASS\n");
  return 0;
}

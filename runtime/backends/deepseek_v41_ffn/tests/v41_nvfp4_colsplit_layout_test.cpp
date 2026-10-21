// CPU gate of the colsplit layouts (include/.../nvfp4_colsplit.hpp) for
// RANKS in {2, 4}:
//   - colsplit2's constants (the deployed TP2 contract) equal the world-generic
//     formulas at world 2, so world 2 keeps its exact bytes;
//   - colsplit4's constants are the plan numbers (docs/plans/deepseek-v41-tp4-dspark.md
//     §3.1): W1/W3 tiles 5/5/4/4, W2 10 tiles per rank, uniform 4 KiB slot;
//   - every rank's pieces are byte ranges of whole 128-row tiles of the full
//     block, the ranks' pieces partition every full weight and scale tensor,
//     the pieces of one rank tile its payload without gaps or overlap and
//     every view keeps its full-layout alignment mod 16;
//   - a literal cut of a synthetic full block puts every output row's weight
//     bytes and every 128-row scale tile at the documented offsets;
//   - the routed group sums (route_group_ends + the sequential fold) equal an
//     independent EP-N owner model: owner g sums its routes [g E, g E + E) from
//     +0 in ascending (expert, ordinal) order, then R4/R2 folds the partials.
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

namespace c2 = mirage::backends::deepseek_v41_ffn::colsplit;
namespace cn = mirage::backends::deepseek_v41_ffn::colsplit_n;
namespace c4 = mirage::backends::deepseek_v41_ffn::colsplit4;

int failures = 0;

void expect(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what);
  ++failures;
}

void test_world2_is_colsplit2() {
  for (std::uint32_t r = 0; r < 2; ++r) {
    expect(cn::up_begin(2, r) == c2::up_rows * r && cn::up_rows(2, r) == c2::up_rows, "w2 up rows");
    expect(cn::down_begin(2, r) == c2::down_rows * r && cn::down_rows(2) == c2::down_rows, "w2 down rows");
    for (std::size_t p = 0; p < 3; ++p) {
      expect(cn::projection_offset(p, 2, r) == c2::projection_offset(p), "w2 projection offset");
      expect(cn::projection_span(p, 2, r) == c2::projection_span, "w2 projection span");
      expect(cn::weight_bytes(p, 2, r) == c2::weight_bytes, "w2 weight bytes");
      expect(cn::scale_bytes(p, 2, r) == c2::scale_bytes, "w2 scale bytes");
      expect(cn::scale_offset(p, 2, r) == c2::projection_offset(p) + c2::scale_offset, "w2 scale offset");
      expect(cn::weight_scale_2_offset(p, 2, r) == c2::projection_offset(p) + c2::weight_scale_2_offset,
             "w2 weight_scale_2 offset");
      expect(cn::input_scale_offset(p, 2, r) == c2::projection_offset(p) + c2::input_scale_offset,
             "w2 input_scale offset");
      const auto a = cn::weight_piece(p, 2, r), b = c2::weight_piece(p, r);
      expect(a.source == b.source && a.destination == b.destination && a.bytes == b.bytes, "w2 weight piece");
      const auto s = cn::scale_piece(p, 2, r), t = c2::scale_piece(p, r);
      expect(s.source == t.source && s.destination == t.destination && s.bytes == t.bytes, "w2 scale piece");
      const auto x = cn::scalars_piece(p, 2, r), y = c2::scalars_piece(p);
      expect(x.source == y.source && x.destination == y.destination && x.bytes == y.bytes, "w2 scalars piece");
    }
    expect(cn::payload_bytes(2, r) == c2::payload_bytes, "w2 payload");
  }
  expect(cn::slot_bytes(2) == c2::slot_bytes && cn::group_experts(2) == c2::split_expert, "w2 slot / groups");
  expect(cn::up_stride(2) == c2::up_rows, "w2 staging stride");
}

void test_colsplit4_plan_numbers() {
  constexpr std::array<std::size_t, 4> begins{0, 640, 1280, 1792}, rows{640, 640, 512, 512};
  for (std::uint32_t r = 0; r < 4; ++r) {
    expect(cn::up_begin(4, r) == begins[r] && cn::up_rows(4, r) == rows[r], "w4 W1/W3 rows (5/5/4/4 tiles)");
    expect(cn::down_begin(4, r) == 1280 * r && cn::down_rows(4) == 1280, "w4 W2 rows (10 tiles)");
    expect(cn::up_begin(4, r) % 128 == 0 && cn::up_rows(4, r) % 128 == 0, "w4 whole tiles");
  }
  expect(cn::up_begin(4, 3) + cn::up_rows(4, 3) == 2304, "w4 W1/W3 rows close 2304");
  // Per projection: weight [N_r, K/2], block scale (N_r / 128 tiles of (K/64) * 512 B), two FP32 scalars.
  expect(cn::projection_span(0, 4, 0) == 1'843'208 && cn::projection_span(0, 4, 2) == 1'474'568,
         "w4 W1 spans");
  expect(cn::projection_span(1, 4, 0) == 1'658'888 && cn::projection_span(1, 4, 3) == 1'658'888, "w4 W2 span");
  expect(cn::projection_offset(1, 4, 0) == 1'843'208 && cn::projection_offset(2, 4, 0) == 3'502'096,
         "w4 rank 0/1 offsets");
  expect(cn::projection_offset(1, 4, 2) == 1'474'568 && cn::projection_offset(2, 4, 2) == 3'133'456,
         "w4 rank 2/3 offsets");
  expect(cn::payload_bytes(4, 0) == 5'345'304 && cn::payload_bytes(4, 1) == 5'345'304 &&
             cn::payload_bytes(4, 2) == 4'608'024 && cn::payload_bytes(4, 3) == 4'608'024,
         "w4 payloads");
  expect(cn::slot_bytes(4) == 5'349'376 && c4::slot_bytes == 5'349'376 && c4::slot_bytes % 4096 == 0,
         "w4 uniform slot (largest payload, 4 KiB aligned)");
  expect(cn::up_stride(4) == 640 && cn::group_experts(4) == 96, "w4 staging stride / groups");
  expect(std::strcmp(c4::kernel_id, "deepseek_v41.nvfp4_routed_expert.colsplit4.v1") == 0 &&
             std::strcmp(c4::layout_id, "mirage.nvfp4.cutlass.sm121.colsplit4.v1") == 0,
         "w4 ids");
  // Weight bytes read per Expert (plan: 4.75 MB on ranks 0/1 against a 4.42 MB mean).
  std::size_t total = 0;
  for (std::uint32_t r = 0; r < 4; ++r)
    total += cn::weight_bytes(0, 4, r) + cn::weight_bytes(1, 4, r) + cn::weight_bytes(2, 4, r);
  expect(total == 3 * c2::full::weight_bytes, "w4 weights partition the full block");
  expect(cn::weight_bytes(0, 4, 0) * 2 + cn::weight_bytes(1, 4, 0) == 4'751'360, "w4 rank 0 weight bytes");
  // Decode collectives (gather words per rank).
  expect(cn::activation_words(4, 6) == 1'920 && cn::activation_words(4, 7) == 2'240, "w4 activation gather");
  expect(cn::activation_words(2, 6) == 3'456, "w2 activation gather (6 * 1152 BF16)");
  expect(cn::output_words(4, false) == 1'280 && cn::output_words(4, true) == 1'920, "w4 output gather");
  expect(cn::shared_up_rows(4) == 576 && cn::shared_down_rows(4) == 1'280, "w4 shared split rows");
}

template <std::uint32_t Ranks>
void test_pieces() {
  for (std::size_t p = 0; p < 3; ++p) {
    const std::size_t base = p * c2::full::projection_span;
    std::size_t weight_end = base, scale_end = base + c2::full::scale_offset;
    for (std::uint32_t r = 0; r < Ranks; ++r) {
      const auto w = cn::weight_piece(p, Ranks, r), s = cn::scale_piece(p, Ranks, r);
      expect(w.source == weight_end && s.source == scale_end, "ranks' pieces are consecutive in the full block");
      weight_end += w.bytes;
      scale_end += s.bytes;
      const std::size_t k = cn::projection_k(p), rows = cn::projection_rows(p, Ranks, r);
      expect((w.source - base) % (128 * k / 2) == 0 && w.bytes % (128 * k / 2) == 0, "weight pieces: whole tiles");
      expect((s.source - base - c2::full::scale_offset) % ((k / 64) * 512) == 0 &&
                 s.bytes == rows / 128 * (k / 64) * 512,
             "scale pieces: whole 128-row tiles");
      // Alignment mod 16 of every view (the kernels' copy widths).
      expect(w.destination % 16 == base % 16, "weight view alignment");
      expect(s.destination % 16 == (base + c2::full::scale_offset) % 16, "scale view alignment");
      expect(cn::scalars_piece(p, Ranks, r).destination % 4 == 0, "scalars alignment");
    }
    expect(weight_end == base + c2::full::weight_bytes, "weights partitioned");
    expect(scale_end == base + c2::full::scale_offset + c2::full::scale_bytes, "scales partitioned");
  }
  for (std::uint32_t r = 0; r < Ranks; ++r) {
    std::vector<std::pair<std::size_t, std::size_t>> covered;
    for (std::size_t p = 0; p < 3; ++p)
      for (const auto piece : {cn::weight_piece(p, Ranks, r), cn::scale_piece(p, Ranks, r),
                               cn::scalars_piece(p, Ranks, r)})
        covered.emplace_back(piece.destination, piece.destination + piece.bytes);
    std::sort(covered.begin(), covered.end());
    expect(covered.front().first == 0 && covered.back().second == cn::payload_bytes(Ranks, r),
           "pieces cover the payload");
    for (std::size_t i = 1; i < covered.size(); ++i)
      expect(covered[i - 1].second == covered[i].first, "pieces adjacent, no overlap");
    expect(cn::payload_bytes(Ranks, r) <= cn::slot_bytes(Ranks), "payload fits the slot");
  }
}

// A synthetic full block whose bytes encode their own offset, cut by pieces.
template <std::uint32_t Ranks>
void test_literal_cut() {
  std::vector<unsigned char> full(c2::full::slot_bytes);
  for (std::size_t i = 0; i < full.size(); ++i) full[i] = static_cast<unsigned char>((i * 131 + (i >> 11)) & 0xff);
  for (std::uint32_t r = 0; r < Ranks; ++r) {
    const auto block = cn::cut(full.data(), Ranks, r);
    expect(block.size() == cn::slot_bytes(Ranks), "cut size");
    for (std::size_t p = 0; p < 3; ++p) {
      const std::size_t k = cn::projection_k(p), rows = cn::projection_rows(p, Ranks, r);
      const std::size_t first = p == 1 ? cn::down_begin(Ranks, r) : cn::up_begin(Ranks, r);
      const std::size_t base = p * c2::full::projection_span;
      // Output row j of the rank block is full row first + j, byte for byte.
      for (std::size_t j = 0; j < rows; j += 61)
        expect(std::memcmp(block.data() + cn::projection_offset(p, Ranks, r) + j * k / 2,
                           full.data() + base + (first + j) * k / 2, k / 2) == 0,
               "weight row");
      // Scale tile t of the rank block is full tile first / 128 + t.
      const std::size_t tile = (k / 64) * 512;
      for (std::size_t t = 0; t < rows / 128; ++t)
        expect(std::memcmp(block.data() + cn::scale_offset(p, Ranks, r) + t * tile,
                           full.data() + base + c2::full::scale_offset + (first / 128 + t) * tile, tile) == 0,
               "scale tile");
      expect(std::memcmp(block.data() + cn::weight_scale_2_offset(p, Ranks, r),
                         full.data() + base + c2::full::scalars_offset, 8) == 0,
             "scalars");
    }
    for (std::size_t i = cn::payload_bytes(Ranks, r); i < block.size(); ++i)
      if (block[i] != 0) {
        expect(false, "zero padding");
        break;
      }
  }
}

// The official EP-N owner arithmetic (independent of route_group_ends): owner g
// sums o_e over its routes from +0, ascending (expert, ordinal); then the
// rank-ordered fold fl(fl(fl(P0 + P1) + P2) + P3) (world 2: P0 + P1).
float owner_model(const std::array<std::uint32_t, 6>& experts, const std::array<float, 6>& outputs,
                  std::uint32_t ranks, bool* nonfinite) {
  std::array<float, 4> partial{};
  for (std::uint32_t owner = 0; owner < ranks; ++owner) {
    std::vector<std::pair<std::uint32_t, unsigned>> mine;
    for (unsigned o = 0; o < 6; ++o)
      if (experts[o] / (384 / ranks) == owner) mine.emplace_back(experts[o], o);
    std::sort(mine.begin(), mine.end());
    float sum = 0.0F;
    for (const auto& [expert, ordinal] : mine) sum = sum + outputs[ordinal];
    partial[owner] = sum;
    if (!std::isfinite(sum)) *nonfinite = true;
  }
  float y = partial[0];
  for (std::uint32_t owner = 1; owner < ranks; ++owner) y = y + partial[owner];
  return y;
}

// The native order: routes sorted by (expert, ordinal), group ends from the
// header helper, the kernels' group loop and fold.
float native_model(const std::array<std::uint32_t, 6>& experts, const std::array<float, 6>& outputs,
                   std::uint32_t ranks, bool* nonfinite) {
  std::array<unsigned, 6> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return experts[a] != experts[b] ? experts[a] < experts[b] : a < b;
  });
  std::array<std::uint32_t, 6> sorted{};
  for (unsigned i = 0; i < 6; ++i) sorted[i] = experts[order[i]];
  std::array<unsigned, 4> ends{};
  cn::route_group_ends(sorted.data(), 6, ranks, ends.data());
  float y = 0.0F;
  unsigned begin = 0;
  for (std::uint32_t g = 0; g < ranks; ++g) {
    float sum = 0.0F;
    for (unsigned i = begin; i < ends[g]; ++i) sum = sum + outputs[order[i]];
    begin = ends[g];
    if (!std::isfinite(sum)) *nonfinite = true;
    y = g == 0 ? sum : y + sum;
  }
  return y;
}

void test_group_sums() {
  std::mt19937_64 random(0x4c0157);
  std::uniform_real_distribution<float> value(-4.0F, 4.0F);
  const float big = std::numeric_limits<float>::max() / 2;
  for (int trial = 0; trial < 200000; ++trial) {
    std::array<std::uint32_t, 6> experts{};
    for (unsigned o = 0; o < 6;) {
      // Bias towards group edges (95/96, 191/192, 287/288) and clusters.
      const auto pick = static_cast<std::uint32_t>(trial % 3 == 0 ? (random() % 8) * 48 + random() % 2 * 47
                                                                 : random() % 384);
      if (std::find(experts.begin(), experts.begin() + o, pick) != experts.begin() + o) continue;
      experts[o++] = pick;
    }
    std::array<float, 6> outputs{};
    for (auto& out : outputs) out = trial % 5 == 0 ? value(random) * 1e-38F : value(random) * 1e3F;
    if (trial % 97 == 0) outputs[random() % 6] = big;  // overflow inside a group or only in the fold
    if (trial % 101 == 0) outputs[random() % 6] = std::numeric_limits<float>::quiet_NaN();
    for (const std::uint32_t ranks : {2U, 4U}) {
      bool owner_bad = false, native_bad = false;
      const float expected = owner_model(experts, outputs, ranks, &owner_bad);
      const float actual = native_model(experts, outputs, ranks, &native_bad);
      if (std::memcmp(&expected, &actual, 4) != 0 || owner_bad != native_bad) {
        expect(false, ranks == 2 ? "world 2 group sums == EP2 owners" : "world 4 group sums == EP4 owners");
        return;
      }
    }
  }
  // An overflow created only by the final combine passes the finite check (as today).
  const std::array<std::uint32_t, 6> experts{0, 100, 200, 300, 1, 101};
  const std::array<float, 6> outputs{big, big, big, big, 0.0F, 0.0F};
  bool bad = false;
  const float y = native_model(experts, outputs, 4, &bad);
  expect(!bad && std::isinf(y), "fold-only overflow is accepted (the per-group checks pass)");
}

}  // namespace

int main() {
  test_world2_is_colsplit2();
  test_colsplit4_plan_numbers();
  test_pieces<2>();
  test_pieces<4>();
  test_literal_cut<2>();
  test_literal_cut<4>();
  test_group_sums();
  if (failures != 0) {
    std::fprintf(stderr, "v41_nvfp4_colsplit_layout_test: %d failures\n", failures);
    return 1;
  }
  std::printf("v41_nvfp4_colsplit_layout_test: PASS\n");
  return 0;
}

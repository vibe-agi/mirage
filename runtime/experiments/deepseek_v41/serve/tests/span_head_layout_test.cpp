// Host test of the span LM head's staging geometry (span_head_layout.hpp) at
// world N in {1, 2, 4}: the [world][rows][vocab / world + 1] gather staging,
// the per-rank valid_rows word (row 0's extra float), the assembled logits
// columns [rank * vocab / world, +vocab / world), usable rows = min over every
// rank, and the construction-time byte budget (Rule H). World 2 must keep the
// TP2 constants (stride 64,641, 8,355,904 device bytes, 8 pinned bytes). The
// gather and the 2-D assembly copies are simulated on the host exactly as
// SpanHeadStage::run issues them (rank-ordered in-place all-gather).
#include "span_head_layout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace sv = mirage::experiments::deepseek_v41::serve;

namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
template <typename F>
bool throws(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

float logit(std::size_t row, std::size_t column) {
  return static_cast<float>(row * 1000003 + column % 9973) * 0.5F;
}

// One span head over `world` simulated ranks: each writes its vocab slice of
// every row and its valid word into its own staging chunk; the in-place
// all-gather copies chunk r to every rank; each rank assembles the full
// logits with the per-source 2-D copies and reads the world valid words.
void simulate(std::uint32_t world, std::size_t rows, const std::vector<std::uint32_t>& valid) {
  const sv::SpanHeadLayout layout(world);
  const auto name = "world " + std::to_string(world) + " rows " + std::to_string(rows);
  std::vector<std::vector<float>> staging(world, std::vector<float>(layout.staging_floats(), -1.0F));
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    auto* own = staging[rank].data() + layout.chunk_offset(rank, rows);
    for (std::size_t j = 0; j < rows; ++j)
      for (std::size_t v = 0; v < layout.local_vocab(); ++v)
        own[j * layout.stride() + v] = logit(j, layout.logits_column(rank) + v);
    const std::uint32_t word = valid[rank];
    std::memcpy(staging[rank].data() + layout.valid_word(rank, rows), &word, sizeof(word));
  }
  // In-place rank-ordered all-gather of chunk_floats(rows) per rank.
  const auto chunk = layout.chunk_floats(rows);
  for (std::uint32_t source = 0; source < world; ++source)
    for (std::uint32_t target = 0; target < world; ++target)
      if (target != source)
        std::copy_n(staging[source].data() + source * chunk, chunk, staging[target].data() + source * chunk);
  for (std::uint32_t rank = 0; rank < world; ++rank) {
    std::vector<float> logits(rows * sv::SpanHeadLayout::vocab, -2.0F);
    std::vector<std::uint32_t> words(world);
    for (std::uint32_t source = 0; source < world; ++source) {
      for (std::size_t j = 0; j < rows; ++j)
        std::copy_n(staging[rank].data() + layout.chunk_offset(source, rows) + j * layout.stride(),
                    layout.local_vocab(), logits.data() + j * sv::SpanHeadLayout::vocab + layout.logits_column(source));
      std::memcpy(&words[source], staging[rank].data() + layout.valid_word(source, rows), sizeof(std::uint32_t));
    }
    bool exact = true;
    for (std::size_t j = 0; j < rows && exact; ++j)
      for (std::size_t v = 0; v < sv::SpanHeadLayout::vocab; ++v)
        if (logits[j * sv::SpanHeadLayout::vocab + v] != logit(j, v)) {
          exact = false;
          break;
        }
    expect(exact, name + " rank " + std::to_string(rank) + ": assembled logits differ");
    const auto want = *std::min_element(valid.begin(), valid.end());
    if (want == 0 || want > rows)
      expect(throws([&] { static_cast<void>(sv::span_usable_rows(words, rows)); }),
             name + ": an invalid or out-of-range valid word was accepted");
    else
      expect(sv::span_usable_rows(words, rows) == want, name + " rank " + std::to_string(rank) + ": usable rows");
  }
}

void test_world2_constants() {
  const sv::SpanHeadLayout layout(2);
  expect(layout.local_vocab() == 64640 && layout.stride() == 64641, "world 2: vocab half and stride");
  constexpr std::size_t R = sv::SpanHeadLayout::max_rows;  // 8 at the TP2 ledger, 16 since D2
  expect(layout.staging_floats() == 2 * R * 64641, "world 2: staging [2][max_rows][64641]");
  expect(layout.device_bytes() == R * 5120 * 2 + 2 * R * 64641 * 4 + R * 129280 * 4,
         "world 2: span head device bytes (the TP2 ledger's 8,355,904 at 8 rows)");
  expect(layout.pinned_bytes() == 8, "world 2: pinned valid words");
  expect(layout.chunk_offset(1, 5) == 5 * 64641 && layout.valid_word(1, 5) == 5 * 64641 + 64640,
         "world 2: rank 1's chunk and valid word");
  expect(layout.logits_column(1) == 64640, "world 2: rank 1's logits column");
}

void test_world4_constants() {
  const sv::SpanHeadLayout layout(4);
  expect(layout.local_vocab() == 32320 && layout.stride() == 32321, "world 4: vocab quarter and stride");
  constexpr std::size_t R = sv::SpanHeadLayout::max_rows;
  expect(layout.staging_floats() == 4 * R * 32321, "world 4: staging [4][max_rows][32321]");
  expect(layout.device_bytes() == R * 5120 * 2 + 4 * R * 32321 * 4 + R * 129280 * 4, "world 4: device bytes");
  expect(layout.pinned_bytes() == 16, "world 4: pinned valid words");
  for (std::uint32_t rank = 0; rank < 4; ++rank) {
    expect(layout.logits_column(rank) == rank * 32320, "world 4: logits column of rank " + std::to_string(rank));
    expect(layout.chunk_offset(rank, 6) == rank * 6 * 32321 && layout.valid_word(rank, 6) == rank * 6 * 32321 + 32320,
           "world 4: chunk of rank " + std::to_string(rank));
  }
}

void test_refusals() {
  expect(throws([] { sv::SpanHeadLayout bad(0); }), "world 0 refused");
  expect(throws([] { sv::SpanHeadLayout bad(3); }), "a world that does not divide the vocabulary refused");
  const sv::SpanHeadLayout layout(4);
  expect(throws([&] { static_cast<void>(layout.chunk_offset(4, 1)); }), "rank outside the world refused");
  expect(throws([&] { static_cast<void>(layout.chunk_offset(0, sv::SpanHeadLayout::max_rows + 1)); }),
         "rows above max_rows refused");
  expect(throws([&] { static_cast<void>(layout.chunk_offset(0, 0)); }), "zero rows refused");
  const std::vector<std::uint32_t> words{3, 3, 3};
  expect(throws([&] { static_cast<void>(sv::span_usable_rows(words, 2)); }), "valid rows above the span refused");
}

}  // namespace

int main() {
  test_world2_constants();
  test_world4_constants();
  test_refusals();
  for (const std::uint32_t world : {1U, 2U, 4U})
    for (const std::size_t rows : {std::size_t{1}, std::size_t{2}, std::size_t{6}, std::size_t{8},
                                   sv::SpanHeadLayout::max_rows}) {
      std::vector<std::uint32_t> valid(world, static_cast<std::uint32_t>(rows));
      simulate(world, rows, valid);
      // Each rank in turn reports fewer valid rows; the minimum wins everywhere.
      for (std::uint32_t low = 0; low < world && rows > 1; ++low) {
        auto fewer = valid;
        fewer[low] = static_cast<std::uint32_t>(rows - 1);
        simulate(world, rows, fewer);
      }
      // A rank's finite guard cleared its word: no row is usable on any rank.
      for (std::uint32_t bad = 0; bad < world; ++bad) {
        auto cleared = valid;
        cleared[bad] = 0;
        simulate(world, rows, cleared);
      }
    }
  if (failures) {
    std::fprintf(stderr, "mirage_deepseek_v41_span_head_layout_test: %d failures\n", failures);
    return 1;
  }
  std::printf("mirage_deepseek_v41_span_head_layout_test: PASS\n");
  return 0;
}

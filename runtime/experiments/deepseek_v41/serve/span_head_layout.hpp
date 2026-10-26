// Staging geometry of the span LM head (span_head.hpp) at TP world N: rank r
// computes the logits of its vocab slice [r * vocab / N, +vocab / N) for every
// span row into its own chunk of the gather staging [N][rows][vocab / N + 1];
// the extra float of row 0 carries the rank's valid_rows (integer bits). ONE
// rank-ordered in-place all-gather (rank r's chunk at staging + r * chunk) gives
// every rank all N chunks; the logits [rows][vocab] are assembled from them and
// usable_rows = min over the N valid words. Everything is sized here from the
// declared maxima (max_rows) and the world, at construction (Rule H). World 2
// is the TP2 layout ([2][rows][64641], 8,355,904 device bytes). Pure host code.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace mirage::experiments::deepseek_v41::serve {

class SpanHeadLayout final {
 public:
  // D2: = the serve's verify span rows (prefill_bindings.cpp static_asserts the match).
  static constexpr std::size_t max_rows = 16;
  static constexpr std::size_t hidden = 5120;
  static constexpr std::size_t vocab = 129280;

  explicit SpanHeadLayout(std::uint32_t world) : world_(world) {
    if (world_ == 0 || vocab % world_ != 0) throw std::invalid_argument("V4.1 span head world differs");
  }
  [[nodiscard]] std::uint32_t world() const noexcept { return world_; }
  [[nodiscard]] std::size_t local_vocab() const noexcept { return vocab / world_; }
  // Floats from one staged row to the next (the slice plus the valid word).
  [[nodiscard]] std::size_t stride() const noexcept { return local_vocab() + 1; }
  // One rank's chunk of a span of `rows` rows (floats; also the gather's per-rank part).
  [[nodiscard]] std::size_t chunk_floats(std::size_t rows) const {
    require_rows(rows);
    return rows * stride();
  }
  [[nodiscard]] std::size_t chunk_offset(std::uint32_t rank, std::size_t rows) const {
    if (rank >= world_) throw std::invalid_argument("V4.1 span head rank outside the world");
    return rank * chunk_floats(rows);
  }
  // Rank r's valid_rows word: the extra float of its chunk's row 0.
  [[nodiscard]] std::size_t valid_word(std::uint32_t rank, std::size_t rows) const {
    return chunk_offset(rank, rows) + local_vocab();
  }
  // First logits column of rank r's slice in the assembled [rows][vocab].
  [[nodiscard]] std::size_t logits_column(std::uint32_t rank) const {
    if (rank >= world_) throw std::invalid_argument("V4.1 span head rank outside the world");
    return rank * local_vocab();
  }
  [[nodiscard]] std::size_t staging_floats() const noexcept { return world_ * max_rows * stride(); }
  // Final rows bf16 [8][5120] + staging + logits fp32 [8][129280].
  [[nodiscard]] std::size_t device_bytes() const noexcept {
    return max_rows * hidden * 2 + staging_floats() * sizeof(float) + max_rows * vocab * sizeof(float);
  }
  // The world valid words read back after the gather.
  [[nodiscard]] std::size_t pinned_bytes() const noexcept { return world_ * sizeof(std::uint32_t); }

 private:
  static void require_rows(std::size_t rows) {
    if (rows == 0 || rows > max_rows) throw std::invalid_argument("V4.1 span head rows differ");
  }
  std::uint32_t world_;
};

// usable_rows = min over every rank's valid word; 0 (a rank's finite guard
// cleared its word) or more than the span's rows fails closed.
[[nodiscard]] inline std::size_t span_usable_rows(std::span<const std::uint32_t> words, std::size_t rows) {
  if (words.empty()) throw std::invalid_argument("V4.1 span head has no valid words");
  const auto usable = static_cast<std::size_t>(*std::min_element(words.begin(), words.end()));
  if (usable == 0 || usable > rows) throw std::runtime_error("V4.1 span head: the ranks' valid rows differ");
  return usable;
}

}  // namespace mirage::experiments::deepseek_v41::serve

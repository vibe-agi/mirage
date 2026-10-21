#pragma once
// DeepSeek-V4.1 routed experts in the official MXFP4 format
// (fp4-e2m1-ue8m0-group32-v1, the deepseek_v41.fp4_routed_expert.v1 block),
// TP4 column split "colsplit4": the served TP4 expert layout
// (docs/plans/deepseek-v41-tp4-dspark.md §3.1). Mirrored by M2 in
// src/mirage/adapters/deepseek_v41_nvfp4_colsplit.py (COLSPLIT4_MXFP4).
//
// The full 1017 block: w1 weight [2304][2560] (FP4 E2M1 pairs, low nibble =
// even k), w1 UE8M0 scales [2304][160], w2 weight [5120][1152], w2 scales
// [5120][72], w3 weight, w3 scales, back to back (18,800,640 B; no scalars).
// Rank r's block holds its output rows of every tensor in the same order and
// format: W1/W3 rows [0, 640), [640, 1280), [1280, 1792), [1792, 2304) for
// r = 0..3 (whole 128-row tiles 5/5/4/4, so the prefill GEMM's 64-column up
// tiles and 128-column down tiles never straddle ranks) and W2 rows
// [1280 r, +1280). Weights and scales are row-major, so each part is one
// contiguous byte range of the full tensor (a piece copy, no requantization);
// a rank's tensors are packed back to back, so offsets depend on the rank,
// and the slot is uniform: the largest payload rounded up to 4 KiB. Per output
// column the arithmetic (zero-accumulator QMMA per 32-wide K block,
// t = sa * C, acc = FFMA(sb, t, acc) in K order) depends only on that
// column's weights and scales, so it is the full block's.
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4 {

inline constexpr const char kernel_id[] = "deepseek_v41.fp4_routed_expert.colsplit4.v1";
inline constexpr const char layout_id[] = "mirage.mxfp4.sm121.colsplit4.v1";
inline constexpr const char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
inline constexpr const char full_kernel_id[] = "deepseek_v41.fp4_routed_expert.v1";
inline constexpr std::uint32_t ranks = 4;
inline constexpr std::uint32_t group_experts = 96;
inline constexpr std::size_t hidden = 5120;
inline constexpr std::size_t intermediate = 2304;
inline constexpr std::size_t full_block_bytes = 18'800'640;
inline constexpr std::size_t alignment = 4096;
inline constexpr std::size_t slot_bytes = 5'050'368;  // 1233 * 4096; payload 5,048,320 (ranks 0/1)
inline constexpr std::size_t down_rows = 1280;

// Views in block order: 0 w1 weight, 1 w1 scale, 2 w2 weight, 3 w2 scale,
// 4 w3 weight, 5 w3 scale. projection p = view / 2 (0 w1, 1 w2, 2 w3).
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t view_k(std::size_t view) noexcept {
  return view / 2 == 1 ? intermediate : hidden;
}
constexpr MIRAGE_V41_COLSPLIT_HD bool view_scale(std::size_t view) noexcept { return view % 2 == 1; }
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t row_bytes(std::size_t view) noexcept {
  return view_scale(view) ? view_k(view) / 32 : view_k(view) / 2;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t full_rows(std::size_t projection) noexcept {
  return projection == 1 ? hidden : intermediate;
}
// First output row and row count of projection p on rank r (device-safe).
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t row_first(std::size_t projection, std::uint32_t r) noexcept {
  return projection == 1 ? down_rows * r : colsplit_n::up_begin(4, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t row_count(std::size_t projection, std::uint32_t r) noexcept {
  return projection == 1 ? down_rows : colsplit_n::up_rows(4, r);
}
// (first output row, rows) of projection p on rank r (host).
constexpr std::pair<std::size_t, std::size_t> rows(std::size_t projection, std::uint32_t r) noexcept {
  return {row_first(projection, r), row_count(projection, r)};
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t full_view_bytes(std::size_t view) noexcept {
  return full_rows(view / 2) * row_bytes(view);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t full_offset(std::size_t view) noexcept {
  std::size_t offset = 0;
  for (std::size_t v = 0; v < view; ++v) offset += full_view_bytes(v);
  return offset;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t view_bytes(std::size_t view, std::uint32_t r) noexcept {
  return row_count(view / 2, r) * row_bytes(view);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t view_offset(std::size_t view, std::uint32_t r) noexcept {
  std::size_t offset = 0;
  for (std::size_t v = 0; v < view; ++v) offset += view_bytes(v, r);
  return offset;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t payload_bytes(std::uint32_t r) noexcept { return view_offset(6, r); }

// View v of rank r cut from a full block.
constexpr colsplit::Piece piece(std::size_t view, std::uint32_t r) noexcept {
  return {full_offset(view) + row_first(view / 2, r) * row_bytes(view), view_offset(view, r), view_bytes(view, r)};
}
inline std::vector<unsigned char> cut(const unsigned char* full_block, std::uint32_t r) {
  std::vector<unsigned char> block(slot_bytes, 0);
  for (std::size_t v = 0; v < 6; ++v) {
    const auto p = piece(v, r);
    for (std::size_t i = 0; i < p.bytes; ++i) block[p.destination + i] = full_block[p.source + i];
  }
  return block;
}

static_assert(full_offset(1) == 5'898'240 && full_offset(2) == 6'266'880 && full_offset(3) == 12'165'120 &&
              full_offset(4) == 12'533'760 && full_offset(5) == 18'432'000 && full_offset(6) == full_block_bytes);
static_assert(view_offset(5, 0) == 4'945'920 && view_offset(5, 2) == 4'270'080 &&
              payload_bytes(0) == 5'048'320 && payload_bytes(2) == 4'352'000);
static_assert((payload_bytes(0) + alignment - 1) / alignment * alignment == slot_bytes);

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4

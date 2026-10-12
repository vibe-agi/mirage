#pragma once
// DeepSeek-V4.1 NVFP4 routed experts, TP2 column split ("colsplit2"): the
// layout contract shared by the colsplit expert package, its kernels, the
// plugin and the serve path (docs/superpowers/plans/2026-10-12-v41-expert-column-split.md).
//
// Rank r's block holds rank r's half of one expert, in the full NVFP4
// layout's format with N halved: W1/W3 output rows [1152 r, +1152) of
// [2304, 5120] and W2 output rows [2560 r, +2560) of [5120, 2304]. Each half
// is a contiguous sub-range of the full block's tensors (whole 128-row tiles
// of the block-scale swizzle), so every output column keeps its position
// inside its 128-column tile and runs exactly the arithmetic it runs in the
// full block. Host and device code use only the constants; the constexpr
// functions are for host code (package build checks, tests).
#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v41_ffn::colsplit {

inline constexpr char kernel_id[] = "deepseek_v41.nvfp4_routed_expert.colsplit2.v1";
inline constexpr char layout_id[] = "mirage.nvfp4.cutlass.sm121.colsplit2.v1";

inline constexpr std::uint32_t ranks = 2;
inline constexpr std::uint32_t experts = 384;
// Routed sums keep today's EP2 order: A over experts < 192 (rank 0's former
// subset), B over the rest; the routed output is __fadd_rn(A, B).
inline constexpr std::uint32_t split_expert = 192;
inline constexpr std::size_t hidden = 5120;
inline constexpr std::size_t intermediate = 2304;
inline constexpr std::size_t up_rows = intermediate / ranks;  // 1152: W1/W3 rows per rank
inline constexpr std::size_t down_rows = hidden / ranks;      // 2560: W2 rows per rank

// One projection half: weight [N_h, K/2] at +0, the block scale (same
// swizzle, N_h rows) after it, then weight_scale_2 and input_scale (FP32).
inline constexpr std::size_t weight_bytes = 2'949'120;  // 1152 * 5120 / 2 == 2560 * 2304 / 2
inline constexpr std::size_t scale_bytes = 368'640;     // 9 tiles * 40,960 == 20 tiles * 18,432
inline constexpr std::size_t scale_offset = weight_bytes;
inline constexpr std::size_t weight_scale_2_offset = weight_bytes + scale_bytes;  // 3,317,760
inline constexpr std::size_t input_scale_offset = weight_scale_2_offset + 4;      // 3,317,764
inline constexpr std::size_t projection_span = input_scale_offset + 4;            // 3,317,768
// Projections in block order w1, w2, w3 (the full layout's order).
inline constexpr std::size_t w1_offset = 0;
inline constexpr std::size_t w2_offset = projection_span;      // 3,317,768 (8 mod 16, as today)
inline constexpr std::size_t w3_offset = 2 * projection_span;  // 6,635,536
inline constexpr std::size_t payload_bytes = 3 * projection_span;  // 9,953,304
inline constexpr std::size_t alignment = 4096;
inline constexpr std::size_t slot_bytes =
    (payload_bytes + alignment - 1) / alignment * alignment;  // 9,957,376

constexpr std::size_t projection_offset(std::size_t projection) noexcept {
  return projection * projection_span;
}
constexpr std::size_t projection_rows(std::size_t projection) noexcept {
  return projection == 1 ? down_rows : up_rows;
}
constexpr std::size_t projection_k(std::size_t projection) noexcept {
  return projection == 1 ? intermediate : hidden;
}

// The full EP2 block this half is cut from.
namespace full {
inline constexpr std::size_t projection_span = 6'635'528;
inline constexpr std::size_t weight_bytes = 5'898'240;
inline constexpr std::size_t scale_offset = 5'898'240;
inline constexpr std::size_t scale_bytes = 737'280;
inline constexpr std::size_t scalars_offset = 6'635'520;  // weight_scale_2, input_scale
inline constexpr std::size_t slot_bytes = 19'910'656;
}  // namespace full

// Byte ranges of rank r's half inside a full block (source) and in the
// colsplit block (destination). Copying the three pieces of each projection
// (and zero padding to slot_bytes) turns a full block into rank r's block.
struct Piece final {
  std::size_t source{}, destination{}, bytes{};
};
constexpr Piece weight_piece(std::size_t projection, std::uint32_t rank) noexcept {
  return {projection * full::projection_span + rank * weight_bytes,
          projection_offset(projection), weight_bytes};
}
constexpr Piece scale_piece(std::size_t projection, std::uint32_t rank) noexcept {
  return {projection * full::projection_span + full::scale_offset + rank * scale_bytes,
          projection_offset(projection) + scale_offset, scale_bytes};
}
constexpr Piece scalars_piece(std::size_t projection) noexcept {
  return {projection * full::projection_span + full::scalars_offset,
          projection_offset(projection) + weight_scale_2_offset, 8};
}

static_assert(up_rows % 128 == 0 && down_rows % 128 == 0,
              "column halves must be whole 128-row tiles");
static_assert(weight_bytes == up_rows * hidden / 2 && weight_bytes == down_rows * intermediate / 2);
static_assert(scale_bytes == up_rows / 128 * (hidden / 64) * 512 &&
              scale_bytes == down_rows / 128 * (intermediate / 64) * 512);
static_assert(2 * weight_bytes == full::weight_bytes && 2 * scale_bytes == full::scale_bytes);
static_assert(projection_span == 3'317'768 && payload_bytes == 9'953'304 &&
              slot_bytes == 9'957'376);
// Every view keeps its full-layout alignment mod 16 (the kernels' copy widths).
static_assert(w2_offset % 16 == full::projection_span % 16 &&
              w3_offset % 16 == (2 * full::projection_span) % 16 &&
              scale_offset % 16 == full::scale_offset % 16);

}  // namespace mirage::backends::deepseek_v41_ffn::colsplit

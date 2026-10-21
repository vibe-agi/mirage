#pragma once
// DeepSeek-V4.1 NVFP4 routed experts, tensor-parallel column split: the
// layout contracts shared by the colsplit Expert packages, their kernels, the
// plugin and the serve path.
//   - colsplit2 (namespace colsplit, TP2, deployed):
//     docs/superpowers/plans/2026-10-12-v41-expert-column-split.md;
//   - colsplit4 (namespace colsplit4, TP4): docs/plans/deepseek-v41-tp4-dspark.md §3.1;
//   - colsplit_n: the world-generic geometry (RANKS in {2, 4}) the kernels
//     use; at world 2 it is exactly colsplit2 (static_asserts below).
//
// Rank r's block holds rank r's rows of one expert, in the full NVFP4
// layout's format with N = the rank's rows: W1/W3 output rows (world 2:
// [1152 r, +1152); world 4: tiles 5/5/4/4, rows [0, 640), [640, 1280),
// [1280, 1792), [1792, 2304)) of [2304, 5120] and W2 output rows
// [5120 r / RANKS, +5120 / RANKS) of [5120, 2304]. Each part is a contiguous
// sub-range of the full block's tensors (whole 128-row tiles of the
// block-scale swizzle), so every output column keeps its position inside its
// 128-column tile and runs exactly the arithmetic it runs in the full block.
// Host and device code use only the constants and constexpr functions.
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define MIRAGE_V41_COLSPLIT_HD __host__ __device__
#else
#define MIRAGE_V41_COLSPLIT_HD
#endif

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

// ---- World-generic column split (RANKS in {2, 4}) ---------------------------
// Rank r of a RANKS-way split. W1/W3 rows are whole 128-row tiles (18 tiles:
// 9/9 at world 2, 5/5/4/4 at world 4), W2 rows 40 / RANKS tiles. Per
// projection the rank's part is the full layout's format with N = its rows:
// weight [N, K/2] at +0, the block scale (N / 128 tiles of (K/64) * 512 B)
// after it, then weight_scale_2 and input_scale (FP32); projections w1, w2,
// w3 back to back. The slot is uniform across ranks: the largest rank payload
// rounded up to 4 KiB. Routed sums: group g holds the routes with expert id in
// [g * 384 / RANKS, (g + 1) * 384 / RANKS) (the official EP-RANKS owners'
// subsets); each group is the sequential __fadd_rn sum from +0 in ascending
// (expert id, ordinal) order, the output fl(..fl(G_0 + G_1) .. + G_{RANKS-1})
// (world 2: today's A + B).
namespace mirage::backends::deepseek_v41_ffn::colsplit_n {

using Piece = colsplit::Piece;
inline constexpr std::size_t hidden = 5120;
inline constexpr std::size_t intermediate = 2304;
inline constexpr std::uint32_t experts = 384;
inline constexpr std::size_t tile_rows = 128;
inline constexpr std::size_t alignment = 4096;
inline constexpr std::uint32_t max_ranks = 4;

constexpr MIRAGE_V41_COLSPLIT_HD bool valid_world(std::uint32_t ranks) noexcept {
  return ranks == 2 || ranks == 4;
}
// W1/W3 tiles of rank r: 9 r (+9) at world 2; 5 r (+5) for r < 2, else
// 10 + 4 (r - 2) (+4) at world 4.
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t up_tile_begin(std::uint32_t ranks, std::uint32_t r) noexcept {
  return ranks == 2 ? 9 * std::size_t{r} : r < 2 ? 5 * std::size_t{r} : 10 + 4 * std::size_t{r - 2};
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t up_tiles(std::uint32_t ranks, std::uint32_t r) noexcept {
  return ranks == 2 ? 9 : r < 2 ? 5 : 4;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t up_begin(std::uint32_t ranks, std::uint32_t r) noexcept {
  return up_tile_begin(ranks, r) * tile_rows;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t up_rows(std::uint32_t ranks, std::uint32_t r) noexcept {
  return up_tiles(ranks, r) * tile_rows;
}
// The widest rank's W1/W3 rows: the per-route stride of the rank-major SwiGLU
// staging [rank][route][up_stride] that the activation all-gather completes.
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t up_stride(std::uint32_t ranks) noexcept {
  return up_rows(ranks, 0);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t down_rows(std::uint32_t ranks) noexcept {
  return hidden / ranks;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t down_begin(std::uint32_t ranks, std::uint32_t r) noexcept {
  return down_rows(ranks) * r;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::uint32_t group_experts(std::uint32_t ranks) noexcept {
  return experts / ranks;
}
// The rank whose W1/W3 rows hold intermediate column i (0 <= i < 2304).
constexpr MIRAGE_V41_COLSPLIT_HD std::uint32_t up_rank_of(std::uint32_t ranks, std::size_t i) noexcept {
  std::uint32_t r = 0;
  while (r + 1 < ranks && i >= up_begin(ranks, r + 1)) ++r;
  return r;
}

constexpr MIRAGE_V41_COLSPLIT_HD std::size_t projection_k(std::size_t projection) noexcept {
  return projection == 1 ? intermediate : hidden;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t projection_rows(std::size_t projection, std::uint32_t ranks,
                                                             std::uint32_t r) noexcept {
  return projection == 1 ? down_rows(ranks) : up_rows(ranks, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t first_row(std::size_t projection, std::uint32_t ranks,
                                                       std::uint32_t r) noexcept {
  return projection == 1 ? down_begin(ranks, r) : up_begin(ranks, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t weight_bytes(std::size_t projection, std::uint32_t ranks,
                                                          std::uint32_t r) noexcept {
  return projection_rows(projection, ranks, r) * projection_k(projection) / 2;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t scale_bytes(std::size_t projection, std::uint32_t ranks,
                                                         std::uint32_t r) noexcept {
  return projection_rows(projection, ranks, r) / tile_rows * (projection_k(projection) / 64) * 512;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t projection_span(std::size_t projection, std::uint32_t ranks,
                                                             std::uint32_t r) noexcept {
  return weight_bytes(projection, ranks, r) + scale_bytes(projection, ranks, r) + 8;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t projection_offset(std::size_t projection, std::uint32_t ranks,
                                                               std::uint32_t r) noexcept {
  std::size_t offset = 0;
  for (std::size_t p = 0; p < projection; ++p) offset += projection_span(p, ranks, r);
  return offset;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t scale_offset(std::size_t projection, std::uint32_t ranks,
                                                          std::uint32_t r) noexcept {
  return projection_offset(projection, ranks, r) + weight_bytes(projection, ranks, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t weight_scale_2_offset(std::size_t projection, std::uint32_t ranks,
                                                                   std::uint32_t r) noexcept {
  return scale_offset(projection, ranks, r) + scale_bytes(projection, ranks, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t input_scale_offset(std::size_t projection, std::uint32_t ranks,
                                                                std::uint32_t r) noexcept {
  return weight_scale_2_offset(projection, ranks, r) + 4;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t payload_bytes(std::uint32_t ranks, std::uint32_t r) noexcept {
  return projection_offset(3, ranks, r);
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t slot_bytes(std::uint32_t ranks) noexcept {
  std::size_t largest = 0;
  for (std::uint32_t r = 0; r < ranks; ++r)
    largest = payload_bytes(ranks, r) > largest ? payload_bytes(ranks, r) : largest;
  return (largest + alignment - 1) / alignment * alignment;
}

// Byte ranges of rank r's part inside a full block (source) and in its block
// (destination): weight rows and whole scale tiles, plus the copied scalars.
constexpr Piece weight_piece(std::size_t projection, std::uint32_t ranks, std::uint32_t r) noexcept {
  return {projection * colsplit::full::projection_span +
              first_row(projection, ranks, r) * projection_k(projection) / 2,
          projection_offset(projection, ranks, r), weight_bytes(projection, ranks, r)};
}
constexpr Piece scale_piece(std::size_t projection, std::uint32_t ranks, std::uint32_t r) noexcept {
  return {projection * colsplit::full::projection_span + colsplit::full::scale_offset +
              first_row(projection, ranks, r) / tile_rows * (projection_k(projection) / 64) * 512,
          scale_offset(projection, ranks, r), scale_bytes(projection, ranks, r)};
}
constexpr Piece scalars_piece(std::size_t projection, std::uint32_t ranks, std::uint32_t r) noexcept {
  return {projection * colsplit::full::projection_span + colsplit::full::scalars_offset,
          weight_scale_2_offset(projection, ranks, r), 8};
}
// Rank r's block cut from one full block (host reference; the package
// compiler emits the same bytes): the nine pieces, zero padding to the slot.
inline std::vector<unsigned char> cut(const unsigned char* full_block, std::uint32_t ranks, std::uint32_t r) {
  std::vector<unsigned char> block(slot_bytes(ranks), 0);
  for (std::size_t p = 0; p < 3; ++p)
    for (const Piece piece : {weight_piece(p, ranks, r), scale_piece(p, ranks, r), scalars_piece(p, ranks, r)})
      for (std::size_t i = 0; i < piece.bytes; ++i) block[piece.destination + i] = full_block[piece.source + i];
  return block;
}

// Routes sorted by (expert id, ordinal): ends[g] = the routes with expert id
// below (g + 1) * 384 / RANKS, so group g is [ends[g - 1], ends[g]) (g < RANKS).
template <class Id>
constexpr MIRAGE_V41_COLSPLIT_HD void route_group_ends(const Id* sorted_experts, unsigned count,
                                                       std::uint32_t ranks, unsigned* ends) noexcept {
  for (std::uint32_t g = 0; g < ranks; ++g) {
    unsigned end = 0;
    while (end < count && static_cast<std::uint32_t>(sorted_experts[end]) < (g + 1) * group_experts(ranks)) ++end;
    ends[g] = end;
  }
}

// Decode collectives, FP32 words per rank. Activations: `rows` BF16 rows of
// up_stride (the six routes, plus the shared Expert's SwiGLU part as a
// seventh row when it is fused in). Outputs: the routed FP32 columns, plus the
// shared Expert's BF16 columns when fused.
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t activation_words(std::uint32_t ranks, unsigned rows) noexcept {
  return rows * up_stride(ranks) / 2;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t output_words(std::uint32_t ranks, bool shared) noexcept {
  return down_rows(ranks) + (shared ? down_rows(ranks) / 2 : 0);
}
// Shared Expert column split (FP8, 32-row weight blocks): W1/W3 output rows
// [shared_up_rows r, +shared_up_rows), W2 output rows [down_rows r, +down_rows).
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t shared_up_rows(std::uint32_t ranks) noexcept {
  return intermediate / ranks;
}
constexpr MIRAGE_V41_COLSPLIT_HD std::size_t shared_down_rows(std::uint32_t ranks) noexcept {
  return hidden / ranks;
}

// World 2 is colsplit2, byte for byte.
static_assert(up_rows(2, 0) == colsplit::up_rows && up_rows(2, 1) == colsplit::up_rows &&
              down_rows(2) == colsplit::down_rows && group_experts(2) == colsplit::split_expert);
static_assert(projection_offset(1, 2, 1) == colsplit::w2_offset &&
              projection_offset(2, 2, 0) == colsplit::w3_offset && scale_offset(0, 2, 0) == colsplit::scale_offset &&
              weight_scale_2_offset(1, 2, 1) == colsplit::w2_offset + colsplit::weight_scale_2_offset &&
              payload_bytes(2, 1) == colsplit::payload_bytes && slot_bytes(2) == colsplit::slot_bytes);
static_assert(weight_piece(1, 2, 1).source == colsplit::weight_piece(1, 1).source &&
              scale_piece(2, 2, 1).source == colsplit::scale_piece(2, 1).source);
static_assert(shared_up_rows(4) % 32 == 0 && shared_down_rows(4) % 32 == 0,
              "shared split: whole 32-row FP8 blocks");

}  // namespace mirage::backends::deepseek_v41_ffn::colsplit_n

// ---- colsplit4 (TP4, docs/plans/deepseek-v41-tp4-dspark.md §3.1) ------------
// The package / plugin identity and the plan numbers of colsplit_n at world 4.
// Keep in sync with src/mirage/adapters/deepseek_v41_nvfp4_colsplit.py (M2).
namespace mirage::backends::deepseek_v41_ffn::colsplit4 {

// (`const char`: tests/test_deepseek_v41_nvfp4_colsplit.py reads the colsplit2
// `inline constexpr char` ids from this whole header.)
inline constexpr const char kernel_id[] = "deepseek_v41.nvfp4_routed_expert.colsplit4.v1";
inline constexpr const char layout_id[] = "mirage.nvfp4.cutlass.sm121.colsplit4.v1";
inline constexpr std::uint32_t ranks = 4;
inline constexpr std::uint32_t group_experts = 96;
// W1/W3 rows per rank 640/640/512/512 from 0/640/1280/1792; W2 1280 from 1280 r.
inline constexpr std::size_t up_rows_max = 640;
inline constexpr std::size_t down_rows = 1280;
// Projection spans: W1/W3 1,843,208 (ranks 0/1) or 1,474,568 (ranks 2/3), W2 1,658,888.
inline constexpr std::size_t up_span_wide = 1'843'208;
inline constexpr std::size_t up_span_narrow = 1'474'568;
inline constexpr std::size_t down_span = 1'658'888;
// Payload 5,345,304 (ranks 0/1) or 4,608,024 (ranks 2/3); uniform slot 1306 * 4096.
inline constexpr std::size_t payload_wide = 5'345'304;
inline constexpr std::size_t payload_narrow = 4'608'024;
inline constexpr std::size_t slot_bytes = 5'349'376;
inline constexpr std::size_t alignment = 4096;

namespace n = colsplit_n;
static_assert(n::up_rows(4, 0) == up_rows_max && n::up_rows(4, 1) == 640 && n::up_rows(4, 2) == 512 &&
              n::up_rows(4, 3) == 512 && n::up_begin(4, 3) == 1792 && n::down_rows(4) == down_rows &&
              n::group_experts(4) == group_experts);
static_assert(n::projection_span(0, 4, 0) == up_span_wide && n::projection_span(2, 4, 3) == up_span_narrow &&
              n::projection_span(1, 4, 2) == down_span);
static_assert(n::payload_bytes(4, 0) == payload_wide && n::payload_bytes(4, 1) == payload_wide &&
              n::payload_bytes(4, 2) == payload_narrow && n::payload_bytes(4, 3) == payload_narrow &&
              n::slot_bytes(4) == slot_bytes);
// Every view keeps its full-layout alignment mod 16 (W1/W3 0, W2 8).
static_assert(n::projection_offset(1, 4, 0) % 16 == 8 && n::projection_offset(1, 4, 2) % 16 == 8 &&
              n::projection_offset(2, 4, 0) % 16 == 0 && n::projection_offset(2, 4, 2) % 16 == 0 &&
              n::scale_offset(1, 4, 0) % 16 == 8 && n::scale_offset(0, 4, 2) % 16 == 0);

}  // namespace mirage::backends::deepseek_v41_ffn::colsplit4

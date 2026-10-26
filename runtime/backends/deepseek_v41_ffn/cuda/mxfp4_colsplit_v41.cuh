// TP4 column split (colsplit4) of the official MXFP4 routed experts plus the
// fused shared Expert, one decode token on one rank (plan
// docs/plans/deepseek-v41-tp4-dspark.md §3.1, layout mxfp4_colsplit.hpp).
//
// Arithmetic: exactly the replicated decode's (the admitted cubins' twins):
//   x8, xs   = act_quant(x) 1x32 UE8M0 (mirage_v41_act_quant = quant_hidden)
//   gate/up  = FP4 GEMV twin (cuda/fp4_gemv_m1.cu) over this rank's W1/W3 rows
//   h_route  = glue weighted SwiGLU (deepseek_v41_weighted_swiglu) of them
//   shared   = FP8 GEMV twin (fp8_gemv_m1.cu) rows [576 r, +576), glue SwiGLU
//   -- all-gather of the BF16 SwiGLU parts: staging [4][rows][640] --
//   h8, hs   = act_quant of every full 2304-element row (= quant_swiglu)
//   down     = FP4 GEMV twin over this rank's W2 rows [1280 r, +1280), BF16
//   G_g      = +0, then FADD of the BF16 down output of every route of group g
//              (experts [96 g, +96)) in ascending (expert, ordinal) order
//   y        = fl(fl(fl(G_0 + G_1) + G_2) + G_3)   (the R4 fold, local)
//   shared_y = FP8 GEMV twin rows [1280 r, +1280) of the shared row
//   -- all-gather of the output pack [4][1280 FP32 | 1280 BF16] --
// Every output column's chain depends only on its own weight row, so the
// rank's rows compute the full block's bits.
//
// Three entries share this arithmetic: the host-routed Token (up / down), the
// device-routed one-token Window (up_routed / down_routed: the production
// decode) and the multi-row Window (rows_up / rows_down, below: w <= 8 rows
// per step, their experts' blocks read once).
#pragma once

#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4 {

// One token on rank `rank`: its routes in (expert id, ordinal) order.
struct Token {
  const void* blocks[6]{};   // the rank's colsplit4 blocks (slot_bytes, 4096-aligned)
  unsigned ordinals[6]{};    // top-k slot of each route (route weight index)
  unsigned count{};
  unsigned rank{};
  unsigned group_end[4]{};   // colsplit_n::route_group_ends(..., 4, ...)
};
// The replicated shared Expert's FP8 operands (the shared node's order).
struct SharedWeights {
  const void* w1{};
  const void* w1_scale{};
  const void* w2{};
  const void* w2_scale{};
  const void* w3{};
  const void* w3_scale{};
};

// Workspace of one token (256-aligned base; disjoint per token).
inline constexpr std::size_t token_workspace_bytes = 91'136;
// The rank-major BF16 SwiGLU staging the activation all-gather completes:
// [4][rows][640], rows = 6 routes (+1 shared). In place: rank r's part
// (staging_words FP32 words) at staging + r * staging_words.
void* staging(void* token_workspace) noexcept;
std::size_t staging_words(bool shared) noexcept;
// The output pack [4][output_words] FP32 (1280 routed FP32 columns, then 640
// words of 1280 BF16 shared columns when shared), gathered in place.
float* pack(void* token_workspace) noexcept;
std::size_t output_words(bool shared) noexcept;

// Phase 1 (before the activation gather). shared may be null.
cudaError_t up(const __nv_bfloat16* hidden, const float* route_weights, const Token& token,
               const SharedWeights* shared, void* token_workspace, cudaStream_t stream) noexcept;
// Phase 2 (after it): this rank's routed fold into `routed` (FP32 [1280]:
// the caller's partial row + 1280 rank, or the pack's part when shared is
// set) and the shared Expert's BF16 columns into the pack. nonfinite (device
// int, may be null): set to 1 if some G_g is nonfinite in this rank's columns.
cudaError_t down(const Token& token, const SharedWeights* shared, void* token_workspace,
                 float* routed, int* nonfinite, cudaStream_t stream) noexcept;
// After the output gather: pack -> partial FP32 [5120] and shared BF16 [5120].
cudaError_t unpack(const float* pack, float* partial, __nv_bfloat16* shared_output,
                   cudaStream_t stream) noexcept;

// ---- Device-routed decode (prepared Window) ----------------------------------
// The same arithmetic with the route resolved on the device: every kernel that
// needs it reads the Router's six ids (INT32) and this rank's table of 384
// blocks (expert id order), orders them as the host path does and sets status
// bit 1 for an id outside [0, 384) or repeated within the token (no weights
// are touched then); the down fold sets bit 2 for a nonfinite group sum.
// Status is a device uint32, zero at step start, only ever OR-ed.
inline constexpr unsigned status_invalid_route = 1U, status_nonfinite = 2U;
struct RoutedIds {
  const std::int32_t* ids;    // device [6]
  const void* const* blocks;  // device [384]
  unsigned* status;           // device
};
// `phases` (profiling, may be null): up records after act_quant + the shared
// GEMVs, after the routed GEMVs and after the fused SwiGLU; down after
// rebuild+quant and after the down fold.
cudaError_t up_routed(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank,
                      const SharedWeights* shared, void* token_workspace, const RoutedIds& route,
                      cudaStream_t stream, cudaEvent_t* phases = nullptr) noexcept;
cudaError_t down_routed(unsigned rank, const SharedWeights* shared, void* token_workspace, float* routed,
                        const RoutedIds& route, cudaStream_t stream, cudaEvent_t* phases = nullptr) noexcept;

// ---- Multi-row device-routed decode (w rows, k routes per row) ------------------
// The same per-(row, column) chains for w <= 8 rows of one step: the DSpark
// drafter's five block rows (top-3 over 128 experts, layers 40..42) and the
// target's verify-span rows (top-6 over 384). Every row's outputs are
// bit-identical to the one-token path on that row: act_quant per row; the FP4
// and FP8 GEMV twins with row i in MMA A row i (an MMA output element depends
// only on its own A row and B column -- the fact the admitted prefill rows path
// rests on -- so each (row, column) sees the twin's products in the same k
// slots and the same kb-ordered FMA chain); weighted SwiGLU per (row, route);
// G_g FADD order ascending (expert, ordinal) per row; the R4 fold per row.
// What differs is the schedule: a one-CTA prepare kernel resolves every row's
// route and the UNION of the rows' experts (ascending id) into a device plan
// in the workspace; each expert's W1 / W3 / W2 rows are then read ONCE per
// rank for all rows routing to it (<= w k blocks per rank), and the per-row
// activations are read from pre-permuted per-row images (the twin's staged
// layout) in global memory. Fold groups are expert_count / 4 experts wide (96
// for 384 experts, 32 for 128: the official EP4 partials of each domain).
// Status bits as the one-token path: 1 = some row has an id outside
// [0, expert_count) or repeated within the row (the plan is then empty and no
// weights are touched; outputs undefined); 2 = a nonfinite group sum.
// The shared Expert is always fused: `quarter` holds THIS RANK's rows of it
// (W1 / W3 rows [shared_up_begin(low, rank), +shared_up_count(low, rank)),
// W2 rows [1280 rank, +1280) and their scales), i.e. the operands already
// offset to the rank.
//
// Shared up split (M13): the routed W1 / W3 columns are 640 / 640 / 512 / 512
// per rank (packed), so ranks 0 / 1 read 25 % more routed up bytes. The
// shared Expert is replicated (the target node holds the whole tensors), so
// its W1 / W3 rows rebalance that without a repack: ranks 0 / 1 take `low`
// rows each, ranks 2 / 3 take 1152 - low each, rank-major ([0, low),
// [low, 2 low), [2 low, 1152 + low), [1152 + low, 2304)). low = 576 is the
// even quarter (the drafter's quarter operands only allow that). Each shared
// column's chain is its own W1 / W3 row's (FP8 GEMV twin, 32-column CTAs in
// one 32-row scale group), so every split computes the same bits. Every rank
// of a step must use the same `low`: each rank tags its staging part with it
// and rows_down sets status bit 1 if any rank's tag differs (fail closed).
inline constexpr unsigned shared_up_quarter = 576;
constexpr MIRAGE_V41_COLSPLIT_HD bool shared_split_valid(unsigned low) noexcept {
  return low % 32 == 0 && low <= shared_up_quarter;
}
constexpr MIRAGE_V41_COLSPLIT_HD unsigned shared_up_count(unsigned low, unsigned rank) noexcept {
  return rank < 2 ? low : 1152 - low;
}
constexpr MIRAGE_V41_COLSPLIT_HD unsigned shared_up_begin(unsigned low, unsigned rank) noexcept {
  return rank < 2 ? low * rank : 2 * low + (rank - 2) * (1152 - low);
}
// Staging lines of the shared slot per row: 1 while every rank's shared
// columns fit one 640-column line with a spare column for the tag, else 2.
constexpr MIRAGE_V41_COLSPLIT_HD unsigned shared_lines(unsigned low) noexcept {
  return 1152 - low < 640 ? 1 : 2;
}
static_assert(shared_up_begin(576, 3) == 1728 && shared_up_begin(0, 3) == 1152 && shared_up_begin(256, 2) == 512 &&
              shared_lines(576) == 1 && shared_lines(544) == 1 && shared_lines(512) == 2);
// D2: 16 (was 8) = the serve's verify span rows; rows_layout_sound() bounds every
// w <= max_rows at compile time.
inline constexpr unsigned max_rows = 16;
struct RowsRoute {
  const std::int32_t* ids;    // device [rows][k] (top-k order)
  const void* const* blocks;  // device [expert_count]: this rank's block of every expert
  unsigned* status;           // device
  unsigned expert_count;      // 384 or 128
  unsigned k;                 // 6 or 3
};
// Workspace of a w-row step (256-aligned base): the device plan, then
// rank-major batched regions; <= w * 91,392 for every supported (w, k) (the
// Plugin's per-token constant), 0 for an unsupported (w, k).
std::size_t rows_workspace_bytes(unsigned rows, unsigned k) noexcept;
// The BF16 SwiGLU staging [4][rows][k + L][640], L = shared_lines(low)
// (line s < k = route s of the row in (expert id, ordinal) order; lines k..
// k + L - 1 = the rank's shared_up_count(low, rank) shared columns, and in
// row 0 the last column of line k + L - 1 the rank's tag `low`), gathered in
// place: rank r's part at staging + r * words. The workspace bound holds for
// every valid low.
void* rows_staging(void* workspace, unsigned rows, unsigned k) noexcept;
std::size_t rows_staging_words(unsigned rows, unsigned k, unsigned low) noexcept;
// The output pack [4][rows][1920] FP32 (per row: this rank's 1280 routed FP32
// columns, then 640 words holding its 1280 BF16 shared columns), gathered in
// place: rank r's part at pack + r * words.
float* rows_pack(void* workspace, unsigned rows, unsigned k) noexcept;
std::size_t rows_output_words(unsigned rows) noexcept;
// The device plan's union size (experts read once by the step; 0 = invalid
// step), valid from rows_up until the workspace's next step (profiling).
const unsigned* rows_union_count(const void* workspace) noexcept;
// Phase 1 (before the activation gather). hidden [rows][5120] BF16,
// route_weights [rows][k] FP32. `phases` (profiling, may be null): 4 events,
// recorded after act_quant + prepare + images, after the shared GEMVs, after
// the routed up GEMV and after the SwiGLU.
// `low`: the shared up split (shared_split_valid), the same on every rank.
cudaError_t rows_up(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank, unsigned rows,
                    const SharedWeights& quarter, unsigned low, void* workspace, const RowsRoute& route,
                    cudaStream_t stream, cudaEvent_t* phases = nullptr) noexcept;
// Phase 2 (after it): this rank's part of the pack. `phases`: 4 events, after
// rebuild + quant + images, after the down GEMV, after the fold, after the
// shared down GEMV.
cudaError_t rows_down(unsigned rank, unsigned rows, const SharedWeights& quarter, unsigned low, void* workspace,
                      const RowsRoute& route, cudaStream_t stream, cudaEvent_t* phases = nullptr) noexcept;
// After the output gather: pack -> partial FP32 [rows][5120], shared BF16 [rows][5120].
cudaError_t rows_unpack(const float* pack, unsigned rows, float* partial, __nv_bfloat16* shared_output,
                        cudaStream_t stream) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4

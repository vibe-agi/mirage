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
#pragma once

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
// The same arithmetic with the Token built on the device from the Router's
// route_ids (INT32 [6]) and a table of this rank's 384 colsplit4 blocks in
// expert id order, so no host reads the route: prepare_route writes a
// DeviceRoute into the 256 B past token_workspace_bytes (the Plugin's
// workspace per token holds it), up_routed / down_routed read it. Status bits
// (device uint32, zero at step start, only ever OR-ed): 1 = a route id
// outside [0, 384) or repeated within the token (the kernels then touch no
// weights), 2 = a nonfinite group sum (down's `nonfinite`).
inline constexpr std::size_t route_offset = token_workspace_bytes;  // 256 B region
inline constexpr unsigned status_invalid_route = 1U, status_nonfinite = 2U;
cudaError_t prepare_route(const std::int32_t* route_ids, const void* const* blocks, unsigned rank,
                          void* token_workspace, unsigned* status, cudaStream_t stream) noexcept;
// `phases` (profiling, may be null): events recorded after act_quant, after
// the routed GEMVs and after the SwiGLU (up), after rebuild+quant and after
// the down fold (down).
cudaError_t up_routed(const __nv_bfloat16* hidden, const float* route_weights, unsigned rank,
                      const SharedWeights* shared, void* token_workspace, cudaStream_t stream,
                      cudaEvent_t* phases = nullptr) noexcept;
cudaError_t down_routed(unsigned rank, const SharedWeights* shared, void* token_workspace, float* routed,
                        unsigned* status, cudaStream_t stream, cudaEvent_t* phases = nullptr) noexcept;

}  // namespace mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4

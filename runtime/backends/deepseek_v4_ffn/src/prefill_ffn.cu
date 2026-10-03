// M-token (prefill) FFN side of DeepSeek-V4-Flash-0731 under contract R: every
// output row equals the frozen M = 1 decode FFN of its token bit for bit. See
// prefill_ffn.cuh for the stages, prefill_ffn.hpp for the entry and
// docs/plans/deepseek-v4-0731-prefill-ffn.md for the exactness argument.
#include "prefill_common.cuh"
#include "prefill_ffn.cuh"
#include "prefill_ffn.hpp"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// The M-row twin of the admitted TileLang fp8_gemm (prefill_fp8_gemm.cu).
extern "C" {
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(const void*, const void*, void*, const void*,
                                                const void*, int, int, int, int, int, int, int,
                                                cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare();
}

namespace mirage::backends::deepseek_v4_ffn::prefill {
namespace {

// ---------------------------------------------------------------------------
// Shared device helpers.

__device__ __forceinline__ float bf16_bits(unsigned bits, int high) {
  return __uint_as_float(high ? bits & 0xffff0000U : bits << 16);
}

__device__ __forceinline__ float bf16_round(float value) {
  return __bfloat162float(__float2bfloat16_rn(value));
}

// The shared Expert's glue SwiGLU on BF16-rounded gate/up values:
// silu(min(g, 10)) * clamp(u, -10, 10), torch's x / (1 + exp(-x)).
__device__ __forceinline__ float swiglu(float gate, float up) {
  const float g = fminf(gate, 10.0F);
  const float u = fminf(fmaxf(up, -10.0F), 10.0F);
  return __fmul_rn(g / (1.0F + expf(-g)), u);
}

__device__ __forceinline__ unsigned smem_u32(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
// cp.async with zero fill when !valid (source size 0; the address stays valid).
__device__ __forceinline__ void cp16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),
               "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int Pending> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending));
}
__device__ __forceinline__ void ldsm_x4(unsigned address, unsigned (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(address));
}

// ---------------------------------------------------------------------------
// The frozen B12X instructions (b12x 0.15.3 fp4.py / w4a16 kernel.py, as the
// admitted M = 1 fused cubin executes them).

// packed_dequant_e2m1x4_to_bfloat2x2: four E2M1 codes -> BF16 E2M1 * 2^-126.
__device__ __forceinline__ void e2m1x4_to_bf16x2x2(unsigned packed, unsigned& lo,
                                                   unsigned& hi) {
  asm("{\n"
      " .reg .b32 q, out1, out2, tmp;\n"
      " and.b32 out1, %2, 0x80008000;\n"
      " and.b32 tmp, %2, 0x70007000;\n"
      " shr.u32 tmp, tmp, 6;\n"
      " or.b32 out1, out1, tmp;\n"
      " shl.b32 q, %2, 4;\n"
      " and.b32 out2, q, 0x80008000;\n"
      " and.b32 tmp, q, 0x70007000;\n"
      " shr.u32 tmp, tmp, 6;\n"
      " or.b32 out2, out2, tmp;\n"
      " mov.b32 %0, out2;\n"
      " mov.b32 %1, out1;\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(packed));
}
// packed_dequant_e8m0x4_to_bfloat2x2: E8M0 byte b -> BF16 2^(b - 120) (the
// scale times 2^7; the epilogue's global * 2^119 holds the rest), 0x7f80 for
// b >= 248, 0x7fc0 for 255; bytes (0, 2) and (1, 3) form the two pairs.
__device__ __forceinline__ unsigned e8m0_bf16_bits(unsigned byte) {
  unsigned bits = (byte + 7U) << 7;
  bits = byte >= 248U ? 0x7f80U : bits;
  bits = byte == 255U ? 0x7fc0U : bits;
  return bits;
}
__device__ __forceinline__ void e8m0x4_to_bf16x2x2(unsigned packed, unsigned& s0,
                                                   unsigned& s1) {
  s0 = e8m0_bf16_bits(packed & 255U) | (e8m0_bf16_bits((packed >> 16) & 255U) << 16);
  s1 = e8m0_bf16_bits((packed >> 8) & 255U) | (e8m0_bf16_bits(packed >> 24) << 16);
}
// bfloat2_broadcast_lane.
__device__ __forceinline__ unsigned bf16x2_lane(unsigned x, int lane) {
  const unsigned value = lane == 0 ? (x & 0xffffU) : (x >> 16);
  return value | (value << 16);
}
// bfloat2_mul (mul.bf16x2, round to nearest; never contracted here).
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
  unsigned d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// broadcast_f32_to_bfloat2 (cvt.rn.satfinite.bf16x2.f32 x, x).
__device__ __forceinline__ unsigned bf16x2_satfinite(float x) {
  unsigned d;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %1;\n" : "=r"(d) : "f"(x));
  return d;
}
// _scaled_dequant_b_fragment and the operand order of
// bf16_mma_rhs_fragments_as_mma_a_m16n8k16_f32: one packed word is the whole
// 16 (N) x 16 (K) A fragment of a lane; A = {b0_0, b1_0, b0_1, b1_1}.
__device__ __forceinline__ void scaled_fragment(unsigned q, unsigned s_lo, unsigned s_hi,
                                                unsigned (&a)[4]) {
  unsigned b0_0, b0_1, b1_0, b1_1;
  e2m1x4_to_bf16x2x2(q << 8, b0_0, b0_1);
  e2m1x4_to_bf16x2x2(q, b1_0, b1_1);
  a[0] = bf16x2_mul(b0_0, s_lo);
  a[1] = bf16x2_mul(b1_0, s_hi);
  a[2] = bf16x2_mul(b0_1, s_lo);
  a[3] = bf16x2_mul(b1_1, s_hi);
}
// bf16_mma_m16n8k16_f32: d = A * B + d (A: dequantized weights, B: 8 pair rows).
__device__ __forceinline__ void mma_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0,
                                         unsigned b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(d[0]),
        "f"(d[1]), "f"(d[2]), "f"(d[3]));
}
__device__ __forceinline__ float min_nan(float a, float b) {
  float d;
  asm("min.NaN.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
__device__ __forceinline__ float max_nan(float a, float b) {
  float d;
  asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(d) : "f"(a), "f"(b));
  return d;
}
// W4A16FusedMoeKernel._run_activation (silu, swiglu_limit 10, fast_math) as the
// frozen SASS executes it: FMNMX.NAN clamps, FMUL by -log2(e), MUFU.EX2, FADD,
// IEEE divide, F2FP.BF16 pack, HMUL2.BF16.
__device__ __forceinline__ unsigned short b12x_silu_mul(unsigned gate_bits,
                                                        unsigned up_bits) {
  const float g = min_nan(__uint_as_float(gate_bits << 16), 10.0F);
  const float u = max_nan(min_nan(__uint_as_float(up_bits << 16), 10.0F), -10.0F);
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;\n"
      : "=f"(e)
      : "f"(__fmul_rn(g, __uint_as_float(0xbfb8aa3bU))));
  const float silu = __fdiv_rn(g, __fadd_rn(e, 1.0F));
  unsigned pair;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(pair) : "f"(u), "f"(silu));
  unsigned short out;
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mul.rn.bf16 %0, l, h;\n}\n"
      : "=h"(out)
      : "r"(pair));
  return out;
}

// ---------------------------------------------------------------------------
// B12X split-K schedule: a literal port of W4A16GemmKernel._run_persistent_gemm
// (kernel.py) for the frozen fused instance (grid 144, direct top-k routes:
// route block = route slot, mn tile = slot * n_tiles + n_tile). For every
// (slot, N tile) it records the k-tile slices of the CTAs that cover it and
// their reduction index; slice index 0 is merged first (c = P0; c = P1 + c;
// c = P2 + c), which for these shapes is reverse k order.
constexpr int b12x_grid = 144;
struct SliceTable {
  unsigned char count[top_k][32];
  unsigned char k0[top_k][32][3];
  unsigned char len[top_k][32][3];
};

constexpr SliceTable b12x_slices(int n_tiles, int k_tiles) {
  SliceTable table{};
  const int route_blocks = top_k;
  const int grid_x = b12x_grid;
  for (int cta = 0; cta < grid_x; ++cta) {
    const int global_mn_tiles = route_blocks * n_tiles;
    int tail_mn_tiles = global_mn_tiles;
    int full_grid_mn_iters = 0;
    if (global_mn_tiles > grid_x) {
      tail_mn_tiles = global_mn_tiles - (global_mn_tiles / grid_x) * grid_x;
      if (tail_mn_tiles * 3 <= grid_x) tail_mn_tiles += grid_x;
      full_grid_mn_iters = (global_mn_tiles - tail_mn_tiles) / grid_x;
    }
    const int iters = (k_tiles * tail_mn_tiles + grid_x - 1) / grid_x;
    int in_tail = 0;
    bool has_work = !(iters == 0 && full_grid_mn_iters == 0);
    int work_mn_tile = cta, reduce_k_tile = 0, route_block_idx = 0, output_n_tile = 0;
    while (has_work) {
      int reduce_tile_count = 0, reduce_slice_count = 1, reduce_slice_idx = 0;
      if (in_tail == 0 && full_grid_mn_iters > 0) {
        route_block_idx = work_mn_tile / n_tiles;
        output_n_tile = work_mn_tile - route_block_idx * n_tiles;
        reduce_k_tile = 0;
        reduce_tile_count = k_tiles;
        --full_grid_mn_iters;
      } else {
        if (in_tail == 0) {
          in_tail = 1;
          const int tail_mn_base = global_mn_tiles - tail_mn_tiles;
          const int cta_iter_start = iters * cta;
          work_mn_tile = cta_iter_start / k_tiles;
          reduce_k_tile = cta_iter_start - work_mn_tile * k_tiles;
          const int global_mn_tile = work_mn_tile + tail_mn_base;
          route_block_idx = global_mn_tile / n_tiles;
          output_n_tile = global_mn_tile - route_block_idx * n_tiles;
        }
        if (work_mn_tile < tail_mn_tiles && iters > 0) {
          reduce_tile_count = iters * (cta + 1) - (k_tiles * work_mn_tile + reduce_k_tile);
          if (reduce_tile_count < 0) reduce_tile_count = 0;
          if (reduce_k_tile + reduce_tile_count > k_tiles)
            reduce_tile_count = k_tiles - reduce_k_tile;
          if (reduce_tile_count > 0) {
            const int first_boundary = iters * ((k_tiles * work_mn_tile + iters - 1) / iters);
            if (first_boundary <= k_tiles * (work_mn_tile + 1)) {
              const int offset = first_boundary - k_tiles * work_mn_tile;
              reduce_slice_count = (k_tiles - offset + iters - 1) / iters;
              if (offset > 0) ++reduce_slice_count;
              const int delta = iters * cta - first_boundary;
              if (delta < 0 || (offset == 0 && delta == 0)) {
                reduce_slice_idx = reduce_slice_count - 1;
              } else {
                reduce_slice_idx = reduce_slice_count - 1 - delta / iters;
                if (offset > 0) --reduce_slice_idx;
              }
            }
          } else {
            has_work = false;
          }
        } else {
          has_work = false;
        }
      }
      if (has_work && reduce_tile_count > 0 && route_block_idx < route_blocks) {
        table.count[route_block_idx][output_n_tile] =
            static_cast<unsigned char>(reduce_slice_count);
        table.k0[route_block_idx][output_n_tile][reduce_slice_idx] =
            static_cast<unsigned char>(reduce_k_tile);
        table.len[route_block_idx][output_n_tile][reduce_slice_idx] =
            static_cast<unsigned char>(reduce_tile_count);
      }
      if (has_work) {
        if (in_tail == 0) {
          work_mn_tile += grid_x;
        } else {
          reduce_k_tile = 0;
          ++work_mn_tile;
          if (++output_n_tile == n_tiles) {
            output_n_tile = 0;
            ++route_block_idx;
          }
        }
      }
    }
  }
  return table;
}

// Every (slot, N tile) has 1..3 slices that tile [0, k_tiles) exactly.
constexpr bool slices_cover(const SliceTable& table, int n_tiles, int k_tiles) {
  for (int s = 0; s < top_k; ++s)
    for (int n = 0; n < n_tiles; ++n) {
      const int count = table.count[s][n];
      if (count < 1 || count > 3) return false;
      bool covered[64]{};
      int total = 0;
      for (int i = 0; i < count; ++i) {
        const int k0 = table.k0[s][n][i], len = table.len[s][n][i];
        if (len < 1 || k0 + len > k_tiles) return false;
        for (int k = k0; k < k0 + len; ++k) {
          if (covered[k]) return false;
          covered[k] = true;
        }
        total += len;
      }
      if (total != k_tiles) return false;
    }
  return true;
}
constexpr int slice_histogram(const SliceTable& table, int n_tiles, int count) {
  int tiles = 0;
  for (int s = 0; s < top_k; ++s)
    for (int n = 0; n < n_tiles; ++n) tiles += table.count[s][n] == count;
  return tiles;
}

constexpr SliceTable fc1_plan = b12x_slices(16, 64);  // N 2048 / 128, K 4096 / 64
constexpr SliceTable fc2_plan = b12x_slices(32, 16);  // N 4096 / 128, K 1024 / 64
static_assert(slices_cover(fc1_plan, 16, 64) && slices_cover(fc2_plan, 32, 16));
// The frozen instance's stripes (43 and 22 k-tiles per CTA).
static_assert(slice_histogram(fc1_plan, 16, 2) == 52 && slice_histogram(fc1_plan, 16, 3) == 44);
static_assert(slice_histogram(fc2_plan, 32, 1) == 70 && slice_histogram(fc2_plan, 32, 2) == 122);
__constant__ SliceTable fc1_slices = fc1_plan;
__constant__ SliceTable fc2_slices = fc2_plan;

// ---------------------------------------------------------------------------
// Router.

__device__ __forceinline__ float sqrt_softplus(float x) {
  return sqrtf(x > 20.0F ? x : log1pf(expf(x)));
}

// router_logits_rows: a warp owns 16 token rows x 8 Experts, a CTA 64 rows x
// 16 Experts (warps 0-3 row groups for Experts e0..e0+7, warps 4-7 for
// e0+8..e0+15). Each 32-wide K step of the Router weight (FP32) and of the
// token rows (BF16) is staged in shared memory through a cp.async ring, so a
// weight row is read from L2 once per 64 token rows. Lane t keeps one FP32
// chain per (row, Expert) over k = t, t + 32, ... (ascending), then the gemvx
// halving tree over the 32 lanes and the alpha/beta epilogue.
constexpr int gemv_rows = 16, gemv_experts = 8, gemv_warps = 8;
constexpr int gemv_cta_rows = gemv_rows * 4, gemv_cta_experts = gemv_experts * 2;
constexpr int gemv_stages = 4;
__global__ void __launch_bounds__(gemv_warps * 32) router_gemv_rows_kernel(
    const float* __restrict__ weight, const __nv_bfloat16* __restrict__ x16,
    float* __restrict__ logits, int rows) {
  __shared__ __align__(16) float w_stage[gemv_stages][gemv_cta_experts][32];
  __shared__ __align__(16) unsigned short x_stage[gemv_stages][gemv_cta_rows][32];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int cta_expert0 = static_cast<int>(blockIdx.x) * gemv_cta_experts;
  const int cta_row0 = static_cast<int>(blockIdx.y) * gemv_cta_rows;
  const int cta_rows = min(gemv_cta_rows, rows - cta_row0);
  const auto* x = reinterpret_cast<const unsigned short*>(x16);
  auto issue = [&](int step, int slot) {
    const int k0 = step * 32;
    if (tid < gemv_cta_experts * 8) {  // 16 Experts x 8 chunks of 4 floats
      const int e = tid >> 3, c = tid & 7;
      cp16(smem_u32(&w_stage[slot][e][4 * c]),
           weight + static_cast<std::size_t>(cta_expert0 + e) * hidden + k0 + 4 * c, true);
    }
    {  // 64 rows x 4 chunks of 8 BF16 values
      const int r = tid >> 2, c = tid & 3;
      const int row = cta_row0 + min(r, cta_rows - 1);
      cp16(smem_u32(&x_stage[slot][r][8 * c]),
           x + static_cast<std::size_t>(row) * hidden + k0 + 8 * c, r < cta_rows);
    }
  };
  float acc[gemv_rows][gemv_experts];
#pragma unroll
  for (int r = 0; r < gemv_rows; ++r)
#pragma unroll
    for (int e = 0; e < gemv_experts; ++e) acc[r][e] = 0.0F;
  const int warp_row = (warp & 3) * gemv_rows, warp_expert = (warp >> 2) * gemv_experts;
  constexpr int steps = hidden / 32;
#pragma unroll
  for (int st = 0; st < gemv_stages - 1; ++st) {
    issue(st, st);
    cp_commit();
  }
  for (int step = 0; step < steps; ++step) {
    cp_wait<gemv_stages - 2>();
    __syncthreads();
    {
      const int next = step + gemv_stages - 1;
      if (next < steps) issue(next, next % gemv_stages);
      cp_commit();
    }
    const int slot = step % gemv_stages;
    float wv[gemv_experts], xv[gemv_rows];
#pragma unroll
    for (int e = 0; e < gemv_experts; ++e) wv[e] = w_stage[slot][warp_expert + e][lane];
#pragma unroll
    for (int r = 0; r < gemv_rows; ++r)
      xv[r] = __uint_as_float(static_cast<unsigned>(x_stage[slot][warp_row + r][lane]) << 16);
#pragma unroll
    for (int r = 0; r < gemv_rows; ++r)
#pragma unroll
      for (int e = 0; e < gemv_experts; ++e) acc[r][e] = __fmaf_rn(wv[e], xv[r], acc[r][e]);
  }
  cp_wait<0>();
  const int row0 = cta_row0 + warp_row, expert0 = cta_expert0 + warp_expert;
#pragma unroll
  for (int r = 0; r < gemv_rows; ++r)
#pragma unroll
    for (int e = 0; e < gemv_experts; ++e) {
      float value = acc[r][e];
#pragma unroll
      for (int h = 16; h >= 1; h >>= 1) {
        const float other = __shfl_down_sync(0xffffffffU, value, h);
        if (lane < h) value = __fadd_rn(value, other);
      }
      if (lane == 0 && row0 + r < rows)
        logits[static_cast<std::size_t>(row0 + r) * experts + expert0 + e] =
            __fadd_rn(__fmaf_rn(1.0F, value, 0.0F), 0.0F);
    }
}

// learned_route.cuh for one row per block, bit-identical per row, including a
// missing ID (-1, weight 0) that checked_routes rejects later.
__global__ void __launch_bounds__(experts) select_learned_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    std::int32_t* __restrict__ ids, float* __restrict__ weights) {
  __shared__ float keys[experts];
  __shared__ float values[experts];
  __shared__ int selected_ids[top_k];
  const int row = static_cast<int>(blockIdx.x);
  const int expert = static_cast<int>(threadIdx.x);
  const float score = sqrt_softplus(logits[static_cast<std::size_t>(row) * experts + expert]);
  const float selected = score + bias[expert];
  const bool eligible = selected > -CUDART_INF_F;
  keys[expert] = eligible ? selected : -CUDART_INF_F;
  values[expert] = score;
  if (expert < top_k) selected_ids[expert] = -1;
  __syncthreads();
  if (eligible) {
    int rank = 0;
#pragma unroll 16
    for (int other = 0; other < experts; ++other) {
      const float key = keys[other];
      rank += key > selected || (key == selected && other < expert);
    }
    if (rank < top_k) selected_ids[rank] = expert;
  }
  __syncthreads();
  if (expert >= 32) return;
  const int lane = expert;
  const int id = lane < top_k ? selected_ids[lane] : -1;
  float total = id >= 0 ? values[id] : 0.0F;
  for (int offset = 16; offset > 0; offset >>= 1)
    total += __shfl_down_sync(0xffffffffU, total, offset);
  total = __shfl_sync(0xffffffffU, total, 0);
  if (lane < top_k) {
    const std::size_t slot = static_cast<std::size_t>(row) * top_k + lane;
    ids[slot] = id;
    weights[slot] = id >= 0 ? values[id] / (total + 1.0e-20F) * 1.5F : 0.0F;
  }
}

// hash_route (router_plugin.cu) for one row per warp; traps on the inputs the
// decode traps on (invalid token, table row or score).
__global__ void __launch_bounds__(32) select_hash_kernel(
    const float* __restrict__ logits, const std::int64_t* __restrict__ table,
    const std::int64_t* __restrict__ tokens, std::int32_t* __restrict__ ids,
    float* __restrict__ weights) {
  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const std::int64_t token = tokens[row];
  if (token < 0 || token >= vocab) asm volatile("trap;");
  const std::int64_t id = lane < top_k ? table[token * top_k + lane] : 0;
  bool bad = lane < top_k && (id < 0 || id >= experts);
  for (int other = 0; other < top_k; ++other) {
    const std::int64_t value = __shfl_sync(0xffffffffU, id, other);
    if (lane < top_k && other < lane && value == id) bad = true;
  }
  if (__any_sync(0xffffffffU, bad)) asm volatile("trap;");
  const float selected =
      lane < top_k ? sqrt_softplus(logits[static_cast<std::size_t>(row) * experts + id]) : 0.0F;
  float s[top_k];
#pragma unroll
  for (int i = 0; i < top_k; ++i) {
    s[i] = __shfl_sync(0xffffffffU, selected, i);
    if (!isfinite(s[i])) asm volatile("trap;");
  }
  const float sum = ((s[0] + s[4]) + s[2]) + ((s[1] + s[5]) + s[3]);
  if (!(sum > 0.0F) || !isfinite(sum)) asm volatile("trap;");
  if (lane < top_k) {
    const std::size_t slot = static_cast<std::size_t>(row) * top_k + lane;
    ids[slot] = static_cast<std::int32_t>(id);
    weights[slot] = selected / sum * 1.5F;
  }
}

// checked_routes (b12x_glue.cu) for one row per thread against the status
// word's value at launch (snapshot kernel before it): IDs in [0, 256), distinct,
// finite weights, else IDs 0..5 with weight 0 and bit 0 of *status.
__global__ void status_snapshot_kernel(const std::uint32_t* __restrict__ status,
                                       std::uint32_t* __restrict__ snapshot) {
  *snapshot = *status;
}
__global__ void __launch_bounds__(256) checked_routes_kernel(
    const std::int32_t* __restrict__ ids, const float* __restrict__ weights, int rows,
    std::int32_t* __restrict__ safe_ids, float* __restrict__ safe_weights,
    std::uint32_t* __restrict__ status, const std::uint32_t* __restrict__ snapshot) {
  const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) return;
  const std::size_t base = static_cast<std::size_t>(row) * top_k;
  std::int32_t id[top_k];
  float weight[top_k];
#pragma unroll
  for (int i = 0; i < top_k; ++i) {
    id[i] = ids[base + i];
    weight[i] = weights[base + i];
  }
  bool valid = *snapshot == 0;
#pragma unroll
  for (int i = 0; i < top_k; ++i) {
    valid = valid && id[i] >= 0 && id[i] < experts && isfinite(weight[i]);
    for (int j = 0; j < i; ++j) valid = valid && id[i] != id[j];
  }
  if (!valid) atomicOr(status, 1U);
#pragma unroll
  for (int i = 0; i < top_k; ++i) {
    safe_ids[base + i] = valid ? id[i] : i;
    safe_weights[base + i] = valid ? weight[i] : 0.0F;
  }
}

// ---------------------------------------------------------------------------
// Grouping of pairs by (Expert, slot). The order of pairs inside a group only
// picks their MMA column, which no output bit depends on.

__global__ void __launch_bounds__(256) route_count_kernel(const std::int32_t* __restrict__ ids,
                                                          int pairs,
                                                          std::int32_t* __restrict__ counts) {
  const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p < pairs) atomicAdd(&counts[ids[p] * top_k + p % top_k], 1);
}

// One CTA: exclusive scans of the group sizes (pair offsets) and of their tile
// counts, then the tile list in ascending group order (Expert-major).
constexpr int scan_threads = 512, scan_groups = route_groups / scan_threads;
static_assert(route_groups % scan_threads == 0);
__global__ void __launch_bounds__(scan_threads) route_scan_kernel(
    const std::int32_t* __restrict__ counts, std::int32_t* __restrict__ cursors,
    int4* __restrict__ tiles, std::int32_t* __restrict__ tile_count) {
  __shared__ int warp_pairs[scan_threads / 32], warp_tiles[scan_threads / 32];
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  int count[scan_groups], pairs = 0, tile_total = 0;
#pragma unroll
  for (int i = 0; i < scan_groups; ++i) {
    count[i] = counts[tid * scan_groups + i];
    pairs += count[i];
    tile_total += (count[i] + twin_tile_rows - 1) / twin_tile_rows;
  }
  int pair_scan = pairs, tile_scan = tile_total;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int p = __shfl_up_sync(0xffffffffU, pair_scan, d);
    const int t = __shfl_up_sync(0xffffffffU, tile_scan, d);
    if (lane >= d) {
      pair_scan += p;
      tile_scan += t;
    }
  }
  if (lane == 31) {
    warp_pairs[warp] = pair_scan;
    warp_tiles[warp] = tile_scan;
  }
  __syncthreads();
  int pair_base = pair_scan - pairs, tile_base = tile_scan - tile_total;
  for (int w = 0; w < warp; ++w) {
    pair_base += warp_pairs[w];
    tile_base += warp_tiles[w];
  }
#pragma unroll
  for (int i = 0; i < scan_groups; ++i) {
    const int group = tid * scan_groups + i;
    cursors[group] = pair_base;
    for (int first = 0; first < count[i]; first += twin_tile_rows)
      tiles[tile_base++] = make_int4(group, pair_base + first,
                                     min(twin_tile_rows, count[i] - first), 0);
    pair_base += count[i];
  }
  if (tid == scan_threads - 1) *tile_count = tile_base;
}

__global__ void __launch_bounds__(256) route_place_kernel(const std::int32_t* __restrict__ ids,
                                                          int pairs,
                                                          std::int32_t* __restrict__ cursors,
                                                          std::int32_t* __restrict__ sorted) {
  const int p = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p < pairs) sorted[atomicAdd(&cursors[ids[p] * top_k + p % top_k], 1)] = p;
}

// ---------------------------------------------------------------------------
// Routed twin GEMM (fc1 / fc2 of the frozen B12X instance, per pair).
//
// Per output element of pair p = (token, slot s) and N tile j the frozen
// kernel computes, with W the dequantized weight fragment and x the pair's
// BF16 input row (all MMAs m16n8k16, FP32 accumulate):
//   for each slice i of (s, j) (k-tiles [k0_i, k0_i + len_i), 64 K each):
//     W0 = 0; for kt ascending: W0 = mma(k16 blocks 4kt + 0, then 4kt + 1)
//     W1 = 0; for kt ascending: W1 = mma(k16 blocks 4kt + 2, then 4kt + 3)
//     P_i = W0 + W1                      (CTA fold of its two K warps)
//   c = P_0; c = P_1 + c; c = P_2 + c    (lock-ordered split-K merge)
//   fc1: bf16(c * RN(w13_global[e] * 2^119));  fc2: bf16(c) * topk (BF16).
// An MMA output element depends only on its A row, its B column and its C
// input, so the twin may put any pair in any B column: a CTA takes up to 32
// pairs of one (Expert, slot) group (4 MMA column groups) and one N tile, walks
// the slices in merge order and repeats exactly these operations per column.
//
// CTA: 4 warps, B12X's own layout: warp w is N warp w & 1 (the 64-column run
// of units 0-3) and K warp w >> 1 (k16 blocks 2(w >> 1) + {0, 1} of every
// k-tile), for all of the tile's column groups, so one dequantized fragment
// feeds up to four MMAs. K warp 0 merges column groups 0-1, K warp 1 groups
// 2-3, after exchanging the other half of its chain through the stage it just
// consumed. Stage (one k-tile): packed weights 4 x 1 KB, scales 2 x 128 B, pair
// rows 32 x 128 B (16-byte chunks XOR-swizzled by row for ldmatrix).
constexpr int twin_threads = 128, twin_stages = 3;
constexpr int twin_w_bytes = 4 * 1024, twin_s_bytes = 2 * 128;
constexpr int twin_a_bytes = twin_tile_rows * 128;
constexpr int twin_stage_bytes = twin_w_bytes + twin_s_bytes + twin_a_bytes;
constexpr int twin_smem = twin_stages * twin_stage_bytes;
constexpr int twin_out_row = 136;  // BF16 staging row (128 + 8)
static_assert(twin_tile_rows == 32 && twin_tile_rows * twin_out_row * 2 <= twin_smem);
// One fold pass (two units): [N warp][owner K warp][16 values][32 lanes] floats.
static_assert(2 * 2 * 16 * 32 * 4 <= twin_stage_bytes);

struct TwinArgs {
  const std::uint32_t* w;
  const std::uint8_t* s;
  const float* global;
  const int4* tiles;
  const std::int32_t* tile_count;
  const std::int32_t* sorted_pairs;
  const __nv_bfloat16* src;    // fc1: x [M][4096] (row = pair / 6); fc2: activated [P][1024]
  const float* route_weights;  // fc2: [P]
  __nv_bfloat16* out;          // [P][N]
};

// One tile (NTG = its MMA column groups, a compile-time count so no MMA is
// issued for absent columns).
template <bool Fc1, int NTG>
__device__ __forceinline__ void twin_tile(const TwinArgs& a, unsigned char* smem,
                                          const int* src_row, const int* out_row,
                                          const unsigned* topk_pair, int n_tile, int expert,
                                          int slot, int rows, float gscale) {
  constexpr int k = Fc1 ? hidden : shard_intermediate;
  constexpr int n = Fc1 ? 2 * shard_intermediate : hidden;
  constexpr int k_tiles = k / 64, row_words = 2 * n;  // one k16 row: n / 64 * 128 words
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int nw = warp & 1, kw = warp >> 1;
  const int g = lane >> 2, tq = lane & 3;
  const SliceTable& plan = Fc1 ? fc1_slices : fc2_slices;
  const int count = plan.count[slot][n_tile];
  const int k0_0 = plan.k0[slot][n_tile][0], len0 = plan.len[slot][n_tile][0];
  const int k0_1 = plan.k0[slot][n_tile][1], len1 = count > 1 ? plan.len[slot][n_tile][1] : 0;
  const int k0_2 = plan.k0[slot][n_tile][2];
  auto k_tile_of = [&](int step) {
    return step < len0 ? k0_0 + step
                       : step < len0 + len1 ? k0_1 + step - len0 : k0_2 + step - len0 - len1;
  };

  // Per-thread copy sources (advanced by k-tile): 2 weight chunks, 2 row chunks.
  const std::uint32_t* w_src = a.w + static_cast<std::size_t>(expert) * (k / 16) * row_words +
                               256 * n_tile + static_cast<std::size_t>(tid >> 6) * row_words +
                               4 * (tid & 63);
  const std::uint8_t* s_src = a.s + static_cast<std::size_t>(expert) * (k / 32) * n +
                              128 * n_tile + static_cast<std::size_t>((tid >> 3) & 1) * n +
                              16 * (tid & 7);
  const int r0 = tid >> 3, c0 = tid & 7;  // rows r0 and r0 + 16, chunk c0
  const __nv_bfloat16* x_src0 = a.src + static_cast<std::size_t>(src_row[r0]) * k + 8 * c0;
  const __nv_bfloat16* x_src1 = a.src + static_cast<std::size_t>(src_row[r0 + 16]) * k + 8 * c0;
  const unsigned smem0 = smem_u32(smem);
  const unsigned w_dst = static_cast<unsigned>((tid >> 6) * 1024 + (tid & 63) * 16);
  const unsigned x_dst0 =
      static_cast<unsigned>(twin_w_bytes + twin_s_bytes + r0 * 128 + ((c0 ^ (r0 & 7)) << 4));
  const unsigned x_dst1 = x_dst0 + 16 * 128;  // row r0 + 16 has the same swizzle
  auto issue = [&](int step) {
    const int kt = k_tile_of(step);
    const unsigned stage = smem0 + (step % twin_stages) * twin_stage_bytes;
    const std::size_t w_off = static_cast<std::size_t>(4 * kt) * row_words;
    cp16(stage + w_dst, w_src + w_off, true);                       // k16 rows 0, 1
    cp16(stage + w_dst + 2048, w_src + w_off + 2 * row_words, true);  // k16 rows 2, 3
    if (tid < 16)
      cp16(stage + twin_w_bytes + (tid >> 3) * 128 + (tid & 7) * 16,
           s_src + static_cast<std::size_t>(2 * kt) * n, true);
    if (r0 < 8 * NTG) cp16(stage + x_dst0, x_src0 + 64 * kt, r0 < rows);
    if (r0 + 16 < 8 * NTG) cp16(stage + x_dst1, x_src1 + 64 * kt, r0 + 16 < rows);
  };

  // acc: this warp's K chain for its 4 units x 4 column groups; merged: the
  // split-K result of the column groups 2 kw, 2 kw + 1 it owns.
  float acc[4][4][4], merged[4][2][4];
#pragma unroll
  for (int u = 0; u < 4; ++u)
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[u][t][i] = 0.0F;
#pragma unroll
  for (int u = 0; u < 4; ++u)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) merged[u][t][i] = 0.0F;

#pragma unroll
  for (int st = 0; st < twin_stages - 1; ++st) {
    if (st < k_tiles) issue(st);
    cp_commit();
  }
  int slice = 0, slice_end = len0;
  for (int step = 0; step < k_tiles; ++step) {
    cp_wait<twin_stages - 2>();
    __syncthreads();
    if (step + twin_stages - 1 < k_tiles) issue(step + twin_stages - 1);
    cp_commit();
    unsigned char* stage = smem + (step % twin_stages) * twin_stage_bytes;
    // Scales of this warp's K group: bytes 8g..8g+7 of its 64-column run hold
    // (unit, row) = (0,g) (1,g) (0,g+8) (1,g+8) (2,g) (3,g) (2,g+8) (3,g+8).
    const uint2 packs =
        *reinterpret_cast<const uint2*>(stage + twin_w_bytes + kw * 128 + 64 * nw + 8 * g);
    unsigned s_unit[4];
    e8m0x4_to_bf16x2x2(packs.x, s_unit[0], s_unit[1]);
    e8m0x4_to_bf16x2x2(packs.y, s_unit[2], s_unit[3]);
    const unsigned rows_base = smem0 + (step % twin_stages) * twin_stage_bytes + twin_w_bytes +
                               twin_s_bytes;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int block = 2 * kw + kk;
      // Lane l's packed words 4l + unit (units 0-3) of its 64-column run.
      const uint4 words =
          *reinterpret_cast<const uint4*>(stage + block * 1024 + (128 * nw + 4 * lane) * 4);
      unsigned bfrag[4][2];
#pragma unroll
      for (int tp = 0; tp < 2; ++tp) {
        if (2 * tp < NTG) {
          const int row = 16 * tp + ((lane >> 4) << 3) + (lane & 7);
          const int chunk = 2 * block + ((lane >> 3) & 1);
          unsigned r[4];
          ldsm_x4(rows_base + row * 128 + ((chunk ^ (row & 7)) << 4), r);
          bfrag[2 * tp][0] = r[0];
          bfrag[2 * tp][1] = r[1];
          bfrag[2 * tp + 1][0] = r[2];
          bfrag[2 * tp + 1][1] = r[3];
        } else {
          bfrag[2 * tp][0] = bfrag[2 * tp][1] = bfrag[2 * tp + 1][0] = bfrag[2 * tp + 1][1] = 0U;
        }
      }
      const unsigned q[4]{words.x, words.y, words.z, words.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        unsigned frag[4];
        scaled_fragment(q[u], bf16x2_lane(s_unit[u], 0), bf16x2_lane(s_unit[u], 1), frag);
#pragma unroll
        for (int t = 0; t < 4; ++t)
          if (t < NTG) mma_bf16(acc[u][t], frag, bfrag[t][0], bfrag[t][1]);
      }
    }
    if (step + 1 == slice_end) {
      // Fold (P = W0 + W1) and split-K merge (c = P + c): each K warp hands the
      // other one its half of the column groups through this step's stage,
      // which nobody reads again before the next issue; two units per pass.
      auto* fold = reinterpret_cast<float*>(stage);
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();
#pragma unroll
        for (int ul = 0; ul < 2; ++ul)
#pragma unroll
          for (int tl = 0; tl < 2; ++tl) {
            const int t = 2 * (1 - kw) + tl;
            if (t < NTG)
#pragma unroll
              for (int i = 0; i < 4; ++i)
                fold[((nw * 2 + 1 - kw) * 16 + ul * 8 + tl * 4 + i) * 32 + lane] =
                    kw == 0 ? acc[2 * pass + ul][2 + tl][i] : acc[2 * pass + ul][tl][i];
          }
        __syncthreads();
#pragma unroll
        for (int ul = 0; ul < 2; ++ul)
#pragma unroll
          for (int tl = 0; tl < 2; ++tl) {
            const int t = 2 * kw + tl;
            if (t < NTG)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int u = 2 * pass + ul;
                const float own = kw == 0 ? acc[u][tl][i] : acc[u][2 + tl][i];
                const float p = __fadd_rn(
                    own, fold[((nw * 2 + kw) * 16 + ul * 8 + tl * 4 + i) * 32 + lane]);
                merged[u][tl][i] = slice == 0 ? p : __fadd_rn(p, merged[u][tl][i]);
              }
          }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[u][t][i] = 0.0F;
      ++slice;
      if (slice < count) slice_end += plan.len[slot][n_tile][slice];
    }
  }
  cp_wait<0>();
  __syncthreads();  // every stage consumed: the ring becomes the staging tile
  auto* staged = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int u = 0; u < 4; ++u)
#pragma unroll
    for (int tl = 0; tl < 2; ++tl) {
      const int t = 2 * kw + tl;
      if (t < NTG)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          // d0 (N row g, column 2tq), d1 (g, 2tq + 1), d2 (g + 8, 2tq), d3 (g + 8, 2tq + 1).
          const int row = 8 * t + 2 * tq + (i & 1);
          const int col = 64 * nw + 16 * u + g + 8 * (i >> 1);
          const float value = Fc1 ? __fmul_rn(merged[u][tl][i], gscale) : merged[u][tl][i];
          staged[row * twin_out_row + col] = __float2bfloat16_rn(value);
        }
    }
  __syncthreads();
  for (int index = tid; index < rows * 16; index += twin_threads) {
    const int r = index >> 4, c = index & 15;
    uint4 v = *reinterpret_cast<const uint4*>(staged + r * twin_out_row + 8 * c);
    if constexpr (!Fc1) {
      const unsigned topk = topk_pair[r];
      v.x = bf16x2_mul(v.x, topk);
      v.y = bf16x2_mul(v.y, topk);
      v.z = bf16x2_mul(v.z, topk);
      v.w = bf16x2_mul(v.w, topk);
    }
    *reinterpret_cast<uint4*>(a.out + static_cast<std::size_t>(out_row[r]) * n + 128 * n_tile +
                              8 * c) = v;
  }
}

template <bool Fc1>
__global__ void __launch_bounds__(twin_threads, 3) twin_gemm_kernel(const TwinArgs a) {
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int src_row[twin_tile_rows], out_row[twin_tile_rows];
  __shared__ unsigned topk_pair[twin_tile_rows];
  const int tile = static_cast<int>(blockIdx.y);
  if (tile >= *a.tile_count) return;
  const int n_tile = static_cast<int>(blockIdx.x);
  const int4 desc = a.tiles[tile];
  const int group = desc.x, first = desc.y, rows = desc.z;
  const int expert = group / top_k, slot = group - expert * top_k;
  const int tid = static_cast<int>(threadIdx.x);
  const float gscale = __fmul_rn(a.global[expert], 0x1p119F);
  if (tid < twin_tile_rows) {
    const int pair = tid < rows ? a.sorted_pairs[first + tid] : -1;
    out_row[tid] = pair;
    src_row[tid] = pair < 0 ? 0 : (Fc1 ? pair / top_k : pair);
    if constexpr (!Fc1)
      topk_pair[tid] =
          bf16x2_satfinite(pair < 0 ? 0.0F : __fmul_rn(a.route_weights[pair], gscale));
  }
  __syncthreads();

  switch ((rows + 7) >> 3) {
    case 1:
      twin_tile<Fc1, 1>(a, smem, src_row, out_row, topk_pair, n_tile, expert, slot, rows, gscale);
      break;
    case 2:
      twin_tile<Fc1, 2>(a, smem, src_row, out_row, topk_pair, n_tile, expert, slot, rows, gscale);
      break;
    case 3:
      twin_tile<Fc1, 3>(a, smem, src_row, out_row, topk_pair, n_tile, expert, slot, rows, gscale);
      break;
    default:
      twin_tile<Fc1, 4>(a, smem, src_row, out_row, topk_pair, n_tile, expert, slot, rows, gscale);
      break;
  }
}

// B12X activation phase over pairs: 8 columns per thread.
__global__ void __launch_bounds__(256) twin_activation_kernel(
    const __nv_bfloat16* __restrict__ fc1, __nv_bfloat16* __restrict__ activated,
    long long chunks) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= chunks) return;
  const long long pair = index / (shard_intermediate / 8);
  const int c8 = static_cast<int>(index % (shard_intermediate / 8));
  const auto* row = fc1 + pair * (2 * shard_intermediate) + 8 * c8;
  const uint4 gate = *reinterpret_cast<const uint4*>(row);
  const uint4 up = *reinterpret_cast<const uint4*>(row + shard_intermediate);
  const unsigned gw[4]{gate.x, gate.y, gate.z, gate.w}, uw[4]{up.x, up.y, up.z, up.w};
  unsigned ow[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ow[i] = static_cast<unsigned>(b12x_silu_mul(gw[i] & 0xffffU, uw[i] & 0xffffU)) |
            (static_cast<unsigned>(b12x_silu_mul(gw[i] >> 16, uw[i] >> 16)) << 16);
  *reinterpret_cast<uint4*>(activated + pair * shard_intermediate + 8 * c8) =
      make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

// W4A16TopKSumKernel (acc = 0.0; acc += fc2 of route 0..5) of one token, 8
// columns per thread, into BF16 rows (with shared: the decode's local combine
// ffn_add_shared_bf16, bf16(bf16(sum) + shared)) or into FP32 rows (the
// decode's bf16_to_fp32 widening of the BF16 sum).
template <bool Fp32Out>
__global__ void __launch_bounds__(256) routed_sum_kernel(
    const __nv_bfloat16* __restrict__ fc2, const __nv_bfloat16* __restrict__ shared,
    void* __restrict__ out, long long chunks) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= chunks) return;
  const long long token = index / (hidden / 8);
  const int c8 = static_cast<int>(index % (hidden / 8));
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0F;
#pragma unroll
  for (int s = 0; s < top_k; ++s) {
    const uint4 v =
        *reinterpret_cast<const uint4*>(fc2 + (token * top_k + s) * hidden + 8 * c8);
    const unsigned w[4]{v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] = __fadd_rn(acc[2 * i], bf16_bits(w[i], 0));
      acc[2 * i + 1] = __fadd_rn(acc[2 * i + 1], bf16_bits(w[i], 1));
    }
  }
  if constexpr (Fp32Out) {
    float* row = static_cast<float*>(out) + token * hidden + 8 * c8;
    *reinterpret_cast<float4*>(row) = make_float4(bf16_round(acc[0]), bf16_round(acc[1]),
                                                  bf16_round(acc[2]), bf16_round(acc[3]));
    *reinterpret_cast<float4*>(row + 4) = make_float4(bf16_round(acc[4]), bf16_round(acc[5]),
                                                      bf16_round(acc[6]), bf16_round(acc[7]));
  } else {
    float value[8];
    if (shared) {
      const uint4 v = *reinterpret_cast<const uint4*>(shared + token * hidden + 8 * c8);
      const unsigned w[4]{v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        value[2 * i] = __fadd_rn(bf16_round(acc[2 * i]), bf16_bits(w[i], 0));
        value[2 * i + 1] = __fadd_rn(bf16_round(acc[2 * i + 1]), bf16_bits(w[i], 1));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) value[i] = acc[i];
    }
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      packed[i] =
          static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(value[2 * i]))) |
          (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(value[2 * i + 1])))
           << 16);
    *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out) + token * hidden + 8 * c8) =
        make_uint4(packed[0], packed[1], packed[2], packed[3]);
  }
}

// graph_glue.cu ffn_add_shared_bf16 over rows (8 columns per thread).
__global__ void __launch_bounds__(256) add_shared_kernel(
    const __nv_bfloat16* __restrict__ routed, const __nv_bfloat16* __restrict__ shared,
    __nv_bfloat16* __restrict__ out, long long chunks) {
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= chunks) return;
  const uint4 r = *reinterpret_cast<const uint4*>(routed + 8 * index);
  const uint4 s = *reinterpret_cast<const uint4*>(shared + 8 * index);
  const unsigned rw[4]{r.x, r.y, r.z, r.w}, sw[4]{s.x, s.y, s.z, s.w};
  unsigned packed[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat16 lo =
        __float2bfloat16_rn(__fadd_rn(bf16_bits(rw[i], 0), bf16_bits(sw[i], 0)));
    const __nv_bfloat16 hi =
        __float2bfloat16_rn(__fadd_rn(bf16_bits(rw[i], 1), bf16_bits(sw[i], 1)));
    packed[i] = static_cast<unsigned>(__bfloat16_as_ushort(lo)) |
                (static_cast<unsigned>(__bfloat16_as_ushort(hi)) << 16);
  }
  *reinterpret_cast<uint4*>(out + 8 * index) = make_uint4(packed[0], packed[1], packed[2],
                                                          packed[3]);
}

// ---------------------------------------------------------------------------
// act_quant over rows: one warp per (row, 128-column block); max is
// order-independent and x / 2^k exact, so any lane assignment reproduces the
// admitted act_quant_kernel bytes (quant_hidden / quant_swiglu_tp2 cubins).

__global__ void __launch_bounds__(256) act_quant_rows_kernel(
    const __nv_bfloat16* __restrict__ x, int rows, int columns,
    std::uint8_t* __restrict__ fp8, std::uint8_t* __restrict__ scales) {
  const int blocks = columns / 128;
  const long long index = static_cast<long long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (index >= static_cast<long long>(rows) * blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const long long row = index / blocks;
  const int block = static_cast<int>(index % blocks);
  const std::size_t offset = static_cast<std::size_t>(row) * columns + block * 128 + lane * 4;
  const uint2 raw = *reinterpret_cast<const uint2*>(x + offset);
  const float value[4]{bf16_bits(raw.x, 0), bf16_bits(raw.x, 1),
                       bf16_bits(raw.y, 0), bf16_bits(raw.y, 1)};
  mirage_v4_prefill::quant_block4(value, reinterpret_cast<unsigned*>(fp8 + offset),
                                  scales + row * blocks + block, lane);
}

__global__ void __launch_bounds__(256) swiglu_quant_rows_kernel(
    const __nv_bfloat16* __restrict__ gate_up, int rows, int columns,
    std::uint8_t* __restrict__ fp8, std::uint8_t* __restrict__ scales) {
  const int blocks = columns / 128;
  const long long index = static_cast<long long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (index >= static_cast<long long>(rows) * blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const long long row = index / blocks;
  const int block = static_cast<int>(index % blocks);
  const std::size_t base = static_cast<std::size_t>(row) * 2 * columns + block * 128 + lane * 4;
  const uint2 gate = *reinterpret_cast<const uint2*>(gate_up + base);
  const uint2 up = *reinterpret_cast<const uint2*>(gate_up + base + columns);
  const float value[4]{
      bf16_round(swiglu(bf16_bits(gate.x, 0), bf16_bits(up.x, 0))),
      bf16_round(swiglu(bf16_bits(gate.x, 1), bf16_bits(up.x, 1))),
      bf16_round(swiglu(bf16_bits(gate.y, 0), bf16_bits(up.y, 0))),
      bf16_round(swiglu(bf16_bits(gate.y, 1), bf16_bits(up.y, 1)))};
  const std::size_t offset = static_cast<std::size_t>(row) * columns + block * 128 + lane * 4;
  mirage_v4_prefill::quant_block4(value, reinterpret_cast<unsigned*>(fp8 + offset),
                                  scales + row * blocks + block, lane);
}

unsigned blocks_for(long long items, int per_block) {
  return static_cast<unsigned>((items + per_block - 1) / per_block);
}

cudaError_t prepare_twin() noexcept {
  cudaError_t status = cudaFuncSetAttribute(
      twin_gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, twin_smem);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(twin_gemm_kernel<false>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, twin_smem);
  return status;
}

template <bool Fc1>
cudaError_t launch_twin(const TwinArgs& args, int rows, cudaStream_t stream) noexcept {
  static const cudaError_t prepared = prepare_twin();  // once per process
  if (prepared != cudaSuccess) return prepared;
  const dim3 grid(Fc1 ? 2 * shard_intermediate / 128 : hidden / 128,
                  static_cast<unsigned>(max_twin_tiles(rows)));
  twin_gemm_kernel<Fc1><<<grid, twin_threads, twin_smem, stream>>>(args);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// FFN workspace (one layout for the layer entry and every seam entry).

constexpr int max_prefill_rows = 65536;
constexpr std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

struct Workspace {
  float* logits{};              // [M][256]
  std::int32_t* ids{};          // [M][6]   Router IDs (layer entry)
  float* weights{};             // [M][6]
  std::int32_t* safe_ids{};     // [M][6]   checked routes
  float* safe_weights{};        // [M][6]
  std::uint32_t* status{};      // layer entry's status word when the caller has none
  std::uint32_t* snapshot{};    // status at checked_routes launch
  RoutedGroups groups{};
  __nv_bfloat16* fc{};          // fc1 [P][2048], then fc2 [P][4096]
  __nv_bfloat16* activated{};   // [P][1024]
  std::uint8_t* xq{};           // [M][4096]
  std::uint8_t* xq_scale{};     // [M][32]
  __nv_bfloat16* gate_up{};     // [M][2048]
  std::uint8_t* act{};          // [M][1024]
  std::uint8_t* act_scale{};    // [M][8]
  __nv_bfloat16* shared{};      // [M][4096]
};

// Binds the workspace pointers at `base` (0: offsets only); returns its size.
std::size_t carve(int rows, std::uintptr_t base, Workspace& w) {
  const std::size_t m = static_cast<std::size_t>(rows), pairs = m * top_k;
  std::size_t offset = 0;
  auto take = [&](auto*& pointer, std::size_t bytes) {
    pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(base + offset);
    offset += align256(bytes);
  };
  take(w.logits, m * experts * 4);
  take(w.ids, pairs * 4);
  take(w.weights, pairs * 4);
  take(w.safe_ids, pairs * 4);
  take(w.safe_weights, pairs * 4);
  take(w.status, 4);
  take(w.snapshot, 4);
  take(w.groups.counts, route_groups * 4);
  take(w.groups.cursors, route_groups * 4);
  take(w.groups.sorted_pairs, pairs * 4);
  take(w.groups.tiles, static_cast<std::size_t>(max_twin_tiles(rows)) * 16);
  take(w.groups.tile_count, 4);
  take(w.fc, pairs * hidden * 2);
  take(w.activated, pairs * shard_intermediate * 2);
  take(w.xq, m * hidden);
  take(w.xq_scale, m * (hidden / 128));
  take(w.gate_up, m * 2 * shard_intermediate * 2);
  take(w.act, m * shard_intermediate);
  take(w.act_scale, m * (shard_intermediate / 128));
  take(w.shared, m * hidden * 2);
  return offset;
}

bool bind(int rows, void* base, unsigned long long bytes, Workspace& w) {
  if (rows <= 0 || rows > max_prefill_rows || !base ||
      reinterpret_cast<std::uintptr_t>(base) % 256)
    return false;
  Workspace probe{};
  if (bytes < carve(rows, 0, probe)) return false;
  carve(rows, reinterpret_cast<std::uintptr_t>(base), w);
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Stage entry points.

cudaError_t router_logits_rows(const float* weight, const __nv_bfloat16* x, float* logits,
                               int rows, cudaStream_t stream) noexcept {
  if (rows <= 0 || !weight || !x || !logits) return cudaErrorInvalidValue;
  const dim3 grid(experts / gemv_cta_experts, blocks_for(rows, gemv_cta_rows));
  router_gemv_rows_kernel<<<grid, gemv_warps * 32, 0, stream>>>(weight, x, logits, rows);
  return cudaGetLastError();
}

cudaError_t select_learned(const float* logits, const float* bias, int rows,
                           std::int32_t* ids, float* weights, cudaStream_t stream) noexcept {
  if (rows <= 0 || !logits || !bias || !ids || !weights) return cudaErrorInvalidValue;
  select_learned_kernel<<<rows, experts, 0, stream>>>(logits, bias, ids, weights);
  return cudaGetLastError();
}

cudaError_t select_hash(const float* logits, const std::int64_t* table,
                        const std::int64_t* tokens, int rows, std::int32_t* ids,
                        float* weights, cudaStream_t stream) noexcept {
  if (rows <= 0 || !logits || !table || !tokens || !ids || !weights)
    return cudaErrorInvalidValue;
  select_hash_kernel<<<rows, 32, 0, stream>>>(logits, table, tokens, ids, weights);
  return cudaGetLastError();
}

cudaError_t checked_routes(const std::int32_t* ids, const float* weights, int rows,
                           std::int32_t* safe_ids, float* safe_weights,
                           std::uint32_t* status, std::uint32_t* snapshot,
                           cudaStream_t stream) noexcept {
  if (rows <= 0 || !ids || !weights || !safe_ids || !safe_weights || !status || !snapshot)
    return cudaErrorInvalidValue;
  status_snapshot_kernel<<<1, 1, 0, stream>>>(status, snapshot);
  checked_routes_kernel<<<blocks_for(rows, 256), 256, 0, stream>>>(
      ids, weights, rows, safe_ids, safe_weights, status, snapshot);
  return cudaGetLastError();
}

cudaError_t group_routes(const std::int32_t* ids, int rows, const RoutedGroups& groups,
                         cudaStream_t stream) noexcept {
  if (rows <= 0 || !ids || !groups.counts || !groups.cursors || !groups.sorted_pairs ||
      !groups.tiles || !groups.tile_count)
    return cudaErrorInvalidValue;
  const int pairs = rows * top_k;
  cudaError_t status =
      cudaMemsetAsync(groups.counts, 0, route_groups * sizeof(std::int32_t), stream);
  if (status != cudaSuccess) return status;
  route_count_kernel<<<blocks_for(pairs, 256), 256, 0, stream>>>(ids, pairs, groups.counts);
  route_scan_kernel<<<1, scan_threads, 0, stream>>>(
      groups.counts, groups.cursors, reinterpret_cast<int4*>(groups.tiles), groups.tile_count);
  route_place_kernel<<<blocks_for(pairs, 256), 256, 0, stream>>>(ids, pairs, groups.cursors,
                                                                  groups.sorted_pairs);
  return cudaGetLastError();
}

cudaError_t routed_fc1(const PackedShard& shard, const RoutedGroups& groups,
                       const __nv_bfloat16* x, int rows, __nv_bfloat16* fc1,
                       cudaStream_t stream) noexcept {
  if (rows <= 0 || !shard.w13 || !shard.w13_scale || !shard.w13_global || !x || !fc1 ||
      !groups.sorted_pairs || !groups.tiles || !groups.tile_count)
    return cudaErrorInvalidValue;
  const TwinArgs args{shard.w13, shard.w13_scale, shard.w13_global,
                      reinterpret_cast<const int4*>(groups.tiles), groups.tile_count,
                      groups.sorted_pairs, x, nullptr, fc1};
  return launch_twin<true>(args, rows, stream);
}

cudaError_t routed_activation(const __nv_bfloat16* fc1, int rows, __nv_bfloat16* activated,
                              cudaStream_t stream) noexcept {
  if (rows <= 0 || !fc1 || !activated) return cudaErrorInvalidValue;
  const long long chunks = static_cast<long long>(rows) * top_k * (shard_intermediate / 8);
  twin_activation_kernel<<<blocks_for(chunks, 256), 256, 0, stream>>>(fc1, activated, chunks);
  return cudaGetLastError();
}

cudaError_t routed_fc2(const PackedShard& shard, const RoutedGroups& groups,
                       const __nv_bfloat16* activated, const float* route_weights,
                       int rows, __nv_bfloat16* fc2, cudaStream_t stream) noexcept {
  if (rows <= 0 || !shard.w2 || !shard.w2_scale || !shard.w2_global || !activated ||
      !route_weights || !fc2 || !groups.sorted_pairs || !groups.tiles || !groups.tile_count)
    return cudaErrorInvalidValue;
  const TwinArgs args{shard.w2, shard.w2_scale, shard.w2_global,
                      reinterpret_cast<const int4*>(groups.tiles), groups.tile_count,
                      groups.sorted_pairs, activated, route_weights, fc2};
  return launch_twin<false>(args, rows, stream);
}

cudaError_t routed_sum(const __nv_bfloat16* fc2, const __nv_bfloat16* shared, int rows,
                       void* out, bool fp32_out, cudaStream_t stream) noexcept {
  if (rows <= 0 || !fc2 || !out || (fp32_out && shared)) return cudaErrorInvalidValue;
  const long long chunks = static_cast<long long>(rows) * (hidden / 8);
  if (fp32_out)
    routed_sum_kernel<true><<<blocks_for(chunks, 256), 256, 0, stream>>>(fc2, nullptr, out,
                                                                          chunks);
  else
    routed_sum_kernel<false><<<blocks_for(chunks, 256), 256, 0, stream>>>(fc2, shared, out,
                                                                           chunks);
  return cudaGetLastError();
}

cudaError_t add_shared_rows(const __nv_bfloat16* routed, const __nv_bfloat16* shared,
                            int rows, __nv_bfloat16* out, cudaStream_t stream) noexcept {
  if (rows <= 0 || !routed || !shared || !out) return cudaErrorInvalidValue;
  const long long chunks = static_cast<long long>(rows) * (hidden / 8);
  add_shared_kernel<<<blocks_for(chunks, 256), 256, 0, stream>>>(routed, shared, out, chunks);
  return cudaGetLastError();
}

cudaError_t act_quant_rows(const __nv_bfloat16* x, int rows, int columns,
                           std::uint8_t* fp8, std::uint8_t* scales,
                           cudaStream_t stream) noexcept {
  if (rows <= 0 || columns <= 0 || columns % 128 || !x || !fp8 || !scales)
    return cudaErrorInvalidValue;
  const long long warps = static_cast<long long>(rows) * (columns / 128);
  act_quant_rows_kernel<<<blocks_for(warps, 8), 256, 0, stream>>>(x, rows, columns, fp8,
                                                                   scales);
  return cudaGetLastError();
}

cudaError_t swiglu_quant_rows(const __nv_bfloat16* gate_up, int rows, int columns,
                              std::uint8_t* fp8, std::uint8_t* scales,
                              cudaStream_t stream) noexcept {
  if (rows <= 0 || columns <= 0 || columns % 128 || !gate_up || !fp8 || !scales)
    return cudaErrorInvalidValue;
  const long long warps = static_cast<long long>(rows) * (columns / 128);
  swiglu_quant_rows_kernel<<<blocks_for(warps, 8), 256, 0, stream>>>(gate_up, rows, columns,
                                                                     fp8, scales);
  return cudaGetLastError();
}

namespace {

#define MIRAGE_TRY(expr)                                        \
  do {                                                          \
    const cudaError_t mirage_status_ = (expr);                  \
    if (mirage_status_ != cudaSuccess) return mirage_status_;   \
  } while (0)

cudaError_t router_rows(const float* weight, const float* bias, const std::int64_t* table,
                        const __nv_bfloat16* x, const std::int64_t* tokens, int rows,
                        std::int32_t* ids, float* weights, const Workspace& w,
                        cudaStream_t stream) noexcept {
  MIRAGE_TRY(router_logits_rows(weight, x, w.logits, rows, stream));
  return table ? select_hash(w.logits, table, tokens, rows, ids, weights, stream)
               : select_learned(w.logits, bias, rows, ids, weights, stream);
}

cudaError_t routed_rows(const PackedShard& shard, const __nv_bfloat16* x,
                        const std::int32_t* ids, const float* weights, int rows,
                        std::uint32_t* status, const __nv_bfloat16* shared, void* out,
                        bool fp32_out, const Workspace& w, cudaStream_t stream) noexcept {
  MIRAGE_TRY(checked_routes(ids, weights, rows, w.safe_ids, w.safe_weights, status, w.snapshot,
                            stream));
  MIRAGE_TRY(group_routes(w.safe_ids, rows, w.groups, stream));
  // fc1 is dead once activated, so fc2 reuses its buffer.
  MIRAGE_TRY(routed_fc1(shard, w.groups, x, rows, w.fc, stream));
  MIRAGE_TRY(routed_activation(w.fc, rows, w.activated, stream));
  MIRAGE_TRY(routed_fc2(shard, w.groups, w.activated, w.safe_weights, rows, w.fc, stream));
  return routed_sum(w.fc, shared, rows, out, fp32_out, stream);
}

cudaError_t shared_rows(const MirageV4SharedHalfV1& half, const __nv_bfloat16* x,
                        const std::uint8_t* x_fp8, const std::uint8_t* x_scale, int rows,
                        __nv_bfloat16* out, const Workspace& w, cudaStream_t stream) noexcept {
  // shared_plugin.cpp's TP2 offsets: rank planes of w1/w3 (or [w1_r; w3_r]) and w2.
  constexpr std::size_t half_rows = shard_intermediate;
  const std::size_t r = static_cast<std::size_t>(half.rank);
  if (!x_fp8) {
    MIRAGE_TRY(act_quant_rows(x, rows, hidden, w.xq, w.xq_scale, stream));
    x_fp8 = w.xq;
    x_scale = w.xq_scale;
  }
  const auto* w1 = static_cast<const std::uint8_t*>(half.w1);
  const auto* s1 = static_cast<const std::uint8_t*>(half.s1);
  if (half.w3) {
    MIRAGE_TRY(mirage_deepseek_v4_prefill_fp8_gemm(
        x_fp8, w1 + r * half_rows * hidden, w.gate_up, x_scale, s1 + r * 8 * 32, rows, 1024,
        hidden, hidden, 2048, 32, 0, stream));
    MIRAGE_TRY(mirage_deepseek_v4_prefill_fp8_gemm(
        x_fp8, static_cast<const std::uint8_t*>(half.w3) + r * half_rows * hidden,
        w.gate_up + 1024, x_scale, static_cast<const std::uint8_t*>(half.s3) + r * 8 * 32,
        rows, 1024, hidden, hidden, 2048, 32, 0, stream));
  } else {
    MIRAGE_TRY(mirage_deepseek_v4_prefill_fp8_gemm(
        x_fp8, w1 + r * 2 * half_rows * hidden, w.gate_up, x_scale, s1 + r * 16 * 32, rows,
        2048, hidden, hidden, 2048, 32, 0, stream));
  }
  MIRAGE_TRY(swiglu_quant_rows(w.gate_up, rows, 1024, w.act, w.act_scale, stream));
  return mirage_deepseek_v4_prefill_fp8_gemm(
      w.act, static_cast<const std::uint8_t*>(half.w2) + r * hidden * half_rows, out,
      w.act_scale, static_cast<const std::uint8_t*>(half.s2) + r * 32 * 8, rows, hidden, 1024,
      1024, hidden, 8, 0, stream);
}

PackedShard packed(const MirageV4RoutedShardV1& s) noexcept {
  return {static_cast<const std::uint32_t*>(s.w13), static_cast<const std::uint8_t*>(s.w13_scale),
          s.w13_global, static_cast<const std::uint32_t*>(s.w2),
          static_cast<const std::uint8_t*>(s.w2_scale), s.w2_global};
}
bool shard_ok(const MirageV4RoutedShardV1* s) noexcept {
  return s && s->w13 && s->w13_scale && s->w13_global && s->w2 && s->w2_scale && s->w2_global;
}
bool half_ok(const MirageV4SharedHalfV1* h) noexcept {
  return h && h->w1 && h->s1 && h->w2 && h->s2 && (h->w3 == nullptr) == (h->s3 == nullptr) &&
         (h->rank == 0 || h->rank == 1);
}

}  // namespace
}  // namespace mirage::backends::deepseek_v4_ffn::prefill

// ---------------------------------------------------------------------------
// Plain C entries (prefill_ffn.hpp).

namespace pf = mirage::backends::deepseek_v4_ffn::prefill;

extern "C" unsigned long long mirage_deepseek_v4_prefill_ffn_workspace(int rows) {
  if (rows <= 0 || rows > pf::max_prefill_rows) return 0;
  pf::Workspace unused{};
  return pf::carve(rows, 0, unused);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_ffn_prepare() {
  const cudaError_t status = pf::prepare_twin();
  return status == cudaSuccess ? mirage_deepseek_v4_prefill_fp8_gemm_prepare() : status;
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_router_rows(
    const float* router_weight, const float* router_bias, const long long* tid2eid,
    const void* ffn_input, const long long* tokens, int rows, int* ids, float* weights,
    void* workspace, unsigned long long workspace_bytes, cudaStream_t stream) {
  pf::Workspace w{};
  if (!router_weight || (tid2eid ? !tokens : !router_bias) || !ffn_input || !ids || !weights ||
      !pf::bind(rows, workspace, workspace_bytes, w))
    return cudaErrorInvalidValue;
  return pf::router_rows(router_weight, router_bias,
                         reinterpret_cast<const std::int64_t*>(tid2eid),
                         static_cast<const __nv_bfloat16*>(ffn_input),
                         reinterpret_cast<const std::int64_t*>(tokens), rows, ids, weights, w,
                         stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_routed_rows(
    const MirageV4RoutedShardV1* shard, const void* ffn_input, const int* ids,
    const float* weights, int rows, unsigned* status, const void* shared, void* partial,
    int fp32_partial, void* workspace, unsigned long long workspace_bytes, cudaStream_t stream) {
  pf::Workspace w{};
  if (!pf::shard_ok(shard) || !ffn_input || !ids || !weights || !status || !partial ||
      (fp32_partial && shared) || !pf::bind(rows, workspace, workspace_bytes, w))
    return cudaErrorInvalidValue;
  return pf::routed_rows(pf::packed(*shard), static_cast<const __nv_bfloat16*>(ffn_input), ids,
                         weights, rows, status, static_cast<const __nv_bfloat16*>(shared),
                         partial, fp32_partial != 0, w, stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_shared_rows(
    const MirageV4SharedHalfV1* half, const void* ffn_input, const void* ffn_fp8,
    const void* ffn_scale, int rows, void* out, void* workspace,
    unsigned long long workspace_bytes, cudaStream_t stream) {
  pf::Workspace w{};
  if (!pf::half_ok(half) || !ffn_input || !out || (ffn_fp8 == nullptr) != (ffn_scale == nullptr) ||
      !pf::bind(rows, workspace, workspace_bytes, w))
    return cudaErrorInvalidValue;
  return pf::shared_rows(*half, static_cast<const __nv_bfloat16*>(ffn_input),
                         static_cast<const std::uint8_t*>(ffn_fp8),
                         static_cast<const std::uint8_t*>(ffn_scale), rows,
                         static_cast<__nv_bfloat16*>(out), w, stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_combine_rows(const void* routed,
                                                               const void* shared, int rows,
                                                               void* out, cudaStream_t stream) {
  return pf::add_shared_rows(static_cast<const __nv_bfloat16*>(routed),
                             static_cast<const __nv_bfloat16*>(shared), rows,
                             static_cast<__nv_bfloat16*>(out), stream);
}

extern "C" cudaError_t mirage_deepseek_v4_prefill_ffn(const MirageV4PrefillFfnV1* a,
                                                      cudaStream_t stream) {
  pf::Workspace w{};
  if (!a || !a->ffn_input || !a->y || !a->router_weight ||
      (a->tid2eid ? !a->tokens : !a->router_bias) || !pf::shard_ok(&a->routed) ||
      !pf::half_ok(&a->shared) || (a->ffn_fp8 == nullptr) != (a->ffn_scale == nullptr) ||
      !pf::bind(a->rows, a->workspace, a->workspace_bytes, w))
    return cudaErrorInvalidValue;
  const int m = a->rows;
  const auto* x = static_cast<const __nv_bfloat16*>(a->ffn_input);
  auto* y = static_cast<__nv_bfloat16*>(a->y);
  std::uint32_t* status = a->status ? a->status : w.status;
  if (!a->status) MIRAGE_TRY(cudaMemsetAsync(w.status, 0, 4, stream));
  // The decode's node order within the layer: shared half, Router, routed
  // Experts with the local combine fused into the Top-K sum, reduction.
  MIRAGE_TRY(pf::shared_rows(a->shared, x, static_cast<const std::uint8_t*>(a->ffn_fp8),
                             static_cast<const std::uint8_t*>(a->ffn_scale), m, w.shared, w,
                             stream));
  MIRAGE_TRY(pf::router_rows(a->router_weight, a->router_bias,
                             reinterpret_cast<const std::int64_t*>(a->tid2eid), x,
                             reinterpret_cast<const std::int64_t*>(a->tokens), m, w.ids,
                             w.weights, w, stream));
  MIRAGE_TRY(pf::routed_rows(pf::packed(a->routed), x, w.ids, w.weights, m, status, w.shared, y,
                             false, w, stream));
  if (a->all_reduce_bf16 &&
      !a->all_reduce_bf16(a->tp_opaque, y, y, static_cast<std::size_t>(m) * pf::hidden, stream))
    return cudaErrorUnknown;
  return cudaSuccess;
}
#undef MIRAGE_TRY

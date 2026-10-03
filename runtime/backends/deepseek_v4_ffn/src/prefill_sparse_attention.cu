// M-query (prefill) twin of the admitted local-head (TP2) TileLang sparse
// Attention cubin (reports/deepseek-v4-0731-vllm-parity-20260927/sparse-tp2,
// entry sparse_attn_kernel__kernel: 32 heads x 512, 16-index chunks, grid (m, b)).
// For every query row the output bytes equal the cubin's at grid (M, 1).
//
// Arithmetic contract (the same as src/sparse_attention.cu, read off the
// admitted SASS), per query and head h:
//   S[j]  = chain of 32 mma.m16n8k16.row.col.f32.bf16.bf16.f32 over dims
//           16ki..16ki+15 (natural k slots, ki = 0..31), C seeded with 0
//           (idx != -1) or -inf (idx == -1); K rows zero unless the index
//           addresses a row; then S[j] = S[j] * 0x3d3504f3 (FMUL).
//   per 16-index chunk t, in order:
//     m'    = max(m, S[0..15])                          (order-free)
//     scale = expf(m - m'),  p[j] = expf(S[j] - m')     (libdevice sequence,
//             final FMUL materialized)
//     sum   = ((L0 + L0') + (L2 + L2')) + ((L1 + L1') + (L3 + L3')),
//             Lt = (0 + p[2t]) + p[2t+1], Lt' = (0 + p[8+2t]) + p[9+2t]
//     l     = fma(scale, l, sum)
//     O[d]  = mma(C = O[d] * scale, A = bf16_rn(p[0..15]), B = V[0..15][d])
//   final: l = fma(2^k, ex2(r), l) for expf(sink[h] - m), out = bf16_rn(O / l).
//
// Schedules (all exact by construction, see the decode twin for the proofs;
// prefill_sparse_attention_test checks each against the cubin byte for byte):
//  * one CTA of 8 warps per query, all 32 heads (K and V are the same rows, so
//    each KV row is gathered once per query); KV chunks stream through a
//    ring of shared-memory stages (16 rows x 1 KB per chunk).
//  * v4 (default, see its section): producer/consumer pipeline without
//    CTA-wide barriers: one output warp gathers each chunk's rows
//    (warp-contiguous cp.async, indices loaded a chunk ahead) into a 5-stage
//    mbarrier ring; score warps run two independent chains each (both 8-key
//    tiles of a chunk); the output warps' softmax of chunk t + 1 overlaps
//    their P V MMAs of chunk t; the next wave's Q rows and lists are
//    prefetched into L2. v3 (warps 0-3 score chains of chunk t, warps 4-7 softmax + O tiles
//    of chunk t - 1, one CTA barrier per chunk), v1 (score chains, one-warp
//    softmax, O update per chunk, Q in shared memory) and v2 (v1 pipelined)
//    are kept for A/B.
//  * an 8-key tile whose indices are all -1 is not computed (scores -inf; for
//    a head with non-finite q the output is NaN either way); a run of chunks
//    whose 16 indices are all -1 applies O = mma(O * scale, 0, 0) once
//    (scale is 1 or NaN inside the run, and mma(x, 0, 0) == x + 0 is
//    idempotent).
//  * per-query list lengths (query_topk) give each query its own chunk count,
//    i.e. its own decode launch (M1's decode-equivalent contract).
//  * mirage_deepseek_v4_prefill_sparse_attention_woa: the v4 kernel with the
//    serving WO-A input quant (inverse RoPE + FP8/UE8M0, the frozen Triton
//    cubin's arithmetic, prefill_woa_quant.cuh) applied in its epilogue.
#include "prefill_woa_quant.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int kHeads = 32;
constexpr int kDim = 512;
constexpr int kRowBytes = kDim * 2;
constexpr int kThreads = 256;
constexpr int kChunk = 16;
constexpr int kStages = 3;
constexpr int kScoreStride = 20;  // floats per head row of the score tile
constexpr int kPStride = 24;      // bf16 per head row of the P tile (48 bytes)

constexpr int kOffQ = 0;
constexpr int kOffKv = kOffQ + kHeads * kRowBytes;                       // 32768
constexpr int kOffScores = kOffKv + kStages * kChunk * kRowBytes;        // + 49152
constexpr int kOffP = kOffScores + kHeads * kScoreStride * 4;
constexpr int kOffScale = kOffP + kHeads * kPStride * 2;
constexpr int kOffL = kOffScale + kHeads * 4;
constexpr int kOffIdx = kOffL + kHeads * 4;
constexpr int kOffLive = kOffIdx + kStages * kChunk * 4;
constexpr int kSmem = (kOffLive + kStages * 4 + 15) & ~15;
static_assert(kSmem <= 101376);

// ---------------------------------------------------------------- PTX helpers
__device__ __forceinline__ unsigned smem_addr(const void* pointer) {
  return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Pending> __device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending) : "memory");
}
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
__device__ __forceinline__ void ldsm_x4_trans(unsigned (&r)[4], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
// cute::SM80_16x8x16_F32BF16BF16F32_TN, the atom TileLang's mma_sync emits.
__device__ __forceinline__ void mma(float (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                    unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
      "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_sub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_mul(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_fma(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float f_max(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float f_div(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
// The libdevice expf of the admitted cubin, split before its final multiply.
struct ExpParts {
  float two_k, e;
};
__device__ __forceinline__ ExpParts exp_parts(float x) {
  float t, j, k, r, e;
  asm("fma.rn.sat.f32 %0, %1, 0f3BBB989D, 0f3F000000;" : "=f"(t) : "f"(x));
  asm("fma.rm.f32 %0, %1, 0f437C0000, 0f4B400001;" : "=f"(j) : "f"(t));
  asm("add.rn.f32 %0, %1, 0fCB40007F;" : "=f"(k) : "f"(j));
  asm("fma.rn.f32 %0, %1, 0f3FB8AA3B, %2;" : "=f"(r) : "f"(x), "f"(-k));
  asm("fma.rn.f32 %0, %1, 0f32A57060, %2;" : "=f"(r) : "f"(x), "f"(r));
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(r));
  return {__int_as_float(__float_as_int(j) << 23), e};
}
__device__ __forceinline__ float ref_expf(float x) {
  const ExpParts parts = exp_parts(x);
  return f_mul(parts.two_k, parts.e);
}
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }

// Row address of an index: the reference's `idx != -1 && 0 <= idx < n` for the
// flat layout; ring / chunk / compressed bases for the prefill layout.
struct Rows {
  const unsigned char* flat;  // flat: kv; prefill: ring
  const unsigned char* chunk;
  const unsigned char* compressed;
  int n;  // flat: rows; prefill: chunk rows
  bool is_flat;
  __device__ __forceinline__ const unsigned char* row(int index) const {
    if (index < 0) return nullptr;
    if (is_flat) return index < n ? flat + static_cast<std::size_t>(index) * kRowBytes : nullptr;
    if (index < 128) return flat + static_cast<std::size_t>(index) * kRowBytes;
    if (index - 128 < n) return chunk + static_cast<std::size_t>(index - 128) * kRowBytes;
    return compressed + (static_cast<std::size_t>(index) - 128 - static_cast<std::size_t>(n)) *
                            kRowBytes;
  }
};

// ------------------------------------------------- fused WO-A quant epilogue
// The serving decode quantizes the sparse output o (BF16 [32][512] per token)
// with the frozen Triton cubin (prefill_woa_quant.cuh): inverse RoPE of dims
// 448..511 at the token's position, then FP8 E4M3 per (head, 128-dim block)
// with a UE8M0 scale. The fused epilogue applies exactly that to the BF16
// values bf16_rn(O / l) the plain epilogue would store, from the O tiles in
// registers, and writes the FP8 row and scale words instead of o.
struct WoaOut {
  const float* cos_sin;  // cos of pair j at [p * cs_stride + j], sin at + 32
  long long cs_stride;
  int position_base;     // query r is at position position_base + r
  unsigned char* fp8;    // [rows][32][512] E4M3 (= [rows][4 groups][4096])
  int* scale;            // head h, query r at [h * scale_stride + r], block b in byte b
  int scale_stride;
  int pad_rows;          // words rows .. rows + pad_rows - 1 of every head are set to 0
  int rows;
};
constexpr int kWoaStageBytes = kHeads * kDim;  // 16 KB FP8 staging

// One output warp's 16 heads (h0 = 16 ht + g: acc[j][0..1]; h1 = h0 + 8:
// acc[j][2..3]) x 256 columns (256 half + 8 j + 2 t4 + {0, 1}): quantize into
// the FP8 staging tile (head h, 16-byte chunk c at h * 512 + ((c ^ (h & 7)) <<
// 4)) and the scale bytes scale_s[4 h + block]. cs_s: the query's 64 cos/sin.
__device__ __forceinline__ void woa_quantize_tile(float (&acc)[32][4], float lf0, float lf1, int ht, int half,
                                                  int lane, const float* cs_s, unsigned stage,
                                                  unsigned char* scale_s) {
  using namespace mirage_woa;
  const int g = lane >> 2, t4 = lane & 3;
  const int h0 = ht * 16 + g, h1 = h0 + 8;
  // The BF16 output value, as the Triton quant reads it.
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    acc[j][0] = bf16_to_f32(bf16_rn(f_div(acc[j][0], lf0)));
    acc[j][1] = bf16_to_f32(bf16_rn(f_div(acc[j][1], lf0)));
    acc[j][2] = bf16_to_f32(bf16_rn(f_div(acc[j][2], lf1)));
    acc[j][3] = bf16_to_f32(bf16_rn(f_div(acc[j][3], lf1)));
  }
  if (half == 1) {  // columns 448..511: j = 24..31, rotary pair 4 (j - 24) + t4
#pragma unroll
    for (int j = 24; j < 32; ++j) {
      const int pair = 4 * (j - 24) + t4;
      const float c = cs_s[pair], s = cs_s[32 + pair];
      inv_rope(acc[j][0], acc[j][1], c, s);
      inv_rope(acc[j][2], acc[j][3], c, s);
    }
  }
#pragma unroll
  for (int bb = 0; bb < 2; ++bb) {  // 128-dim block 2 half + bb: j = 16 bb .. 16 bb + 15
    float a0 = 0.0F, a1 = 0.0F;
#pragma unroll
    for (int j = 16 * bb; j < 16 * bb + 16; ++j) {
      a0 = fabs_max(a0, acc[j][0]);
      a0 = fabs_max(a0, acc[j][1]);
      a1 = fabs_max(a1, acc[j][2]);
      a1 = fabs_max(a1, acc[j][3]);
    }
    a0 = fmax_(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
    a1 = fmax_(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
    a0 = fmax_(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
    a1 = fmax_(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
    const float s0 = block_scale(a0), s1 = block_scale(a1);
    const Divisor d0 = divisor(s0), d1 = divisor(s1);
#pragma unroll
    for (int j = 16 * bb; j < 16 * bb + 16; ++j) {
      const int column = half * 256 + 8 * j + 2 * t4;
      const int chunk = column >> 4, within = column & 15;
      const unsigned q0 = quant_pair(acc[j][0], acc[j][1], d0), q1 = quant_pair(acc[j][2], acc[j][3], d1);
      asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(stage + h0 * kDim + ((chunk ^ (h0 & 7)) << 4) + within),
                   "h"(static_cast<unsigned short>(q0)));
      asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(stage + h1 * kDim + ((chunk ^ (h1 & 7)) << 4) + within),
                   "h"(static_cast<unsigned short>(q1)));
    }
    if (t4 == 0) {
      scale_s[4 * h0 + 2 * half + bb] = static_cast<unsigned char>(scale_byte(s0));
      scale_s[4 * h1 + 2 * half + bb] = static_cast<unsigned char>(scale_byte(s1));
    }
  }
}

// After every output warp's woa_quantize_tile (and a barrier among them): the
// 128 output threads (otid) store the query's FP8 row, its 32 scale words and
// the zero words of the padded tokens rows + query, rows + query + rows, ...
// (below rows + pad_rows).
__device__ __forceinline__ void woa_store(const WoaOut& woa, std::size_t query, int otid, unsigned stage,
                                          const unsigned char* scale_s) {
  auto* dst = reinterpret_cast<uint4*>(woa.fp8 + query * kWoaStageBytes);
#pragma unroll
  for (int i = 0; i < kWoaStageBytes / 16 / 128; ++i) {
    const int chunk = otid + 128 * i;  // 16-byte chunk of the 16 KB row
    const int h = chunk >> 5, c = chunk & 31;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(stage + h * kDim + ((c ^ (h & 7)) << 4)));
    dst[chunk] = v;
  }
  if (otid < kHeads) {
    const unsigned word = *reinterpret_cast<const unsigned*>(scale_s + 4 * otid);
    int* row = woa.scale + static_cast<std::size_t>(otid) * woa.scale_stride;
    row[query] = static_cast<int>(word);
    const std::size_t end = static_cast<std::size_t>(woa.rows) + static_cast<std::size_t>(woa.pad_rows);
    for (std::size_t pad = woa.rows + query; pad < end; pad += woa.rows) row[pad] = 0;
  }
}

__global__ void __launch_bounds__(kThreads, 1)
prefill_sparse_kernel(const float* __restrict__ sink, Rows rows, __nv_bfloat16* __restrict__ out,
                      const __nv_bfloat16* __restrict__ q, const int* __restrict__ idxs, int width,
                      int topk_all, const int* __restrict__ query_topk) {
  extern __shared__ __align__(128) unsigned char smem[];
  // This query's list length: query_topk[q] (clamped to the row) or topk.
  const int topk = query_topk ? min(max(__ldg(query_topk + blockIdx.x), 0), width) : topk_all;
  const int chunks = (topk + kChunk - 1) / kChunk;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const std::size_t query = blockIdx.x;
  const unsigned base = smem_addr(smem);
  const unsigned q_s = base + kOffQ, kv_s = base + kOffKv;
  float* scores = reinterpret_cast<float*>(smem + kOffScores);
  unsigned short* p_s = reinterpret_cast<unsigned short*>(smem + kOffP);
  float* scale_s = reinterpret_cast<float*>(smem + kOffScale);
  float* l_s = reinterpret_cast<float*>(smem + kOffL);
  int* idx_s = reinterpret_cast<int*>(smem + kOffIdx);
  int* live_s = reinterpret_cast<int*>(smem + kOffLive);
  const int* list = idxs + query * static_cast<std::size_t>(width);
  const void* dummy = q;

  // Q rows of this query: chunk c of head h at c ^ (h & 7).
  const auto* q_bytes = reinterpret_cast<const unsigned char*>(q + query * kHeads * kDim);
  for (int c = tid; c < kHeads * 64; c += kThreads) {
    const int h = c >> 6, ch = c & 63;
    cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16,
               true);
  }
  cp_commit();

  // Chunk t -> stage t % kStages: thread tid owns key tid / 16 (one index load)
  // and its 16-byte pieces 4 (tid % 16) .. +3 (64 contiguous bytes; measured
  // faster than warp-contiguous 512-byte pieces, which need four index loads
  // per thread); key row k, piece c at (c & ~7) | ((c ^ k) & 7). Positions >=
  // topk read as -1, like the reference.
  auto issue = [&](int t) {
    const int stage = t % kStages;
    const int key = tid >> 4, part = tid & 15;
    const int position = t * kChunk + key;
    const int index = position < topk ? __ldg(list + position) : -1;
    const unsigned char* row = rows.row(index);
    if (part == 0) idx_s[stage * kChunk + key] = index;
    const unsigned dst = kv_s + stage * kChunk * kRowBytes + key * kRowBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = part * 4 + i;
      cp_async16(dst + (((c & ~7) | ((c ^ key) & 7)) << 4), row ? row + c * 16 : dummy,
                 row != nullptr);
    }
  };
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < chunks) issue(s);
    cp_commit();
  }

  // Warp 4 keeps the softmax state of head `lane`.
  float m_run = neg_inf(), l_run = 0.0F;
  // Warps' O tiles: 16 heads (tile warp & 1) x 128 columns (block warp >> 1).
  const int hw = warp & 1, cb = warp >> 1;
  float acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.0F;
  bool previous_live = true;  // chunk -1 counts as live: a leading masked run starts at 0

  for (int t = 0; t < chunks; ++t) {
    cp_wait<kStages - 2>();
    __syncthreads();
    // The stage refilled here was last read by chunk t - 1, finished above.
    if (t + kStages - 1 < chunks) issue(t + kStages - 1);
    cp_commit();
    const int stage = t % kStages;
    const unsigned kv_stage = kv_s + stage * kChunk * kRowBytes;
    const int* chunk_idx = idx_s + stage * kChunk;

    // Scores: warp w < 4 owns heads 16 (w & 1) .., keys 8 (w >> 1) .. of the chunk.
    if (warp < 4) {
      const int tile_heads = warp & 1, tile_keys = warp >> 1;
      bool tile_live = false;
#pragma unroll
      for (int i = 0; i < 8; ++i) tile_live |= chunk_idx[tile_keys * 8 + i] != -1;
      float d[4];
      if (tile_live) {
        const int key0 = tile_keys * 8 + 2 * t4;
        const float seed0 = chunk_idx[key0] != -1 ? 0.0F : neg_inf();
        const float seed1 = chunk_idx[key0 + 1] != -1 ? 0.0F : neg_inf();
        d[0] = seed0;
        d[1] = seed1;
        d[2] = seed0;
        d[3] = seed1;
        const int kr = tile_keys * 8 + (lane & 7);
        const int qr = tile_heads * 16 + (lane & 15);
#pragma unroll
        for (int kp = 0; kp < 16; ++kp) {
          unsigned b[4];
          const int kch = 4 * kp + (lane >> 3);
          ldsm_x4(b, kv_stage + kr * kRowBytes + (((kch & ~7) | ((kch ^ kr) & 7)) << 4));
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            const int qch = 2 * (2 * kp + s) + (lane >> 4);
            unsigned a[4];
            ldsm_x4(a, q_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
            mma(d, a[0], a[1], a[2], a[3], b[2 * s], b[2 * s + 1]);
          }
        }
        const float scale = __int_as_float(0x3d3504f3);
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = f_mul(d[i], scale);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = neg_inf();
      }
      const int head = tile_heads * 16 + g;
      const int key = tile_keys * 8 + 2 * t4;
      *reinterpret_cast<float2*>(scores + head * kScoreStride + key) = make_float2(d[0], d[1]);
      *reinterpret_cast<float2*>(scores + (head + 8) * kScoreStride + key) = make_float2(d[2], d[3]);
    }
    __syncthreads();

    // Softmax recurrence of head `lane` for this chunk.
    if (warp == 4) {
      const float4* row = reinterpret_cast<const float4*>(scores + lane * kScoreStride);
      float sv[16];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 v = row[i];
        sv[4 * i] = v.x;
        sv[4 * i + 1] = v.y;
        sv[4 * i + 2] = v.z;
        sv[4 * i + 3] = v.w;
      }
      float m8[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) m8[j] = f_max(sv[j], sv[j + 8]);
#pragma unroll
      for (int j = 0; j < 4; ++j) m8[j] = f_max(m8[j], m8[j + 4]);
      const float cm = f_max(neg_inf(), f_max(f_max(m8[0], m8[2]), f_max(m8[1], m8[3])));
      const float m_new = f_max(m_run, cm);
      const float scale = ref_expf(f_sub(m_run, m_new));
      float p[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) p[j] = ref_expf(f_sub(sv[j], m_new));
      unsigned packed[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        packed[j] = bf16_rn(p[2 * j]) | (static_cast<unsigned>(bf16_rn(p[2 * j + 1])) << 16);
      uint4* dst = reinterpret_cast<uint4*>(p_s + lane * kPStride);
      dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
      dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
      float x1[4];
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        const float lo = f_add(f_add(0.0F, p[2 * q4]), p[2 * q4 + 1]);
        const float hi = f_add(f_add(0.0F, p[8 + 2 * q4]), p[9 + 2 * q4]);
        x1[q4] = f_add(lo, hi);
      }
      const float sum = f_add(f_add(x1[0], x1[2]), f_add(x1[1], x1[3]));
      l_run = f_fma(scale, l_run, sum);
      m_run = m_new;
      scale_s[lane] = scale;
      if (lane == 0) {
        int live = 0;
#pragma unroll
        for (int i = 0; i < kChunk; ++i) live |= chunk_idx[i] != -1;
        live_s[stage] = live;
      }
    }
    __syncthreads();

    // O tiles: O = O * scale, then O = mma(O, P, V) (a masked run: once with 0).
    const bool live = live_s[stage] != 0;
    const bool run_start = !live && previous_live;
    previous_live = live;
    if (live || run_start) {
      const float slo = scale_s[hw * 16 + g], shi = scale_s[hw * 16 + g + 8];
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        acc[j][0] = f_mul(acc[j][0], slo);
        acc[j][1] = f_mul(acc[j][1], slo);
        acc[j][2] = f_mul(acc[j][2], shi);
        acc[j][3] = f_mul(acc[j][3], shi);
      }
      if (live) {
        unsigned a[4];
        ldsm_x4(a, smem_addr(p_s + (hw * 16 + (lane & 15)) * kPStride + (lane >> 4) * 8));
        const int key = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          const int c = cb * 16 + jj * 2 + (lane >> 4);  // 16-byte piece = 8 columns
          unsigned b[4];
          ldsm_x4_trans(b, kv_stage + key * kRowBytes + (((c & ~7) | ((c ^ key) & 7)) << 4));
          mma(acc[2 * jj], a[0], a[1], a[2], a[3], b[0], b[1]);
          mma(acc[2 * jj + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) mma(acc[j], 0u, 0u, 0u, 0u, 0u, 0u);
      }
    }
  }
  cp_wait<0>();

  if (warp == 4) {
    const ExpParts parts = exp_parts(f_sub(sink[lane], m_run));
    l_s[lane] = f_fma(parts.two_k, parts.e, l_run);
  }
  __syncthreads();
  const float l_lo = l_s[hw * 16 + g], l_hi = l_s[hw * 16 + g + 8];
  auto* out_rows = reinterpret_cast<unsigned*>(out + query * kHeads * kDim);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int column = cb * 128 + j * 8 + 2 * t4;
    const unsigned lo = bf16_rn(f_div(acc[j][0], l_lo)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][1], l_lo))) << 16);
    const unsigned hi = bf16_rn(f_div(acc[j][2], l_hi)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][3], l_hi))) << 16);
    out_rows[((hw * 16 + g) * kDim + column) / 2] = lo;
    out_rows[((hw * 16 + g + 8) * kDim + column) / 2] = hi;
  }
}

// ------------------------------------------------------------------ v2
// Same arithmetic, pipelined: Q lives in the registers of warps 0-3 (their
// head tile's 32 k-step fragments), the KV ring has 4 stages, and iteration it
// overlaps the score chains of chunk it (warps 0-3) with the softmax recurrence
// of chunk it - 1 (warps 4-7, four lanes per head owning keys 2k, 2k+1, 8+2k,
// 9+2k, i.e. the reference's own fragment ownership), then all warps advance
// the O tiles with chunk it - 1.
constexpr int kStages2 = 4;
constexpr int kOff2Kv = 0;
constexpr int kOff2Scores = kOff2Kv + kStages2 * kChunk * kRowBytes;           // 65536
constexpr int kOff2P = kOff2Scores + 2 * kHeads * kScoreStride * 4;
constexpr int kOff2Scale = kOff2P + kHeads * kPStride * 2;
constexpr int kOff2L = kOff2Scale + kHeads * 4;
constexpr int kOff2Idx = kOff2L + kHeads * 4;
constexpr int kOff2Live = kOff2Idx + kStages2 * kChunk * 4;
constexpr int kSmem2 = (kOff2Live + 16 + 15) & ~15;
static_assert(kSmem2 <= 101376 && kHeads * kRowBytes <= kOff2Scores);

__global__ void __launch_bounds__(kThreads, 1)
prefill_sparse_kernel_v2(const float* __restrict__ sink, Rows rows, __nv_bfloat16* __restrict__ out,
                         const __nv_bfloat16* __restrict__ q, const int* __restrict__ idxs,
                         int width, int topk_all, const int* __restrict__ query_topk) {
  extern __shared__ __align__(128) unsigned char smem[];
  // This query's list length: query_topk[q] (clamped to the row) or topk.
  const int topk = query_topk ? min(max(__ldg(query_topk + blockIdx.x), 0), width) : topk_all;
  const int chunks = (topk + kChunk - 1) / kChunk;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t4 = lane & 3;
  const std::size_t query = blockIdx.x;
  const unsigned base = smem_addr(smem);
  const unsigned kv_s = base + kOff2Kv;
  float* scores = reinterpret_cast<float*>(smem + kOff2Scores);
  unsigned short* p_s = reinterpret_cast<unsigned short*>(smem + kOff2P);
  float* scale_s = reinterpret_cast<float*>(smem + kOff2Scale);
  float* l_s = reinterpret_cast<float*>(smem + kOff2L);
  int* idx_s = reinterpret_cast<int*>(smem + kOff2Idx);
  int* live_s = reinterpret_cast<int*>(smem + kOff2Live);
  const int* list = idxs + query * static_cast<std::size_t>(width);
  const void* dummy = q;

  // Q staged through the first two KV stages, then into warps 0-3's registers.
  {
    const auto* q_bytes = reinterpret_cast<const unsigned char*>(q + query * kHeads * kDim);
    for (int c = tid; c < kHeads * 64; c += kThreads) {
      const int h = c >> 6, ch = c & 63;
      cp_async16(kv_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16,
                 true);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }
  unsigned qf[32][4];
  if (warp < 4) {
    const int qr = (warp & 1) * 16 + (lane & 15);
#pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
      const int qch = 2 * ki + (lane >> 4);
      ldsm_x4(qf[ki], kv_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
    }
  }
  __syncthreads();

  auto issue = [&](int t) {
    const int stage = t % kStages2;
    const int key = tid >> 4, part = tid & 15;
    const int position = t * kChunk + key;
    const int index = position < topk ? __ldg(list + position) : -1;
    const unsigned char* row = rows.row(index);
    if (part == 0) idx_s[stage * kChunk + key] = index;
    const unsigned dst = kv_s + stage * kChunk * kRowBytes + key * kRowBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = part * 4 + i;
      cp_async16(dst + (((c & ~7) | ((c ^ key) & 7)) << 4), row ? row + c * 16 : dummy,
                 row != nullptr);
    }
  };
  if (0 < chunks) issue(0);
  cp_commit();
  if (1 < chunks) issue(1);
  cp_commit();

  // Softmax state (warps 4-7): head 8 (warp - 4) + g, part t4; every lane of
  // a head keeps the same m and l.
  const int soft_head = (warp - 4) * 8 + g;
  float m_run = neg_inf(), l_run = 0.0F;
  const int hw = warp & 1, cb = warp >> 1;
  float acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.0F;
  bool previous_live = true;

  for (int it = 0; it <= chunks; ++it) {
    cp_wait<1>();
    __syncthreads();
    // Stage (it + 2) % 4 was last read by the O update of chunk it - 2.
    if (it + 2 < chunks) issue(it + 2);
    cp_commit();
    if (warp < 4) {
      if (it < chunks) {
        const int stage = it % kStages2;
        const unsigned kv_stage = kv_s + stage * kChunk * kRowBytes;
        const int* chunk_idx = idx_s + stage * kChunk;
        const int tile_heads = warp & 1, tile_keys = warp >> 1;
        bool tile_live = false;
#pragma unroll
        for (int i = 0; i < 8; ++i) tile_live |= chunk_idx[tile_keys * 8 + i] != -1;
        float d[4];
        if (tile_live) {
          const int key0 = tile_keys * 8 + 2 * t4;
          const float seed0 = chunk_idx[key0] != -1 ? 0.0F : neg_inf();
          const float seed1 = chunk_idx[key0 + 1] != -1 ? 0.0F : neg_inf();
          d[0] = seed0;
          d[1] = seed1;
          d[2] = seed0;
          d[3] = seed1;
          const int kr = tile_keys * 8 + (lane & 7);
#pragma unroll
          for (int kp = 0; kp < 16; ++kp) {
            unsigned b[4];
            const int kch = 4 * kp + (lane >> 3);
            ldsm_x4(b, kv_stage + kr * kRowBytes + (((kch & ~7) | ((kch ^ kr) & 7)) << 4));
            mma(d, qf[2 * kp][0], qf[2 * kp][1], qf[2 * kp][2], qf[2 * kp][3], b[0], b[1]);
            mma(d, qf[2 * kp + 1][0], qf[2 * kp + 1][1], qf[2 * kp + 1][2], qf[2 * kp + 1][3],
                b[2], b[3]);
          }
          const float scale = __int_as_float(0x3d3504f3);
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] = f_mul(d[i], scale);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] = neg_inf();
        }
        float* sbuf = scores + (it & 1) * kHeads * kScoreStride;
        const int head = tile_heads * 16 + g;
        const int key = tile_keys * 8 + 2 * t4;
        *reinterpret_cast<float2*>(sbuf + head * kScoreStride + key) = make_float2(d[0], d[1]);
        *reinterpret_cast<float2*>(sbuf + (head + 8) * kScoreStride + key) =
            make_float2(d[2], d[3]);
      }
    } else if (it >= 1) {
      // Softmax recurrence of chunk it - 1 for head soft_head, keys owned by t4.
      const float* srow =
          scores + ((it - 1) & 1) * kHeads * kScoreStride + soft_head * kScoreStride;
      const float2 lo2 = *reinterpret_cast<const float2*>(srow + 2 * t4);
      const float2 hi2 = *reinterpret_cast<const float2*>(srow + 8 + 2 * t4);
      float cm = f_max(f_max(lo2.x, lo2.y), f_max(hi2.x, hi2.y));
      cm = f_max(cm, __shfl_xor_sync(0xffffffffu, cm, 1));
      cm = f_max(cm, __shfl_xor_sync(0xffffffffu, cm, 2));
      const float m_new = f_max(m_run, cm);
      const float scale = ref_expf(f_sub(m_run, m_new));
      const float p0 = ref_expf(f_sub(lo2.x, m_new)), p1 = ref_expf(f_sub(lo2.y, m_new));
      const float p8 = ref_expf(f_sub(hi2.x, m_new)), p9 = ref_expf(f_sub(hi2.y, m_new));
      unsigned* prow = reinterpret_cast<unsigned*>(p_s + soft_head * kPStride);
      prow[t4] = bf16_rn(p0) | (static_cast<unsigned>(bf16_rn(p1)) << 16);
      prow[4 + t4] = bf16_rn(p8) | (static_cast<unsigned>(bf16_rn(p9)) << 16);
      const float lo = f_add(f_add(0.0F, p0), p1);
      const float hi = f_add(f_add(0.0F, p8), p9);
      const float x = f_add(lo, hi);
      const float y = f_add(x, __shfl_xor_sync(0xffffffffu, x, 2));
      const float sum = f_add(y, __shfl_xor_sync(0xffffffffu, y, 1));
      l_run = f_fma(scale, l_run, sum);
      m_run = m_new;
      if (t4 == 0) scale_s[soft_head] = scale;
      if (warp == 4 && lane == 0) {
        const int* chunk_idx = idx_s + ((it - 1) % kStages2) * kChunk;
        int live = 0;
#pragma unroll
        for (int i = 0; i < kChunk; ++i) live |= chunk_idx[i] != -1;
        live_s[0] = live;
      }
    }
    __syncthreads();
    if (it >= 1) {
      const int stage = (it - 1) % kStages2;
      const unsigned kv_stage = kv_s + stage * kChunk * kRowBytes;
      const bool live = live_s[0] != 0;
      const bool run_start = !live && previous_live;
      previous_live = live;
      if (live || run_start) {
        const float slo = scale_s[hw * 16 + g], shi = scale_s[hw * 16 + g + 8];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          acc[j][0] = f_mul(acc[j][0], slo);
          acc[j][1] = f_mul(acc[j][1], slo);
          acc[j][2] = f_mul(acc[j][2], shi);
          acc[j][3] = f_mul(acc[j][3], shi);
        }
        if (live) {
          unsigned a[4];
          ldsm_x4(a, smem_addr(p_s + (hw * 16 + (lane & 15)) * kPStride + (lane >> 4) * 8));
          const int key = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const int c = cb * 16 + jj * 2 + (lane >> 4);
            unsigned b[4];
            ldsm_x4_trans(b, kv_stage + key * kRowBytes + (((c & ~7) | ((c ^ key) & 7)) << 4));
            mma(acc[2 * jj], a[0], a[1], a[2], a[3], b[0], b[1]);
            mma(acc[2 * jj + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) mma(acc[j], 0u, 0u, 0u, 0u, 0u, 0u);
        }
      }
    }
  }
  cp_wait<0>();

  if (warp >= 4 && t4 == 0) {
    const ExpParts parts = exp_parts(f_sub(sink[soft_head], m_run));
    l_s[soft_head] = f_fma(parts.two_k, parts.e, l_run);
  }
  __syncthreads();
  const float l_lo = l_s[hw * 16 + g], l_hi = l_s[hw * 16 + g + 8];
  auto* out_rows = reinterpret_cast<unsigned*>(out + query * kHeads * kDim);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int column = cb * 128 + j * 8 + 2 * t4;
    const unsigned lo = bf16_rn(f_div(acc[j][0], l_lo)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][1], l_lo))) << 16);
    const unsigned hi = bf16_rn(f_div(acc[j][2], l_hi)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][3], l_hi))) << 16);
    out_rows[((hw * 16 + g) * kDim + column) / 2] = lo;
    out_rows[((hw * 16 + g + 8) * kDim + column) / 2] = hi;
  }
}

// ------------------------------------------------------------------ v3
// Warp-specialized, one barrier per chunk. Warps 0-3 ("score warps") keep
// their head tile's Q fragments in registers and run the score chains of
// chunk it; warps 4-7 ("output warps", head tile (w - 4) & 1, 256-column half
// (w - 4) >> 1) run, for chunk it - 1, the softmax recurrence directly in the
// PV A-fragment layout (lane (g, t) owns heads g and g + 8 of its tile and keys
// 2t, 2t+1, 8+2t, 9+2t: the reference's own ownership, so P never leaves the
// registers) and then their O tiles. Scores cross from score warps to output
// warps through a double-buffered shared tile. The two roles run separate
// loops with the same barrier sequence, so their register sets (Q fragments,
// O accumulators) never coexist.
constexpr int kStages3 = 4;
constexpr int kAhead3 = kStages3 - 2;  // chunks in flight beyond the two being used
constexpr int kOff3Kv = 0;
constexpr int kOff3Scores = kOff3Kv + kStages3 * kChunk * kRowBytes;           // 65536
constexpr int kOff3Idx = kOff3Scores + 2 * kHeads * kScoreStride * 4;
constexpr int kSmem3 = (kOff3Idx + kStages3 * kChunk * 4 + 15) & ~15;
constexpr int kQStage3 = 2;  // Q is staged in stages 2-3 while chunks 0-1 land
static_assert(kSmem3 <= 101376 && (kStages3 - kQStage3) * kChunk * kRowBytes >= kHeads * kRowBytes);

struct V3Shared {
  unsigned kv_s;
  float* scores;
  int* idx_s;
  const int* list;
  const void* dummy;
  Rows rows;
  int topk, chunks, tid;
  // Chunk t -> stage t % kStages3; thread tid owns key tid / 16 and its pieces
  // 4 (tid % 16) .. +3; key row k, piece c at (c & ~7) | ((c ^ k) & 7).
  __device__ __forceinline__ void issue(int t) const {
    const int stage = t % kStages3;
    const int key = tid >> 4, part = tid & 15;
    const int position = t * kChunk + key;
    const int index = position < topk ? __ldg(list + position) : -1;
    const unsigned char* row = rows.row(index);
    if (part == 0) idx_s[stage * kChunk + key] = index;
    const unsigned dst = kv_s + stage * kChunk * kRowBytes + key * kRowBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = part * 4 + i;
      cp_async16(dst + (((c & ~7) | ((c ^ key) & 7)) << 4), row ? row + c * 16 : dummy,
                 row != nullptr);
    }
  }
  // Barrier + refill shared by both roles: chunk it is resident afterwards.
  __device__ __forceinline__ void step(int it) const {
    cp_wait<kAhead3 - 1>();
    __syncthreads();
    // Stage (it + kAhead3) % kStages3 = (it - 2) % kStages3 was last read by the
    // O update of chunk it - 2 (and, for it = 0, 1, by the Q fragment loads).
    if (it + kAhead3 < chunks) issue(it + kAhead3);
    cp_commit();
  }
};

__device__ __forceinline__ void v3_scores(const V3Shared& sh, int warp, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
  unsigned qf[32][4];
  {
    const unsigned q_s = sh.kv_s + kQStage3 * kChunk * kRowBytes;
    const int qr = (warp & 1) * 16 + (lane & 15);
#pragma unroll
    for (int ki = 0; ki < 32; ++ki) {
      const int qch = 2 * ki + (lane >> 4);
      ldsm_x4(qf[ki], q_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
    }
  }
  const int tile_heads = warp & 1, tile_keys = warp >> 1;
  for (int it = 0; it <= sh.chunks; ++it) {
    sh.step(it);
    if (it == sh.chunks) break;
    const int stage = it % kStages3;
    const unsigned kv_stage = sh.kv_s + stage * kChunk * kRowBytes;
    const int* chunk_idx = sh.idx_s + stage * kChunk;
    bool tile_live = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) tile_live |= chunk_idx[tile_keys * 8 + i] != -1;
    float d[4];
    if (tile_live) {
      const int key0 = tile_keys * 8 + 2 * t4;
      const float seed0 = chunk_idx[key0] != -1 ? 0.0F : neg_inf();
      const float seed1 = chunk_idx[key0 + 1] != -1 ? 0.0F : neg_inf();
      d[0] = seed0;
      d[1] = seed1;
      d[2] = seed0;
      d[3] = seed1;
      const int kr = tile_keys * 8 + (lane & 7);
#pragma unroll
      for (int kp = 0; kp < 16; ++kp) {
        unsigned b[4];
        const int kch = 4 * kp + (lane >> 3);
        ldsm_x4(b, kv_stage + kr * kRowBytes + (((kch & ~7) | ((kch ^ kr) & 7)) << 4));
        mma(d, qf[2 * kp][0], qf[2 * kp][1], qf[2 * kp][2], qf[2 * kp][3], b[0], b[1]);
        mma(d, qf[2 * kp + 1][0], qf[2 * kp + 1][1], qf[2 * kp + 1][2], qf[2 * kp + 1][3], b[2],
            b[3]);
      }
      const float scale = __int_as_float(0x3d3504f3);
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = f_mul(d[i], scale);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = neg_inf();
    }
    float* sbuf = sh.scores + (it & 1) * kHeads * kScoreStride;
    const int head = tile_heads * 16 + g;
    const int key = tile_keys * 8 + 2 * t4;
    *reinterpret_cast<float2*>(sbuf + head * kScoreStride + key) = make_float2(d[0], d[1]);
    *reinterpret_cast<float2*>(sbuf + (head + 8) * kScoreStride + key) = make_float2(d[2], d[3]);
  }
  cp_wait<0>();
}

// Softmax step of one row: returns the chunk scale, updates m and l, and packs
// the row's P values (keys 2t, 2t+1 -> lo, 8+2t, 9+2t -> hi).
__device__ __forceinline__ float v3_softmax_row(const float* row, int t4, float& m, float& l,
                                                unsigned& lo_pack, unsigned& hi_pack) {
  const float2 lo = *reinterpret_cast<const float2*>(row + 2 * t4);
  const float2 hi = *reinterpret_cast<const float2*>(row + 8 + 2 * t4);
  float cm = f_max(f_max(lo.x, lo.y), f_max(hi.x, hi.y));
  cm = f_max(cm, __shfl_xor_sync(0xffffffffu, cm, 1));
  cm = f_max(cm, __shfl_xor_sync(0xffffffffu, cm, 2));
  const float m_new = f_max(m, cm);
  const float scale = ref_expf(f_sub(m, m_new));
  const float p0 = ref_expf(f_sub(lo.x, m_new)), p1 = ref_expf(f_sub(lo.y, m_new));
  const float p8 = ref_expf(f_sub(hi.x, m_new)), p9 = ref_expf(f_sub(hi.y, m_new));
  lo_pack = bf16_rn(p0) | (static_cast<unsigned>(bf16_rn(p1)) << 16);
  hi_pack = bf16_rn(p8) | (static_cast<unsigned>(bf16_rn(p9)) << 16);
  const float x = f_add(f_add(f_add(0.0F, p0), p1), f_add(f_add(0.0F, p8), p9));
  const float y = f_add(x, __shfl_xor_sync(0xffffffffu, x, 2));
  const float sum = f_add(y, __shfl_xor_sync(0xffffffffu, y, 1));
  l = f_fma(scale, l, sum);
  m = m_new;
  return scale;
}

__device__ __forceinline__ void v3_outputs(const V3Shared& sh, const float* __restrict__ sink,
                                           __nv_bfloat16* __restrict__ out, std::size_t query,
                                           int warp, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
  const int ht = (warp - 4) & 1, half = (warp - 4) >> 1;
  const int h0 = ht * 16 + g, h1 = h0 + 8;
  float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0F, l1 = 0.0F;
  float acc[32][4];
#pragma unroll
  for (int j = 0; j < 32; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.0F;
  bool previous_live = true;
  for (int it = 0; it <= sh.chunks; ++it) {
    sh.step(it);
    if (it == 0) continue;
    const int stage = (it - 1) % kStages3;
    const unsigned kv_stage = sh.kv_s + stage * kChunk * kRowBytes;
    const int* chunk_idx = sh.idx_s + stage * kChunk;
    const float* sbuf = sh.scores + ((it - 1) & 1) * kHeads * kScoreStride;
    unsigned a[4];
    const float scale0 = v3_softmax_row(sbuf + h0 * kScoreStride, t4, m0, l0, a[0], a[2]);
    const float scale1 = v3_softmax_row(sbuf + h1 * kScoreStride, t4, m1, l1, a[1], a[3]);
    int live = 0;
#pragma unroll
    for (int i = 0; i < kChunk; ++i) live |= chunk_idx[i] != -1;
    const bool run_start = !live && previous_live;
    previous_live = live != 0;
    if (!live && !run_start) continue;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      acc[j][0] = f_mul(acc[j][0], scale0);
      acc[j][1] = f_mul(acc[j][1], scale0);
      acc[j][2] = f_mul(acc[j][2], scale1);
      acc[j][3] = f_mul(acc[j][3], scale1);
    }
    if (live) {
      const int key = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
      for (int jj = 0; jj < 16; ++jj) {
        const int c = half * 32 + jj * 2 + (lane >> 4);
        unsigned b[4];
        ldsm_x4_trans(b, kv_stage + key * kRowBytes + (((c & ~7) | ((c ^ key) & 7)) << 4));
        mma(acc[2 * jj], a[0], a[1], a[2], a[3], b[0], b[1]);
        mma(acc[2 * jj + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
      }
    } else {
#pragma unroll
      for (int j = 0; j < 32; ++j) mma(acc[j], 0u, 0u, 0u, 0u, 0u, 0u);
    }
  }
  cp_wait<0>();
  const ExpParts e0 = exp_parts(f_sub(sink[h0], m0));
  const ExpParts e1 = exp_parts(f_sub(sink[h1], m1));
  const float lf0 = f_fma(e0.two_k, e0.e, l0), lf1 = f_fma(e1.two_k, e1.e, l1);
  // Stage the 32 x 512 output in two KV stages no warp reads any more (the
  // last chunk's stage stays untouched), 16-byte chunk c of head h at
  // c ^ (h & 7), then store it with coalesced 16-byte writes.
  const int last = sh.chunks > 0 ? (sh.chunks - 1) % kStages3 : 0;
  const unsigned stage_out = sh.kv_s + (last < 2 ? 2 : 0) * kChunk * kRowBytes;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    const int column = half * 256 + j * 8 + 2 * t4;
    const unsigned lo = bf16_rn(f_div(acc[j][0], lf0)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][1], lf0))) << 16);
    const unsigned hi = bf16_rn(f_div(acc[j][2], lf1)) |
                        (static_cast<unsigned>(bf16_rn(f_div(acc[j][3], lf1))) << 16);
    const int c = column >> 3;
    asm volatile("st.shared.u32 [%0], %1;\n"
                 :: "r"(stage_out + h0 * kRowBytes + ((c ^ (h0 & 7)) << 4) + t4 * 4), "r"(lo));
    asm volatile("st.shared.u32 [%0], %1;\n"
                 :: "r"(stage_out + h1 * kRowBytes + ((c ^ (h1 & 7)) << 4) + t4 * 4), "r"(hi));
  }
  asm volatile("bar.sync 1, 128;\n" ::: "memory");  // the four output warps
  auto* out_query = reinterpret_cast<uint4*>(out + query * kHeads * kDim);
  const int otid = (warp - 4) * 32 + lane;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int chunk = otid + 128 * i;  // 16-byte chunk of the 32 KB output
    const int h = chunk >> 6, c = chunk & 63;
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(stage_out + h * kRowBytes + ((c ^ (h & 7)) << 4)));
    out_query[chunk] = v;
  }
}

__global__ void __launch_bounds__(kThreads, 1)
prefill_sparse_kernel_v3(const float* __restrict__ sink, Rows rows, __nv_bfloat16* __restrict__ out,
                         const __nv_bfloat16* __restrict__ q, const int* __restrict__ idxs,
                         int width, int topk_all, const int* __restrict__ query_topk) {
  extern __shared__ __align__(128) unsigned char smem[];
  // This query's list length: query_topk[q] (clamped to the row) or topk.
  const int topk = query_topk ? min(max(__ldg(query_topk + blockIdx.x), 0), width) : topk_all;
  const int chunks = (topk + kChunk - 1) / kChunk;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const std::size_t query = blockIdx.x;
  V3Shared sh;
  sh.kv_s = smem_addr(smem) + kOff3Kv;
  sh.scores = reinterpret_cast<float*>(smem + kOff3Scores);
  sh.idx_s = reinterpret_cast<int*>(smem + kOff3Idx);
  sh.list = idxs + query * static_cast<std::size_t>(width);
  sh.dummy = q;
  sh.rows = rows;
  sh.topk = topk;
  sh.chunks = chunks;
  sh.tid = tid;
  // Q lands in stages 2-3 while chunks 0 and 1 land in stages 0-1; the score
  // warps take Q into registers before the loop's first barrier, after which
  // stages 2-3 are refilled with chunks 2 and 3.
  const auto* q_bytes = reinterpret_cast<const unsigned char*>(q + query * kHeads * kDim);
  const unsigned q_s = sh.kv_s + kQStage3 * kChunk * kRowBytes;
  for (int c = tid; c < kHeads * 64; c += kThreads) {
    const int h = c >> 6, ch = c & 63;
    cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16,
               true);
  }
  cp_commit();
#pragma unroll
  for (int s = 0; s < kAhead3; ++s) {
    if (s < chunks) sh.issue(s);
    cp_commit();
  }
  cp_wait<kAhead3>();  // the Q group
  __syncthreads();
  if (warp < 4)
    v3_scores(sh, warp, lane);
  else
    v3_outputs(sh, sink, out, query, warp, lane);
}

// ------------------------------------------------------------------ v4
// Producer/consumer pipeline without CTA-wide barriers (every chain's
// arithmetic is v3's; only the schedule changes):
//  * gather: output warp 4 (lanes 0-15) loads the 16 indices of each chunk one
//    chunk ahead (coalesced) and copies its rows into a kStages4 ring with
//    warp-contiguous 512-byte cp.async pieces (zero-fill for rows that are not
//    addressed; key row k, piece c at (c & ~7) | ((c ^ k) & 7)). Each stage has a
//    `full` mbarrier (the 32 lanes' cp.async arrivals + lane 0's release of the
//    chunk's indices and live mask) and an `empty` mbarrier (the chunk's two
//    score warps and four output warps); warp 4 refills the stage of chunk
//    t - 1 with chunk t - 1 + kStages4 once the output warps have passed chunk
//    t's score barrier.
//  * warps 0-3 (score warps): warp w runs the chunks of parity w >> 1 for head
//    tile w & 1, both 8-key tiles as two interleaved chains (each the
//    reference's 32 k-steps from its seeds), so two MMA chains are in flight per
//    warp. Scores cross to the output warps through kBuf4 shared buffers with
//    named barriers (1 + b: buffer b written; 1 + kBuf4 + b: buffer b free).
//  * warps 4-7 (output warps): v3's softmax in the PV A-fragment layout and
//    16 x 256 O tiles, software-pipelined: the P V MMAs of chunk t are issued
//    before the softmax of chunk t + 1, which runs while they execute.
//  * queries run last to first (prefill lists grow with the position, so the
//    grid's tail is made of short queries); the Q rows and index list of the
//    query the next wave runs are prefetched into L2.
// Registers: 8 warps = 2 per SM sub-partition, so a thread may use 255 (the Q
// fragments of a score warp alone take 128; a 9th warp would cap it at 168).
// All smem traffic is generic-proxy (cp.async, ldmatrix, ld/st.shared): the
// ring is refilled only after the consumers' mbarrier release, and the Q
// stages only after the barrier that follows the Q fragment loads.
constexpr int kStages4 = 5;
constexpr int kBuf4 = 4;
constexpr int kThreads4 = 256;
constexpr int kBarOut4 = 1 + 2 * kBuf4;  // the four output warps (epilogue)
constexpr int kStage4 = kChunk * kRowBytes;
constexpr int kOff4Kv = 0;
constexpr int kOff4Scores = kOff4Kv + kStages4 * kStage4;
constexpr int kOff4Idx = kOff4Scores + kBuf4 * kHeads * kScoreStride * 4;
constexpr int kOff4Mask = kOff4Idx + kStages4 * kChunk * 4;       // bits 0-15: idx != -1
constexpr int kOff4Cs = (kOff4Mask + kStages4 * 4 + 15) & ~15;    // WO-A: the query's 64 cos/sin
constexpr int kOff4ScaleB = kOff4Cs + 64 * 4;                     // WO-A: 32 x 4 scale bytes
constexpr int kOff4Bar = kOff4ScaleB + kHeads * 4;                // full[kStages4], empty[kStages4]
constexpr int kSmem4 = kOff4Bar + 2 * kStages4 * 8;
constexpr int kOff4Q = (kStages4 - 2) * kStage4;                  // Q staging (the last two stages)
static_assert(kSmem4 <= 101376 && kOff4Bar % 8 == 0 && kOff4Cs % 16 == 0);
static_assert(2 * kStage4 >= kHeads * kRowBytes && kBarOut4 < 16);

__device__ __forceinline__ void mbar_init(unsigned bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned bar) {
  asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(unsigned bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
  asm volatile(
      "{\n.reg .pred p;\nV4_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra V4_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int count) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void bar_arrive(int id, int count) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(count) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p, unsigned bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}

struct V4Shared {
  unsigned kv_s, bar;
  float* scores;
  int* idx_s;
  int* mask_s;
  __device__ __forceinline__ unsigned full(int s) const { return bar + 8 * s; }
  __device__ __forceinline__ unsigned empty(int s) const { return bar + 8 * (kStages4 + s); }
  // Shared address of 16-byte piece c of key k in stage s.
  __device__ __forceinline__ unsigned piece(int s, int k, int c) const {
    return kv_s + s * kStage4 + k * kRowBytes + (((c & ~7) | ((c ^ k) & 7)) << 4);
  }
};

// Warp 4: gather chunk t into stage t % kStages4. Lanes 0-15 hold the indices
// of its keys (-1 past the list).
__device__ __forceinline__ void v4_issue(const V4Shared& sh, const Rows& rows, const void* dummy, int t, int index,
                                         int lane) {
  const int s = t % kStages4;
  const unsigned char* row = lane < kChunk ? rows.row(index) : nullptr;
  if (lane < kChunk) sh.idx_s[s * kChunk + lane] = index;
  const unsigned live = __ballot_sync(0xffffffffu, lane < kChunk && index != -1);
  if (lane == 0) sh.mask_s[s] = static_cast<int>(live);
  __syncwarp();
#pragma unroll
  for (int i = 0; i < 2 * kChunk; ++i) {
    const int k = i >> 1, c = 32 * (i & 1) + lane;
    const unsigned char* src =
        reinterpret_cast<const unsigned char*>(__shfl_sync(0xffffffffu, reinterpret_cast<unsigned long long>(row), k));
    cp_async16(sh.piece(s, k, c), src ? src + c * 16 : dummy, src != nullptr);
  }
  cp_async_arrive(sh.full(s));
  if (lane == 0) mbar_arrive(sh.full(s));  // releases idx/mask
}

// One 8-key tile's score chain (the reference's 32 k-steps from the seeds in d).
__device__ __forceinline__ void v4_chain(float (&d)[4], const unsigned (&qf)[32][4], const V4Shared& sh, int s, int kr,
                                         int lane) {
#pragma unroll
  for (int kp = 0; kp < 16; ++kp) {
    unsigned f[4];
    ldsm_x4(f, sh.piece(s, kr, 4 * kp + (lane >> 3)));
    mma(d, qf[2 * kp][0], qf[2 * kp][1], qf[2 * kp][2], qf[2 * kp][3], f[0], f[1]);
    mma(d, qf[2 * kp + 1][0], qf[2 * kp + 1][1], qf[2 * kp + 1][2], qf[2 * kp + 1][3], f[2], f[3]);
  }
}

template <bool kWoa>
__global__ void __launch_bounds__(kThreads4, 1)
prefill_sparse_kernel_v4(const float* __restrict__ sink, Rows rows, __nv_bfloat16* __restrict__ out,
                         const __nv_bfloat16* __restrict__ q, const int* __restrict__ idxs, int width,
                         int topk_all, const int* __restrict__ query_topk, int prefetch_stride, WoaOut woa) {
  extern __shared__ __align__(128) unsigned char smem[];
  // Queries run last to first: prefill lists grow with the position, so the
  // longest queries start first and the grid's tail is made of short ones.
  const int queries = static_cast<int>(gridDim.x);
  const std::size_t query = queries - 1 - static_cast<int>(blockIdx.x);
  const int topk = query_topk ? min(max(__ldg(query_topk + query), 0), width) : topk_all;
  const int chunks = (topk + kChunk - 1) / kChunk;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  // The query the next wave runs on the SM this CTA frees (L2 prefetch).
  const int next = static_cast<int>(query) - prefetch_stride;
  const bool prefetch = prefetch_stride > 0 && next >= 0;
  V4Shared sh;
  sh.kv_s = smem_addr(smem) + kOff4Kv;
  sh.bar = smem_addr(smem) + kOff4Bar;
  sh.scores = reinterpret_cast<float*>(smem + kOff4Scores);
  sh.idx_s = reinterpret_cast<int*>(smem + kOff4Idx);
  sh.mask_s = reinterpret_cast<int*>(smem + kOff4Mask);
  const int* list = idxs + query * static_cast<std::size_t>(width);
  if (tid == 0) {
    for (int s = 0; s < kStages4; ++s) {
      mbar_init(sh.full(s), 33);  // 32 lanes' cp.async arrivals + lane 0's release
      mbar_init(sh.empty(s), 6);  // the chunk's 2 score warps + 4 output warps
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  } else if (tid == 32 && prefetch) {
    // The Q rows of the next wave's query into L2 (its list: below).
    prefetch_l2(q + static_cast<std::size_t>(next) * kHeads * kDim, kHeads * kRowBytes);
  }
  __syncthreads();
  // Q (and the WO-A cos/sin row) into the last two stages; warp 4 fills stages
  // 0 .. kStages4 - 3 meanwhile.
  const unsigned q_s = sh.kv_s + kOff4Q;
  {
    const auto* q_bytes = reinterpret_cast<const unsigned char*>(q + query * kHeads * kDim);
    for (int c = tid; c < kHeads * 64; c += kThreads4) {
      const int h = c >> 6, ch = c & 63;
      cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16, true);
    }
    if (kWoa && tid < 16)
      cp_async16(smem_addr(smem) + kOff4Cs + tid * 16,
                 woa.cos_sin + (static_cast<long long>(woa.position_base) + static_cast<long long>(query)) *
                                   woa.cs_stride + 4 * tid,
                 true);
    cp_commit();
  }
  // Warp 4 lanes 0-15: index of key `lane` of chunk t.
  auto load_index = [&](int t) {
    const int position = t * kChunk + lane;
    return lane < kChunk && t < chunks && position < topk ? __ldg(list + position) : -1;
  };
  int next_index = -1;  // warp 4: index of the next chunk it issues
  if (warp == 4) {
    for (int t = 0; t < kStages4 - 2 && t < chunks; ++t) v4_issue(sh, rows, q, t, load_index(t), lane);
    next_index = load_index(kStages4 - 2);
  }
  cp_wait<0>();  // the Q group (chunk copies are tracked by the stage barriers only)
  __syncthreads();
  if (warp < 4) {
    // ------------------------------------------------------------ score warps
    unsigned qf[32][4];
    {
      const int qr = (warp & 1) * 16 + (lane & 15);
#pragma unroll
      for (int ki = 0; ki < 32; ++ki) {
        const int qch = 2 * ki + (lane >> 4);
        ldsm_x4(qf[ki], q_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
      }
    }
    bar_sync(0, kThreads4);  // the Q stages are free
    const int ht = warp & 1;
    const int g = lane >> 2, t4 = lane & 3;
    const int kr0 = lane & 7, kr1 = 8 + (lane & 7);
    for (int t = warp >> 1; t < chunks; t += 2) {
      const int s = t % kStages4, b = t % kBuf4;
      mbar_wait(sh.full(s), (t / kStages4) & 1);
      const int* chunk_idx = sh.idx_s + s * kChunk;
      const int mask = sh.mask_s[s];
      const bool live0 = (mask & 0xff) != 0, live1 = (mask & 0xff00) != 0;
      float d0[4], d1[4];
      {
        const float a0 = chunk_idx[2 * t4] != -1 ? 0.0F : neg_inf();
        const float a1 = chunk_idx[2 * t4 + 1] != -1 ? 0.0F : neg_inf();
        const float b0 = chunk_idx[8 + 2 * t4] != -1 ? 0.0F : neg_inf();
        const float b1 = chunk_idx[9 + 2 * t4] != -1 ? 0.0F : neg_inf();
        d0[0] = a0;
        d0[1] = a1;
        d0[2] = a0;
        d0[3] = a1;
        d1[0] = b0;
        d1[1] = b1;
        d1[2] = b0;
        d1[3] = b1;
      }
      if (live0 && live1) {
#pragma unroll
        for (int kp = 0; kp < 16; ++kp) {
          unsigned f0[4], f1[4];
          const int kch = 4 * kp + (lane >> 3);
          ldsm_x4(f0, sh.piece(s, kr0, kch));
          ldsm_x4(f1, sh.piece(s, kr1, kch));
          mma(d0, qf[2 * kp][0], qf[2 * kp][1], qf[2 * kp][2], qf[2 * kp][3], f0[0], f0[1]);
          mma(d1, qf[2 * kp][0], qf[2 * kp][1], qf[2 * kp][2], qf[2 * kp][3], f1[0], f1[1]);
          mma(d0, qf[2 * kp + 1][0], qf[2 * kp + 1][1], qf[2 * kp + 1][2], qf[2 * kp + 1][3], f0[2], f0[3]);
          mma(d1, qf[2 * kp + 1][0], qf[2 * kp + 1][1], qf[2 * kp + 1][2], qf[2 * kp + 1][3], f1[2], f1[3]);
        }
      } else if (live0) {
        v4_chain(d0, qf, sh, s, kr0, lane);
      } else if (live1) {
        v4_chain(d1, qf, sh, s, kr1, lane);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(sh.empty(s));
      const float scale = __int_as_float(0x3d3504f3);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        d0[i] = live0 ? f_mul(d0[i], scale) : neg_inf();
        d1[i] = live1 ? f_mul(d1[i], scale) : neg_inf();
      }
      if (t >= kBuf4) bar_sync(1 + kBuf4 + b, 192);
      float* sbuf = sh.scores + b * kHeads * kScoreStride;
      const int head = ht * 16 + g;
      *reinterpret_cast<float2*>(sbuf + head * kScoreStride + 2 * t4) = make_float2(d0[0], d0[1]);
      *reinterpret_cast<float2*>(sbuf + (head + 8) * kScoreStride + 2 * t4) = make_float2(d0[2], d0[3]);
      *reinterpret_cast<float2*>(sbuf + head * kScoreStride + 8 + 2 * t4) = make_float2(d1[0], d1[1]);
      *reinterpret_cast<float2*>(sbuf + (head + 8) * kScoreStride + 8 + 2 * t4) = make_float2(d1[2], d1[3]);
      bar_arrive(1 + b, 192);
    }
    // Complete the last generation of every buffer-free barrier this pair used.
    for (int b = warp >> 1; b < kBuf4 && b < chunks; b += 2) bar_sync(1 + kBuf4 + b, 192);
    return;
  }
  // --------------------------------------------------------------- output warps
  bar_sync(0, kThreads4);  // the Q stages are free
  const int w = warp - 4;
  const int g = lane >> 2, t4 = lane & 3;
  const int ht = w & 1, half = w >> 1;
  const int h0 = ht * 16 + g, h1 = h0 + 8;
  if (w == 0) {
    for (int t = kStages4 - 2; t < kStages4 && t < chunks; ++t) {
      v4_issue(sh, rows, q, t, next_index, lane);
      next_index = load_index(t + 1);
    }
  } else if (w == 1 && lane == 0 && prefetch) {
    // The next wave's index list into L2 (whole 16-byte pieces of its first L entries).
    const int next_topk = query_topk ? min(max(__ldg(query_topk + next), 0), width) : topk_all;
    const auto begin = reinterpret_cast<std::uintptr_t>(idxs + static_cast<std::size_t>(next) * width);
    const auto end = begin + static_cast<std::uintptr_t>(next_topk) * 4;
    const std::uintptr_t first = (begin + 15) & ~std::uintptr_t{15}, last = end & ~std::uintptr_t{15};
    if (last > first) prefetch_l2(reinterpret_cast<const void*>(first), static_cast<unsigned>(last - first));
  }
  float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0F, l1 = 0.0F;
  float acc[32][4];
#pragma unroll
  for (int j = 0; j < 32; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.0F;
  unsigned a[4] = {0u, 0u, 0u, 0u};
  float scale0 = 1.0F, scale1 = 1.0F;
  // Softmax of chunk t from its score buffer (P in a, the chunk scales).
  auto softmax = [&](int t) {
    const int b = t % kBuf4;
    bar_sync(1 + b, 192);
    const float* sbuf = sh.scores + b * kHeads * kScoreStride;
    scale0 = v3_softmax_row(sbuf + h0 * kScoreStride, t4, m0, l0, a[0], a[2]);
    scale1 = v3_softmax_row(sbuf + h1 * kScoreStride, t4, m1, l1, a[1], a[3]);
    bar_arrive(1 + kBuf4 + b, 192);
  };
  if (chunks > 0) softmax(0);
  bool previous_live = true;  // chunk -1 counts as live: a leading masked run starts at 0
  for (int t = 0; t < chunks; ++t) {
    const int s = t % kStages4;
    // All output warps passed chunk t's score barrier, so every consumer released
    // chunk t - 1: refill its stage.
    if (w == 0 && t >= 1 && t - 1 + kStages4 < chunks) {
      const int ps = (t - 1) % kStages4;
      mbar_wait(sh.empty(ps), ((t - 1) / kStages4) & 1);
      v4_issue(sh, rows, q, t - 1 + kStages4, next_index, lane);
      next_index = load_index(t + kStages4);
    }
    mbar_wait(sh.full(s), (t / kStages4) & 1);
    const int live = sh.mask_s[s];
    const bool run_start = !live && previous_live;
    previous_live = live != 0;
    if (live || run_start) {
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        acc[j][0] = f_mul(acc[j][0], scale0);
        acc[j][1] = f_mul(acc[j][1], scale0);
        acc[j][2] = f_mul(acc[j][2], scale1);
        acc[j][3] = f_mul(acc[j][3], scale1);
      }
      if (live) {
        const int key = (lane & 7) + 8 * ((lane >> 3) & 1);
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
          unsigned f[4];
          ldsm_x4_trans(f, sh.piece(s, key, half * 32 + jj * 2 + (lane >> 4)));
          mma(acc[2 * jj], a[0], a[1], a[2], a[3], f[0], f[1]);
          mma(acc[2 * jj + 1], a[0], a[1], a[2], a[3], f[2], f[3]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) mma(acc[j], 0u, 0u, 0u, 0u, 0u, 0u);
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(sh.empty(s));
    if (t + 1 < chunks) softmax(t + 1);
  }
  const ExpParts e0 = exp_parts(f_sub(sink[h0], m0));
  const ExpParts e1 = exp_parts(f_sub(sink[h1], m1));
  const float lf0 = f_fma(e0.two_k, e0.e, l0), lf1 = f_fma(e1.two_k, e1.e, l1);
  // Every chunk was consumed (all copies landed, the score warps are done with
  // the ring), so after the output warps' barrier the ring stages the output.
  const unsigned stage_out = sh.kv_s;
  bar_sync(kBarOut4, 128);
  const int otid = w * 32 + lane;
  if constexpr (kWoa) {
    auto* scale_s = smem + kOff4ScaleB;
    woa_quantize_tile(acc, lf0, lf1, ht, half, lane, reinterpret_cast<const float*>(smem + kOff4Cs), stage_out,
                      scale_s);
    bar_sync(kBarOut4, 128);
    woa_store(woa, query, otid, stage_out, scale_s);
  } else {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int column = half * 256 + j * 8 + 2 * t4;
      const unsigned lo = bf16_rn(f_div(acc[j][0], lf0)) | (static_cast<unsigned>(bf16_rn(f_div(acc[j][1], lf0))) << 16);
      const unsigned hi = bf16_rn(f_div(acc[j][2], lf1)) | (static_cast<unsigned>(bf16_rn(f_div(acc[j][3], lf1))) << 16);
      const int c = column >> 3;
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(stage_out + h0 * kRowBytes + ((c ^ (h0 & 7)) << 4) + t4 * 4),
                   "r"(lo));
      asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(stage_out + h1 * kRowBytes + ((c ^ (h1 & 7)) << 4) + t4 * 4),
                   "r"(hi));
    }
    bar_sync(kBarOut4, 128);
    auto* out_query = reinterpret_cast<uint4*>(out + query * kHeads * kDim);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int chunk = otid + 128 * i;  // 16-byte chunk of the 32 KB output
      const int h = chunk >> 6, c = chunk & 63;
      uint4 v;
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "r"(stage_out + h * kRowBytes + ((c ^ (h & 7)) << 4)));
      out_query[chunk] = v;
    }
  }
}

std::atomic<int> variant{0};  // 0 default (v4), 1 v1, 2 v2, 3 v3, 4 v4
std::atomic<bool> prepared{false};
std::atomic<int> prefetch_stride{0};  // v4: L2 prefetch of query + SM count
// A/B in unmodified harnesses: MIRAGE_V4_PREFILL_SPARSE_VARIANT=1..4 replaces the
// default (read once by prepare(); the variant knob takes precedence).
std::atomic<int> env_variant{0};

cudaError_t prepare() {
  if (prepared.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t status = cudaFuncSetAttribute(
      prefill_sparse_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(prefill_sparse_kernel_v2,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem2);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(prefill_sparse_kernel_v3,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem3);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(prefill_sparse_kernel_v4<false>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem4);
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(prefill_sparse_kernel_v4<true>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem4);
  int device = 0, sms = 0;
  if (status == cudaSuccess) status = cudaGetDevice(&device);
  if (status == cudaSuccess) status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (status == cudaSuccess) {
    prefetch_stride.store(sms, std::memory_order_relaxed);
    const char* forced = std::getenv("MIRAGE_V4_PREFILL_SPARSE_VARIANT");
    const int value = forced ? std::atoi(forced) : 0;
    env_variant.store(value >= 1 && value <= 4 ? value : 0, std::memory_order_relaxed);
    prepared.store(true, std::memory_order_release);
  }
  return status;
}

cudaError_t launch(const float* sink, const Rows& rows, void* out, const void* q,
                   const int* idxs, int width, int topk, const int* query_topk, int queries,
                   cudaStream_t stream) {
  if (queries < 0 || width < 0 || (!query_topk && (topk < 0 || width < topk)))
    return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  const cudaError_t status = prepare();
  if (status != cudaSuccess) return status;
  int which = variant.load(std::memory_order_relaxed);
  if (which == 0) which = env_variant.load(std::memory_order_relaxed);
  if (which == 1)
    prefill_sparse_kernel<<<queries, kThreads, kSmem, stream>>>(
        sink, rows, static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q), idxs,
        width, topk, query_topk);
  else if (which == 2)
    prefill_sparse_kernel_v2<<<queries, kThreads, kSmem2, stream>>>(
        sink, rows, static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q), idxs,
        width, topk, query_topk);
  else if (which == 3)
    prefill_sparse_kernel_v3<<<queries, kThreads, kSmem3, stream>>>(
        sink, rows, static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q), idxs,
        width, topk, query_topk);
  else
    prefill_sparse_kernel_v4<false><<<queries, kThreads4, kSmem4, stream>>>(
        sink, rows, static_cast<__nv_bfloat16*>(out), static_cast<const __nv_bfloat16*>(q), idxs,
        width, topk, query_topk, prefetch_stride.load(std::memory_order_relaxed), WoaOut{});
  return cudaGetLastError();
}

}  // namespace

// Test/bench knob: 1 the one-phase-per-chunk kernel, 2 the pipelined one, 3 the
// warp-specialized one (the default until 2026-09-29), 4 (or 0, the default) the
// producer/consumer one. All are byte-identical to the admitted cubin.
extern "C" void mirage_deepseek_v4_prefill_sparse_attention_variant(int value) {
  variant.store(value, std::memory_order_relaxed);
}

// Opts the kernel into its shared-memory plan; call once per device context
// before capturing launches (a launch does it lazily otherwise).
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare() { return prepare(); }

// Prefill layout: out bf16 [rows][32][512], q bf16 [rows][32][512], idxs int32
// [rows][width]. Query r processes the first L entries of its row, L =
// query_topk[r] (int32 [rows], clamped to [0, width]) when query_topk is not
// null, else topk; entries past L are never read and act as -1, i.e. query r
// equals the admitted cubin launched alone with topk = L (the decode launch of
// that query). Index -1 is masked; 0 <= idx < 128 addresses kv_ring row idx;
// 128 <= idx < 128 + chunk_rows addresses kv_chunk row idx - 128; larger
// indices address kv_compressed row idx - 128 - chunk_rows; other negative
// indices are zero rows with a 0 seed, like the reference's out-of-range rows.
// out must not alias the inputs.
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention(
    const void* sink, const void* kv_ring, const void* kv_chunk, const void* kv_compressed,
    int chunk_rows, void* out, const void* q, const void* idxs, int width, int topk,
    const int* query_topk, int rows, cudaStream_t stream) {
  if (chunk_rows < 0) return cudaErrorInvalidValue;
  const Rows r{static_cast<const unsigned char*>(kv_ring),
               static_cast<const unsigned char*>(kv_chunk),
               static_cast<const unsigned char*>(kv_compressed), chunk_rows, false};
  return launch(static_cast<const float*>(sink), r, out, q, static_cast<const int*>(idxs), width,
                topk, query_topk, rows, stream);
}

// The reference's own addressing (one kv of n rows; valid iff 0 <= idx < n),
// idxs [rows][topk] (row stride topk): with query_topk null, byte-identical to
// the admitted cubin at grid (rows, 1); with query_topk, query r equals the
// cubin launched alone on its row with topk = query_topk[r] (<= topk).
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_flat(
    const void* sink, const void* kv, int n, void* out, const void* q, const void* idxs,
    int topk, const int* query_topk, int rows, cudaStream_t stream) {
  const Rows r{static_cast<const unsigned char*>(kv), nullptr, nullptr, n, true};
  return launch(static_cast<const float*>(sink), r, out, q, static_cast<const int*>(idxs), topk,
                topk, query_topk, rows, stream);
}

// Fused sparse attention + serving WO-A input quant (replaces, in the prefill
// layer, mirage_deepseek_v4_prefill_sparse_attention into o followed by
// fill_positions and the frozen Triton quant launch at grid (padded, 32)).
// Same attention inputs, addressing and row semantics as
// mirage_deepseek_v4_prefill_sparse_attention (always the v4 kernel); instead of
// o it writes exactly what the Triton quant writes for o at positions
// position_base + r (r = 0 .. rows - 1):
//   woa_fp8 + r * 16384: the 32 x 512 E4M3 row (the WO-A GEMM's [4 groups][4096],
//     x_token = 16384, x_group = 4096; 16-byte aligned),
//   woa_scale[h * scale_stride + r]: UE8M0 word of head h, 128-dim block b in
//     byte b (the cubin's s_k = scale_stride, s_group = 8 * scale_stride),
//   woa_scale[h * scale_stride + rows + i] = 0 for i < pad_rows (the cubin's pad
//     programs: pad_rows = padded - M on the chunk's last rows, else 0).
// cos_sin: float rows of cs_stride (the cubin's cache_pos; >= 64, a multiple of
// 4, 16-byte aligned) per position, cos of rotary pair j at [j], sin at [32 + j].
// Row subsets: offset q, idxs, query_topk, woa_fp8 and woa_scale to row r0, pass
// rows = n, position_base = p0 + r0 and the full scale_stride.
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_woa(
    const void* sink, const void* kv_ring, const void* kv_chunk, const void* kv_compressed, int chunk_rows,
    const void* q, const void* idxs, int width, int topk, const int* query_topk, int rows, const float* cos_sin,
    int cs_stride, int position_base, void* woa_fp8, int* woa_scale, int scale_stride, int pad_rows,
    cudaStream_t stream) {
  if (chunk_rows < 0 || rows < 0 || width < 0 || (!query_topk && (topk < 0 || width < topk)) || !cos_sin ||
      !woa_fp8 || !woa_scale || scale_stride < rows + pad_rows || pad_rows < 0 || position_base < 0 ||
      cs_stride < 64 || cs_stride % 4 || reinterpret_cast<std::uintptr_t>(cos_sin) % 16 ||
      reinterpret_cast<std::uintptr_t>(woa_fp8) % 16)
    return cudaErrorInvalidValue;
  if (rows == 0) return cudaSuccess;
  const cudaError_t status = prepare();
  if (status != cudaSuccess) return status;
  const Rows r{static_cast<const unsigned char*>(kv_ring), static_cast<const unsigned char*>(kv_chunk),
               static_cast<const unsigned char*>(kv_compressed), chunk_rows, false};
  const WoaOut woa{cos_sin, cs_stride, position_base, static_cast<unsigned char*>(woa_fp8), woa_scale,
                   scale_stride, pad_rows, rows};
  prefill_sparse_kernel_v4<true><<<rows, kThreads4, kSmem4, stream>>>(
      static_cast<const float*>(sink), r, nullptr, static_cast<const __nv_bfloat16*>(q),
      static_cast<const int*>(idxs), width, topk, query_topk, prefetch_stride.load(std::memory_order_relaxed), woa);
  return cudaGetLastError();
}

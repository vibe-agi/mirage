// Multi-CTA twin of the admitted DeepSeek-V4.1 CSA2 sparse_attn cubin; the
// arithmetic contract is in include/mirage/backends/deepseek_v41_ffn/
// sparse_attention_v41.h. Only the schedule differs from the cubin:
//   kernel 1  one CTA per (64-entry block, query): the heads x 64-key score
//             chains of the block (every 16-head group of the rank: 2 at
//             world 2, 1 at world 4), scaled, to scratch
//   kernel 2  one CTA per (64-column slice, 16-head group, query): the block
//             maxima, their prefix (the cubin's running max: FMNMX is exact
//             and order-free), scale / p / P / the 64-value sum tree of every
//             block, the l recurrence, then O for its 64 columns block by block
// Every rounding step is explicit PTX with the cubin's operand order.
#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include "lc_common_v41.cuh"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace {

using namespace mirage_v41_lc;

constexpr int kMaxHeads = 32;    // one TP2 rank (world 4: 16, one group)
constexpr int kGroupHeads = 16;  // one cubin launch
constexpr int kDim = 512;
constexpr int kRowBytes = kDim * 2;
constexpr int kBlock = 64;       // TileLang `block`
constexpr int kMaxBlocks = MIRAGE_V41_SPARSE_MAX_TOPK / kBlock;
constexpr int kThreads = 256;
constexpr int kSlice = 64;       // output columns per CTA of kernel 2
constexpr int kSlices = kDim / kSlice;
constexpr int kStages = 3;       // V slice ring of kernel 2
constexpr int kPStride = kMaxBlocks * kBlock + 8;  // bf16 per P row (1296 B)
// scores_max initial value: the cubin's -0x1.93e5939a08ceap+99f, i.e. the
// float nearest to -1e30 (bits 0xf149f2ca).
constexpr float kMaxInit = -1.0e30F;

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float f_sub(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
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
__device__ __forceinline__ void ldsm_x2_trans(unsigned (&r)[2], unsigned address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(address));
}
// The cubin's expf (libdevice): fma.sat, fma.rm, add, fma, fma, ex2.approx,
// then 2^k * e -- split before the final multiply (FMUL, or the sink FFMA).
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
// The row of key/value entry `idx` is loaded only for idx != -1 and 0 <= idx < n
// (otherwise zero); the score chain is seeded 0 unless idx == -1 (-inf).
__device__ __forceinline__ bool row_valid(int idx, int n) { return idx != -1 && idx >= 0 && idx < n; }
// Row addresses: entries idx < split live at window + idx * 1024, the others at
// compressed + (idx - split) * 1024 (one base: split = n, compressed unused).
// Only the address depends on this; every value and predicate is the cubin's.
struct KvRows {
  const unsigned char* window;
  const unsigned char* compressed;
  int split;
  __device__ __forceinline__ const unsigned char* row(int idx) const {
    return idx < split ? window + static_cast<std::size_t>(idx) * kRowBytes
                       : compressed + static_cast<std::size_t>(idx - split) * kRowBytes;
  }
};

// ------------------------------------------------------------- kernel 1
// Groups 16-head groups per query (the rank's heads = 16 Groups).
template <int Groups>
struct ScoreSmem {
  unsigned char q[Groups * kGroupHeads * kRowBytes];  // chunk c of head h at c ^ (h & 7)
  unsigned char k[kBlock * kRowBytes];  // chunk c of key r at c ^ (r & 7)
  int idx[kBlock];
};

// grid (blocks, queries). S[s][h][64 t + j] = scaled score of entry 64 t + j.
template <int Groups>
__global__ void __launch_bounds__(kThreads, 1) twin_scores_kernel(
    KvRows kv, const __nv_bfloat16* __restrict__ q, const int* __restrict__ list, int n, int topk,
    float* __restrict__ scores, int s_stride) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int kHeads = Groups * kGroupHeads;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  ScoreSmem<Groups>& sm = *reinterpret_cast<ScoreSmem<Groups>*>(smem_raw);
  const int t = static_cast<int>(blockIdx.x), s = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid < kBlock) {
    const int j = t * kBlock + tid;
    sm.idx[tid] = j < topk ? list[static_cast<std::size_t>(s) * topk + j] : -1;
  }
  const unsigned q_s = smem_addr(sm.q), k_s = smem_addr(sm.k);
  const auto* q_bytes = reinterpret_cast<const unsigned char*>(q) +
                        static_cast<std::size_t>(s) * kHeads * kRowBytes;
  for (int c = tid; c < kHeads * 64; c += kThreads) {
    const int h = c >> 6, ch = c & 63;
    cp_async16(q_s + h * kRowBytes + ((ch ^ (h & 7)) << 4), q_bytes + h * kRowBytes + ch * 16, true);
  }
  __syncthreads();  // indices
  for (int c = tid; c < kBlock * 64; c += kThreads) {
    const int r = c >> 6, ch = c & 63;
    const int row = sm.idx[r];
    const bool valid = row_valid(row, n);
    cp_async16(k_s + r * kRowBytes + ((ch ^ (r & 7)) << 4), valid ? kv.row(row) + ch * 16 : q_bytes,
               valid);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();
  // Warp w: entries 8 w .. 8 w + 7 of the block, every 16-head tile; the 32
  // k-steps in dimension order from the seed.
  const int g = lane >> 2, t4 = lane & 3;
  const int key0 = 8 * warp + 2 * t4;
  const float seed0 = sm.idx[key0] != -1 ? 0.0F : neg_inf();
  const float seed1 = sm.idx[key0 + 1] != -1 ? 0.0F : neg_inf();
  float d[Groups][4];
#pragma unroll
  for (int mt = 0; mt < Groups; ++mt) {
    d[mt][0] = seed0;
    d[mt][1] = seed1;
    d[mt][2] = seed0;
    d[mt][3] = seed1;
  }
  const int kr = lane & 7;
  const unsigned k_rows = k_s + (8 * warp + kr) * kRowBytes;
#pragma unroll 4
  for (int kp = 0; kp < 16; ++kp) {
    unsigned b[4];
    const int kch = 4 * kp + (lane >> 3);
    ldsm_x4(b, k_rows + ((kch ^ kr) << 4));
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int ks = 2 * kp + step;
#pragma unroll
      for (int mt = 0; mt < Groups; ++mt) {
        unsigned a[4];
        const int qr = 16 * mt + (lane & 15);
        const int qch = 2 * ks + (lane >> 4);
        ldsm_x4(a, q_s + qr * kRowBytes + ((qch ^ (qr & 7)) << 4));
        mma_bf16(d[mt], a, b[2 * step], b[2 * step + 1]);
      }
    }
  }
  const float scale = __int_as_float(0x3d3504f3);  // 512^-0.5 as the cubin's FMUL
  float* out = scores + static_cast<std::size_t>(s) * kHeads * s_stride + t * kBlock + key0;
#pragma unroll
  for (int mt = 0; mt < Groups; ++mt)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int h = 16 * mt + g + (i >= 2 ? 8 : 0);
      out[static_cast<std::size_t>(h) * s_stride + (i & 1)] = f_mul(d[mt][i], scale);
    }
}

// ------------------------------------------------------------- kernel 2
struct PvSmem {
  unsigned short p[kGroupHeads][kPStride];         // P = bf16(p), all blocks
  float leaf[kGroupHeads][kMaxBlocks][32];        // (0 + p_a) + p_b per (warp, lane t4)
  float block_max[kGroupHeads][kMaxBlocks];
  float m[kGroupHeads][kMaxBlocks];               // running max after block t
  float scale[kMaxBlocks][kGroupHeads];
  float sum[kGroupHeads][kMaxBlocks];
  float l[kGroupHeads];
  unsigned char v[kStages][kBlock * kSlice * 2];  // [key][64 columns], chunk c at c ^ (key & 7)
};

// grid (slices, Groups head groups, queries).
template <int Groups>
__global__ void __launch_bounds__(kThreads, 1) twin_pv_kernel(
    const float* __restrict__ sink, KvRows kv, const int* __restrict__ list, int n, int topk,
    const float* __restrict__ scores, int s_stride, __nv_bfloat16* __restrict__ out) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int kHeads = Groups * kGroupHeads;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  PvSmem& sm = *reinterpret_cast<PvSmem*>(smem_raw);
  const int slice = static_cast<int>(blockIdx.x), group = static_cast<int>(blockIdx.y);
  const int s = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int blocks = (topk + kBlock - 1) / kBlock;
  const float* S = scores + (static_cast<std::size_t>(s) * kHeads + group * kGroupHeads) * s_stride;
  const auto issue_v = [&](int t) {
    const unsigned v_s = smem_addr(sm.v[t % kStages]);
    for (int c = tid; c < kBlock * 8; c += kThreads) {
      const int r = c >> 3, ch = c & 7;
      const int row = t * kBlock + r < topk ? list[static_cast<std::size_t>(s) * topk + t * kBlock + r] : -1;
      const bool valid = row_valid(row, n);
      cp_async16(v_s + r * (kSlice * 2) + ((ch ^ (r & 7)) << 4),
                 valid ? kv.row(row) + slice * kSlice * 2 + ch * 16
                       : reinterpret_cast<const unsigned char*>(sink),
                 valid);
    }
    cp_commit();
  };
  if (blocks > 0) issue_v(0);
  if (blocks > 1) issue_v(1);
  // Block maxima (FMNMX from -inf: order-free), one thread per (head, block).
  for (int e = tid; e < kGroupHeads * blocks; e += kThreads) {
    const int h = e / blocks, t = e % blocks;
    const float* row = S + static_cast<std::size_t>(h) * s_stride + t * kBlock;
    float best = neg_inf();
    for (int j = 0; j < kBlock; ++j) best = f_max(best, row[j]);
    sm.block_max[h][t] = best;
  }
  __syncthreads();
  // Running max m_t = max(m_{t-1}, block max) from -1e30, scale = expf(m_{t-1} - m_t).
  if (tid < kGroupHeads) {
    float m = kMaxInit;
    for (int t = 0; t < blocks; ++t) {
      const float m_new = f_max(sm.block_max[tid][t], m);
      sm.scale[t][tid] = ref_expf(f_sub(m, m_new));
      sm.m[tid][t] = m_new;
      m = m_new;
    }
  }
  __syncthreads();
  // p = expf(S - m_t) of every entry, P = bf16(p), and the tree leaves
  // (0 + p[8w + 2t4]) + p[8w + 2t4 + 1] (the cubin thread (w, t4)'s two keys).
  for (int e = tid; e < kGroupHeads * blocks * 32; e += kThreads) {
    const int h = e / (blocks * 32), rest = e % (blocks * 32);
    const int t = rest / 32, wl = rest % 32;  // wl = 4 w + t4
    const int key = t * kBlock + 8 * (wl >> 2) + 2 * (wl & 3);
    const float m = sm.m[h][t];
    const float pa = ref_expf(f_add(S[static_cast<std::size_t>(h) * s_stride + key], -m));
    const float pb = ref_expf(f_add(S[static_cast<std::size_t>(h) * s_stride + key + 1], -m));
    sm.p[h][key] = bf16_rn(pa);
    sm.p[h][key + 1] = bf16_rn(pb);
    sm.leaf[h][t][wl] = f_add(f_add(0.0F, pa), pb);
  }
  __syncthreads();
  // Block sums: warps ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)), then lanes (c0+c2)+(c1+c3).
  for (int e = tid; e < kGroupHeads * blocks; e += kThreads) {
    const int h = e / blocks, t = e % blocks;
    const float* leaf = sm.leaf[h][t];
    float c[4];
#pragma unroll
    for (int t4 = 0; t4 < 4; ++t4) {
      const auto sw = [&](int w) { return leaf[4 * w + t4]; };
      c[t4] = f_add(f_add(f_add(sw(0), sw(4)), f_add(sw(2), sw(6))),
                    f_add(f_add(sw(1), sw(5)), f_add(sw(3), sw(7))));
    }
    sm.sum[h][t] = f_add(f_add(c[0], c[2]), f_add(c[1], c[3]));
  }
  __syncthreads();
  if (tid < kGroupHeads) {
    float l = 0.0F;
    for (int t = 0; t < blocks; ++t) l = f_fma(sm.scale[t][tid], l, sm.sum[tid][t]);
    const float m_final = blocks > 0 ? sm.m[tid][blocks - 1] : kMaxInit;
    const ExpParts parts = exp_parts(f_add(sink[group * kGroupHeads + tid], -m_final));
    sm.l[tid] = f_fma(parts.two_k, parts.e, l);
  }
  // O for this CTA's 64 columns: warp w -> columns 8 w .. 8 w + 7 of the slice.
  const int g = lane >> 2, t4 = lane & 3;
  float acc[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  const unsigned p_s = smem_addr(&sm.p[0][0]);
  for (int t = 0; t < blocks; ++t) {
    if (t + 1 < blocks) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();
    if (t + 2 < blocks) issue_v(t + 2);
    const float slo = sm.scale[t][g], shi = sm.scale[t][g + 8];
    acc[0] = f_mul(slo, acc[0]);
    acc[1] = f_mul(slo, acc[1]);
    acc[2] = f_mul(shi, acc[2]);
    acc[3] = f_mul(shi, acc[3]);
    const unsigned v_s = smem_addr(sm.v[t % kStages]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      unsigned a[4];
      ldsm_x4(a, p_s + ((lane & 15) * kPStride + t * kBlock + 16 * c + 8 * (lane >> 4)) * 2);
      const int key = 16 * c + (lane & 15);
      unsigned b[2];
      ldsm_x2_trans(b, v_s + key * (kSlice * 2) + ((warp ^ (key & 7)) << 4));
      mma_bf16(acc, a, b[0], b[1]);
    }
  }
  __syncthreads();  // l
  const float l_lo = sm.l[g], l_hi = sm.l[g + 8];
  auto* rows = reinterpret_cast<unsigned*>(out + (static_cast<std::size_t>(s) * kHeads + group * kGroupHeads) * kDim);
  const int column = slice * kSlice + 8 * warp + 2 * t4;
  rows[(g * kDim + column) / 2] = static_cast<unsigned>(bf16_rn(f_div(acc[0], l_lo))) |
                                  (static_cast<unsigned>(bf16_rn(f_div(acc[1], l_lo))) << 16);
  rows[((g + 8) * kDim + column) / 2] = static_cast<unsigned>(bf16_rn(f_div(acc[2], l_hi))) |
                                        (static_cast<unsigned>(bf16_rn(f_div(acc[3], l_hi))) << 16);
}

template <int Groups>
cudaError_t prepare_groups() {
  cudaError_t status = cudaFuncSetAttribute(twin_scores_kernel<Groups>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(sizeof(ScoreSmem<Groups>)));
  if (status == cudaSuccess)
    status = cudaFuncSetAttribute(twin_pv_kernel<Groups>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  static_cast<int>(sizeof(PvSmem)));
  return status;
}
std::atomic<bool> prepared{false};
cudaError_t prepare() {
  if (prepared.load(std::memory_order_acquire)) return cudaSuccess;
  cudaError_t status = prepare_groups<2>();
  if (status == cudaSuccess) status = prepare_groups<1>();
  if (status == cudaSuccess) prepared.store(true, std::memory_order_release);
  return status;
}

}  // namespace

extern "C" unsigned long long mirage_v41_sparse_attention_scratch_bytes(int queries, int topk) {
  if (queries <= 0 || topk < 0) return 0;
  const unsigned long long entries = static_cast<unsigned long long>((topk + kBlock - 1) / kBlock) * kBlock;
  return static_cast<unsigned long long>(queries) * kMaxHeads * entries * sizeof(float);
}

namespace {

template <int Groups>
cudaError_t launch_twin(const void* sink, KvRows kv, void* out, const void* q, const void* list,
                        int n, int topk, int queries, void* scratch,
                        unsigned long long scratch_bytes, cudaStream_t stream) {
  if (queries < 0 || queries > 65535 || topk < 0 || topk > MIRAGE_V41_SPARSE_MAX_TOPK || n < 0)
    return cudaErrorInvalidValue;
  if (queries == 0) return cudaSuccess;
  if (!sink || !out || !q || (topk > 0 && (!list || !scratch)) ||
      scratch_bytes < mirage_v41_sparse_attention_scratch_bytes(queries, topk) ||
      reinterpret_cast<std::uintptr_t>(scratch) % 256 != 0)
    return cudaErrorInvalidValue;
  const cudaError_t status = prepare();
  if (status != cudaSuccess) return status;
  const int blocks = (topk + kBlock - 1) / kBlock;
  const int s_stride = blocks * kBlock;
  // Programmatic dependent launches (both kernels wait at entry, pdl_v41.cuh).
  if (blocks > 0) {
    const cudaError_t launched = mirage_v41_pdl_launch(
        twin_scores_kernel<Groups>,
        dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(queries)), dim3(kThreads),
        sizeof(ScoreSmem<Groups>), stream, kv, static_cast<const __nv_bfloat16*>(q),
        static_cast<const int*>(list), n, topk, static_cast<float*>(scratch), s_stride);
    if (launched != cudaSuccess) return launched;
  }
  const cudaError_t launched = mirage_v41_pdl_launch(
      twin_pv_kernel<Groups>, dim3(kSlices, Groups, static_cast<unsigned>(queries)),
      dim3(kThreads), sizeof(PvSmem), stream, static_cast<const float*>(sink), kv,
      static_cast<const int*>(list), n, topk, static_cast<const float*>(scratch), s_stride,
      static_cast<__nv_bfloat16*>(out));
  if (launched != cudaSuccess) return launched;
  return cudaGetLastError();
}

}  // namespace

extern "C" cudaError_t mirage_v41_sparse_attention_prepare(void) { return prepare(); }

extern "C" cudaError_t mirage_v41_sparse_attention(const void* sink, const void* kv, void* out,
                                                   const void* q, const void* list, int n,
                                                   int topk, int queries, void* scratch,
                                                   unsigned long long scratch_bytes,
                                                   cudaStream_t stream) {
  if (!kv && queries > 0) return cudaErrorInvalidValue;
  const auto* base = static_cast<const unsigned char*>(kv);
  return launch_twin<2>(sink, KvRows{base, base, n}, out, q, list, n, topk, queries, scratch,
                        scratch_bytes, stream);
}

extern "C" cudaError_t mirage_v41_sparse_attention_split(
    const void* sink, const void* window_kv, int split, const void* compressed_kv,
    int compressed_rows, void* out, const void* q, const void* list, int topk, int queries,
    void* scratch, unsigned long long scratch_bytes, cudaStream_t stream) {
  return mirage_v41_sparse_attention_split_heads(32, sink, window_kv, split, compressed_kv,
                                                 compressed_rows, out, q, list, topk, queries,
                                                 scratch, scratch_bytes, stream);
}

extern "C" cudaError_t mirage_v41_sparse_attention_split_heads(
    int heads, const void* sink, const void* window_kv, int split, const void* compressed_kv,
    int compressed_rows, void* out, const void* q, const void* list, int topk, int queries,
    void* scratch, unsigned long long scratch_bytes, cudaStream_t stream) {
  if ((heads != 32 && heads != 16) || split < 0 || compressed_rows < 0 ||
      static_cast<long long>(split) + compressed_rows > 2147483647LL ||
      (queries > 0 && ((split > 0 && !window_kv) || (compressed_rows > 0 && !compressed_kv))))
    return cudaErrorInvalidValue;
  const KvRows kv{static_cast<const unsigned char*>(window_kv),
                  static_cast<const unsigned char*>(compressed_kv), split};
  return heads == 32 ? launch_twin<2>(sink, kv, out, q, list, split + compressed_rows, topk,
                                      queries, scratch, scratch_bytes, stream)
                     : launch_twin<1>(sink, kv, out, q, list, split + compressed_rows, topk,
                                      queries, scratch, scratch_bytes, stream);
}

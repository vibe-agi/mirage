// Sparse attention of M query rows (one TP rank, both 16-head chunks): a twin
// of the admitted CSA2 cubin (sparse_attn_kernel__kernel, the C1 decode's
// kernel), transcribed from its TileLang source (native-csa2-mhc/oracle/
// generated/csa2.cu, TileLang 0.1.12, nvcc 13.0.88, no fast math): the same
// CTA (256 threads, 86,016 B shared, one CTA per query and 16-head chunk), the
// same swizzled shared layouts, ldmatrix / mma.sync.m16n8k16 bf16 / stmatrix
// sequence, butterfly reductions (tl::AllReduce), expf / division / scale
// expressions, in the same order. Only the addressing differs:
//   * KV row idx comes from one of two bases: the span's combined window rows
//     (ring copy [0, 128), then the span's rows) for idx < window_rows, else the
//     compressed KV state at idx - window_rows (the cubin gets one kv base);
//   * the list length is per query (the decode passes each query's own
//     topk_count), the list is shared by the two chunks;
//   * the chunk plays the cubin's batch index for q, o and the sink.
// The per-query list is the decode's (glue deepseek_v41_full_topk /
// V4's mirage_v41_attention_list): window part (p == 0) ? [p] : positions
// p - 127 .. p oldest first, -1 for positions < 0; then the query's selected
// compressed rows ascending (min(512, c) entries); length (p == 0 ? 1 : 128) +
// min(512, c). tests/v41_prefill_attention_test.cu gates the twin against the
// cubin per query and the whole layer against M decode steps.
#include "prefill_common_v41.cuh"
#include "prefill_internal_v41.hpp"

#include <math_constants.h>

#include "mirage/backends/deepseek_v41_ffn/sparse_attention_v41.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

// The cubin source's float literals (-1e30 and 512^-0.5 written with double
// precision hex digits) are kept verbatim; nvcc rounds them to the same floats.
#pragma nv_diag_suppress 1046

namespace mirage_v41_prefill {
namespace {

constexpr int kWidth = 640;
constexpr int kSmem = 86016;

__device__ __host__ __forceinline__ int compressed_count(int position, int ratio) {
  const int c = ratio == 0 ? 0 : (position + 1) / ratio;
  return c < 512 ? c : 512;
}

__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldsm_x4(const void* smem, void* dst) {
  int* v = static_cast<int*>(dst);
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(smem_u32(smem)));
}
__device__ __forceinline__ void ldsm_x2(const void* smem, void* dst) {
  int* v = static_cast<int*>(dst);
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(v[0]), "=r"(v[1])
               : "r"(smem_u32(smem)));
}
__device__ __forceinline__ void ldsm_x4_trans(const void* smem, void* dst) {
  int* v = static_cast<int*>(dst);
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(smem_u32(smem)));
}
__device__ __forceinline__ void stsm_x2(void* smem, unsigned v0, unsigned v1) {
  asm volatile("stmatrix.sync.aligned.x2.m8n8.shared.b16 [%0], {%1, %2};\n" ::"r"(smem_u32(smem)), "r"(v0), "r"(v1));
}
__device__ __forceinline__ void stsm_x4(void* smem, unsigned v0, unsigned v1, unsigned v2, unsigned v3) {
  asm volatile("stmatrix.sync.aligned.x4.m8n8.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(smem_u32(smem)), "r"(v0),
               "r"(v1), "r"(v2), "r"(v3));
}
// cute SM80_16x8x16_F32BF16BF16F32_TN (tl::mma_sync<bf16, bf16, f32, 16, 8, 16, false, true>).
__device__ __forceinline__ void mma_bf16(float* c, const void* a_raw, const void* b_raw) {
  const unsigned* a = static_cast<const unsigned*>(a_raw);
  const unsigned* b = static_cast<const unsigned*>(b_raw);
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]),
        "f"(c[3]));
}
// tl::NamedBarrier<256>::sync<phase>().
template <int Phase>
__device__ __forceinline__ void named_sync() {
  asm volatile("bar.sync %0, %1;" : : "r"(Phase), "r"(256));
}
struct MaxOp {
  __device__ __forceinline__ float operator()(float x, float y) const { return fmaxf(x, y); }
};
struct SumOp {
  __device__ __forceinline__ float operator()(float x, float y) const { return x + y; }
};
// tl::AllReduce<Op, 256, 32, 0, NamedBarrier<256>>::run(x, red_buf): XOR
// butterfly over offsets 128, 64, 32 through shared memory.
template <class Op>
__device__ __forceinline__ float reduce_warps(float x, float* red) {
  const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
  for (int offset = 128; offset >= 32; offset >>= 1) {
    named_sync<1>();
    red[tid] = x;
    named_sync<2>();
    x = Op()(x, red[tid ^ offset]);
  }
  return x;
}
// tl::AllReduce<Op, 4, 1>::run(x): shfl_xor 2, then 1.
template <class Op>
__device__ __forceinline__ float reduce_quad(float x) {
  x = Op()(x, __shfl_xor_sync(0xffffffffU, x, 2));
  x = Op()(x, __shfl_xor_sync(0xffffffffU, x, 1));
  return x;
}
__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
  return static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
         (static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

// grid (queries, chunks: 2 at world 2, 1 at world 4); per CTA the cubin's (bx = query, by = chunk) with
// m = queries, and the kv row of entry idx from the two bases.
__global__ void __launch_bounds__(256, 1)
    sparse_rows(const float* __restrict__ attn_sink, const __nv_bfloat16* __restrict__ window_kv, int window_rows,
                const __nv_bfloat16* __restrict__ compressed_kv, int n, __nv_bfloat16* __restrict__ o,
                const __nv_bfloat16* __restrict__ q, const int* __restrict__ lists, int list_stride,
                const int* __restrict__ lengths, int m) {
  MIRAGE_V41_PDL_ENTRY();
  extern __shared__ __align__(1024) unsigned char buf_dyn_shmem[];
  __nv_bfloat16* o_shared = reinterpret_cast<__nv_bfloat16*>(buf_dyn_shmem + 0);
  __nv_bfloat16* q_shared = reinterpret_cast<__nv_bfloat16*>(buf_dyn_shmem + 0);
  __nv_bfloat16* kv_shared = reinterpret_cast<__nv_bfloat16*>(buf_dyn_shmem + 16384);
  __nv_bfloat16* acc_s_cast = reinterpret_cast<__nv_bfloat16*>(buf_dyn_shmem + 81920);
  float* workspace = reinterpret_cast<float*>(buf_dyn_shmem + 83968);
  float* workspace_1 = reinterpret_cast<float*>(buf_dyn_shmem + 84992);
  const int tid = static_cast<int>(threadIdx.x);
  const int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  const int topk = lengths[bx];
  const int* topk_idxs = lists + static_cast<std::size_t>(bx) * list_stride;
  float acc_o[32];
  float sum_exp[2];
  float scores_max[2];
  int idxs[2];
  float acc_s[4];
  float scores_max_prev[2];
  float scores_max_clear[2];
  float scores_scale[2];
  float scores_sum[2];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc_o[i] = 0.0F;
  sum_exp[0] = sum_exp[1] = 0.0F;
  scores_max[0] = scores_max[1] = -0x1.93e5939a08ceap+99f;
#pragma unroll
  for (int i_1 = 0; i_1 < 4; ++i_1) {
    *reinterpret_cast<uint4*>(
        q_shared + ((((((((tid & 63) >> 3) * 1024) + (i_1 * 256)) + ((tid >> 6) * 64)) +
                       (((((tid & 7) >> 2) + (i_1 & 1)) & 1) * 32)) +
                      ((((tid >> 7) + ((tid & 3) >> 1)) & 1) * 16)) +
                     (((((tid & 127) >> 6) + (tid & 1)) & 1) * 8))) =
        *reinterpret_cast<const uint4*>(q + ((static_cast<std::int64_t>(bx) * 8192) +
                                             (static_cast<std::int64_t>(by) * m * 8192) +
                                             (static_cast<std::int64_t>(i_1) * 2048) +
                                             (static_cast<std::int64_t>(tid) * 8)));
  }
  for (int t = 0; t < ((topk + 63) >> 6); ++t) {
#pragma unroll
    for (int i_2 = 0; i_2 < 2; ++i_2) {
      const int e = t * 64 + ((tid >> 5) * 8) + ((tid & 3) * 2) + i_2;
      idxs[i_2] = e < topk ? topk_idxs[e] : -1;
    }
    __syncthreads();
    // The block's 64 KV rows, into the cubin's layout: entry e = 8 w + 2 l + h of
    // the cubin's loader thread (warp w, lane l < 4) at chunk ch lands where that
    // thread's iteration i_3 = 64 h + ch stores it. All 256 threads load (the
    // cubin uses lanes 0..3 of each warp); the shared bytes are the same.
#pragma unroll 4
    for (int v = tid; v < 64 * 64; v += 256) {
      const int e = v >> 6, ch = v & 63;
      const int w = e >> 3, l = (e & 7) >> 1, h = e & 1;
      const int entry = t * 64 + e;
      const int idx = entry < topk ? topk_idxs[entry] : -1;
      uint4 condval_1 = make_uint4(0, 0, 0, 0);
      if (idx != -1 && 0 <= idx && idx < n) {
        const __nv_bfloat16* row = idx < window_rows
                                       ? window_kv + static_cast<std::int64_t>(idx) * 512
                                       : compressed_kv + static_cast<std::int64_t>(idx - window_rows) * 512;
        condval_1 = *reinterpret_cast<const uint4*>(row + ch * 8);
      }
      *reinterpret_cast<uint4*>(kv_shared + ((((((((ch >> 3) * 4096) + (w * 512)) + (l * 128)) + (h * 64)) +
                                               (((((ch & 7) >> 2) + (l >> 1)) & 1) * 32)) +
                                              (((((ch & 3) >> 1) + (l & 1)) & 1) * 16)) +
                                             (((h + (ch & 1)) & 1) * 8))) = condval_1;
    }
#pragma unroll
    for (int i_4 = 0; i_4 < 4; ++i_4) acc_s[i_4] = idxs[i_4 & 1] != -1 ? 0.0F : -CUDART_INF_F;
    {
      __nv_bfloat16 A_local[8];
      __nv_bfloat16 B_local[4];
      __syncthreads();
      for (int ki = 0; ki < 32; ++ki) {
        ldsm_x4(&q_shared[((((ki >> 2) * 1024) + (((tid & 15) >> 3) * 512)) +
                           (((((tid & 15) * 64) + (((((tid & 7) >> 2) + ((ki & 3) >> 1)) & 1) * 32)) +
                             (((((tid & 3) >> 1) + (ki & 1)) & 1) * 16) +
                             (((((tid & 31) >> 4) + (tid & 1)) & 1) * 8)) &
                            511))],
                A_local);
        ldsm_x2(&kv_shared[(((((((ki >> 2) * 4096) + (((((tid >> 5) + ((tid & 31) >> 4)) & 7) * 512))) +
                               ((tid & 7) * 64)) +
                              (((((tid & 7) >> 2) + ((ki & 3) >> 1)) & 1) * 32)) +
                             (((((tid & 3) >> 1) + (ki & 1)) & 1) * 16)) +
                            (((((tid & 15) >> 3) + (tid & 1)) & 1) * 8))],
                B_local);
        mma_bf16(acc_s, A_local, B_local);
      }
    }
#pragma unroll
    for (int i_5 = 0; i_5 < 4; ++i_5) acc_s[i_5] = (acc_s[i_5] * 0x1.6a09e667f3bcdp-5f);
    scores_max_prev[0] = scores_max[0];
    scores_max_prev[1] = scores_max[1];
    __syncthreads();
#pragma unroll
    for (int i_6 = 0; i_6 < 2; ++i_6) {
      scores_max_clear[i_6] = -CUDART_INF_F;
#pragma unroll
      for (int rv = 0; rv < 2; ++rv) scores_max_clear[i_6] = fmaxf(scores_max_clear[i_6], acc_s[(i_6 * 2) + rv]);
      scores_max_clear[i_6] = reduce_warps<MaxOp>(scores_max_clear[i_6], workspace_1);
      scores_max_clear[i_6] = reduce_quad<MaxOp>(scores_max_clear[i_6]);
      scores_max[i_6] = fmaxf(scores_max[i_6], scores_max_clear[i_6]);
    }
#pragma unroll
    for (int i_7 = 0; i_7 < 2; ++i_7) scores_scale[i_7] = expf((scores_max_prev[i_7] - scores_max[i_7]));
#pragma unroll
    for (int i_8 = 0; i_8 < 4; ++i_8) acc_s[i_8] = expf((acc_s[i_8] - scores_max[(i_8 >> 1)]));
    __syncthreads();
#pragma unroll
    for (int i_9 = 0; i_9 < 2; ++i_9) {
      scores_sum[i_9] = 0.0F;
#pragma unroll
      for (int rv_1 = 0; rv_1 < 2; ++rv_1) scores_sum[i_9] = (scores_sum[i_9] + acc_s[((i_9 * 2) + rv_1)]);
      scores_sum[i_9] = reduce_warps<SumOp>(scores_sum[i_9], workspace);
      scores_sum[i_9] = reduce_quad<SumOp>(scores_sum[i_9]);
    }
#pragma unroll
    for (int i_10 = 0; i_10 < 2; ++i_10) sum_exp[i_10] = ((sum_exp[i_10] * scores_scale[i_10]) + scores_sum[i_10]);
    stsm_x2(&acc_s_cast[((((tid & 15) >> 3) * 512) +
                         (((((tid & 15) * 64) + (((((tid >> 7) + ((tid & 7) >> 2)) & 1) * 32))) +
                           (((((tid & 127) >> 6) + ((tid & 3) >> 1)) & 1) * 16) +
                           (((((tid & 63) >> 5) + (tid & 1)) & 1) * 8)) &
                          511))],
            pack_bf16x2(acc_s[0], acc_s[1]), pack_bf16x2(acc_s[2], acc_s[3]));
#pragma unroll
    for (int i_11 = 0; i_11 < 32; ++i_11) acc_o[i_11] = (acc_o[i_11] * scores_scale[((i_11 & 3) >> 1)]);
    {
      __nv_bfloat16 A_local_1[8];
      __nv_bfloat16 B_local_1[32];
      __syncthreads();
      for (int ki_1 = 0; ki_1 < 4; ++ki_1) {
        ldsm_x4(&acc_s_cast[((((tid & 15) >> 3) * 512) +
                             (((((tid & 15) * 64) + (((((tid & 7) >> 2) + (ki_1 >> 1)) & 1) * 32)) +
                               (((((tid & 3) >> 1) + (ki_1 & 1)) & 1) * 16) +
                               (((((tid & 31) >> 4) + (tid & 1)) & 1) * 8)) &
                              511))],
                A_local_1);
        for (int i_12 = 0; i_12 < 4; ++i_12) {
          ldsm_x4_trans(&kv_shared[((((tid >> 5) * 4096) + (ki_1 * 1024)) + (((tid & 15) >> 3) * 512)) +
                                   (((((tid & 15) * 64) + (((((tid & 7) >> 2) + (i_12 >> 1)) & 1) * 32)) +
                                     (((((tid & 3) >> 1) + (i_12 & 1)) & 1) * 16) +
                                     (((((tid & 31) >> 4) + (tid & 1)) & 1) * 8)) &
                                    511)],
                        &B_local_1[i_12 * 8]);
        }
        for (int j = 0; j < 4; ++j) {
          mma_bf16(acc_o + (j * 8), A_local_1, B_local_1 + (j * 8));
          mma_bf16(acc_o + ((j * 8) + 4), A_local_1, B_local_1 + ((j * 8) + 4));
        }
      }
    }
  }
#pragma unroll
  for (int i_13 = 0; i_13 < 2; ++i_13)
    sum_exp[i_13] = (sum_exp[i_13] + expf((attn_sink[by * 16 + ((i_13 * 8) + ((tid & 31) >> 2))] - scores_max[i_13])));
#pragma unroll
  for (int i_14 = 0; i_14 < 32; ++i_14) acc_o[i_14] = (acc_o[i_14] / sum_exp[((i_14 & 3) >> 1)]);
  __syncthreads();
#pragma unroll
  for (int i_15 = 0; i_15 < 4; ++i_15) {
    stsm_x4(&o_shared[((((tid & 15) * 512) + ((tid >> 5) * 64)) + (i_15 * 16)) + (((tid & 31) >> 4) * 8)],
            pack_bf16x2(acc_o[(i_15 * 8)], acc_o[((i_15 * 8) + 1)]),
            pack_bf16x2(acc_o[((i_15 * 8) + 2)], acc_o[((i_15 * 8) + 3)]),
            pack_bf16x2(acc_o[((i_15 * 8) + 4)], acc_o[((i_15 * 8) + 5)]),
            pack_bf16x2(acc_o[((i_15 * 8) + 6)], acc_o[((i_15 * 8) + 7)]));
  }
  __syncthreads();
#pragma unroll
  for (int i_16 = 0; i_16 < 4; ++i_16) {
    *reinterpret_cast<uint4*>(o + ((static_cast<std::int64_t>(bx) * 8192) + (static_cast<std::int64_t>(by) * m * 8192) +
                                   (static_cast<std::int64_t>(i_16) * 2048) + (static_cast<std::int64_t>(tid) * 8))) =
        *reinterpret_cast<const uint4*>(o_shared + ((i_16 * 2048) + (tid * 8)));
  }
}

// Per query p = p0 + r: the decode's list in the twin's index space
// ([0, window_rows) window rows, then compressed row j at window_rows + j).
__global__ void __launch_bounds__(256) build_lists(int* lists, int width, int* lengths, int p0, int ratio,
                                                   int window_position0, int window_rows,
                                                   const int* compressed_lists) {
  MIRAGE_V41_PDL_ENTRY();
  const int query = static_cast<int>(blockIdx.x);
  const int p = p0 + query;
  int* out = lists + static_cast<std::size_t>(query) * width;
  const int window = p == 0 ? 1 : 128;
  const int compressed = compressed_count(p, ratio);
  if (threadIdx.x == 0) lengths[query] = window + compressed;
  for (int e = static_cast<int>(threadIdx.x); e < width; e += 256) {
    int value = -1;
    if (e < window) {
      const int qpos = p == 0 ? 0 : p - 127 + e;
      if (qpos >= 0) value = qpos >= window_position0 ? 128 + (qpos - window_position0) : qpos % 128;
    } else if (e < window + compressed) {
      const int key = compressed_lists[static_cast<std::size_t>(query) * 512 + (e - window)];
      value = key >= 0 ? window_rows + key : -1;
    }
    out[e] = value;
  }
}

// Verify spans (rows <= span_twin_rows()) run the decode's multi-CTA twin of the same
// cubin (sparse_attention_v41.h, mirage_v41_sparse_attention_split_heads: the
// kernel the one-token attention runs) with queries = rows: one list width for
// all rows, the span's longest (its last row's), the shorter rows padded with
// -1 entries (key -inf, p = 0: scale expf(0) = 1, l and O unchanged, as in the
// cubin's own padded last block). Its fp32 score scratch follows the lists.
// A1b: scratch for up to kSpanTwinMaxRows rows; span_twin_rows() of them take the twin.
constexpr int kSplitRows = kSpanTwinMaxRows;
std::size_t lists_bytes(int rows) {
  return static_cast<std::size_t>(rows) * kWidth * sizeof(int) + ((static_cast<std::size_t>(rows) * 4 + 255) & ~std::size_t{255});
}
bool split_enabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PREFILL_SPARSE_SPLIT");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

}  // namespace

std::size_t sparse_scratch_bytes(int rows) {
  return lists_bytes(rows) +
         (rows <= kSplitRows ? mirage_v41_sparse_attention_scratch_bytes(rows, MIRAGE_V41_SPARSE_MAX_TOPK) + 256 : 0);
}

cudaError_t sparse_attention(const MirageV41Prefill&, const SparseArgs& a, cudaStream_t stream) {
  if (a.rows <= 0) return cudaSuccess;
  static std::once_flag once;
  static cudaError_t configured = cudaSuccess;
  std::call_once(once, [] {
    configured = cudaFuncSetAttribute(sparse_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  });
  if (configured != cudaSuccess) return configured;
  const int window_rows = 128 + (a.p0 + a.rows - a.window_position0);
  const long long n = static_cast<long long>(window_rows) + (a.ratio == 0 ? 0 : a.capacity);
  if (n >= (1LL << 31) - 1 || a.rows > 65535 * 64 || (a.chunks != 1 && a.chunks != 2))
    return cudaErrorInvalidValue;
  int* lengths = reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(a.indices) +
                                        static_cast<std::size_t>(a.rows) * kWidth * sizeof(int));
  if (a.rows <= span_twin_rows() && split_enabled()) {
    const int last = a.p0 + a.rows - 1;
    const int topk = (last == 0 ? 1 : 128) + compressed_count(last, a.ratio);
    pdl_launch(build_lists, dim3(static_cast<unsigned>(a.rows)), dim3(256), 0, stream, a.indices, topk, lengths, a.p0,
               a.ratio, a.window_position0, window_rows, a.lists);
    if (const cudaError_t status = cudaGetLastError(); status != cudaSuccess) return status;
    void* scratch = reinterpret_cast<unsigned char*>(a.indices) + lists_bytes(a.rows);
    const unsigned long long scratch_bytes = mirage_v41_sparse_attention_scratch_bytes(a.rows, MIRAGE_V41_SPARSE_MAX_TOPK);
    const std::size_t chunk_elements = static_cast<std::size_t>(a.rows) * 16 * 512;
    for (int chunk = 0; chunk < a.chunks; ++chunk)
      if (const cudaError_t status = mirage_v41_sparse_attention_split_heads(
              16, a.sink + chunk * 16, a.window, window_rows, a.ratio == 0 ? nullptr : a.kv_cache,
              a.ratio == 0 ? 0 : a.capacity, static_cast<__nv_bfloat16*>(a.out) + chunk * chunk_elements,
              static_cast<const __nv_bfloat16*>(a.q) + chunk * chunk_elements, a.indices, topk, a.rows, scratch,
              scratch_bytes, stream);
          status != cudaSuccess)
        return status;
    return cudaSuccess;
  }
  pdl_launch(build_lists, dim3(static_cast<unsigned>(a.rows)), dim3(256), 0, stream, a.indices, kWidth, lengths, a.p0,
             a.ratio, a.window_position0, window_rows, a.lists);
  pdl_launch(sparse_rows, dim3(dim3(static_cast<unsigned>(a.rows), static_cast<unsigned>(a.chunks))), dim3(256), kSmem,
             stream, a.sink, static_cast<const __nv_bfloat16*>(a.window), window_rows,
             static_cast<const __nv_bfloat16*>(a.kv_cache), static_cast<int>(n), static_cast<__nv_bfloat16*>(a.out),
             static_cast<const __nv_bfloat16*>(a.q), a.indices, kWidth, lengths, a.rows);
  return cudaGetLastError();
}

}  // namespace mirage_v41_prefill

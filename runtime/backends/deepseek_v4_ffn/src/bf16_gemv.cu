// Bit-exact twin of the cuBLAS 13.1.1 (cublasLt) gemvx kernel that serves
// cublasGemmEx(T, N, m, 1, k, 1.0f, A bf16 lda, x bf16, 0.0f, y fp32,
// CUBLAS_COMPUTE_32F_PEDANTIC) on GB10 (sm_120 SASS). Derived from that SASS
// and verified bit for bit against cuBLAS (tests/bf16_gemv_test.cu):
//   * row r is owned by Tx threads; thread t keeps one fp32 chain from +0,
//     acc = fma(A[r][k], x[k], acc) for k = t, t + Tx, t + 2 Tx, ... ascending;
//   * the Tx partials are summed by the halving tree s[t] + s[t + w/2],
//     w = Tx, Tx/2, ..., 2;
//   * y = fma(alpha, sum, +0) + (+0) (the empty bias slot turns -0 into +0).
// cuBLAS picks Tx = 16 for m = 768..1024 and m >= 16384 (the LM head), 32 for
// m <= 448 and 1536..8192, and (16, 8) blocks for 512..640; only Tx matters.
// This version streams each row in 16-byte loads and transposes through a
// per-warp shared tile, reaching the raw read bandwidth on the LM head
// (2.28 ms vs 3.10 ms per 64640 x 4096 shard).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

// Rows row0 .. row0 + 32 / TX - 1 of y = alpha * A x for one warp; xs is x in
// shared memory, tile this warp's (32 / TX) x (16 TX + 16) staging tile. The
// row-to-warp assignment does not enter the arithmetic.
template <int TX, int DEPTH>
__device__ __forceinline__ void gemv_warp_rows(
    const unsigned short* __restrict__ ab, int lda,
    const unsigned short* xs, unsigned short* tile, float* __restrict__ y,
    int m, int k, float alpha, int row0, int lane) {
  constexpr int segment = 16 * TX;       // elements per row per step (16 per chain)
  constexpr int pitch = segment + 16;    // padded tile row (elements)
  constexpr int pieces = segment / 8;    // 16-byte pieces per row per segment
  const int rr = lane / TX, t = lane % TX;
  const int row = row0 + rr;
  const int pr0 = lane / pieces, pe0 = (lane % pieces) * 8;
  const int pr1 = (lane + 32) / pieces, pe1 = ((lane + 32) % pieces) * 8;
  auto piece = [&](int prow, int pel, int kseg) -> uint4 {
    const int r = row0 + prow;
    if (r >= m) return make_uint4(0, 0, 0, 0);
    return __ldcs(reinterpret_cast<const uint4*>(
        ab + static_cast<long long>(r) * lda + kseg + pel));
  };
  const int segments = k / segment;
  uint4 c0 = piece(pr0, pe0, 0), c1 = piece(pr1, pe1, 0);
  uint4 d0 = make_uint4(0, 0, 0, 0), d1 = d0;
  if (DEPTH == 2 && segments > 1) {
    d0 = piece(pr0, pe0, segment);
    d1 = piece(pr1, pe1, segment);
  }
  float acc = 0.0F;
  for (int s = 0; s < segments; ++s) {
    uint4 n0 = make_uint4(0, 0, 0, 0), n1 = n0;
    if (s + DEPTH < segments) {
      n0 = piece(pr0, pe0, (s + DEPTH) * segment);
      n1 = piece(pr1, pe1, (s + DEPTH) * segment);
    }
    __syncwarp();
    *reinterpret_cast<uint4*>(tile + pr0 * pitch + pe0) = c0;
    *reinterpret_cast<uint4*>(tile + pr1 * pitch + pe1) = c1;
    __syncwarp();
    if (alpha != 0.0F) {
      const unsigned short* ar = tile + rr * pitch + t;
      const unsigned short* xr = xs + s * segment + t;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        acc = __fmaf_rn(__uint_as_float(static_cast<unsigned>(ar[j * TX]) << 16),
                        __uint_as_float(static_cast<unsigned>(xr[j * TX]) << 16), acc);
    }
    if (DEPTH == 2) {
      c0 = d0;
      c1 = d1;
      d0 = n0;
      d1 = n1;
    } else {
      c0 = n0;
      c1 = n1;
    }
  }
#pragma unroll
  for (int h = TX / 2; h >= 1; h >>= 1) {
    const float other = __shfl_down_sync(0xffffffffU, acc, h, TX);
    if (t < h) acc = __fadd_rn(acc, other);
  }
  if (row < m && t == 0) y[row] = __fadd_rn(__fmaf_rn(alpha, acc, 0.0F), 0.0F);
}

__device__ __forceinline__ void stage_x(unsigned short* xs,
                                        const __nv_bfloat16* __restrict__ x, int k) {
  const auto* xg = reinterpret_cast<const uint4*>(x);
  for (int i = static_cast<int>(threadIdx.x); i < k / 8; i += blockDim.x)
    reinterpret_cast<uint4*>(xs)[i] = xg[i];
  __syncthreads();
}

template <int TX, int DEPTH>
__global__ void __launch_bounds__(256) bf16_gemv_fp32(
    const __nv_bfloat16* __restrict__ a_base, int lda,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int m, int k,
    float alpha) {
  constexpr int rows_per_warp = 32 / TX;
  constexpr int pitch = 16 * TX + 16;
  extern __shared__ __align__(16) unsigned char gemv_smem[];
  auto* xs = reinterpret_cast<unsigned short*>(gemv_smem);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  stage_x(xs, x, k);
  const int row0 = (static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp) * rows_per_warp;
  gemv_warp_rows<TX, DEPTH>(reinterpret_cast<const unsigned short*>(a_base), lda, xs,
                            xs + k + warp * rows_per_warp * pitch, y, m, k, alpha,
                            row0, lane);
}

// Up to four GEMVs over one x in one launch, each with its own Tx. Blocks
// [first[g], first[g + 1]) serve GEMV g; each warp owns 32 / Tx rows.
constexpr int group_capacity = 4;
constexpr int group_warps = 4;
constexpr int group_tile = 2 * (16 * 16 + 16);  // max over Tx of (32 / Tx) * pitch
struct GemvGroup {
  const __nv_bfloat16* a[group_capacity];
  float* y[group_capacity];
  int m[group_capacity];
  int tx[group_capacity];
  int first[group_capacity + 1];
  int count;
};

__global__ void __launch_bounds__(group_warps * 32) bf16_gemv_fp32_group(
    const __nv_bfloat16* __restrict__ x, int k, const GemvGroup group) {
  extern __shared__ __align__(16) unsigned char gemv_smem[];
  auto* xs = reinterpret_cast<unsigned short*>(gemv_smem);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int block = static_cast<int>(blockIdx.x);
  int g = 0;
  while (g + 1 < group.count && block >= group.first[g + 1]) ++g;
  stage_x(xs, x, k);
  unsigned short* tile = xs + k + warp * group_tile;
  const auto* ab = reinterpret_cast<const unsigned short*>(group.a[g]);
  const int local = (block - group.first[g]) * group_warps + warp;
  if (group.tx[g] == 16)
    gemv_warp_rows<16, 2>(ab, k, xs, tile, group.y[g], group.m[g], k, 1.0F, local * 2, lane);
  else
    gemv_warp_rows<32, 2>(ab, k, xs, tile, group.y[g], group.m[g], k, 1.0F, local, lane);
}

}  // namespace

// y[m] = alpha * A[m, k] x (bf16 inputs, fp32 output, beta = 0) with the
// arithmetic of cuBLAS' gemvx for `threads_x` (16 or 32, the Tx cuBLAS uses
// for this m). Requires k % (16 * threads_x) == 0, lda % 8 == 0 and 16-byte
// aligned rows and x.
extern "C" cudaError_t mirage_deepseek_v4_bf16_gemv_fp32(
    const void* a, int lda, const void* x, void* y, int m, int k,
    int threads_x, cudaStream_t stream) {
  if ((threads_x != 16 && threads_x != 32) || k % (16 * threads_x) != 0 ||
      lda % 8 != 0 || m <= 0)
    return cudaErrorInvalidValue;
  const int rows_per_warp = 32 / threads_x;
  const int rows_per_block = 8 * rows_per_warp;
  const std::size_t smem =
      2 * static_cast<std::size_t>(k) +
      2 * static_cast<std::size_t>(8 * rows_per_warp * (16 * threads_x + 16));
  const dim3 grid(static_cast<unsigned>((m + rows_per_block - 1) / rows_per_block));
  const auto* ab = static_cast<const __nv_bfloat16*>(a);
  const auto* xb = static_cast<const __nv_bfloat16*>(x);
  auto* yf = static_cast<float*>(y);
  if (threads_x == 16)
    bf16_gemv_fp32<16, 2><<<grid, 256, smem, stream>>>(ab, lda, xb, yf, m, k, 1.0F);
  else
    bf16_gemv_fp32<32, 2><<<grid, 256, smem, stream>>>(ab, lda, xb, yf, m, k, 1.0F);
  return cudaGetLastError();
}

// `count` (1..4) GEMVs y[g][m[g]] = A[g][m[g], k] x sharing x, each computed
// exactly as mirage_deepseek_v4_bf16_gemv_fp32 with threads_x[g], in one
// launch (the compressor's KV/score projections). Row-major A[g], lda = k.
extern "C" cudaError_t mirage_deepseek_v4_bf16_gemv_fp32_group(
    const void* x, int k, const void* const* a, void* const* y, const int* m,
    const int* threads_x, int count, cudaStream_t stream) {
  if (count < 1 || count > group_capacity || k <= 0 || k % 512 != 0)
    return cudaErrorInvalidValue;
  GemvGroup group{};
  group.count = count;
  for (int g = 0; g < count; ++g) {
    if ((threads_x[g] != 16 && threads_x[g] != 32) || m[g] <= 0 || !a[g] || !y[g])
      return cudaErrorInvalidValue;
    const int rows_per_block = group_warps * (32 / threads_x[g]);
    group.a[g] = static_cast<const __nv_bfloat16*>(a[g]);
    group.y[g] = static_cast<float*>(y[g]);
    group.m[g] = m[g];
    group.tx[g] = threads_x[g];
    group.first[g + 1] = group.first[g] + (m[g] + rows_per_block - 1) / rows_per_block;
  }
  const std::size_t smem = 2 * static_cast<std::size_t>(k) +
                           2 * static_cast<std::size_t>(group_warps * group_tile);
  bf16_gemv_fp32_group<<<static_cast<unsigned>(group.first[count]), group_warps * 32, smem,
                         stream>>>(static_cast<const __nv_bfloat16*>(x), k, group);
  return cudaGetLastError();
}

// V3: the verify span's Router (route_device) at w <= 8 rows as a few-row twin
// (D2: up to 16 rows as launches of <= 8 rows, bits unchanged)
// of the decode Router's logits GEMV. The decode runs cuBLAS gemvx (BF16 W
// [384][5120], BF16 x, FP32 out, n = 1) and the span ran its M-row twin
// mirage_v41_prefill_router_rows (deepseek_v4_ffn/src/prefill_gemvx.cu: a tile
// schedule for long prefill chunks, ~61 us per layer at any w <= 8 on GB10 for
// a 3.9 MB weight that streams in ~17 us). Per (row r, output n) the
// arithmetic is that contract (prefill_gemvx.cuh, Tx = 32):
//   chain t = 0..31: acc = fma(W[n][j], x[r][j], acc) over j = t, t + 32, ...
//                    ascending, from +0
//   s = halving tree s[t] += s[t + w / 2], w = 32 .. 2
//   y = fma(1, s, +0) + +0
// One warp per output, lane t = chain t (the warp's loads of W are the 64-byte
// rows of 32 consecutive elements; x stays in L1), every row's chain in the
// same lane, the tree as five shuffles. Then the decode's top-6 kernel
// (mirage_v41_prefill_router_top6, router_top6.cuh, the same launch as
// mirage_v41_prefill_router_rows). MIRAGE_V41_SPAN_ROUTER_ROWS=0 restores
// mirage_v41_prefill_router_rows (prefill_bindings.cpp).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

// Defined in prefill_ffn_v41.cu (router_top6.cuh renamed); one block of 384 per row.
extern "C" __global__ void mirage_v41_prefill_router_top6(const float* logits, const float* bias, float* scores,
                                                          float* selection_scores, int* route_ids,
                                                          float* route_weights);

namespace {

constexpr int kHidden = 5120;
constexpr int kExperts = 384;
constexpr int kChains = 32;
constexpr int kWarps = 8;  // outputs per CTA
constexpr int kUnroll = 16;

template <int Rows>
__global__ void __launch_bounds__(kWarps * 32) router_logits_rows(const __nv_bfloat16* __restrict__ x,
                                                                   const __nv_bfloat16* __restrict__ w,
                                                                   float* __restrict__ logits) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int output = static_cast<int>(blockIdx.x) * kWarps + (static_cast<int>(threadIdx.x) >> 5);
  const unsigned short* row = reinterpret_cast<const unsigned short*>(w) + static_cast<std::size_t>(output) * kHidden;
  const unsigned short* xs = reinterpret_cast<const unsigned short*>(x);
  float acc[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r] = 0.0F;
  constexpr int periods = kHidden / kChains;  // 160
  static_assert(periods % kUnroll == 0);
  for (int p0 = 0; p0 < periods; p0 += kUnroll) {
    unsigned short wv[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) wv[u] = __ldg(row + (p0 + u) * kChains + lane);
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int j = (p0 + u) * kChains + lane;
      const float wf = __uint_as_float(static_cast<unsigned>(wv[u]) << 16);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float xf = __uint_as_float(static_cast<unsigned>(__ldg(xs + static_cast<std::size_t>(r) * kHidden + j))
                                         << 16);
        acc[r] = __fmaf_rn(wf, xf, acc[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = acc[r];
    // s[t] += s[t + width / 2] for width = 32 .. 2 (lane t < width / 2 keeps the sum).
#pragma unroll
    for (int half = kChains / 2; half >= 1; half >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffU, s, half));
    if (lane == 0) logits[r * kExperts + output] = __fadd_rn(__fmaf_rn(1.0F, s, 0.0F), 0.0F);
  }
}

template <int Rows>
cudaError_t launch_logits(const void* x, const void* w, float* logits, cudaStream_t stream) {
  router_logits_rows<Rows><<<kExperts / kWarps, kWarps * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w), logits);
  return cudaGetLastError();
}

// D2: spans of up to kMaxRows = 16 rows run as launches of <= kChunkRows = 8 rows
// (row r's chain reads only x[r] and W, in the same lanes and order whatever the
// launch's row count, so every row's logits keep their bits).
constexpr int kChunkRows = 8;
constexpr int kMaxRows = 16;  // = the serve's max_span_rows (prefill_bindings.cpp checks it at start)

cudaError_t launch_chunk(const void* x, const void* weight, int rows, float* logits, cudaStream_t stream) {
  switch (rows) {
    case 1: return launch_logits<1>(x, weight, logits, stream);
    case 2: return launch_logits<2>(x, weight, logits, stream);
    case 3: return launch_logits<3>(x, weight, logits, stream);
    case 4: return launch_logits<4>(x, weight, logits, stream);
    case 5: return launch_logits<5>(x, weight, logits, stream);
    case 6: return launch_logits<6>(x, weight, logits, stream);
    case 7: return launch_logits<7>(x, weight, logits, stream);
    default: return launch_logits<8>(x, weight, logits, stream);
  }
}

}  // namespace

// The largest span the twin takes (the serve fails at start if it is below max_span_rows).
extern "C" int mirage_v41_span_router_max_rows() { return kMaxRows; }

// The logits alone (tests): FP32 [rows][384].
extern "C" cudaError_t mirage_v41_span_router_logits(const void* x, const void* weight, int rows, float* logits,
                                                     cudaStream_t stream) {
  if (x == nullptr || weight == nullptr || logits == nullptr || rows < 1 || rows > kMaxRows)
    return cudaErrorInvalidValue;
  for (int first = 0; first < rows; first += kChunkRows) {
    const int count = rows - first < kChunkRows ? rows - first : kChunkRows;
    const cudaError_t status =
        launch_chunk(static_cast<const __nv_bfloat16*>(x) + static_cast<std::size_t>(first) * kHidden, weight, count,
                     logits + static_cast<std::size_t>(first) * kExperts, stream);
    if (status != cudaSuccess) return status;
  }
  return cudaSuccess;
}

// Logits FP32 [rows][384] (row stride 384, as mirage_v41_prefill_router_rows),
// then the top-6 selection into route_ids / route_weights [rows][6].
extern "C" cudaError_t mirage_v41_span_router_rows(const void* x, const void* weight, const float* bias, int rows,
                                                   float* logits, std::int32_t* route_ids, float* route_weights,
                                                   cudaStream_t stream) {
  if (x == nullptr || weight == nullptr || bias == nullptr || logits == nullptr || route_ids == nullptr ||
      route_weights == nullptr || rows < 1 || rows > kMaxRows || reinterpret_cast<std::uintptr_t>(x) % 2 != 0 ||
      reinterpret_cast<std::uintptr_t>(weight) % 2 != 0)
    return cudaErrorInvalidValue;
  if (const cudaError_t status = mirage_v41_span_router_logits(x, weight, rows, logits, stream); status != cudaSuccess)
    return status;
  // As mirage_v41_prefill_router_rows: the selection kernel rewrites each
  // Expert's own logit slot with its score / selection score after reading it.
  mirage_v41_prefill_router_top6<<<static_cast<unsigned>(rows), 384, 0, stream>>>(logits, bias, logits, logits,
                                                                                  route_ids, route_weights);
  return cudaGetLastError();
}

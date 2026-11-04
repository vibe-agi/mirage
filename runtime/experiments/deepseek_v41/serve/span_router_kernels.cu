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
#include <cstdlib>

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

// A1e: the same chains with the operands staged in shared memory: the span's x
// rows once per CTA (16-byte cp.async), each warp's weight row through a
// 4-deep ring of 256-element chunks (16-byte cp.async, the first chunks issued
// before griddepcontrol.wait: the weights are constant). Lane t still keeps
// chain t over j = t, t + 32, ... ascending, the halving tree is the same
// shuffle sequence, so every logit keeps its bits. Programmatic dependent launch.
// MIRAGE_V41_SPAN_ROUTER_STAGED=0: the kernel above (ordinary launches).
constexpr int kChunk = 256;                // weight elements per ring slot (512 B)
constexpr int kStages = 4;
constexpr int kChunks = kHidden / kChunk;  // 20
__device__ __forceinline__ void router_cp16(void* shared, const void* global) {
  const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void router_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void router_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
template <int Rows>
__global__ void __launch_bounds__(kWarps * 32) router_logits_staged(const __nv_bfloat16* __restrict__ x,
                                                                     const __nv_bfloat16* __restrict__ w,
                                                                     float* __restrict__ logits) {
  extern __shared__ __align__(16) unsigned char router_smem[];
  auto* xs = reinterpret_cast<unsigned short*>(router_smem);                                  // [Rows][5120]
  auto* ring = reinterpret_cast<unsigned short*>(router_smem + Rows * kHidden * 2);           // [warp][stage][512]
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
  const int output = static_cast<int>(blockIdx.x) * kWarps + warp;
  const unsigned char* row = reinterpret_cast<const unsigned char*>(w) + static_cast<std::size_t>(output) * kHidden * 2;
  unsigned short* slots = ring + warp * kStages * kChunk;
  const auto issue = [&](int chunk) {
    if (chunk < kChunks) {
      unsigned char* slot = reinterpret_cast<unsigned char*>(slots + (chunk % kStages) * kChunk);
#pragma unroll
      for (int i = 0; i < kChunk * 2 / 16 / 32; ++i) {  // 16 bytes a lane
        const int v = lane + 32 * i;
        router_cp16(slot + v * 16, row + static_cast<std::size_t>(chunk) * kChunk * 2 + v * 16);
      }
    }
    router_commit();
  };
  // Weight chunks 0 .. kStages - 2 before the wait (one group each), x after it.
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) issue(s);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int v = t; v < Rows * kHidden * 2 / 16; v += kWarps * 32)
    router_cp16(reinterpret_cast<unsigned char*>(xs) + v * 16, reinterpret_cast<const unsigned char*>(x) + v * 16);
  router_commit();
  router_wait<0>();
  __syncthreads();
  float acc[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r] = 0.0F;
  for (int chunk = 0; chunk < kChunks; ++chunk) {
    issue(chunk + kStages - 1);
    router_wait<kStages - 1>();
    __syncwarp();
    const unsigned short* wc = slots + (chunk % kStages) * kChunk;
#pragma unroll
    for (int u = 0; u < kChunk / kChains; ++u) {  // 8 periods of the chunk
      const int j = chunk * kChunk + u * kChains + lane;
      const float wf = __uint_as_float(static_cast<unsigned>(wc[u * kChains + lane]) << 16);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        const float xf = __uint_as_float(static_cast<unsigned>(xs[r * kHidden + j]) << 16);
        acc[r] = __fmaf_rn(wf, xf, acc[r]);
      }
    }
    __syncwarp();  // the slot is refilled next
  }
  router_wait<0>();
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float s = acc[r];
#pragma unroll
    for (int half = kChains / 2; half >= 1; half >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffU, s, half));
    if (lane == 0) logits[r * kExperts + output] = __fadd_rn(__fmaf_rn(1.0F, s, 0.0F), 0.0F);
  }
}

bool router_staged() {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_SPAN_ROUTER_STAGED");
    return value == nullptr || value[0] != '0';
  }();
  return on;
}
bool router_pdl() {
  static const bool on = [] {
    const char* value = std::getenv("MIRAGE_V41_PDL");
    return !(value != nullptr && value[0] == '0' && value[1] == '\0');
  }();
  return on;
}

template <int Rows>
cudaError_t launch_logits(const void* x, const void* w, float* logits, cudaStream_t stream) {
  if (router_staged()) {
    constexpr int smem = Rows * kHidden * 2 + kWarps * kStages * kChunk * 2;
    static const cudaError_t configured =
        cudaFuncSetAttribute(router_logits_staged<Rows>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (configured != cudaSuccess) return configured;
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(kExperts / kWarps);
    config.blockDim = dim3(kWarps * 32);
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = router_pdl() ? 1U : 0U;
    return cudaLaunchKernelEx(&config, router_logits_staged<Rows>, static_cast<const __nv_bfloat16*>(x),
                              static_cast<const __nv_bfloat16*>(w), logits);
  }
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
  // MIRAGE_V41_ROUTER_PDL=1 (MIRAGE_V41_PDL=0 turns it off): the selection kernel, whose first statement is
  // MIRAGE_V41_PDL_ENTRY (router_top6.cuh), is launched with programmatic stream serialization like the
  // kernels around it, so its launch overlaps the logits GEMV's tail; it reads nothing before that completes.
  static const bool pdl = [] {
    const char* all = std::getenv("MIRAGE_V41_PDL");
    if (all != nullptr && all[0] == '0' && all[1] == '\0') return false;
    const char* value = std::getenv("MIRAGE_V41_ROUTER_PDL");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  if (pdl) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(rows));
    config.blockDim = dim3(384);
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    const float* scores_in = logits;
    return cudaLaunchKernelEx(&config, mirage_v41_prefill_router_top6, scores_in, bias, logits, logits, route_ids,
                              route_weights);
  }
  mirage_v41_prefill_router_top6<<<static_cast<unsigned>(rows), 384, 0, stream>>>(logits, bias, logits, logits,
                                                                                  route_ids, route_weights);
  return cudaGetLastError();
}

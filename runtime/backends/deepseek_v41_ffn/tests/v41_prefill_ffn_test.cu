// Zero-tolerance gate and benchmark of the V4.1 prefill FFN side (module V6,
// cuda/prefill_ffn_v41.cu) against the decode path run one row at a time:
//   Router     cublasGemmEx n = 1 exactly as plugin.cpp (PEDANTIC, atomics off,
//              4 MiB workspace) + the embedded router_top6 cubin;
//   act_quant  the admitted quant_hidden / quant_swiglu cubins;
//   routed     routed_plugin() + launch_routed_owner_subset, tokens = 1 per row
//              (the FP4 twin sequence: quant_hidden, gate/up twin, glue
//              weighted SwiGLU, quant_swiglu, down + FP32 partial), both owners,
//              0-6 local routes per row;
//   shared     resident_plugin() shared-Expert node, tokens = 1 per row;
//   finish     the glue ffn_finish / combine kernels;
//   SwiGLU     all 65,536 BF16 gate codes x random up codes x weights against the
//              glue weighted / plain SwiGLU kernels.
//   arrival    Experts in ascending / reverse / random order, held-back low
//              Experts (combine gaps), several launch() calls, rings smaller
//              than the layer's pairs and than one hot Expert: y and the
//              finish branch byte-identical to ascending order in one launch
//              (owner 1 of every decode round also arrives in random order);
//              repeated / foreign / missing Experts are rejected;
//   predict    predict() with this layer's Router = route()'s counts, and a
//              layer with predict() among its launches = the same layer
//              without (y and branch bytes); calls outside route..partial fail;
//   span       route_async + route_poll against route() for 1..8-row spans
//              (Router and given routes, both owners): counts, published ids,
//              y and branch bytes; layer calls before the poll is ready fail;
//   skip       expert(id, NULL): y equals the layer whose routes to the
//              skipped Experts moved to the other owner (byte for byte);
//   small-M    layers of 1..16 rows (Router, crafted and hot routes: one
//              Expert in every row, so its pairs fill MMA rows 0..w-1), both
//              owners, random arrival: the rows kernels / folded planning /
//              one-stream combines against the grouped path (small_path 0):
//              y, branch, every pair's gate / up / h, the pair bookkeeping;
//              and the path must actually be taken (rows kernels, 16-row
//              variant from 9 pairs); the decode rounds below also run
//              w = 1..16 (hot routes included) on the small path against the
//              decode twins row by row.
// Every compared value must be bit-identical (NaN payloads included).
// --rounds=N (default 1), --rows=R (default 2048), --wave-pairs=P (default
// 4096), --bench, --bench-only, --arrival-only, --sizes=a,b,c (bench rows),
// --mapped (host-mapped Expert blocks in the bench), --small-bench[=w,w,..]
// (default 1,2,4,5,8: GPU event times of one layer's FFN side on each owner,
// span mode, against the decode path run row by row; no gate).
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_swiglu.hpp"
#include "deepseek_v41_ffn_router_top6.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "prefill_ffn_v41.cuh"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace e = mirage::backends::deepseek_v41_ffn::embedded;
namespace native = mirage::backends::deepseek_v41_ffn;

constexpr int kHidden = 5120, kInter = 2304, kExperts = 384, kOwned = 192, kTopK = 6;
constexpr std::size_t kBlockBytes = MIRAGE_V41_EXPERT_BLOCK_BYTES;
constexpr std::size_t kExpertWorkspace = 52'480;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
  }
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS " + std::to_string(status));
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t n) : bytes(n) { check(cudaMalloc(&data, std::max<std::size_t>(n, 256)), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T>
  T* as() const { return static_cast<T*>(data); }
};

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
  std::vector<T> host(count);
  check(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return host;
}
template <class T>
void upload(void* device, const std::vector<T>& host) {
  check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

// ------------------------------------------------------------------ data
__device__ __forceinline__ std::uint64_t mix64(std::uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
std::uint64_t host_mix(std::uint64_t z) {
  z += 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Expert block: FP4 bytes random (all 16 codes); UE8M0 scales per kind:
// 0 realistic 116..125, 1 edge set, 2 any byte (incl. 0 and 255),
// 3 joint finite fixture: 114..118 (decoded scales 2^-13..2^-9).
__global__ void fill_block(std::uint8_t* block, std::uint64_t seed, int kind) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= kBlockBytes) return;
  const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + i);
  const bool scale = (i >= 5'898'240 && i < 6'266'880) || (i >= 12'165'120 && i < 12'533'760) || i >= 18'432'000;
  if (!scale) {
    block[i] = static_cast<std::uint8_t>(h);
    return;
  }
  constexpr std::uint8_t edge[16] = {0, 1, 2, 64, 100, 116, 118, 120, 122, 124, 127, 128, 200, 253, 254, 255};
  std::uint8_t v = static_cast<std::uint8_t>(116 + (h >> 8) % 10);
  if (kind == 1 && ((h >> 20) & 3) == 0) v = edge[(h >> 24) & 15];
  if (kind == 2) v = static_cast<std::uint8_t>(h >> 32);
  if (kind == 3) v = static_cast<std::uint8_t>(114 + (h >> 8) % 5);
  block[i] = v;
}

// FP8 E4M3 weights (finite; kind 1 adds +-448, subnormals, +-0) or UE8M0 scales.
__global__ void fill_fp8(std::uint8_t* p, std::size_t n, std::uint64_t seed, int kind) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + i);
  std::uint8_t v = static_cast<std::uint8_t>(h);
  if ((v & 0x7f) == 0x7f) v ^= 1;  // no NaN codes
  if (kind == 1 && ((h >> 16) & 15) == 0) {
    constexpr std::uint8_t edge[8] = {0x00, 0x80, 0x01, 0x81, 0x07, 0x7e, 0xfe, 0x08};
    v = edge[(h >> 20) & 7];
  }
  p[i] = v;
}
__global__ void fill_scale(std::uint8_t* p, std::size_t n, std::uint64_t seed, int kind) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + i);
  std::uint8_t v = static_cast<std::uint8_t>(118 + (h >> 8) % 8);
  if (kind == 1 && ((h >> 20) & 7) == 0) {
    constexpr std::uint8_t edge[8] = {0, 1, 2, 100, 127, 200, 254, 255};
    v = edge[(h >> 24) & 7];
  }
  // Joint fixture: even the largest FP8 code decodes below 0.014.
  if (kind == 2) v = static_cast<std::uint8_t>(108 + (h >> 8) % 5);
  p[i] = v;
}

// BF16 values: sign, exponent in [lo, lo + span), random mantissa.
__global__ void fill_bf16(std::uint16_t* p, std::size_t n, std::uint64_t seed, int lo, int span) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + i);
  const unsigned e = static_cast<unsigned>(lo + static_cast<int>((h >> 8) % static_cast<std::uint64_t>(span)) + 127);
  p[i] = static_cast<std::uint16_t>((static_cast<unsigned>(h & 1) << 15) | (e << 7) | ((h >> 20) & 0x7f));
}

// FFN input rows by category (row % 16): 0-9 normal, 10 zero row, 11 tiny
// (subnormal) mixed, 12 huge mixed, 13 per-block magnitudes, 14 Inf / NaN
// sprinkled (only when special), 15 exact zeros and +-0 mixed.
__global__ void fill_x(std::uint16_t* x, int rows, std::uint64_t seed, int special,
                       bool finite_fixture = false) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * kHidden) return;
  const int row = static_cast<int>(i / kHidden), column = static_cast<int>(i % kHidden);
  const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + i);
  const unsigned sign = static_cast<unsigned>(h & 1) << 15, mantissa = (h >> 20) & 0x7f;
  auto normal = [&](int lo, int span) {
    return static_cast<std::uint16_t>(sign | ((static_cast<unsigned>(lo + static_cast<int>((h >> 8) % span)) + 127) << 7) |
                                      mantissa);
  };
  // Bounded, nonzero, independently mixed values in every super-chunk row.
  // special=0 alone still retains the huge row12 / row13 categories below.
  if (finite_fixture) {
    x[i] = normal(-5, 4);
    return;
  }
  std::uint16_t v = normal(-4, 7);
  switch (row % 16) {
    case 10: v = 0; break;
    case 11: v = ((h >> 40) & 3) == 0 ? static_cast<std::uint16_t>(sign | mantissa) : normal(-12, 6); break;
    case 12: v = ((h >> 40) & 7) == 0 ? normal(100, 10) : normal(-4, 7); break;
    case 13: v = normal(-20 + 3 * ((column / 32) % 12), 2); break;
    case 14:
      if (special && ((h >> 40) & 255) == 0) v = static_cast<std::uint16_t>(sign | 0x7f80 | (((h >> 48) & 1) ? 0x40 : 0));
      break;
    case 15: v = ((h >> 40) & 1) ? static_cast<std::uint16_t>(sign) : normal(-6, 4); break;
    default: break;
  }
  x[i] = v;
}

void launch_fill_bf16(void* p, std::size_t n, std::uint64_t seed, int lo, int span) {
  fill_bf16<<<static_cast<unsigned>((n + 255) / 256), 256>>>(static_cast<std::uint16_t*>(p), n, seed, lo, span);
  check(cudaGetLastError(), "fill_bf16");
}

// ------------------------------------------------------------------ admitted kernels
struct Admitted {
  CUmodule glue{}, quant_hidden{}, quant_swiglu{}, router{};
  CUfunction weighted_swiglu{}, swiglu{}, ffn_finish{}, combine{}, act_hidden{}, act_swiglu{}, top6{};
  Admitted() {
    check(cuModuleLoadData(&glue, e::glue_cubin), "glue cubin");
    check(cuModuleLoadData(&quant_hidden, e::quant_hidden_cubin), "quant_hidden cubin");
    check(cuModuleLoadData(&quant_swiglu, e::quant_swiglu_cubin), "quant_swiglu cubin");
    check(cuModuleLoadData(&router, e::router_top6_cubin), "router_top6 cubin");
    check(cuModuleGetFunction(&weighted_swiglu, glue, "deepseek_v41_weighted_swiglu"), "weighted_swiglu");
    check(cuModuleGetFunction(&swiglu, glue, "deepseek_v41_swiglu"), "swiglu");
    check(cuModuleGetFunction(&ffn_finish, glue, "deepseek_v41_ffn_finish"), "ffn_finish");
    check(cuModuleGetFunction(&combine, glue, "deepseek_v41_combine"), "combine");
    check(cuModuleGetFunction(&act_hidden, quant_hidden, "act_quant_kernel__kernel"), "quant_hidden fn");
    check(cuModuleGetFunction(&act_swiglu, quant_swiglu, "act_quant_kernel__kernel"), "quant_swiglu fn");
    check(cuModuleGetFunction(&top6, router, "deepseek_v41_router_top6_parallel"), "router fn");
    check(cuFuncSetAttribute(act_hidden, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2048), "smem");
    check(cuFuncSetAttribute(act_swiglu, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2048), "smem");
  }
  ~Admitted() {
    cuModuleUnload(router);
    cuModuleUnload(quant_swiglu);
    cuModuleUnload(quant_hidden);
    cuModuleUnload(glue);
  }
  // act_quant_kernel__kernel(S, X, Y, M) as plugin.cpp's launch_quant.
  void quant(bool hidden, const void* x, void* y, void* s, int rows, cudaStream_t stream) const {
    CUdeviceptr sp = reinterpret_cast<CUdeviceptr>(s), xp = reinterpret_cast<CUdeviceptr>(x),
                yp = reinterpret_cast<CUdeviceptr>(y);
    void* args[] = {&sp, &xp, &yp, &rows};
    check(cuLaunchKernel(hidden ? act_hidden : act_swiglu, static_cast<unsigned>((rows + 31) / 32), hidden ? 160 : 72,
                         1, 128, 1, 1, 2048, reinterpret_cast<CUstream>(stream), args, nullptr),
          "quant launch");
  }
};

bool joint_finite_gate=false;

// ------------------------------------------------------------------ tallies
struct Tally {
  std::string name;
  std::size_t values{}, mismatches{};
  std::uint64_t expected_hash{1469598103934665603ULL},actual_hash{1469598103934665603ULL};
  template<class T> void hash(const T* a,const T* b,std::size_t n) {
    for(std::size_t i=0;i<n;++i) {expected_hash=(expected_hash^a[i])*1099511628211ULL;actual_hash=(actual_hash^b[i])*1099511628211ULL;}
  }
  void add(const std::uint32_t* a, const std::uint32_t* b, std::size_t n, const char* where = nullptr) {
    values += n;
    hash(a,b,n);
    for (std::size_t i = 0; i < n; ++i)
      if (a[i] != b[i] || (joint_finite_gate && ((a[i]&0x7f800000U)==0x7f800000U || (b[i]&0x7f800000U)==0x7f800000U))) {
        if (mismatches < 8)
          std::printf("  MISMATCH %s %s [%zu]: ref %08x got %08x\n", name.c_str(), where ? where : "", i, a[i], b[i]);
        ++mismatches;
      }
  }
  void add16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n, const char* where = nullptr) {
    values += n;
    hash(a,b,n);
    for (std::size_t i = 0; i < n; ++i)
      if (a[i] != b[i] || (joint_finite_gate && ((a[i]&0x7f80U)==0x7f80U || (b[i]&0x7f80U)==0x7f80U))) {
        if (mismatches < 8)
          std::printf("  MISMATCH %s %s [%zu]: ref %04x got %04x\n", name.c_str(), where ? where : "", i, a[i], b[i]);
        ++mismatches;
      }
  }
  void add8(const std::uint8_t* a, const std::uint8_t* b, std::size_t n, const char* where = nullptr) {
    values += n;
    hash(a,b,n);
    for (std::size_t i = 0; i < n; ++i)
      if (a[i] != b[i]) {
        if (mismatches < 8)
          std::printf("  MISMATCH %s %s [%zu]: ref %02x got %02x\n", name.c_str(), where ? where : "", i, a[i], b[i]);
        ++mismatches;
      }
  }
};

// Exercise the actual comparator: accepting matching nonfinite values or
// treating signed zeros / one-bit differences as equal must fail this control.
void joint_comparator_control() {
  const std::uint32_t a32[] = {0x3f800000, 0x80000000, 0x3f800000, 0,
                             0x7f800000, 0xff800000, 0x7fc00001, 0x3f800000};
  const std::uint32_t b32[] = {0x3f800000, 0x80000000, 0x3f800001, 0x80000000,
                             0x7f800000, 0xff800000, 0x7fc00001, 0x7f800000};
  const std::uint16_t a16[] = {0x3f80, 0x8000, 0x3f80, 0, 0x7f80, 0xff80, 0x7fc1, 0x3f80};
  const std::uint16_t b16[] = {0x3f80, 0x8000, 0x3f81, 0x8000, 0x7f80, 0xff80, 0x7fc1, 0x7f80};
  Tally control{"expected comparator rejection"};
  control.add(a32, b32, 8, "FP32 negative control");
  control.add16(a16, b16, 8, "BF16 negative control");
  if (control.values != 16 || control.mismatches != 12)
    throw std::runtime_error("joint exact/finite comparator negative control");
  std::printf("joint_comparator_control=PASS accepted=4 rejected=12\n");
}

void check_joint_inputs(const void* x, int rows) {
  const auto values = download<std::uint16_t>(x, static_cast<std::size_t>(rows) * kHidden);
  for (const auto v : values)
    if ((v & 0x7fffU) == 0 || (v & 0x7fffU) >= 0x3f00U)
      throw std::runtime_error("joint input must be nonzero, finite and abs(x) < 0.5");
  for (int r = 0; r < rows; ++r)
    for (int s = 0; s < r; ++s)
      if (std::equal(values.begin() + r * kHidden, values.begin() + (r + 1) * kHidden,
                     values.begin() + s * kHidden))
        throw std::runtime_error("joint input rows must be distinct");
  std::printf("joint_input_fixture rows=%d values=%zu nonzero=1 finite=1 abs_lt_half=1 distinct=1\n",
              rows, values.size());
}

// ------------------------------------------------------------------ decode references
// Router node: logits by cublasGemmEx n = 1 per row, then the top-6 cubin.
class DecodeRouter {
 public:
  explicit DecodeRouter(cudaStream_t stream) : stream_(stream), workspace_(4U << 20) {
    check(cublasCreate(&blas_), "cublasCreate");
    check(cublasSetMathMode(blas_, CUBLAS_PEDANTIC_MATH), "math mode");
    check(cublasSetAtomicsMode(blas_, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
  }
  ~DecodeRouter() { cublasDestroy(blas_); }
  void run(const Admitted& k, const void* x, const void* weight, const float* bias, int rows, float* logits,
           float* scores, float* selection, int* ids, float* weights) {
    check(cublasSetStream(blas_, stream_), "set stream");
    check(cublasSetWorkspace(blas_, workspace_.data, workspace_.bytes), "set workspace");
    const float alpha = 1.0F, beta = 0.0F;
    for (int r = 0; r < rows; ++r)
      check(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, kExperts, 1, kHidden, &alpha, weight, CUDA_R_16BF, kHidden,
                         static_cast<const std::uint16_t*>(x) + static_cast<std::size_t>(r) * kHidden, CUDA_R_16BF,
                         kHidden, &beta, logits + static_cast<std::size_t>(r) * kExperts, CUDA_R_32F, kExperts,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "router gemm");
    CUdeviceptr lp = reinterpret_cast<CUdeviceptr>(logits), bp = reinterpret_cast<CUdeviceptr>(bias),
                sp = reinterpret_cast<CUdeviceptr>(scores), ssp = reinterpret_cast<CUdeviceptr>(selection),
                ip = reinterpret_cast<CUdeviceptr>(ids), wp = reinterpret_cast<CUdeviceptr>(weights);
    void* args[] = {&lp, &bp, &sp, &ssp, &ip, &wp};
    check(cuLaunchKernel(k.top6, static_cast<unsigned>(rows), 1, 1, 384, 1, 1, 0, reinterpret_cast<CUstream>(stream_),
                         args, nullptr),
          "router top6");
  }

 private:
  cudaStream_t stream_;
  cublasHandle_t blas_{};
  Buffer workspace_;
};

// Routed owner subset, tokens = 1 (plugin.cpp launch_routed_owner_subset).
class DecodeRouted {
 public:
  explicit DecodeRouted(cudaStream_t stream) : stream_(stream), workspace_(kExpertWorkspace) {
    using mirage::ScalarType;
    constexpr std::array<const char*, 6> roles{"w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
                                               "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
    constexpr std::array<std::size_t, 6> offsets{0, 5'898'240, 6'266'880, 12'165'120, 12'533'760, 18'432'000};
    constexpr std::array<std::int64_t, 6> rows{kInter, kInter, kHidden, kHidden, kInter, kInter};
    constexpr std::array<std::int64_t, 6> columns{kHidden, 160, kInter, 72, kHidden, 160};
    for (std::size_t i = 0; i < 6; ++i) {
      const std::size_t bytes = i + 1 < 6 ? offsets[i + 1] - offsets[i] : 368'640;
      views_[i] = {roles[i], offsets[i], bytes, i % 2 == 0 ? ScalarType::nvfp4_packed : ScalarType::uint8, 2,
                   {rows[i], columns[i], 0, 0}, {columns[i], 1, 0, 0}};
    }
    package_ = {"deepseek_v41.fp4_routed_expert.v1", "sm_121", "fp4-e2m1-ue8m0-group32-v1", kBlockBytes,
                kExpertWorkspace, views_.data(), views_.size(), 4096, 1};
    inputs_[0] = {"routed.hidden", static_cast<std::size_t>(kHidden) * 2, ScalarType::bf16, 2, {1, kHidden, 0, 0},
                  {kHidden, 1, 0, 0}};
    inputs_[1] = {"routed.ids", 24, ScalarType::int32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    inputs_[2] = {"routed.weights", 24, ScalarType::fp32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    output_ = {"routed.output", static_cast<std::size_t>(kHidden) * 4, ScalarType::fp32, 2, {1, kHidden, 0, 0},
               {kHidden, 1, 0, 0}};
    node_ = {"layer.3.ffn.experts", "deepseek_v41.fp4_routed_expert.v1", "sm_121", kExpertWorkspace, 256,
             inputs_.data(), inputs_.size(), &output_, 1, nullptr, 0, nullptr, 0};
    domain_ = {3, 0, kExperts, kTopK};
    CUcontext context{};
    check(cuCtxGetCurrent(&context), "current context");
    static const int anchor = 0;
    activation_.expected_context = context;
    activation_.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
    const auto& plugin = native::routed_plugin();
    const char* reason = nullptr;
    if (!plugin.validate_package(&package_, &reason) || !plugin.validate_node(nullptr, &node_, &domain_, &reason))
      throw std::runtime_error(std::string("routed descriptors: ") + (reason ? reason : "?"));
    const char* previous = std::getenv("MIRAGE_V41_AOT_FP4_GEMM");
    if (previous != nullptr) throw std::runtime_error("unset MIRAGE_V41_AOT_FP4_GEMM: the gate uses the decode twin");
    instance_ = plugin.create(&activation_, &package_, &reason);
    if (instance_ == nullptr) throw std::runtime_error(std::string("routed plugin: ") + (reason ? reason : "?"));
  }
  ~DecodeRouted() { native::routed_plugin().destroy(instance_); }
  // One row: its owned routes (ids of `owner` in slot order), partial FP32 [5120].
  void run(int owner, const int* ids, const void* hidden, const float* weights16, const std::uint8_t* blocks,
           void* partial) {
    std::array<mirage::RoutedExpertBindingV1, 6> routes{};
    std::array<std::uint32_t, 6> ordinals{}, expected{};
    std::size_t count = 0;
    for (int s = 0; s < kTopK; ++s) {
      const int id = ids[s];
      if (id < owner * kOwned || id >= owner * kOwned + kOwned) continue;
      routes[count] = {domain_.layer_id, static_cast<std::uint32_t>(id), static_cast<std::size_t>(id), 1,
                       blocks + static_cast<std::size_t>(id % kOwned) * kBlockBytes, kBlockBytes};
      ordinals[count] = static_cast<std::uint32_t>(s);
      expected[count] = static_cast<std::uint32_t>(id);
      ++count;
    }
    native::RoutedOwnerSubsetLaunch request{};
    request.descriptor = &node_;
    request.domain = &domain_;
    request.routes = routes.data();
    request.ordinals = ordinals.data();
    request.expected_expert_ids = expected.data();
    request.route_count = count;
    request.tokens = 1;
    request.owner = static_cast<std::uint32_t>(owner);
    request.hidden = hidden;
    request.route_weights = weights16;
    request.partial = partial;
    request.workspace = workspace_.data;
    request.workspace_bytes = kExpertWorkspace;
    request.stream = stream_;
    if (native::launch_routed_owner_subset(instance_, request) != mirage::KernelStatusV1::success)
      throw std::runtime_error("owner-subset reference launch failed");
  }

 private:
  cudaStream_t stream_;
  Buffer workspace_;
  std::array<mirage::TensorViewDescriptor, 6> views_{};
  mirage::PackageKernelDescriptor package_{};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs_{};
  mirage::RuntimeTensorDescriptorV1 output_{};
  mirage::ResidentNodeDescriptorV1 node_{};
  mirage::RoutedDomainDescriptorV1 domain_{};
  native::ActivationInput activation_{};
  void* instance_{};
};

// Shared-Expert Resident node, tokens = 1 (plugin.cpp shared branch).
class DecodeShared {
 public:
  explicit DecodeShared(cudaStream_t stream) : stream_(stream), workspace_(32000) {
    using mirage::ScalarType;
    input_ = {"shared.input", static_cast<std::size_t>(kHidden) * 2, ScalarType::bf16, 2, {1, kHidden, 0, 0},
              {kHidden, 1, 0, 0}};
    output_ = {"shared.output", static_cast<std::size_t>(kHidden) * 2, ScalarType::bf16, 2, {1, kHidden, 0, 0},
               {kHidden, 1, 0, 0}};
    constexpr std::array<std::int64_t, 6> rows{kInter, 72, kHidden, 160, kInter, 72};
    constexpr std::array<std::int64_t, 6> columns{kHidden, 160, kInter, 72, kHidden, 160};
    for (std::size_t i = 0; i < 6; ++i)
      operands_[i] = {"shared.operand", 0, static_cast<std::size_t>(rows[i] * columns[i]),
                      i % 2 == 0 ? ScalarType::fp8_e4m3 : ScalarType::uint8, 2, {rows[i], columns[i], 0, 0},
                      {columns[i], 1, 0, 0}};
    node_ = {"shared", "deepseek_v41.fp8_shared_expert.v1", "sm_121", 32000, 256, &input_, 1, &output_, 1,
             nullptr, 0, operands_.data(), operands_.size()};
    const mirage::ResidentNodeDescriptorV1* nodes[] = {&node_};
    CUcontext context{};
    check(cuCtxGetCurrent(&context), "current context");
    static const int anchor = 0;
    activation_.expected_context = context;
    activation_.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
    if (std::getenv("MIRAGE_V41_AOT_FP8_GEMM") != nullptr)
      throw std::runtime_error("unset MIRAGE_V41_AOT_FP8_GEMM: the gate uses the decode twin");
    const char* reason = nullptr;
    instance_ = native::resident_plugin().create(&activation_, nodes, 1, &reason);
    if (instance_ == nullptr) throw std::runtime_error(std::string("shared plugin: ") + (reason ? reason : "?"));
  }
  ~DecodeShared() { native::resident_plugin().destroy(instance_); }
  // operands: [gate W, gate S, down W, down S, up W, up S]
  void run(const void* x, void* y, const std::array<const void*, 6>& operands) {
    const void* inputs[] = {x};
    void* outputs[] = {y};
    const mirage::ResidentLaunchV1 request{&node_, inputs, outputs, nullptr, operands.data(), workspace_.data, 1, 1, 0,
                                           stream_};
    if (native::resident_plugin().launch(instance_, &request) != 0)
      throw std::runtime_error("shared reference launch failed");
  }

 private:
  cudaStream_t stream_;
  Buffer workspace_;
  mirage::RuntimeTensorDescriptorV1 input_{}, output_{};
  std::array<mirage::ResidentOperandDescriptorV1, 6> operands_{};
  mirage::ResidentNodeDescriptorV1 node_{};
  native::ActivationInput activation_{};
  void* instance_{};
};

// ------------------------------------------------------------------ model data
struct Model {
  const bool finite_fixture;
  Buffer blocks_raw{static_cast<std::size_t>(kOwned) * kBlockBytes + 4096};
  std::uint8_t* blocks{};  // 192 Expert blocks (4096-aligned); Expert id -> block id % 192
  Buffer router_weight{static_cast<std::size_t>(kExperts) * kHidden * 2};
  Buffer router_bias{kExperts * 4};
  Buffer shared[6]{Buffer(static_cast<std::size_t>(kInter) * kHidden), Buffer(72 * 160),
                   Buffer(static_cast<std::size_t>(kHidden) * kInter), Buffer(160 * 72),
                   Buffer(static_cast<std::size_t>(kInter) * kHidden), Buffer(72 * 160)};
  MirageV41PrefillFfnWeights weights{};
  std::array<const void*, 6> shared_operands{};

  explicit Model(std::uint64_t seed, bool finite = false) : finite_fixture(finite) {
    blocks = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(blocks_raw.data) + 4095) & ~std::uintptr_t{4095});
    fill(seed);
    weights.router_weight = router_weight.data;
    weights.router_bias = router_bias.as<float>();
    weights.shared_w1 = shared[0].data;
    weights.shared_w1_scale = shared[1].data;
    weights.shared_w2 = shared[2].data;
    weights.shared_w2_scale = shared[3].data;
    weights.shared_w3 = shared[4].data;
    weights.shared_w3_scale = shared[5].data;
    for (int i = 0; i < 6; ++i) shared_operands[i] = shared[i].data;
  }
  // Ordinary fixture: blocks 0-179 realistic scales, 180-185 edge scales,
  // 186-191 any scale byte. Joint fixture bounds every block's scales.
  void fill(std::uint64_t seed) {
    for (int b = 0; b < kOwned; ++b) {
      const int kind = finite_fixture ? 3 : b < 180 ? 0 : b < 186 ? 1 : 2;
      fill_block<<<static_cast<unsigned>((kBlockBytes + 255) / 256), 256>>>(blocks + static_cast<std::size_t>(b) * kBlockBytes,
                                                                           seed * 1000 + b, kind);
    }
    launch_fill_bf16(router_weight.data, static_cast<std::size_t>(kExperts) * kHidden, seed + 1,
                     -12, finite_fixture ? 5 : 7);
    std::vector<float> bias(kExperts);
    for (int i = 0; i < kExperts; ++i)
      bias[i] = static_cast<float>(static_cast<std::int64_t>(host_mix(seed * 77 + i) % 2001) - 1000) * 1e-4F;
    upload(router_bias.data, bias);
    for (int i = 0; i < 6; ++i) {
      const std::size_t n = shared[i].bytes;
      if (i % 2 == 0)
        fill_fp8<<<static_cast<unsigned>((n + 255) / 256), 256>>>(shared[i].as<std::uint8_t>(), n, seed * 13 + i, 1);
      else
        fill_scale<<<static_cast<unsigned>((n + 255) / 256), 256>>>(shared[i].as<std::uint8_t>(), n, seed * 13 + i,
                                                                 finite_fixture ? 2 : 1);
    }
    check(cudaDeviceSynchronize(), "model fill");
  }
  const std::uint8_t* block(int id) const { return blocks + static_cast<std::size_t>(id % kOwned) * kBlockBytes; }
};

// Crafted routes over `rows` compact rows: row r has k = (r + shift) % 7 routes
// of owner 0 and 6 - k of owner 1, distinct ids (distinct blocks), random
// slots; weights realistic (sum 1.5) or, on every 5th row, edge values.
void craft_routes(int rows, std::uint64_t seed, std::vector<int>& ids, std::vector<float>& weights) {
  ids.assign(static_cast<std::size_t>(rows) * kTopK, 0);
  weights.assign(static_cast<std::size_t>(rows) * kTopK, 0.0F);
  std::uint64_t state = seed;
  auto next = [&] { return state = host_mix(state); };
  constexpr float edge[8] = {0.0F, 1e-40F, 1e30F, -2.5F, 1.0F, 3.0F, 0.25F, -0.0F};
  for (int r = 0; r < rows; ++r) {
    const int k = static_cast<int>((r + seed) % 7);
    int chosen[6]{};
    int n = 0;
    while (n < 6) {
      const int owner = n < k ? 0 : 1;
      const int id = owner * kOwned + static_cast<int>(next() % kOwned);
      bool clash = false;
      for (int j = 0; j < n; ++j) clash |= chosen[j] % kOwned == id % kOwned;
      if (!clash) chosen[n++] = id;
    }
    for (int s = 5; s > 0; --s) std::swap(chosen[s], chosen[next() % (s + 1)]);
    float total = 0.0F, raw[6]{};
    for (int s = 0; s < 6; ++s) {
      raw[s] = 0.05F + static_cast<float>(next() % 1000) * 1e-3F;
      total += raw[s];
    }
    for (int s = 0; s < 6; ++s) {
      ids[r * 6 + s] = chosen[s];
      weights[r * 6 + s] = r % 5 == 4 ? edge[next() % 8] : raw[s] / total * 1.5F;
    }
  }
}

// ------------------------------------------------------------------ SwiGLU gate
void swiglu_gate(const Admitted& k, cudaStream_t stream, Tally& weighted_tally, Tally& plain_tally) {
  constexpr int n = 65536;
  constexpr int launches = (n + kInter - 1) / kInter;  // 29 rows of 2304
  const int padded = launches * kInter;
  Buffer gate(padded * 2), up(padded * 2), out_ref(padded * 2), out_got(padded * 2), weight_slot(64),
      weight_all(padded * 4);
  std::vector<std::uint16_t> g(padded), u(padded);
  const float weights[] = {1.0F, 0.2734375F, 1.5F, 3e-39F, 1e30F, -0.7F, 0.0F, 2.0F};
  std::uint64_t state = 0x5eed;
  for (int rep = 0; rep < 12; ++rep) {
    for (int i = 0; i < padded; ++i) {
      g[i] = static_cast<std::uint16_t>((i + rep * 7919) & 0xffff);  // every code, shifted per rep
      state = host_mix(state);
      std::uint16_t v = static_cast<std::uint16_t>(state);
      if ((state >> 20) % 8 == 0) {
        constexpr std::uint16_t edge[8] = {0x0000, 0x8000, 0x4120, 0xc120, 0x7f80, 0xff80, 0x7fc1, 0x0001};
        v = edge[(state >> 24) & 7];  // +-0, +-10, +-Inf, NaN, subnormal
      }
      u[i] = v;
    }
    upload(gate.data, g);
    upload(up.data, u);
    for (float w : weights) {
      std::vector<float> slot(6, w);
      upload(weight_slot.data, slot);
      std::vector<float> all(padded, w);
      upload(weight_all.data, all);
      for (int row = 0; row < launches; ++row) {
        CUdeviceptr gp = reinterpret_cast<CUdeviceptr>(gate.as<std::uint16_t>() + row * kInter),
                    upp = reinterpret_cast<CUdeviceptr>(up.as<std::uint16_t>() + row * kInter),
                    wp = reinterpret_cast<CUdeviceptr>(weight_slot.data),
                    op = reinterpret_cast<CUdeviceptr>(out_ref.as<std::uint16_t>() + row * kInter);
        int slot_index = row % 6;
        void* args[] = {&gp, &upp, &wp, &slot_index, &op};
        check(cuLaunchKernel(k.weighted_swiglu, 9, 1, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), args, nullptr),
              "glue weighted swiglu");
      }
      check(mirage_v41_prefill_swiglu_probe(gate.as<std::uint16_t>(), up.as<std::uint16_t>(), weight_all.as<float>(),
                                            out_got.as<std::uint16_t>(), padded, stream),
            "swiglu probe");
      check(cudaStreamSynchronize(stream), "swiglu sync");
      const auto a = download<std::uint16_t>(out_ref.data, padded), b = download<std::uint16_t>(out_got.data, padded);
      weighted_tally.add16(a.data(), b.data(), padded, "weighted");
    }
    // Plain (shared Expert) SwiGLU: all rows in one launch (blockIdx.y = row).
    {
      CUdeviceptr gp = reinterpret_cast<CUdeviceptr>(gate.data), upp = reinterpret_cast<CUdeviceptr>(up.data),
                  op = reinterpret_cast<CUdeviceptr>(out_ref.data);
      void* args[] = {&gp, &upp, &op};
      check(cuLaunchKernel(k.swiglu, 9, launches, 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream), args, nullptr),
            "glue swiglu");
      check(mirage_v41_prefill_swiglu_probe(gate.as<std::uint16_t>(), up.as<std::uint16_t>(), nullptr,
                                            out_got.as<std::uint16_t>(), padded, stream),
            "swiglu probe");
      check(cudaStreamSynchronize(stream), "swiglu sync");
      const auto a = download<std::uint16_t>(out_ref.data, padded), b = download<std::uint16_t>(out_got.data, padded);
      plain_tally.add16(a.data(), b.data(), padded, "plain");
    }
  }
}

// ------------------------------------------------------------------ act_quant gate
void act_quant_gate(const Admitted& k, cudaStream_t stream, int rows, std::uint64_t seed, Tally& tally) {
  for (int hidden = 0; hidden < 2; ++hidden) {
    const int columns = hidden ? kHidden : kInter;
    Buffer x(static_cast<std::size_t>(rows) * kHidden * 2), y_ref(static_cast<std::size_t>(rows) * columns),
        y_got(static_cast<std::size_t>(rows) * columns), s_ref(static_cast<std::size_t>(rows) * columns / 32),
        s_got(static_cast<std::size_t>(rows) * columns / 32), s_float(static_cast<std::size_t>(rows) * columns / 8);
    // Rows of `columns` values with the fill_x categories (Inf / NaN included).
    fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256>>>(
        x.as<std::uint16_t>(), rows, seed + hidden, 1);
    check(cudaGetLastError(), "fill");
    k.quant(hidden != 0, x.data, y_ref.data, s_ref.data, rows, stream);
    check(mirage_v41_prefill_act_quant_rows(x.data, rows, columns, y_got.as<std::uint8_t>(), s_float.as<float>(),
                                            s_got.as<std::uint8_t>(), stream),
          "act_quant rows");
    check(cudaStreamSynchronize(stream), "act_quant sync");
    auto a = download<std::uint8_t>(y_ref.data, y_ref.bytes), b = download<std::uint8_t>(y_got.data, y_got.bytes);
    tally.add8(a.data(), b.data(), a.size(), hidden ? "hidden fp8" : "swiglu fp8");
    a = download<std::uint8_t>(s_ref.data, s_ref.bytes);
    b = download<std::uint8_t>(s_got.data, s_got.bytes);
    tally.add8(a.data(), b.data(), a.size(), hidden ? "hidden scale" : "swiglu scale");
    // The FP32 scales the GEMMs read are the UE8M0 bytes widened.
    const auto f = download<std::uint32_t>(s_float.data, a.size());
    std::vector<std::uint32_t> expect(a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
      expect[i] = a[i] == 0 ? 0x00400000U : a[i] == 255 ? 0x7fff0000U : static_cast<std::uint32_t>(a[i]) << 23;
    tally.add(expect.data(), f.data(), f.size(), "scale float");
  }
}

// ------------------------------------------------------------------ layer gate
struct Totals {
  Tally router{"router ids/weights"}, xq{"x act_quant"}, routed{"routed partial y"}, shared{"shared"},
      finish{"finish hc_post"}, branch{"finish branch"}, weighted{"weighted SwiGLU"}, plain{"plain SwiGLU"},
      act{"act_quant rows"}, logits{"router rows"}, arrival_y{"arrival y"}, arrival_branch{"arrival branch"},
      arrival_errors{"arrival rejects"}, predict{"predict"}, span{"small span"}, skip{"skip Expert"},
      small{"small-M vs grouped"};
  std::size_t values() const {
    std::size_t n = 0;
    for (const Tally* t : {&router, &xq, &routed, &shared, &finish, &branch, &weighted, &plain, &act, &logits,
                           &arrival_y, &arrival_branch, &arrival_errors, &predict, &span, &skip, &small})
      n += t->values;
    return n;
  }
  std::size_t mismatches() const {
    std::size_t n = 0;
    for (const Tally* t : {&router, &xq, &routed, &shared, &finish, &branch, &weighted, &plain, &act, &logits,
                           &arrival_y, &arrival_branch, &arrival_errors, &predict, &span, &skip, &small})
      n += t->mismatches;
    return n;
  }
  void print() const {
    for (const Tally* t : {&router, &logits, &act, &xq, &weighted, &plain, &routed, &shared, &branch, &finish,
                           &arrival_y, &arrival_branch, &arrival_errors, &predict, &span, &skip, &small})
      std::printf("  %-22s values %12zu  mismatches %zu\n", t->name.c_str(), t->values, t->mismatches);
    if(joint_finite_gate) for(const Tally* t:{&router,&logits,&routed,&shared,&finish,&branch})
      std::printf("  joint_hash %s expected=%llu actual=%llu\n",t->name.c_str(),
          static_cast<unsigned long long>(t->expected_hash),static_cast<unsigned long long>(t->actual_hash));
    std::printf("  TOTAL                  values %12zu  mismatches %zu\n", values(), mismatches());
  }
};

__global__ void add_fp32(const float* a, const float* b, float* out, std::size_t n) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __fadd_rn(a[i], b[i]);
}
__global__ void gather_rows_bf16(const std::uint16_t* x, const int* rows, int count, int width, std::uint16_t* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * width) return;
  out[i] = x[static_cast<std::size_t>(rows[i / width]) * width + i % width];
}
__global__ void gather_rows_f32(const float* x, const int* rows, int count, int width, float* out) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * width) return;
  out[i] = x[static_cast<std::size_t>(rows[i / width]) * width + i % width];
}

// ------------------------------------------------------------------ arrival order
// Order in which a layer's Experts (local ids with a count > 0) are handed to
// expert(), and after which of them launch() is called.
enum class Order { kAscending, kReverse, kRandom };
struct ArrivalPlan {
  const char* name;
  int wave_pairs;  // ring / launch cap (max_wave_pairs)
  int target;      // wave_target_pairs; -1: = wave_pairs (launch only at launch() / partial())
  Order order;
  int launches;    // launch() calls at random cut points (the last after the last Expert); 0: none
  int hold;        // Experts moved to the end: 1 the lowest, 2 also the median one (combine gaps)
};

std::vector<int> arrival_order(const std::vector<std::uint32_t>& counts, Order order, int hold, std::uint64_t seed,
                               int launches, std::vector<char>& launch_after) {
  std::vector<int> ids;
  for (int local = 0; local < kOwned; ++local)
    if (counts[local] != 0) ids.push_back(local);
  std::uint64_t state = seed;
  auto next = [&state] { return state = host_mix(state); };
  if (order == Order::kReverse) std::reverse(ids.begin(), ids.end());
  if (order == Order::kRandom)
    for (std::size_t i = ids.size(); i > 1; --i) std::swap(ids[i - 1], ids[next() % i]);
  if (!ids.empty()) {
    std::vector<int> sorted(ids);
    std::sort(sorted.begin(), sorted.end());
    std::vector<int> held{sorted.front()};
    if (hold >= 2 && sorted.size() > 2) held.push_back(sorted[sorted.size() / 2]);
    if (hold >= 1)
      for (const int h : held) {
        ids.erase(std::find(ids.begin(), ids.end(), h));
        ids.push_back(h);
      }
  }
  launch_after.assign(ids.size(), 0);
  if (launches >= static_cast<int>(ids.size())) {
    launch_after.assign(ids.size(), 1);
  } else if (launches > 0) {
    launch_after.back() = 1;
    for (int i = 1; i < launches; ++i) launch_after[next() % ids.size()] = 1;
  }
  return ids;
}

// Hands the routed context its Experts per plan (global id = owner * 192 + local).
void deliver(MirageV41PrefillFfn* ffn, const Model& model, int owner, const std::vector<int>& ids,
             const std::vector<char>& launch_after, cudaStream_t stream) {
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const int id = owner * kOwned + ids[i];
    check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), model.block(id), stream), "expert");
    if (launch_after[i]) check(mirage_v41_prefill_ffn_launch(ffn, stream), "launch");
  }
}

// Routes with two hot Experts (id 5 of owner 0 and id 200 of owner 1, each in
// ~70% of the rows): one Expert then holds more pairs than a 1024-pair ring.
void skewed_routes(int rows, std::uint64_t seed, std::vector<int>& ids, std::vector<float>& weights,
                   int percent = 70) {
  ids.assign(static_cast<std::size_t>(rows) * kTopK, 0);
  weights.assign(ids.size(), 0.0F);
  std::uint64_t state = seed;
  auto next = [&state] { return state = host_mix(state); };
  for (int r = 0; r < rows; ++r) {
    int chosen[kTopK]{};
    int n = 0;
    auto has = [&](int v) { return std::find(chosen, chosen + n, v) != chosen + n; };
    if (static_cast<int>(next() % 100) < percent) chosen[n++] = 5;
    if (static_cast<int>(next() % 100) < percent) chosen[n++] = 200;
    while (n < kTopK) {
      const int v = static_cast<int>(next() % kExperts);
      if (!has(v)) chosen[n++] = v;
    }
    for (int s2 = kTopK - 1; s2 > 0; --s2) std::swap(chosen[s2], chosen[next() % (s2 + 1)]);
    for (int s2 = 0; s2 < kTopK; ++s2) {
      ids[r * kTopK + s2] = chosen[s2];
      weights[r * kTopK + s2] = 0.05F + static_cast<float>(next() % 1000) * 4e-4F;
    }
  }
}

struct ArrivalRun {
  std::vector<std::uint32_t> y;
  std::vector<std::uint16_t> branch;
  int waves{}, pairs{};
};

ArrivalRun run_arrival(const Model& model, cudaStream_t stream, int owner, int rows, const Buffer& x, const Buffer& ids,
                       const Buffer& rw, const ArrivalPlan& plan, std::uint64_t seed) {
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, plan.wave_pairs);
  if (bytes == 0) throw std::runtime_error("arrival workspace size");
  Buffer workspace(bytes), branch(static_cast<std::size_t>(rows) * kHidden * 2);
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create(rows, plan.wave_pairs, plan.target < 0 ? plan.wave_pairs : plan.target, owner,
                                      workspace.data, bytes, &ffn),
        "arrival create");
  const MirageV41RowInterval interval{0, rows};
  std::vector<std::uint32_t> counts(kOwned);
  check(mirage_v41_prefill_ffn_route_with(ffn, &model.weights, x.data, &interval, 1, ids.as<int32_t>(), rw.as<float>(),
                                          counts.data(), stream),
        "arrival route");
  std::vector<char> launch_after;
  const auto order = arrival_order(counts, plan.order, plan.hold, seed, plan.launches, launch_after);
  deliver(ffn, model, owner, order, launch_after, stream);
  float* y{};
  std::size_t count = 0;
  check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "arrival partial");
  check(cudaStreamSynchronize(stream), "arrival partial sync");
  ArrivalRun run;
  run.y = download<std::uint32_t>(y, count);
  check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "arrival finish");
  check(cudaStreamSynchronize(stream), "arrival finish sync");
  run.branch = download<std::uint16_t>(branch.data, static_cast<std::size_t>(rows) * kHidden);
  MirageV41PrefillFfnDebug debug{};
  check(mirage_v41_prefill_ffn_debug(ffn, &debug), "arrival debug");
  run.waves = debug.waves;
  run.pairs = debug.total_pairs;
  mirage_v41_prefill_ffn_destroy(ffn);
  return run;
}

// Expected rejections: a repeated Expert, a foreign / count-0 id, a missing
// Expert at partial(). Each check counts one value (mismatch = not rejected).
void arrival_rejects(const Model& model, cudaStream_t stream, int rows, const Buffer& x, const Buffer& ids,
                     const Buffer& rw, Tally& tally) {
  const int wave_pairs = 1024;
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, wave_pairs);
  Buffer workspace(bytes);
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create(rows, wave_pairs, wave_pairs, 0, workspace.data, bytes, &ffn), "reject create");
  const MirageV41RowInterval interval{0, rows};
  std::vector<std::uint32_t> counts(kOwned);
  auto expect = [&tally](cudaError_t status, const char* what) {
    const std::uint32_t want = cudaErrorInvalidValue, got = static_cast<std::uint32_t>(status);
    tally.add(&want, &got, 1, what);
  };
  check(mirage_v41_prefill_ffn_route_with(ffn, &model.weights, x.data, &interval, 1, ids.as<int32_t>(), rw.as<float>(),
                                          counts.data(), stream),
        "reject route");
  std::vector<int> present;
  int absent = -1;
  for (int local = 0; local < kOwned; ++local) {
    if (counts[local] != 0) present.push_back(local);
    else if (absent < 0) absent = local;
  }
  if (present.size() < 3) throw std::runtime_error("reject: too few Experts");
  // Every Expert but the lowest, in reverse; one repeat; a foreign and a count-0 id.
  for (std::size_t i = present.size(); i-- > 1;)
    check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(present[i]), model.block(present[i]), stream),
          "reject expert");
  check(mirage_v41_prefill_ffn_launch(ffn, stream), "reject launch");
  expect(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(present[1]), model.block(present[1]), stream),
         "repeated Expert");
  expect(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(kOwned + present[0]),
                                       model.block(present[0]), stream),
         "foreign Expert");
  if (absent >= 0)
    expect(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(absent), model.block(absent), stream),
           "count-0 Expert");
  float* y{};
  std::size_t count = 0;
  expect(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "missing Expert");
  check(cudaStreamSynchronize(stream), "reject sync");
  mirage_v41_prefill_ffn_destroy(ffn);
}

// predict(): with `next` = this layer's weights over route()'s rows it must
// return route()'s counts (same Router kernels); a layer with predict() among
// its random-order launches must equal the layer without it (y, branch bytes);
// predict() before route() / after partial() is rejected. Router routes, two
// intervals of a super-chunk, both owners.
void predict_gate(const Model& model, cudaStream_t stream, int rows, std::uint64_t seed, Tally& tally) {
  const int span = rows + rows / 3 + 7;
  const MirageV41RowInterval intervals[2] = {{3, 3 + rows / 2}, {span - (rows - rows / 2), span}};
  Buffer x(static_cast<std::size_t>(span) * kHidden * 2), branch(static_cast<std::size_t>(span) * kHidden * 2);
  fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(span) * kHidden + 255) / 256), 256>>>(x.as<std::uint16_t>(),
                                                                                              span, seed, 0);
  check(cudaGetLastError(), "predict x");
  const int wave_pairs = 1024;
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, wave_pairs);
  Buffer workspace(bytes);
  auto expect_reject = [&tally](cudaError_t status, const char* what) {
    const std::uint32_t want = cudaErrorInvalidValue, got = static_cast<std::uint32_t>(status);
    tally.add(&want, &got, 1, what);
  };
  for (int owner = 0; owner < 2; ++owner) {
    ArrivalRun run[2];
    for (int with = 0; with < 2; ++with) {
      MirageV41PrefillFfn* ffn{};
      check(mirage_v41_prefill_ffn_create(rows, wave_pairs, wave_pairs, owner, workspace.data, bytes, &ffn),
            "predict create");
      std::vector<std::uint32_t> counts(kOwned), predicted(kOwned);
      if (with)
        expect_reject(mirage_v41_prefill_ffn_predict(ffn, &model.weights, x.data, intervals, 2, predicted.data()),
                      "predict before route");
      check(mirage_v41_prefill_ffn_route(ffn, &model.weights, x.data, intervals, 2, counts.data(), stream),
            "predict route");
      std::vector<char> launch_after;
      const auto order = arrival_order(counts, Order::kRandom, 1, seed + owner, 5, launch_after);
      for (std::size_t i = 0; i < order.size(); ++i) {
        const int id = owner * kOwned + order[i];
        check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), model.block(id), stream),
              "predict expert");
        if (launch_after[i]) check(mirage_v41_prefill_ffn_launch(ffn, stream), "predict launch");
        if (with && (i == 0 || i == order.size() / 2)) {
          // Among queued GEMMs: same Router as route() -> route()'s counts.
          check(mirage_v41_prefill_ffn_predict(ffn, &model.weights, x.data, intervals, 2, predicted.data()),
                "predict");
          tally.add(counts.data(), predicted.data(), kOwned, owner ? "counts owner1" : "counts owner0");
        }
      }
      float* y{};
      std::size_t count = 0;
      check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "predict partial");
      if (with)
        expect_reject(mirage_v41_prefill_ffn_predict(ffn, &model.weights, x.data, intervals, 2, predicted.data()),
                      "predict after partial");
      check(cudaStreamSynchronize(stream), "predict partial sync");
      run[with].y = download<std::uint32_t>(y, count);
      check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "predict finish");
      check(cudaStreamSynchronize(stream), "predict finish sync");
      run[with].branch = download<std::uint16_t>(branch.data, static_cast<std::size_t>(span) * kHidden);
      mirage_v41_prefill_ffn_destroy(ffn);
    }
    tally.add(run[0].y.data(), run[1].y.data(), run[0].y.size(), "y with / without predict");
    // Branch rows outside the intervals are never written: compare the FFN rows only.
    for (const auto& iv : intervals)
      tally.add16(run[0].branch.data() + static_cast<std::size_t>(iv.begin) * kHidden,
                  run[1].branch.data() + static_cast<std::size_t>(iv.begin) * kHidden,
                  static_cast<std::size_t>(iv.end - iv.begin) * kHidden, "branch with / without predict");
  }
  std::printf("  predict: %zu values, %zu mismatches\n", tally.values, tally.mismatches);
}

// ------------------------------------------------------------------ small spans / skip
struct LayerOut {
  std::vector<std::uint32_t> counts;
  std::vector<std::int32_t> ids;  // [rows][6] (route ids as the layer saw them)
  std::vector<std::uint32_t> y;
  std::vector<std::uint16_t> branch;  // FFN rows only
  long polls{};
};

// One layer of one owner over the rows [iv.begin, iv.end) of x: Router (ids
// null) or given routes; async = route_*_async + route_poll (ids from the
// poll), else route() (ids from the debug view); Experts in ascending order,
// those in `skip` (local ids) delivered as NULL blocks.
LayerOut span_layer(const Model& model, cudaStream_t stream, int owner, const Buffer& x, MirageV41RowInterval iv,
                    const Buffer* ids, const Buffer* rw, bool async, const std::vector<int>& skip, Tally& tally) {
  const int rows = iv.end - iv.begin;
  const int wave_pairs = 1024;
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, wave_pairs);
  if (bytes == 0) throw std::runtime_error("span workspace size");
  Buffer workspace(bytes), branch(static_cast<std::size_t>(iv.end) * kHidden * 2);
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create(rows, wave_pairs, wave_pairs, owner, workspace.data, bytes, &ffn), "span create");
  LayerOut out;
  out.counts.assign(kOwned, 0);
  out.ids.assign(static_cast<std::size_t>(rows) * kTopK, -1);
  auto expect_reject = [&tally](cudaError_t status, const char* what) {
    const std::uint32_t want = cudaErrorInvalidValue, got = static_cast<std::uint32_t>(status);
    tally.add(&want, &got, 1, what);
  };
  if (async) {
    const cudaError_t status =
        ids != nullptr ? mirage_v41_prefill_ffn_route_with_async(ffn, &model.weights, x.data, &iv, 1, ids->as<int32_t>(),
                                                                 rw->as<float>(), stream)
                       : mirage_v41_prefill_ffn_route_async(ffn, &model.weights, x.data, &iv, 1, stream);
    check(status, "route async");
    // Not routed until the poll says so (whether or not the GPU is done).
    expect_reject(mirage_v41_prefill_ffn_launch(ffn, stream), "launch before poll");
    const auto start = std::chrono::steady_clock::now();
    for (int ready = 0; !ready; ++out.polls) {
      check(mirage_v41_prefill_ffn_route_poll(ffn, out.counts.data(), rows <= MIRAGE_V41_PREFILL_SPAN_ROWS ? out.ids.data() : nullptr,
                                              &ready),
            "route poll");
      if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) throw std::runtime_error("poll timeout");
    }
    int ready = 0;
    expect_reject(mirage_v41_prefill_ffn_route_poll(ffn, out.counts.data(), nullptr, &ready), "second poll");
  } else {
    const cudaError_t status =
        ids != nullptr ? mirage_v41_prefill_ffn_route_with(ffn, &model.weights, x.data, &iv, 1, ids->as<int32_t>(),
                                                           rw->as<float>(), out.counts.data(), stream)
                       : mirage_v41_prefill_ffn_route(ffn, &model.weights, x.data, &iv, 1, out.counts.data(), stream);
    check(status, "route");
    MirageV41PrefillFfnDebug debug{};
    check(mirage_v41_prefill_ffn_debug(ffn, &debug), "span debug");
    out.ids = download<std::int32_t>(debug.route_ids, static_cast<std::size_t>(rows) * kTopK);
  }
  for (int local = 0; local < kOwned; ++local) {
    if (out.counts[local] == 0) continue;
    const int id = owner * kOwned + local;
    const bool skipped = std::find(skip.begin(), skip.end(), local) != skip.end();
    check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), skipped ? nullptr : model.block(id), stream),
          "span expert");
  }
  float* y{};
  std::size_t count = 0;
  check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "span partial");
  check(cudaStreamSynchronize(stream), "span partial sync");
  out.y = download<std::uint32_t>(y, count);
  check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "span finish");
  check(cudaStreamSynchronize(stream), "span finish sync");
  out.branch = download<std::uint16_t>(branch.as<std::uint16_t>() + static_cast<std::size_t>(iv.begin) * kHidden,
                                       static_cast<std::size_t>(rows) * kHidden);
  mirage_v41_prefill_ffn_destroy(ffn);
  return out;
}

void span_gate(const Model& model, cudaStream_t stream, std::uint64_t seed, Tally& tally) {
  const std::vector<int> none;
  long polls = 0;
  for (int given = 0; given < 2; ++given)
    for (int w = 1; w <= MIRAGE_V41_PREFILL_SPAN_ROWS; ++w) {
      const MirageV41RowInterval iv{5, 5 + w};  // odd offset into the super-chunk
      Buffer x(static_cast<std::size_t>(iv.end + 4) * kHidden * 2), ids(static_cast<std::size_t>(w) * 24),
          rw(static_cast<std::size_t>(w) * 24);
      fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(iv.end + 4) * kHidden + 255) / 256), 256>>>(
          x.as<std::uint16_t>(), iv.end + 4, seed + static_cast<std::uint64_t>(w), 0);
      check(cudaGetLastError(), "span x");
      std::vector<int> host_ids;
      std::vector<float> host_weights;
      if (given) {
        craft_routes(w, seed * 3 + static_cast<std::uint64_t>(w), host_ids, host_weights);
        upload(ids.data, host_ids);
        upload(rw.data, host_weights);
      }
      for (int owner = 0; owner < 2; ++owner) {
        const LayerOut a = span_layer(model, stream, owner, x, iv, given ? &ids : nullptr, given ? &rw : nullptr,
                                      false, none, tally);
        const LayerOut b = span_layer(model, stream, owner, x, iv, given ? &ids : nullptr, given ? &rw : nullptr,
                                      true, none, tally);
        polls += b.polls;
        tally.add(a.counts.data(), b.counts.data(), kOwned, "counts");
        tally.add(reinterpret_cast<const std::uint32_t*>(a.ids.data()),
                  reinterpret_cast<const std::uint32_t*>(b.ids.data()), a.ids.size(), "ids");
        if (given)
          tally.add(reinterpret_cast<const std::uint32_t*>(host_ids.data()),
                    reinterpret_cast<const std::uint32_t*>(b.ids.data()), b.ids.size(), "given ids");
        tally.add(a.y.data(), b.y.data(), a.y.size(), "y");
        tally.add16(a.branch.data(), b.branch.data(), a.branch.size(), "branch");
      }
    }
  std::printf("  span: w 1..%d x Router/given x 2 owners, %ld polls, %zu values, %zu mismatches\n",
              MIRAGE_V41_PREFILL_SPAN_ROWS, polls, tally.values, tally.mismatches);
}

// expert(id, NULL) for every third present owner-0 Expert, against the layer
// whose routes to those Experts are moved to unused owner-1 ids (the owner-0
// sum then simply lacks them): y and branch bytes. 8 rows (async) and 300 rows.
void skip_gate(const Model& model, cudaStream_t stream, std::uint64_t seed, Tally& tally) {
  const std::vector<int> none;
  for (const int rows : {MIRAGE_V41_PREFILL_SPAN_ROWS, 300}) {
    const MirageV41RowInterval iv{0, rows};
    Buffer x(static_cast<std::size_t>(rows) * kHidden * 2), ids(static_cast<std::size_t>(rows) * 24),
        moved(static_cast<std::size_t>(rows) * 24), rw(static_cast<std::size_t>(rows) * 24);
    fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256>>>(
        x.as<std::uint16_t>(), rows, seed + static_cast<std::uint64_t>(rows), 0);
    check(cudaGetLastError(), "skip x");
    std::vector<int> host_ids;
    std::vector<float> host_weights;
    craft_routes(rows, seed + 11 * static_cast<std::uint64_t>(rows), host_ids, host_weights);
    upload(ids.data, host_ids);
    upload(rw.data, host_weights);
    std::vector<int> present;
    for (const int id : host_ids)
      if (id < kOwned && std::find(present.begin(), present.end(), id) == present.end()) present.push_back(id);
    std::sort(present.begin(), present.end());
    std::vector<int> skip;
    for (std::size_t i = 0; i < present.size(); i += 3) skip.push_back(present[i]);
    std::vector<int> host_moved(host_ids);
    for (int r = 0; r < rows; ++r)
      for (int slot = 0; slot < kTopK; ++slot) {
        int& id = host_moved[r * kTopK + slot];
        if (std::find(skip.begin(), skip.end(), id) == skip.end()) continue;
        for (int candidate = kOwned;; ++candidate) {  // the first owner-1 id not in the row
          const auto* row = host_moved.data() + r * kTopK;
          if (std::find(row, row + kTopK, candidate) == row + kTopK) {
            id = candidate;
            break;
          }
        }
      }
    upload(moved.data, host_moved);
    const LayerOut got = span_layer(model, stream, 0, x, iv, &ids, &rw, rows <= MIRAGE_V41_PREFILL_SPAN_ROWS, skip, tally);
    const LayerOut ref = span_layer(model, stream, 0, x, iv, &moved, &rw, false, none, tally);
    tally.add(ref.y.data(), got.y.data(), ref.y.size(), "skip y");
    tally.add16(ref.branch.data(), got.branch.data(), ref.branch.size(), "skip branch");
    std::printf("  skip: %d rows, %zu of %zu owner-0 Experts skipped\n", rows, skip.size(), present.size());
  }
}

// ------------------------------------------------------------------ small-M gate
struct SmallOut {
  std::vector<std::uint32_t> y;
  std::vector<std::uint16_t> branch, gate, up, h;  // branch: FFN rows; gate / up / h: [pairs][2304]
  std::vector<std::int32_t> pair_row, row_pair, row_count;
  int small_rows{}, one_stream{}, pairs{};
};

// One layer of one owner over rows [iv.begin, iv.end) of x (Router routes, or
// the given ones), Experts in random order with 3 launch() calls, small path
// on (enabled = 1) or off; the debug captures and bookkeeping copied out.
SmallOut small_layer(const Model& model, cudaStream_t stream, int owner, const Buffer& x, MirageV41RowInterval iv,
                     const Buffer* ids, const Buffer* rw, int enabled, std::uint64_t seed) {
  const int rows = iv.end - iv.begin, wave_pairs = 1024;
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, wave_pairs);
  if (bytes == 0) throw std::runtime_error("small workspace size");
  const std::size_t capture = static_cast<std::size_t>(rows) * kTopK * kInter * 2;
  Buffer workspace(bytes), branch(static_cast<std::size_t>(iv.end) * kHidden * 2), gate(capture), up(capture),
      h(capture);
  for (const Buffer* b : {&workspace, &gate, &up, &h}) check(cudaMemset(b->data, 0, b->bytes), "small memset");
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create(rows, wave_pairs, wave_pairs, owner, workspace.data, bytes, &ffn), "small create");
  check(mirage_v41_prefill_ffn_small_path(ffn, enabled), "small path");
  check(mirage_v41_prefill_ffn_debug_capture(ffn, gate.as<std::uint16_t>(), up.as<std::uint16_t>(),
                                             h.as<std::uint16_t>()),
        "small capture");
  std::vector<std::uint32_t> counts(kOwned, 0U);
  check(ids != nullptr ? mirage_v41_prefill_ffn_route_with(ffn, &model.weights, x.data, &iv, 1, ids->as<int32_t>(),
                                                           rw->as<float>(), counts.data(), stream)
                       : mirage_v41_prefill_ffn_route(ffn, &model.weights, x.data, &iv, 1, counts.data(), stream),
        "small route");
  std::vector<char> launch_after;
  const auto order = arrival_order(counts, Order::kRandom, 1, seed, 3, launch_after);
  deliver(ffn, model, owner, order, launch_after, stream);
  float* y{};
  std::size_t count = 0;
  check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "small partial");
  check(cudaStreamSynchronize(stream), "small partial sync");
  SmallOut out;
  out.y = download<std::uint32_t>(y, count);
  MirageV41PrefillFfnDebug debug{};
  check(mirage_v41_prefill_ffn_debug(ffn, &debug), "small debug");
  out.small_rows = debug.small_rows;
  out.one_stream = debug.one_stream;
  out.pairs = debug.total_pairs;
  const std::size_t pairs = static_cast<std::size_t>(debug.total_pairs);
  out.pair_row = download<std::int32_t>(debug.pair_row, pairs);
  out.row_count = download<std::int32_t>(debug.row_count, static_cast<std::size_t>(rows));
  const auto row_pair = download<std::int32_t>(debug.row_pair, static_cast<std::size_t>(rows) * kTopK);
  for (int r = 0; r < rows; ++r)  // only the row's own entries are defined
    for (int j = 0; j < out.row_count[static_cast<std::size_t>(r)]; ++j)
      out.row_pair.push_back(row_pair[static_cast<std::size_t>(r) * kTopK + static_cast<std::size_t>(j)]);
  out.gate = download<std::uint16_t>(gate.data, pairs * kInter);
  out.up = download<std::uint16_t>(up.data, pairs * kInter);
  out.h = download<std::uint16_t>(h.data, pairs * kInter);
  check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "small finish");
  check(cudaStreamSynchronize(stream), "small finish sync");
  out.branch = download<std::uint16_t>(branch.as<std::uint16_t>() + static_cast<std::size_t>(iv.begin) * kHidden,
                                       static_cast<std::size_t>(rows) * kHidden);
  mirage_v41_prefill_ffn_destroy(ffn);
  return out;
}

void small_gate(const Model& model, cudaStream_t stream, std::uint64_t seed, Tally& tally) {
  int cases = 0, rows16 = 0;
  for (const int w : {1, 2, 3, 5, 8, 9, 12, 16})
    for (int kind = 0; kind < 3; ++kind) {  // Router, crafted, hot (Experts 5 and 200 in every row)
      const MirageV41RowInterval iv{7, 7 + w};
      Buffer x(static_cast<std::size_t>(iv.end) * kHidden * 2), ids(static_cast<std::size_t>(w) * 24),
          rw(static_cast<std::size_t>(w) * 24);
      fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(iv.end) * kHidden + 255) / 256), 256>>>(
          x.as<std::uint16_t>(), iv.end, seed + static_cast<std::uint64_t>(w * 3 + kind), 0);
      check(cudaGetLastError(), "small x");
      std::vector<int> host_ids;
      std::vector<float> host_weights;
      if (kind == 1) craft_routes(w, seed + static_cast<std::uint64_t>(w), host_ids, host_weights);
      if (kind == 2) skewed_routes(w, seed + static_cast<std::uint64_t>(w), host_ids, host_weights, 100);
      if (kind != 0) {
        upload(ids.data, host_ids);
        upload(rw.data, host_weights);
      }
      for (int owner = 0; owner < 2; ++owner) {
        const std::uint64_t order_seed = seed * 13 + static_cast<std::uint64_t>(w * 7 + kind * 2 + owner);
        const SmallOut on = small_layer(model, stream, owner, x, iv, kind ? &ids : nullptr, kind ? &rw : nullptr, 1,
                                        order_seed);
        const SmallOut off = small_layer(model, stream, owner, x, iv, kind ? &ids : nullptr, kind ? &rw : nullptr, 0,
                                         order_seed);
        // The paths must be the ones claimed: rows kernels + one stream on, grouped + two streams off.
        const std::uint32_t want_on[2]{1U, 1U}, got_on[2]{on.small_rows == 8 || on.small_rows == 16 ? 1U : 0U,
                                                          static_cast<std::uint32_t>(on.one_stream)};
        const std::uint32_t want_off[2]{0U, 0U}, got_off[2]{static_cast<std::uint32_t>(off.small_rows),
                                                            static_cast<std::uint32_t>(off.one_stream)};
        tally.add(want_on, got_on, 2, "small path taken");
        tally.add(want_off, got_off, 2, "grouped path taken");
        if (kind == 2 && w > 8) {  // the hot Expert fills MMA rows 0..w-1: the 16-row variant
          const std::uint32_t want = 16U, got = static_cast<std::uint32_t>(on.small_rows);
          tally.add(&want, &got, 1, "16-row variant");
          ++rows16;
        }
        tally.add(off.y.data(), on.y.data(), off.y.size(), "y");
        tally.add16(off.branch.data(), on.branch.data(), off.branch.size(), "branch");
        tally.add16(off.gate.data(), on.gate.data(), off.gate.size(), "gate");
        tally.add16(off.up.data(), on.up.data(), off.up.size(), "up");
        tally.add16(off.h.data(), on.h.data(), off.h.size(), "h");
        if (off.pair_row.size() != on.pair_row.size() || off.row_pair.size() != on.row_pair.size() ||
            off.row_count.size() != on.row_count.size())
          throw std::runtime_error("small gate: bookkeeping sizes differ");
        tally.add(reinterpret_cast<const std::uint32_t*>(off.pair_row.data()),
                  reinterpret_cast<const std::uint32_t*>(on.pair_row.data()), off.pair_row.size(), "pair_row");
        tally.add(reinterpret_cast<const std::uint32_t*>(off.row_pair.data()),
                  reinterpret_cast<const std::uint32_t*>(on.row_pair.data()), off.row_pair.size(), "row_pair");
        tally.add(reinterpret_cast<const std::uint32_t*>(off.row_count.data()),
                  reinterpret_cast<const std::uint32_t*>(on.row_count.data()), off.row_count.size(), "row_count");
        ++cases;
      }
    }
  std::printf("  small-M: %d layers (w 1..16, Router / crafted / hot, 2 owners), %d on the 16-row variant: %zu values, "
              "%zu mismatches\n",
              cases, rows16, tally.values, tally.mismatches);
}

// Both owners, crafted and skewed routes: every plan against ascending order in
// one launch, y and the finish branch byte for byte.
void arrival_gate(const Model& model, cudaStream_t stream, int rows, std::uint64_t seed, Totals& totals) {
  static const ArrivalPlan kPlans[] = {
      {"random order, 7 launches", 4096, -1, Order::kRandom, 7, 0},
      {"random order, a launch per Expert", 2048, -1, Order::kRandom, 1 << 20, 0},
      {"reverse order, 3 launches, ring 1024", 1024, -1, Order::kReverse, 3, 0},
      {"random order, ring 1024, no launch (partial drains)", 1024, -1, Order::kRandom, 0, 0},
      {"random, lowest Expert last, 5 launches", 4096, -1, Order::kRandom, 5, 1},
      {"random, two gaps, ring 1024, 9 launches", 1024, -1, Order::kRandom, 9, 2},
      {"random order, auto target, ring 1024", 1024, 0, Order::kRandom, 0, 0},
      {"random order, target 1500, ring 1024, 4 launches", 1024, 1500, Order::kRandom, 4, 1},
      {"ascending, auto target, ring 1024", 1024, 0, Order::kAscending, 0, 0},
  };
  const ArrivalPlan reference{"ascending, one launch", std::max(1024, kTopK * rows), -1, Order::kAscending, 0, 0};
  Buffer x(static_cast<std::size_t>(rows) * kHidden * 2), ids(static_cast<std::size_t>(rows) * 24),
      rw(static_cast<std::size_t>(rows) * 24);
  for (int routes = 0; routes < 2; ++routes) {
    fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256>>>(
        x.as<std::uint16_t>(), rows, seed + routes, 0);
    check(cudaGetLastError(), "arrival x");
    std::vector<int> host_ids;
    std::vector<float> host_weights;
    if (routes == 0) craft_routes(rows, seed, host_ids, host_weights);
    else skewed_routes(rows, seed, host_ids, host_weights);
    upload(ids.data, host_ids);
    upload(rw.data, host_weights);
    for (int owner = 0; owner < 2; ++owner) {
      const ArrivalRun ref = run_arrival(model, stream, owner, rows, x, ids, rw, reference, seed);
      // Ring coverage needs pairs (and, skewed, the hot Expert) above the 1024-pair ring.
      const int hot = static_cast<int>(std::count(host_ids.begin(), host_ids.end(), owner == 0 ? 5 : 200));
      std::printf("  arrival %s routes owner %d: %d pairs (ring 1024: %s), hot Expert %d pairs (%s), reference %d "
                  "launch(es)\n",
                  routes ? "skewed" : "crafted", owner, ref.pairs, ref.pairs > 1024 ? "windowed" : "NOT windowed", hot,
                  hot > 1024 ? "split" : "not split", ref.waves);
      int index = 0;
      for (const ArrivalPlan& plan : kPlans) {
        const ArrivalRun got =
            run_arrival(model, stream, owner, rows, x, ids, rw, plan, seed * 31 + static_cast<std::uint64_t>(index++));
        const std::size_t before = totals.arrival_y.mismatches + totals.arrival_branch.mismatches;
        totals.arrival_y.add(ref.y.data(), got.y.data(), ref.y.size(), plan.name);
        totals.arrival_branch.add16(ref.branch.data(), got.branch.data(), ref.branch.size(), plan.name);
        std::printf("    %-52s launches %3d %s\n", plan.name, got.waves,
                    totals.arrival_y.mismatches + totals.arrival_branch.mismatches == before ? "ok" : "MISMATCH");
      }
    }
  }
  arrival_rejects(model, stream, rows, x, ids, rw, totals.arrival_errors);
}

// One layer on both owners: compact rows = union of two intervals of a
// super-chunk; routes crafted (given) or from the Router. Owner 0's Experts
// arrive in ascending order, owner 1's in random order with random launches.
void layer_round(const Admitted& k, const Model& model, DecodeRouter& router, DecodeRouted& routed,
                 DecodeShared& shared, cudaStream_t stream, int rows, std::uint64_t seed, bool crafted,
                 int wave_pairs, int tile_rows, Totals& totals, bool hot = false) {
  // Super-chunk of S rows; FFN rows [a, b) U [c, S) (one interval for a single row).
  const int span = rows + rows / 3 + 7;
  const int a = 3, b = 3 + rows / 2, c = span - (rows - rows / 2);
  const MirageV41RowInterval both[2] = {{a, b}, {c, span}};
  const MirageV41RowInterval* intervals = b > a ? both : both + 1;
  const int interval_count = b > a ? 2 : 1;
  std::vector<int> row_ids;
  for (int i = 0; i < interval_count; ++i)
    for (int r = intervals[i].begin; r < intervals[i].end; ++r) row_ids.push_back(r);
  Buffer x(static_cast<std::size_t>(span) * kHidden * 2), row_list(static_cast<std::size_t>(rows) * 4);
  fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(span) * kHidden + 255) / 256), 256>>>(
      x.as<std::uint16_t>(), span, seed, crafted ? 1 : 0, model.finite_fixture);
  upload(row_list.data, row_ids);
  // Compact copy of the FFN rows (the per-row references take them one by one).
  Buffer xc(static_cast<std::size_t>(rows) * kHidden * 2);
  gather_rows_bf16<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256>>>(
      x.as<std::uint16_t>(), row_list.as<int>(), rows, kHidden, xc.as<std::uint16_t>());
  check(cudaGetLastError(), "gather");
  if (model.finite_fixture) check_joint_inputs(xc.data, rows);

  // ---- references: Router (or crafted routes), routes to 32-byte rows
  Buffer ids(static_cast<std::size_t>(rows) * 24), rw(static_cast<std::size_t>(rows) * 24),
      rw32(static_cast<std::size_t>(rows) * 32);
  std::vector<int> host_ids;
  std::vector<float> host_weights;
  if (crafted) {
    if (hot) skewed_routes(rows, seed, host_ids, host_weights, 100);  // Experts 5 and 200 in every row
    else craft_routes(rows, seed, host_ids, host_weights);
    upload(ids.data, host_ids);
    upload(rw.data, host_weights);
  } else {
    Buffer logits(static_cast<std::size_t>(rows) * kExperts * 4), scores(logits.bytes), selection(logits.bytes);
    router.run(k, xc.data, model.router_weight.data, model.router_bias.as<float>(), rows, logits.as<float>(),
               scores.as<float>(), selection.as<float>(), ids.as<int>(), rw.as<float>());
    check(cudaStreamSynchronize(stream), "router ref");
    host_ids = download<int>(ids.data, static_cast<std::size_t>(rows) * 6);
    host_weights = download<float>(rw.data, static_cast<std::size_t>(rows) * 6);
  }
  if (model.finite_fixture) {
    for (const auto id : host_ids)
      if (id < 0 || id >= kExperts) throw std::runtime_error("joint route id out of range");
    for (const auto w : host_weights)
      if (!std::isfinite(w) || w <= 0.0F || w > 1.5F)
        throw std::runtime_error("joint route weight must be bounded, positive and finite");
  }
  {
    std::vector<float> padded(static_cast<std::size_t>(rows) * 8, 0.0F);
    for (int r = 0; r < rows; ++r)
      for (int s = 0; s < 6; ++s) padded[r * 8 + s] = host_weights[r * 6 + s];
    upload(rw32.data, padded);
  }
  // ---- references: routed partial per owner, shared, act_quant of x
  Buffer y_ref[2]{Buffer(static_cast<std::size_t>(rows) * kHidden * 4), Buffer(static_cast<std::size_t>(rows) * kHidden * 4)};
  Buffer shared_ref(static_cast<std::size_t>(rows) * kHidden * 2);
  for (int owner = 0; owner < 2; ++owner)
    for (int r = 0; r < rows; ++r)
      routed.run(owner, host_ids.data() + r * 6, xc.as<std::uint16_t>() + static_cast<std::size_t>(r) * kHidden,
                 rw32.as<float>() + r * 8, model.blocks, y_ref[owner].as<float>() + static_cast<std::size_t>(r) * kHidden);
  for (int r = 0; r < rows; ++r)
    shared.run(xc.as<std::uint16_t>() + static_cast<std::size_t>(r) * kHidden,
               shared_ref.as<std::uint16_t>() + static_cast<std::size_t>(r) * kHidden, model.shared_operands);
  Buffer xq_ref(static_cast<std::size_t>(rows) * kHidden), xs_ref(static_cast<std::size_t>(rows) * 160);
  k.quant(true, xc.data, xq_ref.data, xs_ref.data, rows, stream);
  check(cudaStreamSynchronize(stream), "references");

  // ---- prefill, both owners (two ranks' contexts)
  const std::size_t workspace_bytes = mirage_v41_prefill_ffn_workspace_bytes(rows, wave_pairs);
  if (workspace_bytes == 0) throw std::runtime_error("workspace size");
  Buffer workspace[2]{Buffer(workspace_bytes), Buffer(workspace_bytes)};
  MirageV41PrefillFfn* ffn[2]{};
  float* y[2]{};
  for (int owner = 0; owner < 2; ++owner) {
    check(mirage_v41_prefill_ffn_create(rows, wave_pairs, 0, owner, workspace[owner].data, workspace_bytes, &ffn[owner]),
          "create");
    check(mirage_v41_prefill_ffn_tile_rows(ffn[owner], tile_rows), "tile rows");
    std::vector<std::uint32_t> counts(kOwned);
    if (owner == 1 && rows <= MIRAGE_V41_PREFILL_SPAN_ROWS) {
      // Small span: owner 1 routes through route_*_async + route_poll; the
      // polled ids must be the decode Router's (or the given) ids.
      check(crafted ? mirage_v41_prefill_ffn_route_with_async(ffn[owner], &model.weights, x.data, intervals,
                                                              interval_count, ids.as<int32_t>(), rw.as<float>(),
                                                              stream)
                    : mirage_v41_prefill_ffn_route_async(ffn[owner], &model.weights, x.data, intervals,
                                                         interval_count, stream),
            "route async");
      std::vector<std::int32_t> polled(static_cast<std::size_t>(rows) * kTopK);
      const auto start = std::chrono::steady_clock::now();
      for (int ready = 0; !ready;) {
        check(mirage_v41_prefill_ffn_route_poll(ffn[owner], counts.data(), polled.data(), &ready), "route poll");
        if (std::chrono::steady_clock::now() - start > std::chrono::seconds(20)) throw std::runtime_error("poll timeout");
      }
      totals.router.add(reinterpret_cast<const std::uint32_t*>(host_ids.data()),
                        reinterpret_cast<const std::uint32_t*>(polled.data()), polled.size(), "polled ids");
    } else {
      const cudaError_t status =
          crafted ? mirage_v41_prefill_ffn_route_with(ffn[owner], &model.weights, x.data, intervals,
                                                      interval_count, ids.as<int32_t>(), rw.as<float>(),
                                                      counts.data(), stream)
                  : mirage_v41_prefill_ffn_route(ffn[owner], &model.weights, x.data, intervals, interval_count,
                                                 counts.data(), stream);
      check(status, "route");
    }
    std::vector<char> launch_after;
    const auto order = arrival_order(counts, owner == 0 ? Order::kAscending : Order::kRandom, owner, seed * 7 + 1,
                                     owner == 0 ? 0 : 6, launch_after);
    deliver(ffn[owner], model, owner, order, launch_after, stream);
    std::size_t count = 0;
    check(mirage_v41_prefill_ffn_partial(ffn[owner], &y[owner], &count, stream), "partial");
    if (count != static_cast<std::size_t>(rows) * kHidden) throw std::runtime_error("partial count");
  }
  check(cudaStreamSynchronize(stream), "prefill");

  // ---- compare: routes (Router case), x act_quant, partials, shared
  MirageV41PrefillFfnDebug debug{};
  check(mirage_v41_prefill_ffn_debug(ffn[0], &debug), "debug");
  if (!crafted) {
    const auto a = download<std::uint32_t>(ids.data, static_cast<std::size_t>(rows) * 6),
               b = download<std::uint32_t>(debug.route_ids, static_cast<std::size_t>(rows) * 6);
    totals.router.add(a.data(), b.data(), a.size(), "ids");
    const auto c2 = download<std::uint32_t>(rw.data, static_cast<std::size_t>(rows) * 6),
               d2 = download<std::uint32_t>(debug.route_weights, static_cast<std::size_t>(rows) * 6);
    totals.router.add(c2.data(), d2.data(), c2.size(), "weights");
  }
  {
    const auto a = download<std::uint8_t>(xq_ref.data, xq_ref.bytes), b = download<std::uint8_t>(debug.x_fp8, xq_ref.bytes);
    totals.xq.add8(a.data(), b.data(), a.size(), "fp8");
    const auto s = download<std::uint8_t>(xs_ref.data, xs_ref.bytes);
    const auto f = download<std::uint32_t>(debug.x_scale, xs_ref.bytes);
    std::vector<std::uint32_t> expect(s.size());
    for (std::size_t i = 0; i < s.size(); ++i)
      expect[i] = s[i] == 0 ? 0x00400000U : s[i] == 255 ? 0x7fff0000U : static_cast<std::uint32_t>(s[i]) << 23;
    totals.xq.add(expect.data(), f.data(), f.size(), "scale");
  }
  for (int owner = 0; owner < 2; ++owner) {
    const auto a = download<std::uint32_t>(y_ref[owner].data, static_cast<std::size_t>(rows) * kHidden),
               b = download<std::uint32_t>(y[owner], static_cast<std::size_t>(rows) * kHidden);
    totals.routed.add(a.data(), b.data(), a.size(), owner ? "owner1" : "owner0");
  }

  // ---- all-reduce (rank0 + rank1) and finish vs glue ffn_finish / combine
  Buffer y_total_ref(static_cast<std::size_t>(rows) * kHidden * 4);
  const std::size_t n = static_cast<std::size_t>(rows) * kHidden;
  add_fp32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(y_ref[0].as<float>(), y_ref[1].as<float>(),
                                                                      y_total_ref.as<float>(), n);
  // The all-reduce, in place on both ranks: y = y0 + y1.
  add_fp32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(y[0], y[1], y[0], n);
  check(cudaMemcpyAsync(y[1], y[0], n * 4, cudaMemcpyDeviceToDevice, stream), "all-reduce copy");
  // HC stream (super-chunk rows), post / comb per row.
  Buffer residual(static_cast<std::size_t>(span) * 4 * kHidden * 2), post(static_cast<std::size_t>(span) * 16),
      comb(static_cast<std::size_t>(span) * 64), hc_got(residual.bytes), branch_got(static_cast<std::size_t>(span) * kHidden * 2);
  launch_fill_bf16(residual.data, static_cast<std::size_t>(span) * 4 * kHidden, seed + 5, -6, 9);
  {
    std::vector<float> p(static_cast<std::size_t>(span) * 4), cm(static_cast<std::size_t>(span) * 16);
    for (std::size_t i = 0; i < p.size(); ++i) p[i] = 0.25F + static_cast<float>(host_mix(seed + i) % 1000) * 1e-3F;
    for (std::size_t i = 0; i < cm.size(); ++i) cm[i] = static_cast<float>(host_mix(seed * 3 + i) % 1000) * 7e-4F;
    upload(post.data, p);
    upload(comb.data, cm);
  }
  check(cudaMemcpyAsync(hc_got.data, residual.data, residual.bytes, cudaMemcpyDeviceToDevice, stream), "copy");
  MirageV41PrefillHc hc{hc_got.data, post.as<float>(), comb.as<float>(), hc_got.data};  // in place
  check(mirage_v41_prefill_ffn_finish(ffn[0], &hc, nullptr, stream), "finish hc");
  check(mirage_v41_prefill_ffn_finish(ffn[1], nullptr, branch_got.data, stream), "finish branch");
  // References on compact rows, then compare at the super-chunk rows.
  Buffer res_c(static_cast<std::size_t>(rows) * 4 * kHidden * 2), post_c(static_cast<std::size_t>(rows) * 16),
      comb_c(static_cast<std::size_t>(rows) * 64), hc_ref(res_c.bytes), branch_ref(static_cast<std::size_t>(rows) * kHidden * 2);
  gather_rows_bf16<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * 4 * kHidden + 255) / 256), 256, 0, stream>>>(
      residual.as<std::uint16_t>(), row_list.as<int>(), rows, 4 * kHidden, res_c.as<std::uint16_t>());
  gather_rows_f32<<<static_cast<unsigned>((rows * 4 + 255) / 256), 256, 0, stream>>>(post.as<float>(), row_list.as<int>(),
                                                                                    rows, 4, post_c.as<float>());
  gather_rows_f32<<<static_cast<unsigned>((rows * 16 + 255) / 256), 256, 0, stream>>>(comb.as<float>(), row_list.as<int>(),
                                                                                     rows, 16, comb_c.as<float>());
  {
    CUdeviceptr yp = reinterpret_cast<CUdeviceptr>(y_total_ref.data), sp = reinterpret_cast<CUdeviceptr>(shared_ref.data),
                rp = reinterpret_cast<CUdeviceptr>(res_c.data), pp = reinterpret_cast<CUdeviceptr>(post_c.data),
                cp = reinterpret_cast<CUdeviceptr>(comb_c.data), op = reinterpret_cast<CUdeviceptr>(hc_ref.data),
                bp = reinterpret_cast<CUdeviceptr>(branch_ref.data);
    void* finish_args[] = {&yp, &sp, &rp, &pp, &cp, &op};
    check(cuLaunchKernel(k.ffn_finish, 80, static_cast<unsigned>(rows), 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                         finish_args, nullptr),
          "glue ffn_finish");
    void* combine_args[] = {&yp, &sp, &bp};
    check(cuLaunchKernel(k.combine, 20, static_cast<unsigned>(rows), 1, 256, 1, 1, 0, reinterpret_cast<CUstream>(stream),
                         combine_args, nullptr),
          "glue combine");
  }
  Buffer hc_got_c(res_c.bytes), branch_got_c(branch_ref.bytes);
  gather_rows_bf16<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * 4 * kHidden + 255) / 256), 256, 0, stream>>>(
      hc_got.as<std::uint16_t>(), row_list.as<int>(), rows, 4 * kHidden, hc_got_c.as<std::uint16_t>());
  gather_rows_bf16<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256, 0, stream>>>(
      branch_got.as<std::uint16_t>(), row_list.as<int>(), rows, kHidden, branch_got_c.as<std::uint16_t>());
  check(cudaStreamSynchronize(stream), "finish");
  {  // the shared Expert output is complete once finish has joined the side stream
    const auto a = download<std::uint16_t>(shared_ref.data, static_cast<std::size_t>(rows) * kHidden),
               b = download<std::uint16_t>(debug.shared, static_cast<std::size_t>(rows) * kHidden);
    totals.shared.add16(a.data(), b.data(), a.size());
  }
  {
    const auto a = download<std::uint16_t>(hc_ref.data, static_cast<std::size_t>(rows) * 4 * kHidden),
               b = download<std::uint16_t>(hc_got_c.data, static_cast<std::size_t>(rows) * 4 * kHidden);
    totals.finish.add16(a.data(), b.data(), a.size());
    const auto c2 = download<std::uint16_t>(branch_ref.data, n), d2 = download<std::uint16_t>(branch_got_c.data, n);
    totals.branch.add16(c2.data(), d2.data(), c2.size());
  }
  std::printf("  round seed=%llu rows=%d %s: pairs owner0 %d waves %d tile rows %s, path %s%s\n",
              static_cast<unsigned long long>(seed), rows,
              crafted ? (hot ? "hot routes" : "crafted routes") : "Router routes", debug.total_pairs, debug.waves,
              tile_rows ? std::to_string(tile_rows).c_str() : "auto",
              debug.small_rows ? ("rows-" + std::to_string(debug.small_rows)).c_str() : "grouped",
              debug.one_stream ? ", one stream" : "");
  for (auto* f : ffn) mirage_v41_prefill_ffn_destroy(f);
}

// Router rows entry (contiguous rows) vs the decode Router, NaN / Inf rows included.
void router_rows_gate(const Admitted& k, const Model& model, DecodeRouter& router, cudaStream_t stream, int rows,
                      std::uint64_t seed, Tally& tally) {
  Buffer x(static_cast<std::size_t>(rows) * kHidden * 2);
  fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256>>>(x.as<std::uint16_t>(),
                                                                                              rows, seed, 1,
                                                                                              model.finite_fixture);
  if (model.finite_fixture) check_joint_inputs(x.data, rows);
  Buffer logits(static_cast<std::size_t>(rows) * kExperts * 4), scores(logits.bytes), selection(logits.bytes),
      ids_ref(static_cast<std::size_t>(rows) * 24), w_ref(ids_ref.bytes), logits2(logits.bytes), ids(ids_ref.bytes),
      w(ids_ref.bytes);
  router.run(k, x.data, model.router_weight.data, model.router_bias.as<float>(), rows, logits.as<float>(),
             scores.as<float>(), selection.as<float>(), ids_ref.as<int>(), w_ref.as<float>());
  check(mirage_v41_prefill_router_rows(x.data, model.router_weight.data, model.router_bias.as<float>(), rows,
                                       logits2.as<float>(), ids.as<int32_t>(), w.as<float>(), stream),
        "router rows");
  check(cudaStreamSynchronize(stream), "router rows");
  auto a = download<std::uint32_t>(ids_ref.data, static_cast<std::size_t>(rows) * 6),
       b = download<std::uint32_t>(ids.data, static_cast<std::size_t>(rows) * 6);
  tally.add(a.data(), b.data(), a.size(), "ids");
  a = download<std::uint32_t>(w_ref.data, static_cast<std::size_t>(rows) * 6);
  b = download<std::uint32_t>(w.data, static_cast<std::size_t>(rows) * 6);
  // Rows with a missing id: the decode kernel reads scores[-1] for the weights
  // (undefined); compare weights only where all six ids are valid.
  const auto id_host = download<int>(ids_ref.data, static_cast<std::size_t>(rows) * 6);
  for (int r = 0; r < rows; ++r) {
    bool valid = true;
    for (int s = 0; s < 6; ++s) valid &= id_host[r * 6 + s] >= 0;
    if (model.finite_fixture && !valid) throw std::runtime_error("joint Router must publish all six ids");
    if (valid) tally.add(a.data() + r * 6, b.data() + r * 6, 6, "weights");
  }
  // The selection scores overwrite the logits in place (both paths): compare them.
  a = download<std::uint32_t>(selection.data, static_cast<std::size_t>(rows) * kExperts);
  b = download<std::uint32_t>(logits2.data, static_cast<std::size_t>(rows) * kExperts);
  tally.add(a.data(), b.data(), a.size(), "selection scores");
}

// ------------------------------------------------------------------ bench
__global__ void route_uniform(int* ids, float* weights, int rows, std::uint64_t seed) {
  const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (r >= rows) return;
  int chosen[6]{};
  std::uint64_t state = mix64(seed + static_cast<std::uint64_t>(r) * 0x9e3779b97f4a7c15ULL);
  for (int n = 0; n < 6;) {
    state = mix64(state + 1);
    const int id = static_cast<int>(state % kExperts);
    bool clash = false;
    for (int j = 0; j < n; ++j) clash |= chosen[j] == id;
    if (!clash) chosen[n++] = id;
  }
  for (int s = 0; s < 6; ++s) {
    ids[r * 6 + s] = chosen[s];
    weights[r * 6 + s] = 0.25F;
  }
}

void bench(const Model& model, cudaStream_t stream, bool mapped, int wave_pairs, const std::vector<int>& sizes,
           int tile_rows) {
  // Expert blocks: device copies (3.6 GB, as the Model) or host-mapped copies.
  std::uint8_t* host_blocks = nullptr;
  const std::uint8_t* blocks = model.blocks;
  if (mapped) {
    check(cudaHostAlloc(reinterpret_cast<void**>(&host_blocks), static_cast<std::size_t>(kOwned) * kBlockBytes + 4096,
                        cudaHostAllocMapped),
          "host blocks");
    auto* aligned = reinterpret_cast<std::uint8_t*>((reinterpret_cast<std::uintptr_t>(host_blocks) + 4095) & ~std::uintptr_t{4095});
    check(cudaMemcpy(aligned, model.blocks, static_cast<std::size_t>(kOwned) * kBlockBytes, cudaMemcpyDeviceToHost),
          "copy blocks");
    void* device = nullptr;
    check(cudaHostGetDevicePointer(&device, aligned, 0), "mapped pointer");
    blocks = static_cast<const std::uint8_t*>(device);
  }
  const int max_rows = *std::max_element(sizes.begin(), sizes.end());
  const std::size_t workspace_bytes = mirage_v41_prefill_ffn_workspace_bytes(max_rows, wave_pairs);
  Buffer workspace(workspace_bytes), x(static_cast<std::size_t>(max_rows) * kHidden * 2);
  fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(max_rows) * kHidden + 255) / 256), 256>>>(
      x.as<std::uint16_t>(), max_rows, 99, 0);
  Buffer ids(static_cast<std::size_t>(max_rows) * 24), rw(ids.bytes);
  route_uniform<<<(max_rows + 255) / 256, 256>>>(ids.as<int>(), rw.as<float>(), max_rows, 7);
  check(cudaDeviceSynchronize(), "bench setup");
  std::printf("BENCH owner 0, %s Expert blocks, wave cap %d pairs, tile rows %s, workspace %.1f MB (rows %d)\n",
              mapped ? "host-mapped" : "device", wave_pairs, tile_rows ? std::to_string(tile_rows).c_str() : "auto",
              workspace_bytes / 1e6, max_rows);
  for (int rows : sizes) {
    for (int router_driven = 0; router_driven < 2; ++router_driven) {
      MirageV41PrefillFfn* ffn = nullptr;
      check(mirage_v41_prefill_ffn_create(max_rows, wave_pairs, 0, 0, workspace.data, workspace_bytes, &ffn), "create");
      check(mirage_v41_prefill_ffn_tile_rows(ffn, tile_rows), "tile rows");
      const MirageV41RowInterval all{0, rows};
      std::vector<std::uint32_t> counts(kOwned);
      std::vector<double> t_route, t_experts, t_total, t_finish;
      int pairs = 0, waves = 0;
      for (int rep = 0; rep < 4; ++rep) {
        check(cudaStreamSynchronize(stream), "sync");
        const auto t0 = std::chrono::steady_clock::now();
        check(router_driven ? mirage_v41_prefill_ffn_route(ffn, &model.weights, x.data, &all, 1, counts.data(), stream)
                            : mirage_v41_prefill_ffn_route_with(ffn, &model.weights, x.data, &all, 1, ids.as<int32_t>(),
                                                                rw.as<float>(), counts.data(), stream),
              "route");
        check(cudaStreamSynchronize(stream), "sync");
        const auto t1 = std::chrono::steady_clock::now();
        for (int local = 0; local < kOwned; ++local)
          if (counts[local] != 0)
            check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(local),
                                                blocks + static_cast<std::size_t>(local) * kBlockBytes, stream),
                  "expert");
        float* y = nullptr;
        std::size_t count = 0;
        check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "partial");
        check(cudaStreamSynchronize(stream), "sync");
        const auto t2 = std::chrono::steady_clock::now();
        MirageV41PrefillFfnDebug debug{};
        mirage_v41_prefill_ffn_debug(ffn, &debug);
        pairs = debug.total_pairs;
        waves = debug.waves;
        check(mirage_v41_prefill_ffn_finish(ffn, nullptr, x.data, stream), "finish");  // branch into scratch
        check(cudaStreamSynchronize(stream), "sync");
        const auto t3 = std::chrono::steady_clock::now();
        // restore x rows for the next repetition (branch overwrote them)
        fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(rows) * kHidden + 255) / 256), 256, 0, stream>>>(
            x.as<std::uint16_t>(), rows, 99, 0);
        if (rep == 0) continue;  // warm-up
        t_route.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        t_experts.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        t_finish.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        t_total.push_back(std::chrono::duration<double, std::milli>(t3 - t0).count());
      }
      auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      const double route_ms = median(t_route), experts_ms = median(t_experts), finish_ms = median(t_finish),
                   total_ms = median(t_total);
      const double routed_flop = static_cast<double>(pairs) * 3.0 * 2.0 * kHidden * kInter;
      const double shared_flop = static_cast<double>(rows) * 3.0 * 2.0 * kHidden * kInter;
      std::printf("  M=%5d %s: pairs %6d waves %2d | route %7.3f ms | experts %8.3f ms (%.1f TFLOPS, %.1f GB/s "
                  "weights) | shared+finish %.3f ms | total %8.3f ms = %.3f us/row-layer (%.1f TFLOPS all GEMMs)\n",
                  rows, router_driven ? "Router routes " : "uniform routes", pairs, waves, route_ms, experts_ms,
                  routed_flop / experts_ms / 1e9, 192.0 * kBlockBytes / experts_ms / 1e6, finish_ms, total_ms,
                  total_ms * 1e3 / rows, (routed_flop + shared_flop) / total_ms / 1e9);
      mirage_v41_prefill_ffn_destroy(ffn);
    }
  }
  if (host_blocks != nullptr) cudaFreeHost(host_blocks);
}

// ------------------------------------------------------------------ small-span bench
// One layer's FFN side of a w-row span on each owner, as the verify / tiny-turn
// path runs it (route_async + host poll, Experts ascending, partial, finish),
// against the decode path for the same rows run one row at a time (Router:
// cuBLAS n = 1 + top-6 cubin; routed: owner-subset tokens = 1 on the FP4
// twin; shared: the Resident node on the FP8 twin). Times are CUDA event spans
// (the prefill spans include the host's launch latency between its calls, the
// decode spans are enqueued back to back with no graph / PDL, so both are what
// these launches cost outside a graph). Each iteration routes different rows
// (different Experts); medians over 23 iterations after one warm-up. Blocks:
// the Model's 192 device blocks (Expert id -> block id % 192).
void small_bench(const Admitted& k, const Model& model, cudaStream_t stream, const std::vector<int>& widths) {
  constexpr int kIters = 24;
  const int max_w = *std::max_element(widths.begin(), widths.end());
  if (max_w < 1 || max_w > MIRAGE_V41_PREFILL_SPAN_ROWS) throw std::runtime_error("small bench: widths 1..8");
  const int xrows = kIters * max_w;
  Buffer x(static_cast<std::size_t>(xrows) * kHidden * 2), branch(x.bytes);
  fill_x<<<static_cast<unsigned>((static_cast<std::size_t>(xrows) * kHidden + 255) / 256), 256>>>(
      x.as<std::uint16_t>(), xrows, 0x5eed, 0);
  check(cudaDeviceSynchronize(), "small bench x");
  const int wave_pairs = 1024;
  const std::size_t bytes = mirage_v41_prefill_ffn_workspace_bytes(max_w, wave_pairs);
  Buffer workspace(bytes);
  DecodeRouter router(stream);
  DecodeRouted routed(stream);
  DecodeShared shared(stream);
  const std::size_t w8 = static_cast<std::size_t>(max_w);
  Buffer logits(w8 * kExperts * 4), scores(logits.bytes), selection(logits.bytes), ids(w8 * 24), rw(w8 * 24),
      rw32(w8 * 32), partial(w8 * kHidden * 4), shared_out(w8 * kHidden * 2);
  std::array<cudaEvent_t, 8> ev{};
  for (auto& e : ev) check(cudaEventCreate(&e), "event");
  auto span = [&](int a, int b) {
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, ev[static_cast<std::size_t>(a)], ev[static_cast<std::size_t>(b)]), "elapsed");
    return static_cast<double>(ms);
  };
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  std::printf("SMALL BENCH: one layer's FFN side per owner, GPU event ms (median of %d)\n", kIters - 1);
  std::printf("  %2s %5s | %-41s | %-12s | %-37s | %s\n", "w", "owner", "prefill: route  experts  shared+fin  total",
              "grouped path", "decode x w rows: router routed shared", "experts/row  prefill-decode");
  for (const int w : widths) {
    for (int owner = 0; owner < 2; ++owner) {
      MirageV41PrefillFfn* ffn{};
      check(mirage_v41_prefill_ffn_create(max_w, wave_pairs, wave_pairs, owner, workspace.data, bytes, &ffn),
            "small create");
      std::vector<double> p_route, p_experts, p_finish, p_total, g_total, d_router, d_routed, d_shared;
      double experts_sum = 0.0;
      for (int it = 0; it < kIters; ++it) {
        const MirageV41RowInterval iv{it * max_w, it * max_w + w};
        const auto* rows_x = x.as<std::uint16_t>() + static_cast<std::size_t>(iv.begin) * kHidden;
        // ---- prefill path, span mode
        check(cudaStreamSynchronize(stream), "small sync");
        check(cudaEventRecord(ev[0], stream), "event");
        check(mirage_v41_prefill_ffn_route_async(ffn, &model.weights, x.data, &iv, 1, stream), "small route");
        std::vector<std::uint32_t> counts(kOwned, 0U);
        for (int ready = 0; !ready;)
          check(mirage_v41_prefill_ffn_route_poll(ffn, counts.data(), nullptr, &ready), "small poll");
        check(cudaEventRecord(ev[1], stream), "event");
        int experts = 0;
        for (int local = 0; local < kOwned; ++local) {
          if (counts[static_cast<std::size_t>(local)] == 0) continue;
          const int id = owner * kOwned + local;
          check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), model.block(id), stream),
                "small expert");
          ++experts;
        }
        float* y{};
        std::size_t count = 0;
        check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "small partial");
        check(cudaEventRecord(ev[2], stream), "event");
        check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "small finish");
        check(cudaEventRecord(ev[3], stream), "event");
        check(cudaStreamSynchronize(stream), "small prefill");
        // ---- the same layer on the grouped path (small path off)
        check(mirage_v41_prefill_ffn_small_path(ffn, 0), "small off");
        check(cudaEventRecord(ev[0], stream), "event");
        check(mirage_v41_prefill_ffn_route_async(ffn, &model.weights, x.data, &iv, 1, stream), "grouped route");
        for (int ready = 0; !ready;)
          check(mirage_v41_prefill_ffn_route_poll(ffn, counts.data(), nullptr, &ready), "grouped poll");
        for (int local = 0; local < kOwned; ++local) {
          if (counts[static_cast<std::size_t>(local)] == 0) continue;
          const int id = owner * kOwned + local;
          check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), model.block(id), stream),
                "grouped expert");
        }
        check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "grouped partial");
        check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "grouped finish");
        check(cudaEventRecord(ev[5], stream), "event");
        check(cudaStreamSynchronize(stream), "grouped prefill");
        const double grouped_ms = span(0, 5);
        check(mirage_v41_prefill_ffn_small_path(ffn, 1), "small on");
        // ---- decode path, row by row
        check(cudaEventRecord(ev[4], stream), "event");
        router.run(k, rows_x, model.router_weight.data, model.router_bias.as<float>(), w, logits.as<float>(),
                   scores.as<float>(), selection.as<float>(), ids.as<int>(), rw.as<float>());
        check(cudaEventRecord(ev[5], stream), "event");
        check(cudaStreamSynchronize(stream), "small router");  // the routed launches need the ids on the host
        const auto host_ids = download<int>(ids.data, w8 * kTopK);
        const auto host_rw = download<float>(rw.data, w8 * kTopK);
        std::vector<float> padded(w8 * 8, 0.0F);
        for (int r = 0; r < w; ++r)
          for (int slot = 0; slot < kTopK; ++slot)
            padded[static_cast<std::size_t>(r) * 8 + static_cast<std::size_t>(slot)] =
                host_rw[static_cast<std::size_t>(r) * kTopK + static_cast<std::size_t>(slot)];
        upload(rw32.data, padded);
        check(cudaEventRecord(ev[6], stream), "event");
        for (int r = 0; r < w; ++r)
          routed.run(owner, host_ids.data() + static_cast<std::size_t>(r) * kTopK,
                     rows_x + static_cast<std::size_t>(r) * kHidden, rw32.as<float>() + static_cast<std::size_t>(r) * 8,
                     model.blocks, partial.as<float>() + static_cast<std::size_t>(r) * kHidden);
        check(cudaEventRecord(ev[7], stream), "event");
        check(cudaStreamSynchronize(stream), "small routed");
        const double routed_ms = span(6, 7);
        check(cudaEventRecord(ev[6], stream), "event");
        for (int r = 0; r < w; ++r)
          shared.run(rows_x + static_cast<std::size_t>(r) * kHidden,
                     shared_out.as<std::uint16_t>() + static_cast<std::size_t>(r) * kHidden, model.shared_operands);
        check(cudaEventRecord(ev[7], stream), "event");
        check(cudaStreamSynchronize(stream), "small shared");
        if (it == 0) continue;  // warm-up
        p_route.push_back(span(0, 1));
        p_experts.push_back(span(1, 2));
        p_finish.push_back(span(2, 3));
        p_total.push_back(span(0, 3));
        g_total.push_back(grouped_ms);
        d_router.push_back(span(4, 5));
        d_routed.push_back(routed_ms);
        d_shared.push_back(span(6, 7));
        experts_sum += experts;
      }
      mirage_v41_prefill_ffn_destroy(ffn);
      const double decode = median(d_router) + median(d_routed) + median(d_shared);
      std::printf("  %2d %5d | %6.3f %8.3f %10.3f %7.3f   | %7.3f      | %6.3f %6.3f %6.3f   = %6.3f | %5.2f       "
                  "%+7.3f ms\n",
                  w, owner, median(p_route), median(p_experts), median(p_finish), median(p_total), median(g_total),
                  median(d_router), median(d_routed), median(d_shared), decode, experts_sum / (kIters - 1),
                  median(p_total) - decode);
    }
  }
  for (auto& e : ev) cudaEventDestroy(e);
}

}  // namespace

int main(int argc, char** argv) {
  int rounds = 1, rows = 2048, wave_pairs = 4096, tile_rows = 0;
  bool do_bench = false, bench_only = false, mapped = false, arrival_only = false, small_only = false;
  std::vector<int> widths{1, 2, 4, 5, 8};
  std::vector<int> sizes{2048, 8192, 32768};
  bool explicit_sizes = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--rounds=", 0) == 0) rounds = std::atoi(arg.c_str() + 9);
    else if (arg.rfind("--rows=", 0) == 0) rows = std::atoi(arg.c_str() + 7);
    else if (arg.rfind("--wave-pairs=", 0) == 0) wave_pairs = std::atoi(arg.c_str() + 13);
    else if (arg.rfind("--tile=", 0) == 0) tile_rows = std::atoi(arg.c_str() + 7);
    else if (arg == "--bench") do_bench = true;
    else if (arg == "--bench-only") do_bench = bench_only = true;
    else if (arg == "--mapped") mapped = true;
    else if (arg == "--arrival-only") arrival_only = true;
    else if (arg == "--joint-components") joint_finite_gate=true;
    else if (arg.rfind("--small-bench", 0) == 0) {
      small_only = true;
      if (arg.size() > 14 && arg[13] == '=') {
        widths.clear();
        for (const char* p = arg.c_str() + 14; *p != '\0';) {
          widths.push_back(std::atoi(p));
          while (*p != '\0' && *p != ',') ++p;
          if (*p == ',') ++p;
        }
      }
    }
    else if (arg.rfind("--sizes=", 0) == 0) {
      explicit_sizes = true;
      sizes.clear();
      for (const char* p = arg.c_str() + 8; *p != '\0';) {
        sizes.push_back(std::atoi(p));
        while (*p != '\0' && *p != ',') ++p;
        if (*p == ',') ++p;
      }
    } else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  try {
    check(cudaSetDevice(0), "device");
    check(cudaFree(nullptr), "context");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Admitted kernels;
    Model model(0x6a11, joint_finite_gate);
    int failures = 0;
    if(joint_finite_gate) {
      joint_comparator_control();
      std::printf("joint_model_fixture routed_ue8m0=114..118 shared_ue8m0=108..112 router_abs_lt=0.0078125\n");
      DecodeRouter router(stream);DecodeRouted routed(stream);DecodeShared shared(stream);Totals totals;
      for(int width:{1,2,3,4,8}) {
        router_rows_gate(kernels,model,router,stream,width,0x91+width,totals.logits);
        for(bool hot:{false,true})
          layer_round(kernels,model,router,routed,shared,stream,width,0x900+width+97*hot,
                      hot,1024,0,totals,hot);
      }
      totals.print();failures=totals.mismatches()!=0;
      std::printf("joint_ffn_components=%s widths=1,2,3,4,8 raw_bits=1 finite=1 distinct_inputs=1\n",failures?"FAIL":"PASS");
    } else if (small_only) {
      small_bench(kernels, model, stream, widths);
    } else if (arrival_only) {
      Totals totals;
      const auto start = std::chrono::steady_clock::now();
      arrival_gate(model, stream, rows, 0x5a5, totals);
      predict_gate(model, stream, rows, 0x7e1, totals.predict);
      span_gate(model, stream, 0x5b1, totals.span);
      skip_gate(model, stream, 0x5c3, totals.skip);
      small_gate(model, stream, 0x5d7, totals.small);
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("ARRIVAL GATE, %.1f s:\n", seconds);
      totals.print();
      failures = totals.mismatches() != 0;
      std::printf("%s\n", failures ? "FAIL" : "PASS");
    } else if (!bench_only) {
      DecodeRouter router(stream);
      DecodeRouted routed(stream);
      DecodeShared shared(stream);
      Totals totals;
      const auto start = std::chrono::steady_clock::now();
      swiglu_gate(kernels, stream, totals.weighted, totals.plain);
      act_quant_gate(kernels, stream, 1024, 0x77, totals.act);
      router_rows_gate(kernels, model, router, stream, 1024, 0x91, totals.logits);
      arrival_gate(model, stream, rows, 0x5a5, totals);
      predict_gate(model, stream, rows, 0x7e1, totals.predict);
      span_gate(model, stream, 0x5b1, totals.span);
      skip_gate(model, stream, 0x5c3, totals.skip);
      small_gate(model, stream, 0x5d7, totals.small);
      // Small layers (rows kernels, folded planning, one stream) against the
      // decode twins row by row (owner 1 polls its routing up to 8 rows); hot
      // routes put one Expert in every row (MMA rows 0..w-1, 8..15 from w = 9).
      for (const int w : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16}) {
        layer_round(kernels, model, router, routed, shared, stream, w, 0x900 + static_cast<std::uint64_t>(w), true,
                    1024, 0, totals);
        layer_round(kernels, model, router, routed, shared, stream, w, 0x980 + static_cast<std::uint64_t>(w), false,
                    1024, 0, totals);
      }
      for (const int w : {4, 8, 9, 16})
        layer_round(kernels, model, router, routed, shared, stream, w, 0xa00 + static_cast<std::uint64_t>(w), true,
                    1024, 0, totals, true);
      const std::vector<int> gate_sizes = explicit_sizes ? sizes : std::vector<int>{rows};
      for (const int gate_rows : gate_sizes) {
        if (explicit_sizes && (gate_rows < 1 || rounds < 1)) throw std::runtime_error("positive gate sizes and rounds required");
        for (int round = 0; round < rounds; ++round) {
          const std::uint64_t seed = 0x100 + static_cast<std::uint64_t>(round) * 17;
          if (round > 0) model.fill(0x6a11 + static_cast<std::uint64_t>(round));
          // Small waves split Experts across waves; big waves hold the layer.
          // Odd rounds: small waves (Experts split across waves) and 128-row tiles.
          layer_round(kernels, model, router, routed, shared, stream, gate_rows, seed, true, round % 2 ? 1024 : wave_pairs,
                      round % 2 ? 128 : 0, totals);
          const int subset_rows = explicit_sizes ? std::max(1, gate_rows / 2) : gate_rows / 2;
          int subset_wave_pairs = round % 2 ? wave_pairs : 6 * gate_rows;
          if (explicit_sizes) subset_wave_pairs = std::max(1024, subset_wave_pairs);
          layer_round(kernels, model, router, routed, shared, stream, subset_rows, seed + 7, false,
                      subset_wave_pairs, round % 2 ? 0 : 128, totals);
        }
        if (explicit_sizes)
          std::printf("native_prefill_coverage rows=%d rounds=%d ordered_arrival=1 subset=1 mismatches=%zu\n",
                      gate_rows, rounds, static_cast<std::size_t>(totals.mismatches()));
      }
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("GATE %d round(s), %.1f s:\n", rounds, seconds);
      totals.print();
      failures = totals.mismatches() != 0;
      std::printf("%s\n", failures ? "FAIL" : "PASS");
    }
    if (do_bench) bench(model, stream, mapped, wave_pairs >= 1024 ? std::max(wave_pairs, 16384) : 16384, sizes, tile_rows);
    check(cudaStreamDestroy(stream), "stream");
    return failures;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ERROR: %s\n", error.what());
    return 1;
  }
}

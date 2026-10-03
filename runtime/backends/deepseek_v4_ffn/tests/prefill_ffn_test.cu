// Bit-exact gate of the M-row (prefill) FFN side (src/prefill_ffn.cu) under
// contract R: every row must equal the frozen M = 1 decode FFN of its token.
//   routed twin vs the frozen B12X 0.15.3 W4A16 M = 1 fused MoE + Top-K sum AOT
//               (MIRAGE_V4_B12X_AOT_DIR), launched per token exactly as
//               launch_tp_shard does: fc1, activated, fc2 and the sum of every
//               pair / token, two random packed shards, uniform and skewed
//               routing (groups of 1 .. 512 pairs), realistic and edge values;
//   shared half vs the admitted act_quant / fp8_gemm / glue SwiGLU cubins at
//               M = 1 for both ranks, both operand layouts;
//   Router      vs the decode's cuBLAS SGEMM at M = 1, learned_route and
//               hash_route row by row; checked_routes rows vs checked_routes;
//   seams       the Plugins' chunked-prefill row entries (router / routed /
//               shared / combine rows) vs the one-token decode node per row;
//   entry       mirage_deepseek_v4_prefill_ffn per rank vs the per-token decode
//               chain (Router, B12X, shared cubins, ffn_add_shared_bf16), and
//               rows of an M-row call vs the same tokens called at M = 1.
//
//   prefill_ffn_test              the gate (CTest)
//   prefill_ffn_test --rounds=N   N random rounds (default 1)
//   prefill_ffn_test --bench=M,.. per-stage timings of one rank and layer
#include "../src/learned_route.cuh"
#include "../src/prefill_ffn.cuh"
#include "../src/prefill_ffn.hpp"

#include "deepseek_v4_glue.hpp"
#include "deepseek_v4_quant_hidden.hpp"
#include "deepseek_v4_shared_down_tp2.hpp"
#include "deepseek_v4_shared_quant_swiglu_tp2.hpp"
#include "deepseek_v4_shared_up.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "deepseek_v4_w4a16_m1_e256_i1024_fused.h"
#include "deepseek_v4_w4a16_m1_e256_i1024_sum.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Decode-path glue of the serving Plugin (b12x_glue.cu, graph_glue.cu).
extern "C" {
cudaError_t mirage_deepseek_v4_launch_checked_routes(const void* ids, const void* weights,
                                                     void* safe_ids, void* safe_weights,
                                                     void* status, cudaStream_t stream);
cudaError_t mirage_deepseek_v4_ffn_add_shared_bf16(const void* routed, const void* shared,
                                                   void* output, cudaStream_t stream);
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(const void*, const void*, void*, const void*,
                                                const void*, int, int, int, int, int, int, int,
                                                cudaStream_t);
}

namespace {
namespace pf = mirage::backends::deepseek_v4_ffn::prefill;
namespace e = mirage::backends::deepseek_v4_ffn::embedded;
using mirage::backends::deepseek_v4_ffn::learned_route;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " (driver)");
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " (cuBLAS)");
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  Buffer() = default;
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, std::max<std::size_t>(size, 256)), "cudaMalloc");
    check(cudaMemset(data, 0, std::max<std::size_t>(size, 256)), "cudaMemset");
  }
  ~Buffer() { if (data) cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : data(other.data), bytes(other.bytes) { other.data = nullptr; }
  Buffer& operator=(Buffer&&) = delete;
  template <class T> void upload(const std::vector<T>& host, std::size_t offset = 0) {
    check(cudaMemcpy(static_cast<char*>(data) + offset, host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice), "upload");
  }
  template <class T> std::vector<T> download(std::size_t count, std::size_t offset = 0) const {
    std::vector<T> host(count);
    check(cudaMemcpy(host.data(), static_cast<const char*>(data) + offset, count * sizeof(T),
                     cudaMemcpyDeviceToHost), "download");
    return host;
  }
  template <class T> T* as(std::size_t offset = 0) const {
    return reinterpret_cast<T*>(static_cast<char*>(data) + offset);
  }
  CUdeviceptr ptr(std::size_t offset = 0) const {
    return reinterpret_cast<CUdeviceptr>(data) + offset;
  }
};

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  float normal() {
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return static_cast<float>(std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
  }
};

std::uint16_t bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fff;  // __float2bfloat16_rn NaN
  const std::uint32_t rounding = 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>((bits + rounding) >> 16);
}
float from_bf16(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
  float result;
  std::memcpy(&result, &bits, 4);
  return result;
}

// Random BF16 activations; `edge` adds zeros, huge / tiny values, Inf and NaN.
std::vector<std::uint16_t> random_bf16(Rng& rng, std::size_t count, float scale, bool edge) {
  std::vector<std::uint16_t> values(count);
  for (auto& value : values) {
    float x = rng.normal() * scale;
    const auto pick = rng.next() % 1024;
    if (pick == 0) x = 0.0F;
    else if (pick == 1) x = -0.0F;
    else if (pick == 2) x *= 64.0F;
    else if (edge && pick == 3) x *= 1.0e-38F;
    else if (edge && pick == 4) x *= 1.0e30F;
    else if (edge && pick == 5 && rng.next() % 64 == 0)
      x = rng.next() % 2 ? std::numeric_limits<float>::infinity()
                         : std::numeric_limits<float>::quiet_NaN();
    value = bf16(x);
  }
  return values;
}

__global__ void fill_random(std::uint32_t* data, std::size_t words, std::uint32_t seed,
                            std::uint32_t mask, std::uint32_t add) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < words;
       i += std::size_t(gridDim.x) * blockDim.x) {
    std::uint32_t z = static_cast<std::uint32_t>(i) * 0x9E3779B9U + seed;
    z ^= static_cast<std::uint32_t>(i >> 32) * 0x7FEB352DU;
    z ^= z >> 16; z *= 0x85EBCA6BU; z ^= z >> 13; z *= 0xC2B2AE35U; z ^= z >> 16;
    data[i] = (z & mask) + add;
  }
}
void fill(Buffer& buffer, std::uint32_t seed, std::uint32_t mask = 0xffffffffU,
          std::uint32_t add = 0) {
  fill_random<<<2048, 256>>>(buffer.as<std::uint32_t>(), buffer.bytes / 4, seed, mask, add);
  check(cudaGetLastError(), "fill");
}
// Replaces about 1/512 of the bytes with E8M0 edge codes (2^-127 .. NaN).
__global__ void edge_bytes(std::uint8_t* data, std::size_t count, std::uint32_t seed) {
  constexpr std::uint8_t edge[]{0, 1, 2, 64, 100, 127, 140, 200, 247, 248, 254, 255};
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x) {
    std::uint32_t z = static_cast<std::uint32_t>(i) * 0x9E3779B9U + seed;
    z ^= z >> 15; z *= 0x2C1B3C6DU; z ^= z >> 12; z *= 0x297A2D39U; z ^= z >> 15;
    if ((z & 511U) == 0) data[i] = edge[(z >> 9) % 12];
  }
}

struct Tally {
  std::string name;
  std::size_t cases{}, failed{}, values{}, mismatched{};
  void add(std::size_t count, std::size_t bad) {
    ++cases;
    values += count;
    mismatched += bad;
    failed += bad != 0;
  }
  void print() const {
    std::printf("%-46s cases=%zu failed_cases=%zu values=%zu mismatched=%zu\n", name.c_str(),
                cases, failed, values, mismatched);
  }
};
template <class T>
std::size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
  std::size_t bad = 0;
  for (std::size_t i = 0; i < a.size(); ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return bad;
}
std::size_t differ_u16(const Buffer& a, const Buffer& b, std::size_t count) {
  return differ(a.download<std::uint16_t>(count), b.download<std::uint16_t>(count));
}

// ---------------------------------------------------------------------------
// The frozen decode artifacts.

// B12X W4A16 M = 1 fused MoE + Top-K sum, driven per token exactly as
// launch_tp_shard does (routes / block experts / route count all = the IDs);
// fc1 and fc2 get separate buffers so both can be compared.
struct B12x {
  mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_t fused{};
  mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_t sum{};
  Buffer fc1_scratch{196'608 * 4}, fc2_scratch{393'216 * 4}, locks{194 * 4};
  B12x() {
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Load(&fused);
    mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Load(&sum);
  }
  ~B12x() {
    mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_Kernel_Module_Unload(&sum);
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Kernel_Module_Unload(&fused);
  }
  B12x(const B12x&) = delete;
  B12x& operator=(const B12x&) = delete;
  void run(const pf::PackedShard& shard, const void* x, const void* ids, const void* weights,
           void* fc1, void* activated, void* fc2, void* out, cudaStream_t stream) {
    auto* id = const_cast<void*>(ids);
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_i32_flat_t w13{
        const_cast<std::uint32_t*>(shard.w13)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_i32_flat_t w2{
        const_cast<std::uint32_t*>(shard.w2)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_bf16_flat_t fc1_arg{fc1};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_activated_bf16_flat_t act_arg{activated};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_bf16_flat_t fc2_arg{fc2};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_scales_i32_flat_t w13_scale{
        const_cast<std::uint8_t*>(shard.w13_scale)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_scales_i32_flat_t w2_scale{
        const_cast<std::uint8_t*>(shard.w2_scale)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w13_global_scale_t w13_global{
        const_cast<float*>(shard.w13_global)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_w2_global_scale_t w2_global{
        const_cast<float*>(shard.w2_global)};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_indices_t routes{id};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_block_expert_ids_t block_experts{id};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_packed_route_count_t route_count{id};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc1_c_tmp_f32_flat_t s1{fc1_scratch.data};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_fc2_c_tmp_f32_flat_t s2{fc2_scratch.data};
    mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_Tensor_locks_i32_flat_t lock{locks.data};
    if (cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_fused_wrapper(
            &fused, const_cast<void*>(x), &w13, &w2, &fc1_arg, &act_arg, &fc2_arg, &w13_scale,
            &w2_scale, &w13_global, &w2_global, &routes, &block_experts, &route_count,
            const_cast<void*>(weights), &s1, &s2, &lock, 1, 144, stream) != 0 ||
        cute_dsl_mirage_deepseek_v4_w4a16_m1_e256_i1024_sum_wrapper(&sum, fc2, out, 1, stream) != 0)
      throw std::runtime_error("B12X launch failed");
  }
};

struct Module {
  CUmodule module{};
  CUfunction function{};
  int shared{};
  Module(const void* image, const char* symbol, int shared_bytes) : shared(shared_bytes) {
    check(cuModuleLoadData(&module, image), "cuModuleLoadData");
    check(cuModuleGetFunction(&function, module, symbol), "cuModuleGetFunction");
    if (shared_bytes > 0)
      check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                               shared_bytes), "cuFuncSetAttribute");
  }
  ~Module() { if (module) cuModuleUnload(module); }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
};

// The admitted cubins of the decode's TP2 shared FFN, launched at M = 1 as
// shared_plugin.cpp launches them.
struct SharedAot {
  Module quant_hidden{e::quant_hidden_cubin, "act_quant_kernel__kernel", 8192};
  Module quant_tp2{e::shared_quant_swiglu_tp2_cubin, "act_quant_kernel__kernel", 8192};
  Module up{e::shared_up_cubin, "fp8_gemm_kernel__kernel", 20608};
  Module down_tp2{e::shared_down_tp2_cubin, "fp8_gemm_kernel__kernel", 20608};
  CUmodule glue{};
  CUfunction swiglu{};
  SharedAot() {
    check(cuModuleLoadData(&glue, e::glue_cubin), "glue");
    check(cuModuleGetFunction(&swiglu, glue, "deepseek_v4_swiglu"), "glue swiglu");
  }
  ~SharedAot() { if (glue) cuModuleUnload(glue); }
  SharedAot(const SharedAot&) = delete;
  SharedAot& operator=(const SharedAot&) = delete;
  void quant(const Module& m, CUdeviceptr x, CUdeviceptr y, CUdeviceptr s, int n,
             CUstream stream) const {
    int rows = 1;
    void* args[]{&s, &x, &y, &rows};
    check(cuLaunchKernel(m.function, 1, static_cast<unsigned>(n / 128), 1, 128, 1, 1, m.shared,
                         stream, args, nullptr), "aot quant");
  }
  void gemm(const Module& m, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, CUdeviceptr sa,
            CUdeviceptr sb, int n, CUstream stream) const {
    int rows = 1;
    void* args[]{&a, &b, &c, &sa, &sb, &rows};
    check(cuLaunchKernel(m.function, static_cast<unsigned>(n / 128), 1, 1, 128, 1, 1, m.shared,
                         stream, args, nullptr), "aot gemm");
  }
  // One token of launch_shared's TP2 branch (separate w1 / w3 planes).
  void token(CUdeviceptr x, CUdeviceptr w1, CUdeviceptr s1, CUdeviceptr w3, CUdeviceptr s3,
             CUdeviceptr w2, CUdeviceptr s2, CUdeviceptr xq, CUdeviceptr xs, CUdeviceptr gate,
             CUdeviceptr up, CUdeviceptr act, CUdeviceptr aq, CUdeviceptr as, CUdeviceptr out,
             CUstream stream) const {
    quant(quant_hidden, x, xq, xs, 4096, stream);
    gemm(this->up, xq, w1, gate, xs, s1, 1024, stream);
    gemm(this->up, xq, w3, up, xs, s3, 1024, stream);
    void* args[]{&gate, &up, &act};
    check(cuLaunchKernel(swiglu, 4, 1, 1, 256, 1, 1, 0, stream, args, nullptr), "aot swiglu");
    quant(quant_tp2, act, aq, as, 1024, stream);
    gemm(down_tp2, aq, w2, out, as, s2, 4096, stream);
  }
};

// router_plugin.cu hash_route (valid inputs) on its sqrtsoftplus scores.
__global__ void reference_hash_route(const float* logits, const std::int64_t* table,
                                     const std::int64_t* token, std::int32_t* ids,
                                     float* weights) {
  if (threadIdx.x != 0) return;
  const auto t = token[0];
  std::int64_t row[6];
  for (int i = 0; i < 6; ++i) row[i] = table[t * 6 + i];
  float selected[6];
  for (int i = 0; i < 6; ++i) {
    const float x = logits[row[i]];
    selected[i] = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
  }
  for (int i = 0; i < 6; ++i) ids[i] = static_cast<std::int32_t>(row[i]);
  const float sum = ((selected[0] + selected[4]) + selected[2]) +
                    ((selected[1] + selected[5]) + selected[3]);
  for (int i = 0; i < 6; ++i) weights[i] = selected[i] / sum * 1.5F;
}
// router_plugin.cu input_fp32.
__global__ void widen_row(const __nv_bfloat16* input, float* output) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < 4096) output[i] = __bfloat162float(input[i]);
}

// The decode Router's SGEMM (router_plugin.cu: PEDANTIC math, 4 MiB workspace).
struct Blas {
  cublasHandle_t handle{};
  Buffer workspace{4u << 20};
  explicit Blas(cudaStream_t stream) {
    check(cublasCreate(&handle), "cublasCreate");
    check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "math mode");
    check(cublasSetStream(handle, stream), "cublasSetStream");
    check(cublasSetWorkspace(handle, workspace.data, workspace.bytes), "workspace");
  }
  ~Blas() { cublasDestroy(handle); }
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  void m1(const float* weight, const float* x32, float* logits) {
    constexpr float alpha = 1.0F, beta = 0.0F;
    check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, 256, 1, 4096, &alpha, weight, 4096, x32,
                      4096, &beta, logits, 256), "cublasSgemm");
  }
};

// ---------------------------------------------------------------------------
// Random operands.

// One packed TP2 shard (all 256 Experts, PackedTpLayer layout).
struct Shard {
  Buffer w13{std::size_t(256) * 256 * 4096 * 4}, w13_scale{std::size_t(256) * 128 * 2048},
      w13_global{256 * 4}, w2{std::size_t(256) * 64 * 8192 * 4},
      w2_scale{std::size_t(256) * 32 * 4096}, w2_global{256 * 4};
  pf::PackedShard view() const {
    return {w13.as<std::uint32_t>(), w13_scale.as<std::uint8_t>(), w13_global.as<float>(),
            w2.as<std::uint32_t>(),  w2_scale.as<std::uint8_t>(),  w2_global.as<float>()};
  }
  MirageV4RoutedShardV1 c_view() const {
    return {w13.data, w13_scale.data, w13_global.as<float>(),
            w2.data,  w2_scale.data,  w2_global.as<float>()};
  }
  // Random FP4 codes, E8M0 bytes 117..124 (2^-10 .. 2^-3; real V4 sits near
  // 2^-8), global scales 2^-3 .. 2^3 (a quarter exactly 1); `edge` adds the
  // E8M0 edge codes and zero / tiny / huge global scales.
  void randomize(Rng& rng, bool edge) {
    const auto seed = static_cast<std::uint32_t>(rng.next());
    fill(w13, seed);
    fill(w2, seed + 1);
    fill(w13_scale, seed + 2, 0x07070707U, 0x75757575U);
    fill(w2_scale, seed + 3, 0x07070707U, 0x75757575U);
    if (edge) {
      edge_bytes<<<1024, 256>>>(w13_scale.as<std::uint8_t>(), w13_scale.bytes, seed + 4);
      edge_bytes<<<1024, 256>>>(w2_scale.as<std::uint8_t>(), w2_scale.bytes, seed + 5);
      check(cudaGetLastError(), "edge bytes");
    }
    for (auto* global : {&w13_global, &w2_global}) {
      std::vector<float> g(256);
      for (auto& v : g) {
        const auto pick = rng.next() % 16;
        v = pick < 4 ? 1.0F
                     : std::ldexp(static_cast<float>(1.0 + rng.uniform()),
                                  static_cast<int>(rng.next() % 7) - 3);
        if (edge && pick == 4) v = 0.0F;
        if (edge && pick == 5) v = 1.0e-30F;
        if (edge && pick == 6) v = 1.0e30F;
      }
      global->upload(g);
    }
    check(cudaDeviceSynchronize(), "shard fill");
  }
};

// Six distinct Experts per token. uniform: any Expert; skewed: from a hot set
// of 12; single: every token routes to the same six Experts in the same slot
// order (six groups of M pairs each).
enum class Routing { uniform, skewed, single };
struct Routes {
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
};
Routes random_routes(Rng& rng, int rows, Routing mode, bool edge) {
  Routes r;
  r.ids.resize(std::size_t(rows) * 6);
  r.weights.resize(std::size_t(rows) * 6);
  std::vector<int> hot(256);
  std::iota(hot.begin(), hot.end(), 0);
  for (int i = 0; i < 256; ++i) std::swap(hot[i], hot[i + rng.next() % (256 - i)]);
  for (int t = 0; t < rows; ++t) {
    std::vector<int> pool(hot.begin(), hot.begin() + (mode == Routing::uniform ? 256 : 12));
    const int n = static_cast<int>(pool.size());
    for (int s = 0; s < 6; ++s) {
      if (mode != Routing::single) std::swap(pool[s], pool[s + rng.next() % (n - s)]);
      r.ids[std::size_t(t) * 6 + s] = pool[s];
      float w = static_cast<float>(rng.uniform() * 1.5);
      if (edge) {
        const auto pick = rng.next() % 64;
        if (pick == 0) w = 0.0F;
        else if (pick == 1) w = 1.0e-42F;
        else if (pick == 2) w = 1.0e30F;
        else if (pick == 3) w = -0.75F;
      }
      r.weights[std::size_t(t) * 6 + s] = w;
    }
  }
  return r;
}

// Twin stage buffers for M tokens (fc1 and fc2 apart, unlike the entries).
struct TwinRun {
  int rows;
  Buffer counts, cursors, sorted, tiles, tile_count, fc1, act, fc2, sum;
  explicit TwinRun(int m)
      : rows(m), counts(pf::route_groups * 4), cursors(pf::route_groups * 4),
        sorted(std::size_t(m) * 24), tiles(std::size_t(pf::max_twin_tiles(m)) * 16),
        tile_count(4), fc1(std::size_t(m) * 6 * 2048 * 2), act(std::size_t(m) * 6 * 1024 * 2),
        fc2(std::size_t(m) * 6 * 4096 * 2), sum(std::size_t(m) * 4096 * 2) {}
  pf::RoutedGroups groups() const {
    return {counts.as<std::int32_t>(), cursors.as<std::int32_t>(), sorted.as<std::int32_t>(),
            tiles.as<std::int32_t>(), tile_count.as<std::int32_t>()};
  }
  void run(const pf::PackedShard& shard, const void* x, const std::int32_t* ids,
           const float* weights, cudaStream_t stream) {
    check(pf::group_routes(ids, rows, groups(), stream), "group_routes");
    check(pf::routed_fc1(shard, groups(), static_cast<const __nv_bfloat16*>(x), rows,
                         fc1.as<__nv_bfloat16>(), stream), "routed_fc1");
    check(pf::routed_activation(fc1.as<__nv_bfloat16>(), rows, act.as<__nv_bfloat16>(), stream),
          "routed_activation");
    check(pf::routed_fc2(shard, groups(), act.as<__nv_bfloat16>(), weights, rows,
                         fc2.as<__nv_bfloat16>(), stream), "routed_fc2");
    check(pf::routed_sum(fc2.as<__nv_bfloat16>(), nullptr, rows, sum.data, false, stream),
          "routed_sum");
  }
};

// The FFN workspace of the C entries for M rows.
struct FfnWorkspace {
  Buffer buffer;
  explicit FfnWorkspace(int rows) : buffer(mirage_deepseek_v4_prefill_ffn_workspace(rows)) {}
};

// ---------------------------------------------------------------------------
// Gate 1: routed twin vs the frozen B12X M = 1 instance, token by token.

struct RoutedTallies {
  Tally fc1{"routed fc1 vs B12X M=1 (per pair)"};
  Tally act{"routed SwiGLU vs B12X M=1 (per pair)"};
  Tally fc2{"routed fc2 vs B12X M=1 (per pair)"};
  Tally sum{"routed Top-K sum vs B12X M=1 (per token)"};
  Tally rows{"routed rows of M vs the same tokens at M=16"};
  Tally seam{"routed_rows seam (BF16/FP32) vs launch_tp_shard"};
};

void gate_routed(Rng& rng, B12x& b12x, Shard& shard, bool edge, RoutedTallies& tally,
                 cudaStream_t stream) {
  struct Case { int rows; Routing routing; float scale; };
  const Case cases[]{{1, Routing::uniform, 1.0F},   {5, Routing::uniform, 2.0F},
                     {64, Routing::skewed, 1.0F},   {257, Routing::uniform, 0.5F},
                     {200, Routing::single, 1.0F},  {512, Routing::skewed, 4.0F},
                     {333, Routing::uniform, 1.0F}};
  const auto view = shard.view();
  const auto c_view = shard.c_view();
  for (const auto& c : cases) {
    const int m = c.rows;
    const auto routes = random_routes(rng, m, c.routing, edge);
    Buffer x(std::size_t(m) * 4096 * 2), ids(routes.ids.size() * 4), w(routes.weights.size() * 4);
    x.upload(random_bf16(rng, std::size_t(m) * 4096, c.scale, edge));
    ids.upload(routes.ids);
    w.upload(routes.weights);
    TwinRun twin(m);
    twin.run(view, x.data, ids.as<std::int32_t>(), w.as<float>(), stream);
    Buffer rf1(twin.fc1.bytes), ra(twin.act.bytes), rf2(twin.fc2.bytes), rs(twin.sum.bytes);
    for (int t = 0; t < m; ++t)
      b12x.run(view, x.as<char>(std::size_t(t) * 8192), ids.as<std::int32_t>() + 6 * t,
               w.as<float>() + 6 * t, rf1.as<char>(std::size_t(t) * 6 * 4096),
               ra.as<char>(std::size_t(t) * 6 * 2048), rf2.as<char>(std::size_t(t) * 6 * 8192),
               rs.as<char>(std::size_t(t) * 8192), stream);
    // The seam entry (checked routes, twin, Top-K sum) into BF16 and FP32 rows.
    FfnWorkspace work(m);
    Buffer status(16), seam16(std::size_t(m) * 8192), seam32(std::size_t(m) * 16384);
    for (const int fp32 : {0, 1})
      check(mirage_deepseek_v4_prefill_routed_rows(
                &c_view, x.data, ids.as<int>(), w.as<float>(), m, status.as<unsigned>(), nullptr,
                fp32 ? seam32.data : seam16.data, fp32, work.buffer.data, work.buffer.bytes,
                stream),
            "routed_rows");
    check(cudaStreamSynchronize(stream), "routed gate");
    const std::size_t pairs = std::size_t(m) * 6;
    tally.fc1.add(pairs * 2048, differ_u16(twin.fc1, rf1, pairs * 2048));
    tally.act.add(pairs * 1024, differ_u16(twin.act, ra, pairs * 1024));
    tally.fc2.add(pairs * 4096, differ_u16(twin.fc2, rf2, pairs * 4096));
    const auto sum = rs.download<std::uint16_t>(std::size_t(m) * 4096);
    tally.sum.add(sum.size(), differ(twin.sum.download<std::uint16_t>(sum.size()), sum));
    std::vector<float> widened(sum.size());
    for (std::size_t i = 0; i < sum.size(); ++i) widened[i] = from_bf16(sum[i]);
    tally.seam.add(sum.size() * 2 + 1,
                   differ(seam16.download<std::uint16_t>(sum.size()), sum) +
                       differ(seam32.download<float>(sum.size()), widened) +
                       (status.download<std::uint32_t>(1)[0] != 0));
    if (m >= 64) {
      // The last 16 tokens again as a 16-row launch in reverse order.
      constexpr int sub = 16;
      std::vector<std::int32_t> sub_ids(sub * 6);
      std::vector<float> sub_w(sub * 6);
      Buffer sx(sub * 8192), sids(sub * 24), sw(sub * 24);
      for (int i = 0; i < sub; ++i) {
        const int t = m - 1 - i;
        std::copy_n(&routes.ids[std::size_t(t) * 6], 6, &sub_ids[i * 6]);
        std::copy_n(&routes.weights[std::size_t(t) * 6], 6, &sub_w[i * 6]);
        check(cudaMemcpy(sx.as<char>(std::size_t(i) * 8192), x.as<char>(std::size_t(t) * 8192),
                         8192, cudaMemcpyDeviceToDevice), "copy row");
      }
      sids.upload(sub_ids);
      sw.upload(sub_w);
      TwinRun small(sub);
      small.run(view, sx.data, sids.as<std::int32_t>(), sw.as<float>(), stream);
      check(cudaStreamSynchronize(stream), "sub run");
      const auto big = twin.fc2.download<std::uint16_t>(pairs * 4096);
      const auto part = small.fc2.download<std::uint16_t>(std::size_t(sub) * 6 * 4096);
      std::size_t bad = 0;
      for (int i = 0; i < sub; ++i)
        bad += std::memcmp(&part[std::size_t(i) * 6 * 4096],
                           &big[std::size_t(m - 1 - i) * 6 * 4096], 6 * 4096 * 2) != 0;
      tally.rows.add(sub, bad);
    }
  }
}

// ---------------------------------------------------------------------------
// Gate 2: shared Expert half and combine vs the admitted kernels at M = 1.

// The TP2 shared node operands (both rank planes) in both physical layouts.
struct SharedWeights {
  Buffer w1{std::size_t(2) * 1024 * 4096}, s1{2 * 8 * 32}, w3{std::size_t(2) * 1024 * 4096},
      s3{2 * 8 * 32}, w2{std::size_t(2) * 4096 * 1024}, s2{2 * 32 * 8},
      w13{std::size_t(2) * 2048 * 4096}, s13{2 * 16 * 32};
  // FP8 bytes without the NaN codes, E8M0 scale bytes 118..125.
  explicit SharedWeights(std::uint32_t seed) {
    fill(w1, seed, 0xf7f7f7f7U);
    fill(w3, seed + 1, 0xf7f7f7f7U);
    fill(w2, seed + 2, 0xf7f7f7f7U);
    fill(s1, seed + 3, 0x07070707U, 0x76767676U);
    fill(s3, seed + 4, 0x07070707U, 0x76767676U);
    fill(s2, seed + 5, 0x07070707U, 0x76767676U);
    // w13 layout: rank-major [w1_r; w3_r], s13 [s1_r; s3_r].
    for (int r = 0; r < 2; ++r) {
      const std::size_t plane = std::size_t(1024) * 4096;
      check(cudaMemcpy(w13.as<char>(2 * r * plane), w1.as<char>(r * plane), plane,
                       cudaMemcpyDeviceToDevice), "w13");
      check(cudaMemcpy(w13.as<char>((2 * r + 1) * plane), w3.as<char>(r * plane), plane,
                       cudaMemcpyDeviceToDevice), "w13");
      check(cudaMemcpy(s13.as<char>(r * 512), s1.as<char>(r * 256), 256,
                       cudaMemcpyDeviceToDevice), "s13");
      check(cudaMemcpy(s13.as<char>(r * 512 + 256), s3.as<char>(r * 256), 256,
                       cudaMemcpyDeviceToDevice), "s13");
    }
    check(cudaDeviceSynchronize(), "shared fill");
  }
  MirageV4SharedHalfV1 half(bool w13_layout, int rank) const {
    return {w13_layout ? w13.data : w1.data, w13_layout ? s13.data : s1.data,
            w13_layout ? nullptr : w3.data,  w13_layout ? nullptr : s3.data,
            w2.data,                         s2.data,
            rank};
  }
};

// Per-token decode reference of the shared half into out[M][4096] (and the
// intermediate act_quant / gate / up / activation quant for stage checks).
struct SharedReference {
  Buffer xq, xs, gate, up, act, aq, as, out;
  explicit SharedReference(int m)
      : xq(std::size_t(m) * 4096), xs(std::size_t(m) * 32), gate(std::size_t(m) * 2048),
        up(std::size_t(m) * 2048), act(std::size_t(m) * 2048), aq(std::size_t(m) * 1024),
        as(std::size_t(m) * 8), out(std::size_t(m) * 8192) {}
  void run(const SharedAot& aot, const SharedWeights& sw, int rank, const Buffer& x, int m,
           cudaStream_t stream) {
    const auto cu = reinterpret_cast<CUstream>(stream);
    const std::size_t plane = std::size_t(1024) * 4096;
    for (int t = 0; t < m; ++t)
      aot.token(x.ptr(std::size_t(t) * 8192), sw.w1.ptr(rank * plane), sw.s1.ptr(rank * 256),
                sw.w3.ptr(rank * plane), sw.s3.ptr(rank * 256), sw.w2.ptr(rank * plane),
                sw.s2.ptr(rank * 256), xq.ptr(std::size_t(t) * 4096), xs.ptr(std::size_t(t) * 32),
                gate.ptr(std::size_t(t) * 2048), up.ptr(std::size_t(t) * 2048),
                act.ptr(std::size_t(t) * 2048), aq.ptr(std::size_t(t) * 1024),
                as.ptr(std::size_t(t) * 8), out.ptr(std::size_t(t) * 8192), cu);
  }
};

struct SharedTallies {
  Tally quant{"shared act_quant rows vs AOT M=1"};
  Tally up{"shared gate|up (both layouts) vs AOT M=1"};
  Tally act{"shared SwiGLU + act_quant vs AOT M=1"};
  Tally down{"shared down (TP half) vs AOT M=1"};
  Tally seam{"shared_rows seam (both layouts) vs launch_shared"};
  Tally combine{"combine_rows seam vs ffn_add_shared_bf16"};
};

void gate_shared(Rng& rng, const SharedAot& aot, SharedTallies& tally, cudaStream_t stream) {
  SharedWeights sw(static_cast<std::uint32_t>(rng.next()));
  const std::size_t plane = std::size_t(1024) * 4096;
  for (int m : {1, 37, 130}) {
    Buffer x(std::size_t(m) * 8192);
    x.upload(random_bf16(rng, std::size_t(m) * 4096, 1.0F, false));
    for (int rank = 0; rank < 2; ++rank) {
      SharedReference ref(m);
      ref.run(aot, sw, rank, x, m, stream);
      Buffer xq(std::size_t(m) * 4096), xs(std::size_t(m) * 32), gu(std::size_t(m) * 4096),
          gu13(std::size_t(m) * 4096), aq(std::size_t(m) * 1024), as(std::size_t(m) * 8),
          out(std::size_t(m) * 8192), seam(std::size_t(m) * 8192), seam13(std::size_t(m) * 8192);
      check(pf::act_quant_rows(x.as<__nv_bfloat16>(), m, 4096, xq.as<std::uint8_t>(),
                               xs.as<std::uint8_t>(), stream), "act_quant_rows");
      check(mirage_deepseek_v4_prefill_fp8_gemm(xq.data, sw.w1.as<char>(rank * plane), gu.data,
                                                xs.data, sw.s1.as<char>(rank * 256), m, 1024, 4096,
                                                4096, 2048, 32, 0, stream), "gate");
      check(mirage_deepseek_v4_prefill_fp8_gemm(xq.data, sw.w3.as<char>(rank * plane),
                                                gu.as<char>(2048), xs.data,
                                                sw.s3.as<char>(rank * 256), m, 1024, 4096, 4096,
                                                2048, 32, 0, stream), "up");
      check(mirage_deepseek_v4_prefill_fp8_gemm(xq.data, sw.w13.as<char>(2 * rank * plane),
                                                gu13.data, xs.data, sw.s13.as<char>(rank * 512),
                                                m, 2048, 4096, 4096, 2048, 32, 0, stream), "w13");
      check(pf::swiglu_quant_rows(gu.as<__nv_bfloat16>(), m, 1024, aq.as<std::uint8_t>(),
                                  as.as<std::uint8_t>(), stream), "swiglu_quant_rows");
      check(mirage_deepseek_v4_prefill_fp8_gemm(aq.data, sw.w2.as<char>(rank * plane), out.data,
                                                as.data, sw.s2.as<char>(rank * 256), m, 4096, 1024,
                                                1024, 4096, 8, 0, stream), "down");
      // The seam entry in both operand layouts (the w13 run reuses xq / xs as
      // the caller-provided act_quant of the rows).
      FfnWorkspace work(m);
      const auto half = sw.half(false, rank), half13 = sw.half(true, rank);
      check(mirage_deepseek_v4_prefill_shared_rows(&half, x.data, nullptr, nullptr, m, seam.data,
                                                   work.buffer.data, work.buffer.bytes, stream),
            "shared_rows");
      check(mirage_deepseek_v4_prefill_shared_rows(&half13, x.data, xq.data, xs.data, m,
                                                   seam13.data, work.buffer.data,
                                                   work.buffer.bytes, stream),
            "shared_rows w13");
      check(cudaStreamSynchronize(stream), "shared gate");
      tally.quant.add(std::size_t(m) * 4128,
                      differ(xq.download<std::uint8_t>(std::size_t(m) * 4096),
                             ref.xq.download<std::uint8_t>(std::size_t(m) * 4096)) +
                          differ(xs.download<std::uint8_t>(std::size_t(m) * 32),
                                 ref.xs.download<std::uint8_t>(std::size_t(m) * 32)));
      // Reference gate / up rows are [M][1024] each; the twin's [M][gate | up].
      const auto g = ref.gate.download<std::uint16_t>(std::size_t(m) * 1024);
      const auto u = ref.up.download<std::uint16_t>(std::size_t(m) * 1024);
      std::vector<std::uint16_t> expected(std::size_t(m) * 2048);
      for (int t = 0; t < m; ++t) {
        std::copy_n(&g[std::size_t(t) * 1024], 1024, &expected[std::size_t(t) * 2048]);
        std::copy_n(&u[std::size_t(t) * 1024], 1024, &expected[std::size_t(t) * 2048 + 1024]);
      }
      tally.up.add(expected.size() * 2,
                   differ(gu.download<std::uint16_t>(expected.size()), expected) +
                       differ(gu13.download<std::uint16_t>(expected.size()), expected));
      tally.act.add(std::size_t(m) * 1032,
                    differ(aq.download<std::uint8_t>(std::size_t(m) * 1024),
                           ref.aq.download<std::uint8_t>(std::size_t(m) * 1024)) +
                        differ(as.download<std::uint8_t>(std::size_t(m) * 8),
                               ref.as.download<std::uint8_t>(std::size_t(m) * 8)));
      tally.down.add(std::size_t(m) * 4096, differ_u16(out, ref.out, std::size_t(m) * 4096));
      tally.seam.add(std::size_t(m) * 8192, differ_u16(seam, ref.out, std::size_t(m) * 4096) +
                                                differ_u16(seam13, ref.out, std::size_t(m) * 4096));
    }
    // combine_rows vs ffn_add_shared_bf16 per row (random routed / shared rows,
    // including zeros, huge values and NaN / Inf).
    Buffer routed(std::size_t(m) * 8192), shared(std::size_t(m) * 8192),
        mixed(std::size_t(m) * 8192), reference(std::size_t(m) * 8192);
    routed.upload(random_bf16(rng, std::size_t(m) * 4096, 3.0F, true));
    shared.upload(random_bf16(rng, std::size_t(m) * 4096, 1.0F, true));
    check(mirage_deepseek_v4_prefill_combine_rows(routed.data, shared.data, m, mixed.data, stream),
          "combine_rows");
    for (int t = 0; t < m; ++t)
      check(mirage_deepseek_v4_ffn_add_shared_bf16(routed.as<char>(std::size_t(t) * 8192),
                                                   shared.as<char>(std::size_t(t) * 8192),
                                                   reference.as<char>(std::size_t(t) * 8192),
                                                   stream),
            "add_shared");
    check(cudaStreamSynchronize(stream), "combine gate");
    tally.combine.add(std::size_t(m) * 4096, differ_u16(mixed, reference, std::size_t(m) * 4096));
  }
}

// ---------------------------------------------------------------------------
// Gate 3: Router rows and route checks vs the decode kernels at M = 1.

struct RouterTallies {
  Tally logits{"Router logits rows vs cuBLAS SGEMM M=1"};
  Tally learned{"learned selection vs learned_route"};
  Tally hash{"hash selection vs hash_route"};
  Tally checked{"checked_routes rows vs checked_routes"};
  Tally seam{"router_rows seam vs the decode Router per row"};
};

// The decode Router node for one row: input_fp32, cuBLAS M = 1, then
// learned_route or (sqrtsoftplus +) hash_route.
void decode_route(Blas& blas, const float* weight, const float* bias,
                  const std::int64_t* table, const __nv_bfloat16* x, const std::int64_t* token,
                  float* x32, float* logits, float* scores, float* selection, std::int32_t* ids,
                  float* weights, cudaStream_t stream) {
  widen_row<<<16, 256, 0, stream>>>(x, x32);
  blas.m1(weight, x32, logits);
  if (table)
    reference_hash_route<<<1, 32, 0, stream>>>(logits, table, token, ids, weights);
  else
    learned_route<<<1, 256, 0, stream>>>(logits, bias, scores, selection, ids, weights);
}

void gate_router(Rng& rng, Blas& blas, RouterTallies& tally, cudaStream_t stream) {
  Buffer weight(std::size_t(256) * 4096 * 4), bias(1024), table(std::size_t(pf::vocab) * 48);
  {
    std::vector<float> w(std::size_t(256) * 4096), b(256);
    for (auto& v : w) v = from_bf16(bf16(rng.normal() * 0.02F));
    for (auto& v : b) v = rng.normal() * 0.05F;
    weight.upload(w);
    bias.upload(b);
    // Random tid2eid rows of six distinct IDs over the full vocabulary.
    std::vector<std::int64_t> t(std::size_t(pf::vocab) * 6);
    for (int v = 0; v < pf::vocab; ++v) {
      std::int64_t row[6];
      for (int s = 0; s < 6; ++s) {
        bool fresh;
        do {
          row[s] = static_cast<std::int64_t>(rng.next() % 256);
          fresh = std::find(row, row + s, row[s]) == row + s;
        } while (!fresh);
        t[std::size_t(v) * 6 + s] = row[s];
      }
    }
    table.upload(t);
  }
  Buffer x32(4096 * 4), one(1024), scores(1024), sel(1024);
  // Logits rows and the seam entry (both layer kinds) vs the decode Router.
  for (int rows : {1, 7, 100}) {
    Buffer x(std::size_t(rows) * 8192), logits(std::size_t(rows) * 1024),
        ref_logits(std::size_t(rows) * 1024), tokens(std::size_t(rows) * 8);
    x.upload(random_bf16(rng, std::size_t(rows) * 4096, 1.0F, false));
    {
      std::vector<std::int64_t> t(rows);
      for (auto& v : t) v = static_cast<std::int64_t>(rng.next() % pf::vocab);
      tokens.upload(t);
    }
    check(pf::router_logits_rows(weight.as<float>(), x.as<__nv_bfloat16>(), logits.as<float>(),
                                 rows, stream), "router_logits_rows");
    for (int r = 0; r < rows; ++r) {
      widen_row<<<16, 256, 0, stream>>>(x.as<__nv_bfloat16>(std::size_t(r) * 8192),
                                        x32.as<float>());
      blas.m1(weight.as<float>(), x32.as<float>(), ref_logits.as<float>(std::size_t(r) * 1024));
    }
    check(cudaStreamSynchronize(stream), "router logits");
    tally.logits.add(std::size_t(rows) * 256,
                     differ(logits.download<float>(std::size_t(rows) * 256),
                            ref_logits.download<float>(std::size_t(rows) * 256)));
    FfnWorkspace work(rows);
    for (const bool hash : {false, true}) {
      Buffer ids(std::size_t(rows) * 24), w(std::size_t(rows) * 24), rids(std::size_t(rows) * 24),
          rw(std::size_t(rows) * 24);
      check(mirage_deepseek_v4_prefill_router_rows(
                weight.as<float>(), hash ? nullptr : bias.as<float>(),
                hash ? table.as<long long>() : nullptr, x.data, tokens.as<long long>(), rows,
                ids.as<int>(), w.as<float>(), work.buffer.data, work.buffer.bytes, stream),
            "router_rows");
      for (int r = 0; r < rows; ++r)
        decode_route(blas, weight.as<float>(), bias.as<float>(),
                     hash ? table.as<std::int64_t>() : nullptr,
                     x.as<__nv_bfloat16>(std::size_t(r) * 8192), tokens.as<std::int64_t>() + r,
                     x32.as<float>(), one.as<float>(), scores.as<float>(), sel.as<float>(),
                     rids.as<std::int32_t>() + 6 * r, rw.as<float>() + 6 * r, stream);
      check(cudaStreamSynchronize(stream), "router seam");
      const std::size_t n = std::size_t(rows) * 6;
      tally.seam.add(n * 2, differ(ids.download<std::int32_t>(n), rids.download<std::int32_t>(n)) +
                                differ(w.download<float>(n), rw.download<float>(n)));
    }
  }
  // Selection on given logits: ties, NaN / -inf entries, an all-NaN row (a
  // missing learned ID, -1).
  for (int rows : {1, 3, 64, 333}) {
    std::vector<float> logits(std::size_t(rows) * 256);
    for (auto& v : logits) v = rng.normal() * 2.0F;
    if (rows > 3) {
      for (int e = 0; e < 256; ++e) logits[256 + e] = 0.25F;  // all equal
      logits[512 + 7] = std::numeric_limits<float>::quiet_NaN();
      logits[512 + 9] = -std::numeric_limits<float>::infinity();
      logits[512 + 11] = 40.0F;
      for (int e = 0; e < 256; ++e) logits[768 + e] = std::numeric_limits<float>::quiet_NaN();
    }
    Buffer dl(logits.size() * 4), ids(std::size_t(rows) * 24), w(std::size_t(rows) * 24),
        rids(std::size_t(rows) * 24), rw(std::size_t(rows) * 24), tokens(std::size_t(rows) * 8);
    dl.upload(logits);
    check(pf::select_learned(dl.as<float>(), bias.as<float>(), rows, ids.as<std::int32_t>(),
                             w.as<float>(), stream), "select_learned");
    for (int r = 0; r < rows; ++r)
      learned_route<<<1, 256, 0, stream>>>(dl.as<float>() + std::size_t(r) * 256, bias.as<float>(),
                                           scores.as<float>(), sel.as<float>(),
                                           rids.as<std::int32_t>() + r * 6, rw.as<float>() + r * 6);
    check(cudaStreamSynchronize(stream), "router");
    const std::size_t n = std::size_t(rows) * 6;
    tally.learned.add(n * 2, differ(ids.download<std::int32_t>(n), rids.download<std::int32_t>(n)) +
                                 differ(w.download<float>(n), rw.download<float>(n)));
    // Hash selection on finite logits.
    std::vector<float> finite = logits;
    for (auto& v : finite) if (!std::isfinite(v)) v = 1.0F;
    std::vector<std::int64_t> t(rows);
    for (auto& v : t) v = static_cast<std::int64_t>(rng.next() % pf::vocab);
    tokens.upload(t);
    dl.upload(finite);
    check(pf::select_hash(dl.as<float>(), table.as<std::int64_t>(), tokens.as<std::int64_t>(),
                          rows, ids.as<std::int32_t>(), w.as<float>(), stream), "select_hash");
    for (int r = 0; r < rows; ++r)
      reference_hash_route<<<1, 32, 0, stream>>>(dl.as<float>() + std::size_t(r) * 256,
                                                 table.as<std::int64_t>(),
                                                 tokens.as<std::int64_t>() + r,
                                                 rids.as<std::int32_t>() + r * 6,
                                                 rw.as<float>() + r * 6);
    check(cudaStreamSynchronize(stream), "hash");
    tally.hash.add(n * 2, differ(ids.download<std::int32_t>(n), rids.download<std::int32_t>(n)) +
                              differ(w.download<float>(n), rw.download<float>(n)));
  }
  // checked_routes rows vs the decode kernel per row: valid rows, missing /
  // out-of-range / duplicate IDs, non-finite weights; a clean status word, then
  // a dirty one (every row rejected, as decode).
  for (int rows : {1, 50, 300}) {
    std::vector<std::int32_t> ids(std::size_t(rows) * 6);
    std::vector<float> w(ids.size());
    for (int r = 0; r < rows; ++r) {
      for (int s = 0; s < 6; ++s) {
        ids[std::size_t(r) * 6 + s] = static_cast<std::int32_t>((r * 7 + s * 43) % 256);
        w[std::size_t(r) * 6 + s] = static_cast<float>(rng.uniform());
      }
      switch (rng.next() % 8) {
        case 0: ids[std::size_t(r) * 6 + 2] = -1; break;
        case 1: ids[std::size_t(r) * 6 + 4] = 256; break;
        case 2: ids[std::size_t(r) * 6 + 5] = ids[std::size_t(r) * 6 + 1]; break;
        case 3: w[std::size_t(r) * 6 + 3] = std::numeric_limits<float>::quiet_NaN(); break;
        case 4: w[std::size_t(r) * 6 + 0] = std::numeric_limits<float>::infinity(); break;
        default: break;
      }
    }
    for (const std::uint32_t initial : {0U, 1U}) {
      Buffer di(ids.size() * 4), dw(w.size() * 4), si(ids.size() * 4), swt(w.size() * 4),
          ri(ids.size() * 4), rwt(w.size() * 4), status(16), snapshot(16), rstatus(16);
      di.upload(ids);
      dw.upload(w);
      status.upload(std::vector<std::uint32_t>{initial});
      check(pf::checked_routes(di.as<std::int32_t>(), dw.as<float>(), rows, si.as<std::int32_t>(),
                               swt.as<float>(), status.as<std::uint32_t>(),
                               snapshot.as<std::uint32_t>(), stream), "checked_routes");
      // The decode checks row by row against a word that only the earlier
      // rows of this launch may have set; start every row from `initial`.
      std::size_t bad = 0;
      bool any_invalid = false;
      for (int r = 0; r < rows; ++r) {
        rstatus.upload(std::vector<std::uint32_t>{initial});
        check(mirage_deepseek_v4_launch_checked_routes(di.as<std::int32_t>() + 6 * r,
                                                       dw.as<float>() + 6 * r,
                                                       ri.as<std::int32_t>() + 6 * r,
                                                       rwt.as<float>() + 6 * r, rstatus.data,
                                                       stream), "decode checked");
        check(cudaStreamSynchronize(stream), "checked");
        any_invalid = any_invalid || rstatus.download<std::uint32_t>(1)[0] != 0;
      }
      const std::size_t n = ids.size();
      bad += differ(si.download<std::int32_t>(n), ri.download<std::int32_t>(n)) +
             differ(swt.download<float>(n), rwt.download<float>(n));
      bad += (status.download<std::uint32_t>(1)[0] != 0) != any_invalid;
      tally.checked.add(n * 2 + 1, bad);
    }
  }
}

// ---------------------------------------------------------------------------
// Gate 4: the layer entry per rank vs the per-token decode chain.

struct EntryTallies {
  Tally rank{"entry rank FFN vs decode chain per token"};
  Tally rows{"entry rows of M vs the same tokens at M=1"};
};

struct Layer {
  Buffer router{std::size_t(256) * 4096 * 4}, bias{1024}, table{std::size_t(pf::vocab) * 48};
  explicit Layer(Rng& rng) {
    std::vector<float> r(std::size_t(256) * 4096), b(256);
    for (auto& v : r) v = from_bf16(bf16(rng.normal() * 0.02F));
    for (auto& v : b) v = rng.normal() * 0.05F;
    router.upload(r);
    bias.upload(b);
    std::vector<std::int64_t> t(std::size_t(pf::vocab) * 6);
    for (int v = 0; v < pf::vocab; ++v)
      for (int s = 0; s < 6; ++s) t[std::size_t(v) * 6 + s] = (v * 37 + s * 41) % 256;
    table.upload(t);
  }
};

MirageV4PrefillFfnV1 entry_args(const Layer& layer, bool hash, const Shard& shard,
                                const SharedWeights& sw, bool w13_layout, int rank) {
  MirageV4PrefillFfnV1 a{};
  a.router_weight = layer.router.as<float>();
  a.router_bias = hash ? nullptr : layer.bias.as<float>();
  a.tid2eid = hash ? layer.table.as<long long>() : nullptr;
  a.routed = shard.c_view();
  a.shared = sw.half(w13_layout, rank);
  return a;
}

void gate_entry(Rng& rng, B12x& b12x, const SharedAot& aot, Blas& blas, Shard& shard,
                EntryTallies& tally, cudaStream_t stream) {
  Layer layer(rng);
  SharedWeights sw(static_cast<std::uint32_t>(rng.next()));
  constexpr int m = 96;
  Buffer x(std::size_t(m) * 8192), tokens(std::size_t(m) * 8), y(std::size_t(m) * 8192),
      y1(8192), status(16);
  x.upload(random_bf16(rng, std::size_t(m) * 4096, 1.0F, false));
  {
    std::vector<std::int64_t> t(m);
    for (auto& v : t) v = static_cast<std::int64_t>(rng.next() % pf::vocab);
    tokens.upload(t);
  }
  FfnWorkspace work(m), work1(1);
  // Decode-chain scratch.
  Buffer x32(4096 * 4), logits(1024), scores(1024), sel(1024), rid(24), rw(24), sid(24), swt(24),
      rstatus(16), fc1(6 * 4096), act(6 * 2048), fc2(6 * 8192), routed(8192),
      local(std::size_t(m) * 8192);
  for (int rank = 0; rank < 2; ++rank) {
    shard.randomize(rng, false);
    const auto view = shard.view();
    SharedReference shared(m);
    shared.run(aot, sw, rank, x, m, stream);
    for (const bool hash : {false, true}) {
      const bool w13_layout = hash;  // exercise both shared layouts
      auto a = entry_args(layer, hash, shard, sw, w13_layout, rank);
      a.rows = m;
      a.ffn_input = x.data;
      a.tokens = tokens.as<long long>();
      a.y = y.data;
      a.status = status.as<unsigned>();
      a.workspace = work.buffer.data;
      a.workspace_bytes = work.buffer.bytes;
      check(cudaMemset(status.data, 0, 4), "status");
      check(mirage_deepseek_v4_prefill_ffn(&a, stream), "prefill ffn");
      for (int t = 0; t < m; ++t) {
        decode_route(blas, layer.router.as<float>(), layer.bias.as<float>(),
                     hash ? layer.table.as<std::int64_t>() : nullptr,
                     x.as<__nv_bfloat16>(std::size_t(t) * 8192), tokens.as<std::int64_t>() + t,
                     x32.as<float>(), logits.as<float>(), scores.as<float>(), sel.as<float>(),
                     rid.as<std::int32_t>(), rw.as<float>(), stream);
        check(mirage_deepseek_v4_launch_checked_routes(rid.data, rw.data, sid.data, swt.data,
                                                       rstatus.data, stream), "checked");
        b12x.run(view, x.as<char>(std::size_t(t) * 8192), sid.data, swt.data, fc1.data, act.data,
                 fc2.data, routed.data, stream);
        check(mirage_deepseek_v4_ffn_add_shared_bf16(routed.data,
                                                     shared.out.as<char>(std::size_t(t) * 8192),
                                                     local.as<char>(std::size_t(t) * 8192), stream),
              "add shared");
      }
      check(cudaStreamSynchronize(stream), "entry reference");
      if (status.download<std::uint32_t>(1)[0] != 0 || rstatus.download<std::uint32_t>(1)[0] != 0)
        throw std::runtime_error("entry routes reported an error status");
      tally.rank.add(std::size_t(m) * 4096, differ_u16(y, local, std::size_t(m) * 4096));
      // Single-token calls of three rows.
      std::size_t bad = 0;
      for (int t : {0, 41, m - 1}) {
        auto one = a;
        one.rows = 1;
        one.ffn_input = x.as<char>(std::size_t(t) * 8192);
        one.tokens = tokens.as<long long>() + t;
        one.y = y1.data;
        one.workspace = work1.buffer.data;
        one.workspace_bytes = work1.buffer.bytes;
        check(mirage_deepseek_v4_prefill_ffn(&one, stream), "prefill ffn M=1");
        check(cudaStreamSynchronize(stream), "M=1");
        bad += differ(y1.download<std::uint16_t>(4096),
                      y.download<std::uint16_t>(4096, std::size_t(t) * 8192)) != 0;
      }
      tally.rows.add(3, bad);
    }
  }
}

// ---------------------------------------------------------------------------
// Benchmark: one rank's FFN for one layer at M tokens (random full-size weights,
// Router-driven routing).

template <class F>
float time_ms(cudaStream_t stream, int repeats, F&& body) {
  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  body();
  check(cudaStreamSynchronize(stream), "warmup");
  std::vector<float> samples;
  for (int i = 0; i < repeats; ++i) {
    check(cudaEventRecord(start, stream), "record");
    body();
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void bench(const std::vector<int>& sizes, cudaStream_t stream) {
  Rng rng{0xbe7c4};
  Shard shard;
  shard.randomize(rng, false);
  SharedWeights sw(99);
  Layer layer(rng);
  const auto view = shard.view();
  std::printf("%6s %8s %7s %8s %8s %8s %8s %8s %9s %9s %9s\n", "M", "router", "group", "fc1",
              "swiglu", "fc2", "shared", "sum", "stages", "entry", "us/token");
  for (int m : sizes) {
    Buffer x(std::size_t(m) * 8192), y(std::size_t(m) * 8192), status(16);
    x.upload(random_bf16(rng, std::size_t(m) * 4096, 1.0F, false));
    FfnWorkspace work(m);
    auto a = entry_args(layer, false, shard, sw, false, 0);
    a.rows = m;
    a.ffn_input = x.data;
    a.y = y.data;
    a.status = status.as<unsigned>();
    a.workspace = work.buffer.data;
    a.workspace_bytes = work.buffer.bytes;
    const int repeats = m >= 8192 ? 3 : 5;
    const float entry = time_ms(stream, repeats, [&] {
      check(mirage_deepseek_v4_prefill_ffn(&a, stream), "entry");
    });
    // Stages on separate buffers (same kernels and shapes as the entry).
    Buffer logits(std::size_t(m) * 1024), ids(std::size_t(m) * 24), w(std::size_t(m) * 24),
        xq(std::size_t(m) * 4096), xs(std::size_t(m) * 32), gu(std::size_t(m) * 4096),
        aq(std::size_t(m) * 1024), as(std::size_t(m) * 8), shared(std::size_t(m) * 8192);
    TwinRun twin(m);
    const float router = time_ms(stream, repeats, [&] {
      check(pf::router_logits_rows(layer.router.as<float>(), x.as<__nv_bfloat16>(),
                                   logits.as<float>(), m, stream), "router");
      check(pf::select_learned(logits.as<float>(), layer.bias.as<float>(), m,
                               ids.as<std::int32_t>(), w.as<float>(), stream), "select");
    });
    const float group = time_ms(stream, repeats, [&] {
      check(pf::group_routes(ids.as<std::int32_t>(), m, twin.groups(), stream), "group");
    });
    const float fc1 = time_ms(stream, repeats, [&] {
      check(pf::routed_fc1(view, twin.groups(), x.as<__nv_bfloat16>(), m,
                           twin.fc1.as<__nv_bfloat16>(), stream), "fc1");
    });
    const float swiglu = time_ms(stream, repeats, [&] {
      check(pf::routed_activation(twin.fc1.as<__nv_bfloat16>(), m, twin.act.as<__nv_bfloat16>(),
                                  stream), "act");
    });
    const float fc2 = time_ms(stream, repeats, [&] {
      check(pf::routed_fc2(view, twin.groups(), twin.act.as<__nv_bfloat16>(), w.as<float>(), m,
                           twin.fc2.as<__nv_bfloat16>(), stream), "fc2");
    });
    const float shared_ms = time_ms(stream, repeats, [&] {
      check(pf::act_quant_rows(x.as<__nv_bfloat16>(), m, 4096, xq.as<std::uint8_t>(),
                               xs.as<std::uint8_t>(), stream), "quant");
      check(mirage_deepseek_v4_prefill_fp8_gemm(xq.data, sw.w1.data, gu.data, xs.data, sw.s1.data,
                                                m, 1024, 4096, 4096, 2048, 32, 0, stream), "gate");
      check(mirage_deepseek_v4_prefill_fp8_gemm(xq.data, sw.w3.data, gu.as<char>(2048), xs.data,
                                                sw.s3.data, m, 1024, 4096, 4096, 2048, 32, 0,
                                                stream), "up");
      check(pf::swiglu_quant_rows(gu.as<__nv_bfloat16>(), m, 1024, aq.as<std::uint8_t>(),
                                  as.as<std::uint8_t>(), stream), "swiglu quant");
      check(mirage_deepseek_v4_prefill_fp8_gemm(aq.data, sw.w2.data, shared.data, as.data,
                                                sw.s2.data, m, 4096, 1024, 1024, 4096, 8, 0,
                                                stream), "down");
    });
    const float sum = time_ms(stream, repeats, [&] {
      check(pf::routed_sum(twin.fc2.as<__nv_bfloat16>(), shared.as<__nv_bfloat16>(), m, y.data,
                           false, stream), "sum");
    });
    const float stages = router + group + fc1 + swiglu + fc2 + shared_ms + sum;
    std::printf("%6d %8.3f %7.3f %8.3f %8.3f %8.3f %8.3f %8.3f %9.3f %9.3f %9.2f\n", m, router,
                group, fc1, swiglu, fc2, shared_ms, sum, stages, entry, 1000.0F * entry / m);
    std::fflush(stdout);
  }
  std::printf("(ms per layer on one rank; the TP2 all-reduce of y is not included)\n");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int rounds = 1;
    std::vector<int> bench_sizes;
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg(argv[i]);
      if (arg.rfind("--rounds=", 0) == 0) {
        rounds = std::atoi(argv[i] + 9);
      } else if (arg.rfind("--bench", 0) == 0) {
        bench_sizes = {512, 2048, 8192, 16384};
        if (arg.size() > 8) {
          bench_sizes.clear();
          std::string list(arg.substr(8));
          for (std::size_t pos = 0; pos <= list.size();) {
            const auto comma = list.find(',', pos);
            bench_sizes.push_back(std::atoi(list.substr(pos, comma - pos).c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1;
          }
        }
      } else {
        std::fprintf(stderr, "usage: %s [--rounds=N] [--bench[=M,...]]\n", argv[0]);
        return 2;
      }
    }
    check(cuInit(0), "cuInit");
    check(cudaSetDevice(0), "cudaSetDevice");
    check(mirage_deepseek_v4_prefill_ffn_prepare(), "prepare");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    if (!bench_sizes.empty()) {
      bench(bench_sizes, stream);
      check(cudaStreamDestroy(stream), "stream");
      return 0;
    }
    B12x b12x;
    SharedAot aot;
    Blas blas(stream);
    Shard shard;
    RoutedTallies routed;
    SharedTallies shared;
    RouterTallies router;
    EntryTallies entry;
    Rng rng{0x4d34};
    for (int round = 0; round < rounds; ++round) {
      for (int rank = 0; rank < 2; ++rank) {  // two independent shards
        shard.randomize(rng, false);
        gate_routed(rng, b12x, shard, false, routed, stream);
      }
      shard.randomize(rng, true);
      gate_routed(rng, b12x, shard, true, routed, stream);
      gate_shared(rng, aot, shared, stream);
      gate_router(rng, blas, router, stream);
      gate_entry(rng, b12x, aot, blas, shard, entry, stream);
    }
    bool ok = true;
    for (const Tally* t : {&routed.fc1, &routed.act, &routed.fc2, &routed.sum, &routed.rows,
                           &routed.seam, &shared.quant, &shared.up, &shared.act, &shared.down,
                           &shared.seam, &shared.combine, &router.logits, &router.learned,
                           &router.hash, &router.checked, &router.seam, &entry.rank,
                           &entry.rows}) {
      t->print();
      ok = ok && t->mismatched == 0 && t->cases > 0;
    }
    check(cudaStreamDestroy(stream), "stream");
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
}

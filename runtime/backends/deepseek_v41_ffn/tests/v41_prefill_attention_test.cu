// Zero-tolerance gates of the V4.1 prefill attention side (module V5,
// cuda/prefill_v41.hpp) against the C1 decode path of src/plugin.cpp.
//
//  components  every M-row twin against the decode kernel or cuBLAS call it
//              replaces, per row: the gemvx GEMVs (compressor fp32 512 x 5120
//              Tx 32, ratio-1 wkv bf16 Tx 16, index wk, weights_proj, the wo_a
//              groups vs the decode's batch-4 call), the mHC mixes (cuBLAS
//              dot/reduce + scale_mhc + Sinkhorn cubin), the RoPE twins (YaRN
//              table / base 10000, forward / inverse, index heads), the CSA2
//              sparse twin vs the cubin, hc_post in place, the FP8 GEMM twin vs
//              the admitted fp8_gemm cubins (and their row invariance), and the
//              row invariance of the act_quant cubins.
//  anchor      the composed decode step used below against the real Plugin C1
//              attention + ffn_prepare nodes (outputs and every state byte,
//              including the Plugin's per-step index list / candidate mask).
//  layers      the whole attention side, two emulated TP ranks (host threads,
//              own state copies, in-place all-reduce hook with NCCL stream
//              semantics) against M steps of the composed C1 decode (both
//              rank halves in one step, as the central Plugin): every output
//              row (HC residual, next pre-mix, FFN post/comb/input), every
//              cross-layer list / candidate row (the decode step's top-512 list
//              and layer-20 candidate blocks at that row) and every session
//              state byte (window rings, compressed KV, index keys, ratio-2
//              tails). Chains: [0], [1], [2, 3], [14], [20, 21, 24]; p0 in {0,
//              1000, 1001 (odd), 20000}; M in {1, 17, 256, 4096}, a split-span
//              case and CED row classes; --p0=131000,1048000 --rows=1,17,256 for
//              long contexts. The Indexer query split (S5) is on: each rank
//              scores the rows it owns (owner(p) = (p / 2048) % 2) with V4's
//              fused scorer and the ranks all-gather the lists; the decode
//              reference keeps the decode's arithmetic (both ranks' partial
//              scores, then the emulated BF16 all-reduce). Layer 20's candidate
//              rows are compared on their owner and must stay untouched (-1) on
//              the other rank.
//  bench       rank 0 of TP2 with the collectives left out, spans of 4096 rows
//              (--bench, --bench-null-scorer).
//
// Usage: v41_prefill_attention_test [--quick] [--components] [--anchor] [--layers]
//        [--chain=20,21,24] [--p0=0,1000] [--rows=1,17] [--bench]
//        [--bench-null-scorer] [--workspace]
//        [--bench-weights[=1,2,4,8]]  (A1c: span weight-read kernels vs the 238 GB/s ceiling)
//        [--bench-span [--span-rank=0] [--span-p0=300,16384] [--span-w=1,4,6] [--span-chains=2,20]]
//        [--tp4-span-ab [--span-p0=..] [--span-w=..]]  (TP4 verify spans: L1 schedules vs pre-L1, one GPU)
//        [--tp4-indexer-split [--span-p0=..] [--span-w=..]]  (TP4 span Indexer, 4 emulated ranks vs one GPU)
//        [--tp4-qkv-split [--span-p0=..] [--span-w=..]]  (A1d: q_a / kv column split, 4 emulated ranks, on vs off)
//        [--tp4-wo-b-gather [--span-p0=..] [--span-w=..]]  (A1e: WO-B gather at <= 8 rows, 4 emulated ranks, on vs off)
//        [--tp4-defer [--span-p0=..] [--span-w=..]]  (P1a: deferred tails, 3 spans of w rows a layer, 4 emulated ranks)
//        [--bench-attention [--attn-layers=20,21,24] [--attn-p0=4096,16384,49152] [--attn-rows=4096]
//         [--attn-rank=0] [--attn-lists=uniform,local,drift:K,stale,recorded:DIR] [--attn-reps=5]
//         [--attn-seed=1] [--attn-warm-l2] [--attn-no-census] [--peak-bf16=125] [--peak-fp8=250]
//         [--peak-fp32=31] [--dram=236]]  (P1b: one TP4 rank's prefill attention of one layer, realistic
//         Indexer selections, per-stage times / launches / FLOP-byte model; see the p1b plan)
//        [--wo-a-tile[=all]]  (K1: tile 2 of wo_a / the ratio-2 compressor vs today's kernels, zero tolerance;
//         =all: every row count 1..4096)  [--bench-tile2[=512,4096]]  (K1: their times, old vs tile 2)
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/kernel_plugin.hpp"
#include "prefill_internal_v41.hpp"
#include "prefill_v41.hpp"
#include "../../../experiments/deepseek_v41/serve/joint_gate_compare.hpp"

#include "deepseek_v41_ffn_csa2.hpp"
#include "deepseek_v41_ffn_glue.hpp"
#include "deepseek_v41_ffn_mhc.hpp"
#include "deepseek_v41_ffn_quant_compressed_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_index_k_inplace.hpp"
#include "deepseek_v41_ffn_quant_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_o_lora.hpp"
#include "deepseek_v41_ffn_quant_q_lora.hpp"
#include "deepseek_v41_ffn_reindex.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void*, const void*, void*, const void*, const void*,
                                                       int, int, cudaStream_t);

namespace {

namespace e = mirage::backends::deepseek_v41_ffn::embedded;
namespace pf = mirage_v41_prefill;

// ------------------------------------------------------------------ utilities
void ck(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void ck(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(what) + ": " + (name ? name : "CUresult"));
  }
}
void cb(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cuBLAS " + std::to_string(static_cast<int>(status)));
}
#define CK(x) ck((x), #x)
#define CB(x) cb((x), #x)

struct Buffer {
  void* p{};
  std::size_t bytes{};
  Buffer() = default;
  explicit Buffer(std::size_t n) : bytes(n) {
    if (n != 0) CK(cudaMalloc(&p, n));
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  Buffer& operator=(Buffer&& o) noexcept {
    std::swap(p, o.p);
    std::swap(bytes, o.bytes);
    return *this;
  }
  ~Buffer() {
    if (p != nullptr) cudaFree(p);
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(p);
  }
};

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
__device__ __forceinline__ float uniform(std::uint64_t seed, std::uint64_t i, float lo, float hi) {
  const std::uint64_t h = mix64(seed * 0x100000001b3ULL + i);
  const float u = static_cast<float>(h >> 40) * (1.0F / 16777216.0F);
  return lo + (hi - lo) * u;
}
__global__ void fill_bf16(__nv_bfloat16* p, std::size_t n, std::uint64_t seed, float lo, float hi) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = __float2bfloat16_rn(uniform(seed, i, lo, hi));
}
__global__ void fill_f32(float* p, std::size_t n, std::uint64_t seed, float lo, float hi) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = uniform(seed, i, lo, hi);
}
__global__ void fill_fp8(unsigned char* p, std::size_t n, std::uint64_t seed, float range) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = __nv_cvt_float_to_fp8(uniform(seed, i, -range, range), __NV_SATFINITE, __NV_E4M3);
}
__global__ void fill_u8(unsigned char* p, std::size_t n, std::uint64_t seed, int lo, int hi) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = static_cast<unsigned char>(lo + static_cast<int>(mix64(seed * 31 + i) % static_cast<std::uint64_t>(hi - lo + 1)));
}
__global__ void fill_i32(int* p, std::size_t n, std::uint64_t seed) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    p[i] = static_cast<int>(mix64(seed * 17 + i) & 0x7fffffff);
}
constexpr unsigned kFillGrid = 1024;
void rand_bf16(void* p, std::size_t n, std::uint64_t seed, float lo, float hi) {
  fill_bf16<<<kFillGrid, 256>>>(static_cast<__nv_bfloat16*>(p), n, seed, lo, hi);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}
void rand_f32(void* p, std::size_t n, std::uint64_t seed, float lo, float hi) {
  fill_f32<<<kFillGrid, 256>>>(static_cast<float*>(p), n, seed, lo, hi);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}
void rand_fp8(void* p, std::size_t n, std::uint64_t seed, float range) {
  fill_fp8<<<kFillGrid, 256>>>(static_cast<unsigned char*>(p), n, seed, range);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}
void rand_u8(void* p, std::size_t n, std::uint64_t seed, int lo, int hi) {
  fill_u8<<<kFillGrid, 256>>>(static_cast<unsigned char*>(p), n, seed, lo, hi);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}
// wo_a's package fold (S5 storage pair): BF16_RN(float(E4M3) * 2^(s - 127)) per 32 x 32 block of
// [4096][4096] (written here independently of the kernels under test).
__global__ void fold_wo_a_kernel(const unsigned char* q, const unsigned char* scale, __nv_bfloat16* out) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < 4096ULL * 4096;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t row = i / 4096, column = i % 4096;
    const __half value(__nv_cvt_fp8_to_halfraw(q[i], __NV_E4M3));
    const int e = scale[(row / 32) * 128 + column / 32];
    const float s = e == 255 ? __int_as_float(0x7fc00000) : ldexpf(1.0F, e - 127);
    out[i] = __float2bfloat16_rn(__fmul_rn(__half2float(value), s));
  }
}
void fold_wo_a(const void* q, const void* scale, void* out) {
  fold_wo_a_kernel<<<kFillGrid, 256>>>(static_cast<const unsigned char*>(q), static_cast<const unsigned char*>(scale),
                                       static_cast<__nv_bfloat16*>(out));
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}
void rand_i32(void* p, std::size_t n, std::uint64_t seed) {
  fill_i32<<<kFillGrid, 256>>>(static_cast<int*>(p), n, seed);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());
}

std::vector<unsigned char> download(const void* p, std::size_t bytes) {
  std::vector<unsigned char> h(bytes);
  if (bytes != 0) CK(cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost));
  return h;
}

// Gate bookkeeping.
bool joint_components=false;
std::uint64_t joint_hash(const std::vector<unsigned char>& bytes) {
  std::uint64_t h=1469598103934665603ULL;for(auto b:bytes) h=(h^b)*1099511628211ULL;return h;
}

struct Gates {
  int passed = 0, failed = 0;
  void record(const std::string& name, std::size_t mismatches, std::size_t total, const std::string& detail = "") {
    if (mismatches == 0) ++passed;
    else ++failed;
    std::printf("%s %s: %zu / %zu bytes differ%s%s\n", mismatches == 0 ? "PASS" : "FAIL", name.c_str(), mismatches,
                total, detail.empty() ? "" : " ", detail.c_str());
    std::fflush(stdout);
  }
  void compare(const std::string& name, const void* a, const void* b, std::size_t bytes, std::size_t element = 2) {
    const auto x = download(a, bytes), y = download(b, bytes);
    std::size_t bad = 0, first = bytes;
    for (std::size_t i = 0; i < bytes; ++i)
      if (x[i] != y[i]) {
        ++bad;
        if (first == bytes) first = i;
      }
    std::string detail;
    if (bad != 0) detail = "(first at byte " + std::to_string(first) + ", element " + std::to_string(first / element) + ")";
    if(joint_components) detail+=" expected_hash="+std::to_string(joint_hash(y))+" actual_hash="+std::to_string(joint_hash(x));
    record(name, bad, bytes, detail);
  }
};

// ------------------------------------------------------- the decode kernels
struct Decode {
  CUmodule glue{}, mhc{}, q_hidden{}, q_q_lora{}, q_o_lora{}, q_kv{}, q_comp{}, q_index{}, csa2{}, reindex{};
  CUfunction bf16_to_fp32{}, scale_mhc{}, hc_pre{}, rmsnorm{}, sum_pair{}, hc_post{}, rope{},
      base_rope{}, index_rope{}, pool{}, mhc_split{}, act_hidden{}, act_q_lora{}, act_o_lora{}, act_kv{},
      fp4_comp{}, fp4_index{}, sparse{}, scale_weights{};
  cublasHandle_t blas{};
  Buffer blas_ws;
  Decode() {
    auto load = [](CUmodule& m, const unsigned char* image, const char* name, CUfunction& f, unsigned shared) {
      if (m == nullptr) CK(cuModuleLoadData(&m, image));
      CK(cuModuleGetFunction(&f, m, name));
      if (shared != 0) CK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(shared)));
    };
    load(glue, e::glue_cubin, "deepseek_v41_bf16_to_fp32", bf16_to_fp32, 0);
    load(glue, e::glue_cubin, "deepseek_v41_scale_mhc", scale_mhc, 0);
    load(glue, e::glue_cubin, "deepseek_v41_hc_pre", hc_pre, 0);
    load(glue, e::glue_cubin, "deepseek_v41_rmsnorm", rmsnorm, 0);
    load(glue, e::glue_cubin, "deepseek_v41_sum_bf16_pair", sum_pair, 0);
    load(glue, e::glue_cubin, "deepseek_v41_hc_post", hc_post, 0);
    load(glue, e::glue_cubin, "deepseek_v41_rope", rope, 0);
    load(glue, e::glue_cubin, "deepseek_v41_base_rope", base_rope, 0);
    load(glue, e::glue_cubin, "deepseek_v41_index_rope", index_rope, 0);
    load(glue, e::glue_cubin, "deepseek_v41_compressor_pool_norm", pool, 0);
    load(mhc, e::mhc_cubin, "hc_split_sinkhorn_kernel__kernel", mhc_split, 0);
    load(q_hidden, e::quant_hidden_cubin, "act_quant_kernel__kernel", act_hidden, 2048);
    load(q_q_lora, e::quant_q_lora_cubin, "act_quant_kernel__kernel", act_q_lora, 2048);
    load(q_o_lora, e::quant_o_lora_cubin, "act_quant_kernel__kernel", act_o_lora, 2048);
    load(q_kv, e::quant_kv_inplace_cubin, "act_quant_kernel__kernel", act_kv, 2048);
    load(q_comp, e::quant_compressed_kv_inplace_cubin, "fp4_quant_kernel__kernel", fp4_comp, 2048);
    load(q_index, e::quant_index_k_inplace_cubin, "fp4_quant_kernel__kernel", fp4_index, 2048);
    load(csa2, e::csa2_cubin, "sparse_attn_kernel__kernel", sparse, 86016);
    load(reindex, e::reindex_cubin, "deepseek_v41_scale_index_weights", scale_weights, 0);
    // The Plugin's handle state (prepare_blas / configure_blas): pedantic math,
    // no atomics, the 4 MiB workspace of a C1 node.
    CB(cublasCreate(&blas));
    CB(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH));
    CB(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED));
    blas_ws = Buffer(4u << 20);
    CB(cublasSetWorkspace(blas, blas_ws.p, 4u << 20));
  }
  ~Decode() {
    if (blas != nullptr) cublasDestroy(blas);
    for (CUmodule m : {glue, mhc, q_hidden, q_q_lora, q_o_lora, q_kv, q_comp, q_index, csa2, reindex})
      if (m != nullptr) cuModuleUnload(m);
  }
  void launch(CUfunction f, dim3 grid, dim3 block, unsigned shared, cudaStream_t s, std::initializer_list<void*> args) {
    std::vector<void*> a(args);
    CK(cuLaunchKernel(f, grid.x, grid.y, grid.z, block.x, block.y, block.z, shared, reinterpret_cast<CUstream>(s),
                      a.data(), nullptr));
  }
  // plugin.cpp launch_quant (tokens == 1 unless rows given).
  void quant(CUfunction f, const void* in, void* out, void* scale, unsigned groups, cudaStream_t s, int rows = 1) {
    CUdeviceptr pi = reinterpret_cast<CUdeviceptr>(in), po = reinterpret_cast<CUdeviceptr>(out),
                ps = reinterpret_cast<CUdeviceptr>(scale);
    launch(f, dim3((rows + 31) / 32, groups), dim3(128), 2048, s, {&ps, &pi, &po, &rows});
  }
  // plugin.cpp launch_fp8_gemm at tokens == 1: the M = 1 twin.
  void fp8(const void* in, const void* w, void* out, const void* in_scale, const void* w_scale, int n, int k,
           cudaStream_t s) {
    CK(mirage_deepseek_v41_fp8_gemv_m1(in, w, out, in_scale, w_scale, n, k, s));
  }
  void set_stream(cudaStream_t s) { CB(cublasSetStream(blas, s)); }
  // plugin.cpp launch_mhc (tokens == 1).
  void mhc_mixes(const void* hc, const float* fn, const float* scale, const float* base, float* flat, float* mixes,
                 float* pre, float* post, float* comb, cudaStream_t s) {
    CUdeviceptr ph = reinterpret_cast<CUdeviceptr>(hc), pf = reinterpret_cast<CUdeviceptr>(flat);
    int n = 20480;
    launch(bf16_to_fp32, dim3((n + 255) / 256), dim3(256), 0, s, {&ph, &pf, &n});
    const float alpha = 1.0F, beta = 0.0F;
    CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, 1, 20480, &alpha, fn, CUDA_R_32F, 20480, flat, CUDA_R_32F,
                    20480, &beta, mixes, CUDA_R_32F, 24, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    CUdeviceptr pm = reinterpret_cast<CUdeviceptr>(mixes);
    int flat_elements = 20480;
    launch(scale_mhc, dim3(1), dim3(512, 1), 0, s, {&pf, &pm, &flat_elements});
    CUdeviceptr pc = reinterpret_cast<CUdeviceptr>(comb), pb = reinterpret_cast<CUdeviceptr>(base),
                psc = reinterpret_cast<CUdeviceptr>(scale), ppo = reinterpret_cast<CUdeviceptr>(post),
                ppr = reinterpret_cast<CUdeviceptr>(pre);
    int tokens = 1;
    launch(mhc_split, dim3(1), dim3(64), 96, s, {&pc, &pb, &psc, &pm, &ppo, &ppr, &tokens});
  }
  void pre(const void* hc, const float* p, void* out, cudaStream_t s) {
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(hc), b = reinterpret_cast<CUdeviceptr>(p),
                c = reinterpret_cast<CUdeviceptr>(out);
    launch(hc_pre, dim3(20, 1), dim3(256), 0, s, {&a, &b, &c});
  }
  void norm(const void* in, const void* w, void* out, int elements, cudaStream_t s) {
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(in), b = reinterpret_cast<CUdeviceptr>(w),
                c = reinterpret_cast<CUdeviceptr>(out);
    launch(rmsnorm, dim3(1), dim3(512, 1), 0, s, {&a, &b, &c, &elements});
  }
  void bf16_gemv(const void* in, const void* w, void* out, int rows, int columns) {
    const float alpha = 1.0F, beta = 0.0F;
    CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, columns, &alpha, w, CUDA_R_16BF, columns, in, CUDA_R_16BF,
                    columns, &beta, out, CUDA_R_16BF, rows, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
  }
  void fp32_gemv(const void* in, const void* w, void* out, int rows, int columns) {
    const float alpha = 1.0F, beta = 0.0F;
    CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, columns, &alpha, w, CUDA_R_32F, columns, in, CUDA_R_32F,
                    columns, &beta, out, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
  }
  void grouped_gemv(const void* in, const void* w, void* out) {  // wo_a, tokens == 1
    const float alpha = 1.0F, beta = 0.0F;
    CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 1024, 1, 4096, &alpha, w, CUDA_R_16BF, 4096,
                                  1024LL * 4096, in, CUDA_R_16BF, 4096, 4096, &beta, out, CUDA_R_16BF, 1024, 1024, 4,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  void rope_step(void* values, const float* table, int position, int heads, bool inverse, cudaStream_t s) {
    CUdeviceptr v = reinterpret_cast<CUdeviceptr>(values);
    int direction = inverse ? 1 : 0;
    if (table != nullptr) {
      CUdeviceptr t = reinterpret_cast<CUdeviceptr>(table);
      launch(rope, dim3((heads * 32 + 255) / 256), dim3(256), 0, s, {&v, &t, &position, &heads, &direction});
    } else {
      launch(base_rope, dim3((heads + 7) / 8), dim3(256), 0, s, {&v, &position, &heads, &direction});
    }
  }
  void index_rope_step(void* values, const float* table, int position, int heads, cudaStream_t s) {
    CUdeviceptr v = reinterpret_cast<CUdeviceptr>(values), t = reinterpret_cast<CUdeviceptr>(table);
    launch(index_rope, dim3((heads * 32 + 255) / 256), dim3(256), 0, s, {&v, &t, &position, &heads});
  }
  void pool_step(const float* kv, const float* score, const void* w, void* out, cudaStream_t s) {
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(kv), b = reinterpret_cast<CUdeviceptr>(score),
                c = reinterpret_cast<CUdeviceptr>(w), d = reinterpret_cast<CUdeviceptr>(out);
    launch(pool, dim3(1), dim3(256), 0, s, {&a, &b, &c, &d});
  }
  void csa2_step(const void* q, const void* kv, const float* sink, const int* topk, void* out, int kv_tokens,
                 int topk_count, cudaStream_t s) {
    CUdeviceptr pq = reinterpret_cast<CUdeviceptr>(q), pk = reinterpret_cast<CUdeviceptr>(kv),
                ps = reinterpret_cast<CUdeviceptr>(sink), pt = reinterpret_cast<CUdeviceptr>(topk),
                po = reinterpret_cast<CUdeviceptr>(out);
    int batch = 1, queries = 1;
    launch(sparse, dim3(1), dim3(256), 86016, s, {&ps, &pk, &po, &pq, &pt, &batch, &queries, &kv_tokens, &topk_count});
  }
};

// ---------------------------------------------------------------- Indexer ops
// The prefill scores with V4's fused entries (query split); the decode
// reference calls V4's per-rank partial scores and emulates the BF16 all-reduce.
#ifndef MIRAGE_V41_PREFILL_WITH_V4_INDEXER
#error "the V5 gates need module V4's Indexer functions (v41_long_context_sources)"
#endif
}  // namespace
#include "mirage/backends/deepseek_v41_ffn/candidates_v41.h"
#include "mirage/backends/deepseek_v41_ffn/indexer_score_v41.h"
#include "mirage/backends/deepseek_v41_ffn/long_context_v41.h"
namespace {
const MirageV41IndexerOps& test_ops() {
  static const MirageV41IndexerOps ops{mirage_v41_indexer_scores, mirage_v41_indexer_scores_candidates,
                                       mirage_v41_candidate_scratch_bytes, mirage_v41_candidate_blocks,
                                       mirage_v41_index_topk_scratch_bytes, mirage_v41_index_topk};
  return ops;
}
constexpr const char* kOpsName = "V4 long-context Indexer (R-idx; prefill: fused scorer, query split)";
// The S5 row owner (prefill_v41.hpp).
int owner_of(long long position) { return static_cast<int>((position / 2048) % 2); }

// ---------------------------------------------------------------- the model
struct LayerWeights {
  int layer{};
  Buffer arena;
  float *hc_attn_fn{}, *hc_attn_scale{}, *hc_attn_base{}, *hc_ffn_fn{}, *hc_ffn_scale{}, *hc_ffn_base{};
  void *attn_norm{}, *q_norm{}, *kv_norm{}, *ffn_norm{};
  void *wq_a{}, *wq_a_scale{}, *wkv{}, *wkv_scale{};
  // wo_a: the BF16 fold of wo_a8 / wo_a_scale (the decode references' and central nodes' operand);
  // the prefill reads wo_a8 / wo_a_scale (S5 storage pair).
  std::array<void*, 2> wq_b{}, wq_b_scale{}, wo_a{}, wo_a8{}, wo_a_scale{}, wo_b{}, wo_b_scale{}, iwq_b{},
      iwq_b_scale{}, wproj{};
  std::array<float*, 2> sink{};
  void *comp_wkv{}, *comp_wgate{}, *comp_norm{}, *wk{}, *k_norm{};
};

struct Kind {
  int ratio;
  bool kv_source, index_source, candidate_source, uses_candidates;
};
Kind kind_of(int layer) {
  Kind k{};
  k.ratio = layer < 2 ? 0 : layer < 20 ? 2 : 1;
  k.kv_source = layer == 2 || layer == 8 || layer == 14 || layer == 20;
  k.index_source = k.kv_source || layer == 24 || layer == 28 || layer == 32 || layer == 36;
  k.candidate_source = layer == 20;
  k.uses_candidates = layer == 24 || layer == 28 || layer == 32 || layer == 36;
  return k;
}

LayerWeights make_weights(int layer, std::uint64_t seed) {
  const Kind kind = kind_of(layer);
  LayerWeights w;
  w.layer = layer;
  std::size_t at = 0;
  std::vector<std::pair<void**, std::size_t>> plan;
  auto add = [&](void** slot, std::size_t bytes) {
    plan.emplace_back(slot, at);
    at = (at + bytes + 255) & ~std::size_t{255};
  };
  add(reinterpret_cast<void**>(&w.hc_attn_fn), 24 * 20480 * 4);
  add(reinterpret_cast<void**>(&w.hc_attn_scale), 3 * 4);
  add(reinterpret_cast<void**>(&w.hc_attn_base), 24 * 4);
  add(reinterpret_cast<void**>(&w.hc_ffn_fn), 24 * 20480 * 4);
  add(reinterpret_cast<void**>(&w.hc_ffn_scale), 3 * 4);
  add(reinterpret_cast<void**>(&w.hc_ffn_base), 24 * 4);
  add(&w.attn_norm, 5120 * 2);
  add(&w.q_norm, 1280 * 2);
  add(&w.kv_norm, 512 * 2);
  add(&w.ffn_norm, 5120 * 2);
  add(&w.wq_a, 1280 * 5120);
  add(&w.wq_a_scale, 40 * 160);
  add(&w.wkv, 512 * 5120);
  add(&w.wkv_scale, 16 * 160);
  for (int r = 0; r < 2; ++r) {
    add(&w.wq_b[r], 16384 * 1280);
    add(&w.wq_b_scale[r], 512 * 40);
    add(reinterpret_cast<void**>(&w.sink[r]), 32 * 4);
    add(&w.wo_a[r], 4ULL * 1024 * 4096 * 2);
    add(&w.wo_a8[r], 4096ULL * 4096);
    add(&w.wo_a_scale[r], 128 * 128);
    add(&w.wo_b[r], 5120 * 4096);
    add(&w.wo_b_scale[r], 160 * 128);
  }
  if (kind.index_source) {  // full tensors: half r = rank r's decode operand (contiguous)
    for (int r = 0; r < 2; ++r) add(&w.iwq_b[r], 2048 * 1280);
    for (int r = 0; r < 2; ++r) add(&w.iwq_b_scale[r], 64 * 40);
    for (int r = 0; r < 2; ++r) add(&w.wproj[r], 16 * 5120 * 2);
  }
  if (kind.kv_source) {
    add(&w.comp_wkv, kind.ratio == 2 ? 512 * 5120 * 4 : 512 * 5120 * 2);
    if (kind.ratio == 2) add(&w.comp_wgate, 512 * 5120 * 4);
    add(&w.comp_norm, 512 * 2);
    add(&w.wk, 128 * 512 * 2);
    add(&w.k_norm, 128 * 2);
  }
  w.arena = Buffer(at);
  for (auto& [slot, offset] : plan) *slot = static_cast<unsigned char*>(w.arena.p) + offset;
  if (kind.index_source &&
      (static_cast<unsigned char*>(w.iwq_b[1]) != static_cast<unsigned char*>(w.iwq_b[0]) + 2048 * 1280 ||
       static_cast<unsigned char*>(w.iwq_b_scale[1]) != static_cast<unsigned char*>(w.iwq_b_scale[0]) + 64 * 40 ||
       static_cast<unsigned char*>(w.wproj[1]) != static_cast<unsigned char*>(w.wproj[0]) + 16 * 5120 * 2))
    throw std::runtime_error("the index projection halves are not contiguous");
  std::uint64_t s = seed * 1000;
  rand_f32(w.hc_attn_fn, 24 * 20480, ++s, -0.01F, 0.01F);
  rand_f32(w.hc_attn_scale, 3, ++s, 0.5F, 1.0F);
  rand_f32(w.hc_attn_base, 24, ++s, -0.5F, 0.5F);
  rand_f32(w.hc_ffn_fn, 24 * 20480, ++s, -0.01F, 0.01F);
  rand_f32(w.hc_ffn_scale, 3, ++s, 0.5F, 1.0F);
  rand_f32(w.hc_ffn_base, 24, ++s, -0.5F, 0.5F);
  rand_bf16(w.attn_norm, 5120, ++s, 0.8F, 1.2F);
  rand_bf16(w.q_norm, 1280, ++s, 0.8F, 1.2F);
  rand_bf16(w.kv_norm, 512, ++s, 0.8F, 1.2F);
  rand_bf16(w.ffn_norm, 5120, ++s, 0.8F, 1.2F);
  rand_fp8(w.wq_a, 1280 * 5120, ++s, 2.0F);
  rand_u8(w.wq_a_scale, 40 * 160, ++s, 120, 122);
  rand_fp8(w.wkv, 512 * 5120, ++s, 2.0F);
  rand_u8(w.wkv_scale, 16 * 160, ++s, 120, 122);
  for (int r = 0; r < 2; ++r) {
    rand_fp8(w.wq_b[r], 16384 * 1280, ++s, 2.0F);
    rand_u8(w.wq_b_scale[r], 512 * 40, ++s, 120, 122);
    rand_f32(w.sink[r], 32, ++s, -1.0F, 1.0F);
    rand_fp8(w.wo_a8[r], 4096ULL * 4096, ++s, 2.0F);
    rand_u8(w.wo_a_scale[r], 128 * 128, ++s, 118, 124);
    fold_wo_a(w.wo_a8[r], w.wo_a_scale[r], w.wo_a[r]);
    rand_fp8(w.wo_b[r], 5120 * 4096, ++s, 2.0F);
    rand_u8(w.wo_b_scale[r], 160 * 128, ++s, 118, 121);
    if (kind.index_source) {
      rand_fp8(w.iwq_b[r], 2048 * 1280, ++s, 2.0F);
      rand_u8(w.iwq_b_scale[r], 64 * 40, ++s, 120, 122);
      rand_bf16(w.wproj[r], 16 * 5120, ++s, -0.05F, 0.05F);
    }
  }
  if (kind.kv_source) {
    if (kind.ratio == 2) {
      rand_f32(w.comp_wkv, 512 * 5120, ++s, -0.02F, 0.02F);
      rand_f32(w.comp_wgate, 512 * 5120, ++s, -0.02F, 0.02F);
    } else {
      rand_bf16(w.comp_wkv, 512 * 5120, ++s, -0.02F, 0.02F);
    }
    rand_bf16(w.comp_norm, 512, ++s, 0.8F, 1.2F);
    rand_bf16(w.wk, 128 * 512, ++s, -0.05F, 0.05F);
    rand_bf16(w.k_norm, 128, ++s, 0.8F, 1.2F);
  }
  CK(cudaDeviceSynchronize());
  return w;
}

// YaRN table of the compressed layers (official precompute_freqs_cis, rope dim 64,
// original 65536, theta 160000, factor 16, beta 32 / 1), fp32 [positions][32][2].
Buffer make_rope_table(int positions) {
  const int dim = 64;
  const double base = 160000.0, factor = 16.0, original = 65536.0;
  auto corrected = [&](double rotations) {
    return dim * std::log(original / (rotations * 2 * M_PI)) / (2 * std::log(base));
  };
  const double low = std::max(std::floor(corrected(32.0)), 0.0);
  const double high = std::min(std::ceil(corrected(1.0)), static_cast<double>(dim - 1));
  std::vector<float> freqs(32);
  for (int i = 0; i < 32; ++i) {
    const float f = static_cast<float>(1.0 / std::pow(base, (2.0 * i) / dim));
    const float ramp = std::clamp(static_cast<float>((i - low) / std::max(high - low, 1e-3)), 0.0F, 1.0F);
    const float smooth = 1.0F - ramp;
    freqs[i] = f / static_cast<float>(factor) * (1.0F - smooth) + f * smooth;
  }
  std::vector<float> table(static_cast<std::size_t>(positions) * 64);
  for (int p = 0; p < positions; ++p)
    for (int i = 0; i < 32; ++i) {
      const float angle = static_cast<float>(p) * freqs[i];
      table[(static_cast<std::size_t>(p) * 32 + i) * 2] = std::cos(angle);
      table[(static_cast<std::size_t>(p) * 32 + i) * 2 + 1] = std::sin(angle);
    }
  Buffer b(table.size() * 4);
  CK(cudaMemcpy(b.p, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());  // a pageable upload may return before its DMA lands
  return b;
}

// Session state of one chain (the KV source's arrays are shared by its layers).
struct ChainState {
  std::map<int, Buffer> rings;  // layer -> bf16 [128][512]
  Buffer kv, index, kv_tail, score_tail, topk, cand;
  int capacity{};
  void init(const std::vector<int>& chain, int capacity_rows, std::uint64_t seed) {
    capacity = capacity_rows;
    for (int layer : chain) {
      rings[layer] = Buffer(128 * 512 * 2);
      rand_bf16(rings[layer].p, 128 * 512, seed * 7 + layer, -1.0F, 1.0F);
    }
    if (capacity > 0) {
      kv = Buffer(static_cast<std::size_t>(capacity) * 1024);
      index = Buffer(static_cast<std::size_t>(capacity) * 256);
      kv_tail = Buffer(2 * 512 * 4);
      score_tail = Buffer(2 * 512 * 4);
      topk = Buffer(512 * 4);
      cand = Buffer(static_cast<std::size_t>(capacity));
      rand_bf16(kv.p, static_cast<std::size_t>(capacity) * 512, seed * 11, -1.0F, 1.0F);
      rand_bf16(index.p, static_cast<std::size_t>(capacity) * 128, seed * 13, -1.0F, 1.0F);
      rand_f32(kv_tail.p, 1024, seed * 17, -1.0F, 1.0F);
      rand_f32(score_tail.p, 1024, seed * 19, -1.0F, 1.0F);
      rand_i32(topk.p, 512, seed * 23);
      rand_u8(cand.p, static_cast<std::size_t>(capacity), seed * 29, 0, 255);
    }
    CK(cudaDeviceSynchronize());
  }
  void copy_from(const ChainState& o) {
    for (auto& [layer, ring] : o.rings) {
      if (rings.find(layer) == rings.end()) rings[layer] = Buffer(ring.bytes);
      CK(cudaMemcpy(rings[layer].p, ring.p, ring.bytes, cudaMemcpyDeviceToDevice));
    }
    capacity = o.capacity;
    auto copy = [](Buffer& d, const Buffer& s) {
      if (s.bytes == 0) return;
      if (d.bytes != s.bytes) d = Buffer(s.bytes);
      CK(cudaMemcpy(d.p, s.p, s.bytes, cudaMemcpyDeviceToDevice));
    };
    copy(kv, o.kv);
    copy(index, o.index);
    copy(kv_tail, o.kv_tail);
    copy(score_tail, o.score_tail);
    copy(topk, o.topk);
    copy(cand, o.cand);
    // Device-to-device cudaMemcpy returns before the copy is done, and the
    // gates' streams are non-blocking (they do not wait for the legacy stream).
    CK(cudaDeviceSynchronize());
  }
};

// ------------------------------------------------ the composed C1 decode step
// Mirrors src/plugin.cpp launch_resident (attention + ffn_prepare, tokens == 1)
// with both rank halves; long contexts (c > 512) use the Indexer ops.
struct DecodeScratch {
  Buffer flat, mixes, pre, post, comb, x, x_fp8, x_scale, q_a, qn, q_fp8, q_scale, kv_scale, cin, comp_scale;
  std::array<Buffer, 2> q, att, olora, ofp8, oscale, partial, iq, iq_scale, wts, scores;
  Buffer score_sum, combined, list_ref, attn_out, index_scale_scratch, counts, cand_scratch, topk_scratch;
  DecodeScratch(int max_keys, const MirageV41IndexerOps& ops) {
    counts = Buffer(256);
    cand_scratch = Buffer(std::max<std::size_t>(256, ops.candidate_scratch_bytes(1, max_keys)));
    topk_scratch = Buffer(std::max<std::size_t>(256, ops.index_topk_scratch_bytes(1, max_keys)));
    flat = Buffer(20480 * 4);
    mixes = Buffer(24 * 4);
    pre = Buffer(16);
    post = Buffer(16);
    comb = Buffer(64);
    x = Buffer(5120 * 2);
    x_fp8 = Buffer(5120);
    x_scale = Buffer(160);
    q_a = Buffer(1280 * 2);
    qn = Buffer(1280 * 2);
    q_fp8 = Buffer(1280);
    q_scale = Buffer(40);
    kv_scale = Buffer(16);
    cin = Buffer(5120 * 4);
    comp_scale = Buffer(64);
    for (int r = 0; r < 2; ++r) {
      q[r] = Buffer(16384 * 2);
      att[r] = Buffer(16384 * 2);
      olora[r] = Buffer(4096 * 2);
      ofp8[r] = Buffer(4096);
      oscale[r] = Buffer(128);
      partial[r] = Buffer(5120 * 2);
      iq[r] = Buffer(2048 * 2);
      iq_scale[r] = Buffer(64);
      wts[r] = Buffer(64);
      scores[r] = Buffer(static_cast<std::size_t>(std::max(max_keys, 16384) + 8) * 2);
    }
    score_sum = Buffer(static_cast<std::size_t>(std::max(max_keys, 16384) + 8) * 2);
    combined = Buffer(641 * 1024);
    list_ref = Buffer(641 * 4);
    attn_out = Buffer(5120 * 2);
  }
};

// The Plugin's index_topk state (list + window offset, -1 padded) and its
// layer-20 candidate mask over the first c positions.
__global__ void decode_state_kernel(const int* list, const int* blocks, int position, int ratio, int* topk_state,
                                    unsigned char* candidate_state) {
  const int c = (position + 1) / ratio;
  const int offset = position == 0 ? 1 : 128;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tid < 512) topk_state[tid] = list[tid] >= 0 ? list[tid] + offset : -1;
  if (candidate_state == nullptr || blocks == nullptr) return;
  for (int t = tid; t < c; t += static_cast<int>(gridDim.x * blockDim.x)) {
    const int b = t / 8;
    int lo = 0, hi = 2048;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      const int v = blocks[mid];
      if (v >= 0 && v < b) lo = mid + 1;
      else hi = mid;
    }
    candidate_state[t] = lo < 2048 && blocks[lo] == b ? 1 : 0;
  }
}

__global__ void sum_bf16_scores(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(a[i]), __bfloat162float(b[i])));
}
// Gather the sparse KV rows of one decode query in list order (window slots
// oldest first, then the selected compressed rows); list_ref = identity with
// the decode's -1 entries.
__global__ void gather_rows(const uint4* ring, const uint4* kv_cache, const int* list, int position, int ratio,
                            uint4* combined, int* list_ref) {
  const int e = static_cast<int>(blockIdx.x);
  const int window = position == 0 ? 1 : 128;
  const int compressed = ratio == 0 ? 0 : min(512, (position + 1) / ratio);
  const uint4* source = nullptr;
  if (e < window) {
    const int q = position == 0 ? 0 : position - 127 + e;
    if (q >= 0) source = ring + static_cast<std::size_t>(q % 128) * 64;
  } else if (e < window + compressed) {
    source = kv_cache + static_cast<std::size_t>(list[e - window]) * 64;
  }
  if (threadIdx.x == 0) list_ref[e] = source != nullptr ? e : -1;
  if (source != nullptr) combined[static_cast<std::size_t>(e) * 64 + threadIdx.x] = source[threadIdx.x];
}

struct StepIO {
  const void* hc_in;        // bf16 [4][5120]
  const float* pre_in;      // fp32 [4]
  void* residual;           // bf16 [4][5120]
  float* next_pre;          // fp32 [4]
  float* ffn_post;          // fp32 [4]
  float* ffn_comb;          // fp32 [16]
  void* ffn_input;          // bf16 [5120]
  int* list;                // int32 [512] cross-layer list row of this position
  int* cand;                // int32 [2048] layer-20 candidate row of this position
};

void decode_step(Decode& d, const LayerWeights& w, ChainState& state, const float* rope_table, int p, const StepIO& io,
                 DecodeScratch& t, const MirageV41IndexerOps& ops, cudaStream_t s) {
  const Kind kind = kind_of(w.layer);
  d.set_stream(s);
  // Attention mHC; hc_pre + attn_norm; act_quant.
  d.mhc_mixes(io.hc_in, w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base, t.flat.as<float>(), t.mixes.as<float>(),
              t.pre.as<float>(), t.post.as<float>(), t.comb.as<float>(), s);
  d.pre(io.hc_in, io.pre_in, t.x.p, s);
  d.norm(t.x.p, w.attn_norm, t.x.p, 5120, s);
  d.quant(d.act_hidden, t.x.p, t.x_fp8.p, t.x_scale.p, 160, s);
  d.fp8(t.x_fp8.p, w.wq_a, t.q_a.p, t.x_scale.p, w.wq_a_scale, 1280, 5120, s);
  d.norm(t.q_a.p, w.q_norm, t.qn.p, 1280, s);
  d.quant(d.act_q_lora, t.qn.p, t.q_fp8.p, t.q_scale.p, 40, s);
  for (int r = 0; r < 2; ++r) d.fp8(t.q_fp8.p, w.wq_b[r], t.q[r].p, t.q_scale.p, w.wq_b_scale[r], 16384, 1280, s);
  auto* ring = state.rings.at(w.layer).as<unsigned char>();
  void* kv_slot = ring + static_cast<std::size_t>(p % 128) * 1024;
  d.fp8(t.x_fp8.p, w.wkv, kv_slot, t.x_scale.p, w.wkv_scale, 512, 5120, s);
  d.norm(kv_slot, w.kv_norm, kv_slot, 512, s);
  const float* table = kind.ratio == 0 ? nullptr : rope_table;
  for (int r = 0; r < 2; ++r) d.rope_step(t.q[r].p, table, p, 32, false, s);
  d.rope_step(kv_slot, table, p, 1, false, s);
  d.quant(d.act_kv, kv_slot, kv_slot, t.kv_scale.p, 16, s);
  // Compressor + index keys (KV sources).
  auto* kv_cache = state.kv.as<unsigned char>();
  auto* index_cache = state.index.as<unsigned char>();
  if (kind.kv_source) {
    int row = -1;
    if (kind.ratio == 2) {
      CUdeviceptr src = reinterpret_cast<CUdeviceptr>(t.x.p), dst = reinterpret_cast<CUdeviceptr>(t.cin.p);
      int n = 5120;
      d.launch(d.bf16_to_fp32, dim3(20), dim3(256), 0, s, {&src, &dst, &n});
      const int slot = p % 2;
      d.fp32_gemv(t.cin.p, w.comp_wkv, state.kv_tail.as<float>() + slot * 512, 512, 5120);
      d.fp32_gemv(t.cin.p, w.comp_wgate, state.score_tail.as<float>() + slot * 512, 512, 5120);
      if (p % 2 == 1) {
        row = p / 2;
        d.pool_step(state.kv_tail.as<float>(), state.score_tail.as<float>(), w.comp_norm,
                    kv_cache + static_cast<std::size_t>(row) * 1024, s);
      }
    } else {
      row = p;
      void* out = kv_cache + static_cast<std::size_t>(row) * 1024;
      d.bf16_gemv(t.x.p, w.comp_wkv, out, 512, 5120);
      d.norm(out, w.comp_norm, out, 512, s);
    }
    if (row >= 0) {
      void* comp = kv_cache + static_cast<std::size_t>(row) * 1024;
      void* key = index_cache + static_cast<std::size_t>(row) * 256;
      const int position = row * kind.ratio;
      d.bf16_gemv(comp, w.wk, key, 128, 512);
      d.norm(key, w.k_norm, key, 128, s);
      d.index_rope_step(key, rope_table, position, 1, s);
      d.quant(d.fp4_index, key, key, t.comp_scale.p, 4, s);
      d.rope_step(comp, rope_table, position, 1, false, s);
      d.quant(d.fp4_comp, comp, comp, t.comp_scale.p, 32, s);
    }
  }
  // Lists: index sources run V4's decode sequence (both rank partials, the BF16
  // all-reduce, [layer 20: candidate blocks], top-k); reuse layers read their
  // source's row of this position.
  if (kind.index_source) {
    const int c = (p + 1) / kind.ratio;
    const int stride = kind.uses_candidates ? 2048 * 8 : (c + 7) / 8 * 8;
    int* counts = t.counts.as<int>();
    if (kind.uses_candidates) CK(pf::count_blocks(io.cand, 1, counts + 1, s));
    for (int r = 0; r < 2; ++r) {
      d.fp8(t.q_fp8.p, w.iwq_b[r], t.iq[r].p, t.q_scale.p, w.iwq_b_scale[r], 2048, 1280, s);
      d.index_rope_step(t.iq[r].p, rope_table, p, 16, s);
      d.quant(d.fp4_index, t.iq[r].p, t.iq[r].p, t.iq_scale[r].p, 4, s, 16);
      d.bf16_gemv(t.x.p, w.wproj[r], t.wts[r].p, 16, 5120);
      if (kind.uses_candidates)
        CK(mirage_v41_indexer_partial_scores_candidates(t.iq[r].p, t.wts[r].p, 1, state.index.p, c, kind.ratio,
                                                        nullptr, p, io.cand, 2048, counts + 1, 2048, t.scores[r].p,
                                                        stride, s));
      else
        CK(mirage_v41_indexer_partial_scores(t.iq[r].p, t.wts[r].p, 1, state.index.p, c, kind.ratio, nullptr, p, 0,
                                             c, t.scores[r].p, stride, s));
    }
    const int n = kind.uses_candidates ? stride : c;
    if (n > 0) {
      sum_bf16_scores<<<(n + 255) / 256, 256, 0, s>>>(t.scores[0].as<__nv_bfloat16>(), t.scores[1].as<__nv_bfloat16>(),
                                                      t.score_sum.as<__nv_bfloat16>(), n);
      CK(cudaGetLastError());
    }
    if (kind.candidate_source) {
      CK(ops.candidate_blocks(t.score_sum.p, stride, 1, c, kind.ratio, nullptr, p, t.cand_scratch.p,
                              t.cand_scratch.bytes, io.cand, 2048, counts, s));
      CK(pf::pad_after_counts(io.cand, 2048, counts, 1, s));
    }
    CK(ops.index_topk(t.score_sum.p, stride, kind.uses_candidates ? io.cand : nullptr, 2048,
                      kind.uses_candidates ? counts + 1 : nullptr, 1, c, kind.ratio, nullptr, p, t.topk_scratch.p,
                      t.topk_scratch.bytes, io.list, 512, counts, s));
    CK(pf::pad_after_counts(io.list, 512, counts, 1, s));
    // The Plugin's per-step index-list / candidate-mask state (compared by the anchor only).
    decode_state_kernel<<<64, 256, 0, s>>>(io.list, kind.candidate_source ? io.cand : nullptr, p, kind.ratio,
                                           state.topk.as<int>(), kind.candidate_source ? state.cand.as<unsigned char>() : nullptr);
    CK(cudaGetLastError());
  }
  // Sparse attention over the gathered rows (list order), both ranks, two chunks.
  const int window = p == 0 ? 1 : 128;
  const int width = window + (kind.ratio == 0 ? 0 : std::min(512, (p + 1) / kind.ratio));
  gather_rows<<<width, 64, 0, s>>>(reinterpret_cast<const uint4*>(ring), reinterpret_cast<const uint4*>(kv_cache),
                                   io.list, p, kind.ratio, t.combined.as<uint4>(), t.list_ref.as<int>());
  CK(cudaGetLastError());
  for (int r = 0; r < 2; ++r) {
    for (int chunk = 0; chunk < 2; ++chunk)
      d.csa2_step(t.q[r].as<unsigned char>() + chunk * 16 * 1024, t.combined.p, w.sink[r] + chunk * 16,
                  t.list_ref.as<int>(), t.att[r].as<unsigned char>() + chunk * 16 * 1024, width, width, s);
    d.rope_step(t.att[r].p, table, p, 32, true, s);
    d.grouped_gemv(t.att[r].p, w.wo_a[r], t.olora[r].p);
    d.quant(d.act_o_lora, t.olora[r].p, t.ofp8[r].p, t.oscale[r].p, 128, s);
    d.fp8(t.ofp8[r].p, w.wo_b[r], t.partial[r].p, t.oscale[r].p, w.wo_b_scale[r], 5120, 4096, s);
  }
  {
    CUdeviceptr a = reinterpret_cast<CUdeviceptr>(t.partial[0].p), b = reinterpret_cast<CUdeviceptr>(t.partial[1].p),
                c = reinterpret_cast<CUdeviceptr>(t.attn_out.p);
    d.launch(d.sum_pair, dim3(20, 1), dim3(256), 0, s, {&a, &b, &c});
    CUdeviceptr v = reinterpret_cast<CUdeviceptr>(t.attn_out.p), res = reinterpret_cast<CUdeviceptr>(io.hc_in),
                po = reinterpret_cast<CUdeviceptr>(t.post.p), co = reinterpret_cast<CUdeviceptr>(t.comb.p),
                out = reinterpret_cast<CUdeviceptr>(io.residual);
    d.launch(d.hc_post, dim3(80, 1), dim3(256), 0, s, {&v, &res, &po, &co, &out});
  }
  // ffn_prepare: mixes of the residual -> next pre / post / comb; ffn_input.
  d.mhc_mixes(io.residual, w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, t.flat.as<float>(), t.mixes.as<float>(),
              io.next_pre, io.ffn_post, io.ffn_comb, s);
  d.pre(io.residual, t.pre.as<float>(), io.ffn_input, s);
  d.norm(io.ffn_input, w.ffn_norm, io.ffn_input, 5120, s);
}

// ------------------------------------------------- emulated TP2 collectives
__global__ void sum_into(const void* a, const void* b, void* out, std::size_t n, int dtype) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    if (dtype == 1) {
      static_cast<float*>(out)[i] = __fadd_rn(static_cast<const float*>(a)[i], static_cast<const float*>(b)[i]);
    } else {
      const float x = __bfloat162float(static_cast<const __nv_bfloat16*>(a)[i]);
      const float y = __bfloat162float(static_cast<const __nv_bfloat16*>(b)[i]);
      static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(__fadd_rn(x, y));
    }
  }
}

struct Tp2 {
  std::mutex m;
  std::condition_variable cv;
  int arrived = 0;
  unsigned generation = 0;
  std::array<void*, 2> data{};
  std::array<cudaEvent_t, 2> ready{}, summed{};
  std::array<Buffer, 2> scratch;
  std::size_t calls = 0, gathers = 0;
  explicit Tp2(std::size_t scratch_bytes) {
    for (int r = 0; r < 2; ++r) {
      CK(cudaEventCreateWithFlags(&ready[r], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&summed[r], cudaEventDisableTiming));
      scratch[r] = Buffer(scratch_bytes);
    }
  }
  ~Tp2() {
    for (int r = 0; r < 2; ++r) {
      cudaEventDestroy(ready[r]);
      cudaEventDestroy(summed[r]);
    }
  }
  void barrier() {
    std::unique_lock lock(m);
    const unsigned g = generation;
    if (++arrived == 2) {
      arrived = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return generation != g; });
    }
  }
};
struct RankHook {
  Tp2* tp;
  int rank;
};
bool emulated_all_reduce(void* opaque, void* data, std::size_t count, int dtype, cudaStream_t stream) {
  auto* h = static_cast<RankHook*>(opaque);
  Tp2& tp = *h->tp;
  const int r = h->rank, o = 1 - r;
  const std::size_t bytes = count * (dtype == 1 ? 4 : 2);
  if (bytes > tp.scratch[r].bytes) return false;
  tp.data[r] = data;
  if (cudaEventRecord(tp.ready[r], stream) != cudaSuccess) return false;
  tp.barrier();  // both pointers and both ready events are published
  if (cudaStreamWaitEvent(stream, tp.ready[o]) != cudaSuccess) return false;
  sum_into<<<1024, 256, 0, stream>>>(tp.data[0], tp.data[1], tp.scratch[r].p, count, dtype);
  if (cudaEventRecord(tp.summed[r], stream) != cudaSuccess) return false;
  tp.barrier();  // both ranks have read both inputs
  if (cudaStreamWaitEvent(stream, tp.summed[o]) != cudaSuccess) return false;
  if (r == 0) ++tp.calls;
  return cudaMemcpyAsync(data, tp.scratch[r].p, bytes, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

bool emulated_all_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  auto* h = static_cast<RankHook*>(opaque);
  Tp2& tp = *h->tp;
  const int r = h->rank, o = 1 - r;
  if (part_bytes % 4 != 0) return false;
  tp.data[r] = data;
  if (cudaEventRecord(tp.ready[r], stream) != cudaSuccess) return false;
  tp.barrier();  // both pointers and both ready events are published
  if (cudaStreamWaitEvent(stream, tp.ready[o]) != cudaSuccess) return false;
  // The other rank's part, from its buffer into the same place of ours.
  if (cudaMemcpyAsync(static_cast<unsigned char*>(data) + o * part_bytes,
                      static_cast<const unsigned char*>(tp.data[o]) + o * part_bytes, part_bytes,
                      cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
      cudaEventRecord(tp.summed[r], stream) != cudaSuccess)
    return false;
  tp.barrier();  // both copies are enqueued
  if (r == 0) ++tp.gathers;
  // Neither rank reuses its part before the other has copied it.
  return cudaStreamWaitEvent(stream, tp.summed[o]) == cudaSuccess;
}
// One rank of TP2 with the collectives left out (bench).
bool no_all_reduce(void*, void*, std::size_t, int, cudaStream_t) { return true; }
bool no_all_gather(void*, void*, std::size_t, cudaStream_t) { return true; }

// ----------------------------------------------------------- per-rank prefill
struct RankRows {
  Buffer hc, pre, ffn_input, ffn_post, ffn_comb, lists, cand, workspace;
};

MirageV41PrefillAttentionV1 attention_args(const LayerWeights& w, int rank, ChainState& st, const float* rope,
                                           RankRows& rows, int row0, int p0, int count, void* workspace,
                                           std::size_t workspace_bytes) {
  const Kind kind = kind_of(w.layer);
  MirageV41PrefillAttentionV1 a{};
  a.layer = w.layer;
  a.rank = rank;
  a.world = 2;
  a.position = p0;
  a.rows = count;
  a.hc = rows.hc.as<unsigned char>() + static_cast<std::size_t>(row0) * 40960;
  a.pre = rows.pre.as<float>() + static_cast<std::size_t>(row0) * 4;
  a.ffn_input = rows.ffn_input.as<unsigned char>() + static_cast<std::size_t>(row0) * 10240;
  a.ffn_post = rows.ffn_post.as<float>() + static_cast<std::size_t>(row0) * 4;
  a.ffn_comb = rows.ffn_comb.as<float>() + static_cast<std::size_t>(row0) * 16;
  a.lists = rows.lists.as<int>() + static_cast<std::size_t>(row0) * 512;
  a.candidates = rows.cand.as<int>() + static_cast<std::size_t>(row0) * 2048;
  a.hc_attn_fn = w.hc_attn_fn;
  a.hc_attn_scale = w.hc_attn_scale;
  a.hc_attn_base = w.hc_attn_base;
  a.attn_norm = w.attn_norm;
  a.wq_a = w.wq_a;
  a.wq_a_scale = w.wq_a_scale;
  a.q_norm = w.q_norm;
  a.wkv = w.wkv;
  a.wkv_scale = w.wkv_scale;
  a.kv_norm = w.kv_norm;
  a.rope = kind.ratio == 0 ? nullptr : rope;
  a.compressor_wkv = w.comp_wkv;
  a.compressor_wgate = w.comp_wgate;
  a.compressor_norm = w.comp_norm;
  a.index_wk = w.wk;
  a.index_k_norm = w.k_norm;
  a.hc_ffn_fn = w.hc_ffn_fn;
  a.hc_ffn_scale = w.hc_ffn_scale;
  a.hc_ffn_base = w.hc_ffn_base;
  a.ffn_norm = w.ffn_norm;
  a.wq_b = w.wq_b[rank];
  a.wq_b_scale = w.wq_b_scale[rank];
  a.attn_sink = w.sink[rank];
  a.wo_a = w.wo_a8[rank];
  a.wo_a_scale = w.wo_a_scale[rank];
  a.wo_b = w.wo_b[rank];
  a.wo_b_scale = w.wo_b_scale[rank];
  a.index_wq_b = w.iwq_b[0];  // both halves (the full tensors)
  a.index_wq_b_scale = w.iwq_b_scale[0];
  a.weights_proj = w.wproj[0];
  a.window = st.rings.at(w.layer).p;
  a.kv_cache = st.kv.p;
  a.index_cache = st.index.p;
  a.capacity = st.capacity;
  a.kv_tail = st.kv_tail.as<float>();
  a.score_tail = st.score_tail.as<float>();
  a.workspace = workspace;
  a.workspace_bytes = workspace_bytes;
  a.indexer = &test_ops();
  return a;
}

// The profile gate exercises the real wo(), including chunk-major addressing,
// both WO-A schedules and o_fp8's scale -> post-WO-A-quantized-output lifetime.
// Its independent reference is the admitted N512 in-place cubin followed by
// grouped cuBLAS on the BF16 fold and the existing WO-B decode reference.
void attention_profile_wo_gates(Gates& g, const MirageV41Prefill* k, Decode& d, cudaStream_t s) {
  using mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
  constexpr int max_rows = 33;
  Buffer w8(4096ULL * 4096), ws(128 * 128), wf(4096ULL * 4096 * 2);
  Buffer wb(5120ULL * 4096), wbs(160 * 128);
  Buffer input(max_rows * 16384ULL * 2), reference(input.bytes), actual(input.bytes);
  Buffer scales(max_rows * 512), packed(16384 * 2), ref_lora(max_rows * 4096ULL * 2);
  Buffer ref_fp8(max_rows * 4096), ref_scale(max_rows * 128), expected(max_rows * 5120ULL * 2);
  Buffer lora(ref_lora.bytes), fp8(ref_fp8.bytes), scale(ref_scale.bytes), partial(expected.bytes);
  Buffer partial32(max_rows * 5120ULL * 4), out(expected.bytes);
  Buffer gemm(pf::fp8_gemm_scratch_bytes(max_rows, 4096));
  rand_fp8(w8.p, 4096ULL * 4096, 811, 2.0F);
  rand_u8(ws.p, 128 * 128, 812, 118, 121);
  fold_wo_a(w8.p, ws.p, wf.p);
  rand_fp8(wb.p, 5120ULL * 4096, 813, 2.0F);
  rand_u8(wbs.p, 160 * 128, 814, 118, 121);
  rand_bf16(input.p, max_rows * 16384ULL, 815, -2.0F, 2.0F);
  CK(cudaDeviceSynchronize());
  for (int rows : {1, 2, 4, 8, 16, 33}) {
    const std::size_t input_bytes = static_cast<std::size_t>(rows) * 16384 * 2;
    for (auto profile : {V41AttentionProfile::september_v1, V41AttentionProfile::flash_1017_v1}) {
      CK(cudaMemcpyAsync(reference.p, input.p, input_bytes, cudaMemcpyDeviceToDevice, s));
      if (profile == V41AttentionProfile::flash_1017_v1)
        d.quant(d.act_kv, reference.p, reference.p, scales.p, 16, s, rows * 32);
      for (int r = 0; r < rows; ++r) {
        // Reference grouped GEMM wants token-major [4][4096]; production
        // wo() consumes [2][rows][8192] directly, without this test-only pack.
        for (int group = 0; group < 4; ++group)
          CK(cudaMemcpyAsync(packed.as<__nv_bfloat16>() + group * 4096,
                reference.as<__nv_bfloat16>() + (group / 2 * rows + r) * 8192 + group % 2 * 4096,
                4096 * 2, cudaMemcpyDeviceToDevice, s));
        d.grouped_gemv(packed.p, wf.p, ref_lora.as<__nv_bfloat16>() + r * 4096);
      }
      d.quant(d.act_o_lora, ref_lora.p, ref_fp8.p, ref_scale.p, 128, s, rows);
      for (int r = 0; r < rows; ++r)
        d.fp8(ref_fp8.as<unsigned char>() + r * 4096, wb.p,
               expected.as<__nv_bfloat16>() + r * 5120, ref_scale.as<unsigned char>() + r * 128,
               wbs.p, 5120, 4096, s);
      for (bool alias_partial : {false, true}) {
        CK(cudaMemcpyAsync(actual.p, input.p, input.bytes, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemsetAsync(fp8.p, 0xa5, fp8.bytes, s));
        pf::WoArgs a{};
        a.rows = rows; a.groups = 4; a.o = actual.p; a.wo_a = w8.p; a.wo_a_scale = ws.p;
        a.wo_b = wb.p; a.wo_b_scale = wbs.p; a.o_lora = lora.p; a.o_fp8 = fp8.p;
        a.o_scale = scale.p; a.partial = partial.p; a.partial32 = partial32.as<float>();
        a.gemm_scratch = gemm.p; a.out = alias_partial ? partial.p : out.p;
        a.attention_profile = profile;
        CK(pf::wo(*k, a, s));
        CK(cudaStreamSynchronize(s));
        const std::string label = "wo profile=" + std::to_string(static_cast<std::uint32_t>(profile)) +
            " rows=" + std::to_string(rows) + " alias_partial=" + std::to_string(alias_partial);
        g.compare(label + " attended", actual.p, reference.p, input_bytes);
        g.compare(label + " grouped WO-A", lora.p, ref_lora.p, static_cast<std::size_t>(rows) * 4096 * 2);
        g.compare(label + " reused o_fp8", fp8.p, ref_fp8.p, static_cast<std::size_t>(rows) * 4096, 1);
        g.compare(label + " WO-B", a.out, expected.p, static_cast<std::size_t>(rows) * 5120 * 2);
        g.compare(label + " attended tail", actual.as<unsigned char>() + input_bytes,
                  input.as<unsigned char>() + input_bytes, input.bytes - input_bytes);
        auto invalid = a;
        invalid.attention_profile = static_cast<V41AttentionProfile>(2);
        const auto before = download(actual.p, actual.bytes);
        g.record(label + " invalid WO profile", pf::wo(*k, invalid, s) == cudaErrorInvalidValue ? 0 : 1, 1);
        CK(cudaStreamSynchronize(s));
        g.record(label + " invalid WO leaves attended", download(actual.p, actual.bytes) == before ? 0 : 1, 1);
      }
    }
  }
  MirageV41PrefillAttentionV1 invalid{};
  invalid.layer = 0; invalid.world = 2; invalid.rows = 1; invalid.hc = actual.p;
  invalid.pre = partial32.as<float>(); invalid.workspace = actual.p;
  invalid.workspace_bytes = input.bytes;
  invalid.ffn_input = out.p; invalid.ffn_post = partial32.as<float>(); invalid.ffn_comb = partial32.as<float>();
  invalid.attention_profile = static_cast<V41AttentionProfile>(2);
  const auto before = download(actual.p, actual.bytes);
  g.record("public attention rejects unknown profile", mirage_v41_prefill_attention(k, &invalid, s) == cudaErrorInvalidValue ? 0 : 1, 1);
  CK(cudaStreamSynchronize(s));
  g.record("public attention rejects before mutation", download(actual.p, actual.bytes) == before ? 0 : 1, 1);
}

// --------------------------------------------------------------- components
// TP4 WO-A / WO-B (one rank of world 4: 2 o-groups, wo_b K = 2,048, the FP32
// all-reduce path): every row of pf::wo == the TP4 decode sequence of that row
// (src/plugin.cpp launch_attention_local: the 1017 Q/DQ over 16 heads,
// mirage_v41_wo_a_fp8_groups(2), the act_quant twin at 2,048 columns, the FP8
// M = 1 twin at K = 2,048; without hooks the FP32 widen / narrow is exact).
extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void*, const void*, void*, const void*,
                                                       const void*, int, int, cudaStream_t);
void tp4_wo_gates(Gates& g, const MirageV41Prefill* k, cudaStream_t s) {
  using mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
  constexpr int max_rows = 33, o_rows = 2048;
  Buffer w8(static_cast<std::size_t>(o_rows) * 4096), ws(o_rows / 32 * 128);
  Buffer wb(5120ULL * o_rows), wbs(160 * (o_rows / 32));
  Buffer input(max_rows * 8192ULL * 2), reference(input.bytes), actual(input.bytes);
  Buffer row_scales(512), ref_lora(max_rows * static_cast<std::size_t>(o_rows) * 2);
  Buffer ref_fp8(max_rows * static_cast<std::size_t>(o_rows)), ref_scale(max_rows * (o_rows / 32));
  Buffer expected(max_rows * 5120ULL * 2);
  Buffer lora(ref_lora.bytes), fp8(max_rows * 4096ULL), scale(max_rows * 128ULL), partial(expected.bytes);
  Buffer partial32(max_rows * 5120ULL * 4), out(expected.bytes);
  Buffer gemm(pf::fp8_gemm_scratch_bytes(max_rows, 4096));
  rand_fp8(w8.p, static_cast<std::size_t>(o_rows) * 4096, 911, 2.0F);
  rand_u8(ws.p, o_rows / 32 * 128, 912, 118, 121);
  rand_fp8(wb.p, 5120ULL * o_rows, 913, 2.0F);
  rand_u8(wbs.p, 160 * (o_rows / 32), 914, 118, 121);
  rand_bf16(input.p, max_rows * 8192ULL, 915, -2.0F, 2.0F);
  CK(cudaDeviceSynchronize());
  for (int rows : {1, 2, 4, 8, 16, 33}) {
    const std::size_t input_bytes = static_cast<std::size_t>(rows) * 8192 * 2;
    for (auto profile : {V41AttentionProfile::september_v1, V41AttentionProfile::flash_1017_v1}) {
      CK(cudaMemcpyAsync(reference.p, input.p, input_bytes, cudaMemcpyDeviceToDevice, s));
      for (int r = 0; r < rows; ++r) {  // the decode, one row at a time
        auto* x = reference.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 8192;
        auto* y = ref_lora.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * o_rows;
        auto* q8 = ref_fp8.as<unsigned char>() + static_cast<std::size_t>(r) * o_rows;
        auto* sc = ref_scale.as<unsigned char>() + static_cast<std::size_t>(r) * (o_rows / 32);
        CK(mirage_v41_attention_input_quant_heads(x, row_scales.p, 1, 16, static_cast<std::uint32_t>(profile), s));
        CK(mirage_v41_wo_a_fp8_groups(x, w8.p, ws.p, y, 2, s));
        CK(mirage_v41_act_quant(y, q8, sc, 1, o_rows, s));
        CK(mirage_deepseek_v41_fp8_gemv_m1(q8, wb.p, expected.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 5120,
                                           sc, wbs.p, 5120, o_rows, s));
      }
      CK(cudaMemcpyAsync(actual.p, input.p, input_bytes, cudaMemcpyDeviceToDevice, s));
      pf::WoArgs a{};
      a.rows = rows; a.groups = 2; a.o = actual.p; a.wo_a = w8.p; a.wo_a_scale = ws.p;
      a.wo_b = wb.p; a.wo_b_scale = wbs.p; a.o_lora = lora.p; a.o_fp8 = fp8.p;
      a.o_scale = scale.p; a.partial = partial.p; a.partial32 = partial32.as<float>();
      a.gemm_scratch = gemm.p; a.out = out.p;
      a.attention_profile = profile;
      CK(pf::wo(*k, a, s));
      CK(cudaStreamSynchronize(s));
      const std::string label = "TP4 wo profile=" + std::to_string(static_cast<std::uint32_t>(profile)) +
          " rows=" + std::to_string(rows);
      g.compare(label + " attended (16-head Q/DQ)", actual.p, reference.p, input_bytes);
      g.compare(label + " WO-A (2 groups)", lora.p, ref_lora.p, static_cast<std::size_t>(rows) * o_rows * 2);
      g.compare(label + " WO-B (K 2048, FP32 path)", out.p, expected.p, static_cast<std::size_t>(rows) * 5120 * 2);
    }
  }
}

// P2 wo_a prefill tile (gemvx_fp8, MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES): the
// staged-scale tile against the P1 tile bit for bit in both serving layouts (world 4: 2
// groups of o chunk 0, ldx 8192; world 2: 4 groups, ldx 16384), scales covering
// UE8M0 0 / 1 / 254 / 255 (NaN), rows around the 48-row tile and the
// 32-output scale block; bench (rows list): both tiles, the serving pair of
// launches (world 4), median of 9.
void wo_a_tile_gates(Gates* g, const std::vector<int>& bench_rows) {
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const std::vector<int> gate_rows = {9, 17, 47, 48, 49, 97, 300, 1000, 4096};
  int max_rows = 4096;
  for (int r : bench_rows) max_rows = std::max(max_rows, r);
  Buffer w8(4096ULL * 4096), ws(128 * 128), x(static_cast<std::size_t>(max_rows) * 16384 * 2);
  const std::size_t ybytes = static_cast<std::size_t>(max_rows) * 4096 * 2;
  Buffer y_old(ybytes), y_new(ybytes);
  rand_fp8(w8.p, 4096ULL * 4096, 41, 2.0F);
  rand_u8(ws.p, 128 * 128, 42, 100, 140);
  {
    std::vector<unsigned char> special(128 * 128);
    CK(cudaMemcpy(special.data(), ws.p, special.size(), cudaMemcpyDeviceToHost));
    special[5] = 0;
    special[128 * 31 + 127] = 1;
    special[128 * 77 + 3] = 254;
    if (g != nullptr) special[128 * 40 + 7] = 255;  // a NaN block (gates only)
    CK(cudaMemcpy(ws.p, special.data(), special.size(), cudaMemcpyHostToDevice));
  }
  rand_bf16(x.p, static_cast<std::size_t>(max_rows) * 16384, 43, -2.0F, 2.0F);
  auto run = [&](bool tile2, int groups, int rows, void* y) {
    if (setenv("MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES", tile2 ? "1" : "0", 1) != 0) throw std::runtime_error("setenv");
    const int ldx = groups == 2 ? 8192 : 16384, ldy = groups * 1024;
    for (int gidx = 0; gidx < groups; ++gidx)
      CK(pf::gemvx_fp8(x.as<__nv_bfloat16>() + gidx * 4096, ldx,
                       w8.as<unsigned char>() + static_cast<std::size_t>(gidx) * 1024 * 4096,
                       ws.as<unsigned char>() + static_cast<std::size_t>(gidx) * 32 * 128, 128,
                       static_cast<__nv_bfloat16*>(y) + gidx * 1024, ldy, rows, 1024, 4096, s));
  };
  if (g != nullptr)
    for (int groups : {2, 4})
      for (int rows : gate_rows) {
        CK(cudaMemsetAsync(y_old.p, 0xff, ybytes, s));
        CK(cudaMemsetAsync(y_new.p, 0x00, ybytes, s));
        run(false, groups, rows, y_old.p);
        run(true, groups, rows, y_new.p);
        CK(cudaStreamSynchronize(s));
        g->compare("wo_a staged-scale tile vs P1 tile groups=" + std::to_string(groups) +
                       " rows=" + std::to_string(rows),
                   y_new.p, y_old.p, static_cast<std::size_t>(rows) * groups * 1024 * 2);
      }
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int rows : bench_rows) {
    double ms[2]{};
    for (int tile2 = 0; tile2 < 2; ++tile2) {
      run(tile2 != 0, 2, rows, tile2 ? y_new.p : y_old.p);
      std::vector<double> t;
      for (int rep = 0; rep < 9; ++rep) {
        CK(cudaEventRecord(a, s));
        run(tile2 != 0, 2, rows, tile2 ? y_new.p : y_old.p);
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float v = 0;
        CK(cudaEventElapsedTime(&v, a, b));
        t.push_back(v);
      }
      std::sort(t.begin(), t.end());
      ms[tile2] = t[t.size() / 2];
    }
    const double gflop = 2.0 * rows * 2048 * 4096 * 1e-9;
    const auto ya = download(y_old.p, static_cast<std::size_t>(rows) * 2048 * 2),
               yb = download(y_new.p, static_cast<std::size_t>(rows) * 2048 * 2);
    std::printf("bench-wo-a rows=%d (world 4, 2 x 1024 x 4096): P1 tile %.3f ms (%.2f TFLOPS), staged scales %.3f ms "
                "(%.2f TFLOPS), x%.2f, outputs %s\n",
                rows, ms[0], gflop / ms[0], ms[1], gflop / ms[1], ms[0] / ms[1], ya == yb ? "equal" : "DIFFER");
    std::fflush(stdout);
  }
  unsetenv("MIRAGE_V41_PREFILL_WO_A_SMEM_SCALES");
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  CK(cudaStreamDestroy(s));
}

// K1 tile 2 (cuda/prefill_gemvx_v41.cu tile2_kernel): MIRAGE_V41_WO_A_TILE=2 (gemvx_fp8, wo_a) and
// MIRAGE_V41_COMPRESSOR_TILE=2 (gemvx fp32 W Tx 32, the ratio-2 compressor) against today's kernels
// (the staged-scale tile, gemvx_fast), zero tolerance on every byte of y including two guard rows past
// the last row (both start from the same fill), for every data set x row count:
//   sets   random   x U[-2, 2), W rand_fp8(2) / U[-0.05, 0.05), UE8M0 100..140 + 0 / 1 / 254 / 255;
//          wide     x and W over +-2^24 (fp32 W: +-2^30) of exponents with random mantissas, 1/64 +-0,
//                   1/64 subnormals, every finite E4M3 code (subnormals, -0), UE8M0 96..160 + 0 / 1 /
//                   9 / 10 / 200 / 246 / 247 / 254 (W * s overflows to Inf in the fold);
//          special  wide + Inf / NaN in x (2^-15 each) and NaN codes in W (2^-14) + a NaN scale block;
//          cancel   x = +-2^20 (1 + u / 8) alternating in sign every 32 elements (each chain's partial sums
//                   swing between ~2^20 |w| and ~0), W equal on k and k + 32 inside each 64-block,
//                   scale 127;
//   rows   1..64 (every residue of the 48-row tile), the tile / raster-group edges up to 4,096;
//          --wo-a-tile=all: every row count 1..4,096 (special set, world-4 wo_a + the compressor).
// wo_a runs both serving layouts (world 4: 2 groups, ldx 8192; world 2: 4 groups, ldx 16384), the
// compressor one 512 x 5120 matrix. A capture of each switch setting checks which kernel ran.
// bench_rows: old vs tile 2 per kernel (median of 9; wo_a = the world-4 pair of launches).
namespace k1 {
__device__ __forceinline__ unsigned short bf16_bits_of(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
// mode 1 / 2 / 3 operand bits (mode 0 uses the shared uniform fills).
__device__ unsigned short wide_bf16(std::uint64_t h, bool special) {
  const unsigned sign = static_cast<unsigned>(h >> 63) << 15;
  const unsigned kind = static_cast<unsigned>(h >> 20) & 63U;
  const unsigned mant = static_cast<unsigned>(h >> 40) & 0x7fU;
  if (special) {
    const unsigned rare = static_cast<unsigned>(h >> 44) & 0x7fffU;
    if (rare == 1) return static_cast<unsigned short>(sign | 0x7f80U);                   // +-Inf
    if (rare == 2) return static_cast<unsigned short>(sign | 0x7fc0U | (mant & 0x3fU));  // NaN
  }
  if (kind == 0) return static_cast<unsigned short>(sign);                                // +-0
  if (kind == 1) return static_cast<unsigned short>(sign | (mant == 0 ? 1U : mant));      // subnormal
  const unsigned exponent = 103U + static_cast<unsigned>((h >> 8) % 49U);                 // 2^-24 .. 2^24
  return static_cast<unsigned short>(sign | (exponent << 7) | mant);
}
__global__ void fill_x(__nv_bfloat16* p, std::size_t n, std::uint64_t seed, int mode) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::uint64_t h = mix64(seed * 0x100000001b3ULL + i);
    unsigned short bits;
    if (mode == 3) {
      const float u = static_cast<float>(h >> 40) * (1.0F / 16777216.0F);
      const float v = 1048576.0F * (1.0F + u / 8.0F);
      bits = bf16_bits_of(((i >> 5) & 1U) != 0 ? -v : v);
    } else {
      bits = wide_bf16(h, mode == 2);
    }
    p[i] = __ushort_as_bfloat16(bits);
  }
}
// E4M3 W [rows][k] row-major: mode 1 every finite code, mode 2 + NaN codes (2^-14), mode 3 equal codes
// on k and k + 32 inside each 64-block (finite).
__global__ void fill_w8(unsigned char* p, std::size_t n, int k, std::uint64_t seed, int mode) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    std::size_t key = i;
    if (mode == 3) key = (i / static_cast<std::size_t>(k)) * static_cast<std::size_t>(k) + (i % k) / 64 * 64 + (i % 32);
    const std::uint64_t h = mix64(seed * 0x9e3779b97f4a7c15ULL + key);
    unsigned code = static_cast<unsigned>(h % 254U);  // 0x00..0x7e, then 0x80..0xfe
    code = code < 127U ? code : code + 1U;
    if (mode == 2 && ((h >> 32) & 0x3fffU) == 0) code = (h >> 50) & 1U ? 0xffU : 0x7fU;
    p[i] = static_cast<unsigned char>(code);
  }
}
// fp32 W: mode 1 wide (+-2^-30 .. 2^30, 1/64 +-0, 1/64 subnormal), mode 2 + Inf / NaN (2^-14 each),
// mode 3 equal on k and k + 32 inside each 64-block (moderate magnitudes).
__global__ void fill_w32(float* p, std::size_t n, int k, std::uint64_t seed, int mode) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    std::size_t key = i;
    if (mode == 3) key = (i / static_cast<std::size_t>(k)) * static_cast<std::size_t>(k) + (i % k) / 64 * 64 + (i % 32);
    const std::uint64_t h = mix64(seed * 0xbf58476d1ce4e5b9ULL + key);
    const unsigned sign = static_cast<unsigned>(h >> 63) << 31;
    const unsigned mant = static_cast<unsigned>(h >> 9) & 0x7fffffU;
    const unsigned kind = static_cast<unsigned>(h >> 2) & 63U;
    unsigned bits;
    if (mode == 3) {
      bits = sign | ((120U + static_cast<unsigned>((h >> 33) % 8U)) << 23) | mant;
    } else if (mode == 2 && ((h >> 34) & 0x3fffU) == 1) {
      bits = sign | 0x7f800000U;
    } else if (mode == 2 && ((h >> 34) & 0x3fffU) == 2) {
      bits = sign | 0x7fc00000U | (mant & 0x3fffffU);
    } else if (kind == 0) {
      bits = sign;
    } else if (kind == 1) {
      bits = sign | (mant == 0 ? 1U : mant);
    } else {
      bits = sign | ((97U + static_cast<unsigned>((h >> 33) % 61U)) << 23) | mant;
    }
    p[i] = __uint_as_float(bits);
  }
}
__global__ void count_diff(const unsigned char* a, const unsigned char* b, std::size_t n,
                           unsigned long long* out) {  // out[0] = mismatching bytes, out[1] = first index
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    if (a[i] != b[i]) {
      atomicAdd(&out[0], 1ULL);
      atomicMin(&out[1], static_cast<unsigned long long>(i));
    }
}
// Mangled name of the one kernel `launch` enqueues (captured, not run).
std::string captured_kernel(cudaStream_t s, const std::function<void()>& launch) {
  cudaGraph_t graph{};
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  launch();
  CK(cudaStreamEndCapture(s, &graph));
  std::size_t count = 0;
  CK(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  if (count != 0) CK(cudaGraphGetNodes(graph, nodes.data(), &count));
  std::string names;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type{};
    CK(cudaGraphNodeGetType(node, &type));
    if (type != cudaGraphNodeTypeKernel) continue;
    CUDA_KERNEL_NODE_PARAMS params{};
    CK(cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params));
    const char* name = nullptr;
    if (params.func != nullptr) cuFuncGetName(&name, params.func);
    if (name == nullptr && params.kern != nullptr) cuKernelGetName(&name, params.kern);
    names += std::string(names.empty() ? "" : ",") + (name != nullptr ? name : "?");
  }
  CK(cudaGraphDestroy(graph));
  return names;
}
}  // namespace k1

void tile2_gates(Gates* g, bool sweep, const std::vector<int>& bench_rows) {
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::vector<int> rows_list;
  if (sweep) {
    for (int r = 1; r <= 4096; ++r) rows_list.push_back(r);
  } else if (g != nullptr) {
    for (int r = 1; r <= 64; ++r) rows_list.push_back(r);
    for (int r : {65, 95, 96, 97, 127, 128, 129, 143, 144, 145, 191, 192, 193, 255, 256, 257, 300, 383, 384, 385,
                  431, 432, 433, 511, 512, 513, 767, 768, 769, 1000, 1023, 1024, 1025, 1535, 1536, 1537, 2047, 2048,
                  2049, 3001, 3071, 3072, 3073, 4095, 4096})
      rows_list.push_back(r);
  }
  int max_rows = 4096;
  for (int r : bench_rows) max_rows = std::max(max_rows, r);
  constexpr int kGuard = 2;
  const std::size_t xrows = static_cast<std::size_t>(max_rows) + kGuard;
  // wo_a: W [4 groups x 1024][4096] E4M3, scales [128][128], x [rows][16384] bf16, y [rows][4096] bf16.
  // compressor: W [512][5120] fp32, x [rows][5120] bf16, y [rows][512] fp32.
  Buffer w8(4096ULL * 4096), ws(128 * 128), xa(xrows * 16384 * 2), w32(512ULL * 5120 * 4), xc(xrows * 5120 * 2);
  const std::size_t ya_bytes = xrows * 4096 * 2, yc_bytes = xrows * 512 * 4;
  Buffer ya_old(ya_bytes), ya_new(ya_bytes), yc_old(yc_bytes), yc_new(yc_bytes), diff(16);
  const auto set_switch = [](const char* name, bool tile2) {
    if (setenv(name, tile2 ? "2" : "1", 1) != 0) throw std::runtime_error("setenv");
  };
  const auto run_wo_a = [&](bool tile2, int groups, int rows, void* y) {
    set_switch("MIRAGE_V41_WO_A_TILE", tile2);
    const int ldx = groups == 2 ? 8192 : 16384, ldy = groups * 1024;
    for (int gidx = 0; gidx < groups; ++gidx)
      CK(pf::gemvx_fp8(xa.as<__nv_bfloat16>() + gidx * 4096, ldx,
                       w8.as<unsigned char>() + static_cast<std::size_t>(gidx) * 1024 * 4096,
                       ws.as<unsigned char>() + static_cast<std::size_t>(gidx) * 32 * 128, 128,
                       static_cast<__nv_bfloat16*>(y) + gidx * 1024, ldy, rows, 1024, 4096, s));
  };
  const auto run_comp = [&](bool tile2, int rows, void* y) {
    set_switch("MIRAGE_V41_COMPRESSOR_TILE", tile2);
    CK(pf::gemvx(xc.p, 5120, w32.p, true, y, 512, false, rows, 512, 5120, 32, s));
  };
  const auto compare = [&](const std::string& name, const Buffer& a, const Buffer& b, std::size_t bytes) {
    const unsigned long long init[2] = {0, ~0ULL};
    CK(cudaMemcpyAsync(diff.p, init, sizeof(init), cudaMemcpyHostToDevice, s));
    k1::count_diff<<<kFillGrid, 256, 0, s>>>(a.as<unsigned char>(), b.as<unsigned char>(), bytes,
                                             diff.as<unsigned long long>());
    CK(cudaGetLastError());
    unsigned long long out[2]{};
    CK(cudaMemcpyAsync(out, diff.p, sizeof(out), cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    g->record(name, static_cast<std::size_t>(out[0]), bytes,
              out[0] == 0 ? "" : "(first at byte " + std::to_string(out[1]) + ")");
  };
  struct Set {
    const char* name;
    int mode;
  };
  const std::vector<Set> sets = sweep ? std::vector<Set>{{"special", 2}}
                                      : std::vector<Set>{{"random", 0}, {"wide", 1}, {"special", 2}, {"cancel", 3}};
  const auto load = [&](const Set& set) {
    if (set.mode == 0) {
      rand_fp8(w8.p, 4096ULL * 4096, 41, 2.0F);
      rand_bf16(xa.p, xrows * 16384, 43, -2.0F, 2.0F);
      rand_f32(w32.p, 512ULL * 5120, 11, -0.05F, 0.05F);
      rand_bf16(xc.p, xrows * 5120, 12, -2.0F, 2.0F);
    } else {
      k1::fill_w8<<<kFillGrid, 256>>>(w8.as<unsigned char>(), 4096ULL * 4096, 4096, 51 + set.mode, set.mode);
      k1::fill_x<<<kFillGrid, 256>>>(xa.as<__nv_bfloat16>(), xrows * 16384, 53 + set.mode, set.mode);
      k1::fill_w32<<<kFillGrid, 256>>>(w32.as<float>(), 512ULL * 5120, 5120, 55 + set.mode, set.mode);
      k1::fill_x<<<kFillGrid, 256>>>(xc.as<__nv_bfloat16>(), xrows * 5120, 57 + set.mode, set.mode);
      CK(cudaGetLastError());
    }
    std::vector<unsigned char> scale(128 * 128);
    std::mt19937_64 rng(61 + set.mode);
    for (auto& v : scale)
      v = static_cast<unsigned char>(set.mode == 3 ? 127 : set.mode == 0 ? 100 + rng() % 41 : 96 + rng() % 65);
    if (set.mode != 3) {
      // Specials in both groups of every wo_a layout (group g owns scale rows 32 g .. 32 g + 31).
      const int specials[] = {0, 1, 254, 9, 10, 200, 246, 247};
      for (int i = 0; i < 8; ++i)
        for (int group = 0; group < 4; ++group)
          scale[(32 * group + (5 * i + 3) % 32) * 128 + (17 * i + 5) % 128] =
              static_cast<unsigned char>(set.mode == 0 && i > 2 ? 100 + i : specials[i]);
      if (set.mode != 1)
        for (int group = 0; group < 4; ++group) scale[(32 * group + 8) * 128 + 7] = 255;  // a NaN block
    }
    CK(cudaMemcpy(ws.p, scale.data(), scale.size(), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
  };
  if (g != nullptr) {
    for (const Set& set : sets) {
      load(set);
      for (int rows : rows_list) {
        const std::string tag = std::string(" ") + set.name + " rows=" + std::to_string(rows);
        for (int groups : sweep ? std::vector<int>{2} : std::vector<int>{2, 4}) {
          const std::size_t bytes = (static_cast<std::size_t>(rows) + kGuard) * groups * 1024 * 2;
          CK(cudaMemsetAsync(ya_old.p, 0x7b, bytes, s));
          CK(cudaMemsetAsync(ya_new.p, 0x7b, bytes, s));
          run_wo_a(false, groups, rows, ya_old.p);
          run_wo_a(true, groups, rows, ya_new.p);
          compare("K1 wo_a tile 2 vs tile groups=" + std::to_string(groups) + tag, ya_new, ya_old, bytes);
        }
        const std::size_t bytes = (static_cast<std::size_t>(rows) + kGuard) * 512 * 4;
        CK(cudaMemsetAsync(yc_old.p, 0x7b, bytes, s));
        CK(cudaMemsetAsync(yc_new.p, 0x7b, bytes, s));
        run_comp(false, rows, yc_old.p);
        run_comp(true, rows, yc_new.p);
        compare("K1 compressor tile 2 vs gemvx_fast" + tag, yc_new, yc_old, bytes);
      }
    }
    // The switches select the kernels they name.
    for (int tile2 = 0; tile2 < 2; ++tile2) {
      const std::string a = k1::captured_kernel(s, [&] { run_wo_a(tile2 != 0, 2, 300, ya_new.p); }),
                        c = k1::captured_kernel(s, [&] { run_comp(tile2 != 0, 300, yc_new.p); });
      const bool ok = (a.find("tile2_kernel") != std::string::npos) == (tile2 != 0) &&
                      (c.find("tile2_kernel") != std::string::npos) == (tile2 != 0) &&
                      (tile2 != 0 || (a.find("tile_kernel") != std::string::npos &&
                                      c.find("gemvx_fast") != std::string::npos));
      g->record(std::string("K1 switches select ") + (tile2 ? "tile 2" : "today's kernels"), ok ? 0 : 1, 1,
                ok ? "" : "(wo_a: " + a + "; compressor: " + c + ")");
    }
  }
  if (!bench_rows.empty()) {
    load(sets.front());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    const auto time = [&](const std::function<void()>& launch) {
      launch();
      std::vector<double> t;
      for (int rep = 0; rep < 9; ++rep) {
        CK(cudaEventRecord(a, s));
        launch();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float v = 0;
        CK(cudaEventElapsedTime(&v, a, b));
        t.push_back(v);
      }
      std::sort(t.begin(), t.end());
      return t[t.size() / 2];
    };
    for (int rows : bench_rows) {
      const double ma = time([&] { run_wo_a(false, 2, rows, ya_old.p); }),
                   mb = time([&] { run_wo_a(true, 2, rows, ya_new.p); }),
                   mc = time([&] { run_comp(false, rows, yc_old.p); }),
                   md = time([&] { run_comp(true, rows, yc_new.p); });
      const double fa = 2.0 * rows * 2048 * 4096 * 1e-9, fc = 2.0 * rows * 512 * 5120 * 1e-9;
      const bool eqa = download(ya_old.p, static_cast<std::size_t>(rows) * 2048 * 2) ==
                       download(ya_new.p, static_cast<std::size_t>(rows) * 2048 * 2);
      const bool eqc = download(yc_old.p, static_cast<std::size_t>(rows) * 512 * 4) ==
                       download(yc_new.p, static_cast<std::size_t>(rows) * 512 * 4);
      std::printf("bench-tile2 rows=%d wo_a (world 4, 2 x 1024 x 4096): tile %.3f ms (%.2f TFLOPS), tile 2 %.3f ms "
                  "(%.2f TFLOPS), x%.2f, %s | compressor gemvx (512 x 5120 fp32 W, one matrix): gemvx_fast %.3f ms "
                  "(%.2f TFLOPS), tile 2 %.3f ms (%.2f TFLOPS), x%.2f, %s\n",
                  rows, ma, fa / ma, mb, fa / mb, ma / mb, eqa ? "equal" : "DIFFER", mc, fc / mc, md, fc / md, mc / md,
                  eqc ? "equal" : "DIFFER");
      std::fflush(stdout);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
  }
  unsetenv("MIRAGE_V41_WO_A_TILE");
  unsetenv("MIRAGE_V41_COMPRESSOR_TILE");
  CK(cudaStreamDestroy(s));
}

void component_gates(Gates& g, const MirageV41Prefill* k, Decode& d, bool quick) {
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  d.set_stream(s);
  attention_profile_wo_gates(g, k, d, s);
  tp4_wo_gates(g, k, s);
  const std::vector<int> row_counts = joint_components ? std::vector<int>{1,2,3,4,8} : quick ? std::vector<int>{1, 37, 300} : std::vector<int>{1, 37, 300, 4096};
  const int max_rows = row_counts.back();
  // gemvx twins vs cuBLAS n = 1 per row.
  struct Shape {
    const char* name;
    int outputs, k, tx;
    bool w32, y16;
  };
  const Shape shapes[] = {{"gemvx compressor fp32 512x5120 Tx32", 512, 5120, 32, true, false},
                          {"gemvx ratio-1 wkv bf16 512x5120 Tx16", 512, 5120, 16, false, true},
                          {"gemvx index wk 128x512 Tx32 V16", 128, 512, 0, false, true},
                          {"gemvx weights_proj 16x5120 Tx32", 16, 5120, 32, false, true},
                          {"gemvx weights_proj 16x5120 Tx32 (again)", 16, 5120, 32, false, true},
                          // TP4: one rank's 8 index heads (the decode's cuBLAS m = 8 call)
                          {"gemvx weights_proj 8x5120 Tx32 (TP4)", 8, 5120, 32, false, true}};
  for (const Shape& sh : shapes) {
    Buffer w(static_cast<std::size_t>(sh.outputs) * sh.k * (sh.w32 ? 4 : 2));
    Buffer x(static_cast<std::size_t>(max_rows) * sh.k * 2), x32(static_cast<std::size_t>(max_rows) * sh.k * 4);
    const std::size_t ybytes = static_cast<std::size_t>(max_rows) * sh.outputs * (sh.y16 ? 2 : 4);
    Buffer y_ref(ybytes), y(ybytes);
    if (sh.w32) rand_f32(w.p, static_cast<std::size_t>(sh.outputs) * sh.k, 11, -0.05F, 0.05F);
    else rand_bf16(w.p, static_cast<std::size_t>(sh.outputs) * sh.k, 11, -0.05F, 0.05F);
    rand_bf16(x.p, static_cast<std::size_t>(max_rows) * sh.k, 12, -2.0F, 2.0F);
    CK(pf::bf16_to_fp32(x.p, x32.as<float>(), static_cast<long long>(max_rows) * sh.k, s));
    for (int r = 0; r < max_rows; ++r) {
      const float alpha = 1.0F, beta = 0.0F;
      if (sh.w32)
        CB(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, sh.outputs, 1, sh.k, &alpha, w.p, CUDA_R_32F, sh.k,
                        x32.as<float>() + static_cast<std::size_t>(r) * sh.k, CUDA_R_32F, sh.k, &beta,
                        y_ref.as<float>() + static_cast<std::size_t>(r) * sh.outputs, CUDA_R_32F, sh.outputs,
                        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
      else if (sh.outputs == 1024)
        CB(cublasGemmStridedBatchedEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, 1024, 1, 4096, &alpha, w.p, CUDA_R_16BF, 4096,
                                      0, x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 4096, CUDA_R_16BF, 4096,
                                      4096, &beta, y_ref.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 1024,
                                      CUDA_R_16BF, 1024, 1024, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      else
        CB(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, sh.outputs, 1, sh.k, &alpha, w.p, CUDA_R_16BF, sh.k,
                        x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * sh.k, CUDA_R_16BF, sh.k, &beta,
                        y_ref.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * sh.outputs, CUDA_R_16BF, sh.outputs,
                        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    }
    for (int rows : row_counts) {
      CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
      if (sh.tx == 0)
        CK(pf::gemvx_v16(x.p, sh.k, w.p, y.p, sh.outputs, rows, sh.outputs, sh.k, s));
      else
        CK(pf::gemvx(x.p, sh.k, w.p, sh.w32, y.p, sh.outputs, sh.y16, rows, sh.outputs, sh.k, sh.tx, s));
      CK(cudaStreamSynchronize(s));
      g.compare(std::string(sh.name) + " rows=" + std::to_string(rows), y.p, y_ref.p,
                static_cast<std::size_t>(rows) * sh.outputs * (sh.y16 ? 2 : 4), sh.y16 ? 2 : 4);
    }
    // M10-3: the compressor's few-row gemvx (1..8 rows; one matrix, and the
    // ratio-2 pair: the same W twice, both outputs) vs the same cuBLAS rows.
    if (sh.outputs == 512 && max_rows >= 8) {
      Buffer y2(ybytes);
      for (int rows = 1; rows <= 8; ++rows) {
        CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
        CK(cudaMemsetAsync(y2.p, 0xee, ybytes, s));
        CK(pf::gemvx_rows(x.p, sh.k, w.p, nullptr, sh.w32, y.p, nullptr, sh.outputs, sh.y16, rows, sh.outputs, sh.k,
                          sh.tx, s));
        CK(cudaStreamSynchronize(s));
        const auto bytes = static_cast<std::size_t>(rows) * sh.outputs * (sh.y16 ? 2 : 4);
        g.compare(std::string(sh.name) + " gemvx_rows rows=" + std::to_string(rows), y.p, y_ref.p, bytes,
                  sh.y16 ? 2 : 4);
        CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
        CK(pf::gemvx_rows(x.p, sh.k, w.p, w.p, sh.w32, y.p, y2.p, sh.outputs, sh.y16, rows, sh.outputs, sh.k, sh.tx,
                          s));
        CK(cudaStreamSynchronize(s));
        g.compare(std::string(sh.name) + " gemvx_rows pair[0] rows=" + std::to_string(rows), y.p, y_ref.p, bytes,
                  sh.y16 ? 2 : 4);
        g.compare(std::string(sh.name) + " gemvx_rows pair[1] rows=" + std::to_string(rows), y2.p, y_ref.p, bytes,
                  sh.y16 ? 2 : 4);
      }
    }
    // L1: the verify span's Indexer weights_proj on the few-row gemvx (Tx 32,
    // bf16 W): one share (8 outputs, the decode's cuBLAS m = 8 call per row) and
    // all four TP4 shares in one launch (32 outputs, output split into the
    // per-share [rows][8] arrays at a share stride) vs the per-share cuBLAS rows.
    if (sh.outputs == 8 && sh.tx == 32 && !sh.w32 && max_rows >= 8) {
      constexpr int kShares = 4, kStride = 8 * 8 + 24;  // share stride (elements) > rows * 8: gaps stay poisoned
      Buffer w4(static_cast<std::size_t>(kShares) * 8 * sh.k * 2);
      rand_bf16(w4.p, static_cast<std::size_t>(kShares) * 8 * sh.k, 15, -0.05F, 0.05F);
      Buffer ref4(static_cast<std::size_t>(kShares) * kStride * 2), got4(static_cast<std::size_t>(kShares) * kStride * 2);
      CK(cudaMemsetAsync(ref4.p, 0xab, ref4.bytes, s));
      for (int share = 0; share < kShares; ++share)
        for (int r = 0; r < 8; ++r) {
          const float alpha = 1.0F, beta = 0.0F;
          CB(cublasGemmEx(d.blas, CUBLAS_OP_T, CUBLAS_OP_N, 8, 1, sh.k, &alpha,
                          w4.as<__nv_bfloat16>() + static_cast<std::size_t>(share) * 8 * sh.k, CUDA_R_16BF, sh.k,
                          x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * sh.k, CUDA_R_16BF, sh.k, &beta,
                          ref4.as<__nv_bfloat16>() + static_cast<std::size_t>(share) * kStride + r * 8, CUDA_R_16BF, 8,
                          CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
        }
      for (int rows = 1; rows <= 8; ++rows) {
        CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
        CK(pf::gemvx_rows(x.p, sh.k, w.p, nullptr, false, y.p, nullptr, 8, true, rows, 8, sh.k, 32, s));
        CK(cudaStreamSynchronize(s));
        g.compare(std::string(sh.name) + " gemvx_rows rows=" + std::to_string(rows), y.p, y_ref.p,
                  static_cast<std::size_t>(rows) * 16, 2);
        CK(cudaMemsetAsync(got4.p, 0xab, got4.bytes, s));
        CK(pf::gemvx_rows(x.p, sh.k, w4.p, nullptr, false, got4.p, nullptr, 8, true, rows, kShares * 8, sh.k, 32, s,
                          8, kStride));
        CK(cudaStreamSynchronize(s));
        for (int share = 0; share < kShares; ++share)
          g.compare(std::string(sh.name) + " gemvx_rows 4 shares split rows=" + std::to_string(rows) + " share " +
                        std::to_string(share),
                    got4.as<unsigned char>() + static_cast<std::size_t>(share) * kStride * 2,
                    ref4.as<unsigned char>() + static_cast<std::size_t>(share) * kStride * 2,
                    static_cast<std::size_t>(rows) * 16, 2);
        // The elements after the written rows of each share stay untouched.
        std::vector<unsigned short> host(static_cast<std::size_t>(kShares) * kStride);
        CK(cudaMemcpy(host.data(), got4.p, got4.bytes, cudaMemcpyDeviceToHost));
        bool untouched = true;
        for (int share = 0; share < kShares; ++share)
          for (int i = rows * 8; i < kStride; ++i) untouched = untouched && host[share * kStride + i] == 0xabab;
        g.record(std::string(sh.name) + " gemvx_rows 4 shares split rows=" + std::to_string(rows) + " no stray writes",
                 untouched ? 0 : 1, host.size() * 2);
      }
    }
  }
  // wo_a: the decode's exact call (plugin launch_bf16_grouped_gemv, tokens == 1:
  // strided-batched n = 1 over the 4 local groups, COMPUTE_32F) per token vs
  // the twin per group (x rows [4][4096] per token, y [4][1024]).
  {
    Buffer w(4ULL * 1024 * 4096 * 2), x(static_cast<std::size_t>(max_rows) * 16384 * 2);
    const std::size_t ybytes = static_cast<std::size_t>(max_rows) * 4096 * 2;
    Buffer y_ref(ybytes), y(ybytes);
    rand_bf16(w.p, 4ULL * 1024 * 4096, 13, -0.03F, 0.03F);
    rand_bf16(x.p, static_cast<std::size_t>(max_rows) * 16384, 14, -2.0F, 2.0F);
    for (int r = 0; r < max_rows; ++r)
      d.grouped_gemv(x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 16384, w.p,
                     y_ref.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 4096);
    for (int rows : row_counts) {
      CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
      for (int gidx = 0; gidx < 4; ++gidx)
        CK(pf::gemvx(x.as<__nv_bfloat16>() + gidx * 4096, 16384,
                     w.as<__nv_bfloat16>() + static_cast<std::size_t>(gidx) * 1024 * 4096, false,
                     y.as<__nv_bfloat16>() + gidx * 1024, 4096, true, rows, 1024, 4096, 32, s));
      CK(cudaStreamSynchronize(s));
      g.compare("gemvx wo_a 4 groups vs the decode's batched call rows=" + std::to_string(rows), y.p, y_ref.p,
                static_cast<std::size_t>(rows) * 4096 * 2);
    }
  }
  // wo_a on its E4M3 storage (S5 pair), staged FP8 in the gemvx tile: vs the
  // decode's batched cuBLAS call on the BF16 fold (the package's former operand),
  // and vs V3's decode twin mirage_v41_wo_a_fp8 per row (the C1 node). Scales
  // cover 2^-127 (UE8M0 0), 255 (NaN) and the normal range.
  {
    Buffer w8(4096ULL * 4096), ws(128 * 128), wf(4096ULL * 4096 * 2), x(static_cast<std::size_t>(max_rows) * 16384 * 2);
    const std::size_t ybytes = static_cast<std::size_t>(max_rows) * 4096 * 2;
    Buffer y_ref(ybytes), y_dec(ybytes), y(ybytes);
    rand_fp8(w8.p, 4096ULL * 4096, 15, 2.0F);
    rand_u8(ws.p, 128 * 128, 16, 100, 140);
    {
      std::vector<unsigned char> special(128 * 128);
      CK(cudaMemcpy(special.data(), ws.p, special.size(), cudaMemcpyDeviceToHost));
      special[5] = 0;  // 2^-127 (subnormal scale)
      special[128 * 77 + 3] = 1;
      special[128 * 100 + 90] = 254;
      CK(cudaMemcpy(ws.p, special.data(), special.size(), cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());
    }
    fold_wo_a(w8.p, ws.p, wf.p);
    rand_bf16(x.p, static_cast<std::size_t>(max_rows) * 16384, 17, -2.0F, 2.0F);
    for (int r = 0; r < max_rows; ++r)
      d.grouped_gemv(x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 16384, wf.p,
                     y_ref.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 4096);
    const int decode_rows = std::min(max_rows, 300);
    for (int r = 0; r < decode_rows; ++r)
      CK(mirage_v41_wo_a_fp8(x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 16384, w8.p, ws.p,
                             y_dec.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 4096, s));
    CK(cudaStreamSynchronize(s));
    g.compare("decode twin mirage_v41_wo_a_fp8 vs the batched call on the fold (reference sanity)", y_dec.p, y_ref.p,
              static_cast<std::size_t>(decode_rows) * 4096 * 2);
    std::vector<int> counts = row_counts;
    for (int extra : {2, 3, 5, 8, 47, 49}) counts.push_back(extra);
    for (int rows : counts) {
      if (rows > max_rows) continue;
      CK(cudaMemsetAsync(y.p, 0xff, ybytes, s));
      for (int gidx = 0; gidx < 4; ++gidx)
        CK(pf::gemvx_fp8(x.as<__nv_bfloat16>() + gidx * 4096, 16384,
                         w8.as<unsigned char>() + static_cast<std::size_t>(gidx) * 1024 * 4096,
                         ws.as<unsigned char>() + static_cast<std::size_t>(gidx) * 32 * 128, 128,
                         y.as<__nv_bfloat16>() + gidx * 1024, 4096, rows, 1024, 4096, s));
      CK(cudaStreamSynchronize(s));
      g.compare("gemvx_fp8 wo_a 4 groups vs the decode's batched call on the fold rows=" + std::to_string(rows), y.p,
                y_ref.p, static_cast<std::size_t>(rows) * 4096 * 2);
      if (rows <= decode_rows)
        g.compare("gemvx_fp8 wo_a vs the decode twin mirage_v41_wo_a_fp8 rows=" + std::to_string(rows), y.p,
                  y_dec.p, static_cast<std::size_t>(rows) * 4096 * 2);
    }
    // A NaN block (UE8M0 255): vs the decode twin and vs the former path (the
    // BF16 fold through the BF16 gemvx tile), whose NaN arithmetic is the same.
    {
      std::vector<unsigned char> special(128 * 128);
      CK(cudaMemcpy(special.data(), ws.p, special.size(), cudaMemcpyDeviceToHost));
      special[128 * 40 + 7] = 255;
      CK(cudaMemcpy(ws.p, special.data(), special.size(), cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());
      fold_wo_a(w8.p, ws.p, wf.p);
      const int nan_rows = std::min(max_rows, 37);
      const std::size_t bytes = static_cast<std::size_t>(nan_rows) * 4096 * 2;
      for (int r = 0; r < nan_rows; ++r)
        CK(mirage_v41_wo_a_fp8(x.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 16384, w8.p, ws.p,
                               y_dec.as<__nv_bfloat16>() + static_cast<std::size_t>(r) * 4096, s));
      for (int gidx = 0; gidx < 4; ++gidx) {
        CK(pf::gemvx(x.as<__nv_bfloat16>() + gidx * 4096, 16384,
                     wf.as<__nv_bfloat16>() + static_cast<std::size_t>(gidx) * 1024 * 4096, false,
                     y_ref.as<__nv_bfloat16>() + gidx * 1024, 4096, true, nan_rows, 1024, 4096, 32, s));
        CK(pf::gemvx_fp8(x.as<__nv_bfloat16>() + gidx * 4096, 16384,
                         w8.as<unsigned char>() + static_cast<std::size_t>(gidx) * 1024 * 4096,
                         ws.as<unsigned char>() + static_cast<std::size_t>(gidx) * 32 * 128, 128,
                         y.as<__nv_bfloat16>() + gidx * 1024, 4096, nan_rows, 1024, 4096, s));
      }
      CK(cudaStreamSynchronize(s));
      g.compare("gemvx_fp8 wo_a NaN block vs the decode twin", y.p, y_dec.p, bytes);
      g.compare("gemvx_fp8 wo_a NaN block vs the BF16 fold path", y.p, y_ref.p, bytes);
    }
  }
  // mHC mixes vs launch_mhc per row.
  {
    Buffer hc(static_cast<std::size_t>(max_rows) * 40960), fn(24 * 20480 * 4), sc(12), base(96);
    rand_bf16(hc.p, static_cast<std::size_t>(max_rows) * 20480, 21, -3.0F, 3.0F);
    rand_f32(fn.p, 24 * 20480, 22, -0.02F, 0.02F);
    rand_f32(sc.p, 3, 23, 0.3F, 1.2F);
    rand_f32(base.p, 24, 24, -1.0F, 1.0F);
    Buffer pre_r(max_rows * 16), post_r(max_rows * 16), comb_r(max_rows * 64), flat(20480 * 4), mixes(96);
    for (int r = 0; r < max_rows; ++r)
      d.mhc_mixes(hc.as<unsigned char>() + static_cast<std::size_t>(r) * 40960, fn.as<float>(), sc.as<float>(),
                  base.as<float>(), flat.as<float>(), mixes.as<float>(), pre_r.as<float>() + r * 4,
                  post_r.as<float>() + r * 4, comb_r.as<float>() + r * 16, s);
    Buffer scratch(pf::mhc_scratch_floats(max_rows) * 4), pre(max_rows * 16), post(max_rows * 16),
        comb(max_rows * 64);
    for (int rows : row_counts) {
      CK(cudaMemsetAsync(pre.p, 0xff, pre.bytes, s));
      CK(pf::mhc_mixes(*k, hc.p, fn.as<float>(), sc.as<float>(), base.as<float>(), scratch.as<float>(), pre.as<float>(),
                       post.as<float>(), comb.as<float>(), rows, s));
      CK(cudaStreamSynchronize(s));
      const std::string tag = " rows=" + std::to_string(rows);
      g.compare("mHC pre" + tag, pre.p, pre_r.p, static_cast<std::size_t>(rows) * 16, 4);
      g.compare("mHC post" + tag, post.p, post_r.p, static_cast<std::size_t>(rows) * 16, 4);
      g.compare("mHC comb" + tag, comb.p, comb_r.p, static_cast<std::size_t>(rows) * 64, 4);
    }
    // P2: the fused mixes (MIRAGE_V41_PREFILL_MHC_FUSED, default) vs the three
    // kernels, bit for bit, at row counts around the 32-row group and 8-row batch.
    Buffer pre2(max_rows * 16), post2(max_rows * 16), comb2(max_rows * 64);
    for (int rows : {1, 7, 8, 9, 31, 32, 33, 41, max_rows}) {
      if (rows > max_rows) continue;
      for (int fused = 0; fused < 2; ++fused) {
        if (setenv("MIRAGE_V41_PREFILL_MHC_FUSED", fused ? "1" : "0", 1) != 0) throw std::runtime_error("setenv");
        CK(cudaMemsetAsync(fused ? pre2.p : pre.p, fused ? 0x00 : 0xff, pre.bytes, s));
        CK(cudaMemsetAsync(scratch.p, 0x7f, scratch.bytes, s));
        CK(pf::mhc_mixes(*k, hc.p, fn.as<float>(), sc.as<float>(), base.as<float>(), scratch.as<float>(),
                         (fused ? pre2 : pre).as<float>(), (fused ? post2 : post).as<float>(),
                         (fused ? comb2 : comb).as<float>(), rows, s));
      }
      unsetenv("MIRAGE_V41_PREFILL_MHC_FUSED");
      CK(cudaStreamSynchronize(s));
      const std::string tag = " fused vs three kernels rows=" + std::to_string(rows);
      g.compare("mHC pre" + tag, pre2.p, pre.p, static_cast<std::size_t>(rows) * 16, 4);
      g.compare("mHC post" + tag, post2.p, post.p, static_cast<std::size_t>(rows) * 16, 4);
      g.compare("mHC comb" + tag, comb2.p, comb.p, static_cast<std::size_t>(rows) * 64, 4);
    }
  }
  // RoPE twins vs glue per row (q copy to chunk-major + inverse in place, kv, index heads).
  {
    const int rows = std::min(max_rows, 300);
    const int p0 = 70000;
    Buffer table = make_rope_table(p0 + rows + 1);
    for (int use_table = 0; use_table < 2; ++use_table) {
      const float* t = use_table ? table.as<float>() : nullptr;
      Buffer q(static_cast<std::size_t>(rows) * 32768), q_ref(static_cast<std::size_t>(rows) * 32768),
          qc(static_cast<std::size_t>(rows) * 32768);
      rand_bf16(q.p, static_cast<std::size_t>(rows) * 16384, 31 + use_table, -4.0F, 4.0F);
      CK(cudaMemcpyAsync(q_ref.p, q.p, q.bytes, cudaMemcpyDeviceToDevice, s));
      for (int r = 0; r < rows; ++r) d.rope_step(q_ref.as<unsigned char>() + static_cast<std::size_t>(r) * 32768, t, p0 + r, 32, false, s);
      CK(pf::rope_rows(q.p, 16384, 8192, qc.p, 8192, static_cast<long long>(rows) * 8192, 32, t, p0, 1, rows, false, s));
      Buffer expected(q.bytes);  // q_ref permuted to [2][rows][16][512]
      for (int chunk = 0; chunk < 2; ++chunk)
        CK(cudaMemcpy2DAsync(expected.as<unsigned char>() + static_cast<std::size_t>(chunk) * rows * 16384, 16384,
                             q_ref.as<unsigned char>() + chunk * 16384, 32768, 16384, rows, cudaMemcpyDeviceToDevice, s));
      CK(cudaStreamSynchronize(s));
      g.compare(std::string("RoPE q forward -> chunk-major ") + (use_table ? "table" : "base10000"), qc.p, expected.p,
                q.bytes);
      for (int r = 0; r < rows; ++r) d.rope_step(q_ref.as<unsigned char>() + static_cast<std::size_t>(r) * 32768, t, p0 + r, 32, true, s);
      CK(pf::rope_rows(q.p, 16384, 8192, q.p, 16384, 8192, 32, t, p0, 1, rows, false, s));
      CK(pf::rope_rows(q.p, 16384, 8192, q.p, 16384, 8192, 32, t, p0, 1, rows, true, s));
      CK(cudaStreamSynchronize(s));
      g.compare(std::string("RoPE q forward+inverse in place ") + (use_table ? "table" : "base10000"), q.p, q_ref.p,
                q.bytes);
    }
    Buffer iq(static_cast<std::size_t>(rows) * 4096), iq_ref(static_cast<std::size_t>(rows) * 4096);
    rand_bf16(iq.p, static_cast<std::size_t>(rows) * 2048, 41, -4.0F, 4.0F);
    CK(cudaMemcpyAsync(iq_ref.p, iq.p, iq.bytes, cudaMemcpyDeviceToDevice, s));
    for (int r = 0; r < rows; ++r) d.index_rope_step(iq_ref.as<unsigned char>() + static_cast<std::size_t>(r) * 4096, table.as<float>(), p0 + r, 16, s);
    CK(pf::index_rope_rows(iq.p, 16, table.as<float>(), p0, 1, rows, s));
    CK(cudaStreamSynchronize(s));
    g.compare("index RoPE 16 heads", iq.p, iq_ref.p, iq.bytes);
  }
  // Sparse attention twin (two KV bases, per-query length) vs the admitted CSA2
  // cubin per query and chunk on gathered rows (the decode's list order).
  {
    struct SparseCase {
      int p0, rows, ratio;
    };
    const SparseCase cases[] = {{0, 70, 1}, {0, 70, 2}, {3, 40, 1}, {100, 60, 2}, {1001, 50, 2},
                                {20000, 48, 1}, {20001, 40, 2}, {0, 1, 0}, {5, 130, 0}};
    for (const SparseCase& sc : cases) {
      const int ratio = sc.ratio;
      const int span = sc.rows;  // every span row is a query (no CED rows)
      const int capacity = ratio == 0 ? 1 : (sc.p0 + span) / ratio + 8;
      Buffer window((128 + static_cast<std::size_t>(span)) * 1024), kv(static_cast<std::size_t>(capacity) * 1024);
      Buffer q(static_cast<std::size_t>(span) * 32768), out(q.bytes), ref(q.bytes), sink(128);
      Buffer lists(static_cast<std::size_t>(span) * 2048), scratch(pf::sparse_scratch_bytes(span));
      rand_bf16(window.p, (128 + static_cast<std::size_t>(span)) * 512, 81 + sc.p0, -2.0F, 2.0F);
      rand_bf16(kv.p, static_cast<std::size_t>(capacity) * 512, 82 + sc.p0, -2.0F, 2.0F);
      rand_bf16(q.p, static_cast<std::size_t>(span) * 16384, 83 + sc.p0, -1.0F, 1.0F);
      rand_f32(sink.p, 32, 84, -2.0F, 2.0F);
      // Random ascending compressed lists of min(512, c) rows < c per query.
      std::vector<int> host_lists(static_cast<std::size_t>(span) * 512, -1);
      std::mt19937 rng(static_cast<unsigned>(91 + sc.p0 + 7 * ratio));
      for (int i = 0; i < span && ratio != 0; ++i) {
        const int c = (sc.p0 + i + 1) / ratio;
        const int count = std::min(512, c);
        std::vector<int> pick;
        if (c <= 512) {
          for (int j = 0; j < c; ++j) pick.push_back(j);
        } else {
          std::vector<char> used(static_cast<std::size_t>(c), 0);
          while (static_cast<int>(pick.size()) < count) {
            const int j = static_cast<int>(rng() % static_cast<unsigned>(c));
            if (!used[j]) {
              used[j] = 1;
              pick.push_back(j);
            }
          }
          std::sort(pick.begin(), pick.end());
        }
        for (int j = 0; j < count; ++j) host_lists[static_cast<std::size_t>(i) * 512 + j] = pick[j];
      }
      CK(cudaMemcpy(lists.p, host_lists.data(), lists.bytes, cudaMemcpyHostToDevice));
      CK(cudaDeviceSynchronize());  // the upload lands before the non-blocking stream reads it
      pf::SparseArgs sa{};
      sa.p0 = sc.p0;
      sa.rows = span;
      sa.window_position0 = sc.p0;
      sa.ratio = ratio;
      sa.window = window.p;
      sa.kv_cache = ratio == 0 ? nullptr : kv.p;
      sa.capacity = ratio == 0 ? 0 : capacity;
      sa.lists = ratio == 0 ? nullptr : lists.as<int>();
      sa.chunks = 2;
      sa.q = q.p;
      sa.sink = sink.as<float>();
      sa.out = out.p;
      sa.indices = scratch.as<int>();
      CK(pf::sparse_attention(*k, sa, s));
      // Reference: the decode's rows gathered in list order, the cubin per query and chunk.
      Buffer combined(641 * 1024), list_ref(641 * 4);
      for (int i = 0; i < span; ++i) {
        const int p = sc.p0 + i;
        const int window_n = p == 0 ? 1 : 128;
        const int compressed = ratio == 0 ? 0 : std::min(512, (p + 1) / ratio);
        const int width = window_n + compressed;
        std::vector<int> idx(static_cast<std::size_t>(width), -1);
        std::vector<const void*> src(static_cast<std::size_t>(width), nullptr);
        for (int e = 0; e < width; ++e) {
          if (e < window_n) {
            const int qpos = p == 0 ? 0 : p - 127 + e;
            if (qpos < 0) continue;
            const std::size_t row = qpos >= sc.p0 ? 128 + static_cast<std::size_t>(qpos - sc.p0)
                                                  : static_cast<std::size_t>(qpos % 128);
            src[e] = window.as<unsigned char>() + row * 1024;
          } else {
            const int key = host_lists[static_cast<std::size_t>(i) * 512 + (e - window_n)];
            src[e] = kv.as<unsigned char>() + static_cast<std::size_t>(key) * 1024;
          }
          idx[e] = e;
        }
        for (int e = 0; e < width; ++e)
          if (src[e] != nullptr)
            CK(cudaMemcpyAsync(combined.as<unsigned char>() + static_cast<std::size_t>(e) * 1024, src[e], 1024,
                               cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(list_ref.p, idx.data(), static_cast<std::size_t>(width) * 4, cudaMemcpyHostToDevice, s));
        for (int chunk = 0; chunk < 2; ++chunk) {
          const std::size_t offset = (static_cast<std::size_t>(chunk) * span + i) * 16384;
          d.csa2_step(q.as<unsigned char>() + offset, combined.p, sink.as<float>() + chunk * 16, list_ref.as<int>(),
                      ref.as<unsigned char>() + offset, width, width, s);
        }
        CK(cudaStreamSynchronize(s));
      }
      g.compare("sparse twin vs CSA2 cubin p0=" + std::to_string(sc.p0) + " rows=" + std::to_string(span) +
                    " ratio=" + std::to_string(ratio),
                out.p, ref.p, out.bytes);
    }
  }
  // Final rows (verify spans) vs the decode's final_norm node per row: glue
  // hc_pre (tokens == 1) then rmsnorm in place (one 512-thread CTA), w = 1..8.
  {
    Buffer hc(8 * 40960), pre(8 * 16), weight(5120 * 2), out(8 * 10240), ref(8 * 10240);
    rand_bf16(hc.p, 8 * 20480, 61, -3.0F, 3.0F);
    rand_f32(pre.p, 8 * 4, 62, 0.0F, 1.0F);
    rand_bf16(weight.p, 5120, 63, 0.5F, 1.5F);
    for (int r = 0; r < 8; ++r) {
      void* row = ref.as<unsigned char>() + static_cast<std::size_t>(r) * 10240;
      d.pre(hc.as<unsigned char>() + static_cast<std::size_t>(r) * 40960, pre.as<float>() + r * 4, row, s);
      d.norm(row, weight.p, row, 5120, s);
    }
    for (int w = 1; w <= 8; ++w) {
      CK(cudaMemsetAsync(out.p, 0xff, out.bytes, s));
      CK(mirage_v41_prefill_final_rows(k, hc.p, pre.as<float>(), weight.p, out.p, w, s));
      CK(cudaStreamSynchronize(s));
      g.compare("final rows vs the decode final_norm node w=" + std::to_string(w), out.p, ref.p,
                static_cast<std::size_t>(w) * 10240);
    }
  }
  // P2: hc_pre_norm (hc_pre + rmsnorm in one pass) vs the glue pair per row
  // (the decode's tokens == 1 calls), incl. an all-zero row and a wide-range row.
  {
    const int rows = max_rows;
    Buffer hc(static_cast<std::size_t>(rows) * 40960), pre(rows * 16), weight(5120 * 2),
        out(static_cast<std::size_t>(rows) * 10240), ref(static_cast<std::size_t>(rows) * 10240);
    rand_bf16(hc.p, static_cast<std::size_t>(rows) * 20480, 71, -3.0F, 3.0F);
    rand_f32(pre.p, rows * 4, 72, -1.0F, 2.0F);
    rand_bf16(weight.p, 5120, 73, -1.5F, 1.5F);
    CK(cudaMemsetAsync(hc.p, 0, 40960, s));  // row 0: all zero
    if (rows > 1) rand_bf16(hc.as<unsigned char>() + 40960, 20480, 74, -3.0e4F, 3.0e4F);
    for (int r = 0; r < rows; ++r) {
      void* row = ref.as<unsigned char>() + static_cast<std::size_t>(r) * 10240;
      d.pre(hc.as<unsigned char>() + static_cast<std::size_t>(r) * 40960, pre.as<float>() + r * 4, row, s);
      d.norm(row, weight.p, row, 5120, s);
    }
    for (int n : row_counts) {
      CK(cudaMemsetAsync(out.p, 0xff, out.bytes, s));
      CK(pf::hc_pre_norm(hc.p, pre.as<float>(), weight.p, out.p, n, s));
      CK(cudaStreamSynchronize(s));
      g.compare("hc_pre_norm vs glue hc_pre + rmsnorm rows=" + std::to_string(n), out.p, ref.p,
                static_cast<std::size_t>(n) * 10240);
    }
  }
  // hc_post in place vs the glue kernel per row.
  {
    const int rows = std::min(max_rows, 300);
    Buffer hc(static_cast<std::size_t>(rows) * 40960), hc_ref(static_cast<std::size_t>(rows) * 40960),
        branch(static_cast<std::size_t>(rows) * 10240), post(rows * 16), comb(rows * 64), out(hc.bytes);
    rand_bf16(hc.p, static_cast<std::size_t>(rows) * 20480, 51, -3.0F, 3.0F);
    rand_bf16(branch.p, static_cast<std::size_t>(rows) * 5120, 52, -3.0F, 3.0F);
    rand_f32(post.p, rows * 4, 54, 0.0F, 2.0F);
    rand_f32(comb.p, rows * 16, 55, 0.0F, 1.0F);
    CK(cudaMemcpyAsync(hc_ref.p, hc.p, hc.bytes, cudaMemcpyDeviceToDevice, s));
    for (int r = 0; r < rows; ++r) {
      CUdeviceptr res = reinterpret_cast<CUdeviceptr>(hc_ref.as<unsigned char>() + static_cast<std::size_t>(r) * 40960),
                  po = reinterpret_cast<CUdeviceptr>(post.as<float>() + r * 4),
                  co = reinterpret_cast<CUdeviceptr>(comb.as<float>() + r * 16),
                  o = reinterpret_cast<CUdeviceptr>(out.as<unsigned char>() + static_cast<std::size_t>(r) * 40960),
                  v = reinterpret_cast<CUdeviceptr>(branch.as<unsigned char>() + static_cast<std::size_t>(r) * 10240);
      d.launch(d.hc_post, dim3(80, 1), dim3(256), 0, s, {&v, &res, &po, &co, &o});
    }
    CK(pf::hc_post_inplace(branch.p, hc_ref.p, post.as<float>(), comb.as<float>(), rows, s));
    CK(cudaStreamSynchronize(s));
    g.compare("hc_post in place", hc_ref.p, out.p, hc.bytes);
  }
  // Admitted cubins at M rows vs the decode's M = 1 launches (row invariance):
  // FP8 GEMMs (M = 1 twin) and act_quant.
  {
    struct G {
      const char* name;
      CUfunction f;
      int n, kk;
    };
    const G gemms[] = {{"q_a", k->gemm_q_a, 1280, 5120}, {"q_b", k->gemm_q_b, 16384, 1280},
                       {"kv", k->gemm_kv, 512, 5120}, {"wo_b", k->gemm_wo_b, 5120, 4096},
                       {"index_q", k->gemm_index_q, 2048, 1280}};
    const int rows = std::min(max_rows, 300);
    for (const G& gm : gemms) {
      Buffer a(static_cast<std::size_t>(rows) * gm.kk), as(static_cast<std::size_t>(rows) * gm.kk / 32),
          b(static_cast<std::size_t>(gm.n) * gm.kk), bs(static_cast<std::size_t>(gm.n / 32) * (gm.kk / 32)),
          c(static_cast<std::size_t>(rows) * gm.n * 2), c_ref(static_cast<std::size_t>(rows) * gm.n * 2);
      rand_fp8(a.p, a.bytes, 61, 448.0F);
      rand_u8(as.p, as.bytes, 62, 110, 130);
      rand_fp8(b.p, b.bytes, 63, 448.0F);
      rand_u8(bs.p, bs.bytes, 64, 110, 125);
      for (int r = 0; r < rows; ++r)
        d.fp8(a.as<unsigned char>() + static_cast<std::size_t>(r) * gm.kk, b.p,
              c_ref.as<unsigned char>() + static_cast<std::size_t>(r) * gm.n * 2,
              as.as<unsigned char>() + static_cast<std::size_t>(r) * gm.kk / 32, bs.p, gm.n, gm.kk, s);
      CK(pf::fp8_gemm(gm.f, a.p, b.p, c.p, as.p, bs.p, gm.n / 128, rows, s));
      CK(cudaStreamSynchronize(s));
      g.compare(std::string("fp8 cubin ") + gm.name + " rows=" + std::to_string(rows) + " vs M=1 twin per row", c.p,
                c_ref.p, c.bytes);
      // The M-row twin (prefill_fp8_gemm_v41.cu) vs the cubin at M rows, plain
      // and (q_b) written chunk-major; scales include 0x00 / 0xff / extremes.
      Buffer scratch(pf::fp8_gemm_scratch_bytes(rows, gm.kk)), c_twin(c.bytes);
      for (int variant = 0; variant < 2; ++variant) {
        if (variant == 1) {
          rand_u8(as.p, as.bytes, 65, 0, 255);
          rand_u8(bs.p, bs.bytes, 66, 100, 140);
          CK(pf::fp8_gemm(gm.f, a.p, b.p, c.p, as.p, bs.p, gm.n / 128, rows, s));
        }
        CK(cudaMemsetAsync(c_twin.p, 0x5a, c_twin.bytes, s));
        CK(pf::fp8_gemm_rows(a.p, as.p, b.p, bs.p, c_twin.p, gm.n, gm.n, 0, rows, gm.n, gm.kk, scratch.p, s));
        CK(cudaStreamSynchronize(s));
        g.compare(std::string("fp8 twin ") + gm.name + (variant ? " (special scales)" : "") + " rows=" +
                      std::to_string(rows) + " vs cubin",
                  c_twin.p, c.p, c.bytes);
        // Small M (rows <= 16: the split-chain schedule) and its edge, vs the
        // cubin's rows (row-invariant, checked above against the M = 1 twin).
        for (int small : {1, 2, 3, 5, 8, 15, 16, 17}) {
          if (small > rows) continue;
          const std::size_t bytes = static_cast<std::size_t>(small) * gm.n * 2;
          CK(cudaMemsetAsync(c_twin.p, 0x5a, c_twin.bytes, s));
          CK(pf::fp8_gemm_rows(a.p, as.p, b.p, bs.p, c_twin.p, gm.n, gm.n, 0, small, gm.n, gm.kk, scratch.p, s));
          CK(cudaStreamSynchronize(s));
          g.compare(std::string("fp8 twin ") + gm.name + (variant ? " (special scales)" : "") + " small rows=" +
                        std::to_string(small) + " vs cubin",
                    c_twin.p, c.p, bytes);
          if (gm.n == 16384) {  // chunk-major at small M
            Buffer chunked(bytes), expected(bytes);
            CK(pf::fp8_gemm_rows(a.p, as.p, b.p, bs.p, chunked.p, 8192, 8192, static_cast<long long>(small) * 8192,
                                 small, gm.n, gm.kk, scratch.p, s));
            for (int chunk = 0; chunk < 2; ++chunk)
              CK(cudaMemcpy2DAsync(expected.as<unsigned char>() + static_cast<std::size_t>(chunk) * small * 16384,
                                   16384, c.as<unsigned char>() + chunk * 16384, 32768, 16384, small,
                                   cudaMemcpyDeviceToDevice, s));
            CK(cudaStreamSynchronize(s));
            g.compare(std::string("fp8 twin q_b chunk-major small rows=") + std::to_string(small) +
                          (variant ? " (special scales)" : ""),
                      chunked.p, expected.p, bytes);
          }
        }
        if (gm.n == 16384) {
          Buffer chunked(c.bytes), expected(c.bytes);
          CK(pf::fp8_gemm_rows(a.p, as.p, b.p, bs.p, chunked.p, 8192, 8192, static_cast<long long>(rows) * 8192, rows,
                               gm.n, gm.kk, scratch.p, s));
          for (int chunk = 0; chunk < 2; ++chunk)
            CK(cudaMemcpy2DAsync(expected.as<unsigned char>() + static_cast<std::size_t>(chunk) * rows * 16384, 16384,
                                 c.as<unsigned char>() + chunk * 16384, 32768, 16384, rows, cudaMemcpyDeviceToDevice, s));
          CK(cudaStreamSynchronize(s));
          g.compare(std::string("fp8 twin q_b chunk-major") + (variant ? " (special scales)" : ""), chunked.p,
                    expected.p, c.bytes);
        }
      }
    }
    // TP4 shapes (one rank of world 4: q_b's 16 heads, index_q's 8-head share,
    // wo_b's K quarter; no cubin of these shapes is admitted): the span rows
    // (rows <= 16: prefill_gemv_rows_v41.cu) vs the decode's world-4 kernel,
    // fp8_gemv_m1, per row; plain scales and 0x00 / 0xff / extremes.
    {
      const G tp4[] = {{"q_b tp4", nullptr, 8192, 1280}, {"index_q tp4", nullptr, 1024, 1280},
                       {"wo_b tp4", nullptr, 5120, 2048}, {"q_a", nullptr, 1280, 5120}, {"kv", nullptr, 512, 5120}};
      constexpr int few = 16;  // A1b: 9..16 rows (MIRAGE_V41_PREFILL_ROWS16) too
      for (const G& gm : tp4) {
        Buffer a(static_cast<std::size_t>(few) * gm.kk), as(static_cast<std::size_t>(few) * gm.kk / 32),
            b(static_cast<std::size_t>(gm.n) * gm.kk), bs(static_cast<std::size_t>(gm.n / 32) * (gm.kk / 32)),
            c(static_cast<std::size_t>(few) * gm.n * 2), c_ref(c.bytes), scratch(pf::fp8_gemm_scratch_bytes(few, gm.kk));
        rand_fp8(a.p, a.bytes, 161, 448.0F);
        rand_fp8(b.p, b.bytes, 163, 448.0F);
        for (int variant = 0; variant < 2; ++variant) {
          rand_u8(as.p, as.bytes, variant ? 165 : 162, variant ? 0 : 110, variant ? 255 : 130);
          rand_u8(bs.p, bs.bytes, variant ? 166 : 164, variant ? 100 : 110, variant ? 140 : 125);
          for (int r = 0; r < few; ++r)
            d.fp8(a.as<unsigned char>() + static_cast<std::size_t>(r) * gm.kk, b.p,
                  c_ref.as<unsigned char>() + static_cast<std::size_t>(r) * gm.n * 2,
                  as.as<unsigned char>() + static_cast<std::size_t>(r) * gm.kk / 32, bs.p, gm.n, gm.kk, s);
          for (int span = 1; span <= few; ++span) {
            CK(cudaMemsetAsync(c.p, 0x5a, c.bytes, s));
            CK(pf::fp8_gemm_rows(a.p, as.p, b.p, bs.p, c.p, gm.n, gm.n, 0, span, gm.n, gm.kk, scratch.p, s));
            CK(cudaStreamSynchronize(s));
            g.compare(std::string("fp8 span rows ") + gm.name + (variant ? " (special scales)" : "") + " rows=" +
                          std::to_string(span) + " vs M=1 twin per row",
                      c.p, c_ref.p, static_cast<std::size_t>(span) * gm.n * 2);
            const std::size_t written = static_cast<std::size_t>(span) * gm.n * 2;
            const auto tail = download(c.as<unsigned char>() + written, c.bytes - written);
            g.record(std::string("fp8 span rows ") + gm.name + " rows=" + std::to_string(span) + " leaves the tail",
                     static_cast<std::size_t>(std::count_if(tail.begin(), tail.end(),
                                                            [](unsigned char v) { return v != 0x5a; })),
                     tail.size());
          }
        }
      }
    }
    Buffer x(static_cast<std::size_t>(rows) * 10240), q8(static_cast<std::size_t>(rows) * 5120),
        qs(static_cast<std::size_t>(rows) * 160), q8r(static_cast<std::size_t>(rows) * 5120),
        qsr(static_cast<std::size_t>(rows) * 160);
    rand_bf16(x.p, static_cast<std::size_t>(rows) * 5120, 71, -30.0F, 30.0F);
    for (int r = 0; r < rows; ++r)
      d.quant(d.act_hidden, x.as<unsigned char>() + static_cast<std::size_t>(r) * 10240,
              q8r.as<unsigned char>() + static_cast<std::size_t>(r) * 5120,
              qsr.as<unsigned char>() + static_cast<std::size_t>(r) * 160, 160, s);
    CK(pf::act_quant(k->act_hidden, x.p, q8.p, qs.p, 160, rows, s));
    CK(cudaStreamSynchronize(s));
    g.compare("act_quant hidden rows vs per row (fp8)", q8.p, q8r.p, q8.bytes, 1);
    g.compare("act_quant hidden rows vs per row (scale)", qs.p, qsr.p, qs.bytes, 1);
  }
  CK(cudaStreamDestroy(s));
}

std::map<std::string, std::vector<unsigned char>> snapshot(const ChainState& st) {
  std::map<std::string, std::vector<unsigned char>> out;
  for (auto& [layer, ring] : st.rings) out["ring" + std::to_string(layer)] = download(ring.p, ring.bytes);
  if (st.capacity > 0) {
    out["kv"] = download(st.kv.p, st.kv.bytes);
    out["index"] = download(st.index.p, st.index.bytes);
    out["kv_tail"] = download(st.kv_tail.p, st.kv_tail.bytes);
    out["score_tail"] = download(st.score_tail.p, st.score_tail.bytes);
    out["topk"] = download(st.topk.p, st.topk.bytes);
    out["cand"] = download(st.cand.p, st.cand.bytes);
  }
  return out;
}

void compare_joint_state(Gates& g,const std::string& name,const std::vector<unsigned char>& actual,
                         const std::vector<unsigned char>& expected,std::uint64_t position,unsigned ratio,
                         const std::string& label) {
  namespace gate=mirage::experiments::deepseek_v41::serve;
  const auto kind=name.starts_with("ring")?gate::GateStateKind::window:
      name=="kv_tail"||name=="score_tail"?gate::GateStateKind::compressor_tail:
      name=="kv"?gate::GateStateKind::compressed_kv:
      name=="index"?gate::GateStateKind::index_keys:gate::GateStateKind::integer;
  const std::size_t row_bytes=name=="index"?256:name=="kv_tail"||name=="score_tail"?2048:
      name=="kv"||name.starts_with("ring")?1024:1;
  const auto numeric=gate::joint_state_numeric_extent(kind,expected.size(),row_bytes,position,ratio?ratio:1);
  std::ostringstream detail;
  const auto result=gate::compare_joint_gate_bytes(std::as_bytes(std::span(actual)),
      std::as_bytes(std::span(expected)),numeric,label,detail);
  g.record(label,result.failures(),expected.size(),detail.str());
}

std::size_t diff_bytes(const std::vector<unsigned char>& a, const unsigned char* b, std::size_t n, std::size_t* first) {
  std::size_t bad = 0;
  *first = n;
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) {
      if (bad == 0) *first = i;
      ++bad;
    }
  return bad;
}

// ------------------------------------------------ anchor: the central Plugin
// The composed decode step (decode_step) against the real Plugin C1 path
// (resident_plugin(): attention + ffn_prepare nodes, both rank halves) inside
// its position limits: every output and every state byte after the steps.
namespace plugin_anchor {
using mirage::ResidentNodeDescriptorV1;
using mirage::ResidentOperandDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

template <class T>
T view(ScalarType dt, std::size_t element, std::initializer_list<std::int64_t> shape) {
  T v{};
  v.dtype = dt;
  v.rank = static_cast<std::uint32_t>(shape.size());
  std::size_t count = 1;
  int i = 0;
  for (std::int64_t d : shape) {
    v.shape[i++] = d;
    count *= static_cast<std::size_t>(d);
  }
  std::int64_t stride = 1;
  for (int j = static_cast<int>(shape.size()) - 1; j >= 0; --j) {
    v.element_strides[j] = stride;
    stride *= v.shape[j];
  }
  v.bytes = count * element;
  return v;
}
RuntimeTensorDescriptorV1 tensor(const char* id, ScalarType dt, std::size_t element,
                                 std::initializer_list<std::int64_t> shape) {
  auto v = view<RuntimeTensorDescriptorV1>(dt, element, shape);
  v.buffer_id = id;
  return v;
}
ResidentOperandDescriptorV1 operand(ScalarType dt, std::size_t element, std::initializer_list<std::int64_t> shape) {
  auto v = view<ResidentOperandDescriptorV1>(dt, element, shape);
  v.view_id = "anchor";
  v.offset = 0;
  return v;
}

struct Node {
  std::string op, kernel;
  std::vector<RuntimeTensorDescriptorV1> inputs, outputs, states;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<const void*> operand_ptrs;
  std::vector<void*> state_ptrs;
  ResidentNodeDescriptorV1 desc{};
  void finish(std::size_t workspace) {
    desc.operation_id = op.c_str();
    desc.kernel_id = kernel.c_str();
    desc.target_sm = "sm_121";
    desc.workspace_bytes = workspace;
    desc.workspace_alignment = 256;
    desc.inputs = inputs.data();
    desc.input_count = inputs.size();
    desc.outputs = outputs.data();
    desc.output_count = outputs.size();
    desc.mutable_state = states.empty() ? nullptr : states.data();
    desc.mutable_state_count = states.size();
    desc.resident_operands = operands.data();
    desc.resident_operand_count = operands.size();
  }
};

constexpr ScalarType F32 = ScalarType::fp32, B16 = ScalarType::bf16, F8 = ScalarType::fp8_e4m3, U8 = ScalarType::uint8,
                     I32 = ScalarType::int32;

void attention_node(Node& n, const LayerWeights& w, ChainState& st, const float* rope, int state_rows) {
  const Kind kind = kind_of(w.layer);
  const int layer = w.layer;
  n.op = "layer." + std::to_string(layer) + ".attention";
  const bool full = kind.kv_source, reindex = kind.uses_candidates, reuse = kind.ratio != 0 && !kind.index_source;
  n.kernel = kind.ratio == 0 ? "deepseek_v41.attention.window.tp2_h16x2.v1"
             : full          ? "deepseek_v41.attention.full.tp2_h16x2.v1"
             : reindex       ? "deepseek_v41.attention.reindex.tp2_h16x2.v1"
                             : "deepseek_v41.attention.reuse.tp2_h16x2.v1";
  n.inputs = {tensor("hc", B16, 2, {1, 4, 5120}), tensor("pre", F32, 4, {1, 4})};
  n.outputs = {tensor("out", B16, 2, {1, 4, 5120}), tensor("pre_out", F32, 4, {1, 4})};
  auto add = [&](const void* p, ResidentOperandDescriptorV1 d) {
    n.operands.push_back(d);
    n.operand_ptrs.push_back(p);
  };
  add(w.hc_attn_fn, operand(F32, 4, {24, 20480}));
  add(w.hc_attn_scale, operand(F32, 4, {3}));
  add(w.hc_attn_base, operand(F32, 4, {24}));
  add(w.attn_norm, operand(B16, 2, {5120}));
  add(w.wq_a, operand(F8, 1, {1280, 5120}));
  add(w.wq_a_scale, operand(U8, 1, {40, 160}));
  add(w.q_norm, operand(B16, 2, {1280}));
  for (int r = 0; r < 2; ++r) {
    add(w.wq_b[r], operand(F8, 1, {16384, 1280}));
    add(w.wq_b_scale[r], operand(U8, 1, {512, 40}));
  }
  add(w.wkv, operand(F8, 1, {512, 5120}));
  add(w.wkv_scale, operand(U8, 1, {16, 160}));
  add(w.kv_norm, operand(B16, 2, {512}));
  add(w.sink[0], operand(F32, 4, {32}));
  add(w.sink[1], operand(F32, 4, {32}));
  add(w.wo_a[0], operand(B16, 2, {4096, 4096}));
  add(w.wo_a[1], operand(B16, 2, {4096, 4096}));
  for (int r = 0; r < 2; ++r) {
    add(w.wo_b[r], operand(F8, 1, {5120, 4096}));
    add(w.wo_b_scale[r], operand(U8, 1, {160, 128}));
  }
  const std::int64_t rope_rows = static_cast<std::int64_t>(state_rows) * (kind.ratio == 1 ? 1 : 2);
  auto index_operands = [&] {
    for (int r = 0; r < 2; ++r) {
      add(w.iwq_b[r], operand(F8, 1, {2048, 1280}));
      add(w.iwq_b_scale[r], operand(U8, 1, {64, 40}));
    }
    add(w.wproj[0], operand(B16, 2, {16, 5120}));
    add(w.wproj[1], operand(B16, 2, {16, 5120}));
  };
  if (full && kind.ratio == 2) {
    add(w.comp_norm, operand(B16, 2, {512}));
    add(w.comp_wkv, operand(F32, 4, {512, 5120}));
    add(w.comp_wgate, operand(F32, 4, {512, 5120}));
    index_operands();
    add(w.wk, operand(B16, 2, {128, 512}));
    add(w.k_norm, operand(B16, 2, {128}));
    add(rope, operand(F32, 4, {rope_rows, 32, 2}));
  } else if (full) {
    add(w.comp_norm, operand(B16, 2, {512}));
    add(w.comp_wkv, operand(B16, 2, {512, 5120}));
    index_operands();
    add(w.wk, operand(B16, 2, {128, 512}));
    add(w.k_norm, operand(B16, 2, {128}));
    add(rope, operand(F32, 4, {rope_rows, 32, 2}));
  } else if (reindex) {
    index_operands();
    add(rope, operand(F32, 4, {rope_rows, 32, 2}));
  } else if (reuse) {
    add(rope, operand(F32, 4, {rope_rows, 32, 2}));
  }
  auto state = [&](void* p, RuntimeTensorDescriptorV1 d) {
    n.states.push_back(d);
    n.state_ptrs.push_back(p);
  };
  state(st.rings.at(layer).p, tensor("ring", B16, 2, {128, 512}));
  if (kind.ratio != 0) state(st.kv.p, tensor("kv", B16, 2, {state_rows, 512}));
  if (full && kind.ratio == 2) {
    state(st.index.p, tensor("index", B16, 2, {state_rows, 128}));
    state(st.kv_tail.p, tensor("kv_tail", F32, 4, {2, 512}));
    state(st.score_tail.p, tensor("score_tail", F32, 4, {2, 512}));
    state(st.topk.p, tensor("topk", I32, 4, {1, 512}));
  } else if (full) {
    state(st.index.p, tensor("index", B16, 2, {state_rows, 128}));
    state(st.topk.p, tensor("topk", I32, 4, {1, 512}));
    state(st.cand.p, tensor("cand", U8, 1, {1, state_rows}));
  } else if (reindex) {
    state(st.topk.p, tensor("topk", I32, 4, {1, 512}));
    state(st.index.p, tensor("index", B16, 2, {state_rows, 128}));
    state(st.cand.p, tensor("cand", U8, 1, {1, state_rows}));
  } else if (reuse) {
    state(st.topk.p, tensor("topk", I32, 4, {1, 512}));
  }
  n.finish(5U * 1024U * 1024U);
}

void ffn_node(Node& n, const LayerWeights& w) {
  n.op = "layer." + std::to_string(w.layer) + ".ffn_prepare";
  n.kernel = "deepseek_v41.ffn_prepare.v1";
  n.inputs = {tensor("residual", B16, 2, {1, 4, 5120}), tensor("attn_pre", F32, 4, {1, 4})};
  n.outputs = {tensor("ffn_input", B16, 2, {1, 5120}), tensor("next_pre", F32, 4, {1, 4}),
               tensor("post", F32, 4, {1, 4}), tensor("comb", F32, 4, {1, 4, 4})};
  n.operands = {operand(F32, 4, {24, 20480}), operand(F32, 4, {3}), operand(F32, 4, {24}), operand(B16, 2, {5120})};
  n.operand_ptrs = {w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, w.ffn_norm};
  n.finish(5U * 1024U * 1024U);
}

void run(Gates& g, Decode& d, const std::vector<int>& chain, int p0, int steps, std::uint64_t seed) {
  const int ratio = kind_of(chain.front()).ratio;
  const int state_rows = 1024;
  std::printf("-- anchor chain [");
  for (int l : chain) std::printf(" %d", l);
  std::printf(" ] p0=%d steps=%d (Plugin C1)\n", p0, steps);
  std::fflush(stdout);
  std::vector<LayerWeights> weights;
  for (int l : chain) weights.push_back(make_weights(l, seed + l));
  Buffer rope = make_rope_table(state_rows * 2);
  ChainState initial;
  initial.init(chain, ratio == 0 ? 0 : state_rows, seed);
  std::map<int, Buffer> hc_in, pre_in;
  for (int l : chain) {
    hc_in[l] = Buffer(static_cast<std::size_t>(steps) * 40960);
    pre_in[l] = Buffer(static_cast<std::size_t>(steps) * 16);
    rand_bf16(hc_in[l].p, static_cast<std::size_t>(steps) * 20480, seed * 101 + l, -1.0F, 1.0F);
    rand_f32(pre_in[l].p, static_cast<std::size_t>(steps) * 4, seed * 103 + l, 0.1F, 0.9F);
  }
  ChainState ref, plug;
  ref.copy_from(initial);
  plug.copy_from(initial);
  std::vector<std::unique_ptr<Node>> nodes;
  for (std::size_t li = 0; li < chain.size(); ++li) {
    nodes.push_back(std::make_unique<Node>());
    attention_node(*nodes.back(), weights[li], plug, rope.as<float>(), state_rows);
    nodes.push_back(std::make_unique<Node>());
    ffn_node(*nodes.back(), weights[li]);
  }
  std::vector<const ResidentNodeDescriptorV1*> descs;
  for (auto& n : nodes) descs.push_back(&n->desc);
  CUcontext context{};
  CK(cuCtxGetCurrent(&context));
  mirage::backends::deepseek_v41_ffn::ActivationInput act{};
  act.expected_context = context;
  static int owner_token = 0;
  act.context_owner = std::shared_ptr<const void>(&owner_token, [](const void*) {});
  const auto& plugin = mirage::backends::deepseek_v41_ffn::resident_plugin();
  const char* reason = nullptr;
  void* instance = plugin.create(&act, descs.data(), descs.size(), &reason);
  if (instance == nullptr) throw std::runtime_error(std::string("plugin create: ") + (reason ? reason : "?"));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  Buffer workspace(5U * 1024U * 1024U);
  Buffer p_out(40960), p_pre(16), p_ffn(10240), p_next(16), p_post(16), p_comb(64);
  Buffer r_out(40960), r_next(16), r_post(16), r_comb(64), r_ffn(10240);
  Buffer lists(static_cast<std::size_t>(steps) * 2048), cand(static_cast<std::size_t>(steps) * 8192);
  const MirageV41IndexerOps& ops = test_ops();
  DecodeScratch t(state_rows + 16, ops);
  std::size_t bad = 0, total = 0;
  std::string first_bad;
  auto cmp = [&](const std::string& name, const void* a, const void* b, std::size_t bytes) {
    const auto x = download(a, bytes), y = download(b, bytes);
    std::size_t n = 0;
    for (std::size_t i = 0; i < bytes; ++i) n += x[i] != y[i];
    if (n != 0 && first_bad.empty()) first_bad = name + " (" + std::to_string(n) + " bytes)";
    bad += n;
    total += bytes;
  };
  for (int i = 0; i < steps; ++i) {
    const int p = p0 + i;
    for (std::size_t li = 0; li < chain.size(); ++li) {
      const int l = chain[li];
      const void* hc = hc_in[l].as<unsigned char>() + static_cast<std::size_t>(i) * 40960;
      const float* pre = pre_in[l].as<float>() + i * 4;
      Node& an = *nodes[li * 2];
      Node& fnode = *nodes[li * 2 + 1];
      std::array<const void*, 2> a_in{hc, pre};
      std::array<void*, 2> a_out{p_out.p, p_pre.p};
      mirage::ResidentLaunchV1 la{};
      la.descriptor = &an.desc;
      la.inputs = a_in.data();
      la.outputs = a_out.data();
      la.mutable_state = an.state_ptrs.data();
      la.resident_operands = an.operand_ptrs.data();
      la.workspace = workspace.p;
      la.tokens = 1;
      la.position = static_cast<std::uint64_t>(p);
      la.stream = s;
      const std::int32_t sa = plugin.launch(instance, &la);
      if (sa != 0)
        throw std::runtime_error("plugin attention launch status " + std::to_string(sa) + " layer " +
                                 std::to_string(l) + " p " + std::to_string(p));
      std::array<const void*, 2> f_in{p_out.p, p_pre.p};
      std::array<void*, 4> f_out{p_ffn.p, p_next.p, p_post.p, p_comb.p};
      mirage::ResidentLaunchV1 lf{};
      lf.descriptor = &fnode.desc;
      lf.inputs = f_in.data();
      lf.outputs = f_out.data();
      lf.mutable_state = nullptr;
      lf.resident_operands = fnode.operand_ptrs.data();
      lf.workspace = workspace.p;
      lf.tokens = 1;
      lf.position = static_cast<std::uint64_t>(p);
      lf.stream = s;
      const std::int32_t sf = plugin.launch(instance, &lf);
      if (sf != 0) throw std::runtime_error("plugin ffn_prepare launch status " + std::to_string(sf));
      StepIO io{};
      io.hc_in = hc;
      io.pre_in = pre;
      io.residual = r_out.p;
      io.next_pre = r_next.as<float>();
      io.ffn_post = r_post.as<float>();
      io.ffn_comb = r_comb.as<float>();
      io.ffn_input = r_ffn.p;
      io.list = lists.as<int>() + static_cast<std::size_t>(i) * 512;
      io.cand = cand.as<int>() + static_cast<std::size_t>(i) * 2048;
      decode_step(d, weights[li], ref, rope.as<float>(), p, io, t, ops, s);
      CK(cudaStreamSynchronize(s));
      const std::string tag = "layer " + std::to_string(l) + " p " + std::to_string(p) + " ";
      cmp(tag + "residual", p_out.p, r_out.p, 40960);
      cmp(tag + "next pre", p_next.p, r_next.p, 16);
      cmp(tag + "ffn post", p_post.p, r_post.p, 16);
      cmp(tag + "ffn comb", p_comb.p, r_comb.p, 64);
      cmp(tag + "ffn input", p_ffn.p, r_ffn.p, 10240);
    }
  }
  const auto a = snapshot(plug), b = snapshot(ref);
  for (auto& [name, bytes] : a) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < bytes.size(); ++i) n += bytes[i] != b.at(name)[i];
    if (n != 0 && first_bad.empty()) first_bad = "state " + name + " (" + std::to_string(n) + " bytes)";
    bad += n;
    total += bytes.size();
  }
  std::string label = "anchor Plugin C1 == composed decode, chain [";
  for (int l : chain) label += " " + std::to_string(l);
  label += " ] p0=" + std::to_string(p0) + " steps=" + std::to_string(steps) + " (outputs + states)";
  g.record(label, bad, total, first_bad.empty() ? "" : "(first: " + first_bad + ")");
  plugin.destroy(instance);
  CK(cudaStreamDestroy(s));
}
}  // namespace plugin_anchor

// ----------------------------------------------------------------- layer gate
struct Case {
  std::vector<int> chain;
  int p0;
  std::vector<int> row_counts;  // prefix lengths compared (each a fresh run from the initial state)
  std::vector<int> split;       // extra run: spans of these sizes (sum = max rows); empty: none
  // extra run (V8 CED row classes): one span of max rows, per chain layer
  // {project_rows, window_end}; only the full rows' outputs are defined.
  std::vector<std::array<int, 2>> ced;
};

struct Recorded {
  // per layer of the chain, per step: outputs; per step lists / candidates (index sources)
  std::map<int, std::vector<unsigned char>> residual, next_pre, ffn_post, ffn_comb, ffn_input, lists, cand;
  // state snapshots after n steps
  std::map<int, std::map<std::string, std::vector<unsigned char>>> states;
};

void run_case(Gates& g, const MirageV41Prefill* k, Decode& d, const Case& c, std::uint64_t seed) {
  const int max_rows = *std::max_element(c.row_counts.begin(), c.row_counts.end());
  const int ratio = kind_of(c.chain.front()).ratio;
  const int positions = c.p0 + max_rows + 2;
  const int capacity = ratio == 0 ? 0 : positions / ratio + 8;
  std::printf("-- chain [");
  for (int l : c.chain) std::printf(" %d", l);
  std::printf(" ] p0=%d rows<=%d\n", c.p0, max_rows);
  std::fflush(stdout);
  std::vector<LayerWeights> weights;
  for (int l : c.chain) weights.push_back(make_weights(l, seed + l));
  Buffer rope = make_rope_table(positions + 1);
  ChainState initial;
  initial.init(c.chain, capacity, seed);
  // Inputs per layer: hc rows and pre-mix rows.
  std::map<int, Buffer> hc_in, pre_in;
  for (int l : c.chain) {
    hc_in[l] = Buffer(static_cast<std::size_t>(max_rows) * 40960);
    pre_in[l] = Buffer(static_cast<std::size_t>(max_rows) * 16);
    rand_bf16(hc_in[l].p, static_cast<std::size_t>(max_rows) * 20480, seed * 101 + l, -1.0F, 1.0F);
    rand_f32(pre_in[l].p, static_cast<std::size_t>(max_rows) * 4, seed * 103 + l, 0.1F, 0.9F);
  }
  const MirageV41IndexerOps& ops = test_ops();
  // ---- the decode: max_rows steps, recording outputs and snapshots.
  Recorded rec;
  {
    ChainState st;
    st.copy_from(initial);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    DecodeScratch t(capacity + 16, ops);
    Buffer residual(40960), next_pre(16), ffn_post(16), ffn_comb(64), ffn_input(10240);
    Buffer lists(static_cast<std::size_t>(max_rows) * 2048), cand(static_cast<std::size_t>(max_rows) * 8192);
    CK(cudaMemsetAsync(lists.p, 0xff, lists.bytes, s));
    CK(cudaMemsetAsync(cand.p, 0xff, cand.bytes, s));
    // The list / candidate rows each index source leaves for its position (the
    // shared rows are overwritten by the next source of the chain).
    std::map<int, Buffer> layer_lists, layer_cand;
    for (int l : c.chain) {
      layer_lists[l] = Buffer(lists.bytes);
      layer_cand[l] = Buffer(cand.bytes);
      CK(cudaMemsetAsync(layer_lists[l].p, 0xff, lists.bytes, s));
      CK(cudaMemsetAsync(layer_cand[l].p, 0xff, cand.bytes, s));
    }
    for (int l : c.chain) {
      rec.residual[l].resize(static_cast<std::size_t>(max_rows) * 40960);
      rec.next_pre[l].resize(static_cast<std::size_t>(max_rows) * 16);
      rec.ffn_post[l].resize(static_cast<std::size_t>(max_rows) * 16);
      rec.ffn_comb[l].resize(static_cast<std::size_t>(max_rows) * 64);
      rec.ffn_input[l].resize(static_cast<std::size_t>(max_rows) * 10240);
    }
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < max_rows; ++i) {
      const int p = c.p0 + i;
      for (std::size_t li = 0; li < c.chain.size(); ++li) {
        const int l = c.chain[li];
        StepIO io{};
        io.hc_in = hc_in[l].as<unsigned char>() + static_cast<std::size_t>(i) * 40960;
        io.pre_in = pre_in[l].as<float>() + i * 4;
        io.residual = residual.p;
        io.next_pre = next_pre.as<float>();
        io.ffn_post = ffn_post.as<float>();
        io.ffn_comb = ffn_comb.as<float>();
        io.ffn_input = ffn_input.p;
        io.list = lists.as<int>() + static_cast<std::size_t>(i) * 512;
        io.cand = cand.as<int>() + static_cast<std::size_t>(i) * 2048;
        decode_step(d, weights[li], st, rope.as<float>(), p, io, t, ops, s);
        CK(cudaMemcpyAsync(rec.residual[l].data() + static_cast<std::size_t>(i) * 40960, residual.p, 40960,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.next_pre[l].data() + i * 16, next_pre.p, 16, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_post[l].data() + i * 16, ffn_post.p, 16, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_comb[l].data() + i * 64, ffn_comb.p, 64, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_input[l].data() + static_cast<std::size_t>(i) * 10240, ffn_input.p, 10240,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(layer_lists[l].as<int>() + static_cast<std::size_t>(i) * 512, io.list, 2048,
                           cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(layer_cand[l].as<int>() + static_cast<std::size_t>(i) * 2048, io.cand, 8192,
                           cudaMemcpyDeviceToDevice, s));
      }
      if (std::find(c.row_counts.begin(), c.row_counts.end(), i + 1) != c.row_counts.end()) {
        CK(cudaStreamSynchronize(s));
        rec.states[i + 1] = snapshot(st);
      }
    }
    CK(cudaStreamSynchronize(s));
    for (int l : c.chain) {
      rec.lists[l] = download(layer_lists[l].p, layer_lists[l].bytes);
      rec.cand[l] = download(layer_cand[l].p, layer_cand[l].bytes);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("   decode reference: %d steps x %zu layers in %.1f ms\n", max_rows, c.chain.size(), ms);
    CK(cudaStreamDestroy(s));
  }
  // ---- the prefill: two emulated ranks, one run per compared prefix length.
  struct Run {
    std::vector<int> spans;
    std::vector<std::array<int, 2>> classes;
  };
  std::vector<Run> runs;
  for (int n : c.row_counts) runs.push_back({{n}, {}});
  if (!c.split.empty()) runs.push_back({c.split, {}});
  if (!c.ced.empty()) runs.push_back({{max_rows}, c.ced});
  std::size_t workspace_bytes = 0;
  for (int l : c.chain)
    workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, max_rows));
  Tp2 tp(kMirageV41ScoreTileBytes + 64);  // the largest all-reduce: one score tile or WO-B rows
  for (const auto& run : runs) {
    const auto& spans = run.spans;
    int total = 0;
    for (int n : spans) total += n;
    std::array<ChainState, 2> st;
    std::array<RankRows, 2> rows;
    for (int r = 0; r < 2; ++r) {
      st[r].copy_from(initial);
      rows[r].hc = Buffer(static_cast<std::size_t>(total) * 40960 * c.chain.size());
      rows[r].pre = Buffer(static_cast<std::size_t>(total) * 16 * c.chain.size());
      rows[r].ffn_input = Buffer(static_cast<std::size_t>(total) * 10240);
      rows[r].ffn_post = Buffer(static_cast<std::size_t>(total) * 16);
      rows[r].ffn_comb = Buffer(static_cast<std::size_t>(total) * 64);
      rows[r].lists = Buffer(static_cast<std::size_t>(total) * 2048);
      rows[r].cand = Buffer(static_cast<std::size_t>(total) * 8192);
      rows[r].workspace = Buffer(workspace_bytes);
      CK(cudaMemset(rows[r].lists.p, 0xff, rows[r].lists.bytes));
      CK(cudaMemset(rows[r].cand.p, 0xff, rows[r].cand.bytes));
      for (std::size_t li = 0; li < c.chain.size(); ++li) {
        CK(cudaMemcpy(rows[r].hc.as<unsigned char>() + li * static_cast<std::size_t>(total) * 40960,
                      hc_in[c.chain[li]].p, static_cast<std::size_t>(total) * 40960, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(rows[r].pre.as<unsigned char>() + li * static_cast<std::size_t>(total) * 16, pre_in[c.chain[li]].p,
                      static_cast<std::size_t>(total) * 16, cudaMemcpyDeviceToDevice));
      }
    }
    // The memsets and device-to-device copies above run on the legacy stream and
    // return early; the ranks' streams are non-blocking, so wait for them here.
    CK(cudaDeviceSynchronize());
    // Per-layer outputs are compared after each layer (ffn buffers are shared by
    // the layers of a rank), so the ranks run layer by layer.
    std::string label = "p0=" + std::to_string(c.p0) + " M=" + std::to_string(total);
    if (spans.size() > 1) {
      label += " spans=";
      for (std::size_t i = 0; i < spans.size(); ++i) label += (i ? "+" : "") + std::to_string(spans[i]);
    }
    if (!run.classes.empty()) label += " CED";
    std::array<double, 2> ms{};
    for (std::size_t li = 0; li < c.chain.size(); ++li) {
      const int l = c.chain[li];
      std::array<std::string, 2> errors;
      auto rank_main = [&](int r) {
        try {
          CK(cudaSetDevice(0));
          cudaStream_t s;
          CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
          RankHook hook{&tp, r};
          const auto start = std::chrono::steady_clock::now();
          int row0 = 0;
          for (int n : spans) {
            RankRows& rr = rows[r];
            MirageV41PrefillAttentionV1 a =
                attention_args(weights[li], r, st[r], rope.as<float>(), rr, row0, c.p0 + row0, n, rr.workspace.p,
                               rr.workspace.bytes);
            a.hc = rr.hc.as<unsigned char>() + (li * static_cast<std::size_t>(total) + row0) * 40960;
            a.pre = rr.pre.as<float>() + (li * static_cast<std::size_t>(total) + row0) * 4;
            a.all_reduce = emulated_all_reduce;
            a.all_gather = emulated_all_gather;
            a.collective = &hook;
            if (!run.classes.empty()) {
              a.project_rows = run.classes[li][0];
              a.window_end = run.classes[li][1];
            }
            CK(mirage_v41_prefill_attention(k, &a, s));
            row0 += n;
          }
          CK(cudaStreamSynchronize(s));
          ms[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
          CK(cudaStreamDestroy(s));
        } catch (const std::exception& ex) {
          errors[r] = ex.what();
        }
      };
      std::thread t0(rank_main, 0), t1(rank_main, 1);
      t0.join();
      t1.join();
      for (int r = 0; r < 2; ++r)
        if (!errors[r].empty()) throw std::runtime_error("rank " + std::to_string(r) + ": " + errors[r]);
      // Compare this layer's outputs of both ranks with the decode steps.
      for (int r = 0; r < 2; ++r) {
        const std::string tag = "layer " + std::to_string(l) + " " + label + " rank " + std::to_string(r) + " ";
        // Full rows [w, total) are defined; CED window / projection rows keep
        // their HC stream row and pre-mix untouched.
        const int w = run.classes.empty() ? 0 : run.classes[li][1];
        auto cmp_rows = [&](const std::string& name, const std::vector<unsigned char>& ref, const void* dev,
                            std::size_t row_bytes) {
          const auto got = download(static_cast<const unsigned char*>(dev) + w * row_bytes, (total - w) * row_bytes);
          std::vector<unsigned char> want(ref.begin() + static_cast<std::ptrdiff_t>(w * row_bytes),
                                          ref.begin() + static_cast<std::ptrdiff_t>(total * row_bytes));
          std::size_t first = 0;
          std::size_t bad = diff_bytes(want, got.data(), got.size(), &first);
          if(joint_components && name!="lists") {
            const std::size_t element=(name=="hc residual"||name=="ffn input")?2:4;
            for(std::size_t at=0;at<got.size();at+=element) {
              std::uint32_t x=0,y=0;std::memcpy(&x,got.data()+at,element);std::memcpy(&y,want.data()+at,element);
              const std::uint32_t mask=element==2?0x7f80U:0x7f800000U;
              bad+=(x&mask)==mask || (y&mask)==mask;
            }
          }
          g.record(tag + name, bad, got.size(), (bad ? "(first byte " + std::to_string(first) + ")" : "")+
              (joint_components?" expected_hash="+std::to_string(joint_hash(want))+" actual_hash="+std::to_string(joint_hash(got)):""));
        };
        const auto* hc_rows = rows[r].hc.as<unsigned char>() + li * static_cast<std::size_t>(total) * 40960;
        const auto* pre_rows = rows[r].pre.as<unsigned char>() + li * static_cast<std::size_t>(total) * 16;
        cmp_rows("hc residual", rec.residual[l], hc_rows, 40960);
        cmp_rows("next pre", rec.next_pre[l], pre_rows, 16);
        cmp_rows("ffn post", rec.ffn_post[l], rows[r].ffn_post.p, 16);
        cmp_rows("ffn comb", rec.ffn_comb[l], rows[r].ffn_comb.p, 64);
        cmp_rows("ffn input", rec.ffn_input[l], rows[r].ffn_input.p, 10240);
        const Kind kind = kind_of(l);
        if (kind.index_source) cmp_rows("lists", rec.lists[l], rows[r].lists.p, 2048);
        if (kind.candidate_source) {
          // Rows rank r owns == the decode; the other rank's rows untouched (-1).
          const auto got = download(rows[r].cand.p, static_cast<std::size_t>(total) * 8192);
          std::size_t owned_bad = 0, owned_bytes = 0, other_bad = 0, other_bytes = 0;
          for (int i = w; i < total; ++i) {
            const unsigned char* row = got.data() + static_cast<std::size_t>(i) * 8192;
            if (owner_of(static_cast<long long>(c.p0) + i) == r) {
              const unsigned char* want = rec.cand[l].data() + static_cast<std::size_t>(i) * 8192;
              for (int b = 0; b < 8192; ++b) owned_bad += row[b] != want[b];
              owned_bytes += 8192;
            } else {
              for (int b = 0; b < 8192; ++b) other_bad += row[b] != 0xff;
              other_bytes += 8192;
            }
          }
          g.record(tag + "candidates (owned rows)", owned_bad, owned_bytes);
          g.record(tag + "candidates untouched (other rank's rows)", other_bad, other_bytes);
        }
        if (w > 0) {
          g.compare(tag + "CED rows keep the HC stream", hc_rows, hc_in[l].p, static_cast<std::size_t>(w) * 40960);
          g.compare(tag + "CED rows keep the pre-mix", pre_rows, pre_in[l].p, static_cast<std::size_t>(w) * 16, 4);
        }
      }
      std::printf("   layer %d %s: rank0 %.1f ms, rank1 %.1f ms\n", l, label.c_str(), ms[0], ms[1]);
    }
    // State after the run == the decode after `total` steps.
    const auto& ref_state = rec.states.at(total);
    for (int r = 0; r < 2; ++r) {
      const auto got = snapshot(st[r]);
      for (auto& [name, bytes] : ref_state) {
        if (name == "topk" || name == "cand") continue;  // per-step decode workspace (V4 layout)
        if(joint_components) {
          compare_joint_state(g,name,got.at(name),bytes,c.p0+total,ratio,
                              "state "+name+" "+label+" rank "+std::to_string(r));
          continue;
        }
        std::size_t first = 0;
        const std::size_t bad = diff_bytes(bytes, got.at(name).data(), bytes.size(), &first);
        g.record("state " + name + " " + label + " rank " + std::to_string(r), bad, bytes.size(),
                 bad ? "(first byte " + std::to_string(first) + ")" : "");
      }
    }
  }
  // World 1 (no hooks): one GPU scores the rows of both owners. Its WO-B output
  // is one rank's partial, so the rank-independent results are compared: every
  // list row, layer 20's candidate rows, every state byte (one span, all rows).
  {
    ChainState st1;
    st1.copy_from(initial);
    RankRows rr;
    rr.hc = Buffer(static_cast<std::size_t>(max_rows) * 40960);
    rr.pre = Buffer(static_cast<std::size_t>(max_rows) * 16);
    rr.ffn_input = Buffer(static_cast<std::size_t>(max_rows) * 10240);
    rr.ffn_post = Buffer(static_cast<std::size_t>(max_rows) * 16);
    rr.ffn_comb = Buffer(static_cast<std::size_t>(max_rows) * 64);
    rr.lists = Buffer(static_cast<std::size_t>(max_rows) * 2048);
    rr.cand = Buffer(static_cast<std::size_t>(max_rows) * 8192);
    rr.workspace = Buffer(workspace_bytes);
    CK(cudaMemset(rr.lists.p, 0xff, rr.lists.bytes));
    CK(cudaMemset(rr.cand.p, 0xff, rr.cand.bytes));
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const std::string label = "p0=" + std::to_string(c.p0) + " M=" + std::to_string(max_rows) + " world 1 ";
    for (std::size_t li = 0; li < c.chain.size(); ++li) {
      const int l = c.chain[li];
      CK(cudaMemcpy(rr.hc.p, hc_in[l].p, rr.hc.bytes, cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(rr.pre.p, pre_in[l].p, rr.pre.bytes, cudaMemcpyDeviceToDevice));
      CK(cudaDeviceSynchronize());  // legacy-stream copies vs the non-blocking stream
      MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, st1, rope.as<float>(), rr, 0, c.p0, max_rows,
                                                     rr.workspace.p, rr.workspace.bytes);
      CK(mirage_v41_prefill_attention(k, &a, s));
      CK(cudaStreamSynchronize(s));
      const Kind kind = kind_of(l);
      const std::string tag = "layer " + std::to_string(l) + " " + label;
      auto cmp = [&](const std::string& name, const Buffer& dev, const std::vector<unsigned char>& want) {
        const auto got = download(dev.p, dev.bytes);
        std::size_t first = 0;
        const std::size_t bad = diff_bytes(want, got.data(), got.size(), &first);
        g.record(tag + name, bad, got.size(), bad ? "(first byte " + std::to_string(first) + ")" : "");
      };
      if (kind.index_source) cmp("lists", rr.lists, rec.lists[l]);
      if (kind.candidate_source) cmp("candidates", rr.cand, rec.cand[l]);
    }
    CK(cudaStreamDestroy(s));
    const auto got = snapshot(st1);
    for (auto& [name, bytes] : rec.states.at(max_rows)) {
      if (name == "topk" || name == "cand") continue;
      if(joint_components) {
        compare_joint_state(g,name,got.at(name),bytes,c.p0+max_rows,ratio,"state "+name+" "+label);
        continue;
      }
      std::size_t first = 0;
      const std::size_t bad = diff_bytes(bytes, got.at(name).data(), bytes.size(), &first);
      g.record("state " + name + " " + label, bad, bytes.size(), bad ? "(first byte " + std::to_string(first) + ")" : "");
    }
  }
}

// ------------------------------------------------------------ verify spans
// Speculative verify (V3): a span of w <= 5 full rows mid-session, journaled.
// For every j in 0..w: row j's HC input at every layer of the chain is poisoned
// (NaN / +Inf / -Inf; j == w: no poison), both ranks run the span with a
// journal, rows < j must equal the decode steps (outputs, lists, owned
// candidates), then journal_restore(accepted = j) must leave every session
// state byte equal to the stepwise decode after j steps.
__global__ void poison_row(__nv_bfloat16* row, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) row[i] = __ushort_as_bfloat16(i % 3 == 0 ? 0x7fc0 : i % 3 == 1 ? 0x7f80 : 0xff80);
}

void spec_case(Gates& g, const MirageV41Prefill* k, Decode& d, const std::vector<int>& chain, int p0, int w,
               std::uint64_t seed) {
  const int ratio = kind_of(chain.front()).ratio;
  const int positions = p0 + w + 2;
  const int capacity = ratio == 0 ? 0 : positions / ratio + 8;
  std::printf("-- verify chain [");
  for (int l : chain) std::printf(" %d", l);
  std::printf(" ] p0=%d w=%d\n", p0, w);
  std::fflush(stdout);
  std::vector<LayerWeights> weights;
  for (int l : chain) weights.push_back(make_weights(l, seed + l));
  Buffer rope = make_rope_table(positions + 1);
  ChainState initial;
  initial.init(chain, capacity, seed);
  std::map<int, Buffer> hc_in, pre_in;
  for (int l : chain) {
    hc_in[l] = Buffer(static_cast<std::size_t>(w) * 40960);
    pre_in[l] = Buffer(static_cast<std::size_t>(w) * 16);
    rand_bf16(hc_in[l].p, static_cast<std::size_t>(w) * 20480, seed * 101 + l, -1.0F, 1.0F);
    rand_f32(pre_in[l].p, static_cast<std::size_t>(w) * 4, seed * 103 + l, 0.1F, 0.9F);
  }
  const MirageV41IndexerOps& ops = test_ops();
  // ---- the decode: w steps; outputs per layer and row, states after 0..w steps
  Recorded rec;
  {
    ChainState st;
    st.copy_from(initial);
    rec.states[0] = snapshot(st);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    DecodeScratch t(capacity + 16, ops);
    Buffer residual(40960), next_pre(16), ffn_post(16), ffn_comb(64), ffn_input(10240);
    Buffer lists(static_cast<std::size_t>(w) * 2048), cand(static_cast<std::size_t>(w) * 8192);
    CK(cudaMemsetAsync(lists.p, 0xff, lists.bytes, s));
    CK(cudaMemsetAsync(cand.p, 0xff, cand.bytes, s));
    for (int l : chain) {
      rec.residual[l].resize(static_cast<std::size_t>(w) * 40960);
      rec.next_pre[l].resize(static_cast<std::size_t>(w) * 16);
      rec.ffn_post[l].resize(static_cast<std::size_t>(w) * 16);
      rec.ffn_comb[l].resize(static_cast<std::size_t>(w) * 64);
      rec.ffn_input[l].resize(static_cast<std::size_t>(w) * 10240);
      rec.lists[l].resize(static_cast<std::size_t>(w) * 2048);
      rec.cand[l].resize(static_cast<std::size_t>(w) * 8192);
    }
    for (int i = 0; i < w; ++i) {
      for (std::size_t li = 0; li < chain.size(); ++li) {
        const int l = chain[li];
        StepIO io{};
        io.hc_in = hc_in[l].as<unsigned char>() + static_cast<std::size_t>(i) * 40960;
        io.pre_in = pre_in[l].as<float>() + i * 4;
        io.residual = residual.p;
        io.next_pre = next_pre.as<float>();
        io.ffn_post = ffn_post.as<float>();
        io.ffn_comb = ffn_comb.as<float>();
        io.ffn_input = ffn_input.p;
        io.list = lists.as<int>() + static_cast<std::size_t>(i) * 512;
        io.cand = cand.as<int>() + static_cast<std::size_t>(i) * 2048;
        decode_step(d, weights[li], st, rope.as<float>(), p0 + i, io, t, ops, s);
        CK(cudaMemcpyAsync(rec.residual[l].data() + static_cast<std::size_t>(i) * 40960, residual.p, 40960,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.next_pre[l].data() + i * 16, next_pre.p, 16, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_post[l].data() + i * 16, ffn_post.p, 16, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_comb[l].data() + i * 64, ffn_comb.p, 64, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.ffn_input[l].data() + static_cast<std::size_t>(i) * 10240, ffn_input.p, 10240,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.lists[l].data() + static_cast<std::size_t>(i) * 2048, io.list, 2048,
                           cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(rec.cand[l].data() + static_cast<std::size_t>(i) * 8192, io.cand, 8192,
                           cudaMemcpyDeviceToHost, s));
      }
      CK(cudaStreamSynchronize(s));
      rec.states[i + 1] = snapshot(st);
    }
    CK(cudaStreamDestroy(s));
  }
  std::size_t workspace_bytes = 0, journal_bytes = 0;
  for (int l : chain) {
    workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, w));
    journal_bytes = std::max<std::size_t>(journal_bytes, mirage_v41_prefill_journal_bytes(l, w));
  }
  Tp2 tp(kMirageV41ScoreTileBytes + 64);
  for (int j = 0; j <= w; ++j) {
    std::array<ChainState, 2> st;
    std::array<RankRows, 2> rows;
    std::array<std::vector<Buffer>, 2> journals;
    for (int r = 0; r < 2; ++r) {
      st[r].copy_from(initial);
      rows[r].hc = Buffer(static_cast<std::size_t>(w) * 40960 * chain.size());
      rows[r].pre = Buffer(static_cast<std::size_t>(w) * 16 * chain.size());
      rows[r].ffn_input = Buffer(static_cast<std::size_t>(w) * 10240);
      rows[r].ffn_post = Buffer(static_cast<std::size_t>(w) * 16);
      rows[r].ffn_comb = Buffer(static_cast<std::size_t>(w) * 64);
      rows[r].lists = Buffer(static_cast<std::size_t>(w) * 2048);
      rows[r].cand = Buffer(static_cast<std::size_t>(w) * 8192);
      rows[r].workspace = Buffer(workspace_bytes);
      CK(cudaMemset(rows[r].lists.p, 0xff, rows[r].lists.bytes));
      CK(cudaMemset(rows[r].cand.p, 0xff, rows[r].cand.bytes));
      for (std::size_t li = 0; li < chain.size(); ++li) {
        auto* hc = rows[r].hc.as<unsigned char>() + li * static_cast<std::size_t>(w) * 40960;
        CK(cudaMemcpy(hc, hc_in[chain[li]].p, static_cast<std::size_t>(w) * 40960, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(rows[r].pre.as<unsigned char>() + li * static_cast<std::size_t>(w) * 16, pre_in[chain[li]].p,
                      static_cast<std::size_t>(w) * 16, cudaMemcpyDeviceToDevice));
        if (j < w) {
          poison_row<<<80, 256>>>(reinterpret_cast<__nv_bfloat16*>(hc + static_cast<std::size_t>(j) * 40960), 20480);
          CK(cudaGetLastError());
        }
        journals[r].emplace_back(journal_bytes);
      }
    }
    CK(cudaDeviceSynchronize());  // legacy-stream staging vs the ranks' non-blocking streams
    const std::string label = "verify p0=" + std::to_string(p0) + " w=" + std::to_string(w) +
                              (j < w ? " poisoned row " + std::to_string(j) : std::string(" clean"));
    std::array<std::string, 2> errors;
    auto rank_main = [&](int r) {
      try {
        CK(cudaSetDevice(0));
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        RankHook hook{&tp, r};
        for (std::size_t li = 0; li < chain.size(); ++li) {  // layer-major
          MirageV41PrefillAttentionV1 a = attention_args(weights[li], r, st[r], rope.as<float>(), rows[r], 0, p0, w,
                                                         rows[r].workspace.p, rows[r].workspace.bytes);
          a.hc = rows[r].hc.as<unsigned char>() + li * static_cast<std::size_t>(w) * 40960;
          a.pre = rows[r].pre.as<float>() + li * static_cast<std::size_t>(w) * 4;
          a.all_reduce = emulated_all_reduce;
          a.all_gather = emulated_all_gather;
          a.collective = &hook;
          a.journal = journals[r][li].p;
          a.journal_bytes = journals[r][li].bytes;
          CK(mirage_v41_prefill_attention(k, &a, s));
          CK(cudaStreamSynchronize(s));
        }
        CK(cudaStreamDestroy(s));
      } catch (const std::exception& ex) {
        errors[r] = ex.what();
      }
    };
    // Each rank runs the whole chain (layer-major); each layer has its own hc /
    // pre rows, the ffn / lists / candidate buffers hold the last writer's rows.
    std::thread t0(rank_main, 0), t1(rank_main, 1);
    t0.join();
    t1.join();
    for (int r = 0; r < 2; ++r)
      if (!errors[r].empty()) throw std::runtime_error("rank " + std::to_string(r) + ": " + errors[r]);
    const int good = j;  // rows [0, good) must equal the decode
    for (int r = 0; r < 2; ++r) {
      auto cmp_prefix = [&](const std::string& name, const std::vector<unsigned char>& ref, const void* dev,
                            std::size_t row_bytes, std::size_t ref_offset_rows = 0) {
        if (good == 0) return;
        const auto got = download(dev, static_cast<std::size_t>(good) * row_bytes);
        std::vector<unsigned char> want(ref.begin() + static_cast<std::ptrdiff_t>(ref_offset_rows * row_bytes),
                                        ref.begin() + static_cast<std::ptrdiff_t>((ref_offset_rows + good) * row_bytes));
        std::size_t first = 0;
        const std::size_t bad = diff_bytes(want, got.data(), got.size(), &first);
        g.record("layer chain " + label + " rank " + std::to_string(r) + " " + name, bad, got.size(),
                 bad ? "(first byte " + std::to_string(first) + ")" : "");
      };
      for (std::size_t li = 0; li < chain.size(); ++li) {
        const int l = chain[li];
        cmp_prefix("L" + std::to_string(l) + " hc residual", rec.residual[l],
                   rows[r].hc.as<unsigned char>() + li * static_cast<std::size_t>(w) * 40960, 40960);
        cmp_prefix("L" + std::to_string(l) + " next pre", rec.next_pre[l],
                   rows[r].pre.as<unsigned char>() + li * static_cast<std::size_t>(w) * 16, 16);
      }
      const int last = chain.back();
      cmp_prefix("L" + std::to_string(last) + " ffn input", rec.ffn_input[last], rows[r].ffn_input.p, 10240);
      cmp_prefix("L" + std::to_string(last) + " ffn post", rec.ffn_post[last], rows[r].ffn_post.p, 16);
      cmp_prefix("L" + std::to_string(last) + " ffn comb", rec.ffn_comb[last], rows[r].ffn_comb.p, 64);
      int last_index = -1, cand_layer = -1;
      for (int l : chain) {
        if (kind_of(l).index_source) last_index = l;
        if (kind_of(l).candidate_source) cand_layer = l;
      }
      if (last_index >= 0) cmp_prefix("L" + std::to_string(last_index) + " lists", rec.lists[last_index], rows[r].lists.p, 2048);
      if (cand_layer >= 0 && good > 0) {
        const auto got = download(rows[r].cand.p, static_cast<std::size_t>(good) * 8192);
        std::size_t bad = 0, bytes = 0;
        for (int i = 0; i < good; ++i) {
          if (owner_of(static_cast<long long>(p0) + i) != r) continue;
          for (int b = 0; b < 8192; ++b)
            bad += got[static_cast<std::size_t>(i) * 8192 + b] != rec.cand[cand_layer][static_cast<std::size_t>(i) * 8192 + b];
          bytes += 8192;
        }
        g.record("layer chain " + label + " rank " + std::to_string(r) + " L20 candidates (owned)", bad, bytes);
      }
    }
    // Roll back to `good` accepted rows; the state must equal the stepwise decode.
    for (int r = 0; r < 2; ++r) {
      cudaStream_t s;
      CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      for (std::size_t li = 0; li < chain.size(); ++li) {
        MirageV41PrefillAttentionV1 a = attention_args(weights[li], r, st[r], rope.as<float>(), rows[r], 0, p0, w,
                                                       rows[r].workspace.p, rows[r].workspace.bytes);
        a.journal = journals[r][li].p;
        a.journal_bytes = journals[r][li].bytes;
        CK(mirage_v41_prefill_journal_restore(&a, good, s));
      }
      CK(cudaStreamSynchronize(s));
      CK(cudaStreamDestroy(s));
      const auto got = snapshot(st[r]);
      for (auto& [name, bytes] : rec.states.at(good)) {
        if (name == "topk" || name == "cand") continue;  // per-step decode workspace
        std::size_t first = 0;
        const std::size_t bad = diff_bytes(bytes, got.at(name).data(), bytes.size(), &first);
        g.record("state " + name + " " + label + " restored to " + std::to_string(good) + " rank " + std::to_string(r),
                 bad, bytes.size(), bad ? "(first byte " + std::to_string(first) + ")" : "");
      }
    }
  }
}

// ------------------------------------------------------------------- bench
// Rank 0 of TP2 with the collectives left out (no-op hooks: it scores the rows
// it owns, as in serving), spans of 4096 rows: M = 4096 at p0 = 0 and a
// 32,768-row super-chunk (8 spans at p0 = 0, 4096, .., 28672).
// --bench-null-scorer skips the dense scores (the R-idx scorer is V4's), which
// isolates the attention side's own cost.
cudaError_t null_score(const void*, const void*, const void*, const void*, int, const void*, int, int, const void*,
                       long long, int, int, void*, int, cudaStream_t) {
  return cudaSuccess;
}

void bench(const MirageV41Prefill* k, bool null_scorer) {
  const int span = 4096, spans = 8, positions = span * spans;
  const std::vector<std::vector<int>> chains = {{0}, {2, 3}, {20, 21, 24}};
  MirageV41IndexerOps ops = test_ops();
  if (null_scorer) ops.scores = null_score;
  std::map<int, std::pair<double, double>> result;  // layer -> (us/row at p0 0, us/row over 32K)
  for (const auto& chain : chains) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 99 + l));
    Buffer rope = make_rope_table(positions + 2);
    ChainState st;
    st.init(chain, ratio == 0 ? 0 : positions / ratio + 8, 3);
    std::size_t workspace_bytes = 0;
    for (int l : chain)
      workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, span));
    RankRows rows;
    rows.hc = Buffer(static_cast<std::size_t>(span) * 40960 * chain.size());
    rows.pre = Buffer(static_cast<std::size_t>(span) * 16 * chain.size());
    rows.ffn_input = Buffer(static_cast<std::size_t>(span) * 10240);
    rows.ffn_post = Buffer(static_cast<std::size_t>(span) * 16);
    rows.ffn_comb = Buffer(static_cast<std::size_t>(span) * 64);
    rows.lists = Buffer(static_cast<std::size_t>(span) * 2048);
    rows.cand = Buffer(static_cast<std::size_t>(span) * 8192);
    rows.workspace = Buffer(workspace_bytes);
    rand_bf16(rows.hc.p, rows.hc.bytes / 2, 5, -1.0F, 1.0F);
    rand_f32(rows.pre.p, rows.pre.bytes / 4, 6, 0.1F, 0.9F);
    std::printf("bench chain [");
    for (int l : chain) std::printf(" %d", l);
    std::printf(" ] workspace %.1f MiB (%zu B/row at 4096 rows)\n", workspace_bytes / 1048576.0,
                workspace_bytes / span);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    std::map<int, double> first, total;
    for (int warm = 0; warm < 2; ++warm) {
      for (int sp = 0; sp < (warm == 0 ? 1 : spans); ++sp) {
        const int p0 = sp * span;
        for (std::size_t li = 0; li < chain.size(); ++li) {
          MirageV41PrefillAttentionV1 args =
              attention_args(weights[li], 0, st, rope.as<float>(), rows, 0, p0, span, rows.workspace.p, workspace_bytes);
          args.hc = rows.hc.as<unsigned char>() + li * static_cast<std::size_t>(span) * 40960;
          args.pre = rows.pre.as<float>() + li * static_cast<std::size_t>(span) * 4;
          args.indexer = &ops;
          args.all_reduce = no_all_reduce;
          args.all_gather = no_all_gather;
          CK(cudaEventRecord(a, s));
          CK(mirage_v41_prefill_attention(k, &args, s));
          CK(cudaEventRecord(b, s));
          CK(cudaEventSynchronize(b));
          float ms = 0;
          CK(cudaEventElapsedTime(&ms, a, b));
          if (warm == 1) {
            if (sp == 0) first[chain[li]] = ms;
            total[chain[li]] += ms;
          }
        }
      }
    }
    for (int l : chain) {
      result[l] = {first[l] * 1000.0 / span, total[l] * 1000.0 / positions};
      std::printf("  layer %2d: M=4096 p0=0 %.2f us/row (%.1f ms); 32K super-chunk %.2f us/row (%.1f ms)\n", l,
                  result[l].first, first[l], result[l].second, total[l]);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaStreamDestroy(s));
  }
  // The 40-layer mix: window 0-1, ratio-2 sources 2/8/14, ratio-2 reuse (15),
  // layer 20, index sources 24/28/32/36 (as 24), ratio-1 reuse (15, as 21).
  const std::array<std::pair<int, int>, 6> mix{{{0, 2}, {2, 3}, {3, 15}, {20, 1}, {24, 4}, {21, 15}}};
  double m4096 = 0, m32k = 0;
  for (auto [layer, count] : mix) {
    m4096 += result[layer].first * count;
    m32k += result[layer].second * count;
  }
  std::printf("bench weighted over 40 layers (rank 0 of TP2, collectives excluded, %s%s): M=4096 %.2f "
              "us/row-layer; 32K super-chunk %.2f us/row-layer\n",
              kOpsName, null_scorer ? ", scorer skipped" : "", m4096 / 40, m32k / 40);
}

// Small spans (speculative verify, short turns): rank 0 of TP2 with no-op
// hooks, one span of w full rows per layer at p0 (the state is rewritten in
// place each repetition; timing only). Per layer: the stream time of the call as
// launched (host launch gaps included) and of the same call replayed as a CUDA
// graph (launch overhead removed), median of 20.
void bench_small(const MirageV41Prefill* k) {
  const std::vector<std::vector<int>> chains = {{0}, {2, 3}, {20, 21, 24}};
  const std::vector<int> positions = {0, 16384, 65536};
  const std::vector<int> widths = {1, 3, 5, 8};
  const MirageV41IndexerOps& ops = test_ops();
  std::map<std::tuple<int, int, int>, std::pair<double, double>> result;  // (p0, w, layer) -> (eager, graph) us
  for (const auto& chain : chains) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 99 + l));
    const int max_position = positions.back() + 16;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState st;
    st.init(chain, ratio == 0 ? 0 : max_position / ratio + 8, 3);
    std::size_t workspace_bytes = 0;
    for (int l : chain)
      workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, 8));
    RankRows rows;
    rows.hc = Buffer(8ULL * 40960 * chain.size());
    rows.pre = Buffer(8ULL * 16 * chain.size());
    rows.ffn_input = Buffer(8ULL * 10240);
    rows.ffn_post = Buffer(8ULL * 16);
    rows.ffn_comb = Buffer(8ULL * 64);
    rows.lists = Buffer(8ULL * 2048);
    rows.cand = Buffer(8ULL * 8192);
    rows.workspace = Buffer(workspace_bytes);
    rand_bf16(rows.hc.p, rows.hc.bytes / 2, 5, -1.0F, 1.0F);
    rand_f32(rows.pre.p, rows.pre.bytes / 4, 6, 0.1F, 0.9F);
    CK(cudaMemset(rows.cand.p, 0xff, rows.cand.bytes));
    CK(cudaDeviceSynchronize());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    for (int p0 : positions)
      for (int w : widths)
        for (std::size_t li = 0; li < chain.size(); ++li) {
          // The hc / pre rows are overwritten in place by each call; their values
          // only matter for the timing through NaN-free arithmetic.
          MirageV41PrefillAttentionV1 args =
              attention_args(weights[li], 0, st, rope.as<float>(), rows, 0, p0, w, rows.workspace.p, workspace_bytes);
          args.hc = rows.hc.as<unsigned char>() + li * 8ULL * 40960;
          args.pre = rows.pre.as<float>() + li * 8ULL * 4;
          args.indexer = &ops;
          args.all_reduce = no_all_reduce;
          args.all_gather = no_all_gather;
          for (int warm = 0; warm < 2; ++warm) CK(mirage_v41_prefill_attention(k, &args, s));
          std::vector<double> eager, graphed;
          for (int rep = 0; rep < 20; ++rep) {
            CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(a, s));
            CK(mirage_v41_prefill_attention(k, &args, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            eager.push_back(ms * 1000.0);
          }
          cudaGraph_t graph{};
          cudaGraphExec_t exec{};
          CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
          const cudaError_t captured = mirage_v41_prefill_attention(k, &args, s);
          CK(cudaStreamEndCapture(s, &graph));
          CK(captured);
          CK(cudaGraphInstantiate(&exec, graph, 0));
          for (int rep = 0; rep < 22; ++rep) {
            CK(cudaEventRecord(a, s));
            CK(cudaGraphLaunch(exec, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (rep >= 2) graphed.push_back(ms * 1000.0);
          }
          CK(cudaGraphExecDestroy(exec));
          CK(cudaGraphDestroy(graph));
          const auto key = std::make_tuple(p0, w, chain[li]);
          result[key] = {median(eager), median(graphed)};
          std::printf("bench-small layer %2d p0=%6d w=%d: eager %8.1f us, graph %8.1f us\n", chain[li], p0, w,
                      result[key].first, result[key].second);
          std::fflush(stdout);
        }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaStreamDestroy(s));
  }
  // The 40-layer mix as in bench(): 0 (x2), 2 (x3), 3 (x15), 20 (x1), 24 (x4), 21 (x15).
  const std::array<std::pair<int, int>, 6> mix{{{0, 2}, {2, 3}, {3, 15}, {20, 1}, {24, 4}, {21, 15}}};
  for (int p0 : positions)
    for (int w : widths) {
      double eager = 0, graphed = 0;
      for (auto [layer, count] : mix) {
        eager += result[std::make_tuple(p0, w, layer)].first * count;
        graphed += result[std::make_tuple(p0, w, layer)].second * count;
      }
      std::printf("bench-small 40 layers (rank 0 of TP2, collectives excluded) p0=%6d w=%d: eager %.2f ms, graph "
                  "%.2f ms\n",
                  p0, w, eager / 1000.0, graphed / 1000.0);
    }
}

// P1 gate: WO-A / WO-B of four TP4 ranks (host threads, loopback hooks) with
// the BF16 partial gather (MIRAGE_V41_PREFILL_WO_B_GATHER=1, the prefill
// default at world 4) against the FP32 R4 all-reduce path (=0): every rank's
// output bytes equal, and equal across ranks. The R4 hook folds on the host
// (acc = x0, acc += x_r in rank order, IEEE round to nearest: r4_fold.hpp).
struct Loop4 {
  std::mutex mutex;
  std::condition_variable changed;
  void* data[4]{};
  int arrived{};
  std::uint64_t round{};
  std::atomic<int> gathers{0}, reduces{0};
  void meet(std::unique_lock<std::mutex>& lock) {
    const auto current = round;
    if (++arrived == 4) {
      arrived = 0;
      ++round;
      changed.notify_all();
      return;
    }
    changed.wait(lock, [&] { return round != current; });
  }
};
struct Loop4Rank {
  Loop4* loop;
  int rank;
};
bool loop4_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  auto& self = *static_cast<Loop4Rank*>(opaque);
  ++self.loop->gathers;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
  std::unique_lock lock(self.loop->mutex);
  self.loop->data[self.rank] = data;
  self.loop->meet(lock);
  void* sources[4];
  for (int r = 0; r < 4; ++r) sources[r] = self.loop->data[r];
  lock.unlock();
  bool ok = true;
  for (int r = 0; r < 4; ++r)
    if (r != self.rank)
      ok = ok && cudaMemcpyAsync(static_cast<unsigned char*>(data) + r * part_bytes,
                                 static_cast<const unsigned char*>(sources[r]) + r * part_bytes, part_bytes,
                                 cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
  ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
  lock.lock();
  self.loop->meet(lock);
  return ok;
}
bool loop4_reduce(void* opaque, void* data, std::size_t count, int dtype, cudaStream_t stream) {
  auto& self = *static_cast<Loop4Rank*>(opaque);
  ++self.loop->reduces;
  if (dtype != 1 || cudaStreamSynchronize(stream) != cudaSuccess) return false;
  std::unique_lock lock(self.loop->mutex);
  self.loop->data[self.rank] = data;
  self.loop->meet(lock);
  void* sources[4];
  for (int r = 0; r < 4; ++r) sources[r] = self.loop->data[r];
  lock.unlock();
  std::vector<float> parts(4 * count), sum(count);
  bool ok = true;
  for (int r = 0; r < 4; ++r)
    ok = ok && cudaMemcpy(parts.data() + r * count, sources[r], count * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
  for (std::size_t i = 0; i < count; ++i) {
    volatile float acc = parts[i];
    for (int r = 1; r < 4; ++r) acc = acc + parts[r * count + i];
    sum[i] = acc;
  }
  lock.lock();
  self.loop->meet(lock);  // every rank read every partial
  lock.unlock();
  ok = ok && cudaMemcpy(data, sum.data(), count * 4, cudaMemcpyHostToDevice) == cudaSuccess;
  lock.lock();
  self.loop->meet(lock);
  return ok;
}

void wo_gather_gates(Gates& g, const MirageV41Prefill* k) {
  using mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
  constexpr int max_rows = 1100;
  struct RankBuffers {
    Buffer wo_a{2ULL * 1024 * 4096}, wo_a_scale{64 * 128}, wo_b{5120ULL * 2048}, wo_b_scale{160 * 64};
    Buffer input{max_rows * 8192ULL * 2}, o{max_rows * 8192ULL * 2};
    Buffer lora{max_rows * 2048ULL * 2}, fp8{max_rows * 2048ULL}, scale{max_rows * 64ULL};
    Buffer partial{max_rows * 5120ULL * 2}, partial32{max_rows * 5120ULL * 4};
    Buffer gemm{pf::fp8_gemm_scratch_bytes(max_rows, 4096)}, staging{max_rows * 65536ULL};
    Buffer out_fp32{max_rows * 5120ULL * 2}, out_gather{max_rows * 5120ULL * 2};
  };
  std::vector<std::unique_ptr<RankBuffers>> ranks;
  for (int r = 0; r < 4; ++r) {
    ranks.push_back(std::make_unique<RankBuffers>());
    auto& b = *ranks.back();
    rand_fp8(b.wo_a.p, b.wo_a.bytes, 911 + r, 2.0F);
    rand_u8(b.wo_a_scale.p, b.wo_a_scale.bytes, 921 + r, 118, 121);
    rand_fp8(b.wo_b.p, b.wo_b.bytes, 931 + r, 2.0F);
    rand_u8(b.wo_b_scale.p, b.wo_b_scale.bytes, 941 + r, 118, 121);
    rand_bf16(b.input.p, max_rows * 8192ULL, 951 + r, -2.0F, 2.0F);
  }
  for (const auto profile : {V41AttentionProfile::flash_1017_v1, V41AttentionProfile::september_v1})
    for (const int rows : {9, 17, 300, 512, 513, 1100})
    for (const bool whole : {false, true}) {
      const int chunk_rows = whole ? rows : 512;
      for (const int gather : {0, 1}) {
        setenv("MIRAGE_V41_PREFILL_WO_B_GATHER", gather ? "1" : "0", 1);
        Loop4 loop;
        std::array<Loop4Rank, 4> hooks{{{&loop, 0}, {&loop, 1}, {&loop, 2}, {&loop, 3}}};
        std::array<cudaError_t, 4> status{};
        auto run = [&](int r) {
          CK(cudaSetDevice(0));
          auto& b = *ranks[r];
          cudaStream_t s{};
          CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
          CK(cudaMemcpyAsync(b.o.p, b.input.p, static_cast<std::size_t>(rows) * 8192 * 2, cudaMemcpyDeviceToDevice, s));
          CK(cudaMemsetAsync(b.staging.p, 0x5a, b.staging.bytes, s));
          pf::WoArgs a{};
          a.rows = rows;
          a.groups = 2;
          a.o = b.o.p;
          a.wo_a = b.wo_a.p;
          a.wo_a_scale = b.wo_a_scale.p;
          a.wo_b = b.wo_b.p;
          a.wo_b_scale = b.wo_b_scale.p;
          a.o_lora = b.lora.p;
          a.o_fp8 = b.fp8.p;
          a.o_scale = b.scale.p;
          a.partial = b.partial.p;
          a.partial32 = b.partial32.as<float>();
          a.gemm_scratch = b.gemm.p;
          a.out = gather ? b.out_gather.p : b.out_fp32.p;
          a.all_reduce = loop4_reduce;
          a.all_gather = loop4_gather;
          a.collective = &hooks[r];
          a.rank = r;
          a.gather_staging = b.staging.p;
          a.gather_staging_bytes = static_cast<std::size_t>(rows) * 65536;
          a.gather_chunk_rows = whole ? 0 : 512;
          a.attention_profile = profile;
          status[r] = pf::wo(*k, a, s);
          CK(cudaStreamSynchronize(s));
          CK(cudaStreamDestroy(s));
        };
        std::vector<std::thread> threads;
        for (int r = 1; r < 4; ++r) threads.emplace_back(run, r);
        run(0);
        for (auto& t : threads) t.join();
        for (int r = 0; r < 4; ++r)
          g.record("wo gather=" + std::to_string(gather) + " rows=" + std::to_string(rows) + " rank " +
                       std::to_string(r) + " status",
                   status[r] == cudaSuccess ? 0 : 1, 1);
        // The path under test ran: gathers only (4 ranks x chunks) or reductions only.
        const int chunks = (rows + chunk_rows - 1) / chunk_rows;
        g.record("wo gather=" + std::to_string(gather) + " rows=" + std::to_string(rows) + " path",
                 gather ? (loop.gathers == 4 * chunks && loop.reduces == 0 ? 0 : 1)
                        : (loop.reduces == 4 && loop.gathers == 0 ? 0 : 1),
                 1);
      }
      unsetenv("MIRAGE_V41_PREFILL_WO_B_GATHER");
      const auto bytes = static_cast<std::size_t>(rows) * 5120 * 2;
      const std::string label = "wo TP4 profile=" + std::to_string(static_cast<std::uint32_t>(profile)) +
                                " rows=" + std::to_string(rows) + (whole ? " whole" : " chunks of 512");
      for (int r = 0; r < 4; ++r) {
        g.compare(label + " rank " + std::to_string(r) + " BF16 gather == FP32 R4", ranks[r]->out_gather.p,
                  ranks[r]->out_fp32.p, bytes);
        if (r != 0) g.compare(label + " rank " + std::to_string(r) + " == rank 0", ranks[r]->out_gather.p,
                              ranks[0]->out_gather.p, bytes);
      }
    }
}

// Verify-span attention at TP world 4 (M10-2): one rank (`rank`), no-op
// collectives, one span of w full rows per layer at p0, per layer kind. Per
// (layer, p0, w): the call's stream time as launched (eager, host launch gaps
// included) and replayed as a CUDA graph (launch overhead removed), median of
// 20, and the eager time per step (the attention entry's stage marks; median
// per stage). Timing only: the state is rewritten in place each repetition.
struct StageEvents {
  std::vector<std::pair<const char*, cudaEvent_t>> marks;
  std::vector<cudaEvent_t> pool;
  std::size_t used = 0;
  static void mark(void* user, const char* stage, cudaStream_t stream) {
    auto* self = static_cast<StageEvents*>(user);
    if (self->used == self->pool.size()) {
      cudaEvent_t e{};
      CK(cudaEventCreate(&e));
      self->pool.push_back(e);
    }
    cudaEvent_t e = self->pool[self->used++];
    CK(cudaEventRecord(e, stream));
    self->marks.emplace_back(stage, e);
  }
  void reset() {
    marks.clear();
    used = 0;
  }
  ~StageEvents() {
    for (cudaEvent_t e : pool) cudaEventDestroy(e);
  }
};

// L1 gate: TP4 verify spans with the L1 schedules (one-launch index q of the
// four shares, multi-CTA selection of few queries) against the same calls with
// both switched off (MIRAGE_V41_SPAN_INDEX_Q_FUSED=0, MIRAGE_V41_SPAN_SELECT_CTAS
// =0, the pre-L1 schedules), one GPU (world 4, rank r, no all-gather: the
// Indexer scores every owner's rows locally, no WO-B all-reduce), the same
// initial state: every output row, list, layer-20 candidate row and state byte
// must be equal. Chains [2, 3] and [20, 21, 24] (layer-major), w = 1..8, p0
// across owner blocks (1022: a span split over two owners), short and long
// contexts.
void tp4_span_ab(Gates& g, const MirageV41Prefill* k, const std::vector<int>& positions_in,
                 const std::vector<int>& widths_in) {
  constexpr int world = 4;
  const std::vector<int> positions =
      positions_in.empty() ? std::vector<int>{600, 1022, 2045, 16384, 50000, 102700} : positions_in;
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{1, 2, 3, 4, 5, 6, 8} : widths_in;
  const std::size_t cap =
      std::max<std::size_t>(8, static_cast<std::size_t>(*std::max_element(widths.begin(), widths.end())));
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  const std::vector<std::vector<int>> chains = {{2, 3}, {20, 21, 24}};
  for (const auto& chain : chains) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 77 + l));
    const int max_position = *std::max_element(positions.begin(), positions.end()) + 16;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState initial;
    initial.init(chain, max_position / ratio + 8, 41);
    std::size_t workspace_bytes = 0, journal_bytes = 0;
    for (int l : chain) {
      workspace_bytes =
          std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, static_cast<int>(cap)));
      journal_bytes =
          std::max<std::size_t>(journal_bytes, mirage_v41_prefill_journal_bytes(l, static_cast<int>(cap)));
    }
    const std::size_t layers = chain.size();
    Buffer hc_in(cap * 40960 * layers), pre_in(cap * 16 * layers);
    rand_bf16(hc_in.p, hc_in.bytes / 2, 51, -1.0F, 1.0F);
    rand_f32(pre_in.p, pre_in.bytes / 4, 52, 0.1F, 0.9F);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int p0 : positions)
      for (int w : widths)
        for (int rank : {0}) {  // one GPU: rank 0 (all_reduce / all_gather both null)
          struct Result {
            std::map<std::string, std::vector<unsigned char>> state;
            std::vector<unsigned char> hc, pre, ffn_input, ffn_post, ffn_comb, lists, cand;
          };
          auto run = [&](bool l1) {
            if (l1) {
              unsetenv("MIRAGE_V41_SPAN_INDEX_Q_FUSED");
              unsetenv("MIRAGE_V41_SPAN_SELECT_CTAS");
            } else {
              setenv("MIRAGE_V41_SPAN_INDEX_Q_FUSED", "0", 1);
              setenv("MIRAGE_V41_SPAN_SELECT_CTAS", "0", 1);
            }
            ChainState st;
            st.copy_from(initial);
            RankRows rows;
            rows.hc = Buffer(hc_in.bytes);
            rows.pre = Buffer(pre_in.bytes);
            CK(cudaMemcpy(rows.hc.p, hc_in.p, hc_in.bytes, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(rows.pre.p, pre_in.p, pre_in.bytes, cudaMemcpyDeviceToDevice));
            rows.ffn_input = Buffer(cap * 10240);
            rows.ffn_post = Buffer(cap * 16);
            rows.ffn_comb = Buffer(cap * 64);
            rows.lists = Buffer(cap * 2048);
            rows.cand = Buffer(cap * 8192);
            rows.workspace = Buffer(workspace_bytes);
            for (Buffer* b : {&rows.ffn_input, &rows.ffn_post, &rows.ffn_comb, &rows.lists, &rows.cand})
              CK(cudaMemset(b->p, 0xff, b->bytes));
            Buffer journal(journal_bytes);
            for (std::size_t li = 0; li < layers; ++li) {
              MirageV41PrefillAttentionV1 a = attention_args(weights[li], rank, st, rope.as<float>(), rows, 0, p0,
                                                             w, rows.workspace.p, workspace_bytes);
              a.world = world;
              a.hc = rows.hc.as<unsigned char>() + li * cap * 40960;
              a.pre = rows.pre.as<float>() + li * cap * 4;
              a.indexer = &ops;
              a.indexer_world = &world_ops;
              a.all_reduce = nullptr;  // one GPU: the Indexer scores every owner's rows
              a.all_gather = nullptr;
              a.journal = journal.p;
              a.journal_bytes = journal_bytes;
              CK(mirage_v41_prefill_attention(k, &a, s));
            }
            CK(cudaStreamSynchronize(s));
            Result r;
            r.state = snapshot(st);
            r.hc = download(rows.hc.p, rows.hc.bytes);
            r.pre = download(rows.pre.p, rows.pre.bytes);
            r.ffn_input = download(rows.ffn_input.p, static_cast<std::size_t>(w) * 10240);
            r.ffn_post = download(rows.ffn_post.p, static_cast<std::size_t>(w) * 16);
            r.ffn_comb = download(rows.ffn_comb.p, static_cast<std::size_t>(w) * 64);
            r.lists = download(rows.lists.p, static_cast<std::size_t>(w) * 2048);
            r.cand = download(rows.cand.p, static_cast<std::size_t>(w) * 8192);
            return r;
          };
          const Result off = run(false), on = run(true);
          unsetenv("MIRAGE_V41_SPAN_INDEX_Q_FUSED");
          unsetenv("MIRAGE_V41_SPAN_SELECT_CTAS");
          std::string label = "tp4 span L1 vs pre-L1 chain [";
          for (int l : chain) label += " " + std::to_string(l);
          label += " ] p0=" + std::to_string(p0) + " w=" + std::to_string(w) + " rank " + std::to_string(rank);
          auto cmp = [&](const std::string& name, const std::vector<unsigned char>& a,
                         const std::vector<unsigned char>& b) {
            std::size_t first = 0;
            const std::size_t bad =
                a.size() != b.size() ? a.size() + b.size() : diff_bytes(a, b.data(), b.size(), &first);
            g.record(label + " " + name, bad, a.size(), bad ? "(first byte " + std::to_string(first) + ")" : "");
          };
          cmp("hc rows", off.hc, on.hc);
          cmp("pre rows", off.pre, on.pre);
          cmp("ffn input", off.ffn_input, on.ffn_input);
          cmp("ffn post", off.ffn_post, on.ffn_post);
          cmp("ffn comb", off.ffn_comb, on.ffn_comb);
          cmp("lists", off.lists, on.lists);
          cmp("L20 candidates", off.cand, on.cand);
          for (const auto& [name, bytes] : off.state) cmp("state " + name, bytes, on.state.at(name));
        }
    CK(cudaStreamDestroy(s));
  }
}

// L1 gate: the TP4 span Indexer on four emulated ranks (host threads, one
// GPU, in-place byte all-gather) against one GPU scoring every owner's rows
// with the block owner rule (MIRAGE_V41_SPAN_INDEXER_ROWS=0): every rank's
// lists (all rows, after the gather) and the layer-20 candidate rows of the
// rows it owns. Run with the L1 row split (owner(p) = p % 4 for calls of <= 8
// rows) and with the block rule. Layer 2 (ratio 2), and layer 20 then 24
// (candidates), w = 1..8, p0 across owner blocks and contexts.
struct Tp4Gather {
  static constexpr int kRanks = 4;
  std::mutex m;
  std::condition_variable cv;
  int arrived = 0;
  unsigned generation = 0;
  std::array<void*, kRanks> data{};
  std::array<int, kRanks> calls{};  // A1e: collectives per rank (the A/B gates check the path taken)
  std::array<cudaEvent_t, kRanks> ready{}, copied{};
  Tp4Gather() {
    for (int r = 0; r < kRanks; ++r) {
      CK(cudaEventCreateWithFlags(&ready[r], cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&copied[r], cudaEventDisableTiming));
    }
  }
  ~Tp4Gather() {
    for (int r = 0; r < kRanks; ++r) {
      cudaEventDestroy(ready[r]);
      cudaEventDestroy(copied[r]);
    }
  }
  void barrier() {
    std::unique_lock lock(m);
    const unsigned g = generation;
    if (++arrived == kRanks) {
      arrived = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lock, [&] { return generation != g; });
    }
  }
};
struct Tp4Hook {
  Tp4Gather* tp;
  int rank;
};
bool tp4_all_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  auto* h = static_cast<Tp4Hook*>(opaque);
  Tp4Gather& tp = *h->tp;
  const int r = h->rank;
  ++tp.calls[r];
  tp.data[r] = data;
  if (cudaEventRecord(tp.ready[r], stream) != cudaSuccess) return false;
  tp.barrier();
  for (int o = 0; o < Tp4Gather::kRanks; ++o) {
    if (o == r) continue;
    if (cudaStreamWaitEvent(stream, tp.ready[o]) != cudaSuccess ||
        cudaMemcpyAsync(static_cast<unsigned char*>(data) + o * part_bytes,
                        static_cast<const unsigned char*>(tp.data[o]) + o * part_bytes, part_bytes,
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
      return false;
  }
  if (cudaEventRecord(tp.copied[r], stream) != cudaSuccess) return false;
  tp.barrier();
  for (int o = 0; o < Tp4Gather::kRanks; ++o)
    if (o != r && cudaStreamWaitEvent(stream, tp.copied[o]) != cudaSuccess) return false;
  return true;
}

// R4 FP32 all-reduce of four emulated ranks (dtype 1 only: the span WO-B
// reduce): every rank gets ((x0 + x1) + x2) + x3 per element, in place.
__global__ void r4_fold_fp32(const float* x0, const float* x1, const float* x2, const float* x3, float* out,
                             long long count) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) out[i] = __fadd_rn(__fadd_rn(__fadd_rn(x0[i], x1[i]), x2[i]), x3[i]);
}
struct Tp4Reduce {
  Tp4Gather tp;
  std::array<Buffer, 4> temp;
};
struct Tp4ReduceHook {
  Tp4Reduce* tr;
  int rank;
};
bool tp4_all_reduce(void* opaque, void* data, std::size_t count, int dtype, cudaStream_t stream) {
  auto* h = static_cast<Tp4ReduceHook*>(opaque);
  Tp4Gather& tp = h->tr->tp;
  const int r = h->rank;
  if (dtype != 1) return false;
  Buffer& temp = h->tr->temp[static_cast<std::size_t>(r)];
  if (temp.bytes < count * 4) temp = Buffer(count * 4);
  ++tp.calls[r];
  tp.data[r] = data;
  if (cudaEventRecord(tp.ready[r], stream) != cudaSuccess) return false;
  tp.barrier();
  for (int o = 0; o < 4; ++o)
    if (o != r && cudaStreamWaitEvent(stream, tp.ready[o]) != cudaSuccess) return false;
  r4_fold_fp32<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      static_cast<const float*>(tp.data[0]), static_cast<const float*>(tp.data[1]),
      static_cast<const float*>(tp.data[2]), static_cast<const float*>(tp.data[3]), temp.as<float>(),
      static_cast<long long>(count));
  if (cudaEventRecord(tp.copied[r], stream) != cudaSuccess) return false;
  tp.barrier();  // every rank has read every input
  for (int o = 0; o < 4; ++o)
    if (o != r && cudaStreamWaitEvent(stream, tp.copied[o]) != cudaSuccess) return false;
  return cudaMemcpyAsync(data, temp.p, count * 4, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}
struct Tp4Hooks {  // one opaque for both hooks of a rank
  Tp4Hook gather;
  Tp4ReduceHook reduce;
};
bool tp4_hooks_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  return tp4_all_gather(&static_cast<Tp4Hooks*>(opaque)->gather, data, part_bytes, stream);
}
bool tp4_hooks_reduce(void* opaque, void* data, std::size_t count, int dtype, cudaStream_t stream) {
  return tp4_all_reduce(&static_cast<Tp4Hooks*>(opaque)->reduce, data, count, dtype, stream);
}

// A1d gate (--tp4-qkv-split): (1) component: the four ranks' column-split
// q_a / kv slices, unpacked from the shared slot buffer, against fp8_gemm_rows
// of the whole wq_a / wkv, zero tolerance, w = 1..16; (2) the whole attention
// side on four emulated ranks (host threads, one GPU, byte all-gather and R4
// FP32 all-reduce) with MIRAGE_V41_SPAN_QKV_SPLIT=1 against =0: every rank's
// row buffers and session state after the chain, zero tolerance.
// A1e: the same four-rank A/B for any per-call switch (`env` = "0" vs "1"):
// --tp4-wo-b-gather runs it for MIRAGE_V41_SPAN_WO_B_GATHER (the WO-B BF16
// partial gather + R4 fold vs the FP32 R4 all-reduce at <= 8 rows), without
// the qkv component part. Both directions: off, on, then off again (vs the
// first off: the A/B leaves no state behind).
void tp4_switch_gate(Gates& g, const MirageV41Prefill* k, const std::vector<int>& positions_in,
                     const std::vector<int>& widths_in, const char* env, const char* title, bool qkv_component,
                     int change_rows) {
  constexpr int world = 4;
  const std::vector<int> positions = positions_in.empty() ? std::vector<int>{300, 2045, 16383} : positions_in;
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{1, 2, 3, 4, 8, 9, 12, 16} : widths_in;
  const std::size_t cap =
      std::max<std::size_t>(8, static_cast<std::size_t>(*std::max_element(widths.begin(), widths.end())));
  // (1) component
  if (qkv_component) {
    Buffer a(cap * 5120), as(cap * 160), wq(1280ULL * 5120), wqs(40ULL * 160), wk(512ULL * 5120), wks(16ULL * 160);
    rand_fp8(a.p, a.bytes, 401, 448.0F);
    rand_u8(as.p, as.bytes, 402, 110, 130);
    rand_fp8(wq.p, wq.bytes, 403, 448.0F);
    rand_u8(wqs.p, wqs.bytes, 404, 100, 140);
    rand_fp8(wk.p, wk.bytes, 405, 448.0F);
    rand_u8(wks.p, wks.bytes, 406, 100, 140);
    Buffer ref_q(cap * 1280 * 2), ref_kv(cap * 512 * 2), q(ref_q.bytes), kv(ref_kv.bytes),
        staging(4 * pf::qkv_split_slot_bytes(static_cast<int>(cap))), scratch(pf::fp8_gemm_scratch_bytes(32, 5120));
    for (int w : widths) {
      CK(cudaMemset(q.p, 0x5a, q.bytes));
      CK(cudaMemset(kv.p, 0x5a, kv.bytes));
      CK(pf::fp8_gemm_rows(a.p, as.p, wq.p, wqs.p, ref_q.p, 1280, 1280, 0, w, 1280, 5120, scratch.p, nullptr));
      CK(pf::fp8_gemm_rows(a.p, as.p, wk.p, wks.p, ref_kv.p, 512, 512, 0, w, 512, 5120, scratch.p, nullptr));
      for (int r = 0; r < world; ++r)
        CK(pf::qkv_split_rows(a.p, as.p, wq.p, wqs.p, wk.p, wks.p, r, w, staging.p, nullptr));
      CK(pf::qkv_split_unpack(staging.p, w, q.p, kv.p, 512, nullptr));
      CK(cudaDeviceSynchronize());
      g.compare("qkv split q_a w=" + std::to_string(w) + " vs fp8_gemm_rows", q.p, ref_q.p,
                static_cast<std::size_t>(w) * 1280 * 2);
      g.compare("qkv split kv w=" + std::to_string(w) + " vs fp8_gemm_rows", kv.p, ref_kv.p,
                static_cast<std::size_t>(w) * 512 * 2);
    }
  }
  // (2) the attention side, split on vs off, four emulated ranks
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  for (const std::vector<int>& chain : {std::vector<int>{2, 3}, std::vector<int>{20, 21, 24}}) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 77 + l));
    const int max_position = *std::max_element(positions.begin(), positions.end()) + 32;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState initial;
    initial.init(chain, max_position / ratio + 8, 41);
    std::size_t workspace_bytes = 0, journal_bytes = 0;
    for (int l : chain) {
      workspace_bytes =
          std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, static_cast<int>(cap)));
      journal_bytes =
          std::max<std::size_t>(journal_bytes, mirage_v41_prefill_journal_bytes(l, static_cast<int>(cap)));
    }
    const std::size_t layers = chain.size();
    Buffer hc_in(cap * 40960 * layers), pre_in(cap * 16 * layers);
    rand_bf16(hc_in.p, hc_in.bytes / 2, 51, -1.0F, 1.0F);
    rand_f32(pre_in.p, pre_in.bytes / 4, 52, 0.1F, 0.9F);
    for (int p0 : positions)
      for (int w : widths) {
        struct Result {
          std::map<std::string, std::vector<unsigned char>> state;
          std::vector<unsigned char> hc, pre, ffn_input, ffn_post, ffn_comb, lists, cand;
          int gathers = 0, reduces = 0;  // this rank's collectives
        };
        auto run = [&](bool split) {
          setenv(env, split ? "1" : "0", 1);
          std::array<Result, world> results;
          std::array<std::string, world> errors;
          Tp4Reduce reduce;
          Tp4Gather gather;
          std::array<ChainState, world> st;
          std::array<RankRows, world> rows;
          for (int r = 0; r < world; ++r) {
            st[r].copy_from(initial);
            rows[r].hc = Buffer(hc_in.bytes);
            rows[r].pre = Buffer(pre_in.bytes);
            CK(cudaMemcpy(rows[r].hc.p, hc_in.p, hc_in.bytes, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(rows[r].pre.p, pre_in.p, pre_in.bytes, cudaMemcpyDeviceToDevice));
            rows[r].ffn_input = Buffer(cap * 10240);
            rows[r].ffn_post = Buffer(cap * 16);
            rows[r].ffn_comb = Buffer(cap * 64);
            rows[r].lists = Buffer(cap * 2048);
            rows[r].cand = Buffer(cap * 8192);
            rows[r].workspace = Buffer(workspace_bytes);
            for (Buffer* b : {&rows[r].ffn_input, &rows[r].ffn_post, &rows[r].ffn_comb, &rows[r].lists,
                              &rows[r].cand})
              CK(cudaMemset(b->p, 0xff, b->bytes));
          }
          CK(cudaDeviceSynchronize());
          auto rank_main = [&](int r) {
            try {
              CK(cudaSetDevice(0));
              cudaStream_t s;
              CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
              Tp4Hooks hooks{{&gather, r}, {&reduce, r}};
              Buffer journal(journal_bytes);
              for (std::size_t li = 0; li < layers; ++li) {
                // Every emulated rank reads rank 0's head slices (as --bench-span does); the replicated
                // wq_a / wkv are what the split divides.
                MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, st[r], rope.as<float>(), rows[r], 0,
                                                               p0, w, rows[r].workspace.p, workspace_bytes);
                a.world = world;
                a.rank = r;
                a.hc = rows[r].hc.as<unsigned char>() + li * cap * 40960;
                a.pre = rows[r].pre.as<float>() + li * cap * 4;
                a.indexer = &ops;
                a.indexer_world = &world_ops;
                a.all_reduce = tp4_hooks_reduce;
                a.all_gather = tp4_hooks_gather;
                a.collective = &hooks;
                a.journal = journal.p;
                a.journal_bytes = journal_bytes;
                CK(mirage_v41_prefill_attention(k, &a, s));
              }
              CK(cudaStreamSynchronize(s));
              CK(cudaStreamDestroy(s));
            } catch (const std::exception& ex) {
              errors[r] = ex.what();
            }
          };
          std::vector<std::thread> threads;
          for (int r = 0; r < world; ++r) threads.emplace_back(rank_main, r);
          for (auto& t : threads) t.join();
          for (int r = 0; r < world; ++r)
            if (!errors[r].empty()) throw std::runtime_error("rank " + std::to_string(r) + ": " + errors[r]);
          for (int r = 0; r < world; ++r) {
            Result& res = results[r];
            res.state = snapshot(st[r]);
            res.hc = download(rows[r].hc.p, rows[r].hc.bytes);
            res.pre = download(rows[r].pre.p, rows[r].pre.bytes);
            res.ffn_input = download(rows[r].ffn_input.p, static_cast<std::size_t>(w) * 10240);
            res.ffn_post = download(rows[r].ffn_post.p, static_cast<std::size_t>(w) * 16);
            res.ffn_comb = download(rows[r].ffn_comb.p, static_cast<std::size_t>(w) * 64);
            res.lists = download(rows[r].lists.p, static_cast<std::size_t>(w) * 2048);
            res.cand = download(rows[r].cand.p, static_cast<std::size_t>(w) * 8192);
            res.gathers = gather.calls[r];
            res.reduces = reduce.tp.calls[r];
          }
          return results;
        };
        const auto off = run(false);
        const auto on = run(true);
        const auto off_again = run(false);
        unsetenv(env);
        for (int r = 0; r < world; ++r) {
          std::string head = std::string("tp4 ") + title + " chain [";
          for (int l : chain) head += " " + std::to_string(l);
          head += " ] p0=" + std::to_string(p0) + " w=" + std::to_string(w) + " rank " + std::to_string(r);
          // The switch changed the path iff w <= change_rows: the arms' collective
          // sequences differ (else the byte comparisons below would prove nothing).
          const bool changed = on[r].gathers != off[r].gathers || on[r].reduces != off[r].reduces;
          g.record(head + (w <= change_rows ? " path changed" : " path unchanged") + " (gathers " +
                       std::to_string(off[r].gathers) + " -> " + std::to_string(on[r].gathers) + ", reduces " +
                       std::to_string(off[r].reduces) + " -> " + std::to_string(on[r].reduces) + ")",
                   changed == (w <= change_rows) ? 0 : 1, 1);
          for (const bool again : {false, true}) {
            const auto& x_arm = off[r];
            const auto& y_arm = again ? off_again[r] : on[r];
            const std::string label = head + (again ? " off then on then off" : " on vs off");
            auto cmp = [&](const std::string& what, const std::vector<unsigned char>& x,
                           const std::vector<unsigned char>& y) {
              std::size_t first = 0;
              const std::size_t bad =
                  x.size() != y.size() ? x.size() + y.size() : diff_bytes(x, y.data(), y.size(), &first);
              g.record(label + " " + what, bad, x.size(), bad ? "(first byte " + std::to_string(first) + ")" : "");
            };
            cmp("hc rows", x_arm.hc, y_arm.hc);
            cmp("pre rows", x_arm.pre, y_arm.pre);
            cmp("ffn input", x_arm.ffn_input, y_arm.ffn_input);
            cmp("ffn post", x_arm.ffn_post, y_arm.ffn_post);
            cmp("ffn comb", x_arm.ffn_comb, y_arm.ffn_comb);
            cmp("lists", x_arm.lists, y_arm.lists);
            cmp("L20 candidates", x_arm.cand, y_arm.cand);
            for (const auto& [what, bytes] : x_arm.state) cmp("state " + what, bytes, y_arm.state.at(what));
          }
        }
      }
  }
}
// P1a gate (--tp4-defer): deferred attention tails (MirageV41AttentionDefer,
// MIRAGE_V41_PREFILL_SUBCHUNKS >= 2 in the serve) on four emulated ranks (host
// threads, one GPU, byte all-gather): per layer K = 3 consecutive spans of n
// full rows each, the arm "deferred" passing a defer (a second stream per rank,
// its events and buffer; the stream joins `done` after each layer's spans, as
// the bindings' FFN does) against the arm "inline" (the same spans, no defer).
// Zero tolerance on every rank's hc / pre / FFN-side rows, the lists and
// candidates and the session state (window ring, compressed KV, index keys,
// tails); the arms' collective counts must be equal and the deferred arm must
// have deferred every span (can_defer).
void tp4_defer_gate(Gates& g, const MirageV41Prefill* k, const std::vector<int>& positions_in,
                    const std::vector<int>& widths_in) {
  constexpr int world = 4, spans = 3;
  const std::vector<int> positions = positions_in.empty() ? std::vector<int>{300, 2045, 16380} : positions_in;
  // 16: the span-twin kernels and the qkv-split gather inside the deferring call; 100: the whole-span tail;
  // 512: the P2 chunked tail (mhc_chunk_rows: F > 256) on the tail stream.
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{16, 100, 512} : widths_in;
  const int widest = *std::max_element(widths.begin(), widths.end());
  const std::size_t cap = static_cast<std::size_t>(spans * widest);
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  for (const std::vector<int>& chain : {std::vector<int>{2, 3}, std::vector<int>{20, 21, 24}}) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 77 + l));
    const int max_position = *std::max_element(positions.begin(), positions.end()) + static_cast<int>(cap) + 32;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState initial;
    initial.init(chain, max_position / ratio + 8, 41);
    std::size_t workspace_bytes = 0;
    for (int l : chain)
      workspace_bytes =
          std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, widest));
    const std::size_t defer_bytes = mirage_v41_prefill_attention_defer_bytes(widest);
    const std::size_t layers = chain.size();
    Buffer hc_in(cap * 40960 * layers), pre_in(cap * 16 * layers);
    rand_bf16(hc_in.p, hc_in.bytes / 2, 61, -1.0F, 1.0F);
    rand_f32(pre_in.p, pre_in.bytes / 4, 62, 0.1F, 0.9F);
    for (int p0 : positions)
      for (int n : widths) {
        struct Result {
          std::map<std::string, std::vector<unsigned char>> state;
          std::vector<unsigned char> hc, pre, ffn_input, ffn_post, ffn_comb, lists, cand;
          int gathers = 0, deferred = 0;
        };
        auto run = [&](bool defer) {
          std::array<Result, world> results;
          std::array<std::string, world> errors;
          Tp4Reduce reduce;
          Tp4Gather gather;
          std::array<ChainState, world> st;
          std::array<RankRows, world> rows;
          std::array<Buffer, world> buffers;
          for (int r = 0; r < world; ++r) {
            st[r].copy_from(initial);
            rows[r].hc = Buffer(hc_in.bytes);
            rows[r].pre = Buffer(pre_in.bytes);
            CK(cudaMemcpy(rows[r].hc.p, hc_in.p, hc_in.bytes, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(rows[r].pre.p, pre_in.p, pre_in.bytes, cudaMemcpyDeviceToDevice));
            rows[r].ffn_input = Buffer(cap * 10240);
            rows[r].ffn_post = Buffer(cap * 16);
            rows[r].ffn_comb = Buffer(cap * 64);
            rows[r].lists = Buffer(cap * 2048);
            rows[r].cand = Buffer(cap * 8192);
            rows[r].workspace = Buffer(workspace_bytes);
            buffers[r] = Buffer(defer_bytes);
            for (Buffer* b : {&rows[r].ffn_input, &rows[r].ffn_post, &rows[r].ffn_comb, &rows[r].lists,
                              &rows[r].cand, &buffers[r]})
              CK(cudaMemset(b->p, 0xff, b->bytes));
          }
          CK(cudaDeviceSynchronize());
          auto rank_main = [&](int r) {
            try {
              CK(cudaSetDevice(0));
              cudaStream_t s{}, side{};
              cudaEvent_t ready{}, done{};
              CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
              CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
              CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
              CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
              MirageV41AttentionDefer d{side, ready, done, buffers[r].p, defer_bytes};
              Tp4Hooks hooks{{&gather, r}, {&reduce, r}};
              for (std::size_t li = 0; li < layers; ++li) {
                for (int j = 0; j < spans; ++j) {
                  const int row0 = j * n;
                  MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, st[r], rope.as<float>(), rows[r],
                                                                 row0, p0 + row0, n, rows[r].workspace.p,
                                                                 workspace_bytes);
                  a.world = world;
                  a.rank = r;
                  a.hc = rows[r].hc.as<unsigned char>() + (li * cap + static_cast<std::size_t>(row0)) * 40960;
                  a.pre = rows[r].pre.as<float>() + (li * cap + static_cast<std::size_t>(row0)) * 4;
                  a.indexer = &ops;
                  a.indexer_world = &world_ops;
                  a.all_reduce = tp4_hooks_reduce;
                  a.all_gather = tp4_hooks_gather;
                  a.collective = &hooks;
                  if (defer) {
                    a.defer = &d;
                    if (mirage_v41_prefill_attention_can_defer(&a) == 0)
                      throw std::runtime_error("a span the deferred arm cannot defer");
                    ++results[r].deferred;
                  }
                  CK(mirage_v41_prefill_attention(k, &a, s));
                }
                if (defer) CK(cudaStreamWaitEvent(s, done, 0));  // the bindings' join before the FFN
              }
              CK(cudaStreamSynchronize(s));
              CK(cudaStreamSynchronize(side));
              CK(cudaEventDestroy(ready));
              CK(cudaEventDestroy(done));
              CK(cudaStreamDestroy(side));
              CK(cudaStreamDestroy(s));
            } catch (const std::exception& ex) {
              errors[r] = ex.what();
            }
          };
          std::vector<std::thread> threads;
          for (int r = 0; r < world; ++r) threads.emplace_back(rank_main, r);
          for (auto& t : threads) t.join();
          for (int r = 0; r < world; ++r)
            if (!errors[r].empty()) throw std::runtime_error("rank " + std::to_string(r) + ": " + errors[r]);
          for (int r = 0; r < world; ++r) {
            Result& res = results[r];
            res.state = snapshot(st[r]);
            res.hc = download(rows[r].hc.p, rows[r].hc.bytes);
            res.pre = download(rows[r].pre.p, rows[r].pre.bytes);
            res.ffn_input = download(rows[r].ffn_input.p, cap * 10240);
            res.ffn_post = download(rows[r].ffn_post.p, cap * 16);
            res.ffn_comb = download(rows[r].ffn_comb.p, cap * 64);
            res.lists = download(rows[r].lists.p, cap * 2048);
            res.cand = download(rows[r].cand.p, cap * 8192);
            res.gathers = gather.calls[r];
          }
          return results;
        };
        const auto inline_arm = run(false);
        const auto deferred_arm = run(true);
        for (int r = 0; r < world; ++r) {
          std::string head = "tp4 deferred tails chain [";
          for (int l : chain) head += " " + std::to_string(l);
          head += " ] p0=" + std::to_string(p0) + " spans=3x" + std::to_string(n) + " rank " + std::to_string(r);
          g.record(head + " every span deferred, same gathers (" + std::to_string(inline_arm[r].gathers) + " / " +
                       std::to_string(deferred_arm[r].gathers) + ")",
                   deferred_arm[r].deferred == spans * static_cast<int>(layers) &&
                           deferred_arm[r].gathers == inline_arm[r].gathers
                       ? 0
                       : 1,
                   1);
          auto cmp = [&](const std::string& what, const std::vector<unsigned char>& x,
                         const std::vector<unsigned char>& y) {
            std::size_t first = 0;
            const std::size_t bad =
                x.size() != y.size() ? x.size() + y.size() : diff_bytes(x, y.data(), y.size(), &first);
            g.record(head + " deferred vs inline " + what, bad, x.size(),
                     bad ? "(first byte " + std::to_string(first) + ")" : "");
          };
          const auto& x = inline_arm[r];
          const auto& y = deferred_arm[r];
          cmp("hc rows", x.hc, y.hc);
          cmp("pre rows", x.pre, y.pre);
          cmp("ffn input", x.ffn_input, y.ffn_input);
          cmp("ffn post", x.ffn_post, y.ffn_post);
          cmp("ffn comb", x.ffn_comb, y.ffn_comb);
          cmp("lists", x.lists, y.lists);
          cmp("L20 candidates", x.cand, y.cand);
          for (const auto& [what, bytes] : x.state) cmp("state " + what, bytes, y.state.at(what));
        }
      }
  }
}

void tp4_qkv_split_gate(Gates& g, const MirageV41Prefill* k, const std::vector<int>& positions,
                        const std::vector<int>& widths) {
  tp4_switch_gate(g, k, positions, widths, "MIRAGE_V41_SPAN_QKV_SPLIT", "qkv split", true, 16);
}

void tp4_indexer_split_gate(Gates& g, const MirageV41Prefill* k, const std::vector<int>& positions_in,
                            const std::vector<int>& widths_in) {
  constexpr int world = 4;
  const std::vector<int> positions =
      positions_in.empty() ? std::vector<int>{1021, 2045, 16383, 50001, 102700} : positions_in;
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8} : widths_in;
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  const MirageV41IndexerOps& ops = test_ops();
  const int max_position = *std::max_element(positions.begin(), positions.end()) + 16;
  Buffer rope = make_rope_table(max_position + 2);
  const int rows_cap = std::max(8, *std::max_element(widths.begin(), widths.end()));
  Buffer x(rows_cap * 5120ULL * 2), q_fp8(rows_cap * 1280ULL), q_scale(rows_cap * 40ULL);
  rand_bf16(x.p, rows_cap * 5120ULL, 61, -2.0F, 2.0F);
  rand_u8(q_fp8.p, rows_cap * 1280ULL, 62, 0, 126);  // E4M3 without NaN (0x7f / 0xff), both signs below
  {
    std::vector<unsigned char> host(rows_cap * 1280ULL);
    CK(cudaMemcpy(host.data(), q_fp8.p, host.size(), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i)
      if (i % 3 == 0) host[i] |= 0x80;
    CK(cudaMemcpy(q_fp8.p, host.data(), host.size(), cudaMemcpyHostToDevice));
  }
  rand_u8(q_scale.p, rows_cap * 40ULL, 63, 118, 126);
  struct Scratch {
    Buffer index_q, index_scale, weights, scores, counts, block_counts, cand_scratch, topk_scratch, gemm, lists, cand;
    explicit Scratch(int rows) {
      const auto owned = static_cast<std::size_t>(pf::indexer_owned_rows(rows, 2));
      index_q = Buffer(2 * owned * 2048 * 2);
      index_scale = Buffer(2 * owned * 16 * 4);
      weights = Buffer(2 * owned * 16 * 2);
      scores = Buffer(pf::indexer_scores_bytes(rows));
      counts = Buffer(owned * 4 + 256);
      block_counts = Buffer(owned * 4 + 256);
      cand_scratch = Buffer(kMirageV41CandidateScratchBytes);
      topk_scratch = Buffer(kMirageV41TopkScratchBytes);
      gemm = Buffer(pf::fp8_gemm_scratch_bytes(rows, 5120));
      lists = Buffer(static_cast<std::size_t>(rows) * 2048);
      cand = Buffer(static_cast<std::size_t>(rows) * 8192);
    }
  };
  for (const int ratio : {2, 1}) {
    const std::vector<int> chain = ratio == 2 ? std::vector<int>{2} : std::vector<int>{20, 24};
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 88 + l));
    Buffer keys(static_cast<std::size_t>(max_position / ratio + 8) * 256);
    rand_bf16(keys.p, keys.bytes / 2, 64 + ratio, -1.0F, 1.0F);
    for (int p0 : positions)
      for (int w : widths) {
        auto args_for = [&](int layer_index, int rank, Scratch& sc, MirageV41AllGather gather, void* hook) {
          const int layer = chain[layer_index];
          pf::IndexerArgs a{};
          a.ops = &ops;
          a.ratio = ratio;
          a.candidate_source = layer == 20;
          a.uses_candidates = layer == 24;
          a.p0 = p0;
          a.rows = w;
          a.world = world;
          a.rank = rank;
          a.world_ops = &world_ops;
          a.x = x.p;
          a.q_fp8 = q_fp8.p;
          a.q_scale = q_scale.p;
          a.index_wq_b = weights[layer_index].iwq_b[0];
          a.index_wq_b_scale = weights[layer_index].iwq_b_scale[0];
          a.weights_proj = weights[layer_index].wproj[0];
          a.rope = rope.as<float>();
          a.keys = keys.p;
          a.lists = sc.lists.as<int>();
          a.candidates = sc.cand.as<int>();
          a.owned = pf::indexer_owned_rows(w, 2);
          a.index_q = sc.index_q.p;
          a.index_scale = sc.index_scale.p;
          a.weights = sc.weights.p;
          a.scores = sc.scores.p;
          a.counts = sc.counts.as<int>();
          a.block_counts = sc.block_counts.as<int>();
          a.candidate_scratch = sc.cand_scratch.p;
          a.topk_scratch = sc.topk_scratch.p;
          a.gemm_scratch = sc.gemm.p;
          a.all_gather = gather;
          a.collective = hook;
          a.span_rows = w;
          return a;
        };
        // Reference: one GPU, every owner's rows, the block rule.
        setenv("MIRAGE_V41_SPAN_INDEXER_ROWS", "0", 1);
        std::vector<unsigned char> ref_lists, ref_cand;
        {
          Scratch sc(w);
          CK(cudaMemset(sc.lists.p, 0xff, sc.lists.bytes));
          CK(cudaMemset(sc.cand.p, 0xff, sc.cand.bytes));
          for (std::size_t li = 0; li < chain.size(); ++li) {
            const pf::IndexerArgs a = args_for(static_cast<int>(li), 0, sc, nullptr, nullptr);
            CK(pf::indexer(*k, a, nullptr));
            if (chain[li] == 20) ref_cand = download(sc.cand.p, sc.cand.bytes);
          }
          CK(cudaDeviceSynchronize());
          ref_lists = download(sc.lists.p, sc.lists.bytes);
        }
        for (const bool row_split : {true, false}) {
          if (row_split) unsetenv("MIRAGE_V41_SPAN_INDEXER_ROWS");
          else setenv("MIRAGE_V41_SPAN_INDEXER_ROWS", "0", 1);
          Tp4Gather tp;
          std::vector<std::unique_ptr<Scratch>> sc;
          for (int r = 0; r < world; ++r) {
            sc.push_back(std::make_unique<Scratch>(w));
            CK(cudaMemset(sc[r]->lists.p, 0xff, sc[r]->lists.bytes));
            CK(cudaMemset(sc[r]->cand.p, 0xff, sc[r]->cand.bytes));
          }
          CK(cudaDeviceSynchronize());
          std::array<std::string, world> errors;
          auto rank_main = [&](int r) {
            try {
              CK(cudaSetDevice(0));
              cudaStream_t s;
              CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
              Tp4Hook hook{&tp, r};
              for (std::size_t li = 0; li < chain.size(); ++li) {
                const pf::IndexerArgs a = args_for(static_cast<int>(li), r, *sc[r], tp4_all_gather, &hook);
                CK(pf::indexer(*k, a, s));
              }
              CK(cudaStreamSynchronize(s));
              CK(cudaStreamDestroy(s));
            } catch (const std::exception& ex) {
              errors[r] = ex.what();
            }
          };
          std::vector<std::thread> threads;
          for (int r = 0; r < world; ++r) threads.emplace_back(rank_main, r);
          for (auto& t : threads) t.join();
          for (int r = 0; r < world; ++r)
            if (!errors[r].empty()) throw std::runtime_error("rank " + std::to_string(r) + ": " + errors[r]);
          const std::string label = std::string("tp4 span indexer ") + (row_split ? "row split" : "block rule") +
                                    " layers " + (ratio == 2 ? "2" : "20,24") + " p0=" + std::to_string(p0) +
                                    " w=" + std::to_string(w);
          for (int r = 0; r < world; ++r) {
            const auto lists = download(sc[r]->lists.p, sc[r]->lists.bytes);
            std::size_t first = 0;
            const std::size_t bad = diff_bytes(ref_lists, lists.data(), lists.size(), &first);
            g.record(label + " rank " + std::to_string(r) + " lists", bad, lists.size(),
                     bad ? "(first byte " + std::to_string(first) + ")" : "");
            if (ratio == 1) {
              const auto cand = download(sc[r]->cand.p, sc[r]->cand.bytes);
              std::size_t cbad = 0, bytes = 0;
              const long long block = row_split ? (w <= 4 ? 1 : w <= 8 ? 2 : 4) : 1024;
              for (int i = 0; i < w; ++i) {
                if ((static_cast<long long>(p0) + i) / block % world != r) continue;
                for (int b = 0; b < 8192; ++b)
                  cbad += cand[static_cast<std::size_t>(i) * 8192 + b] != ref_cand[static_cast<std::size_t>(i) * 8192 + b];
                bytes += 8192;
              }
              g.record(label + " rank " + std::to_string(r) + " L20 candidates (owned)", cbad, bytes);
            }
          }
        }
        unsetenv("MIRAGE_V41_SPAN_INDEXER_ROWS");
      }
  }
}

// Busy the GPU for `ns` (globaltimer) so the host queues a whole call behind
// it: the time between events around the call is then the GPU's own execution
// of queued launches, as in service (where the host runs ahead of the span).
__global__ void spin_ns(long long ns) {
  long long start = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < ns);
}

void bench_span(const MirageV41Prefill* k, int rank, const std::vector<int>& positions_in,
                const std::vector<int>& widths_in, const std::vector<int>& chain_filter) {
  constexpr int world = 4;
  std::vector<std::vector<int>> chains;
  for (const std::vector<int>& chain : {std::vector<int>{0}, std::vector<int>{2, 3}, std::vector<int>{20, 21, 24}})
    if (chain_filter.empty() || std::find(chain_filter.begin(), chain_filter.end(), chain.front()) != chain_filter.end())
      chains.push_back(chain);
  const std::vector<int> positions = positions_in.empty() ? std::vector<int>{300, 16384, 18432} : positions_in;
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{1, 2, 4, 6} : widths_in;
  // Row buffers, workspace and journal for the widest span (at least 8 rows).
  const std::size_t cap =
      std::max<std::size_t>(8, static_cast<std::size_t>(*std::max_element(widths.begin(), widths.end())));
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  std::map<std::tuple<int, int, int>, std::pair<double, double>> result;  // (p0, w, layer) -> (eager, graph) us
  std::map<std::tuple<int, int, int>, std::pair<double, double>> queued_host;  // -> (queued GPU, host issue) us
  StageEvents events;
  for (const auto& chain : chains) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 99 + l));
    const int max_position = *std::max_element(positions.begin(), positions.end()) + 16;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState st;
    st.init(chain, ratio == 0 ? 0 : max_position / ratio + 8, 3);
    std::size_t workspace_bytes = 0;
    for (int l : chain)
      workspace_bytes =
          std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, static_cast<int>(cap)));
    RankRows rows;
    rows.hc = Buffer(cap * 40960 * chain.size());
    rows.pre = Buffer(cap * 16 * chain.size());
    rows.ffn_input = Buffer(cap * 10240);
    rows.ffn_post = Buffer(cap * 16);
    rows.ffn_comb = Buffer(cap * 64);
    rows.lists = Buffer(cap * 2048);
    rows.cand = Buffer(cap * 8192);
    rows.workspace = Buffer(workspace_bytes);
    // Verify spans journal every layer (step 0 of the call), as in service.
    std::size_t journal_bytes = 0;
    for (int l : chain)
      journal_bytes =
          std::max<std::size_t>(journal_bytes, mirage_v41_prefill_journal_bytes(l, static_cast<int>(cap)));
    Buffer journal(journal_bytes);
    rand_bf16(rows.hc.p, rows.hc.bytes / 2, 5, -1.0F, 1.0F);
    rand_f32(rows.pre.p, rows.pre.bytes / 4, 6, 0.1F, 0.9F);
    CK(cudaMemset(rows.cand.p, 0xff, rows.cand.bytes));
    CK(cudaDeviceSynchronize());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v.empty() ? 0.0 : v[v.size() / 2];
    };
    for (int p0 : positions)
      for (int w : widths)
        for (std::size_t li = 0; li < chain.size(); ++li) {
          MirageV41PrefillAttentionV1 args =
              attention_args(weights[li], 0, st, rope.as<float>(), rows, 0, p0, w, rows.workspace.p, workspace_bytes);
          // One rank of world 4: 16 heads (the first 8,192 wq_b rows), 2 o-groups
          // (wo_a rows 0..2,047, wo_b read as [5120][2048]), every index share.
          args.world = world;
          args.rank = rank;
          args.hc = rows.hc.as<unsigned char>() + li * cap * 40960;
          args.pre = rows.pre.as<float>() + li * cap * 4;
          args.indexer = &ops;
          args.indexer_world = &world_ops;
          args.all_reduce = no_all_reduce;
          args.all_gather = no_all_gather;
          args.journal = journal.p;
          args.journal_bytes = journal_bytes;
          for (int warm = 0; warm < 2; ++warm) CK(mirage_v41_prefill_attention(k, &args, s));
          std::vector<double> eager, plain, graphed;
          for (int rep = 0; rep < 20; ++rep) {  // eager without the stage marks
            CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(a, s));
            CK(mirage_v41_prefill_attention(k, &args, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            plain.push_back(ms * 1000.0);
          }
          // Queued: the call issued behind a 3 ms spin (GPU execution only);
          // host: wall time of the issuing call itself.
          std::vector<double> queued, host;
          for (int rep = 0; rep < 20; ++rep) {
            CK(cudaStreamSynchronize(s));
            spin_ns<<<1, 1, 0, s>>>(3000000LL);
            CK(cudaGetLastError());
            CK(cudaEventRecord(a, s));
            const auto start = std::chrono::steady_clock::now();
            CK(mirage_v41_prefill_attention(k, &args, s));
            host.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            queued.push_back(ms * 1000.0);
          }
          std::map<std::string, std::vector<double>> stage_us;
          std::vector<std::string> stage_order;
          for (int rep = 0; rep < 20; ++rep) {
            CK(cudaStreamSynchronize(s));
            events.reset();
            pf::set_stage_marker(&StageEvents::mark, &events);
            CK(cudaEventRecord(a, s));
            const cudaError_t launched = mirage_v41_prefill_attention(k, &args, s);
            CK(cudaEventRecord(b, s));
            pf::set_stage_marker(nullptr, nullptr);
            CK(launched);
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            eager.push_back(ms * 1000.0);
            cudaEvent_t previous = a;
            std::map<std::string, double> this_rep;
            for (auto& [name, e] : events.marks) {
              float step = 0;
              CK(cudaEventElapsedTime(&step, previous, e));
              if (rep == 0 && this_rep.find(name) == this_rep.end()) stage_order.emplace_back(name);
              this_rep[name] += step * 1000.0;
              previous = e;
            }
            float tail = 0;
            CK(cudaEventElapsedTime(&tail, previous, b));
            if (rep == 0) stage_order.emplace_back("tail");
            this_rep["tail"] += tail * 1000.0;
            for (auto& [name, us] : this_rep) stage_us[name].push_back(us);
          }
          cudaGraph_t graph{};
          cudaGraphExec_t exec{};
          CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
          const cudaError_t captured = mirage_v41_prefill_attention(k, &args, s);
          CK(cudaStreamEndCapture(s, &graph));
          CK(captured);
          std::size_t nodes = 0;
          CK(cudaGraphGetNodes(graph, nullptr, &nodes));
          CK(cudaGraphInstantiate(&exec, graph, 0));
          for (int rep = 0; rep < 22; ++rep) {
            CK(cudaEventRecord(a, s));
            CK(cudaGraphLaunch(exec, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            if (rep >= 2) graphed.push_back(ms * 1000.0);
          }
          CK(cudaGraphExecDestroy(exec));
          CK(cudaGraphDestroy(graph));
          const auto key = std::make_tuple(p0, w, chain[li]);
          result[key] = {median(plain), median(graphed)};
          queued_host[key] = {median(queued), median(host)};
          std::printf("bench-span rank %d layer %2d p0=%6d w=%d: eager %7.1f us (marked %7.1f), queued %7.1f us, "
                      "host %7.1f us, graph %7.1f us, %zu graph nodes |",
                      rank, chain[li], p0, w, result[key].first, median(eager), queued_host[key].first,
                      queued_host[key].second, result[key].second, nodes);
          for (const auto& name : stage_order) std::printf(" %s %.1f", name.c_str(), median(stage_us[name]));
          std::printf("\n");
          std::fflush(stdout);
        }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaStreamDestroy(s));
  }
  // The 40-layer mix: 0 (x2), 2 (x3: 2/8/14), 3 (x15), 20 (x1), 24 (x4), 21 (x15).
  const std::array<std::pair<int, int>, 6> mix{{{0, 2}, {2, 3}, {3, 15}, {20, 1}, {24, 4}, {21, 15}}};
  for (int p0 : positions)
    for (int w : widths) {
      double eager = 0, graphed = 0, queued = 0, host = 0;
      for (auto [layer, count] : mix) {
        eager += result[std::make_tuple(p0, w, layer)].first * count;
        graphed += result[std::make_tuple(p0, w, layer)].second * count;
        queued += queued_host[std::make_tuple(p0, w, layer)].first * count;
        host += queued_host[std::make_tuple(p0, w, layer)].second * count;
      }
      std::printf("bench-span 40 layers (rank %d of TP4, collectives excluded) p0=%6d w=%d: eager %.2f ms, queued "
                  "%.2f ms, host %.2f ms, graph %.2f ms\n",
                  rank, p0, w, eager / 1000.0, queued / 1000.0, host / 1000.0, graphed / 1000.0);
    }
}

// A1c (--bench-weights[=1,2,4,8]): the span's weight-read kernels of one TP4
// rank in isolation, against the DRAM read ceiling (238 GB/s measured on node-2
// by C1). Each shape rotates over enough weight copies (>= 96 MB) that every
// call reads DRAM, not L2. "stream": 200 calls back to back (the kernels'
// launch mode, PDL as configured), time per call; "single": one call queued
// behind a spin (ramp-up and tail included, as between glue kernels in a layer).
void bench_weights(const std::vector<int>& widths_in) {
  constexpr double kCeiling = 238.0;  // GB/s
  const std::vector<int> widths = widths_in.empty() ? std::vector<int>{1, 2, 4, 8} : widths_in;
  const int max_rows = *std::max_element(widths.begin(), widths.end());
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  struct Shape {
    const char* name;
    std::size_t weight_bytes;  // per call (weights + weight scales)
    std::size_t copy_bytes;    // the allocation one copy needs
    int kind;                  // 0 fp8_gemm_rows, 1 wo_a, 2 compressor ratio 2, 3 compressor ratio 1
    int n, k;
  };
  auto fp8 = [](const char* name, int n, int k) {
    const std::size_t w = static_cast<std::size_t>(n) * k, sc = static_cast<std::size_t>(n / 32) * (k / 32);
    return Shape{name, w + sc, w + sc + 256, 0, n, k};
  };
  const std::size_t wo_a_w = 2ULL * 1024 * 4096, wo_a_s = 2ULL * 32 * 128;
  const std::size_t comp2 = 2ULL * 512 * 5120 * 4, comp1 = 512ULL * 5120 * 2;
  const std::vector<Shape> shapes = {fp8("q_a", 1280, 5120),
                                     fp8("kv", 512, 5120),
                                     fp8("q_b tp4", 8192, 1280),
                                     fp8("index_q tp4", 4096, 1280),
                                     fp8("wo_b tp4", 5120, 2048),
                                     {"wo_a tp4", wo_a_w + wo_a_s, wo_a_w + wo_a_s + 256, 1, 2048, 4096},
                                     {"compressor r2", comp2, comp2 + 256, 2, 512, 5120},
                                     {"compressor r1", comp1, comp1 + 256, 3, 512, 5120}};
  // Activations (largest shapes), rows [max_rows]: fp8 A + scales, bf16 x, outputs.
  Buffer a8(static_cast<std::size_t>(max_rows) * 5120), as8(static_cast<std::size_t>(max_rows) * 160),
      xbf(static_cast<std::size_t>(max_rows) * 8192 * 2), y(static_cast<std::size_t>(max_rows) * 8192 * 4),
      y1(static_cast<std::size_t>(max_rows) * 512 * 4),
      scratch(pf::fp8_gemm_scratch_bytes(std::max(max_rows, 32), 5120));
  rand_fp8(a8.p, a8.bytes, 301, 448.0F);
  rand_u8(as8.p, as8.bytes, 302, 110, 130);
  rand_bf16(xbf.p, xbf.bytes / 2, 303, -1.0F, 1.0F);
  // MIRAGE_A1C_BENCH_SHAPE=<name prefix>: only the matching shapes (profiling runs).
  const char* only = std::getenv("MIRAGE_A1C_BENCH_SHAPE");
  for (const Shape& sh : shapes) {
    if (only != nullptr && std::string(sh.name).rfind(only, 0) != 0) continue;
    const int copies = static_cast<int>(std::max<std::size_t>(2, (96ULL << 20) / sh.weight_bytes + 1));
    std::vector<Buffer> w;
    for (int c = 0; c < copies; ++c) {
      w.emplace_back(sh.copy_bytes);
      if (sh.kind >= 2) rand_bf16(w.back().p, w.back().bytes / 2, 310 + c, -0.05F, 0.05F);
      else {
        rand_fp8(w.back().p, w.back().bytes, 310 + c, 448.0F);
        const std::size_t weights = sh.kind == 1 ? wo_a_w : static_cast<std::size_t>(sh.n) * sh.k;
        rand_u8(w.back().as<unsigned char>() + weights, sh.copy_bytes - weights, 320 + c, 110, 125);
      }
    }
    for (int rows : widths) {
      auto call = [&](int c) {
        auto* base = w[static_cast<std::size_t>(c % copies)].as<unsigned char>();
        switch (sh.kind) {
          case 0: {
            const std::size_t weights = static_cast<std::size_t>(sh.n) * sh.k;
            CK(pf::fp8_gemm_rows(a8.p, as8.p, base, base + weights, y.p, sh.n, sh.n, 0, rows, sh.n, sh.k, scratch.p,
                                 s));
            break;
          }
          case 1: {  // the span's choice (prefill_wo_v41.cu wo()): staged rows, else the decode twin at 1 row
            cudaError_t status = pf::wo_a_rows_staged(xbf.p, base, base + wo_a_w, y.p, rows, 2, s);
            if (status == cudaErrorInvalidValue && rows == 1)
              status = mirage_v41_wo_a_fp8_groups(xbf.p, base, base + wo_a_w, y.p, 2, s);
            CK(status);
            break;
          }
          case 2:
            CK(pf::gemvx_rows(xbf.p, 5120, base, base + comp2 / 2, true, y.p, y1.p, 512, false, rows, 512, 5120, 32,
                              s));
            break;
          default:
            CK(pf::gemvx_rows(xbf.p, 5120, base, nullptr, false, y.p, nullptr, 512, true, rows, 512, 5120, 16, s));
        }
      };
      for (int c = 0; c < copies; ++c) call(c);  // warm-up (and first-launch attribute calls)
      CK(cudaStreamSynchronize(s));
      constexpr int calls = 200;
      CK(cudaEventRecord(a, s));
      for (int c = 0; c < calls; ++c) call(c);
      CK(cudaEventRecord(b, s));
      CK(cudaEventSynchronize(b));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, b));
      const double stream_us = ms * 1000.0 / calls;
      std::vector<double> single;
      for (int rep = 0; rep < 30; ++rep) {
        CK(cudaStreamSynchronize(s));
        spin_ns<<<1, 1, 0, s>>>(200000LL);
        CK(cudaEventRecord(a, s));
        call(rep);
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms, a, b));
        single.push_back(ms * 1000.0);
      }
      std::sort(single.begin(), single.end());
      const double single_us = single[single.size() / 2];
      const double floor_us = static_cast<double>(sh.weight_bytes) / (kCeiling * 1e3);
      std::printf("bench-weights %-14s rows=%2d: weights %6.2f MB floor %6.1f us | stream %6.1f us %5.1f GB/s %3.0f %% "
                  "| single %6.1f us %5.1f GB/s %3.0f %%\n",
                  sh.name, rows, sh.weight_bytes / 1e6, floor_us, stream_us, sh.weight_bytes / (stream_us * 1e3),
                  100.0 * floor_us / stream_us, single_us, sh.weight_bytes / (single_us * 1e3),
                  100.0 * floor_us / single_us);
      std::fflush(stdout);
    }
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  CK(cudaStreamDestroy(s));
}

// J2 gate (--multibank): mirage_v41_prefill_attention_banks against one
// single-bank call per bank, world 4 on one GPU (no hooks: rank 0 scores every
// owner's rows; the WO-B partial is the output). Every bank has its own
// session state (seeded apart) and rows [begin_b, begin_b + rows_b) of the
// shared row buffers; the reference runs mirage_v41_prefill_attention per
// bank on a copy of the same state and rows. Per chain layer in order, then
// zero tolerance on: every row buffer (hc, pre, ffn_input / post / comb,
// lists, candidates), every bank's state (rings, KV, index keys, tails), every
// (bank, layer) journal, and the state after journal_restore(accepted_b) of
// every layer. Optional --multibank-bench: the same banks call vs the single
// calls, stream time per layer kind.
struct BankSpec {
  int p0, rows;
};
void multibank_case(Gates& g, const MirageV41Prefill* k, const std::vector<int>& chain,
                    const std::vector<BankSpec>& specs, std::uint64_t seed, bool bench) {
  constexpr int world = 4;
  const int count = static_cast<int>(specs.size());
  const int ratio = kind_of(chain.front()).ratio;
  int total = 0, max_position = 0;
  std::vector<int> begin;
  for (const auto& b : specs) {
    begin.push_back(total);
    total += b.rows;
    max_position = std::max(max_position, b.p0 + b.rows);
  }
  std::string label = "multibank chain [";
  for (std::size_t i = 0; i < chain.size(); ++i) label += (i ? "," : "") + std::to_string(chain[i]);
  label += "] banks";
  for (const auto& b : specs) label += " " + std::to_string(b.p0) + "+" + std::to_string(b.rows);
  std::printf("-- %s\n", label.c_str());
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  std::vector<LayerWeights> weights;
  for (int l : chain) weights.push_back(make_weights(l, seed + static_cast<std::uint64_t>(l)));
  Buffer rope = make_rope_table(max_position + 16);
  const int capacity = ratio == 0 ? 0 : max_position / ratio + 8;
  // Each bank's state, then the reference's copy.
  std::vector<ChainState> test(static_cast<std::size_t>(count)), ref(static_cast<std::size_t>(count));
  for (int b = 0; b < count; ++b) {
    test[static_cast<std::size_t>(b)].init(chain, capacity, seed * 31 + static_cast<std::uint64_t>(b) * 7 + 1);
    ref[static_cast<std::size_t>(b)].copy_from(test[static_cast<std::size_t>(b)]);
  }
  auto make_rows = [&](int rows) {
    RankRows r;
    r.hc = Buffer(static_cast<std::size_t>(rows) * 40960);
    r.pre = Buffer(static_cast<std::size_t>(rows) * 16);
    r.ffn_input = Buffer(static_cast<std::size_t>(rows) * 10240);
    r.ffn_post = Buffer(static_cast<std::size_t>(rows) * 16);
    r.ffn_comb = Buffer(static_cast<std::size_t>(rows) * 64);
    r.lists = Buffer(static_cast<std::size_t>(rows) * 2048);
    r.cand = Buffer(static_cast<std::size_t>(rows) * 8192);
    return r;
  };
  RankRows t = make_rows(total), r = make_rows(total);
  rand_bf16(t.hc.p, t.hc.bytes / 2, seed + 5, -1.0F, 1.0F);
  rand_f32(t.pre.p, t.pre.bytes / 4, seed + 6, 0.1F, 0.9F);
  for (RankRows* x : {&t, &r}) {
    CK(cudaMemset(x->ffn_input.p, 0, x->ffn_input.bytes));
    CK(cudaMemset(x->ffn_post.p, 0, x->ffn_post.bytes));
    CK(cudaMemset(x->ffn_comb.p, 0, x->ffn_comb.bytes));
    CK(cudaMemset(x->lists.p, 0xff, x->lists.bytes));
    CK(cudaMemset(x->cand.p, 0xff, x->cand.bytes));
  }
  CK(cudaMemcpy(r.hc.p, t.hc.p, t.hc.bytes, cudaMemcpyDeviceToDevice));
  CK(cudaMemcpy(r.pre.p, t.pre.p, t.pre.bytes, cudaMemcpyDeviceToDevice));
  std::size_t single_bytes = 0, banks_bytes = 0;
  for (int l : chain) {
    for (const auto& b : specs)
      single_bytes = std::max<std::size_t>(single_bytes, mirage_v41_prefill_attention_workspace(l, b.rows));
    banks_bytes = std::max<std::size_t>(banks_bytes, mirage_v41_prefill_attention_banks_workspace(l, total, count));
  }
  if (banks_bytes == 0) throw std::runtime_error("multibank workspace 0");
  Buffer single_ws(single_bytes), banks_ws(banks_bytes);
  // Journals per (bank, layer), test and reference, zeroed alike.
  std::vector<Buffer> tj, rj;
  for (int b = 0; b < count; ++b)
    for (int l : chain) {
      const auto bytes = mirage_v41_prefill_journal_bytes(l, specs[static_cast<std::size_t>(b)].rows);
      tj.emplace_back(bytes);
      rj.emplace_back(bytes);
      CK(cudaMemset(tj.back().p, 0, bytes));
      CK(cudaMemset(rj.back().p, 0, bytes));
    }
  CK(cudaDeviceSynchronize());
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto bank_args = [&](RankRows& rows, ChainState& st, std::size_t li, int b, void* ws, std::size_t ws_bytes,
                       Buffer& journal) {
    MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, st, rope.as<float>(), rows,
                                                   begin[static_cast<std::size_t>(b)],
                                                   specs[static_cast<std::size_t>(b)].p0,
                                                   specs[static_cast<std::size_t>(b)].rows, ws, ws_bytes);
    a.world = world;
    a.indexer = &test_ops();
    a.indexer_world = &world_ops;
    a.journal = journal.p;
    a.journal_bytes = journal.bytes;
    return a;
  };
  auto shared_args = [&](std::size_t li) {
    MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, test[0], rope.as<float>(), t, 0, 0, total,
                                                   banks_ws.p, banks_bytes);
    a.world = world;
    a.indexer = &test_ops();
    a.indexer_world = &world_ops;
    return a;
  };
  auto banks_of = [&](std::size_t li) {
    std::vector<MirageV41PrefillAttentionBank> banks;
    for (int b = 0; b < count; ++b) {
      ChainState& st = test[static_cast<std::size_t>(b)];
      Buffer& j = tj[static_cast<std::size_t>(b) * chain.size() + li];
      banks.push_back(MirageV41PrefillAttentionBank{specs[static_cast<std::size_t>(b)].p0,
                                                    specs[static_cast<std::size_t>(b)].rows,
                                                    st.rings.at(chain[li]).p, st.kv.p, st.index.p, st.capacity,
                                                    st.kv_tail.as<float>(), st.score_tail.as<float>(), j.p, j.bytes});
    }
    return banks;
  };
  for (std::size_t li = 0; li < chain.size(); ++li) {
    for (int b = 0; b < count; ++b) {
      auto a = bank_args(r, ref[static_cast<std::size_t>(b)], li, b, single_ws.p, single_bytes,
                         rj[static_cast<std::size_t>(b) * chain.size() + li]);
      CK(mirage_v41_prefill_attention(k, &a, s));
    }
    const auto shared = shared_args(li);
    const auto banks = banks_of(li);
    const cudaError_t status = mirage_v41_prefill_attention_banks(k, &shared, banks.data(), count, s);
    g.record(label + " layer " + std::to_string(chain[li]) + " status", status == cudaSuccess ? 0 : 1, 1);
    if (status != cudaSuccess) {
      CK(cudaStreamDestroy(s));
      return;
    }
    CK(cudaStreamSynchronize(s));
  }
  const auto n = static_cast<std::size_t>(total);
  g.compare(label + " hc", t.hc.p, r.hc.p, n * 40960);
  g.compare(label + " pre", t.pre.p, r.pre.p, n * 16, 4);
  g.compare(label + " ffn_input", t.ffn_input.p, r.ffn_input.p, n * 10240);
  g.compare(label + " ffn_post", t.ffn_post.p, r.ffn_post.p, n * 16, 4);
  g.compare(label + " ffn_comb", t.ffn_comb.p, r.ffn_comb.p, n * 64, 4);
  g.compare(label + " lists", t.lists.p, r.lists.p, n * 2048, 4);
  g.compare(label + " candidates", t.cand.p, r.cand.p, n * 8192, 4);
  auto compare_state = [&](const std::string& what) {
    for (int b = 0; b < count; ++b) {
      const ChainState& x = test[static_cast<std::size_t>(b)];
      const ChainState& y = ref[static_cast<std::size_t>(b)];
      const std::string name = label + " bank " + std::to_string(b) + " " + what;
      for (int l : chain) g.compare(name + " ring " + std::to_string(l), x.rings.at(l).p, y.rings.at(l).p, 128 * 1024);
      if (x.capacity > 0) {
        g.compare(name + " kv", x.kv.p, y.kv.p, x.kv.bytes);
        g.compare(name + " index keys", x.index.p, y.index.p, x.index.bytes);
        g.compare(name + " kv_tail", x.kv_tail.p, y.kv_tail.p, x.kv_tail.bytes, 4);
        g.compare(name + " score_tail", x.score_tail.p, y.score_tail.p, x.score_tail.bytes, 4);
      }
    }
  };
  compare_state("state");
  for (std::size_t i = 0; i < tj.size(); ++i)
    g.compare(label + " journal " + std::to_string(i), tj[i].p, rj[i].p, tj[i].bytes, 1);
  // Roll every bank back to accepted_b rows (the binding's per-bank restore
  // with the single-bank arguments), layer by layer.
  for (int b = 0; b < count; ++b) {
    const int accepted = (specs[static_cast<std::size_t>(b)].rows + 1) / 2;
    for (std::size_t li = 0; li < chain.size(); ++li) {
      auto at = bank_args(t, test[static_cast<std::size_t>(b)], li, b, banks_ws.p, banks_bytes,
                          tj[static_cast<std::size_t>(b) * chain.size() + li]);
      auto ar = bank_args(r, ref[static_cast<std::size_t>(b)], li, b, single_ws.p, single_bytes,
                          rj[static_cast<std::size_t>(b) * chain.size() + li]);
      CK(mirage_v41_prefill_journal_restore(&at, accepted, s));
      CK(mirage_v41_prefill_journal_restore(&ar, accepted, s));
    }
  }
  CK(cudaStreamSynchronize(s));
  compare_state("restored");
  if (bench) {
    // Timing only (state rewritten in place): the banks call vs the single calls, per layer.
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (std::size_t li = 0; li < chain.size(); ++li) {
      auto time = [&](auto&& launch) {
        for (int warm = 0; warm < 2; ++warm) launch();
        std::vector<double> us;
        for (int rep = 0; rep < 20; ++rep) {
          CK(cudaStreamSynchronize(s));
          CK(cudaEventRecord(e0, s));
          launch();
          CK(cudaEventRecord(e1, s));
          CK(cudaEventSynchronize(e1));
          float ms = 0;
          CK(cudaEventElapsedTime(&ms, e0, e1));
          us.push_back(ms * 1000.0);
        }
        std::sort(us.begin(), us.end());
        return us[us.size() / 2];
      };
      const double singles = time([&] {
        for (int b = 0; b < count; ++b) {
          auto a = bank_args(r, ref[static_cast<std::size_t>(b)], li, b, single_ws.p, single_bytes,
                             rj[static_cast<std::size_t>(b) * chain.size() + li]);
          CK(mirage_v41_prefill_attention(k, &a, s));
        }
      });
      const auto shared = shared_args(li);
      const auto banks = banks_of(li);
      const double banked = time([&] { CK(mirage_v41_prefill_attention_banks(k, &shared, banks.data(), count, s)); });
      std::printf("multibank-bench %s layer %2d: single calls %.1f us, banks call %.1f us\n", label.c_str(), chain[li],
                  singles, banked);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
  }
  CK(cudaStreamDestroy(s));
}

// The same gate with four TP4 ranks (host threads, Loop4 hooks: the Indexer
// owner split with the per-bank lists all-gathers, ONE FP32 R4 all-reduce of
// the banks call's WO-B partials, or the P1 BF16 gather above 8 rows) against
// the single-bank calls with the same hooks: every rank's rows / state /
// journals equal its reference's, and every rank's output rows equal rank 0's.
void multibank_tp4_case(Gates& g, const MirageV41Prefill* k, const std::vector<int>& chain,
                        const std::vector<BankSpec>& specs, std::uint64_t seed) {
  constexpr int world = 4;
  const int count = static_cast<int>(specs.size());
  const int ratio = kind_of(chain.front()).ratio;
  int total = 0, max_position = 0;
  std::vector<int> begin;
  for (const auto& b : specs) {
    begin.push_back(total);
    total += b.rows;
    max_position = std::max(max_position, b.p0 + b.rows);
  }
  std::string label = "multibank TP4 chain [";
  for (std::size_t i = 0; i < chain.size(); ++i) label += (i ? "," : "") + std::to_string(chain[i]);
  label += "] banks";
  for (const auto& b : specs) label += " " + std::to_string(b.p0) + "+" + std::to_string(b.rows);
  std::printf("-- %s\n", label.c_str());
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  std::vector<LayerWeights> weights;
  for (int l : chain) weights.push_back(make_weights(l, seed + static_cast<std::uint64_t>(l)));
  Buffer rope = make_rope_table(max_position + 16);
  const int capacity = ratio == 0 ? 0 : max_position / ratio + 8;
  std::size_t single_bytes = 0, banks_bytes = 0;
  for (int l : chain) {
    for (const auto& b : specs)
      single_bytes = std::max<std::size_t>(single_bytes, mirage_v41_prefill_attention_workspace(l, b.rows));
    banks_bytes = std::max<std::size_t>(banks_bytes, mirage_v41_prefill_attention_banks_workspace(l, total, count));
  }
  struct Rank {
    std::vector<ChainState> test, ref;
    RankRows t, r;
    Buffer single_ws, banks_ws;
    std::vector<Buffer> tj, rj;
    cudaError_t status{cudaSuccess};
  };
  auto make_rows = [&](RankRows& x) {
    const auto n = static_cast<std::size_t>(total);
    x.hc = Buffer(n * 40960);
    x.pre = Buffer(n * 16);
    x.ffn_input = Buffer(n * 10240);
    x.ffn_post = Buffer(n * 16);
    x.ffn_comb = Buffer(n * 64);
    x.lists = Buffer(n * 2048);
    x.cand = Buffer(n * 8192);
    CK(cudaMemset(x.ffn_input.p, 0, x.ffn_input.bytes));
    CK(cudaMemset(x.ffn_post.p, 0, x.ffn_post.bytes));
    CK(cudaMemset(x.ffn_comb.p, 0, x.ffn_comb.bytes));
    CK(cudaMemset(x.lists.p, 0xff, x.lists.bytes));
    CK(cudaMemset(x.cand.p, 0xff, x.cand.bytes));
    rand_bf16(x.hc.p, x.hc.bytes / 2, seed + 5, -1.0F, 1.0F);
    rand_f32(x.pre.p, x.pre.bytes / 4, seed + 6, 0.1F, 0.9F);
  };
  std::vector<std::unique_ptr<Rank>> ranks;
  for (int q = 0; q < world; ++q) {
    auto rank = std::make_unique<Rank>();
    rank->test.resize(static_cast<std::size_t>(count));
    rank->ref.resize(static_cast<std::size_t>(count));
    for (int b = 0; b < count; ++b) {
      rank->test[static_cast<std::size_t>(b)].init(chain, capacity, seed * 31 + static_cast<std::uint64_t>(b) * 7 + 1);
      rank->ref[static_cast<std::size_t>(b)].copy_from(rank->test[static_cast<std::size_t>(b)]);
    }
    make_rows(rank->t);
    make_rows(rank->r);
    rank->single_ws = Buffer(single_bytes);
    rank->banks_ws = Buffer(banks_bytes);
    for (int b = 0; b < count; ++b)
      for (int l : chain) {
        const auto bytes = mirage_v41_prefill_journal_bytes(l, specs[static_cast<std::size_t>(b)].rows);
        rank->tj.emplace_back(bytes);
        rank->rj.emplace_back(bytes);
        CK(cudaMemset(rank->tj.back().p, 0, bytes));
        CK(cudaMemset(rank->rj.back().p, 0, bytes));
      }
    ranks.push_back(std::move(rank));
  }
  CK(cudaDeviceSynchronize());
  Loop4 loop;
  std::array<Loop4Rank, 4> hooks{{{&loop, 0}, {&loop, 1}, {&loop, 2}, {&loop, 3}}};
  auto bank_args = [&](int q, RankRows& rows, ChainState& st, std::size_t li, int b, void* ws, std::size_t ws_bytes,
                       Buffer& journal) {
    MirageV41PrefillAttentionV1 a = attention_args(weights[li], 0, st, rope.as<float>(), rows,
                                                   begin[static_cast<std::size_t>(b)],
                                                   specs[static_cast<std::size_t>(b)].p0,
                                                   specs[static_cast<std::size_t>(b)].rows, ws, ws_bytes);
    a.world = world;
    a.rank = q;
    a.indexer = &test_ops();
    a.indexer_world = &world_ops;
    a.all_reduce = loop4_reduce;
    a.all_gather = loop4_gather;
    a.collective = &hooks[static_cast<std::size_t>(q)];
    a.journal = journal.p;
    a.journal_bytes = journal.bytes;
    return a;
  };
  auto run = [&](int q) {
    CK(cudaSetDevice(0));
    Rank& x = *ranks[static_cast<std::size_t>(q)];
    cudaStream_t s{};
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (std::size_t li = 0; li < chain.size() && x.status == cudaSuccess; ++li) {
      for (int b = 0; b < count && x.status == cudaSuccess; ++b) {
        auto a = bank_args(q, x.r, x.ref[static_cast<std::size_t>(b)], li, b, x.single_ws.p, single_bytes,
                           x.rj[static_cast<std::size_t>(b) * chain.size() + li]);
        x.status = mirage_v41_prefill_attention(k, &a, s);
      }
      auto shared = attention_args(weights[li], 0, x.test[0], rope.as<float>(), x.t, 0, 0, total, x.banks_ws.p, banks_bytes);
      shared.world = world;
      shared.rank = q;
      shared.indexer = &test_ops();
      shared.indexer_world = &world_ops;
      shared.all_reduce = loop4_reduce;
      shared.all_gather = loop4_gather;
      shared.collective = &hooks[static_cast<std::size_t>(q)];
      std::vector<MirageV41PrefillAttentionBank> banks;
      for (int b = 0; b < count; ++b) {
        ChainState& st = x.test[static_cast<std::size_t>(b)];
        Buffer& j = x.tj[static_cast<std::size_t>(b) * chain.size() + li];
        banks.push_back(MirageV41PrefillAttentionBank{specs[static_cast<std::size_t>(b)].p0,
                                                      specs[static_cast<std::size_t>(b)].rows,
                                                      st.rings.at(chain[li]).p, st.kv.p, st.index.p, st.capacity,
                                                      st.kv_tail.as<float>(), st.score_tail.as<float>(), j.p, j.bytes});
      }
      if (x.status == cudaSuccess) x.status = mirage_v41_prefill_attention_banks(k, &shared, banks.data(), count, s);
      CK(cudaStreamSynchronize(s));
    }
    CK(cudaStreamDestroy(s));
  };
  std::vector<std::thread> threads;
  for (int q = 1; q < world; ++q) threads.emplace_back(run, q);
  run(0);
  for (auto& t : threads) t.join();
  const auto n = static_cast<std::size_t>(total);
  for (int q = 0; q < world; ++q) {
    Rank& x = *ranks[static_cast<std::size_t>(q)];
    const std::string name = label + " rank " + std::to_string(q);
    g.record(name + " status", x.status == cudaSuccess ? 0 : 1, 1);
    if (x.status != cudaSuccess) return;
    g.compare(name + " hc", x.t.hc.p, x.r.hc.p, n * 40960);
    g.compare(name + " pre", x.t.pre.p, x.r.pre.p, n * 16, 4);
    g.compare(name + " ffn_input", x.t.ffn_input.p, x.r.ffn_input.p, n * 10240);
    g.compare(name + " ffn_post", x.t.ffn_post.p, x.r.ffn_post.p, n * 16, 4);
    g.compare(name + " ffn_comb", x.t.ffn_comb.p, x.r.ffn_comb.p, n * 64, 4);
    g.compare(name + " lists", x.t.lists.p, x.r.lists.p, n * 2048, 4);
    g.compare(name + " candidates", x.t.cand.p, x.r.cand.p, n * 8192, 4);
    if (q != 0) g.compare(name + " hc == rank 0", x.t.hc.p, ranks[0]->t.hc.p, n * 40960);
    for (int b = 0; b < count; ++b) {
      const ChainState& u = x.test[static_cast<std::size_t>(b)];
      const ChainState& v = x.ref[static_cast<std::size_t>(b)];
      const std::string bank = name + " bank " + std::to_string(b);
      for (int l : chain) g.compare(bank + " ring " + std::to_string(l), u.rings.at(l).p, v.rings.at(l).p, 128 * 1024);
      if (u.capacity > 0) {
        g.compare(bank + " kv", u.kv.p, v.kv.p, u.kv.bytes);
        g.compare(bank + " index keys", u.index.p, v.index.p, u.index.bytes);
        g.compare(bank + " tails", u.kv_tail.p, v.kv_tail.p, u.kv_tail.bytes, 4);
        g.compare(bank + " score tails", u.score_tail.p, v.score_tail.p, u.score_tail.bytes, 4);
      }
    }
    for (std::size_t i = 0; i < x.tj.size(); ++i)
      g.compare(name + " journal " + std::to_string(i), x.tj[i].p, x.rj[i].p, x.tj[i].bytes, 1);
  }
}

void multibank_gates(Gates& g, const MirageV41Prefill* k, bool quick, bool bench) {
  const std::vector<std::vector<int>> chains = {{0}, {1}, {2, 3}, {14}, {20, 21, 24}};
  // Ring wrap, ratio-2 odd starts and group edges, the S5 owner boundary
  // (1024 at world 4), Indexer prefix vs selecting banks side by side, p0 = 0,
  // two banks at the same position, three banks, totals of 8 (the serve's
  // cap) and above 8 (12, 16: the few-row kernels' fallbacks).
  std::vector<std::vector<BankSpec>> cases = {
      {{127, 2}, {128, 2}},          {{1001, 3}, {300, 1}},        {{2045, 4}, {1022, 4}},
      {{5, 1}, {20095, 3}, {1023, 2}}, {{500, 4}, {500, 4}},       {{0, 1}, {1, 1}},
      {{4094, 1}, {2047, 7}},        {{3000, 6}, {4094, 6}},       {{16, 8}, {130, 8}}};
  if (quick) cases = {{{127, 2}, {128, 2}}, {{2045, 4}, {1022, 4}}, {{5, 1}, {20095, 3}, {1023, 2}}, {{3000, 6}, {4094, 6}}};
  std::uint64_t seed = 9000;
  for (const auto& chain : chains)
    for (const auto& c : cases) multibank_case(g, k, chain, c, ++seed, bench);
  if (bench) return;
  // Four ranks with the collectives: the owner split (1024-row blocks), mixed
  // Indexer regimes, three banks, and a 12-row call (the P1 gather path).
  const std::vector<std::vector<BankSpec>> tp4 = {
      {{2045, 4}, {1022, 4}}, {{5, 1}, {20095, 3}, {1023, 2}}, {{3000, 6}, {4094, 6}}, {{127, 2}, {128, 2}}};
  for (const auto& chain : chains)
    for (std::size_t i = 0; i < tp4.size(); ++i)
      if (!quick || i < 3) multibank_tp4_case(g, k, chain, tp4[i], ++seed);
}

// Layer-major prefill attention at TP world 4 (P1): one rank, no-op
// collectives (the rank scores only the rows it owns, as in serving), one span
// of `rows` full rows per layer at each p0. Per (rank, layer, p0): the call's
// stream time (median of 5) and the per-stage split. Timing only.
void bench_prefill(const MirageV41Prefill* k, const std::vector<int>& ranks, const std::vector<int>& positions_in,
                   int span_rows, const std::vector<std::vector<int>>& chains_in) {
  constexpr int world = 4;
  const std::vector<std::vector<int>> chains =
      chains_in.empty() ? std::vector<std::vector<int>>{{0}, {2, 3}, {20, 21, 24}} : chains_in;
  const std::vector<int> positions = positions_in.empty() ? std::vector<int>{0, 16384, 32768, 57344} : positions_in;
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  StageEvents events;
  for (const auto& chain : chains) {
    const int ratio = kind_of(chain.front()).ratio;
    std::vector<LayerWeights> weights;
    for (int l : chain) weights.push_back(make_weights(l, 99 + l));
    const int max_position = *std::max_element(positions.begin(), positions.end()) + span_rows + 16;
    Buffer rope = make_rope_table(max_position + 2);
    ChainState st;
    st.init(chain, ratio == 0 ? 0 : max_position / ratio + 8, 3);
    std::size_t workspace_bytes = 0;
    for (int l : chain)
      workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, span_rows));
    RankRows rows;
    const auto r = static_cast<std::size_t>(span_rows);
    rows.hc = Buffer(r * 40960 * chain.size());
    rows.pre = Buffer(r * 16 * chain.size());
    rows.ffn_input = Buffer(r * 10240);
    rows.ffn_post = Buffer(r * 16);
    rows.ffn_comb = Buffer(r * 64);
    rows.lists = Buffer(r * 2048);
    rows.cand = Buffer(r * 8192);
    rows.workspace = Buffer(workspace_bytes);
    rand_bf16(rows.hc.p, rows.hc.bytes / 2, 5, -1.0F, 1.0F);
    rand_f32(rows.pre.p, rows.pre.bytes / 4, 6, 0.1F, 0.9F);
    CK(cudaMemset(rows.cand.p, 0xff, rows.cand.bytes));
    CK(cudaDeviceSynchronize());
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v.empty() ? 0.0 : v[v.size() / 2];
    };
    for (int rank : ranks)
      for (int p0 : positions)
        for (std::size_t li = 0; li < chain.size(); ++li) {
          MirageV41PrefillAttentionV1 args = attention_args(weights[li], 0, st, rope.as<float>(), rows, 0, p0,
                                                            span_rows, rows.workspace.p, workspace_bytes);
          args.world = world;
          args.rank = rank;
          args.attention_profile = mirage::backends::deepseek_v41_ffn::V41AttentionProfile::flash_1017_v1;
          args.hc = rows.hc.as<unsigned char>() + li * r * 40960;
          args.pre = rows.pre.as<float>() + li * r * 4;
          args.indexer = &ops;
          args.indexer_world = &world_ops;
          args.all_reduce = no_all_reduce;
          args.all_gather = no_all_gather;
          CK(mirage_v41_prefill_attention(k, &args, s));
          std::vector<double> plain;
          std::map<std::string, std::vector<double>> stage_us;
          std::vector<std::string> stage_order;
          for (int rep = 0; rep < 5; ++rep) {
            CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(a, s));
            CK(mirage_v41_prefill_attention(k, &args, s));
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            plain.push_back(ms);
            CK(cudaStreamSynchronize(s));
            events.reset();
            pf::set_stage_marker(&StageEvents::mark, &events);
            CK(cudaEventRecord(a, s));
            const cudaError_t launched = mirage_v41_prefill_attention(k, &args, s);
            CK(cudaEventRecord(b, s));
            pf::set_stage_marker(nullptr, nullptr);
            CK(launched);
            CK(cudaEventSynchronize(b));
            cudaEvent_t previous = a;
            std::map<std::string, double> this_rep;
            for (auto& [name, e] : events.marks) {
              float step = 0;
              CK(cudaEventElapsedTime(&step, previous, e));
              if (rep == 0 && this_rep.find(name) == this_rep.end()) stage_order.emplace_back(name);
              this_rep[name] += step;
              previous = e;
            }
            float tail = 0;
            CK(cudaEventElapsedTime(&tail, previous, b));
            if (rep == 0) stage_order.emplace_back("tail");
            this_rep["tail"] += tail;
            for (auto& [name, ms_] : this_rep) stage_us[name].push_back(ms_);
          }
          std::printf("bench-prefill rank %d layer %2d p0=%6d M=%d: %8.2f ms (%.2f us/row) |", rank, chain[li], p0,
                      span_rows, median(plain), median(plain) * 1000.0 / span_rows);
          for (const auto& name : stage_order) std::printf(" %s %.2f", name.c_str(), median(stage_us[name]));
          std::printf("\n");
          std::fflush(stdout);
        }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    CK(cudaStreamDestroy(s));
  }
}

// ------------------------------------------------- P1b attention bench
// --bench-attention (docs/plans/2026-10-27-p1b-attention-bench.md): one TP4
// rank's prefill attention of ONE layer over a span of R rows at p0, with the
// Indexer selections set by the bench instead of left to random data:
//   * reuse layers (no Indexer: 3..7, 9..13, 15..19, 21..23, 25..27, ...) read
//     `lists`; the bench writes every row's list before each call;
//   * layers 24 / 28 / 32 / 36 score inside layer 20's candidate blocks; the
//     bench writes every row's blocks before each call (the call reads the rows
//     this rank owns);
//   * index sources compute the lists of the rows this rank owns; the rows of
//     the other three owners arrive by the lists all-gather, which the bench
//     emulates byte for byte from its own lists (the S5 hook contract), so the
//     sparse attention gathers a real list on EVERY row. (The older
//     --bench-prefill passes a no-op gather: three quarters of its rows take
//     stale score bytes as lists, mostly out of range, so the sparse kernel
//     loads zero rows there: its MMA work is measured, ~3/4 of its KV gather
//     is not.)
// Selection modes (--attn-lists, comma list = matrix):
//   uniform   each row: 512 distinct compressed rows of [0, c) (2,047 random
//             blocks + the newest of ceil(c / 8)), independent per row: the
//             spread case (no reuse between neighbouring rows);
//   local     the newest 512 rows / 2,048 blocks (maximal reuse, L2-friendly);
//   drift:K   row 0 uniform, every next row replaces K entries of the previous
//             row's set (K = 0: one shared spread set; K = 512: uniform lists;
//             candidate blocks replace K of their 2,047, so not uniform there);
//   stale     the --bench-prefill lists behaviour: the rank's own rows uniform,
//             the other owners' rows out of range (what its no-op gather leaves:
//             the sparse kernel loads nothing there), no-op gather; candidate
//             blocks as uniform;
//   recorded:DIR  the serve's MIRAGE_V41_INDEXER_DUMP files (prefill_bindings.cpp
//             IndexerDump): lists of the layer's list source (20 for 21..23,
//             24 for 24..27, ...), layer 20's candidate rows of this rank; p0
//             and R come from the files (--attn-p0 filters).
// Per case: plain stream time (median; marks off, PDL intact), the marked
// per-stage times (mark_stage events: PDL boundaries serialize there), the
// launches of each stage (one CUDA-graph capture of the call: node names and
// grids), a FLOP / byte model per stage with the achieved rates and the floor
// against the peaks (--peak-bf16 / --peak-fp8 / --peak-fp32 TFLOPS, --dram
// GB/s), the selection's statistics, and a check of the lists the call left.
// Deterministic: fixed weight / state seeds, host-side mt19937_64 selections.
// The KV / index caches are random, which leaves the selection the only
// text-dependent input of the kernels' traffic.
namespace p1b {

constexpr int kWorld = 4;
constexpr int kTopK = 512, kBlocks = 2048, kBlockSize = 8;

struct Peaks {
  double bf16 = 125.0, fp8 = 250.0, fp32 = 31.0, dram = 236.0;  // TFLOPS, TFLOPS, TFLOPS, GB/s
};
Peaks peaks;

int owner_block() {  // prefill_indexer_v41.cu owner_block(4)
  const char* text = std::getenv("MIRAGE_V41_PREFILL_INDEXER_BLOCK");
  if (text == nullptr || *text == '\0') return 1024;
  const int block = std::atoi(text);
  if (block != 512 && block != 1024 && block != 2048)
    throw std::runtime_error("MIRAGE_V41_PREFILL_INDEXER_BLOCK must be 512, 1024 or 2048");
  return block;
}
int owner_of(long long p, int block) { return static_cast<int>((p / block) % kWorld); }
int visible(long long p, int ratio) { return static_cast<int>((p + 1) / ratio); }

struct Mode {
  std::string text, name, dir;
  int drift{};
};
Mode parse_mode(const std::string& text) {
  Mode m;
  m.text = text;
  if (text == "uniform" || text == "local" || text == "stale") {
    m.name = text;
  } else if (text.rfind("drift:", 0) == 0) {
    m.name = "drift";
    m.drift = std::stoi(text.substr(6));
    if (m.drift < 0 || m.drift > kTopK) throw std::runtime_error("drift:K needs 0 <= K <= 512");
  } else if (text.rfind("recorded:", 0) == 0) {
    m.name = "recorded";
    m.dir = text.substr(9);
  } else {
    throw std::runtime_error("unknown --attn-lists mode " + text);
  }
  return m;
}

// ------------------------------------------------------------ selections
struct Selection {
  std::vector<int> lists;       // [rows][512], -1 padded
  std::vector<int> candidates;  // [rows][2048], -1 padded (empty: the layer reads none)
  std::string source;
};

// Draws `k` distinct values of [lo, hi) not marked in `seen` (k <= hi - lo - marked).
void draw(std::mt19937_64& rng, int lo, int hi, int k, std::vector<unsigned char>& seen, std::vector<int>& out) {
  std::uniform_int_distribution<int> pick(lo, hi - 1);
  while (k > 0) {
    const int v = pick(rng);
    if (seen[static_cast<std::size_t>(v)] != 0) continue;
    seen[static_cast<std::size_t>(v)] = 1;
    out.push_back(v);
    --k;
  }
}
// One row's set of `k` of [0, n) (all of it when n <= k) under the mode; `kept`
// carries the previous row's set (drift), values < n stay valid as n grows.
void row_set(const Mode& m, std::mt19937_64& rng, int n, int k, std::vector<int>& kept,
             std::vector<unsigned char>& seen, std::vector<int>& out) {
  out.clear();
  if (n <= k) {
    for (int v = 0; v < n; ++v) out.push_back(v);
    kept = out;
    return;
  }
  if (m.name == "local") {
    for (int v = n - k; v < n; ++v) out.push_back(v);
    kept = out;
    return;
  }
  if (seen.size() < static_cast<std::size_t>(n)) seen.resize(static_cast<std::size_t>(n), 0);
  std::fill(seen.begin(), seen.begin() + n, 0);
  if (m.name == "drift" && kept.size() == static_cast<std::size_t>(k)) {
    // Keep k - K random members of the previous set, draw K new ones.
    std::vector<int> base = kept;
    std::shuffle(base.begin(), base.end(), rng);
    base.resize(static_cast<std::size_t>(k - m.drift));
    for (int v : base) seen[static_cast<std::size_t>(v)] = 1;
    out = base;
    draw(rng, 0, n, m.drift, seen, out);
  } else {
    draw(rng, 0, n, k, seen, out);
  }
  std::sort(out.begin(), out.end());
  kept = out;
}

Selection synthetic(const Mode& m, int layer, int p0, int rows, std::uint64_t seed) {
  const Kind kind = kind_of(layer);
  Selection s;
  s.source = m.text;
  std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(layer) * 131 +
                      static_cast<std::uint64_t>(p0));
  const auto r = static_cast<std::size_t>(rows);
  s.lists.assign(r * kTopK, -1);
  if (kind.ratio == 0) return s;  // window layers read no lists
  std::vector<int> kept, row;
  std::vector<unsigned char> seen;
  for (int i = 0; i < rows; ++i) {
    row_set(m, rng, visible(static_cast<long long>(p0) + i, kind.ratio), kTopK, kept, seen, row);
    std::copy(row.begin(), row.end(), s.lists.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * kTopK));
  }
  if (kind.uses_candidates) {
    s.candidates.assign(r * kBlocks, -1);
    kept.clear();
    for (int i = 0; i < rows; ++i) {
      const int c = visible(static_cast<long long>(p0) + i, kind.ratio);
      const int nb = (c + kBlockSize - 1) / kBlockSize;
      if (nb <= kBlocks) {
        row.clear();
        for (int b = 0; b < nb; ++b) row.push_back(b);
        kept.clear();
      } else {
        // The newest block is pinned (candidate_blocks' +inf key); 2,047 others of [0, nb - 1).
        row_set(m, rng, nb - 1, kBlocks - 1, kept, seen, row);
        row.push_back(nb - 1);
      }
      std::copy(row.begin(), row.end(),
                s.candidates.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * kBlocks));
    }
  }
  return s;
}

// ------------------------------------------------------- recorded selections
struct DumpFile {
  std::string path;
  std::uint32_t world{}, rank{}, layer{}, rows{}, owner_block{}, has_candidates{};
  std::uint64_t position{};
};
bool read_header(const std::string& path, DumpFile& d) {
  std::ifstream in(path, std::ios::binary);
  char magic[8]{};
  std::uint32_t head[4]{}, tail[2]{};
  in.read(magic, 8);
  in.read(reinterpret_cast<char*>(head), sizeof(head));
  in.read(reinterpret_cast<char*>(&d.position), sizeof(d.position));
  in.read(reinterpret_cast<char*>(tail), sizeof(tail));
  if (!in || std::memcmp(magic, "MV41IDX1", 8) != 0) return false;
  d.path = path;
  d.world = head[0];
  d.rank = head[1];
  d.layer = head[2];
  d.rows = head[3];
  d.owner_block = tail[0];
  d.has_candidates = tail[1];
  return true;
}
constexpr std::size_t kDumpHeader = 40;
std::vector<DumpFile> list_dumps(const std::string& dir) {
  std::vector<DumpFile> out;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("indexer_r", 0) != 0 || entry.path().extension() != ".bin") continue;
    DumpFile d;
    if (read_header(entry.path().string(), d)) out.push_back(d);
  }
  std::sort(out.begin(), out.end(), [](const DumpFile& a, const DumpFile& b) {
    return std::tie(a.layer, a.position, a.rank) < std::tie(b.layer, b.position, b.rank);
  });
  return out;
}
std::vector<int> read_ints(const DumpFile& d, std::size_t offset_ints, std::size_t count) {
  std::vector<int> v(count);
  std::ifstream in(d.path, std::ios::binary);
  in.seekg(static_cast<std::streamoff>(kDumpHeader + offset_ints * 4));
  in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * 4));
  if (!in) throw std::runtime_error("short Indexer dump " + d.path);
  return v;
}
// The index source whose lists `layer` reads (itself at index sources).
int list_source(int layer) {
  int source = -1;
  for (int s : {2, 8, 14, 20, 24, 28, 32, 36})
    if (s <= layer) source = s;
  return source;
}
// The recorded cases of `layer`: (p0, rows) of every dumped span of its list source.
std::vector<std::pair<int, int>> recorded_cases(const Mode& m, int layer) {
  std::vector<std::pair<int, int>> cases;
  for (const DumpFile& d : list_dumps(m.dir))
    if (static_cast<int>(d.layer) == list_source(layer)) {
      const std::pair<int, int> c{static_cast<int>(d.position), static_cast<int>(d.rows)};
      if (std::find(cases.begin(), cases.end(), c) == cases.end()) cases.push_back(c);
    }
  return cases;
}
Selection recorded(const Mode& m, int layer, int rank, int p0, int rows) {
  const Kind kind = kind_of(layer);
  Selection s;
  const std::vector<DumpFile> files = list_dumps(m.dir);
  auto find = [&](int l, int r) -> const DumpFile* {
    for (const DumpFile& d : files)
      if (static_cast<int>(d.layer) == l && static_cast<int>(d.position) == p0 && static_cast<int>(d.rows) == rows &&
          (r < 0 || static_cast<int>(d.rank) == r))
        return &d;
    return nullptr;
  };
  const DumpFile* lists = find(list_source(layer), -1);
  if (lists == nullptr) throw std::runtime_error("no dump of layer " + std::to_string(list_source(layer)) + " at p0 " +
                                                 std::to_string(p0) + " rows " + std::to_string(rows));
  if (lists->world != kWorld || static_cast<int>(lists->owner_block) != owner_block())
    throw std::runtime_error("dump world / owner block differ from the bench's: " + lists->path);
  s.lists = read_ints(*lists, 0, static_cast<std::size_t>(rows) * kTopK);
  s.source = "recorded " + lists->path;
  if (kind.uses_candidates) {
    const DumpFile* cand = find(20, rank);
    if (cand == nullptr || cand->has_candidates == 0)
      throw std::runtime_error("no layer-20 dump of rank " + std::to_string(rank) + " at p0 " + std::to_string(p0));
    s.candidates = read_ints(*cand, static_cast<std::size_t>(rows) * kTopK, static_cast<std::size_t>(rows) * kBlocks);
    // Rows other owners scored hold whatever the serve's buffer held: write
    // every block (a valid set) there; the call never reads them.
    const int block = owner_block();
    for (int i = 0; i < rows; ++i)
      if (owner_of(static_cast<long long>(p0) + i, block) != rank) {
        const int c = visible(static_cast<long long>(p0) + i, kind.ratio);
        const int nb = (c + kBlockSize - 1) / kBlockSize, first = std::max(0, nb - kBlocks);
        int* row = s.candidates.data() + static_cast<std::size_t>(i) * kBlocks;
        for (int j = 0; j < kBlocks; ++j) row[j] = first + j < nb ? first + j : -1;  // the newest <= 2,048 blocks
      }
    s.source += " + " + cand->path;
  }
  return s;
}

// ---------------------------------------------------------- selection stats
struct SelectionStats {
  double entries = 0, union_rows = 0, adjacent_overlap = 0;  // lists
  double blocks = 0, union_blocks = 0, adjacent_block_overlap = 0;
};
double overlap(const int* a, const int* b, int width) {
  int na = 0, nb = 0, both = 0;
  for (int i = 0; i < width && a[i] >= 0; ++i) ++na;
  for (int i = 0; i < width && b[i] >= 0; ++i) ++nb;
  for (int i = 0, j = 0; i < na && j < nb;) {  // ascending lists
    if (a[i] == b[j]) ++both, ++i, ++j;
    else if (a[i] < b[j]) ++i;
    else ++j;
  }
  const int any = na + nb - both;
  return any == 0 ? 1.0 : static_cast<double>(both) / any;
}
SelectionStats stats(const Selection& s, int rows) {
  SelectionStats st;
  std::vector<unsigned char> seen;
  auto one = [&](const std::vector<int>& v, int width, double& entries, double& uni, double& adj) {
    std::size_t distinct = 0;
    for (int i = 0; i < rows; ++i) {
      const int* row = v.data() + static_cast<std::size_t>(i) * width;
      for (int j = 0; j < width && row[j] >= 0; ++j) {
        entries += 1;
        const auto x = static_cast<std::size_t>(row[j]);
        if (x >= seen.size()) seen.resize(x + 1, 0);
        if (seen[x] == 0) seen[x] = 1, ++distinct;
      }
      if (i + 1 < rows) adj += overlap(row, row + width, width);
    }
    entries /= rows;
    uni = static_cast<double>(distinct);
    adj /= std::max(1, rows - 1);
    std::fill(seen.begin(), seen.end(), 0);
  };
  one(s.lists, kTopK, st.entries, st.union_rows, st.adjacent_overlap);
  if (!s.candidates.empty()) one(s.candidates, kBlocks, st.blocks, st.union_blocks, st.adjacent_block_overlap);
  return st;
}

// ------------------------------------------------------ lists all-gather hook
// Emulates the S5 lists all-gather of one rank: the first gather of a call
// whose part size is the lists' (the WO-B partial gathers differ in size and
// stay no-ops) receives the other owners' rows from `packed`, rank-major as
// gather_lists packs them.
struct GatherEmu {
  bool armed{};
  int rank{};
  std::size_t part{};
  std::array<std::size_t, kWorld> bytes{};
  const unsigned char* packed{};
  int consumed{};
};
bool emu_all_gather(void* opaque, void* data, std::size_t part_bytes, cudaStream_t stream) {
  auto* g = static_cast<GatherEmu*>(opaque);
  if (g == nullptr || !g->armed || part_bytes != g->part) return true;
  g->armed = false;
  ++g->consumed;
  for (int o = 0; o < kWorld; ++o)
    if (o != g->rank && g->bytes[o] != 0 &&
        cudaMemcpyAsync(static_cast<unsigned char*>(data) + o * part_bytes, g->packed + o * g->part, g->bytes[o],
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
      return false;
  return true;
}
bool emu_all_reduce(void*, void*, std::size_t, int, cudaStream_t) { return true; }

// ------------------------------------------------------------- stage model
struct Work {
  double flop = 0, bytes = 0;
  const char* unit = "";  // peak class: bf16 / fp8 / fp32 / mem
};
struct CaseShape {
  int layer{}, rows{}, owned{}, ratio{};
  Kind kind{};
  double sum_c_owned = 0;  // sum over owned rows of c (dense score columns)
  double max_c = 0;
  double sum_blocks_owned = 0;  // sum over owned rows of the candidate block count
  double sum_l = 0;             // sum over rows of the sparse list length (window + compressed)
  bool selects = false;         // the Indexer selects (else the prefix path)
};
Work model(const std::string& stage, const CaseShape& c) {
  const double M = c.rows, O = c.owned;
  Work w;
  auto fp8 = [&](double n, double k, double rows) {
    w.flop = 2 * rows * n * k;
    w.bytes = n * k + rows * k + rows * n * 2;
    w.unit = "fp8";
  };
  if (stage == "window_kv.gemm") fp8(512, 5120, M);
  else if (stage == "q.q_a") fp8(1280, 5120, M);
  else if (stage == "q.q_b") fp8(8192, 1280, M);
  else if (stage == "indexer_q.gemm") fp8(4096, 1280, O);
  // WO-A: gemvx_fp8, the cuBLAS gemvx FP32 FMA chains (CUDA cores) on the BF16 fold of E4M3 W.
  else if (stage == "wo_a") w = {2 * M * 2048 * 4096, 2048.0 * 4096 + M * 8192 + M * 4096, "fp32"};
  else if (stage == "wo_b") fp8(5120, 2048, M);
  else if (stage == "indexer_q.weights") w = {2 * O * 32 * 5120, O * 10240 + 32 * 5120 * 2, "fp32"};
  else if (stage == "compressor") {
    if (c.ratio == 2) w = {2 * 2 * M * 512 * 5120, 2 * 512 * 5120 * 4 + M * 10240 + 2 * M * 2048, "fp32"};
    else w = {2 * M * 512 * 5120 + 2 * M * 128 * 512, 512 * 5120 * 2 + M * 10240 + M * 1280, "fp32"};
  } else if (stage == "indexer_scores" && c.selects) {
    if (c.kind.uses_candidates) {
      w.flop = c.sum_blocks_owned * kBlockSize * 32 * 128 * 2;
      w.bytes = c.sum_blocks_owned * kBlockSize * 256 + O * kBlocks * kBlockSize * 2;  // key gathers (no reuse) + scores
    } else {
      w.flop = c.sum_c_owned * 32 * 128 * 2;
      w.bytes = (O / 8) * c.max_c * 256 + O * c.max_c * 2;  // keys once per 8-query CTA + the score tile
    }
    w.unit = "bf16";
  } else if (stage == "indexer_topk" && c.selects) {
    // Score reads: the fused one-CTA select (<= 16,384 elements) reads once,
    // the multi-pass select three times (hist_hi, hist_lo, collect).
    const double dense_passes = c.max_c > 16384 ? 3 : 1;
    if (c.kind.uses_candidates) w.bytes = O * kBlocks * kBlockSize * 2 + O * kBlocks * 4;
    else if (c.kind.candidate_source) w.bytes = O * c.max_c * 2 * (1 + dense_passes) + O * kBlocks * 4;
    else w.bytes = O * c.max_c * 2 * dense_passes;
    w.unit = "mem";
  } else if (stage == "sparse") {
    w.flop = c.sum_l * 16 * 512 * 2 * 2;            // QK and PV, 16 heads x 512
    w.bytes = c.sum_l * 1024 + M * 16 * 512 * 2 * 2;  // gathered KV rows + q / o
    w.unit = "bf16";
  } else if (stage == "mhc.mix" || stage == "ffn.mix") {
    w = {2 * M * 24 * 20480, M * 40960, "fp32"};
  } else if (stage == "hc_pre_norm" || stage == "ffn.hc_pre_norm") {
    w = {0, M * 40960 + M * 10240, "mem"};
  } else if (stage == "hc_post") {
    w = {0, M * 40960 * 2 + M * 10240, "mem"};
  } else if (stage == "act_quant_x") {
    w = {0, M * 10240 + M * 5280, "mem"};
  } else if (stage == "wo_o_quant") {
    w = {0, M * 16384 * 2 + M * 8192, "mem"};
  } else if (stage == "wo_reduce") {
    w = {0, M * 5120 * 2 * (kWorld + 1), "mem"};
  }
  return w;
}
double peak_of(const char* unit) {
  const std::string u = unit;
  return u == "bf16" ? peaks.bf16 : u == "fp8" ? peaks.fp8 : u == "fp32" ? peaks.fp32 : 0.0;
}

// ----------------------------------------------------------- launch census
// One capture of the call: per stage (mark_stage order) the kernel nodes'
// names and grids. Nodes are attributed by creation order (the graph's node
// list order), the stage of a node is the next mark after it.
struct CaptureMarks {
  std::vector<std::pair<std::string, std::size_t>> marks;  // stage, nodes so far
  static void mark(void* user, const char* stage, cudaStream_t stream) {
    auto* self = static_cast<CaptureMarks*>(user);
    cudaStreamCaptureStatus status{};
    cudaGraph_t graph{};
    std::size_t nodes = 0;
    if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph) == cudaSuccess && graph != nullptr)
      cudaGraphGetNodes(graph, nullptr, &nodes);
    self->marks.emplace_back(stage, nodes);
  }
};
struct NodeInfo {
  std::string name;
  unsigned gx{}, gy{}, gz{}, block{}, smem{};
};
NodeInfo node_info(cudaGraphNode_t node) {
  NodeInfo n;
  cudaGraphNodeType type{};
  CK(cudaGraphNodeGetType(node, &type));
  if (type == cudaGraphNodeTypeMemcpy) return {"memcpy"};
  if (type == cudaGraphNodeTypeMemset) return {"memset"};
  if (type != cudaGraphNodeTypeKernel) return {"other"};
  CUDA_KERNEL_NODE_PARAMS p{};
  if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &p) != CUDA_SUCCESS) return {"kernel"};
  const char* name = nullptr;
  if (p.func != nullptr) cuFuncGetName(&name, p.func);
  if (name == nullptr && p.kern != nullptr) cuKernelGetName(&name, p.kern);
  n.name = name != nullptr ? name : "kernel";
  // Shorten mangled names to the identifier between "_Z<len>" and the arguments.
  if (n.name.rfind("_Z", 0) == 0) {
    std::size_t at = 2;
    if (n.name[at] == 'N') {  // nested name: keep the last component
      std::string last;
      std::size_t i = at + 1;
      while (i < n.name.size() && std::isdigit(static_cast<unsigned char>(n.name[i]))) {
        std::size_t len = 0;
        while (i < n.name.size() && std::isdigit(static_cast<unsigned char>(n.name[i])))
          len = len * 10 + static_cast<std::size_t>(n.name[i++] - '0');
        last = n.name.substr(i, len);
        i += len;
      }
      if (!last.empty()) n.name = last;
    } else {
      std::size_t len = 0;
      while (at < n.name.size() && std::isdigit(static_cast<unsigned char>(n.name[at])))
        len = len * 10 + static_cast<std::size_t>(n.name[at++] - '0');
      if (len > 0) n.name = n.name.substr(at, len);
    }
  }
  n.gx = p.gridDimX;
  n.gy = p.gridDimY;
  n.gz = p.gridDimZ;
  n.block = p.blockDimX * p.blockDimY * p.blockDimZ;
  n.smem = p.sharedMemBytes;
  return n;
}

// ------------------------------------------------------------- the bench
struct Options {
  std::vector<int> layers{20, 21, 24};
  std::vector<int> positions{4096, 16384, 49152};
  bool positions_given = false;
  int rows = 4096, rank = 0, reps = 5;
  std::uint64_t seed = 1;
  std::vector<std::string> modes{"uniform"};
  bool flush_l2 = true, census = true;
};

// The lists the call left: rows other owners scored (and every row of a reuse
// layer) equal the injection; the rows this rank scored hold a valid top-512
// (ascending, distinct, < c, min(512, c) entries; inside the row's candidate
// blocks at 24 / 28 / 32 / 36). Returns the failures.
int check_lists(const std::vector<int>& got, const Selection& s, const CaseShape& c, int p0, int rank, int block,
                bool scored) {
  int bad = 0;
  for (int i = 0; i < c.rows; ++i) {
    const int* g = got.data() + static_cast<std::size_t>(i) * kTopK;
    const int* want = s.lists.data() + static_cast<std::size_t>(i) * kTopK;
    const long long p = static_cast<long long>(p0) + i;
    if (!scored || owner_of(p, block) != rank) {
      if (!std::equal(g, g + kTopK, want)) ++bad;
      continue;
    }
    const int cv = visible(p, c.ratio), n = std::min(kTopK, cv);
    bool ok = true;
    for (int j = 0; j < kTopK && ok; ++j) {
      if (j < n) ok = g[j] >= 0 && g[j] < cv && (j == 0 || g[j] > g[j - 1]);
      else ok = g[j] == -1;
    }
    if (ok && c.kind.uses_candidates) {
      const int* blocks = s.candidates.data() + static_cast<std::size_t>(i) * kBlocks;
      for (int j = 0; j < n && ok; ++j)
        ok = std::binary_search(blocks, std::find(blocks, blocks + kBlocks, -1), g[j] / kBlockSize);
    }
    if (!ok) ++bad;
  }
  return bad;
}

void run(const MirageV41Prefill* k, const Options& opt) {
  const int block = owner_block();
  const MirageV41IndexerOps& ops = test_ops();
  static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                  mirage_v41_indexer_scores_candidates_world};
  std::vector<Mode> modes;
  for (const std::string& t : opt.modes) modes.push_back(parse_mode(t));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  Buffer flush(opt.flush_l2 ? 96ULL << 20 : 0);
  StageEvents events;
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
  };
  std::printf("bench-attention: rank %d of TP4, owner block %d, peaks bf16 %.0f / fp8 %.0f / fp32 %.0f TFLOPS, "
              "DRAM %.0f GB/s, L2 %s before each call, %d reps\n",
              opt.rank, block, peaks.bf16, peaks.fp8, peaks.fp32, peaks.dram, opt.flush_l2 ? "flushed" : "warm",
              opt.reps);
  for (const int layer : opt.layers) {
    const Kind kind = kind_of(layer);
    // The cases of every mode (recorded modes bring their own p0 / rows).
    std::vector<std::tuple<std::size_t, int, int>> cases;  // mode, p0, rows
    for (std::size_t mi = 0; mi < modes.size(); ++mi) {
      if (modes[mi].name == "recorded") {
        for (auto [p0, rows] : recorded_cases(modes[mi], layer))
          if (!opt.positions_given ||
              std::find(opt.positions.begin(), opt.positions.end(), p0) != opt.positions.end())
            cases.emplace_back(mi, p0, rows);
      } else {
        for (int p0 : opt.positions) cases.emplace_back(mi, p0, opt.rows);
      }
    }
    if (cases.empty()) {
      std::printf("bench-attention layer %d: no cases\n", layer);
      continue;
    }
    int max_rows = 0, max_position = 0;
    for (const auto& one : cases)
      max_rows = std::max(max_rows, std::get<2>(one)), max_position = std::max(max_position, std::get<1>(one) + std::get<2>(one));
    LayerWeights weights = make_weights(layer, 99 + static_cast<std::uint64_t>(layer));
    Buffer rope = make_rope_table(max_position + 18);
    ChainState st;
    st.init({layer}, kind.ratio == 0 ? 0 : (max_position + 16) / kind.ratio + 8, 3);
    const std::size_t workspace_bytes = mirage_v41_prefill_attention_workspace(layer, max_rows);
    const auto r = static_cast<std::size_t>(max_rows);
    RankRows rows_buf;
    rows_buf.hc = Buffer(r * 40960);
    rows_buf.pre = Buffer(r * 16);
    rows_buf.ffn_input = Buffer(r * 10240);
    rows_buf.ffn_post = Buffer(r * 16);
    rows_buf.ffn_comb = Buffer(r * 64);
    rows_buf.lists = Buffer(r * kTopK * 4);
    rows_buf.cand = Buffer(r * kBlocks * 4);
    rows_buf.workspace = Buffer(workspace_bytes);
    Buffer hc0(r * 40960), pre0(r * 16), lists0(r * kTopK * 4), cand0(r * kBlocks * 4);
    Buffer packed(static_cast<std::size_t>(kWorld) * r * kTopK * 4);
    // The state a call overwrites (window ring; ratio-2 tails), restored before each call.
    Buffer ring0(128 * 512 * 2), kv_tail0(st.kv_tail.bytes), score_tail0(st.score_tail.bytes);
    CK(cudaMemcpy(ring0.p, st.rings.at(layer).p, ring0.bytes, cudaMemcpyDeviceToDevice));
    if (st.kv_tail.bytes != 0) {
      CK(cudaMemcpy(kv_tail0.p, st.kv_tail.p, st.kv_tail.bytes, cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(score_tail0.p, st.score_tail.p, st.score_tail.bytes, cudaMemcpyDeviceToDevice));
    }
    rand_bf16(hc0.p, hc0.bytes / 2, 5, -1.0F, 1.0F);
    rand_f32(pre0.p, pre0.bytes / 4, 6, 0.1F, 0.9F);
    CK(cudaDeviceSynchronize());
    for (const auto& one : cases) {
      const Mode& mode = modes[std::get<0>(one)];
      const int p0 = std::get<1>(one), rows = std::get<2>(one);
      const bool stale = mode.name == "stale";
      // stale: uniform candidate blocks (24 / 28 / 32 / 36 still score 2,048
      // blocks), but no lists written and a no-op gather, as --bench-prefill.
      Selection sel = mode.name == "recorded" ? recorded(mode, layer, opt.rank, p0, rows)
                                              : synthetic(stale ? parse_mode("uniform") : mode, layer, p0, rows, opt.seed);
      // Shape of the case.
      CaseShape c;
      c.layer = layer;
      c.rows = rows;
      c.ratio = kind.ratio;
      c.kind = kind;
      c.selects = kind.index_source && kind.ratio != 0 && (static_cast<long long>(p0) + rows) / kind.ratio > kTopK;
      for (int i = 0; i < rows; ++i) {
        const long long p = static_cast<long long>(p0) + i;
        const int cv = kind.ratio == 0 ? 0 : visible(p, kind.ratio);
        c.sum_l += (p == 0 ? 1 : 128) + std::min(kTopK, cv);
        c.max_c = std::max<double>(c.max_c, cv);
        if (owner_of(p, block) == opt.rank) {
          ++c.owned;
          c.sum_c_owned += cv;
          c.sum_blocks_owned += std::min(kBlocks, (cv + kBlockSize - 1) / kBlockSize);
        }
      }
      if (!kind.index_source) c.owned = 0;
      // Upload the selection and the emulated gather's packed parts.
      GatherEmu emu;
      emu.rank = opt.rank;
      if (!sel.candidates.empty())
        CK(cudaMemcpy(cand0.p, sel.candidates.data(), sel.candidates.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(lists0.p, sel.lists.data(), sel.lists.size() * 4, cudaMemcpyHostToDevice));
      // stale: the other owners' rows hold out-of-range entries (0x3c3c3c3c, as the
      // stale score bytes the no-op gather leaves: build_lists maps them past n).
      std::vector<std::pair<int, int>> foreign;  // [begin, end) runs of the other owners' rows
      for (int i = 0; i < rows;) {
        int e = i;
        while (e < rows && (owner_of(static_cast<long long>(p0) + e, block) == opt.rank) ==
                               (owner_of(static_cast<long long>(p0) + i, block) == opt.rank))
          ++e;
        if (owner_of(static_cast<long long>(p0) + i, block) != opt.rank) foreign.emplace_back(i, e);
        i = e;
      }
      if (!stale) {
        std::array<std::vector<int>, kWorld> parts;
        for (int i = 0; i < rows; ++i) {
          const int o = owner_of(static_cast<long long>(p0) + i, block);
          parts[o].insert(parts[o].end(), sel.lists.begin() + static_cast<std::ptrdiff_t>(i) * kTopK,
                          sel.lists.begin() + static_cast<std::ptrdiff_t>(i + 1) * kTopK);
        }
        std::size_t most = 0;
        for (auto& part : parts) most = std::max(most, part.size() * 4);
        emu.part = most;
        for (int o = 0; o < kWorld; ++o) {
          emu.bytes[o] = parts[o].size() * 4;
          if (!parts[o].empty())
            CK(cudaMemcpy(packed.as<unsigned char>() + o * most, parts[o].data(), emu.bytes[o], cudaMemcpyHostToDevice));
        }
        emu.packed = packed.as<unsigned char>();
      }
      MirageV41PrefillAttentionV1 args = attention_args(weights, 0, st, rope.as<float>(), rows_buf, 0, p0, rows,
                                                        rows_buf.workspace.p, workspace_bytes);
      args.world = kWorld;
      args.rank = opt.rank;
      args.attention_profile = mirage::backends::deepseek_v41_ffn::V41AttentionProfile::flash_1017_v1;
      args.indexer = &ops;
      args.indexer_world = &world_ops;
      args.all_reduce = emu_all_reduce;
      args.all_gather = emu_all_gather;
      args.collective = stale ? nullptr : &emu;
      const bool gathers = !stale && c.selects;
      // Every call starts from the same bytes: rows' hc / pre and the selection.
      auto prepare = [&] {
        CK(cudaMemcpyAsync(rows_buf.hc.p, hc0.p, static_cast<std::size_t>(rows) * 40960, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(rows_buf.pre.p, pre0.p, static_cast<std::size_t>(rows) * 16, cudaMemcpyDeviceToDevice, s));
        CK(cudaMemcpyAsync(st.rings.at(layer).p, ring0.p, ring0.bytes, cudaMemcpyDeviceToDevice, s));
        if (st.kv_tail.bytes != 0) {
          CK(cudaMemcpyAsync(st.kv_tail.p, kv_tail0.p, kv_tail0.bytes, cudaMemcpyDeviceToDevice, s));
          CK(cudaMemcpyAsync(st.score_tail.p, score_tail0.p, score_tail0.bytes, cudaMemcpyDeviceToDevice, s));
        }
        CK(cudaMemcpyAsync(rows_buf.lists.p, lists0.p, static_cast<std::size_t>(rows) * kTopK * 4,
                           cudaMemcpyDeviceToDevice, s));
        if (stale)
          for (auto [fb, fe] : foreign)
            CK(cudaMemsetAsync(rows_buf.lists.as<int>() + static_cast<std::size_t>(fb) * kTopK, 0x3c,
                               static_cast<std::size_t>(fe - fb) * kTopK * 4, s));
        if (!sel.candidates.empty())
          CK(cudaMemcpyAsync(rows_buf.cand.p, cand0.p, static_cast<std::size_t>(rows) * kBlocks * 4,
                             cudaMemcpyDeviceToDevice, s));
        if (flush.bytes != 0) CK(cudaMemsetAsync(flush.p, 0x5a, flush.bytes, s));
        emu.armed = gathers;
      };
      // Warm-up and the lists check.
      prepare();
      CK(mirage_v41_prefill_attention(k, &args, s));
      CK(cudaStreamSynchronize(s));
      // Digest of what the call wrote (HC residual rows, FFN input, lists): equal
      // digests before / after a kernel change = the same bits on this case.
      const unsigned long long digest = static_cast<unsigned long long>(
          joint_hash(download(rows_buf.hc.p, static_cast<std::size_t>(rows) * 40960)) ^
          (joint_hash(download(rows_buf.ffn_input.p, static_cast<std::size_t>(rows) * 10240)) * 3) ^
          (joint_hash(download(rows_buf.lists.p, static_cast<std::size_t>(rows) * kTopK * 4)) * 7));
      std::string check = "not checked (stale)";
      if (!stale && kind.index_source && !c.selects) {
        check = "prefix path (no selection)";
      } else if (!stale && kind.ratio != 0) {
        std::vector<int> got(static_cast<std::size_t>(rows) * kTopK);
        CK(cudaMemcpy(got.data(), rows_buf.lists.p, got.size() * 4, cudaMemcpyDeviceToHost));
        const int bad = check_lists(got, sel, c, p0, opt.rank, block, c.selects);
        check = bad == 0 ? "ok" : "FAILED " + std::to_string(bad) + " rows";
        if (gathers && emu.consumed == 0) check += " (lists gather not seen)";
      }
      // Plain: the stream time of the call (PDL intact, no marks).
      std::vector<double> plain;
      for (int rep = 0; rep < opt.reps; ++rep) {
        prepare();
        CK(cudaEventRecord(a, s));
        CK(mirage_v41_prefill_attention(k, &args, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        plain.push_back(ms);
      }
      // Marked: per-stage times.
      std::map<std::string, std::vector<double>> stage_ms;
      std::vector<std::string> order;
      std::vector<double> marked;
      for (int rep = 0; rep < opt.reps; ++rep) {
        prepare();
        CK(cudaStreamSynchronize(s));
        events.reset();
        pf::set_stage_marker(&StageEvents::mark, &events);
        CK(cudaEventRecord(a, s));
        const cudaError_t launched = mirage_v41_prefill_attention(k, &args, s);
        CK(cudaEventRecord(b, s));
        pf::set_stage_marker(nullptr, nullptr);
        CK(launched);
        CK(cudaEventSynchronize(b));
        float total = 0;
        CK(cudaEventElapsedTime(&total, a, b));
        marked.push_back(total);
        cudaEvent_t previous = a;
        std::map<std::string, double> this_rep;
        for (auto& [name, e] : events.marks) {
          float step = 0;
          CK(cudaEventElapsedTime(&step, previous, e));
          if (rep == 0 && this_rep.find(name) == this_rep.end()) order.emplace_back(name);
          this_rep[name] += step;
          previous = e;
        }
        float tail = 0;
        CK(cudaEventElapsedTime(&tail, previous, b));
        if (rep == 0) order.emplace_back("tail");
        this_rep["tail"] += tail;
        for (auto& [name, ms] : this_rep) stage_ms[name].push_back(ms);
      }
      // Launch census (one capture; not executed).
      std::map<std::string, std::vector<NodeInfo>> launches;
      std::size_t nodes_total = 0, kernels_total = 0;
      std::string census = "off";
      if (opt.census) {
        prepare();
        CK(cudaStreamSynchronize(s));
        CaptureMarks marks;
        cudaGraph_t graph{};
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        pf::set_stage_marker(&CaptureMarks::mark, &marks);
        const cudaError_t captured = mirage_v41_prefill_attention(k, &args, s);
        pf::set_stage_marker(nullptr, nullptr);
        const cudaError_t ended = cudaStreamEndCapture(s, &graph);
        if (captured == cudaSuccess && ended == cudaSuccess && graph != nullptr) {
          CK(cudaGraphGetNodes(graph, nullptr, &nodes_total));
          std::vector<cudaGraphNode_t> nodes(nodes_total);
          CK(cudaGraphGetNodes(graph, nodes.data(), &nodes_total));
          std::size_t at = 0;
          auto take = [&](const std::string& stage, std::size_t until) {
            for (; at < until && at < nodes.size(); ++at) {
              NodeInfo n = node_info(nodes[at]);
              if (n.name != "memcpy" && n.name != "memset" && n.name != "other") ++kernels_total;
              launches[stage].push_back(std::move(n));
            }
          };
          for (auto& [stage, until] : marks.marks) take(stage, until);
          take("tail", nodes.size());
          census = "ok";
          CK(cudaGraphDestroy(graph));
        } else {
          census = std::string("capture failed: ") + cudaGetErrorString(captured != cudaSuccess ? captured : ended);
          cudaGetLastError();
        }
        emu.armed = false;
      }
      const SelectionStats ss = stale ? SelectionStats{} : stats(sel, rows);
      const double plain_ms = median(plain);
      std::printf("\nbench-attention layer %2d p0=%6d R=%d rank %d lists=%s: %.3f ms plain (%.2f us/row), %.3f ms "
                  "marked, %zu graph nodes (%zu kernels; census %s); owned rows %d; lists check %s; digest %016llx\n",
                  layer, p0, rows, opt.rank, mode.text.c_str(), plain_ms, plain_ms * 1000.0 / rows, median(marked),
                  nodes_total, kernels_total, census.c_str(), c.owned, check.c_str(), digest);
      if (!stale && kind.ratio != 0)
        std::printf("  selection: %.1f list entries/row, %.0f distinct compressed rows (%.1f MB of KV), adjacent-row "
                    "overlap %.3f%s",
                    ss.entries, ss.union_rows, ss.union_rows * 1024 / 1e6, ss.adjacent_overlap,
                    sel.candidates.empty() ? "\n" : "");
      if (!stale && !sel.candidates.empty())
        std::printf("; %.0f candidate blocks/row, %.0f distinct blocks (%.1f MB of index keys), adjacent overlap %.3f\n",
                    ss.blocks, ss.union_blocks, ss.union_blocks * kBlockSize * 256 / 1e6, ss.adjacent_block_overlap);
      double modeled = 0;
      for (const std::string& name : order) {
        const double ms = median(stage_ms[name]);
        const Work w = model(name, c);
        std::printf("  stage %-22s %9.3f ms %5.1f %%", name.c_str(), ms, 100.0 * ms / std::max(1e-9, median(marked)));
        const auto& ln = launches[name];
        std::printf("  launches %3zu", ln.size());
        if (w.flop > 0 || w.bytes > 0) {
          const double peak = peak_of(w.unit);
          const double floor_ms = std::max(peak > 0 ? w.flop / (peak * 1e9) : 0.0, w.bytes / (peaks.dram * 1e6));
          std::printf("  model %8.2f GFLOP %-4s %9.1f MB -> %6.2f TFLOPS %7.1f GB/s, floor %7.3f ms (%4.0f %%)",
                      w.flop / 1e9, w.unit, w.bytes / 1e6, ms > 0 ? w.flop / (ms * 1e9) : 0.0,
                      ms > 0 ? w.bytes / (ms * 1e6) : 0.0, floor_ms, ms > 0 ? 100.0 * floor_ms / ms : 0.0);
          modeled += floor_ms;
        }
        // Kernel names with their counts and the first grid.
        std::map<std::string, std::pair<int, NodeInfo>> by_name;
        std::vector<std::string> names;
        for (const NodeInfo& n : ln) {
          auto it = by_name.find(n.name);
          if (it == by_name.end()) by_name[n.name] = {1, n}, names.push_back(n.name);
          else ++it->second.first;
        }
        for (const std::string& n : names) {
          const auto& [count, info] = by_name[n];
          if (info.block != 0)
            std::printf(" | %s x%d [%ux%ux%u, %u thr, %u B smem]", n.c_str(), count, info.gx, info.gy, info.gz,
                        info.block, info.smem);
          else
            std::printf(" | %s x%d", n.c_str(), count);
        }
        std::printf("\n");
      }
      std::printf("  sum of modeled floors %.3f ms = %.0f %% of the marked time\n", modeled,
                  100.0 * modeled / std::max(1e-9, median(marked)));
      std::fflush(stdout);
    }
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  CK(cudaStreamDestroy(s));
}

}  // namespace p1b

// P1 owner-block probe (--owner-dump): world-4 geometry on one GPU (no hooks:
// the one-GPU Indexer scores the rows of every owner, run by run in the
// owner's grouping), index-source chains [2, 3] and [20, 21, 24] over spans of
// 4,096 rows at p0 where the 2,048- and 1,024-row owner blocks group the rows
// differently. Prints one FNV-1a digest per output / state array; run once
// with MIRAGE_V41_PREFILL_INDEXER_BLOCK=2048 and once with 1024 (default):
// equal digest lines mean the per-row results do not depend on the owner
// grouping (tiles and selection batches follow the runs).
void owner_dump(const MirageV41Prefill* k) {
  const std::vector<std::vector<int>> chains = {{2, 3}, {20, 21, 24}};
  const int span_rows = 4096;
  const auto r = static_cast<std::size_t>(span_rows);
  for (const auto& chain : chains)
    for (const int p0 : {17408, 34816}) {
      const int ratio = kind_of(chain.front()).ratio;
      std::vector<LayerWeights> weights;
      for (int l : chain) weights.push_back(make_weights(l, 99 + l));
      const int max_position = p0 + span_rows + 16;
      Buffer rope = make_rope_table(max_position + 2);
      ChainState st;
      st.init(chain, ratio == 0 ? 0 : max_position / ratio + 8, 3);
      std::size_t workspace_bytes = 0;
      for (int l : chain)
        workspace_bytes = std::max<std::size_t>(workspace_bytes, mirage_v41_prefill_attention_workspace(l, span_rows));
      RankRows rows;
      rows.hc = Buffer(r * 40960);
      rows.pre = Buffer(r * 16);
      rows.ffn_input = Buffer(r * 10240);
      rows.ffn_post = Buffer(r * 16);
      rows.ffn_comb = Buffer(r * 64);
      rows.lists = Buffer(r * 2048);
      rows.cand = Buffer(r * 8192);
      rows.workspace = Buffer(workspace_bytes);
      rand_bf16(rows.hc.p, rows.hc.bytes / 2, 5, -1.0F, 1.0F);
      rand_f32(rows.pre.p, rows.pre.bytes / 4, 6, 0.1F, 0.9F);
      CK(cudaMemset(rows.cand.p, 0xff, rows.cand.bytes));
      CK(cudaMemset(rows.lists.p, 0xff, rows.lists.bytes));
      CK(cudaDeviceSynchronize());
      static const MirageV41IndexerWorldOps world_ops{mirage_v41_indexer_scores_world,
                                                      mirage_v41_indexer_scores_candidates_world};
      for (std::size_t li = 0; li < chain.size(); ++li) {
        MirageV41PrefillAttentionV1 args = attention_args(weights[li], 0, st, rope.as<float>(), rows, 0, p0,
                                                          span_rows, rows.workspace.p, workspace_bytes);
        args.world = 4;
        args.rank = 0;
        args.attention_profile = mirage::backends::deepseek_v41_ffn::V41AttentionProfile::flash_1017_v1;
        args.indexer = &test_ops();
        args.indexer_world = &world_ops;
        args.all_reduce = nullptr;
        args.all_gather = nullptr;
        CK(mirage_v41_prefill_attention(k, &args, nullptr));
        CK(cudaDeviceSynchronize());
        auto digest = [](const Buffer& b) { return joint_hash(download(b.p, b.bytes)); };
        std::printf("owner-dump chain %d p0=%d layer %d: hc %016llx ffn_input %016llx lists %016llx cand %016llx",
                    chain.front(), p0, chain[li], static_cast<unsigned long long>(digest(rows.hc)),
                    static_cast<unsigned long long>(digest(rows.ffn_input)),
                    static_cast<unsigned long long>(digest(rows.lists)),
                    static_cast<unsigned long long>(digest(rows.cand)));
        if (st.kv.bytes != 0)
          std::printf(" kv %016llx index %016llx", static_cast<unsigned long long>(digest(st.kv)),
                      static_cast<unsigned long long>(digest(st.index)));
        std::printf(" ring %016llx\n", static_cast<unsigned long long>(digest(st.rings.at(chain[li]))));
        std::fflush(stdout);
      }
    }
}

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream in(s);
  std::string item;
  while (std::getline(in, item, ',')) v.push_back(std::stoi(item));
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false, components = true, layers = true, anchor = true, run_bench = false, null_scorer = false,
       verify = false, small_bench = false, span_bench = false, prefill_bench = false, span_ab = false, split_gate = false,
       qkv_gate = false, wo_b_gate = false, defer_gate = false;
  int prefill_rows = 4096;
  bool wo_gather = false, owner = false, multibank = false, multibank_bench = false;
  std::vector<int> wo_a_bench_rows;
  bool tile2_gate = false, tile2_sweep = false;  // K1: --wo-a-tile[=all]
  std::vector<int> tile2_bench_rows;             // K1: --bench-tile2[=rows]
  bool weights_bench = false;
  std::vector<int> weights_widths;
  std::vector<int> prefill_ranks{0, 1, 2, 3};
  bool attention_bench = false;
  p1b::Options attention;
  int span_rank = 0;
  std::vector<int> span_p0s, span_widths, span_chains;
  std::vector<std::vector<int>> chains = {{0}, {1}, {2, 3}, {14}, {20, 21, 24}};
  std::vector<int> p0s = {0, 1000, 1001, 20000};
  std::vector<int> rows = {1, 17, 256, 4096};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quick") quick = true;
    else if (a == "--components") layers = anchor = false;
    else if (a == "--joint-components") joint_components=true, layers=anchor=false;
    else if (a == "--layers") components = anchor = false;
    else if (a == "--anchor") components = layers = false;
    else if (a == "--verify") verify = true, components = layers = anchor = false;
    else if (a == "--bench-small") small_bench = true, components = layers = anchor = false;
    else if (a == "--bench-span") span_bench = true, components = layers = anchor = false;
    else if (a == "--bench-weights") weights_bench = true, components = layers = anchor = false;
    else if (a.rfind("--bench-weights=", 0) == 0)
      weights_bench = true, weights_widths = parse_list(a.substr(16)), components = layers = anchor = false;
    else if (a == "--tp4-span-ab") span_ab = true, components = layers = anchor = false;
    else if (a == "--tp4-indexer-split") split_gate = true, components = layers = anchor = false;
    else if (a == "--tp4-qkv-split") qkv_gate = true, components = layers = anchor = false;
    else if (a == "--tp4-wo-b-gather") wo_b_gate = true, components = layers = anchor = false;
    else if (a == "--tp4-defer") defer_gate = true, components = layers = anchor = false;
    else if (a == "--bench-prefill") prefill_bench = true, components = layers = anchor = false;
    else if (a == "--bench-attention") attention_bench = true, components = layers = anchor = false;
    else if (a.rfind("--attn-layers=", 0) == 0) attention.layers = parse_list(a.substr(14));
    else if (a.rfind("--attn-p0=", 0) == 0)
      attention.positions = parse_list(a.substr(10)), attention.positions_given = true;
    else if (a.rfind("--attn-rows=", 0) == 0) attention.rows = std::stoi(a.substr(12));
    else if (a.rfind("--attn-rank=", 0) == 0) attention.rank = std::stoi(a.substr(12));
    else if (a.rfind("--attn-reps=", 0) == 0) attention.reps = std::stoi(a.substr(12));
    else if (a.rfind("--attn-seed=", 0) == 0) attention.seed = std::stoull(a.substr(12));
    else if (a.rfind("--attn-lists=", 0) == 0) {
      attention.modes.clear();
      std::stringstream in(a.substr(13));
      for (std::string item; std::getline(in, item, ',');) attention.modes.push_back(item);
    } else if (a == "--attn-warm-l2") attention.flush_l2 = false;
    else if (a == "--attn-no-census") attention.census = false;
    else if (a.rfind("--peak-bf16=", 0) == 0) p1b::peaks.bf16 = std::stod(a.substr(12));
    else if (a.rfind("--peak-fp8=", 0) == 0) p1b::peaks.fp8 = std::stod(a.substr(11));
    else if (a.rfind("--peak-fp32=", 0) == 0) p1b::peaks.fp32 = std::stod(a.substr(12));
    else if (a.rfind("--dram=", 0) == 0) p1b::peaks.dram = std::stod(a.substr(7));
    else if (a == "--wo-gather") wo_gather = true, components = layers = anchor = false;
    else if (a == "--owner-dump") owner = true, components = layers = anchor = false;
    else if (a == "--multibank") multibank = true, components = layers = anchor = false;
    else if (a == "--multibank-bench") multibank = multibank_bench = true, components = layers = anchor = false;
    else if (a == "--bench-wo-a") wo_a_bench_rows = {512, 4096, 32768}, components = layers = anchor = false;
    else if (a == "--wo-a-tile") tile2_gate = true, components = layers = anchor = false;
    else if (a == "--wo-a-tile=all") tile2_gate = tile2_sweep = true, components = layers = anchor = false;
    else if (a == "--bench-tile2") tile2_bench_rows = {512, 4096}, components = layers = anchor = false;
    else if (a.rfind("--bench-tile2=", 0) == 0)
      tile2_bench_rows = parse_list(a.substr(14)), components = layers = anchor = false;
    else if (a.rfind("--bench-wo-a=", 0) == 0)
      wo_a_bench_rows = parse_list(a.substr(13)), components = layers = anchor = false;
    else if (a.rfind("--prefill-rows=", 0) == 0) prefill_rows = std::stoi(a.substr(15));
    else if (a.rfind("--prefill-ranks=", 0) == 0) prefill_ranks = parse_list(a.substr(16));
    else if (a.rfind("--span-rank=", 0) == 0) span_rank = std::stoi(a.substr(12));
    else if (a.rfind("--span-p0=", 0) == 0) span_p0s = parse_list(a.substr(10));
    else if (a.rfind("--span-w=", 0) == 0) span_widths = parse_list(a.substr(9));
    else if (a.rfind("--span-chains=", 0) == 0) span_chains = parse_list(a.substr(14));
    else if (a == "--bench") run_bench = true, components = layers = anchor = false;
    else if (a == "--bench-null-scorer") run_bench = null_scorer = true, components = layers = anchor = false;
    else if (a.rfind("--chain=", 0) == 0) chains = {parse_list(a.substr(8))};
    else if (a.rfind("--p0=", 0) == 0) p0s = parse_list(a.substr(5));
    else if (a.rfind("--rows=", 0) == 0) rows = parse_list(a.substr(7));
    else if (a == "--workspace") {
      // Host only: the span workspace per layer (V8 sizes its phase region with it).
      unsigned long long widest = 0;
      for (int layer = 0; layer < 40; ++layer) {
        const unsigned long long w4096 = mirage_v41_prefill_attention_workspace(layer, 4096),
                                 w2048 = mirage_v41_prefill_attention_workspace(layer, 2048),
                                 w1 = mirage_v41_prefill_attention_workspace(layer, 1);
        widest = std::max(widest, w4096);
        std::printf("workspace layer %2d: M=1 %llu B, M=2048 %llu B, M=4096 %llu B (%.1f MiB; %.1f B/row over 2048..4096)\n",
                    layer, w1, w2048, w4096, w4096 / 1048576.0, (w4096 - w2048) / 2048.0);
      }
      std::printf("workspace max over layers at M=4096: %llu B (%.1f MiB)\n", widest, widest / 1048576.0);
      return 0;
    }
  }
  if (quick) {
    p0s = {0, 1001, 131000};  // 131000: rank 0 owns no row at M <= 72, both ranks at M = 300
    rows = {1, 17, 300};
  }
  try {
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr));
    const char* reason = nullptr;
    MirageV41Prefill* k = mirage_v41_prefill_create(&reason);
    if (k == nullptr) throw std::runtime_error(reason ? reason : "create failed");
    Decode d;
    Gates g;
    std::printf("Indexer ops: %s\n", kOpsName);
    if (components) component_gates(g, k, d, quick);
    if (components || wo_gather) wo_gather_gates(g, k);
    if (components && !joint_components) wo_a_tile_gates(&g, {});
    if (!wo_a_bench_rows.empty()) wo_a_tile_gates(nullptr, wo_a_bench_rows);
    if ((components && !joint_components) || tile2_gate) tile2_gates(&g, tile2_sweep, {});
    if (!tile2_bench_rows.empty()) tile2_gates(nullptr, false, tile2_bench_rows);
    if (owner) owner_dump(k);
    // J2: with --components too (the multi-bank component gate), quick set under --quick.
    if (multibank || (components && !joint_components)) multibank_gates(g, k, quick && !multibank, multibank_bench);
    if(joint_components) {
      // Joint attention is intentionally one row per history with one reused
      // workspace. Exercise distinct synthetic banks at both parity/owner
      // boundaries, including width8 without an eight-bank model allocation.
      const std::array<int,8> positions{127,128,2047,2048,128,127,2048,2047};
      for(int width:{1,2,3,4,8}) for(int compact=0;compact<width;++compact) {
        const int history=width-compact-1;
        for(const auto& chain:chains)
          run_case(g,k,d,Case{chain,positions[history],{1},{},{}},671+97*history);
      }
    }
    if (anchor) {
      // Inside the Plugin's C1 limits (ratio 1: p <= 512; ratio 2: p <= 1023).
      for (const auto& chain : chains) {
        plugin_anchor::run(g, d, chain, 0, quick ? 17 : 64, 5);
        if (kind_of(chain.front()).ratio == 2) plugin_anchor::run(g, d, chain, 1000, 17, 6);
        if (kind_of(chain.front()).ratio == 1 && !quick) plugin_anchor::run(g, d, chain, 450, 62, 7);
      }
    }
    if (layers) {
      for (const auto& chain : chains)
        for (int p0 : p0s) {
          const int ratio = kind_of(chain.front()).ratio;
          if (p0 % 2 == 1 && ratio != 2) continue;  // the odd start matters for ratio 2 only
          Case c{chain, p0, rows, {}, {}};
          const int max_rows = *std::max_element(rows.begin(), rows.end());
          if (max_rows >= 64) c.split = {max_rows / 4 + 1, max_rows / 2, max_rows - max_rows / 4 - 1 - max_rows / 2};
          // CED row classes (V8): layer 20 projects its first rows, then window
          // rows (>= 128 before the first full row), deeper layers start later.
          if (chain == std::vector<int>{20, 21, 24} && max_rows >= 300) {
            const int project = max_rows / 16, full20 = project + 130 + max_rows / 16;
            c.ced = {{project, full20}, {0, full20 + max_rows / 32}, {0, full20 + max_rows / 16}};
          }
          run_case(g, k, d, c, 7 + static_cast<std::uint64_t>(p0));
        }
    }
    if (verify) {
      // Verify spans (V3's speculative decode): ring wrap, ratio-2 group edges,
      // the S5 owner boundary, long positions; w = 5 with rejection after every
      // row, and w = 1..4 against the decode as plain spans.
      const bool p0_given = p0s != std::vector<int>{0, 1000, 1001, 20000};
      const std::vector<int> verify_p0 = p0_given ? p0s : std::vector<int>{0, 1, 125, 126, 127, 254, 1022, 2045, 2046,
                                                                           2047, 4094, 20095, 131070};
      for (const auto& chain : chains)
        for (int p0 : verify_p0) {
          run_case(g, k, d, Case{chain, p0, {1, 2, 3, 4}, {}, {}}, 31 + static_cast<std::uint64_t>(p0));
          spec_case(g, k, d, chain, p0, 5, 37 + static_cast<std::uint64_t>(p0));
        }
    }
    if (run_bench) bench(k, null_scorer);
    if (small_bench) bench_small(k);
    if (span_bench) bench_span(k, span_rank, span_p0s, span_widths, span_chains);
    if (weights_bench) bench_weights(weights_widths);
    if (span_ab) tp4_span_ab(g, k, span_p0s, span_widths);
    if (split_gate) tp4_indexer_split_gate(g, k, span_p0s, span_widths);
    if (qkv_gate) tp4_qkv_split_gate(g, k, span_p0s, span_widths);
    if (wo_b_gate)
      tp4_switch_gate(g, k, span_p0s, span_widths, "MIRAGE_V41_SPAN_WO_B_GATHER", "wo_b gather", false, 8);
    if (defer_gate) tp4_defer_gate(g, k, span_p0s, span_widths);
    if (attention_bench) {
      if (attention.rank < 0 || attention.rank >= p1b::kWorld || attention.rows < 1 || attention.reps < 1)
        throw std::runtime_error("--attn-rank must be 0..3, --attn-rows and --attn-reps >= 1");
      p1b::run(k, attention);
    }
    if (prefill_bench)
      bench_prefill(k, prefill_ranks, span_p0s, prefill_rows,
                    chains == std::vector<std::vector<int>>{{0}, {1}, {2, 3}, {14}, {20, 21, 24}}
                        ? std::vector<std::vector<int>>{}
                        : chains);
    mirage_v41_prefill_destroy(k);
    std::printf("v41_prefill_attention_test: %d passed, %d failed\n", g.passed, g.failed);
    return g.failed == 0 ? 0 : 1;
  } catch (const std::exception& ex) {
    std::printf("v41_prefill_attention_test: error: %s\n", ex.what());
    return 2;
  }
}

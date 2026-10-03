// Zero-tolerance gates for the M-row (prefill) attention side under prefill
// contract R (docs/plans/deepseek-v4-0731-prefill-contract.md): row i of every
// M-row launch must equal, bit for bit, what the serving decode path computes for
// that token alone.
//
//  1. fp8_gemm (wq_a, wkv, wq_b, index_wq_b, fused shared_up): == the admitted
//     TileLang cubins at grid.y = ceil(M/32), and every AOT row == that row
//     launched alone (M = 1, the decode launch).
//  2. HC (linear/coeff/Sinkhorn, pre + norm + act_quant), q_norm + quant, head
//     norm + RoPE (YaRN table and the window layer's base-10000 angle), KV norm +
//     RoPE + quant_kv: == the graph_glue.cu decode kernels run once per row.
//  3. Compressor/Indexer projections (gemvx rows): == the decode bf16 GEMV twin
//     per row (fp32 out); weights_proj (bf16 out) == the decode's pedantic cuBLAS
//     GemmEx per row.
//  4. Compressors (ratio 4 main + Indexer, ratio 128): cache rows of the groups a
//     chunk completes and every state byte after it == the decode store / pool /
//     RoPE / quant / commit sequence run token by token from the same state.
//  5. Indexer query (RoPE + Hadamard + FP4) == decode index_rope + glue Hadamard
//     + FP4 cubin per row; scores == the decode's pedantic cuBLAS logits per query
//     + the long-context decode's torch head-sum rule; top-k lists == the torch
//     2.11 topk emulation (gather order, SmallBitonicSort for k <= 32, stable
//     (value desc, index asc) otherwise), ties forced. R-idx (the decode of every
//     Package since M2): the chunk's scores and lists == the decode's scorer and
//     list kernel (indexer_score.h) run per query. Legacy p16/p256 lists ==
//     per-query cuBLAS logits + glue scored indices.
//  6. hc_post rows == the admitted glue deepseek_v4_hc_post per row.
//  7. WO-A: frozen Triton quant at M tokens == per token; block-scaled GEMM twin
//     == the admitted DeepGEMM cubin at n = M and at n = 1 per token. WO-B: quant
//     rows == the admitted quant_m1 cubin per token; GEMM twin == wob.cubin.
//  8. Sparse lists and lengths == the official decode rule, and (R-idx) the
//     decode's window/ratio-128 list kernel mirage_deepseek_v4_lc_indices.
//  9. Whole attention side: one M-row chunk == M one-token chunks (outputs and
//     every state byte), ratio 0 / 4 / 128.
//
// Usage: prefill_attention_test --reports DIR [--bench]
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/prefill_layer.hpp"
#include "mirage/backends/deepseek_v4_ffn/indexer_score.h"

extern "C" {
// The decode's window / ratio-128 list kernel (long_context.cu).
cudaError_t mirage_deepseek_v4_lc_indices(const void*, int, int, int, void*, void*, int, cudaStream_t);
// Prefill (M-row) kernels.
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm(const void*, const void*, void*, const void*,
                                                const void*, int, int, int, int, int, int, int,
                                                cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_fp8_gemm_prepare();
cudaError_t mirage_deepseek_v4_prefill_hc_linear_decode(const void*, const void*, void*, void*,
                                                        int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_coeff(const void*, const void*, const void*,
                                                const void*, void*, void*, void*, void*, void*,
                                                int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_pre_norm_quant(const void*, const void*, const void*,
                                                         void*, void*, void*, int, int,
                                                         cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(const void*, const void*, const void*,
                                                               const void*, void*, void*, void*,
                                                               const void*, void*, void*, void*, int,
                                                               cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_q_norm_quant(const void*, int, const void*, void*, void*,
                                                    void*, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_kv_norm_rope_quant(const void*, int, const void*, void*,
                                                          void*, const void*, int, int, int,
                                                          cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_head_norm_rope_decode(void*, int, const void*, int, int,
                                                             cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_gemvx_rows(const void*, int, const void*, int, void*, int,
                                                  int, int, int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_compressed_rows_decode(int, int, const void*, const void*,
                                                              int, const void*, const void*,
                                                              const void*, int, int, const void*,
                                                              const void*, void*, void*,
                                                              cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_compressor_state(int, int, const void*, const void*, int,
                                                        const void*, void*, void*, int, int, void*,
                                                        cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_query(void*, const void*, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_weights(void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_scores(const void*, const void*, const void*, void*,
                                                    int, int, int, int, int, long long,
                                                    cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_topk(const void*, int, int, int, int, int, void*, int,
                                                  int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_hc_post(const void*, const void*, const void*, const void*,
                                               void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_gemm(const void*, long long, const void*, long long, int,
                                               const void*, long long, int, const void*, long long,
                                               int, void*, long long, int, int, int, int, int,
                                               cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_quant_rows(const void*, int, void*, int, void*, int,
                                                     cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_wo_prepare();
cudaError_t mirage_deepseek_v4_prefill_decode_lists(void*, int, void*, int, int, int, int, int,
                                                    cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_index_topk_legacy(const void*, int, int, int, int, void*, int, int,
                                                         int, cudaStream_t);
cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare();
// Serving decode kernels (graph_glue.cu, bf16_gemv.cu).
cudaError_t mirage_deepseek_v4_hc_coeff_fused(const void*, const void*, void*, void*, void*,
                                              const void*, const void*, void*, void*, void*,
                                              cudaStream_t);
cudaError_t mirage_deepseek_v4_hc_pre_norm_quant(const void*, const void*, const void*, void*,
                                                 void*, void*, cudaStream_t);
cudaError_t mirage_deepseek_v4_q_norm_quant(const void*, const void*, void*, void*, void*,
                                            cudaStream_t);
cudaError_t mirage_deepseek_v4_head_norm_rope(const void*, void*, void*, const void*, const void*,
                                              int, int, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_kv_norm_rope_quant(const void*, const void*, void*, const void*,
                                                  const void*, int, int, void*, void*,
                                                  cudaStream_t);
cudaError_t mirage_deepseek_v4_bf16_gemv_fp32(const void*, int, const void*, void*, int, int, int,
                                              cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_rope(void*, const void*, const void*, int, int, int,
                                          cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_index_rope(void*, const void*, const void*, int, int,
                                                cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_ratio4_store(const void*, const void*, const void*, void*,
                                                  void*, const void*, int, cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_ratio128_store(const void*, const void*, const void*, void*,
                                                    void*, const void*, cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_ratio4_commit(void*, void*, void*, void*, void*, void*,
                                                   const void*, const void*, const void*,
                                                   const void*, cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_ratio128_pool(const void*, const void*, const void*, void*,
                                                   const void*, cudaStream_t);
cudaError_t mirage_deepseek_v4_graph_ratio128_commit(void*, const void*, const void*, const void*,
                                                     cudaStream_t);
cudaError_t mirage_deepseek_v4_act_fake_quant_kv(const void*, void*, void*, cudaStream_t);
}

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + " (driver)");
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " (cublas)");
}

struct Buffer {
  void* data{};
  std::size_t bytes{};
  explicit Buffer(std::size_t size) : bytes(size) {
    check(cudaMalloc(&data, size ? size : 16), "cudaMalloc");
    check(cudaMemset(data, 0, size ? size : 16), "memset");
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& host) {
    check(cudaDeviceSynchronize(), "upload fence");
    check(cudaMemcpy(data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  }
  template <class T> std::vector<T> download(std::size_t count) const {
    std::vector<T> host(count);
    check(cudaDeviceSynchronize(), "download fence");
    check(cudaMemcpy(host.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return host;
  }
  CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(data); }
  template <class T = unsigned char> T* at(std::size_t byte_offset) const {
    return reinterpret_cast<T*>(static_cast<unsigned char*>(data) + byte_offset);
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
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint16_t bf16_bits(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((u >> 16) | 0x40);
  const std::uint32_t rounding = 0x7fffU + ((u >> 16) & 1U);
  return static_cast<std::uint16_t>((u + rounding) >> 16);
}
float bf(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}
float round_bf16(float x) { return bf(bf16_bits(x)); }
std::vector<std::uint16_t> random_bf16(Rng& rng, std::size_t count, double scale) {
  std::vector<std::uint16_t> v(count);
  for (auto& x : v) x = bf16_bits(static_cast<float>(rng.normal() * scale));
  return v;
}
std::vector<float> random_f32(Rng& rng, std::size_t count, double scale) {
  std::vector<float> v(count);
  for (auto& x : v) x = static_cast<float>(rng.normal() * scale);
  return v;
}
std::vector<std::uint8_t> random_fp8(Rng& rng, std::size_t count) {
  std::vector<std::uint8_t> v(count);
  for (auto& x : v) {
    std::uint8_t b;
    do b = static_cast<std::uint8_t>(rng.next()); while ((b & 0x7f) == 0x7f);
    x = b;
  }
  return v;
}
std::vector<std::uint8_t> random_scales(Rng& rng, std::size_t count) {
  std::vector<std::uint8_t> v(count);
  for (auto& x : v) x = static_cast<std::uint8_t>(118 + rng.next() % 12);
  return v;
}
// YaRN-like table [positions][32][2] (values only need to be finite).
std::vector<float> rope_table(Rng& rng, int positions) {
  std::vector<float> t(static_cast<std::size_t>(positions) * 64);
  for (int p = 0; p < positions; ++p)
    for (int i = 0; i < 32; ++i) {
      const double angle = p * std::pow(160000.0, -i / 32.0) + rng.uniform() * 1e-3;
      t[(static_cast<std::size_t>(p) * 32 + i) * 2] = static_cast<float>(std::cos(angle));
      t[(static_cast<std::size_t>(p) * 32 + i) * 2 + 1] = static_cast<float>(std::sin(angle));
    }
  return t;
}

struct Tally {
  std::string name;
  std::size_t compared{}, mismatched{};
  bool gate{true};
};
std::vector<Tally> tallies;
bool gating = true;  // false: a measurement against a stand-in reference (printed, not gated)
void compare_bytes(const std::string& name, const void* expected, const void* actual, std::size_t bytes,
                   std::size_t unit) {
  Tally t{name, bytes / unit, 0, gating};
  std::size_t first = t.compared;
  const auto* e = static_cast<const unsigned char*>(expected);
  const auto* a = static_cast<const unsigned char*>(actual);
  for (std::size_t i = 0; i < t.compared; ++i)
    if (std::memcmp(e + i * unit, a + i * unit, unit) != 0) {
      ++t.mismatched;
      if (first == t.compared) first = i;
    }
  std::printf("%-78s %10zu values %8zu mismatched%s", name.c_str(), t.compared, t.mismatched,
              t.gate ? "" : "  (report)");
  if (t.mismatched) std::printf("  first @%zu", first);
  std::printf("\n");
  tallies.push_back(t);
}
template <class T>
void compare(const std::string& name, const std::vector<T>& expected, const std::vector<T>& actual) {
  if (expected.size() != actual.size()) throw std::runtime_error(name + ": size differs");
  compare_bytes(name, expected.data(), actual.data(), expected.size() * sizeof(T), sizeof(T));
}

struct Module {
  CUmodule module{};
  CUfunction function{};
  Module(const std::string& path, const char* entry, int shared) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::vector<char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    check(cuModuleLoadData(&module, image.data()), ("cuModuleLoadData " + path).c_str());
    check(cuModuleGetFunction(&function, module, entry), entry);
    if (shared > 48 * 1024)
      check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared),
            "shared attribute");
  }
  CUfunction get(const char* entry) const {
    CUfunction f{};
    check(cuModuleGetFunction(&f, module, entry), entry);
    return f;
  }
  ~Module() { if (module) cuModuleUnload(module); }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
};

void launch(CUfunction f, unsigned gx, unsigned gy, unsigned block, unsigned shared,
            std::initializer_list<void*> args, const char* what) {
  std::vector<void*> a(args);
  check(cuLaunchKernel(f, gx, gy, 1, block, 1, 1, shared, nullptr, a.data(), nullptr), what);
}

float time_us(const std::function<void()>& run, int reps = 20) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i) run();
  check(cudaEventRecord(start), "record");
  for (int i = 0; i < reps; ++i) run();
  check(cudaEventRecord(stop), "record");
  check(cudaEventSynchronize(stop), "sync");
  float ms = 0;
  check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms * 1000.0F / static_cast<float>(reps);
}

std::string admission;  // reports/deepseek-v4-flash-mirage-admission-20260925
std::string parity;     // reports/deepseek-v4-0731-vllm-parity-20260927
std::string v41;        // reports/deepseek-v41-flash-admission-20260919

// Device cursor (the graph path's uint64 position).
struct Cursor {
  Buffer buffer{8};
  void set(std::uint64_t position) {
    check(cudaMemcpy(buffer.data, &position, 8, cudaMemcpyHostToDevice), "cursor");
  }
};

// ------------------------------------------------------------- 1. fp8 GEMM
void test_fp8_gemm(Rng& rng, bool bench) {
  // ldc: the row stride of C compiled into the cubin (its full N); the launch
  // covers the first n columns (grid.x = n / 128), as the decode does.
  struct Shape { const char* name; std::string cubin; int n; int k; int ldc; };
  const Shape shapes[] = {
      {"wq_a (N1024,K4096)", admission + "/attention-aot-connected/cubins/wq_a.cubin", 1024, 4096, 1024},
      {"wkv (N512,K4096)", admission + "/attention-aot-connected/cubins/wkv.cubin", 512, 4096, 512},
      {"wq|kv fused (N1536,K4096)", admission + "/native-aot/cubins/shared_up.cubin", 1536, 4096, 2048},
      {"wq_b local (N16384,K1024)", admission + "/attention-aot-connected/cubins/wq_b.cubin", 16384, 1024, 32768},
      {"index_wq_b (N8192,K1024)", admission + "/attention-aot-indexer/cubins/index_wq_b.cubin", 8192, 1024, 8192},
  };
  for (const auto& shape : shapes) {
    Module aot(shape.cubin, "fp8_gemm_kernel__kernel", 20608);
    const int kb = shape.k / 128;
    for (int m : {1, 5, 33, 130, 300}) {
      Buffer a(static_cast<std::size_t>(m) * shape.k), b(static_cast<std::size_t>(shape.n) * shape.k);
      Buffer sa(static_cast<std::size_t>(m) * kb), sb(static_cast<std::size_t>(shape.n / 128) * kb);
      const std::size_t out = static_cast<std::size_t>(m) * shape.n;
      Buffer c_aot(static_cast<std::size_t>(m) * shape.ldc * 2), c_row(out * 2), c_new(out * 2);
      a.upload(random_fp8(rng, a.bytes));
      b.upload(random_fp8(rng, b.bytes));
      sa.upload(random_scales(rng, sa.bytes));
      sb.upload(random_scales(rng, sb.bytes));
      CUdeviceptr pa = a.ptr(), pb = b.ptr(), pc = c_aot.ptr(), psa = sa.ptr(), psb = sb.ptr();
      int rows = m;
      launch(aot.function, shape.n / 128, (m + 31) / 32, 128, 20608, {&pa, &pb, &pc, &psa, &psb, &rows},
             "aot fp8 gemm");
      for (int r = 0; r < m; ++r) {
        CUdeviceptr ra = pa + static_cast<std::size_t>(r) * shape.k;
        CUdeviceptr rs = psa + static_cast<std::size_t>(r) * kb;
        CUdeviceptr rc = c_row.ptr() + static_cast<std::size_t>(r) * shape.n * 2;
        int one = 1;
        launch(aot.function, shape.n / 128, 1, 128, 20608, {&ra, &pb, &rc, &rs, &psb, &one}, "aot row");
      }
      check(mirage_deepseek_v4_prefill_fp8_gemm(a.data, b.data, c_new.data, sa.data, sb.data, m, shape.n,
                                                shape.k, shape.k, shape.n, kb, 0, nullptr),
            "prefill fp8 gemm");
      const auto row_alone = c_row.download<std::uint16_t>(out);
      const std::string tag = std::string("fp8_gemm ") + shape.name + " M=" + std::to_string(m);
      const auto grid_y = c_aot.download<std::uint16_t>(static_cast<std::size_t>(m) * shape.ldc);
      std::vector<std::uint16_t> packed(out);
      for (int r = 0; r < m; ++r)
        std::copy(grid_y.begin() + static_cast<std::ptrdiff_t>(r) * shape.ldc,
                  grid_y.begin() + static_cast<std::ptrdiff_t>(r) * shape.ldc + shape.n,
                  packed.begin() + static_cast<std::ptrdiff_t>(r) * shape.n);
      compare(tag + ": AOT grid.y == AOT row alone (decode)", row_alone, packed);
      compare(tag + ": prefill == AOT row alone", row_alone, c_new.download<std::uint16_t>(out));
    }
    if (!bench) continue;
    for (int m : {128, 512, 2048}) {
      Buffer a(static_cast<std::size_t>(m) * shape.k), b(static_cast<std::size_t>(shape.n) * shape.k);
      Buffer sa(static_cast<std::size_t>(m) * kb), sb(static_cast<std::size_t>(shape.n / 128) * kb);
      Buffer c(static_cast<std::size_t>(m) * shape.ldc * 2);
      CUdeviceptr pa = a.ptr(), pb = b.ptr(), pc = c.ptr(), psa = sa.ptr(), psb = sb.ptr();
      int rows = m;
      const float aot_us = time_us([&] {
        launch(aot.function, shape.n / 128, (m + 31) / 32, 128, 20608, {&pa, &pb, &pc, &psa, &psb, &rows}, "aot");
      });
      const float new_us = time_us([&] {
        check(mirage_deepseek_v4_prefill_fp8_gemm(a.data, b.data, c.data, sa.data, sb.data, m, shape.n,
                                                  shape.k, shape.k, shape.n, kb, 0, nullptr), "prefill");
      });
      const double flops = 2.0 * m * shape.n * shape.k;
      std::printf("  bench fp8 %-26s M=%5d  AOT %8.1f us %6.1f TF/s | prefill %8.1f us %6.1f TF/s\n",
                  shape.name, m, aot_us, flops / aot_us * 1e-6, new_us, flops / new_us * 1e-6);
    }
  }
}

// ------------------------------------ 2. HC, norms, head/KV RoPE vs decode
void test_hc(Rng& rng) {
  for (int m : {1, 3, 37}) {
    const auto state = random_bf16(rng, static_cast<std::size_t>(m) * 16384, 1.0);
    const auto fn = random_f32(rng, 24 * 16384, 0.02);
    const std::vector<float> scale{0.9F, 1.1F, 0.7F};
    const auto base = random_f32(rng, 24, 0.5);
    const auto gamma = random_bf16(rng, 4096, 1.0);
    Buffer s(state.size() * 2), f(fn.size() * 4), sc(12), ba(96), g(8192), linear(m * 96ULL),
        hc_partial(m * 24ULL * 18 * 4),
        pre(m * 16ULL), post(m * 16ULL), comb(m * 64ULL), rs(m * 4ULL), mixes(m * 96ULL),
        out(m * 8192ULL), fp8(m * 4096ULL), scales(m * 32ULL);
    Buffer d_pre(m * 16ULL), d_post(m * 16ULL), d_comb(m * 64ULL), d_rs(m * 4ULL), d_mixes(m * 96ULL),
        d_out(m * 8192ULL), d_fp8(m * 4096ULL), d_scales(m * 32ULL), partial(24 * 18 * 4);
    s.upload(state);
    f.upload(fn);
    sc.upload(scale);
    ba.upload(base);
    g.upload(gamma);
    check(mirage_deepseek_v4_prefill_hc_linear_decode(s.data, f.data, hc_partial.data, linear.data, m, nullptr),
          "hc linear");
    check(mirage_deepseek_v4_prefill_hc_coeff(s.data, linear.data, sc.data, ba.data, pre.data, post.data,
                                              comb.data, rs.data, mixes.data, m, 256, 1, nullptr), "hc coeff");
    check(mirage_deepseek_v4_prefill_hc_pre_norm_quant(s.data, pre.data, g.data, out.data, fp8.data,
                                                       scales.data, m, 256, nullptr), "hc pre norm");
    for (int r = 0; r < m; ++r) {
      check(mirage_deepseek_v4_hc_coeff_fused(s.at(r * 32768ULL), f.data, partial.data, d_mixes.at(r * 96ULL),
                                              d_rs.at(r * 4ULL), sc.data, ba.data, d_pre.at(r * 16ULL),
                                              d_post.at(r * 16ULL), d_comb.at(r * 64ULL), nullptr),
            "decode hc coeff");
      check(mirage_deepseek_v4_hc_pre_norm_quant(s.at(r * 32768ULL), d_pre.at(r * 16ULL), g.data,
                                                 d_out.at(r * 8192ULL), d_fp8.at(r * 4096ULL),
                                                 d_scales.at(r * 32ULL), nullptr),
            "decode hc pre norm");
    }
    const std::string tag = "hc M=" + std::to_string(m);
    compare(tag + ": rsqrt == decode", d_rs.download<float>(m), rs.download<float>(m));
    compare(tag + ": mixes == decode", d_mixes.download<float>(m * 24ULL), mixes.download<float>(m * 24ULL));
    compare(tag + ": pre == decode", d_pre.download<float>(m * 4ULL), pre.download<float>(m * 4ULL));
    compare(tag + ": post == decode", d_post.download<float>(m * 4ULL), post.download<float>(m * 4ULL));
    compare(tag + ": comb == decode", d_comb.download<float>(m * 16ULL), comb.download<float>(m * 16ULL));
    compare(tag + ": hc_pre + norm BF16 == decode", d_out.download<std::uint16_t>(m * 4096ULL),
            out.download<std::uint16_t>(m * 4096ULL));
    compare(tag + ": act_quant FP8 == decode", d_fp8.download<std::uint8_t>(m * 4096ULL),
            fp8.download<std::uint8_t>(m * 4096ULL));
    compare(tag + ": act_quant scales == decode", d_scales.download<std::uint8_t>(m * 32ULL),
            scales.download<std::uint8_t>(m * 32ULL));
    // The fused one-pass kernel the pipeline runs.
    Buffer f_pre(m * 16ULL), f_post(m * 16ULL), f_comb(m * 64ULL), f_out(m * 8192ULL), f_fp8(m * 4096ULL),
        f_scales(m * 32ULL);
    check(mirage_deepseek_v4_prefill_hc_coeff_pre_norm_quant(s.data, linear.data, sc.data, ba.data, f_pre.data,
                                                             f_post.data, f_comb.data, g.data, f_out.data,
                                                             f_fp8.data, f_scales.data, m, nullptr), "hc fused");
    compare(tag + ": fused pre == decode", d_pre.download<float>(m * 4ULL), f_pre.download<float>(m * 4ULL));
    compare(tag + ": fused post == decode", d_post.download<float>(m * 4ULL), f_post.download<float>(m * 4ULL));
    compare(tag + ": fused comb == decode", d_comb.download<float>(m * 16ULL), f_comb.download<float>(m * 16ULL));
    compare(tag + ": fused BF16 == decode", d_out.download<std::uint16_t>(m * 4096ULL),
            f_out.download<std::uint16_t>(m * 4096ULL));
    compare(tag + ": fused FP8 == decode", d_fp8.download<std::uint8_t>(m * 4096ULL),
            f_fp8.download<std::uint8_t>(m * 4096ULL));
    compare(tag + ": fused scales == decode", d_scales.download<std::uint8_t>(m * 32ULL),
            f_scales.download<std::uint8_t>(m * 32ULL));
  }
}

void test_norms(Rng& rng) {
  for (int m : {1, 7, 130}) {
    const int p0 = 1000;
    const auto qkv = random_bf16(rng, static_cast<std::size_t>(m) * 1536, 2.0);
    const auto q_gamma = random_bf16(rng, 1024, 1.0);
    const auto kv_gamma = random_bf16(rng, 512, 1.0);
    const auto table = rope_table(rng, p0 + m);
    Buffer in(qkv.size() * 2), qg(2048), kg(1024), t(table.size() * 4);
    in.upload(qkv);
    qg.upload(q_gamma);
    kg.upload(kv_gamma);
    t.upload(table);
    // q_norm + act_quant.
    Buffer out(m * 2048ULL), fp8(m * 1024ULL), sc(m * 8ULL), d_out(m * 2048ULL), d_fp8(m * 1024ULL),
        d_sc(m * 8ULL);
    check(mirage_deepseek_v4_prefill_q_norm_quant(in.data, 1536, qg.data, out.data, fp8.data, sc.data, m, 256,
                                                  nullptr), "q norm");
    for (int r = 0; r < m; ++r)
      check(mirage_deepseek_v4_q_norm_quant(in.at(r * 3072ULL), qg.data, d_out.at(r * 2048ULL),
                                            d_fp8.at(r * 1024ULL), d_sc.at(r * 8ULL), nullptr), "decode q norm");
    const std::string tag = "M=" + std::to_string(m);
    compare("q_norm " + tag + ": BF16 == decode", d_out.download<std::uint16_t>(m * 1024ULL),
            out.download<std::uint16_t>(m * 1024ULL));
    compare("q_norm " + tag + ": FP8 == decode", d_fp8.download<std::uint8_t>(m * 1024ULL),
            fp8.download<std::uint8_t>(m * 1024ULL));
    compare("q_norm " + tag + ": scales == decode", d_sc.download<std::uint8_t>(m * 8ULL),
            sc.download<std::uint8_t>(m * 8ULL));
    // KV norm + RoPE + quant_kv, table (compressed layers) and base-10000 (window layers).
    for (int windowed = 0; windowed < 2; ++windowed) {
      const void* tab = windowed ? nullptr : t.data;
      Buffer rows(m * 1024ULL), rsc(m * 7ULL), d_row(1024), d_nope(896), d_sc7(m * 7ULL);
      check(mirage_deepseek_v4_prefill_kv_norm_rope_quant(in.at(2048), 1536, kg.data, rows.data, rsc.data, tab, p0,
                                                          m, 128, nullptr), "kv norm");
      std::vector<std::uint16_t> expected(m * 512ULL);
      for (int r = 0; r < m; ++r) {
        check(mirage_deepseek_v4_kv_norm_rope_quant(in.at(r * 3072ULL + 2048), kg.data, d_row.data, tab, nullptr,
                                                    p0 + r, 0, d_nope.data, d_sc7.at(r * 7ULL), nullptr),
              "decode kv norm");
        const auto row = d_row.download<std::uint16_t>(512);
        const auto nope = d_nope.download<std::uint16_t>(448);
        std::copy(nope.begin(), nope.end(), expected.begin() + r * 512LL);
        std::copy(row.begin() + 448, row.end(), expected.begin() + r * 512LL + 448);
      }
      const std::string kt = std::string("kv_norm_rope_quant ") + (windowed ? "window " : "table ") + tag;
      compare(kt + ": committed rows == decode", expected, rows.download<std::uint16_t>(m * 512ULL));
      compare(kt + ": scales == decode", d_sc7.download<std::uint8_t>(m * 7ULL), rsc.download<std::uint8_t>(m * 7ULL));
    }
    // Q head norm + RoPE (32 local heads).
    const auto q = random_bf16(rng, static_cast<std::size_t>(m) * 32 * 512, 3.0);
    for (int windowed = 0; windowed < 2; ++windowed) {
      const void* tab = windowed ? nullptr : t.data;
      Buffer dq(q.size() * 2), ref(q.size() * 2), head_scale(64);
      dq.upload(q);
      ref.upload(q);
      check(mirage_deepseek_v4_prefill_head_norm_rope_decode(dq.data, 32, tab, p0, m, nullptr), "head norm");
      for (int r = 0; r < m; ++r)
        check(mirage_deepseek_v4_head_norm_rope(ref.at(r * 32768ULL), ref.at(r * 32768ULL), head_scale.data, tab,
                                                nullptr, p0 + r, 32, 0, nullptr), "decode head norm");
      compare(std::string("head_norm_rope ") + (windowed ? "window " : "table ") + tag + ": == decode",
              ref.download<std::uint16_t>(q.size()), dq.download<std::uint16_t>(q.size()));
    }
  }
}

// ------------------------------------------------ 3. gemvx rows vs decode
void test_gemvx(Rng& rng, cublasHandle_t blas) {
  const int m = 70;
  const auto x = random_bf16(rng, static_cast<std::size_t>(m) * 4096, 1.0);
  Buffer dx(x.size() * 2);
  dx.upload(x);
  struct Case { int outputs, tx; };
  for (const Case c : {Case{1024, 16}, Case{512, 16}, Case{256, 32}}) {
    const auto w = random_bf16(rng, static_cast<std::size_t>(c.outputs) * 4096, 0.02);
    Buffer dw(w.size() * 2), y(m * c.outputs * 4ULL), ref(m * c.outputs * 4ULL);
    dw.upload(w);
    check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, 4096, dw.data, 4096, y.data, c.outputs, m, c.outputs, 4096,
                                                c.tx, 0, nullptr), "gemvx rows");
    for (int r = 0; r < m; ++r)
      check(mirage_deepseek_v4_bf16_gemv_fp32(dw.data, 4096, dx.at(r * 8192ULL), ref.at(r * c.outputs * 4ULL),
                                              c.outputs, 4096, c.tx, nullptr), "decode gemv");
    compare("gemvx rows N=" + std::to_string(c.outputs) + " Tx=" + std::to_string(c.tx) + " M=70: == decode twin",
            ref.download<float>(m * static_cast<std::size_t>(c.outputs)),
            y.download<float>(m * static_cast<std::size_t>(c.outputs)));
  }
  // weights_proj: decode = pedantic cuBLAS GemmEx (64 x 1 x 4096, BF16 out).
  const auto w = random_bf16(rng, 64ULL * 4096, 0.02);
  Buffer dw(w.size() * 2), y(m * 128ULL), ref(m * 128ULL);
  dw.upload(w);
  check(mirage_deepseek_v4_prefill_gemvx_rows(dx.data, 4096, dw.data, 4096, y.data, 64, m, 64, 4096, 32, 1, nullptr),
        "gemvx bf16");
  const float alpha = 1.0F, beta = 0.0F;
  for (int r = 0; r < m; ++r)
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 64, 1, 4096, &alpha, dw.data, CUDA_R_16BF, 4096,
                       dx.at(r * 8192ULL), CUDA_R_16BF, 4096, &beta, ref.at(r * 128ULL), CUDA_R_16BF, 64,
                       CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "cublas weights_proj");
  compare("gemvx rows weights_proj (N64, BF16) M=70: == decode cuBLAS", ref.download<std::uint16_t>(m * 64ULL),
          y.download<std::uint16_t>(m * 64ULL));
}

// ------------------------------------------- 4. compressors vs decode loop
struct Glue {
  Module layer;   // layer-shell-glue-indexer.cubin
  Module fp4;     // quant_index_k_inplace.cubin
  CUfunction ratio4_pool, hadamard;
  // The eager (host-position) decode kernels of the same glue.
  CUfunction ratio4_store, ratio128_store, ratio128_pool, table_rope, index_rope, window_indices,
      ratio4_indices, ratio4_scored;
  Glue()
      : layer(admission + "/layer-shell-glue-indexer.cubin",
              "deepseek_v4_ratio4_pool_norm", 0),
        fp4(v41 + "/native-layer2-full/aot/cubins/quant_index_k_inplace.cubin", "fp4_quant_kernel__kernel", 2048),
        ratio4_pool(layer.function), hadamard(layer.get("deepseek_v4_hadamard128")),
        ratio4_store(layer.get("deepseek_v4_ratio4_store_tail")),
        ratio128_store(layer.get("deepseek_v4_ratio128_store_tail")),
        ratio128_pool(layer.get("deepseek_v4_ratio128_pool_norm")),
        table_rope(layer.get("deepseek_v4_table_rope")), index_rope(layer.get("deepseek_v4_index_table_rope")),
        window_indices(layer.get("deepseek_v4_window_indices")),
        ratio4_indices(layer.get("deepseek_v4_ratio4_indices")),
        ratio4_scored(layer.get("deepseek_v4_ratio4_scored_indices")) {}
};

void test_compressor(Rng& rng, Glue& glue) {
  struct Case { int ratio, p0, rows; };
  const Case cases[] = {{4, 0, 37}, {4, 130, 67}, {4, 9, 1}, {128, 0, 300}, {128, 250, 140}, {128, 5, 3}};
  // eager 0: the graph path (device cursor), 1: the eager path (host position,
  // layer-shell glue kernels) the scalar prefill runs.
  for (int eager = 0; eager < 2; ++eager)
  for (const auto& cs : cases) {
    const bool r4 = cs.ratio == 4;
    const int stride = r4 ? 1024 : 512, slots = r4 ? 8 : 128, end = cs.p0 + cs.rows;
    const int positions = end + 8, groups_total = end / cs.ratio;
    const auto table = rope_table(rng, positions);
    const auto ape = random_f32(rng, static_cast<std::size_t>(cs.ratio) * stride, 1.0);
    const auto iape = random_f32(rng, 4 * 256, 1.0);
    const auto norm = random_bf16(rng, 512, 1.0), inorm = random_bf16(rng, 128, 1.0);
    // Projection rows for every position 0 .. end - 1 (prefix via decode, chunk via both).
    const auto kv = random_f32(rng, static_cast<std::size_t>(end) * stride, 1.0);
    const auto score = random_f32(rng, static_cast<std::size_t>(end) * stride, 2.0);
    const auto ikv = random_f32(rng, static_cast<std::size_t>(end) * 256, 1.0);
    const auto iscore = random_f32(rng, static_cast<std::size_t>(end) * 256, 2.0);
    Buffer dt(table.size() * 4), dape(ape.size() * 4), diape(iape.size() * 4), dn(1024), din(256),
        dkv(kv.size() * 4), dscore(score.size() * 4), dikv(ikv.size() * 4), discore(iscore.size() * 4);
    dt.upload(table);
    dape.upload(ape);
    diape.upload(iape);
    dn.upload(norm);
    din.upload(inorm);
    dkv.upload(kv);
    dscore.upload(score);
    dikv.upload(ikv);
    discore.upload(iscore);
    // Decode state (scores start as garbage: position 0 must reset them).
    const std::size_t state_bytes = static_cast<std::size_t>(slots) * stride * 4;
    Buffer skv(state_bytes), sscore(state_bytes), sikv(8 * 256 * 4), siscore(8 * 256 * 4);
    sscore.upload(random_f32(rng, state_bytes / 4, 1.0));
    siscore.upload(random_f32(rng, 8 * 256, 1.0));
    Buffer cache((groups_total + 1) * 1024ULL), icache((groups_total + 1) * 256ULL);
    Buffer candidate(1024), fake(896), kv_scale(8), index_row(256), index_scale(64);
    Cursor cursor;
    // The eager (host-position) decode step: layer0_plugin.cpp ratio4_tail /
    // ratio128_tail without a device cursor.
    auto eager_step = [&](int p) {
      int position = p;
      if (r4) {
        if (p == 0) {
          check(cuMemsetD32(sscore.ptr(), 0xff800000U, 8 * 1024), "score reset");
          check(cuMemsetD32(siscore.ptr(), 0xff800000U, 8 * 256), "index score reset");
        }
        CUdeviceptr kvp = dkv.ptr() + p * 4096ULL, scp = dscore.ptr() + p * 4096ULL, ap = dape.ptr(),
                    sk = skv.ptr(), ss = sscore.ptr();
        int dim = 1024;
        launch(glue.ratio4_store, 4, 1, 256, 0, {&kvp, &scp, &ap, &sk, &ss, &position, &dim}, "store tail");
        CUdeviceptr ikvp = dikv.ptr() + p * 1024ULL, iscp = discore.ptr() + p * 1024ULL, iap = diape.ptr(),
                    isk = sikv.ptr(), iss = siscore.ptr();
        int idim = 256;
        launch(glue.ratio4_store, 1, 1, 256, 0, {&ikvp, &iscp, &iap, &isk, &iss, &position, &idim},
               "index store tail");
        if (p % 4 != 3) return;
        CUdeviceptr row = cache.ptr() + (p / 4) * 1024ULL, irow = icache.ptr() + (p / 4) * 256ULL;
        CUdeviceptr n = dn.ptr(), in = din.ptr();
        int d = 512, id = 128;
        launch(glue.ratio4_pool, 1, 1, 256, 0, {&sk, &ss, &n, &row, &d}, "eager pool");
        launch(glue.ratio4_pool, 1, 1, 256, 0, {&isk, &iss, &in, &irow, &id}, "eager index pool");
        check(cuMemcpyDtoD(sk, sk + 4 * 1024 * 4, 4 * 1024 * 4), "shift");
        check(cuMemcpyDtoD(ss, ss + 4 * 1024 * 4, 4 * 1024 * 4), "shift");
        check(cuMemcpyDtoD(isk, isk + 4 * 256 * 4, 4 * 256 * 4), "shift");
        check(cuMemcpyDtoD(iss, iss + 4 * 256 * 4, 4 * 256 * 4), "shift");
        int rope_position = p + 1 - 4, one = 1, inverse = 0;
        CUdeviceptr freq = dt.ptr();
        launch(glue.table_rope, 1, 1, 256, 0, {&row, &freq, &rope_position, &one, &inverse}, "table rope");
        check(mirage_deepseek_v4_act_fake_quant_kv(reinterpret_cast<const void*>(row), fake.data, kv_scale.data,
                                                   nullptr), "quant kv");
        check(cudaDeviceSynchronize(), "quant kv");
        check(cuMemcpyDtoD(row, fake.ptr(), 448 * 2), "nope copy");
        launch(glue.index_rope, 1, 1, 32, 0, {&irow, &freq, &rope_position}, "index table rope");
        launch(glue.hadamard, 1, 1, 128, 0, {&irow}, "hadamard");
        CUdeviceptr is = index_scale.ptr();
        launch(glue.fp4.function, 1, 4, 128, 2048, {&is, &irow, &irow, &one}, "fp4 quant");
      } else {
        if (p == 0) check(cuMemsetD32(sscore.ptr(), 0xff800000U, 128 * 512), "score reset");
        CUdeviceptr kvp = dkv.ptr() + p * 2048ULL, scp = dscore.ptr() + p * 2048ULL, ap = dape.ptr(),
                    sk = skv.ptr(), ss = sscore.ptr();
        launch(glue.ratio128_store, 2, 1, 256, 0, {&kvp, &scp, &ap, &sk, &ss, &position}, "store tail");
        if ((p + 1) % 128 != 0) return;
        CUdeviceptr row = cache.ptr() + (p / 128) * 1024ULL, n = dn.ptr(), freq = dt.ptr();
        launch(glue.ratio128_pool, 1, 1, 256, 0, {&sk, &ss, &n, &row}, "eager pool");
        int rope_position = p + 1 - 128, one = 1, inverse = 0;
        launch(glue.table_rope, 1, 1, 256, 0, {&row, &freq, &rope_position, &one, &inverse}, "table rope");
        check(mirage_deepseek_v4_act_fake_quant_kv(reinterpret_cast<const void*>(row), fake.data, kv_scale.data,
                                                   nullptr), "quant kv");
        check(cudaDeviceSynchronize(), "quant kv");
        check(cuMemcpyDtoD(row, fake.ptr(), 448 * 2), "nope copy");
      }
    };
    auto decode_step = [&](int p) {
      if (eager) return eager_step(p);
      cursor.set(static_cast<std::uint64_t>(p));
      if (r4) {
        check(mirage_deepseek_v4_graph_ratio4_store(dkv.at(p * 4096ULL), dscore.at(p * 4096ULL), dape.data, skv.data,
                                                    sscore.data, cursor.buffer.data, 1024, nullptr), "store");
        check(mirage_deepseek_v4_graph_ratio4_store(dikv.at(p * 1024ULL), discore.at(p * 1024ULL), diape.data,
                                                    sikv.data, siscore.data, cursor.buffer.data, 256, nullptr),
              "index store");
        if (p % 4 == 3) {
          CUdeviceptr a = skv.ptr(), b = sscore.ptr(), n = dn.ptr(), o = candidate.ptr();
          int d = 512;
          launch(glue.ratio4_pool, 1, 1, 256, 0, {&a, &b, &n, &o, &d}, "ratio4 pool");
          CUdeviceptr ia = sikv.ptr(), ib = siscore.ptr(), in = din.ptr(), io = index_row.ptr();
          int id = 128;
          launch(glue.ratio4_pool, 1, 1, 256, 0, {&ia, &ib, &in, &io, &id}, "index pool");
          check(mirage_deepseek_v4_graph_rope(candidate.data, dt.data, cursor.buffer.data, 1, 0, 4, nullptr), "rope");
          check(mirage_deepseek_v4_act_fake_quant_kv(candidate.data, fake.data, kv_scale.data, nullptr), "quant kv");
          check(mirage_deepseek_v4_graph_index_rope(index_row.data, dt.data, cursor.buffer.data, 1, 4, nullptr),
                "index rope");
          launch(glue.hadamard, 1, 1, 128, 0, {&io}, "hadamard");
          CUdeviceptr is = index_scale.ptr();
          int one = 1;
          launch(glue.fp4.function, 1, 4, 128, 2048, {&is, &io, &io, &one}, "fp4 quant");
        }
        check(mirage_deepseek_v4_graph_ratio4_commit(skv.data, sscore.data, sikv.data, siscore.data, cache.data,
                                                     icache.data, candidate.data, fake.data, index_row.data,
                                                     cursor.buffer.data, nullptr), "commit");
      } else {
        check(mirage_deepseek_v4_graph_ratio128_store(dkv.at(p * 2048ULL), dscore.at(p * 2048ULL), dape.data,
                                                      skv.data, sscore.data, cursor.buffer.data, nullptr), "store");
        check(mirage_deepseek_v4_graph_ratio128_pool(skv.data, sscore.data, dn.data, candidate.data,
                                                     cursor.buffer.data, nullptr), "pool");
        check(mirage_deepseek_v4_graph_rope(candidate.data, dt.data, cursor.buffer.data, 1, 0, 128, nullptr), "rope");
        check(mirage_deepseek_v4_act_fake_quant_kv(candidate.data, fake.data, kv_scale.data, nullptr), "quant kv");
        check(mirage_deepseek_v4_graph_ratio128_commit(cache.data, candidate.data, fake.data, cursor.buffer.data,
                                                       nullptr), "commit");
      }
    };
    for (int p = 0; p < cs.p0; ++p) decode_step(p);
    // Snapshot the state the prefill chunk starts from.
    Buffer pkv(state_bytes), pscore(state_bytes), pikv(8 * 256 * 4), piscore(8 * 256 * 4);
    check(cudaMemcpy(pkv.data, skv.data, state_bytes, cudaMemcpyDeviceToDevice), "snapshot");
    check(cudaMemcpy(pscore.data, sscore.data, state_bytes, cudaMemcpyDeviceToDevice), "snapshot");
    check(cudaMemcpy(pikv.data, sikv.data, 8192, cudaMemcpyDeviceToDevice), "snapshot");
    check(cudaMemcpy(piscore.data, siscore.data, 8192, cudaMemcpyDeviceToDevice), "snapshot");
    for (int p = cs.p0; p < end; ++p) decode_step(p);
    // Prefill of the chunk.
    Buffer pcache((groups_total + 1) * 1024ULL), picache((groups_total + 1) * 256ULL);
    Buffer scratch(std::max<std::size_t>((cs.rows / cs.ratio + 2) * 1024ULL, 2 * state_bytes));
    Buffer iscratch(std::max<std::size_t>((cs.rows / 4 + 2) * 256ULL, 2 * 8192ULL));
    const float* ckv = dkv.at<float>(cs.p0 * stride * 4ULL);
    const float* cscore = dscore.at<float>(cs.p0 * stride * 4ULL);
    check(mirage_deepseek_v4_prefill_compressed_rows_decode(cs.ratio, 512, ckv, cscore, stride, dape.data, pkv.data,
                                                            pscore.data, cs.p0, cs.rows, dn.data, dt.data,
                                                            pcache.data, scratch.data, nullptr), "compressed rows");
    check(mirage_deepseek_v4_prefill_compressor_state(cs.ratio, 512, ckv, cscore, stride, dape.data, pkv.data,
                                                      pscore.data, cs.p0, cs.rows, scratch.data, nullptr), "state");
    if (r4) {
      const float* cikv = dikv.at<float>(cs.p0 * 1024ULL);
      const float* ciscore = discore.at<float>(cs.p0 * 1024ULL);
      check(mirage_deepseek_v4_prefill_compressed_rows_decode(4, 128, cikv, ciscore, 256, diape.data, pikv.data,
                                                              piscore.data, cs.p0, cs.rows, din.data, dt.data,
                                                              picache.data, iscratch.data, nullptr), "index rows");
      check(mirage_deepseek_v4_prefill_compressor_state(4, 128, cikv, ciscore, 256, diape.data, pikv.data,
                                                        piscore.data, cs.p0, cs.rows, iscratch.data, nullptr),
            "index state");
    }
    const std::string tag = std::string("compressor ") + (eager ? "eager " : "graph ") + "r" +
                            std::to_string(cs.ratio) + " p0=" + std::to_string(cs.p0) + " M=" +
                            std::to_string(cs.rows);
    const int first = cs.p0 / cs.ratio, groups = groups_total - first;
    if (groups > 0) {
      const auto a = cache.download<std::uint16_t>(groups_total * 512ULL);
      const auto b = pcache.download<std::uint16_t>(groups_total * 512ULL);
      compare(tag + ": " + std::to_string(groups) + " cache rows == decode",
              std::vector<std::uint16_t>(a.begin() + first * 512LL, a.end()),
              std::vector<std::uint16_t>(b.begin() + first * 512LL, b.end()));
      if (r4) {
        const auto ia = icache.download<std::uint16_t>(groups_total * 128ULL);
        const auto ib = picache.download<std::uint16_t>(groups_total * 128ULL);
        compare(tag + ": Indexer cache rows == decode", std::vector<std::uint16_t>(ia.begin() + first * 128LL, ia.end()),
                std::vector<std::uint16_t>(ib.begin() + first * 128LL, ib.end()));
      }
    }
    compare(tag + ": kv state bytes == decode", skv.download<std::uint32_t>(state_bytes / 4),
            pkv.download<std::uint32_t>(state_bytes / 4));
    compare(tag + ": score state bytes == decode", sscore.download<std::uint32_t>(state_bytes / 4),
            pscore.download<std::uint32_t>(state_bytes / 4));
    if (r4) {
      compare(tag + ": Indexer kv state == decode", sikv.download<std::uint32_t>(2048), pikv.download<std::uint32_t>(2048));
      compare(tag + ": Indexer score state == decode", siscore.download<std::uint32_t>(2048),
              piscore.download<std::uint32_t>(2048));
    }
  }
}

// --------------------------------------------------------- 5. Indexer
void test_index_query(Rng& rng, Glue& glue) {
  const int m = 9, p0 = 515;
  const auto table = rope_table(rng, p0 + m);
  const auto q = random_bf16(rng, static_cast<std::size_t>(m) * 64 * 128, 1.0);
  Buffer dt(table.size() * 4), dq(q.size() * 2), ref(q.size() * 2), qs(64 * 4 * 4);
  dt.upload(table);
  dq.upload(q);
  ref.upload(q);
  check(mirage_deepseek_v4_prefill_index_query(dq.data, dt.data, p0, m, nullptr), "index query");
  Cursor cursor;
  for (int r = 0; r < m; ++r) {
    cursor.set(static_cast<std::uint64_t>(p0 + r));
    check(mirage_deepseek_v4_graph_index_rope(ref.at(r * 16384ULL), dt.data, cursor.buffer.data, 64, 1, nullptr),
          "index rope");
    CUdeviceptr row = ref.ptr() + r * 16384ULL, s = qs.ptr();
    launch(glue.hadamard, 64, 1, 128, 0, {&row}, "hadamard");
    int rows = 64;
    launch(glue.fp4.function, 2, 4, 128, 2048, {&s, &row, &row, &rows}, "fp4 quant");
  }
  compare("index query M=9 (RoPE + Hadamard + FP4): == decode", ref.download<std::uint16_t>(q.size()),
          dq.download<std::uint16_t>(q.size()));
}

// torch head sum for T visible rows (the long-context decode rule).
float torch_head_sum(const float* x, long long t) {
  if (t == 1) {
    float s[32];
    for (int i = 0; i < 32; ++i) s[i] = (0.0F + x[i]) + (0.0F + x[i + 32]);
    for (int off = 16; off > 0; off /= 2)
      for (int i = 0; i < off; ++i) s[i] = s[i] + s[i + off];
    return s[0];
  }
  if (t % 4 == 0 && t >= 128) {
    float part[4];
    for (int y = 0; y < 4; ++y) {
      float a[4]{};
      for (int k = 0; k < 4; ++k)
        for (int i = 0; i < 4; ++i) a[i] = a[i] + x[y + 4 * i + 16 * k];
      part[y] = ((a[0] + a[1]) + a[2]) + a[3];
    }
    return (part[0] + part[2]) + (part[1] + part[3]);
  }
  float a[4]{};
  for (int k = 0; k < 16; ++k)
    for (int i = 0; i < 4; ++i) a[i] = a[i] + x[i + 4 * k];
  return ((a[0] + a[1]) + a[2]) + a[3];
}
std::uint32_t topk_key(std::uint16_t b) {
  if ((b & 0x7fffU) > 0x7f80U) return 0xffffU;
  return (b & 0x8000U) ? (~b & 0xffffU) : (b | 0x8000U);
}
bool torch_gt(std::uint16_t a, std::uint16_t b) {
  const float x = bf(a), y = bf(b);
  return (std::isnan(x) && !std::isnan(y)) || x > y;
}
// torch.topk(scores[0 .. visible), min(512, visible)) indices, sorted.
std::vector<int> torch_topk(const std::uint16_t* s, int visible) {
  const int k = std::min(512, visible);
  std::vector<std::uint32_t> keys(visible);
  for (int i = 0; i < visible; ++i) keys[i] = topk_key(s[i]);
  auto sorted = keys;
  std::sort(sorted.begin(), sorted.end(), std::greater<>());
  const std::uint32_t kth = sorted[k - 1];
  std::vector<int> order;
  for (int i = 0; i < visible; ++i)
    if (keys[i] > kth) order.push_back(i);
  for (int i = 0; i < visible && static_cast<int>(order.size()) < k; ++i)
    if (keys[i] == kth) order.push_back(i);
  if (k <= 1) return order;
  if (k > 32) {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return keys[a] > keys[b]; });
    return order;
  }
  std::uint16_t kk[32]{};
  int vv[32]{};
  bool valid[32]{};
  for (int i = 0; i < k; ++i) {
    kk[i] = s[order[i]];
    vv[i] = order[i];
    valid[i] = true;
  }
  auto step = [&](unsigned a, unsigned b, bool dir) {
    const bool swap = (torch_gt(kk[a], kk[b]) && valid[a]) || !valid[b];
    if (swap == dir) {
      std::swap(kk[a], kk[b]);
      std::swap(vv[a], vv[b]);
      std::swap(valid[a], valid[b]);
    }
  };
  for (unsigned size = 2; size < 32; size *= 2)
    for (unsigned stride = size / 2; stride > 0; stride /= 2)
      for (unsigned t = 0; t < 16; ++t)
        step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, (t & (size / 2)) != 0);
  for (unsigned stride = 16; stride > 0; stride /= 2)
    for (unsigned t = 0; t < 16; ++t) step(2 * t - (t & (stride - 1)), 2 * t - (t & (stride - 1)) + stride, false);
  return std::vector<int>(vv, vv + k);
}

// Serving operands of the Indexer score: Hadamard + FP4 fake quant, i.e. e2m1
// values times a power-of-two scale per 32-column block.
std::vector<std::uint16_t> random_fp4_rows(Rng& rng, std::size_t rows) {
  static const float grid[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
  std::vector<std::uint16_t> v(rows * 128);
  for (std::size_t r = 0; r < rows; ++r)
    for (int b = 0; b < 4; ++b) {
      const float scale = std::ldexp(1.0F, static_cast<int>(rng.next() % 5) - 3);
      for (int i = 0; i < 32; ++i) {
        const std::uint64_t z = rng.next();
        const float x = grid[z & 7] * scale * ((z >> 3) & 1 ? -1.0F : 1.0F);
        v[r * 128 + b * 32 + i] = bf16_bits(x);
      }
    }
  return v;
}

void test_index_scores(Rng& rng, cublasHandle_t blas) {
  struct Case { int p0, m; bool fp4; };
  // visible T per row = (p + 1) / 4: covers T = 1, small T, T % 4 != 0, T % 4 == 0
  // below and above 128, and T > 512 (radix select). fp4: serving operands
  // (exact FP32 dot products, so any MMA order agrees); otherwise plain BF16
  // (the logit order then matters: report only, see the design doc).
  for (const Case cs : {Case{3, 40, true}, Case{500, 64, true}, Case{2100, 40, true}, Case{500, 64, false},
                        Case{2100, 40, false}}) {
    const int columns = (cs.p0 + cs.m) / 4;
    const auto q = cs.fp4 ? random_fp4_rows(rng, static_cast<std::size_t>(cs.m) * 64)
                          : random_bf16(rng, static_cast<std::size_t>(cs.m) * 64 * 128, 0.5);
    auto w = random_bf16(rng, static_cast<std::size_t>(cs.m) * 64, 0.02);
    auto cache = cs.fp4 ? random_fp4_rows(rng, columns) : random_bf16(rng, static_cast<std::size_t>(columns) * 128, 0.5);
    // Forced ties: a few duplicated cache rows give equal scores for every head.
    for (int c = 8; c < columns; c += 7)
      std::copy(cache.begin() + (c - 5) * 128LL, cache.begin() + (c - 4) * 128LL, cache.begin() + c * 128LL);
    Buffer dq(q.size() * 2), dw(w.size() * 2), dc(cache.size() * 2), scores(cs.m * columns * 2ULL),
        logits(64ULL * columns * 2), lists(cs.m * 640ULL * 4);
    dq.upload(q);
    dw.upload(w);
    dc.upload(cache);
    check(mirage_deepseek_v4_prefill_index_scores(dq.data, dw.data, dc.data, scores.data, columns, columns, cs.p0,
                                                  cs.m, 1, 0, nullptr), "index scores");
    const auto got = scores.download<std::uint16_t>(cs.m * static_cast<std::size_t>(columns));
    std::vector<std::uint16_t> expected(got.size(), 0xff80);
    const float alpha = 1.0F, beta = 0.0F;
    for (int r = 0; r < cs.m; ++r) {
      const int visible = (cs.p0 + r + 1) / 4;
      if (visible == 0) continue;
      // The decode call: logits [64][visible] = cache[:visible] . q_r^T, BF16 out.
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, visible, 64, 128, &alpha, dc.data, CUDA_R_16BF, 128,
                         dq.at(r * 16384ULL), CUDA_R_16BF, 128, &beta, logits.data, CUDA_R_16BF, visible,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "cublas logits");
      const auto lg = logits.download<std::uint16_t>(64ULL * visible);
      for (int c = 0; c < visible; ++c) {
        float prod[64];
        for (int h = 0; h < 64; ++h) {
          float l = bf(lg[static_cast<std::size_t>(h) * visible + c]);
          if (!std::isnan(l)) l = std::max(l, 0.0F);
          prod[h] = round_bf16(l * bf(w[r * 64LL + h]));
        }
        expected[static_cast<std::size_t>(r) * columns + c] = bf16_bits(torch_head_sum(prod, visible));
      }
    }
    const std::string tag =
        "index " + std::string(cs.fp4 ? "fp4" : "bf16") + " p0=" + std::to_string(cs.p0) + " M=" + std::to_string(cs.m);
    // With serving (FP4-grid) operands the dot products are exact, so the MMA
    // order cannot matter; with plain BF16 operands the K-order of the logits
    // is whatever the long-context decode scorer (M2) fixes: report only.
    gating = cs.fp4;
    compare(tag + ": scores == decode cuBLAS logits + torch head sum", expected, got);
    gating = true;
    check(mirage_deepseek_v4_prefill_index_topk(scores.data, columns, columns, 512, cs.p0, cs.m, lists.data, 640, 128,
                                                1000, nullptr), "topk");
    std::vector<int> want(cs.m * 640ULL, 0), have = lists.download<int>(cs.m * 640ULL);
    for (int r = 0; r < cs.m; ++r) {
      const int visible = std::min((cs.p0 + r + 1) / 4, columns);
      const auto order = visible ? torch_topk(&got[static_cast<std::size_t>(r) * columns], visible) : std::vector<int>{};
      for (int i = 0; i < 512; ++i)
        want[r * 640LL + 128 + i] = i < static_cast<int>(order.size()) ? 1000 + order[i] : -1;
      for (int i = 0; i < 128; ++i) have[r * 640LL + i] = 0;
    }
    compare(tag + ": top-k lists == torch topk", want, have);
  }
}

// Legacy p16/p256 Indexer (the eager decode the p256 Packages run): per query
// the decode's pedantic cuBLAS logits (its own count, ldc count) and the glue
// deepseek_v4_ratio4_scored_indices vs (a) the legacy scores epilogue + top
// rows on the same logits and (b) the built-in legacy scorer (BF16 MMA logits)
// + top rows, exact for serving FP4-grid operands.
void test_index_legacy(Rng& rng, cublasHandle_t blas, Glue& glue) {
  struct Case { int p0, m; bool fp4; };
  for (const Case cs : {Case{3, 60, true}, Case{100, 150, true}, Case{7, 120, false}}) {
    const int columns = (cs.p0 + cs.m) / 4;
    const auto q = cs.fp4 ? random_fp4_rows(rng, static_cast<std::size_t>(cs.m) * 64)
                          : random_bf16(rng, static_cast<std::size_t>(cs.m) * 64 * 128, 0.5);
    const auto w = random_bf16(rng, static_cast<std::size_t>(cs.m) * 64, 0.02);
    auto cache = cs.fp4 ? random_fp4_rows(rng, columns) : random_bf16(rng, static_cast<std::size_t>(columns) * 128, 0.5);
    for (int c = 8; c < columns; c += 5)  // ties
      std::copy(cache.begin() + (c - 3) * 128LL, cache.begin() + (c - 2) * 128LL, cache.begin() + c * 128LL);
    const long long stride = 64LL * columns;
    Buffer dq(q.size() * 2), dw(w.size() * 2), dws(w.size() * 2), dw2(w.size() * 2), dc(cache.size() * 2),
        logits(cs.m * stride * 2), glue_out(640 * 4), scores(cs.m * columns * 2ULL), scores2(cs.m * columns * 2ULL),
        lists(cs.m * 640ULL * 4), lists2(cs.m * 640ULL * 4);
    dq.upload(q);
    dw.upload(w);
    dws.upload(w);
    dw2.upload(w);
    dc.upload(cache);
    std::vector<int> want(cs.m * 640ULL, 0);
    const float alpha = 1.0F, beta = 0.0F;
    for (int r = 0; r < cs.m; ++r) {
      int position = cs.p0 + r, count = (position + 1) / 4;
      if (count == 0) continue;
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, count, 64, 128, &alpha, dc.data, CUDA_R_16BF, 128,
                         dq.at(r * 16384ULL), CUDA_R_16BF, 128, &beta, logits.at(r * stride * 2), CUDA_R_16BF,
                         count, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "cublas logits");
      CUdeviceptr l = logits.ptr() + r * stride * 2, wr = dw.ptr() + r * 128ULL, out = glue_out.ptr();
      launch(glue.ratio4_scored, 1, 1, 512, 0, {&l, &wr, &out, &position, &count}, "glue scored indices");
      const auto row = glue_out.download<int>(640);
      for (int j = 0; j < count; ++j) want[r * 640LL + 128 + j] = row[128 + j];
    }
    // (a) legacy epilogue + top rows on the decode's logits.
    check(mirage_deepseek_v4_prefill_index_weights(dws.data, cs.m, nullptr), "weights");
    check(mirage_deepseek_v4_prefill_index_legacy_scores(logits.data, stride, dws.data, scores.data, columns, columns,
                                                         cs.p0, cs.m, nullptr), "legacy scores");
    check(mirage_deepseek_v4_prefill_index_topk_legacy(scores.data, columns, columns, cs.p0, cs.m, lists.data, 640,
                                                       128, 128, nullptr), "legacy top rows");
    // (b) the built-in legacy scorer (MMA logits) + top rows.
    check(mirage_deepseek_v4_prefill_index_scorer_legacy(nullptr, dq.data, dw2.data, dc.data, scores2.data, columns,
                                                         columns, cs.p0, cs.m, nullptr), "legacy scorer");
    check(mirage_deepseek_v4_prefill_index_topk_legacy(scores2.data, columns, columns, cs.p0, cs.m, lists2.data, 640,
                                                       128, 128, nullptr), "legacy top rows");
    auto have = lists.download<int>(cs.m * 640ULL), have2 = lists2.download<int>(cs.m * 640ULL);
    for (int r = 0; r < cs.m; ++r) {
      const int count = (cs.p0 + r + 1) / 4;
      for (int j = 0; j < 640; ++j)
        if (j < 128 || j >= 128 + count) have[r * 640LL + j] = have2[r * 640LL + j] = 0;
    }
    const std::string tag = "index legacy " + std::string(cs.fp4 ? "fp4" : "bf16") + " p0=" +
                            std::to_string(cs.p0) + " M=" + std::to_string(cs.m);
    compare(tag + ": top rows (decode logits) == glue scored indices", want, have);
    gating = cs.fp4;
    compare(tag + ": top rows (MMA legacy scorer) == glue scored indices", want, have2);
    gating = true;
  }
}

// R-idx Indexer (the default decode of every Package since M2, indexer_score.h):
// the prefill layer's default scorer (mirage_v4_indexer_prefill_scorer, all
// queries of the chunk in one launch) and list step
// (mirage_deepseek_v4_prefill_index_lists: the decode's list kernel over the
// chunk, then the chunk key-space shift) == the decode path run per query
// (mirage_v4_indexer_scores + mirage_v4_indexer_list with one query at its
// position over the Package's `capacity` Indexer rows, as layer0_plugin.cpp
// calls them). Any operands, ties forced; c covers the bitonic (<= 32), stable
// (33..512) and radix-select (> 512) orders.
void test_index_ridx(Rng& rng) {
  struct Case { int p0, m, capacity; bool fp4; };
  for (const Case cs : {Case{0, 256, 64, false}, Case{3, 60, 64, true}, Case{100, 150, 64, false},
                        Case{500, 64, 256, false}, Case{2100, 40, 1024, false}}) {
    const int columns = (cs.p0 + cs.m) / 4;
    const auto q = cs.fp4 ? random_fp4_rows(rng, static_cast<std::size_t>(cs.m) * 64)
                          : random_bf16(rng, static_cast<std::size_t>(cs.m) * 64 * 128, 0.5);
    const auto w = random_bf16(rng, static_cast<std::size_t>(cs.m) * 64, 0.5);
    auto cache = cs.fp4 ? random_fp4_rows(rng, cs.capacity)
                        : random_bf16(rng, static_cast<std::size_t>(cs.capacity) * 128, 0.5);
    for (int c = 8; c < columns; c += 7)  // ties: equal scores for every query
      std::copy(cache.begin() + (c - 5) * 128LL, cache.begin() + (c - 4) * 128LL, cache.begin() + c * 128LL);
    Buffer dq(q.size() * 2), dw(w.size() * 2), dc(cache.size() * 2), scores(cs.m * columns * 2ULL),
        lists(cs.m * 640ULL * 4), decode_scores(cs.capacity * 2ULL), decode_list(640 * 4), decode_length(4);
    dq.upload(q);
    dw.upload(w);
    dc.upload(cache);
    check(cudaMemset(lists.data, 0xff, lists.bytes), "fill");
    check(mirage_v4_indexer_prefill_scorer(nullptr, dq.data, dw.data, dc.data, scores.data, columns, columns,
                                           cs.p0, cs.m, nullptr), "prefill scorer");
    check(mirage_deepseek_v4_prefill_index_lists(scores.data, columns, columns, cs.p0, cs.m, lists.data, 640,
                                                 128 + cs.m, 0, nullptr), "prefill lists");
    auto have_scores = scores.download<std::uint16_t>(cs.m * static_cast<std::size_t>(columns));
    const auto have_lists = lists.download<int>(cs.m * 640ULL);
    std::vector<std::uint16_t> want_scores(have_scores.size(), 0);
    std::vector<int> want(cs.m * 512ULL, -1), have(cs.m * 512ULL, -1), want_length(cs.m), formula(cs.m);
    for (int r = 0; r < cs.m; ++r) {
      const int p = cs.p0 + r, c = std::min((p + 1) / 4, cs.capacity), k = std::min(512, c);
      formula[r] = (p == 0 ? 1 : 128) + std::min(512, (p + 1) / 4);  // decode_lists' query_topk
      if (c > 0)
        check(mirage_v4_indexer_scores(dq.at(r * 16384ULL), dw.at(r * 128ULL), 1, dc.data, cs.capacity, nullptr, p,
                                       decode_scores.data, cs.capacity, 0, nullptr, nullptr),
              "decode scores");
      check(mirage_v4_indexer_list(decode_scores.data, cs.capacity, nullptr, 1, cs.capacity, nullptr, p,
                                   decode_list.data, 640, decode_length.data, 0, nullptr, nullptr),
            "decode list");
      const auto row_scores = decode_scores.download<std::uint16_t>(cs.capacity);
      const auto row_list = decode_list.download<int>(640);
      want_length[r] = decode_length.download<int>(1)[0];
      for (int t = 0; t < columns; ++t) {
        auto& h = have_scores[static_cast<std::size_t>(r) * columns + t];
        if (t < c) want_scores[static_cast<std::size_t>(r) * columns + t] = row_scores[t];
        else h = 0;  // masked (-inf) columns are not decode values
      }
      for (int j = 0; j < k; ++j) {
        want[r * 512LL + j] = row_list[128 + j] + cs.m;  // the chunk's key space
        have[r * 512LL + j] = have_lists[r * 640LL + 128 + j];
      }
    }
    const std::string tag = "index R-idx " + std::string(cs.fp4 ? "fp4" : "bf16") + " p0=" +
                            std::to_string(cs.p0) + " M=" + std::to_string(cs.m) + " rows=" +
                            std::to_string(cs.capacity);
    compare(tag + ": chunk scores == decode scorer per query", want_scores, have_scores);
    compare(tag + ": chunk top rows == decode list per query", want, have);
    compare(tag + ": list lengths == decode list length", want_length, formula);
  }
}

// ------------------------------------------------------------- 6. hc_post
void test_hc_post(Rng& rng) {
  Module glue(admission + "/hc-aot-connected/cubins/glue.cubin", "deepseek_v4_hc_post", 0);
  const int m = 11;
  const auto branch = random_bf16(rng, m * 4096ULL, 1.0);
  const auto residual = random_bf16(rng, m * 16384ULL, 1.0);
  const auto post = random_f32(rng, m * 4ULL, 1.0);
  const auto comb = random_f32(rng, m * 16ULL, 0.5);
  Buffer db(branch.size() * 2), dr(residual.size() * 2), dp(post.size() * 4), dc(comb.size() * 4),
      out(residual.size() * 2), ref(residual.size() * 2);
  db.upload(branch);
  dr.upload(residual);
  dp.upload(post);
  dc.upload(comb);
  check(mirage_deepseek_v4_prefill_hc_post(db.data, dr.data, dp.data, dc.data, out.data, m, nullptr), "hc post");
  for (int r = 0; r < m; ++r) {
    CUdeviceptr b = db.ptr() + r * 8192ULL, x = dr.ptr() + r * 32768ULL, p = dp.ptr() + r * 16ULL,
                c = dc.ptr() + r * 64ULL, o = ref.ptr() + r * 32768ULL;
    launch(glue.function, 64, 1, 256, 0, {&b, &x, &p, &c, &o}, "decode hc_post");
  }
  compare("hc_post M=11: == admitted glue per row", ref.download<std::uint16_t>(residual.size()),
          out.download<std::uint16_t>(residual.size()));
}

// ---------------------------------------------------------- 7. WO-A / WO-B
template <int Rank>
void tensor_map(CUtensorMap& map, CUtensorMapDataType type, CUdeviceptr pointer,
                std::array<cuuint64_t, Rank> dims, std::array<cuuint64_t, Rank - 1> strides,
                std::array<cuuint32_t, Rank> box, CUtensorMapSwizzle swizzle) {
  std::array<cuuint32_t, Rank> elements{};
  elements.fill(1);
  check(cuTensorMapEncodeTiled(&map, type, Rank, reinterpret_cast<void*>(pointer), dims.data(), strides.data(),
                               box.data(), elements.data(), CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        "tensor map");
}

void test_wo(Rng& rng) {
  Module quant(parity + "/woa-native/quant-aot/quant.cubin", "_fused_inv_rope_fp8_quant_per_head", 0);
  std::string woa_entry, wob_entry;
  {
    // Entries from the receipts ("entry": "...").
    auto entry = [](const std::string& path) {
      std::ifstream file(path);
      const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
      const auto key = text.find("\"entry\"");
      const auto open = text.find('"', text.find(':', key) + 1);
      return text.substr(open + 1, text.find('"', open + 1) - open - 1);
    };
    woa_entry = entry(parity + "/woa-native/aot/receipt.json");
    wob_entry = entry(parity + "/wob-native/aot/receipt.json");
  }
  Module woa(parity + "/woa-native/aot/woa.cubin", woa_entry.c_str(), 95616);
  Module wob(parity + "/wob-native/aot/wob.cubin", wob_entry.c_str(), 98816);
  Module wob_quant(parity + "/wob-native/aot/quant.cubin", "mirage_qwen_quantize_4096_m1", 0);
  const int m = 37, padded = 40, p0 = 77;
  // ---- WO-A quant: M tokens vs per token.
  const auto o = random_bf16(rng, m * 16384ULL, 1.0);
  const auto cos_sin = random_f32(rng, (p0 + m) * 64ULL, 1.0);
  std::vector<long long> pos(m);
  for (int i = 0; i < m; ++i) pos[i] = p0 + i;
  Buffer d_o(o.size() * 2), d_cs(cos_sin.size() * 4), d_pos(m * 8ULL), aq(m * 16384ULL),
      as(4ULL * 8 * padded * 4), row_aq(4 * 4096), row_as(512);
  d_o.upload(o);
  d_cs.upload(cos_sin);
  d_pos.upload(pos);
  {
    CUdeviceptr in = d_o.ptr(), ppos = d_pos.ptr(), rot = d_cs.ptr(), paq = aq.ptr(), pas = as.ptr(), null{};
    std::uint32_t tokens = m, o_token = 16384, o_head = 512, cache_pos = 64, x_group = 4096, x_token = 16384,
                  s_group = 8 * padded, s_k = padded;
    launch(quant.function, padded, 32, 128, 16, {&in, &ppos, &rot, &paq, &pas, &tokens, &o_token, &o_head, &cache_pos,
                                                 &x_group, &x_token, &s_group, &s_k, &null, &null}, "woa quant M");
  }
  std::vector<std::uint8_t> want_aq(m * 16384ULL);
  std::vector<std::int32_t> want_as(4ULL * 8 * padded, 0), have_as = as.download<std::int32_t>(4ULL * 8 * padded);
  for (int t = 0; t < m; ++t) {
    CUdeviceptr in = d_o.ptr() + t * 32768ULL, ppos = d_pos.ptr() + t * 8ULL, rot = d_cs.ptr(), paq = row_aq.ptr(),
                pas = row_as.ptr(), null{};
    std::uint32_t tokens = 1, o_token = 16384, o_head = 512, cache_pos = 64, x_group = 4096, x_token = 4096,
                  s_group = 32, s_k = 4;
    launch(quant.function, 4, 32, 128, 16, {&in, &ppos, &rot, &paq, &pas, &tokens, &o_token, &o_head, &cache_pos,
                                            &x_group, &x_token, &s_group, &s_k, &null, &null}, "woa quant row");
    const auto ra = row_aq.download<std::uint8_t>(16384);
    std::copy(ra.begin(), ra.end(), want_aq.begin() + t * 16384LL);
    const auto rs = row_as.download<std::int32_t>(128);
    for (int g = 0; g < 4; ++g)
      for (int w = 0; w < 8; ++w) want_as[g * 8LL * padded + w * padded + t] = rs[g * 32 + w * 4];
  }
  for (int g = 0; g < 4; ++g)
    for (int w = 0; w < 8; ++w)
      for (int t = m; t < padded; ++t) have_as[g * 8LL * padded + w * padded + t] = 0;
  compare("WO-A quant M=37: FP8 == per-token launches", want_aq, aq.download<std::uint8_t>(m * 16384ULL));
  compare("WO-A quant M=37: scale words == per-token launches", want_as, have_as);
  // ---- WO-A GEMM: twin vs the DeepGEMM cubin at n = M and n = 1.
  Buffer weight(4ULL * 1024 * 4096), wscale(4ULL * 8192 * 4), out(m * 8192ULL), ref_row(m * 8192ULL);
  weight.upload(random_fp8(rng, weight.bytes));
  wscale.upload(random_scales(rng, wscale.bytes));
  check(mirage_deepseek_v4_prefill_wo_gemm(weight.data, 1024LL * 4096, wscale.data, 8192, 1024, aq.data, 4096, 16384,
                                           as.data, 8LL * padded, padded, out.data, 1024, 4096, 4, 1024, m, 4096,
                                           nullptr), "woa twin");
  auto run_woa = [&](CUdeviceptr act, CUdeviceptr act_scale, int n, int n_padded, int token_stride, CUdeviceptr dst) {
    std::array<CUtensorMap, 5> maps{};
    tensor_map<3>(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, weight.ptr(), {4096, 1024, 4}, {4096, 4194304},
                  {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    tensor_map<3>(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, act, {4096, static_cast<cuuint64_t>(n), 4},
                  {static_cast<cuuint64_t>(token_stride), 4096}, {128, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    tensor_map<2>(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, wscale.ptr(), {1024, 32}, {4096}, {128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, act_scale, {static_cast<cuuint64_t>(n_padded), 32},
                  {static_cast<cuuint64_t>(n_padded) * 4}, {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<3>(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {1, 1024, 4}, {8192, 2048}, {16, 128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    CUdeviceptr c = dst, null{};
    std::uint32_t mm = 1024, nn = static_cast<std::uint32_t>(n), k = 4096, stride_m = 1, stride_n = 4096,
                  stride_batch = 1024;
    std::array<void*, 18> args{&c, &null, &null, &null, &null, &null, &null, &mm, &nn, &k, &stride_m, &stride_n,
                               &stride_batch, &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
    check(cuLaunchKernel(woa.function, 48, 1, 1, 384, 1, 1, 95616, nullptr, args.data(), nullptr), "woa cubin");
  };
  {
    // Per token: the decode layout ([group][4096], scales [32][4]).
    Buffer taq(4 * 4096), tas(512);
    for (int t = 0; t < m; ++t) {
      std::vector<std::uint8_t> a(want_aq.begin() + t * 16384LL, want_aq.begin() + (t + 1) * 16384LL);
      std::vector<std::int32_t> s(32 * 4, 0);
      for (int g = 0; g < 4; ++g)
        for (int w = 0; w < 8; ++w) s[(g * 8 + w) * 4] = want_as[g * 8LL * padded + w * padded + t];
      taq.upload(a);
      tas.upload(s);
      run_woa(taq.ptr(), tas.ptr(), 1, 4, 4096, ref_row.ptr() + t * 8192ULL);
    }
  }
  const auto woa_row = ref_row.download<std::uint16_t>(m * 4096ULL);

  compare("WO-A GEMM M=37: twin == cubin n=1 per token", woa_row, out.download<std::uint16_t>(m * 4096ULL));
  // ---- WO-B quant rows vs quant_m1 per token; GEMM twin vs wob.cubin.
  const auto lora = random_bf16(rng, m * 4096ULL, 1.0);
  Buffer dl(lora.size() * 2), bq(m * 4096ULL), bs(8ULL * padded * 4), rq(4096), rsw(128);
  dl.upload(lora);
  check(mirage_deepseek_v4_prefill_wo_quant_rows(dl.data, 4096, bq.data, 4096, bs.data, m, nullptr), "wob quant");
  std::vector<std::uint8_t> want_bq(m * 4096ULL);
  std::vector<std::int32_t> want_bs(8ULL * padded, 0), have_bs = bs.download<std::int32_t>(8ULL * padded);
  for (int t = 0; t < m; ++t) {
    CUdeviceptr in = dl.ptr() + t * 8192ULL, q = rq.ptr(), s = rsw.ptr();
    launch(wob_quant.function, 8, 1, 128, 0, {&in, &q, &s}, "wob quant row");
    const auto a = rq.download<std::uint8_t>(4096);
    std::copy(a.begin(), a.end(), want_bq.begin() + t * 4096LL);
    const auto sw = rsw.download<std::int32_t>(32);
    for (int w = 0; w < 8; ++w) want_bs[w * padded + t] = sw[w * 4];
  }
  for (int w = 0; w < 8; ++w)
    for (int t = m; t < padded; ++t) have_bs[w * padded + t] = 0;
  compare("WO-B quant M=37: FP8 == quant_m1 per token", want_bq, bq.download<std::uint8_t>(m * 4096ULL));
  compare("WO-B quant M=37: scale words == quant_m1 per token", want_bs, have_bs);
  Buffer bw(4096ULL * 4096), bsc(8ULL * 4096 * 4), bout(m * 8192ULL), brow(m * 8192ULL);
  bw.upload(random_fp8(rng, bw.bytes));
  bsc.upload(random_scales(rng, bsc.bytes));
  check(mirage_deepseek_v4_prefill_wo_gemm(bw.data, 0, bsc.data, 0, 4096, bq.data, 0, 4096, bs.data, 0, padded,
                                           bout.data, 0, 4096, 1, 4096, m, 4096, nullptr), "wob twin");
  auto run_wob = [&](CUdeviceptr act, CUdeviceptr act_scale, int n, int n_padded, CUdeviceptr dst) {
    std::array<CUtensorMap, 5> maps{};
    tensor_map<2>(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, bw.ptr(), {4096, 4096}, {4096}, {64, 128},
                  CU_TENSOR_MAP_SWIZZLE_64B);
    tensor_map<2>(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, act, {4096, static_cast<cuuint64_t>(n)}, {4096}, {64, 16},
                  CU_TENSOR_MAP_SWIZZLE_64B);
    tensor_map<2>(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, bsc.ptr(), {4096, 8}, {16384}, {128, 1},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, act_scale, {static_cast<cuuint64_t>(n_padded), 8},
                  {static_cast<cuuint64_t>(n_padded) * 4}, {16, 1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    tensor_map<2>(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dst, {4096, 4096}, {8192}, {16, 128},
                  CU_TENSOR_MAP_SWIZZLE_NONE);
    CUdeviceptr c = dst, null{};
    std::uint32_t mm = 4096, nn = static_cast<std::uint32_t>(n), k = 4096, stride_m = 1, stride_n = 4096,
                  stride_batch = 0;
    std::array<void*, 18> args{&c, &null, &null, &null, &null, &null, &null, &mm, &nn, &k, &stride_m, &stride_n,
                               &stride_batch, &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
    check(cuLaunchKernel(wob.function, 48, 1, 1, 384, 1, 1, 98816, nullptr, args.data(), nullptr), "wob cubin");
  };
  {
    Buffer tas(128);
    for (int t = 0; t < m; ++t) {
      std::vector<std::int32_t> s(32, 0);
      for (int w = 0; w < 8; ++w) s[w * 4] = want_bs[w * padded + t];
      tas.upload(s);
      run_wob(bq.ptr() + t * 4096ULL, tas.ptr(), 1, 4, brow.ptr() + t * 8192ULL);
    }
  }
  const auto wob_row = brow.download<std::uint16_t>(m * 4096ULL);

  compare("WO-B GEMM M=37: twin == cubin n=1 per token", wob_row, bout.download<std::uint16_t>(m * 4096ULL));
}

// ------------------------------------------------------------ 8. lists
void test_lists() {
  struct Case { int ratio, p0, m, legacy; };
  for (const Case cs : {Case{0, 0, 300, 0}, Case{4, 0, 300, 0}, Case{4, 1000, 70, 0}, Case{128, 0, 300, 0},
                        Case{128, 5000, 50, 0}, Case{0, 0, 250, 1}, Case{0, 100, 90, 1}, Case{4, 60, 190, 1},
                        Case{128, 3, 250, 1}}) {
    const int capacity = cs.ratio ? (cs.p0 + cs.m) / cs.ratio : 0;
    const int width = 128 + (cs.ratio == 4 ? 512 : capacity);
    Buffer lists(cs.m * static_cast<std::size_t>(width) * 4), topk(cs.m * 4ULL);
    check(cudaMemset(lists.data, 0x7f, lists.bytes), "fill");
    check(mirage_deepseek_v4_prefill_decode_lists(lists.data, width, topk.data, cs.p0, cs.m, cs.ratio, 128 + cs.m,
                                                  cs.legacy, nullptr), "lists");
    auto have = lists.download<int>(cs.m * static_cast<std::size_t>(width));
    const auto lengths = topk.download<int>(cs.m);
    std::vector<int> want(have.size()), want_len(cs.m);
    for (int q = 0; q < cs.m; ++q) {
      const int p = cs.p0 + q;
      // Window order mapped to ring slot / chunk row: official
      // get_window_topk_idxs (long-context decode) or, legacy, ring slots in
      // slot order (slot s = the latest position <= p with position % 128 == s).
      std::vector<int> window;
      if (cs.legacy)
        for (int s = 0; s < 128; ++s) window.push_back(s <= p ? s + 128 * ((p - s) / 128) : -1);
      else if (p >= 127)
        for (int i = 0; i < 128; ++i) window.push_back(p - 127 + i);
      else
        for (int i = 0; i < 128; ++i) window.push_back(i <= p ? i : -1);
      for (int i = 0; i < 128; ++i) {
        const int position = window[i];
        want[q * static_cast<std::size_t>(width) + i] =
            position < 0 ? -1 : position < cs.p0 ? position % 128 : 128 + position - cs.p0;
      }
      const int count = cs.ratio == 128 ? (p + 1) / 128 : cs.ratio == 4 ? std::min(512, (p + 1) / 4) : 0;
      want_len[q] = (p == 0 ? 1 : 128) + count;
      for (int i = 128; i < width; ++i) {
        int& slot = want[q * static_cast<std::size_t>(width) + i];
        slot = cs.ratio == 128 && i - 128 < count ? 128 + cs.m + (i - 128) : have[q * static_cast<std::size_t>(width) + i];
      }
    }
    const std::string tag = std::string("lists ") + (cs.legacy ? "legacy " : "") + "r" + std::to_string(cs.ratio) +
                            " p0=" + std::to_string(cs.p0);
    compare(tag + ": entries == decode order", want, have);
    compare(tag + ": lengths == decode topk length", want_len, lengths);
    if (cs.legacy) continue;
    // R-idx: the decode's own list kernel per query (window entries for every
    // ratio, the ratio-128 rows; ratio-4 rows come from the Indexer list), with
    // the chunk's key space mapped back to ring slots / compressed rows.
    const int rows128 = cs.ratio == 128 ? capacity : 0;
    Buffer decode_list((128 + rows128) * 4ULL), decode_length(4);
    std::vector<int> kernel(have.size(), 0), mapped(have.size(), 0), kernel_len(cs.m), mapped_len(cs.m);
    for (int q = 0; q < cs.m; ++q) {
      const int p = cs.p0 + q, count = cs.ratio == 128 ? (p + 1) / 128 : 0;
      check(mirage_deepseek_v4_lc_indices(nullptr, p, cs.ratio == 128 ? 128 : 0, rows128, decode_list.data,
                                          decode_length.data, 0, nullptr), "lc indices");
      const auto row = decode_list.download<int>(128 + count);
      kernel_len[q] = decode_length.download<int>(1)[0];
      mapped_len[q] = cs.ratio == 4 ? kernel_len[q] : lengths[q];
      for (int i = 0; i < 128 + count; ++i) {
        const int v = have[q * static_cast<std::size_t>(width) + i];
        kernel[q * static_cast<std::size_t>(width) + i] = row[i];
        mapped[q * static_cast<std::size_t>(width) + i] =
            v < 0 ? -1 : v < 128 ? v : v < 128 + cs.m ? (cs.p0 + v - 128) % 128 : v - cs.m;
      }
    }
    compare(tag + ": entries == decode kernel lc_indices", kernel, mapped);
    compare(tag + ": lengths == decode kernel lc_indices", kernel_len, mapped_len);
  }
}

// --------------------------------------------- 9. chunk == one-token chunks
struct Layer {
  int ratio, positions, capacity;
  std::vector<std::unique_ptr<Buffer>> keep;
  MirageV4PrefillAttentionV1 a{};
  void* take(Rng& rng, std::size_t bytes, int kind, double scale = 1.0) {
    keep.push_back(std::make_unique<Buffer>(bytes));
    Buffer& b = *keep.back();
    if (kind == 1) b.upload(random_bf16(rng, bytes / 2, scale));
    else if (kind == 2) b.upload(random_f32(rng, bytes / 4, scale));
    else if (kind == 3) b.upload(random_fp8(rng, bytes));
    else if (kind == 4) b.upload(random_scales(rng, bytes));
    return b.data;
  }
};

void build_layer(Layer& L, Rng& rng, int ratio, int positions, void* woa_quant) {
  L.ratio = ratio;
  L.positions = positions;
  L.capacity = ratio ? positions / ratio + 1 : 0;
  auto& a = L.a;
  const int coff = ratio == 4 ? 2 : 1;
  a.ratio = ratio;
  a.local_heads = 32;
  a.hc_attn_fn = static_cast<const float*>(L.take(rng, 24 * 16384 * 4, 2, 0.02));
  const std::vector<float> hs{0.9F, 1.1F, 0.7F};
  auto* scale = static_cast<float*>(L.take(rng, 12, 0));
  check(cudaMemcpy(scale, hs.data(), 12, cudaMemcpyHostToDevice), "scale");
  a.hc_attn_scale = scale;
  a.hc_ffn_scale = scale;
  a.hc_attn_base = static_cast<const float*>(L.take(rng, 96, 2, 0.5));
  a.hc_ffn_base = static_cast<const float*>(L.take(rng, 96, 2, 0.5));
  a.attn_norm = L.take(rng, 8192, 1);
  a.wqkv_a = L.take(rng, 1536ULL * 4096, 3);
  a.wqkv_a_scale = L.take(rng, 12 * 32, 4);
  a.q_norm = L.take(rng, 2048, 1);
  a.wq_b = L.take(rng, 16384ULL * 1024, 3);
  a.wq_b_scale = L.take(rng, 128 * 8, 4);
  a.kv_norm = L.take(rng, 1024, 1);
  a.attn_sink = static_cast<const float*>(L.take(rng, 128, 2));
  a.wo_a = L.take(rng, 4ULL * 1024 * 4096, 3);
  a.wo_a_scale = static_cast<const int*>(L.take(rng, 4ULL * 8192 * 4, 4));
  a.wo_b = L.take(rng, 4096ULL * 4096, 3);
  a.wo_b_scale = static_cast<const int*>(L.take(rng, 8ULL * 4096 * 4, 4));
  a.woa_cos_sin = static_cast<const float*>(L.take(rng, positions * 256ULL, 2));
  a.woa_quant_function = woa_quant;
  a.hc_ffn_fn = static_cast<const float*>(L.take(rng, 24 * 16384 * 4, 2, 0.02));
  a.ffn_norm = L.take(rng, 8192, 1);
  if (ratio) {
    std::vector<float> table = rope_table(rng, positions);
    auto* t = static_cast<float*>(L.take(rng, table.size() * 4, 0));
    check(cudaMemcpy(t, table.data(), table.size() * 4, cudaMemcpyHostToDevice), "table");
    a.rope_table = t;
    a.compressor_wkv = L.take(rng, coff * 512ULL * 4096 * 2, 1, 0.02);
    a.compressor_wgate = L.take(rng, coff * 512ULL * 4096 * 2, 1, 0.02);
    a.compressor_ape = static_cast<const float*>(L.take(rng, ratio * coff * 512ULL * 4, 2));
    a.compressor_norm = L.take(rng, 1024, 1);
    a.compressor_kv_state = static_cast<float*>(L.take(rng, coff * ratio * coff * 512ULL * 4, 0));
    a.compressor_score_state = static_cast<float*>(L.take(rng, coff * ratio * coff * 512ULL * 4, 2));
  }
  if (ratio == 4) {
    a.index_wkv = L.take(rng, 256ULL * 4096 * 2, 1, 0.02);
    a.index_wgate = L.take(rng, 256ULL * 4096 * 2, 1, 0.02);
    a.index_ape = static_cast<const float*>(L.take(rng, 4 * 256 * 4, 2));
    a.index_norm = L.take(rng, 256, 1);
    a.index_wq_b = L.take(rng, 8192ULL * 1024, 3);
    a.index_wq_b_scale = L.take(rng, 64 * 8, 4);
    a.index_weights_proj = L.take(rng, 64ULL * 4096 * 2, 1, 0.02);
    a.index_kv_state = static_cast<float*>(L.take(rng, 8 * 256 * 4, 0));
    a.index_score_state = static_cast<float*>(L.take(rng, 8 * 256 * 4, 2));
    a.index_cache = L.take(rng, L.capacity * 256ULL, 0);
  }
  a.kv_state = L.take(rng, (128ULL + L.capacity) * 1024, 0);
  a.compressed_capacity = L.capacity;
}

__global__ void gather_view(const __nv_bfloat16* ring, const __nv_bfloat16* chunk,
                            const __nv_bfloat16* compressed, __nv_bfloat16* view, int chunk_rows) {
  const int row = static_cast<int>(blockIdx.x);
  const __nv_bfloat16* src = row < 128 ? ring + static_cast<std::size_t>(row) * 512
                           : row < 128 + chunk_rows ? chunk + static_cast<std::size_t>(row - 128) * 512
                           : compressed + static_cast<std::size_t>(row - 128 - chunk_rows) * 512;
  reinterpret_cast<uint4*>(view + static_cast<std::size_t>(row) * 512)[threadIdx.x] =
      reinterpret_cast<const uint4*>(src)[threadIdx.x];
}
struct SparseReference {
  CUfunction function{};
  void* view{};
  int capacity{};  // compressed rows held by the layer
};
cudaError_t sparse_reference(void* opaque, const void* sink, const void* ring, const void* chunk,
                             const void* compressed, int chunk_rows, void* out, const void* q, const void* lists,
                             int width, int, const int* query_topk, int rows, cudaStream_t stream) {
  auto* ref = static_cast<SparseReference*>(opaque);
  const int n = 128 + chunk_rows + ref->capacity;
  cudaError_t status = cudaStreamSynchronize(stream);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "sparse reference: work before it failed: %s\n", cudaGetErrorString(status));
    return status;
  }
  gather_view<<<n, 64, 0, stream>>>(static_cast<const __nv_bfloat16*>(ring),
                                    static_cast<const __nv_bfloat16*>(chunk),
                                    static_cast<const __nv_bfloat16*>(compressed),
                                    static_cast<__nv_bfloat16*>(ref->view), chunk_rows);
  if ((status = cudaGetLastError()) != cudaSuccess) {
    std::fprintf(stderr, "sparse reference: gather launch: %s\n", cudaGetErrorString(status));
    return status;
  }
  std::vector<int> lengths(rows);
  if ((status = cudaMemcpy(lengths.data(), query_topk, rows * 4ULL, cudaMemcpyDeviceToHost)) != cudaSuccess) {
    std::fprintf(stderr, "sparse reference: lengths: %s\n", cudaGetErrorString(status));
    return status;
  }
  for (int r = 0; r < rows; ++r) {
    CUdeviceptr ps = reinterpret_cast<CUdeviceptr>(sink), kv = reinterpret_cast<CUdeviceptr>(ref->view),
                po = reinterpret_cast<CUdeviceptr>(out) + r * 32768ULL,
                pq = reinterpret_cast<CUdeviceptr>(q) + r * 32768ULL,
                pl = reinterpret_cast<CUdeviceptr>(lists) + static_cast<std::size_t>(r) * width * 4;
    int b = 1, m = 1, keys = n, topk = lengths[r];
    void* args[] = {&ps, &kv, &po, &pq, &pl, &b, &m, &keys, &topk};
    const CUresult launched =
        cuLaunchKernel(ref->function, 1, 1, 1, 128, 1, 1, 51696, reinterpret_cast<CUstream>(stream), args, nullptr);
    if (launched != CUDA_SUCCESS) {
      std::fprintf(stderr, "sparse reference: cubin launch failed (%d)\n", static_cast<int>(launched));
      return cudaErrorLaunchFailure;
    }
  }
  return cudaSuccess;
}

struct Snapshot {
  std::vector<std::vector<unsigned char>> parts;
};
Snapshot snapshot_state(const Layer& L) {
  Snapshot s;
  auto grab = [&](const void* p, std::size_t bytes) {
    std::vector<unsigned char> v(bytes);
    if (p) check(cudaMemcpy(v.data(), p, bytes, cudaMemcpyDeviceToHost), "grab");
    s.parts.push_back(std::move(v));
  };
  const int coff = L.ratio == 4 ? 2 : 1;
  check(cudaDeviceSynchronize(), "fence");
  grab(L.a.kv_state, (128ULL + L.capacity) * 1024);
  if (L.ratio) {
    grab(L.a.compressor_kv_state, coff * L.ratio * coff * 512ULL * 4);
    grab(L.a.compressor_score_state, coff * L.ratio * coff * 512ULL * 4);
  }
  if (L.ratio == 4) {
    grab(L.a.index_kv_state, 8 * 256 * 4);
    grab(L.a.index_score_state, 8 * 256 * 4);
    grab(L.a.index_cache, L.capacity * 256ULL);
  }
  return s;
}
void restore_state(Layer& L, const Snapshot& s) {
  const int coff = L.ratio == 4 ? 2 : 1;
  std::size_t i = 0;
  auto put = [&](void* p) {
    check(cudaMemcpy(p, s.parts[i].data(), s.parts[i].size(), cudaMemcpyHostToDevice), "put");
    ++i;
  };
  (void)coff;
  put(L.a.kv_state);
  if (L.ratio) {
    put(L.a.compressor_kv_state);
    put(L.a.compressor_score_state);
  }
  if (L.ratio == 4) {
    put(L.a.index_kv_state);
    put(L.a.index_score_state);
    put(L.a.index_cache);
  }
}

void test_chunking(Rng& rng, void* woa_quant, CUfunction sparse_cubin) {
  struct Case { int ratio, p0, m, legacy; };
  for (const Case cs : {Case{0, 0, 150, 0}, Case{4, 0, 150, 0}, Case{4, 600, 33, 0}, Case{128, 0, 260, 0},
                        Case{0, 100, 90, 1}, Case{4, 0, 200, 1}, Case{128, 60, 190, 1}}) {
    Layer L;
    build_layer(L, rng, cs.ratio, cs.p0 + cs.m + 8, woa_quant);
    L.a.legacy = cs.legacy;
    const auto hc_all = random_bf16(rng, (cs.p0 + cs.m) * 16384ULL, 1.0);
    Buffer hc(hc_all.size() * 2);
    hc.upload(hc_all);
    const std::size_t max_rows = std::max(cs.m, std::max(cs.p0, 1));
    Buffer ws(mirage_deepseek_v4_prefill_attention_workspace(cs.ratio, static_cast<int>(max_rows), L.capacity, 32));
    Buffer ffn_input(max_rows * 8192), ffn_fp8(max_rows * 4096), ffn_scale(max_rows * 32),
        residual(max_rows * 32768), post(max_rows * 16), comb(max_rows * 64);
    Buffer view((128 + max_rows + L.capacity) * 1024ULL);
    SparseReference reference{sparse_cubin, view.data, L.capacity};
    auto run = [&](int p, int rows, std::size_t out_row, bool use_reference) {
      MirageV4PrefillAttentionV1 a = L.a;
      a.rows = rows;
      a.position = p;
      a.hc_state = hc.at(static_cast<std::size_t>(p) * 32768);
      a.ffn_input = ffn_input.at(out_row * 8192);
      a.ffn_fp8 = ffn_fp8.at(out_row * 4096);
      a.ffn_scale = ffn_scale.at(out_row * 32);
      a.residual = residual.at(out_row * 32768);
      a.ffn_post = post.at<float>(out_row * 16);
      a.ffn_comb = comb.at<float>(out_row * 64);
      a.workspace = ws.data;
      a.workspace_bytes = ws.bytes;
      if (use_reference) {
        a.sparse_override = sparse_reference;
        a.sparse_opaque = &reference;
      }
      const cudaError_t status = mirage_deepseek_v4_prefill_attention(&a, nullptr);
      if (status != cudaSuccess) {
        std::fprintf(stderr, "prefill attention p=%d rows=%d reference=%d: %s (last error %s)\n", p, rows,
                     use_reference ? 1 : 0, cudaGetErrorString(status), cudaGetErrorString(cudaGetLastError()));
        throw std::runtime_error("prefill attention");
      }
    };
    struct Result {
      std::vector<std::uint16_t> input, residual;
      std::vector<std::uint8_t> fp8, scale;
      std::vector<float> post, comb;
      Snapshot state;
    };
    auto collect = [&]() {
      Result r;
      r.input = ffn_input.download<std::uint16_t>(cs.m * 4096ULL);
      r.fp8 = ffn_fp8.download<std::uint8_t>(cs.m * 4096ULL);
      r.scale = ffn_scale.download<std::uint8_t>(cs.m * 32ULL);
      r.residual = residual.download<std::uint16_t>(cs.m * 16384ULL);
      r.post = post.download<float>(cs.m * 4ULL);
      r.comb = comb.download<float>(cs.m * 16ULL);
      r.state = snapshot_state(L);
      return r;
    };
    if (cs.p0) run(0, cs.p0, 0, true);
    const auto start = snapshot_state(L);
    auto chunk = [&](bool reference_sparse) {
      restore_state(L, start);
      run(cs.p0, cs.m, 0, reference_sparse);
      return collect();
    };
    auto tokens = [&](bool reference_sparse) {
      restore_state(L, start);
      for (int i = 0; i < cs.m; ++i) run(cs.p0 + i, 1, i, reference_sparse);
      return collect();
    };
    const Result decode = tokens(true);  // one token at a time, the admitted sparse cubin
    const std::string tag = std::string("chunk ") + (cs.legacy ? "legacy " : "") + "r" + std::to_string(cs.ratio) +
                            " p0=" + std::to_string(cs.p0) + " M=" + std::to_string(cs.m) + ": ";
    auto same = [&](const std::string& what, const Result& x, const Result& y) {
      compare(tag + what + " ffn_input", x.input, y.input);
      compare(tag + what + " ffn FP8", x.fp8, y.fp8);
      compare(tag + what + " ffn scales", x.scale, y.scale);
      compare(tag + what + " residual", x.residual, y.residual);
      compare(tag + what + " ffn post", x.post, y.post);
      compare(tag + what + " ffn comb", x.comb, y.comb);
      for (std::size_t i = 0; i < x.state.parts.size(); ++i)
        compare(tag + what + " state part " + std::to_string(i), x.state.parts[i], y.state.parts[i]);
    };
    same("chunk (cubin sparse) == tokens (cubin sparse):", chunk(true), decode);
    same("chunk (twin sparse) == tokens (cubin sparse):", chunk(false), decode);
    same("tokens (twin sparse) == tokens (cubin sparse):", tokens(false), decode);
  }
}

// ------------------------------------- 10. TP2 token split == unsplit chunk
// Two emulated ranks on one GPU (two host threads, two streams, their own
// state copies, workspaces and outputs) run the chunk with the token split;
// the all-gather hook copies the other rank's blocks with NCCL-like stream
// semantics (both streams wait for both copies). Every output row and every
// state byte of each rank must equal the unsplit chunk.
struct EmulatedGather {
  std::mutex mutex;
  std::condition_variable cv;
  int arrived{};
  unsigned generation{};
  std::array<std::vector<void*>, 2> outputs;
  std::array<std::vector<std::size_t>, 2> counts;
  std::array<cudaEvent_t, 2> ready{}, copied{};
  bool broken{};
  // False when the other rank never arrives (it failed before its gather).
  bool barrier(std::unique_lock<std::mutex>& lock) {
    if (broken) return false;
    const unsigned gen = generation;
    if (++arrived == 2) {
      arrived = 0;
      ++generation;
      cv.notify_all();
      return true;
    }
    if (!cv.wait_for(lock, std::chrono::seconds(120), [&] { return generation != gen; })) {
      broken = true;
      cv.notify_all();
      return false;
    }
    return !broken;
  }
};
struct RankGather {
  EmulatedGather* shared;
  int rank;
  std::vector<cudaEvent_t> events;  // released after the run
  bool failed{};
};
bool emulated_all_gather(void* opaque, void* const* outputs, const std::size_t* counts, std::size_t count,
                         void* raw_stream) {
  auto* self = static_cast<RankGather*>(opaque);
  auto& x = *self->shared;
  const auto stream = static_cast<cudaStream_t>(raw_stream);
  const int me = self->rank, other = 1 - me;
  cudaEvent_t ready{}, copied{};
  if (cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) != cudaSuccess ||
      cudaEventCreateWithFlags(&copied, cudaEventDisableTiming) != cudaSuccess)
    return false;
  self->events.push_back(ready);
  self->events.push_back(copied);
  if (cudaEventRecord(ready, stream) != cudaSuccess) return false;
  std::unique_lock lock(x.mutex);
  x.outputs[me].assign(outputs, outputs + count);
  x.counts[me].assign(counts, counts + count);
  x.ready[me] = ready;
  if (!x.barrier(lock)) {
    self->failed = true;
    return false;
  }
  bool ok = x.outputs[other].size() == count && x.counts[other] == x.counts[me] &&
            cudaStreamWaitEvent(stream, x.ready[other], 0) == cudaSuccess;
  for (std::size_t i = 0; ok && i < count; ++i) {
    const std::size_t bytes = counts[i] * 4;
    ok = cudaMemcpyAsync(static_cast<unsigned char*>(outputs[i]) + other * bytes,
                         static_cast<const unsigned char*>(x.outputs[other][i]) + other * bytes, bytes,
                         cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
  }
  ok = ok && cudaEventRecord(copied, stream) == cudaSuccess;
  x.copied[me] = copied;
  ok = x.barrier(lock) && ok;
  ok = ok && cudaStreamWaitEvent(stream, x.copied[other], 0) == cudaSuccess;
  ok = x.barrier(lock) && ok;  // both waits issued before the next gather reuses the slots
  if (!ok) self->failed = true;
  return ok;
}

// A rank's copy of the Layer's mutable state.
struct RankState {
  std::vector<std::unique_ptr<Buffer>> keep;
  void* copy(const void* source, std::size_t bytes) {
    keep.push_back(std::make_unique<Buffer>(bytes));
    if (source) check(cudaMemcpy(keep.back()->data, source, bytes, cudaMemcpyDeviceToDevice), "state copy");
    return keep.back()->data;
  }
};

// The attention all-reduce of one emulated rank: identity (both ranks compute
// the same head-parallel partials here), so the sliced overlap path must give
// the unsplit bytes.
bool identity_all_reduce(void*, const void*, void*, std::size_t, void*) { return true; }

void test_split(Rng& rng, void* woa_quant) {
  // slice: rows per overlapped all-reduce slice (0: no reduce overlap).
  struct Case { int ratio, p0, m, legacy, min_rows, slice; };
  for (const Case cs : {Case{0, 0, 600, 0, 0, 0}, Case{4, 0, 640, 0, 0, 128}, Case{4, 1000, 700, 0, 0, 0},
                        Case{128, 100, 900, 0, 0, 256}, Case{128, 0, 1024, 0, 0, 0}, Case{4, 300, 513, 0, 0, 100},
                        Case{4, 64, 600, 1, 0, 512}, Case{128, 0, 240, 0, 64, 64}, Case{4, 0, 240, 0, 64, 0},
                        Case{4, 16, 255, 1, 64, 4}}) {
    Layer L;
    build_layer(L, rng, cs.ratio, cs.p0 + cs.m + 8, woa_quant);
    L.a.legacy = cs.legacy;
    const int m = cs.m;
    const auto hc_all = random_bf16(rng, (cs.p0 + m) * 16384ULL, 1.0);
    Buffer hc(hc_all.size() * 2);
    hc.upload(hc_all);
    const unsigned long long ws_bytes =
        mirage_deepseek_v4_prefill_attention_workspace(cs.ratio, std::max(m, std::max(cs.p0, 1)), L.capacity, 32);
    struct Outputs {
      Buffer ws, ffn_input, ffn_fp8, ffn_scale, residual, post, comb;
      explicit Outputs(unsigned long long workspace, int rows)
          : ws(workspace), ffn_input(rows * 8192ULL), ffn_fp8(rows * 4096ULL), ffn_scale(rows * 32ULL),
            residual(rows * 32768ULL), post(rows * 16ULL), comb(rows * 64ULL) {}
    };
    const auto args = [&](int p, int rows, const Outputs& o) {
      MirageV4PrefillAttentionV1 a = L.a;
      a.rows = rows;
      a.position = p;
      a.hc_state = hc.at(static_cast<std::size_t>(p) * 32768);
      a.ffn_input = o.ffn_input.data;
      a.ffn_fp8 = o.ffn_fp8.data;
      a.ffn_scale = o.ffn_scale.data;
      a.residual = o.residual.data;
      a.ffn_post = o.post.at<float>(0);
      a.ffn_comb = o.comb.at<float>(0);
      a.workspace = o.ws.data;
      a.workspace_bytes = o.ws.bytes;
      return a;
    };
    Outputs reference_out(ws_bytes, std::max(m, cs.p0));
    if (cs.p0) {
      const MirageV4PrefillAttentionV1 a = args(0, cs.p0, reference_out);
      check(mirage_deepseek_v4_prefill_attention(&a, nullptr), "prefix chunk");
    }
    const auto start = snapshot_state(L);
    {
      const MirageV4PrefillAttentionV1 a = args(cs.p0, m, reference_out);
      check(mirage_deepseek_v4_prefill_attention(&a, nullptr), "unsplit chunk");
    }
    check(cudaDeviceSynchronize(), "unsplit");
    const auto reference_state = snapshot_state(L);
    const auto reference_input = reference_out.ffn_input.download<std::uint16_t>(m * 4096ULL);
    const auto reference_fp8 = reference_out.ffn_fp8.download<std::uint8_t>(m * 4096ULL);
    const auto reference_scale = reference_out.ffn_scale.download<std::uint8_t>(m * 32ULL);
    const auto reference_residual = reference_out.residual.download<std::uint16_t>(m * 16384ULL);
    const auto reference_post = reference_out.post.download<float>(m * 4ULL);
    const auto reference_comb = reference_out.comb.download<float>(m * 16ULL);
    // Rank states: rank 0 uses the Layer's buffers, rank 1 copies of them.
    restore_state(L, start);
    const int coff = cs.ratio == 4 ? 2 : 1;
    RankState copies;
    MirageV4PrefillAttentionV1 base1 = L.a;
    base1.kv_state = copies.copy(L.a.kv_state, (128ULL + L.capacity) * 1024);
    if (cs.ratio) {
      const std::size_t state = static_cast<std::size_t>(coff) * cs.ratio * coff * 512 * 4;
      base1.compressor_kv_state = static_cast<float*>(copies.copy(L.a.compressor_kv_state, state));
      base1.compressor_score_state = static_cast<float*>(copies.copy(L.a.compressor_score_state, state));
    }
    if (cs.ratio == 4) {
      base1.index_kv_state = static_cast<float*>(copies.copy(L.a.index_kv_state, 8 * 256 * 4));
      base1.index_score_state = static_cast<float*>(copies.copy(L.a.index_score_state, 8 * 256 * 4));
      base1.index_cache = copies.copy(L.a.index_cache, L.capacity * 256ULL);
    }
    const int rows0 = mirage_deepseek_v4_prefill_split(cs.p0, m, cs.min_rows);
    if (rows0 <= 0) throw std::runtime_error("split test case does not split");
    EmulatedGather shared;
    std::array<RankGather, 2> hooks{RankGather{&shared, 0, {}, false}, RankGather{&shared, 1, {}, false}};
    std::array<std::unique_ptr<Outputs>, 2> outs{std::make_unique<Outputs>(ws_bytes, m),
                                                 std::make_unique<Outputs>(ws_bytes, m)};
    std::array<cudaError_t, 2> status{cudaSuccess, cudaSuccess};
    std::array<cudaStream_t, 2> streams{}, reduce_streams{};
    for (auto& stream : streams) check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (auto& stream : reduce_streams) check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto run_rank = [&](int rank) {
      MirageV4PrefillAttentionV1 a = args(cs.p0, m, *outs[rank]);
      if (rank == 1) {
        a.kv_state = base1.kv_state;
        a.compressor_kv_state = base1.compressor_kv_state;
        a.compressor_score_state = base1.compressor_score_state;
        a.index_kv_state = base1.index_kv_state;
        a.index_score_state = base1.index_score_state;
        a.index_cache = base1.index_cache;
      }
      a.all_gather = emulated_all_gather;
      a.gather_opaque = &hooks[rank];
      a.tp_rank = rank;
      a.split_min_rows = cs.min_rows;
      if (cs.slice) {
        a.all_reduce_bf16 = identity_all_reduce;
        a.reduce_stream = reduce_streams[rank];
        a.reduce_slice_rows = cs.slice;
      }
      status[rank] = mirage_deepseek_v4_prefill_attention(&a, streams[rank]);
      if (status[rank] == cudaSuccess) status[rank] = cudaStreamSynchronize(streams[rank]);
      if (status[rank] == cudaSuccess) status[rank] = cudaStreamSynchronize(reduce_streams[rank]);
    };
    std::thread rank1(run_rank, 1);
    run_rank(0);
    rank1.join();
    for (auto& stream : streams) cudaStreamDestroy(stream);
    for (auto& stream : reduce_streams) cudaStreamDestroy(stream);
    for (auto& hook : hooks)
      for (auto event : hook.events) cudaEventDestroy(event);
    if (status[0] != cudaSuccess || status[1] != cudaSuccess || hooks[0].failed || hooks[1].failed) {
      std::fprintf(stderr, "split run: rank0 %s rank1 %s\n", cudaGetErrorString(status[0]),
                   cudaGetErrorString(status[1]));
      throw std::runtime_error("split run failed");
    }
    const std::string tag = "split r" + std::to_string(cs.ratio) + (cs.legacy ? " legacy" : "") + " p0=" +
                            std::to_string(cs.p0) + " M=" + std::to_string(m) + " rows0=" +
                            std::to_string(rows0) + (cs.slice ? " slices=" + std::to_string(cs.slice) : "") +
                            " rank ";
    for (int rank = 0; rank < 2; ++rank) {
      const auto& o = *outs[rank];
      const std::string t = tag + std::to_string(rank) + ": ";
      compare(t + "ffn_input == unsplit", reference_input, o.ffn_input.download<std::uint16_t>(m * 4096ULL));
      compare(t + "ffn FP8 == unsplit", reference_fp8, o.ffn_fp8.download<std::uint8_t>(m * 4096ULL));
      compare(t + "ffn scales == unsplit", reference_scale, o.ffn_scale.download<std::uint8_t>(m * 32ULL));
      compare(t + "residual == unsplit", reference_residual, o.residual.download<std::uint16_t>(m * 16384ULL));
      compare(t + "ffn post == unsplit", reference_post, o.post.download<float>(m * 4ULL));
      compare(t + "ffn comb == unsplit", reference_comb, o.comb.download<float>(m * 16ULL));
      Layer view;  // the rank's state through the Layer snapshot helper
      view.ratio = L.ratio;
      view.capacity = L.capacity;
      view.a = L.a;
      if (rank == 1) {
        view.a.kv_state = base1.kv_state;
        view.a.compressor_kv_state = base1.compressor_kv_state;
        view.a.compressor_score_state = base1.compressor_score_state;
        view.a.index_kv_state = base1.index_kv_state;
        view.a.index_score_state = base1.index_score_state;
        view.a.index_cache = base1.index_cache;
      }
      const auto state = snapshot_state(view);
      for (std::size_t i = 0; i < state.parts.size(); ++i)
        compare(t + "state part " + std::to_string(i) + " == unsplit", reference_state.parts[i], state.parts[i]);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string reports, only;
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--reports" && i + 1 < argc) reports = argv[++i];
    else if (arg == "--bench") bench = true;
    else if (arg == "--only" && i + 1 < argc) only = argv[++i];
  }
  if (reports.empty()) {
    std::fprintf(stderr, "usage: %s --reports DIR [--bench]\n", argv[0]);
    return 2;
  }
  admission = reports + "/deepseek-v4-flash-mirage-admission-20260925";
  parity = reports + "/deepseek-v4-0731-vllm-parity-20260927";
  v41 = reports + "/deepseek-v41-flash-admission-20260919";
  try {
    check(cuInit(0), "cuInit");
    check(cudaFree(nullptr), "context");
    check(mirage_deepseek_v4_prefill_fp8_gemm_prepare(), "prepare fp8");
    check(mirage_deepseek_v4_prefill_wo_prepare(), "prepare wo");
    check(mirage_deepseek_v4_prefill_sparse_attention_prepare(), "prepare sparse");
    cublasHandle_t blas{};
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "pedantic");
    Rng rng{20260929};
    Glue glue;
    Module woa_quant(parity + "/woa-native/quant-aot/quant.cubin", "_fused_inv_rope_fp8_quant_per_head", 0);
    Module sparse_cubin(parity + "/sparse-tp2/aot/cubins/sparse_tp2.cubin", "sparse_attn_kernel__kernel", 51696);
    if (only.empty() || only == "fp8_gemm") test_fp8_gemm(rng, bench);
    if (only.empty() || only == "hc") test_hc(rng);
    if (only.empty() || only == "norms") test_norms(rng);
    if (only.empty() || only == "gemvx") test_gemvx(rng, blas);
    if (only.empty() || only == "compressor") test_compressor(rng, glue);
    if (only.empty() || only == "index_query") test_index_query(rng, glue);
    if (only.empty() || only == "index_scores") test_index_scores(rng, blas);
    if (only.empty() || only == "index_legacy") test_index_legacy(rng, blas, glue);
    if (only.empty() || only == "index_ridx") test_index_ridx(rng);
    if (only.empty() || only == "hc_post") test_hc_post(rng);
    if (only.empty() || only == "wo") test_wo(rng);
    if (only.empty() || only == "lists") test_lists();
    if (only.empty() || only == "chunking") test_chunking(rng, woa_quant.function, sparse_cubin.function);
    if (only.empty() || only == "split") test_split(rng, woa_quant.function);
    cublasDestroy(blas);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAILED: %s\n", error.what());
    return 1;
  }
  std::size_t failed = 0, gated = 0;
  for (const auto& t : tallies)
    if (t.gate) {
      ++gated;
      failed += t.mismatched ? 1 : 0;
    }
  std::printf("%s: %zu/%zu gated comparisons exact\n", failed ? "FAIL" : "PASS", gated - failed, gated);
  return failed ? 1 : 0;
}

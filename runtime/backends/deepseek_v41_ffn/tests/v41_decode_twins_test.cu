// Zero-tolerance gate of cuda/decode_twins_v41.cu against what it replaces in
// the V4.1 decode:
//   1. act_quant: the admitted act_quant_kernel cubins quant_hidden (5,120),
//      quant_q_lora (1,280), quant_o_lora (4,096), quant_swiglu (2,304) and the
//      in-place quant_kv_inplace (512), launched exactly as the Plugin's
//      launch_quant (grid ((rows + 31) / 32, columns / 32), 128 threads, 2 KiB);
//      E4M3 bytes, UE8M0 scale bytes and (in place) the BF16 rows byte for byte.
//      Rows 1, 2, 6, 16, 33. Data: Gaussian at several scales, every BF16 code
//      (+-0, subnormals, the largest finite values, +-Inf, NaNs), all-zero and
//      all-negative-zero blocks, blocks below the 1e-4 floor, single outliers.
//   2. mHC dot: cublasGemmEx(T, N, 24, 1, 20480, FP32, COMPUTE_32F_PEDANTIC)
//      with the Plugin's handle settings (pedantic math, no atomics, 4 MiB
//      workspace) against mirage_v41_mhc_dot, output bytes equal, three launches
//      per case through the same counter (which must end at zero). Data:
//      Gaussian, exact widenings of BF16 activations, zeros and negative zeros,
//      wide magnitude ranges, NaN / Inf entries.
// Both run with programmatic dependent launches unless MIRAGE_V41_PDL=0.
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/attention_profile.hpp"

#include "deepseek_v41_ffn_quant_hidden.hpp"
#include "deepseek_v41_ffn_quant_kv_inplace.hpp"
#include "deepseek_v41_ffn_quant_o_lora.hpp"
#include "deepseek_v41_ffn_quant_q_lora.hpp"
#include "deepseek_v41_ffn_quant_swiglu.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace e = mirage::backends::deepseek_v41_ffn::embedded;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(std::string(what) + ": driver error " +
                                                       std::to_string(static_cast<int>(status)));
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cuBLAS error " + std::to_string(static_cast<int>(status)));
}

template <class T>
struct Device {
  T* p{};
  std::size_t n{};
  explicit Device(std::size_t count) : n(count) { check(cudaMalloc(&p, count * sizeof(T) + 256), "cudaMalloc"); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void put(const std::vector<T>& host) { check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "put"); }
  std::vector<T> get() const {
    std::vector<T> host(n);
    check(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return host;
  }
};

std::uint16_t bf16(float value) {  // round to nearest even (finite inputs)
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// ---- act_quant ----------------------------------------------------------------
struct Quant {
  const char* name;
  const unsigned char* image;
  int columns;
  bool inplace;
};

// One data set of rows x columns BF16 codes for case `kind`.
std::vector<std::uint16_t> quant_data(int kind, int rows, int columns, std::mt19937& rng) {
  std::vector<std::uint16_t> x(static_cast<std::size_t>(rows) * columns);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const float scales[] = {1e-3F, 1.0F, 30.0F, 1000.0F, 1e-6F};
  if (kind < 5) {
    for (auto& v : x) v = bf16(normal(rng) * scales[kind]);
  } else if (kind == 5) {  // every BF16 code, rotated by a random offset
    const std::uint32_t offset = rng();
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = static_cast<std::uint16_t>(offset + i);
  } else {  // block patterns: zero, -0, floor, single outlier, Inf / NaN
    for (std::size_t block = 0; block < x.size() / 32; ++block) {
      const int pattern = static_cast<int>(rng() % 6);
      for (int i = 0; i < 32; ++i) {
        float v = normal(rng);
        std::uint16_t code = bf16(v);
        switch (pattern) {
          case 0: code = 0x0000; break;
          case 1: code = 0x8000; break;
          case 2: code = bf16(v * 1e-7F); break;
          case 3: code = i == 7 ? bf16(v * 1e4F) : bf16(v * 1e-2F); break;
          case 4: code = i == 3 ? 0x7f80 : (i == 9 ? 0xff80 : bf16(v)); break;
          default: code = i == 5 ? static_cast<std::uint16_t>(0x7fc0 | (rng() & 0x3f)) : bf16(v); break;
        }
        x[block * 32 + i] = code;
      }
    }
  }
  return x;
}

int quant_case(const Quant& q, CUfunction aot, int rows, int kind, std::mt19937& rng, cudaStream_t stream) {
  const int columns = q.columns, groups = columns / 32;
  const auto x = quant_data(kind, rows, columns, rng);
  const std::size_t n = x.size(), scales = static_cast<std::size_t>(rows) * groups;
  Device<std::uint16_t> xa(n), xb(n);
  Device<std::uint8_t> ya(n), yb(n), sa(scales), sb(scales);
  xa.put(x);
  xb.put(x);
  check(cudaMemset(ya.p, 0xa5, n), "m");
  check(cudaMemset(yb.p, 0xa5, n), "m");
  check(cudaMemset(sa.p, 0x5a, scales), "m");
  check(cudaMemset(sb.p, 0x5a, scales), "m");
  // Uploads and fills run on the legacy stream; finish them before the
  // kernels on `stream` (a pageable cudaMemcpy may return before its DMA lands).
  check(cudaDeviceSynchronize(), "setup");
  // Admitted cubin, as the Plugin's launch_quant: (scale, input, output, rows).
  CUdeviceptr scale_a = reinterpret_cast<CUdeviceptr>(sa.p);
  CUdeviceptr input_a = reinterpret_cast<CUdeviceptr>(xa.p);
  CUdeviceptr output_a = q.inplace ? input_a : reinterpret_cast<CUdeviceptr>(ya.p);
  int r = rows;
  void* arguments[] = {&scale_a, &input_a, &output_a, &r};
  check(cuLaunchKernel(aot, (rows + 31) / 32, groups, 1, 128, 1, 1, 2048,
                       reinterpret_cast<CUstream>(stream), arguments, nullptr),
        "admitted act_quant");
  if (q.inplace)
    check(mirage_v41_act_quant_inplace(xb.p, sb.p, rows, columns, stream), "twin in place");
  else
    check(mirage_v41_act_quant(xb.p, yb.p, sb.p, rows, columns, stream), "twin");
  check(cudaStreamSynchronize(stream), "sync");
  int bad = 0;
  if (sa.get() != sb.get()) ++bad;
  if (q.inplace ? xa.get() != xb.get() : ya.get() != yb.get()) ++bad;
  if (bad) {
    const auto s0 = sa.get(), s1 = sb.get();
    const auto o0 = q.inplace ? std::vector<std::uint8_t>() : ya.get();
    const auto o1 = q.inplace ? std::vector<std::uint8_t>() : yb.get();
    for (std::size_t i = 0; i < s0.size(); ++i)
      if (s0[i] != s1[i]) {
        std::printf("    first scale mismatch at block %zu: admitted 0x%02x twin 0x%02x\n", i, s0[i], s1[i]);
        break;
      }
    for (std::size_t i = 0; i < o0.size(); ++i)
      if (o0[i] != o1[i]) {
        std::printf("    first value mismatch at %zu (x=0x%04x): admitted 0x%02x twin 0x%02x\n", i, x[i], o0[i], o1[i]);
        break;
      }
  }
  return bad;
}

// Catch a missing/incorrect profile branch, group extent, or quantization order.
// N=512 is baked into the admitted cubin: M=32*logical_rows covers exactly
// logical_rows*16384 BF16 values, with no extra physical rows or padding.
int attention_profile_cases(CUfunction official, std::mt19937& rng, cudaStream_t stream) {
  using mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
  constexpr auto september = static_cast<std::uint32_t>(V41AttentionProfile::september_v1);
  constexpr auto flash = static_cast<std::uint32_t>(V41AttentionProfile::flash_1017_v1);
  int bad = 0;
  for (int rows : {1, 2, 4, 8, 16, 33}) {
    const std::size_t n = static_cast<std::size_t>(rows) * 16384;
    Device<std::uint16_t> reference(n + 128), actual(n + 128), old(n + 128);
    Device<std::uint8_t> rs(rows * 512), scratch(rows * 4096 + 256);
    for (int kind = 0; kind < 6; ++kind) {
      auto input = quant_data(kind < 5 ? kind : 0, rows, 16384, rng);
      if (kind == 5) {
        // Separate blocks preserve zero signs and exercise the floor and
        // finite BF16 extremes. 446/448/450 straddle the scale exponent
        // boundary; amax=448 fixes s=1 for the E4M3 halfway cases.
        for (std::size_t block = 0; block < n / 32; ++block) {
          for (int j = 0; j < 32; ++j) {
            std::uint16_t code{};
            switch (block % 6) {
              case 0: code = 0; break;
              case 1: code = 0x8000; break;
              case 2: code = j % 2 ? 1 : bf16(-1e-7F); break;
              case 3: code = j % 2 ? 0x7f7f : 0xff7f; break;
              case 4: code = bf16(j == 31 ? (block / 6 % 3 == 0 ? 446.0F :
                                  block / 6 % 3 == 1 ? 448.0F : 450.0F) :
                                  (j % 2 ? -1.0F : 0.99609375F)); break;
              default: code = bf16(j == 31 ? 448.0F : (j % 2 ? -1.0625F : 1.1875F)); break;
            }
            input[block * 32 + j] = code;
          }
        }
      }
      input.resize(n + 128, 0x5a5a);
      reference.put(input); actual.put(input); old.put(input);
      std::vector<std::uint8_t> untouched(scratch.n, 0xa5);
      scratch.put(untouched);
      check(cudaDeviceSynchronize(), "profile setup");
      CUdeviceptr scale = reinterpret_cast<CUdeviceptr>(rs.p);
      CUdeviceptr values = reinterpret_cast<CUdeviceptr>(reference.p);
      int physical_rows = rows * 32;
      void* arguments[] = {&scale, &values, &values, &physical_rows};
      check(cuLaunchKernel(official, rows, 16, 1, 128, 1, 1, 2048,
                           reinterpret_cast<CUstream>(stream), arguments, nullptr), "official attention Q/DQ");
      check(mirage_v41_attention_input_quant(old.p, scratch.p, rows, september, stream), "September no-op");
      check(cudaStreamSynchronize(stream), "September sync");
      if (old.get() != input || scratch.get() != untouched) ++bad;
      check(mirage_v41_attention_input_quant(actual.p, scratch.p, rows, flash, stream), "1017 attention Q/DQ");
      check(cudaStreamSynchronize(stream), "profile sync");
      if (actual.get() != reference.get()) ++bad;  // includes the trailing guard
      const auto scales = scratch.get();
      const auto expected_scales = rs.get();
      if (!std::equal(expected_scales.begin(), expected_scales.end(), scales.begin())) ++bad;
      if (!std::all_of(scales.begin() + rows * 512, scales.end(), [](auto x) { return x == 0xa5; })) ++bad;

      // Every rejected call must leave both writable regions untouched.
      const auto before = actual.get();
      auto reject = [&](void* x, void* tmp, int m, std::uint32_t profile) {
        if (mirage_v41_attention_input_quant(x, tmp, m, profile, stream) != cudaErrorInvalidValue) ++bad;
      };
      reject(actual.p, scratch.p, rows, 2);
      reject(actual.p, scratch.p, rows, UINT32_MAX);
      for (auto profile : {september, flash}) {
        reject(actual.p, scratch.p, 0, profile);
        reject(actual.p, scratch.p, -1, profile);
        reject(actual.p, scratch.p, 65537, profile);
      }
      reject(nullptr, scratch.p, rows, flash);
      reject(actual.p, nullptr, rows, flash);
      reject(reinterpret_cast<unsigned char*>(actual.p) + 2, scratch.p, rows, flash);
      check(mirage_v41_attention_input_quant(nullptr, nullptr, rows, september, stream), "no-op needs no pointers");
      check(mirage_v41_attention_input_quant(nullptr, nullptr, 65536, september, stream), "maximum no-op rows");
      check(cudaStreamSynchronize(stream), "validation sync");
      if (actual.get() != before || scratch.get() != scales) ++bad;
    }
  }
  std::printf("attention profiles (N512 oracle, complete BF16 bytes + scratch guards): %s\n", bad ? "MISMATCH" : "bit-identical");
  return bad;
}

// ---- mHC dot ------------------------------------------------------------------
int mhc_case(cublasHandle_t blas, int kind, std::mt19937& rng, cudaStream_t stream, float* fn_d, float* flat_d,
             float* out_a, float* out_b, float* partial, unsigned* counter) {
  constexpr int K = 20480;
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> fn(24 * static_cast<std::size_t>(K)), flat(K);
  for (auto& v : fn) v = normal(rng) * (kind == 3 ? 1e-20F : 0.02F);
  for (int i = 0; i < K; ++i) {
    float v = normal(rng);
    if (kind == 1 || kind == 4) {  // exact widenings of BF16 activations
      const std::uint32_t bits = static_cast<std::uint32_t>(bf16(v * 3.0F)) << 16;
      std::memcpy(&v, &bits, 4);
    }
    if (kind == 2) v = (i % 7 == 0) ? 0.0F : (i % 11 == 0 ? -0.0F : v);
    if (kind == 3) v = v * std::ldexp(1.0F, static_cast<int>(rng() % 120) - 60);
    if (kind == 4 && i == 1234) v = (rng() & 1) ? INFINITY : NAN;
    flat[i] = v;
  }
  if (kind == 2)
    for (std::size_t i = 0; i < fn.size(); i += 13) fn[i] = (i % 2) ? 0.0F : -0.0F;
  check(cudaMemcpy(fn_d, fn.data(), fn.size() * 4, cudaMemcpyHostToDevice), "fn");
  check(cudaMemcpy(flat_d, flat.data(), flat.size() * 4, cudaMemcpyHostToDevice), "flat");
  check(cudaDeviceSynchronize(), "setup");
  const float alpha = 1.0F, beta = 0.0F;
  check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, 24, 1, K, &alpha, fn_d, CUDA_R_32F, K, flat_d,
                     CUDA_R_32F, K, &beta, out_a, CUDA_R_32F, 24, CUBLAS_COMPUTE_32F_PEDANTIC,
                     CUBLAS_GEMM_DEFAULT),
        "cublasGemmEx");
  int bad = 0;
  for (int repeat = 0; repeat < 3; ++repeat) {
    check(cudaMemsetAsync(out_b, 0xff, 24 * 4, stream), "m");
    check(mirage_v41_mhc_dot(fn_d, flat_d, partial, out_b, counter, stream), "twin mhc");
    check(cudaStreamSynchronize(stream), "sync");
    std::array<float, 24> a{}, b{};
    unsigned left = 1;
    check(cudaMemcpy(a.data(), out_a, 96, cudaMemcpyDeviceToHost), "a");
    check(cudaMemcpy(b.data(), out_b, 96, cudaMemcpyDeviceToHost), "b");
    check(cudaMemcpy(&left, counter, 4, cudaMemcpyDeviceToHost), "counter");
    if (std::memcmp(a.data(), b.data(), 96) != 0 || left != 0) {
      ++bad;
      for (int j = 0; j < 24; ++j) {
        std::uint32_t x, y;
        std::memcpy(&x, &a[j], 4);
        std::memcpy(&y, &b[j], 4);
        if (x != y) {
          std::printf("    mixes[%d]: cuBLAS 0x%08x twin 0x%08x\n", j, x, y);
          break;
        }
      }
      if (left != 0) std::printf("    counter left at %u\n", left);
    }
  }
  return bad;
}

}  // namespace

int main() {
  try {
    check(cudaFree(nullptr), "context");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::mt19937 rng(20261001);
    const Quant quants[] = {{"quant_hidden", e::quant_hidden_cubin, 5120, false},
                            {"quant_q_lora", e::quant_q_lora_cubin, 1280, false},
                            {"quant_o_lora", e::quant_o_lora_cubin, 4096, false},
                            {"quant_swiglu", e::quant_swiglu_cubin, 2304, false},
                            {"quant_kv_inplace", e::quant_kv_inplace_cubin, 512, true}};
    int failures = 0, cases = 0;
    for (const auto& q : quants) {
      CUmodule module{};
      CUfunction aot{};
      check(cuModuleLoadData(&module, q.image), q.name);
      check(cuModuleGetFunction(&aot, module, "act_quant_kernel__kernel"), q.name);
      check(cuFuncSetAttribute(aot, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2048), "smem");
      int bad = 0;
      for (const int rows : {1, 2, 6, 16, 33})
        for (int kind = 0; kind < 7; ++kind) {
          const int repeats = kind == 5 ? (65536 / (rows * q.columns) + 1) : 2;
          for (int r = 0; r < repeats; ++r) {
            ++cases;
            bad += quant_case(q, aot, rows, kind, rng, stream);
          }
        }
      std::printf("act_quant %-16s (%4d columns%s): %s\n", q.name, q.columns, q.inplace ? ", in place" : "",
                  bad ? "MISMATCH" : "bit-identical");
      failures += bad;
      if (q.inplace) {
        failures += attention_profile_cases(aot, rng, stream);
        cases += 36;
      }
      cuModuleUnload(module);
    }
    cublasHandle_t blas{};
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "math mode");
    check(cublasSetAtomicsMode(blas, CUBLAS_ATOMICS_NOT_ALLOWED), "atomics");
    void* workspace{};
    check(cudaMalloc(&workspace, 4U << 20), "workspace");
    check(cublasSetStream(blas, stream), "set stream");
    check(cublasSetWorkspace(blas, workspace, 4U << 20), "set workspace");
    Device<float> fn(24 * 20480), flat(20480), out_a(24), out_b(24), partial(24 * 18);
    Device<unsigned> counter(1);
    check(cudaMemset(counter.p, 0, 4), "counter");
    int mhc_bad = 0;
    for (int kind = 0; kind < 5; ++kind)
      for (int r = 0; r < 4; ++r) {
        ++cases;
        mhc_bad += mhc_case(blas, kind, rng, stream, fn.p, flat.p, out_a.p, out_b.p, partial.p, counter.p);
      }
    std::printf("mHC dot (24 x 20480, cuBLAS PEDANTIC): %s\n", mhc_bad ? "MISMATCH" : "bit-identical");
    failures += mhc_bad;
    cublasDestroy(blas);
    cudaFree(workspace);
    std::printf("decode twins: %d cases, %d failing\n", cases, failures);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "v41_decode_twins_test: %s\n", error.what());
    return 1;
  }
}

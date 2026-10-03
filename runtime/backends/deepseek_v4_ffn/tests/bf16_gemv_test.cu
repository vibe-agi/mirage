// Bit-exact gate for mirage_deepseek_v4_bf16_gemv_fp32 and its grouped form
// (src/bf16_gemv.cu) against the cuBLAS call they replace: cublasGemmEx(T, N,
// m, 1, k, 1, A bf16, x bf16, 0, y fp32, CUBLAS_COMPUTE_32F_PEDANTIC) on a
// pedantic-math handle with a user workspace, exactly as the V4 LM head and
// compressor issue it. Shapes cover every thread width cuBLAS picks (Tx = 16:
// m = 512, 1024, 64640, 129280; Tx = 32: m = 256, 4096) and the two compressor
// groups (ratio4: 1024, 1024, 256, 256; ratio128: 512, 512); data covers
// ordinary, outlier-heavy, cancellation-heavy and subnormal/signed-zero rows.
// --bench adds interleaved LM-head and L2-cold compressor-group timings.
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_bf16_gemv_fp32(
    const void*, int, const void*, void*, int, int, int, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_bf16_gemv_fp32_group(
    const void*, int, const void* const*, void* const*, const int*, const int*, int,
    cudaStream_t);

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(status));
}

struct Buffer {
  void* data{};
  explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes), "cudaMalloc"); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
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
};

std::uint16_t bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// kind 0 uniform, 1 heavy outliers, 2 exact cancellation pairs, 3 tiny/signed zeros.
std::uint16_t sample(Rng& rng, int kind, std::size_t index) {
  switch (kind) {
    case 1: {
      const double v = rng.uniform() * 2.0 - 1.0;
      return bf16(static_cast<float>(rng.next() % 97 == 0 ? v * 900.0 : v * 0.05));
    }
    case 2: {
      const auto base = static_cast<float>(std::ldexp(rng.uniform() + 0.5, static_cast<int>(rng.next() % 30) - 15));
      return bf16(index % 2 ? -base : base);
    }
    case 3: {
      if (rng.next() % 3 == 0) return static_cast<std::uint16_t>(rng.next() % 2 ? 0x8000 : 0x0000);
      return static_cast<std::uint16_t>((rng.next() % 0x7f) | (rng.next() % 2 ? 0x8000 : 0));
    }
    default:
      return bf16(static_cast<float>(rng.uniform() * 2.0 - 1.0));
  }
}

}  // namespace

int main(int argc, char** argv) try {
  bool bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench = true;
    else throw std::runtime_error("usage: bf16_gemv_test [--bench]");
  }
  constexpr int k = 4096;
  const std::array<std::pair<int, int>, 6> shapes{{{64640, 16}, {129280, 16}, {1024, 16},
                                                    {512, 16}, {256, 32}, {4096, 32}}};
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cublasHandle_t blas{};
  check(cublasCreate(&blas), "cublasCreate");
  check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "math mode");
  check(cublasSetStream(blas, stream), "set stream");
  Buffer workspace(4 << 20);
  check(cublasSetWorkspace(blas, workspace.data, 4 << 20), "workspace");
  const int max_m = 129280;
  Buffer a(static_cast<std::size_t>(max_m) * k * 2), x(k * 2), ref(max_m * 4), got(max_m * 4);
  Rng rng{0x5eedb16fULL};
  bool ok = true;
  for (const auto& [m, tx] : shapes) {
    for (int kind = 0; kind < 4; ++kind) {
      std::vector<std::uint16_t> host_a(static_cast<std::size_t>(m) * k), host_x(k);
      for (std::size_t i = 0; i < host_a.size(); ++i) host_a[i] = sample(rng, kind, i);
      for (std::size_t i = 0; i < host_x.size(); ++i)
        host_x[i] = kind == 2 ? bf16(1.0F) : sample(rng, kind == 3 ? 3 : 0, i);
      check(cudaMemcpy(a.data, host_a.data(), host_a.size() * 2, cudaMemcpyHostToDevice), "a");
      check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "x");
      check(cudaDeviceSynchronize(), "upload");
      constexpr float alpha = 1.0F, beta = 0.0F;
      check(cudaMemsetAsync(ref.data, 0xa5, static_cast<std::size_t>(m) * 4, stream), "memset");
      check(cudaMemsetAsync(got.data, 0x5a, static_cast<std::size_t>(m) * 4, stream), "memset");
      check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, 1, k, &alpha, a.data, CUDA_R_16BF, k,
                         x.data, CUDA_R_16BF, k, &beta, ref.data, CUDA_R_32F, m,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx");
      check(mirage_deepseek_v4_bf16_gemv_fp32(a.data, k, x.data, got.data, m, k, tx, stream),
            "twin");
      check(cudaStreamSynchronize(stream), "case");
      std::vector<std::uint32_t> expected(m), actual(m);
      check(cudaMemcpy(expected.data(), ref.data, expected.size() * 4, cudaMemcpyDeviceToHost), "ref");
      check(cudaMemcpy(actual.data(), got.data, actual.size() * 4, cudaMemcpyDeviceToHost), "got");
      std::size_t bad = 0;
      for (int i = 0; i < m; ++i) bad += expected[i] != actual[i];
      std::printf("bf16_gemv m=%-6d Tx=%d data=%d rows=%d mismatched=%zu\n", m, tx, kind, m, bad);
      ok = ok && bad == 0;
    }
  }
  // Compressor groups: one grouped launch against one cuBLAS call per GEMV.
  const auto cublas_gemv = [&](const void* weight, void* output, int m) {
    constexpr float alpha = 1.0F, beta = 0.0F;
    check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, 1, k, &alpha, weight, CUDA_R_16BF, k,
                       x.data, CUDA_R_16BF, k, &beta, output, CUDA_R_32F, m,
                       CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
          "cublasGemmEx");
  };
  struct Group {
    const char* name;
    std::vector<std::pair<int, int>> members;  // (m, Tx)
  };
  const std::array<Group, 2> groups{{{"ratio4", {{1024, 16}, {1024, 16}, {256, 32}, {256, 32}}},
                                     {"ratio128", {{512, 16}, {512, 16}}}}};
  for (const auto& group : groups) {
    for (int kind = 0; kind < 4; ++kind) {
      std::vector<const void*> weights;
      std::vector<void*> expected_out, actual_out;
      std::vector<int> ms, txs;
      std::size_t offset = 0, total = 0;
      for (const auto& [m, tx] : group.members) total += m;
      std::vector<std::uint16_t> host_a(total * k), host_x(k);
      for (std::size_t i = 0; i < host_a.size(); ++i) host_a[i] = sample(rng, kind, i);
      for (std::size_t i = 0; i < host_x.size(); ++i)
        host_x[i] = kind == 2 ? bf16(1.0F) : sample(rng, kind == 3 ? 3 : 0, i);
      check(cudaMemcpy(a.data, host_a.data(), host_a.size() * 2, cudaMemcpyHostToDevice), "a");
      check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "x");
      check(cudaMemsetAsync(ref.data, 0xa5, total * 4, stream), "memset");
      check(cudaMemsetAsync(got.data, 0x5a, total * 4, stream), "memset");
      for (const auto& [m, tx] : group.members) {
        weights.push_back(static_cast<const std::uint16_t*>(a.data) + offset * k);
        expected_out.push_back(static_cast<float*>(ref.data) + offset);
        actual_out.push_back(static_cast<float*>(got.data) + offset);
        ms.push_back(m);
        txs.push_back(tx);
        offset += m;
      }
      for (std::size_t g = 0; g < ms.size(); ++g) cublas_gemv(weights[g], expected_out[g], ms[g]);
      check(mirage_deepseek_v4_bf16_gemv_fp32_group(x.data, k, weights.data(), actual_out.data(),
                                                    ms.data(), txs.data(),
                                                    static_cast<int>(ms.size()), stream),
            "group");
      check(cudaStreamSynchronize(stream), "group case");
      std::vector<std::uint32_t> expected(total), actual(total);
      check(cudaMemcpy(expected.data(), ref.data, total * 4, cudaMemcpyDeviceToHost), "ref");
      check(cudaMemcpy(actual.data(), got.data, total * 4, cudaMemcpyDeviceToHost), "got");
      std::size_t bad = 0;
      for (std::size_t i = 0; i < total; ++i) bad += expected[i] != actual[i];
      std::printf("bf16_gemv group=%-8s data=%d rows=%zu mismatched=%zu\n", group.name, kind,
                  total, bad);
      ok = ok && bad == 0;
    }
  }
  if (bench) {
    // Compressor groups, L2-cold: rotate over copies spanning > 100 MB of weights.
    for (const auto& group : groups) {
      std::size_t total = 0;
      for (const auto& [m, tx] : group.members) total += m;
      const int copies = static_cast<int>(std::min<std::size_t>(
          8, static_cast<std::size_t>(max_m) / total));
      std::vector<double> cublas_us, twin_us;
      int copy = 0;
      const auto time_one = [&](bool twin) {
        check(cudaStreamSynchronize(stream), "sync");
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i, copy = (copy + 1) % copies) {
          std::vector<const void*> weights;
          std::vector<void*> outputs;
          std::vector<int> ms, txs;
          std::size_t offset = static_cast<std::size_t>(copy) * total;
          for (const auto& [m, tx] : group.members) {
            weights.push_back(static_cast<const std::uint16_t*>(a.data) + offset * k);
            outputs.push_back(static_cast<float*>(twin ? got.data : ref.data) + (offset % 65536));
            ms.push_back(m);
            txs.push_back(tx);
            offset += m;
          }
          if (twin)
            check(mirage_deepseek_v4_bf16_gemv_fp32_group(x.data, k, weights.data(),
                                                          outputs.data(), ms.data(), txs.data(),
                                                          static_cast<int>(ms.size()), stream),
                  "group");
          else
            for (std::size_t g = 0; g < ms.size(); ++g) cublas_gemv(weights[g], outputs[g], ms[g]);
        }
        check(cudaStreamSynchronize(stream), "sync");
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                   .count() / 20;
      };
      for (int round = 0; round < 20; ++round) {
        cublas_us.push_back(time_one(false));
        twin_us.push_back(time_one(true));
      }
      std::sort(cublas_us.begin(), cublas_us.end());
      std::sort(twin_us.begin(), twin_us.end());
      std::printf("bench compressor %s (%zu rows, L2-cold) median us: cuBLAS %.1f group %.1f\n",
                  group.name, total, cublas_us[cublas_us.size() / 2], twin_us[twin_us.size() / 2]);
    }
    // Interleaved LM-head shard timings (m = 64640), 20 rounds of 20 launches each.
    constexpr int m = 64640;
    std::vector<double> cublas_us, twin_us;
    const auto time = [&](auto&& body) {
      check(cudaStreamSynchronize(stream), "sync");
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 20; ++i) body();
      check(cudaStreamSynchronize(stream), "sync");
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                 .count() / 20;
    };
    constexpr float alpha = 1.0F, beta = 0.0F;
    for (int round = 0; round < 20; ++round) {
      cublas_us.push_back(time([&] {
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, 1, k, &alpha, a.data, CUDA_R_16BF,
                           k, x.data, CUDA_R_16BF, k, &beta, ref.data, CUDA_R_32F, m,
                           CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT), "cublas");
      }));
      twin_us.push_back(time([&] {
        check(mirage_deepseek_v4_bf16_gemv_fp32(a.data, k, x.data, got.data, m, k, 16, stream),
              "twin");
      }));
    }
    std::sort(cublas_us.begin(), cublas_us.end());
    std::sort(twin_us.begin(), twin_us.end());
    std::printf("bench LM-head shard m=%d k=%d median us: cuBLAS %.1f twin %.1f\n", m, k,
                cublas_us[cublas_us.size() / 2], twin_us[twin_us.size() / 2]);
  }
  check(cublasDestroy(blas), "cublasDestroy");
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 bf16_gemv (cuBLAS gemvx twin) bit-exact gate %s\n", ok ? "passed" : "FAILED");
  std::fflush(stdout);
  return ok ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "bf16_gemv_test: %s\n", error.what());
  return 2;
}

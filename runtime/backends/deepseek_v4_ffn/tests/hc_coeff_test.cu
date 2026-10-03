// Bit-exact gate for mirage_deepseek_v4_hc_coeff_fused (src/graph_glue.cu)
// against the chain it replaces in the plugin: bf16 -> fp32 widening of the
// 4 x 4096 HC state, cublasSgemm(T, N, 24, 1, 16384) on a pedantic-math handle
// with a user workspace, then mirage_deepseek_v4_hc_scale_sinkhorn. Compares
// mixes (scaled), rsqrt, pre, post and comb bytes over ordinary, wide-range,
// cancellation-heavy and special-value states. --bench times both chains.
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

extern "C" cudaError_t mirage_deepseek_v4_hc_coeff_fused(
    const void*, const void*, void*, void*, void*, const void*, const void*, void*, void*,
    void*, cudaStream_t);
extern "C" cudaError_t mirage_deepseek_v4_hc_scale_sinkhorn(
    const void*, void*, void*, const void*, const void*, void*, void*, void*, cudaStream_t);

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
  double normal() {
    const double u = uniform() + 0x1.0p-60, v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint16_t bf16_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

// The admitted deepseek_v4_hc_bf16_to_fp32: output[i] = float(input[i]).
__global__ void widen(const __nv_bfloat16* input, float* output) {
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index < 4 * 4096) output[index] = __bfloat162float(input[index]);
}

template <class T> std::vector<T> download(const Buffer& buffer, std::size_t count) {
  std::vector<T> host(count);
  check(cudaMemcpy(host.data(), buffer.data, count * sizeof(T), cudaMemcpyDeviceToHost),
        "download");
  return host;
}

}  // namespace

int main(int argc, char** argv) try {
  const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
  constexpr int k = 16384, rows = 24;
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cublasHandle_t blas{};
  check(cublasCreate(&blas), "cublasCreate");
  check(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "math mode");
  check(cublasSetStream(blas, stream), "set stream");
  Buffer workspace(4 << 20);
  check(cublasSetWorkspace(blas, workspace.data, 4 << 20), "workspace");
  Buffer state(k * 2), fn(static_cast<std::size_t>(rows) * k * 4), flat(k * 4),
      partial(64 * 1024), scale(3 * 4), base(24 * 4);
  Buffer mixes_a(24 * 4), rsqrt_a(4), pre_a(16), post_a(16), comb_a(64);
  Buffer mixes_b(24 * 4), rsqrt_b(4), pre_b(16), post_b(16), comb_b(64);
  Rng rng{0x5eedc0ffULL};
  std::size_t cases = 0, bad_cases = 0;
  const auto old_chain = [&] {
    widen<<<64, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(state.data),
                                  static_cast<float*>(flat.data));
    constexpr float alpha = 1.0F, beta = 0.0F;
    check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, 1, k, &alpha,
                      static_cast<const float*>(fn.data), k,
                      static_cast<const float*>(flat.data), k, &beta,
                      static_cast<float*>(mixes_a.data), rows),
          "cublasSgemm");
    check(mirage_deepseek_v4_hc_scale_sinkhorn(flat.data, mixes_a.data, rsqrt_a.data, scale.data,
                                               base.data, pre_a.data, post_a.data, comb_a.data,
                                               stream),
          "scale_sinkhorn");
  };
  const auto new_chain = [&] {
    check(mirage_deepseek_v4_hc_coeff_fused(state.data, fn.data, partial.data, mixes_b.data,
                                            rsqrt_b.data, scale.data, base.data, pre_b.data,
                                            post_b.data, comb_b.data, stream),
          "hc_coeff_fused");
  };
  constexpr std::array<double, 6> state_sigma{1e-3, 0.05, 0.7, 3.0, 40.0, 900.0};
  constexpr std::array<double, 4> fn_sigma{1e-4, 3e-3, 0.02, 0.5};
  for (int item = 0; item < 480; ++item) {
    const int kind = item % 4;
    std::vector<std::uint16_t> host_state(k);
    std::vector<float> host_fn(static_cast<std::size_t>(rows) * k), host_scale(3), host_base(24);
    const double ss = state_sigma[(item / 4) % state_sigma.size()];
    for (int i = 0; i < k; ++i) {
      double v = rng.normal() * ss;
      if (kind == 1 && rng.next() % 61 == 0) v *= 1e3;             // outliers
      if (kind == 2) v = (i % 2 ? -1.0 : 1.0) * std::fabs(v);       // cancellation
      host_state[i] = bf16_bits(static_cast<float>(v));
      if (kind == 3 && rng.next() % 97 == 0)                        // signed zeros, tiny
        host_state[i] = static_cast<std::uint16_t>(rng.next() % 2 ? 0x8000 : (rng.next() % 0x7f));
    }
    const double fs = fn_sigma[(item / 24) % fn_sigma.size()];
    for (auto& v : host_fn) v = static_cast<float>(rng.normal() * fs);
    if (kind == 2)
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < k; i += 2) host_fn[r * k + i + 1] = host_fn[r * k + i];
    for (auto& v : host_scale) v = static_cast<float>(rng.uniform() * 4.0 + 1e-3);
    for (auto& v : host_base) v = static_cast<float>(rng.normal() * 2.0);
    check(cudaMemcpy(state.data, host_state.data(), k * 2, cudaMemcpyHostToDevice), "state");
    check(cudaMemcpy(fn.data, host_fn.data(), host_fn.size() * 4, cudaMemcpyHostToDevice), "fn");
    check(cudaMemcpy(scale.data, host_scale.data(), 12, cudaMemcpyHostToDevice), "scale");
    check(cudaMemcpy(base.data, host_base.data(), 96, cudaMemcpyHostToDevice), "base");
    check(cudaDeviceSynchronize(), "uploads");
    old_chain();
    new_chain();
    check(cudaStreamSynchronize(stream), "case");
    std::size_t bad = 0;
    const auto compare = [&](const Buffer& a, const Buffer& b, std::size_t count) {
      const auto x = download<std::uint32_t>(a, count), y = download<std::uint32_t>(b, count);
      for (std::size_t i = 0; i < count; ++i) bad += x[i] != y[i];
    };
    compare(mixes_a, mixes_b, 24);
    compare(rsqrt_a, rsqrt_b, 1);
    compare(pre_a, pre_b, 4);
    compare(post_a, post_b, 4);
    compare(comb_a, comb_b, 16);
    ++cases;
    if (bad) {
      ++bad_cases;
      if (bad_cases <= 5) std::printf("hc_coeff case=%d kind=%d mismatched=%zu\n", item, kind, bad);
    }
  }
  std::printf("hc_coeff cases=%zu failed=%zu\n", cases, bad_cases);
  if (bench) {
    const auto time = [&](auto&& body) {
      check(cudaStreamSynchronize(stream), "sync");
      const auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 200; ++i) body();
      check(cudaStreamSynchronize(stream), "sync");
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                 .count() / 200;
    };
    std::vector<double> a, b;
    for (int round = 0; round < 15; ++round) {
      a.push_back(time(old_chain));
      b.push_back(time(new_chain));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::printf("bench hc_coeff median us per chain (back-to-back): widen+cuBLAS+sinkhorn %.1f fused %.1f\n",
                a[a.size() / 2], b[b.size() / 2]);
  }
  check(cublasDestroy(blas), "cublasDestroy");
  check(cudaStreamDestroy(stream), "stream");
  std::printf("V4 hc_coeff fused chain bit-exact gate %s\n", bad_cases ? "FAILED" : "passed");
  return bad_cases ? 1 : 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "hc_coeff_test: %s\n", error.what());
  return 2;
}

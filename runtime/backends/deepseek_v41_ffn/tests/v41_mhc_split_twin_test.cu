// Zero-tolerance gate of cuda/mhc_split_v41.cu (the PDL twin of the admitted Sinkhorn
// split cubin, hc_split_sinkhorn_kernel__kernel) against that cubin, launched as its
// callers launch it (one 64-thread CTA per row, 96 B of dynamic shared memory):
// pre [rows][4], post [rows][4] and comb [rows][16] byte for byte. Rows 1, 2, 3, 5,
// 8, 16, 33, 256, 4,096. Data per case: scaled mixes, base [24] and scale [3] as
// Gaussians at several scales; magnitudes up to 1e30 (expf overflow and underflow);
// zeros and negative zeros; NaN / +-Inf entries; random 32-bit patterns (NaN
// payloads, subnormals).
//
// The twin runs between two programmatic dependent launches as in the verify span:
// a PDL copy writes its mixes over a NaN-filled buffer and a PDL copy reads its
// outputs, so an early read of the mixes or an early read of the outputs changes the
// bytes compared. Both pass with MIRAGE_V41_PDL=0 too (ordinary launches).
//
//   mirage_deepseek_v41_mhc_split_twin_test            # the gate (exit 0 = bit-identical)
//   MIRAGE_V41_PDL=0 mirage_deepseek_v41_mhc_split_twin_test
//   mirage_deepseek_v41_mhc_split_twin_test --time     # + copy -> split -> copy chains:
//                                                      #   cubin vs twin, us per chain
#include "mirage/backends/deepseek_v41_ffn/mhc_split_v41.h"

#include "deepseek_v41_ffn_mhc.hpp"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

// The span's neighbours, as programmatic dependent launches: dst = src word for word.
__global__ void pdl_copy(const std::uint32_t* __restrict__ src, std::uint32_t* __restrict__ dst, int words) {
  MIRAGE_V41_PDL_ENTRY();
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < words;
       i += static_cast<int>(gridDim.x * blockDim.x))
    dst[i] = src[i];
}
cudaError_t copy_words(const void* src, void* dst, int words, cudaStream_t stream) {
  return mirage_v41_pdl_launch(pdl_copy, dim3(static_cast<unsigned>((words + 255) / 256)), dim3(256), 0, stream,
                               static_cast<const std::uint32_t*>(src), static_cast<std::uint32_t*>(dst), words);
}

float from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, 4);
  return value;
}

// One case: mixes [rows][24], base [24], scale [3] for data kind `kind`.
void case_data(int kind, std::mt19937& rng, std::vector<float>& mixes, std::vector<float>& base,
               std::vector<float>& scale) {
  std::normal_distribution<float> normal(0.0F, 1.0F);
  const float inf = std::numeric_limits<float>::infinity();
  const float scales[] = {1e-3F, 0.3F, 1.0F, 8.0F};
  auto fill = [&](std::vector<float>& v) {
    for (auto& x : v) {
      const float g = normal(rng);
      switch (kind) {
        case 0: case 1: case 2: case 3: x = g * scales[kind]; break;
        case 4: x = g * std::pow(10.0F, static_cast<float>(rng() % 61) - 30.0F); break;  // 1e-30 .. 1e30
        case 5: x = (rng() & 1U) ? 0.0F : -0.0F; if (rng() % 3 == 0) x = g; break;
        case 6: {  // NaN / +-Inf sprinkled into realistic values
          const unsigned r = rng() % 16;
          x = r == 0 ? std::numeric_limits<float>::quiet_NaN() : r == 1 ? inf : r == 2 ? -inf : g;
          break;
        }
        case 7: x = from_bits(static_cast<std::uint32_t>(rng())); break;  // every pattern, NaN payloads
        default: x = g * 1e-38F; break;                                   // subnormal range
      }
    }
  };
  fill(mixes);
  fill(base);
  fill(scale);
  if (kind < 4)  // the production shape: positive mixing scales near 1
    for (auto& s : scale) s = 0.5F + std::fabs(s);
}

struct Buffers {
  explicit Buffers(int rows)
      : staging(static_cast<std::size_t>(rows) * 24), mixes(static_cast<std::size_t>(rows) * 24), base(24), scale(3),
        pre(static_cast<std::size_t>(rows) * 4), post(static_cast<std::size_t>(rows) * 4),
        comb(static_cast<std::size_t>(rows) * 16), out(static_cast<std::size_t>(rows) * 24) {}
  Device<float> staging, mixes, base, scale, pre, post, comb, out;
};

// The cubin as its callers launch it.
void launch_cubin(CUfunction cubin, Buffers& b, int rows, cudaStream_t stream) {
  CUdeviceptr comb = reinterpret_cast<CUdeviceptr>(b.comb.p), base = reinterpret_cast<CUdeviceptr>(b.base.p),
              scale = reinterpret_cast<CUdeviceptr>(b.scale.p), mixes = reinterpret_cast<CUdeviceptr>(b.mixes.p),
              post = reinterpret_cast<CUdeviceptr>(b.post.p), pre = reinterpret_cast<CUdeviceptr>(b.pre.p);
  int n = rows;
  std::array<void*, 7> arguments{&comb, &base, &scale, &mixes, &post, &pre, &n};
  check(cuLaunchKernel(cubin, static_cast<unsigned>(rows), 1, 1, 64, 1, 1, 96, reinterpret_cast<CUstream>(stream),
                       arguments.data(), nullptr),
        "cubin launch");
}

// Runs the case through the cubin (ordinary launches) and through the PDL chain with the
// twin; returns the number of differing bytes.
long long run_case(CUfunction cubin, int rows, int kind, std::mt19937& rng, cudaStream_t stream) {
  std::vector<float> mixes(static_cast<std::size_t>(rows) * 24), base(24), scale(3);
  case_data(kind, rng, mixes, base, scale);
  Buffers b(rows);
  b.base.put(base);
  b.scale.put(scale);
  // Reference: the mixes in place, the cubin, outputs read back.
  b.mixes.put(mixes);
  check(cudaMemset(b.pre.p, 0xa5, b.pre.n * 4), "memset");
  check(cudaMemset(b.post.p, 0xa5, b.post.n * 4), "memset");
  check(cudaMemset(b.comb.p, 0xa5, b.comb.n * 4), "memset");
  check(cudaDeviceSynchronize(), "puts");  // the legacy stream's copies and memsets before `stream`
  launch_cubin(cubin, b, rows, stream);
  check(cudaStreamSynchronize(stream), "cubin");
  const auto pre_ref = b.pre.get(), post_ref = b.post.get(), comb_ref = b.comb.get();
  // Twin: NaN-filled mixes, PDL copy staging -> mixes, twin, PDL copy of the outputs.
  b.staging.put(mixes);
  check(cudaMemset(b.mixes.p, 0x7f, b.mixes.n * 4), "memset");  // 0x7f7f7f7f: a value the copy must replace
  check(cudaMemset(b.pre.p, 0x5a, b.pre.n * 4), "memset");
  check(cudaMemset(b.post.p, 0x5a, b.post.n * 4), "memset");
  check(cudaMemset(b.comb.p, 0x5a, b.comb.n * 4), "memset");
  check(cudaDeviceSynchronize(), "memsets");
  check(copy_words(b.staging.p, b.mixes.p, rows * 24, stream), "pdl copy in");
  check(mirage_v41_mhc_split(b.comb.p, b.base.p, b.scale.p, b.mixes.p, b.post.p, b.pre.p, rows, stream), "twin");
  check(copy_words(b.comb.p, b.out.p, rows * 16, stream), "pdl copy out");
  check(cudaStreamSynchronize(stream), "twin chain");
  const auto pre_twin = b.pre.get(), post_twin = b.post.get(), comb_twin = b.comb.get(), out = b.out.get();
  long long bad = 0;
  auto compare = [&](const std::vector<float>& x, const std::vector<float>& y, std::size_t n, const char* name) {
    for (std::size_t i = 0; i < n; ++i)
      if (std::memcmp(&x[i], &y[i], 4) != 0) {
        if (bad < 4) {
          std::uint32_t xb, yb;
          std::memcpy(&xb, &x[i], 4);
          std::memcpy(&yb, &y[i], 4);
          std::printf("    rows %d kind %d %s[%zu]: cubin %08x twin %08x\n", rows, kind, name, i, xb, yb);
        }
        ++bad;
      }
  };
  compare(pre_ref, pre_twin, static_cast<std::size_t>(rows) * 4, "pre");
  compare(post_ref, post_twin, static_cast<std::size_t>(rows) * 4, "post");
  compare(comb_ref, comb_twin, static_cast<std::size_t>(rows) * 16, "comb");
  compare(comb_ref, out, static_cast<std::size_t>(rows) * 16, "comb (PDL successor's copy)");
  return bad;
}

// us per copy -> split -> copy chain, `chains` chains back to back on one stream.
double time_chain(CUfunction cubin, bool twin, int rows, int chains, cudaStream_t stream) {
  Buffers b(rows);
  std::mt19937 rng(7);
  std::vector<float> mixes(static_cast<std::size_t>(rows) * 24), base(24), scale(3);
  case_data(2, rng, mixes, base, scale);
  b.staging.put(mixes);
  b.base.put(base);
  b.scale.put(scale);
  check(cudaDeviceSynchronize(), "puts");
  auto chain = [&] {
    check(copy_words(b.staging.p, b.mixes.p, rows * 24, stream), "copy in");
    if (twin)
      check(mirage_v41_mhc_split(b.comb.p, b.base.p, b.scale.p, b.mixes.p, b.post.p, b.pre.p, rows, stream), "twin");
    else
      launch_cubin(cubin, b, rows, stream);
    check(copy_words(b.comb.p, b.out.p, rows * 16, stream), "copy out");
  };
  for (int i = 0; i < 50; ++i) chain();
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  check(cudaEventRecord(start, stream), "record");
  for (int i = 0; i < chains; ++i) chain();
  check(cudaEventRecord(stop, stream), "record");
  check(cudaEventSynchronize(stop), "sync");
  float ms = 0.0F;
  check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return 1000.0 * ms / chains;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    check(cudaFree(nullptr), "context");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    CUmodule module{};
    CUfunction cubin{};
    check(cuModuleLoadData(&module, e::mhc_cubin), "mhc cubin");
    check(cuModuleGetFunction(&cubin, module, "hc_split_sinkhorn_kernel__kernel"), "mhc function");
    std::mt19937 rng(20261105);
    long long failures = 0;
    int cases = 0;
    for (const int rows : {1, 2, 3, 5, 8, 16, 33, 256, 4096})
      for (int kind = 0; kind < 9; ++kind)
        for (int repeat = 0; repeat < (rows <= 33 ? 4 : 1); ++repeat) {
          ++cases;
          failures += run_case(cubin, rows, kind, rng, stream);
        }
    std::printf("mhc split twin vs admitted cubin (%d cases, PDL %s): %s\n", cases,
                mirage_v41_pdl_enabled() ? "on" : "off", failures ? "MISMATCH" : "bit-identical");
    if (timing)
      for (const int rows : {2, 5, 16}) {
        const double a = time_chain(cubin, false, rows, 2000, stream);
        const double b = time_chain(cubin, true, rows, 2000, stream);
        std::printf("  rows %2d: copy -> split -> copy %.2f us (cubin) %.2f us (twin), %.2f us saved\n", rows, a, b,
                    a - b);
      }
    check(cuModuleUnload(module), "unload");
    check(cudaStreamDestroy(stream), "stream");
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "mhc split twin test: %s\n", error.what());
    return 2;
  }
}

// M10-3 gate + timing of the prefill-side wo_a rows copy (cuda/prefill_wo_a_rows_v41.cuh):
// for groups 2 (world 4) and 4 (world 2), tokens 1..16 (A1c; the rows kernel 2..8), random E4M3
// weights / UE8M0 scales
// (including the subnormal e = 0 and a few NaN-producing e = 255 blocks) and BF16 x, the staged
// kernel's output must equal the decode's rows kernel (mirage_v41_wo_a_fp8_rows_groups, the
// verify span's previous path) and the single-token twin per token bit for bit (zero tolerance,
// NaN payload included). Then the median time of both at TP4 (groups 2) over a weight set
// rotated past L2.
//
//   mirage_deepseek_v41_prefill_wo_a_rows_test [--time]
#include "prefill_internal_v41.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_v41_wo_a_fp8_groups(const void* x_bf16, const void* w_fp8, const void* scale_e8m0,
                                                  void* y_bf16, int groups, cudaStream_t stream);
extern "C" cudaError_t mirage_v41_wo_a_fp8_rows_groups(const void* x_bf16, const void* w_fp8,
                                                       const void* scale_e8m0, void* y_bf16, int tokens, int groups,
                                                       cudaStream_t stream);

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
  }
}

template <class T>
struct Device {
  T* p{};
  std::size_t n{};
  explicit Device(std::size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc"); }
  ~Device() { static_cast<void>(cudaFree(p)); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void put(const std::vector<T>& host, cudaStream_t s) {
    check(cudaMemcpyAsync(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice, s), "upload");
    check(cudaStreamSynchronize(s), "sync");
  }
  std::vector<T> get(cudaStream_t s) const {
    std::vector<T> host(n);
    check(cudaMemcpyAsync(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost, s), "download");
    check(cudaStreamSynchronize(s), "sync");
    return host;
  }
};

std::uint16_t bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  bits += 0x7fffU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

constexpr int kRows = 1024, kK = 4096, kMaxTokens = 16, kRowsKernelTokens = 8;

}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::string(argv[1]) == "--time";
  cudaStream_t s{};
  check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
  std::mt19937_64 rng(1017);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::size_t compared = 0, failures = 0;
  for (const int groups : {2, 4}) {
    std::vector<std::uint8_t> q(static_cast<std::size_t>(groups) * kRows * kK);
    for (auto& v : q) {
      v = static_cast<std::uint8_t>(rng());
      if ((v & 0x7fU) == 0x7fU) v = static_cast<std::uint8_t>(v & 0xfeU);  // no E4M3 NaN codes
    }
    std::vector<std::uint8_t> scale(static_cast<std::size_t>(groups) * 32 * (kK / 32));
    for (std::size_t i = 0; i < scale.size(); ++i)
      scale[i] = i % 997 == 0 ? 0 : i % 1499 == 0 ? 255 : static_cast<std::uint8_t>(118 + rng() % 16);
    // chunk-major x [groups / 2][T][8192]
    std::vector<std::uint16_t> x(static_cast<std::size_t>(groups / 2) * kMaxTokens * 8192);
    for (auto& v : x) v = bf16(normal(rng));
    Device<std::uint8_t> dq(q.size()), ds(scale.size());
    Device<std::uint16_t> dx(x.size());
    dq.put(q, s);
    ds.put(scale, s);
    Device<std::uint16_t> staged(static_cast<std::size_t>(kMaxTokens) * groups * kRows),
        rows(static_cast<std::size_t>(kMaxTokens) * groups * kRows), single(static_cast<std::size_t>(groups) * kRows);
    Device<std::uint16_t> one_x(static_cast<std::size_t>(groups / 2) * 8192);
    // A1c: tokens 1..16 (the balanced CTAs take 1 row too; the decode's rows kernel stops at 8).
    for (int tokens = 1; tokens <= kMaxTokens; ++tokens) {
      // This token count's chunk-major layout: [groups / 2][tokens][8192].
      dx.put(x, s);
      check(cudaMemsetAsync(staged.p, 0xff, staged.n * 2, s), "memset");
      check(cudaMemsetAsync(rows.p, 0xee, rows.n * 2, s), "memset");
      const cudaError_t launched = mirage_v41_prefill::wo_a_rows_staged(dx.p, dq.p, ds.p, staged.p, tokens, groups, s);
      if (tokens == 1 && launched == cudaErrorInvalidValue) continue;  // 32-row CTAs (balanced off): 2.. only
      check(launched, "staged");
      const bool rows_kernel = tokens >= 2 && tokens <= kRowsKernelTokens;
      if (rows_kernel) check(mirage_v41_wo_a_fp8_rows_groups(dx.p, dq.p, ds.p, rows.p, tokens, groups, s), "rows");
      const auto got = staged.get(s), want = rows.get(s);
      const std::size_t n = static_cast<std::size_t>(tokens) * groups * kRows;
      std::size_t bad = 0;
      if (rows_kernel)
        for (std::size_t i = 0; i < n; ++i) bad += got[i] != want[i];
      // ... and the single-token twin of each token (its x: [groups / 2][8192]).
      for (int t = 0; t < tokens; ++t) {
        for (int c = 0; c < groups / 2; ++c)
          check(cudaMemcpyAsync(one_x.p + static_cast<std::size_t>(c) * 8192,
                                dx.p + (static_cast<std::size_t>(c) * tokens + t) * 8192, 8192 * 2,
                                cudaMemcpyDeviceToDevice, s),
                "x copy");
        check(mirage_v41_wo_a_fp8_groups(one_x.p, dq.p, ds.p, single.p, groups, s), "single");
        const auto one = single.get(s);
        for (int i = 0; i < groups * kRows; ++i)
          bad += got[static_cast<std::size_t>(t) * groups * kRows + i] != one[i];
      }
      compared += (rows_kernel ? 2 : 1) * n;
      if (bad != 0) {
        ++failures;
        std::printf("FAIL wo_a staged groups %d tokens %d: %zu differ\n", groups, tokens, bad);
      }
    }
    std::printf("ok   wo_a staged groups %d: tokens 1..%d (if no FAIL above)\n", groups, kMaxTokens);
  }
  std::printf("%s: %zu outputs compared, %zu failures\n", failures == 0 ? "PASS" : "FAIL", compared, failures);
  if (timing) {
    constexpr int groups = 2, sets = 8, launches = 64;  // 8 x 8.4 MB rotated: past the 24 MB L2
    std::vector<Device<std::uint8_t>*> weights;
    for (int i = 0; i < sets; ++i) {
      weights.push_back(new Device<std::uint8_t>(static_cast<std::size_t>(groups) * kRows * kK));
      check(cudaMemsetAsync(weights.back()->p, 0x3a, weights.back()->n, s), "fill");
    }
    Device<std::uint8_t> ds(static_cast<std::size_t>(groups) * 32 * (kK / 32));
    check(cudaMemsetAsync(ds.p, 120, ds.n, s), "fill");
    Device<std::uint16_t> dx(static_cast<std::size_t>(kMaxTokens) * 8192), dy(static_cast<std::size_t>(kMaxTokens) * groups * kRows);
    check(cudaMemsetAsync(dx.p, 0x3f, dx.n * 2, s), "fill");
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    const auto time = [&](auto&& launch) {
      std::vector<float> samples;
      for (int batch = 0; batch < 7; ++batch) {
        for (int i = 0; i < 4; ++i) check(launch(i), "warm-up");
        check(cudaEventRecord(a, s), "record");
        for (int i = 0; i < launches; ++i) check(launch(i), "launch");
        check(cudaEventRecord(b, s), "record");
        check(cudaEventSynchronize(b), "sync");
        float ms{};
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        samples.push_back(ms * 1000.0F / launches);
      }
      std::sort(samples.begin(), samples.end());
      return samples[3];
    };
    const float m1 = time([&](int i) {
      return mirage_v41_wo_a_fp8_groups(dx.p, weights[i % sets]->p, ds.p, dy.p, groups, s);
    });
    std::printf("time TP4 wo_a tokens 1 (decode twin): %.1f us\n", m1);
    for (int tokens = 2; tokens <= kMaxTokens; ++tokens) {
      const float old_us = tokens > kRowsKernelTokens ? 0.0F : time([&](int i) {
        return mirage_v41_wo_a_fp8_rows_groups(dx.p, weights[i % sets]->p, ds.p, dy.p, tokens, groups, s);
      });
      const float new_us = time([&](int i) {
        return mirage_v41_prefill::wo_a_rows_staged(dx.p, weights[i % sets]->p, ds.p, dy.p, tokens, groups, s);
      });
      std::printf("time TP4 wo_a tokens %d: rows kernel %.1f us, staged %.1f us\n", tokens, old_us, new_us);
    }
    for (auto* w : weights) delete w;
  }
  return failures == 0 ? 0 : 1;
}

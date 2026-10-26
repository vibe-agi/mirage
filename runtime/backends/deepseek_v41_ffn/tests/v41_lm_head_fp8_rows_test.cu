// D4 (H8) gate of mirage_v41_lm_head_fp8_rows (cuda/decode_gemvx_v41.cu), the drafter's FP8 head:
//   1. per token, every FP32 output bit equals the single-row FP8 gemvx twin with FP32 output
//      (gemv_staged<32, true, 512, 3, false>: wo_a's arithmetic) on that token's row;
//   2. every tokens = 1..8 result equals the tokens == 1 result row by row (one weight read
//      serves all rows without changing any row's arithmetic);
//   3. against a host FP64 dot of the widened weights: |y - ref| <= 2^-20 * sum |w x| + 2^-140;
//   4. the drafter's shape: rows 32,320 (one vocab quarter), k 5,120, 5 tokens, x_ld 5,120,
//      logits_ld 129,280 (each rank writes its quarter of every row), rejected shapes return
//      cudaErrorInvalidValue before launching.
// Data: every finite E4M3 code, UE8M0 scales 100..150, Gaussian / log-uniform / sparse activations.
// --time: medians of 50 launches at the drafter shape of the M12 BF16 head
// (mirage_v41_lm_head_bf16_rows over 16 rotating weight copies) and of this FP8 head.
#include "mirage/backends/deepseek_v41_ffn/decode_gemvx_v41.h"

#include "decode_gemvx_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

template <class T>
struct Device {
  T* p{};
  explicit Device(std::size_t count) { check(cudaMalloc(&p, count * sizeof(T) + 256), "cudaMalloc"); }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

float e4m3_value(std::uint8_t code) {
  const int e = (code >> 3) & 0xF, m = code & 7;
  const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
  return static_cast<float>((code & 0x80) ? -v : v);
}
float bf16_value(std::uint16_t bits) {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
std::uint16_t bf16_bits(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

struct Case {
  int rows, k, tokens;
  long long x_ld, logits_ld;
};

int run_case(const Case& c, std::mt19937_64& rng, int mode) {
  const std::size_t wn = static_cast<std::size_t>(c.rows) * c.k;
  std::vector<std::uint8_t> w(wn), s(static_cast<std::size_t>(c.rows / 32) * (c.k / 32));
  std::uniform_int_distribution<int> code(0, 255), sc(100, 150);
  for (auto& v : w) {
    int x = code(rng);
    while ((x & 0x7F) == 0x7F) x = code(rng);  // no NaN codes
    v = static_cast<std::uint8_t>(x);
  }
  for (auto& v : s) v = static_cast<std::uint8_t>(sc(rng));
  std::vector<std::uint16_t> x(static_cast<std::size_t>(c.tokens) * c.x_ld, 0);
  std::normal_distribution<float> gauss(0.0F, 1.0F);
  std::uniform_real_distribution<float> uni(-40.0F, 0.0F);
  for (int t = 0; t < c.tokens; ++t)
    for (int j = 0; j < c.k; ++j) {
      float v = mode == 0 ? gauss(rng) : mode == 1 ? std::ldexp(1.0F, static_cast<int>(uni(rng))) * (rng() & 1 ? 1 : -1)
                                                    : ((rng() % 8) == 0 ? gauss(rng) : 0.0F);
      x[static_cast<std::size_t>(t) * c.x_ld + j] = bf16_bits(v);
    }
  Device<std::uint8_t> dw(wn), ds(s.size());
  Device<std::uint16_t> dx(x.size());
  Device<float> dy(static_cast<std::size_t>(c.tokens) * c.logits_ld), d1(static_cast<std::size_t>(c.logits_ld)),
      dref(static_cast<std::size_t>(c.rows));
  check(cudaMemcpy(dw.p, w.data(), wn, cudaMemcpyHostToDevice), "w");
  check(cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice), "s");
  check(cudaMemcpy(dx.p, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
  check(mirage_v41_lm_head_fp8_rows(dx.p, c.x_ld, dw.p, ds.p, dy.p, c.logits_ld, c.rows, c.tokens, c.k, nullptr),
        "fp8 rows");
  std::vector<float> y(static_cast<std::size_t>(c.tokens) * c.logits_ld);
  check(cudaMemcpy(y.data(), dy.p, y.size() * 4, cudaMemcpyDeviceToHost), "y");
  int bad = 0;
  int configured = 0;
  for (int t = 0; t < c.tokens; ++t) {
    const auto* xt = reinterpret_cast<const __nv_bfloat16*>(dx.p) + static_cast<std::size_t>(t) * c.x_ld;
    // 1. the single-row FP8 twin with FP32 output (wo_a's arithmetic), this token's row
    check(mirage_v41_gemvx::launch_staged<32, true, 512, 3, false>(
              configured, dim3(static_cast<unsigned>(c.rows / 32), 1, 1), nullptr, false, xt, 0LL, dw.p, 0LL, ds.p,
              dref.p, 0LL, c.rows, c.k),
          "single-row twin");
    // 2. the tokens == 1 form of this kernel
    check(mirage_v41_lm_head_fp8_rows(xt, c.x_ld, dw.p, ds.p, d1.p, c.logits_ld, c.rows, 1, c.k, nullptr), "t1");
    std::vector<float> ref(c.rows), one(c.rows);
    check(cudaMemcpy(ref.data(), dref.p, ref.size() * 4, cudaMemcpyDeviceToHost), "ref");
    check(cudaMemcpy(one.data(), d1.p, one.size() * 4, cudaMemcpyDeviceToHost), "one");
    for (int r = 0; r < c.rows; ++r) {
      const float got = y[static_cast<std::size_t>(t) * c.logits_ld + r];
      if (std::memcmp(&got, &ref[r], 4) != 0 || std::memcmp(&got, &one[r], 4) != 0) {
        if (bad < 5) std::printf("  bit mismatch t=%d r=%d got %a twin %a t1 %a\n", t, r, got, ref[r], one[r]);
        ++bad;
        continue;
      }
      if (r % 97 != 0) continue;  // 3. FP64 bound on a sample of rows
      double dot = 0, mag = 0;
      for (int j = 0; j < c.k; ++j) {
        const float wv = bf16_value(bf16_bits(e4m3_value(w[static_cast<std::size_t>(r) * c.k + j]) *
                                              std::ldexp(1.0F, s[static_cast<std::size_t>(r / 32) * (c.k / 32) + j / 32] - 127)));
        const float xv = bf16_value(x[static_cast<std::size_t>(t) * c.x_ld + j]);
        dot += static_cast<double>(wv) * xv;
        mag += std::fabs(static_cast<double>(wv) * xv);
      }
      if (std::fabs(got - dot) > std::ldexp(mag, -20) + std::ldexp(1.0, -140)) {
        if (bad < 5) std::printf("  bound t=%d r=%d got %.9g ref %.9g mag %.3g\n", t, r, got, dot, mag);
        ++bad;
      }
    }
  }
  return bad;
}

double median_ms(cudaEvent_t a, cudaEvent_t b, const std::function<void(int)>& launch) {
  std::vector<float> times;
  for (int i = 0; i < 50; ++i) {
    check(cudaEventRecord(a), "rec");
    launch(i);
    check(cudaEventRecord(b), "rec");
    check(cudaEventSynchronize(b), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    times.push_back(ms);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  bool time = false;
  for (int i = 1; i < argc; ++i) time |= std::string(argv[i]) == "--time";
  try {
    std::mt19937_64 rng(20261027);
    int bad = 0;
    for (int mode = 0; mode < 3; ++mode)
      for (int tokens = 1; tokens <= 8; ++tokens) bad += run_case({256, 1024, tokens, 1032, 300}, rng, mode);  // x rows 16-byte aligned (the twin stages x as uint4)
    bad += run_case({32320, 5120, 5, 5120, 129280}, rng, 0);  // 4. the drafter's shape
    std::printf("bit/bound mismatches: %d\n", bad);
    // Rejected shapes: no launch.
    Device<std::uint8_t> dw(1 << 20);
    Device<float> dy(1 << 16);
    Device<std::uint16_t> dx(1 << 16);
    const int rejected =
        (mirage_v41_lm_head_fp8_rows(dx.p, 1024, dw.p, dw.p, dy.p, 300, 250, 2, 1024, nullptr) == cudaErrorInvalidValue) +
        (mirage_v41_lm_head_fp8_rows(dx.p, 1024, dw.p, dw.p, dy.p, 300, 256, 9, 1024, nullptr) == cudaErrorInvalidValue) +
        (mirage_v41_lm_head_fp8_rows(dx.p, 1022, dw.p, dw.p, dy.p, 300, 256, 2, 1024, nullptr) == cudaErrorInvalidValue) +
        (mirage_v41_lm_head_fp8_rows(dx.p, 1024, dw.p, dw.p, dy.p, 300, 256, 2, 1000, nullptr) == cudaErrorInvalidValue) +
        (mirage_v41_lm_head_fp8_rows(reinterpret_cast<std::uint16_t*>(dx.p) + 2, 1024, dw.p, dw.p, dy.p, 300, 256, 2, 1024,
                                     nullptr) == cudaErrorInvalidValue);
    std::printf("rejected shapes: %d/5\n", rejected);
    if (time) {
      constexpr int rows = 32320, k = 5120, tokens = 5, copies = 16;
      Device<std::uint16_t> wb(static_cast<std::size_t>(rows) * k * copies);
      Device<std::uint8_t> w8(static_cast<std::size_t>(rows) * k * copies), s8(static_cast<std::size_t>(rows / 32) * (k / 32) * copies);
      Device<std::uint16_t> x(static_cast<std::size_t>(tokens) * k);
      Device<float> y(static_cast<std::size_t>(tokens) * 129280);
      check(cudaMemset(wb.p, 0x3c, static_cast<std::size_t>(rows) * k * copies * 2), "set");
      check(cudaMemset(w8.p, 0x38, static_cast<std::size_t>(rows) * k * copies), "set");
      check(cudaMemset(s8.p, 120, static_cast<std::size_t>(rows / 32) * (k / 32) * copies), "set");
      check(cudaMemset(x.p, 0x3c, static_cast<std::size_t>(tokens) * k * 2), "set");
      cudaEvent_t a, b;
      check(cudaEventCreate(&a), "event");
      check(cudaEventCreate(&b), "event");
      const double bf = median_ms(a, b, [&](int i) {
        check(mirage_v41_lm_head_bf16_rows(x.p, k, wb.p + static_cast<std::size_t>(i % copies) * rows * k, y.p, 129280,
                                           rows, tokens, k, nullptr), "bf16");
      });
      const double f8 = median_ms(a, b, [&](int i) {
        check(mirage_v41_lm_head_fp8_rows(x.p, k, w8.p + static_cast<std::size_t>(i % copies) * rows * k,
                                          s8.p + static_cast<std::size_t>(i % copies) * (rows / 32) * (k / 32), y.p,
                                          129280, rows, tokens, k, nullptr), "fp8");
      });
      std::printf("drafter head, 5 rows: BF16 %.3f ms (%.0f GB/s)  FP8 %.3f ms (%.0f GB/s)  saving %.3f ms\n", bf,
                  rows * static_cast<double>(k) * 2 / bf / 1e6, f8,
                  (rows * static_cast<double>(k) + rows / 32.0 * (k / 32)) / f8 / 1e6, bf - f8);
    }
    const bool pass = bad == 0 && rejected == 5;
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}

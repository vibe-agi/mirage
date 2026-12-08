// bf16_gemv gate: every output against FP64 of the same BF16 operands, bounded by the output rounding plus the
// FP32 accumulation error ((K / 16 + 8) * 2^-24 * sum |terms|); BF16 and FP32 outputs; timing.
#include "mirage/backends/glm53_flash/bf16_gemv.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

struct Case { int rows, n, k, f32; const char* name; };

static int run(const Case& c, std::mt19937& rng, bool timing) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__nv_bfloat16> x(size_t(c.rows) * c.k), w(size_t(c.n) * c.k);
  for (auto& v : x) v = __float2bfloat16_rn(nd(rng));
  for (auto& v : w) v = __float2bfloat16_rn(nd(rng) * 0.02f);
  __nv_bfloat16 *dx, *dw; void* dy;
  CHECK(cudaMalloc(&dx, x.size() * 2)); CHECK(cudaMalloc(&dw, w.size() * 2)); CHECK(cudaMalloc(&dy, size_t(c.rows) * c.n * 4));
  CHECK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
  CHECK(mirage_glm53_bf16_gemv(dx, c.k, c.rows, c.k, dw, c.n, dy, c.n, c.f32, nullptr));
  CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> y(size_t(c.rows) * c.n * 4);
  CHECK(cudaMemcpy(y.data(), dy, y.size(), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int r = 0; r < c.rows; ++r)
    for (int n = 0; n < c.n; ++n) {
      double acc = 0, mag = 0;
      for (int k = 0; k < c.k; ++k) {
        const double t = double(__bfloat162float(x[size_t(r) * c.k + k])) * __bfloat162float(w[size_t(n) * c.k + k]);
        acc += t; mag += std::fabs(t);
      }
      double got, round;
      if (c.f32) { float g; std::memcpy(&g, &y[(size_t(r) * c.n + n) * 4], 4); got = g; round = 0; }
      else {
        __nv_bfloat16 g; std::memcpy(&g, &y[(size_t(r) * c.n + n) * 2], 2); got = __bfloat162float(g);
        round = std::fabs(acc) * std::ldexp(1.0, -8);
      }
      if (std::fabs(got - acc) > round + (c.k / 16 + 8) * std::ldexp(1.0, -24) * mag) ++bad;
    }
  std::printf("%s %-24s rows %2d n %5d k %5d %s: beyond bound %ld\n", bad ? "FAIL" : "PASS", c.name, c.rows, c.n, c.k,
              c.f32 ? "f32" : "bf16", bad);
  if (timing) {
    cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 20; ++i) CHECK(mirage_glm53_bf16_gemv(dx, c.k, c.rows, c.k, dw, c.n, dy, c.n, c.f32, nullptr));
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < 200; ++i) CHECK(mirage_glm53_bf16_gemv(dx, c.k, c.rows, c.k, dw, c.n, dy, c.n, c.f32, nullptr));
    CHECK(cudaEventRecord(e1)); CHECK(cudaEventSynchronize(e1));
    float ms; CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1000.0 / 200;
    std::printf("TIME %-24s rows %2d: %.1f us, %.0f GB/s of weight\n", c.name, c.rows, us, double(w.size()) * 2 / (us * 1e3));
  }
  cudaFree(dx); cudaFree(dw); cudaFree(dy);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  std::mt19937 rng(99);
  int bad = 0;
  const Case cases[] = {
      {1, 2048, 4096, 0, "kda q/k/v (rank)"}, {5, 2048, 4096, 0, "kda q/k/v (rank)"}, {16, 4096, 2048, 0, "kda o (rank)"},
      {1, 288, 4096, 1, "router (f32 out)"},  {8, 288, 4096, 1, "router (f32 out)"},  {3, 4096, 1536, 0, "indexer wq_b"},
      {1, 8192, 512, 0, "mla kv_b (rank)"},   {2, 128, 4096, 0, "kda f_a / g_a"},     {1, 38720, 4096, 0, "lm_head (rank)"},
  };
  for (const auto& c : cases) bad += run(c, rng, timing);
  std::printf("%s: %d failing case(s)\n", bad ? "FAIL" : "PASS", bad);
  return bad ? 1 : 0;
}

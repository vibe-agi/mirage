// fp8b128 gate: the activation quantizer bit for bit against a host evaluation of vLLM v0.33.0's formula, the
// GEMV against an FP64 evaluation of the block-scaled formula (same quantized operands), and timing.
//   fp8b128_test [--time]
#include "mirage/backends/glm53_flash/fp8b128.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static unsigned char host_e4m3(float v) {
  return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}
static float e4m3_to_float(unsigned char b) {
  __nv_fp8_e4m3 t; std::memcpy(&t, &b, 1); return static_cast<float>(t);
}
static float bf16_to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

struct Case { int rows, n, k; const char* name; };

static int run_case(const Case& c, std::mt19937& rng, bool timing) {
  const int groups = c.k / 128;
  std::normal_distribution<float> nd(0.f, 1.f);
  // Activations: per-row magnitudes from 1e-3 to 1e3, one all-zero group, a few outliers.
  std::vector<__nv_bfloat16> x(16 * c.k);
  for (int r = 0; r < 16; ++r)
    for (int i = 0; i < c.k; ++i) {
      float v = r < c.rows ? nd(rng) * std::pow(10.f, (r % 7) - 3.f) : 0.f;
      if (r == 0 && i < 128) v = 0.f;
      if (i % 997 == 13) v *= 40.f;
      x[r * c.k + i] = __float2bfloat16_rn(v);
    }
  // Weights: checkpoint-style 128 x 128 block quantization of N(0, 0.02).
  std::vector<float> wf(static_cast<size_t>(c.n) * c.k);
  for (auto& v : wf) v = nd(rng) * 0.02f;
  const int sn = (c.n + 127) / 128;
  std::vector<float> ws(sn * groups);
  std::vector<unsigned char> w(wf.size());
  for (int bi = 0; bi < sn; ++bi)
    for (int bj = 0; bj < groups; ++bj) {
      float amax = 0.f;
      for (int i = bi * 128; i < std::min(c.n, bi * 128 + 128); ++i)
        for (int j = bj * 128; j < bj * 128 + 128; ++j) amax = std::max(amax, std::fabs(wf[size_t(i) * c.k + j]));
      const float s = std::max(amax, 1e-12f) / 448.f;
      ws[bi * groups + bj] = s;
      for (int i = bi * 128; i < std::min(c.n, bi * 128 + 128); ++i)
        for (int j = bj * 128; j < bj * 128 + 128; ++j) w[size_t(i) * c.k + j] = host_e4m3(wf[size_t(i) * c.k + j] / s);
    }
  __nv_bfloat16 *dx, *dy; unsigned char *dq, *dw; float *ds, *dws;
  CHECK(cudaMalloc(&dx, x.size() * 2)); CHECK(cudaMalloc(&dq, 16 * c.k)); CHECK(cudaMalloc(&ds, 16 * groups * 4));
  CHECK(cudaMalloc(&dw, w.size())); CHECK(cudaMalloc(&dws, ws.size() * 4)); CHECK(cudaMalloc(&dy, 16 * c.n * 2));
  CHECK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dws, ws.data(), ws.size() * 4, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(dq, 0, 16 * c.k)); CHECK(cudaMemset(ds, 0, 16 * groups * 4));
  CHECK(mirage_glm53_act_quant_128(dx, c.k, c.rows, c.k, dq, ds, nullptr));
  CHECK(mirage_glm53_fp8b128_gemv(dq, ds, c.rows, c.k, dw, dws, c.n, dy, c.n, nullptr));
  CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> q(16 * c.k); std::vector<float> s(16 * groups); std::vector<__nv_bfloat16> y(16 * c.n);
  CHECK(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(s.data(), ds, s.size() * 4, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(y.data(), dy, y.size() * 2, cudaMemcpyDeviceToHost));
  // 1. quantizer bit for bit.
  long q_bad = 0, s_bad = 0;
  for (int r = 0; r < c.rows; ++r)
    for (int g = 0; g < groups; ++g) {
      float amax = 0.f;
      for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(bf16_to_float(x[r * c.k + g * 128 + i])));
      volatile float recip = 1.0f / 448.0f;
      const float sc = std::max(amax, 1e-10f) * recip;
      uint32_t a, b; std::memcpy(&a, &sc, 4); std::memcpy(&b, &s[r * groups + g], 4);
      s_bad += a != b;
      for (int i = 0; i < 128; ++i) {
        volatile float t = bf16_to_float(x[r * c.k + g * 128 + i]) / sc;
        const float tc = std::min(std::max(static_cast<float>(t), -448.f), 448.f);
        q_bad += host_e4m3(tc) != q[r * c.k + g * 128 + i];
      }
    }
  // 2. GEMV vs FP64 of the formula on the same quantized operands.
  long ulp_bad = 0; double worst = 0;
  for (int r = 0; r < c.rows; ++r)
    for (int nn = 0; nn < c.n; ++nn) {
      double acc = 0, mag = 0;  // mag: sum of |terms|, the scale of the FP32 rounding error
      for (int g = 0; g < groups; ++g) {
        double p = 0, pm = 0;
        for (int i = 0; i < 128; ++i) {
          const double t = double(e4m3_to_float(q[r * c.k + g * 128 + i])) * e4m3_to_float(w[size_t(nn) * c.k + g * 128 + i]);
          p += t; pm += std::fabs(t);
        }
        const double sc = double(s[r * groups + g]) * double(ws[(nn / 128) * groups + g]);
        acc += p * sc; mag += pm * sc;
      }
      const float got = bf16_to_float(y[r * c.n + nn]);
      const float want = bf16_to_float(__float2bfloat16_rn(static_cast<float>(acc)));
      if (got != want) {
        // Allowed: the BF16 rounding of the result (one ulp: FP32 sum order differs from FP64) plus the FP32
        // accumulation error, bounded by (groups + 8) * 2^-24 * sum |terms|. Larger misses fail.
        const double ulp = std::fabs(double(bf16_to_float(__float2bfloat16_rn(want * 1.0078125f))) - want) + 1e-30;
        const double fp32 = (groups + 8) * std::ldexp(1.0, -24) * mag;
        if (std::fabs(double(got) - acc) > ulp + fp32) ++ulp_bad;
        worst = std::max(worst, std::fabs(got - acc) / (mag + 1e-30));
      }
    }
  const bool ok = q_bad == 0 && s_bad == 0 && ulp_bad == 0;
  std::printf("%s %-22s rows %2d n %5d k %5d: quant q-mismatch %ld s-mismatch %ld | gemv beyond bound %ld (worst |err| / sum|terms| %.2e)\n",
              ok ? "PASS" : "FAIL", c.name, c.rows, c.n, c.k, q_bad, s_bad, ulp_bad, worst);
  if (timing) {
    cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    for (int i = 0; i < 20; ++i) CHECK(mirage_glm53_fp8b128_gemv(dq, ds, c.rows, c.k, dw, dws, c.n, dy, c.n, nullptr));
    const int it = 200;
    CHECK(cudaEventRecord(e0));
    for (int i = 0; i < it; ++i) CHECK(mirage_glm53_fp8b128_gemv(dq, ds, c.rows, c.k, dw, dws, c.n, dy, c.n, nullptr));
    CHECK(cudaEventRecord(e1)); CHECK(cudaEventSynchronize(e1));
    float ms; CHECK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1000.0 / it;
    std::printf("TIME %-22s rows %2d: %.1f us, %.0f GB/s of weight (L2-warm when the weight fits)\n", c.name, c.rows, us,
                double(w.size()) / (us * 1e3));
  }
  cudaFree(dx); cudaFree(dq); cudaFree(ds); cudaFree(dw); cudaFree(dws); cudaFree(dy);
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  std::mt19937 rng(1234);
  int bad = 0;
  const Case cases[] = {
      {1, 512, 4096, "expert gate/up (rank)"}, {4, 512, 4096, "expert gate/up (rank)"},
      {1, 4096, 512, "expert down (rank)"},    {8, 4096, 512, "expert down (rank)"},
      {16, 1536, 4096, "dsa q_a"},             {3, 4096, 4096, "dsa o (rank)"},
      {1, 256, 128, "tiny"},                   {16, 4096, 3072, "dense down (rank)"},
  };
  for (const auto& c : cases) bad += run_case(c, rng, false);
  if (timing) {
    const Case big[] = {{1, 16384, 4096, "64 MiB weight"}, {4, 16384, 4096, "64 MiB weight"},
                        {16, 16384, 4096, "64 MiB weight"}};
    for (const auto& c : big) bad += run_case(c, rng, true);
  }
  std::printf("%s: %d failing case(s)\n", bad ? "FAIL" : "PASS", bad);
  return bad ? 1 : 0;
}

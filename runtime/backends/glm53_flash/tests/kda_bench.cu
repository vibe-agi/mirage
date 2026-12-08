// GLM fast prefill phase 2 (D4 follow-up, report only): the KDA recurrence's cost split. Phase 0 measured
// kda_recurrent_span at 32.2 us per 16-row launch (2.0 us per row; the model assumed 0.25-0.6). This times the
// unchanged kernel at rows = 1 .. 16 per launch (its entry refuses more: span.cu)
// on the model's per-rank shape (16 heads x 128 x 128 FP32 states, the qkv / f / b row layout of the chunk path), and
// fits t(R) = a + b * R: a = the per-launch part (state load / store, launch), b = the per-row part (the row loop:
// four barriers and the row's input loads on the critical path). Also the conv and the gated norm at 16 rows.
//   kda_bench          lines "kda_bench: rows R: X us per launch (Y us per row)", the fit, then "kda_bench: done"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/kda.h"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

void* dev_fill_bf16(size_t elems, std::mt19937& g, float sd) {
  std::normal_distribution<float> nd(0.0f, sd);
  std::vector<__nv_bfloat16> h(elems);
  for (auto& v : h) v = __float2bfloat16(nd(g));
  void* p = nullptr;
  CK(cudaMalloc(&p, elems * 2));
  CK(cudaMemcpy(p, h.data(), elems * 2, cudaMemcpyHostToDevice));
  return p;
}

}  // namespace

int main() {
  const int heads = 16, kd = 128, n = heads * kd, maxr = 16;  // the per-rank KDA shape (64 heads / TP4)
  std::mt19937 g(11);
  void* qkv = dev_fill_bf16(static_cast<size_t>(maxr) * 3 * n, g, 1.0f);  // conv output rows [R][3n]
  void* f = dev_fill_bf16(static_cast<size_t>(maxr) * n, g, 1.0f);
  void* b = dev_fill_bf16(static_cast<size_t>(maxr) * heads, g, 1.0f);
  void* out = nullptr;
  CK(cudaMalloc(&out, static_cast<size_t>(maxr) * n * 2));
  float *state = nullptr, *dt = nullptr, *alog = nullptr;
  CK(cudaMalloc(&state, static_cast<size_t>(heads) * kd * kd * 4));
  CK(cudaMemset(state, 0, static_cast<size_t>(heads) * kd * kd * 4));
  std::vector<float> hv(static_cast<size_t>(heads) * kd, 0.1f);
  CK(cudaMalloc(&dt, hv.size() * 4));
  CK(cudaMemcpy(dt, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
  std::vector<float> ha(heads, -1.0f);
  CK(cudaMalloc(&alog, ha.size() * 4));
  CK(cudaMemcpy(alog, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice));
  int* npend = nullptr;
  CK(cudaMalloc(&npend, 4));
  CK(cudaMemset(npend, 0, 4));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  const int rows_list[] = {1, 2, 3, 4, 6, 8, 12, 16};
  std::vector<double> xs, ys;
  for (int R : rows_list) {
    const int reps = 400;
    for (int w = 0; w < 3; ++w)  // warm-up
      CK(mirage_glm53_kda_recurrent_span(qkv, 3LL * n, heads, f, f, n, b, b, heads, dt, alog, -5.0f, state, out, n,
                                         npend, R, 1, nullptr, s));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < reps; ++i)
      CK(mirage_glm53_kda_recurrent_span(qkv, 3LL * n, heads, f, f, n, b, b, heads, dt, alog, -5.0f, state, out, n,
                                         npend, R, 1, nullptr, s));
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = 1000.0 * ms / reps;
    std::printf("kda_bench: rows %d: %.2f us per launch (%.3f us per row)\n", R, us, us / R);
    xs.push_back(R);
    ys.push_back(us);
  }
  {  // least squares t = a + b R over every point
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const double m = static_cast<double>(xs.size());
    for (size_t i = 0; i < xs.size(); ++i) {
      sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i];
    }
    const double bb = (m * sxy - sx * sy) / (m * sxx - sx * sx), aa = (sy - bb * sx) / m;
    std::printf("kda_bench: fit t(R) = %.2f us + %.3f us x R (per-launch part, per-row part); phase 0: 32.2 us at 16\n",
                aa, bb);
  }
  {  // the conv and the gated norm at 16 rows (the chunk path's per-sub-span calls)
    void *conv_state = nullptr, *conv_w = nullptr, *conv_out = nullptr, *gate = nullptr, *normed = nullptr,
         *onorm = nullptr;
    CK(cudaMalloc(&conv_state, static_cast<size_t>(3) * 3 * n * 2 * 4));
    CK(cudaMemset(conv_state, 0, static_cast<size_t>(3) * 3 * n * 2 * 4));
    conv_w = dev_fill_bf16(static_cast<size_t>(3) * n * 4, g, 0.3f);
    CK(cudaMalloc(&conv_out, static_cast<size_t>(16) * 3 * n * 2));
    gate = dev_fill_bf16(static_cast<size_t>(16) * n, g, 1.0f);
    onorm = dev_fill_bf16(static_cast<size_t>(kd), g, 1.0f);
    CK(cudaMalloc(&normed, static_cast<size_t>(16) * n * 2));
    const int reps = 400;
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < reps; ++i)
      CK(mirage_glm53_kda_conv_span(qkv, qkv, npend, 16, 3 * n, conv_state, conv_w, conv_out, 1, nullptr, s));
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("kda_bench: conv_span 16 rows: %.2f us per launch\n", 1000.0 * ms / reps);
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < reps; ++i)
      CK(mirage_glm53_gated_rmsnorm_rows(out, gate, onorm, 1e-5f, normed, heads, 16, s));
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    std::printf("kda_bench: gated_rmsnorm 16 rows: %.2f us per launch\n", 1000.0 * ms / reps);
  }
  std::printf("kda_bench: done\n");
  return 0;
}

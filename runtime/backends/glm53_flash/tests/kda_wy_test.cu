// GPU parity & speed test for Wave 2 Chunk-32 WY Dual-TF32 KDA (MIRAGE_GLM53_KDA_WY=1):
// Verifies mirage_glm53_kda_recurrent_wy matches mirage_glm53_kda_recurrent_chunk to < 5e-4 rel-L2 on BOTH BF16
// output and FP32 rec_state across C in {128, 144, 512, 4096}, n_pend in {0, 3, 7}, and extreme lower/decay/L2 regimes.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/kda.h"

#define CK(x)                                                                              \
  do {                                                                                     \
    cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                               \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                        \
    }                                                                                      \
  } while (0)

namespace {

uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

template <class T>
T* dev_alloc(const std::vector<T>& h) {
  T* p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
  if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

struct WyCase {
  const char* name;
  int C;
  int np;
  float lower;
  float f_bias;
  float qk_scale;
};

}  // namespace

int main() {
  constexpr int heads = 16, D = 128, n = heads * D, ch = 3 * n;
  constexpr int Cmax = 4096, NPmax = 16;
  const WyCase cases[] = {
      {"C=128_np=0",       128, 0,  -5.0f,  0.0f,   1.0f},
      {"C=128_np=3",       128, 3,  -5.0f,  0.0f,   1.0f},
      {"C=144_np=0",       144, 0,  -5.0f,  0.0f,   1.0f},
      {"C=144_np=7",       144, 7, -10.0f,  0.0f,   1.0f},
      {"C=512_np=3",       512, 3,  -5.0f,  0.0f,   1.0f},
      {"C=512_np=7",       512, 7, -10.0f,  0.0f,   1.0f},
      {"C=512_slow_dec",   512, 0,  -5.0f, -6.0f,   1.0f},
      {"C=512_fast_dec",   512, 0, -20.0f,  6.0f,   1.0f},
      {"C=512_tiny_qk",    512, 0,  -5.0f,  0.0f,  1e-4f},
      {"C=512_large_qk",   512, 0,  -5.0f,  0.0f, 100.0f},
      {"C=4096_np=0",     4096, 0,  -5.0f,  0.0f,   1.0f},
      {"C=4096_np=7",     4096, 7, -10.0f,  0.0f,   1.0f},
  };

  const size_t ws_bytes = mirage_glm53_kda_wy_workspace_bytes(heads, Cmax);
  void* d_ws = nullptr;
  CK(cudaMalloc(&d_ws, ws_bytes));

  uint16_t *d_qp = nullptr, *d_qn = nullptr, *d_fp = nullptr, *d_fn = nullptr;
  uint16_t *d_bp = nullptr, *d_bn = nullptr, *d_out_ref = nullptr, *d_out_wy = nullptr;
  float *d_dtb = nullptr, *d_al = nullptr, *d_s_ref = nullptr, *d_s_wy = nullptr;
  int* d_np = nullptr;
  CK(cudaMalloc(&d_qp, static_cast<size_t>(NPmax) * ch * 2));
  CK(cudaMalloc(&d_qn, static_cast<size_t>(Cmax) * ch * 2));
  CK(cudaMalloc(&d_fp, static_cast<size_t>(NPmax) * n * 2));
  CK(cudaMalloc(&d_fn, static_cast<size_t>(Cmax) * n * 2));
  CK(cudaMalloc(&d_bp, static_cast<size_t>(NPmax) * heads * 2));
  CK(cudaMalloc(&d_bn, static_cast<size_t>(Cmax) * heads * 2));
  CK(cudaMalloc(&d_out_ref, static_cast<size_t>(Cmax) * n * 2));
  CK(cudaMalloc(&d_out_wy, static_cast<size_t>(Cmax) * n * 2));
  CK(cudaMalloc(&d_dtb, static_cast<size_t>(n) * 4));
  CK(cudaMalloc(&d_al, static_cast<size_t>(heads) * 4));
  CK(cudaMalloc(&d_s_ref, static_cast<size_t>(heads) * D * D * 4));
  CK(cudaMalloc(&d_s_wy, static_cast<size_t>(heads) * D * D * 4));
  CK(cudaMalloc(&d_np, 4));

  std::mt19937 rng(20261215);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int failures = 0;

  for (const WyCase& cs : cases) {
    std::vector<uint16_t> hqp(static_cast<size_t>(NPmax) * ch), hqn(static_cast<size_t>(cs.C) * ch);
    std::vector<uint16_t> hfp(static_cast<size_t>(NPmax) * n), hfn(static_cast<size_t>(cs.C) * n);
    std::vector<uint16_t> hbp(static_cast<size_t>(NPmax) * heads), hbn(static_cast<size_t>(cs.C) * heads);
    std::vector<float> hdtb(n), hal(heads), hs0(static_cast<size_t>(heads) * D * D);
    for (int t = 0; t < NPmax; ++t) {
      for (int i = 0; i < 2 * n; ++i) hqp[static_cast<size_t>(t) * ch + i] = f32_to_bf16(cs.qk_scale * nd(rng));
      for (int i = 2 * n; i < ch; ++i) hqp[static_cast<size_t>(t) * ch + i] = f32_to_bf16(nd(rng));
    }
    for (int t = 0; t < cs.C; ++t) {
      for (int i = 0; i < 2 * n; ++i) hqn[static_cast<size_t>(t) * ch + i] = f32_to_bf16(cs.qk_scale * nd(rng));
      for (int i = 2 * n; i < ch; ++i) hqn[static_cast<size_t>(t) * ch + i] = f32_to_bf16(nd(rng));
    }
    for (auto& v : hfp) v = f32_to_bf16(cs.f_bias + nd(rng));
    for (auto& v : hfn) v = f32_to_bf16(cs.f_bias + nd(rng));
    for (auto& v : hbp) v = f32_to_bf16(nd(rng));
    for (auto& v : hbn) v = f32_to_bf16(nd(rng));
    for (auto& v : hdtb) v = 0.2f * nd(rng);
    for (auto& v : hal) v = -0.3f + 0.2f * nd(rng);
    for (auto& v : hs0) v = 0.1f * nd(rng);

    CK(cudaMemcpy(d_qp, hqp.data(), hqp.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_qn, hqn.data(), hqn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fp, hfp.data(), hfp.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fn, hfn.data(), hfn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bp, hbp.data(), hbp.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bn, hbn.data(), hbn.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dtb, hdtb.data(), hdtb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_al, hal.data(), hal.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s_ref, hs0.data(), hs0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_s_wy, hs0.data(), hs0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_np, &cs.np, 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0x5a, static_cast<size_t>(cs.C) * n * 2));
    CK(cudaMemset(d_out_wy, 0x5a, static_cast<size_t>(cs.C) * n * 2));

    CK(mirage_glm53_kda_recurrent_chunk(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                        cs.lower, d_s_ref, d_out_ref, n, d_np, cs.C, nullptr));
    CK(mirage_glm53_kda_recurrent_wy(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                     cs.lower, d_s_wy, d_out_wy, n, d_np, cs.C, d_ws, ws_bytes, nullptr));
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> ho_ref(static_cast<size_t>(cs.C) * n), ho_wy(static_cast<size_t>(cs.C) * n);
    std::vector<float> hs_ref(hs0.size()), hs_wy(hs0.size());
    CK(cudaMemcpy(ho_ref.data(), d_out_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_wy.data(), d_out_wy, ho_wy.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs_ref.data(), d_s_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs_wy.data(), d_s_wy, hs_wy.size() * 4, cudaMemcpyDeviceToHost));

    double oe2 = 0.0, or2 = 0.0, se2 = 0.0, sr2 = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < ho_ref.size(); ++i) {
      if (ho_ref[i] == ho_wy[i]) ++exact;
      const double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
      const double d = a - b;
      oe2 += d * d;
      or2 += a * a;
    }
    for (size_t i = 0; i < hs_ref.size(); ++i) {
      const double d = static_cast<double>(hs_ref[i]) - static_cast<double>(hs_wy[i]);
      se2 += d * d;
      sr2 += static_cast<double>(hs_ref[i]) * static_cast<double>(hs_ref[i]);
    }
    const double o_rel = std::sqrt(oe2 / (or2 + 1e-30));
    const double s_rel = std::sqrt(se2 / (sr2 + 1e-30));
    const bool ok = std::isfinite(o_rel) && std::isfinite(s_rel) && o_rel < 5e-4 && s_rel < 5e-4;
    std::printf("%-16s C=%4d np=%d lower=%5.1f  O_relL2=%.3e (%.2f%% eq)  S_relL2=%.3e  %s\n",
                cs.name, cs.C, cs.np, cs.lower, o_rel, 100.0 * static_cast<double>(exact) / ho_ref.size(), s_rel,
                ok ? "ok" : "FAIL");
    if (!ok) ++failures;
  }

  // Timing comparison at C=4096, np=0 (1 layer x 16 heads)
  {
    int np0 = 0;
    CK(cudaMemcpy(d_np, &np0, 4, cudaMemcpyHostToDevice));
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    // Warmup
    CK(mirage_glm53_kda_recurrent_chunk(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                        -5.0f, d_s_ref, d_out_ref, n, d_np, Cmax, nullptr));
    CK(mirage_glm53_kda_recurrent_wy(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                     -5.0f, d_s_wy, d_out_wy, n, d_np, Cmax, d_ws, ws_bytes, nullptr));
    CK(cudaDeviceSynchronize());

    constexpr int iters = 5;
    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
      CK(mirage_glm53_kda_recurrent_chunk(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                          -5.0f, d_s_ref, d_out_ref, n, d_np, Cmax, nullptr));
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms_seq = 0.0f;
    CK(cudaEventElapsedTime(&ms_seq, t0, t1));
    ms_seq /= iters;

    CK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
      CK(mirage_glm53_kda_recurrent_wy(d_qp, d_qn, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb, d_al,
                                       -5.0f, d_s_wy, d_out_wy, n, d_np, Cmax, d_ws, ws_bytes, nullptr));
    CK(cudaEventRecord(t1));
    CK(cudaEventSynchronize(t1));
    float ms_wy = 0.0f;
    CK(cudaEventElapsedTime(&ms_wy, t0, t1));
    ms_wy /= iters;

    std::printf("C=4096 1-layer timing: kda_recurrent_chunk=%.2f ms, kda_recurrent_wy=%.2f ms (%.2fx speedup, "
                "34L est %.1f ms -> %.1f ms)\n",
                ms_seq, ms_wy, ms_seq / ms_wy, ms_seq * 34.0f, ms_wy * 34.0f);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
  }

  cudaFree(d_ws);
  cudaFree(d_qp); cudaFree(d_qn); cudaFree(d_fp); cudaFree(d_fn);
  cudaFree(d_bp); cudaFree(d_bn); cudaFree(d_out_ref); cudaFree(d_out_wy);
  cudaFree(d_dtb); cudaFree(d_al); cudaFree(d_s_ref); cudaFree(d_s_wy); cudaFree(d_np);
  std::printf("kda_wy_test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}

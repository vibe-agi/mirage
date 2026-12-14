// GLM fast prefill phase 2d, gate K2d (one GPU): mirage_glm53_moe_gemm with the shared-quantization gate / up kernel
// (MIRAGE_GLM53_MOE_QSHARE=1, gg_gate_up_qs) equals it without (gg_gate_up), byte for byte: the hq scratch (every
// group row's E4M3 SwiGLU, the whole buffer, both poisoned alike first) and the output [rows][hidden] FP32. With
// fp8t_test's gate (grouped == moe_rows spans, QSHARE off) this makes QSHARE on == moe_rows. The per-rank shape
// (inter 512, hidden 4096, top-8 of 32 experts + the shared one), activation scales that saturate E4M3 for a few
// elements, collapse 0 / 1, chunk sizes on and off the 16-row group boundary up to 4,096.
//   moe_qshare_test [--quick]      last line "moe_qshare_test: PASS|FAIL"
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/moe_gemm.h"

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

int failures = 0;

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

uint8_t e4m3(float f) {
  const __nv_fp8_e4m3 v(f);
  uint8_t b;
  std::memcpy(&b, &v, 1);
  if ((b & 0x7f) == 0x7f) b ^= 0x01;  // no NaN encodings
  return b;
}

template <class T>
T* dev(const std::vector<T>& h) {
  T* p = nullptr;
  CK(cudaMalloc(&p, h.size() * sizeof(T)));
  CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

bool same_dev(const void* a, const void* b, size_t bytes, const char* what, int rows, int collapse) {
  std::vector<uint8_t> x(bytes), y(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
  if (std::memcmp(x.data(), y.data(), bytes) == 0) return true;
  size_t i = 0;
  while (x[i] == y[i]) ++i;
  std::printf("FAIL rows %d collapse %d: %s differs (first byte %zu of %zu)\n", rows, collapse, what, i, bytes);
  ++failures;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  const int E = 32, I = 512, Hd = 4096, top = 8;
  const int Cmax = quick ? 1024 : 4096;
  std::mt19937 g(2026);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> uw(0.05f, 1.0f);
  // experts: gate_up [E][2I][Hd], down [E][Hd][I] E4M3; the shared expert likewise
  std::vector<uint8_t> gu(static_cast<size_t>(E) * 2 * I * Hd), dn(static_cast<size_t>(E) * Hd * I);
  for (auto& b : gu) b = e4m3(2.0f * nd(g));
  for (auto& b : dn) b = e4m3(2.0f * nd(g));
  std::vector<uint8_t> sgu(static_cast<size_t>(2) * I * Hd), sdn(static_cast<size_t>(Hd) * I);
  for (auto& b : sgu) b = e4m3(2.0f * nd(g));
  for (auto& b : sdn) b = e4m3(2.0f * nd(g));
  // scales [7][E]: w_gate, w_up, w_down, in_gate, in_up, in_down per expert; [6][0..1] the collapsed in-scales
  std::vector<float> sc(static_cast<size_t>(7) * E), ssc(6);
  for (int e = 0; e < E; ++e) {
    sc[0 * E + e] = 1e-3f * (1.0f + std::fabs(nd(g)));
    sc[1 * E + e] = 1e-3f * (1.0f + std::fabs(nd(g)));
    sc[2 * E + e] = 1e-3f * (1.0f + std::fabs(nd(g)));
    sc[3 * E + e] = 0.006f * (1.0f + 0.5f * std::fabs(nd(g)));  // |x| / 0.006 > 448 for a few x: satfinite
    sc[4 * E + e] = 0.006f * (1.0f + 0.5f * std::fabs(nd(g)));
    sc[5 * E + e] = 0.02f * (1.0f + 0.5f * std::fabs(nd(g)));
  }
  sc[6 * E + 0] = 0.008f;
  sc[6 * E + 1] = 0.03f;
  for (int i = 0; i < 6; ++i) ssc[i] = i < 3 ? 1e-3f * (1.0f + i) : 0.01f * (1.0f + i);
  // routing: top-8 distinct experts per token, positive weights
  std::vector<int> idx(static_cast<size_t>(Cmax) * top);
  std::vector<float> wt(static_cast<size_t>(Cmax) * top);
  std::vector<int> perm(E);
  for (int t = 0; t < Cmax; ++t) {
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), g);
    for (int k = 0; k < top; ++k) { idx[t * top + k] = perm[k]; wt[t * top + k] = uw(g); }
  }
  std::vector<uint16_t> xh(static_cast<size_t>(Cmax) * Hd);
  for (auto& v : xh) v = bf16_bits(nd(g));
  auto* dgu = dev(gu); auto* ddn = dev(dn); auto* dsgu = dev(sgu); auto* dsdn = dev(sdn);
  auto* dsc = dev(sc); auto* dssc = dev(ssc); auto* didx = dev(idx); auto* dwt = dev(wt); auto* dx = dev(xh);
  const int maxg = mirage_glm53_moe_gemm_max_groups(Cmax, top, E);
  int *g_ge, *g_pt, *g_ng, *g_cp, *g_scr;
  float *g_cc, *g_acc, *out0, *out1;
  uint8_t *hq0, *hq1;
  CK(cudaMalloc(&g_ge, static_cast<size_t>(maxg) * 4));
  CK(cudaMalloc(&g_pt, static_cast<size_t>(maxg) * 16 * 4));
  CK(cudaMalloc(&g_ng, 2 * 4));
  CK(cudaMalloc(&g_cp, static_cast<size_t>(Cmax) * (top + 1) * 4));
  CK(cudaMalloc(&g_cc, static_cast<size_t>(Cmax) * (top + 1) * 4));
  CK(cudaMalloc(&g_scr, static_cast<size_t>(3) * E * 4));
  CK(cudaMalloc(&g_acc, static_cast<size_t>(maxg) * 16 * Hd * 4));
  const size_t hqb = static_cast<size_t>(maxg) * 16 * I, outb = static_cast<size_t>(Cmax) * Hd * 4;
  CK(cudaMalloc(&hq0, hqb)); CK(cudaMalloc(&hq1, hqb));
  CK(cudaMalloc(&out0, outb)); CK(cudaMalloc(&out1, outb));
  const std::vector<int> rows_list = quick ? std::vector<int>{1, 17, 1024} : std::vector<int>{1, 2, 15, 16, 17, 100, 255, 1024, 4096};
  long long cases = 0;
  mirage_glm53_set_moe_eloop(0);
  for (int rows : rows_list) {
    if (rows > Cmax) continue;
    for (int collapse = 0; collapse < 2; ++collapse) {
      CK(mirage_glm53_moe_gemm_prep(didx, dwt, rows, top, E, collapse, dsc, dssc, maxg, g_scr, g_ge, g_pt, g_ng, g_cp,
                                    g_cc, nullptr));
      for (int qs = 0; qs < 2; ++qs) {
        mirage_glm53_set_moe_qshare(qs);
        uint8_t* hq = qs ? hq1 : hq0;
        float* out = qs ? out1 : out0;
        CK(cudaMemset(hq, 0x6b, hqb));
        CK(cudaMemset(out, 0x6b, outb));
        CK(mirage_glm53_moe_gemm(dx, rows, top, maxg, g_ge, g_pt, g_ng, g_cp, g_cc, dgu, ddn, dsc, E, I, Hd, dsgu, dsdn,
                                 dssc, collapse, 10.0f, hq, g_acc, out, nullptr));
        CK(cudaDeviceSynchronize());
      }
      same_dev(hq0, hq1, hqb, "hq (the whole scratch)", rows, collapse);
      same_dev(out0, out1, static_cast<size_t>(rows) * Hd * 4, "out", rows, collapse);
      ++cases;
    }
  }
  mirage_glm53_set_moe_qshare(0);
  std::printf("1 moe_gemm QSHARE on == off (hq and out, %d experts x inter %d x hidden %d, top %d): %lld cases, %d "
              "failures\n", E, I, Hd, top, cases, failures);
  long long eloop_cases = 0;
  for (int rows : rows_list) {
    if (rows > Cmax) continue;
    for (int collapse = 0; collapse < 2; ++collapse) {
      CK(mirage_glm53_moe_gemm_prep(didx, dwt, rows, top, E, collapse, dsc, dssc, maxg, g_scr, g_ge, g_pt, g_ng, g_cp,
                                    g_cc, nullptr));
      for (int el = 0; el < 2; ++el) {
        mirage_glm53_set_moe_eloop(el);
        uint8_t* hq = el ? hq1 : hq0;
        float* out = el ? out1 : out0;
        CK(cudaMemset(hq, 0x6b, hqb));
        CK(cudaMemset(out, 0x6b, outb));
        CK(mirage_glm53_moe_gemm(dx, rows, top, maxg, g_ge, g_pt, g_ng, g_cp, g_cc, dgu, ddn, dsc, E, I, Hd, dsgu, dsdn,
                                 dssc, collapse, 10.0f, hq, g_acc, out, nullptr));
        CK(cudaDeviceSynchronize());
      }
      same_dev(hq0, hq1, hqb, "hq eloop (the whole scratch)", rows, collapse);
      same_dev(out0, out1, static_cast<size_t>(rows) * Hd * 4, "out eloop", rows, collapse);
      ++eloop_cases;
    }
  }
  mirage_glm53_set_moe_eloop(1);
  std::printf("2 moe_gemm ELOOP on == legacy off (hq and out): %lld cases, %d failures\n", eloop_cases, failures);
  std::printf("moe_qshare_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

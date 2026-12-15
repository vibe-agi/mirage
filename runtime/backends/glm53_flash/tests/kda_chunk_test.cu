// GPU bit-exactness test for Prefill #1 (register-resident chunk KDA + n_pend > 0 multi-turn flush):
// Verifies mirage_glm53_kda_conv_chunk (in-place out_new == x_new) + mirage_glm53_kda_recurrent_chunk + chunk-wide
// mirage_glm53_gated_rmsnorm_rows equals the 16-row kda_conv_span / kda_recurrent_span / gated_rmsnorm_rows baseline
// BYTE FOR BYTE (output, conv_state, and rec_state) across n_pend in {0, 1, 3, 7, 16} and C up to 4096.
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

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

namespace {

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

template <class T>
T* dev_alloc(const std::vector<T>& h) {
  T* p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(1, h.size()) * sizeof(T)));
  if (!h.empty()) CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

bool eq_dev(const void* a, const void* b, size_t bytes, const char* what, int np, int C, int& failures) {
  std::vector<uint8_t> ha(bytes), hb(bytes);
  CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
  if (std::memcmp(ha.data(), hb.data(), bytes) == 0) return true;
  size_t i = 0;
  while (ha[i] == hb[i]) ++i;
  std::printf("FAIL np=%d C=%d %s differs at byte %zu / %zu\n", np, C, what, i, bytes);
  ++failures;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  const int heads = 16, D = 128, n = heads * D, ch = 3 * n;
  const int Cmax = quick ? 512 : 4096;
  const int NPmax = 16;
  std::mt19937 rng(20261215);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<uint16_t> conv_w(4 * ch), conv_s0(4 * ch), o_norm(D);
  std::vector<uint16_t> x_pend(static_cast<size_t>(NPmax) * ch), x_new(static_cast<size_t>(Cmax) * ch);
  std::vector<uint16_t> f_pend(static_cast<size_t>(NPmax) * n), f_new(static_cast<size_t>(Cmax) * n);
  std::vector<uint16_t> b_pend(static_cast<size_t>(NPmax) * heads), b_new(static_cast<size_t>(Cmax) * heads);
  std::vector<uint16_t> g_new(static_cast<size_t>(Cmax) * n);
  std::vector<float> dt_bias(n), a_log(heads), rec_s0(static_cast<size_t>(heads) * D * D);
  for (auto& v : conv_w) v = bf16_bits(0.4f * nd(rng));
  for (auto& v : conv_s0) v = bf16_bits(nd(rng));
  for (auto& v : o_norm) v = bf16_bits(1.0f + 0.1f * nd(rng));
  for (auto& v : x_pend) v = bf16_bits(nd(rng));
  for (auto& v : x_new) v = bf16_bits(nd(rng));
  for (auto& v : f_pend) v = bf16_bits(nd(rng));
  for (auto& v : f_new) v = bf16_bits(nd(rng));
  for (auto& v : b_pend) v = bf16_bits(nd(rng));
  for (auto& v : b_new) v = bf16_bits(nd(rng));
  for (auto& v : g_new) v = bf16_bits(nd(rng));
  for (auto& v : dt_bias) v = 0.2f * nd(rng);
  for (auto& v : a_log) v = -0.5f + 0.2f * nd(rng);
  for (auto& v : rec_s0) v = 0.1f * nd(rng);

  auto* d_cw = dev_alloc(conv_w);
  auto* d_on = dev_alloc(o_norm);
  auto* d_xp = dev_alloc(x_pend);
  auto* d_xn0 = dev_alloc(x_new);
  auto* d_fp = dev_alloc(f_pend);
  auto* d_fn = dev_alloc(f_new);
  auto* d_bp = dev_alloc(b_pend);
  auto* d_bn = dev_alloc(b_new);
  auto* d_gn = dev_alloc(g_new);
  auto* d_dtb = dev_alloc(dt_bias);
  auto* d_al = dev_alloc(a_log);

  uint16_t *d_xn_chk = nullptr, *d_conv_out = nullptr, *d_core = nullptr;
  uint16_t *d_cs_ref = nullptr, *d_cs_chk = nullptr, *d_out_ref = nullptr, *d_out_chk = nullptr;
  float *d_rs_ref = nullptr, *d_rs_chk = nullptr;
  int* d_np = nullptr;
  CK(cudaMalloc(&d_xn_chk, x_new.size() * 2));
  CK(cudaMalloc(&d_conv_out, static_cast<size_t>(32) * ch * 2));
  CK(cudaMalloc(&d_core, static_cast<size_t>(16) * n * 2));
  CK(cudaMalloc(&d_cs_ref, conv_s0.size() * 2));
  CK(cudaMalloc(&d_cs_chk, conv_s0.size() * 2));
  CK(cudaMalloc(&d_rs_ref, rec_s0.size() * 4));
  CK(cudaMalloc(&d_rs_chk, rec_s0.size() * 4));
  CK(cudaMalloc(&d_out_ref, static_cast<size_t>(Cmax) * n * 2));
  CK(cudaMalloc(&d_out_chk, static_cast<size_t>(Cmax) * n * 2));
  CK(cudaMalloc(&d_np, 4));

  const std::vector<int> c_list = quick ? std::vector<int>{1, 15, 16, 17, 65, 512}
                                        : std::vector<int>{1, 15, 16, 17, 65, 256, 1024, 4096};
  const float lower = -10.0f, eps = 1e-6f;
  int failures = 0, cases = 0;

  for (int np : {0, 1, 3, 7, 16}) {
    CK(cudaMemcpy(d_np, &np, 4, cudaMemcpyHostToDevice));
    for (int C : c_list) {
      CK(cudaMemcpy(d_cs_ref, conv_s0.data(), conv_s0.size() * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_cs_chk, conv_s0.data(), conv_s0.size() * 2, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_rs_ref, rec_s0.data(), rec_s0.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_rs_chk, rec_s0.data(), rec_s0.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_xn_chk, d_xn0, static_cast<size_t>(C) * ch * 2, cudaMemcpyDeviceToDevice));
      CK(cudaMemset(d_out_ref, 0x5a, static_cast<size_t>(C) * n * 2));
      CK(cudaMemset(d_out_chk, 0x5a, static_cast<size_t>(C) * n * 2));

      // 16-row span baseline (ss == 0 flushes np pending rows; ss > 0 passes nullptr).
      const int nsub = (C + 15) / 16;
      for (int ss = 0; ss < nsub; ++ss) {
        const long long off = static_cast<long long>(ss) * 16;
        const int R = std::min(16, C - ss * 16);
        const int* np_ptr = ss == 0 ? d_np : nullptr;
        CK(mirage_glm53_kda_conv_span(d_xp, d_xn0 + off * ch, np_ptr, R, ch, d_cs_ref, d_cw, d_conv_out, 1, nullptr,
                                      nullptr));
        CK(mirage_glm53_kda_recurrent_span(d_conv_out, ch, heads, d_fp, d_fn + off * n, n, d_bp, d_bn + off * heads,
                                           heads, d_dtb, d_al, lower, d_rs_ref, d_core, n, np_ptr, R, 1, nullptr,
                                           nullptr));
        CK(mirage_glm53_gated_rmsnorm_rows(d_core, d_gn + off * n, d_on, eps, d_out_ref + off * n, heads, R, nullptr));
      }

      // Single-launch register-resident chunk path (in-place conv + chunk recurrence + in-place gated norm).
      CK(mirage_glm53_kda_conv_chunk(d_xp, d_xn_chk, d_np, C, ch, d_cs_chk, d_cw, d_conv_out, d_xn_chk, nullptr));
      CK(mirage_glm53_kda_recurrent_chunk(d_conv_out, d_xn_chk, ch, heads, d_fp, d_fn, n, d_bp, d_bn, heads, d_dtb,
                                          d_al, lower, d_rs_chk, d_out_chk, n, d_np, C, nullptr));
      CK(mirage_glm53_gated_rmsnorm_rows(d_out_chk, d_gn, d_on, eps, d_out_chk, heads, C, nullptr));
      CK(cudaDeviceSynchronize());

      eq_dev(d_out_ref, d_out_chk, static_cast<size_t>(C) * n * 2, "out", np, C, failures);
      eq_dev(d_cs_ref, d_cs_chk, conv_s0.size() * 2, "conv_state", np, C, failures);
      eq_dev(d_rs_ref, d_rs_chk, rec_s0.size() * 4, "rec_state", np, C, failures);
      ++cases;
    }
  }
  std::printf("kda_chunk_test: %d cases, %d failures (%s)\n", cases, failures, failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

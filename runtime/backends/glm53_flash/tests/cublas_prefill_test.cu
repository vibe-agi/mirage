// GPU parity test for Wave 2 cuBLAS prefill projections (MIRAGE_GLM53_CUBLAS_PREFILL=1):
// Verifies mirage_glm53_deq_fp8_to_bf16 + glm53_cublas::{w8a16_gemm,bf16_gemm} matches gemm_exact.cu to < 1e-3 rel-L2
// across GLM-5.3 KDA, DSA, o_proj (out_f32=1), router (BF16->FP32), row_scale (l.qkv 6144x4096 row-tiled), and small-K.
#include <cublas_v2.h>
#include <cuda_bf16.h>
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

#include "mirage/backends/glm53_flash/cublas_prefill.h"
#include "mirage/backends/glm53_flash/gemm_exact.h"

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

struct ShapeCase {
  const char* name;
  int rows, k, n;
  bool fp8;
  bool row_scale;
  int out_f32;
};

}  // namespace

int main() {
  glm53_cublas::Context ctx;
  std::string err;
  if (!ctx.init(nullptr, &err)) {
    std::printf("FAIL: cublas init failed: %s\n", err.c_str());
    return 2;
  }

  const ShapeCase cases[] = {
      {"KDA_qkv_rowscale_tiled", 512, 4096, 6144, true, true, 0},
      {"KDA_b_proj_narrow",      512, 4096,   16, true, false, 0},
      {"KDA_g_b_smallK",         512,  128, 2048, true, false, 0},
      {"KDA_f_b_bf16_smallK",    512,  128, 2048, false, false, 0},
      {"KDA_o_proj_f32",         512, 2048, 4096, true, false, 1},
      {"DSA_q_b_bf16out",        256, 1536, 4096, true, false, 0},
      {"DSA_o_proj_f32_tiled",   256, 4096, 4096, true, false, 1},
      {"Router_bf16_f32",        512, 4096,  128, false, false, 1},
      {"NonMult16_rows",         273, 4096, 1536, true, false, 0},
  };

  constexpr size_t kWsBytes = 64ULL << 20;
  void* d_ws = nullptr;
  CK(cudaMalloc(&d_ws, kWsBytes));

  std::mt19937 rng(20261215);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  int failures = 0;

  for (const ShapeCase& cs : cases) {
    std::vector<uint16_t> hx(static_cast<size_t>(cs.rows) * cs.k);
    for (auto& v : hx) v = f32_to_bf16(0.5f * nd(rng));
    uint16_t* dx = dev_alloc(hx);

    void* dw = nullptr;
    float* drs = nullptr;
    float sc = 0.03125f;
    if (cs.fp8) {
      std::vector<uint8_t> hw(static_cast<size_t>(cs.n) * cs.k);
      // Avoid FP8 NaN (0x7f, 0xff) by choosing valid E4M3 encodings across full sign/exp/mantissa range.
      for (auto& b : hw) {
        uint8_t v = static_cast<uint8_t>(rng() & 0xffu);
        if ((v & 0x7fu) == 0x7fu) v &= 0xfdu;
        b = v;
      }
      dw = dev_alloc(hw);
      if (cs.row_scale) {
        std::vector<float> hrs(cs.n);
        for (auto& s : hrs) s = 0.01f + 0.05f * std::fabs(nd(rng));
        drs = dev_alloc(hrs);
      }
    } else {
      std::vector<uint16_t> hw(static_cast<size_t>(cs.n) * cs.k);
      for (auto& v : hw) v = f32_to_bf16(0.25f * nd(rng));
      dw = dev_alloc(hw);
    }

    const size_t elems = static_cast<size_t>(cs.rows) * cs.n;
    const size_t obytes = elems * (cs.out_f32 ? 4ULL : 2ULL);
    void *dy_ref = nullptr, *dy_blas = nullptr;
    CK(cudaMalloc(&dy_ref, obytes));
    CK(cudaMalloc(&dy_blas, obytes));
    CK(cudaMemset(dy_ref, 0, obytes));
    CK(cudaMemset(dy_blas, 0, obytes));

    if (cs.fp8) {
      CK(mirage_glm53_w8a16_gemm_exact(dx, cs.k, cs.rows, cs.k, dw, drs, drs ? 0.0f : sc, cs.n, dy_ref, cs.n,
                                       cs.out_f32, nullptr));
      glm53_cublas::w8a16_gemm(ctx, dx, cs.k, cs.rows, cs.k, dw, drs, drs ? 0.0f : sc, cs.n, dy_blas, cs.n,
                               cs.out_f32, d_ws, kWsBytes, nullptr);
    } else {
      CK(mirage_glm53_bf16_gemm_exact(dx, cs.k, cs.rows, cs.k, dw, cs.n, dy_ref, cs.n, cs.out_f32, nullptr));
      glm53_cublas::bf16_gemm(ctx, dx, cs.k, cs.rows, cs.k, dw, cs.n, dy_blas, cs.n, cs.out_f32);
    }
    CK(cudaDeviceSynchronize());

    double e2 = 0.0, r2 = 0.0, max_abs = 0.0;
    if (cs.out_f32) {
      std::vector<float> a(elems), b(elems);
      CK(cudaMemcpy(a.data(), dy_ref, obytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), dy_blas, obytes, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < elems; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        e2 += d * d;
        r2 += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        max_abs = std::max(max_abs, std::fabs(d));
      }
    } else {
      std::vector<uint16_t> a(elems), b(elems);
      CK(cudaMemcpy(a.data(), dy_ref, obytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), dy_blas, obytes, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < elems; ++i) {
        const double va = bf16_to_f32(a[i]), vb = bf16_to_f32(b[i]);
        const double d = va - vb;
        e2 += d * d;
        r2 += va * va;
        max_abs = std::max(max_abs, std::fabs(d));
      }
    }
    const double rel = std::sqrt(e2 / (r2 + 1e-30));
    const double tol = cs.out_f32 ? 1e-5 : 1e-3;
    const bool ok = std::isfinite(rel) && rel < tol;
    std::printf("%-24s rows=%4d k=%4d n=%4d %s out=%s relL2=%.3e max_abs=%.3e %s\n", cs.name, cs.rows, cs.k, cs.n,
                cs.fp8 ? (cs.row_scale ? "fp8-rs" : "fp8-sc") : "bf16  ", cs.out_f32 ? "f32 " : "bf16", rel, max_abs,
                ok ? "ok" : "FAIL");
    if (!ok) ++failures;

    cudaFree(dx);
    cudaFree(dw);
    if (drs) cudaFree(drs);
    cudaFree(dy_ref);
    cudaFree(dy_blas);
  }

  cudaFree(d_ws);
  ctx.shutdown();
  std::printf("cublas_prefill_test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}

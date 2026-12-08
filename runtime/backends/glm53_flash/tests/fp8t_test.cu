// Gate for cuda/fp8t.cu against a host recomputation of the stated numerics (FP64 sums of the exact operands):
//   w8a16: y = x . bf16_rn(float(w8) * s)          (operands exact; only the summation order differs)
//   w8a8:  y = (q . w8) * s_in * s_w, q = e4m3_rn(x / s_in) (q recomputed on the host with the same rounding)
//   moe:   gate / up / SwiGLU / down per slot, weighted sum (host FP64 with the same BF16 / E4M3 roundings); the
//          staged gate / up (MIRAGE_GLM53_MOE_SMEM, the default) == the unstaged one bitwise at 1 .. 16 rows
// Bound: |dev - host| <= 1e-3 * (sum |terms|) + 1e-6 (FP32 accumulation of up to 4096 terms; BF16 outputs add one
// BF16 rounding). Also times the kernels at decode shapes (--time).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/bf16_gemv.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "mirage/backends/glm53_flash/glue.h"
#include "mirage/backends/glm53_flash/moe_gemm.h"
#include "mirage/backends/glm53_flash/sparse_mla.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float bf16_to_f(std::uint16_t b) { std::uint32_t u = static_cast<std::uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static std::uint16_t f_to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
static float bf16r(float f) { return bf16_to_f(f_to_bf16(f)); }
static float e4m3_to_f(std::uint8_t v) { __nv_fp8_e4m3 t; std::memcpy(&t, &v, 1); return static_cast<float>(t); }
static std::uint8_t f_to_e4m3(float f) { __nv_fp8_e4m3 t(f); std::uint8_t v; std::memcpy(&v, &t, 1); return v; }  // rn, satfinite

template <class T> T* dev(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T))); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> host(const T* p, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

static int fails = 0;

// Streaming-read ceiling: every thread sums 16-byte loads over a strided range (no reuse).
__global__ void stream_read(const uint4* __restrict__ p, long long n16, unsigned* __restrict__ sink) {
  unsigned acc = 0;
  for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n16; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678U) *sink = acc;
}
static void check(const char* what, double dev_v, double ref, double mag) {
  const double tol = 1e-3 * mag + 1e-6;
  if (!(std::fabs(dev_v - ref) <= tol)) { if (fails < 10) std::printf("  FAIL %s: dev %.8g ref %.8g (tol %.3g)\n", what, dev_v, ref, tol); ++fails; }
}

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto rand_fp8 = [&](size_t n, float sd) { std::vector<std::uint8_t> v(n); for (auto& x : v) x = f_to_e4m3(nd(rng) * sd); return v; };
  auto rand_bf16 = [&](size_t n, float sd) { std::vector<std::uint16_t> v(n); for (auto& x : v) x = f_to_bf16(nd(rng) * sd); return v; };

  // ---------------------------------------------------------------- w8a16, rows 1 and 3, per-row and scalar scale
  for (auto [rows, N] : {std::pair{1, 6144}, std::pair{3, 6144}, std::pair{1, 512}, std::pair{1, 128}, std::pair{2, 16}}) {
    const int K = 4096;
    auto w = rand_fp8(static_cast<size_t>(N) * K, 64.0f);
    auto x = rand_bf16(static_cast<size_t>(rows) * K, 1.0f);
    std::vector<float> rs(N);
    for (int n = 0; n < N; ++n) rs[n] = 1e-3f * (1 + n % 3);
    std::uint8_t* dw = dev(w); std::uint16_t* dx = dev(x); float* drs = dev(rs);
    float* dy; CK(cudaMalloc(&dy, rows * N * 4));
    CK(mirage_glm53_w8a16_gemv(dx, K, rows, K, dw, drs, 0.0f, N, dy, N, 1, nullptr));
    auto y = host(dy, static_cast<size_t>(rows) * N);
    for (int r = 0; r < rows; ++r)
      for (int n = 0; n < N; n += (N > 512 ? 97 : 3)) {
        double ref = 0, mag = 0;
        for (int k = 0; k < K; ++k) {
          const double t = static_cast<double>(bf16r(e4m3_to_f(w[static_cast<size_t>(n) * K + k]) * rs[n])) * bf16_to_f(x[r * K + k]);
          ref += t; mag += std::fabs(t);
        }
        check("w8a16", y[r * N + n], ref, mag);
      }
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(drs)); CK(cudaFree(dy));
  }
  std::printf("w8a16: %s\n", fails ? "FAIL" : "PASS");
  // ---------------------------------------------------------------- bf16 GEMV (split-K for small N), FP32 out
  for (auto [N, K] : {std::pair{288, 4096}, std::pair{128, 4096}, std::pair{2048, 128}}) {
    auto w = rand_bf16(static_cast<size_t>(N) * K, 0.05f);
    auto x = rand_bf16(K, 1.0f);
    std::uint16_t* dw = dev(w); std::uint16_t* dx = dev(x);
    float* dy; CK(cudaMalloc(&dy, N * 4));
    CK(mirage_glm53_bf16_gemv(dx, K, 1, K, dw, N, dy, N, 1, nullptr));
    auto y = host(dy, N);
    for (int n = 0; n < N; n += 5) {
      double ref = 0, mag = 0;
      for (int k = 0; k < K; ++k) { const double t = static_cast<double>(bf16_to_f(w[static_cast<size_t>(n) * K + k])) * bf16_to_f(x[k]); ref += t; mag += std::fabs(t); }
      check("bf16", y[n], ref, mag);
    }
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
  }
  std::printf("bf16 gemv: %s\n", fails ? "FAIL" : "PASS");

  // ---------------------------------------------------------------- act quant + w8a8, rows 2
  {
    const int rows = 2, K = 4096, N = 1024;
    const float s_in = 0.0061f, s_w = 0.0004f;
    auto w = rand_fp8(static_cast<size_t>(N) * K, 64.0f);
    auto x = rand_bf16(static_cast<size_t>(rows) * K, 1.0f);
    std::uint8_t* dw = dev(w); std::uint16_t* dx = dev(x);
    std::uint8_t* dq; CK(cudaMalloc(&dq, rows * K));
    float* dy; CK(cudaMalloc(&dy, rows * N * 4));
    CK(mirage_glm53_act_quant_static(dx, K, rows, K, s_in, dq, K, nullptr));
    CK(mirage_glm53_w8a8_gemv(dq, K, rows, K, dw, s_in, s_w, N, dy, N, 1, nullptr));
    auto q = host(dq, static_cast<size_t>(rows) * K);
    auto y = host(dy, static_cast<size_t>(rows) * N);
    const float inv = 1.0f / s_in;
    for (int i = 0; i < rows * K; ++i)
      if (q[i] != f_to_e4m3(bf16_to_f(x[i]) * inv)) { if (fails < 10) std::printf("  FAIL quant %d\n", i); ++fails; }
    for (int r = 0; r < rows; ++r)
      for (int n = 0; n < N; n += 31) {
        double ref = 0, mag = 0;
        for (int k = 0; k < K; ++k) {
          const double t = static_cast<double>(e4m3_to_f(q[r * K + k])) * e4m3_to_f(w[static_cast<size_t>(n) * K + k]);
          ref += t; mag += std::fabs(t);
        }
        check("w8a8", y[r * N + n], ref * s_in * s_w, mag * s_in * s_w);
      }
    CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dq)); CK(cudaFree(dy));
  }
  std::printf("w8a8: %s\n", fails ? "FAIL" : "PASS");

  // ------------------------------------------------- multi-matrix launch == the lone calls (bitwise), FP8 and BF16
  {
    const int K = 4096, rows = 3;
    const int ns[3] = {6144, 16, 128};
    auto x = rand_bf16(static_cast<size_t>(rows) * K, 1.0f);
    std::uint16_t* dx = dev(x);
    std::vector<std::uint8_t*> w8(3);
    std::vector<std::uint16_t*> w16(3);
    std::vector<float*> y1(3), y2(3);
    std::vector<float> rs(6144);
    for (auto& v : rs) v = 0.001f + 1e-6f * static_cast<float>(&v - rs.data());
    float* drs = dev(rs);
    for (int i = 0; i < 3; ++i) {
      w8[i] = dev(rand_fp8(static_cast<size_t>(ns[i]) * K, 32.0f));
      w16[i] = dev(rand_bf16(static_cast<size_t>(ns[i]) * K, 0.02f));
      CK(cudaMalloc(&y1[i], static_cast<size_t>(rows) * ns[i] * 4));
      CK(cudaMalloc(&y2[i], static_cast<size_t>(rows) * ns[i] * 4));
    }
    int diffs = 0;
    for (int fp8 = 0; fp8 < 2; ++fp8) {
      mirage_glm53_gemv_seg seg[3];
      for (int i = 0; i < 3; ++i) {
        const int f32 = i == 1;
        seg[i] = {fp8 ? static_cast<const void*>(w8[i]) : static_cast<const void*>(w16[i]), (fp8 && i == 0) ? drs : nullptr,
                  0.0005f, ns[i], y2[i], ns[i], f32};
        if (fp8) CK(mirage_glm53_w8a16_gemv(dx, K, rows, K, w8[i], i == 0 ? drs : nullptr, 0.0005f, ns[i], y1[i], ns[i], f32, nullptr));
        else CK(mirage_glm53_bf16_gemv(dx, K, rows, K, w16[i], ns[i], y1[i], ns[i], f32, nullptr));
      }
      if (fp8) CK(mirage_glm53_w8a16_gemv_multi(dx, K, rows, K, seg, 3, nullptr));
      else CK(mirage_glm53_bf16_gemv_multi(dx, K, rows, K, seg, 3, nullptr));
      CK(cudaDeviceSynchronize());
      for (int i = 0; i < 3; ++i) {
        const size_t bytes = static_cast<size_t>(rows) * ns[i] * (i == 1 ? 4 : 2);
        auto a1 = host(reinterpret_cast<std::uint8_t*>(y1[i]), bytes), a2 = host(reinterpret_cast<std::uint8_t*>(y2[i]), bytes);
        if (std::memcmp(a1.data(), a2.data(), bytes) != 0) ++diffs;
      }
    }
    std::printf("gemv multi: segments differing from the lone calls: %d of 6 (want 0)\n", diffs);
    if (diffs) ++fails;
  }

  // ------------------------------------------------- router + union in one kernel == router, then moe_prep
  {
    const int E = 288, top = 8;
    int diffs = 0;
    for (int rows : {1, 3, 16}) {
      std::vector<float> lg(static_cast<size_t>(rows) * E), bias(E);
      std::normal_distribution<float> nd(0.0f, 2.0f);
      for (auto& v : lg) v = nd(rng);
      for (auto& v : bias) v = 0.1f * nd(rng);
      float *dl = dev(lg), *db = dev(bias), *w1, *w2, *sw1, *sw2;
      int *i1, *i2, *se1, *se2, *n1, *n2;
      CK(cudaMalloc(&w1, rows * top * 4)); CK(cudaMalloc(&w2, rows * top * 4));
      CK(cudaMalloc(&i1, rows * top * 4)); CK(cudaMalloc(&i2, rows * top * 4));
      CK(cudaMalloc(&sw1, 129 * 16 * 4)); CK(cudaMalloc(&sw2, 129 * 16 * 4));
      CK(cudaMalloc(&se1, 129 * 4)); CK(cudaMalloc(&se2, 129 * 4)); CK(cudaMalloc(&n1, 4)); CK(cudaMalloc(&n2, 4));
      CK(mirage_glm53_router(dl, db, rows, E, top, 2.5f, i1, w1, nullptr));
      CK(mirage_glm53_moe_prep(i1, w1, rows, top, E, 1, se1, sw1, n1, nullptr));
      CK(mirage_glm53_router_union(dl, db, rows, E, top, 2.5f, i2, w2, se2, sw2, n2, nullptr, nullptr));
      CK(cudaDeviceSynchronize());
      const int ns = host(n1, 1)[0];
      diffs += ns != host(n2, 1)[0];
      diffs += host(se1, ns) != host(se2, ns);
      diffs += host(sw1, 129 * 16) != host(sw2, 129 * 16);
      diffs += host(i1, rows * top) != host(i2, rows * top);
    }
    std::printf("router union: mismatches vs router + moe_prep: %d (want 0)\n", diffs);
    if (diffs) ++fails;
  }

  // ------------------------------------------------- sparse MLA: the BF16-MMA attend vs the FP32-FMA one (3 rows)
  {
    const int heads = 16, rows = 3, n = 2051, T = 6000;
    auto q = rand_bf16(static_cast<size_t>(rows) * heads * 256, 1.0f);
    auto kvb = rand_bf16(static_cast<size_t>(heads) * 512 * 512, 0.05f);
    auto lat = rand_bf16(static_cast<size_t>(T) * 512, 1.0f);
    std::vector<int> tk(static_cast<size_t>(rows) * n);
    std::mt19937 tr(3);
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < n; ++i) tk[r * n + i] = (i % 97 == 5) ? -1 : static_cast<int>(tr() % T);
    std::uint16_t *dq = dev(q), *dkvb = dev(kvb), *dlat = dev(lat);
    int* dtk = dev(tk);
    void* scr; CK(cudaMalloc(&scr, rows * mirage_glm53_sparse_mla_scratch_bytes(heads, n)));
    std::uint16_t *o1, *o2;
    CK(cudaMalloc(&o1, rows * heads * 256 * 2)); CK(cudaMalloc(&o2, rows * heads * 256 * 2));
    CK(mirage_glm53_sparse_mla_rows_impl(dq, rows, heads, dkvb, 0, dlat, dtk, n, scr, o1, 1, nullptr, nullptr));
    CK(mirage_glm53_sparse_mla_rows_impl(dq, rows, heads, dkvb, 0, dlat, dtk, n, scr, o2, 0, nullptr, nullptr));
    CK(cudaDeviceSynchronize());
    auto a1 = host(o1, rows * heads * 256), a2 = host(o2, rows * heads * 256);
    double mx = 0, mag = 0, se = 0;
    for (size_t i = 0; i < a1.size(); ++i) {
      const double x = bf16_to_f(a1[i]), y = bf16_to_f(a2[i]);
      mx = std::max(mx, std::fabs(x - y)); mag = std::max(mag, std::fabs(x)); se += (x - y) * (x - y);
    }
    std::printf("sparse mla mma vs fma: max |d| %.3g (max |out| %.3g), rms %.3g\n", mx, mag, std::sqrt(se / a1.size()));
    if (mx > 0.03 * mag) { std::printf("  FAIL sparse mla mma\n"); ++fails; }
    if (timing) {
      cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
      for (int fm = 0; fm < 2; ++fm) {
        for (int i = 0; i < 10; ++i) mirage_glm53_sparse_mla_rows_impl(dq, rows, heads, dkvb, 0, dlat, dtk, n, scr, o1, fm, nullptr, nullptr);
        CK(cudaEventRecord(ea));
        for (int i = 0; i < 100; ++i) mirage_glm53_sparse_mla_rows_impl(dq, rows, heads, dkvb, 0, dlat, dtk, n, scr, o1, fm, nullptr, nullptr);
        CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb));
        float ms; CK(cudaEventElapsedTime(&ms, ea, eb));
        std::printf("sparse mla %d rows (%s): %.1f us\n", rows, fm ? "fma" : "mma", 1000.0 * ms / 100);
      }
    }
  }

  // ------------------------------------------------- fused MoE: R rows x (8 routed) + shared, inter 512 (union slots)
  {
    const int E = 288, I = 512, Hd = 4096, top = 8, R = 4;
    auto gu = rand_fp8(static_cast<size_t>(E) * 2 * I * Hd, 32.0f);
    auto dn = rand_fp8(static_cast<size_t>(E) * Hd * I, 32.0f);
    auto sgu = rand_fp8(static_cast<size_t>(2) * I * Hd, 32.0f);
    auto sdn = rand_fp8(static_cast<size_t>(Hd) * I, 32.0f);
    std::vector<float> sc(6 * E + 2), ssc = {0.0004f, 0.0005f, 0.0006f, 0.006f, 0.007f, 0.02f};
    for (int e = 0; e < E; ++e) {
      sc[e] = 0.0003f + 1e-6f * e; sc[E + e] = 0.0004f; sc[2 * E + e] = 0.0005f;
      sc[3 * E + e] = 0.005f + 1e-5f * (e % 7); sc[4 * E + e] = 0.006f; sc[5 * E + e] = 0.03f;
    }
    sc[6 * E] = 0.007f; sc[6 * E + 1] = 0.03f;
    // rows share some experts (5, 17, 100 in several rows) and differ in others; top-k order is not ascending
    std::vector<int> idx = {5, 17, 288 - 1, 100, 3, 64, 200, 150,
                            17, 5, 9, 100, 250, 64, 31, 2,
                            100, 120, 5, 7, 8, 17, 260, 3,
                            1, 2, 3, 4, 5, 6, 7, 100};
    std::vector<float> wt = {0.4f, 0.35f, 0.3f, 0.3f, 0.25f, 0.2f, 0.2f, 0.1f,
                             0.5f, 0.3f, 0.3f, 0.2f, 0.2f, 0.2f, 0.15f, 0.15f,
                             0.6f, 0.4f, 0.3f, 0.2f, 0.2f, 0.1f, 0.1f, 0.1f,
                             0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};
    auto x = rand_bf16(static_cast<size_t>(R) * Hd, 1.0f);
    std::uint8_t *dgu = dev(gu), *ddn = dev(dn), *dsgu = dev(sgu), *dsdn = dev(sdn);
    float *dsc = dev(sc), *dssc = dev(ssc), *dwt = dev(wt);
    int* didx = dev(idx);
    std::uint16_t* dx = dev(x);
    const int max_slots = R * top + 1;
    std::uint8_t* hq; CK(cudaMalloc(&hq, static_cast<size_t>(129) * 16 * I));
    float* dout; CK(cudaMalloc(&dout, static_cast<size_t>(R) * Hd * 4));
    float* dout1; CK(cudaMalloc(&dout1, static_cast<size_t>(Hd) * 4));
    int *sexp, *nsl; float* sw;
    CK(cudaMalloc(&sexp, 129 * 4)); CK(cudaMalloc(&nsl, 4)); CK(cudaMalloc(&sw, 129 * 16 * 4));
    CK(mirage_glm53_moe_prep(didx, dwt, R, top, E, 1, sexp, sw, nsl, nullptr));
    CK(mirage_glm53_moe_rows(dx, R, max_slots, sexp, sw, nsl, dgu, ddn, dsc, E, I, Hd, dsgu, dsdn, dssc, 0, 10.0f, hq,
                             dout, nullptr));
    CK(cudaDeviceSynchronize());
    auto out = host(dout, static_cast<size_t>(R) * Hd);
    auto hqh = host(hq, static_cast<size_t>(129) * 16 * I);
    const int ns = host(nsl, 1)[0];
    auto slot_e = host(sexp, ns);
    std::vector<int> uni(idx.begin(), idx.end());
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    bool table_ok = ns == static_cast<int>(uni.size()) + 1 && slot_e[ns - 1] == -1;
    for (int j = 0; table_ok && j + 1 < ns; ++j) table_ok = slot_e[j] == uni[j];
    std::printf("moe: union %d slots (+ shared) for %d rows: %s\n", ns - 1, R, table_ok ? "ok" : "WRONG");
    if (!table_ok) ++fails;
    // host reference per row: its routed experts + shared (the slot's hq row from the device feeds the down check)
    int hq_mismatch = 0, hq_checked = 0;
    for (int r = 0; r < R; ++r) {
      std::vector<double> ref(Hd, 0.0), mag(Hd, 0.0);
      for (int t = 0; t <= top; ++t) {
        const bool shared = t == top;
        const int e = shared ? -1 : idx[r * top + t];
        const int j = shared ? ns - 1 : static_cast<int>(std::lower_bound(uni.begin(), uni.end(), e) - uni.begin());
        const std::uint8_t* g = shared ? sgu.data() : gu.data() + static_cast<size_t>(e) * 2 * I * Hd;
        const std::uint8_t* d = shared ? sdn.data() : dn.data() + static_cast<size_t>(e) * Hd * I;
        const float wg = shared ? ssc[0] : sc[e], wu = shared ? ssc[1] : sc[E + e], wd = shared ? ssc[2] : sc[2 * E + e];
        const float ig = shared ? ssc[3] : sc[3 * E + e], iu = shared ? ssc[4] : sc[4 * E + e], id = shared ? ssc[5] : sc[5 * E + e];
        const float weight = shared ? 1.0f : wt[r * top + t];
        const std::uint8_t* hrow = hqh.data() + (static_cast<size_t>(j) * 16 + r) * I;
        for (int n = 0; n < I; n += (r == 0 ? 1 : 5)) {  // row 0 every n, other rows sampled
          double ag = 0, au = 0;
          for (int k = 0; k < Hd; ++k) {
            const float xv = bf16_to_f(x[static_cast<size_t>(r) * Hd + k]);
            ag += static_cast<double>(e4m3_to_f(f_to_e4m3(xv * (1.0f / ig)))) * e4m3_to_f(g[static_cast<size_t>(n) * Hd + k]);
            au += static_cast<double>(e4m3_to_f(f_to_e4m3(xv * (1.0f / iu)))) * e4m3_to_f(g[static_cast<size_t>(I + n) * Hd + k]);
          }
          const float gv = std::fmin(bf16r(static_cast<float>(ag) * (ig * wg)), 10.0f);
          const float uv = std::fmin(std::fmax(bf16r(static_cast<float>(au) * (iu * wu)), -10.0f), 10.0f);
          const float h = bf16r(bf16r(gv / (1.0f + std::exp(-gv))) * uv);
          ++hq_checked;
          if (f_to_e4m3(h * (1.0f / id)) != hrow[n]) ++hq_mismatch;
        }
        for (int c2 = 0; c2 < Hd; ++c2) {
          double acc = 0, m = 0;
          for (int n = 0; n < I; ++n) {
            const double t2 = static_cast<double>(e4m3_to_f(hrow[n])) * e4m3_to_f(d[static_cast<size_t>(c2) * I + n]);
            acc += t2; m += std::fabs(t2);
          }
          ref[c2] += acc * id * wd * weight;
          mag[c2] += m * id * wd * weight;
        }
      }
      for (int c2 = 0; c2 < Hd; c2 += 7) check("moe down", out[static_cast<size_t>(r) * Hd + c2], ref[c2], mag[c2]);
    }
    // hq: the device's gate/up sums are FP32 (different order): a few E4M3 boundary flips are expected
    std::printf("moe: hq e4m3 mismatches %d of %d checked (FP32 summation-order boundary flips)\n", hq_mismatch, hq_checked);
    if (hq_mismatch > hq_checked / 50) { std::printf("  FAIL moe hq\n"); ++fails; }
    // span invariance: row r of the R-row call == the one-row call on row r alone (bitwise)
    int diff_rows = 0;
    for (int r = 0; r < R; ++r) {
      CK(mirage_glm53_moe_prep(didx + r * top, dwt + r * top, 1, top, E, 1, sexp, sw, nsl, nullptr));
      CK(mirage_glm53_moe_rows(dx + static_cast<size_t>(r) * Hd, 1, top + 1, sexp, sw, nsl, dgu, ddn, dsc, E, I, Hd, dsgu,
                               dsdn, dssc, 0, 10.0f, hq, dout1, nullptr));
      CK(cudaDeviceSynchronize());
      auto o1 = host(dout1, Hd);
      if (std::memcmp(o1.data(), out.data() + static_cast<size_t>(r) * Hd, Hd * 4) != 0) ++diff_rows;
    }
    std::printf("moe: rows differing from the one-row call: %d of %d (want 0)\n", diff_rows, R);
    if (diff_rows) ++fails;
    std::printf("moe: %s\n", fails ? "FAIL" : "PASS");

    // ------------- staged gate / up (moe_gate_up_rows_staged) == unstaged, bitwise. mirage_glm53_moe_set_staged picks
    // the kernel: every row count 1 .. 16 (the 8-row and 16-row kernels; live and dead rows), routed and shared-only
    // tables, per-expert and collapsed activation scales; hq of every slot and row (both buffers poisoned alike first)
    // and the down output. --time: 8 / 12 / 16 rows, both kernels.
    {
      const int prev = mirage_glm53_moe_staged();
      const int RR = 16;
      std::vector<int> idx2(RR * top);
      std::vector<float> wt2(RR * top);
      for (int r = 0; r < RR; ++r) {
        std::vector<int> pool(E);
        for (int e = 0; e < E; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int t = 0; t < top; ++t) { idx2[r * top + t] = pool[t]; wt2[r * top + t] = 0.05f + 0.03f * t; }
      }
      auto x2 = rand_bf16(static_cast<size_t>(RR) * Hd, 1.0f);
      int* didx2 = dev(idx2);
      float* dwt2 = dev(wt2);
      std::uint16_t* dx2 = dev(x2);
      const size_t hbytes = static_cast<size_t>(129) * 16 * I, obytes = static_cast<size_t>(RR) * Hd * 4;
      std::uint8_t* hq2[2];
      float* out2[2];
      for (int v = 0; v < 2; ++v) { CK(cudaMalloc(&hq2[v], hbytes)); CK(cudaMalloc(&out2[v], obytes)); }
      int bad = 0;
      for (int collapse = 0; collapse < 2; ++collapse)
        for (int shared_only = 0; shared_only < 2; ++shared_only)
          for (int rows = 1; rows <= RR; ++rows) {
            CK(mirage_glm53_moe_prep(didx2, dwt2, rows, shared_only ? 0 : top, E, 1, sexp, sw, nsl, nullptr));
            for (int v = 0; v < 2; ++v) {
              mirage_glm53_moe_set_staged(v);
              CK(cudaMemset(hq2[v], 0xA5, hbytes)); CK(cudaMemset(out2[v], 0x5A, obytes));
              CK(mirage_glm53_moe_rows(dx2, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, dgu, ddn, dsc, E, I, Hd,
                                       dsgu, dsdn, dssc, collapse, 10.0f, hq2[v], out2[v], nullptr));
            }
            CK(cudaDeviceSynchronize());
            auto h0 = host(hq2[0], hbytes), h1 = host(hq2[1], hbytes);
            auto o0 = host(out2[0], obytes / 4), o1 = host(out2[1], obytes / 4);
            if (h0 != h1 || std::memcmp(o0.data(), o1.data(), obytes) != 0) {
              ++bad;
              std::printf("  moe staged != unstaged at %d rows (%s, collapse %d)\n", rows,
                          shared_only ? "shared slot only" : "routed", collapse);
            }
          }
      std::printf("moe staged gate / up == unstaged (rows 1 .. 16, routed and shared-only, collapse 0 / 1; hq and out): "
                  "%d cases differ (want 0)\n", bad);
      if (bad) ++fails;
      if (timing) {
        cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
        for (int rows : {8, 12, 16}) {
          CK(mirage_glm53_moe_prep(didx2, dwt2, rows, top, E, 1, sexp, sw, nsl, nullptr));
          const int slots = host(nsl, 1)[0];
          const double bytes = slots * (3.0 * I * Hd);
          for (int v = 0; v < 2; ++v) {
            mirage_glm53_moe_set_staged(v);
            auto run = [&] {
              mirage_glm53_moe_rows(dx2, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, dgu, ddn, dsc, E, I, Hd, dsgu,
                                    dsdn, dssc, 0, 10.0f, hq2[0], out2[0], nullptr);
            };
            for (int i = 0; i < 20; ++i) run();
            CK(cudaEventRecord(ea));
            const int iters = 200;
            for (int i = 0; i < iters; ++i) run();
            CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb));
            float ms; CK(cudaEventElapsedTime(&ms, ea, eb));
            std::printf("moe %d rows, %d slots, %s: %.1f us, %.0f GB/s\n", rows, slots, v ? "staged" : "unstaged",
                        1000.0 * ms / iters, bytes / (ms / iters * 1e-3) / 1e9);
          }
        }
      }
      mirage_glm53_moe_set_staged(prev);
      for (int v = 0; v < 2; ++v) { CK(cudaFree(hq2[v])); CK(cudaFree(out2[v])); }
      CK(cudaFree(didx2)); CK(cudaFree(dwt2)); CK(cudaFree(dx2));
    }

    // ------------- grouped-GEMM MoE for large prefill chunks (moe_gemm.cu): bitwise == moe_rows in 16-row spans
    // Reuses the expert / shared weights above. A chunk routes all C tokens, permutes by expert, streams each
    // expert's weights once; the per-token output must equal the proven span path to the bit.
    {
      const int Cmax = 1024;
      // Synthetic routing: Zipf-0.9 expert popularity over a shuffled order, 8 distinct experts per token, plus
      // token-to-token locality (each token inherits each of the previous token's experts with probability `keep`) so
      // the distinct-expert union over k consecutive tokens approximates the plan's measured growth (k=8 ~ 42). This
      // is synthetic, not the real text's routing; the union it produces is printed so the speedup below is read in
      // context (an optimistic span baseline overstates the win).
      std::mt19937 rr(123);
      std::vector<int> order(E);
      for (int i = 0; i < E; ++i) order[i] = i;
      std::shuffle(order.begin(), order.end(), rr);
      std::vector<double> popw(E);
      for (int i = 0; i < E; ++i) popw[i] = 1.0 / std::pow(i + 1, 0.9);
      std::discrete_distribution<int> pop(popw.begin(), popw.end());
      std::uniform_real_distribution<float> uw(0.05f, 0.6f);
      std::bernoulli_distribution keepd(0.22);  // locality; tuned so k=8 union ~ 42 (printed below)
      std::vector<int> cidx(static_cast<size_t>(Cmax) * top);
      std::vector<float> cwt(static_cast<size_t>(Cmax) * top);
      for (int t = 0; t < Cmax; ++t) {
        int picked[8], np = 0;
        if (t > 0)
          for (int k = 0; k < top && np < top; ++k)
            if (keepd(rr)) {  // inherit expert k of the previous token
              const int e = cidx[(t - 1) * top + k];
              bool dup = false;
              for (int j = 0; j < np; ++j) dup = dup || picked[j] == e;
              if (!dup) picked[np++] = e;
            }
        while (np < top) {
          const int e = order[pop(rr)];
          bool dup = false;
          for (int j = 0; j < np; ++j) dup = dup || picked[j] == e;
          if (!dup) picked[np++] = e;
        }
        for (int k = 0; k < top; ++k) { cidx[t * top + k] = picked[k]; cwt[t * top + k] = uw(rr); }
      }
      for (int k : {1, 2, 4, 8}) {  // union growth vs the plan (measured real text: 8.0 / 14.0 / 24.5 / 42.0)
        double sum = 0; int cnt = 0;
        for (int t = 0; t + k <= 256; ++t) {
          std::vector<int> u(cidx.begin() + t * top, cidx.begin() + (t + k) * top);
          std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
          sum += static_cast<double>(u.size()); ++cnt;
        }
        std::printf("moe_gemm routing (synthetic): distinct experts over k=%d consecutive tokens: %.1f\n", k, sum / cnt);
      }
      auto xc_host = rand_bf16(static_cast<size_t>(Cmax) * Hd, 1.0f);
      std::uint16_t* dxc = dev(xc_host);
      int* dcidx = dev(cidx);
      float* dcwt = dev(cwt);
      const int maxg = mirage_glm53_moe_gemm_max_groups(Cmax, top, E);
      int *g_ge, *g_pt, *g_ng, *g_cp, *g_scr;
      float *g_cc, *g_acc, *dref, *dog;
      std::uint8_t* g_hq;
      CK(cudaMalloc(&g_ge, maxg * 4)); CK(cudaMalloc(&g_pt, static_cast<size_t>(maxg) * 16 * 4));
      CK(cudaMalloc(&g_ng, 2 * 4)); CK(cudaMalloc(&g_cp, static_cast<size_t>(Cmax) * (top + 1) * 4));
      CK(cudaMalloc(&g_cc, static_cast<size_t>(Cmax) * (top + 1) * 4)); CK(cudaMalloc(&g_scr, 3 * E * 4));
      CK(cudaMalloc(&g_hq, static_cast<size_t>(maxg) * 16 * I));
      CK(cudaMalloc(&g_acc, static_cast<size_t>(maxg) * 16 * Hd * 4));
      CK(cudaMalloc(&dref, static_cast<size_t>(Cmax) * Hd * 4)); CK(cudaMalloc(&dog, static_cast<size_t>(Cmax) * Hd * 4));

      auto span_ref = [&](const int* didx, const float* dwt, int C, int collapse) {
        for (int s = 0; s * 16 < C; ++s) {
          const int Rr = std::min(16, C - s * 16);
          CK(mirage_glm53_moe_prep(didx + s * 16 * top, dwt + s * 16 * top, Rr, top, E, 1, sexp, sw, nsl, nullptr));
          CK(mirage_glm53_moe_rows(dxc + static_cast<size_t>(s) * 16 * Hd, Rr, std::min(Rr * top, E) + 1, sexp, sw, nsl,
                                   dgu, ddn, dsc, E, I, Hd, dsgu, dsdn, dssc, collapse, 10.0f, hq,
                                   dref + static_cast<size_t>(s) * 16 * Hd, nullptr));
        }
      };
      auto grouped = [&](const int* didx, const float* dwt, int C, int collapse) {
        CK(mirage_glm53_moe_gemm_prep(didx, dwt, C, top, E, collapse, dsc, dssc, maxg, g_scr, g_ge, g_pt, g_ng, g_cp,
                                      g_cc, nullptr));
        CK(mirage_glm53_moe_gemm(dxc, C, top, maxg, g_ge, g_pt, g_ng, g_cp, g_cc, dgu, ddn, dsc, E, I, Hd, dsgu, dsdn,
                                 dssc, collapse, 10.0f, g_hq, g_acc, dog, nullptr));
      };

      for (int C : {256, 1024}) {  // bitwise == moe_rows 16-row spans at the other chunk sizes (collapse 0)
        span_ref(dcidx, dcwt, C, 0);
        grouped(dcidx, dcwt, C, 0);
        CK(cudaDeviceSynchronize());
        auto rf = host(dref, static_cast<size_t>(C) * Hd), og = host(dog, static_cast<size_t>(C) * Hd);
        int diffs = 0; double maxd = 0;
        for (size_t i = 0; i < static_cast<size_t>(C) * Hd; ++i) {
          if (std::memcmp(&rf[i], &og[i], 4) != 0) ++diffs;
          maxd = std::max(maxd, static_cast<double>(std::fabs(rf[i] - og[i])));
        }
        std::printf("moe_gemm C=%d: elems differing from moe_rows spans: %d of %d (max |d| %.3g; want 0)\n", C, diffs,
                    C * Hd, maxd);
        if (diffs) ++fails;
      }
      for (int collapse : {0, 1}) {
        const int C = 512;
        span_ref(dcidx, dcwt, C, collapse);
        grouped(dcidx, dcwt, C, collapse);
        CK(cudaDeviceSynchronize());
        auto rf = host(dref, static_cast<size_t>(C) * Hd), og = host(dog, static_cast<size_t>(C) * Hd);
        int diffs = 0; double maxd = 0;
        for (size_t i = 0; i < static_cast<size_t>(C) * Hd; ++i) {
          if (std::memcmp(&rf[i], &og[i], 4) != 0) ++diffs;
          maxd = std::max(maxd, static_cast<double>(std::fabs(rf[i] - og[i])));
        }
        std::printf("moe_gemm C=%d collapse=%d: elems differing from moe_rows spans: %d of %d (max |d| %.3g; want 0)\n",
                    C, collapse, diffs, C * Hd, maxd);
        if (diffs) ++fails;
        // independent host FP64 reference on sampled tokens: hq (gate/up/SwiGLU) e4m3 flips + the down sum + combine
        auto cph = host(g_cp, static_cast<size_t>(C) * (top + 1));
        auto cch = host(g_cc, static_cast<size_t>(C) * (top + 1));
        auto geh = host(g_ge, maxg);
        auto hqg = host(g_hq, static_cast<size_t>(maxg) * 16 * I);
        int hqmis = 0, hqchk = 0;
        for (int t : {0, 137, 400}) {
          std::vector<double> ref(Hd, 0.0), mag(Hd, 0.0);
          for (int j = 0; j <= top; ++j) {
            const int perm = cph[t * (top + 1) + j];
            const float coef = cch[t * (top + 1) + j];
            const int e = geh[perm / 16];  // -1 = shared
            const std::uint8_t* g = e < 0 ? sgu.data() : gu.data() + static_cast<size_t>(e) * 2 * I * Hd;
            const std::uint8_t* d = e < 0 ? sdn.data() : dn.data() + static_cast<size_t>(e) * Hd * I;
            const float wg = e < 0 ? ssc[0] : sc[e], wu = e < 0 ? ssc[1] : sc[E + e];
            float ig = e < 0 ? ssc[3] : sc[3 * E + e], iu = e < 0 ? ssc[4] : sc[4 * E + e], id = e < 0 ? ssc[5] : sc[5 * E + e];
            if (collapse) { ig = iu = sc[6 * E]; id = sc[6 * E + 1]; }
            const std::uint8_t* hrow = hqg.data() + static_cast<size_t>(perm) * I;
            for (int n = 0; n < I; n += (t == 0 ? 1 : 5)) {
              double ag = 0, au = 0;
              for (int k = 0; k < Hd; ++k) {
                const float xv = bf16_to_f(xc_host[static_cast<size_t>(t) * Hd + k]);
                ag += static_cast<double>(e4m3_to_f(f_to_e4m3(xv * (1.0f / ig)))) * e4m3_to_f(g[static_cast<size_t>(n) * Hd + k]);
                au += static_cast<double>(e4m3_to_f(f_to_e4m3(xv * (1.0f / iu)))) * e4m3_to_f(g[static_cast<size_t>(I + n) * Hd + k]);
              }
              const float gv = std::fmin(bf16r(static_cast<float>(ag) * (ig * wg)), 10.0f);
              const float uv = std::fmin(std::fmax(bf16r(static_cast<float>(au) * (iu * wu)), -10.0f), 10.0f);
              const float h = bf16r(bf16r(gv / (1.0f + std::exp(-gv))) * uv);
              ++hqchk;
              if (f_to_e4m3(h * (1.0f / id)) != hrow[n]) ++hqmis;
            }
            for (int c = 0; c < Hd; ++c) {
              double accd = 0, m = 0;
              for (int n = 0; n < I; ++n) {
                const double tt = static_cast<double>(e4m3_to_f(hrow[n])) * e4m3_to_f(d[static_cast<size_t>(c) * I + n]);
                accd += tt; m += std::fabs(tt);
              }
              ref[c] += accd * coef; mag[c] += m * std::fabs(coef);
            }
          }
          for (int c = 0; c < Hd; c += 7) check("moe_gemm host", og[static_cast<size_t>(t) * Hd + c], ref[c], mag[c]);
        }
        std::printf("moe_gemm C=%d collapse=%d host: hq e4m3 flips %d of %d; down+combine vs FP64: %s\n", C, collapse,
                    hqmis, hqchk, fails ? "FAIL" : "PASS");
      }

      // edge cases (C=64): an expert with 17 tokens (group boundary 16+1), one with exactly 16, one with 0; the
      // per-token top-k given in non-ascending expert order (the combine must still sort to moe_rows' slot order).
      {
        const int C = 64;
        std::vector<int> eidx(static_cast<size_t>(C) * top);
        std::vector<float> ewt(static_cast<size_t>(C) * top);
        std::mt19937 er(55);
        std::uniform_real_distribution<float> ew(0.05f, 0.6f);
        for (int t = 0; t < C; ++t) {
          int pk[8], np = 0;
          if (t < 17) pk[np++] = 7;        // expert 7 gets 17 tokens -> 2 groups (16 + 1)
          if (t < 16) pk[np++] = 5;        // expert 5 gets exactly 16 tokens -> 1 full group
          while (np < top) {               // fill with other distinct experts, never 9 (stays empty)
            const int e = static_cast<int>(er() % E);
            if (e == 9) continue;
            bool dup = false;
            for (int j = 0; j < np; ++j) dup = dup || pk[j] == e;
            if (!dup) pk[np++] = e;
          }
          for (int a = 0; a < top; ++a) std::swap(pk[a], pk[er() % top]);  // shuffle: non-ascending order
          for (int k = 0; k < top; ++k) { eidx[t * top + k] = pk[k]; ewt[t * top + k] = ew(er); }
        }
        int* deidx = dev(eidx);
        float* dewt = dev(ewt);
        span_ref(deidx, dewt, C, 0);
        grouped(deidx, dewt, C, 0);
        CK(cudaDeviceSynchronize());
        auto rf = host(dref, static_cast<size_t>(C) * Hd), og = host(dog, static_cast<size_t>(C) * Hd);
        int diffs = 0;
        for (size_t i = 0; i < static_cast<size_t>(C) * Hd; ++i) diffs += std::memcmp(&rf[i], &og[i], 4) != 0;
        const int ng = host(g_ng, 2)[0];
        std::printf("moe_gemm edge C=%d: %d groups, elems differing from spans: %d (want 0)\n", C, ng, diffs);
        if (diffs) ++fails;
        CK(cudaFree(deidx)); CK(cudaFree(dewt));
      }

      if (timing) {
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int C : {256, 512, 1024}) {
          int span_un = 0;  // total distinct-expert streams the span path loads (sum over 16-row spans)
          for (int s = 0; s * 16 < C; ++s) {
            std::vector<int> u(cidx.begin() + s * 16 * top, cidx.begin() + std::min(C, s * 16 + 16) * top);
            std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
            span_un += static_cast<int>(u.size()) + 1;  // + shared
          }
          auto time_it = [&](auto fn) {
            for (int i = 0; i < 5; ++i) fn();
            CK(cudaEventRecord(a));
            for (int i = 0; i < 30; ++i) fn();
            CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms, a, b));
            return ms / 30;
          };
          const float ms_span = time_it([&] { span_ref(dcidx, dcwt, C, 0); });
          const float ms_grp = time_it([&] { grouped(dcidx, dcwt, C, 0); });
          const int ng = host(g_ng, 2)[0];
          const double per_byte = 3.0 * I * Hd;  // gate+up (2*I*Hd) + down (Hd*I) per expert stream
          // grouped GB/s is effective, not DRAM-streaming: an expert's ceil(m_e/16) groups reuse its weights from L2,
          // so it can exceed the ~255 GB/s streaming ceiling. The honest metric is the wall-time ratio.
          std::printf("moe_gemm C=%4d: spans %d expert-streams %.2f ms (%.0f GB/s DRAM) | grouped %d groups %.2f ms "
                      "(%.0f GB/s eff.) | %.1fx fewer expert loads, %.2fx faster\n",
                      C, span_un, ms_span, span_un * per_byte / (ms_span * 1e-3) / 1e9, ng, ms_grp,
                      ng * per_byte / (ms_grp * 1e-3) / 1e9, static_cast<double>(span_un) / ng, ms_span / ms_grp);
        }
      }
      CK(cudaFree(dxc)); CK(cudaFree(dcidx)); CK(cudaFree(dcwt)); CK(cudaFree(g_ge)); CK(cudaFree(g_pt));
      CK(cudaFree(g_ng)); CK(cudaFree(g_cp)); CK(cudaFree(g_cc)); CK(cudaFree(g_scr)); CK(cudaFree(g_hq));
      CK(cudaFree(g_acc)); CK(cudaFree(dref)); CK(cudaFree(dog));
    }

    if (timing) {
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int rows : {1, 2, 4, 8}) {
        // rows of the test routing repeated: rows 4..7 reuse 0..3 with experts shifted by 11 (more distinct experts)
        std::vector<int> ix(rows * top);
        for (int i = 0; i < rows * top; ++i) ix[i] = (idx[i % (R * top)] + 11 * (i / (R * top))) % E;
        int* dix = dev(ix);
        std::vector<float> w2(rows * top, 0.1f);
        float* dw2 = dev(w2);
        std::uint16_t* dx2; CK(cudaMalloc(&dx2, static_cast<size_t>(rows) * Hd * 2));
        for (int r = 0; r < rows; ++r) CK(cudaMemcpy(dx2 + static_cast<size_t>(r) * Hd, dx + static_cast<size_t>(r % R) * Hd, Hd * 2, cudaMemcpyDeviceToDevice));
        float* do2; CK(cudaMalloc(&do2, static_cast<size_t>(rows) * Hd * 4));
        auto run = [&] {
          mirage_glm53_moe_prep(dix, dw2, rows, top, E, 1, sexp, sw, nsl, nullptr);
          mirage_glm53_moe_rows(dx2, rows, rows * top + 1, sexp, sw, nsl, dgu, ddn, dsc, E, I, Hd, dsgu, dsdn, dssc, 0,
                                10.0f, hq, do2, nullptr);
        };
        for (int i = 0; i < 20; ++i) run();
        CK(cudaEventRecord(a));
        const int iters = 200;
        for (int i = 0; i < iters; ++i) run();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        const int slots = host(nsl, 1)[0];
        const double bytes = slots * (3.0 * I * Hd);
        std::printf("moe %d rows, %d slots (%.1f MB): %.1f us, %.0f GB/s\n", rows, slots, bytes / 1e6, 1000.0 * ms / iters,
                    bytes / (ms / iters * 1e-3) / 1e9);
        CK(cudaFree(dix)); CK(cudaFree(dw2)); CK(cudaFree(dx2)); CK(cudaFree(do2));
      }
    }
  }
  if (timing) {  // DRAM streaming-read ceiling over 1 GiB
    const long long bytes = 1LL << 30;
    uint4* buf; CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes));
    unsigned* sink; CK(cudaMalloc(&sink, 4));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int blocks : {96, 192, 384, 768}) {
      stream_read<<<blocks, 256>>>(buf, bytes / 16, sink);
      CK(cudaEventRecord(a));
      for (int i = 0; i < 5; ++i) stream_read<<<blocks, 256>>>(buf, bytes / 16, sink);
      CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b));
      std::printf("stream read 1 GiB, %d x 256 threads: %.0f GB/s\n", blocks, 5.0 * bytes / (ms * 1e-3) / 1e9);
    }
    CK(cudaFree(buf));
  }
  if (timing) {  // w8a16 at the KDA qkv shape (6144 x 4096) and o_proj (4096 x 2048), rows 1
    for (auto [N, K] : {std::pair{6144, 4096}, std::pair{4096, 2048}, std::pair{128, 4096}, std::pair{38720 / 4 * 4, 4096}}) {
      // copies cycled so each call streams from DRAM (> 256 MB in all), as in the engine
      const size_t one = static_cast<size_t>(N) * K;
      const int copies = static_cast<int>(std::max<size_t>(2, (256u << 20) / one + 1));
      std::uint8_t* dw; CK(cudaMalloc(&dw, one * copies)); CK(cudaMemset(dw, 0x38, one * copies));
      std::vector<std::uint16_t> x(static_cast<size_t>(4) * K, f_to_bf16(0.5f));
      std::uint16_t* dx = dev(x);
      float* dy; CK(cudaMalloc(&dy, static_cast<size_t>(4) * N * 4));
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int rows : {1, 4}) {
        for (int i = 0; i < 10; ++i) mirage_glm53_w8a16_gemv(dx, K, rows, K, dw + one * (i % copies), nullptr, 1e-3f, N, dy, N, 1, nullptr);
        CK(cudaEventRecord(a));
        const int iters = 200;
        for (int i = 0; i < iters; ++i) mirage_glm53_w8a16_gemv(dx, K, rows, K, dw + one * (i % copies), nullptr, 1e-3f, N, dy, N, 1, nullptr);
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        const double bytes = static_cast<double>(one);
        std::printf("w8a16 %dx%d, %d rows (DRAM): %.1f us, %.0f GB/s\n", N, K, rows, 1000.0 * ms / iters,
                    bytes / (ms / iters * 1e-3) / 1e9);
      }
      CK(cudaFree(dw)); CK(cudaFree(dx)); CK(cudaFree(dy));
    }
  }
  std::printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}

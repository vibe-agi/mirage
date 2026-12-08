// NVFP4 expert path (cuda/fp4moe.cu) against host references:
//   quantize: bit-exact values / block scales vs the host quantizer (same formulas, host E4M3 / E2M1 conversions)
//   moe rows: gate / up / SwiGLU (FP16 h) / weighted down per row vs a host FP64 evaluation on the dequantized
//             weights and the FP16 activations; the R-row call equals the one-row calls bitwise; the staged gate / up
//             (MIRAGE_GLM53_MOE_SMEM, the default) equals the unstaged one bitwise at 1 .. 16 rows (--time: both);
//             the down twin (MIRAGE_GLM53_MOE_DOWN2) equals fp4_down_rows, and the row-masked MoE (the joint step's
//             live rows) equals the unmasked one on every live row
//   --time: R = 1, 2, 4, 8 rows over 288 experts (DRAM bandwidth of the routed slots)
//   grouped (roadmap 2b, prefill chunks): mirage_glm53_moe_gemm_prep_fp4 + mirage_glm53_moe_gemm_fp4 == moe_rows_fp4
//             run as 16-row spans on the same routing, every output element memcmp-equal, at C = 256 / 512 / 1024, a
//             partial last span (C = 40: an 8-row span on the Hi = false kernel) and edge groups (an expert with 0 /
//             16 / 17 tokens, non-ascending top-k); host FP64 spot check of h and the down + combine; --time: grouped
//             vs spans at C = 256 / 512 / 1024
//   w4a16 (gemv4.cu, the drafter's matrices): quantize bit-exact vs host; GEMV vs host FP64 on the dequantized
//             weights (1 / 8 / 16 rows, split-K and not); --time: the drafter head shape 38720 x 4096
#include "mirage/backends/glm53_flash/fp4moe.h"
#include "mirage/backends/glm53_flash/gemv4.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "mirage/backends/glm53_flash/moe_gemm.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static float bf16_to_f(std::uint16_t b) { std::uint32_t u = static_cast<std::uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static std::uint16_t f_to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
static float bf16r(float f) { return bf16_to_f(f_to_bf16(f)); }
static float e4m3_to_f(std::uint8_t v) { __nv_fp8_e4m3 t; std::memcpy(&t, &v, 1); return static_cast<float>(t); }
static std::uint8_t f_to_e4m3(float f) { __nv_fp8_e4m3 t(f); std::uint8_t v; std::memcpy(&v, &t, 1); return v; }
static std::uint8_t f_to_e2m1(float f) { return static_cast<std::uint8_t>(__nv_cvt_float_to_fp4(f, __NV_E2M1, cudaRoundNearest)) & 0xfU; }
static float e2m1_to_f(std::uint8_t v) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  return (v & 8U) ? -mag[v & 7U] : mag[v & 7U];
}
static float f16r(float f) { return __half2float(__float2half_rn(f)); }

template <class T> T* dev(const std::vector<T>& h) { T* p; CK(cudaMalloc(&p, h.size() * sizeof(T))); CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> host(const T* p, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }

static int fails = 0;
static std::mt19937 rng(7);

static std::vector<std::uint8_t> rand_fp8(size_t n, float amp) {
  std::normal_distribution<float> d(0.0f, amp);
  std::vector<std::uint8_t> v(n);
  for (auto& x : v) x = f_to_e4m3(d(rng));
  return v;
}

// Host NVFP4 quantizer (fp4moe.cu formulas). Returns g (FP8 units).
static float host_quant(const std::uint8_t* w, int rows, int k, std::uint8_t* q, std::uint8_t* s) {
  float amax = 0.0f;
  for (long long i = 0; i < static_cast<long long>(rows) * k; ++i) amax = std::max(amax, std::fabs(e4m3_to_f(w[i])));
  const float g = std::max(amax, 1e-30f) / (6.0f * 448.0f);
  for (long long b = 0; b < static_cast<long long>(rows) * k / 16; ++b) {
    float f[16], m = 0.0f;
    for (int i = 0; i < 16; ++i) { f[i] = e4m3_to_f(w[16 * b + i]); m = std::max(m, std::fabs(f[i])); }
    std::uint8_t sb = f_to_e4m3(m / 6.0f / g);
    float best = INFINITY;  // the least-squared-error candidate (fp4moe.cu, mse = 1)
    const float factor[6] = {1.0f, 0.95f, 0.9f, 0.85f, 0.8f, 0.75f};
    for (int ci = 0; ci < 6; ++ci) {
      const std::uint8_t cs = f_to_e4m3((m / 6.0f / g) * factor[ci]);
      const float csd = e4m3_to_f(cs) * g;
      const float cinv = csd > 0.0f ? 1.0f / csd : 0.0f;
      float err = 0.0f;
      for (int i = 0; i < 16; i += 2) {
        const volatile float e0 = e2m1_to_f(f_to_e2m1(f[i] * cinv)) * csd;  // no contraction (as the device)
        const volatile float e1 = e2m1_to_f(f_to_e2m1(f[i + 1] * cinv)) * csd;
        const float d0 = f[i] - e0, d1 = f[i + 1] - e1;
        err = std::fma(d0, d0, std::fma(d1, d1, err));
      }
      if (err < best) { best = err; sb = cs; }
    }
    const float sd = e4m3_to_f(sb) * g;
    const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
    for (int i = 0; i < 8; ++i)
      q[8 * b + i] = static_cast<std::uint8_t>(f_to_e2m1(f[2 * i] * inv) | (f_to_e2m1(f[2 * i + 1] * inv) << 4));
    s[b] = sb;
  }
  return g;
}

static void check(const char* what, double v, double ref, double mag) {
  const double tol = 2e-3 * mag + 1e-6;
  if (std::fabs(v - ref) > tol) {
    if (fails < 20) std::printf("  FAIL %s: %.6g vs %.6g (mag %.3g)\n", what, v, ref, mag);
    ++fails;
  }
}

// Synthetic bytes for the grouped test's weights: a hash of the index; span == 0: any byte (every byte is a valid
// E2M1 pair), else base + h % span (block scales: E4M3 0x20 .. 0x4f = [2^-3, 7.5], positive, never NaN).
__global__ void fill_hash(std::uint8_t* p, long long n, unsigned seed, unsigned base, unsigned span) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned h = static_cast<unsigned>(i) * 0x9E3779B1u ^ static_cast<unsigned>(i >> 32) * 0x85EBCA77u ^ seed;
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12; h *= 0x297A2D39u; h ^= h >> 15;
  p[i] = static_cast<std::uint8_t>(span ? base + h % span : h & 0xffU);
}

// Elements of two FP32 arrays that differ as bytes, and the largest |difference|.
static int bytes_differ(const std::vector<float>& a, const std::vector<float>& b, double* maxd) {
  int d = 0;
  *maxd = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], 4) != 0) {
      ++d;
      *maxd = std::max(*maxd, static_cast<double>(std::fabs(a[i] - b[i])));
    }
  return d;
}

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::strcmp(argv[1], "--time") == 0;
  const int I = 512, Hd = 4096, top = 8;
  const int E = timing ? 288 : 12;  // routed experts (+ the shared expert at index E)
  // ------------------------------------------------------------------ quantize: E routed + 1 shared, gate/up/down
  auto gu = rand_fp8(static_cast<size_t>(E + 1) * 2 * I * Hd, 24.0f);
  auto dn = rand_fp8(static_cast<size_t>(E + 1) * Hd * I, 24.0f);
  for (size_t i = 0; i < 4096; ++i) gu[i] = 0;  // a zero block / partial zero rows
  std::vector<float> wsc(3 * (E + 1));
  for (int e = 0; e <= E; ++e) { wsc[e] = 0.0003f + 1e-6f * e; wsc[(E + 1) + e] = 0.0004f; wsc[2 * (E + 1) + e] = 0.0005f; }
  std::uint8_t *dgu = dev(gu), *ddn = dev(dn);
  float* dws = dev(wsc);
  std::uint8_t *qgu, *sgu, *qdn, *sdn;
  CK(cudaMalloc(&qgu, gu.size() / 2)); CK(cudaMalloc(&sgu, gu.size() / 16));
  CK(cudaMalloc(&qdn, dn.size() / 2)); CK(cudaMalloc(&sdn, dn.size() / 16));
  float *amax, *gs;
  CK(cudaMalloc(&amax, (E + 1) * 4)); CK(cudaMalloc(&gs, 3 * (E + 1) * 4));
  const long long gu_t = 2LL * I * Hd, dn_t = static_cast<long long>(Hd) * I;
  // gate rows, up rows (each its own tensor per expert), down
  CK(mirage_glm53_nvfp4_quantize(dgu, E + 1, gu_t, 0, I, Hd, dws, qgu, gu_t / 2, 0, sgu, gu_t / 16, 0, amax, gs, 1, nullptr));
  CK(mirage_glm53_nvfp4_quantize(dgu, E + 1, gu_t, static_cast<long long>(I) * Hd, I, Hd, dws + (E + 1), qgu, gu_t / 2,
                                 static_cast<long long>(I) * Hd / 2, sgu, gu_t / 16, static_cast<long long>(I) * Hd / 16,
                                 amax, gs + (E + 1), 1, nullptr));
  CK(mirage_glm53_nvfp4_quantize(ddn, E + 1, dn_t, 0, Hd, I, dws + 2 * (E + 1), qdn, dn_t / 2, 0, sdn, dn_t / 16, 0, amax,
                                 gs + 2 * (E + 1), 1, nullptr));
  CK(cudaDeviceSynchronize());
  auto hq_gu = host(qgu, gu.size() / 2), hs_gu = host(sgu, gu.size() / 16);
  auto hq_dn = host(qdn, dn.size() / 2), hs_dn = host(sdn, dn.size() / 16);
  auto hgs = host(gs, 3 * (E + 1));
  // host quantization of a few experts (all of them in the small run)
  int qmis = 0, smis = 0, gmis = 0;
  std::vector<int> chk = {0, 1, E / 2, E};
  if (!timing) { chk.clear(); for (int e = 0; e <= E; ++e) chk.push_back(e); }
  std::vector<std::uint8_t> rq(gu_t / 2), rs(gu_t / 16);
  for (int e : chk) {
    for (int part = 0; part < 3; ++part) {
      const bool down = part == 2;
      const std::uint8_t* w = down ? dn.data() + e * dn_t : gu.data() + e * gu_t + part * static_cast<long long>(I) * Hd;
      const int rows = down ? Hd : I, k = down ? I : Hd;
      const float g = host_quant(w, rows, k, rq.data(), rs.data());
      const std::uint8_t* dq = down ? hq_dn.data() + e * dn_t / 2 : hq_gu.data() + e * gu_t / 2 + part * static_cast<long long>(I) * Hd / 2;
      const std::uint8_t* ds = down ? hs_dn.data() + e * dn_t / 16 : hs_gu.data() + e * gu_t / 16 + part * static_cast<long long>(I) * Hd / 16;
      const long long n = static_cast<long long>(rows) * k;
      for (long long i = 0; i < n / 2; ++i) qmis += dq[i] != rq[i];
      for (long long i = 0; i < n / 16; ++i) smis += ds[i] != rs[i];
      const float want = g * wsc[part * (E + 1) + e], got = hgs[part * (E + 1) + e];
      if (std::fabs(got - want) > 1e-6f * std::fabs(want)) ++gmis;
    }
  }
  std::printf("nvfp4 quantize (%zu tensors): value byte mismatches %d, scale mismatches %d, global scale mismatches %d\n",
              chk.size() * 3, qmis, smis, gmis);
  if (qmis || smis || gmis) ++fails;
  // ------------------------------------------------------------------ moe rows vs host on the dequantized weights
  auto deq = [&](const std::vector<std::uint8_t>& q, const std::vector<std::uint8_t>& s, long long tensor_vals,
                 long long base_val, int k, int row, int col) {  // value (row, col) of a tensor starting at base_val
    const long long v = base_val + static_cast<long long>(row) * k + col;
    const std::uint8_t byte = q[v / 2];
    (void)tensor_vals;
    return e2m1_to_f((v % 2) ? (byte >> 4) : (byte & 0xfU)) * e4m3_to_f(s[v / 16]);
  };
  for (int R : {1, 4, 12}) {
    std::vector<int> idx(R * top);
    std::vector<float> wt(R * top);
    for (int r = 0; r < R; ++r) {
      std::vector<int> pool(E);
      for (int e = 0; e < E; ++e) pool[e] = e;
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int t = 0; t < top; ++t) { idx[r * top + t] = pool[t]; wt[r * top + t] = 0.05f + 0.05f * t; }
    }
    std::vector<std::uint16_t> x(static_cast<size_t>(R) * Hd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = f_to_bf16(nd(rng));
    int *didx = dev(idx), *sexp, *nsl;
    float *dwt = dev(wt), *sw, *dout, *dout1;
    std::uint16_t* dx = dev(x);
    CK(cudaMalloc(&sexp, 129 * 4)); CK(cudaMalloc(&nsl, 4)); CK(cudaMalloc(&sw, 129 * 16 * 4));
    CK(cudaMalloc(&dout, static_cast<size_t>(R) * Hd * 4)); CK(cudaMalloc(&dout1, Hd * 4));
    void* hs; CK(cudaMalloc(&hs, static_cast<size_t>(129) * 16 * I * 2));
    CK(mirage_glm53_moe_prep(didx, dwt, R, top, E, 1, sexp, sw, nsl, nullptr));
    CK(mirage_glm53_moe_rows_fp4(dx, R, std::min(R * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E, I, Hd, 10.0f,
                                 hs, dout, nullptr));
    CK(cudaDeviceSynchronize());
    auto out = host(dout, static_cast<size_t>(R) * Hd);
    auto hh = host(static_cast<std::uint16_t*>(hs), static_cast<size_t>(129) * 16 * I);
    const int ns = host(nsl, 1)[0];
    auto slot_e = host(sexp, ns);
    int hmis = 0, hchk = 0;
    for (int r = 0; r < (timing ? 1 : std::min(R, 4)); ++r) {
      std::vector<double> ref(Hd, 0.0), mag(Hd, 0.0);
      std::vector<float> xf(Hd);
      for (int k = 0; k < Hd; ++k) xf[k] = f16r(bf16_to_f(x[static_cast<size_t>(r) * Hd + k]));
      for (int t = 0; t <= top; ++t) {
        const int e = t < top ? idx[r * top + t] : E;
        int j = 0;
        while (j < ns && (slot_e[j] < 0 ? E : slot_e[j]) != e) ++j;
        const float weight = t < top ? wt[r * top + t] : 1.0f;
        const float gsg = hgs[e], gsu = hgs[(E + 1) + e], gsd = hgs[2 * (E + 1) + e];
        const std::uint16_t* hrow = hh.data() + (static_cast<size_t>(j) * 16 + r) * I;
        for (int n = 0; n < I; ++n) {
          double ag = 0, au = 0;
          for (int k = 0; k < Hd; ++k) {
            ag += static_cast<double>(xf[k]) * deq(hq_gu, hs_gu, gu_t, e * gu_t, Hd, n, k);
            au += static_cast<double>(xf[k]) * deq(hq_gu, hs_gu, gu_t, e * gu_t, Hd, I + n, k);
          }
          const float gv = std::fmin(bf16r(static_cast<float>(ag) * gsg), 10.0f);
          const float uv = std::fmin(std::fmax(bf16r(static_cast<float>(au) * gsu), -10.0f), 10.0f);
          const float h = f16r(bf16r(bf16r(gv / (1.0f + std::exp(-gv))) * uv));
          __half_raw hr; hr.x = hrow[n];
          const float hd = __half2float(__half(hr));
          ++hchk;
          if (std::fabs(hd - h) > 1e-2f * std::fabs(h) + 1e-3f) ++hmis;
        }
        for (int c = 0; c < Hd; ++c) {
          double acc = 0, m = 0;
          for (int n = 0; n < I; ++n) {
            __half_raw hr; hr.x = hrow[n];
            const double t2 = static_cast<double>(__half2float(__half(hr))) * deq(hq_dn, hs_dn, dn_t, e * dn_t, I, c, n);
            acc += t2; m += std::fabs(t2);
          }
          ref[c] += acc * gsd * weight;
          mag[c] += m * gsd * weight;
        }
      }
      for (int c = 0; c < Hd; c += 7) check("fp4 moe down", out[static_cast<size_t>(r) * Hd + c], ref[c], mag[c]);
    }
    std::printf("fp4 moe %d rows (%d slots): h mismatches %d of %d (BF16 rounding boundaries)\n", R, ns, hmis, hchk);
    if (hmis > hchk / 50) ++fails;
    int diff_rows = 0;
    for (int r = 0; r < R; ++r) {
      CK(mirage_glm53_moe_prep(didx + r * top, dwt + r * top, 1, top, E, 1, sexp, sw, nsl, nullptr));
      CK(mirage_glm53_moe_rows_fp4(dx + static_cast<size_t>(r) * Hd, 1, top + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E,
                                   I, Hd, 10.0f, hs, dout1, nullptr));
      CK(cudaDeviceSynchronize());
      auto o1 = host(dout1, Hd);
      if (std::memcmp(o1.data(), out.data() + static_cast<size_t>(r) * Hd, Hd * 4) != 0) ++diff_rows;
    }
    std::printf("fp4 moe %d rows: rows differing from the one-row call: %d (want 0)\n", R, diff_rows);
    if (diff_rows) ++fails;
    if (timing && R != 12) {
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int rows : {1, 2, 4, 8}) {
        if (rows > R) continue;
        auto run = [&] {
          mirage_glm53_moe_prep(didx, dwt, rows, top, E, 1, sexp, sw, nsl, nullptr);
          mirage_glm53_moe_rows_fp4(dx, rows, rows * top + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E, I, Hd, 10.0f, hs,
                                    dout, nullptr);
        };
        for (int i = 0; i < 20; ++i) run();
        CK(cudaEventRecord(a));
        const int iters = 200;
        for (int i = 0; i < iters; ++i) run();
        CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b));
        const int slots = host(nsl, 1)[0];
        const double bytes = slots * (3.0 * I * Hd * (0.5 + 1.0 / 16));
        std::printf("fp4 moe %d rows, %d slots (%.1f MB): %.1f us, %.0f GB/s\n", rows, slots, bytes / 1e6,
                    1000.0 * ms / iters, bytes / (ms / iters * 1e-3) / 1e9);
      }
    }
    CK(cudaFree(didx)); CK(cudaFree(dwt)); CK(cudaFree(dx)); CK(cudaFree(sexp)); CK(cudaFree(nsl)); CK(cudaFree(sw));
    CK(cudaFree(dout)); CK(cudaFree(dout1)); CK(cudaFree(hs));
  }
  // ------------------------------------------- staged gate / up (fp4_gate_up_rows_staged) == unstaged, bitwise
  // mirage_glm53_moe_set_staged picks the kernel: every row count 1 .. 16 (the 8-row and 16-row kernels; live and dead
  // rows), h of every slot and row (both buffers poisoned alike first) and the down output; --time: 8 / 12 / 16 rows.
  {
    const int prev = mirage_glm53_moe_staged();
    const int RR = 16;
    std::vector<int> idx(RR * top);
    std::vector<float> wt(RR * top);
    for (int r = 0; r < RR; ++r) {
      std::vector<int> pool(E);
      for (int e = 0; e < E; ++e) pool[e] = e;
      std::shuffle(pool.begin(), pool.end(), rng);
      for (int t = 0; t < top; ++t) { idx[r * top + t] = pool[t]; wt[r * top + t] = 0.05f + 0.03f * t; }
    }
    std::vector<std::uint16_t> x(static_cast<size_t>(RR) * Hd);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x) v = f_to_bf16(nd(rng));
    int *didx = dev(idx), *sexp, *nsl;
    float *dwt = dev(wt), *sw;
    std::uint16_t* dx = dev(x);
    CK(cudaMalloc(&sexp, 129 * 4)); CK(cudaMalloc(&nsl, 4)); CK(cudaMalloc(&sw, 129 * 16 * 4));
    const size_t hbytes = static_cast<size_t>(129) * 16 * I * 2, obytes = static_cast<size_t>(RR) * Hd * 4;
    void* hs2[2];
    float* out2[2];
    for (int v = 0; v < 2; ++v) { CK(cudaMalloc(&hs2[v], hbytes)); CK(cudaMalloc(&out2[v], obytes)); }
    int bad = 0;
    for (int shared_only = 0; shared_only < 2; ++shared_only)
      for (int rows = 1; rows <= RR; ++rows) {
        const int tk = shared_only ? 0 : top;
        CK(mirage_glm53_moe_prep(didx, dwt, rows, tk, E, 1, sexp, sw, nsl, nullptr));
        for (int v = 0; v < 2; ++v) {
          mirage_glm53_moe_set_staged(v);
          CK(cudaMemset(hs2[v], 0xA5, hbytes)); CK(cudaMemset(out2[v], 0x5A, obytes));
          CK(mirage_glm53_moe_rows_fp4(dx, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E,
                                       I, Hd, 10.0f, hs2[v], out2[v], nullptr));
        }
        CK(cudaDeviceSynchronize());
        auto h0 = host(static_cast<std::uint8_t*>(hs2[0]), hbytes), h1 = host(static_cast<std::uint8_t*>(hs2[1]), hbytes);
        auto o0 = host(out2[0], obytes / 4), o1 = host(out2[1], obytes / 4);
        if (h0 != h1 || std::memcmp(o0.data(), o1.data(), obytes) != 0) {
          ++bad;
          std::printf("  fp4 staged != unstaged at %d rows (%s)\n", rows, shared_only ? "shared slot only" : "routed");
        }
      }
    std::printf("fp4 moe staged gate / up == unstaged (rows 1 .. 16, routed and shared-only; h and out): %d cases differ "
                "(want 0)\n", bad);
    if (bad) ++fails;
    // the down twin (fp4_down_rows2, MIRAGE_GLM53_MOE_DOWN2) == fp4_down_rows, bitwise, at every row count; and the
    // row mask (the joint step's live rows): with the masked rows' slot weights zeroed (as router_union_mask makes
    // them), moe_rows_fp4_masked's out == moe_rows_fp4's on every row (a masked row: 0 in both) and its h == on the
    // unmasked rows, for masks at 1 .. 16 rows, staged and unstaged gate / up
    const int prev_down2 = mirage_glm53_moe_down2();
    int bad2 = 0, badm = 0;
    std::vector<int> mask(16);
    int* dmask; CK(cudaMalloc(&dmask, 16 * 4));
    for (int rows = 1; rows <= RR; ++rows) {
      CK(mirage_glm53_moe_prep(didx, dwt, rows, top, E, 1, sexp, sw, nsl, nullptr));
      mirage_glm53_moe_set_staged(1);
      for (int v = 0; v < 2; ++v) {
        mirage_glm53_set_moe_down2(v);
        CK(cudaMemset(out2[v], 0x5A, obytes));
        CK(mirage_glm53_moe_rows_fp4(dx, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E,
                                     I, Hd, 10.0f, hs2[v], out2[v], nullptr));
      }
      CK(cudaDeviceSynchronize());
      auto o0 = host(out2[0], obytes / 4), o1 = host(out2[1], obytes / 4);
      if (std::memcmp(o0.data(), o1.data(), obytes) != 0) {
        ++bad2;
        std::printf("  fp4 down twin != fp4_down_rows at %d rows\n", rows);
      }
      for (int staged_v = 0; staged_v < 2; ++staged_v) {
        mirage_glm53_moe_set_staged(staged_v);
        mirage_glm53_set_moe_down2(1);
        for (int r = 0; r < 16; ++r) mask[r] = (r < rows) && ((r * 7 + rows + staged_v) % 3 != 0) ? 1 : 0;
        mask[0] = 1;  // at least one live row
        CK(cudaMemcpy(dmask, mask.data(), 16 * 4, cudaMemcpyHostToDevice));
        CK(mirage_glm53_moe_prep(didx, dwt, rows, top, E, 1, sexp, sw, nsl, nullptr));
        auto swh = host(sw, static_cast<size_t>(129) * 16);
        for (int j = 0; j < 129; ++j)
          for (int r = 0; r < 16; ++r)
            if (!mask[r]) swh[static_cast<size_t>(j) * 16 + r] = 0.0f;
        CK(cudaMemcpy(sw, swh.data(), swh.size() * 4, cudaMemcpyHostToDevice));
        for (int v = 0; v < 2; ++v) { CK(cudaMemset(hs2[v], 0xA5, hbytes)); CK(cudaMemset(out2[v], 0x5A, obytes)); }
        CK(mirage_glm53_moe_rows_fp4(dx, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E,
                                     I, Hd, 10.0f, hs2[0], out2[0], nullptr));
        CK(mirage_glm53_moe_rows_fp4_masked(dx, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs,
                                            E, I, Hd, 10.0f, hs2[1], out2[1], dmask, nullptr));
        CK(cudaDeviceSynchronize());
        auto m0 = host(out2[0], static_cast<size_t>(rows) * Hd), m1 = host(out2[1], static_cast<size_t>(rows) * Hd);
        bool ok = std::memcmp(m0.data(), m1.data(), static_cast<size_t>(rows) * Hd * 4) == 0;
        const int ns = host(nsl, 1)[0];
        auto h0 = host(static_cast<std::uint16_t*>(hs2[0]), static_cast<size_t>(129) * 16 * I);
        auto h1 = host(static_cast<std::uint16_t*>(hs2[1]), static_cast<size_t>(129) * 16 * I);
        for (int j = 0; ok && j < ns; ++j)
          for (int r = 0; ok && r < rows; ++r)
            if (mask[r])
              ok = std::memcmp(&h0[(static_cast<size_t>(j) * 16 + r) * I], &h1[(static_cast<size_t>(j) * 16 + r) * I],
                               static_cast<size_t>(I) * 2) == 0;
        if (!ok) {
          ++badm;
          std::printf("  fp4 masked != unmasked at %d rows (%s gate / up)\n", rows, staged_v ? "staged" : "unstaged");
        }
      }
    }
    mirage_glm53_moe_set_staged(prev);
    mirage_glm53_set_moe_down2(prev_down2);
    CK(cudaFree(dmask));
    std::printf("fp4 moe down twin == fp4_down_rows (rows 1 .. 16): %d cases differ (want 0); masked == unmasked on the "
                "live rows (out on every row, h on the live ones; rows 1 .. 16, staged and unstaged): %d cases differ "
                "(want 0)\n", bad2, badm);
    if (bad2 || badm) ++fails;
    if (timing) {
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int rows : {8, 12, 16}) {
        CK(mirage_glm53_moe_prep(didx, dwt, rows, top, E, 1, sexp, sw, nsl, nullptr));
        const int slots = host(nsl, 1)[0];
        const double bytes = slots * (3.0 * I * Hd * (0.5 + 1.0 / 16));
        for (int v = 0; v < 3; ++v) {  // unstaged + fp4_down_rows, staged + fp4_down_rows, staged + the down twin
          mirage_glm53_moe_set_staged(v > 0);
          mirage_glm53_set_moe_down2(v == 2);
          auto run = [&] {
            mirage_glm53_moe_rows_fp4(dx, rows, std::min(rows * top, E) + 1, sexp, sw, nsl, qgu, sgu, qdn, sdn, gs, E, I,
                                      Hd, 10.0f, hs2[0], out2[0], nullptr);
          };
          for (int i = 0; i < 20; ++i) run();
          CK(cudaEventRecord(a));
          const int iters = 200;
          for (int i = 0; i < iters; ++i) run();
          CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
          float ms; CK(cudaEventElapsedTime(&ms, a, b));
          std::printf("fp4 moe %d rows, %d slots, %s: %.1f us, %.0f GB/s\n", rows, slots,
                      v == 0 ? "unstaged" : v == 1 ? "staged" : "staged + down twin", 1000.0 * ms / iters,
                      bytes / (ms / iters * 1e-3) / 1e9);
        }
      }
    }
    mirage_glm53_moe_set_staged(prev);
    mirage_glm53_set_moe_down2(prev_down2);
    for (int v = 0; v < 2; ++v) { CK(cudaFree(hs2[v])); CK(cudaFree(out2[v])); }
    CK(cudaFree(didx)); CK(cudaFree(dwt)); CK(cudaFree(dx)); CK(cudaFree(sexp)); CK(cudaFree(nsl)); CK(cudaFree(sw));
  }
  // ------------------------------------------------------------------ grouped-GEMM MoE (prefill chunks, roadmap 2b)
  // The chunk path must reproduce the proven span path to the bit: moe_rows_fp4 over the same tokens in 16-row spans
  // (moe_prep's union slots, the span's other tokens at weight 0) vs the grouped GEMM (each expert's gate / up / down
  // once over its gathered tokens, then the per-token combine). 288 routed experts (the model's) + the shared one at
  // index 288: realistic groups (most experts a few tokens, some none, popular ones several groups). Synthetic NVFP4
  // straight from a hash (the quantizer is gated above); global scales ~5e-3 keep gate / up mostly inside the clamp.
  {
    const int GE = 288, GE1 = GE + 1, Cmax = 1024;
    const long long gu_v = 2LL * I * Hd, dn_v = static_cast<long long>(Hd) * I;  // values per expert tensor
    std::uint8_t *gq_gu, *gs_gu, *gq_dn, *gs_dn;
    CK(cudaMalloc(&gq_gu, GE1 * gu_v / 2)); CK(cudaMalloc(&gs_gu, GE1 * gu_v / 16));
    CK(cudaMalloc(&gq_dn, GE1 * dn_v / 2)); CK(cudaMalloc(&gs_dn, GE1 * dn_v / 16));
    auto fill = [&](std::uint8_t* p, long long n, unsigned seed, unsigned base, unsigned span) {
      fill_hash<<<static_cast<unsigned>((n + 255) / 256), 256>>>(p, n, seed, base, span);
      CK(cudaGetLastError());
    };
    fill(gq_gu, GE1 * gu_v / 2, 11, 0, 0); fill(gs_gu, GE1 * gu_v / 16, 12, 0x20, 0x30);
    fill(gq_dn, GE1 * dn_v / 2, 13, 0, 0); fill(gs_dn, GE1 * dn_v / 16, 14, 0x20, 0x30);
    std::vector<float> ggs(3 * GE1);
    std::uniform_real_distribution<float> ugs(0.003f, 0.006f);
    for (auto& v : ggs) v = ugs(rng);
    float* dggs = dev(ggs);
    // routing: fp8t_test's grouped generator (Zipf-0.9 popularity over a shuffled order + token locality), so the
    // union over k consecutive tokens grows roughly as the real text's (printed for context)
    std::mt19937 rr(123);
    std::vector<int> order(GE);
    for (int i = 0; i < GE; ++i) order[i] = i;
    std::shuffle(order.begin(), order.end(), rr);
    std::vector<double> popw(GE);
    for (int i = 0; i < GE; ++i) popw[i] = 1.0 / std::pow(i + 1, 0.9);
    std::discrete_distribution<int> pop(popw.begin(), popw.end());
    std::uniform_real_distribution<float> uw(0.05f, 0.6f);
    std::bernoulli_distribution keepd(0.22);
    std::vector<int> cidx(static_cast<size_t>(Cmax) * top);
    std::vector<float> cwt(static_cast<size_t>(Cmax) * top);
    for (int t = 0; t < Cmax; ++t) {
      int picked[8], np = 0;
      if (t > 0)
        for (int k = 0; k < top && np < top; ++k)
          if (keepd(rr)) {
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
    for (int k : {1, 2, 4, 8, 16}) {
      double sum = 0; int cnt = 0;
      for (int t = 0; t + k <= 256; ++t) {
        std::vector<int> u(cidx.begin() + t * top, cidx.begin() + (t + k) * top);
        std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
        sum += static_cast<double>(u.size()); ++cnt;
      }
      std::printf("fp4 grouped routing (synthetic): distinct experts over k=%d consecutive tokens: %.1f\n", k, sum / cnt);
    }
    std::vector<std::uint16_t> xc(static_cast<size_t>(Cmax) * Hd);
    {
      std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : xc) v = f_to_bf16(nd(rng));
    }
    std::uint16_t* dxc = dev(xc);
    int* dcidx = dev(cidx);
    float* dcwt = dev(cwt);
    const int maxg = mirage_glm53_moe_gemm_max_groups(Cmax, top, GE);
    int *g_ge, *g_pt, *g_ng, *g_cp, *g_scr, *sexp, *nsl;
    float *g_cc, *g_acc, *dref, *dog, *sw;
    void *g_h, *hs;
    CK(cudaMalloc(&g_ge, maxg * 4)); CK(cudaMalloc(&g_pt, static_cast<size_t>(maxg) * 16 * 4));
    CK(cudaMalloc(&g_ng, 2 * 4)); CK(cudaMalloc(&g_cp, static_cast<size_t>(Cmax) * (top + 1) * 4));
    CK(cudaMalloc(&g_cc, static_cast<size_t>(Cmax) * (top + 1) * 4)); CK(cudaMalloc(&g_scr, 3 * GE * 4));
    CK(cudaMalloc(&g_h, static_cast<size_t>(maxg) * 16 * I * 2));
    CK(cudaMalloc(&g_acc, static_cast<size_t>(maxg) * 16 * Hd * 4));
    CK(cudaMalloc(&dref, static_cast<size_t>(Cmax) * Hd * 4)); CK(cudaMalloc(&dog, static_cast<size_t>(Cmax) * Hd * 4));
    CK(cudaMalloc(&sexp, 129 * 4)); CK(cudaMalloc(&nsl, 4)); CK(cudaMalloc(&sw, 129 * 16 * 4));
    CK(cudaMalloc(&hs, static_cast<size_t>(129) * 16 * I * 2));
    auto span_ref = [&](const int* di, const float* dw, int C) {  // the proven path: 16-row spans (the last may be short)
      for (int s = 0; s * 16 < C; ++s) {
        const int Rr = std::min(16, C - s * 16);
        CK(mirage_glm53_moe_prep(di + s * 16 * top, dw + s * 16 * top, Rr, top, GE, 1, sexp, sw, nsl, nullptr));
        CK(mirage_glm53_moe_rows_fp4(dxc + static_cast<size_t>(s) * 16 * Hd, Rr, std::min(Rr * top, GE) + 1, sexp, sw, nsl,
                                     gq_gu, gs_gu, gq_dn, gs_dn, dggs, GE, I, Hd, 10.0f, hs,
                                     dref + static_cast<size_t>(s) * 16 * Hd, nullptr));
      }
    };
    auto grouped = [&](const int* di, const float* dw, int C) {
      CK(mirage_glm53_moe_gemm_prep_fp4(di, dw, C, top, GE, dggs, maxg, g_scr, g_ge, g_pt, g_ng, g_cp, g_cc, nullptr));
      CK(mirage_glm53_moe_gemm_fp4(dxc, C, top, maxg, g_ge, g_pt, g_ng, g_cp, g_cc, gq_gu, gs_gu, gq_dn, gs_dn, dggs, GE,
                                   I, Hd, 10.0f, g_h, g_acc, dog, nullptr));
    };
    auto compare = [&](const char* what, int C) {
      CK(cudaDeviceSynchronize());
      auto rf = host(dref, static_cast<size_t>(C) * Hd), og = host(dog, static_cast<size_t>(C) * Hd);
      double maxd = 0;
      const int diffs = bytes_differ(rf, og, &maxd);
      const int ng = host(g_ng, 2)[0];
      std::printf("fp4 grouped %s C=%d: %d groups, elements differing from moe_rows_fp4 spans: %d of %d (max |d| %.3g; "
                  "want 0)\n", what, C, ng, diffs, C * Hd, maxd);
      if (diffs) ++fails;
    };
    for (int C : {256, 512, 1024, 40}) {  // 40: spans of 16, 16 and 8 rows (the last on the Hi = false kernel)
      span_ref(dcidx, dcwt, C);
      grouped(dcidx, dcwt, C);
      compare("random routing", C);
    }
    {  // a second grouped run of C = 512: the scatter's atomics may order a group's tokens differently, same bytes
      span_ref(dcidx, dcwt, 512);
      grouped(dcidx, dcwt, 512);
      auto pt1 = host(g_pt, static_cast<size_t>(maxg) * 16);
      grouped(dcidx, dcwt, 512);
      auto pt2 = host(g_pt, static_cast<size_t>(maxg) * 16);
      std::printf("fp4 grouped C=512 rerun: token order within groups %s\n", pt1 == pt2 ? "unchanged" : "changed");
      compare("rerun", 512);
    }
    {  // edge groups (C = 64): expert 7 has 17 tokens (16 + 1), expert 5 exactly 16, expert 9 none; top-k shuffled
      const int C = 64;
      std::vector<int> eidx(static_cast<size_t>(C) * top);
      std::vector<float> ewt(static_cast<size_t>(C) * top);
      std::mt19937 er(55);
      std::uniform_real_distribution<float> ew(0.05f, 0.6f);
      for (int t = 0; t < C; ++t) {
        int pk[8], np = 0;
        if (t < 17) pk[np++] = 7;
        if (t < 16) pk[np++] = 5;
        while (np < top) {
          const int e = static_cast<int>(er() % GE);
          if (e == 9) continue;
          bool dup = false;
          for (int j = 0; j < np; ++j) dup = dup || pk[j] == e;
          if (!dup) pk[np++] = e;
        }
        for (int a = 0; a < top; ++a) std::swap(pk[a], pk[er() % top]);
        for (int k = 0; k < top; ++k) { eidx[t * top + k] = pk[k]; ewt[t * top + k] = ew(er); }
      }
      int* deidx = dev(eidx);
      float* dewt = dev(ewt);
      span_ref(deidx, dewt, C);
      grouped(deidx, dewt, C);
      compare("edge groups", C);
      CK(cudaFree(deidx)); CK(cudaFree(dewt));
    }
    {  // host FP64 spot check (C = 512, three tokens): h vs the stated numerics, then the down + combine vs FP64
      const int C = 512;
      span_ref(dcidx, dcwt, C);
      grouped(dcidx, dcwt, C);
      CK(cudaDeviceSynchronize());
      auto og = host(dog, static_cast<size_t>(C) * Hd);
      auto cph = host(g_cp, static_cast<size_t>(C) * (top + 1));
      auto cch = host(g_cc, static_cast<size_t>(C) * (top + 1));
      auto geh = host(g_ge, maxg);
      auto hh = host(static_cast<std::uint16_t*>(g_h), static_cast<size_t>(maxg) * 16 * I);
      auto hq_gu = host(gq_gu, GE1 * gu_v / 2), hs_gu = host(gs_gu, GE1 * gu_v / 16);
      auto hq_dn = host(gq_dn, GE1 * dn_v / 2), hs_dn = host(gs_dn, GE1 * dn_v / 16);
      auto deq = [](const std::vector<std::uint8_t>& q, const std::vector<std::uint8_t>& s, long long v) {
        const std::uint8_t byte = q[v / 2];
        return e2m1_to_f((v % 2) ? (byte >> 4) : (byte & 0xfU)) * e4m3_to_f(s[v / 16]);
      };
      int hmis = 0, hchk = 0, order_bad = 0;
      const int before = fails;
      for (int t : {0, 137, 400}) {
        std::vector<double> ref(Hd, 0.0), mag(Hd, 0.0);
        std::vector<float> xf(Hd);
        for (int k = 0; k < Hd; ++k) xf[k] = f16r(bf16_to_f(xc[static_cast<size_t>(t) * Hd + k]));
        int prev_e = -1;
        for (int j = 0; j <= top; ++j) {
          const int perm = cph[t * (top + 1) + j];
          const int ge = geh[perm / 16];
          const int e = ge < 0 ? GE : ge;
          if (j < top && !(e > prev_e)) ++order_bad;  // the plan: ascending expert id, the shared slot last
          if (j == top && ge >= 0) ++order_bad;
          prev_e = e;
          float weight = 1.0f;
          if (j < top)
            for (int k = 0; k < top; ++k)
              if (cidx[t * top + k] == e) weight = cwt[t * top + k];
          const float gsg = ggs[e], gsu = ggs[GE1 + e], gsd = ggs[2 * GE1 + e];
          const float coef = gsd * weight;  // fp4_down_rows' gd * w: one FP32 multiply
          if (std::memcmp(&cch[t * (top + 1) + j], &coef, 4) != 0) ++order_bad;
          const std::uint16_t* hrow = hh.data() + static_cast<size_t>(perm) * I;
          for (int n = 0; n < I; n += (t == 0 ? 1 : 7)) {
            double ag = 0, au = 0;
            for (int k = 0; k < Hd; ++k) {
              ag += static_cast<double>(xf[k]) * deq(hq_gu, hs_gu, e * gu_v + static_cast<long long>(n) * Hd + k);
              au += static_cast<double>(xf[k]) * deq(hq_gu, hs_gu, e * gu_v + static_cast<long long>(I + n) * Hd + k);
            }
            const float gv = std::fmin(bf16r(static_cast<float>(ag) * gsg), 10.0f);
            const float uv = std::fmin(std::fmax(bf16r(static_cast<float>(au) * gsu), -10.0f), 10.0f);
            const float h = f16r(bf16r(bf16r(gv / (1.0f + std::exp(-gv))) * uv));
            __half_raw hr; hr.x = hrow[n];
            ++hchk;
            if (std::fabs(__half2float(__half(hr)) - h) > 1e-2f * std::fabs(h) + 1e-3f) ++hmis;
          }
          for (int c = 0; c < Hd; ++c) {
            double acc = 0, m = 0;
            for (int n = 0; n < I; ++n) {
              __half_raw hr; hr.x = hrow[n];
              const double t2 = static_cast<double>(__half2float(__half(hr))) * deq(hq_dn, hs_dn, e * dn_v + static_cast<long long>(c) * I + n);
              acc += t2; m += std::fabs(t2);
            }
            ref[c] += acc * gsd * weight;
            mag[c] += m * gsd * weight;
          }
        }
        for (int c = 0; c < Hd; c += 7) check("fp4 grouped host", og[static_cast<size_t>(t) * Hd + c], ref[c], mag[c]);
      }
      std::printf("fp4 grouped C=%d host: h mismatches %d of %d (BF16 rounding boundaries), plan order / coefficient "
                  "errors %d, down + combine vs FP64: %s\n", C, hmis, hchk, order_bad, fails == before ? "ok" : "FAIL");
      if (hmis > hchk / 50 || order_bad) ++fails;
    }
    if (timing) {
      cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
      for (int C : {256, 512, 1024}) {
        int span_un = 0;  // expert streams the span path loads (the union + shared per 16-row span)
        for (int s = 0; s * 16 < C; ++s) {
          std::vector<int> u(cidx.begin() + s * 16 * top, cidx.begin() + std::min(C, s * 16 + 16) * top);
          std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
          span_un += static_cast<int>(u.size()) + 1;
        }
        auto time_it = [&](auto fn) {
          for (int i = 0; i < 5; ++i) fn();
          CK(cudaEventRecord(a));
          for (int i = 0; i < 30; ++i) fn();
          CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
          float ms; CK(cudaEventElapsedTime(&ms, a, b));
          return ms / 30;
        };
        const float ms_span = time_it([&] { span_ref(dcidx, dcwt, C); });
        const float ms_grp = time_it([&] { grouped(dcidx, dcwt, C); });
        const int ng = host(g_ng, 2)[0];
        const double per = 3.0 * I * Hd * (0.5 + 1.0 / 16);  // NVFP4 gate + up + down bytes per expert stream
        // the grouped GB/s is effective (an expert's later groups re-read its weights from L2); the wall-time ratio is
        // the honest number
        std::printf("fp4 grouped C=%4d: spans %d expert-streams %.2f ms (%.0f GB/s) | grouped %d groups %.2f ms "
                    "(%.0f GB/s eff.) | %.1fx fewer expert loads, %.2fx faster\n", C, span_un, ms_span,
                    span_un * per / (ms_span * 1e-3) / 1e9, ng, ms_grp, ng * per / (ms_grp * 1e-3) / 1e9,
                    static_cast<double>(span_un) / ng, ms_span / ms_grp);
      }
    }
    CK(cudaFree(gq_gu)); CK(cudaFree(gs_gu)); CK(cudaFree(gq_dn)); CK(cudaFree(gs_dn)); CK(cudaFree(dggs));
    CK(cudaFree(dxc)); CK(cudaFree(dcidx)); CK(cudaFree(dcwt)); CK(cudaFree(g_ge)); CK(cudaFree(g_pt));
    CK(cudaFree(g_ng)); CK(cudaFree(g_cp)); CK(cudaFree(g_cc)); CK(cudaFree(g_scr)); CK(cudaFree(g_h));
    CK(cudaFree(g_acc)); CK(cudaFree(dref)); CK(cudaFree(dog)); CK(cudaFree(sexp)); CK(cudaFree(nsl));
    CK(cudaFree(sw)); CK(cudaFree(hs));
  }
  // ------------------------------------------------------------------ W4A16 GEMV (the drafter's FP8 matrices)
  for (const auto& [N, K] : std::vector<std::pair<int, int>>{{1536, 4096}, {256, 4096}, {4096, 3072}}) {
    auto w8 = rand_fp8(static_cast<size_t>(N) * K, 24.0f);
    for (int i = 0; i < 64; ++i) w8[i] = 0;  // a zero block
    std::vector<float> rs8(N);
    for (int n = 0; n < N; ++n) rs8[n] = 0.001f * static_cast<float>(1 + n % 7);
    void *dw8, *dq, *dsb, *dx, *dy;
    float *drs, *dg;
    CK(cudaMalloc(&dw8, w8.size())); CK(cudaMalloc(&dq, w8.size() / 2)); CK(cudaMalloc(&dsb, w8.size() / 16));
    CK(cudaMalloc(&drs, N * 4)); CK(cudaMalloc(&dg, N * 4));
    CK(cudaMemcpy(dw8, w8.data(), w8.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(drs, rs8.data(), N * 4, cudaMemcpyHostToDevice));
    CK(mirage_glm53_w4a16_quantize(dw8, 0, drs, N, K, dq, dsb, dg, nullptr));
    std::vector<std::uint8_t> q(w8.size() / 2), sb(w8.size() / 16), hq(q.size()), hsb(sb.size());
    std::vector<float> g(N), hg(N);
    CK(cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sb.data(), dsb, sb.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g.data(), dg, N * 4, cudaMemcpyDeviceToHost));
    for (int n = 0; n < N; ++n) {  // the device formulas, host conversions
      float amax = 0.0f;
      for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(e4m3_to_f(w8[static_cast<size_t>(n) * K + k]) * rs8[n]));
      const float gg = amax > 0.0f ? amax / (6.0f * 448.0f) : 1.0f;
      hg[n] = gg;
      for (int b = 0; b < K / 16; ++b) {
        float v[16], bm = 0.0f;
        for (int j = 0; j < 16; ++j) { v[j] = e4m3_to_f(w8[static_cast<size_t>(n) * K + 16 * b + j]) * rs8[n]; bm = std::max(bm, std::fabs(v[j])); }
        const std::uint8_t s8 = f_to_e4m3(bm / 6.0f / gg);
        const float sv = e4m3_to_f(s8);
        hsb[static_cast<size_t>(n) * (K / 16) + b] = s8;
        const float inv = sv > 0.0f ? 1.0f / (sv * gg) : 0.0f;
        for (int j = 0; j < 16; j += 2) {
          const volatile float e0 = v[j] * inv, e1 = v[j + 1] * inv;
          hq[static_cast<size_t>(n) * (K / 2) + 8 * b + j / 2] = static_cast<std::uint8_t>(f_to_e2m1(e0) | (f_to_e2m1(e1) << 4));
        }
      }
    }
    int qd = 0, sd = 0, gd = 0;
    for (size_t i = 0; i < q.size(); ++i) qd += q[i] != hq[i];
    for (size_t i = 0; i < sb.size(); ++i) sd += sb[i] != hsb[i];
    for (int n = 0; n < N; ++n) gd += g[n] != hg[n];
    std::printf("w4a16 quantize %dx%d: value bytes / block scales / row scales differing from host: %d / %d / %d (want 0)\n",
                N, K, qd, sd, gd);
    if (qd || sd || gd) ++fails;
    for (int rows : {1, 8, 16}) {
      std::vector<std::uint16_t> x(static_cast<size_t>(rows) * K);
      std::uniform_real_distribution<float> u(-2.0f, 2.0f);
      for (auto& v : x) v = f_to_bf16(u(rng));
      CK(cudaMalloc(&dx, x.size() * 2)); CK(cudaMalloc(&dy, static_cast<size_t>(rows) * N * 4));
      CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
      CK(mirage_glm53_w4a16_gemv(dx, K, rows, K, dq, dsb, dg, N, dy, N, 1, nullptr));
      std::vector<float> y(static_cast<size_t>(rows) * N);
      CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
      const int before = fails;
      for (int r = 0; r < rows; ++r)
        for (int n = 0; n < N; ++n) {
          double ref = 0.0, mag = 0.0;
          for (int k = 0; k < K; ++k) {
            const std::uint8_t byte = q[static_cast<size_t>(n) * (K / 2) + k / 2];
            const double wv = e2m1_to_f((k % 2) ? (byte >> 4) : (byte & 0xfU)) *
                              e4m3_to_f(sb[static_cast<size_t>(n) * (K / 16) + k / 16]) * static_cast<double>(g[n]);
            const double t = wv * bf16_to_f(x[static_cast<size_t>(r) * K + k]);
            ref += t;
            mag += std::fabs(t);
          }
          check("w4a16 gemv", y[static_cast<size_t>(r) * N + n], ref, mag);
        }
      std::printf("w4a16 gemv %dx%d, %d rows: %s\n", N, K, rows, fails == before ? "ok" : "FAIL");
      CK(cudaFree(dx)); CK(cudaFree(dy));
    }
    CK(cudaFree(dw8)); CK(cudaFree(dq)); CK(cudaFree(dsb)); CK(cudaFree(drs)); CK(cudaFree(dg));
  }
  if (timing) {  // the drafter head: 38720 x 4096 (79 MB of values + 10 MB of block scales), 7 rows
    const int N = 38720, K = 4096, rows = 7;
    void *dq, *dsb, *dx, *dy;
    float* dg;
    CK(cudaMalloc(&dq, static_cast<size_t>(N) * K / 2)); CK(cudaMalloc(&dsb, static_cast<size_t>(N) * K / 16));
    CK(cudaMalloc(&dg, N * 4)); CK(cudaMalloc(&dx, rows * K * 2)); CK(cudaMalloc(&dy, rows * N * 4));
    CK(cudaMemset(dq, 0x22, static_cast<size_t>(N) * K / 2)); CK(cudaMemset(dsb, 0x38, static_cast<size_t>(N) * K / 16));
    CK(cudaMemset(dg, 0, N * 4)); CK(cudaMemset(dx, 0, rows * K * 2));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) mirage_glm53_w4a16_gemv(dx, K, rows, K, dq, dsb, dg, N, dy, N, 1, nullptr);
    CK(cudaEventRecord(a));
    const int iters = 100;
    for (int i = 0; i < iters; ++i) mirage_glm53_w4a16_gemv(dx, K, rows, K, dq, dsb, dg, N, dy, N, 1, nullptr);
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    const double bytes = static_cast<double>(N) * K * (0.5 + 1.0 / 16);
    std::printf("w4a16 gemv %dx%d, %d rows: %.1f us, %.0f GB/s\n", N, K, rows, 1000.0 * ms / iters,
                bytes / (ms / iters * 1e-3) / 1e9);
    CK(cudaFree(dq)); CK(cudaFree(dsb)); CK(cudaFree(dg)); CK(cudaFree(dx)); CK(cudaFree(dy));
  }
  std::printf("fp4: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}

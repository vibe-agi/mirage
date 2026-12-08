// The basis of vision_test.cu's G2 bars (roadmap #4 phase 2), CPU only: host emulations of a CORRECT kernel's
// arithmetic, run before any GPU run, so a bar is never set from the tested system.
//   attention  the tensor-core kernel's two BF16 roundings (P for the P V MMA, the output) and the CUDA-core
//              reference's one (the output), against FP64, at P = 64, 100, 1,024, 4,144: max abs of the output scale
//              and rel L2 (the design's "max abs <= 2e-3 of the scale" fails here: up to 4.8e-3)
//   GEMM       FP32-output accumulation, the tensor cores modelled pessimistically as round-toward-zero per k16 MMA
//              (Fasi et al. report truncation in HMMA accumulation) vs sequential fmaf and FP64, K = 1,024 .. 10,240
// Build: g++ -O2 -std=c++20 -Ibackend/include -I$JSON backend/tests/vision_g2_basis.cpp ; ~40 s.
#include "mirage/backends/glm53_flash/vision_host.h"

#include <cstdio>
#include <random>

namespace v = glm53_vision;
static float r16(float x) { return v::bf16_to_f32(v::f32_to_bf16(x)); }
static float rz(double x) {  // double -> float toward zero
  float f = static_cast<float>(x);
  if (std::fabs(static_cast<double>(f)) > std::fabs(x)) f = std::nextafter(f, 0.0f);
  return f;
}

static void attention() {
  std::mt19937 rng(20261117);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int P : {64, 100, 1024, 4144}) {
    const int H = 16, D = 64;
    std::vector<float> Q(size_t(H) * P * D), K(Q.size()), V(Q.size());
    for (auto* a : {&Q, &K, &V}) for (auto& x : *a) x = r16(nd(rng));
    std::vector<double> ref(size_t(P) * H * D);
    std::vector<float> fast(ref.size()), refk(ref.size());
    std::vector<double> s(P);
    std::vector<float> sf(P);
    for (int h = 0; h < H; ++h)
      for (int q = 0; q < P; ++q) {
        const float* qq = &Q[(size_t(h) * P + q) * D];
        double mx = -1e300;
        float mxf = -INFINITY;
        for (int j = 0; j < P; ++j) {
          const float* kk = &K[(size_t(h) * P + j) * D];
          double a = 0; float af = 0;
          for (int d = 0; d < D; ++d) { a += double(qq[d]) * kk[d]; af += qq[d] * kk[d]; }
          s[j] = a / 8.0; sf[j] = af;  // FP32 dot (the MMA accumulates in FP32)
          mx = std::max(mx, s[j]); mxf = std::max(mxf, sf[j] * 0.125f);
        }
        double l = 0; float lf = 0, lr = 0;
        std::vector<double> o(D, 0.0); std::vector<float> of(D, 0.0f), orf(D, 0.0f);
        for (int j = 0; j < P; ++j) {
          const double p = std::exp(s[j] - mx); l += p;
          const float pf = std::exp2((sf[j] * 0.125f * 1.4426950408889634f) - mxf * 1.4426950408889634f);
          lf += pf;
          const float pr = std::exp(sf[j] * 0.125f - mxf); lr += pr;
          const float pb = r16(pf);  // the P V MMA's BF16 P
          const float* vv = &V[(size_t(h) * P + j) * D];
          for (int d = 0; d < D; ++d) { o[d] += p * vv[d]; of[d] += pb * vv[d]; orf[d] += pr * vv[d]; }
        }
        for (int d = 0; d < D; ++d) {
          const size_t i = size_t(q) * H * D + h * D + d;
          ref[i] = o[d] / l; fast[i] = r16(of[d] / lf); refk[i] = r16(orf[d] / lr);
        }
      }
    double scale = 0; for (double x : ref) scale = std::max(scale, std::fabs(x));
    auto metr = [&](const std::vector<float>& a, const char* name, const std::vector<float>* b) {
      double mx = 0, num = 0, den = 0, ulps = 0;
      for (size_t i = 0; i < ref.size(); ++i) {
        const double r = b ? (*b)[i] : ref[i];
        const double e = std::fabs(a[i] - r);
        mx = std::max(mx, e); num += e * e; den += r * r;
        const double u = std::ldexp(1.0, std::ilogb(std::fabs(r) > 1e-30 ? r : 1e-30) - 7);  // one BF16 ulp at |r|
        ulps = std::max(ulps, e / u);
      }
      std::printf("P %5d %-28s max abs %.2e of the scale, rel L2 %.2e, max %.2f BF16 ulps of the element\n", P, name,
                  mx / scale, std::sqrt(num / den), ulps);
    };
    metr(fast, "tensor-core emu vs FP64", nullptr);
    metr(refk, "CUDA-core emu vs FP64", nullptr);
    metr(fast, "tensor-core vs CUDA-core", &refk);
  }
}

static void gemm() {
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (int K : {1024, 1176, 4096, 10240}) {
    const int M = 64, N = 256;
    std::vector<float> A(size_t(M) * K), B(size_t(N) * K);
    for (auto& x : A) x = r16(nd(rng));
    for (auto& x : B) x = r16(nd(rng) / std::sqrt(float(K)));
    double n_tc = 0, n_ref = 0, n_x = 0, den = 0;
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) {
        const float* a = &A[size_t(m) * K]; const float* b = &B[size_t(n) * K];
        double exact = 0; float ref = 0, tc = 0;
        for (int k = 0; k < K; ++k) { exact += double(a[k]) * b[k]; ref = std::fma(a[k], b[k], ref); }
        for (int k0 = 0; k0 < K; k0 += 16) {
          double blk = 0;
          for (int k = k0; k < std::min(K, k0 + 16); ++k) blk += double(a[k]) * b[k];
          tc = rz(double(tc) + blk);
        }
        n_tc += (tc - exact) * (tc - exact); n_ref += (ref - exact) * (ref - exact); n_x += (double(tc) - ref) * (double(tc) - ref);
        den += exact * exact;
      }
    std::printf("K %5d: rel L2 vs FP64: tensor-core model (RZ per k16) %.2e, CUDA-core fmaf %.2e; between them %.2e\n",
                K, std::sqrt(n_tc / den), std::sqrt(n_ref / den), std::sqrt(n_x / den));
  }
}

// ------------------------------------------------------------------------------------------------ elementwise
// The elementwise bound of every BF16-output check (approved amendment): k = 2 x a correct kernel's largest error, in
// BF16 ulps of max(|ref|, floor), floor = RMS(ref) / 64. The inputs are vision_test's G2 inputs (g2_inputs.h of
// the same distributions): N(0, 1) rows with outlier rows (|x| ~ 50-250, every 97th row from 13), SwiGLU GEMMs scaled
// so g and u cross the clamps on both sides (std 10 before the outliers), V rows with the same outliers.
static double ulp16(double x) { return std::ldexp(1.0, std::ilogb(x) - 7); }
struct Ulps {
  double max_ulps = 0, rel = 0;
};
static double g_floor_div = 64.0;  // floor = RMS(ref) / g_floor_div
static Ulps ulps_vs(const std::vector<float>& out, const std::vector<double>& ref) {
  double ss = 0;
  for (double r : ref) ss += r * r;
  const double floor_ = std::sqrt(ss / ref.size()) / g_floor_div;
  Ulps u;
  double num = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double e = std::fabs(out[i] - ref[i]);
    u.max_ulps = std::max(u.max_ulps, e / ulp16(std::max(std::fabs(ref[i]), floor_)));
    num += e * e;
  }
  u.rel = std::sqrt(num / ss);
  return u;
}
static float outlier_scale(int row) {
  if (row % 97 != 13) return 1.0f;
  const float f[3] = {50.0f, 120.0f, 250.0f};
  return f[(row / 97) % 3];
}
static void report(const char* op, const char* cmp, const Ulps& u) {
  std::printf("%-30s %-34s max %6.2f ulps (k = %d), rel L2 %.2e\n", op, cmp, u.max_ulps,
              std::max(2, static_cast<int>(std::ceil(2.0 * u.max_ulps))), u.rel);
}
static void elementwise() {
  std::mt19937 rng(97);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  // GEMMs: BF16 output and the clamped SwiGLU (with the mutation that drops the gate clamp)
  for (int pass = 0; pass < 3; ++pass) {
    const int K = pass == 0 ? 4096 : pass == 1 ? 1024 : 4096, M = 194, N = pass == 0 ? 128 : 256;
    const bool sw = pass > 0;
    const float sb = sw ? 10.0f : 1.0f;
    std::vector<float> A(size_t(M) * K), B(size_t(N) * K), bias(N);
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k) A[size_t(m) * K + k] = r16(nd(rng) * outlier_scale(m));
    for (auto& x : B) x = r16(nd(rng) * sb / std::sqrt(float(K)));
    for (auto& x : bias) x = r16(0.5f * nd(rng));
    const int NO = sw ? N / 2 : N;
    std::vector<float> fast(size_t(M) * NO), refk(fast.size()), mut(fast.size()), fr(fast.size());
    std::vector<double> host(fast.size());
    auto acc = [&](int m, int n, double& ex, float& tc, float& rf) {
      const float* a = &A[size_t(m) * K];
      const float* b = &B[size_t(n) * K];
      ex = 0;
      tc = rf = 0;
      for (int k = 0; k < K; ++k) {
        ex += double(a[k]) * b[k];
        rf = std::fma(a[k], b[k], rf);
      }
      for (int k0 = 0; k0 < K; k0 += 16) {
        double blk = 0;
        for (int k = k0; k < k0 + 16; ++k) blk += double(a[k]) * b[k];
        tc = rz(double(tc) + blk);
      }
      ex += bias[n];
      tc += bias[n];
      rf += bias[n];
    };
    auto swg = [](double g, double u, bool clamp_gate) {
      if (clamp_gate) g = std::min(g, 10.0);
      u = std::min(std::max(u, -10.0), 10.0);
      return g / (1.0 + std::exp(-g)) * u;
    };
    long crossed = 0;
    for (int m = 0; m < M; ++m)
      for (int j = 0; j < NO; ++j) {
        const size_t i = size_t(m) * NO + j;
        if (!sw) {
          double ex;
          float tc, rf;
          acc(m, j, ex, tc, rf);
          host[i] = ex;
          fast[i] = r16(tc);
          refk[i] = r16(rf);
        } else {
          const int cg = (j / 8) * 16 + j % 8;
          double eg, eu;
          float tg, tu, rg, ru;
          acc(m, cg, eg, tg, rg);
          acc(m, cg + 8, eu, tu, ru);
          crossed += (std::fabs(eg) > 10) + (std::fabs(eu) > 10);
          host[i] = swg(eg, eu, true);
          fast[i] = r16(float(swg(tg, tu, true)));
          refk[i] = r16(float(swg(rg, ru, true)));
          mut[i] = r16(float(swg(tg, tu, false)));
        }
      }
    std::vector<double> refd(refk.begin(), refk.end());
    const char* op = !sw ? "gemm BF16 (K 4096)" : pass == 1 ? "gemm SwiGLU (K 1024)" : "gemm SwiGLU (K 4096)";
    report(op, "tensor cores vs CUDA-core reference", ulps_vs(fast, refd));
    report(op, "tensor cores vs host FP64", ulps_vs(fast, host));
    report(op, "CUDA-core reference vs host FP64", ulps_vs(refk, host));
    if (sw) {
      report(op, "MUTATION no gate clamp vs host", ulps_vs(mut, host));
      std::printf("%-30s g / u beyond |10|: %.1f %% of %ld values\n", op, 100.0 * crossed / (2.0 * M * NO), 2L * M * NO);
    }
  }
  // RMSNorm-1024, QK-norm + RoPE (the norm part, head 64), LayerNorm-4096 + GELU: the GPU's FP32 sums vs double
  for (int op = 0; op < 3; ++op) {
    const int D = op == 0 ? 1024 : op == 1 ? 64 : 4096, M = 194;
    const float sx = op == 0 ? 3.0f : 2.0f, mx = op == 2 ? 0.3f : 0.0f;
    std::vector<float> x(size_t(M) * D), w(D), b(D), got(x.size());
    std::vector<double> host(x.size());
    for (int m = 0; m < M; ++m)
      for (int d = 0; d < D; ++d) x[size_t(m) * D + d] = (mx + sx * nd(rng)) * outlier_scale(m) / (op == 2 ? 1.0f : 1.0f);
    for (auto& v : w) v = r16(1.0f + 0.1f * nd(rng));
    for (auto& v : b) v = r16(0.1f * nd(rng));
    for (int m = 0; m < M; ++m) {
      const float* r = &x[size_t(m) * D];
      float ssf = 0;  // a tree order as the warp sum (pairs of halves)
      std::vector<float> t(r, r + D);
      for (auto& v : t) v = v * v;
      if (op == 2) {
        float mean_f = 0;
        std::vector<float> u(r, r + D);
        for (int w2 = D / 2; w2 >= 1; w2 /= 2)
          for (int i = 0; i < w2; ++i) u[i] += u[i + w2];
        mean_f = u[0] / D;
        for (int i = 0; i < D; ++i) t[i] = (r[i] - mean_f) * (r[i] - mean_f);
        for (int w2 = D / 2; w2 >= 1; w2 /= 2)
          for (int i = 0; i < w2; ++i) t[i] += t[i + w2];
        const float inv = 1.0f / std::sqrt(t[0] / D + 1e-5f);
        double md = 0, vd = 0;
        for (int i = 0; i < D; ++i) md += r[i];
        md /= D;
        for (int i = 0; i < D; ++i) vd += (r[i] - md) * (r[i] - md);
        vd /= D;
        const double invd = 1.0 / std::sqrt(vd + 1e-5);
        for (int i = 0; i < D; ++i) {
          const float y = (r[i] - mean_f) * inv * w[i] + b[i];
          got[size_t(m) * D + i] = r16(0.5f * y * (1.0f + std::erf(y * 0.70710678118654752f)));
          const double yd = (r[i] - md) * invd * w[i] + b[i];
          host[size_t(m) * D + i] = 0.5 * yd * (1.0 + std::erf(yd * 0.70710678118654752));
        }
        continue;
      }
      for (int w2 = D / 2; w2 >= 1; w2 /= 2)
        for (int i = 0; i < w2; ++i) t[i] += t[i + w2];
      ssf = t[0];
      double ssd = 0;
      for (int i = 0; i < D; ++i) ssd += double(r[i]) * r[i];
      const float inv = 1.0f / std::sqrt(ssf / D + 1e-5f);
      const double invd = 1.0 / std::sqrt(ssd / D + 1e-5);
      for (int i = 0; i < D; ++i) {
        got[size_t(m) * D + i] = r16(r[i] * inv * w[i]);
        host[size_t(m) * D + i] = double(r[i]) * invd * w[i];
      }
    }
    report(op == 0 ? "rmsnorm-1024" : op == 1 ? "qk-norm-64 (+ RoPE: exact rotation)" : "layernorm-4096 + gelu",
           "GPU arithmetic vs host FP64", ulps_vs(got, host));
  }
  // attention with outlier V rows: tensor cores (P in BF16) vs the CUDA-core reference, and vs FP64
  {
    const int P = 512, H = 4, D = 64;
    std::vector<float> Q(size_t(H) * P * D), Kk(Q.size()), V(Q.size());
    for (auto* a : {&Q, &Kk}) for (auto& x : *a) x = r16(nd(rng));
    for (int h = 0; h < H; ++h)
      for (int p = 0; p < P; ++p)
        for (int d = 0; d < D; ++d) V[(size_t(h) * P + p) * D + d] = r16(nd(rng) * outlier_scale(p));
    std::vector<float> fast(size_t(P) * H * D), refk(fast.size());
    std::vector<double> host(fast.size()), sc(P);
    std::vector<float> sf(P);
    for (int h = 0; h < H; ++h)
      for (int q = 0; q < P; ++q) {
        double mxd = -1e300;
        float mxf = -INFINITY;
        for (int j = 0; j < P; ++j) {
          double a = 0;
          float af = 0;
          for (int d = 0; d < D; ++d) {
            a += double(Q[(size_t(h) * P + q) * D + d]) * Kk[(size_t(h) * P + j) * D + d];
            af += Q[(size_t(h) * P + q) * D + d] * Kk[(size_t(h) * P + j) * D + d];
          }
          sc[j] = a / 8;
          sf[j] = af * 0.125f;
          mxd = std::max(mxd, sc[j]);
          mxf = std::max(mxf, sf[j]);
        }
        double l = 0;
        float lf = 0, lr = 0;
        std::vector<double> o(D, 0);
        std::vector<float> of(D, 0), orf(D, 0);
        for (int j = 0; j < P; ++j) {
          const double pd = std::exp(sc[j] - mxd);
          const float pf = std::exp2(sf[j] * 1.4426950408889634f - mxf * 1.4426950408889634f), pr = std::exp(sf[j] - mxf);
          l += pd;
          lf += pf;
          lr += pr;
          for (int d = 0; d < D; ++d) {
            const float vv = V[(size_t(h) * P + j) * D + d];
            o[d] += pd * vv;
            of[d] += r16(pf) * vv;
            orf[d] += pr * vv;
          }
        }
        for (int d = 0; d < D; ++d) {
          const size_t i = size_t(q) * H * D + h * D + d;
          host[i] = o[d] / l;
          fast[i] = r16(of[d] / lf);
          refk[i] = r16(orf[d] / lr);
        }
      }
    std::vector<double> refd(refk.begin(), refk.end());
    for (double div : {64.0, 16.0, 4.0, 1.0}) {  // its error is absolute (P's rounding, ~2^-9 of E_p |v|): the floor
      g_floor_div = div;
      char tag[64];
      std::snprintf(tag, sizeof tag, "attention, floor RMS/%g", div);
      report(tag, "tensor cores vs CUDA-core reference", ulps_vs(fast, refd));
      report(tag, "tensor cores vs host FP64", ulps_vs(fast, host));
      report(tag, "CUDA-core reference vs host FP64", ulps_vs(refk, host));
    }
    g_floor_div = 64.0;
  }
}

int main() {
  attention();
  gemm();
  elementwise();
  return 0;
}

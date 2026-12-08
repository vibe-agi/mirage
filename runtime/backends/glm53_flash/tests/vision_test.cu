// GLM vision tower on one GPU (roadmap #4 phase 2): the kernel gate G2 and the tower gate G3 (amended, plan roadmap
// #4: per image relative L2(native rows, HF FP32 rows) <= 1.5 x relative L2(HF BF16 rows, HF FP32 rows)).
//   vision_test --unit [--json OUT]
//       every kernel against a host FP32 reference on random data (vision_host.h): GEMM (each epilogue, the tower's
//       K / N, the smallest M), attention at P = 64 / 100, RMSNorm, QK-norm + RoPE, LayerNorm + GELU, patchify
//       (bit-equal); the tensor-core kernels against the CUDA-core reference kernels at the corpus patch counts with
//       their tails (P = 64, 100, 1,024, 1,536, 4,144, 4,784, 31,724; K = 1,176 included) and, for the merger's GEMMs,
//       the corpus token counts (16, 256, 384, 1,036, 1,196, 7,931); every fast kernel run twice bit-equal; GEMM and
//       attention throughput (TFLOPS) at the largest size.
//       Bars -- APPROVED pre-run amendment (plan roadmap #4, before any native-tower GPU run; basis: vision_g2_basis.cpp,
//       CPU emulations of a correct kernel): BF16 outputs rel L2 <= 4e-3 (rounding alone ~1.1-1.8e-3); FP32 GEMM
//       outputs rel L2 <= 1e-4 (tensor-core accumulation modelled as round-toward-zero per k16: 5.3e-6 at K = 4,096);
//       attention rel L2 <= 5e-3 and max abs <= 1e-2 of the output scale (P and the output rounded to BF16: rel L2
//       1.7-2.5e-3, max abs 1.5-4.8e-3 of the scale at P = 64-4,144). Elementwise, every BF16-output check: the error
//       in BF16 ulps of max(|ref|, floor) <= k, k = 2 x the emulated correct kernel's largest: GEMM BF16 / SwiGLU,
//       RMSNorm, QK-norm + RoPE, LayerNorm + GELU: floor RMS(ref) / 64, observed <= 1.00 ulp -> k = 2 (a SwiGLU without
//       its gate clamp: 55,608 ulps); attention: floor RMS(ref) (its error is absolute: P's rounding, ~2^-9 of E_p|v|),
//       observed 2.00 ulps -> k = 4 (with floor RMS / 64 it would be 65 -> k = 130, ~50-100 % of a large element).
//       Inputs exercise the failure modes: outlier rows |x| 50 / 120 / 250 (every 97th row from 13, as blocks 13-23
//       showed), SwiGLU GEMMs with g / u crossing both clamps (33 % beyond |10|), V outlier rows, sizes at the tiles'
//       edges (P = 1,020 / 1,028 / 8,188 / 8,192 / 8,196; merger M = 2,047 / 2,048 / 2,049).
//   vision_test --tower --weights MODEL_OR_FILE --ref32 DIR [--ref DIR] [--images a,b] [--repeat N] [--json OUT]
//       [--ref-kernels] [--max-tokens 8000]
//       ... and, on the same GPU, isolation (a canvas, a larger one, the first again: bit-identical: the scratch of one
//       call never reaches the next; a call holds one image, so attention cannot cross images), chunk invariance (a
//       tower with 1,024-row MLP chunks and 512-row merger chunks gives bit-identical rows on the images above them)
//       and canvases at the tiles' edges (P = 1,020 / 1,024 / 1,156: finite, run twice bit-equal).
//       the tower on step-ref32's canvases (DIR/canvas/<key>.rgb) against transformers' FP32 rows (DIR/rows/<key>.f32)
//       with DIR/ref32_report.json's per-image bound (g3_threshold_rel_l2); per-row cosine (min / mean) and the HF
//       BF16 rows (--ref DIR/rows/<key>.bf16) reported; the same canvas twice -> bit-identical rows; latency (median of
//       --repeat runs after a warm-up) per image size. PASS iff every image is within its bound and run-twice equal.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "mirage/backends/glm53_flash/vision.h"

namespace v = glm53_vision;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                            \
  do {                                                                                                   \
    const cudaError_t e_ = (x);                                                                          \
    if (e_ != cudaSuccess) {                                                                             \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));            \
      std::exit(2);                                                                                      \
    }                                                                                                    \
  } while (0)

static int failures = 0;
static nlohmann::json report = nlohmann::json::object();
static void expect(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  std::fflush(stdout);
  if (!ok) ++failures;
}

template <typename T>
static T* dev(size_t n) {
  T* p = nullptr;
  CK(cudaMalloc(&p, n * sizeof(T)));
  CK(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
template <typename T>
static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
template <typename T>
static void put(T* d, const std::vector<T>& h) {
  CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
}
static std::vector<std::uint16_t> rnd_bf16(size_t n, float scale, std::mt19937& rng, float bias = 0.0f) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::uint16_t> v(n);
  for (auto& x : v) x = v::f32_to_bf16(bias + scale * nd(rng));
  return v;
}
static std::vector<float> f32_of(const std::vector<std::uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = v::bf16_to_f32(v[i]);
  return o;
}
static double rel_l2(const float* a, const float* b, size_t n) {
  double num = 0, den = 0;
  for (size_t i = 0; i < n; ++i) {
    num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}
static double max_abs(const float* a, const float* b, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
  return m;
}
// G2's failure-mode inputs: rows with outliers (|x| 50 / 120 / 250, every 97th row from 13: the large-activation
// rows of blocks 13-23); BF16 ulps of max(|ref|, RMS(ref) / div) (the elementwise bounds)
static float outlier_scale(int row) {
  if (row % 97 != 13) return 1.0f;
  const float f[3] = {50.0f, 120.0f, 250.0f};
  return f[(row / 97) % 3];
}
static std::vector<std::uint16_t> rnd_rows(int M, int K, float scale, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<std::uint16_t> v(static_cast<size_t>(M) * K);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k) v[static_cast<size_t>(m) * K + k] = v::f32_to_bf16(scale * outlier_scale(m) * nd(rng));
  return v;
}
static double ulps_max(const float* out, const float* ref, size_t n, double div) {
  double ss = 0;
  for (size_t i = 0; i < n; ++i) ss += static_cast<double>(ref[i]) * ref[i];
  const double floor_ = std::sqrt(ss / std::max<size_t>(n, 1)) / div;
  double m = 0;
  for (size_t i = 0; i < n; ++i) {
    const double a = std::max(std::fabs(static_cast<double>(ref[i])), floor_);
    if (a <= 0) continue;
    m = std::max(m, std::fabs(static_cast<double>(out[i]) - ref[i]) / std::ldexp(1.0, std::ilogb(a) - 7));
  }
  return m;
}
static double max_abs1(const float* a, size_t n) {
  double m = 0;
  for (size_t i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i])));
  return m;
}

// ------------------------------------------------------------------------------------------------ G2: GEMM
// host reference of one mode (the inputs as the GPU sees them: BF16 values, FP32 math)
static std::vector<float> gemm_host(int mode, const std::vector<std::uint16_t>& A, int M, int K,
                                    const std::vector<std::uint16_t>& B, int N, const std::vector<std::uint16_t>& bias,
                                    const std::vector<float>& c0) {
  const auto a = f32_of(A), b = f32_of(B), bb = f32_of(bias);
  const int NO = mode == kVisSwiglu ? N / 2 : N;
  std::vector<float> out(static_cast<size_t>(M) * NO);
  auto dotp = [&](int m, int n) {
    double s = 0;
    for (int k = 0; k < K; ++k) s += static_cast<double>(a[static_cast<size_t>(m) * K + k]) * b[static_cast<size_t>(n) * K + k];
    return static_cast<float>(s) + (bb.empty() ? 0.0f : bb[n]);
  };
  for (int m = 0; m < M; ++m)
    for (int j = 0; j < NO; ++j) {
      float r;
      if (mode == kVisSwiglu) {
        const int cg = (j / 8) * 16 + j % 8;
        r = v::cpu::swiglu(dotp(m, cg), dotp(m, cg + 8));
      } else {
        r = dotp(m, j);
        if (mode == kVisResid) r += c0[static_cast<size_t>(m) * N + j];
      }
      out[static_cast<size_t>(m) * NO + j] = r;
    }
  return out;
}
// run one GEMM on the GPU; the output as float (BF16 outputs widened)
static std::vector<float> gemm_dev(int mode, const bf16* A, int M, int K, const bf16* B, int N, const bf16* bias,
                                   const std::vector<float>& c0, int ref, double* ms = nullptr, int reps = 1) {
  const int NO = mode == kVisSwiglu ? N / 2 : N;
  const bool f32 = mode == kVisF32 || mode == kVisResid;
  void* C = f32 ? static_cast<void*>(dev<float>(static_cast<size_t>(M) * NO)) : static_cast<void*>(dev<bf16>(static_cast<size_t>(M) * NO));
  if (mode == kVisResid) put(static_cast<float*>(C), c0);
  CK(mirage_glm53_vision_gemm(mode, A, M, K, B, N, bias, C, ref, nullptr));
  CK(cudaDeviceSynchronize());
  std::vector<float> out;
  if (f32) out = host(static_cast<float*>(C), static_cast<size_t>(M) * NO);
  else {
    const auto h = host(static_cast<std::uint16_t*>(C), static_cast<size_t>(M) * NO);
    out = f32_of(h);
  }
  if (ms) {  // timing (the residual mode keeps accumulating: only the time is used)
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; ++i) CK(mirage_glm53_vision_gemm(mode, A, M, K, B, N, bias, C, ref, nullptr));
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float t = 0;
    CK(cudaEventElapsedTime(&t, e0, e1));
    *ms = t / reps;
  }
  CK(cudaFree(C));
  return out;
}

static void unit_gemm(std::mt19937& rng) {
  struct Shape {
    const char* name;
    int mode, K, N;
    bool bias, tokens;  // tokens: the merger's GEMMs (M = image tokens), else the blocks' (M = patches)
  };
  const Shape shapes[] = {
      {"patch embed", kVisF32, 1176, 1024, true, false}, {"qkv", kVisF32, 1024, 3072, true, false},
      {"proj (residual)", kVisResid, 1024, 1024, true, false},
      {"mlp gate|up (swiglu)", kVisSwiglu, 1024, 8192, true, false},
      {"mlp down (residual)", kVisResid, 4096, 1024, true, false}, {"downsample", kVisBF16, 4096, 4096, true, true},
      {"merger proj", kVisF32, 4096, 4096, false, true},
      {"merger gate|up (swiglu)", kVisSwiglu, 4096, 20480, false, true},
      {"merger down", kVisBF16, 10240, 4096, false, true},
  };
  const std::vector<int> patch_ms = {64, 100, 1024, 1536, 4144, 4784, 8188, 8192, 8196, 31724};
  const std::vector<int> token_ms = {16, 256, 384, 1036, 1196, 2047, 2048, 2049, 7931};
  nlohmann::json perf = nlohmann::json::array();
  for (const Shape& sh : shapes) {
    // host check at the smallest M (both GPU paths), then fast vs ref at the corpus sizes with their tails
    const std::vector<int>& ms_list = sh.tokens ? token_ms : patch_ms;
    for (int M : ms_list) {
      const auto A = rnd_rows(M, sh.K, 1.0f, rng);  // outlier rows included
      // SwiGLU: g / u ~ N(0, 10^2) before the outliers (a third beyond |10|: both clamps, both sides)
      const float sb = (sh.mode == kVisSwiglu ? 10.0f : 1.0f) / std::sqrt(static_cast<float>(sh.K));
      const auto B = rnd_bf16(static_cast<size_t>(sh.N) * sh.K, sb, rng);
      const auto bias = sh.bias ? rnd_bf16(sh.N, 0.5f, rng) : std::vector<std::uint16_t>{};
      std::vector<float> c0;
      if (sh.mode == kVisResid) {
        c0.resize(static_cast<size_t>(M) * sh.N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& x : c0) x = nd(rng);
      }
      bf16* dA = dev<bf16>(A.size());
      bf16* dB = dev<bf16>(B.size());
      bf16* db = sh.bias ? dev<bf16>(bias.size()) : nullptr;
      put(reinterpret_cast<std::uint16_t*>(dA), A);
      put(reinterpret_cast<std::uint16_t*>(dB), B);
      if (db) put(reinterpret_cast<std::uint16_t*>(db), bias);
      const bool timing = M == ms_list.back();
      double ms = 0;
      const auto fast = gemm_dev(sh.mode, dA, M, sh.K, dB, sh.N, db, c0, 0, timing ? &ms : nullptr, 5);
      const auto fast2 = gemm_dev(sh.mode, dA, M, sh.K, dB, sh.N, db, c0, 0);
      const auto refk = gemm_dev(sh.mode, dA, M, sh.K, dB, sh.N, db, c0, 1);
      const bool bf = sh.mode == kVisBF16 || sh.mode == kVisSwiglu;
      const double tol = bf ? 4e-3 : 1e-4;
      const double r = rel_l2(fast.data(), refk.data(), fast.size());
      char buf[256];
      std::snprintf(buf, sizeof buf, "gemm %-24s M %5d K %5d N %5d: tensor cores vs CUDA-core reference rel L2 %.2e (<= %.0e)",
                    sh.name, M, sh.K, sh.N, r, tol);
      expect(r <= tol, buf);
      if (bf) {
        const double u = ulps_max(fast.data(), refk.data(), fast.size(), 64.0);
        std::snprintf(buf, sizeof buf, "gemm %-24s M %5d: elementwise %.2f BF16 ulps (<= 2)", sh.name, M, u);
        expect(u <= 2.0, buf);
      }
      expect(std::memcmp(fast.data(), fast2.data(), fast.size() * 4) == 0,
             std::string("gemm ") + sh.name + " M " + std::to_string(M) + ": run twice bit-equal");
      if (M == ms_list.front()) {
        const auto h = gemm_host(sh.mode, A, M, sh.K, B, sh.N, bias, c0);
        const double rh = rel_l2(fast.data(), h.data(), h.size()), rr = rel_l2(refk.data(), h.data(), h.size());
        std::snprintf(buf, sizeof buf, "gemm %-24s M %d: vs host FP32 tensor cores %.2e, reference %.2e (<= %.0e)",
                      sh.name, M, rh, rr, tol);
        expect(rh <= tol && rr <= tol, buf);
        if (bf) {
          const double uh = ulps_max(fast.data(), h.data(), h.size(), 64.0), ur = ulps_max(refk.data(), h.data(), h.size(), 64.0);
          std::snprintf(buf, sizeof buf, "gemm %-24s M %d: elementwise vs host %.2f / %.2f BF16 ulps (<= 2)", sh.name, M, uh, ur);
          expect(uh <= 2.0 && ur <= 2.0, buf);
        }
      }
      if (timing) {
        const double tf = 2.0 * M * sh.K * sh.N / (ms * 1e-3) / 1e12;
        std::printf("perf gemm %-24s M %5d: %.3f ms, %.1f TFLOPS\n", sh.name, M, ms, tf);
        perf.push_back({{"op", sh.name}, {"M", M}, {"K", sh.K}, {"N", sh.N}, {"ms", ms}, {"tflops", tf}});
      }
      CK(cudaFree(dA));
      CK(cudaFree(dB));
      if (db) CK(cudaFree(db));
    }
  }
  report["gemm_perf"] = perf;
}

// ------------------------------------------------------------------------------------------------ G2: attention
static std::vector<float> attn_host(const std::vector<std::uint16_t>& Q, const std::vector<std::uint16_t>& K,
                                    const std::vector<std::uint16_t>& Vt, int P, int Pp) {
  std::vector<float> out(static_cast<size_t>(P) * 1024);
  std::vector<double> sc(P);
  for (int h = 0; h < 16; ++h)
    for (int q = 0; q < P; ++q) {
      double mx = -1e300;
      for (int j = 0; j < P; ++j) {
        double s = 0;
        for (int d = 0; d < 64; ++d)
          s += static_cast<double>(v::bf16_to_f32(Q[(static_cast<size_t>(h) * Pp + q) * 64 + d])) *
               v::bf16_to_f32(K[(static_cast<size_t>(h) * Pp + j) * 64 + d]);
        sc[j] = s / 8.0;
        mx = std::max(mx, sc[j]);
      }
      double l = 0;
      for (int j = 0; j < P; ++j) l += (sc[j] = std::exp(sc[j] - mx));
      for (int d = 0; d < 64; ++d) {
        double o = 0;
        for (int j = 0; j < P; ++j) o += sc[j] * v::bf16_to_f32(Vt[(static_cast<size_t>(h) * 64 + d) * Pp + j]);
        out[static_cast<size_t>(q) * 1024 + h * 64 + d] = static_cast<float>(o / l);
      }
    }
  return out;
}

static void unit_attention(std::mt19937& rng) {
  nlohmann::json perf = nlohmann::json::array();
  for (int P : {64, 100, 1020, 1024, 1028, 1536, 4144, 4784, 8188, 8192, 8196, 31724}) {
    const int Pp = (P + 127) / 128 * 128;
    auto Q = rnd_bf16(static_cast<size_t>(16) * Pp * 64, 1.0f, rng), K = rnd_bf16(Q.size(), 1.0f, rng);
    auto Vt = rnd_bf16(Q.size(), 1.0f, rng);
    for (int h = 0; h < 16; ++h)  // V outlier rows (patches): Vt's columns
      for (int d = 0; d < 64; ++d)
        for (int p = 0; p < P; ++p)
          if (outlier_scale(p) != 1.0f) {
            auto& x = Vt[(static_cast<size_t>(h) * 64 + d) * Pp + p];
            x = v::f32_to_bf16(v::bf16_to_f32(x) * outlier_scale(p));
          }
    for (int h = 0; h < 16; ++h)  // the padding rows / columns are zero, as qk_rope writes them
      for (int p = P; p < Pp; ++p)
        for (int d = 0; d < 64; ++d) {
          Q[(static_cast<size_t>(h) * Pp + p) * 64 + d] = K[(static_cast<size_t>(h) * Pp + p) * 64 + d] = 0;
          Vt[(static_cast<size_t>(h) * 64 + d) * Pp + p] = 0;
        }
    bf16 *dQ = dev<bf16>(Q.size()), *dK = dev<bf16>(K.size()), *dV = dev<bf16>(Vt.size());
    put(reinterpret_cast<std::uint16_t*>(dQ), Q);
    put(reinterpret_cast<std::uint16_t*>(dK), K);
    put(reinterpret_cast<std::uint16_t*>(dV), Vt);
    bf16* dO = dev<bf16>(static_cast<size_t>(P) * 1024);
    auto run = [&](int ref) {
      CK(mirage_glm53_vision_attention(dQ, dK, dV, P, Pp, dO, ref, nullptr));
      CK(cudaDeviceSynchronize());
      return f32_of(host(reinterpret_cast<std::uint16_t*>(dO), static_cast<size_t>(P) * 1024));
    };
    const auto fast = run(0), fast2 = run(0), refk = run(1);
    const double scale = max_abs1(refk.data(), refk.size());
    const double err = max_abs(fast.data(), refk.data(), fast.size()), rl = rel_l2(fast.data(), refk.data(), fast.size());
    char buf[220];
    std::snprintf(buf, sizeof buf, "attention P %5d: tensor cores vs CUDA-core reference rel L2 %.2e (<= 5e-3), max abs "
                  "%.2e of the scale (<= 1e-2)", P, rl, err / scale);
    expect(rl <= 5e-3 && err <= 1e-2 * scale, buf);
    {
      const double u = ulps_max(fast.data(), refk.data(), fast.size(), 1.0);
      std::snprintf(buf, sizeof buf, "attention P %5d: elementwise %.2f BF16 ulps of max(|ref|, RMS) (<= 4)", P, u);
      expect(u <= 4.0, buf);
    }
    expect(fast == fast2, "attention P " + std::to_string(P) + ": run twice bit-equal");
    if (P <= 100) {
      const auto h = attn_host(Q, K, Vt, P, Pp);
      const double eh = max_abs(fast.data(), h.data(), h.size()), er = max_abs(refk.data(), h.data(), h.size());
      const double lh = rel_l2(fast.data(), h.data(), h.size()), lr = rel_l2(refk.data(), h.data(), h.size());
      std::snprintf(buf, sizeof buf, "attention P %d vs host FP64: tensor cores rel L2 %.2e max %.2e, reference rel L2 "
                    "%.2e max %.2e of the scale (<= 5e-3, <= 1e-2)", P, lh, eh / scale, lr, er / scale);
      expect(lh <= 5e-3 && lr <= 5e-3 && eh <= 1e-2 * scale && er <= 1e-2 * scale, buf);
      const double uf = ulps_max(fast.data(), h.data(), h.size(), 1.0), ur = ulps_max(refk.data(), h.data(), h.size(), 1.0);
      std::snprintf(buf, sizeof buf, "attention P %d vs host FP64: elementwise %.2f (<= 4) / %.2f (<= 2) BF16 ulps", P, uf, ur);
      expect(uf <= 4.0 && ur <= 2.0, buf);
    }
    if (P == 31724 || P == 4784 || P == 8192) {
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      CK(cudaEventRecord(e0));
      for (int i = 0; i < 3; ++i) CK(mirage_glm53_vision_attention(dQ, dK, dV, P, Pp, dO, 0, nullptr));
      CK(cudaEventRecord(e1));
      CK(cudaEventSynchronize(e1));
      float t = 0;
      CK(cudaEventElapsedTime(&t, e0, e1));
      const double ms = t / 3, tf = 4.0 * P * static_cast<double>(P) * 1024 / (ms * 1e-3) / 1e12;
      std::printf("perf attention P %5d: %.2f ms per block, %.1f TFLOPS\n", P, ms, tf);
      perf.push_back({{"P", P}, {"ms", ms}, {"tflops", tf}});
    }
    CK(cudaFree(dQ));
    CK(cudaFree(dK));
    CK(cudaFree(dV));
    CK(cudaFree(dO));
  }
  report["attention_perf"] = perf;
}

// ------------------------------------------------------------------------------------------------ G2: small ops
// Contraction probe of this file's host code (build.sh: -Xcompiler -ffp-contract=off): a * b + c with a = b = 1 + 2^-12,
// c = -(1 + 2^-11) is 0 rounded twice and 2^-24 fused; volatile loads keep it from being folded.
static float probe_mul_add() {
  volatile float va = 1.0f + 0x1p-12f, vb = 1.0f + 0x1p-12f, vc = -(1.0f + 0x1p-11f);
  const float a = va, b = vb, c = vc;
  return a * b + c;
}

static void unit_small(std::mt19937& rng) {
  expect(probe_mul_add() == 0.0f, "host code built without FP contraction (build.sh -Xcompiler -ffp-contract=off)");
  // patchify: bit-equal to the host's pixel values rounded to BF16 (vision_host_test pins the host's to the exact
  // table): a 28 x 28 canvas holding every channel value 0..255, a random 84 x 112 canvas and a 448 x 448 one
  for (auto [H, W] : {std::pair{28, 28}, std::pair{84, 112}, std::pair{448, 448}}) {
    std::vector<std::uint8_t> rgb(static_cast<size_t>(H) * W * 3);
    if (H == 28) {
      for (size_t i = 0; i < rgb.size() / 3; ++i)
        for (int c = 0; c < 3; ++c) rgb[i * 3 + c] = static_cast<std::uint8_t>((3 * i + 85 * c) & 0xff);
    } else {
      for (auto& b : rgb) b = static_cast<std::uint8_t>(rng() & 0xff);
    }
    const v::Grid g = v::grid_of(H, W);
    std::uint8_t* dc = dev<std::uint8_t>(rgb.size());
    put(dc, rgb);
    bf16* dp = dev<bf16>(static_cast<size_t>(g.patches) * v::kInDim);
    CK(mirage_glm53_vision_patchify(dc, H, W, dp, nullptr));
    CK(cudaDeviceSynchronize());
    const auto got = host(reinterpret_cast<std::uint16_t*>(dp), static_cast<size_t>(g.patches) * v::kInDim);
    size_t bad = 0;
    for (int p = 0; p < g.patches; ++p)
      for (int e = 0; e < v::kInDim; ++e)
        bad += got[static_cast<size_t>(p) * v::kInDim + e] != v::f32_to_bf16(v::pixel_value(rgb.data(), g, p, e));
    expect(bad == 0, "patchify " + std::to_string(H) + " x " + std::to_string(W) + ": bit-equal to the host (" +
                         std::to_string(bad) + " differ)");
    CK(cudaFree(dc));
    CK(cudaFree(dp));
  }
  // RMSNorm-1024
  {
    const int M = 300;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> x(static_cast<size_t>(M) * 1024);
    for (int m = 0; m < M; ++m)  // the residual stream's outlier rows (|x| ~ 50-250)
      for (int d = 0; d < 1024; ++d) x[static_cast<size_t>(m) * 1024 + d] = nd(rng) * outlier_scale(m) / (outlier_scale(m) > 1 ? 3.0f : 1.0f);
    const auto w = rnd_bf16(1024, 0.1f, rng, 1.0f);
    float* dx = dev<float>(x.size());
    put(dx, x);
    bf16* dw = dev<bf16>(1024);
    put(reinterpret_cast<std::uint16_t*>(dw), w);
    bf16* dy = dev<bf16>(x.size());
    CK(mirage_glm53_vision_rmsnorm(dx, M, dw, dy, nullptr));
    CK(cudaDeviceSynchronize());
    const auto y = f32_of(host(reinterpret_cast<std::uint16_t*>(dy), x.size()));
    std::vector<float> ref(x.size());
    v::cpu::rmsnorm(x.data(), M, 1024, w, ref.data());
    const double r = rel_l2(y.data(), ref.data(), y.size());
    expect(r <= 4e-3, "rmsnorm vs host: rel L2 " + std::to_string(r));
    const double u = ulps_max(y.data(), ref.data(), y.size(), 64.0);
    expect(u <= 2.0, "rmsnorm vs host: elementwise " + std::to_string(u) + " BF16 ulps (<= 2)");
    CK(cudaFree(dx));
    CK(cudaFree(dw));
    CK(cudaFree(dy));
  }
  // QK-norm + RoPE + the V transpose, against the host forward's formulas (a 56 x 84 grid: P = 24 ... use 168 x 112)
  {
    const int H = 168, W = 112;
    const v::Grid g = v::grid_of(H, W);
    const int P = g.patches, Pp = (P + 127) / 128 * 128;
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> qkv(static_cast<size_t>(P) * 3072);
    for (int p = 0; p < P; ++p)
      for (int i = 0; i < 3072; ++i) qkv[static_cast<size_t>(p) * 3072 + i] = nd(rng) * outlier_scale(p);
    const auto qn = rnd_bf16(64, 0.1f, rng, 1.0f), kn = rnd_bf16(64, 0.1f, rng, 1.0f);
    float* dqkv = dev<float>(qkv.size());
    put(dqkv, qkv);
    bf16 *dqn = dev<bf16>(64), *dkn = dev<bf16>(64);
    put(reinterpret_cast<std::uint16_t*>(dqn), qn);
    put(reinterpret_cast<std::uint16_t*>(dkn), kn);
    bf16 *dQ = dev<bf16>(static_cast<size_t>(16) * Pp * 64), *dK = dev<bf16>(static_cast<size_t>(16) * Pp * 64),
         *dV = dev<bf16>(static_cast<size_t>(16) * Pp * 64);
    CK(mirage_glm53_vision_qk_rope(dqkv, P, Pp, g.gw, dqn, dkn, dQ, dK, dV, nullptr));
    CK(cudaDeviceSynchronize());
    const auto Q = f32_of(host(reinterpret_cast<std::uint16_t*>(dQ), static_cast<size_t>(16) * Pp * 64));
    const auto K = f32_of(host(reinterpret_cast<std::uint16_t*>(dK), static_cast<size_t>(16) * Pp * 64));
    const auto Vt = f32_of(host(reinterpret_cast<std::uint16_t*>(dV), static_cast<size_t>(16) * Pp * 64));
    const auto f = v::inv_freq();
    double num = 0, den = 0, vbad = 0, pad = 0;
    std::vector<float> gotv, expv;  // the Q / K values, for the elementwise bound
    for (int p = 0; p < P; ++p) {
      int hh, ww;
      v::patch_pos(g, p, hh, ww);
      for (int h = 0; h < 16; ++h) {
        for (int which = 0; which < 2; ++which) {
          const float* src = qkv.data() + static_cast<size_t>(p) * 3072 + which * 1024 + h * 64;
          double ss = 0;
          for (int d = 0; d < 64; ++d) ss += static_cast<double>(src[d]) * src[d];
          const float inv = 1.0f / std::sqrt(static_cast<float>(ss / 64) + 1e-5f);
          const auto& nw = which ? kn : qn;
          const auto& got = which ? K : Q;
          for (int j = 0; j < 32; ++j) {
            const float a = src[j] * inv * v::bf16_to_f32(nw[j]), b = src[j + 32] * inv * v::bf16_to_f32(nw[j + 32]);
            const float ang = v::rope_angle(hh, ww, j, f), c = std::cos(ang), s = std::sin(ang);
            const float e0 = a * c - b * s, e1 = b * c + a * s;
            const float g0 = got[(static_cast<size_t>(h) * Pp + p) * 64 + j], g1 = got[(static_cast<size_t>(h) * Pp + p) * 64 + j + 32];
            num += (g0 - e0) * (g0 - e0) + (g1 - e1) * (g1 - e1);
            den += e0 * e0 + e1 * e1;
            gotv.push_back(g0);
            gotv.push_back(g1);
            expv.push_back(e0);
            expv.push_back(e1);
          }
        }
        for (int d = 0; d < 64; ++d)
          vbad += Vt[(static_cast<size_t>(h) * 64 + d) * Pp + p] != v::bf16_to_f32(v::f32_to_bf16(qkv[static_cast<size_t>(p) * 3072 + 2048 + h * 64 + d]));
      }
    }
    for (int h = 0; h < 16; ++h)
      for (int p = P; p < Pp; ++p)
        for (int d = 0; d < 64; ++d)
          pad += Q[(static_cast<size_t>(h) * Pp + p) * 64 + d] != 0 || K[(static_cast<size_t>(h) * Pp + p) * 64 + d] != 0 ||
                 Vt[(static_cast<size_t>(h) * 64 + d) * Pp + p] != 0;
    const double r = std::sqrt(num / den);
    expect(r <= 4e-3, "qk_rope vs host (norm, RoPE on the patch grid): rel L2 " + std::to_string(r));
    const double uq = ulps_max(gotv.data(), expv.data(), gotv.size(), 64.0);
    expect(uq <= 2.0, "qk_rope vs host: elementwise " + std::to_string(uq) + " BF16 ulps (<= 2)");
    expect(vbad == 0, "qk_rope: Vt is V transposed, BF16-rounded (" + std::to_string(vbad) + " differ)");
    expect(pad == 0, "qk_rope: the padding rows / columns are zero");
    CK(cudaFree(dqkv));
    CK(cudaFree(dqn));
    CK(cudaFree(dkn));
    CK(cudaFree(dQ));
    CK(cudaFree(dK));
    CK(cudaFree(dV));
  }
  // LayerNorm-4096 + GELU
  {
    const int M = 120;
    std::normal_distribution<float> nd(0.3f, 2.0f);
    std::vector<float> x(static_cast<size_t>(M) * 4096);
    for (int m = 0; m < M; ++m)
      for (int d = 0; d < 4096; ++d) x[static_cast<size_t>(m) * 4096 + d] = nd(rng) * outlier_scale(m);
    const auto w = rnd_bf16(4096, 0.1f, rng, 1.0f), b = rnd_bf16(4096, 0.1f, rng);
    float* dx = dev<float>(x.size());
    put(dx, x);
    bf16 *dw = dev<bf16>(4096), *db = dev<bf16>(4096), *dy = dev<bf16>(x.size());
    put(reinterpret_cast<std::uint16_t*>(dw), w);
    put(reinterpret_cast<std::uint16_t*>(db), b);
    CK(mirage_glm53_vision_layernorm_gelu(dx, M, dw, db, dy, nullptr));
    CK(cudaDeviceSynchronize());
    const auto y = f32_of(host(reinterpret_cast<std::uint16_t*>(dy), x.size()));
    std::vector<float> ref(x.size());
    for (int m = 0; m < M; ++m) {
      const float* r = x.data() + static_cast<size_t>(m) * 4096;
      double mean = 0, var = 0;
      for (int d = 0; d < 4096; ++d) mean += r[d];
      mean /= 4096;
      for (int d = 0; d < 4096; ++d) var += (r[d] - mean) * (r[d] - mean);
      var /= 4096;
      const float inv = 1.0f / std::sqrt(static_cast<float>(var) + 1e-5f);
      for (int d = 0; d < 4096; ++d)
        ref[static_cast<size_t>(m) * 4096 + d] =
            v::cpu::gelu((r[d] - static_cast<float>(mean)) * inv * v::bf16_to_f32(w[d]) + v::bf16_to_f32(b[d]));
    }
    const double r = rel_l2(y.data(), ref.data(), y.size());
    expect(r <= 4e-3, "layernorm_gelu vs host: rel L2 " + std::to_string(r));
    const double u = ulps_max(y.data(), ref.data(), y.size(), 64.0);
    expect(u <= 2.0, "layernorm_gelu vs host: elementwise " + std::to_string(u) + " BF16 ulps (<= 2)");
    CK(cudaFree(dx));
    CK(cudaFree(dw));
    CK(cudaFree(db));
    CK(cudaFree(dy));
  }
}

// ------------------------------------------------------------------------------------------------ G3: the tower
static std::string arg(int argc, char** argv, const std::string& k, const std::string& d) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == k) return argv[i + 1];
  return d;
}
static bool flag(int argc, char** argv, const std::string& k) {
  for (int i = 1; i < argc; ++i)
    if (argv[i] == k) return true;
  return false;
}
static std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static int tower(int argc, char** argv) {
  const std::string ref32 = arg(argc, argv, "--ref32", ""), refdir = arg(argc, argv, "--ref", "");
  const int repeat = std::stoi(arg(argc, argv, "--repeat", "3"));
  const int max_tokens = std::stoi(arg(argc, argv, "--max-tokens", "8000"));
  const bool refk = flag(argc, argv, "--ref-kernels");
  const std::string want = "," + arg(argc, argv, "--images", "") + ",";
  auto t0 = std::chrono::steady_clock::now();
  const v::TowerWeights W = v::load_weights(arg(argc, argv, "--weights", ""));
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  v::GpuTower tw(W, max_tokens, refk);
  CK(cudaDeviceSynchronize());
  std::printf("tower: weights read %.1f s, uploaded + scratch %.2f GB in %.1f s, %s kernels, max %d tokens\n", load_s,
              tw.device_bytes() / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              refk ? "CUDA-core reference" : "tensor-core", max_tokens);
  report["tower"] = {{"device_bytes", tw.device_bytes()}, {"kernels", refk ? "reference" : "tensor-core"},
                     {"weights_read_s", load_s}, {"max_tokens", max_tokens}};
  const auto rj = read_file(ref32 + "/ref32_report.json");
  const auto rep = nlohmann::json::parse(std::string(rj.data(), rj.size()));
  nlohmann::json out = nlohmann::json::array();
  int checked = 0, bad = 0;
  bf16* rows = dev<bf16>(static_cast<size_t>(max_tokens) * v::kOut);
  struct Seen {  // every checked image's canvas and first rows, for the isolation / chunk checks after the loop
    std::string name;
    std::vector<char> canvas;
    int T, H, W;
    std::vector<std::uint16_t> rows;
  };
  std::vector<Seen> seen;
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  for (const auto& im : rep.at("images")) {
    const std::string name = im.at("name"), key = im.at("canvas_key");
    const int T = im.at("tokens"), H = im.at("height"), Wd = im.at("width");
    if (want != ",," && want.find("," + name + ",") == std::string::npos) continue;
    if (T > max_tokens || !im.contains("g3_threshold_rel_l2")) {
      std::printf("skip %s (T %d, bound %s)\n", name.c_str(), T, im.contains("g3_threshold_rel_l2") ? "yes" : "none");
      continue;
    }
    const auto canvas = read_file(ref32 + "/canvas/" + key + ".rgb");
    const auto f32 = read_file(ref32 + "/rows/" + key + ".f32");
    if (canvas.size() != static_cast<size_t>(H) * Wd * 3 || f32.size() != static_cast<size_t>(T) * v::kOut * 4)
      throw std::runtime_error(name + ": canvas or FP32 rows of the wrong size");
    const auto* cv = reinterpret_cast<const std::uint8_t*>(canvas.data());
    CK(tw.encode(cv, H, Wd, rows, s));  // warm-up (and the first result)
    CK(cudaStreamSynchronize(s));
    const auto r1 = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(T) * v::kOut);
    std::vector<float> ms;
    for (int i = 0; i < std::max(1, repeat); ++i) {
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0));
      CK(cudaEventCreate(&e1));
      CK(cudaEventRecord(e0, s));
      CK(tw.encode(cv, H, Wd, rows, s));
      CK(cudaEventRecord(e1, s));
      CK(cudaEventSynchronize(e1));
      float t = 0;
      CK(cudaEventElapsedTime(&t, e0, e1));
      ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const auto r2 = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(T) * v::kOut);
    seen.push_back({name, canvas, T, H, Wd, r1});
    const bool same = r1 == r2;
    const auto native = f32_of(r1);
    const auto c = v::compare(native.data(), reinterpret_cast<const float*>(f32.data()), T, v::kOut);
    const double bound = im.at("g3_threshold_rel_l2");
    const bool ok = c.rel_l2 <= bound && same;
    nlohmann::json r = {{"name", name}, {"tokens", T}, {"patches", 4 * T}, {"native_vs_fp32",
                        {{"rel_l2", c.rel_l2}, {"cos_min", c.cos_min}, {"cos_mean", c.cos_mean}}},
                        {"g3_bound", bound}, {"run_twice_identical", same}, {"ms_median", ms[ms.size() / 2]},
                        {"ms_min", ms.front()}, {"pass", ok}};
    std::string extra;
    if (!refdir.empty()) {
      const auto b16 = read_file(refdir + "/rows/" + key + ".bf16");
      std::vector<float> hb(static_cast<size_t>(T) * v::kOut);
      for (size_t i = 0; i < hb.size(); ++i) hb[i] = v::bf16_to_f32(reinterpret_cast<const std::uint16_t*>(b16.data())[i]);
      const auto cb = v::compare(native.data(), hb.data(), T, v::kOut);
      r["native_vs_hf_bf16"] = {{"rel_l2", cb.rel_l2}, {"cos_min", cb.cos_min}, {"cos_mean", cb.cos_mean}};
      char b[120];
      std::snprintf(b, sizeof b, "; vs HF BF16 rows rel L2 %.4f", cb.rel_l2);
      extra = b;
    }
    out.push_back(r);
    ++checked;
    bad += ok ? 0 : 1;
    std::printf("G3 %-12s T=%-5d native vs HF FP32: rel L2 %.4f (bound %.4f), cos min %.5f mean %.6f; run twice %s; "
                "%.1f ms%s: %s\n", name.c_str(), T, c.rel_l2, bound, c.cos_min, c.cos_mean, same ? "identical" : "DIFFER",
                ms[ms.size() / 2], extra.c_str(), ok ? "PASS" : "FAIL");
    std::fflush(stdout);
  }
  report["g3"] = out;
  // isolation: the first image again after every larger one ran (one image per call: attention cannot cross images;
  // what could leak between calls is scratch -- the padding rows, the chunk tails)
  int sbad = 0;
  if (seen.size() >= 2) {
    const Seen& a = seen.front();
    CK(tw.encode(reinterpret_cast<const std::uint8_t*>(a.canvas.data()), a.H, a.W, rows, s));
    CK(cudaStreamSynchronize(s));
    const bool same = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(a.T) * v::kOut) == a.rows;
    std::printf("isolation: %s again after %zu other images: %s\n", a.name.c_str(), seen.size() - 1,
                same ? "bit-identical" : "DIFFERS");
    report["isolation"] = {{"image", a.name}, {"after", seen.size() - 1}, {"identical", same}};
    sbad += same ? 0 : 1;
  }
  // chunk invariance: 1,024-row MLP chunks and 512-row merger chunks give the same rows (every row computed alike)
  {
    v::GpuTower small_chunks(W, max_tokens, refk, 1024, 512);
    nlohmann::json cj = nlohmann::json::array();
    for (const Seen& im : seen) {
      if (4 * im.T <= 1024 && im.T <= 512) continue;
      CK(small_chunks.encode(reinterpret_cast<const std::uint8_t*>(im.canvas.data()), im.H, im.W, rows, s));
      CK(cudaStreamSynchronize(s));
      const bool same = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(im.T) * v::kOut) == im.rows;
      std::printf("chunk invariance: %-12s (P %d in 1,024-row MLP chunks, T %d in 512-row merger chunks): %s\n",
                  im.name.c_str(), 4 * im.T, im.T, same ? "bit-identical" : "DIFFERS");
      cj.push_back({{"image", im.name}, {"identical", same}});
      sbad += same ? 0 : 1;
    }
    report["chunk_invariance"] = cj;
  }
  // canvases at the tiles' edges (deterministic noise; no reference rows): P = 1,020 / 1,024 / 1,156, finite rows,
  // run twice bit-equal
  {
    nlohmann::json ej = nlohmann::json::array();
    for (auto [H, Wd] : {std::pair{420, 476}, std::pair{448, 448}, std::pair{476, 476}}) {
      std::vector<std::uint8_t> cv(static_cast<size_t>(H) * Wd * 3);
      std::uint32_t z = 12345u + static_cast<std::uint32_t>(H * 7 + Wd);
      for (auto& b : cv) b = static_cast<std::uint8_t>((z = z * 1664525u + 1013904223u) >> 24);
      const int T = (H / 28) * (Wd / 28);
      CK(tw.encode(cv.data(), H, Wd, rows, s));
      CK(cudaStreamSynchronize(s));
      const auto a = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(T) * v::kOut);
      CK(tw.encode(cv.data(), H, Wd, rows, s));
      CK(cudaStreamSynchronize(s));
      const auto b = host(reinterpret_cast<std::uint16_t*>(rows), static_cast<size_t>(T) * v::kOut);
      bool finite = true;
      for (auto u : a) finite = finite && std::isfinite(v::bf16_to_f32(u));
      const bool ok = finite && a == b;
      std::printf("edge canvas %dx%d (P %d): %s\n", H, Wd, 4 * T, ok ? "finite, run twice bit-equal" : "FAIL");
      ej.push_back({{"canvas", std::to_string(H) + "x" + std::to_string(Wd)}, {"patches", 4 * T}, {"pass", ok}});
      sbad += ok ? 0 : 1;
    }
    report["edge_canvases"] = ej;
  }
  CK(cudaFree(rows));
  bad += sbad;
  std::printf("vision tower G3: %s (%d images)\n", checked && !bad ? "PASS" : "FAIL", checked);
  return checked && !bad ? 0 : 1;
}

int main(int argc, char** argv) {
  int rc = 0;
  try {
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, sm_%d%d, %d SMs\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (flag(argc, argv, "--tower")) {
      rc = tower(argc, argv);
    } else {
      std::mt19937 rng(20261117);
      unit_small(rng);
      unit_attention(rng);
      unit_gemm(rng);
      std::printf("vision unit (G2): %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
      rc = failures ? 1 : 0;
    }
  } catch (const std::exception& e) {
    std::printf("vision_test: %s\n", e.what());
    rc = 2;
  }
  report["rc"] = rc;
  const std::string j = arg(argc, argv, "--json", "");
  if (!j.empty()) std::ofstream(j) << report.dump(1);
  return rc;
}

// GLM fast prefill phase 2b, gate K2b (one GPU): the exact-order chunk GEMMs (gemm_exact.cu) equal gemv.cu's few-row
// GEMVs called once per 16-row slice of the chunk, byte for byte, over the WHOLE output buffer (the columns between n
// and ldy and the rows past the chunk keep their stale bytes in both): w8a16 with a per-tensor and a per-row scale and
// bf16; BF16 and FP32 outputs; shapes whose split-K counts span 1 .. 64 (the engine's projections: qkv 6144 x 4096,
// b_proj 16, the 128-wide heads, wproj 32, o_proj-like 4096 x 2048, q_b-like, the router 288 FP32, ...); chunk sizes
// on and off the 16-row slice and 128-row CTA boundaries up to 4,096; data with +0 / -0 rows and large magnitudes.
// Also: the split counts the GEMM uses == the GEMV's for every shape, and the multi-segment entries == lone GEMVs.
//   gemm_exact_test [--quick]      last line "gemm_exact_test: PASS|FAIL"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "mirage/backends/glm53_flash/bf16_gemv.h"
#include "mirage/backends/glm53_flash/fp8t.h"
#include "mirage/backends/glm53_flash/gemm_exact.h"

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

uint16_t bf16_bits(float f) {  // round to nearest even (finite inputs)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

uint8_t e4m3(float f) {  // a finite E4M3 byte (no NaN encodings)
  const __nv_fp8_e4m3 v(f);
  uint8_t b;
  std::memcpy(&b, &v, 1);
  if ((b & 0x7f) == 0x7f) b ^= 0x01;  // 0x7f / 0xff are NaN in E4M3: step to the neighbour
  return b;
}

void* dev(size_t bytes) {
  void* p = nullptr;
  CK(cudaMalloc(&p, bytes));
  return p;
}

enum Fmt { kFp8Tensor, kFp8Row, kBf16 };
const char* fmt_name(Fmt f) { return f == kFp8Tensor ? "w8a16/tensor" : f == kFp8Row ? "w8a16/row" : "bf16"; }

struct Shape {
  int n, k;
};

struct Weights {  // one (format, shape): device W and row scales, generated once
  void* w = nullptr;
  float* rs = nullptr;
};

Weights make_weights(Fmt fmt, Shape sh, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const bool fp8 = fmt != kBf16;
  std::vector<uint8_t> wh(static_cast<size_t>(sh.n) * sh.k * (fp8 ? 1 : 2));
  if (fp8) {
    for (auto& b : wh) b = e4m3(2.0f * nd(g));
  } else {
    auto* w16 = reinterpret_cast<uint16_t*>(wh.data());
    for (size_t i = 0; i < static_cast<size_t>(sh.n) * sh.k; ++i) w16[i] = bf16_bits(0.05f * nd(g));
  }
  std::vector<float> rs(sh.n);
  for (auto& v : rs) v = 0.01f * (1.0f + 0.5f * std::fabs(nd(g)));
  Weights W;
  W.w = dev(wh.size());
  W.rs = static_cast<float*>(dev(static_cast<size_t>(sh.n) * 4));
  CK(cudaMemcpy(W.w, wh.data(), wh.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(W.rs, rs.data(), static_cast<size_t>(sh.n) * 4, cudaMemcpyHostToDevice));
  return W;
}

// activations [rows][ldx] BF16; kind 1: large magnitudes; kind 2: every fifth row all +0 / -0 (signed-zero sums)
void* make_x(int rows, int k, long long ldx, int kind, unsigned seed) {
  std::mt19937 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> xh(static_cast<size_t>(rows) * ldx, 0);
  for (int r = 0; r < rows; ++r)
    for (int i = 0; i < k; ++i) {
      float v = nd(g);
      if (kind == 1) v *= 64.0f;
      if (kind == 2 && r % 5 == 3) v = (i % 2) ? -0.0f : 0.0f;
      xh[static_cast<size_t>(r) * ldx + i] = bf16_bits(v);
    }
  void* x = dev(xh.size() * 2);
  CK(cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
  return x;
}

// one case: the GEMV per 16-row slice vs the exact GEMM over all rows, the whole y buffers compared
void run_case(Fmt fmt, bool out_f32, Shape sh, const Weights& W, const void* x, long long ldx, int rows, int kind,
              long long& compared) {
  const int n = sh.n, k = sh.k;
  const long long ldy = n + 8 * (rows % 2);  // sometimes padded columns: must stay untouched
  const float scale = 0.0123f;
  const int eb = out_f32 ? 4 : 2;
  const size_t yb = static_cast<size_t>(rows + 3) * ldy * eb;  // 3 rows past the chunk: untouched
  auto* yr = dev(yb);
  auto* ye = dev(yb);
  CK(cudaMemset(yr, 0x5a, yb));
  CK(cudaMemset(ye, 0x5a, yb));
  for (int off = 0; off < rows; off += 16) {  // the reference: one GEMV per 16-row slice
    const int R = rows - off < 16 ? rows - off : 16;
    const void* xs = static_cast<const uint16_t*>(x) + static_cast<size_t>(off) * ldx;
    void* ys = static_cast<uint8_t*>(yr) + static_cast<size_t>(off) * ldy * eb;
    if (fmt == kBf16)
      CK(mirage_glm53_bf16_gemv(xs, ldx, R, k, W.w, n, ys, ldy, out_f32 ? 1 : 0, nullptr));
    else
      CK(mirage_glm53_w8a16_gemv(xs, ldx, R, k, W.w, fmt == kFp8Row ? W.rs : nullptr, scale, n, ys, ldy,
                                 out_f32 ? 1 : 0, nullptr));
  }
  if (fmt == kBf16)
    CK(mirage_glm53_bf16_gemm_exact(x, ldx, rows, k, W.w, n, ye, ldy, out_f32 ? 1 : 0, nullptr));
  else
    CK(mirage_glm53_w8a16_gemm_exact(x, ldx, rows, k, W.w, fmt == kFp8Row ? W.rs : nullptr, scale, n, ye, ldy,
                                     out_f32 ? 1 : 0, nullptr));
  CK(cudaDeviceSynchronize());
  std::vector<uint8_t> a(yb), b(yb);
  CK(cudaMemcpy(a.data(), yr, yb, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(b.data(), ye, yb, cudaMemcpyDeviceToHost));
  if (std::memcmp(a.data(), b.data(), yb) != 0) {
    size_t i = 0;
    while (a[i] == b[i]) ++i;
    std::printf("FAIL %s out %s n %d k %d rows %d kind %d: byte %zu of %zu differs (row %zu col %zu)\n", fmt_name(fmt),
                out_f32 ? "f32" : "bf16", n, k, rows, kind, i, yb, static_cast<size_t>(i / (ldy * eb)),
                static_cast<size_t>((i % (ldy * eb)) / eb));
    ++failures;
  }
  compared += static_cast<long long>(rows) * n;
  CK(cudaFree(yr));
  CK(cudaFree(ye));
}

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
  // 0. the split counts: the GEMM reads the GEMV's own choice; print it per shape (1 .. 64 must all appear)
  // the engine's own per-rank projections (KDA qkv 6144, b_proj 16, g_a 128, g_b 2048 x 128, o_proj 4096 x 2048; DSA
  // q_a 1536, kv_a 512, wproj 32, wk 128, q_b / wq_b 4096 x 1536, o_proj 4096 x 4096) and other split counts
  const std::vector<Shape> fp8_shapes = {{6144, 4096}, {16, 4096}, {128, 4096}, {32, 4096}, {4096, 2048},
                                         {4096, 1536}, {2560, 4096}, {3072, 4096}, {576, 4096}, {8, 64},
                                         {2048, 128}, {1536, 4096}, {512, 4096}, {4096, 4096}};
  // f_a 128, f_b 2048 x 128, the router 288 (FP32 out), idx_gate 128, and lm_head-like / other shapes
  const std::vector<Shape> bf16_shapes = {{128, 4096}, {288, 4096}, {1024, 4096}, {4096, 4096}, {8, 32}, {9688, 4096},
                                          {2048, 128}};
  std::printf("0 split counts (w8a16):");
  for (const Shape& s : fp8_shapes) std::printf(" %dx%d:%d", s.n, s.k, mirage_glm53_gemv_splits(1, s.n, s.k));
  std::printf("\n  split counts (bf16):");
  for (const Shape& s : bf16_shapes) std::printf(" %dx%d:%d", s.n, s.k, mirage_glm53_gemv_splits(0, s.n, s.k));
  std::printf("\n");
  // 1. the GEMM == the GEMV per 16-row slice
  const std::vector<int> rows_list = quick ? std::vector<int>{1, 17, 129}
                                           : std::vector<int>{1, 2, 15, 16, 17, 31, 100, 127, 128, 129, 255, 1000, 1024,
                                                              4096};
  long long cases = 0, compared = 0;
  for (Fmt fmt : {kFp8Tensor, kFp8Row, kBf16}) {
    const auto& shapes = fmt == kBf16 ? bf16_shapes : fp8_shapes;
    for (const Shape& sh : shapes) {
      const Weights W = make_weights(fmt, sh, 131u * sh.n + 7u * sh.k + static_cast<unsigned>(fmt));
      for (int rows : rows_list) {
        if (static_cast<long long>(rows) * sh.n * sh.k > 4096LL * 6144 * 4096) continue;  // test time
        for (int kind = 0; kind < 3; ++kind) {
          if (quick && kind > 0) continue;
          const long long ldx = sh.k + 8 * (rows % 3);  // ldx % 8 == 0, sometimes padded
          void* x = make_x(rows, sh.k, ldx, kind, 7919u * static_cast<unsigned>(rows) + 17u * kind + sh.k);
          for (bool out_f32 : {false, true}) {
            run_case(fmt, out_f32, sh, W, x, ldx, rows, kind, compared);
            ++cases;
          }
          CK(cudaFree(x));
        }
      }
      CK(cudaFree(W.w));
      CK(cudaFree(W.rs));
    }
  }
  std::printf("1 exact GEMM == the GEMV per 16-row slice (whole buffers): %lld cases, %lld outputs, %d failures\n",
              cases, compared, failures);
  // 2. the multi entry: each segment == a lone GEMM (and so == the lone GEMV, case 1)
  {
    const int before = failures, rows = 100, k = 4096;
    std::vector<uint16_t> xh(static_cast<size_t>(rows) * k);
    std::mt19937 g(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : xh) v = bf16_bits(nd(g));
    auto* x = dev(xh.size() * 2);
    CK(cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    const int ns[3] = {6144, 16, 128};
    mirage_glm53_gemv_seg segs[3];
    void *wd[3], *ym[3], *yl[3];
    for (int i = 0; i < 3; ++i) {
      std::vector<uint8_t> wh(static_cast<size_t>(ns[i]) * k);
      for (auto& b : wh) b = e4m3(nd(g));
      wd[i] = dev(wh.size());
      CK(cudaMemcpy(wd[i], wh.data(), wh.size(), cudaMemcpyHostToDevice));
      ym[i] = dev(static_cast<size_t>(rows) * ns[i] * 2);
      yl[i] = dev(static_cast<size_t>(rows) * ns[i] * 2);
      CK(cudaMemset(ym[i], 0x33, static_cast<size_t>(rows) * ns[i] * 2));
      CK(cudaMemset(yl[i], 0x44, static_cast<size_t>(rows) * ns[i] * 2));
      segs[i] = {wd[i], nullptr, 0.02f * (i + 1), ns[i], ym[i], ns[i], 0};
      CK(mirage_glm53_w8a16_gemm_exact(x, k, rows, k, wd[i], nullptr, 0.02f * (i + 1), ns[i], yl[i], ns[i], 0, nullptr));
    }
    CK(mirage_glm53_w8a16_gemm_exact_multi(x, k, rows, k, segs, 3, nullptr));
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < 3; ++i) {
      const size_t bytes = static_cast<size_t>(rows) * ns[i] * 2;
      std::vector<uint8_t> a(bytes), b(bytes);
      CK(cudaMemcpy(a.data(), ym[i], bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(b.data(), yl[i], bytes, cudaMemcpyDeviceToHost));
      if (std::memcmp(a.data(), b.data(), bytes) != 0) {
        std::printf("FAIL: multi segment %d (n %d) != the lone GEMM\n", i, ns[i]);
        ++failures;
      }
      CK(cudaFree(wd[i]));
      CK(cudaFree(ym[i]));
      CK(cudaFree(yl[i]));
    }
    CK(cudaFree(x));
    std::printf("2 multi-segment entry == lone GEMMs: %d failures\n", failures - before);
  }
  // 3. argument checks
  {
    const int before = failures;
    if (mirage_glm53_w8a16_gemm_exact(nullptr, 64, 16, 100, nullptr, nullptr, 1.0f, 8, nullptr, 8, 0, nullptr) !=
        cudaErrorInvalidValue) {
      std::printf("FAIL: k %% 64 != 0 accepted\n");
      ++failures;
    }
    if (mirage_glm53_bf16_gemm_exact(nullptr, 32, 0, 32, nullptr, 8, nullptr, 8, 0, nullptr) != cudaErrorInvalidValue) {
      std::printf("FAIL: rows 0 accepted\n");
      ++failures;
    }
    if (mirage_glm53_bf16_gemm_exact(nullptr, 32, 16, 32, nullptr, 12, nullptr, 12, 0, nullptr) != cudaErrorInvalidValue) {
      std::printf("FAIL: n %% 8 != 0 accepted\n");
      ++failures;
    }
    (void)cudaGetLastError();
    std::printf("3 argument checks: %d failures\n", failures - before);
  }
  std::printf("gemm_exact_test: %s\n", failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

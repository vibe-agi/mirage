// Standalone single-GPU CUDA test for MIRAGE_K31_BLAS_NO_REDUCED_RED across
// Kimi V2 PrefillBlas GEMMs (bf16_mm, q8_mm, bf16_mm_f32, batched q_absorb)
// and DFlash2::append_rows_bulk (W4Linear::gemm_bulk) shapes.
//
// Usage:
//   ./v2_blas_chunk_invariance_test [--n=1176] [--bench]
#include "v2_prefill.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

using mirage::k31::v2::BF;
using mirage::k31::v2::PrefillBlas;
using mirage::k31::v2::PrefillWorkspace;
using mirage::k31::v2::ck_blas;
using mirage::k31::v2::kCdim;
using mirage::k31::v2::kDim;
using mirage::k31::v2::kHidden;
using mirage::k31::v2::kKvWidth;
using mirage::k31::v2::kLocalHeads;
using mirage::k31::v2::kLocalWide;
using mirage::k31::v2::parse_blas_no_reduced_red;

struct DiffStats {
  size_t bit_diffs = 0;
  double max_abs = 0.0;
  double rel_l2 = 0.0;
};

static inline float bf16_to_f32(uint16_t bits) {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f = 0.f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

static uint32_t xorshift32(uint32_t& state) {
  uint32_t x = state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  state = x;
  return x;
}

static float rand_uniform(uint32_t& rng, float lo, float hi) {
  double u = static_cast<double>(xorshift32(rng)) / 4294967296.0;
  return static_cast<float>(lo + (hi - lo) * u);
}

DiffStats diff_bf16(const std::vector<BF>& a, const std::vector<BF>& b) {
  DiffStats st;
  double dsq = 0.0, rsq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint16_t ba = 0, bb = 0;
    std::memcpy(&ba, &a[i], 2);
    std::memcpy(&bb, &b[i], 2);
    if (ba != bb) ++st.bit_diffs;
    double va = bf16_to_f32(ba), vb = bf16_to_f32(bb);
    double d = std::fabs(va - vb);
    if (d > st.max_abs) st.max_abs = d;
    dsq += d * d;
    rsq += vb * vb;
  }
  st.rel_l2 = (rsq > 0.0) ? std::sqrt(dsq / rsq) : std::sqrt(dsq);
  return st;
}

DiffStats diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
  DiffStats st;
  double dsq = 0.0, rsq = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua != ub) ++st.bit_diffs;
    double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    if (d > st.max_abs) st.max_abs = d;
    dsq += d * d;
    rsq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  st.rel_l2 = (rsq > 0.0) ? std::sqrt(dsq / rsq) : std::sqrt(dsq);
  return st;
}

template <class T>
T* dalloc(size_t elems) {
  T* p = nullptr;
  cudaError_t e = cudaMalloc(&p, elems * sizeof(T));
  if (e != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(e));
    std::exit(2);
  }
  return p;
}

void ck_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(e));
    std::exit(2);
  }
}

void test_bf16_shape(const char* label, const PrefillBlas& blas, uint8_t* ws_mem, size_t ws_bytes,
                     int n, int m, int k, int ldx, const std::vector<int>& chunks,
                     cudaStream_t stream, bool do_bench) {
  uint32_t rng = 0x51a7beefu ^ static_cast<uint32_t>(m * 31 + k);
  std::vector<BF> h_w(static_cast<size_t>(m) * k);
  std::vector<BF> h_x(static_cast<size_t>(n) * ldx);
  for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = __float2bfloat16_rn(rand_uniform(rng, -0.5f, 0.5f));
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16_rn(rand_uniform(rng, -1.0f, 1.0f));

  BF* d_w = dalloc<BF>(h_w.size());
  BF* d_x = dalloc<BF>(h_x.size());
  BF* d_y0 = dalloc<BF>(static_cast<size_t>(n) * m);
  BF* d_y1 = dalloc<BF>(static_cast<size_t>(n) * m);
  ck_cuda(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "w H2D");
  ck_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "x H2D");

  auto run_mm = [&](const BF* x_ptr, BF* y_ptr, int rows) {
    float alpha = 1.f, beta = 0.f;
    ck_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, rows, k, &alpha,
                         d_w, CUDA_R_16BF, k, x_ptr, CUDA_R_16BF, ldx, &beta,
                         y_ptr, CUDA_R_16BF, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            label);
  };

  run_mm(d_x, d_y0, n);
  int pos = 0;
  for (int cn : chunks) {
    run_mm(d_x + static_cast<size_t>(pos) * ldx, d_y1 + static_cast<size_t>(pos) * m, cn);
    pos += cn;
  }
  ck_cuda(cudaStreamSynchronize(stream), "sync bf16");

  std::vector<BF> h_y0(static_cast<size_t>(n) * m), h_y1(static_cast<size_t>(n) * m);
  ck_cuda(cudaMemcpy(h_y0.data(), d_y0, h_y0.size() * sizeof(BF), cudaMemcpyDeviceToHost), "y0 D2H");
  ck_cuda(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(BF), cudaMemcpyDeviceToHost), "y1 D2H");
  DiffStats ds = diff_bf16(h_y0, h_y1);

  float avg_ms = -1.f;
  if (do_bench) {
    for (int i = 0; i < 3; ++i) run_mm(d_x, d_y0, n);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    for (int i = 0; i < 20; ++i) run_mm(d_x, d_y0, n);
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    avg_ms = ms / 20.f;
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
  }
  std::printf("  %-24s no_red=%d | n=%d m=%d k=%d | bit_diffs=%zu max_abs=%.6f rel_l2=%.6f",
              label, int(blas.disallow_reduced_precision_reduction), n, m, k,
              ds.bit_diffs, ds.max_abs, ds.rel_l2);
  if (do_bench) std::printf(" | avg_ms=%.4f", avg_ms);
  std::printf("\n");

  (void)ws_mem;
  (void)ws_bytes;
  cudaFree(d_w);
  cudaFree(d_x);
  cudaFree(d_y0);
  cudaFree(d_y1);
}

void test_q8_shape(const char* label, const PrefillBlas& blas, uint8_t* ws_mem, size_t ws_bytes,
                   int n, int m, int k, const std::vector<int>& chunks, cudaStream_t stream) {
  uint32_t rng = 0x19a3c4d1u;
  std::vector<int8_t> h_w(static_cast<size_t>(m) * k);
  std::vector<__half> h_sc(m);
  std::vector<BF> h_x(static_cast<size_t>(n) * k);
  for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = static_cast<int8_t>((xorshift32(rng) % 251) - 125);
  for (int i = 0; i < m; ++i) h_sc[i] = __float2half_rn(rand_uniform(rng, 0.002f, 0.008f));
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16_rn(rand_uniform(rng, -1.0f, 1.0f));

  int8_t* d_w = dalloc<int8_t>(h_w.size());
  __half* d_sc = dalloc<__half>(h_sc.size());
  BF* d_x = dalloc<BF>(h_x.size());
  BF* d_y0 = dalloc<BF>(static_cast<size_t>(n) * m);
  BF* d_y1 = dalloc<BF>(static_cast<size_t>(n) * m);
  ck_cuda(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream), "q8w H2D");
  ck_cuda(cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size() * sizeof(__half), cudaMemcpyHostToDevice, stream), "sc H2D");
  ck_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "x H2D");

  PrefillWorkspace ar0{ws_mem, ws_bytes};
  blas.q8_mm(ar0, d_w, d_sc, d_x, d_y0, n, m, k, m, false, stream);
  int pos = 0;
  for (int cn : chunks) {
    PrefillWorkspace ar1{ws_mem, ws_bytes};
    blas.q8_mm(ar1, d_w, d_sc, d_x + static_cast<size_t>(pos) * k, d_y1 + static_cast<size_t>(pos) * m,
               cn, m, k, m, false, stream);
    pos += cn;
  }
  ck_cuda(cudaStreamSynchronize(stream), "sync q8");

  std::vector<BF> h_y0(static_cast<size_t>(n) * m), h_y1(static_cast<size_t>(n) * m);
  ck_cuda(cudaMemcpy(h_y0.data(), d_y0, h_y0.size() * sizeof(BF), cudaMemcpyDeviceToHost), "y0 D2H");
  ck_cuda(cudaMemcpy(h_y1.data(), d_y1, h_y1.size() * sizeof(BF), cudaMemcpyDeviceToHost), "y1 D2H");
  DiffStats ds = diff_bf16(h_y0, h_y1);
  std::printf("  %-24s no_red=%d | n=%d m=%d k=%d | bit_diffs=%zu max_abs=%.6f rel_l2=%.6f\n",
              label, int(blas.disallow_reduced_precision_reduction), n, m, k,
              ds.bit_diffs, ds.max_abs, ds.rel_l2);

  cudaFree(d_w);
  cudaFree(d_sc);
  cudaFree(d_x);
  cudaFree(d_y0);
  cudaFree(d_y1);
}

void test_router_f32_and_batched(const PrefillBlas& blas, int n, const std::vector<int>& chunks, cudaStream_t stream) {
  // 1. bf16_mm_f32 (MoE router: m=224, k=7168)
  const int rm = 224, rk = kHidden;
  uint32_t rng = 0x77b01234u;
  std::vector<BF> h_rw(static_cast<size_t>(rm) * rk), h_rx(static_cast<size_t>(n) * rk);
  for (size_t i = 0; i < h_rw.size(); ++i) h_rw[i] = __float2bfloat16_rn(rand_uniform(rng, -0.5f, 0.5f));
  for (size_t i = 0; i < h_rx.size(); ++i) h_rx[i] = __float2bfloat16_rn(rand_uniform(rng, -1.0f, 1.0f));
  BF* d_rw = dalloc<BF>(h_rw.size());
  BF* d_rx = dalloc<BF>(h_rx.size());
  float* d_ry0 = dalloc<float>(static_cast<size_t>(n) * rm);
  float* d_ry1 = dalloc<float>(static_cast<size_t>(n) * rm);
  ck_cuda(cudaMemcpyAsync(d_rw, h_rw.data(), h_rw.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "rw H2D");
  ck_cuda(cudaMemcpyAsync(d_rx, h_rx.data(), h_rx.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "rx H2D");
  blas.bf16_mm_f32(d_rw, d_rx, d_ry0, n, rm, rk);
  int pos = 0;
  for (int cn : chunks) {
    blas.bf16_mm_f32(d_rw, d_rx + static_cast<size_t>(pos) * rk, d_ry1 + static_cast<size_t>(pos) * rm, cn, rm, rk);
    pos += cn;
  }
  ck_cuda(cudaStreamSynchronize(stream), "sync router");
  std::vector<float> h_ry0(static_cast<size_t>(n) * rm), h_ry1(static_cast<size_t>(n) * rm);
  ck_cuda(cudaMemcpy(h_ry0.data(), d_ry0, h_ry0.size() * sizeof(float), cudaMemcpyDeviceToHost), "ry0 D2H");
  ck_cuda(cudaMemcpy(h_ry1.data(), d_ry1, h_ry1.size() * sizeof(float), cudaMemcpyDeviceToHost), "ry1 D2H");
  DiffStats dr = diff_f32(h_ry0, h_ry1);
  std::printf("  %-24s no_red=%d | n=%d m=%d k=%d | bit_diffs=%zu max_abs=%.6f rel_l2=%.6f\n",
              "router_bf16_mm_f32", int(blas.disallow_reduced_precision_reduction), n, rm, rk,
              dr.bit_diffs, dr.max_abs, dr.rel_l2);
  cudaFree(d_rw);
  cudaFree(d_rx);
  cudaFree(d_ry0);
  cudaFree(d_ry1);

  // 2. cublasGemmStridedBatchedEx (DSA q_absorb: 24 heads, m=512, k=128)
  std::vector<BF> h_wk(static_cast<size_t>(kLocalHeads) * kDim * kCdim);
  std::vector<BF> h_qn(static_cast<size_t>(kLocalHeads) * n * kDim);
  for (size_t i = 0; i < h_wk.size(); ++i) h_wk[i] = __float2bfloat16_rn(rand_uniform(rng, -0.5f, 0.5f));
  for (size_t i = 0; i < h_qn.size(); ++i) h_qn[i] = __float2bfloat16_rn(rand_uniform(rng, -1.0f, 1.0f));
  BF* d_wk = dalloc<BF>(h_wk.size());
  BF* d_qn = dalloc<BF>(h_qn.size());
  BF* d_ql0 = dalloc<BF>(static_cast<size_t>(kLocalHeads) * n * kCdim);
  BF* d_ql1 = dalloc<BF>(static_cast<size_t>(kLocalHeads) * n * kCdim);
  ck_cuda(cudaMemcpyAsync(d_wk, h_wk.data(), h_wk.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "wk H2D");
  ck_cuda(cudaMemcpyAsync(d_qn, h_qn.data(), h_qn.size() * sizeof(BF), cudaMemcpyHostToDevice, stream), "qn H2D");
  float alpha = 1.f, beta = 0.f;
  ck_blas(cublasGemmStridedBatchedEx(
              blas.handle, CUBLAS_OP_N, CUBLAS_OP_N,
              kCdim, n, kDim, &alpha,
              d_wk, CUDA_R_16BF, kCdim, kDim * kCdim,
              d_qn, CUDA_R_16BF, kDim, static_cast<long long>(n) * kDim, &beta,
              d_ql0, CUDA_R_16BF, kCdim, static_cast<long long>(n) * kCdim,
              kLocalHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
          "q_absorb unsplit");
  pos = 0;
  for (int cn : chunks) {
    ck_blas(cublasGemmStridedBatchedEx(
                blas.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                kCdim, cn, kDim, &alpha,
                d_wk, CUDA_R_16BF, kCdim, kDim * kCdim,
                d_qn + static_cast<size_t>(pos) * kDim, CUDA_R_16BF, kDim, static_cast<long long>(n) * kDim, &beta,
                d_ql1 + static_cast<size_t>(pos) * kCdim, CUDA_R_16BF, kCdim, static_cast<long long>(n) * kCdim,
                kLocalHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "q_absorb split");
    pos += cn;
  }
  ck_cuda(cudaStreamSynchronize(stream), "sync batched");
  std::vector<BF> h_ql0(static_cast<size_t>(kLocalHeads) * n * kCdim);
  std::vector<BF> h_ql1(static_cast<size_t>(kLocalHeads) * n * kCdim);
  ck_cuda(cudaMemcpy(h_ql0.data(), d_ql0, h_ql0.size() * sizeof(BF), cudaMemcpyDeviceToHost), "ql0 D2H");
  ck_cuda(cudaMemcpy(h_ql1.data(), d_ql1, h_ql1.size() * sizeof(BF), cudaMemcpyDeviceToHost), "ql1 D2H");
  DiffStats db = diff_bf16(h_ql0, h_ql1);
  std::printf("  %-24s no_red=%d | n=%d m=%d k=%d | bit_diffs=%zu max_abs=%.6f rel_l2=%.6f\n",
              "dsa_q_absorb_batched", int(blas.disallow_reduced_precision_reduction), n, kCdim, kDim,
              db.bit_diffs, db.max_abs, db.rel_l2);
  cudaFree(d_wk);
  cudaFree(d_qn);
  cudaFree(d_ql0);
  cudaFree(d_ql1);
}

}  // namespace

int main(int argc, char** argv) {
  int n = 1176;
  bool do_bench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--n=", 4) == 0) n = std::atoi(argv[i] + 4);
    else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
  }
  if (n < 260) {
    std::fprintf(stderr, "--n must be >= 260\n");
    return 2;
  }

  // Verify parser contract (default OFF, strict 0/1, rejects invalid strings).
  if (parse_blas_no_reduced_red(nullptr) != false ||
      parse_blas_no_reduced_red("") != false ||
      parse_blas_no_reduced_red("0") != false ||
      parse_blas_no_reduced_red("1") != true) {
    std::fprintf(stderr, "parse_blas_no_reduced_red self-check failed\n");
    return 1;
  }
  bool threw = false;
  try {
    (void)parse_blas_no_reduced_red("true");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "parse_blas_no_reduced_red did not reject invalid input\n");
    return 1;
  }

  cudaStream_t stream = nullptr;
  ck_cuda(cudaStreamCreate(&stream), "stream create");
  const size_t ws_bytes = 256ull << 20;
  uint8_t* ws_mem = dalloc<uint8_t>(ws_bytes);

  const std::vector<int> chunks = {87, 85, n - 172};
  const int df_n = 1024;
  const std::vector<int> df_chunks = {87, 85, df_n - 172};
  constexpr int kLocalTapWidth = (kHidden * 5) / 4;  // 8960
  constexpr int kTapWidth = kHidden * 5;             // 35840

  for (int no_red : {0, 1}) {
    PrefillBlas blas;
    blas.init(stream, no_red);
    const bool has_flag =
        (static_cast<int>(blas.math_mode) & static_cast<int>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) != 0;
    if (has_flag != (no_red == 1)) {
      std::fprintf(stderr, "FAIL: cublasGetMathMode mismatch for no_red=%d (mode=0x%x)\n",
                   no_red, static_cast<unsigned>(blas.math_mode));
      return 1;
    }
    std::printf("=== MIRAGE_K31_BLAS_NO_REDUCED_RED=%d (cublasMath_t=0x%x) ===\n",
                no_red, static_cast<unsigned>(blas.math_mode));
    test_bf16_shape("kda_qkvg_bf16", blas, ws_mem, ws_bytes, n, kLocalWide, kHidden, kHidden, chunks, stream, do_bench);
    test_q8_shape("kda_qkvg_q8", blas, ws_mem, ws_bytes, n, kLocalWide, kHidden, chunks, stream);
    test_router_f32_and_batched(blas, n, chunks, stream);
    // DFlash2::append_rows_bulk shapes sharing PrefillBlas::handle:
    test_bf16_shape("dflash_fc_bulk", blas, ws_mem, ws_bytes, df_n, kHidden, kLocalTapWidth, kTapWidth, df_chunks, stream, do_bench);
    test_bf16_shape("dflash_kva_bulk", blas, ws_mem, ws_bytes, df_n, kKvWidth, kHidden, kHidden, df_chunks, stream, do_bench);
    blas.destroy();
  }

  cudaFree(ws_mem);
  cudaStreamDestroy(stream);
  return 0;
}

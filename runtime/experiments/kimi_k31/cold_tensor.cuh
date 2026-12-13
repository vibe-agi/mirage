#pragma once
#include "cold_projection.cuh"

namespace mirage::k31 {
namespace {
#ifdef K31_TENSOR
// Composite inputs retain the first rounding residual. For integer W8
// projections the weight conversion to BF16 is exact. Scales stay outside
// the FP32 sum, including on Q, K, V and gate projections.
__global__ void project_bytes(const char4* in, BF* out) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  auto w = in[i];
  // Undo the decode permutation before GEMM to retain its K order.
  auto* dst = out + (i / 32) * 128 + i % 32;
  dst[0] = BF(float(w.x));
  dst[32] = BF(float(w.y));
  dst[64] = BF(float(w.z));
  dst[96] = BF(float(w.w));
}
__global__ void split_rows(const float* x, BF* hi, BF* lo) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  float v = x[i];
  hi[i] = BF(v);
  lo[i] = BF(v - float(hi[i]));
}
__global__ void split_six(Six op, BF* hi, BF* lo) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  auto* p = op.words + 3 * i;
  unsigned bits = p[0] | p[1] << 8 | p[2] << 16;
  float scale = float(op.scale[i / 16]), bias = float(op.bias[i / 16]);
  for (int j = 0; j < 4; j++) {
    float w = fmaf(float((bits >> (6 * j)) & 63), scale, bias);
    hi[4 * i + j] = BF(w);
    lo[4 * i + j] = BF(w - float(hi[4 * i + j]));
  }
}
template <class T>
__global__ void project_result(const float* in, const __half* scale, T* y, int rows, int ld, bool add) {
  int j = blockDim.x * blockIdx.x + threadIdx.x;
  if (j >= rows)
    return;
  float h = in[blockIdx.y * rows + j];
  if (scale)
    h *= float(scale[j]);
  int i = blockIdx.y * ld + j;
  y[i] = T(add ? h + float(y[i]) : h);
}

struct TensorBlas {
  cublasHandle_t handle = nullptr;
  TensorBlas() {
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("prefill GEMM setup");
  }
  ~TensorBlas() { cublasDestroy(handle); }
};

struct ColdProjection {
  int n;
  Workspace tmp;
  template <class T>
  void matmul(Workspace ar, const BF* weight, const BF* correction, const __half* scale, const float* x, T* y,
              int m, int k, int ld, bool add, bool rounded = false) const {
    static thread_local TensorBlas blas;
    auto* high = ar.take<BF>(size_t(n) * k);
    auto* low = rounded ? nullptr : ar.take<BF>(size_t(n) * k);
    auto* dst = ar.take(size_t(n) * m);
    if (rounded)
      cast(x, high, n * k);
    else
      split_rows<<<n * k / threads, threads>>>(x, high, low);
    float one = 1.f, zero = 0.f;
    auto call = [&](const BF* w, const BF* input, bool append) {
      if (cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, w, CUDA_R_16BF, k, input,
                       CUDA_R_16BF, k, append ? &one : &zero, dst, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("prefill GEMM failed");
    };
    if (!rounded)
      call(weight, low, false);
    if (correction)
      call(correction, high, true);
    call(weight, high, !rounded);
    project_result<<<dim3((m + threads - 1) / threads, n), threads>>>(dst, scale, y, m, ld, add);
  }
  template <class T>
  void operator()(const Linear& op, const float* x, T* y, int ld = 0, bool rounded = false) const {
    if (!ld)
      ld = op.rows;
    // Keep router decisions and small, sensitive projections on the reference path.
    if (!op.words && op.rows * op.cols <= hidden * experts) {
      Projection{n, tmp}(op, x, y, ld);
      return;
    }
    auto ar = tmp;
    const BF* w = op.bf;
    if (op.words) {
      auto* bytes = ar.take<BF>(size_t(op.rows) * op.cols);
      project_bytes<<<op.rows * op.cols / (threads * 4), threads>>>(op.words, bytes);
      w = bytes;
    }
    matmul(ar, w, nullptr, op.sc, x, y, op.rows, op.cols, ld, false, rounded);
  }
  void operator()(const Six& op, const float* x, float* y, bool add = false) const {
    auto ar = tmp;
    auto* hi = ar.take<BF>(size_t(op.rows) * op.cols);
    auto* lo = ar.take<BF>(size_t(op.rows) * op.cols);
    split_six<<<op.rows * op.cols / (threads * 4), threads>>>(op, hi, lo);
    matmul(ar, hi, lo, nullptr, x, y, op.rows, op.cols, op.rows, add);
  }
};
#else
using ColdProjection = Projection;
#endif
} // namespace
} // namespace mirage::k31

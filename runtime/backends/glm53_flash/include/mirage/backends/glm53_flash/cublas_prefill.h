// GLM-5.3-Flash Wave 2 lossless prefill projections (MIRAGE_GLM53_CUBLAS_PREFILL=1):
// Vectorized FP8 E4M3 -> BF16 weight dequantization (into idle gg_acc scratch, 0 extra VRAM) + cuBLAS BF16 Tensor-Core
// GEMM with FP32 accumulation (CUBLAS_COMPUTE_32F). Row-tiles matrices > 20 MiB to 16 MiB L2-resident tiles on GB10.
//
// Uses dlopen("libcublas.so.13") so bin/glm_engine keeps zero DT_NEEDED dependency on libcublas (preserving the
// minimal cuda-base mirage-glm serving container contract: if libcublas is absent, it logs and falls back cleanly
// to gemm_exact; when libcublas.so.13 + libcublasLt.so.13 are present on LD_LIBRARY_PATH / /usr/local/cuda/lib64 /
// /opt/tp4-nccl/lib, it activates automatically at full ~58 TFLOPS BF16 Tensor-Core speed).
#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "mirage/backends/glm53_flash/bf16_gemv.h"
#include "mirage/backends/glm53_flash/gemm_exact.h"

namespace glm53_cublas {

inline void ck_blas(cublasStatus_t st, const char* what) {
  if (st != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": cublasStatus_t=" + std::to_string(static_cast<int>(st)));
}

inline void ck_cuda(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Context {
  using CreateFn = cublasStatus_t (*)(cublasHandle_t*);
  using DestroyFn = cublasStatus_t (*)(cublasHandle_t);
  using SetStreamFn = cublasStatus_t (*)(cublasHandle_t, cudaStream_t);
  using GemmExFn = cublasStatus_t (*)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*,
                                      const void*, cudaDataType_t, int, const void*, cudaDataType_t, int, const void*,
                                      void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);

  void* lib = nullptr;
  cublasHandle_t handle = nullptr;
  CreateFn fn_create = nullptr;
  DestroyFn fn_destroy = nullptr;
  SetStreamFn fn_set_stream = nullptr;
  GemmExFn fn_gemm_ex = nullptr;

  bool ready() const { return handle != nullptr && fn_gemm_ex != nullptr; }

  // Dynamically loads libcublas and creates a handle bound to `stream`. Returns false (with `err_out` populated) if
  // libcublas is not installed in this container so the engine can fall back cleanly to gemm_exact.
  bool init(cudaStream_t stream, std::string* err_out = nullptr) {
    if (ready()) return true;
    auto bind_syms = [&](void* h) -> bool {
      fn_create = reinterpret_cast<CreateFn>(dlsym(h, "cublasCreate_v2"));
      fn_destroy = reinterpret_cast<DestroyFn>(dlsym(h, "cublasDestroy_v2"));
      fn_set_stream = reinterpret_cast<SetStreamFn>(dlsym(h, "cublasSetStream_v2"));
      fn_gemm_ex = reinterpret_cast<GemmExFn>(dlsym(h, "cublasGemmEx"));
      return fn_create && fn_destroy && fn_set_stream && fn_gemm_ex;
    };
    bool bound = bind_syms(RTLD_DEFAULT);
    if (!bound) {
      static const char* const kPaths[] = {
          "libcublas.so.13",
          "libcublas.so.12",
          "libcublas.so",
          "/usr/local/cuda/lib64/libcublas.so.13",
          "/usr/local/cuda/lib64/libcublas.so",
          "/opt/tp4-nccl/lib/libcublas.so.13",
          "/opt/tp4-nccl/lib/libcublas.so",
      };
      for (const char* p : kPaths) {
        void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
        if (h) {
          if (bind_syms(h)) {
            lib = h;
            bound = true;
            break;
          }
          dlclose(h);
        }
      }
    }
    if (!bound) {
      if (err_out) {
        const char* e = dlerror();
        *err_out = e ? std::string(e) : std::string("libcublas.so.13 not found");
      }
      fn_create = nullptr;
      fn_destroy = nullptr;
      fn_set_stream = nullptr;
      fn_gemm_ex = nullptr;
      return false;
    }
    const cublasStatus_t st1 = fn_create(&handle);
    if (st1 != CUBLAS_STATUS_SUCCESS) {
      if (err_out) *err_out = "cublasCreate_v2 failed: " + std::to_string(static_cast<int>(st1));
      handle = nullptr;
      return false;
    }
    const cublasStatus_t st2 = fn_set_stream(handle, stream);
    if (st2 != CUBLAS_STATUS_SUCCESS) {
      if (err_out) *err_out = "cublasSetStream_v2 failed: " + std::to_string(static_cast<int>(st2));
      fn_destroy(handle);
      handle = nullptr;
      return false;
    }
    return true;
  }

  void shutdown() {
    if (handle && fn_destroy) {
      fn_destroy(handle);
      handle = nullptr;
    }
    if (lib) {
      dlclose(lib);
      lib = nullptr;
    }
  }
};

// Row-major: y [rows][ldy] = x [rows][ldx] * w_bf16 [n][k]^T.
// Col-major: C [n, rows] = A [k, n]^T * B [k, rows], FP32 accumulation.
inline void bf16_gemm(const Context& ctx, const void* x, long long ldx, int rows, int k, const void* w_bf16, int n,
                      void* y, long long ldy, int out_f32) {
  if (rows <= 0 || n <= 0 || k <= 0) return;
  const float alpha = 1.0f, beta = 0.0f;
  const cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
  ck_blas(ctx.fn_gemm_ex(ctx.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, w_bf16, CUDA_R_16BF, k, x,
                         CUDA_R_16BF, static_cast<int>(ldx), &beta, y, c_type, static_cast<int>(ldy),
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
          "glm53_cublas::bf16_gemm");
}

// Dequantizes w_fp8 [n][k] E4M3 -> BF16 into ws_bf16 (row-tiled to stay <= 16 MiB L2-resident when > 20 MiB or
// constrained by ws_bytes) and executes bf16_gemm.
inline void w8a16_gemm(const Context& ctx, const void* x, long long ldx, int rows, int k, const void* w_fp8,
                       const float* row_scale, float scale, int n, void* y, long long ldy, int out_f32, void* ws_bf16,
                       size_t ws_bytes, cudaStream_t stream) {
  if (rows <= 0 || n <= 0 || k <= 0) return;
  const size_t row_bytes = static_cast<size_t>(k) * 2ULL;
  const size_t full_bytes = static_cast<size_t>(n) * row_bytes;
  constexpr size_t kSingleCap = 20ULL << 20;  // <= 20 MiB fits cleanly in GB10 L2 in one launch
  constexpr size_t kTileTarget = 16ULL << 20;
  int mt = n;
  if (full_bytes > ws_bytes || full_bytes > kSingleCap) {
    const size_t cap = std::min(ws_bytes, kTileTarget);
    int r = static_cast<int>(cap / row_bytes);
    if (r >= 128) r &= ~127;
    else if (r >= 8) r &= ~7;
    if (r < 1) throw std::runtime_error("glm53_cublas::w8a16_gemm: workspace too small for one row");
    mt = std::min(n, r);
  }
  const auto* w_bytes = static_cast<const std::uint8_t*>(w_fp8);
  const size_t out_elem_bytes = out_f32 ? 4ULL : 2ULL;
  for (int r0 = 0; r0 < n; r0 += mt) {
    const int nr = std::min(mt, n - r0);
    ck_cuda(mirage_glm53_deq_fp8_to_bf16(w_bytes + static_cast<size_t>(r0) * static_cast<size_t>(k),
                                         row_scale ? row_scale + r0 : nullptr, scale, nr, k, ws_bf16, stream),
            "mirage_glm53_deq_fp8_to_bf16");
    void* y_tile = static_cast<char*>(y) + static_cast<size_t>(r0) * out_elem_bytes;
    bf16_gemm(ctx, x, ldx, rows, k, ws_bf16, nr, y_tile, ldy, out_f32);
  }
}

inline void w8a16_gemm_multi(const Context& ctx, const void* x, long long ldx, int rows, int k,
                             const mirage_glm53_gemv_seg* segs, int count, void* ws_bf16, size_t ws_bytes,
                             cudaStream_t stream) {
  for (int i = 0; i < count; ++i) {
    const mirage_glm53_gemv_seg& g = segs[i];
    w8a16_gemm(ctx, x, ldx, rows, k, g.w, g.row_scale, g.scale, g.n, g.y, g.ldy, g.out_f32, ws_bf16, ws_bytes,
               stream);
  }
}

}  // namespace glm53_cublas

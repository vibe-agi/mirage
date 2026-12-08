// GLM-5.3-Flash vision tower on the GPU (roadmap #4 phase 2, option B: rank 0 only, rows broadcast by op 13).
// Kernels (vision.cu): BF16 tensor-core GEMMs (mma.sync m16n8k16, FP32 accumulation, FP32 / BF16 / residual / clamped
// SwiGLU epilogues), a FlashAttention-2 style dense bidirectional attention (head_dim 64, online softmax in FP32, no
// T^2 buffer), RMSNorm / QK-norm + 2D RoPE / LayerNorm + GELU / patchify. Precision (the amended G3, plan roadmap #4):
// BF16 tensor-core operands, FP32 residual stream, norms, softmax, accumulation and epilogues. Every op also has a
// CUDA-core reference kernel (FP32, no tensor cores; `ref`), for the unit tests and as a diagnostic fallback.
// Deterministic: no atomics, a fixed reduction order (the same canvas gives bit-identical rows).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "mirage/backends/glm53_flash/vision_host.h"

// GEMM epilogue modes: C = epilogue(A[M][K] . B[N][K]^T + bias[N])
enum : int {
  kVisF32 = 0,     // C FP32 [M][N]
  kVisBF16 = 1,    // C BF16 [M][N]
  kVisResid = 2,   // C FP32 [M][N] += (the residual stream)
  kVisSwiglu = 3,  // B rows interleaved by 8 (gate 8 | up 8 | ...): C BF16 [M][N / 2] = silu(min(g, 10)) * clamp(u, +-10)
};

extern "C" {
// A, B BF16 row-major, K % 8 == 0, 16-byte aligned rows; bias BF16 [N] (interleaved like B for kVisSwiglu) or null.
cudaError_t mirage_glm53_vision_gemm(int mode, const void* A, int M, int K, const void* B, int N, const void* bias,
                                     void* C, int ref, cudaStream_t s);
// canvas uint8 [H][W][3] (device) -> BF16 [P][1176], P = (H / 14) * (W / 14), in the patch order of vision_host.h
cudaError_t mirage_glm53_vision_patchify(const std::uint8_t* canvas, int height, int width, void* out, cudaStream_t s);
// rows of 1024: out BF16 = x * rsqrt(mean(x^2) + 1e-5) * w (FP32 math, one rounding)
cudaError_t mirage_glm53_vision_rmsnorm(const float* x, int M, const void* w, void* out, cudaStream_t s);
// qkv FP32 [P][3072] -> Q, K BF16 [16][Pp][64] (per-head RMSNorm-64 with qn / kn, then the 2D RoPE of each patch's
// grid position; gw = the patch grid width) and Vt BF16 [16][64][Pp]; rows / columns P .. Pp - 1 zeroed
cudaError_t mirage_glm53_vision_qk_rope(const float* qkv, int P, int Pp, int gw, const void* qn, const void* kn,
                                        void* Q, void* K, void* Vt, cudaStream_t s);
// softmax(Q K^T / 8) V over all P patches, per head -> out BF16 [P][1024] (heads concatenated); Pp % 128 == 0
cudaError_t mirage_glm53_vision_attention(const void* Q, const void* K, const void* Vt, int P, int Pp, void* out,
                                          int ref, cudaStream_t s);
// rows of 4096: out BF16 = gelu_erf(layernorm(x) * w + b) (FP32 math)
cudaError_t mirage_glm53_vision_layernorm_gelu(const float* x, int M, const void* w, const void* b, void* out,
                                               cudaStream_t s);
}

namespace glm53_vision {

// gate | up rows (or a bias) [2F][...] -> interleaved by 8: gate f..f+7, up f..f+7, gate f+8.. (kVisSwiglu's layout)
std::vector<std::uint16_t> interleave8(const std::vector<std::uint16_t>& gu, int features, int cols);

// The tower on one GPU: weights uploaded once (1.13 GB), a scratch arena sized for max_tokens (~1 GB at 8,000).
class GpuTower {
 public:
  // mlp_rows / merger_rows: the row chunks of the blocks' MLP and of the merger (0: 8,192 / 2,048); every row is
  // computed alike in any chunk, so another chunking gives bit-identical rows (vision_test checks it)
  GpuTower(const TowerWeights& w, int max_tokens, bool ref, int mlp_rows = 0, int merger_rows = 0);
  ~GpuTower();
  GpuTower(const GpuTower&) = delete;
  GpuTower& operator=(const GpuTower&) = delete;
  int max_tokens() const { return max_tokens_; }
  std::uint64_t device_bytes() const { return bytes_; }
  // canvas (host uint8 H x W x 3) -> rows (device BF16 [T][4096]) on stream s. The canvas is copied before the call
  // returns; the rows are complete when the stream reaches this point. The first CUDA error, or cudaErrorInvalidValue
  // for a canvas that is not 28-aligned or larger than max_tokens.
  cudaError_t encode(const std::uint8_t* canvas, int height, int width, void* rows, cudaStream_t s);

 private:
  struct Blk {
    void *norm1, *norm2, *qkv_w, *qkv_b, *q_norm, *k_norm, *proj_w, *proj_b, *gu_w, *gu_b, *down_w, *down_b;
  };
  void* up(const std::vector<std::uint16_t>& v);
  int max_tokens_ = 0;
  bool ref_ = false;
  std::uint64_t bytes_ = 0;
  std::vector<void*> allocs_;
  void *patch_w_ = nullptr, *patch_b_ = nullptr, *post_norm_ = nullptr, *ds_w_ = nullptr, *ds_b_ = nullptr;
  void *m_proj_ = nullptr, *m_ln_w_ = nullptr, *m_ln_b_ = nullptr, *m_gu_ = nullptr, *m_down_ = nullptr;
  std::vector<Blk> blk_;
  // scratch
  std::uint8_t* canvas_ = nullptr;
  float *x_ = nullptr, *qkv_ = nullptr;
  void *h_ = nullptr, *q_ = nullptr, *k_ = nullptr, *vt_ = nullptr, *attn_ = nullptr, *act_ = nullptr, *act2_ = nullptr;
  int pp_max_ = 0, mlp_rows_ = 0, merger_rows_ = 0;
};

}  // namespace glm53_vision

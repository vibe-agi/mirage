// Launch parameters of the single-token (M=1) twin of the admitted V4.1
// routed-expert TileLang fp4_gemm_kernel (cuda/fp4_gemv_m1.cu). Plain C
// layout: the Plugin passes these structs by value through cuLaunchKernel,
// the test through the runtime launchers below.
#pragma once

#include <stdint.h>

#define MIRAGE_V41_FP4_MAX_MATRICES 12
#define MIRAGE_V41_FP4_MAX_ROUTES 6

#ifdef __cplusplus
extern "C" {
#endif

// Up to 12 independent GEMVs C[m][n] = A[m] x B[m]^T with the same N and K:
//   a  : FP8 E4M3 activation row [K]
//   sa : UE8M0 activation scales [K / 32]
//   b  : packed FP4 E2M1 weights [N][K / 2] (low nibble = even k)
//   sb : UE8M0 weight scales [N][K / 32]
//   c  : BF16 output [N]
// Entry points: mirage_v41_fp4_gemv_m1_k5120 / _k2304, 128 threads,
// grid = ceil(count * N / 8 / 4), argument (MirageV41Fp4Batch, int n).
typedef struct MirageV41Fp4Batch {
  const uint8_t* a[MIRAGE_V41_FP4_MAX_MATRICES];
  const uint8_t* sa[MIRAGE_V41_FP4_MAX_MATRICES];
  const uint8_t* b[MIRAGE_V41_FP4_MAX_MATRICES];
  const uint8_t* sb[MIRAGE_V41_FP4_MAX_MATRICES];
  uint16_t* c[MIRAGE_V41_FP4_MAX_MATRICES];
  int count;
} MirageV41Fp4Batch;

// All routes' down projections of one token (N = 5120, K = 2304) plus the
// Plugin's accumulation: out[n] = rank0 + rank1, each rank summed in FP32
// from +0.0 over its routes in array order (the caller passes the routes in
// ascending expert id), route r adding into rank 1 iff bit r of rank1_mask.
// c[r] may be null; when set it receives the per-route BF16 down output.
// Entry point: mirage_v41_fp4_down_combine_k2304, 192 threads (warp r = route
// r), grid 640 (8 output columns per CTA), argument (MirageV41Fp4DownCombine).
typedef struct MirageV41Fp4DownCombine {
  const uint8_t* a[MIRAGE_V41_FP4_MAX_ROUTES];
  const uint8_t* sa[MIRAGE_V41_FP4_MAX_ROUTES];
  const uint8_t* b[MIRAGE_V41_FP4_MAX_ROUTES];
  const uint8_t* sb[MIRAGE_V41_FP4_MAX_ROUTES];
  uint16_t* c[MIRAGE_V41_FP4_MAX_ROUTES];
  float* out;
  unsigned rank1_mask;
  int count;
} MirageV41Fp4DownCombine;

#define MIRAGE_V41_FP4_GEMV_THREADS 128
#define MIRAGE_V41_FP4_COMBINE_THREADS 192
#define MIRAGE_V41_FP4_COMBINE_GRID 640

#ifdef __cplusplus
}  // extern "C"
#endif

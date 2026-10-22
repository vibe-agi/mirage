// DSpark target export: mean over the four hc copies of a row, written into
// one third of main_hidden; contract in
// include/mirage/backends/deepseek_v41_ffn/main_hidden_v41.h. Every rounding
// step is explicit PTX (add.rn.f32 / mul.rn.f32 without .ftz, cvt.rn.bf16.f32),
// so build flags (-ftz, contraction) cannot change a bit, and the sum keeps
// torch's order: the identity 0 first, then the copies in index order.
#include "mirage/backends/deepseek_v41_ffn/main_hidden_v41.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int third_columns = MIRAGE_V41_MAIN_HIDDEN_THIRD;
constexpr int copies = 4;
constexpr int threads = 256;
constexpr int blocks_per_row = third_columns / threads;  // 20
static_assert(blocks_per_row * threads == third_columns, "5120 columns tile exactly");

__device__ __forceinline__ float bf16_value(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

// grid (blocks_per_row, rows), block threads: one thread per output column.
__global__ void main_hidden_mean_kernel(const unsigned char* __restrict__ hc, long long hc_row_stride,
                                        unsigned char* __restrict__ out, long long out_row_stride,
                                        int third) {
  const int column = static_cast<int>(blockIdx.x) * threads + static_cast<int>(threadIdx.x);
  const long long row = static_cast<long long>(blockIdx.y);
  const auto* in = reinterpret_cast<const unsigned short*>(hc + row * hc_row_stride);
  auto* result = reinterpret_cast<unsigned short*>(out + row * out_row_stride) +
                 static_cast<long long>(third) * third_columns;
  // torch (MeanOps over acc_t = float): acc = ident (0); acc = acc + x_i for
  // i = 0..3; project(acc) = acc * factor, factor = 1/4 exactly; cast to BF16.
  float acc = 0.0F;
#pragma unroll
  for (int copy = 0; copy < copies; ++copy)
    acc = add_rn(acc, bf16_value(in[copy * third_columns + column]));
  result[column] = bf16_rn(mul_rn(acc, 0.25F));
}

}  // namespace

extern "C" cudaError_t mirage_v41_main_hidden_mean(const void* hc, long long hc_row_stride_bytes,
                                                   int rows, void* out,
                                                   long long out_row_stride_bytes, int third,
                                                   cudaStream_t stream) {
  constexpr long long hc_row_bytes = static_cast<long long>(copies) * third_columns * 2;
  constexpr long long out_row_bytes = static_cast<long long>(MIRAGE_V41_MAIN_HIDDEN_WIDTH) * 2;
  if (rows < 0 || rows > 65535 || third < 0 || third >= MIRAGE_V41_MAIN_HIDDEN_THIRDS ||
      hc_row_stride_bytes < hc_row_bytes || out_row_stride_bytes < out_row_bytes ||
      hc_row_stride_bytes % 2 != 0 || out_row_stride_bytes % 2 != 0)
    return cudaErrorInvalidValue;
  if (rows == 0) return cudaSuccess;
  if (hc == nullptr || out == nullptr || hc == out) return cudaErrorInvalidValue;
  main_hidden_mean_kernel<<<dim3(blocks_per_row, static_cast<unsigned>(rows)), threads, 0, stream>>>(
      static_cast<const unsigned char*>(hc), hc_row_stride_bytes, static_cast<unsigned char*>(out),
      out_row_stride_bytes, third);
  return cudaGetLastError();
}

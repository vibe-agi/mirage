// M-row embedding of the V4.1 layer-major prefill (prefill_bindings.cpp): the
// decode's rank-local embedding node (deepseek_v41_tp2_embedding + its BF16
// all-reduce) for many rows. Pure data movement: this rank's vocab-slice row
// ([vocab_begin, vocab_begin + vocab_rows) = [r * vocab / world, +vocab / world))
// or +0, the caller's rank-ordered BF16 all-reduce (one non-zero term, exactly as
// the decode), then the four identical HC copies and the identity pre-mix
// {1, 0, 0, 0}.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int hidden = 5120;

__global__ void embed_rows(const long long* tokens, const __nv_bfloat16* table, long long begin,
                           long long count, __nv_bfloat16* out) {
  const int row = static_cast<int>(blockIdx.y);
  const long long local = tokens[row] - begin;
  const bool mine = local >= 0 && local < count;
  for (int column = static_cast<int>(threadIdx.x); column < hidden; column += blockDim.x)
    out[static_cast<long long>(row) * hidden + column] =
        mine ? table[local * hidden + column] : __float2bfloat16_rn(0.0F);
}

__global__ void expand_rows(const __nv_bfloat16* in, __nv_bfloat16* hc, float* pre) {
  const int row = static_cast<int>(blockIdx.y);
  for (int column = static_cast<int>(threadIdx.x); column < hidden; column += blockDim.x) {
    const auto value = in[static_cast<long long>(row) * hidden + column];
#pragma unroll
    for (int copy = 0; copy < 4; ++copy)
      hc[(static_cast<long long>(row) * 4 + copy) * hidden + column] = value;
  }
  if (threadIdx.x < 4) pre[row * 4 + threadIdx.x] = threadIdx.x == 0 ? 1.0F : 0.0F;
}

}  // namespace

extern "C" cudaError_t mirage_v41_bindings_embed_rows(const long long* tokens, int rows,
                                                      const void* table, long long vocab_begin,
                                                      long long vocab_rows, void* out,
                                                      cudaStream_t stream) {
  if (rows <= 0 || rows > 65535 || tokens == nullptr || table == nullptr || out == nullptr)
    return cudaErrorInvalidValue;
  embed_rows<<<dim3(1, static_cast<unsigned>(rows)), 256, 0, stream>>>(
      tokens, static_cast<const __nv_bfloat16*>(table), vocab_begin, vocab_rows,
      static_cast<__nv_bfloat16*>(out));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v41_bindings_expand_rows(const void* in, int rows, void* hc, float* pre,
                                                       cudaStream_t stream) {
  if (rows <= 0 || rows > 65535 || in == nullptr || hc == nullptr || pre == nullptr)
    return cudaErrorInvalidValue;
  expand_rows<<<dim3(1, static_cast<unsigned>(rows)), 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(in), static_cast<__nv_bfloat16*>(hc), pre);
  return cudaGetLastError();
}

namespace {
__global__ void finite_head_rows(const float* logits, int rows, int columns, int stride, unsigned* valid_rows) {
  const int row=static_cast<int>(blockIdx.y);
  for(int column=static_cast<int>(blockIdx.x*blockDim.x+threadIdx.x);column<columns;
      column+=static_cast<int>(blockDim.x*gridDim.x))
    if(row<rows && !isfinite(logits[static_cast<long long>(row)*stride+column])) atomicExch(valid_rows,0U);
}
}
// Joint-only validation over this rank's vocab slice (columns = vocab / world);
// valid_rows is the rank's metadata word in the span head's gather staging.
// D2: up to 16 rows (a joint verify of two 8-row banks); the kernel is per row.
constexpr int kFiniteHeadMaxRows = 16;
extern "C" int mirage_v41_bindings_finite_head_max_rows() { return kFiniteHeadMaxRows; }
extern "C" cudaError_t mirage_v41_bindings_finite_head(const float* logits,int rows,int columns,int stride,
                                                        unsigned* valid_rows,cudaStream_t stream) {
  if(!logits || !valid_rows || rows<1 || rows>kFiniteHeadMaxRows || columns<1 || stride<columns)
    return cudaErrorInvalidValue;
  finite_head_rows<<<dim3(32,static_cast<unsigned>(rows)),256,0,stream>>>(logits,rows,columns,stride,valid_rows);
  return cudaGetLastError();
}

// Exact BF16 -> FP32 widening (the span head's world-4 cuBLAS input).
__global__ void mirage_v41_bindings_bf16_to_fp32_kernel(const unsigned short* in, float* out, long long n) {
  const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
  if (i < n) out[i] = __uint_as_float(static_cast<unsigned>(in[i]) << 16);
}
extern "C" cudaError_t mirage_v41_bindings_bf16_to_fp32(const void* in, float* out, long long n,
                                                        cudaStream_t stream) {
  if (in == nullptr || out == nullptr || n <= 0) return cudaErrorInvalidValue;
  const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
  mirage_v41_bindings_bf16_to_fp32_kernel<<<blocks, 256, 0, stream>>>(static_cast<const unsigned short*>(in), out, n);
  return cudaGetLastError();
}

// V1: how many elements of the FP32 quarter differ (bitwise) from the exact
// widening of the BF16 quarter (the span head's BF16-storage check at bind).
__global__ void mirage_v41_bindings_widening_mismatches_kernel(const unsigned short* narrow, const unsigned* wide,
                                                               long long n, unsigned long long* mismatches) {
  unsigned long long local = 0;
  for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    local += (static_cast<unsigned>(narrow[i]) << 16) != wide[i];
  if (local != 0) atomicAdd(mismatches, local);
}
extern "C" cudaError_t mirage_v41_bindings_widening_mismatches(const void* bf16, const float* fp32, long long n,
                                                               unsigned long long* mismatches, cudaStream_t stream) {
  if (bf16 == nullptr || fp32 == nullptr || mismatches == nullptr || n <= 0) return cudaErrorInvalidValue;
  const cudaError_t cleared = cudaMemsetAsync(mismatches, 0, sizeof(unsigned long long), stream);
  if (cleared != cudaSuccess) return cleared;
  mirage_v41_bindings_widening_mismatches_kernel<<<1024, 256, 0, stream>>>(
      static_cast<const unsigned short*>(bf16), reinterpret_cast<const unsigned*>(fp32), n, mismatches);
  return cudaGetLastError();
}
// P1: R4 of one rank's BF16 rows and +0 everywhere else, applied to that
// rank's broadcast rows: ((x + 0) + 0) + 0 in r4_fold.hpp's bf16_sum (RN of
// the FP32 sum) is x except -0 -> +0 and any NaN -> 0x7fff.
__global__ void r4_single_bf16(unsigned short* data, long long n) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const unsigned short v = data[i];
  if (v == 0x8000U) data[i] = 0;
  else if ((v & 0x7fffU) > 0x7f80U) data[i] = 0x7fffU;
}
extern "C" cudaError_t mirage_v41_bindings_r4_single_bf16(void* data, long long n, cudaStream_t stream) {
  if (n <= 0) return n == 0 ? cudaSuccess : cudaErrorInvalidValue;
  r4_single_bf16<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(static_cast<unsigned short*>(data), n);
  return cudaGetLastError();
}

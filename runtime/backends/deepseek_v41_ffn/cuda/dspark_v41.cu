// DSpark drafter device kernels (module M3b); contract in
// include/mirage/backends/deepseek_v41_ffn/dspark_v41.h.
//
// rope_rows replays glue.cu's deepseek_v41_base_rope operation for operation
// (powf, reciprocal, __fmul_rn phase, sincosf, fmaf / __fmul_rn, BF16 round) so a
// row rotated here equals the glue kernel launched at that row's position bit
// for bit (tests/v41_dspark_window_append_test.cu gates it); only the position
// varies per row. The list and scatter kernels are integer / copy work.
#include "mirage/backends/deepseek_v41_ffn/dspark_v41.h"
#include "pdl_launch_v41.hpp"
#include "pdl_v41.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kWindow = MIRAGE_V41_DSPARK_WINDOW;
constexpr int kDim = MIRAGE_V41_DSPARK_HEAD_DIM;
constexpr int kRopePairs = 32;  // rope_head_dim 64 = dims 448..511

__global__ void __launch_bounds__(256) rope_rows_kernel(__nv_bfloat16* values, long long row_stride,
                                                        int heads, long long position0, int rows,
                                                        int inverse) {
  MIRAGE_V41_PDL_ENTRY();
  const long long index = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long per_row = static_cast<long long>(heads) * kRopePairs;
  if (index >= static_cast<long long>(rows) * per_row) return;
  const long long row = index / per_row;
  const int rest = static_cast<int>(index % per_row);
  const int head = rest / kRopePairs;
  const int pair = rest % kRopePairs;
  const int position = static_cast<int>(position0 + row);
  __nv_bfloat16* value = values + row * row_stride + head * kDim + (kDim - 2 * kRopePairs) + pair * 2;
  // glue.cu deepseek_v41_base_rope, verbatim.
  const float frequency = 1.0F / powf(10000.0F, static_cast<float>(pair) / 32.0F);
  const float phase = __fmul_rn(static_cast<float>(position), frequency);
  float sine, cosine;
  sincosf(phase, &sine, &cosine);
  if (inverse != 0) sine = -sine;
  const float real = __bfloat162float(value[0]);
  const float imag = __bfloat162float(value[1]);
  value[0] = __float2bfloat16_rn(fmaf(real, cosine, __fmul_rn(-imag, sine)));
  value[1] = __float2bfloat16_rn(fmaf(imag, cosine, __fmul_rn(real, sine)));
}

// grid (queries): one CTA writes one query's copy of the list.
__global__ void __launch_bounds__(256) window_list_kernel(const long long* __restrict__ slot_position,
                                                          long long anchor, int block_rows,
                                                          int* __restrict__ list, int length) {
  MIRAGE_V41_PDL_ENTRY();
  const int slots = length - block_rows;  // min(128, anchor + 1)
  int* out = list + static_cast<long long>(blockIdx.x) * length;
  for (int j = static_cast<int>(threadIdx.x); j < length; j += static_cast<int>(blockDim.x)) {
    int entry;
    if (j < slots) {
      // The unique position q in (anchor - 128, anchor] with q mod 128 == j; the slot
      // holds it iff the map says q + 1 (0 = empty; a stale older position differs).
      const long long q = anchor - (anchor - j) % kWindow;
      entry = slot_position[j] == q + 1 ? j : -1;
    } else {
      entry = kWindow + (j - slots);
    }
    out[j] = entry;
  }
}

// One thread = 8 BF16 (16 bytes); 64 threads per row.
__global__ void __launch_bounds__(256) window_scatter_kernel(const uint4* __restrict__ rows_bf16,
                                                             int rows, long long position0,
                                                             uint4* __restrict__ ring,
                                                             long long* __restrict__ slot_position) {
  MIRAGE_V41_PDL_ENTRY();
  constexpr int kChunks = kDim / 8;
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (index >= rows * kChunks) return;
  const int row = index / kChunks, chunk = index % kChunks;
  const long long position = position0 + row;
  const int slot = static_cast<int>(position % kWindow);
  ring[slot * kChunks + chunk] = rows_bf16[index];
  if (chunk == 0 && slot_position != nullptr) slot_position[slot] = position + 1;
}

}  // namespace

extern "C" cudaError_t mirage_v41_dspark_rope_rows(void* values, long long row_stride, int heads,
                                                   long long position0, int rows, int inverse,
                                                   cudaStream_t stream) {
  if (values == nullptr || rows < 1 || rows > 65536 || heads < 1 || heads > 64 || position0 < 0 ||
      position0 + rows >= 2147483647LL || row_stride < static_cast<long long>(heads) * kDim ||
      reinterpret_cast<std::uintptr_t>(values) % 2 != 0)
    return cudaErrorInvalidValue;
  const long long threads = static_cast<long long>(rows) * heads * kRopePairs;
  return mirage_v41_pdl_launch(rope_rows_kernel, dim3(static_cast<unsigned>((threads + 255) / 256)),
                               dim3(256), 0, stream, static_cast<__nv_bfloat16*>(values), row_stride,
                               heads, position0, rows, inverse);
}

extern "C" int mirage_v41_dspark_window_list_length(long long anchor, int block_rows) {
  if (anchor < 0 || block_rows < 0) return 0;
  const long long slots = anchor + 1 < kWindow ? anchor + 1 : kWindow;
  return static_cast<int>(slots) + block_rows;
}

extern "C" cudaError_t mirage_v41_dspark_window_list(const long long* slot_position, long long anchor,
                                                     int block_rows, int queries, int* list,
                                                     cudaStream_t stream) {
  const int length = mirage_v41_dspark_window_list_length(anchor, block_rows);
  if (slot_position == nullptr || list == nullptr || anchor < 0 || block_rows < 0 || queries < 1 ||
      queries > 65535 || length < 1)
    return cudaErrorInvalidValue;
  return mirage_v41_pdl_launch(window_list_kernel, dim3(static_cast<unsigned>(queries)), dim3(256), 0,
                               stream, slot_position, anchor, block_rows, list, length);
}

extern "C" cudaError_t mirage_v41_dspark_window_scatter(const void* rows_bf16, int rows,
                                                        long long position0, void* ring_bf16,
                                                        long long* slot_position,
                                                        cudaStream_t stream) {
  if (rows_bf16 == nullptr || ring_bf16 == nullptr || rows < 1 || rows > kWindow || position0 < 0 ||
      reinterpret_cast<std::uintptr_t>(rows_bf16) % 16 != 0 ||
      reinterpret_cast<std::uintptr_t>(ring_bf16) % 16 != 0)
    return cudaErrorInvalidValue;
  const int threads = rows * (kDim / 8);
  return mirage_v41_pdl_launch(window_scatter_kernel, dim3(static_cast<unsigned>((threads + 255) / 256)),
                               dim3(256), 0, stream, static_cast<const uint4*>(rows_bf16), rows, position0,
                               static_cast<uint4*>(ring_bf16), slot_position);
}

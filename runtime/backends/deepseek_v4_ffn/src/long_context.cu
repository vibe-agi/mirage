// Position kernels for the V4-0731 layer shell outside the ratio-4 Indexer
// (which is indexer_score.cu, contract R-idx): the index lists of ratio-128
// and window-only layers in the official decode order, and the serial-path
// cursor word of long-context nodes.
//
// Every kernel takes the position from device memory (the graph cursor) or,
// with a null cursor, from its host argument, so a captured graph does O(count)
// work at every position instead of O(capacity).
//
// Window list (get_window_topk_idxs, decode): p == 0 -> [0]; p < 127 ->
// [0..p] then -1; p >= 127 -> [(p % 128) + 1 .. 127, 0 .. p % 128] (oldest
// first). The legacy glue kernels emitted [0..127] for p >= 127, a different
// key order from p = 128 on.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

__device__ __forceinline__ int window_entry(int position, int i) {
  if (position == 0) return i == 0 ? 0 : -1;
  if (position < 127) return i <= position ? i : -1;
  return (position % 128 + 1 + i) & 127;
}

// Window + consecutive compressed rows (ratio 128, or window-only layers with
// ratio 0), -1 padding up to pad_to, and the list length.
__global__ void compressed_indices_kernel(const std::uint64_t* __restrict__ cursor,
                                          int host_position, int ratio, int capacity_rows,
                                          int* __restrict__ list, int* __restrict__ length,
                                          int pad_to) {
  const int position = cursor ? static_cast<int>(*cursor) : host_position;
  const int count = ratio ? min((position + 1) / ratio, capacity_rows) : 0;
  const int total = (position == 0 ? 1 : 128) + count;
  const int limit = max(128 + count, pad_to);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < limit;
       i += static_cast<int>(gridDim.x * blockDim.x)) {
    int value = -1;
    if (i < 128) value = window_entry(position, i);
    else if (i - 128 < count) value = i;  // 128 + row
    list[i] = value;
  }
  if (length && blockIdx.x == 0 && threadIdx.x == 0) *length = total;
}

__global__ void store_position(std::uint64_t* target, unsigned long long position) {
  if (threadIdx.x == 0) *target = position;
}

}  // namespace

// Attention index list of a ratio-128 (ratio = 128) or window (ratio = 0)
// layer at position (*cursor, or `position` when cursor is null): entries
// 0..127 the window list, then 128 + row for the (p + 1) / ratio compressed
// rows, then -1 up to pad_to; *length (optional) = the official list length.
extern "C" cudaError_t mirage_deepseek_v4_lc_indices(const void* cursor, int position, int ratio,
                                                     int capacity_rows, void* list,
                                                     void* length, int pad_to,
                                                     cudaStream_t stream) {
  if (ratio < 0 || capacity_rows < 0 || pad_to < 0 || position < 0 || !list)
    return cudaErrorInvalidValue;
  const int limit = 128 + capacity_rows > pad_to ? 128 + capacity_rows : pad_to;
  const int blocks = (limit + 255) / 256;
  compressed_indices_kernel<<<blocks < 64 ? blocks : 64, 256, 0, stream>>>(
      static_cast<const std::uint64_t*>(cursor), position, ratio, capacity_rows,
      static_cast<int*>(list), static_cast<int*>(length), pad_to);
  return cudaGetLastError();
}

// Serial-path cursor: writes the host position into a device uint64.
extern "C" cudaError_t mirage_deepseek_v4_lc_store_position(void* target,
                                                            unsigned long long position,
                                                            cudaStream_t stream) {
  store_position<<<1, 32, 0, stream>>>(static_cast<std::uint64_t*>(target), position);
  return cudaGetLastError();
}

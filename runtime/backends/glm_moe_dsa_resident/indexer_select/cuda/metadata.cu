// SPDX-License-Identifier: Apache-2.0
// Mirage-authored metadata and integer ordering for the frozen reference's
// _canonical_topk_order. No selection, floating arithmetic, or weight layout
// is changed. Built offline; the Driver Plugin owns the bounded launch shape.
extern "C" __global__ void mirage_indexer_metadata(unsigned position,
    unsigned tokens, unsigned pages, int* lengths, int* table) {
  const unsigned i = threadIdx.x;
  if (i < tokens) lengths[i] = static_cast<int>(position + i + 1);
  if (i < pages) table[i] = static_cast<int>(i);
}

extern "C" __global__ void mirage_indexer_canonicalize(int* selected) {
  __shared__ int values[2048];
  int* row = selected + blockIdx.x * 2048;
  for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x)
    values[i] = row[i] == -1 ? 0x7fffffff : row[i];
  __syncthreads();
  // ponytail: a fixed 2048-index bitonic network is the correctness baseline;
  // replace only if profiling identifies this integer ordering as material.
  for (unsigned width = 2; width <= 2048; width *= 2) {
    for (unsigned step = width / 2; step; step /= 2) {
      for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) {
        const unsigned peer = i ^ step;
        if (peer > i) {
          const int a = values[i], b = values[peer];
          if ((i & width) == 0 ? a > b : a < b) {
            values[i] = b;
            values[peer] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x)
    row[i] = values[i] == 0x7fffffff ? -1 : values[i];
}

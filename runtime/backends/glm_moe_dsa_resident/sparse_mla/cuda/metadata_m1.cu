// Mirage-authored bounded metadata, not an alternate attention implementation.
// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void mirage_sparse_mla_lengths(int first_length, int tokens,
                                                       int* output) {
  if (threadIdx.x != 0 || blockIdx.x >= static_cast<unsigned>(tokens)) return;
  const int length = first_length + static_cast<int>(blockIdx.x);
  output[blockIdx.x] = length < 2048 ? length : 2048;
}

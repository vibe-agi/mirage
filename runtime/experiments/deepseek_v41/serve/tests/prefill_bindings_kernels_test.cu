// P1 gate: the prefill Engram broadcast's canonicalization
// (mirage_v41_bindings_r4_single_bf16) equals R4 (tp2_serving/r4_fold.hpp)
// of one rank's BF16 value and three +0 partials, for every BF16 bit pattern.
#include "r4_fold.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

extern "C" cudaError_t mirage_v41_bindings_r4_single_bf16(void* data, long long n, cudaStream_t stream);

int main() {
  constexpr long long n = 65536;
  std::vector<std::uint16_t> host(n), expected(n), actual(n);
  for (long long i = 0; i < n; ++i) {
    host[i] = static_cast<std::uint16_t>(i);
    const std::uint16_t parts[4]{host[i], 0, 0, 0};
    expected[i] = mirage::tp2_serving::r4_element_bf16(parts, 1, 4);
  }
  void* device{};
  if (cudaMalloc(&device, n * 2) != cudaSuccess ||
      cudaMemcpy(device, host.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
      mirage_v41_bindings_r4_single_bf16(device, n, nullptr) != cudaSuccess ||
      cudaMemcpy(actual.data(), device, n * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
    std::printf("prefill_bindings_kernels_test: CUDA failure\n");
    return 2;
  }
  cudaFree(device);
  long long differ = 0;
  for (long long i = 0; i < n; ++i)
    if (actual[i] != expected[i]) {
      if (differ < 8) std::printf("x=0x%04llx kernel 0x%04x R4 0x%04x\n", i, actual[i], expected[i]);
      ++differ;
    }
  std::printf("prefill_bindings_kernels_test: r4_single_bf16 %lld / %lld differ: %s\n", differ, n,
              differ == 0 ? "PASS" : "FAIL");
  return differ == 0 ? 0 : 1;
}

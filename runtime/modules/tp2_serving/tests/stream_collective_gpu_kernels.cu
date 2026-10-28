// Kernels of the S4 GPU test program (stream_collective_gpu_test.cpp): a busy
// kernel of a fixed device-clock duration (stands in for a decode segment's
// GPU work) and the one-warp spinning wait (MIRAGE_V41_STREAM_WAIT=kernel's
// primitive, for the ping-pong comparison).
#include <cuda_runtime_api.h>

#include <cstdint>

namespace {

__device__ __forceinline__ std::uint64_t clock_ns() {
  std::uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__global__ void busy_kernel(std::uint64_t nanoseconds) {
  const auto end = clock_ns() + nanoseconds;
  while (clock_ns() < end) __nanosleep(100);
}

__global__ void spin_wait_kernel(const std::uint32_t* word, std::uint32_t value) {
  if (threadIdx.x != 0) return;
  while (static_cast<std::int32_t>(*static_cast<const volatile std::uint32_t*>(word) - value) < 0) __nanosleep(256);
}

}  // namespace

extern "C" void mirage_s4_busy(void* stream, unsigned microseconds) {
  busy_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(std::uint64_t{microseconds} * 1000);
}

extern "C" bool mirage_s4_spin_wait(void* stream, std::uint32_t* word, std::uint32_t value) {
  spin_wait_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(word, value);
  return cudaGetLastError() == cudaSuccess;
}

// CUDA side of R4 (r4_fold.hpp): the ordered fold of an all-gathered
// [world][count] staging buffer and the staging allocation SpmdCollective
// makes once at construction (activation; Rule H: none afterwards). The
// element arithmetic is r4_fold.hpp's, shared with the host reference test.
#include "r4_fold.hpp"

#include <cuda_runtime_api.h>

namespace mirage::tp2_serving {
namespace {

constexpr unsigned threads = 256;

__global__ void r4_fold_fp32_kernel(const float* __restrict__ staging, float* __restrict__ output,
                                    std::size_t count, std::uint32_t world) {
  for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    output[index] = r4_element_fp32(staging + index, count, world);
}

__global__ void r4_fold_bf16_kernel(const std::uint16_t* __restrict__ staging,
                                    std::uint16_t* __restrict__ output, std::size_t count,
                                    std::uint32_t world) {
  for (std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    output[index] = r4_element_bf16(staging + index, count, world);
}

unsigned blocks(std::size_t count) {
  const auto needed = (count + threads - 1) / threads;
  return static_cast<unsigned>(needed < 4096 ? needed : 4096);  // grid-stride beyond
}

void* allocate(std::size_t bytes) noexcept {
  void* memory{};
  return cudaMalloc(&memory, bytes) == cudaSuccess ? memory : nullptr;
}
void release(void* memory) noexcept {
  if (memory) static_cast<void>(cudaFree(memory));
}
bool fold_fp32(const void* staging, void* output, std::size_t count, std::uint32_t world,
               void* stream) noexcept {
  if (!staging || !output || !count || world < 2) return false;
  r4_fold_fp32_kernel<<<blocks(count), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(staging), static_cast<float*>(output), count, world);
  return cudaGetLastError() == cudaSuccess;
}
bool fold_bf16(const void* staging, void* output, std::size_t count, std::uint32_t world,
               void* stream) noexcept {
  if (!staging || !output || !count || world < 2) return false;
  r4_fold_bf16_kernel<<<blocks(count), threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const std::uint16_t*>(staging), static_cast<std::uint16_t*>(output), count, world);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace

const ReductionDevice& cuda_reduction_device() noexcept {
  static const ReductionDevice device{allocate, release, fold_fp32, fold_bf16};
  return device;
}

}  // namespace mirage::tp2_serving

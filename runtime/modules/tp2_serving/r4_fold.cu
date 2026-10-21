// CUDA side of R4 (r4_fold.hpp): the ordered fold of an all-gathered
// [world][count] staging buffer, and the staging SpmdCollective creates once
// at construction (activation; Rule H: nothing afterwards). The element
// arithmetic is r4_fold.hpp's, shared with the host reference test.
#include "r4_fold.hpp"

#include <cuda_runtime_api.h>

#include <new>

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

// Device memory plus the event after the last fold that read it.
struct Staging final {
  void* memory{};
  cudaEvent_t folded{};
};

void* create(std::size_t bytes) noexcept {
  auto* staging = new (std::nothrow) Staging;
  if (!staging) return nullptr;
  if (cudaMalloc(&staging->memory, bytes) != cudaSuccess ||
      cudaEventCreateWithFlags(&staging->folded, cudaEventDisableTiming) != cudaSuccess) {
    if (staging->memory) static_cast<void>(cudaFree(staging->memory));
    delete staging;
    return nullptr;
  }
  return staging;
}
void destroy(void* handle) noexcept {
  auto* staging = static_cast<Staging*>(handle);
  if (!staging) return;
  static_cast<void>(cudaEventSynchronize(staging->folded));
  static_cast<void>(cudaEventDestroy(staging->folded));
  static_cast<void>(cudaFree(staging->memory));
  delete staging;
}
// An event never recorded is complete, so the first wait is a no-op.
void* acquire(void* handle, void* stream) noexcept {
  auto* staging = static_cast<Staging*>(handle);
  return staging && cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), staging->folded, 0) == cudaSuccess
             ? staging->memory
             : nullptr;
}
template <class Element, class Kernel>
bool fold(void* handle, void* output, std::size_t count, std::uint32_t world, void* stream,
          Kernel kernel) noexcept {
  auto* staging = static_cast<Staging*>(handle);
  if (!staging || !output || !count || world < 2) return false;
  const auto s = static_cast<cudaStream_t>(stream);
  kernel<<<blocks(count), threads, 0, s>>>(static_cast<const Element*>(staging->memory),
                                           static_cast<Element*>(output), count, world);
  return cudaGetLastError() == cudaSuccess && cudaEventRecord(staging->folded, s) == cudaSuccess;
}
bool fold_fp32(void* handle, void* output, std::size_t count, std::uint32_t world, void* stream) noexcept {
  return fold<float>(handle, output, count, world, stream, r4_fold_fp32_kernel);
}
bool fold_bf16(void* handle, void* output, std::size_t count, std::uint32_t world, void* stream) noexcept {
  return fold<std::uint16_t>(handle, output, count, world, stream, r4_fold_bf16_kernel);
}

}  // namespace

const ReductionDevice& cuda_reduction_device() noexcept {
  static const ReductionDevice device{create, destroy, acquire, fold_fp32, fold_bf16};
  return device;
}

}  // namespace mirage::tp2_serving

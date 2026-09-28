// Test-only external CUDA C ABI fixture. A SEPARATE translation unit keeps
// caller relocations unresolved until GNU ld --wrap. No GPU, fake Store,
// simulated Lease, snapshot or auditing implementation lives here.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdlib>
#include <cstdint>

namespace { bool distinct_alias{}, fail_next_malloc{}; }

extern "C" {
void resource_fixture_distinct_alias(bool value) { distinct_alias = value; }
void resource_fixture_fail_next_malloc() { fail_next_malloc = true; }
cudaError_t cudaSetDevice(int) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "host CUDA fixture"; }
cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
  if (fail_next_malloc) {
    fail_next_malloc = false;
    // External API failure: no allocation and no write to the output pointer.
    return static_cast<cudaError_t>(2);
  }
  *pointer = std::malloc(bytes); return *pointer ? cudaSuccess : static_cast<cudaError_t>(2);
}
cudaError_t cudaMallocManaged(void** pointer, std::size_t bytes, unsigned) {
  *pointer = std::malloc(bytes); return *pointer ? cudaSuccess : static_cast<cudaError_t>(2);
}
cudaError_t cudaFree(void* pointer) { std::free(pointer); return cudaSuccess; }
cudaError_t cudaHostRegister(void*, std::size_t, unsigned) { return cudaSuccess; }
cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
cudaError_t cudaHostGetDevicePointer(void** pointer, void* host, unsigned) {
  *pointer = distinct_alias
      ? reinterpret_cast<void*>(reinterpret_cast<std::uintptr_t>(host) + 0x100000000ULL) : host;
  return cudaSuccess;
}
cudaError_t cudaHostAlloc(void** pointer, std::size_t bytes, unsigned) {
  *pointer = std::malloc(bytes); return *pointer ? cudaSuccess : static_cast<cudaError_t>(2);
}
cudaError_t cudaFreeHost(void* pointer) { std::free(pointer); return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
CUresult cuMemAlloc(CUdeviceptr* pointer, std::size_t bytes) {
  *pointer = reinterpret_cast<CUdeviceptr>(std::malloc(bytes)); return *pointer ? CUDA_SUCCESS : static_cast<CUresult>(2);
}
CUresult cuMemFree(CUdeviceptr pointer) { std::free(reinterpret_cast<void*>(pointer)); return CUDA_SUCCESS; }
CUresult cuMemHostAlloc(void** pointer, std::size_t bytes, unsigned) {
  *pointer = std::malloc(bytes); return *pointer ? CUDA_SUCCESS : static_cast<CUresult>(2);
}
CUresult cuMemFreeHost(void* pointer) { std::free(pointer); return CUDA_SUCCESS; }
}

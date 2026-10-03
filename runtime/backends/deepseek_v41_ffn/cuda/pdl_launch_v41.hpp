// Host side of programmatic dependent launch (cuda/pdl_v41.cuh) for the
// V4.1 decode kernels whose first statement is MIRAGE_V41_PDL_ENTRY: launches
// with programmatic stream serialization, so such a kernel may be scheduled
// before the previous kernel in its stream completes (it waits at entry).
// MIRAGE_V41_PDL=0 makes every launch an ordinary one (A/B timing, fallback).
// Never use these for a kernel without the entry.
#pragma once

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <utility>

inline bool mirage_v41_pdl_enabled() noexcept {
  static const bool enabled = [] {
    const char* value = std::getenv("MIRAGE_V41_PDL");
    return !(value != nullptr && std::strcmp(value, "0") == 0);
  }();
  return enabled;
}

// Runtime API, typed arguments.
template <class... Params, class... Args>
cudaError_t mirage_v41_pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block,
                                  std::size_t shared_bytes, cudaStream_t stream,
                                  Args&&... args) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = mirage_v41_pdl_enabled() ? 1U : 0U;
  return cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...);
}

// Runtime API, argument pointers (as cudaLaunchKernel).
inline cudaError_t mirage_v41_pdl_launch_c(const void* kernel, dim3 grid, dim3 block,
                                           std::size_t shared_bytes, cudaStream_t stream,
                                           void** arguments) {
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = shared_bytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = mirage_v41_pdl_enabled() ? 1U : 0U;
  return cudaLaunchKernelExC(&config, kernel, arguments);
}

// Driver API (as cuLaunchKernel).
inline CUresult mirage_v41_pdl_launch_driver(CUfunction function, unsigned grid_x, unsigned grid_y,
                                             unsigned grid_z, unsigned block_x, unsigned block_y,
                                             unsigned block_z, unsigned shared_bytes,
                                             CUstream stream, void** parameters,
                                             void** extra) {
  CUlaunchAttribute attribute{};
  attribute.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
  attribute.value.programmaticStreamSerializationAllowed = 1;
  CUlaunchConfig config{};
  config.gridDimX = grid_x;
  config.gridDimY = grid_y;
  config.gridDimZ = grid_z;
  config.blockDimX = block_x;
  config.blockDimY = block_y;
  config.blockDimZ = block_z;
  config.sharedMemBytes = shared_bytes;
  config.hStream = stream;
  config.attrs = &attribute;
  config.numAttrs = mirage_v41_pdl_enabled() ? 1U : 0U;
  return cuLaunchKernelEx(&config, function, parameters, extra);
}

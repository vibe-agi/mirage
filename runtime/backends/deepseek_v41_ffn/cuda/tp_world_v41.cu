// World-generic element kernels of the rank-local V4.1 decode; contract in
// include/mirage/backends/deepseek_v41_ffn/tp_world_v41.h. Every rounding step
// is explicit PTX, so build flags cannot change a bit.
#include "mirage/backends/deepseek_v41_ffn/tp_world_v41.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float bf16_value(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
__device__ __forceinline__ unsigned short bf16_rn(float x) {
  unsigned short r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__global__ void plus_zero_kernel(unsigned short* __restrict__ x, long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    x[i] = bf16_rn(add_rn(bf16_value(x[i]), 0.0F));
}
__global__ void widen_kernel(const unsigned short* __restrict__ in, float* __restrict__ out,
                             long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    out[i] = bf16_value(in[i]);
}
__global__ void narrow_kernel(const float* __restrict__ in, unsigned short* __restrict__ out,
                              long long count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<long long>(gridDim.x) * blockDim.x)
    out[i] = bf16_rn(in[i]);
}

unsigned grid_of(long long count) {
  const long long blocks = (count + 255) / 256;
  return static_cast<unsigned>(blocks < 1024 ? blocks : 1024);
}

}  // namespace

extern "C" cudaError_t mirage_v41_bf16_plus_zero(void* x, long long count, cudaStream_t stream) {
  if (count < 0) return cudaErrorInvalidValue;
  if (count == 0) return cudaSuccess;
  if (x == nullptr) return cudaErrorInvalidValue;
  plus_zero_kernel<<<grid_of(count), 256, 0, stream>>>(static_cast<unsigned short*>(x), count);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v41_bf16_widen(const void* in, float* out, long long count,
                                             cudaStream_t stream) {
  if (count < 0) return cudaErrorInvalidValue;
  if (count == 0) return cudaSuccess;
  if (in == nullptr || out == nullptr) return cudaErrorInvalidValue;
  widen_kernel<<<grid_of(count), 256, 0, stream>>>(static_cast<const unsigned short*>(in), out,
                                                   count);
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_v41_fp32_narrow(const float* in, void* out, long long count,
                                              cudaStream_t stream) {
  if (count < 0) return cudaErrorInvalidValue;
  if (count == 0) return cudaSuccess;
  if (in == nullptr || out == nullptr) return cudaErrorInvalidValue;
  narrow_kernel<<<grid_of(count), 256, 0, stream>>>(in, static_cast<unsigned short*>(out), count);
  return cudaGetLastError();
}

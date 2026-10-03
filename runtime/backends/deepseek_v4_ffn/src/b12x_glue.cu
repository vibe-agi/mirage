#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

extern "C" __global__ void mirage_deepseek_v4_checked_routes(
    const std::int32_t* ids, const float* weights, std::int32_t* safe_ids,
    float* safe_weights, std::uint32_t* status) {
  // Six values: one lane avoids an extra inter-thread reduction/barrier. All
  // loads are issued up front (the checks are pure logic on the same values),
  // so the lane waits for one memory round trip instead of a dependent chain.
  if (threadIdx.x != 0) return;
  const bool clean = *status == 0;
  std::int32_t id[6];
  float weight[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    id[i] = ids[i];
    weight[i] = weights[i];
  }
  bool valid = clean;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    valid = valid && id[i] >= 0 && id[i] < 256 && isfinite(weight[i]);
    for (int j = 0; j < i; ++j) valid = valid && id[i] != id[j];
  }
  if (!valid) atomicOr(status, 1U);
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    safe_ids[i] = valid ? id[i] : i;
    safe_weights[i] = valid ? weight[i] : 0.0F;
  }
}

extern "C" cudaError_t mirage_deepseek_v4_launch_checked_routes(
    const void* ids, const void* weights, void* safe_ids,
    void* safe_weights, void* status, cudaStream_t stream) {
  mirage_deepseek_v4_checked_routes<<<1, 32, 0, stream>>>(
      static_cast<const std::int32_t*>(ids), static_cast<const float*>(weights),
      static_cast<std::int32_t*>(safe_ids), static_cast<float*>(safe_weights),
      static_cast<std::uint32_t*>(status));
  return cudaGetLastError();
}

extern "C" __global__ void mirage_deepseek_v4_owner_routes(
    const std::int32_t* global_ids, const float* weights, std::uint32_t owner,
    std::int32_t* local_ids, float* local_weights) {
  const auto slot = threadIdx.x;
  if (slot >= 6) return;
  const auto global = global_ids[slot];
  local_ids[slot] = global & 127;
  local_weights[slot] = global / 128 == static_cast<std::int32_t>(owner)
                            ? weights[slot]
                            : 0.0F;
}

extern "C" __global__ void mirage_deepseek_v4_bf16_to_fp32(
    const __nv_bfloat16* input, float* output) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < 4096) output[index] = __bfloat162float(input[index]);
}

extern "C" cudaError_t mirage_deepseek_v4_launch_owner_routes(
    const void* global_ids, const void* weights, std::uint32_t owner,
    void* local_ids, void* local_weights, cudaStream_t stream) {
  mirage_deepseek_v4_owner_routes<<<1, 32, 0, stream>>>(
      static_cast<const std::int32_t*>(global_ids),
      static_cast<const float*>(weights), owner,
      static_cast<std::int32_t*>(local_ids),
      static_cast<float*>(local_weights));
  return cudaGetLastError();
}

extern "C" cudaError_t mirage_deepseek_v4_launch_bf16_to_fp32(
    const void* input, void* output, cudaStream_t stream) {
  mirage_deepseek_v4_bf16_to_fp32<<<16, 256, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(input), static_cast<float*>(output));
  return cudaGetLastError();
}

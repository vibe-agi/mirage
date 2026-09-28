// SPDX-License-Identifier: Apache-2.0
// Mirage-owned scalar plumbing only. QK norm/RoPE arithmetic stays in the
// unchanged, hash-bound normal-reference AOT kernel loaded by the Plugin.
#include <cuda_runtime.h>
#include <cstdint>

// One CTA per actual valid row. The validated launch grid is T, not capacity.
extern "C" __global__ __launch_bounds__(512, 1) void qwen3_qk_prepare_v_rows(
    const std::uint16_t* qkv, std::uint16_t* value_output,
    std::uint64_t* positions, std::uint64_t position,
    const std::uint64_t* device_cursor) {
  const auto index = static_cast<unsigned>(threadIdx.x);
  const auto row = static_cast<unsigned>(blockIdx.x);
  if (index < 512) value_output[row * 512 + index] = qkv[row * 5120 + 4608 + index];
  // A cursor is admitted only for T1. Never update it here: every layer must
  // observe the same caller-validated position for this submission/replay.
  if (index == 0) positions[row] = (device_cursor ? *device_cursor : position) + row;
}

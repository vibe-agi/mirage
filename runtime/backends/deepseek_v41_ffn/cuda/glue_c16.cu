#include <cuda_bf16.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kRows = 16;
constexpr int kMhcElements = 4 * 5120;
constexpr int kMixes = 24;

static_assert(kMhcElements % (kWarpSize * kRows * 4) == 0);
static_assert(kMixes <= kWarpSize);
static_assert(16 + 16 == kWarpSize);

__device__ __forceinline__ float warp_sum_rn(float value) {
#pragma unroll
  for (int offset = 16; offset != 0; offset /= 2) {
    value = __fadd_rn(
        value, __shfl_down_sync(0xffffffffU, value, offset));
  }
  return value;
}

}  // namespace

extern "C" __global__ void deepseek_v41_c16_scale_mhc(
    const float* flat, float* mixes, int elements) {
  if (elements != kMhcElements || blockIdx.x >= kRows ||
      blockDim.x != kWarpSize || blockDim.y != kRows || blockDim.z != 1) {
    return;
  }
  flat += static_cast<int>(blockIdx.x) * elements;
  mixes += static_cast<int>(blockIdx.x) * kMixes;
  const int thread = static_cast<int>(threadIdx.y) * kWarpSize +
                     static_cast<int>(threadIdx.x);
  float sums[4]{};
  const auto* vectors = reinterpret_cast<const float4*>(flat);
  for (int index = thread; index < elements / 4;
       index += kWarpSize * kRows) {
    const float4 values = vectors[index];
    sums[0] = __fadd_rn(sums[0], __fmul_rn(values.x, values.x));
    sums[1] = __fadd_rn(sums[1], __fmul_rn(values.y, values.y));
    sums[2] = __fadd_rn(sums[2], __fmul_rn(values.z, values.z));
    sums[3] = __fadd_rn(sums[3], __fmul_rn(values.w, values.w));
  }
  float square_sum = __fadd_rn(
      __fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
  square_sum = warp_sum_rn(square_sum);

  __shared__ float row_sums[kRows];
  __shared__ float scale;
  if (threadIdx.x == 0) row_sums[threadIdx.y] = square_sum;
  for (int offset = kRows / 2; offset != 0; offset /= 2) {
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y < offset) {
      square_sum = __fadd_rn(square_sum, row_sums[threadIdx.y + offset]);
      row_sums[threadIdx.y] = square_sum;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    scale = rsqrtf(__fadd_rn(
        __fmul_rn(square_sum, 0x1.99999ap-15F), 1e-20F));
  }
  __syncthreads();
  if (threadIdx.y == 0 && threadIdx.x < kMixes) {
    mixes[threadIdx.x] = __fmul_rn(mixes[threadIdx.x], scale);
  }
}

extern "C" __global__ void deepseek_v41_c16_rmsnorm(
    const __nv_bfloat16* input, const __nv_bfloat16* weight,
    __nv_bfloat16* output, int elements) {
  const int rows = static_cast<int>(blockDim.y);
  const bool rows_match =
      (elements == 128 && rows == 8) ||
      ((elements == 5120 || elements == 1280 || elements == 512) &&
       rows == kRows);
  if (!rows_match || blockDim.x != kWarpSize || blockDim.z != 1 ||
      blockIdx.x >= kRows / rows) {
    return;
  }
  const int row = static_cast<int>(blockIdx.x) * rows +
                  static_cast<int>(threadIdx.y);
  input += row * elements;
  output += row * elements;

  float sums[4]{};
  for (int vector = static_cast<int>(threadIdx.x); vector < elements / 4;
       vector += kWarpSize) {
    const int base = vector * 4;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const float value = __bfloat162float(input[base + lane]);
      sums[lane] = __fadd_rn(sums[lane], __fmul_rn(value, value));
    }
  }
  float square_sum = __fadd_rn(
      __fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
  square_sum = warp_sum_rn(square_sum);

  __shared__ float scales[kRows];
  if (threadIdx.x == 0) {
    const float inverse_elements =
        elements == 5120 ? 0x1.99999ap-13F
        : elements == 1280 ? 0x1.99999ap-11F
        : elements == 512  ? 0x1p-9F
                           : 0x1p-7F;
    scales[threadIdx.y] = rsqrtf(__fadd_rn(
        __fmul_rn(square_sum, inverse_elements), 1e-20F));
  }
  __syncthreads();
  for (int index = static_cast<int>(threadIdx.x); index < elements;
       index += kWarpSize) {
    const float normalized = __fmul_rn(
        __bfloat162float(input[index]), scales[threadIdx.y]);
    output[index] = __float2bfloat16_rn(__fmul_rn(
        __bfloat162float(weight[index]), normalized));
  }
}

extern "C" __global__ void deepseek_v41_c16_causal_topk(
    int query_start, int window_count, int compressed_count, int ratio,
    int* output) {
  const bool aligned =
      query_start >= 0 && query_start <= 512 - kRows &&
      query_start % kRows == 0 &&
      window_count == (query_start < 127 ? query_start : 127) + kRows;
  const int end = query_start + kRows;
  const bool valid =
      aligned && ((compressed_count == 0 && ratio == 0) ||
                  (compressed_count == end / 2 && ratio == 2) ||
                  (compressed_count == end && ratio == 1));
  const int query = query_start + static_cast<int>(blockIdx.x);
  const int window_indices = window_count < 128 ? window_count : 128;
  const int width = window_indices + compressed_count;
  if (!valid || blockIdx.x >= kRows ||
      blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1) {
    return;
  }
  const int history_start = query_start > 127 ? query_start - 127 : 0;
  const int first_visible = query > 127 ? query - 127 : 0;
  for (int index = static_cast<int>(threadIdx.x); index < width; index += 256) {
    int value = -1;
    if (index < window_indices) {
      const int position = first_visible + index;
      if (position <= query) value = position - history_start;
    } else {
      const int compressed = index - window_indices;
      const int visible = ratio == 1 ? query + 1 : (query + 1) / 2;
      if (compressed < visible) value = window_count + compressed;
    }
    output[(query - query_start) * width + index] = value;
  }
}

extern "C" __global__ void deepseek_v41_c16_candidate_mask(
    int query_start, int ratio, int state_rows, unsigned char* output) {
  const int query = query_start + static_cast<int>(blockIdx.y);
  const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (query_start < 0 || query_start > 512 - kRows || query_start % kRows != 0 ||
      (ratio != 1 && ratio != 2) ||
      blockIdx.y >= kRows || index >= state_rows) return;
  const int visible = ratio == 1 ? query + 1
                      : ratio == 2 ? (query + 1) / 2
                                   : 0;
  // The admitted profile keeps all reachable 8-position candidate blocks,
  // including the partly filled newest block; later score masking is causal.
  const int block_end = ((visible + 7) / 8) * 8;
  const int stored = (query_start + kRows) / ratio;
  output[static_cast<long long>(query - query_start) * state_rows + index] =
      static_cast<unsigned char>(index < block_end && index < stored);
}

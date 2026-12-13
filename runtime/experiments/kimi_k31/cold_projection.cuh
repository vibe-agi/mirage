#pragma once
#include "batch.cuh"

namespace mirage::k31 {
namespace {
// Scratch for one bulk operation. Copies of this cursor share storage; later
// projections may reuse temporary tiles on the same CUDA stream.
struct Workspace {
  unsigned char* p;
  size_t bytes;
  template <class T = float> T* take(size_t n) {
    size_t used = (sizeof(T) * n + 255) & ~size_t(255);
    if (used > bytes)
      throw std::runtime_error("insufficient prefill workspace");
    T* result = reinterpret_cast<T*>(p);
    p += used;
    bytes -= used;
    return result;
  }
};
template <class W, class V> __global__ void interleave4(const W* in, V* out, int k, int ld) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < k) {
    const W* p = in + blockIdx.y * ld * 4 + j;
    out[blockIdx.y * k + j] = V{p[0], p[ld], p[ld * 2], p[ld * 3]};
  }
}

// A warp evaluates 4 outputs for 16 tokens. Each lane sees exactly the
// same K positions in the same order as gemv(), followed by the same sum.
__global__ void interleave_bf(const BF* x, ushort4* y, int k) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < k) {
    const BF* p = x + blockIdx.y * 4 * k + j;
    y[blockIdx.y * k + j] = make_ushort4(__bfloat16_as_ushort(p[0]), __bfloat16_as_ushort(p[k]),
                                         __bfloat16_as_ushort(p[2 * k]), __bfloat16_as_ushort(p[3 * k]));
  }
}
__device__ __forceinline__ float unpack(signed char v) { return float(v); }
__device__ __forceinline__ float unpack(unsigned short v) { return float(__ushort_as_bfloat16(v)); }
template <class Out>
__global__ void tiled_q8(const char4* __restrict__ matrix, const __half* __restrict__ scale,
                         const float4* __restrict__ input, Out* __restrict__ out, int cols, int ld) {
  int lane = threadIdx.x % 32;
  int r = (blockIdx.x * 2 + threadIdx.x / 32 % 2) * 4;
  int b = (blockIdx.y * 2 + threadIdx.x / 64) * 16;
  float acc[4][16] = {};
#pragma unroll 4
  for (int j = lane; j < cols; j += 32) {
    float4 v[4];
#pragma unroll
    for (int z = 0; z < 4; z++)
      v[z] = input[(b / 4 + z) * cols + j];
    char4 p = matrix[(r / 4) * cols + j];
    float w[4] = {float(p.x), float(p.y), float(p.z), float(p.w)};
#pragma unroll
    for (int z = 0; z < 4; z++) {
#pragma unroll
      for (int t = 0; t < 4; t++) {
        acc[t][z * 4] = fmaf(w[t], v[z].x, acc[t][z * 4]);
        acc[t][z * 4 + 1] = fmaf(w[t], v[z].y, acc[t][z * 4 + 1]);
        acc[t][z * 4 + 2] = fmaf(w[t], v[z].z, acc[t][z * 4 + 2]);
        acc[t][z * 4 + 3] = fmaf(w[t], v[z].w, acc[t][z * 4 + 3]);
      }
    }
  }
#pragma unroll
  for (int a = 0; a < 4; a++) {
#pragma unroll
    for (int z = 0; z < 16; z++) {
      float h = reduce(acc[a][z]);
      if (!lane)
        out[(b + z) * ld + r + a] = Out(h * float(scale[r + a]));
    }
  }
}

template <class Out>
__global__ void tiled_bf(const ushort4* __restrict__ matrix, const float4* __restrict__ input,
                         Out* __restrict__ out, int cols, int ld) {
  int lane = threadIdx.x % 32;
  int r = (blockIdx.x * 2 + threadIdx.x / 32 % 2) * 4;
  int b = (blockIdx.y * 2 + threadIdx.x / 64) * 16;
  float acc[4][16] = {};
#pragma unroll 4
  for (int j = lane; j < cols; j += 32) {
    float4 v[4];
#pragma unroll
    for (int z = 0; z < 4; z++)
      v[z] = input[(b / 4 + z) * cols + j];
    ushort4 p = matrix[(r / 4) * cols + j];
    float w[4] = {unpack(p.x), unpack(p.y), unpack(p.z), unpack(p.w)};
#pragma unroll
    for (int z = 0; z < 4; z++) {
#pragma unroll
      for (int t = 0; t < 4; t++) {
        acc[t][z * 4] = fmaf(w[t], v[z].x, acc[t][z * 4]);
        acc[t][z * 4 + 1] = fmaf(w[t], v[z].y, acc[t][z * 4 + 1]);
        acc[t][z * 4 + 2] = fmaf(w[t], v[z].z, acc[t][z * 4 + 2]);
        acc[t][z * 4 + 3] = fmaf(w[t], v[z].w, acc[t][z * 4 + 3]);
      }
    }
  }
#pragma unroll
  for (int a = 0; a < 4; a++) {
#pragma unroll
    for (int z = 0; z < 16; z++) {
      float h = reduce(acc[a][z]);
      if (!lane)
        out[(b + z) * ld + r + a] = Out(h);
    }
  }
}

__global__ void tiled_q6(Six op, const float* __restrict__ input, float* __restrict__ y, bool add) {
  int lane = threadIdx.x % 32, r = (blockIdx.x * 2 + threadIdx.x / 32 % 2) * 4,
      b = (blockIdx.y * 2 + threadIdx.x / 64) * 16;
  float acc[4][16] = {};
  for (int j = lane * 4; j < op.cols; j += 128) {
    float w[4][4];
#pragma unroll
    for (int a = 0; a < 4; a++) {
      int idx = (r + a) * op.cols + j;
      float scale = float(op.scale[idx / 64]), bias = float(op.bias[idx / 64]);
      const auto* p = op.words + (idx / 4) * 3;
      unsigned bits = p[0] | p[1] << 8 | p[2] << 16;
#pragma unroll
      for (int u = 0; u < 4; u++)
        w[a][u] = fmaf(float((bits >> (6 * u)) & 63), scale, bias);
    }
#pragma unroll
    for (int t = 0; t < 16; t++) {
      float4 v = *reinterpret_cast<const float4*>(input + (b + t) * op.cols + j);
#pragma unroll
      for (int a = 0; a < 4; a++) {
        acc[a][t] = fmaf(w[a][0], v.x, acc[a][t]);
        acc[a][t] = fmaf(w[a][1], v.y, acc[a][t]);
        acc[a][t] = fmaf(w[a][2], v.z, acc[a][t]);
        acc[a][t] = fmaf(w[a][3], v.w, acc[a][t]);
      }
    }
  }
#pragma unroll
  for (int a = 0; a < 4; a++) {
#pragma unroll
    for (int z = 0; z < 16; z++) {
      float v = reduce(acc[a][z]);
      int idx = (b + z) * op.rows + r + a;
      if (!lane)
        y[idx] = add ? y[idx] + v : v;
    }
  }
}
struct Projection {
  int n;
  Workspace tmp;
  template <class T> void operator()(const Linear& op, const float* x, T* y, int ld = 0) const {
    auto ar = tmp;
    auto* packed = ar.take<float4>(size_t(n) * op.cols / 4);
    interleave4<<<dim3((op.cols + 255) / 256, n / 4), 256>>>(x, packed, op.cols, op.cols);
    if (!ld)
      ld = op.rows;
    dim3 grid(op.rows / 8, n / 32);
    if (op.w) {
      auto* trans = ar.take<char4>(size_t(op.rows) * op.cols / 4);
      interleave4<<<dim3((op.cols + 255) / 256, op.rows / 4), 256>>>(op.w, trans, op.cols, op.cols);
      tiled_q8<<<grid, 128>>>(trans, op.sc, packed, y, op.cols, ld);
    } else {
      int chunk = std::min(op.rows, 4096);
      auto* trans = ar.take<ushort4>(size_t(chunk) * op.cols / 4);
      for (int i = 0; i < op.rows; i += chunk) {
        int tile = std::min(op.rows - i, chunk);
        interleave_bf<<<dim3((op.cols + 255) / 256, tile / 4), 256>>>(op.bf + i * op.cols, trans, op.cols);
        tiled_bf<<<dim3(tile / 8, n / 32), 128>>>(trans, packed, y + i, op.cols, ld);
      }
    }
  }
  void operator()(const Six& op, const float* x, float* y, bool add = false) const {
    tiled_q6<<<dim3(op.rows / 8, n / 32), 128>>>(op, x, y, add);
  }
};
} // namespace
} // namespace mirage::k31

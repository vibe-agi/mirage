#pragma once
#include "dflash.cuh"
#include "grouped.cuh"

namespace mirage::k31 {
namespace {
// Read each weight once for several rows while preserving the scalar
// kernel's ordered FP32 FMAs and warp reduction for every output.
constexpr int small_batch = 4, large_batch = 32;
template <class T, int N> struct RowPtr {
  T* p[N];
};

template <int R, class T, class U, int N>
__global__ void batched_gemv(const T* matrix, const __half* scale, RowPtr<float, N> x, RowPtr<U, N> y,
                             int cols) {
  int base = (blockIdx.x * warps + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
  float acc[R][N] = {};
#pragma unroll 2
  for (int j = lane; j < cols; j += 32) {
    float w[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      if constexpr (std::is_same_v<T, char4>) {
        auto p = matrix[size_t(base + r) * (cols / 4) + (j / 128) * 32 + lane];
        w[r] = float((j & 64) ? ((j & 32) ? p.w : p.z) : ((j & 32) ? p.y : p.x));
      } else
        w[r] = float(matrix[size_t(base + r) * cols + j]);
    }
#pragma unroll
    for (int b = 0; b < N; b++) {
      float a = x.p[b][j];
#pragma unroll
      for (int r = 0; r < R; r++)
        acc[r][b] = fmaf(a, w[r], acc[r][b]);
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = base + r;
#pragma unroll
    for (int b = 0; b < N; b++) {
      float sum = reduce(acc[r][b]);
      if (!lane)
        y.p[b][row] = U(scale ? sum * float(scale[row]) : sum);
    }
  }
}

template <int batch>
__global__ void batched_six(Six op, RowPtr<float, batch> x, RowPtr<float, batch> y, bool add) {
  int lane = threadIdx.x % 32, row = blockIdx.x * warps + threadIdx.x / 32;
  float acc[batch] = {};
  for (int j = lane * 4; j < op.cols; j += 128) {
    int idx = row * op.cols + j;
    float scale = float(op.scale[idx / 64]), bias = float(op.bias[idx / 64]);
    const uint8_t* p = op.words + (idx / 4) * 3;
    unsigned bits = p[0] | p[1] << 8 | p[2] << 16;
#pragma unroll
    for (int b = 0; b < batch; b++) {
      float4 v = *reinterpret_cast<const float4*>(x.p[b] + j);
      acc[b] = fmaf(fmaf(float(bits & 63), scale, bias), v.x, acc[b]);
      acc[b] = fmaf(fmaf(float((bits >> 6) & 63), scale, bias), v.y, acc[b]);
      acc[b] = fmaf(fmaf(float((bits >> 12) & 63), scale, bias), v.z, acc[b]);
      acc[b] = fmaf(fmaf(float(bits >> 18), scale, bias), v.w, acc[b]);
    }
  }
#pragma unroll
  for (int b = 0; b < batch; b++) {
    float sum = reduce(acc[b]);
    if (!lane)
      y.p[b][row] = add ? y.p[b][row] + sum : sum;
  }
}

template <int batch> struct Batch {
  std::vector<Scratch> w;
  float *frames, *features;
  Grouped<batch> grouped;
  explicit Batch(Arena& ar)
      : frames(ar.alloc(batch * frame_size(layers))), features(ar.alloc(batch * tap_width)), grouped(ar) {
    w.reserve(batch);
    for (int i = 0; i < batch; i++)
      w.emplace_back(ar);
    checked(cudaMemcpy(grouped.device, w.data(), batch * sizeof(Scratch), cudaMemcpyHostToDevice));
  }
  float* frame(int row) const { return frames + row * frame_size(layers); }
  float* taps(int row) const { return features + row * tap_width; }
  // The long path shares expert selection across 32 tokens. Keep projection
  // tiles at 16 prompts x 4 output rows so the dot products fit in registers.
  static constexpr int tile = batch <= 16 ? batch : 16;
  static_assert(batch % tile == 0);
  template <class U>
  void project(const Linear& op, float* Scratch::* input, U* Scratch::* output, int off = 0) {
    if constexpr (batch == 1) {
      op(w[0].*input, w[0].*output + off);
    } else {
      constexpr int rows = batch < 16 ? 1 : 4;
      const bool narrow = op.rows % (warps * rows);
      for (int first = 0; first < batch; first += tile) {
        RowPtr<float, tile> x;
        RowPtr<U, tile> y;
        for (int b = 0; b < tile; b++) {
          x.p[b] = w[first + b].*input;
          y.p[b] = w[first + b].*output + off;
        }
        if (narrow) {
          if (!op.bf)
            throw std::logic_error("unaligned batched projection");
          batched_gemv<1><<<op.rows / warps, threads>>>(op.bf, nullptr, x, y, op.cols);
        } else if (op.words)
          batched_gemv<rows><<<op.rows / (warps * rows), threads>>>(op.words, op.sc, x, y, op.cols);
        else if (op.w)
          batched_gemv<rows><<<op.rows / (warps * rows), threads>>>(op.w, op.sc, x, y, op.cols);
        else
          batched_gemv<rows><<<op.rows / (warps * rows), threads>>>(op.bf, nullptr, x, y, op.cols);
      }
    }
  }
  void project(const Six& op, float* Scratch::* input, float* Scratch::* output, bool add = false) {
    if constexpr (batch == 1) {
      op(w[0].*input, w[0].*output, add);
    } else {
      for (int first = 0; first < batch; first += tile) {
        RowPtr<float, tile> x, y;
        for (int b = 0; b < tile; b++) {
          x.p[b] = w[first + b].*input;
          y.p[b] = w[first + b].*output;
        }
        batched_six<<<op.rows / warps, threads>>>(op, x, y, add);
      }
    }
  }
  void linear_attn(const Kda& a) {
    project(a.q, &Scratch::input, &Scratch::raw);
    project(a.k, &Scratch::input, &Scratch::raw, wide);
    project(a.v, &Scratch::input, &Scratch::raw, 2 * wide);
    project(a.b, &Scratch::input, &Scratch::beta);
    project(a.fa, &Scratch::input, &Scratch::a);
    project(a.fb, &Scratch::a, &Scratch::f);
    project(a.g, &Scratch::input, &Scratch::gate);
    for (auto& row : w)
      a.advance(row);
    project(a.o, &Scratch::a, &Scratch::out);
  }
  void sparse_attn(const Dsa& a, SparseScratch& sp, int pos) {
    if (pos < 0 || pos + batch > a.capacity)
      throw std::out_of_range("batched context exhausted");
    project(a.qa, &Scratch::input, &Scratch::a);
    for (auto& row : w)
      rms<<<1, threads>>>(row.a, a.qn, row.a, qrank);
    project(a.qb, &Scratch::a, &Scratch::b);
    project(a.kva, &Scratch::input, &Scratch::c);
    project(a.g, &Scratch::input, &Scratch::g);
    for (int b = 0; b < batch; ++b)
      a.advance(w[b], sp, w[b].input, pos + b);
    project(a.o, &Scratch::d, &Scratch::out);
  }
  void step(const Block& l, Work& work, int pos, bool capture) {
    int j = taps_before(l.layer);
    for (int b = 0; b < batch; b++)
      l.before_attn.run(frame(b), blocks(l.layer) + 1, w[b],
                        capture && j < taps_before(l.layer + 1) ? taps(b) + j * hidden : nullptr);
    if (l.kda)
      linear_attn(*l.kda);
    else
      sparse_attn(*l.dsa, work.sp, pos);
    int count = blocks(l.layer + 1);
    for (int b = 0; b < batch; b++) {
      residual_add<<<hidden / threads, threads>>>(frame(b) + count * hidden, w[b].out, l.layer % 12 == 0);
      l.before_mlp.run(frame(b), count + 1, w[b]);
    }
    if (l.moe) {
      project(l.moe->router, &Scratch::input, &Scratch::b);
      project(l.moe->compress, &Scratch::input, &Scratch::a);
      if constexpr (batch == small_batch) {
        for (auto& row : w)
          l.moe->run_experts(row, work.book, work.routes, work.live, work.invalid);
      } else
        grouped.run(*l.moe, work, w.data());
      project(l.moe->expand, &Scratch::a, &Scratch::out);
      project(l.moe->gate, &Scratch::input, &Scratch::a);
      project(l.moe->up, &Scratch::input, &Scratch::b);
      for (auto& row : w)
        shared_activation<<<shared / threads, threads>>>(row.a, row.b);
      if (l.moe->down)
        project(*l.moe->down, &Scratch::a, &Scratch::out, true);
      else {
        project(l.moe->down_full, &Scratch::a, &Scratch::b);
        for (auto& row : w)
          residual_add<<<hidden / threads, threads>>>(row.out, row.b, false);
      }
    } else {
      project(l.dense->gate, &Scratch::input, &Scratch::a);
      project(l.dense->up, &Scratch::input, &Scratch::b);
      for (auto& row : w)
        shared_activation<<<dense_width / threads, threads>>>(row.a, row.b);
      project(l.dense->down, &Scratch::a, &Scratch::out);
    }
    for (int b = 0; b < batch; b++)
      residual_add<<<hidden / threads, threads>>>(frame(b) + count * hidden, w[b].out, false);
  }
};
} // namespace
} // namespace mirage::k31

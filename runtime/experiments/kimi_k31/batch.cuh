#pragma once
#include "dflash.cuh"

namespace mirage::k31 {
namespace {
// Reading a matrix once for four rows amortizes UMA traffic without
// changing the scalar kernel's lane order, accumulator or reduction.
constexpr int batch = 4;
template <class T> struct RowPtr {
  T* p[batch];
};
template <class T, class U>
__global__ void batched_gemv(const T* matrix, const __half* scale, RowPtr<float> x, RowPtr<U> y, int cols) {
  int row = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  const T* w = matrix + size_t(row) * cols;
  float acc[batch] = {};
#pragma unroll 4
  for (int j = lane; j < cols; j += 32) {
    float weight = float(w[j]);
#pragma unroll
    for (int b = 0; b < batch; b++)
      acc[b] = fmaf(weight, x.p[b][j], acc[b]);
  }
#pragma unroll
  for (int b = 0; b < batch; b++) {
    float sum = reduce(acc[b]);
    if (lane == 0)
      y.p[b][row] = U(scale ? sum * float(scale[row]) : sum);
  }
}

struct Batch {
  Scratch w[batch];
  float *frames, *features;
  explicit Batch(Arena& ar)
      : w{Scratch(ar), Scratch(ar), Scratch(ar), Scratch(ar)}, frames(ar.alloc(batch * frame_size(layers))),
        features(ar.alloc(batch * tap_width)) {}
  float* frame(int row) const { return frames + row * frame_size(layers); }
  float* taps(int row) const { return features + row * tap_width; }
  template <class U>
  void project(const Linear& op, float* Scratch::* input, U* Scratch::* output, int off = 0) {
    RowPtr<float> x;
    RowPtr<U> y;
    for (int b = 0; b < batch; b++) {
      x.p[b] = w[b].*input;
      y.p[b] = w[b].*output + off;
    }
    if (op.w)
      batched_gemv<<<op.rows / warps, threads>>>(op.w, op.sc, x, y, op.cols);
    else
      batched_gemv<<<op.rows / warps, threads>>>(op.bf, nullptr, x, y, op.cols);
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
      for (auto& row : w)
        l.moe->run_experts(row, work.book, work.routes, work.live);
      project(l.moe->expand, &Scratch::a, &Scratch::out);
      for (auto& row : w)
        l.moe->shared_branch(row, row.input, row.out);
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

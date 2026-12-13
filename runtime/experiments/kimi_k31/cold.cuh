#pragma once
#include "cold_moe.cuh"
#include "cold_attention.cuh"

namespace mirage::k31 {
namespace {
// The ordered reduction within each row is identical to Residual::run.
__global__ void cold_scores(const float* frames, int ld, const BF* proj, const BF* norm, float* scores) {
  const float* v = frames + blockIdx.y * ld + blockIdx.x * hidden;
  float ss = 0, dot = 0;
  for (int i = threadIdx.x; i < hidden; i += threads) {
    ss = fmaf(v[i], v[i], ss);
    dot = fmaf(v[i], float(proj[i]) * float(norm[i]), dot);
  }
  float inv = rsqrtf(block_sum(ss) / hidden + epsilon);
  float score = block_sum(dot) * inv;
  if (!threadIdx.x)
    scores[blockIdx.y * gridDim.x + blockIdx.x] = score;
}
__global__ void cold_mix(const float* frames, int ld, const float* scores, int count, float* x, float* tap) {
  const auto* v = frames + blockIdx.y * ld;
  const auto* s = scores + blockIdx.y * count;
  int i = blockIdx.x * threads + threadIdx.x;
  float value = v[i];
  if (count > 1) {
    float mx = s[0], den = 0, sum = 0;
    for (int j = 1; j < count; j++)
      mx = fmaxf(mx, s[j]);
    for (int j = 0; j < count; j++) {
      float p = expf(s[j] - mx);
      sum = fmaf(p, v[j * hidden + i], sum);
      den += p;
    }
    value = sum / den;
  }
  if (tap)
    tap[blockIdx.y * tap_width + i] = value;
  x[blockIdx.y * hidden + i] = value;
}
__global__ void cold_add(float* frames, int ld, const float* x, bool fresh) {
  int c = blockIdx.x * threads + threadIdx.x, i = blockIdx.y * ld + c;
  float v = x[blockIdx.y * hidden + c];
  frames[i] = fresh ? v : frames[i] + v;
}

struct ColdBlock {
  int n, ld;
  float *frames, *features, *x, *y, *scores;
  Workspace scratch;
  ColdBlock(Workspace ar, int rows, int final_layer, bool draft) : n(rows), ld(frame_size(final_layer)) {
    frames = ar.take(size_t(n) * ld);
    features = draft ? ar.take(size_t(n) * tap_width) : nullptr;
    x = ar.take(n * hidden);
    y = ar.take(n * hidden);
    scores = ar.take(n * (blocks(layers) + 1));
    scratch = ar;
  }
  void residual(const Residual& r, int count, float* tap) {
    if (count > 1)
      cold_scores<<<dim3(count, n), threads>>>(frames, ld, r.proj, r.norm, scores);
    cold_mix<<<dim3(hidden / threads, n), threads>>>(frames, ld, scores, count, x, tap);
    cold_norm<<<n, threads>>>(x, r.gamma, hidden, hidden);
  }
  void step(const Block& layer, Work& work, int pos, int valid) {
    int l = layer.layer, t = taps_before(l);
    residual(layer.before_attn, blocks(l) + 1,
             features && t < taps_before(l + 1) ? features + t * hidden : nullptr);
    if (layer.kda)
      ColdAttention{n, scratch}.recurrent(*layer.kda, x, y, valid);
    else
      ColdAttention{n, scratch}.sparse(*layer.dsa, work.sp, x, y, pos);
    int count = blocks(l + 1);
    auto* bank = frames + count * hidden;
    cold_add<<<dim3(hidden / threads, n), threads>>>(bank, ld, y, l % 12 == 0);
    residual(layer.before_mlp, count + 1, nullptr);
    if (layer.moe)
      ColdMoe{n, scratch}.run(*layer.moe, work.book, x, y, work.invalid);
    else {
      auto mem = scratch;
      auto* g = mem.take(n * dense_width);
      auto* u = mem.take(n * dense_width);
      ColdProjection mm{n, mem};
      mm(layer.dense->gate, x, g);
      mm(layer.dense->up, x, u);
      shared_activation<<<n * dense_width / threads, threads>>>(g, u);
      mm(layer.dense->down, g, y);
    }
    cold_add<<<dim3(hidden / threads, n), threads>>>(bank, ld, y, false);
    checked(cudaGetLastError());
  }
};
} // namespace
} // namespace mirage::k31

#pragma once
#include "block.cuh"
#include <cublas_v2.h>
#include <array>
#include <numeric>

namespace mirage::k31 {
namespace {
constexpr int tap_layers[] = {8, 24, 52, 68, 84, 92}; // input of the next attention, before RMS
constexpr int taps_before(int end) {
  int n = 0;
  for (int i : tap_layers)
    n += i < end;
  return n;
}
constexpr int tap_width = taps_before(layers) * hidden, draft_len = 5, drafts = 5;
constexpr int draft_window = 1024, group = 16, coefs = 4 * hidden / group, ff_d = 14336;
constexpr int select_rank = 256, candidates = 32, mask_id = 163824;
constexpr int drows = draft_len * hidden, qwidth = heads * (dim + rope);

__global__ void draft_norm(float* x, const BF* weight, int cols, int stride) {
  float* p = x + blockIdx.x * stride;
  float sum = 0;
  for (int i = threadIdx.x; i < cols; i += threads)
    sum = fmaf(p[i], p[i], sum);
  float scale = rsqrtf(block_sum(sum) / cols + epsilon);
  for (int i = threadIdx.x; i < cols; i += threads)
    p[i] = p[i] * scale * float(weight[i]);
}
__global__ void draft_conv(const float* x, const float* delta, const BF* base, float* y, int side) {
  int i = blockIdx.x * threads + threadIdx.x, row = i / hidden, c = i % hidden;
  float acc = 0;
  for (int tap = 0; tap <= min(1, row); ++tap) {
    int index = side * 2 + tap;
    float coeff = float(base[index * hidden + c]) + delta[row * coefs + index * (hidden / group) + c / group];
    acc = fmaf(coeff, x[i - tap * hidden], acc);
  }
  y[i] = side ? y[i] + acc : acc;
}
__global__ void draft_silu(float* gate, const float* up) {
  int i = blockIdx.x * threads + threadIdx.x;
  float x = gate[i];
  gate[i] = x / (1.f + expf(-x)) * up[i];
}
// Interleaved YaRN on the last 64 dimensions only. Both mscale factors
// are 1, so the amplitude ratio is one and the attention scale is adjusted.
__global__ void draft_rope(float* x, int pos, int stride) {
  int j = threadIdx.x;
  // Compute the phase in double to retain low bits near position 2^20.
  constexpr double theta = 50000., factor = 32.;
  const double fast = floor(32. * log(32768. / (2. * 3.141592653589793 * 32.)) / log(theta));
  const double slow = ceil(32. * log(32768. / (2. * 3.141592653589793)) / log(theta));
  const double mix = fmin(1., fmax(0., (j - fast) / (slow - fast)));
  const double angle = (pos + blockIdx.x) * pow(theta, -j / 32.) * (1. - mix + mix / factor);
  double ds, dc;
  sincos(angle, &ds, &dc);
  float s = float(ds), c = float(dc);
  auto* p = x + (blockIdx.x * gridDim.y + blockIdx.y) * stride + stride - rope + 2 * j;
  float u = p[0], v = p[1];
  p[0] = u * c - v * s;
  p[1] = u * s + v * c;
}
__global__ void draft_absorb(const float* q, const BF* w, float* y) {
  int c = blockIdx.x * threads + threadIdx.x, h = blockIdx.y;
  float acc = 0;
  for (int j = 0; j < dim; ++j)
    acc = fmaf(q[h * (dim + rope) + j], float(w[((h % heads) * 2 * dim + j) * cdim + c]), acc);
  y[h * cdim + c] = acc;
}
__global__ void draft_scores(const float* q, const float* latent_q, const BF* ring, const BF* block, int pos,
                             int n, float* scores) {
  int j = blockIdx.x * warps + threadIdx.x / 32, h = blockIdx.y, lane = threadIdx.x % 32;
  if (j >= n)
    return;
  // The pinned draft has is_causal=true, including the four mask positions.
  int offset = j - (n - draft_len), relative = h / heads - offset;
  const BF* row = offset < 0 ? ring + ((pos + offset) % draft_window) * kv_width : block + offset * kv_width;
  float dot = 0;
  for (int k = lane; k < cdim; k += 32)
    dot = fmaf(float(row[k]), latent_q[h * cdim + k], dot);
  for (int k = lane; k < rope; k += 32)
    dot = fmaf(float(row[cdim + k]), q[h * (dim + rope) + dim + k], dot);
  dot = reduce(dot);
  float m = 1.f + .1f * logf(32.f);
  if (!lane)
    scores[h * window + j] =
        (relative < 0 || relative >= draft_window) ? -INFINITY : dot * (m * m * rsqrtf(float(dim + rope)));
}
__global__ void draft_accum(const float* probs, const BF* ring, const BF* block, int pos, int n,
                            float* vals) {
  int c = blockIdx.x * threads + threadIdx.x, h = blockIdx.y;
  float acc = 0;
  for (int j = 0; j < n; ++j) {
    int offset = j - (n - draft_len);
    const BF* row =
        offset < 0 ? ring + ((pos + offset) % draft_window) * kv_width : block + offset * kv_width;
    acc = fmaf(probs[h * window + j], float(row[c]), acc);
  }
  vals[h * cdim + c] = acc;
}
__global__ void draft_expand(const float* vals, const BF* w, float* out) {
  int i = blockIdx.x * warps + threadIdx.x / 32, h = i / dim, lane = threadIdx.x % 32;
  int r = (h % heads) * 2 * dim + dim + i % dim;
  float dot = 0;
  for (int j = lane; j < cdim; j += 32)
    dot = fmaf(vals[h * cdim + j], float(w[r * cdim + j]), dot);
  dot = reduce(dot);
  if (!lane)
    out[i] = dot;
}
__global__ void draft_select(float* logits, const int* ids, const float* projected, const BF* pred,
                             const BF* succ, int anchor, int* result) {
  __shared__ int prev;
  if (!threadIdx.x)
    prev = anchor;
  __syncthreads();
  for (int i = 0; i < draft_len - 1; i++) {
    __shared__ float scores[candidates];
    int c = threadIdx.x / 32, lane = threadIdx.x % 32, id = ids[i * candidates + c];
    float s = 0;
    for (int j = lane; j < select_rank; j += 32)
      s = fmaf(float(pred[prev * select_rank + j]) * projected[i * select_rank + j],
               float(succ[id * select_rank + j]), s);
    s = reduce(s);
    if (!lane)
      scores[c] = logits[i * vocab + id] + s;
    __syncthreads();
    if (!threadIdx.x) {
      int best = 0;
      for (int j = 1; j < candidates; j++)
        if (scores[j] > scores[best])
          best = j;
      result[i] = prev = ids[i * candidates + best];
    }
    __syncthreads();
  }
}

struct Draft {
  static constexpr size_t ring_size = drafts * draft_window * kv_width;
  static constexpr int rows = draft_len;
  struct Mat {
    const BF* w;
    int m, k;
    Mat(const Shard& f, std::string key, int rows, int cols)
        : w(f.get<BF>(key + ".weight", {rows, cols})), m(rows), k(cols) {}
  };
  struct Conv {
    Mat proj;
    const BF* base;
    Conv(const Shard& f, const std::string& name)
        : proj(f, name + ".kernel_projection", coefs, hidden),
          base(f.get<BF>(name + ".base_kernel", {2, 2, hidden})) {}
  };
  struct Layer {
    Conv att, mlp;
    Mat qa, qb, kva, kvb, o, gate, up, down;
    const BF *in, *post, *qn, *kvn;
    Layer(const Shard& f, const std::string& name)
        : att(f, name + "attention_conv"), mlp(f, name + "mlp_conv"),
          qa(f, name + "self_attn.q_a_proj", qrank, hidden),
          qb(f, name + "self_attn.q_b_proj", qwidth, qrank),
          kva(f, name + "self_attn.kv_a_proj_with_mqa", kv_width, hidden),
          kvb(f, name + "self_attn.kv_b_proj", 2 * wide, cdim), o(f, name + "self_attn.o_proj", hidden, wide),
          gate(f, name + "mlp.gate_proj", ff_d, hidden), up(f, name + "mlp.up_proj", ff_d, hidden),
          down(f, name + "mlp.down_proj", hidden, ff_d),
          in(f.get<BF>(name + "input_layernorm.weight", {hidden})),
          post(f.get<BF>(name + "post_attention_layernorm.weight", {hidden})),
          qn(f.get<BF>(name + "self_attn.q_a_layernorm.weight", {qrank})),
          kvn(f.get<BF>(name + "self_attn.kv_a_layernorm.weight", {cdim})) {}
  };

  Mat fc, project;
  const BF *hn, *norm, *pred, *succ;
  std::vector<Layer> stack;
  cublasHandle_t blas{};
  BF *cast_buf, *ring, *block, *saved;
  float *x, *a, *b, *c, *delta, *q, *latent_q, *prob, *logits, *projected;
  int *ids, *result;
  std::vector<int> ranks;
  Draft(const Shard& f, int snapshots)
      : fc(f, "fc", hidden, tap_width),
        project(f, "candidate_selector.hidden_projection", select_rank, hidden),
        hn(f.get<BF>("hidden_norm.weight", {hidden})), norm(f.get<BF>("norm.weight", {hidden})),
        pred(f.get<BF>("candidate_selector.predecessor_codebook", {vocab, select_rank})),
        succ(f.get<BF>("candidate_selector.successor_codebook", {vocab, select_rank})), ranks(vocab) {
    for (int i = 0; i < drafts; i++)
      stack.emplace_back(f, "layers." + std::to_string(i) + ".");
    auto& ar = f.arena;
    cast_buf = ar.alloc<BF>(rows * tap_width);
    ring = ar.alloc<BF>(ring_size);
    saved = snapshots ? ar.alloc<BF>(ring_size * snapshots) : nullptr;
    block = ar.alloc<BF>(rows * kv_width);
    x = ar.alloc(drows);
    a = ar.alloc(rows * ff_d);
    b = ar.alloc(rows * ff_d);
    c = ar.alloc(rows * ff_d);
    delta = ar.alloc(rows * coefs);
    q = ar.alloc(rows * qwidth);
    latent_q = ar.alloc(rows * heads * cdim);
    prob = ar.alloc(rows * heads * window);
    logits = ar.alloc((rows - 1) * vocab);
    projected = ar.alloc((rows - 1) * select_rank);
    ids = ar.alloc<int>((rows - 1) * candidates);
    result = ar.alloc<int>(rows - 1);
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("draft cuBLAS initialization");
  }
  ~Draft() { cublasDestroy(blas); }
  void mm(const BF* w, const float* src, float* dst, int n, int m, int k, BF* packed = nullptr) {
    if (!packed)
      packed = cast_buf;
    cast(src, packed, n * k);
    float alpha = 1, beta = 0;
    if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, w, CUDA_R_16BF, k, packed, CUDA_R_16BF,
                     k, &beta, dst, CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                     CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error("draft projection failed");
  }
  void mm(Mat m, const float* src, float* dest, int n = rows) { mm(m.w, src, dest, n, m.m, m.k); }
  void checkpoint(int slot, bool save) {
    BF* buf = saved + slot * ring_size;
    checked(cudaMemcpyAsync(save ? buf : ring, save ? ring : buf, ring_size * sizeof(BF),
                            cudaMemcpyDeviceToDevice));
  }
  BF* cache(int l) { return ring + size_t(l) * draft_window * kv_width; }
  void keys(const Layer& l, const float* src, BF* dst, int n, int pos) {
    mm(l.kva, src, c, n);
    draft_norm<<<n, threads>>>(c, l.kvn, cdim, kv_width);
    draft_rope<<<n, 32>>>(c, pos, kv_width);
    cast(c, dst, n * kv_width);
  }
  // Only accepted target positions enter the prefix. Speculative block KV
  // stays in separate scratch even when it overlaps the circular buffer.
  void append(const float* features, int pos, int count) {
    while (count) {
      const int offset = pos % draft_window;
      const int n = std::min({count, draft_window - offset, rows - 1});
      mm(fc, features, x, n);
      draft_norm<<<n, threads>>>(x, hn, hidden, hidden);
      for (int i = 0; i < drafts; ++i)
        keys(stack[i], x, cache(i) + offset * kv_width, n, pos);
      pos += n;
      count -= n;
      features += n * tap_width;
    }
  }
  void append_bulk(const float* features, int pos, int count, BF* packed, float* projected, float* kv) {
    while (count > 0) {
      int offset = pos % draft_window, n = std::min({count, 128, draft_window - offset});
      mm(fc.w, features, projected, n, hidden, tap_width, packed);
      draft_norm<<<n, threads>>>(projected, hn, hidden, hidden);
      for (int i = 0; i < drafts; ++i) {
        auto& layer = stack[i];
        mm(layer.kva.w, projected, kv, n, kv_width, hidden, packed);
        draft_norm<<<n, threads>>>(kv, layer.kvn, cdim, kv_width);
        draft_rope<<<n, 32>>>(kv, pos, kv_width);
        cast(kv, cache(i) + offset * kv_width, n * kv_width);
      }
      pos += n;
      count -= n;
      features += n * tap_width;
    }
  }
  void prepare(const Conv& cv, const BF* scale) {
    checked(cudaMemcpyAsync(a, x, drows * sizeof(float), cudaMemcpyDeviceToDevice));
    draft_norm<<<rows, threads>>>(a, scale, hidden, hidden);
    mm(cv.proj, a, delta);
    draft_conv<<<drows / threads, threads>>>(a, delta, cv.base, b, 0);
  }
  void attention(const Layer& l, int i, int pos) {
    prepare(l.att, l.in);
    keys(l, b, block, rows, pos);
    mm(l.qa, b, c);
    draft_norm<<<rows, threads>>>(c, l.qn, qrank, qrank);
    mm(l.qb, c, q);
    draft_rope<<<dim3(rows, heads), 32>>>(q, pos, dim + rope);
    int n = std::min(pos, draft_window) + rows;
    dim3 grid(cdim / threads, rows * heads);
    draft_absorb<<<grid, threads>>>(q, l.kvb.w, latent_q);
    draft_scores<<<dim3((n + warps - 1) / warps, rows * heads), threads>>>(q, latent_q, cache(i), block, pos,
                                                                           n, prob);
    softmax_heads<<<rows * heads, threads>>>(prob, n);
    draft_accum<<<grid, threads>>>(prob, cache(i), block, pos, n, latent_q);
    draft_expand<<<rows * wide / warps, threads>>>(latent_q, l.kvb.w, a);
    mm(l.o, a, c);
    draft_conv<<<drows / threads, threads>>>(c, delta, l.att.base, x, 1);
  }
  void mlp(const Layer& l) {
    prepare(l.mlp, l.post);
    mm(l.gate, b, a);
    mm(l.up, b, c);
    draft_silu<<<rows * ff_d / threads, threads>>>(a, c);
    mm(l.down, a, b);
    draft_conv<<<drows / threads, threads>>>(b, delta, l.mlp.base, x, 1);
  }
  std::array<int, rows - 1> propose(const Head& head, int anchor, int pos) {
    if (!head.head.bf || anchor < 0 || anchor >= vocab)
      throw std::invalid_argument("bad draft head or anchor");
    for (int j = 0; j < rows; j++)
      cast(head.embed + size_t(j ? mask_id : anchor) * hidden, x + j * hidden, hidden);
    for (int i = 0; i < drafts; i++) {
      attention(stack[i], i, pos);
      mlp(stack[i]);
    }
    draft_norm<<<rows, threads>>>(x, norm, hidden, hidden);
    mm(project, x + hidden, projected, rows - 1);
    mm(head.head.bf, x + hidden, logits, rows - 1, vocab, hidden);
    checked(cudaGetLastError());
    auto scores = read_back(logits, (rows - 1) * vocab);
    std::array<int, (rows - 1) * candidates> best;
    for (int j = 0; j < rows - 1; ++j) {
      std::iota(ranks.begin(), ranks.end(), 0);
      auto* s = scores.data() + j * vocab;
      if (!std::all_of(s, s + vocab, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("non-finite draft");
      std::partial_sort(ranks.begin(), ranks.begin() + candidates, ranks.end(),
                        [s](int u, int v) { return s[u] == s[v] ? u < v : s[u] > s[v]; });
      std::copy_n(ranks.begin(), candidates, best.begin() + j * candidates);
    }
    checked(cudaMemcpy(ids, best.data(), sizeof(best), cudaMemcpyHostToDevice));
    draft_select<<<1, candidates * 32>>>(logits, ids, projected, pred, succ, anchor, result);
    checked(cudaGetLastError());
    std::array<int, rows - 1> ids_out;
    checked(cudaMemcpy(ids_out.data(), result, sizeof(ids_out), cudaMemcpyDeviceToHost));
    return ids_out;
  }
};
} // namespace
} // namespace mirage::k31

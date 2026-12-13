#pragma once
#include "tp_model.cuh"
#include "cold.cuh"

namespace mirage::k31 {
namespace {
constexpr int tp_batch = 512;
constexpr size_t tp_workspace_bytes = 704ull << 20;

// Extended affine projections keep the original dot product order. Only
// the output row range changes per device.
__global__ void join_rows(const float* src, float* dst, int rows, int width) {
  int col = blockIdx.x * threads + threadIdx.x;
  int row = blockIdx.y;
  if (col < world * width)
    dst[row * world * width + col] = src[((col / width) * rows + row) * width + col % width];
}
inline void tp_concat(TpLink& link, const float* src, float* dst, int n, int width) {
  int chunk = TpLink::max_count / width;
  for (int i = 0; i < n; i += chunk) {
    int rows = std::min(n - i, chunk);
    if (!link.ring.gather(src + i * width, link.recv, size_t(rows) * width * sizeof(float),
                          cudaStreamPerThread))
      throw std::runtime_error("TP context gather failed: " + link.ring.failure());
    join_rows<<<dim3((world * width + threads - 1) / threads, rows), threads>>>(
        link.recv, dst + i * width * world, rows, width);
  }
}
__global__ void split_branch(const float* src, float* act, float* comp, float* logits, int n) {
  int i = blockIdx.x * threads + threadIdx.x, b = blockIdx.y;
  if (i >= branch * world)
    return;
  int r = i / branch, j = i % branch;
  float v = src[(r * n + b) * branch + j];
  if (j < shared / world)
    act[b * shared + r * (shared / world) + j] = v;
  else if (j < (shared + latent) / world)
    comp[b * latent + r * (latent / world) + j - shared / world] = v;
  else
    logits[b * experts + r * local_experts + j - (shared + latent) / world] = v;
}

__global__ void route_offsets(const Route* routes, int count, int* offsets, int* sizes, int chunk) {
  int total[world] = {};
  for (int i = 0; i < count; i++)
    offsets[i] = total[routes[i].id / local_experts]++;
  int high = 0;
  for (int t : total)
    high = max(high, t);
  for (int i = 0; i < count; i += chunk)
    sizes[i / chunk] = min(chunk, max(1, high - i));
}
__global__ void pack_sparse_values(const Route* routes, const int* offsets, int rank, const float* vals,
                                   float* packed) {
  int i = blockIdx.x;
  if (routes[i].id / local_experts != rank)
    return;
  for (int k = threadIdx.x; k < latent; k += threads)
    packed[offsets[i] * latent + k] = vals[i * latent + k];
}
__global__ void restore_sparse_values(const Route* routes, const int* offsets, int start, int chunk,
                                      const float* packed, float* vals) {
  int i = blockIdx.x, j = offsets[i] - start;
  if (j < 0 || j >= chunk)
    return;
  int row = routes[i].id / local_experts * chunk + j;
  for (int k = threadIdx.x; k < latent; k += threads)
    vals[i * latent + k] = packed[row * latent + k];
}

struct TpCold {
  int n;
  TpLink& link;
  ColdBlock cb;
  float* local;
  float* context;
  Workspace scratch;
  TpCold(TpLink& l, Workspace space, int rows, bool capture)
      : n(rows), link(l), cb(space, rows, layers, capture), scratch(cb.scratch) {
    local = scratch.take(n * local_hidden);
    context = scratch.take(n * wide);
  }

  void experts_out(const Routed& m, Work& work, const float* x, float* out) {
    auto ar = scratch;
    float* act = ar.take(n * shared);
    float* comp = ar.take(n * latent);
    float* logits = ar.take(n * experts);
    Route* routes = ar.take<Route>(n * top);
    {
      auto temp = ar;
      auto gate = temp.take(n * shared / world), up = temp.take(n * shared / world);
      ColdProjection proj{n, temp};
      proj(m.gate, x, gate);
      proj(m.up, x, up);
      shared_activation<<<n*(shared / world) / threads, threads>>>(gate, up);
      checked(cudaMemcpy2DAsync(link.send, branch * 4, gate, shared / world * 4, shared / world * 4, n,
                                cudaMemcpyDeviceToDevice));
      proj(m.compress, x, link.send + shared / world, branch);
      proj(m.router, x, link.send + (shared + latent) / world, branch);
      link.gather(n * branch);
      split_branch<<<dim3((branch * world + threads - 1) / threads, n), threads>>>(link.recv, act, comp,
                                                                                   logits, n);
    }
    select_top<<<n, threads>>>(logits, m.bias, routes, work.invalid);
    {
      // The owner packs in global route order. All ranks derive the same
      // offsets, and use a fixed collective sequence even for empty tails.
      constexpr int chunk = TpLink::max_count / latent;
      int count = n * top;
      int* order = ar.take<int>(count);
      int* sizes = ar.take<int>((count + chunk - 1) / chunk);
      route_offsets<<<1, 1>>>(routes, count, order, sizes, chunk);
      auto* packed = ar.take(count * latent);
      float* vals = ColdMoe{n, ar}.project_experts<local_experts>(ar, m, work.book, routes, comp,
                                                                  link.rank * local_experts);
      checked(cudaMemsetAsync(packed, 0, count * latent * 4));
      pack_sparse_values<<<count, threads>>>(routes, order, link.rank, vals, packed);
      for (int start = 0; start < count; start += chunk) {
        int rows = std::min(count - start, chunk);
        if (!link.ring.gather_rows(packed + start * latent, link.recv, rows * latent * 4, latent * 4,
                                   sizes + start / chunk, cudaStreamPerThread))
          throw std::runtime_error("TP expert gather failed: " + link.ring.failure());
        restore_sparse_values<<<count, threads>>>(routes, order, start, rows, link.recv, vals);
      }
      cold_combine<<<n, threads>>>(routes, vals, m.norm, comp);
    }
    ColdProjection proj{n, ar};
    proj(m.expand, comp, out);
    if (m.down)
      proj(*m.down, act, out, true);
    else {
      auto* tail = ar.take(n * local_hidden);
      ColdProjection{n, ar}(m.down_full, act, tail);
      residual_add<<<n * local_hidden / threads, threads>>>(out, tail, false);
    }
  }
  void dense_out(const Dense& m, const float* x, float* out) {
    auto ar = scratch;
    constexpr int width = dense_width / world;
    auto* gate = ar.take(n * width);
    auto* up = ar.take(n * width);
    ColdProjection proj{n, ar};
    proj(m.gate, x, gate);
    proj(m.up, x, up);
    shared_activation<<<n * width / threads, threads>>>(gate, up);
    auto* full = ar.take(n * dense_width);
    tp_concat(link, gate, full, n, width);
    ColdProjection{n, ar}(m.down, full, out);
  }
  void step(const Block& b, Work& work, int pos, int valid) {
    int layer = b.layer, t = taps_before(layer);
    cb.residual(b.before_attn, blocks(layer) + 1,
                cb.features && t < taps_before(layer + 1) ? cb.features + t * hidden : nullptr);
    auto join = [&](const float* input) {
      tp_concat(link, input, context, n, local_wide);
      return context;
    };
    if (b.kda)
      ColdAttention{n, scratch}.recurrent<local_heads>(*b.kda, cb.x, local, valid, join);
    else
      ColdAttention{n, scratch}.sparse<local_heads>(*b.dsa, work.sp, cb.x, local, pos, join);
    tp_concat(link, local, cb.y, n, local_hidden);
    int bank = blocks(layer + 1);
    auto* dst = cb.frames + bank * hidden;
    cold_add<<<dim3(hidden / threads, n), threads>>>(dst, cb.ld, cb.y, layer % 12 == 0);
    cb.residual(b.before_mlp, bank + 1, nullptr);
    if (b.moe)
      experts_out(*b.moe, work, cb.x, local);
    else
      dense_out(*b.dense, cb.x, local);
    tp_concat(link, local, cb.y, n, local_hidden);
    cold_add<<<dim3(hidden / threads, n), threads>>>(dst, cb.ld, cb.y, false);
    checked(cudaGetLastError());
  }
};
} // namespace
} // namespace mirage::k31

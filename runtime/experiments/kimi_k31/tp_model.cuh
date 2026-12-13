#pragma once
#include "batch.cuh"
#include "rdma_gather.hpp"

namespace mirage::k31 {
namespace {
constexpr int world = 4, full_frame = frame_size(layers);
constexpr int local_wide = wide / world, local_heads = heads / world, local_hidden = hidden / world;
constexpr int local_experts = experts / world;
constexpr int branch = (shared + latent + experts) / world;
constexpr int proposal_batch = draft_len;
static_assert(proposal_batch == 5 && local_wide == local_heads * dim);

struct TpLink {
  int rank;
  mirage::tp2_serving::RdmaGather& ring;
  float *send, *recv;
  static constexpr size_t max_count = 24 * top * latent;
  TpLink(int r, mirage::tp2_serving::RdmaGather& transport, Arena& memory)
      : rank(r), ring(transport), send(memory.alloc(max_count)), recv(memory.alloc(world * max_count)) {}
  void gather(size_t count) const {
    if (count > max_count || !ring.gather(send, recv, count * sizeof(float), cudaStreamPerThread))
      throw std::runtime_error("Kimi TP4 gather failed: " + ring.failure());
  }
};

// Each projection row is computed by a single rank. Gather complete
// rows instead of reducing four independently rounded partial dots.
template <int N> __global__ void pack_tp(RowPtr<float, N> rows, float* data, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width)
    data[blockIdx.y * width + i] = rows.p[blockIdx.y][i];
}
template <int N> __global__ void unpack_tp(const float* data, RowPtr<float, N> rows, int width) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < width * world)
    rows.p[blockIdx.y][i] = data[((i / width) * N + blockIdx.y) * width + i % width];
}
template <int N> __global__ void add_tp(const float* data, float* frames, int bank, bool fresh) {
  int i = blockIdx.x * threads + threadIdx.x;
  float x = data[(i / local_hidden * N + blockIdx.y) * local_hidden + i % local_hidden];
  float& v = frames[blockIdx.y * full_frame + bank * hidden + i];
  v = fresh ? x : v + x;
}

template <int N> __global__ void unpack_branch(const float* data, const Scratch* rows) {
  int i = blockIdx.x * threads + threadIdx.x;
  const auto& row = rows[blockIdx.y];
  if (i >= branch * world)
    return;
  int r = i / branch, j = i % branch;
  float v = data[(r * N + blockIdx.y) * branch + j];
  if (j < shared / world)
    row.g[r * (shared / world) + j] = v;
  else if (j < (shared + latent) / world)
    row.a[r * (latent / world) + j - shared / world] = v;
  else
    row.b[r * local_experts + j - (shared + latent) / world] = v;
}

__global__ void ep_choose(int rank, const ResidentExpert* experts_table, const Route* routes,
                          ResidentExpert* live) {
  int i = threadIdx.x;
  int local = routes[i].id - rank * local_experts;
  // Inactive routes skip all projection reads. Keep their global top-k
  // slots so the fold never changes the target's order of accumulation.
  live[i] = local >= 0 && local < local_experts ? experts_table[local] : ResidentExpert{};
}
// Routing is replicated, so every rank derives the same packed offsets
// and wire length without a host synchronization or atomics.
template <int N> __global__ void ep_layout(const Route* routes, int* offsets, int* used) {
  int counts[world] = {};
  for (int i = 0; i < N * top; i++)
    offsets[i] = counts[routes[i].id / local_experts]++;
  int max_rows = 0;
  for (int count : counts)
    max_rows = max(max_rows, count);
  *used = max_rows;
}
template <int N>
__global__ void ep_pack(int rank, const Route* routes, const int* offsets, const Scratch* rows, float* data) {
  int b = blockIdx.y, j = blockIdx.z, i = blockIdx.x * threads + threadIdx.x;
  int slot = b * top + j;
  if (routes[slot].id / local_experts == rank)
    data[offsets[slot] * latent + i] = rows[b].d[j * latent + i];
}
template <int N>
__global__ void ep_combine(const float* gathered, const Route* routes, const int* offsets,
                           const Scratch* rows) {
  int b = blockIdx.y, i = blockIdx.x * threads + threadIdx.x;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < top; ++j) {
    int slot = b * top + j;
    const Route r = routes[slot];
    int idx = (r.id / local_experts) * N * top + offsets[slot];
    acc = fmaf(r.weight, gathered[idx * latent + i], acc);
  }
  rows[b].a[i] = acc;
}

// N=1 ordinary decoding, N=5 one committed anchor and four proposals.
// The same per-token scratch and scalar state transitions are used by PP4.
template <int N> struct TpRows : Batch<N> {
  using B = Batch<N>;
  using B::features;
  using B::frame;
  using B::frames;
  using B::grouped;
  using B::project;
  using B::taps;
  using B::w;
  int* offsets;
  explicit TpRows(Arena& mem) : B(mem), offsets(mem.alloc<int>(N * top + 1)) {}
  RowPtr<float, N> pointers(float* Scratch::* field) {
    RowPtr<float, N> result{};
    for (int b = 0; b < N; b++)
      result.p[b] = w[b].*field;
    return result;
  }
  void gather(TpLink& l, float* Scratch::* field, int width) {
    pack_tp<N><<<dim3((width + threads - 1) / threads, N), threads>>>(pointers(field), l.send, width);
    l.gather(N * width);
  }
  void join(TpLink& l, float* Scratch::* source, float* Scratch::* dst, int width) {
    gather(l, source, width);
    unpack_tp<N><<<dim3((world * width + threads - 1) / threads, N), threads>>>(l.recv, pointers(dst), width);
  }
  void residual(TpLink& l, int bank, bool fresh) {
    gather(l, &Scratch::out, local_hidden);
    add_tp<N><<<dim3(hidden / threads, N), threads>>>(l.recv, frames, bank, fresh);
  }
  template <class Save> void recurrent(TpLink& l, const Kda& a, Save save) {
    project(a.q, &Scratch::input, &Scratch::raw);
    project(a.k, &Scratch::input, &Scratch::raw, local_wide);
    project(a.v, &Scratch::input, &Scratch::raw, 2 * local_wide);
    project(a.b, &Scratch::input, &Scratch::beta);
    project(a.fa, &Scratch::input, &Scratch::a);
    project(a.fb, &Scratch::a, &Scratch::f);
    project(a.g, &Scratch::input, &Scratch::gate);
    for (int i = 0; i < N; i++) {
      a.advance(w[i], local_heads);
      save(a, i);
    }
    join(l, &Scratch::a, &Scratch::c, local_wide);
    project(a.o, &Scratch::c, &Scratch::out);
  }
  void sparse(TpLink& l, const Dsa& a, SparseScratch& sp, int pos) {
    if (pos < 0 || pos + N > a.capacity)
      throw std::out_of_range("TP4 sparse context exhausted");
    project(a.qa, &Scratch::input, &Scratch::a);
    for (auto& s : w)
      rms<<<1, threads>>>(s.a, a.qn, s.a, qrank);
    project(a.qb, &Scratch::a, &Scratch::b);
    project(a.kva, &Scratch::input, &Scratch::c);
    project(a.g, &Scratch::input, &Scratch::g);
    for (int i = 0; i < N; i++)
      a.advance(w[i], sp, w[i].input, pos + i, local_heads);
    join(l, &Scratch::d, &Scratch::c, local_wide);
    project(a.o, &Scratch::c, &Scratch::out);
  }
  void dense(TpLink& l, const Dense& m) {
    project(m.gate, &Scratch::input, &Scratch::a);
    project(m.up, &Scratch::input, &Scratch::b);
    for (auto& s : w)
      shared_activation<<<dense_width / world / threads, threads>>>(s.a, s.b);
    join(l, &Scratch::a, &Scratch::c, dense_width / world);
    project(m.down, &Scratch::c, &Scratch::out);
  }
  void moe(TpLink& l, const Routed& m, Work& work) {
    project(m.gate, &Scratch::input, &Scratch::a);
    project(m.up, &Scratch::input, &Scratch::b);
    for (auto& s : w)
      shared_activation<<<shared / world / threads, threads>>>(s.a, s.b);
    project(m.compress, &Scratch::input, &Scratch::a, shared / world);
    project(m.router, &Scratch::input, &Scratch::a, (shared + latent) / world);
    gather(l, &Scratch::a, branch);
    unpack_branch<N><<<dim3((world * branch + threads - 1) / threads, N), threads>>>(l.recv, grouped.device);
    checked(cudaMemsetAsync(l.send, 0, N * top * latent * sizeof(float)));
    for (int b = 0; b < N; b++) {
      auto& s = w[b];
      auto* routes = grouped.routes + b * top;
      auto* live = grouped.live + b * top;
      select_top<<<1, threads>>>(s.b, m.bias, routes, work.invalid);
      ep_choose<<<1, top>>>(l.rank, m.tables, routes, live);
      rotate_rows<false, true><<<dim3(latent / 128, top), 32>>>(live, s.a, s.b);
    }
    auto* count = offsets + N * top;
    ep_layout<N><<<1, 1>>>(grouped.routes, offsets, count);
    if constexpr (N == 1) {
      expert_rows<false, true>
          <<<dim3(intermediate / warps, top), threads>>>(grouped.live, work.book, w[0].b, w[0].c);
      rotate_rows<true, true><<<dim3(intermediate / 128, top), 32>>>(grouped.live, w[0].c, w[0].b);
      expert_rows<true, true>
          <<<dim3(latent / warps, top), threads>>>(grouped.live, work.book, w[0].b, w[0].d);
    } else {
      plan_groups<N><<<1, N * top>>>(grouped.routes, grouped.groups);
      grouped_experts<false, true><<<dim3(intermediate / warps, N * top), threads>>>(
          grouped.live, work.book, grouped.groups, grouped.device);
      for (int b = 0; b < N; b++)
        rotate_rows<true, true>
            <<<dim3(intermediate / 128, top), 32>>>(grouped.live + b * top, w[b].c, w[b].b);
      grouped_experts<true, true><<<dim3(latent / warps, N * top), threads>>>(grouped.live, work.book,
                                                                              grouped.groups, grouped.device);
    }
    ep_pack<N><<<dim3(latent / threads, N, top), threads>>>(l.rank, grouped.routes, offsets, grouped.device,
                                                            l.send);
    if (!l.ring.gather_rows(l.send, l.recv, N * top * latent * 4, latent * 4, count, cudaStreamPerThread))
      throw std::runtime_error("TP4 expert exchange failed: " + l.ring.failure());
    ep_combine<N><<<dim3(latent / threads, N), threads>>>(l.recv, grouped.routes, offsets, grouped.device);
    for (auto& row : w)
      normalize<<<1, threads>>>(m.norm, row.a);
    project(m.expand, &Scratch::a, &Scratch::out);
    if (m.down)
      project(*m.down, &Scratch::g, &Scratch::out, true);
    else {
      project(m.down_full, &Scratch::g, &Scratch::b);
      for (auto& row : w)
        residual_add<<<local_hidden / threads, threads>>>(row.out, row.b, false);
    }
  }
  template <class Save> void step(const Block& b, TpLink& l, Work& work, int pos, Save save, bool capture) {
    int layer = b.layer, t = taps_before(layer), bank = blocks(layer + 1);
    for (int i = 0; i < N; i++)
      b.before_attn.run(frame(i), blocks(layer) + 1, w[i],
                        capture && t < taps_before(layer + 1) ? taps(i) + t * hidden : nullptr);
    if (b.kda)
      recurrent(l, *b.kda, save);
    else
      sparse(l, *b.dsa, work.sp, pos);
    residual(l, bank, layer % 12 == 0);
    for (int i = 0; i < N; i++)
      b.before_mlp.run(frame(i), bank + 1, w[i]);
    if (b.moe)
      moe(l, *b.moe, work);
    else
      dense(l, *b.dense);
    residual(l, bank, false);
    checked(cudaGetLastError());
  }
};
} // namespace
} // namespace mirage::k31

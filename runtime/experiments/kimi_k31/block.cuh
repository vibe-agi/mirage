#pragma once
#include "attention.cuh"
#include <optional>

namespace mirage::k31 {
namespace {
constexpr int dense_width = 33792;
constexpr int blocks(int l) { return (l + 11) / 12; }
constexpr int frame_size(int layer) { return (blocks(layer) + 1) * hidden; }
constexpr int layers = 93;
struct Six {
  int rows, cols;
  const uint8_t* words;
  const __half *scale, *bias;
  Six(const Shard& f, std::string key, int out, int in) : rows(out), cols(in) {
    words = f.get<uint8_t>(key + ".q6_packed", {out, in / 4 * 3});
    scale = f.get<__half>(key + ".q6_scale", {out, in / 64});
    bias = f.get<__half>(key + ".q6_bias", {out, in / 64});
  }
  void operator()(const float* x, float* y, bool add = false) const {
    q6_rows<<<rows / warps, threads>>>(words, scale, bias, x, cols, y, add);
  }
};
struct Compressed {
  Rate rate;
  int stride;
  const uint32_t* words;
  const __half *scale, *inv;
  const int8_t* signs;
  __device__ float factor(int i) const { return float(inv[i]) * float(signs[i]); }
};
struct ResidentExpert {
  Compressed w1, w2, w3;
};

__global__ void choose_experts(const ResidentExpert* all, const Route* routes, ResidentExpert* live) {
  int j = threadIdx.x;
  live[j] = all[routes[j].id];
}
__global__ void residual_add(float* dst, const float* x, bool fresh) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  dst[i] = fresh ? x[i] : dst[i] + x[i];
}

__global__ void check_rotation(const ResidentExpert* experts_table, int* invalid) {
  const auto& e = experts_table[blockIdx.x];
  for (int i = threadIdx.x; i < latent; i += threads) {
    if (float(e.w1.inv[i]) != float(e.w3.inv[i]) || abs(int(e.w1.signs[i])) != 1)
      atomicExch(invalid, 1);
  }
  for (int i = threadIdx.x; i < intermediate; i += threads)
    if (abs(int(e.w2.signs[i])) != 1)
      atomicExch(invalid, 1);
}

struct Routed {
  Linear router, compress, expand;
  const float *bias, *norm;
  const ResidentExpert* tables;
  Six gate, up;
  std::optional<Six> down;
  Linear down_full;
  explicit Routed(const Shard& f)
      : router(f, "block_sparse_moe.gate", f.rows(experts), hidden),
        compress(f, "block_sparse_moe.routed_expert_down_proj", f.rows(latent), hidden),
        expand(f, "block_sparse_moe.routed_expert_up_proj", f.rows(hidden), latent),
        gate(f, "block_sparse_moe.shared_experts.gate_proj", f.rows(shared), hidden),
        up(f, "block_sparse_moe.shared_experts.up_proj", f.rows(shared), hidden) {
    std::string base = "block_sparse_moe.";
    // Nine layers in the pinned checkpoint retain a BF16 shared down projection.
    const auto name = base + "shared_experts.down_proj";
    if (f.has(name + ".q6_packed"))
      down.emplace(f, name, f.rows(hidden), shared);
    else
      down_full = Linear(f, name, f.rows(hidden), shared);
    bias = f.get<float>(base + "gate.e_score_correction_bias", {experts});
    norm = f.arena.upload(floats(f.r, f.root + base + "routed_expert_norm.weight", {latent}, "BF16"));
    base += "experts.";
    auto bits = floats(f.r, f.root + base + "jt_kbits", {f.rows(experts)});
    const auto* gu = f.get<int8_t>(base + "jt_su_gu", {latent});
    const auto* dn = f.get<int8_t>(base + "jt_su_dn", {intermediate});
    std::vector<ResidentExpert> host;
    for (int e = 0; e < f.rows(experts); ++e) {
      Rate k = Rate::from_bits(bits[e]);
      const std::string stem = base + std::to_string(e) + ".";
      auto get = [&](const std::string& proj, int rows, int cols, const int8_t* signs) {
        const auto key = stem + proj + ".jt_";
        const auto stride = k.words(cols);
        return Compressed{k,
                          stride,
                          f.get<uint32_t>(key + "packed", {rows, stride}),
                          f.get<__half>(key + "scale", {rows}),
                          f.get<__half>(key + "inv_dpre", {cols}),
                          signs};
      };
      auto w1 = get("w1", intermediate, latent, gu), w3 = get("w3", intermediate, latent, gu);
      host.push_back({w1, get("w2", latent, intermediate, dn), w3});
    }
    tables = f.arena.upload(host);
    int* invalid = f.arena.alloc<int>(1);
    checked(cudaMemsetAsync(invalid, 0, sizeof(int)));
    check_rotation<<<f.rows(experts), threads>>>(tables, invalid);
    checked(cudaGetLastError());
    int failed = 0;
    checked(cudaMemcpy(&failed, invalid, sizeof(int), cudaMemcpyDeviceToHost));
    if (failed)
      throw std::runtime_error("incompatible JANGT rotation: " + f.root);
  }
  void step(Scratch& w, const Pair* book, Route* routes, ResidentExpert* live, int* invalid, const float* x,
            float* y) const {
    router(x, w.b);
    compress(x, w.a);
    run_experts(w, book, routes, live, invalid);
    expand(w.a, y);
    shared_branch(w, x, y);
  }
  void run_experts(Scratch& w, const Pair* book, Route* routes, ResidentExpert* live, int* invalid) const {
    select_top<<<1, threads>>>(w.b, bias, routes, invalid);
    choose_experts<<<1, top>>>(tables, routes, live);
    rotate_rows<false><<<dim3(latent / 128, top), 32>>>(live, w.a, w.b);
    expert_rows<false><<<dim3(intermediate / warps, top), threads>>>(live, book, w.b, w.c);
    rotate_rows<true><<<dim3(intermediate / 128, top), 32>>>(live, w.c, w.b);
    expert_rows<true><<<dim3(latent / warps, top), threads>>>(live, book, w.b, w.d);
    weighted_sum<<<1, threads>>>(routes, w.d, -1, w.a);
    normalize<<<1, threads>>>(norm, w.a);
  }
  void shared_branch(Scratch& w, const float* x, float* y) const {
    gate(x, w.a);
    up(x, w.b);
    shared_activation<<<shared / threads, threads>>>(w.a, w.b);
    if (down)
      (*down)(w.a, y, true);
    else {
      down_full(w.a, w.b);
      residual_add<<<hidden / threads, threads>>>(y, w.b, false);
    }
  }
};

struct Dense {
  Linear gate, up, down;
  explicit Dense(const Shard& f)
      : gate(f, "mlp.gate_proj", f.rows(dense_width), hidden),
        up(f, "mlp.up_proj", f.rows(dense_width), hidden),
        down(f, "mlp.down_proj", f.rows(hidden), dense_width) {}
  void step(Scratch& w, const float* x, float* y) const {
    gate(x, w.a);
    up(x, w.b);
    shared_activation<<<dense_width / threads, threads>>>(w.a, w.b);
    down(w.a, y);
  }
};

__global__ void residual_scores(const float* frame, const BF* proj, const BF* norm, float* scores) {
  int b = blockIdx.x;
  const float* v = frame + b * hidden;
  float ss = 0, dot = 0;
  for (int i = threadIdx.x; i < hidden; i += threads) {
    ss = fmaf(v[i], v[i], ss);
    dot = fmaf(v[i], float(proj[i]) * float(norm[i]), dot);
  }
  float inv = rsqrtf(block_sum(ss) / hidden + epsilon);
  float score = block_sum(dot) * inv;
  if (threadIdx.x == 0)
    scores[b] = score;
}
__global__ void residual_mix(const float* frame, const float* scores, int count, float* out) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  float mx = scores[0];
  for (int j = 1; j < count; ++j)
    mx = fmaxf(mx, scores[j]);
  float sum = 0, denom = 0;
  for (int j = 0; j < count; ++j) {
    float p = expf(scores[j] - mx);
    sum = fmaf(p, frame[j * hidden + i], sum);
    denom += p;
  }
  out[i] = sum / denom;
}

struct Residual {
  const BF *proj, *norm, *gamma;
  Residual(const Shard& f, std::string name, std::string layer_norm)
      : proj(f.get<BF>(name + "_proj.weight", {1, hidden})), norm(f.get<BF>(name + "_norm.weight", {hidden})),
        gamma(f.get<BF>(layer_norm + ".weight", {hidden})) {}
  void run(const float* frame, int count, Scratch& w, float* tap = nullptr) const {
    if (count == 1)
      checked(cudaMemcpyAsync(w.input, frame, hidden * sizeof(float), cudaMemcpyDeviceToDevice));
    else {
      residual_scores<<<count, threads>>>(frame, proj, norm, w.tmp);
      residual_mix<<<hidden / threads, threads>>>(frame, w.tmp, count, w.input);
    }
    if (tap)
      checked(cudaMemcpyAsync(tap, w.input, hidden * sizeof(float), cudaMemcpyDeviceToDevice));
    rms<<<1, threads>>>(w.input, gamma, w.input, hidden);
  }
};

struct Work {
  Scratch w;
  SparseScratch sp;
  float* frame;
  const Pair* book;
  Route* routes;
  ResidentExpert* live;
  int* invalid;
  Work(Arena& ar, int cap)
      : w(ar), sp(ar, cap), frame(ar.alloc(frame_size(layers))), book(ar.upload(make_book())),
        routes(ar.alloc<Route>(top)), live(ar.alloc<ResidentExpert>(top)), invalid(ar.alloc<int>(1)) {
    checked(cudaMemsetAsync(invalid, 0, sizeof(int)));
  }
  void check_routes() const {
    int bad = 0;
    checked(cudaMemcpy(&bad, invalid, sizeof(int), cudaMemcpyDeviceToHost));
    if (bad)
      throw std::runtime_error("invalid router score or zero probability mass");
  }
};

struct Block {
  int layer;
  Residual before_attn, before_mlp;
  std::optional<Kda> kda;
  std::optional<Dsa> dsa;
  std::optional<Routed> moe;
  std::optional<Dense> dense;
  Block(const Shard& f, int l, int capacity)
      : layer(l), before_attn(f, "self_attention_res", "input_layernorm"),
        before_mlp(f, "mlp_res", "post_attention_layernorm") {
    if ((l + 1) % 4 == 0 || l == 92)
      dsa.emplace(f, capacity);
    else
      kda.emplace(f);
    if (l == 0)
      dense.emplace(f);
    else
      moe.emplace(f);
  }
  void step(Work& t, int pos, float* tap = nullptr) const {
    auto& w = t.w;
    before_attn.run(t.frame, blocks(layer) + 1, w, tap);
    if (kda)
      kda->step(w, w.input, w.out);
    else
      dsa->step(w, t.sp, w.input, w.out, pos);
    float* dst = t.frame + blocks(layer + 1) * hidden;
    residual_add<<<hidden / threads, threads>>>(dst, w.out, layer % 12 == 0);
    before_mlp.run(t.frame, blocks(layer + 1) + 1, w);
    if (moe)
      moe->step(w, t.book, t.routes, t.live, t.invalid, w.input, w.out);
    else
      dense->step(w, w.input, w.out);
    residual_add<<<hidden / threads, threads>>>(dst, w.out, false);
  }
};
struct Head {
  Residual tail;
  Linear head;
  const BF* embed;
  float* logits;
  explicit Head(const Shard& f)
      : tail(f, "model.output_attn_res", "model.norm"), head(f, "lm_head", vocab, hidden),
        embed(f.get<BF>("model.embed_tokens.weight", {vocab, hidden})), logits(f.arena.alloc(vocab)) {}
  void step(Work& t) const {
    tail.run(t.frame, blocks(layers) + 1, t.w);
    head(t.w.input, logits);
  }
};
} // namespace
} // namespace mirage::k31

#pragma once
#include "resident.cuh"
#include "mirage/backends/glm53_flash/kda.h"
#include <cub/device/device_radix_sort.cuh>

namespace mirage::k31 {
namespace {
constexpr int rec_elems = heads * dim * dim, conv_elems = 3 * wide * 4;
constexpr int kv_width = cdim + rope, index_dim = 128, index_heads = 32;
constexpr int max_context = 1 << 20;

// K3 stores the output RMS gain in F32. Keep it at checkpoint precision
// through the gate, then round the activation once for the O projection.
__global__ void kda_gate(const BF* att, const BF* gate, const float* gain, float* out) {
  int h = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  float values[4], ss = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = float(att[h * dim + lane + 32 * i]);
    ss = fmaf(values[i], values[i], ss);
  }
  ss = __shfl_sync(0xffffffffu, reduce(ss), 0);
  float r = rsqrtf(ss / dim + epsilon);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int d = lane + 32 * i, index = h * dim + d;
    float value = (values[i] * r) * gain[d];
    out[index] = float(BF(value * (1.f / (1.f + expf(-float(gate[index]))))));
  }
}
struct Kda {
  Linear q, k, v, b, fa, fb, g, o;
  const float *alog, *dt, *norm;
  const BF *cq, *ck, *cv;
  float* state;
  BF* history;
  static constexpr size_t bytes = rec_elems * sizeof(float) + conv_elems * sizeof(BF);

  explicit Kda(const Shard& f) {
    const int channels = f.rows(wide);
    std::string a = "self_attn.";
    q = Linear(f, a + "q_proj", channels, hidden);
    k = Linear(f, a + "k_proj", channels, hidden);
    v = Linear(f, a + "v_proj", channels, hidden);
    b = Linear(f, a + "b_proj", f.rows(heads), hidden);
    fa = Linear(f, a + "f_a_proj", dim, hidden);
    fb = Linear(f, a + "f_b_proj", channels, dim);
    g = Linear(f, a + "g_proj", channels, hidden);
    o = Linear(f, a + "o_proj", f.rows(hidden), wide);
    // K3 pads A_log to 128. The first 96 entries index heads.
    alog = f.get<float>(a + "A_log", {dim}) + std::max(0, f.partition) * f.rows(heads);
    dt = f.get<float>(a + "dt_bias", {channels});
    cq = f.get<BF>(a + "q_conv1d.weight", {channels, 1, 4});
    ck = f.get<BF>(a + "k_conv1d.weight", {channels, 1, 4});
    cv = f.get<BF>(a + "v_conv1d.weight", {channels, 1, 4});
    norm = f.get<float>(a + "o_norm.weight", {dim});
    state = f.arena.alloc(f.rows(rec_elems + conv_elems / 2));
    history = reinterpret_cast<BF*>(state + f.rows(rec_elems));
    clear();
  }
  size_t state_bytes() const { return size_t(q.rows) * (dim * sizeof(float) + 12 * sizeof(BF)); }
  void clear() const { checked(cudaMemsetAsync(state, 0, state_bytes())); }
  void step(Scratch& w, const float* x, float* out) const {
    q(x, w.raw);
    k(x, w.raw + wide);
    v(x, w.raw + 2 * wide);
    b(x, w.beta);
    fa(x, w.a);
    fb(w.a, w.f);
    g(x, w.gate);
    advance(w);
    o(w.a, out);
  }
  void update(const BF* raw, const BF* forget, const BF* beta, Scratch& w, int nheads = heads) const {
    int channels = nheads * dim;
    const BF* conv_weights[] = {cq, ck, cv};
    for (int i = 0; i < 3; ++i)
      checked(mirage_glm53_kda_conv_step(raw + i * channels, history + i * channels * 4, conv_weights[i],
                                         w.conv + i * channels, channels, nullptr));
    checked(
        mirage_glm53_kda_recurrent_step(w.conv, nheads, forget, beta, dt, alog, -5.f, state, w.att, nullptr));
  }
  void advance(Scratch& w, int nheads = heads) const {
    update(w.raw, w.f, w.beta, w, nheads);
    kda_gate<<<nheads / warps, threads>>>(w.att, w.gate, norm, w.a);
  }
};

// The indexer uses the unrotated 128-dimensional key and a signed
// projection for its head weights. Only the ranking matters.
__global__ void key_norm(const float* k, const BF* weight, const BF* bias, BF* key) {
  int i = threadIdx.x;
  float mean = block_sum(i < index_dim ? k[i] : 0) / index_dim;
  float v = i < index_dim ? k[i] - mean : 0;
  float inv = rsqrtf(block_sum(v * v) / index_dim + epsilon);
  if (i < index_dim)
    key[i] = BF(fmaf(v * inv, float(weight[i]), float(bias[i])));
}
__global__ void index_scores(const float* q, const BF* key, const float* gates, int n, float* score,
                             int* ids) {
  int row = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= n)
    return;
  float reg[4], sum = 0;
  for (int j = 0; j < 4; ++j)
    reg[j] = float(key[row * index_dim + lane + j * 32]);
  for (int h = 0; h < index_heads; ++h) {
    float dot = 0;
    for (int j = 0; j < 4; ++j)
      dot = fmaf(q[h * index_dim + lane + j * 32], reg[j], dot);
    float x = reduce(dot);
    if (lane == 0)
      sum = fmaf(fmaxf(x, 0.f), gates[h], sum);
  }
  if (lane == 0) {
    score[row] = sum;
    ids[row] = row;
  }
}

struct SparseScratch {
  float *unsorted, *sorted, *prob;
  int *seq, *selected;
  void* sort_temp;
  size_t temp_size = 0;
  explicit SparseScratch(Arena& arena, int cap) {
    if (cap < 1 || cap > max_context)
      throw std::invalid_argument("bad KV capacity");
    prob = arena.alloc(heads * window);
    unsorted = arena.alloc(cap);
    sorted = arena.alloc(cap);
    seq = arena.alloc<int>(cap);
    selected = arena.alloc<int>(cap);
    checked(
        cub::DeviceRadixSort::SortPairsDescending(nullptr, temp_size, unsorted, sorted, seq, selected, cap));
    sort_temp = arena.alloc<uint8_t>(temp_size);
  }
  const int* pick(const float* q, const BF* keys, const float* gates, int n) const {
    if (n <= window)
      return nullptr;
    index_scores<<<(n + warps - 1) / warps, threads>>>(q, keys, gates, n, unsorted, seq);
    size_t bytes = temp_size;
    checked(cub::DeviceRadixSort::SortPairsDescending(sort_temp, bytes, unsorted, sorted, seq, selected, n));
    return selected;
  }
};

// Absorb the key projection into the query. Values are expanded after
// the weighted sum, leaving only 576 BF16 values per position in MLA.
__global__ void absorb_query(const float* q, const int8_t* kvb, const __half* sc, float* latent_q) {
  int col = blockIdx.x * threads + threadIdx.x, h = blockIdx.y;
  float sum = 0;
  for (int k = 0; k < dim; ++k) {
    const int r = h * 2 * dim + k;
    sum = fmaf(q[h * (dim + rope) + k] * float(sc[r]), float(kvb[r * cdim + col]), sum);
  }
  latent_q[h * cdim + col] = sum;
}
__global__ void attention_scores(const float* q, const float* latent_q, const BF* kv, const int* ids, int n,
                                 float* score) {
  int j = blockIdx.x * warps + threadIdx.x / 32, h = blockIdx.y, lane = threadIdx.x % 32;
  if (j >= n)
    return;
  const BF* row = kv + size_t(ids ? ids[j] : j) * kv_width;
  float sum = 0;
  for (int k = lane; k < cdim; k += 32)
    sum = fmaf(float(row[k]), latent_q[h * cdim + k], sum);
  // K3.1 MLA uses no positional rotation on these 64 shared channels.
  for (int k = lane; k < rope; k += 32)
    sum = fmaf(float(row[cdim + k]), q[h * (dim + rope) + dim + k], sum);
  sum = reduce(sum);
  if (lane == 0)
    score[h * window + j] = sum * rsqrtf(float(dim + rope));
}
template <int HeadCount = heads> __global__ void softmax_heads(float* score, int n, int start = -1) {
  if (start >= 0)
    n = min(n, start + int(blockIdx.x) / HeadCount + 1);
  __shared__ float maximum[threads];
  float* p = score + blockIdx.x * window;
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += threads)
    mx = fmaxf(mx, p[j]);
  maximum[threadIdx.x] = mx;
  __syncthreads();
  for (int s = threads / 2; s; s /= 2) {
    if (threadIdx.x < s)
      maximum[threadIdx.x] = fmaxf(maximum[threadIdx.x], maximum[threadIdx.x + s]);
    __syncthreads();
  }
  float sum = 0;
  for (int j = threadIdx.x; j < n; j += threads) {
    p[j] = expf(p[j] - maximum[0]);
    sum += p[j];
  }
  float total = block_sum(sum);
  for (int j = threadIdx.x; j < n; j += threads)
    p[j] /= total;
}
__global__ void accumulate_latent(const float* prob, const BF* kv, const int* ids, int n, float* vals) {
  int col = blockIdx.x * threads + threadIdx.x, h = blockIdx.y;
  float sum = 0;
  for (int j = 0; j < n; ++j)
    sum = fmaf(prob[h * window + j], float(kv[size_t(ids ? ids[j] : j) * kv_width + col]), sum);
  vals[h * cdim + col] = sum;
}
__global__ void expand_value(const float* vals, const int8_t* kvb, const __half* sc, const float* gate,
                             float* out) {
  int i = blockIdx.x * warps + threadIdx.x / 32, h = i / dim;
  int row = h * 2 * dim + dim + i % dim;
  float dot = 0;
  for (int j = threadIdx.x % 32; j < cdim; j += 32)
    dot = fmaf(vals[h * cdim + j], float(kvb[row * cdim + j]), dot);
  dot = reduce(dot);
  if (threadIdx.x % 32 == 0)
    out[i] = dot * float(sc[row]) / (1.f + expf(-gate[i]));
}

struct Dsa {
  Linear qa, qb, kva, kvb, g, o, iq, ik, iw;
  const BF *qn, *kvn, *ikn, *ikb;
  BF *kv, *index;
  int capacity;
  Dsa(const Shard& f, int cap) : capacity(cap) {
    std::string a = "self_attn.";
    qa = Linear(f, a + "q_a_proj", qrank, hidden);
    qb = Linear(f, a + "q_b_proj", f.rows(heads) * (dim + rope), qrank);
    kva = Linear(f, a + "kv_a_proj_with_mqa", kv_width, hidden);
    kvb = Linear(f, a + "kv_b_proj", f.rows(heads) * 2 * dim, cdim, false);
    if (!kvb.w)
      throw std::runtime_error("expected Q8 kv_b");
    qn = f.get<BF>(a + "q_a_layernorm.weight", {qrank});
    kvn = f.get<BF>(a + "kv_a_layernorm.weight", {cdim});
    g = Linear(f, a + "g_proj", f.rows(wide), hidden);
    o = Linear(f, a + "o_proj", f.rows(hidden), wide);
    iq = Linear(f, a + "indexer.wq_b", index_dim * index_heads, qrank);
    ik = Linear(f, a + "indexer.wk", index_dim, hidden);
    iw = Linear(f, a + "indexer.weights_proj", index_heads, hidden);
    ikn = f.get<BF>(a + "indexer.k_norm.weight", {index_dim});
    ikb = f.get<BF>(a + "indexer.k_norm.bias", {index_dim});
    kv = f.arena.alloc<BF>(size_t(cap) * kv_width);
    index = f.arena.alloc<BF>(size_t(cap) * index_dim);
  }

  void step(Scratch& w, SparseScratch& sp, const float* x, float* y, int pos) const {
    if (pos < 0 || pos >= capacity)
      throw std::out_of_range("DSA context exhausted");
    qa(x, w.a);
    rms<<<1, threads>>>(w.a, qn, w.a, qrank);
    qb(w.a, w.b);
    kva(x, w.c);
    g(x, w.g);
    advance(w, sp, x, pos);
    o(w.d, y);
  }
  void advance(Scratch& w, SparseScratch& sp, const float* x, int pos, int nheads = heads) const {
    rms<<<1, threads>>>(w.c, kvn, w.c, cdim);
    cast(w.c, kv + size_t(pos) * kv_width, kv_width);
    ik(x, w.d);
    key_norm<<<1, threads>>>(w.d, ikn, ikb, index + size_t(pos) * index_dim);
    if (pos >= window) {
      iq(w.a, w.tmp);
      iw(x, w.d);
    }
    const int* ids = sp.pick(w.tmp, index, w.d, pos + 1);
    const int n = std::min(pos + 1, window);
    dim3 grid(cdim / threads, nheads);
    absorb_query<<<grid, threads>>>(w.b, kvb.w, kvb.sc, w.a);
    attention_scores<<<dim3((n + warps - 1) / warps, nheads), threads>>>(w.b, w.a, kv, ids, n, sp.prob);
    softmax_heads<<<nheads, threads>>>(sp.prob, n);
    accumulate_latent<<<grid, threads>>>(sp.prob, kv, ids, n, w.c);
    expand_value<<<nheads * dim / warps, threads>>>(w.c, kvb.w, kvb.sc, w.g, w.d);
  }
};
} // namespace
} // namespace mirage::k31

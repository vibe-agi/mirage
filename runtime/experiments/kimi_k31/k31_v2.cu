// Mirage Kimi K3.1 Pro V2 Native 4-Rank TP4 + EP4 + DCP4 Engine.
//
// Highlights:
//   - Full 1,048,576 (1M) context in TP4+EP4 via DCP=4 zero-duplication FP8 MLA KV + FP8 Indexer (~4.56 GiB/rank).
//   - Balanced memory across all 4 ranks (vocab-sharded embed/lm_head + TP4 W4A16 DFlash2 -> ~15 GiB free/rank at 1M).
//   - Megatron column-sharded o_proj / shared_down / expand / mlp_down + local EP4 sum (up to 16x less RDMA).
//   - Split-K streaming Tensor Core GEMV (Q8, BF16, Q6) + 16 KB SMEM-LUT JANGT experts.
//   - Zero-copy speculative KDA (kda_conv_span + kda_recurrent_span + kda_stash -> 0 MB KDA state copies).
//   - Single CUDA Graph capture for 1-token AR decode AND full 5-token DFlash2 verify+stash+append+propose.
//   - Fast cold prefill: W8A8/BF16 single-pass TC, 1x MMA SMEM-LUT JANGT MoE, Chunk-32 WY KDA,
//     FlashMLA FP8, and dual-rail split-relay bulk RDMA.
#include "v2_turn_cache.hpp"
#include "v2_prefill.cuh"
#include "v2_dflash.cuh"
#include "rdma_fabric.hpp"
#include "mirage/backends/glm53_flash/kda.h"
#include "mirage/backends/glm53_flash/media_core.h"
#include "rdma_idle_gate.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace mirage::k31::v2 {
namespace {

namespace tp = mirage::tp2_serving;
using Blob = std::vector<std::byte>;

constexpr int blocks_for(int layer) { return (layer + 11) / 12; }
constexpr int kFullFrame = (blocks_for(kLayers) + 1) * kHidden;  // 9 * 7168
constexpr int kNumKdaLayers = 69;
constexpr int kKdaRecElems = kLocalHeads * kDim * kDim;          // 24 * 128 * 128
constexpr int kKdaConvElems = 3 * kLocalWide * 4;                // 3 * 3072 * 4
constexpr size_t kKdaStateBytes = kKdaRecElems * sizeof(float) + kKdaConvElems * sizeof(BF);
constexpr size_t kPrefillWsBytes = 1792ull << 20;                // 1.75 GiB prefill workspace (N=4096!)

inline int tap_index_at(int layer) {
  for (int i = 0; i < kNumTaps; ++i)
    if (kTapLayers[i] == layer) return i;
  return -1;
}

std::string layer_shard_path(const std::string& dir, int layer) {
  std::ostringstream os;
  os << dir << "/model-" << std::setw(5) << std::setfill('0') << (layer + 1) << "-of-00096.safetensors";
  return os.str();
}

std::string layer_prefix(int layer) {
  return "language_model.model.layers." + std::to_string(layer) + ".";
}

// ---------------------------------------------------------------------------
// Zero-waste GPU Arena & Shard Loader
// ---------------------------------------------------------------------------
struct V2Arena {
  std::vector<void*> ptrs;
  V2Arena() = default;
  V2Arena(const V2Arena&) = delete;
  ~V2Arena() {
    for (void* p : ptrs) cudaFree(p);
  }
  template <class T = float>
  T* alloc(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "V2Arena::alloc");
    ptrs.push_back(p);
    return static_cast<T*>(p);
  }
  template <class C>
  auto upload(const C& host) {
    using T = typename C::value_type;
    T* d = alloc<T>(host.size());
    ck(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "V2Arena::upload");
    return d;
  }
};

struct V2Shard {
  Reader r;
  V2Arena& arena;
  uint8_t* gpu = nullptr;
  size_t raw_bytes = 0;
  size_t live_bytes = 0;
  std::string root;

  struct SkipSpan { size_t start, end; };
  std::vector<SkipSpan> skips;
  std::map<size_t, size_t> aliases;

  size_t map_offset(size_t orig) const {
    if (auto it = aliases.find(orig); it != aliases.end()) orig = it->second;
    size_t dropped = 0;
    for (const auto& sp : skips) {
      if (sp.end <= orig) dropped += (sp.end - sp.start);
      else if (sp.start <= orig) throw std::runtime_error("accessed skipped tensor offset");
      else break;
    }
    return orig - dropped;
  }

  V2Shard(V2Arena& a, const std::string& path, std::string prefix,
          const std::set<std::string>& skip_suffixes = {}, bool skip_ep_experts = false)
      : r(path), arena(a), root(std::move(prefix)) {
    std::ifstream f(path, std::ios::binary);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    const auto fsize = std::filesystem::file_size(path);
    if (!f || hlen >= fsize - 8)
      throw std::runtime_error("bad safetensors header: " + path);
    f.seekg(static_cast<std::streamoff>(hlen + 8));
    raw_bytes = fsize - hlen - 8;

    std::vector<SkipSpan> raw_skips;
    for (const auto& suf : skip_suffixes) {
      std::string key = root + suf;
      if (r.has(key)) {
        const auto& info = r.info(key);
        raw_skips.push_back({info.data_begin, info.data_end});
      }
    }
    if (skip_ep_experts) {
      const std::string ep = root + "block_sparse_moe.experts.";
      auto add_skip = [&](const std::string& k) {
        if (r.has(k)) {
          const auto& info = r.info(k);
          raw_skips.push_back({info.data_begin, info.data_end});
        }
      };
      add_skip(ep + "jt_kbits");
      for (int e = 0; e < kLocalExperts; ++e) {
        const std::string stem = ep + std::to_string(e) + ".";
        for (const char* w : {"w1", "w2", "w3"}) {
          add_skip(stem + w + ".jt_packed");
          add_skip(stem + w + ".jt_scale");
          add_skip(stem + w + ".jt_inv_dpre");
        }
      }
    }
    std::sort(raw_skips.begin(), raw_skips.end(),
              [](const SkipSpan& x, const SkipSpan& y) { return x.start < y.start; });
    size_t dropped = 0;
    for (const auto& sp : raw_skips) {
      if (sp.end <= sp.start || sp.end > raw_bytes)
        throw std::runtime_error("invalid skip span in " + path);
      if (!skips.empty() && sp.start < skips.back().end)
        throw std::runtime_error("overlapping skip spans in " + path);
      skips.push_back(sp);
      dropped += (sp.end - sp.start);
    }

    live_bytes = raw_bytes - dropped;
    gpu = arena.alloc<uint8_t>(live_bytes);
    size_t written = 0;
    const size_t data_base = static_cast<size_t>(hlen + 8);
    // Read ONLY live (non-skipped) contiguous spans via seekg -> 15x faster when skipping EP4 experts!
    std::vector<char> buf(std::min<size_t>(live_bytes, 32u << 20));
    size_t pos = 0;
    auto copy_span = [&](size_t s0, size_t s1) {
      if (s1 <= s0) return;
      f.seekg(static_cast<std::streamoff>(data_base + s0));
      size_t rem = s1 - s0;
      while (rem > 0) {
        size_t take = std::min(rem, buf.size());
        if (!f.read(buf.data(), static_cast<std::streamsize>(take)))
          throw std::runtime_error("short read: " + path);
        ck(cudaMemcpy(gpu + written, buf.data(), take, cudaMemcpyHostToDevice), "shard H2D");
        written += take;
        rem -= take;
      }
    };
    for (const auto& sp : skips) {
      copy_span(pos, sp.start);
      pos = sp.end;
    }
    copy_span(pos, raw_bytes);
    if (written != live_bytes)
      throw std::runtime_error("incomplete shard copy: " + path);
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }

  bool has(const std::string& name) const { return r.has(root + name); }

  template <class T>
  const T* get(const std::string& name, std::vector<int64_t> shape) const {
    const char* dtype = std::is_same_v<T, BF>         ? "BF16"
                        : std::is_same_v<T, __half>   ? "F16"
                        : std::is_same_v<T, float>    ? "F32"
                        : std::is_same_v<T, uint32_t> ? "I32"
                        : std::is_same_v<T, int8_t>   ? "I8"
                                                      : "U8";
    std::string key = root + name;
    check(r, key, dtype, std::move(shape), sizeof(T));
    const auto& entry = r.info(key);
    size_t off = map_offset(entry.data_begin);
    if (off + entry.nbytes() > live_bytes)
      throw std::runtime_error("mapped tensor OOB: " + key);
    return reinterpret_cast<const T*>(gpu + off);
  }
};

struct TpExpertDesc {
  uint32_t q;
  uint32_t w1_stride;
  uint32_t w2_stride;
  uint32_t pad;
  uint64_t w1_words_off;
  uint64_t w1_sc_off;
  uint64_t w1_inv_off;
  uint64_t w3_words_off;
  uint64_t w3_sc_off;
  uint64_t w2_words_off;
  uint64_t w2_sc_off;
  uint64_t w2_inv_off;
};

struct TpLayerFileHeader {
  uint64_t magic;
  uint32_t version;
  uint32_t layer;
  uint32_t rank;
  uint32_t num_experts;
  uint32_t local_inter;
  uint32_t latent;
  uint64_t payload_bytes;
  uint64_t payload_fnv1a64;
};

static_assert(sizeof(TpExpertDesc) == 80);
static_assert(sizeof(TpLayerFileHeader) == 48);

const V2Expert* load_tp4_experts(V2Arena& arena, const std::string& path, int layer, int rank,
                                 const int8_t* gu, const int8_t* dn_quarter) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("failed to open TP4 expert pack: " + path);
  TpLayerFileHeader hdr{};
  if (!f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)))
    throw std::runtime_error("short TP4 expert header: " + path);
  constexpr uint64_t kMagic = 0x345054325631334BULL;
  if (hdr.magic != kMagic || hdr.version != 1 || int(hdr.layer) != layer || int(hdr.rank) != rank ||
      int(hdr.num_experts) != kExperts || int(hdr.local_inter) != kLocalInter ||
      int(hdr.latent) != kLatent)
    throw std::runtime_error("TP4 expert header mismatch: " + path);

  std::array<TpExpertDesc, kExperts> descs{};
  if (!f.read(reinterpret_cast<char*>(descs.data()),
              static_cast<std::streamsize>(descs.size() * sizeof(TpExpertDesc))))
    throw std::runtime_error("short TP4 expert descs: " + path);

  uint8_t* gpu = arena.alloc<uint8_t>(hdr.payload_bytes + 64);
  ck(cudaMemset(gpu + hdr.payload_bytes, 0, 64), "tp4 exp tail zero");
  std::vector<char> buf(std::min<size_t>(hdr.payload_bytes, 64u << 20));
  for (size_t off = 0; off < hdr.payload_bytes; off += buf.size()) {
    size_t take = std::min<size_t>(hdr.payload_bytes - off, buf.size());
    if (!f.read(buf.data(), static_cast<std::streamsize>(take)))
      throw std::runtime_error("short TP4 expert payload: " + path);
    ck(cudaMemcpy(gpu + off, buf.data(), take, cudaMemcpyHostToDevice), "tp4 exp H2D");
  }
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }

  std::vector<V2Expert> host;
  host.reserve(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    const auto& d = descs[e];
    Rate rt{static_cast<int>(d.q)};
    V2Compressed w1{rt, static_cast<int>(d.w1_stride),
                    reinterpret_cast<const uint32_t*>(gpu + d.w1_words_off),
                    reinterpret_cast<const __half*>(gpu + d.w1_sc_off),
                    reinterpret_cast<const __half*>(gpu + d.w1_inv_off),
                    gu};
    V2Compressed w3{rt, static_cast<int>(d.w1_stride),
                    reinterpret_cast<const uint32_t*>(gpu + d.w3_words_off),
                    reinterpret_cast<const __half*>(gpu + d.w3_sc_off),
                    reinterpret_cast<const __half*>(gpu + d.w1_inv_off),
                    gu};
    V2Compressed w2{rt, static_cast<int>(d.w2_stride),
                    reinterpret_cast<const uint32_t*>(gpu + d.w2_words_off),
                    reinterpret_cast<const __half*>(gpu + d.w2_sc_off),
                    reinterpret_cast<const __half*>(gpu + d.w2_inv_off),
                    dn_quarter};
    host.push_back({w1, w2, w3});
  }
  return arena.upload(host);
}

// ---------------------------------------------------------------------------
// Weight Structures
// ---------------------------------------------------------------------------
struct V2Linear {
  const int8_t* w8 = nullptr;
  const __half* sc = nullptr;
  const BF* bf = nullptr;
  int rows = 0, cols = 0;

  V2Linear() = default;
  V2Linear(const V2Shard& f, const std::string& key, int out, int in) : rows(out), cols(in) {
    if (f.has(key + ".q8_weight")) {
      w8 = f.get<int8_t>(key + ".q8_weight", {rows, cols});
      sc = f.get<__half>(key + ".q8_scale", {rows});
    } else {
      bf = f.get<BF>(key + ".weight", {rows, cols});
    }
  }
  static V2Linear sliced(const V2Shard& f, const std::string& key, int full_out, int in, int rank) {
    V2Linear v(f, key, full_out, in);
    const int loc = full_out / kWorld;
    const size_t r0 = static_cast<size_t>(rank) * loc;
    if (v.w8) {
      v.w8 += r0 * in;
      v.sc += r0;
    } else {
      v.bf += r0 * in;
    }
    v.rows = loc;
    return v;
  }
  void gemv_bf(const BF* x_bf, long long ldx, int n, void* y, long long ldy, bool out_f32, bool add,
               cudaStream_t s) const {
    bf16_gemv(x_bf, ldx, n, cols, bf, rows, y, ldy, out_f32, add, s);
  }
  void gemv(const BF* x_bf, const __half* x_f16, long long ldx, int n, void* y, long long ldy,
            bool out_f32, bool add, cudaStream_t s) const {
    if (w8) q8_gemv(x_f16, ldx, n, cols, w8, sc, rows, y, ldy, out_f32, add, s);
    else bf16_gemv(x_bf, ldx, n, cols, bf, rows, y, ldy, out_f32, add, s);
  }
  bool gemv_stage(const BF* x_bf, const __half* x_f16, long long ldx, int n, BF* own_y, long long ldy,
                  bool add, RdmaFabric& ring, cudaStream_t s) const {
    if (w8) return q8_gemv_stage(x_f16, ldx, n, cols, w8, sc, rows, own_y, ldy, add, ring, s);
    return bf16_gemv_stage(x_bf, ldx, n, cols, bf, rows, own_y, ldy, add, ring, s);
  }
  void gemv_slice(const BF* x_bf, const __half* x_f16, long long ldx, int n,
                  int row_off, int row_cnt, void* y, long long ldy,
                  bool out_f32, bool add, cudaStream_t s) const {
    void* y_off = out_f32 ? static_cast<void*>(static_cast<float*>(y) + row_off)
                          : static_cast<void*>(static_cast<BF*>(y) + row_off);
    if (w8)
      q8_gemv(x_f16, ldx, n, cols, w8 + static_cast<size_t>(row_off) * cols, sc + row_off,
              row_cnt, y_off, ldy, out_f32, add, s);
    else
      bf16_gemv(x_bf, ldx, n, cols, bf + static_cast<size_t>(row_off) * cols,
                row_cnt, y_off, ldy, out_f32, add, s);
  }
  void gemm(const PrefillBlas& blas, PrefillWorkspace ar, const BF* x, BF* y,
            int n, int ld, bool add, cudaStream_t s,
            const int8_t* pre_xq = nullptr, const float* pre_xsc = nullptr) const {
    if (w8) blas.q8_mm(ar, w8, sc, x, y, n, rows, cols, ld, add, s, pre_xq, pre_xsc);
    else blas.bf16_mm(ar, bf, x, y, n, rows, cols, ld, add, s);
  }
  const BF* materialize_bf16(PrefillWorkspace& ar, cudaStream_t s) const {
    if (!w8) return bf;
    BF* wb = ar.take<BF>(static_cast<size_t>(rows) * cols);
    k_dequant_q8_bf16<<<dim3((cols / 16 + 255) / 256, rows), 256, 0, s>>>(w8, sc, wb, rows, cols);
    return wb;
  }
};

struct V2Six {
  const uint8_t* packed = nullptr;
  const __half* sc = nullptr;
  const __half* bs = nullptr;
  int rows = 0, cols = 0;

  V2Six() = default;
  V2Six(const V2Shard& f, const std::string& key, int out, int in) : rows(out), cols(in) {
    packed = f.get<uint8_t>(key + ".q6_packed", {out, in / 4 * 3});
    sc = f.get<__half>(key + ".q6_scale", {out, in / 64});
    bs = f.get<__half>(key + ".q6_bias", {out, in / 64});
  }
  void gemv(const __half* x_f16, long long ldx, int n, void* y, long long ldy, bool out_f32, bool add,
            cudaStream_t s) const {
    q6_gemv(x_f16, ldx, n, cols, packed, sc, bs, rows, y, ldy, out_f32, add, s);
  }
  void gemm(const PrefillBlas& blas, PrefillWorkspace ar, const BF* x, BF* y,
            int n, bool add, cudaStream_t s) const {
    blas.q6_mm(ar, packed, sc, bs, x, y, n, rows, cols, add, s);
  }
};

struct V2ResWeights {
  const BF *proj = nullptr, *norm = nullptr, *gamma = nullptr;
  V2ResWeights() = default;
  V2ResWeights(const V2Shard& f, const std::string& res_name, const std::string& ln_name)
      : proj(f.get<BF>(res_name + "_proj.weight", {1, kHidden})),
        norm(f.get<BF>(res_name + "_norm.weight", {kHidden})),
        gamma(f.get<BF>(ln_name + ".weight", {kHidden})) {}
};

struct V2KdaLayer {
  V2Linear q, k, v, b, fa, fb, g, o;
  const float *alog = nullptr, *dt = nullptr, *o_norm = nullptr;
  const BF *conv_q = nullptr, *conv_k = nullptr, *conv_v = nullptr;
  BF* conv_w = nullptr;       // Concatenated [3 * kLocalWide][4] BF16 for single-launch kda_conv_span!
  float* state = nullptr;     // [24][128][128] FP32
  BF* conv_state = nullptr;   // [3*3072][4] BF16
  int kda_idx = -1;

  V2KdaLayer(const V2Shard& base, const V2Shard& col, int rank, int idx) : kda_idx(idx) {
    std::string a = "self_attn.";
    q = V2Linear(base, a + "q_proj", kLocalWide, kHidden);
    k = V2Linear(base, a + "k_proj", kLocalWide, kHidden);
    v = V2Linear(base, a + "v_proj", kLocalWide, kHidden);
    b = V2Linear(base, a + "b_proj", kLocalHeads, kHidden);
    fa = V2Linear(base, a + "f_a_proj", kDim, kHidden);
    fb = V2Linear(base, a + "f_b_proj", kLocalWide, kDim);
    g = V2Linear(base, a + "g_proj", kLocalWide, kHidden);
    o = V2Linear(col, a + "o_proj", kHidden, kLocalWide);
    alog = base.get<float>(a + "A_log", {kDim}) + rank * kLocalHeads;
    dt = base.get<float>(a + "dt_bias", {kLocalWide});
    conv_q = base.get<BF>(a + "q_conv1d.weight", {kLocalWide, 1, 4});
    conv_k = base.get<BF>(a + "k_conv1d.weight", {kLocalWide, 1, 4});
    conv_v = base.get<BF>(a + "v_conv1d.weight", {kLocalWide, 1, 4});
    conv_w = base.arena.alloc<BF>(3 * kLocalWide * 4);
    ck(cudaMemcpy(conv_w, conv_q, kLocalWide * 4 * sizeof(BF), cudaMemcpyDeviceToDevice), "conv_w q");
    ck(cudaMemcpy(conv_w + kLocalWide * 4, conv_k, kLocalWide * 4 * sizeof(BF), cudaMemcpyDeviceToDevice), "conv_w k");
    ck(cudaMemcpy(conv_w + 2 * kLocalWide * 4, conv_v, kLocalWide * 4 * sizeof(BF), cudaMemcpyDeviceToDevice), "conv_w v");
    o_norm = base.get<float>(a + "o_norm.weight", {kDim});
    state = base.arena.alloc<float>(kKdaRecElems + kKdaConvElems / 2);
    conv_state = reinterpret_cast<BF*>(state + kKdaRecElems);
    ck(cudaMemset(state, 0, kKdaStateBytes), "kda zero");
  }
};

struct V2DsaLayer {
  V2Linear qa, qb, kva, kvb, g, o, iq, ik, iw;
  const BF *qn = nullptr, *kvn = nullptr, *ikn = nullptr, *ikb = nullptr;
  DsaCacheV2 cache;
  int dsa_idx = -1;

  V2DsaLayer(const V2Shard& base, const V2Shard& col, int rank, int max_ctx, int idx) : dsa_idx(idx) {
    std::string a = "self_attn.";
    // Row-shard replicated DSA projections across 4 TP ranks (0.00 ms RDMA via overlap, -2.2 ms decode!).
    qa = V2Linear::sliced(base, a + "q_a_proj", kQrank, kHidden, rank);
    qb = V2Linear(base, a + "q_b_proj", kLocalHeads * (kDim + kRope), kQrank);
    kva = V2Linear::sliced(base, a + "kv_a_proj_with_mqa", kKvWidth, kHidden, rank);
    kvb = V2Linear(base, a + "kv_b_proj", kLocalHeads * 2 * kDim, kCdim);
    qn = base.get<BF>(a + "q_a_layernorm.weight", {kQrank});
    kvn = base.get<BF>(a + "kv_a_layernorm.weight", {kCdim});
    g = V2Linear(base, a + "g_proj", kLocalWide, kHidden);
    o = V2Linear(col, a + "o_proj", kHidden, kLocalWide);
    iq = V2Linear::sliced(base, a + "indexer.wq_b", kIdxDim * kIdxHeads, kQrank, rank);
    ik = V2Linear::sliced(base, a + "indexer.wk", kIdxDim, kHidden, rank);
    iw = V2Linear::sliced(base, a + "indexer.weights_proj", kIdxHeads, kHidden, rank);
    ikn = base.get<BF>(a + "indexer.k_norm.weight", {kIdxDim});
    ikb = base.get<BF>(a + "indexer.k_norm.bias", {kIdxDim});
    cache.alloc(max_ctx);
  }
};

struct V2DenseLayer {
  V2Linear gate, up, down;
  V2DenseLayer(const V2Shard& base, const V2Shard& col)
      : gate(base, "mlp.gate_proj", kLocalDense, kHidden),
        up(base, "mlp.up_proj", kLocalDense, kHidden),
        down(col, "mlp.down_proj", kHidden, kLocalDense) {}
};

struct V2MoeLayer {
  V2Linear router, compress, expand;
  const float *bias = nullptr, *norm = nullptr;
  const V2Expert* tables = nullptr;
  V2Six gate, up;
  std::optional<V2Six> down_q6;
  V2Linear down_bf;

  V2MoeLayer(const V2Shard& base, const V2Shard& col, const std::string& exp_path, int layer, int rank)
      : router(base, "block_sparse_moe.gate", kLocalExperts, kHidden),
        compress(base, "block_sparse_moe.routed_expert_down_proj", kLocalLatent, kHidden),
        expand(col, "block_sparse_moe.routed_expert_up_proj", kHidden, kLocalLatent),
        gate(base, "block_sparse_moe.shared_experts.gate_proj", kLocalShared, kHidden),
        up(base, "block_sparse_moe.shared_experts.up_proj", kLocalShared, kHidden) {
    const std::string sdn = "block_sparse_moe.shared_experts.down_proj";
    if (col.has(sdn + ".q6_packed"))
      down_q6.emplace(col, sdn, kHidden, kLocalShared);
    else
      down_bf = V2Linear(col, sdn, kHidden, kLocalShared);
    bias = base.get<float>("block_sparse_moe.gate.e_score_correction_bias", {kExperts});
    norm = base.arena.upload(floats(base.r, base.root + "block_sparse_moe.routed_expert_norm.weight",
                                    {kLatent}, "BF16"));
    std::string ep = "block_sparse_moe.experts.";
    const auto* gu = base.get<int8_t>(ep + "jt_su_gu", {kLatent});
    const auto* dn = base.get<int8_t>(ep + "jt_su_dn", {kInter}) + static_cast<size_t>(rank) * kLocalInter;
    tables = load_tp4_experts(base.arena, exp_path, layer, rank, gu, dn);
  }
};

struct V2Layer {
  int layer = 0;
  V2ResWeights before_attn, before_mlp;
  std::optional<V2KdaLayer> kda;
  std::optional<V2DsaLayer> dsa;
  std::optional<V2MoeLayer> moe;
  std::optional<V2DenseLayer> dense;

  V2Layer(const V2Shard& base, const V2Shard& col, const std::string& exp_path, int l, int rank, int max_ctx,
          int& kda_cnt, int& dsa_cnt)
      : layer(l),
        before_attn(base, "self_attention_res", "input_layernorm"),
        before_mlp(base, "mlp_res", "post_attention_layernorm") {
    if ((l + 1) % 4 == 0 || l == 92)
      dsa.emplace(base, col, rank, max_ctx, dsa_cnt++);
    else
      kda.emplace(base, col, rank, kda_cnt++);
    if (l == 0)
      dense.emplace(base, col);
    else
      moe.emplace(base, col, exp_path, l, rank);
  }
};

// ---------------------------------------------------------------------------
// Extra Kernels for Decode/Verify & Prefill DSA
// ---------------------------------------------------------------------------
// 8-Warp (256-thr) KDA Gate + O-Norm!
__global__ void __launch_bounds__(256)
k_kda_gate_rows_bf16(const BF* att, const BF* __restrict__ gate,
                     const float* __restrict__ gain, BF* out, __half* out_f16, int rows) {
  glm53_pdl::wait();
  const int r = blockIdx.y;
  const int h = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows || h >= kLocalHeads) return;
  const size_t base = static_cast<size_t>(r) * kLocalWide + h * kDim;
  float vals[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[i] = __bfloat162float(att[base + lane + 32 * i]);
    ss = fmaf(vals[i], vals[i], ss);
  }
  ss = __shfl_sync(0xffffffffu, warp_sum(ss), 0);
  float inv = rsqrtf(ss / float(kDim) + kEps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int col = lane + 32 * i;
    float v = (vals[i] * inv) * gain[col] / (1.f + expf(-__bfloat162float(gate[base + col])));
    out[base + col] = __float2bfloat16_rn(v);
    if (out_f16) out_f16[base + col] = __float2half_rn(v);
  }
}

__global__ void __launch_bounds__(32)
k_advance_ar(const int* __restrict__ pred_ids, int* __restrict__ d_pos,
             int* __restrict__ d_toks, int* __restrict__ d_n_pend,
             int* __restrict__ d_step_out) {
  glm53_pdl::wait();
  if (threadIdx.x == 0) {
    int tok = pred_ids[0];
    d_step_out[0] = 1;
    d_step_out[1] = tok;
    d_toks[0] = tok;
    *d_pos += 1;
    *d_n_pend = 0;
  }
}

// vparams: [max_emit (1..R), stop0 (-1 or id), stop1 (-1 or id), unused]
template <int R>
__global__ void __launch_bounds__(32)
k_advance_verify(const int* __restrict__ pred_ids, int* __restrict__ d_pos,
                 int* __restrict__ d_old_pos, int* __restrict__ d_toks,
                 int* __restrict__ d_n_pend, int* __restrict__ d_n_commit,
                 int* __restrict__ d_anchor, int* __restrict__ d_step_out,
                 int* __restrict__ d_vstats, const int* __restrict__ d_vparams) {
  glm53_pdl::wait();
  if (threadIdx.x == 0) {
    constexpr int kDrafts = R - 1;
    const int max_emit = d_vparams ? max(1, min(R, d_vparams[0])) : R;
    const int stop0 = d_vparams ? d_vparams[1] : -1;
    const int stop1 = d_vparams ? d_vparams[2] : -1;
    int accepted = 0;
    for (int i = 0; i < kDrafts; ++i) {
      if (pred_ids[i] >= 0 && pred_ids[i] == d_toks[i + 1]) ++accepted;
      else break;
    }
    int raw_count = accepted + 1;
    int emit[R];
    for (int i = 0; i < accepted; ++i) emit[i] = d_toks[i + 1];
    emit[accepted] = pred_ids[accepted];
    int n_commit = 0;
    for (int i = 0; i < raw_count && i < max_emit; ++i) {
      int t = emit[i];
      d_step_out[1 + n_commit++] = t;
      if (t < 0 || (stop0 >= 0 && t == stop0) || (stop1 >= 0 && t == stop1)) break;
    }
    if (n_commit < 1) {
      n_commit = 1;
      d_step_out[1] = emit[0];
    }
    int last_tok = d_step_out[n_commit];
    *d_old_pos = *d_pos;
    *d_pos = *d_pos + n_commit;
    *d_n_pend = n_commit;
    *d_n_commit = n_commit;
    *d_anchor = (last_tok >= 0 && last_tok < kVocab) ? last_tok : 0;
    d_step_out[0] = n_commit;
    if (d_vstats) {
      const int acc_emit = min(accepted, n_commit - 1);
      d_vstats[0] += 1;
      d_vstats[1] += max(0, min(kDrafts, max_emit - 1));
      d_vstats[2] += acc_emit;
      d_vstats[3] += n_commit;
    }
  }
}

// Exact Leviathan sampled advance (supports R=5 DFlash2/external & R=9 external suffix lookup!).
template <int R>
__global__ void __launch_bounds__(32)
k_advance_sampled(const int* __restrict__ sample_ids, const int* __restrict__ accepted_flags,
                  int* __restrict__ d_pos, int* __restrict__ d_old_pos, int* __restrict__ d_toks,
                  int* __restrict__ d_n_pend, int* __restrict__ d_n_commit,
                  int* __restrict__ d_anchor, int* __restrict__ d_step_out,
                  int* __restrict__ d_vstats, const int* __restrict__ d_vparams) {
  glm53_pdl::wait();
  if (threadIdx.x == 0) {
    constexpr int kDrafts = R - 1;
    const int max_emit = d_vparams ? max(1, min(R, d_vparams[0])) : R;
    const int stop0 = d_vparams ? d_vparams[1] : -1;
    const int stop1 = d_vparams ? d_vparams[2] : -1;
    int accepted = 0;
    for (int i = 0; i < kDrafts; ++i) {
      if (accepted_flags[i] != 0 && sample_ids[i] >= 0) ++accepted;
      else break;
    }
    int raw_count = accepted + 1;
    int emit[R];
    for (int i = 0; i < accepted; ++i) emit[i] = d_toks[i + 1];
    emit[accepted] = sample_ids[accepted];
    int n_commit = 0;
    for (int i = 0; i < raw_count && i < max_emit; ++i) {
      int t = emit[i];
      d_step_out[1 + n_commit++] = t;
      if (t < 0 || (stop0 >= 0 && t == stop0) || (stop1 >= 0 && t == stop1)) break;
    }
    if (n_commit < 1) {
      n_commit = 1;
      d_step_out[1] = emit[0];
    }
    int last_tok = d_step_out[n_commit];
    *d_old_pos = *d_pos;
    *d_pos = *d_pos + n_commit;
    *d_n_pend = n_commit;
    *d_n_commit = n_commit;
    *d_anchor = (last_tok >= 0 && last_tok < kVocab) ? last_tok : 0;
    d_step_out[0] = n_commit;
    if (d_vstats) {
      const int acc_emit = min(accepted, n_commit - 1);
      d_vstats[0] += 1;
      d_vstats[1] += max(0, min(kDrafts, max_emit - 1));
      d_vstats[2] += acc_emit;
      d_vstats[3] += n_commit;
    }
  }
}

__global__ void __launch_bounds__(256)
k_unpack_kvb_split(const int8_t* __restrict__ kvb_w, const __half* __restrict__ kvb_sc,
                   BF* __restrict__ wk_out, BF* __restrict__ wv_out) {
  const int h = blockIdx.z;
  const int d = blockIdx.y;
  const int c = (blockIdx.x * 256 + threadIdx.x) * 4;
  if (c >= kCdim) return;
  int rk = h * 2 * kDim + d;
  int rv = rk + kDim;
  float sk = __half2float(kvb_sc[rk]);
  float sv = __half2float(kvb_sc[rv]);
  char4 pk = *reinterpret_cast<const char4*>(kvb_w + static_cast<size_t>(rk) * kCdim + c);
  char4 pv = *reinterpret_cast<const char4*>(kvb_w + static_cast<size_t>(rv) * kCdim + c);
  __nv_bfloat162 k0 = __floats2bfloat162_rn(float(pk.x) * sk, float(pk.y) * sk);
  __nv_bfloat162 k1 = __floats2bfloat162_rn(float(pk.z) * sk, float(pk.w) * sk);
  __nv_bfloat162 v0 = __floats2bfloat162_rn(float(pv.x) * sv, float(pv.y) * sv);
  __nv_bfloat162 v1 = __floats2bfloat162_rn(float(pv.z) * sv, float(pv.w) * sv);
  *reinterpret_cast<uint2*>(wk_out + (static_cast<size_t>(h) * kDim + d) * kCdim + c) =
      make_uint2(*reinterpret_cast<const unsigned*>(&k0), *reinterpret_cast<const unsigned*>(&k1));
  *reinterpret_cast<uint2*>(wv_out + (static_cast<size_t>(h) * kDim + d) * kCdim + c) =
      make_uint2(*reinterpret_cast<const unsigned*>(&v0), *reinterpret_cast<const unsigned*>(&v1));
}

__global__ void __launch_bounds__(256)
k_prefill_split_qb(const BF* __restrict__ qb, BF* __restrict__ q_nope_h, BF* __restrict__ q_abs, int n) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const BF* src = qb + (static_cast<size_t>(r) * kLocalHeads + h) * (kDim + kRope);
  if (tid < kDim)
    q_nope_h[(static_cast<size_t>(h) * n + r) * kDim + tid] = src[tid];
  if (tid < kRope)
    q_abs[(static_cast<size_t>(r) * kLocalHeads + h) * kKvWidth + kCdim + tid] = src[kDim + tid];
}

__global__ void __launch_bounds__(256)
k_prefill_pack_qabs(const BF* __restrict__ q_lat_h, BF* __restrict__ q_abs, int n) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int c = threadIdx.x * 2;
  BF* dst = q_abs + (static_cast<size_t>(r) * kLocalHeads + h) * kKvWidth + c;
  const BF* src = q_lat_h + (static_cast<size_t>(h) * n + r) * kCdim + c;
  dst[0] = src[0];
  dst[1] = src[1];
}

__global__ void __launch_bounds__(256)
k_prefill_transpose_omerged(const BF* __restrict__ o_merged, BF* __restrict__ o_h, int n) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int c = threadIdx.x * 2;
  const BF* src = o_merged + (static_cast<size_t>(r) * kLocalHeads + h) * kCdim + c;
  BF* dst = o_h + (static_cast<size_t>(h) * n + r) * kCdim + c;
  dst[0] = src[0];
  dst[1] = src[1];
}

__global__ void __launch_bounds__(256)
k_prefill_expand_gate_pack(const BF* __restrict__ v_h, const BF* __restrict__ gate,
                           BF* __restrict__ out, int n) {
  const int r = blockIdx.y;
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  if (d >= kDim) return;
  float v = __bfloat162float(v_h[(static_cast<size_t>(h) * n + r) * kDim + d]);
  float g = __bfloat162float(gate[static_cast<size_t>(r) * kLocalWide + h * kDim + d]);
  out[static_cast<size_t>(r) * kLocalWide + h * kDim + d] = __float2bfloat16_rn(v / (1.f + expf(-g)));
}

// Direct local slot list [0..n_loc-1] for short-context decode graphs (pos + R <= 2048).
__global__ void __launch_bounds__(256)
k_dsa_short_ids(const int* __restrict__ d_pos, int rows, int rank,
                int* __restrict__ final_ids, int* __restrict__ final_count) {
  glm53_pdl::wait();
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int n_loc = dcp_local_count(*d_pos + r + 1, rank);
  int* dst = final_ids + static_cast<size_t>(r) * kWindow;
  for (int i = threadIdx.x; i < n_loc; i += 256) dst[i] = i;
  if (threadIdx.x == 0) final_count[r] = n_loc;
}

__global__ void __launch_bounds__(256)
k_fill_synthetic_dsa_cache(__nv_fp8_storage_t* kv_fp8, __half* kv_sc, BF* k_pe,
                           __nv_fp8_storage_t* idx_fp8, __half* idx_sc, int n_loc) {
  int slot = blockIdx.x;
  if (slot >= n_loc) return;
  int tid = threadIdx.x;
  // Pseudo-random diverse finite E4M3 codes (realistic score distribution across 1M slots!).
  auto mk = [](uint32_t s, uint32_t t) -> __nv_fp8_storage_t {
    uint32_t h = (s * 2654435761u) ^ (t * 2246822519u);
    h ^= h >> 16;
    uint8_t sign = (h & 1u) ? 0x80u : 0x00u;
    uint8_t mag = 0x20u + static_cast<uint8_t>((h >> 1) & 0x1fu);  // clean finite E4M3 in [0.125 .. 1.875]
    return static_cast<__nv_fp8_storage_t>(sign | mag);
  };
  kv_fp8[static_cast<size_t>(slot) * kCdim + tid] = mk(slot, tid);
  kv_fp8[static_cast<size_t>(slot) * kCdim + tid + 256] = mk(slot, tid + 256);
  if (tid < 4) kv_sc[static_cast<size_t>(slot) * 4 + tid] = __float2half_rn(0.05f);
  if (tid < kRope) k_pe[static_cast<size_t>(slot) * kRope + tid] = __float2bfloat16_rn((tid & 1) ? 0.02f : -0.02f);
  if (tid < kIdxDim) idx_fp8[static_cast<size_t>(slot) * kIdxDim + tid] = mk(slot ^ 0x9e3779b9u, tid);
  if (tid == 0) {
    uint32_t hs = static_cast<uint32_t>(slot) * 2654435761u;
    idx_sc[slot] = __float2half_rn(0.02f + 0.06f * float((hs >> 16) & 255u) / 255.f);
  }
}

// ---------------------------------------------------------------------------
// RDMA Handshake Helpers (stdin/stdout)
// ---------------------------------------------------------------------------
std::vector<Blob> exchange_stdio(const Blob& local) {
  std::cout << "link " << local.size() << "\n";
  if (!local.empty())
    std::cout.write(reinterpret_cast<const char*>(local.data()), static_cast<std::streamsize>(local.size()));
  std::cout.flush();
  std::vector<Blob> all(kWorld);
  for (auto& b : all) {
    uint32_t n = 0;
    if (!std::cin.read(reinterpret_cast<char*>(&n), 4) || n > 65536)
      throw std::runtime_error("bad v2 RDMA handshake header");
    b.resize(n);
    if (n && !std::cin.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n)))
      throw std::runtime_error("short v2 RDMA handshake body");
  }
  return all;
}

std::unique_ptr<RdmaFabric> open_ring_stdio(int rank, bool bulk, size_t max_bytes,
                                            int cpu, tp::RdmaIdleGate* gate) {
  RdmaFabricConfig cfg;
  cfg.world = kWorld;
  cfg.rank = rank;
  cfg.bulk = bulk;
  cfg.single_stream_pdl = !bulk;
  const char* pdl_env = std::getenv("MIRAGE_GLM53_PDL");
  cfg.use_pdl_attr = (!bulk && pdl_env && pdl_env[0] == '1');
  cfg.max_bytes = max_bytes;
  cfg.slots = 8;
  cfg.devices_per_link = 2;
  cfg.cpu = cpu;
  cfg.progress_timeout = std::chrono::seconds(300);
  if (gate) {
    cfg.idle_gate = gate;
    cfg.idle_nap = std::chrono::milliseconds(50);
    cfg.idle_linger = std::chrono::milliseconds(20);
    cfg.idle_strict = false;
  }
  auto r = create_rdma_fabric(cfg);
  std::vector<std::vector<tp::RdmaAddress>> addrs;
  for (auto& b : exchange_stdio(tp::encode_addresses(r->addresses())))
    addrs.push_back(tp::decode_addresses(b));
  auto plan = tp::plan_ring(addrs, cfg.devices_per_link);
  r->connect(exchange_stdio(r->open(plan, addrs)));
  exchange_stdio({});
  r->start();
  return r;
}

struct EventProf {
  cudaStream_t s = nullptr;
  std::vector<cudaEvent_t> evs;
  std::vector<const char*> labels;
  int n = 0;

  explicit EventProf(cudaStream_t stream, int cap = 4096) : s(stream), evs(cap), labels(cap, nullptr) {
    for (int i = 0; i < cap; ++i) ck(cudaEventCreate(&evs[i]), "prof ev create");
  }
  ~EventProf() {
    for (auto e : evs) cudaEventDestroy(e);
  }
  void start() {
    n = 0;
    ck(cudaEventRecord(evs[0], s), "prof start");
  }
  void mark(const char* name) {
    if (n + 1 >= static_cast<int>(evs.size())) return;
    labels[n] = name;
    ck(cudaEventRecord(evs[++n], s), "prof mark");
  }
  void dump(const char* title, int rank) {
    ck(cudaStreamSynchronize(s), "prof sync");
    if (rank != 0) return;
    std::map<std::string, std::pair<double, int>> agg;
    double total = 0.0;
    for (int i = 0; i < n; ++i) {
      float ms = 0.f;
      ck(cudaEventElapsedTime(&ms, evs[i], evs[i + 1]), "prof elapsed");
      auto& a = agg[labels[i]];
      a.first += ms;
      a.second += 1;
      total += ms;
    }
    std::vector<std::pair<double, std::pair<std::string, int>>> sorted;
    for (auto& [k, v] : agg) sorted.push_back({v.first, {k, v.second}});
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::cerr << "=== PROFILE " << title << " (total=" << std::fixed << std::setprecision(2) << total << " ms) ===\n";
    for (auto& [ms, kv] : sorted) {
      std::cerr << "  " << std::left << std::setw(24) << kv.first
                << std::right << std::setw(8) << std::fixed << std::setprecision(2) << ms << " ms"
                << " (" << std::setw(5) << std::setprecision(1) << (100.0 * ms / std::max(total, 1e-6)) << "%)"
                << "  x" << kv.second << "\n";
    }
    std::cerr << std::flush;
  }
};

// ---------------------------------------------------------------------------
// Complete 93-Layer V2 Engine
// ---------------------------------------------------------------------------
struct EngineV2 {
  int rank = 0;
  int max_ctx = kMaxDsaPos;
  int slots = 3;
  bool use_draft = true;
  int host_pos = 0;

  cudaStream_t stream = nullptr;
  cudaStream_t bulk_stream = nullptr;
  cudaEvent_t ev_main = nullptr;
  cudaEvent_t ev_main1 = nullptr;
  cudaEvent_t ev_bulk = nullptr;
  cudaEvent_t ev_bulk1 = nullptr;
  static constexpr int kMaxAgWaves = 8;
  cudaEvent_t ev_ag[kMaxAgWaves] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t ev_q_ready[2] = {nullptr, nullptr};
  cudaEvent_t ev_mla_send[2] = {nullptr, nullptr};
  cudaEvent_t ev_mla_recv[2] = {nullptr, nullptr};
  cudaEvent_t ev_dq[2] = {nullptr, nullptr};
  cudaEvent_t ev_gm[2] = {nullptr, nullptr};
  PrefillBlas blas;
  V2Arena arena;

  std::vector<V2Layer> stack;
  V2ResWeights out_res;
  const BF* embed_shard = nullptr;
  const BF* lm_head_shard = nullptr;

  std::optional<DFlash2V2> draft;
  DsaScratchV2 dsa_sc;

  tp::RdmaIdleGate idle_gate;
  std::unique_ptr<RdmaFabric> decode_ring;
  std::unique_ptr<RdmaFabric> bulk_ring;

  static constexpr int kMaxDecR = 16;
  float* dec_frame = nullptr;
  float* dec_red_f32 = nullptr;
  float* dec_ar_p1_ss = nullptr;
  float* dec_ar_p1_dot = nullptr;
  float* dec_ar_mix = nullptr;
  float* dec_ar_ss = nullptr;
  unsigned* dec_ar_bar_cnt = nullptr;
  unsigned* dec_ar_bar_gen = nullptr;
  bool use_fused_attnres = true;
  bool use_1cta_attnres = false;
  BF* dec_x = nullptr;
  __half* dec_x_f16 = nullptr;
  BF* dec_qkv = nullptr;
  BF* dec_att = nullptr;
  __half* dec_att_f16 = nullptr;
  BF* dec_gate = nullptr;
  BF* dec_fa = nullptr;
  BF* dec_qa = nullptr;
  __half* dec_qa_f16 = nullptr;
  BF* dec_qb = nullptr;
  BF* dec_kva = nullptr;
  BF* dec_iq = nullptr;
  BF* dec_ik = nullptr;
  float* dec_iw = nullptr;
  BF* dec_sh_g = nullptr;
  __half* dec_sh_g_f16 = nullptr;
  BF* dec_sh_u = nullptr;
  BF* dec_comp_full = nullptr;
  __half* dec_comp_full_f16 = nullptr;
  float* dec_logits_r = nullptr;
  __half* dec_ep_rot = nullptr;
  float* dec_ep_xbias = nullptr;
  BF* dec_ep_mid = nullptr;
  float* dec_ep_val = nullptr;
  BF* dec_taps = nullptr;
  float* dec_vocab_logits = nullptr;
  BF* dec_send = nullptr;
  BF* dec_send2 = nullptr;
  BF* dec_recv = nullptr;
  ArgmaxPair* dec_arg_send = nullptr;
  ArgmaxPair* dec_arg_recv = nullptr;
  EpPlan* d_ep_plan = nullptr;
  int* dec_tr = nullptr;
  float* dec_tw = nullptr;
  int* d_invalid = nullptr;

  BF* kda_raw_buf = nullptr;
  BF* kda_f_buf = nullptr;
  BF* kda_b_buf = nullptr;

  std::vector<uint8_t*> kda_ckpts;
  std::vector<int> ckpt_pos;

  int* d_pos = nullptr;
  int* d_old_pos = nullptr;
  int* d_n_pend = nullptr;
  int* d_n_commit = nullptr;
  int* d_anchor = nullptr;
  int* d_toks = nullptr;
  int* d_pred_ids = nullptr;
  int* d_step_out = nullptr;
  int* d_vstats = nullptr;
  int* d_vparams = nullptr;
  int* d_sub_pos = nullptr;
  SampleParams* d_samp_params = nullptr;
  int* d_draft_q_ids = nullptr;     // [kMaxDecR * kDraftTopK]
  float* d_draft_q_probs = nullptr; // [kMaxDecR * kDraftTopK]
  int* d_acc_flags = nullptr;       // [kMaxDecR]
  int* h_step_out = nullptr;
  bool spec_primed = false;
  bool spec_primed_sampled = false;
  SampleParams spec_primed_sp{0.f, 1.f, 0, 0, 0ULL, 0ULL};
  int spec_primed_anchor = -1;
  int spec_primed_pos = -1;

  uint8_t* prefill_ws_mem = nullptr;

  cudaGraph_t g_ar1_short = nullptr, g_ar1_long = nullptr;
  cudaGraphExec_t gx_ar1_short = nullptr, gx_ar1_long = nullptr;
  cudaGraph_t g_ar1_samp_short = nullptr, g_ar1_samp_long = nullptr;
  cudaGraphExec_t gx_ar1_samp_short = nullptr, gx_ar1_samp_long = nullptr;
  cudaGraph_t g_ver5_short = nullptr, g_ver5_long = nullptr;
  cudaGraphExec_t gx_ver5_short = nullptr, gx_ver5_long = nullptr;
  cudaGraph_t g_ver5_samp_short = nullptr, g_ver5_samp_long = nullptr;
  cudaGraphExec_t gx_ver5_samp_short = nullptr, gx_ver5_samp_long = nullptr;
  cudaGraph_t g_ver5_ext_short = nullptr, g_ver5_ext_long = nullptr;
  cudaGraphExec_t gx_ver5_ext_short = nullptr, gx_ver5_ext_long = nullptr;
  cudaGraph_t g_ver5_ext_samp_short = nullptr, g_ver5_ext_samp_long = nullptr;
  cudaGraphExec_t gx_ver5_ext_samp_short = nullptr, gx_ver5_ext_samp_long = nullptr;
  cudaGraph_t g_ver9_ext_short = nullptr, g_ver9_ext_long = nullptr;
  cudaGraphExec_t gx_ver9_ext_short = nullptr, gx_ver9_ext_long = nullptr;
  cudaGraph_t g_ver9_ext_samp_short = nullptr, g_ver9_ext_samp_long = nullptr;
  cudaGraphExec_t gx_ver9_ext_samp_short = nullptr, gx_ver9_ext_samp_long = nullptr;

  static size_t kda_row_off(int kda_idx, int half, int row_elems) {
    return (static_cast<size_t>(kda_idx) * 2 + half) * kMaxDecR * row_elems;
  }

  EngineV2(const std::string& tp4_dir, const std::string& col_dir, const std::string& exp_dir,
           int r, int cap, int keep, bool speculate)
      : rank(r), max_ctx(cap), slots(keep), use_draft(speculate) {
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    int lo_p = 0, hi_p = 0;
    ck(cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p), "stream prio range");
    ck(cudaStreamCreateWithPriority(&bulk_stream, cudaStreamNonBlocking, hi_p), "create bulk_stream");
    ck(cudaEventCreateWithFlags(&ev_main, cudaEventDisableTiming), "ev_main");
    ck(cudaEventCreateWithFlags(&ev_main1, cudaEventDisableTiming), "ev_main1");
    ck(cudaEventCreateWithFlags(&ev_bulk, cudaEventDisableTiming), "ev_bulk");
    ck(cudaEventCreateWithFlags(&ev_bulk1, cudaEventDisableTiming), "ev_bulk1");
    for (int i = 0; i < kMaxAgWaves; ++i)
      ck(cudaEventCreateWithFlags(&ev_ag[i], cudaEventDisableTiming), "ev_ag");
    for (int i = 0; i < 2; ++i) {
      ck(cudaEventCreateWithFlags(&ev_q_ready[i], cudaEventDisableTiming), "ev_q_ready");
      ck(cudaEventCreateWithFlags(&ev_mla_send[i], cudaEventDisableTiming), "ev_mla_send");
      ck(cudaEventCreateWithFlags(&ev_mla_recv[i], cudaEventDisableTiming), "ev_mla_recv");
      ck(cudaEventCreateWithFlags(&ev_dq[i], cudaEventDisableTiming), "ev_dq");
      ck(cudaEventCreateWithFlags(&ev_gm[i], cudaEventDisableTiming), "ev_gm");
    }
    blas.init(stream);

    const std::set<std::string> skip_v1 = {
        "self_attn.o_proj.q8_weight",
        "self_attn.o_proj.q8_scale",
        "self_attn.o_proj.weight",
        "mlp.down_proj.q8_weight",
        "mlp.down_proj.q8_scale",
        "block_sparse_moe.routed_expert_up_proj.q8_weight",
        "block_sparse_moe.routed_expert_up_proj.q8_scale",
        "block_sparse_moe.shared_experts.down_proj.q6_packed",
        "block_sparse_moe.shared_experts.down_proj.q6_scale",
        "block_sparse_moe.shared_experts.down_proj.q6_bias",
        "block_sparse_moe.shared_experts.down_proj.weight",
    };

    stack.reserve(kLayers);
    int kda_cnt = 0, dsa_cnt = 0;
    for (int l = 0; l < kLayers; ++l) {
      std::string pfx = layer_prefix(l);
      V2Shard base(arena, layer_shard_path(tp4_dir, l), pfx, skip_v1, /*skip_ep_experts=*/(l > 0));
      V2Shard col(arena, col_dir + "/col-l" + std::to_string(l) + ".safetensors", pfx);
      std::string exp_path = exp_dir + "/exp-l" + std::to_string(l) + ".bin";
      stack.emplace_back(base, col, exp_path, l, rank, max_ctx, kda_cnt, dsa_cnt);
      if ((l + 1) % 16 == 0 || l == kLayers - 1)
        std::cerr << "[v2 r" << rank << "] loaded " << (l + 1) << "/93 layers\n";
    }

    {
      V2Shard voc(arena, col_dir + "/vocab.safetensors", "language_model.");
      out_res = V2ResWeights(voc, "model.output_attn_res", "model.norm");
      embed_shard = voc.get<BF>("model.embed_tokens.weight", {kLocalVocab, kHidden});
      lm_head_shard = voc.get<BF>("lm_head.weight", {kLocalVocab, kHidden});
    }

    if (use_draft) {
      draft.emplace();
      draft->rank = rank;
      draft->alloc_scratch(slots);
      load_dflash2_w4(col_dir + "/dflash2.safetensors");
    }

    dsa_sc.alloc(max_ctx, kMaxDecR);
    dec_frame = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kFullFrame);
    dec_red_f32 = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kHidden);
    dec_ar_p1_ss = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kMaxBanks * 7);
    dec_ar_p1_dot = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kMaxBanks * 7);
    dec_ar_mix = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kHidden);
    dec_ar_ss = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * 32);
    dec_ar_bar_cnt = arena.alloc<unsigned>(kMaxDecR);
    dec_ar_bar_gen = arena.alloc<unsigned>(kMaxDecR);
    ck(cudaMemsetAsync(dec_ar_bar_cnt, 0, kMaxDecR * sizeof(unsigned), stream), "zero ar bar_cnt");
    ck(cudaMemsetAsync(dec_ar_bar_gen, 0, kMaxDecR * sizeof(unsigned), stream), "zero ar bar_gen");
    if (const char* env = std::getenv("MIRAGE_K31_ATTNRES_FUSED"); env && env[0] == '0')
      use_fused_attnres = false;
    if (const char* env = std::getenv("MIRAGE_K31_ATTNRES_1CTA"); env && env[0] != '0')
      use_1cta_attnres = true;
    dec_x = arena.alloc<BF>(kMaxDecR * kHidden);
    dec_x_f16 = arena.alloc<__half>(kMaxDecR * kHidden);
    dec_qkv = arena.alloc<BF>(kMaxDecR * 2 * 3 * kLocalWide);
    dec_att = arena.alloc<BF>(kMaxDecR * kLocalWide);
    dec_att_f16 = arena.alloc<__half>(kMaxDecR * kLocalWide);
    dec_gate = arena.alloc<BF>(kMaxDecR * kLocalWide);
    dec_fa = arena.alloc<BF>(kMaxDecR * kDim);
    dec_qa = arena.alloc<BF>(kMaxDecR * kQrank);
    dec_qa_f16 = arena.alloc<__half>(kMaxDecR * kQrank);
    dec_qb = arena.alloc<BF>(kMaxDecR * kLocalHeads * (kDim + kRope));
    dec_kva = arena.alloc<BF>(kMaxDecR * kKvWidth);
    dec_iq = arena.alloc<BF>(kMaxDecR * kIdxHeads * kIdxDim);
    dec_ik = arena.alloc<BF>(kMaxDecR * kIdxDim);
    dec_iw = arena.alloc<float>(kMaxDecR * kIdxHeads);
    dec_sh_g = arena.alloc<BF>(kMaxDecR * kLocalDense);
    dec_sh_g_f16 = arena.alloc<__half>(kMaxDecR * kLocalDense);
    dec_sh_u = arena.alloc<BF>(kMaxDecR * kLocalDense);
    dec_comp_full = arena.alloc<BF>(kMaxDecR * kLatent);
    dec_comp_full_f16 = arena.alloc<__half>(kMaxDecR * kLatent);
    dec_logits_r = arena.alloc<float>(kMaxDecR * kExperts);
    // Wave-6 compact slot_off: total active expert-token pairs <= kMaxDecR * kTop = 256 (100% L2-resident, -85 MiB/rank!).
    dec_ep_rot = arena.alloc<__half>(static_cast<size_t>(kMaxDecR) * kTop * kLatent);
    dec_ep_xbias = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kTop * 32);
    dec_ep_mid = arena.alloc<BF>(static_cast<size_t>(kMaxDecR) * kTop * kLocalInter);
    dec_ep_val = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kTop * kLatent);
    dec_taps = arena.alloc<BF>(static_cast<size_t>(kMaxDecR) * kTapWidth);
    dec_vocab_logits = arena.alloc<float>(static_cast<size_t>(kMaxDecR) * kLocalVocab);
    dec_send = arena.alloc<BF>(kMaxDecR * kHidden);
    dec_send2 = arena.alloc<BF>(kMaxDecR * kHidden);
    dec_recv = arena.alloc<BF>(kWorld * kMaxDecR * kHidden);
    dec_arg_send = arena.alloc<ArgmaxPair>(kMaxDecR);
    dec_arg_recv = arena.alloc<ArgmaxPair>(kWorld * kMaxDecR);
    d_ep_plan = arena.alloc<EpPlan>(1);
    dec_tr = arena.alloc<int>(kMaxDecR * kTop);
    dec_tw = arena.alloc<float>(kMaxDecR * kTop);
    d_invalid = arena.alloc<int>(1);
    ck(cudaMemsetAsync(d_invalid, 0, sizeof(int), stream), "zero invalid");

    kda_raw_buf = arena.alloc<BF>(static_cast<size_t>(kNumKdaLayers) * 2 * kMaxDecR * 3 * kLocalWide);
    kda_f_buf = arena.alloc<BF>(static_cast<size_t>(kNumKdaLayers) * 2 * kMaxDecR * kLocalWide);
    kda_b_buf = arena.alloc<BF>(static_cast<size_t>(kNumKdaLayers) * 2 * kMaxDecR * kLocalHeads);

    kda_ckpts.resize(slots);
    ckpt_pos.assign(slots, -1);
    for (int i = 0; i < slots; ++i)
      kda_ckpts[i] = arena.alloc<uint8_t>(kNumKdaLayers * kKdaStateBytes);

    d_pos = arena.alloc<int>(1);
    d_old_pos = arena.alloc<int>(1);
    d_n_pend = arena.alloc<int>(1);
    d_n_commit = arena.alloc<int>(1);
    d_anchor = arena.alloc<int>(1);
    d_toks = arena.alloc<int>(kMaxDecR);
    d_pred_ids = arena.alloc<int>(kMaxDecR);
    d_step_out = arena.alloc<int>(kMaxDecR);
    d_vstats = arena.alloc<int>(4);
    d_vparams = arena.alloc<int>(4);
    d_sub_pos = arena.alloc<int>(1);
    d_samp_params = arena.alloc<SampleParams>(1);
    d_draft_q_ids = arena.alloc<int>(kMaxDecR * kDraftTopK);
    d_draft_q_probs = arena.alloc<float>(kMaxDecR * kDraftTopK);
    d_acc_flags = arena.alloc<int>(kMaxDecR);
    {
      int vp[4] = {kDraftLen, -1, -1, 0};
      ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "init vparams");
      SampleParams sp0{0.f, 1.f, 0, 0, 0ULL, 0ULL};
      ck(cudaMemcpyAsync(d_samp_params, &sp0, sizeof(sp0), cudaMemcpyHostToDevice, stream), "init samp_params");
      ck(cudaMemsetAsync(d_draft_q_ids, 0xff, kMaxDecR * kDraftTopK * sizeof(int), stream), "init q_ids");
      ck(cudaMemsetAsync(d_draft_q_probs, 0, kMaxDecR * kDraftTopK * sizeof(float), stream), "init q_probs");
      ck(cudaMemsetAsync(d_acc_flags, 0, kMaxDecR * sizeof(int), stream), "init acc_flags");
    }
    ck(cudaHostAlloc(&h_step_out, kMaxDecR * sizeof(int), cudaHostAllocDefault), "pinned step_out");

    prefill_ws_mem = arena.alloc<uint8_t>(kPrefillWsBytes);
    reset_state();
    ck(cudaStreamSynchronize(stream), "init sync");

    // Open dual V2 Turbo RDMA rings (decode: 2 MiB PDL; bulk: 4 MiB split-relay + A2A + RS+AG)!
    decode_ring = open_ring_stdio(rank, /*bulk=*/false, 2048u << 10, -1, &idle_gate);
    bulk_ring = open_ring_stdio(rank, /*bulk=*/true, 4096u << 10, -2, &idle_gate);

    // Precompute constant mask_id embedding once across all 4 ranks!
    if (draft) {
      int mid = kDraftMaskId;
      ck(cudaMemcpyAsync(d_toks, &mid, sizeof(int), cudaMemcpyHostToDevice, stream), "copy mask id");
      glm53_pdl::launch(k_vocab_embed, dim3((kHidden + 1023) / 1024, 1), 256, 0, stream,
                        embed_shard, d_toks, dec_send, 1, rank);
      if (!decode_ring->allreduce_bf16(dec_send, draft->mask_embed, kHidden * sizeof(BF), stream))
        throw std::runtime_error("mask_id embed allreduce failed");
      ck(cudaStreamSynchronize(stream), "mask_id sync");
    }

    // Pre-configure dynamic SMEM attributes BEFORE CUDA Graph capture!
    ensure_dsa_idx_tc_smem(kMaxDecR);
    ensure_dsa_idx_pf_smem(64);
    ensure_dsa_mla_dense2_smem();
    ensure_wy_smem_attr();
    ensure_gu8_smem_attr();

    // Capture short-ctx (<=2048, skips indexer!) & long-ctx (>2048, FP8 TC indexer!) CUDA Graphs!
    capture_graphs();

    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "meminfo");
    std::cerr << "[v2 r" << rank << "] READY (tp4-exp, max_ctx=" << max_ctx
              << ", w8a8=" << blas.use_w8a8
              << ", kda_wy=" << kda_wy_mode_name(kda_wy_mode())
              << ", blas_no_reduced_red=" << blas.disallow_reduced_precision_reduction
              << ", blas_math=0x" << std::hex << static_cast<unsigned>(blas.math_mode) << std::dec
              << ", q8_no_tile=" << blas.disable_q8_tile
              << ", draft=" << use_draft
              << ", cudaFree=" << std::fixed << std::setprecision(2)
              << (free_b / double(1ull << 30)) << " GiB)\n";
  }

  ~EngineV2() {
    auto free_g = [](cudaGraphExec_t& gx, cudaGraph_t& g) {
      if (gx) { cudaGraphExecDestroy(gx); gx = nullptr; }
      if (g) { cudaGraphDestroy(g); g = nullptr; }
    };
    free_g(gx_ar1_short, g_ar1_short);
    free_g(gx_ar1_long, g_ar1_long);
    free_g(gx_ar1_samp_short, g_ar1_samp_short);
    free_g(gx_ar1_samp_long, g_ar1_samp_long);
    free_g(gx_ver5_short, g_ver5_short);
    free_g(gx_ver5_long, g_ver5_long);
    free_g(gx_ver5_samp_short, g_ver5_samp_short);
    free_g(gx_ver5_samp_long, g_ver5_samp_long);
    free_g(gx_ver5_ext_short, g_ver5_ext_short);
    free_g(gx_ver5_ext_long, g_ver5_ext_long);
    free_g(gx_ver5_ext_samp_short, g_ver5_ext_samp_short);
    free_g(gx_ver5_ext_samp_long, g_ver5_ext_samp_long);
    free_g(gx_ver9_ext_short, g_ver9_ext_short);
    free_g(gx_ver9_ext_long, g_ver9_ext_long);
    free_g(gx_ver9_ext_samp_short, g_ver9_ext_samp_short);
    free_g(gx_ver9_ext_samp_long, g_ver9_ext_samp_long);
    if (h_step_out) cudaFreeHost(h_step_out);
    for (auto& l : stack)
      if (l.dsa) l.dsa->cache.free_all();
    if (draft) {
      draft->fc.free_all();
      draft->lm_head_w4.free_all();
      for (auto& dl : draft->layers) dl.free_w4();
      for (void* p : draft->raw_allocs) cudaFree(p);
    }
    dsa_sc.free_all();
    blas.destroy();
    for (int i = 0; i < 2; ++i) {
      if (ev_q_ready[i]) cudaEventDestroy(ev_q_ready[i]);
      if (ev_mla_send[i]) cudaEventDestroy(ev_mla_send[i]);
      if (ev_mla_recv[i]) cudaEventDestroy(ev_mla_recv[i]);
      if (ev_dq[i]) cudaEventDestroy(ev_dq[i]);
      if (ev_gm[i]) cudaEventDestroy(ev_gm[i]);
    }
    for (int i = 0; i < kMaxAgWaves; ++i)
      if (ev_ag[i]) cudaEventDestroy(ev_ag[i]);
    if (ev_bulk1) cudaEventDestroy(ev_bulk1);
    if (ev_bulk) cudaEventDestroy(ev_bulk);
    if (ev_main1) cudaEventDestroy(ev_main1);
    if (ev_main) cudaEventDestroy(ev_main);
    if (bulk_stream) cudaStreamDestroy(bulk_stream);
    if (stream) cudaStreamDestroy(stream);
  }

  void load_dflash2_w4(const std::string& path) {
    Reader r(path);
    auto load_bf_perm = [&](const std::string& name, std::vector<int64_t> shape) -> const BF* {
      check(r, name, "BF16", shape, sizeof(BF));
      size_t nbytes = r.info(name).nbytes();
      std::vector<char> host(nbytes);
      r.read_raw(name, host.data());
      void* d = nullptr;
      ck(cudaMalloc(&d, nbytes), "df perm alloc");
      ck(cudaMemcpyAsync(d, host.data(), nbytes, cudaMemcpyHostToDevice, stream), "df perm H2D");
      draft->raw_allocs.push_back(d);
      return static_cast<const BF*>(d);
    };
    auto load_w4 = [&](W4Linear& dst, const std::string& name, int rows, int cols) {
      check(r, name, "BF16", {rows, cols}, sizeof(BF));
      size_t nbytes = static_cast<size_t>(rows) * cols * sizeof(BF);
      std::vector<char> host(nbytes);
      r.read_raw(name, host.data());
      BF* tmp = nullptr;
      ck(cudaMalloc(&tmp, nbytes), "df tmp alloc");
      ck(cudaMemcpyAsync(tmp, host.data(), nbytes, cudaMemcpyHostToDevice, stream), "df tmp H2D");
      dst.build_from_bf16(tmp, rows, cols, stream);
      ck(cudaStreamSynchronize(stream), "df w4 quant sync");
      cudaFree(tmp);
    };

    load_w4(draft->fc, "fc.weight", kHidden, kLocalTapWidth);
    draft->lm_head_w4.build_from_bf16(lm_head_shard, kLocalVocab, kHidden, stream);
    draft->sel_proj = load_bf_perm("candidate_selector.hidden_projection.weight", {kDraftSelRank, kHidden});
    draft->hn = load_bf_perm("hidden_norm.weight", {kHidden});
    draft->norm = load_bf_perm("norm.weight", {kHidden});
    draft->pred = load_bf_perm("candidate_selector.predecessor_codebook", {kVocab, kDraftSelRank});
    draft->succ = load_bf_perm("candidate_selector.successor_codebook", {kVocab, kDraftSelRank});

    draft->layers.resize(kDraftLayers);
    for (int i = 0; i < kDraftLayers; ++i) {
      std::string p = "layers." + std::to_string(i) + ".";
      auto& dl = draft->layers[i];
      load_w4(dl.att_kp, p + "attention_conv.kernel_projection.weight", kDraftCoefs, kHidden);
      load_w4(dl.mlp_kp, p + "mlp_conv.kernel_projection.weight", kDraftCoefs, kHidden);
      load_w4(dl.qa, p + "self_attn.q_a_proj.weight", kQrank, kHidden);
      load_w4(dl.qb, p + "self_attn.q_b_proj.weight", kLocalHeads * (kDim + kRope), kQrank);
      load_w4(dl.kva, p + "self_attn.kv_a_proj_with_mqa.weight", kKvWidth, kHidden);
      load_w4(dl.o, p + "self_attn.o_proj.weight", kHidden, kLocalWide);
      load_w4(dl.gate, p + "mlp.gate_proj.weight", kDraftLocalFf, kHidden);
      load_w4(dl.up, p + "mlp.up_proj.weight", kDraftLocalFf, kHidden);
      load_w4(dl.down, p + "mlp.down_proj.weight", kHidden, kDraftLocalFf);
      dl.att_base = load_bf_perm(p + "attention_conv.base_kernel", {2, 2, kHidden});
      dl.mlp_base = load_bf_perm(p + "mlp_conv.base_kernel", {2, 2, kHidden});
      dl.kvb = load_bf_perm(p + "self_attn.kv_b_proj.weight", {kLocalHeads * 2 * kDim, kCdim});
      dl.in_ln = load_bf_perm(p + "input_layernorm.weight", {kHidden});
      dl.post_ln = load_bf_perm(p + "post_attention_layernorm.weight", {kHidden});
      dl.qn = load_bf_perm(p + "self_attn.q_a_layernorm.weight", {kQrank});
      dl.kvn = load_bf_perm(p + "self_attn.kv_a_layernorm.weight", {kCdim});
    }
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
  }

  void reset_state() {
    for (auto& l : stack)
      if (l.kda) ck(cudaMemsetAsync(l.kda->state, 0, kKdaStateBytes, stream), "kda reset");
    std::fill(ckpt_pos.begin(), ckpt_pos.end(), -1);
    host_pos = 0;
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    ck(cudaMemsetAsync(d_pos, 0, sizeof(int), stream), "pos zero");
    ck(cudaMemsetAsync(d_n_pend, 0, sizeof(int), stream), "npend zero");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "vstats zero");
    ck(cudaMemsetAsync(d_invalid, 0, sizeof(int), stream), "invalid zero");
  }

  void flush_kda_pending() {
    int np = 0;
    ck(cudaMemcpyAsync(&np, d_n_pend, sizeof(int), cudaMemcpyDeviceToHost, stream), "read npend");
    ck(cudaStreamSynchronize(stream), "sync npend");
    if (np <= 0) return;
    for (auto& l : stack) {
      if (!l.kda) continue;
      auto& k = *l.kda;
      BF* raw_p = kda_raw_buf + kda_row_off(k.kda_idx, 0, 3 * kLocalWide);
      BF* f_p = kda_f_buf + kda_row_off(k.kda_idx, 0, kLocalWide);
      BF* b_p = kda_b_buf + kda_row_off(k.kda_idx, 0, kLocalHeads);
      ck(mirage_glm53_kda_conv_span(nullptr, raw_p, nullptr, np, 3 * kLocalWide,
                                    k.conv_state, k.conv_w, dec_qkv, 1, nullptr, stream),
         "flush conv");
      ck(mirage_glm53_kda_recurrent_span(dec_qkv, 3 * kLocalWide, kLocalHeads,
                                         nullptr, f_p, kLocalWide, nullptr, b_p, kLocalHeads,
                                         k.dt, k.alog, -5.f, k.state, dec_att, kLocalWide,
                                         nullptr, np, 1, nullptr, stream),
         "flush rec");
    }
    ck(cudaMemsetAsync(d_n_pend, 0, sizeof(int), stream), "clear npend");
  }

  void snapshot(int slot, bool save) {
    if (slot < 0 || slot >= slots) throw std::invalid_argument("bad snapshot slot");
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    flush_kda_pending();
    if (!save && (ckpt_pos[slot] < 0 || ckpt_pos[slot] > host_pos))
      throw std::invalid_argument("stale snapshot slot");
    int kidx = 0;
    for (auto& l : stack) {
      if (!l.kda) continue;
      uint8_t* dst = kda_ckpts[slot] + static_cast<size_t>(kidx++) * kKdaStateBytes;
      void* src = l.kda->state;
      ck(cudaMemcpyAsync(save ? dst : src, save ? src : dst, kKdaStateBytes,
                         cudaMemcpyDeviceToDevice, stream),
         "kda ckpt");
    }
    if (draft) draft->checkpoint(slot, save, stream);
    if (save) {
      ckpt_pos[slot] = host_pos;
    } else {
      host_pos = ckpt_pos[slot];
      ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "restore pos");
      for (int& p : ckpt_pos)
        if (p > host_pos) p = -1;
    }
  }

  // Wave-6J Single-Launch 7-CTA Fused Decode RDMA Collect + Phase-0 Overlapped AttnRes (optional pre-staged RDMA!)
  void launch_rdma_attn_res_dec(int R, const BF* send_ptr, int bank, bool fresh, int count,
                                const V2ResWeights& rw, BF* tap_dst, int tap_stride, bool need_f16,
                                bool already_staged = false) {
    auto& ring = *decode_ring;
    const size_t bytes = static_cast<size_t>(R) * kHidden * sizeof(BF);
    if (!already_staged && !ring.allreduce_bf16_to_f32_begin(send_ptr, bytes, stream))
      throw std::runtime_error("rdma attn_res begin failed");
    if (use_1cta_attnres && R <= kMaxDecR) {
      glm53_pdl::launch(k_v2_attn_res_1cta, dim3(R), 448, 0, stream,
                        send_ptr, ring.dev_view(), R, dec_frame, kFullFrame,
                        bank, fresh, count, rw.proj, rw.norm, rw.gamma,
                        dec_x, need_f16 ? dec_x_f16 : static_cast<__half*>(nullptr),
                        tap_dst, tap_stride);
      if (!ring.end_fused(stream))
        throw std::runtime_error("rdma attn_res end_fused failed");
      return;
    }
    if (use_fused_attnres && R <= 9) {
      glm53_pdl::launch(k_v2_attn_res_fused, dim3(7, R), 128, 0, stream,
                        send_ptr, ring.dev_view(), R, dec_frame, kFullFrame,
                        bank, fresh, count, rw.proj, rw.norm, rw.gamma,
                        dec_ar_p1_ss, dec_ar_p1_dot, dec_ar_ss,
                        dec_ar_bar_cnt, dec_ar_bar_gen,
                        dec_x, need_f16 ? dec_x_f16 : static_cast<__half*>(nullptr),
                        tap_dst, tap_stride);
      if (!ring.end_fused(stream))
        throw std::runtime_error("rdma attn_res end_fused failed");
      return;
    }
    glm53_pdl::launch(k_v2_collect_attn_res_p1, dim3(7, count, R), 128, 0, stream,
                      send_ptr, ring.dev_view(), R, dec_frame, kFullFrame,
                      bank, fresh, count, rw.proj, rw.norm, dec_ar_p1_ss, dec_ar_p1_dot);
    if (!ring.end_fused(stream))
      throw std::runtime_error("rdma attn_res end_fused failed");
    glm53_pdl::launch(k_attn_res_p2, dim3(28, R), 128, 0, stream,
                      dec_frame, kFullFrame, count, dec_ar_p1_ss, dec_ar_p1_dot, dec_ar_mix, dec_ar_ss,
                      tap_dst, tap_stride, R);
    glm53_pdl::launch(k_attn_res_p3, dim3(28, R), 128, 0, stream,
                      dec_ar_mix, dec_ar_ss, rw.gamma,
                      dec_x, need_f16 ? dec_x_f16 : static_cast<__half*>(nullptr), R);
  }

  // -------------------------------------------------------------------------
  // Core Decode / Verify Step Builder (100% Single-Stream CUDA-Graph-Capturable!)
  // -------------------------------------------------------------------------
  void record_step(int R, bool verify, bool short_ctx = false, EventProf* prof = nullptr,
                   std::vector<std::vector<float>>* dbg_rows = nullptr,
                   bool sampled = false, bool ext_draft = false) {
    auto PM = [&](const char* lbl) { if (prof) prof->mark(lbl); };
    auto& ring = *decode_ring;
    const int commit_all = verify ? 0 : 1;
    auto capture_dbg = [&](int cur_bank) {
      if (!dbg_rows) return;
      ck(cudaStreamSynchronize(stream), "dbg sync");
      std::vector<float> fv(static_cast<size_t>(R) * kHidden);
      for (int r = 0; r < R; ++r)
        ck(cudaMemcpy(fv.data() + static_cast<size_t>(r) * kHidden,
                      dec_frame + static_cast<size_t>(r) * kFullFrame + static_cast<size_t>(cur_bank) * kHidden,
                      kHidden * sizeof(float), cudaMemcpyDeviceToHost), "dbg D2H");
      dbg_rows->push_back(std::move(fv));
    };

    // 1. Vocab-sharded embed -> Fused RDMA Collect + dec_frame[r][0] + Multi-CTA Layer-0 Pre-Attn Norm!
    glm53_pdl::launch(k_vocab_embed, dim3((kHidden + 1023) / 1024, R), 256, 0, stream,
                      embed_shard, d_toks, dec_send, R, rank);
    launch_rdma_attn_res_dec(R, dec_send, 0, true, 1, stack[0].before_attn, nullptr, 0, true);
    PM("embed+rdma");
    capture_dbg(0);

    // 2. All 93 layers
    for (int li = 0; li < kLayers; ++li) {
      const auto& ly = stack[li];
      const int bank = blocks_for(li + 1);

      // 2a. Attention (KDA or DCP=4 FP8 DSA) — `dec_x` & `dec_x_f16` are ALREADY ready!
      bool attn_staged = false;
      if (ly.kda) {
        const auto& k = *ly.kda;
        BF* raw_pend = kda_raw_buf + kda_row_off(k.kda_idx, 0, 3 * kLocalWide);
        BF* raw_new = kda_raw_buf + kda_row_off(k.kda_idx, 1, 3 * kLocalWide);
        BF* f_pend = kda_f_buf + kda_row_off(k.kda_idx, 0, kLocalWide);
        BF* f_new = kda_f_buf + kda_row_off(k.kda_idx, 1, kLocalWide);
        BF* b_pend = kda_b_buf + kda_row_off(k.kda_idx, 0, kLocalHeads);
        BF* b_new = kda_b_buf + kda_row_off(k.kda_idx, 1, kLocalHeads);

        detail::MultiSeg segs[6] = {
            {k.q.w8, k.q.sc, kLocalWide, raw_new, 3 * kLocalWide, 1, 0, 0},
            {k.k.w8, k.k.sc, kLocalWide, raw_new + kLocalWide, 3 * kLocalWide, 1, 0, 0},
            {k.v.w8, k.v.sc, kLocalWide, raw_new + 2 * kLocalWide, 3 * kLocalWide, 1, 0, 0},
            {k.g.w8, k.g.sc, kLocalWide, dec_gate, kLocalWide, 1, 0, 0},
            {k.b.bf, nullptr, kLocalHeads, b_new, kLocalHeads, 0, 0, 0},
            {k.fa.bf, nullptr, kDim, dec_fa, kDim, 0, 0, 0},
        };
        gemv_multi(dec_x, dec_x_f16, kHidden, R, kHidden, segs, 6, stream);
        k.fb.gemv_bf(dec_fa, kDim, R, f_new, kLocalWide, false, false, stream);
        PM("kda_in_gemv");

        ck(mirage_glm53_kda_conv_span(raw_pend, raw_new, d_n_pend, R, 3 * kLocalWide,
                                      k.conv_state, k.conv_w, dec_qkv, commit_all, nullptr, stream),
           "kda_conv_span");
        ck(mirage_glm53_kda_recurrent_span(dec_qkv, 3 * kLocalWide, kLocalHeads,
                                           f_pend, f_new, kLocalWide, b_pend, b_new, kLocalHeads,
                                           k.dt, k.alog, -5.f, k.state, dec_att, kLocalWide,
                                           d_n_pend, R, commit_all, nullptr, stream),
           "kda_recurrent_span");
        glm53_pdl::launch(k_kda_gate_rows_bf16, dim3(kLocalHeads / 8, R), 256, 0, stream,
                          dec_att, dec_gate, k.o_norm, dec_att, dec_att_f16, R);
        PM("kda_state");
        attn_staged = k.o.gemv_stage(dec_att, dec_att_f16, kLocalWide, R, dec_send, kHidden, false, ring, stream);
        PM("kda_oproj");
      } else {
        const auto& d = *ly.dsa;
        // Wave-6 Zero-Exposed-RDMA DSA Decode: 3-way d.g split + q_abs overlapped with Indexer + a2a overlapped with d.g!
        // Part 0: Sharded [qa(384), kva(144), ik(32), iw(8)] -> Fused GEMV + 1.14 KB AllGather OVERLAPPED with d.g[0..511]!
        detail::MultiSeg dsa_sh[4] = {
            {d.qa.w8, d.qa.sc, kDsaInLocQa, dec_send, kDsaInPackW, 1, 0, 0},
            {d.kva.w8, d.kva.sc, kDsaInLocKva, dec_send + kDsaInLocQa, kDsaInPackW, 1, 0, 0},
            {d.ik.bf, nullptr, kDsaInLocIk, dec_send + kDsaInLocQa + kDsaInLocKva, kDsaInPackW, 0, 0, 0},
            {d.iw.bf, nullptr, kDsaInLocIw, dec_send + kDsaInLocQa + kDsaInLocKva + kDsaInLocIk, kDsaInPackW, 0, 0, 0},
        };
        const int n_sh = short_ctx ? 3 : 4;
        const size_t dsa_in_bytes = static_cast<size_t>(R) * kDsaInPackW * sizeof(BF);
        if (!gemv_multi_stage(dec_x, dec_x_f16, kHidden, R, kHidden, dsa_sh, n_sh, kDsaInPackW, ring, stream)) {
          if (!ring.gather_begin_no_own(dec_send, dsa_in_bytes, stream))
            throw std::runtime_error("DSA in gather_begin failed");
        }
        d.g.gemv_slice(dec_x, dec_x_f16, kHidden, R, 0, 512, dec_gate, kLocalWide, false, false, stream);
        glm53_pdl::launch(k_v2_collect_unpack_dsa_in_norm, dim3(R), 256, 0, stream,
                          dec_send, ring.dev_view(), d.qn, dec_qa, dec_qa_f16,
                          dec_kva, dec_ik, short_ctx ? static_cast<float*>(nullptr) : dec_iw, R);
        if (!ring.end_fused(stream))
          throw std::runtime_error("DSA in end_fused failed");
        if (short_ctx) {
          d.qb.gemv(dec_qa, dec_qa_f16, kQrank, R, dec_qb, kLocalHeads * (kDim + kRope), false, false, stream);
        } else {
          // Sharded iq_loc(1024) -> Fused GEMV + 2 KB AllGather OVERLAPPED with d.qb + fused collect-unpack!
          constexpr int kLocIq = (kIdxHeads * kIdxDim) / kWorld;
          const size_t iq_bytes = static_cast<size_t>(R) * kLocIq * sizeof(BF);
          if (!d.iq.gemv_stage(dec_qa, nullptr, kQrank, R, dec_send, kLocIq, false, ring, stream)) {
            if (!ring.gather_begin_no_own(dec_send, iq_bytes, stream))
              throw std::runtime_error("DSA iq gather_begin failed");
          }
          d.qb.gemv(dec_qa, dec_qa_f16, kQrank, R, dec_qb, kLocalHeads * (kDim + kRope), false, false, stream);
          glm53_pdl::launch(k_v2_collect_unpack_dsa_iq, dim3(kWorld, R), 128, 0, stream,
                            dec_send, ring.dev_view(), dec_iq, R);
          if (!ring.end_fused(stream))
            throw std::runtime_error("DSA iq end_fused failed");
        }
        PM("dsa_in_gemv");

        const size_t qabs_bytes = static_cast<size_t>(R) * kLocalHeads * kKvWidth * sizeof(BF);
        if (short_ctx) {
          if (!ring.begin_fused(stream))
            throw std::runtime_error("DSA q_abs begin_fused failed");
          glm53_pdl::launch(k_dsa_q_absorb_q8_stage, dim3(2, kLocalHeads, R), 256, 0, stream,
                            dec_qb, d.kvb.w8, d.kvb.sc, R, dsa_sc.q_abs_all, ring.dev_view());
          PM("dsa_q_absorb");
          d.g.gemv_slice(dec_x, dec_x_f16, kHidden, R, 512, 1024, dec_gate, kLocalWide, false, false, stream);
          glm53_pdl::launch(k_dsa_store_dcp_fp8, dim3(R), 256, 0, stream,
                            dec_kva, d.kvn, dec_ik, d.ikn, d.ikb, d_pos, R, rank, d.cache.local_cap,
                            d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe,
                            d.cache.idx_fp8, d.cache.idx_sc, 0);
          glm53_pdl::launch(k_dsa_short_ids, dim3(R), 256, 0, stream,
                            d_pos, R, rank, dsa_sc.final_ids, dsa_sc.final_count);
          if (!ring.gather_end(dsa_sc.q_abs_local, dsa_sc.q_abs_all, qabs_bytes, stream))
            throw std::runtime_error("DSA q_abs gather_end failed");
          PM("rdma_dsa_q+dg1");
        } else {
          glm53_pdl::launch(k_dsa_store_dcp_fp8, dim3(R), 256, 0, stream,
                            dec_kva, d.kvn, dec_ik, d.ikn, d.ikb, d_pos, R, rank, d.cache.local_cap,
                            d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe,
                            d.cache.idx_fp8, d.cache.idx_sc, 0);
          if (!ring.begin_fused(stream))
            throw std::runtime_error("DSA q_abs begin_fused failed");
          glm53_pdl::launch(k_dsa_q_absorb_q8_stage, dim3(2, kLocalHeads, R), 256, 0, stream,
                            dec_qb, d.kvb.w8, d.kvb.sc, R, dsa_sc.q_abs_all, ring.dev_view());
          PM("dsa_store+qabs");
          // OVERLAP q_abs gather (27.6 / 138 KB) across the ENTIRE Indexer + local Top-2048 -> 0 us exposed wait!
          glm53_pdl::launch(k_dsa_quant_iq_fp8, dim3(kIdxHeads, R), 128, 0, stream,
                            dec_iq, dec_iw, d_pos, R, dsa_sc.iq_fp8, dsa_sc.iw_sc, dsa_sc.coarse_hist, 0);
          if (R == 1) {
            glm53_pdl::launch(k_dsa_idx_v6_r1, dim3(192), 128, 0, stream,
                              dsa_sc.iq_fp8, dsa_sc.iw_sc, d.cache.idx_fp8, d.cache.idx_sc,
                              d_pos, rank, dsa_sc.scores, dsa_sc.coarse_hist);
          } else if (R == 5) {
            glm53_pdl::launch(k_dsa_idx_v6<5>, dim3(192), 160, 0, stream,
                              dsa_sc.iq_fp8, dsa_sc.iw_sc, d.cache.idx_fp8, d.cache.idx_sc,
                              d_pos, rank, dsa_sc.scores, dsa_sc.score_stride, dsa_sc.coarse_hist);
          } else if (R == 9) {
            glm53_pdl::launch(k_dsa_idx_v6<9>, dim3(192), 9 * 32, 0, stream,
                              dsa_sc.iq_fp8, dsa_sc.iw_sc, d.cache.idx_fp8, d.cache.idx_sc,
                              d_pos, rank, dsa_sc.scores, dsa_sc.score_stride, dsa_sc.coarse_hist);
          } else {
            glm53_pdl::launch(k_dsa_index_score_fp8_tc, dim3(144), 128, dsa_idx_tc_smem(R), stream,
                              dsa_sc.iq_fp8, dsa_sc.iw_sc, d.cache.idx_fp8, d.cache.idx_sc,
                              d_pos, R, rank, dsa_sc.scores, dsa_sc.score_stride, dsa_sc.coarse_hist);
          }
          PM("dsa_idx_score");
          glm53_pdl::launch(k_dsa_top2048_find_cut, dim3(R), 256, 0, stream,
                            dsa_sc.coarse_hist, d_pos, R, rank, dsa_sc.cut_bin, dsa_sc.gt_cnt,
                            dsa_sc.cand_count, dsa_sc.eq_cnt, 0);
          glm53_pdl::launch(k_dsa_top2048_compact, dim3(48, R), 256, 0, stream,
                            dsa_sc.scores, dsa_sc.score_stride, d_pos, R, rank, dsa_sc.cut_bin,
                            dsa_sc.send_scores, dsa_sc.cand_ids, dsa_sc.cand_scores, dsa_sc.cand_count,
                            dsa_sc.eq_ids, dsa_sc.eq_scores, dsa_sc.eq_cnt, 0);
          glm53_pdl::launch(k_dsa_top2048_finalize, dim3(R), 512, 0, stream,
                            dsa_sc.scores, dsa_sc.score_stride, d_pos, R, rank, dsa_sc.cut_bin,
                            dsa_sc.eq_ids, dsa_sc.eq_scores, dsa_sc.eq_cnt,
                            dsa_sc.send_scores, dsa_sc.cand_ids, dsa_sc.cand_scores, dsa_sc.cand_count, 0);
          if (!ring.gather_end(dsa_sc.q_abs_local, dsa_sc.q_abs_all, qabs_bytes, stream))
            throw std::runtime_error("DSA q_abs gather_end failed");
          PM("dsa_top_loc+qend");
          // OVERLAP top2048 gather (4 / 20 KB) with d.g[512..1279] + fused collect-merge!
          const size_t top_bytes = static_cast<size_t>(R) * kWindow * sizeof(__half);
          if (!ring.gather_begin_no_own(dsa_sc.send_scores, top_bytes, stream))
            throw std::runtime_error("DSA top2048 gather_begin failed");
          d.g.gemv_slice(dec_x, dec_x_f16, kHidden, R, 512, 768, dec_gate, kLocalWide, false, false, stream);
          glm53_pdl::launch(k_dsa_global_top2048_rdma, dim3(R), 512, 0, stream,
                            dsa_sc.send_scores, ring.dev_view(), dsa_sc.cand_ids, dsa_sc.cand_count,
                            d_pos, R, dsa_sc.final_ids, dsa_sc.final_count);
          if (!ring.end_fused(stream))
            throw std::runtime_error("DSA top2048 end_fused failed");
          PM("rdma_dsa_top+dg1");
        }

        // Wave-5 Register-Resident-Q FlashMLA V5 (28.5 KB SMEM -> 2 CTAs/SM, unified 4 splits -> 0.00e+00 parity!)
        const int mla_splits = kMlaSplit;
        glm53_pdl::launch(k_dsa_flash_mla_fp8_split2_v5, dim3(mla_splits, kHeads / 32, R), 256, kMlaV5Smem, stream,
                          dsa_sc.q_abs_all, R, mla_splits, d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe,
                          dsa_sc.final_ids, dsa_sc.final_count,
                          dsa_sc.part_m, dsa_sc.part_l, dsa_sc.part_o);
        // Wave-6L Fused split merge + direct A2A RDMA stage + doorbell OVERLAPPED with d.g + fused collect-merge!
        if (!ring.begin_fused(stream))
          throw std::runtime_error("DSA DCP O+LSE begin_fused failed");
        glm53_pdl::launch(k_dsa_merge_local_splits_a2a_stage, dim3(kHeads, R), 256, 0, stream,
                          dsa_sc.part_m, dsa_sc.part_l, dsa_sc.part_o, R, mla_splits, dsa_sc.dcp_send, ring.dev_view());
        PM("dsa_flash_mla");
        if (short_ctx)
          d.g.gemv_slice(dec_x, dec_x_f16, kHidden, R, 1536, 1536, dec_gate, kLocalWide, false, false, stream);
        else
          d.g.gemv_slice(dec_x, dec_x_f16, kHidden, R, 1280, 1792, dec_gate, kLocalWide, false, false, stream);
        glm53_pdl::launch(k_dsa_dcp_merge_ranks_a2a_rdma, dim3(kLocalHeads, R), 256, 0, stream,
                          dsa_sc.dcp_send, ring.dev_view(), R, dsa_sc.o_merged);
        if (!ring.end_fused(stream))
          throw std::runtime_error("DSA DCP O+LSE end_fused failed");
        PM("rdma_dsa_o+dg2");
        glm53_pdl::launch(k_dsa_expand_gate_q8, dim3(kLocalWide / 8, R), 256, 0, stream,
                          dsa_sc.o_merged, d.kvb.w8, d.kvb.sc, dec_gate, R, dec_att,
                          d.o.w8 ? dec_att_f16 : static_cast<__half*>(nullptr));
        PM("dsa_expand");
        attn_staged = d.o.gemv_stage(dec_att, dec_att_f16, kLocalWide, R, dec_send, kHidden, false, ring, stream);
        PM("dsa_oproj");
      }

      // Wave-6J Fused Attention RDMA Collect + Pre-MLP AttnRes + RMSNorm (dual BF16 + FP16!)
      launch_rdma_attn_res_dec(R, dec_send, bank, (li % 12) == 0, bank + 1, ly.before_mlp, nullptr, 0, true, attn_staged);
      PM("rdma+mlp_res");
      capture_dbg(bank);

      // 2b. FFN (Dense L0 or TP=4 MoE L1..92)
      BF* ffn_send_ptr = dec_send;
      bool ffn_staged = false;
      if (ly.dense) {
        const auto& dm = *ly.dense;
        detail::MultiSeg dsegs[2] = {
            {dm.gate.w8, dm.gate.sc, kLocalDense, dec_sh_g, kLocalDense, 1, 0, 0},
            {dm.up.w8, dm.up.sc, kLocalDense, dec_sh_u, kLocalDense, 1, 0, 0},
        };
        gemv_multi(dec_x, dec_x_f16, kHidden, R, kHidden, dsegs, 2, stream);
        glm53_pdl::launch(k_situ_bf16, dim3((R * kLocalDense + 1023) / 1024), 256, 0, stream,
                          dec_sh_g, dec_sh_u, R * kLocalDense, dec_sh_g_f16);
        ffn_staged = dm.down.gemv_stage(dec_sh_g, dec_sh_g_f16, kLocalDense, R, dec_send, kHidden, false, ring, stream);
        PM("dense_mlp");
      } else {
        const auto& m = *ly.moe;
        constexpr int kCrWidth = CrRow::words;
        // 1) Fused Compress + Router + RDMA Stage -> OVERLAP rdma_moe_cr with fused q6_gate_up_situ + fused collect+route!
        detail::MultiSeg cr[2] = {
            {m.compress.w8, m.compress.sc, kLocalLatent, dec_send, kCrWidth, 1, 0, 0},
            {m.router.bf, nullptr, kLocalExperts, dec_send + kLocalLatent, CrRow::float_stride, 0, 1, 0},
        };
        const size_t cr_bytes = static_cast<size_t>(R) * kCrWidth * sizeof(BF);
        if (!gemv_multi_stage<true>(dec_x, dec_x_f16, kHidden, R, kHidden, cr, 2, kCrWidth, ring, stream)) {
          PM("moe_cr_gemv");
          if (!ring.gather_begin_no_own(dec_send, cr_bytes, stream))
            throw std::runtime_error("MoE cr gather_begin failed");
        } else {
          PM("moe_cr_gemv");
        }
        q6_gate_up_situ(dec_x_f16, kHidden, R, kHidden,
                        m.gate.packed, m.gate.sc, m.gate.bs,
                        m.up.packed, m.up.sc, m.up.bs,
                        dec_sh_g, dec_sh_g_f16, dec_sh_u, kLocalShared, stream);
        if (R == 1) {
          glm53_pdl::launch(k_v2_collect_cr_route_r1, dim3(1), 256, 0, stream,
                            dec_send, ring.dev_view(), m.bias, dec_comp_full, d_ep_plan, d_invalid);
        } else {
          glm53_pdl::launch(k_v2_collect_cr_route_rows, dim3(R), 256, 0, stream,
                            dec_send, ring.dev_view(), m.bias, R, dec_comp_full, dec_tr, dec_tw, d_invalid);
        }
        if (!ring.end_fused(stream))
          throw std::runtime_error("MoE cr end_fused failed");
        PM("moe_sh_gu+rdma_cr");

        // 2) Wave-6R Coalesced 4-Warp Rotate + High-Occupancy GU (`s1_coal` R=1 / `coal_r5` R=5) + DN + EP Stage!
        const int max_active = std::min(R * kTop, 256);
        if (R > 1) {
          glm53_pdl::launch(k_route_pack_plan, dim3(1), 256, 0, stream,
                            dec_tr, dec_tw, R, d_ep_plan);
        }
        glm53_pdl::launch(k_rotate_tp_f16_v6<false>, dim3(kLatent / 512, max_active), 128, 0, stream,
                          m.tables, d_ep_plan, dec_comp_full, dec_ep_rot, dec_ep_xbias);
        if (R == 1) {
          glm53_pdl::launch(k_jangt_gu_s1_coal<2, 2, 8, 4, false>, dim3(kLocalInter / 16, max_active), 256, 0, stream,
                            m.tables, d_ep_plan, dec_ep_rot, dec_ep_xbias, dec_ep_mid);
        } else if (R <= 5) {
          glm53_pdl::launch(k_jangt_gu_coal_r5<5, 4, 2, 4, 6, false>, dim3(kLocalInter / 16, max_active), 128, 0, stream,
                            m.tables, d_ep_plan, dec_ep_rot, dec_ep_xbias, dec_ep_mid);
        } else if (R <= 9) {
          glm53_pdl::launch(k_jangt_gu_coal_r5<9, 4, 2, 4, 4, false>, dim3(kLocalInter / 16, max_active), 128, 0, stream,
                            m.tables, d_ep_plan, dec_ep_rot, dec_ep_xbias, dec_ep_mid);
        } else {
          glm53_pdl::launch(k_jangt_tp4_gate_up_v5, dim3(kLocalInter / 4, max_active), 128, 0, stream,
                            m.tables, d_ep_plan, dec_ep_rot, dec_ep_xbias, dec_ep_mid);
        }
        if (R == 1) {
          glm53_pdl::launch(k_jangt_dn_v9_frot<1, 4, 2, 8, 4>, dim3(kLatent / 128, max_active), 256, 0, stream,
                            m.tables, d_ep_plan, dec_ep_mid, dec_ep_val);
        } else if (R <= 5) {
          glm53_pdl::launch(k_jangt_dn_v9_frot<5, 8, 2, 8, 4>, dim3(kLatent / 256, max_active), 256, 0, stream,
                            m.tables, d_ep_plan, dec_ep_mid, dec_ep_val);
        } else if (R <= 9) {
          glm53_pdl::launch(k_jangt_dn_v9_frot<9, 8, 2, 8, 2>, dim3(kLatent / 256, max_active), 256, 0, stream,
                            m.tables, d_ep_plan, dec_ep_mid, dec_ep_val);
        } else {
          glm53_pdl::launch(k_rotate_tp_f16_v6<true>, dim3((kLocalInter / 128 + 3) / 4, max_active), 128, 0, stream,
                            m.tables, d_ep_plan, dec_ep_mid, dec_ep_rot, dec_ep_xbias);
          glm53_pdl::launch(k_jangt_tp4_down, dim3(kLatent / 16, max_active), 128, 0, stream,
                            m.tables, d_ep_plan, dec_ep_rot, dec_ep_xbias, dec_ep_val);
        }
        if (!ring.begin_fused(stream))
          throw std::runtime_error("MoE ep begin_fused failed");
        if (R == 1) {
          glm53_pdl::launch(k_v2_ep_reduce_and_stage_r1, dim3(1), 448, 0, stream,
                            d_ep_plan, dec_ep_val, dec_send, ring.dev_view());
        } else {
          glm53_pdl::launch(k_v2_ep_reduce_and_stage, dim3(R * 7), 128, 0, stream,
                            d_ep_plan, dec_ep_val, dec_send, ring.dev_view(), R);
        }
        PM("moe_jangt");

        // 3) OVERLAP rdma_moe_ep with shared_down + single-launch 224-thread k_v2_collect_latent_norm!
        if (m.down_q6)
          m.down_q6->gemv(dec_sh_g_f16, kLocalShared, R, dec_send2, kHidden, false, false, stream);
        else
          m.down_bf.gemv_bf(dec_sh_g, kLocalShared, R, dec_send2, kHidden, false, false, stream);
        glm53_pdl::launch(k_v2_collect_latent_norm, dim3(R), 224, 0, stream,
                          dec_send, ring.dev_view(), m.norm, dec_comp_full, dec_comp_full_f16, R);
        if (!ring.end_fused(stream))
          throw std::runtime_error("MoE ep end_fused failed");
        PM("moe_sh_dn+rdma_ep");

        ffn_staged = m.expand.gemv_stage(dec_comp_full, dec_comp_full_f16,
                                         kLocalLatent, R, dec_send2, kHidden, /*add=*/true, ring, stream);
        PM("moe_expand");
        ffn_send_ptr = dec_send2;
      }

      // Wave-6J Fused FFN RDMA Collect + Next Layer Pre-Attn (or Output!) AttnRes + RMSNorm (+ optional tap!)
      if (li + 1 < kLayers) {
        const auto& nxt = stack[li + 1];
        const int tap_idx = tap_index_at(li + 1);
        BF* tap_dst = (use_draft && tap_idx >= 0) ? (dec_taps + tap_idx * kHidden) : nullptr;
        launch_rdma_attn_res_dec(R, ffn_send_ptr, bank, false, bank + 1, nxt.before_attn, tap_dst, kTapWidth, true, ffn_staged);
        PM("rdma+attn_res");
      } else {
        launch_rdma_attn_res_dec(R, ffn_send_ptr, bank, false, bank + 1, out_res, nullptr, 0, false, ffn_staged);
        PM("rdma+attn_res");
      }
      capture_dbg(bank);
    }

    // 3. Vocab-Sharded LM Head [40960, 7168] -> Greedy Argmax OR Full-Vocab GPU Leviathan Sampling!
    bf16_gemv(dec_x, kHidden, R, kHidden, lm_head_shard, kLocalVocab,
              dec_vocab_logits, kLocalVocab, true, false, stream);
    if (!sampled) {
      glm53_pdl::launch(k_local_argmax, dim3(R), 256, 0, stream, dec_vocab_logits, R, rank, dec_arg_send);
      if (!ring.gather(dec_arg_send, dec_arg_recv, static_cast<size_t>(R) * sizeof(ArgmaxPair), stream))
        throw std::runtime_error("argmax gather failed");
      glm53_pdl::launch(k_global_argmax, dim3(1), 32, 0, stream, dec_arg_recv, R, d_pred_ids);
      PM("lm_head+argmax");
    } else {
      float* full_dev = reinterpret_cast<float*>(prefill_ws_mem);
      if (!ring.gather(dec_vocab_logits, full_dev,
                       static_cast<size_t>(R) * kLocalVocab * sizeof(float), stream))
        throw std::runtime_error("sampled logits gather failed");
      if (!verify) {
        glm53_pdl::launch(k_leviathan_row_sample<1>, dim3(1), 512, 0, stream,
                          full_dev, d_toks, d_pos, d_samp_params,
                          static_cast<const int*>(nullptr), static_cast<const float*>(nullptr),
                          d_pred_ids, d_acc_flags);
      } else if (R == 5) {
        glm53_pdl::launch(k_leviathan_row_sample<5>, dim3(5), 512, 0, stream,
                          full_dev, d_toks, d_pos, d_samp_params,
                          d_draft_q_ids, d_draft_q_probs, d_pred_ids, d_acc_flags);
      } else if (R == 9) {
        glm53_pdl::launch(k_leviathan_row_sample<9>, dim3(9), 512, 0, stream,
                          full_dev, d_toks, d_pos, d_samp_params,
                          d_draft_q_ids, d_draft_q_probs, d_pred_ids, d_acc_flags);
      } else {
        throw std::invalid_argument("unsupported sampled verify R");
      }
      PM("lm_head+leviathan");
    }

    // 4. Advance state (+ KDA stash + DFlash2 append + optional DFlash2 propose inside the SAME graph!)
    if (!verify) {
      glm53_pdl::launch(k_advance_ar, dim3(1), 32, 0, stream,
                        d_pred_ids, d_pos, d_toks, d_n_pend, d_step_out);
    } else {
      if (!sampled) {
        if (R == 5) {
          glm53_pdl::launch(k_advance_verify<5>, dim3(1), 32, 0, stream,
                            d_pred_ids, d_pos, d_old_pos, d_toks, d_n_pend, d_n_commit,
                            d_anchor, d_step_out, d_vstats, d_vparams);
        } else if (R == 9) {
          glm53_pdl::launch(k_advance_verify<9>, dim3(1), 32, 0, stream,
                            d_pred_ids, d_pos, d_old_pos, d_toks, d_n_pend, d_n_commit,
                            d_anchor, d_step_out, d_vstats, d_vparams);
        } else {
          throw std::invalid_argument("unsupported greedy verify R");
        }
      } else {
        if (R == 5) {
          glm53_pdl::launch(k_advance_sampled<5>, dim3(1), 32, 0, stream,
                            d_pred_ids, d_acc_flags, d_pos, d_old_pos, d_toks, d_n_pend, d_n_commit,
                            d_anchor, d_step_out, d_vstats, d_vparams);
        } else if (R == 9) {
          glm53_pdl::launch(k_advance_sampled<9>, dim3(1), 32, 0, stream,
                            d_pred_ids, d_acc_flags, d_pos, d_old_pos, d_toks, d_n_pend, d_n_commit,
                            d_anchor, d_step_out, d_vstats, d_vparams);
        } else {
          throw std::invalid_argument("unsupported sampled advance R");
        }
      }
      ck(mirage_glm53_kda_stash(kda_raw_buf, kNumKdaLayers, kMaxDecR, 3 * kLocalWide, d_n_commit, stream),
         "stash raw");
      ck(mirage_glm53_kda_stash(kda_f_buf, kNumKdaLayers, kMaxDecR, kLocalWide, d_n_commit, stream),
         "stash f");
      ck(mirage_glm53_kda_stash(kda_b_buf, kNumKdaLayers, kMaxDecR, kLocalHeads, d_n_commit, stream),
         "stash b");
      PM("kda_stash");
      if (draft) {
        draft->append_rows(dec_taps, R, d_old_pos, 0, ring, stream, d_n_commit);
        PM("draft_append");
        if (!ext_draft) {
          if (!sampled) {
            draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, ring, stream);
          } else {
            draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, ring, stream,
                                 d_samp_params, d_draft_q_ids, d_draft_q_probs);
          }
          PM("draft_propose");
        }
      }
    }
  }

  void capture_graphs() {
    auto capture_one = [&](int R, bool verify, bool short_ctx, bool sampled, bool ext_draft,
                           cudaGraph_t& g, cudaGraphExec_t& gx) {
      ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
      record_step(R, verify, short_ctx, nullptr, nullptr, sampled, ext_draft);
      ck(cudaStreamEndCapture(stream, &g), "end capture");
      ck(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0), "graph instantiate");
    };
    capture_one(1, false, true, false, false, g_ar1_short, gx_ar1_short);
    capture_one(1, false, false, false, false, g_ar1_long, gx_ar1_long);
    capture_one(1, false, true, true, false, g_ar1_samp_short, gx_ar1_samp_short);
    capture_one(1, false, false, true, false, g_ar1_samp_long, gx_ar1_samp_long);
    if (use_draft) {
      capture_one(kDraftLen, true, true, false, false, g_ver5_short, gx_ver5_short);
      capture_one(kDraftLen, true, false, false, false, g_ver5_long, gx_ver5_long);
      capture_one(kDraftLen, true, true, true, false, g_ver5_samp_short, gx_ver5_samp_short);
      capture_one(kDraftLen, true, false, true, false, g_ver5_samp_long, gx_ver5_samp_long);
      const char* env_suf = std::getenv("MIRAGE_K31_SUFFIX_LOOKUP");
      if (!env_suf || env_suf[0] != '0') {
        capture_one(kDraftLen, true, true, false, true, g_ver5_ext_short, gx_ver5_ext_short);
        capture_one(kDraftLen, true, false, false, true, g_ver5_ext_long, gx_ver5_ext_long);
        capture_one(kDraftLen, true, true, true, true, g_ver5_ext_samp_short, gx_ver5_ext_samp_short);
        capture_one(kDraftLen, true, false, true, true, g_ver5_ext_samp_long, gx_ver5_ext_samp_long);
        capture_one(9, true, true, false, true, g_ver9_ext_short, gx_ver9_ext_short);
        capture_one(9, true, false, false, true, g_ver9_ext_long, gx_ver9_ext_long);
        capture_one(9, true, true, true, true, g_ver9_ext_samp_short, gx_ver9_ext_samp_short);
        capture_one(9, true, false, true, true, g_ver9_ext_samp_long, gx_ver9_ext_samp_long);
      }
    }
  }

  // -------------------------------------------------------------------------
  // High-Throughput Wave-5 Cold Prefill (Chunk up to 4096 tokens, 2-half RDMA overlap!)
  // -------------------------------------------------------------------------
  void prefill_chunk(const int* ids, int n, bool need_logits, int tap_keep, int* out_next_tok,
                     EventProf* prof = nullptr, const float* vis_rows = nullptr, int n_vis = 0,
                     int snap_slot = -1, int snap_local = -1) {
    auto PM = [&](const char* lbl) { if (prof) prof->mark(lbl); };
    if (n <= 0 || n > kPrefillMaxChunk || host_pos + n > max_ctx)
      throw std::invalid_argument("invalid v2 prefill chunk size or position");
    const bool do_snap = (snap_slot >= 0);
    if (do_snap) {
      if (snap_slot >= slots || snap_local <= 0 || snap_local >= n)
        throw std::invalid_argument("invalid in-chunk snap_slot or snap_local");
      if (kda_wy_mode() != KdaWyMode::kFp32 && (snap_local % kWyChunk) != 0)
        throw std::invalid_argument("in-chunk SNAP requires 32-token WY alignment");
    }
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    flush_kda_pending();

    auto& bring = *bulk_ring;
    auto& dring = *decode_ring;
    PrefillWorkspace ws{prefill_ws_mem, kPrefillWsBytes};

    // Persistent per-chunk buffers inside 1792 MiB workspace (supports full N = 4096!):
    int* d_ids = ws.take<int>(n);
    ck(cudaMemcpyAsync(d_ids, ids, n * sizeof(int), cudaMemcpyHostToDevice, stream), "pf ids H2D");
    int* d_vis_idx = nullptr;
    float* d_vis_rows = nullptr;
    if (n_vis > 0) {
      std::vector<int> h_vidx(n, -1);
      int next_v = 0;
      for (int i = 0; i < n; ++i)
        if (ids[i] == -1) h_vidx[i] = next_v++;
      if (next_v != n_vis) throw std::invalid_argument("vision row count mismatch");
      d_vis_idx = ws.take<int>(n);
      ck(cudaMemcpyAsync(d_vis_idx, h_vidx.data(), n * sizeof(int), cudaMemcpyHostToDevice, stream), "pf vidx H2D");
      if (rank == 0) {
        if (!vis_rows) throw std::invalid_argument("missing rank 0 vision rows");
        d_vis_rows = ws.take<float>(static_cast<size_t>(n_vis) * kHidden);
        ck(cudaMemcpyAsync(d_vis_rows, vis_rows, static_cast<size_t>(n_vis) * kHidden * sizeof(float),
                           cudaMemcpyHostToDevice, stream), "pf vrows H2D");
      }
    }
    const int n_pad = (n + 3) & ~3;
    const char* env_ar_sp = std::getenv("MIRAGE_K31_ATTNRES_SP");
    const bool use_attnres_sp = (n >= 256) && (env_ar_sp ? (env_ar_sp[0] != '0') : true);
    const int sp_slice = n_pad / kWorld;
    const int sp_s0 = use_attnres_sp ? std::clamp((sp_slice * 35) / 100, 16, sp_slice - 16) : 0;
    const int sp_s1 = use_attnres_sp ? (sp_slice - sp_s0) : 0;
    const int sp_h0 = kWorld * sp_s0;
    const int sp_h1 = n - sp_h0;
    const int frame_rows = use_attnres_sp ? sp_slice : n;
    BF* frame_sealed = ws.take<BF>(static_cast<size_t>(frame_rows) * 8 * kHidden);
    float* frame_active = ws.take<float>(static_cast<size_t>(frame_rows) * kHidden);
    BF* x = ws.take<BF>(static_cast<size_t>(use_attnres_sp ? n_pad : n) * kHidden);
    BF* send_h = ws.take<BF>(static_cast<size_t>(n_pad) * kHidden);
    BF* send_h2 = ws.take<BF>(static_cast<size_t>(n_pad) * kHidden);
    if (n_pad > n) {
      const size_t pad_bytes = static_cast<size_t>(n_pad - n) * kHidden * sizeof(BF);
      ck(cudaMemsetAsync(send_h + static_cast<size_t>(n) * kHidden, 0, pad_bytes, stream), "zero send_h pad");
      ck(cudaMemsetAsync(send_h2 + static_cast<size_t>(n) * kHidden, 0, pad_bytes, stream), "zero send_h2 pad");
      if (use_attnres_sp)
        ck(cudaMemsetAsync(x + static_cast<size_t>(n) * kHidden, 0, pad_bytes, stream), "zero x pad");
    }
    // recv_h only needed for small gathers (DSA in/iq, MoE cr -> max 1344*4 = 5376 < kHidden)!
    BF* recv_h = ws.take<BF>(static_cast<size_t>(kWorld) * n * CrRow::words);
    // Capture ONLY the tail rows that actually survive in DFlash2's 1024-slot ring
    // (plus up to 1024 rows ending at snap_local when an in-chunk draft snapshot is requested).
    const int end_tap_r0 = (tap_keep > 0) ? std::max(0, n - std::min(tap_keep, kDraftWindow)) : n;
    const int snap_tap_r0 = (do_snap && draft) ? std::max(0, snap_local - kDraftWindow) : n;
    const int tap_r0 = std::min(end_tap_r0, snap_tap_r0);
    const int tap_cnt = n - tap_r0;
    BF* taps = (tap_cnt > 0) ? ws.take<BF>(static_cast<size_t>(tap_cnt) * kTapWidth) : nullptr;

    // Wave-6H/6L + Apex: AttnRes SP (default ON), 2-Split Streamed RS+AG, KDA pipe4, DSA overlap!
    const char* env_pipe2s = std::getenv("MIRAGE_K31_PF_PIPE2S");
    const bool allow_pipe2s = env_pipe2s ? (env_pipe2s[0] != '0') : (n >= 1024);
    const char* env_pipe2 = std::getenv("MIRAGE_K31_PF_PIPE2");
    const bool allow_pipe2 = env_pipe2 ? (env_pipe2[0] != '0') : false;
    const char* env_sres = std::getenv("MIRAGE_K31_PF_STREAM_RES");
    const bool allow_stream_res = env_sres ? (env_sres[0] != '0') : true;
    const char* env_pf_ov = std::getenv("MIRAGE_K31_PF_OVERLAP");
    const bool pf_overlap = env_pf_ov ? (env_pf_ov[0] != '0') : (n >= 1024);
    const char* env_pipe4 = std::getenv("MIRAGE_K31_PF_PIPE4");
    const bool use_pipe4 = env_pipe4 ? (env_pipe4[0] != '0') : false;
    const char* env_agw = std::getenv("MIRAGE_K31_AG_WAVES");
    const int ag_waves = std::max(1, std::min(kMaxAgWaves, env_agw ? std::atoi(env_agw) : 3));
    const char* env_h0p = std::getenv("MIRAGE_K31_PF_H0_PCT");
    const int h0_pct_hi = env_h0p ? std::clamp(std::atoi(env_h0p), 10, 60) : 40;
    const char* env_h0lo = std::getenv("MIRAGE_K31_PF_H0_LO_PCT");
    const int h0_pct_lo = env_h0lo ? std::clamp(std::atoi(env_h0lo), 10, 60) : 25;

    // Optional default-OFF rank-0 per-layer hidden-state diagnostic tap for numerical bisection.
    struct PrefillLayerTap {
      int local_row = -1;
      int global_pos = -1;
      std::ofstream bin;
      std::ofstream meta;
      std::ofstream sub_bin;
      std::ofstream sub_meta;
      std::vector<uint16_t> hbuf;
      bool active() const { return local_row >= 0 && bin.is_open() && meta.is_open(); }
      bool sub_active() const { return active() && sub_bin.is_open() && sub_meta.is_open(); }
      void init(int r, int hpos, int n_tok) {
        if (r != 0) return;
        const char* out_path = std::getenv("MIRAGE_K31_LAYER_TAP_OUT");
        const char* pos_env = std::getenv("MIRAGE_K31_LAYER_TAP_POS");
        if (!out_path || !out_path[0] || !pos_env || !pos_env[0]) return;
        const int target = std::atoi(pos_env);
        if (target < hpos || target >= hpos + n_tok) return;
        local_row = target - hpos;
        global_pos = target;
        bin.open(out_path, std::ios::binary | std::ios::app);
        meta.open(std::string(out_path) + ".jsonl", std::ios::app);
        const char* sub_env = std::getenv("MIRAGE_K31_LAYER0_SUBTAP");
        if (sub_env && sub_env[0] == '1') {
          const std::string sub_path = std::string(out_path) + ".l0sub.bin";
          sub_bin.open(sub_path, std::ios::binary | std::ios::app);
          sub_meta.open(sub_path + ".jsonl", std::ios::app);
        }
        hbuf.resize(kHidden);
      }
      void write_row(std::ofstream& bstream, std::ofstream& mstream,
                     const BF* dev_row, int elems, int layer, const char* stage, const char* kind, cudaStream_t s) {
        if (static_cast<int>(hbuf.size()) < elems) hbuf.resize(elems);
        ck(cudaMemcpyAsync(hbuf.data(), dev_row, static_cast<size_t>(elems) * sizeof(BF), cudaMemcpyDeviceToHost, s),
           "layer_tap D2H");
        ck(cudaStreamSynchronize(s), "layer_tap sync");
        bstream.write(reinterpret_cast<const char*>(hbuf.data()),
                      static_cast<std::streamsize>(static_cast<size_t>(elems) * sizeof(BF)));
        bstream.flush();
        double sq = 0.0, mx = 0.0;
        uint64_t h = 14695981039346656037ull;
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(hbuf.data());
        for (size_t i = 0; i < static_cast<size_t>(elems) * sizeof(BF); ++i)
          h = (h ^ bytes[i]) * 1099511628211ull;
        for (int i = 0; i < elems; ++i) {
          uint32_t u = static_cast<uint32_t>(hbuf[i]) << 16;
          float fv = 0.f;
          std::memcpy(&fv, &u, sizeof(float));
          double a = std::fabs(static_cast<double>(fv));
          sq += a * a;
          if (a > mx) mx = a;
        }
        char line[320];
        std::snprintf(
            line, sizeof(line),
            "{\"pos\":%d,\"layer\":%d,\"stage\":\"%s\",\"kind\":\"%s\",\"elems\":%d,\"l2\":%.8f,\"max_abs\":%.8f,\"fnv1a64\":\"%016llx\"}\n",
            global_pos, layer, stage, kind, elems, std::sqrt(sq), mx, static_cast<unsigned long long>(h));
        mstream << line;
        mstream.flush();
      }
      void record(const BF* dev_row, int layer, const char* stage, const char* kind, cudaStream_t s) {
        if (!active()) return;
        write_row(bin, meta, dev_row, kHidden, layer, stage, kind, s);
      }
      void record_sub(const BF* dev_row, int elems, int layer, const char* stage, const char* kind, cudaStream_t s) {
        if (!sub_active()) return;
        write_row(sub_bin, sub_meta, dev_row, elems, layer, stage, kind, s);
      }
    } layer_tap;
    layer_tap.init(rank, host_pos, n);

    // Helper: AttnRes SP (75% less AttnRes DRAM, 2-split RS+AG overlapped!) OR Legacy Replicated RS+AG!
    auto run_proj_rdma_res = [&](const V2Linear& proj, PrefillWorkspace psub,
                                 const BF* x_in, int x_cols, BF* out_buf, bool proj_add,
                                 int bank, bool fresh, int count,
                                 const V2ResWeights* rw, BF* tap_dst,
                                 const char* lbl_proj, const char* lbl_rdma, const char* lbl_res) {
      if (use_attnres_sp) {
        BF* tap_buf = (out_buf == send_h) ? send_h2 : send_h;
        const BF* wb = (proj.w8 && static_cast<size_t>(kHidden) * x_cols * sizeof(BF) <= (48ULL << 20))
                           ? proj.materialize_bf16(psub, stream)
                           : nullptr;
        // 1) Half 0 GEMM -> Half 0 Reduce-Scatter (alltoall) on bulk_stream
        if (wb) blas.bf16_mm(psub, wb, x_in, out_buf, sp_h0, kHidden, x_cols, kHidden, proj_add, stream);
        else proj.gemm(blas, psub, x_in, out_buf, sp_h0, kHidden, proj_add, stream);
        ck(cudaEventRecord(ev_main, stream), "sp h0 gemm");
        ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "sp h0 wait");
        if (!bring.alltoall(out_buf, out_buf, static_cast<size_t>(sp_s0) * kHidden * sizeof(BF), bulk_stream))
          throw std::runtime_error("pf SP h0 alltoall failed");
        ck(cudaEventRecord(ev_bulk, bulk_stream), "sp h0 rs");

        // 2) Half 1 GEMM (OVERLAPS 100% with Half 0 RS!) -> Half 1 Reduce-Scatter on bulk_stream
        if (wb) {
          blas.bf16_mm(psub, wb, x_in + static_cast<size_t>(sp_h0) * x_cols,
                       out_buf + static_cast<size_t>(sp_h0) * kHidden, sp_h1, kHidden, x_cols, kHidden, proj_add, stream);
        } else {
          proj.gemm(blas, psub, x_in + static_cast<size_t>(sp_h0) * x_cols,
                    out_buf + static_cast<size_t>(sp_h0) * kHidden, sp_h1, kHidden, proj_add, stream);
        }
        PM(lbl_proj);
        ck(cudaEventRecord(ev_main1, stream), "sp h1 gemm");
        ck(cudaStreamWaitEvent(bulk_stream, ev_main1, 0), "sp h1 wait");
        if (!bring.alltoall(out_buf + static_cast<size_t>(sp_h0) * kHidden,
                            out_buf + static_cast<size_t>(sp_h0) * kHidden,
                            static_cast<size_t>(sp_s1) * kHidden * sizeof(BF), bulk_stream))
          throw std::runtime_error("pf SP h1 alltoall failed");
        ck(cudaEventRecord(ev_bulk1, bulk_stream), "sp h1 rs");

        // 3) Half 0 Local AttnRes SP (ONLY sp_s0 rows! OVERLAPS with Half 1 RS!) -> Half 0 AG on bulk_stream
        const int g0_own = rank * sp_s0;
        const int g1_own = sp_h0 + rank * sp_s1;
        ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "sp h0 res wait");
        if (rw) {
          BF* t0_slice = (tap_dst && tap_r0 < sp_h0) ? (tap_buf + static_cast<size_t>(g0_own) * kHidden) : nullptr;
          k_attn_res_pf_mixed_sp<<<std::min(48, sp_s0), 256, 0, stream>>>(
              out_buf, sp_s0, 0, g0_own, n, frame_sealed, frame_active, bank, fresh, count,
              rw->proj, rw->norm, rw->gamma,
              x + static_cast<size_t>(g0_own) * kHidden, t0_slice);
          ck(cudaEventRecord(ev_ag[0], stream), "sp h0 res done");
          ck(cudaStreamWaitEvent(bulk_stream, ev_ag[0], 0), "sp h0 ag wait");
          if (!bring.allgather_bf16(x + static_cast<size_t>(g0_own) * kHidden, x,
                                    static_cast<size_t>(sp_s0) * kHidden, bulk_stream))
            throw std::runtime_error("pf SP h0 allgather failed");
          if (t0_slice) {
            if (!bring.allgather_bf16(t0_slice, tap_buf,
                                      static_cast<size_t>(sp_s0) * kHidden, bulk_stream))
              throw std::runtime_error("pf SP h0 tap allgather failed");
          }
        } else {
          k_add_bf16_to_active_bank_sp<<<dim3((kHidden + 1023) / 1024, sp_s0), 256, 0, stream>>>(
              out_buf, sp_s0, 0, g0_own, n, frame_active);
        }

        // 4) Half 1 Local AttnRes SP (ONLY sp_s1 rows! OVERLAPS with Half 0 AG!) -> Half 1 AG on bulk_stream
        ck(cudaStreamWaitEvent(stream, ev_bulk1, 0), "sp h1 res wait");
        if (rw) {
          BF* t1_slice = tap_dst ? (tap_buf + static_cast<size_t>(g1_own) * kHidden) : nullptr;
          k_attn_res_pf_mixed_sp<<<std::min(48, sp_s1), 256, 0, stream>>>(
              out_buf + static_cast<size_t>(sp_h0) * kHidden, sp_s1, sp_s0, g1_own, n,
              frame_sealed, frame_active, bank, fresh, count,
              rw->proj, rw->norm, rw->gamma,
              x + static_cast<size_t>(g1_own) * kHidden, t1_slice);
          PM(lbl_res);
          ck(cudaEventRecord(ev_ag[1], stream), "sp h1 res done");
          ck(cudaStreamWaitEvent(bulk_stream, ev_ag[1], 0), "sp h1 ag wait");
          if (!bring.allgather_bf16(x + static_cast<size_t>(g1_own) * kHidden,
                                    x + static_cast<size_t>(sp_h0) * kHidden,
                                    static_cast<size_t>(sp_s1) * kHidden, bulk_stream))
            throw std::runtime_error("pf SP h1 allgather failed");
          if (t1_slice) {
            if (!bring.allgather_bf16(t1_slice, tap_buf + static_cast<size_t>(sp_h0) * kHidden,
                                      static_cast<size_t>(sp_s1) * kHidden, bulk_stream))
              throw std::runtime_error("pf SP h1 tap allgather failed");
          }
          ck(cudaEventRecord(ev_ag[2], bulk_stream), "sp ag all done");
          ck(cudaStreamWaitEvent(stream, ev_ag[2], 0), "sp ag join");
          if (tap_dst && tap_cnt > 0) {
            k_copy_tap_tail<<<dim3((kHidden + 1023) / 1024, tap_cnt), 256, 0, stream>>>(
                tap_buf, tap_r0, tap_cnt, tap_dst, kTapWidth);
          }
          PM(lbl_rdma);
        } else {
          k_add_bf16_to_active_bank_sp<<<dim3((kHidden + 1023) / 1024, sp_s1), 256, 0, stream>>>(
              out_buf + static_cast<size_t>(sp_h0) * kHidden, sp_s1, sp_s0, g1_own, n, frame_active);
          PM(lbl_res);
        }
        return;
      }
      if (allow_pipe2s && !allow_pipe2 && n >= 512) {
        const int h0 = (((n * (x_cols <= 1024 ? h0_pct_lo : h0_pct_hi)) / 100) & ~3);
        const int h1 = n - h0;
        const int h1_pad = n_pad - h0;
        if (h0 >= 64 && h1 >= 64 && (h1_pad & 3) == 0) {
          // Materialize once into BF16 for both halves when full weight <= 48 MB (m.expand 12.8 MB, k.o/d.o 44 MB -> -15 ms!).
          const BF* wb = (proj.w8 && static_cast<size_t>(kHidden) * x_cols * sizeof(BF) <= (48ULL << 20))
                             ? proj.materialize_bf16(psub, stream)
                             : nullptr;
          // 1) Half 0 GEMM -> Half 0 RS+AG on bulk_stream
          if (wb) blas.bf16_mm(psub, wb, x_in, out_buf, h0, kHidden, x_cols, kHidden, proj_add, stream);
          else proj.gemm(blas, psub, x_in, out_buf, h0, kHidden, proj_add, stream);
          ck(cudaEventRecord(ev_main, stream), "p2s h0 gemm");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "p2s h0 wait");
          if (!bring.allreduce_bf16(out_buf, out_buf, static_cast<size_t>(h0) * kHidden * sizeof(BF), bulk_stream))
            throw std::runtime_error("pf pipe2s h0 allreduce failed");
          ck(cudaEventRecord(ev_bulk, bulk_stream), "p2s h0 rdma");

          // 2) Half 1 GEMM (OVERLAPS 100% with Half 0 RS+AG!) -> Half 1 Streamed RS+AG on bulk_stream
          if (wb) {
            blas.bf16_mm(psub, wb, x_in + static_cast<size_t>(h0) * x_cols,
                         out_buf + static_cast<size_t>(h0) * kHidden, h1, kHidden, x_cols, kHidden, proj_add, stream);
          } else {
            proj.gemm(blas, psub, x_in + static_cast<size_t>(h0) * x_cols,
                      out_buf + static_cast<size_t>(h0) * kHidden, h1, kHidden, proj_add, stream);
          }
          PM(lbl_proj);
          ck(cudaEventRecord(ev_main1, stream), "p2s h1 gemm");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main1, 0), "p2s h1 wait");
          void* ag_ev_ptrs[kMaxAgWaves];
          for (int i = 0; i < ag_waves; ++i) ag_ev_ptrs[i] = ev_ag[i];
          RdmaFabric::AgWaveRange ag_ranges[kMaxAgWaves]{};
          int num_ag = 0;
          if (!bring.allreduce_bf16_rs_ag_streamed(out_buf + static_cast<size_t>(h0) * kHidden,
                                                   out_buf + static_cast<size_t>(h0) * kHidden,
                                                   h1_pad, kHidden * static_cast<int>(sizeof(BF)),
                                                   bulk_stream, ev_bulk1, ag_ev_ptrs, ag_ranges, ag_waves, &num_ag))
            throw std::runtime_error("pf pipe2s h1 streamed RS+AG failed");

          // 3) Half 0 AttnRes (OVERLAPS 100% with Half 1 RS+AG!)
          ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "p2s h0 res wait");
          if (rw) {
            k_attn_res_pf_mixed<<<std::min(48, h0), 256, 0, stream>>>(
                out_buf, 0, h0, frame_sealed, frame_active, bank, fresh, count,
                rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0, 0, -1, n);
          } else {
            k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, h0), 256, 0, stream>>>(
                out_buf, frame_active, 0, h0, 0, -1, n);
          }

          // 4) Half 1 Streamed AttnRes (Wave 0 own slice overlaps with AG; Waves 1..num_ag follow AG waves!)
          const int slice1 = h1_pad / kWorld;
          ck(cudaStreamWaitEvent(stream, ev_bulk1, 0), "p2s h1 wait rs");
          if (rw) {
            k_attn_res_pf_mixed<<<std::min(48, slice1), 256, 0, stream>>>(
                out_buf, h0 + rank * slice1, slice1, frame_sealed, frame_active, bank, fresh, count,
                rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0, 0, -1, n);
          } else {
            k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, slice1), 256, 0, stream>>>(
                out_buf, frame_active, h0 + rank * slice1, slice1, 0, -1, n);
          }
          for (int wi = 0; wi < num_ag; ++wi) {
            ck(cudaStreamWaitEvent(stream, ev_ag[wi], 0), "p2s h1 wait ag");
            if (wi + 1 == num_ag) PM(lbl_rdma);
            const int w_cnt = ag_ranges[wi].row_cnt;
            const int grid_r = std::min(wi + 1 == num_ag ? 96 : 48, 3 * w_cnt);
            if (rw) {
              k_attn_res_pf_mixed<<<grid_r, 256, 0, stream>>>(
                  out_buf, h0 + ag_ranges[wi].row_off, w_cnt, frame_sealed, frame_active, bank, fresh, count,
                  rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0, slice1, rank, n);
            } else {
              k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, 3 * w_cnt), 256, 0, stream>>>(
                  out_buf, frame_active, h0 + ag_ranges[wi].row_off, w_cnt, slice1, rank, n);
            }
          }
          PM(lbl_res);
          return;
        }
      }
      const bool stream_res = !allow_pipe2 && allow_stream_res && (n >= 256);
      if (stream_res) {
        proj.gemm(blas, psub, x_in, out_buf, n, kHidden, proj_add, stream);
        PM(lbl_proj);
        ck(cudaEventRecord(ev_main, stream), "sres ev_main");
        ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "sres bulk wait");
        void* ag_ev_ptrs[kMaxAgWaves];
        for (int i = 0; i < ag_waves; ++i) ag_ev_ptrs[i] = ev_ag[i];
        RdmaFabric::AgWaveRange ag_ranges[kMaxAgWaves]{};
        int num_ag = 0;
        if (!bring.allreduce_bf16_rs_ag_streamed(out_buf, out_buf, n_pad, kHidden * static_cast<int>(sizeof(BF)),
                                                 bulk_stream, ev_bulk, ag_ev_ptrs, ag_ranges, ag_waves, &num_ag))
          throw std::runtime_error("pf streamed RS+AG failed");
        const int slice_rows = n_pad / kWorld;
        // Wave 0: rank's own slice immediately after Phase 1 RS completes (overlaps with Phase 2 AG!)
        ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "sres wait rs");
        if (rw) {
          k_attn_res_pf_mixed<<<std::min(48, slice_rows), 256, 0, stream>>>(
              out_buf, rank * slice_rows, slice_rows, frame_sealed, frame_active, bank, fresh, count,
              rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0, 0, -1, n);
        } else {
          k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, slice_rows), 256, 0, stream>>>(
              out_buf, frame_active, rank * slice_rows, slice_rows, 0, -1, n);
        }
        // Waves 1..num_ag: each AG wave covers 3 peers' ready sub-slices while remaining AG chunks stay in flight!
        for (int wi = 0; wi < num_ag; ++wi) {
          ck(cudaStreamWaitEvent(stream, ev_ag[wi], 0), "sres wait ag");
          if (wi + 1 == num_ag) PM(lbl_rdma);
          const int w_cnt = ag_ranges[wi].row_cnt;
          const int grid_r = std::min(wi + 1 == num_ag ? 96 : 48, 3 * w_cnt);
          if (rw) {
            k_attn_res_pf_mixed<<<grid_r, 256, 0, stream>>>(
                out_buf, ag_ranges[wi].row_off, w_cnt, frame_sealed, frame_active, bank, fresh, count,
                rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0, slice_rows, rank, n);
          } else {
            k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, 3 * w_cnt), 256, 0, stream>>>(
                out_buf, frame_active, ag_ranges[wi].row_off, w_cnt, slice_rows, rank, n);
          }
        }
        PM(lbl_res);
        return;
      }
      const bool pipe2 = allow_pipe2 && (n >= 256) && ((n & 1) == 0);
      if (!pipe2) {
        proj.gemm(blas, psub, x_in, out_buf, n, kHidden, proj_add, stream);
        PM(lbl_proj);
        if (!bring.allreduce_bf16(out_buf, out_buf, static_cast<size_t>(n) * kHidden * sizeof(BF), stream))
          throw std::runtime_error("pf bulk allreduce failed");
        PM(lbl_rdma);
        if (rw) {
          k_attn_res_pf_mixed<<<std::min(96, n), 256, 0, stream>>>(
              out_buf, 0, n, frame_sealed, frame_active, bank, fresh, count,
              rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0);
        } else {
          k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, n), 256, 0, stream>>>(
              out_buf, frame_active, 0, n);
        }
        PM(lbl_res);
        return;
      }
      const int h0 = n / 2, h1 = n - h0;
      const BF* wb = proj.materialize_bf16(psub, stream);
      // Half 0 GEMM -> bulk_stream RS+AG Half 0
      blas.bf16_mm(psub, wb, x_in, out_buf, h0, kHidden, x_cols, kHidden, proj_add, stream);
      ck(cudaEventRecord(ev_main, stream), "p2 h0 gemm");
      ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "p2 h0 wait");
      if (!bring.allreduce_bf16(out_buf, out_buf, static_cast<size_t>(h0) * kHidden * sizeof(BF), bulk_stream))
        throw std::runtime_error("pf pipe2 h0 allreduce failed");
      ck(cudaEventRecord(ev_bulk, bulk_stream), "p2 h0 rdma");
      // Half 1 GEMM (OVERLAPS with Half 0 RS+AG!) -> bulk_stream RS+AG Half 1
      blas.bf16_mm(psub, wb, x_in + static_cast<size_t>(h0) * x_cols,
                   out_buf + static_cast<size_t>(h0) * kHidden, h1, kHidden, x_cols, kHidden, proj_add, stream);
      ck(cudaEventRecord(ev_main, stream), "p2 h1 gemm");
      ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "p2 h1 wait");
      if (!bring.allreduce_bf16(out_buf + static_cast<size_t>(h0) * kHidden,
                                out_buf + static_cast<size_t>(h0) * kHidden,
                                static_cast<size_t>(h1) * kHidden * sizeof(BF), bulk_stream))
        throw std::runtime_error("pf pipe2 h1 allreduce failed");
      ck(cudaEventRecord(ev_bulk1, bulk_stream), "p2 h1 rdma");
      PM(lbl_proj);
      // Half 0 AttnRes V7 (OVERLAPS with Half 1 RS+AG! 80 CTAs -> high occupancy while leaving headroom for bulk_stream!)
      ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "p2 h0 res wait");
      if (rw) {
        k_attn_res_pf_mixed<<<std::min(80, h0), 256, 0, stream>>>(
            out_buf, 0, h0, frame_sealed, frame_active, bank, fresh, count,
            rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0);
      } else {
        k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, h0), 256, 0, stream>>>(
            out_buf, frame_active, 0, h0);
      }
      ck(cudaStreamWaitEvent(stream, ev_bulk1, 0), "p2 h1 res wait");
      PM(lbl_rdma);
      if (rw) {
        k_attn_res_pf_mixed<<<std::min(96, h1), 256, 0, stream>>>(
            out_buf, h0, h1, frame_sealed, frame_active, bank, fresh, count,
            rw->proj, rw->norm, rw->gamma, x, tap_dst, kTapWidth, tap_r0);
      } else {
        k_add_bf16_to_active_bank<<<dim3((kHidden + 1023) / 1024, h1), 256, 0, stream>>>(
            out_buf, frame_active, h0, h1);
      }
      PM(lbl_res);
    };

    // 1. Vocab-sharded embed (+ optional rank-0 vision row injection) -> AllReduce -> Mixed-Precision AttnRes!
    if (n_vis > 0) {
      glm53_pdl::launch(k_vocab_embed_vis, dim3((kHidden + 1023) / 1024, n), 256, 0, stream,
                        embed_shard, d_ids, d_vis_idx, d_vis_rows, send_h, n, rank);
    } else {
      glm53_pdl::launch(k_vocab_embed, dim3((kHidden + 1023) / 1024, n), 256, 0, stream,
                        embed_shard, d_ids, send_h, n, rank);
    }
    if (use_attnres_sp) {
      if (!bring.alltoall(send_h, send_h, static_cast<size_t>(sp_s0) * kHidden * sizeof(BF), stream))
        throw std::runtime_error("pf SP embed h0 alltoall failed");
      if (!bring.alltoall(send_h + static_cast<size_t>(sp_h0) * kHidden,
                          send_h + static_cast<size_t>(sp_h0) * kHidden,
                          static_cast<size_t>(sp_s1) * kHidden * sizeof(BF), stream))
        throw std::runtime_error("pf SP embed h1 alltoall failed");
      const int g0_own = rank * sp_s0;
      const int g1_own = sp_h0 + rank * sp_s1;
      k_attn_res_pf_mixed_sp<<<std::min(48, sp_s0), 256, 0, stream>>>(
          send_h, sp_s0, 0, g0_own, n, frame_sealed, frame_active, 0, true, 1,
          stack[0].before_attn.proj, stack[0].before_attn.norm, stack[0].before_attn.gamma,
          x + static_cast<size_t>(g0_own) * kHidden, static_cast<BF*>(nullptr));
      k_attn_res_pf_mixed_sp<<<std::min(48, sp_s1), 256, 0, stream>>>(
          send_h + static_cast<size_t>(sp_h0) * kHidden, sp_s1, sp_s0, g1_own, n,
          frame_sealed, frame_active, 0, true, 1,
          stack[0].before_attn.proj, stack[0].before_attn.norm, stack[0].before_attn.gamma,
          x + static_cast<size_t>(g1_own) * kHidden, static_cast<BF*>(nullptr));
      if (!bring.allgather_bf16(x + static_cast<size_t>(g0_own) * kHidden, x,
                                static_cast<size_t>(sp_s0) * kHidden, stream))
        throw std::runtime_error("pf SP embed h0 allgather failed");
      if (!bring.allgather_bf16(x + static_cast<size_t>(g1_own) * kHidden,
                                x + static_cast<size_t>(sp_h0) * kHidden,
                                static_cast<size_t>(sp_s1) * kHidden, stream))
        throw std::runtime_error("pf SP embed h1 allgather failed");
    } else {
      if (!bring.allreduce_bf16(send_h, send_h, static_cast<size_t>(n) * kHidden * sizeof(BF), stream))
        throw std::runtime_error("pf embed allreduce failed");
      k_attn_res_pf_mixed<<<std::min(96, n), 256, 0, stream>>>(
          send_h, 0, n, frame_sealed, frame_active, 0, true, 1,
          stack[0].before_attn.proj, stack[0].before_attn.norm, stack[0].before_attn.gamma,
          x, static_cast<BF*>(nullptr), 0, n);
    }
    PM("pf_embed");
    if (layer_tap.active()) {
      layer_tap.record(x + static_cast<size_t>(layer_tap.local_row) * kHidden, -1, "embed", "embed", stream);
    }

    int kda_idx = 0;
    for (int li = 0; li < kLayers; ++li) {
      const auto& ly = stack[li];
      const int bank = blocks_for(li + 1);

      // Quantize x ONCE per sublayer for optional W8A8 Q8 projections sharing x (default OFF = lossless BF16!)
      PrefillWorkspace sub = ws;
      int8_t* xq = nullptr;
      float* xsc = nullptr;
      if (blas.use_w8a8 && n >= 32) {
        xq = sub.take<int8_t>(static_cast<size_t>(n) * kHidden);
        xsc = sub.take<float>(n);
        k_quant_act_i8<<<n, 256, 0, stream>>>(x, kHidden, xq, xsc);
      }

      if (ly.kda) {
        const auto& k = *ly.kda;
        BF* raw_q = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* raw_k = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* raw_v = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* conv_q = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* conv_k = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* conv_v = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* gate = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* f_buf = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* b_buf = sub.take<BF>(static_cast<size_t>(n) * kLocalHeads);
        BF* fa_buf = sub.take<BF>(static_cast<size_t>(n) * kDim);
        BF* att_out = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);

        if (use_pipe4 && !blas.use_w8a8 && n >= 256 && k.q.w8 && k.k.w8 && k.v.w8 && k.g.w8) {
          const int8_t* ws4[4] = {k.q.w8, k.k.w8, k.v.w8, k.g.w8};
          const __half* scs4[4] = {k.q.sc, k.k.sc, k.v.sc, k.g.sc};
          BF* ys4[4] = {raw_q, raw_k, raw_v, gate};
          blas.q8_mm_pipe4(sub, ws4, scs4, x, ys4, n, kLocalWide, kHidden,
                           stream, bulk_stream, ev_dq, ev_gm);
        } else {
          k.q.gemm(blas, sub, x, raw_q, n, kLocalWide, false, stream, xq, xsc);
          k.k.gemm(blas, sub, x, raw_k, n, kLocalWide, false, stream, xq, xsc);
          k.v.gemm(blas, sub, x, raw_v, n, kLocalWide, false, stream, xq, xsc);
          k.g.gemm(blas, sub, x, gate, n, kLocalWide, false, stream, xq, xsc);
        }
        k.b.gemm(blas, sub, x, b_buf, n, kLocalHeads, false, stream);
        k.fa.gemm(blas, sub, x, fa_buf, n, kDim, false, stream);
        k.fb.gemm(blas, sub, fa_buf, f_buf, n, kLocalWide, false, stream);
        PM("pf_kda_in");
        if (li == 0 && layer_tap.sub_active()) {
          const size_t lr = static_cast<size_t>(layer_tap.local_row);
          layer_tap.record_sub(x + lr * kHidden, kHidden, 0, "l0_x_in", "kda_in", stream);
          layer_tap.record_sub(raw_q + lr * kLocalWide, kLocalWide, 0, "l0_raw_q", "kda_in", stream);
          layer_tap.record_sub(raw_k + lr * kLocalWide, kLocalWide, 0, "l0_raw_k", "kda_in", stream);
          layer_tap.record_sub(raw_v + lr * kLocalWide, kLocalWide, 0, "l0_raw_v", "kda_in", stream);
          layer_tap.record_sub(gate + lr * kLocalWide, kLocalWide, 0, "l0_gate", "kda_in", stream);
          layer_tap.record_sub(b_buf + lr * kLocalHeads, kLocalHeads, 0, "l0_b_buf", "kda_in", stream);
          layer_tap.record_sub(fa_buf + lr * kDim, kDim, 0, "l0_fa_buf", "kda_in", stream);
          layer_tap.record_sub(f_buf + lr * kLocalWide, kLocalWide, 0, "l0_f_buf", "kda_in", stream);
        }

        uint8_t* snap_kda_base =
            do_snap ? (kda_ckpts[snap_slot] + static_cast<size_t>(kda_idx) * kKdaStateBytes) : nullptr;
        ++kda_idx;

        k_prefill_kda_conv_split<<<dim3(3 * kLocalWide / 256, (n + 15) / 16), 256, 0, stream>>>(
            raw_q, raw_k, raw_v, k.conv_state, k.conv_q, k.conv_k, k.conv_v,
            conv_q, conv_k, conv_v, n);
        if (snap_kda_base) {
          BF* snap_conv = reinterpret_cast<BF*>(snap_kda_base + kKdaRecElems * sizeof(float));
          k_prefill_kda_save_hist_to_dst<<<3 * kLocalWide / 256, 256, 0, stream>>>(
              raw_q, raw_k, raw_v, k.conv_state, snap_conv, snap_local);
        }
        k_prefill_kda_save_hist_split<<<3 * kLocalWide / 256, 256, 0, stream>>>(
            raw_q, raw_k, raw_v, k.conv_state, n);
        PM("pf_kda_conv");
        if (li == 0 && layer_tap.sub_active()) {
          const size_t lr = static_cast<size_t>(layer_tap.local_row);
          layer_tap.record_sub(conv_q + lr * kLocalWide, kLocalWide, 0, "l0_conv_q", "kda_conv", stream);
          layer_tap.record_sub(conv_k + lr * kLocalWide, kLocalWide, 0, "l0_conv_k", "kda_conv", stream);
          layer_tap.record_sub(conv_v + lr * kLocalWide, kLocalWide, 0, "l0_conv_v", "kda_conv", stream);
        }

        float* snap_state = snap_kda_base ? reinterpret_cast<float*>(snap_kda_base) : nullptr;
        prefill_kda_wy(sub, conv_q, conv_k, conv_v, f_buf, b_buf, gate, k.dt, k.alog, k.o_norm,
                       k.state, att_out, n, stream, kda_wy_mode(), snap_state, do_snap ? snap_local : -1);
        PM("pf_kda_wy");
        if (li == 0 && layer_tap.sub_active()) {
          const size_t lr = static_cast<size_t>(layer_tap.local_row);
          layer_tap.record_sub(att_out + lr * kLocalWide, kLocalWide, 0, "l0_att_out", "kda_wy", stream);
        }
        run_proj_rdma_res(k.o, sub, att_out, kLocalWide, send_h, false,
                          bank, (li % 12) == 0, bank + 1, &ly.before_mlp, nullptr,
                          "pf_kda_oproj", "pf_rdma_attn", "pf_mlp_res");
        if (li == 0 && layer_tap.sub_active()) {
          const size_t lr = static_cast<size_t>(layer_tap.local_row);
          layer_tap.record_sub(x + lr * kHidden, kHidden, 0, "l0_post_attn", "kda_post", stream);
        }
      } else {
        const auto& d = *ly.dsa;
        const bool need_idx = (host_pos + n > kWindow);
        constexpr int kPfMlaBatch = 256;
        const int bsz = std::min(n, kPfMlaBatch);

        BF* qa = sub.take<BF>(static_cast<size_t>(n) * kQrank);
        BF* kva = sub.take<BF>(static_cast<size_t>(n) * kKvWidth);
        BF* gate = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* ik = sub.take<BF>(static_cast<size_t>(n) * kIdxDim);
        BF* iq = need_idx ? sub.take<BF>(static_cast<size_t>(n) * kIdxHeads * kIdxDim) : nullptr;
        float* iw = need_idx ? sub.take<float>(static_cast<size_t>(n) * kIdxHeads) : nullptr;
        BF* att_out = sub.take<BF>(static_cast<size_t>(n) * kLocalWide);
        BF* wv = sub.take<BF>(kLocalHeads * kDim * kCdim);

        // Sharded qa(384), kva(144), ik(32), iw(8) -> tiny 1.14 KB/tok bulk gather!
        {
          PrefillWorkspace dsub = sub;
          BF* qa_l = dsub.take<BF>(static_cast<size_t>(n) * kDsaInLocQa);
          BF* kva_l = dsub.take<BF>(static_cast<size_t>(n) * kDsaInLocKva);
          BF* ik_l = dsub.take<BF>(static_cast<size_t>(n) * kDsaInLocIk);
          BF* iw_l = dsub.take<BF>(static_cast<size_t>(n) * kDsaInLocIw);
          d.qa.gemm(blas, dsub, x, qa_l, n, kDsaInLocQa, false, stream, xq, xsc);
          d.kva.gemm(blas, dsub, x, kva_l, n, kDsaInLocKva, false, stream, xq, xsc);
          d.ik.gemm(blas, dsub, x, ik_l, n, kDsaInLocIk, false, stream);
          d.iw.gemm(blas, dsub, x, iw_l, n, kDsaInLocIw, false, stream);
          BF* p0 = dsub.take<BF>(static_cast<size_t>(n) * (kDsaInLocQa + kDsaInLocKva));
          BF* p1 = dsub.take<BF>(static_cast<size_t>(n) * (kDsaInLocIk + kDsaInLocIw));
          k_pack_two_bf16<<<dim3(((kDsaInLocQa + kDsaInLocKva) + 255) / 256, n), 256, 0, stream>>>(
              qa_l, kDsaInLocQa, kva_l, kDsaInLocKva, p0, n);
          k_pack_two_bf16<<<dim3(((kDsaInLocIk + kDsaInLocIw) + 255) / 256, n), 256, 0, stream>>>(
              ik_l, kDsaInLocIk, iw_l, kDsaInLocIw, p1, n);
          k_pack_two_bf16<<<dim3((kDsaInPackW + 255) / 256, n), 256, 0, stream>>>(
              p0, kDsaInLocQa + kDsaInLocKva, p1, kDsaInLocIk + kDsaInLocIw, send_h, n);
          if (pf_overlap) {
            ck(cudaEventRecord(ev_main, stream), "dsa_in ev_main");
            ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "dsa_in wait_main");
            if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kDsaInPackW * sizeof(BF), bulk_stream))
              throw std::runtime_error("pf DSA in gather failed");
            ck(cudaEventRecord(ev_bulk, bulk_stream), "dsa_in ev_bulk");
            d.g.gemm(blas, dsub, x, gate, n, kLocalWide, false, stream, xq, xsc);
            ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "dsa_in join");
          } else {
            if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kDsaInPackW * sizeof(BF), stream))
              throw std::runtime_error("pf DSA in gather failed");
            d.g.gemm(blas, dsub, x, gate, n, kLocalWide, false, stream, xq, xsc);
          }
          k_unpack_dsa_in<<<dim3((kWorld * kDsaInPackW + 255) / 256, n), 256, 0, stream>>>(
              recv_h, qa, kva, ik, iw, n);
        }
        k_rmsnorm_bf16<<<n, 256, 0, stream>>>(qa, kQrank, d.qn, qa, kQrank, kQrank);
        bool iq_in_flight = false;
        if (need_idx) {
          constexpr int kLocIq = (kIdxHeads * kIdxDim) / kWorld;
          d.iq.gemm(blas, sub, qa, send_h, n, kLocIq, false, stream);
          if (pf_overlap) {
            // P-B: Overlap 8 MiB/rank iq gather on bulk_stream with independent d.qb + kvb unpack + q_absorb!
            ck(cudaEventRecord(ev_main, stream), "dsa_iq ev_main");
            ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "dsa_iq wait_main");
            if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kLocIq * sizeof(BF), bulk_stream))
              throw std::runtime_error("pf DSA iq gather failed");
            ck(cudaEventRecord(ev_bulk1, bulk_stream), "dsa_iq ev_bulk1");
            iq_in_flight = true;
          } else {
            if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kLocIq * sizeof(BF), stream))
              throw std::runtime_error("pf DSA iq gather failed");
            k_unpack_dsa_iq<<<dim3(((kIdxHeads * kIdxDim) / 4 + 255) / 256, n), 256, 0, stream>>>(
                recv_h, iq, n);
          }
        }
        PM("pf_dsa_in");

        // Wave-5B Replicated-KV Local-24-Head Prefill for <=64K (0 MB q_abs & 0 MB dcp_a2a RDMA, 4x less MLA/indexer!)
        // Keeps full 1M DCP=4 path intact for >64K!
        const bool use_local24 = (host_pos + n <= 65536);
        BF* q_abs_loc = sub.take<BF>(static_cast<size_t>(n) * kLocalHeads * kKvWidth);
        BF* o_merged_all = sub.take<BF>(static_cast<size_t>(n) * kLocalHeads * kCdim);

        if (use_local24) {
          const int tot_ctx = host_pos + n;
          __nv_fp8_storage_t* g_kv_fp8 = sub.take<__nv_fp8_storage_t>(static_cast<size_t>(tot_ctx) * kCdim);
          __half* g_kv_sc = sub.take<__half>(static_cast<size_t>(tot_ctx) * 4);
          BF* g_k_pe = sub.take<BF>(static_cast<size_t>(tot_ctx) * kRope);
          __nv_fp8_storage_t* g_idx_fp8 = need_idx ? sub.take<__nv_fp8_storage_t>(static_cast<size_t>(tot_ctx) * kIdxDim) : nullptr;
          __half* g_idx_sc = need_idx ? sub.take<__half>(static_cast<size_t>(tot_ctx)) : nullptr;

          // If past KV exists, pack & gather past slots on bulk_stream OVERLAPPED with qb + q_absorb!
          const int m_max = (host_pos > 0) ? dcp_local_count(host_pos, 0) : 0;
          const int m_mine = (host_pos > 0) ? dcp_local_count(host_pos, rank) : 0;
          DsaPackedSlot* send_kv = (m_max > 0) ? sub.take<DsaPackedSlot>(m_max) : nullptr;
          DsaPackedSlot* recv_kv = (m_max > 0) ? sub.take<DsaPackedSlot>(static_cast<size_t>(kWorld) * m_max) : nullptr;
          if (m_max > 0) {
            if (m_mine > 0)
              k_dsa_pack_dcp_slots<<<m_mine, 256, 0, stream>>>(
                  d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe, d.cache.idx_fp8, d.cache.idx_sc, m_mine, send_kv);
            ck(cudaEventRecord(ev_main1, stream), "l24 kv pack");
            ck(cudaStreamWaitEvent(bulk_stream, ev_main1, 0), "l24 kv wait");
            if (!bring.gather(send_kv, recv_kv, static_cast<size_t>(m_max) * sizeof(DsaPackedSlot), bulk_stream))
              throw std::runtime_error("pf local24 past KV gather failed");
            ck(cudaEventRecord(ev_bulk, bulk_stream), "l24 kv gathered");
          }

          {
            PrefillWorkspace qsub = sub;
            BF* qb = qsub.take<BF>(static_cast<size_t>(n) * kLocalHeads * (kDim + kRope));
            BF* wk = qsub.take<BF>(kLocalHeads * kDim * kCdim);
            BF* q_nope_h = qsub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kDim);
            BF* q_lat_h = qsub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kCdim);
            d.qb.gemm(blas, qsub, qa, qb, n, kLocalHeads * (kDim + kRope), false, stream);
            k_unpack_kvb_split<<<dim3(kCdim / 1024 + 1, kDim, kLocalHeads), 256, 0, stream>>>(
                d.kvb.w8, d.kvb.sc, wk, wv);
            k_prefill_split_qb<<<dim3(kLocalHeads, n), 256, 0, stream>>>(qb, q_nope_h, q_abs_loc, n);
            {
              float alpha = 1.f, beta = 0.f;
              ck_blas(cublasGemmStridedBatchedEx(
                  blas.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                  kCdim, n, kDim, &alpha,
                  wk, CUDA_R_16BF, kCdim, kDim * kCdim,
                  q_nope_h, CUDA_R_16BF, kDim, static_cast<long long>(n) * kDim, &beta,
                  q_lat_h, CUDA_R_16BF, kCdim, static_cast<long long>(n) * kCdim,
                  kLocalHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "pf q_absorb");
            }
            k_prefill_pack_qabs<<<dim3(kLocalHeads, n), 256, 0, stream>>>(q_lat_h, q_abs_loc, n);
            PM("pf_dsa_qabs");
          }

          if (iq_in_flight) {
            ck(cudaStreamWaitEvent(stream, ev_bulk1, 0), "dsa_iq join");
            k_unpack_dsa_iq<<<dim3(((kIdxHeads * kIdxDim) / 4 + 255) / 256, n), 256, 0, stream>>>(
                recv_h, iq, n);
          }
          if (m_max > 0) {
            ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "l24 kv join");
            k_dsa_unpack_global_slots<<<host_pos, 256, 0, stream>>>(
                recv_kv, m_max, host_pos, g_kv_fp8, g_kv_sc, g_k_pe, g_idx_fp8, g_idx_sc);
          }
          k_dsa_quant_store_global_and_dcp<<<n, 256, 0, stream>>>(
              kva, d.kvn, ik, d.ikn, d.ikb, host_pos, n, rank, d.cache.local_cap,
              g_kv_fp8, g_kv_sc, g_k_pe, g_idx_fp8, g_idx_sc,
              d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe, d.cache.idx_fp8, d.cache.idx_sc);
          PM("pf_dsa_g+store");

          if (!need_idx) {
            k_dsa_flash_mla_fp8_prefill_local24_dense_v5<<<dim3(2, (n + 1) / 2), 256, kMlaV5Smem, stream>>>(
                q_abs_loc, n, host_pos, g_kv_fp8, g_kv_sc, g_k_pe, o_merged_all);
            PM("pf_dsa_mla_l24");
          } else {
            // P-B: 4-Way Token-Sharded Exact Global Indexer (kPfIdxBatch=64, SMax=16, 0 H2D copies, overlapped final_ids!)
            PrefillWorkspace isub = sub;
            constexpr int kPfIdxBatch = 64;
            constexpr int kPfIdxSMax = 16;
            const int n_shard = (n + kWorld - 1) / kWorld;
            const int t_start = std::min(n, rank * n_shard);
            const int n_mine = std::min(n_shard, n - t_start);
            const int pf_stride = (tot_ctx + 63) & ~63;
            int* loc_final_ids = isub.take<int>(static_cast<size_t>(n_shard) * kWindow);
            int* pf_final_ids = isub.take<int>(static_cast<size_t>(kWorld) * n_shard * kWindow);
            __half* pf_send_sc = isub.take<__half>(static_cast<size_t>(std::max(1, n_mine)) * kWindow);
            __half* pf_cand_sc = isub.take<__half>(static_cast<size_t>(std::max(1, n_mine)) * kWindow);
            int* pf_cand_cnt = isub.take<int>(std::max(1, n_mine));
            __half* pf_scores = isub.take<__half>(static_cast<size_t>(kPfIdxBatch) * pf_stride);
            __nv_fp8_storage_t* pf_iq_fp8 = isub.take<__nv_fp8_storage_t>(static_cast<size_t>(kPfIdxBatch) * kIdxHeads * kIdxDim);
            float* pf_iw_sc = isub.take<float>(static_cast<size_t>(kPfIdxBatch) * kIdxHeads);
            unsigned* pf_chist = isub.take<unsigned>(static_cast<size_t>(kPfIdxBatch) * 256);
            int* pf_cbin = isub.take<int>(kPfIdxBatch);
            int* pf_gtc = isub.take<int>(kPfIdxBatch);
            int* pf_eqc = isub.take<int>(kPfIdxBatch);
            int* pf_eqi = isub.take<int>(static_cast<size_t>(kPfIdxBatch) * kMaxEqCand);
            __half* pf_eqs = isub.take<__half>(static_cast<size_t>(kPfIdxBatch) * kMaxEqCand);

            for (int u0 = 0; u0 < n_mine; u0 += kPfIdxBatch) {
              const int S = std::min(kPfIdxBatch, n_mine - u0);
              const int t0 = t_start + u0;
              const int pos_t0 = host_pos + t0;
              const int gy = (S + kPfIdxSMax - 1) / kPfIdxSMax;
              const int gx = std::max(24, 96 / gy);
              k_dsa_quant_iq_fp8<<<dim3(kIdxHeads, S), 128, 0, stream>>>(
                  iq + static_cast<size_t>(t0) * kIdxHeads * kIdxDim,
                  iw + static_cast<size_t>(t0) * kIdxHeads,
                  static_cast<const int*>(nullptr), S, pf_iq_fp8, pf_iw_sc, pf_chist, pos_t0);
              k_dsa_idx_v6_pf<kPfIdxSMax><<<dim3(gx, gy), kPfIdxSMax * 32, 0, stream>>>(
                  pf_iq_fp8, pf_iw_sc, g_idx_fp8, g_idx_sc,
                  pos_t0, S, /*rank=*/-1, pf_scores, pf_stride, pf_chist);
              k_dsa_top2048_find_cut<<<S, 256, 0, stream>>>(
                  pf_chist, static_cast<const int*>(nullptr), S, /*rank=*/-1, pf_cbin, pf_gtc, pf_cand_cnt + u0, pf_eqc, pos_t0);
              k_dsa_top2048_compact<<<dim3(48, S), 256, 0, stream>>>(
                  pf_scores, pf_stride, static_cast<const int*>(nullptr), S, /*rank=*/-1, pf_cbin,
                  pf_send_sc + static_cast<size_t>(u0) * kWindow,
                  loc_final_ids + static_cast<size_t>(u0) * kWindow,
                  pf_cand_sc + static_cast<size_t>(u0) * kWindow,
                  pf_cand_cnt + u0, pf_eqi, pf_eqs, pf_eqc, pos_t0);
              k_dsa_top2048_finalize<<<S, 512, 0, stream>>>(
                  pf_scores, pf_stride, static_cast<const int*>(nullptr), S, /*rank=*/-1, pf_cbin, pf_eqi, pf_eqs, pf_eqc,
                  pf_send_sc + static_cast<size_t>(u0) * kWindow,
                  loc_final_ids + static_cast<size_t>(u0) * kWindow,
                  pf_cand_sc + static_cast<size_t>(u0) * kWindow,
                  pf_cand_cnt + u0, pos_t0);
            }
            PM("pf_dsa_idx_l24");
            if (pf_overlap && n_mine > 0) {
              ck(cudaEventRecord(ev_main, stream), "l24 ids ev_main");
              ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "l24 ids wait_main");
              if (!bring.gather(loc_final_ids, pf_final_ids,
                                static_cast<size_t>(n_shard) * kWindow * sizeof(int), bulk_stream))
                throw std::runtime_error("pf local24 final_ids gather failed");
              ck(cudaEventRecord(ev_bulk, bulk_stream), "l24 ids ev_bulk");
              // Overlap 8 MiB/rank final_ids gather with this rank's own n_mine FlashMLA shard!
              k_dsa_flash_mla_fp8_prefill_local24_sparse_v5<<<dim3(1, n_mine), 256, kMlaV5Smem, stream>>>(
                  q_abs_loc + static_cast<size_t>(t_start) * kLocalHeads * kKvWidth,
                  n_mine, host_pos + t_start, g_kv_fp8, g_kv_sc, g_k_pe,
                  loc_final_ids,
                  o_merged_all + static_cast<size_t>(t_start) * kLocalHeads * kCdim);
              ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "l24 ids join");
              PM("pf_dsa_ids_rdma");
              if (t_start > 0) {
                k_dsa_flash_mla_fp8_prefill_local24_sparse_v5<<<dim3(1, t_start), 256, kMlaV5Smem, stream>>>(
                    q_abs_loc, t_start, host_pos, g_kv_fp8, g_kv_sc, g_k_pe, pf_final_ids, o_merged_all);
              }
              const int t_after = t_start + n_mine;
              if (t_after < n) {
                k_dsa_flash_mla_fp8_prefill_local24_sparse_v5<<<dim3(1, n - t_after), 256, kMlaV5Smem, stream>>>(
                    q_abs_loc + static_cast<size_t>(t_after) * kLocalHeads * kKvWidth,
                    n - t_after, host_pos + t_after, g_kv_fp8, g_kv_sc, g_k_pe,
                    pf_final_ids + static_cast<size_t>(t_after) * kWindow,
                    o_merged_all + static_cast<size_t>(t_after) * kLocalHeads * kCdim);
              }
              PM("pf_dsa_mla_l24");
            } else {
              if (!bring.gather(loc_final_ids, pf_final_ids,
                                static_cast<size_t>(n_shard) * kWindow * sizeof(int), stream))
                throw std::runtime_error("pf local24 final_ids gather failed");
              PM("pf_dsa_ids_rdma");
              k_dsa_flash_mla_fp8_prefill_local24_sparse_v5<<<dim3(1, n), 256, kMlaV5Smem, stream>>>(
                  q_abs_loc, n, host_pos, g_kv_fp8, g_kv_sc, g_k_pe, pf_final_ids, o_merged_all);
              PM("pf_dsa_mla_l24");
            }
          }
        } else {
        // Full 1M DCP=4 Ping-Pong q_abs_batch[2] + FlashMLA V5 + All-to-All O+LSE[2] (for >64K!)
        BF* q_abs_batch[2] = {
            sub.take<BF>(static_cast<size_t>(kWorld) * bsz * kLocalHeads * kKvWidth),
            sub.take<BF>(static_cast<size_t>(kWorld) * bsz * kLocalHeads * kKvWidth),
        };
        int* pf_final_ids = need_idx ? sub.take<int>(static_cast<size_t>(n) * kWindow) : nullptr;
        int* pf_final_cnt = need_idx ? sub.take<int>(n) : nullptr;
        {
          PrefillWorkspace qsub = sub;
          BF* qb = qsub.take<BF>(static_cast<size_t>(n) * kLocalHeads * (kDim + kRope));
          BF* wk = qsub.take<BF>(kLocalHeads * kDim * kCdim);
          BF* q_nope_h = qsub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kDim);
          BF* q_lat_h = qsub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kCdim);
          d.qb.gemm(blas, qsub, qa, qb, n, kLocalHeads * (kDim + kRope), false, stream);
          k_unpack_kvb_split<<<dim3(kCdim / 1024 + 1, kDim, kLocalHeads), 256, 0, stream>>>(
              d.kvb.w8, d.kvb.sc, wk, wv);
          k_prefill_split_qb<<<dim3(kLocalHeads, n), 256, 0, stream>>>(qb, q_nope_h, q_abs_loc, n);
          {
            float alpha = 1.f, beta = 0.f;
            ck_blas(cublasGemmStridedBatchedEx(
                blas.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                kCdim, n, kDim, &alpha,
                wk, CUDA_R_16BF, kCdim, kDim * kCdim,
                q_nope_h, CUDA_R_16BF, kDim, static_cast<long long>(n) * kDim, &beta,
                q_lat_h, CUDA_R_16BF, kCdim, static_cast<long long>(n) * kCdim,
                kLocalHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "pf q_absorb");
          }
          k_prefill_pack_qabs<<<dim3(kLocalHeads, n), 256, 0, stream>>>(q_lat_h, q_abs_loc, n);
          PM("pf_dsa_qabs");
        }

        if (!need_idx) {
          ck(cudaEventRecord(ev_main, stream), "qabs0 ev_main");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "qabs0 wait_main");
          if (!bring.gather(q_abs_loc, q_abs_batch[0],
                            static_cast<size_t>(bsz) * kLocalHeads * kKvWidth * sizeof(BF), bulk_stream))
            throw std::runtime_error("pf q_abs batch0 gather failed");
          ck(cudaEventRecord(ev_q_ready[0], bulk_stream), "qabs0 ev_ready");
        }

        k_dsa_store_dcp_fp8<<<n, 256, 0, stream>>>(
            kva, d.kvn, ik, d.ikn, d.ikb, static_cast<const int*>(nullptr), n, rank, d.cache.local_cap,
            d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe, d.cache.idx_fp8, d.cache.idx_sc, host_pos);
        if (!need_idx) PM("pf_dsa_g+store");

        if (need_idx) {
          if (iq_in_flight) {
            ck(cudaStreamWaitEvent(stream, ev_bulk1, 0), "dsa_iq join_1m");
            k_unpack_dsa_iq<<<dim3(((kIdxHeads * kIdxDim) / 4 + 255) / 256, n), 256, 0, stream>>>(
                recv_h, iq, n);
          }
          PrefillWorkspace isub = sub;
          constexpr int kPfIdxBatch = 64;
          constexpr int kPfIdxSMax = 16;
          const int pf_stride = (dcp_local_count(host_pos + n, rank) + 63) & ~63;
          __half* pf_send_sc = isub.take<__half>(static_cast<size_t>(n) * kWindow);
          __half* pf_recv_sc = isub.take<__half>(static_cast<size_t>(kWorld) * n * kWindow);
          int* pf_cand_ids = isub.take<int>(static_cast<size_t>(n) * kWindow);
          __half* pf_cand_sc = isub.take<__half>(static_cast<size_t>(n) * kWindow);
          int* pf_cand_cnt = isub.take<int>(n);
          __half* pf_scores = isub.take<__half>(static_cast<size_t>(kPfIdxBatch) * pf_stride);
          __nv_fp8_storage_t* pf_iq_fp8 = isub.take<__nv_fp8_storage_t>(static_cast<size_t>(kPfIdxBatch) * kIdxHeads * kIdxDim);
          float* pf_iw_sc = isub.take<float>(static_cast<size_t>(kPfIdxBatch) * kIdxHeads);
          unsigned* pf_chist = isub.take<unsigned>(static_cast<size_t>(kPfIdxBatch) * 256);
          int* pf_cbin = isub.take<int>(kPfIdxBatch);
          int* pf_gtc = isub.take<int>(kPfIdxBatch);
          int* pf_eqc = isub.take<int>(kPfIdxBatch);
          int* pf_eqi = isub.take<int>(static_cast<size_t>(kPfIdxBatch) * kMaxEqCand);
          __half* pf_eqs = isub.take<__half>(static_cast<size_t>(kPfIdxBatch) * kMaxEqCand);

          for (int t0 = 0; t0 < n; t0 += kPfIdxBatch) {
            const int S = std::min(kPfIdxBatch, n - t0);
            const int pos_t0 = host_pos + t0;
            const int gy = (S + kPfIdxSMax - 1) / kPfIdxSMax;
            const int gx = std::max(24, 96 / gy);
            k_dsa_quant_iq_fp8<<<dim3(kIdxHeads, S), 128, 0, stream>>>(
                iq + static_cast<size_t>(t0) * kIdxHeads * kIdxDim,
                iw + static_cast<size_t>(t0) * kIdxHeads,
                static_cast<const int*>(nullptr), S, pf_iq_fp8, pf_iw_sc, pf_chist, pos_t0);
            k_dsa_idx_v6_pf<kPfIdxSMax><<<dim3(gx, gy), kPfIdxSMax * 32, 0, stream>>>(
                pf_iq_fp8, pf_iw_sc, d.cache.idx_fp8, d.cache.idx_sc,
                pos_t0, S, rank, pf_scores, pf_stride, pf_chist);
            k_dsa_top2048_find_cut<<<S, 256, 0, stream>>>(
                pf_chist, static_cast<const int*>(nullptr), S, rank, pf_cbin, pf_gtc, pf_cand_cnt + t0, pf_eqc, pos_t0);
            k_dsa_top2048_compact<<<dim3(48, S), 256, 0, stream>>>(
                pf_scores, pf_stride, static_cast<const int*>(nullptr), S, rank, pf_cbin,
                pf_send_sc + static_cast<size_t>(t0) * kWindow,
                pf_cand_ids + static_cast<size_t>(t0) * kWindow,
                pf_cand_sc + static_cast<size_t>(t0) * kWindow,
                pf_cand_cnt + t0, pf_eqi, pf_eqs, pf_eqc, pos_t0);
            k_dsa_top2048_finalize<<<S, 512, 0, stream>>>(
                pf_scores, pf_stride, static_cast<const int*>(nullptr), S, rank, pf_cbin, pf_eqi, pf_eqs, pf_eqc,
                pf_send_sc + static_cast<size_t>(t0) * kWindow,
                pf_cand_ids + static_cast<size_t>(t0) * kWindow,
                pf_cand_sc + static_cast<size_t>(t0) * kWindow,
                pf_cand_cnt + t0, pos_t0);
          }
          PM("pf_dsa_idx_v6");
          if (!bring.gather(pf_send_sc, pf_recv_sc, static_cast<size_t>(n) * kWindow * sizeof(__half), stream))
            throw std::runtime_error("pf DSA bulk top2048 gather failed");
          ck(cudaEventRecord(ev_main, stream), "idx qabs0 ev_main");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "idx qabs0 wait_main");
          if (!bring.gather(q_abs_loc, q_abs_batch[0],
                            static_cast<size_t>(bsz) * kLocalHeads * kKvWidth * sizeof(BF), bulk_stream))
            throw std::runtime_error("pf idx q_abs batch0 gather failed");
          ck(cudaEventRecord(ev_q_ready[0], bulk_stream), "idx qabs0 ev_ready");

          k_dsa_global_top2048<<<n, 512, 0, stream>>>(
              pf_recv_sc, pf_cand_ids, pf_cand_sc, pf_cand_cnt,
              static_cast<const int*>(nullptr), n, rank, pf_final_ids, pf_final_cnt, host_pos);
          PM("pf_dsa_topglb");
        }

        {
          PrefillWorkspace msub = sub;
          uint8_t* dcp_send_pf[2] = {
              msub.take<uint8_t>(static_cast<size_t>(kWorld) * bsz * kDcpSliceRowBytes),
              msub.take<uint8_t>(static_cast<size_t>(kWorld) * bsz * kDcpSliceRowBytes),
          };
          uint8_t* dcp_recv_pf[2] = {
              msub.take<uint8_t>(static_cast<size_t>(kWorld) * bsz * kDcpSliceRowBytes),
              msub.take<uint8_t>(static_cast<size_t>(kWorld) * bsz * kDcpSliceRowBytes),
          };
          int prev_t0 = -1, prev_S = 0, prev_buf = 0;
          int b_idx = 0;
          for (int t0 = 0; t0 < n; t0 += kPfMlaBatch, ++b_idx) {
            const int S = std::min(kPfMlaBatch, n - t0);
            const int cur = b_idx & 1;
            const int nxt = cur ^ 1;
            const int next_t0 = t0 + kPfMlaBatch;
            if (next_t0 < n) {
              const int next_S = std::min(kPfMlaBatch, n - next_t0);
              if (!bring.gather(q_abs_loc + static_cast<size_t>(next_t0) * kLocalHeads * kKvWidth,
                                q_abs_batch[nxt],
                                static_cast<size_t>(next_S) * kLocalHeads * kKvWidth * sizeof(BF),
                                bulk_stream))
                throw std::runtime_error("pf q_abs next gather failed");
              ck(cudaEventRecord(ev_q_ready[nxt], bulk_stream), "qabs nxt ready");
            }
            ck(cudaStreamWaitEvent(stream, ev_q_ready[cur], 0), "mla wait qabs");
            if (!need_idx) {
              k_dsa_flash_mla_fp8_prefill_dense2_v5<<<dim3(kHeads / 16, (S + 1) / 2), 256, kMlaV5Smem, stream>>>(
                  q_abs_batch[cur], S, 0, S, host_pos + t0, rank,
                  d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe, dcp_send_pf[cur]);
            } else {
              k_dsa_flash_mla_fp8_prefill_sparse2_v5<<<dim3(kHeads / 32, S), 256, kMlaV5Smem, stream>>>(
                  q_abs_batch[cur], S, 0, S, host_pos + t0, rank,
                  d.cache.kv_fp8, d.cache.kv_sc, d.cache.k_pe,
                  pf_final_ids + static_cast<size_t>(t0) * kWindow,
                  pf_final_cnt + t0,
                  dcp_send_pf[cur]);
            }
            ck(cudaEventRecord(ev_mla_send[cur], stream), "mla ev_send");
            ck(cudaStreamWaitEvent(bulk_stream, ev_mla_send[cur], 0), "mla bulk wait");
            if (!bring.alltoall(dcp_send_pf[cur], dcp_recv_pf[cur],
                                static_cast<size_t>(S) * kDcpSliceRowBytes, bulk_stream))
              throw std::runtime_error("pf DSA bulk O+LSE alltoall failed");
            ck(cudaEventRecord(ev_mla_recv[cur], bulk_stream), "mla ev_recv");

            if (prev_t0 >= 0) {
              ck(cudaStreamWaitEvent(stream, ev_mla_recv[prev_buf], 0), "mla merge wait");
              k_dsa_dcp_merge_ranks_a2a<<<dim3(kLocalHeads, prev_S), 256, 0, stream>>>(
                  dcp_recv_pf[prev_buf], prev_S,
                  o_merged_all + static_cast<size_t>(prev_t0) * kLocalHeads * kCdim);
            }
            prev_t0 = t0; prev_S = S; prev_buf = cur;
          }
          if (prev_t0 >= 0) {
            ck(cudaStreamWaitEvent(stream, ev_mla_recv[prev_buf], 0), "mla merge tail");
            k_dsa_dcp_merge_ranks_a2a<<<dim3(kLocalHeads, prev_S), 256, 0, stream>>>(
                dcp_recv_pf[prev_buf], prev_S,
                o_merged_all + static_cast<size_t>(prev_t0) * kLocalHeads * kCdim);
          }
        }
        PM("pf_dsa_mla_loop");
        }

        {
          PrefillWorkspace osub = sub;
          BF* q_lat_h = osub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kCdim);
          BF* q_nope_h = osub.take<BF>(static_cast<size_t>(kLocalHeads) * n * kDim);
          k_prefill_transpose_omerged<<<dim3(kLocalHeads, n), 256, 0, stream>>>(o_merged_all, q_lat_h, n);
          float alpha = 1.f, beta = 0.f;
          ck_blas(cublasGemmStridedBatchedEx(
              blas.handle, CUBLAS_OP_T, CUBLAS_OP_N,
              kDim, n, kCdim, &alpha,
              wv, CUDA_R_16BF, kCdim, kDim * kCdim,
              q_lat_h, CUDA_R_16BF, kCdim, static_cast<long long>(n) * kCdim, &beta,
              q_nope_h, CUDA_R_16BF, kDim, static_cast<long long>(n) * kDim,
              kLocalHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "pf v_expand");
          k_prefill_expand_gate_pack<<<dim3(kLocalHeads, n), 256, 0, stream>>>(q_nope_h, gate, att_out, n);
        }
        run_proj_rdma_res(d.o, sub, att_out, kLocalWide, send_h, false,
                          bank, (li % 12) == 0, bank + 1, &ly.before_mlp, nullptr,
                          "pf_dsa_out", "pf_rdma_attn", "pf_mlp_res");
      }
      if (layer_tap.active()) {
        layer_tap.record(x + static_cast<size_t>(layer_tap.local_row) * kHidden, li,
                         "post_attn", ly.kda ? "kda" : "dsa", stream);
      }

      sub = ws;
      xq = nullptr; xsc = nullptr;
      if (blas.use_w8a8 && n >= 32) {
        xq = sub.take<int8_t>(static_cast<size_t>(n) * kHidden);
        xsc = sub.take<float>(n);
        k_quant_act_i8<<<n, 256, 0, stream>>>(x, kHidden, xq, xsc);
      }

      const V2ResWeights* next_rw = (li + 1 < kLayers) ? &stack[li + 1].before_attn : nullptr;
      const int tap_idx = (li + 1 < kLayers) ? tap_index_at(li + 1) : -1;
      BF* tap_dst = (taps && tap_idx >= 0) ? (taps + tap_idx * kHidden) : nullptr;

      if (ly.dense) {
        const auto& dm = *ly.dense;
        BF* dg = sub.take<BF>(static_cast<size_t>(n) * kLocalDense);
        BF* du = sub.take<BF>(static_cast<size_t>(n) * kLocalDense);
        dm.gate.gemm(blas, sub, x, dg, n, kLocalDense, false, stream, xq, xsc);
        dm.up.gemm(blas, sub, x, du, n, kLocalDense, false, stream, xq, xsc);
        k_situ_bf16<<<(static_cast<size_t>(n) * kLocalDense + 1023) / 1024, 256, 0, stream>>>(
            dg, du, n * kLocalDense);
        run_proj_rdma_res(dm.down, sub, dg, kLocalDense, send_h, false,
                          bank, false, bank + 1, next_rw, tap_dst,
                          "pf_dense_dn", "pf_rdma_ffn", "pf_attn_res");
      } else {
        const auto& m = *ly.moe;
        constexpr int kCrWidth = CrRow::words;
        BF* comp_full = sub.take<BF>(static_cast<size_t>(n) * kLatent);
        float* logits_r = sub.take<float>(static_cast<size_t>(n) * kExperts);
        Route* routes = sub.take<Route>(static_cast<size_t>(n) * kTop);
        BF* sg = sub.take<BF>(static_cast<size_t>(n) * kLocalShared);

        // 1) Compress + Router -> OVERLAP pf_rdma_cr (bulk_stream) with shared gate+up+SiTU (stream)!
        {
          PrefillWorkspace csub = sub;
          // Write directly into the two disjoint fields of each gathered row.
          m.compress.gemm(blas, csub, x, send_h, n, kCrWidth, false, stream, xq, xsc);
          blas.bf16_mm_f32(m.router.bf, x, reinterpret_cast<CrRow*>(send_h)->logits,
                           n, kLocalExperts, kHidden, CrRow::float_stride);
        }
        PM("pf_moe_cr");
        if (pf_overlap) {
          ck(cudaEventRecord(ev_main, stream), "cr ev_main");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "cr wait_main");
          if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kCrWidth * sizeof(BF), bulk_stream))
            throw std::runtime_error("pf MoE cr gather failed");
          ck(cudaEventRecord(ev_bulk, bulk_stream), "cr ev_bulk");
          {
            PrefillWorkspace ssub = sub;
            BF* su = ssub.take<BF>(static_cast<size_t>(n) * kLocalShared);
            m.gate.gemm(blas, ssub, x, sg, n, false, stream);
            m.up.gemm(blas, ssub, x, su, n, false, stream);
            k_situ_bf16<<<(static_cast<size_t>(n) * kLocalShared + 1023) / 1024, 256, 0, stream>>>(
                sg, su, n * kLocalShared);
          }
          ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "cr join");
          k_unpack_comp_router<<<dim3((kWorld * kCrWidth + 255) / 256, n), 256, 0, stream>>>(
              reinterpret_cast<const CrRow*>(recv_h), comp_full, logits_r, n);
          k_prefill_route<<<n, 256, 0, stream>>>(logits_r, m.bias, routes, d_invalid);
        } else {
          if (!bring.gather(send_h, recv_h, static_cast<size_t>(n) * kCrWidth * sizeof(BF), stream))
            throw std::runtime_error("pf MoE cr gather failed");
          {
            PrefillWorkspace ssub = sub;
            BF* su = ssub.take<BF>(static_cast<size_t>(n) * kLocalShared);
            m.gate.gemm(blas, ssub, x, sg, n, false, stream);
            m.up.gemm(blas, ssub, x, su, n, false, stream);
            k_situ_bf16<<<(static_cast<size_t>(n) * kLocalShared + 1023) / 1024, 256, 0, stream>>>(
                sg, su, n * kLocalShared);
          }
          k_unpack_comp_router<<<dim3((kWorld * kCrWidth + 255) / 256, n), 256, 0, stream>>>(
              reinterpret_cast<const CrRow*>(recv_h), comp_full, logits_r, n);
          k_prefill_route<<<n, 256, 0, stream>>>(logits_r, m.bias, routes, d_invalid);
        }
        PM("pf_sh_gu+rdma_cr");

        // 2) Wave-6I Native N=8 MoE writing [4][n][kLocalLatent] directly for 1-phase Column-ReduceScatter!
        const bool ep_col_rs = (n >= 64);
        prefill_tp4_experts(sub, m.tables, routes, comp_full, send_h, n, stream, ep_col_rs);
        PM("pf_moe_jangt");

        // 3) Wave-6I Column-ReduceScatter alltoall + quarter-reduce + bring.gather(ss) ALL overlapped with shared_down!
        const size_t ep_slice_bytes = static_cast<size_t>(n) * kLocalLatent * sizeof(BF);
        BF* comp_q = sub.take<BF>(static_cast<size_t>(n) * kLocalLatent);
        float* ss_loc = ep_col_rs ? sub.take<float>(n_pad) : nullptr;
        float* ss_all = ep_col_rs ? sub.take<float>(static_cast<size_t>(kWorld) * n_pad) : nullptr;
        if (pf_overlap) {
          ck(cudaEventRecord(ev_main, stream), "ep ev_main");
          ck(cudaStreamWaitEvent(bulk_stream, ev_main, 0), "ep wait_main");
          if (ep_col_rs) {
            if (!bring.alltoall(send_h, recv_h, ep_slice_bytes, bulk_stream))
              throw std::runtime_error("pf MoE TP4 col-RS alltoall failed");
            k_ep_reduce_quarter_ss<<<n, 128, 0, bulk_stream>>>(recv_h, n, comp_q, ss_loc);
            if (!bring.gather(ss_loc, ss_all, static_cast<size_t>(n_pad) * sizeof(float), bulk_stream))
              throw std::runtime_error("pf MoE EP ss gather failed");
          } else {
            if (!bring.allreduce_bf16(send_h, send_h, static_cast<size_t>(n) * kLatent * sizeof(BF), bulk_stream))
              throw std::runtime_error("pf MoE TP4 allreduce failed");
          }
          ck(cudaEventRecord(ev_bulk, bulk_stream), "ep ev_bulk");
          {
            PrefillWorkspace dsub = sub;
            if (m.down_q6) m.down_q6->gemm(blas, dsub, sg, send_h2, n, false, stream);
            else m.down_bf.gemm(blas, dsub, sg, send_h2, n, kHidden, false, stream);
          }
          ck(cudaStreamWaitEvent(stream, ev_bulk, 0), "ep join");
        } else {
          if (ep_col_rs) {
            if (!bring.alltoall(send_h, recv_h, ep_slice_bytes, stream))
              throw std::runtime_error("pf MoE TP4 col-RS alltoall failed");
            k_ep_reduce_quarter_ss<<<n, 128, 0, stream>>>(recv_h, n, comp_q, ss_loc);
            if (!bring.gather(ss_loc, ss_all, static_cast<size_t>(n_pad) * sizeof(float), stream))
              throw std::runtime_error("pf MoE EP ss gather failed");
          } else {
            if (!bring.allreduce_bf16(send_h, send_h, static_cast<size_t>(n) * kLatent * sizeof(BF), stream))
              throw std::runtime_error("pf MoE TP4 allreduce failed");
          }
          {
            PrefillWorkspace dsub = sub;
            if (m.down_q6) m.down_q6->gemm(blas, dsub, sg, send_h2, n, false, stream);
            else m.down_bf.gemm(blas, dsub, sg, send_h2, n, kHidden, false, stream);
          }
        }
        PM("pf_sh_dn+rdma_ep");

        if (ep_col_rs) {
          k_ep_apply_norm_quarter<<<n, 128, 0, stream>>>(comp_q, ss_all, m.norm, rank, n, n_pad);
        } else {
          k_latent_norm_bf16_red_local<<<n, 256, 0, stream>>>(send_h, m.norm, rank, comp_q, n);
        }
        // 4) Wave-5 2-half pipelined expand + RS+AG FFN RDMA + Mixed AttnRes!
        run_proj_rdma_res(m.expand, sub, comp_q, kLocalLatent, send_h2, /*proj_add=*/true,
                          bank, false, bank + 1, next_rw, tap_dst,
                          "pf_moe_expand", "pf_rdma_ffn", "pf_attn_res");
      }
      if (layer_tap.active() && li + 1 < kLayers) {
        layer_tap.record(x + static_cast<size_t>(layer_tap.local_row) * kHidden, li,
                         "post_mlp", ly.dense ? "dense" : "moe", stream);
      }
    }

    // Append ONLY the surviving tail taps (<= 1024 rows) to DFlash2's circular ring!
    // When an in-chunk snapshot is active, first commit up to `snap_local`, checkpoint `snap_slot`,
    // then commit any surviving tail rows after `snap_local` (zero effect on target logits).
    if (draft) {
      auto append_taps = [&](int row_start, int row_end) {
        const int cnt = row_end - row_start;
        if (cnt <= 0 || !taps) return;
        const BF* src = taps + static_cast<size_t>(row_start - tap_r0) * kTapWidth;
        if (cnt > kMaxDecR) {
          draft->append_rows_bulk(ws, blas, src, cnt, host_pos + row_start, bring, stream);
        } else {
          draft->append_rows(src, cnt, nullptr, host_pos + row_start, dring, stream);
        }
      };
      if (do_snap) {
        append_taps(snap_tap_r0, snap_local);
        draft->checkpoint(snap_slot, true, stream);
        if (tap_keep > 0) {
          const int tail_r0 = std::max(snap_local, end_tap_r0);
          append_taps(tail_r0, n);
        }
        PM("pf_draft_taps");
      } else if (taps && tap_cnt > 0) {
        append_taps(tap_r0, n);
        PM("pf_draft_taps");
      }
    }

    // Optional last-token logits & greedy argmax!
    if (need_logits) {
      if (use_attnres_sp) {
        const int last_g = n - 1;
        const int last_owner = (last_g < sp_h0) ? (last_g / sp_s0) : ((last_g - sp_h0) / sp_s1);
        const int last_lr = (last_g < sp_h0)
                                ? (last_g - last_owner * sp_s0)
                                : (sp_s0 + (last_g - sp_h0) - last_owner * sp_s1);
        if (rank == last_owner) {
          k_attn_res_norm_mixed<<<1, 256, 0, stream>>>(
              frame_sealed + static_cast<size_t>(last_lr) * 8 * kHidden,
              frame_active + static_cast<size_t>(last_lr) * kHidden,
              blocks_for(kLayers) + 1,
              out_res.proj, out_res.norm, out_res.gamma, dec_x);
        } else {
          ck(cudaMemsetAsync(dec_x, 0, kHidden * sizeof(BF), stream), "sp zero dec_x");
        }
        if (!dring.allreduce_bf16(dec_x, dec_x, kHidden * sizeof(BF), stream))
          throw std::runtime_error("pf SP last-row dec_x allreduce failed");
      } else {
        k_attn_res_norm_mixed<<<1, 256, 0, stream>>>(
            frame_sealed + static_cast<size_t>(n - 1) * 8 * kHidden,
            frame_active + static_cast<size_t>(n - 1) * kHidden,
            blocks_for(kLayers) + 1,
            out_res.proj, out_res.norm, out_res.gamma, dec_x);
      }
      if (layer_tap.active() && layer_tap.local_row == n - 1) {
        layer_tap.record(dec_x, kLayers - 1, "final_dec_x", "out", stream);
      }
      bf16_gemv(dec_x, kHidden, 1, kHidden, lm_head_shard, kLocalVocab,
                dec_vocab_logits, kLocalVocab, true, false, stream);
      glm53_pdl::launch(k_local_argmax, dim3(1), 256, 0, stream, dec_vocab_logits, 1, rank, dec_arg_send);
      if (!dring.gather(dec_arg_send, dec_arg_recv, sizeof(ArgmaxPair), stream))
        throw std::runtime_error("pf argmax gather failed");
      glm53_pdl::launch(k_global_argmax, dim3(1), 32, 0, stream, dec_arg_recv, 1, d_pred_ids);
      int tok = -1;
      ck(cudaMemcpyAsync(&tok, d_pred_ids, sizeof(int), cudaMemcpyDeviceToHost, stream), "pf tok D2H");
      ck(cudaStreamSynchronize(stream), "pf tok sync");
      if (out_next_tok) *out_next_tok = tok;
    }

    const int snap_saved_pos = do_snap ? (host_pos + snap_local) : -1;
    host_pos += n;
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "pf pos update");
    int bad = 0;
    ck(cudaMemcpyAsync(&bad, d_invalid, sizeof(int), cudaMemcpyDeviceToHost, stream), "check route");
    ck(cudaStreamSynchronize(stream), "pf end sync");
    if (bad) throw std::runtime_error("non-finite router score during prefill");
    if (do_snap) ckpt_pos[snap_slot] = snap_saved_pos;
  }

  // Gather full-vocab 163,840 FP32 logits from dec_vocab_logits (40,960 floats/rank) onto rank 0 host buffer.
  std::vector<float> gather_full_logits() {
    float* full_dev = reinterpret_cast<float*>(prefill_ws_mem);
    if (!decode_ring->gather(dec_vocab_logits, full_dev, static_cast<size_t>(kLocalVocab) * sizeof(float), stream))
      throw std::runtime_error("full logits gather failed");
    std::vector<float> out;
    if (rank == 0) {
      out.resize(kVocab);
      ck(cudaMemcpyAsync(out.data(), full_dev, static_cast<size_t>(kVocab) * sizeof(float),
                         cudaMemcpyDeviceToHost, stream), "full logits D2H");
    }
    ck(cudaStreamSynchronize(stream), "full logits sync");
    return out;
  }

  // Fast single-token forward returning full-vocab FP32 logits (for serve.py F <pos> 1 and sampled decode).
  std::pair<std::vector<float>, double> forward_single_logits(int tok) {
    if (tok < 0 || tok >= kVocab || host_pos >= max_ctx)
      throw std::invalid_argument("invalid single-token F request");
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    flush_kda_pending();
    const int old_pos = host_pos;
    auto t0 = std::chrono::steady_clock::now();
    ck(cudaMemcpyAsync(d_toks, &tok, sizeof(int), cudaMemcpyHostToDevice, stream), "F1 tok H2D");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "F1 pos H2D");
    cudaGraphExec_t gx = (host_pos + 1 <= kWindow) ? gx_ar1_short : gx_ar1_long;
    ck(cudaGraphLaunch(gx, stream), "F1 launch gx_ar1");
    host_pos += 1;
    if (use_draft && draft)
      draft->append_rows(dec_taps, 1, nullptr, old_pos, *decode_ring, stream);
    auto logits = gather_full_logits();
    int bad = 0;
    ck(cudaMemcpyAsync(&bad, d_invalid, sizeof(int), cudaMemcpyDeviceToHost, stream), "F1 check invalid");
    ck(cudaStreamSynchronize(stream), "F1 end sync");
    if (bad) throw std::runtime_error("non-finite router score during F1");
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {std::move(logits), ms};
  }

  // Run `steps` pure AR decode steps via captured `gx_ar1` CUDA Graph!
  std::pair<std::vector<int>, double> run_ar_decode(int first_tok, int steps, int eos_id) {
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    flush_kda_pending();
    ck(cudaMemcpyAsync(d_toks, &first_tok, sizeof(int), cudaMemcpyHostToDevice, stream), "ar init tok");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "ar init pos");
    ck(cudaStreamSynchronize(stream), "ar prep sync");
    std::vector<int> out;
    out.reserve(steps);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < steps && host_pos < max_ctx; ++i) {
      const int old_pos = host_pos;
      cudaGraphExec_t gx = (host_pos + 1 <= kWindow) ? gx_ar1_short : gx_ar1_long;
      ck(cudaGraphLaunch(gx, stream), "launch gx_ar1");
      if (steps == 1 && use_draft && draft)
        draft->append_rows(dec_taps, 1, nullptr, old_pos, *decode_ring, stream);
      ck(cudaMemcpyAsync(h_step_out, d_step_out, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream), "ar D2H");
      ck(cudaStreamSynchronize(stream), "ar step sync");
      int tok = h_step_out[1];
      out.push_back(tok);
      host_pos += 1;
      if (eos_id >= 0 && tok == eos_id) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {std::move(out), ms};
  }

  // Run full DFlash2 speculative decode via captured `gx_ver5` CUDA Graph!
  // Zero Python/SSH roundtrips between tokens!
  struct SpecResult {
    std::vector<int> tokens;
    double ms = 0.0;
    int rounds = 0, proposed = 0, accepted = 0;
  };
  SpecResult run_spec_decode(int first_tok, int max_tokens, int eos_id) {
    if (!use_draft || !draft) throw std::runtime_error("spec decode requested without draft");
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    flush_kda_pending();
    int vp[4] = {kDraftLen, -1, -1, 0};
    ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "spec vparams");
    ck(cudaMemcpyAsync(d_anchor, &first_tok, sizeof(int), cudaMemcpyHostToDevice, stream), "spec anchor");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "spec pos");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "spec stats zero");
    // Propose initial 4 drafts for first_tok (so d_toks[0..4] = [first_tok, d1, d2, d3, d4])!
    draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, *decode_ring, stream);
    ck(cudaStreamSynchronize(stream), "spec init propose sync");

    SpecResult res;
    res.tokens.reserve(max_tokens + kDraftLen);
    auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(res.tokens.size()) < max_tokens && host_pos + kDraftLen <= max_ctx) {
      cudaGraphExec_t gx = (host_pos + kDraftLen <= kWindow) ? gx_ver5_short : gx_ver5_long;
      ck(cudaGraphLaunch(gx, stream), "launch gx_ver5");
      ck(cudaMemcpyAsync(h_step_out, d_step_out, (kDraftLen + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
         "spec step D2H");
      ck(cudaStreamSynchronize(stream), "spec step sync");
      int n_commit = h_step_out[0];
      host_pos += n_commit;
      bool hit_eos = false;
      for (int i = 0; i < n_commit; ++i) {
        int tok = h_step_out[1 + i];
        res.tokens.push_back(tok);
        if ((eos_id >= 0 && tok == eos_id) || static_cast<int>(res.tokens.size()) >= max_tokens) {
          hit_eos = true;
          break;
        }
      }
      if (hit_eos) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int st[4] = {};
    ck(cudaMemcpyAsync(st, d_vstats, 4 * sizeof(int), cudaMemcpyDeviceToHost, stream), "vstats D2H");
    ck(cudaStreamSynchronize(stream), "vstats sync");
    res.rounds = st[0];
    res.proposed = st[1];
    res.accepted = st[2];
    return res;
  }

  // Single-round primed streaming DFlash2 verify (`U <anchor> <max_emit> <stop0> <stop1>`).
  SpecResult run_verify_step(int anchor, int max_emit, int stop0, int stop1) {
    if (!use_draft || !draft) throw std::runtime_error("verify step requested without draft");
    if (anchor < 0 || anchor >= kVocab || max_emit < 1 || max_emit > kDraftLen || host_pos + kDraftLen > max_ctx)
      throw std::invalid_argument("invalid U verify request");
    auto t0 = std::chrono::steady_clock::now();
    if (!spec_primed || spec_primed_sampled || spec_primed_anchor != anchor || spec_primed_pos != host_pos) {
      flush_kda_pending();
      ck(cudaMemcpyAsync(d_anchor, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream), "U anchor");
      ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "U pos");
      draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, *decode_ring, stream);
    }
    int vp[4] = {max_emit, stop0, stop1, 0};
    ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "U vparams");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "U stats zero");
    cudaGraphExec_t gx = (host_pos + kDraftLen <= kWindow) ? gx_ver5_short : gx_ver5_long;
    ck(cudaGraphLaunch(gx, stream), "U launch gx_ver5");
    ck(cudaMemcpyAsync(h_step_out, d_step_out, (kDraftLen + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
       "U step D2H");
    int st[4] = {};
    ck(cudaMemcpyAsync(st, d_vstats, sizeof(st), cudaMemcpyDeviceToHost, stream), "U stats D2H");
    ck(cudaStreamSynchronize(stream), "U step sync");
    auto t1 = std::chrono::steady_clock::now();

    SpecResult res;
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.rounds = st[0];
    res.proposed = st[1];
    res.accepted = st[2];
    const int n_commit = std::clamp(h_step_out[0], 1, max_emit);
    res.tokens.resize(n_commit);
    bool hit_stop = false;
    for (int i = 0; i < n_commit; ++i) {
      int tok = h_step_out[1 + i];
      res.tokens[i] = tok;
      if (tok < 0 || (stop0 >= 0 && tok == stop0) || (stop1 >= 0 && tok == stop1)) hit_stop = true;
    }
    host_pos += n_commit;
    const int last_tok = res.tokens.back();
    if (!hit_stop && last_tok >= 0 && last_tok < kVocab && host_pos + kDraftLen <= max_ctx) {
      spec_primed = true;
      spec_primed_sampled = false;
      spec_primed_anchor = last_tok;
      spec_primed_pos = host_pos;
    } else {
      spec_primed = false;
      spec_primed_sampled = false;
      spec_primed_anchor = -1;
      spec_primed_pos = -1;
    }
    return res;
  }

  static bool same_sp(const SampleParams& a, const SampleParams& b) {
    return a.temp == b.temp && a.top_p == b.top_p && a.top_k == b.top_k && a.seed == b.seed;
  }

  // Single-token GPU sampled AR decode (`AS <tok> <temp> <top_p> <top_k> <seed>`) -> kills 640 KiB pipe + Python sort!
  std::pair<int, double> run_ar_sampled_step(int tok, const SampleParams& sp) {
    if (tok < 0 || tok >= kVocab || host_pos >= max_ctx)
      throw std::invalid_argument("invalid AS sampled step request");
    spec_primed = false;
    spec_primed_sampled = false;
    flush_kda_pending();
    const int old_pos = host_pos;
    auto t0 = std::chrono::steady_clock::now();
    ck(cudaMemcpyAsync(d_samp_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream), "AS sp H2D");
    ck(cudaMemcpyAsync(d_toks, &tok, sizeof(int), cudaMemcpyHostToDevice, stream), "AS tok H2D");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "AS pos H2D");
    cudaGraphExec_t gx = (host_pos + 1 <= kWindow) ? gx_ar1_samp_short : gx_ar1_samp_long;
    ck(cudaGraphLaunch(gx, stream), "AS launch gx_ar1_samp");
    if (use_draft && draft)
      draft->append_rows(dec_taps, 1, nullptr, old_pos, *decode_ring, stream);
    ck(cudaMemcpyAsync(h_step_out, d_step_out, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream), "AS D2H");
    int bad = 0;
    ck(cudaMemcpyAsync(&bad, d_invalid, sizeof(int), cudaMemcpyDeviceToHost, stream), "AS check invalid");
    ck(cudaStreamSynchronize(stream), "AS sync");
    if (bad) throw std::runtime_error("non-finite router score during AS");
    host_pos += 1;
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {h_step_out[1], ms};
  }

  // Single-round primed GPU sampled DFlash2 verify (`US <anchor> <max_emit> <stop0> <stop1> <temp> <top_p> <top_k> <seed>`).
  SpecResult run_verify_sampled_step(int anchor, int max_emit, int stop0, int stop1, const SampleParams& sp) {
    if (!use_draft || !draft) throw std::runtime_error("sampled verify requested without draft");
    if (anchor < 0 || anchor >= kVocab || max_emit < 1 || max_emit > kDraftLen || host_pos + kDraftLen > max_ctx)
      throw std::invalid_argument("invalid US verify request");
    auto t0 = std::chrono::steady_clock::now();
    if (!spec_primed || !spec_primed_sampled || spec_primed_anchor != anchor ||
        spec_primed_pos != host_pos || !same_sp(spec_primed_sp, sp)) {
      flush_kda_pending();
      ck(cudaMemcpyAsync(d_samp_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream), "US sp");
      ck(cudaMemcpyAsync(d_anchor, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream), "US anchor");
      ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "US pos");
      draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, *decode_ring, stream,
                           d_samp_params, d_draft_q_ids, d_draft_q_probs);
    } else {
      ck(cudaMemcpyAsync(d_samp_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream), "US sp2");
    }
    int vp[4] = {max_emit, stop0, stop1, 0};
    ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "US vparams");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "US stats zero");
    cudaGraphExec_t gx = (host_pos + kDraftLen <= kWindow) ? gx_ver5_samp_short : gx_ver5_samp_long;
    ck(cudaGraphLaunch(gx, stream), "US launch gx_ver5_samp");
    ck(cudaMemcpyAsync(h_step_out, d_step_out, (kDraftLen + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
       "US step D2H");
    int st[4] = {};
    ck(cudaMemcpyAsync(st, d_vstats, sizeof(st), cudaMemcpyDeviceToHost, stream), "US stats D2H");
    ck(cudaStreamSynchronize(stream), "US step sync");
    auto t1 = std::chrono::steady_clock::now();

    SpecResult res;
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.rounds = st[0];
    res.proposed = st[1];
    res.accepted = st[2];
    const int n_commit = std::clamp(h_step_out[0], 1, max_emit);
    res.tokens.resize(n_commit);
    bool hit_stop = false;
    for (int i = 0; i < n_commit; ++i) {
      int tok = h_step_out[1 + i];
      res.tokens[i] = tok;
      if (tok < 0 || (stop0 >= 0 && tok == stop0) || (stop1 >= 0 && tok == stop1)) hit_stop = true;
    }
    host_pos += n_commit;
    const int last_tok = res.tokens.back();
    if (!hit_stop && last_tok >= 0 && last_tok < kVocab && host_pos + kDraftLen <= max_ctx) {
      spec_primed = true;
      spec_primed_sampled = true;
      spec_primed_sp = sp;
      spec_primed_anchor = last_tok;
      spec_primed_pos = host_pos;
    } else {
      spec_primed = false;
      spec_primed_sampled = false;
      spec_primed_anchor = -1;
      spec_primed_pos = -1;
    }
    return res;
  }

  // Multi-round GPU sampled DFlash2 bench (`MS <first_tok> <max_toks> <eos_id> <temp> <top_p> <top_k> <seed>`).
  SpecResult run_spec_decode_sampled(int first_tok, int max_tokens, int eos_id, const SampleParams& sp) {
    if (!use_draft || !draft) throw std::runtime_error("sampled spec decode requested without draft");
    spec_primed = false;
    spec_primed_sampled = false;
    flush_kda_pending();
    int vp[4] = {kDraftLen, eos_id, -1, 0};
    ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "MS vparams");
    ck(cudaMemcpyAsync(d_samp_params, &sp, sizeof(sp), cudaMemcpyHostToDevice, stream), "MS sp");
    ck(cudaMemcpyAsync(d_anchor, &first_tok, sizeof(int), cudaMemcpyHostToDevice, stream), "MS anchor");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "MS pos");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "MS stats zero");
    draft->propose_graph(embed_shard, d_anchor, d_pos, d_toks, *decode_ring, stream,
                         d_samp_params, d_draft_q_ids, d_draft_q_probs);
    ck(cudaStreamSynchronize(stream), "MS init propose sync");

    SpecResult res;
    res.tokens.reserve(max_tokens + kDraftLen);
    auto t0 = std::chrono::steady_clock::now();
    while (static_cast<int>(res.tokens.size()) < max_tokens && host_pos + kDraftLen <= max_ctx) {
      cudaGraphExec_t gx = (host_pos + kDraftLen <= kWindow) ? gx_ver5_samp_short : gx_ver5_samp_long;
      ck(cudaGraphLaunch(gx, stream), "MS launch gx_ver5_samp");
      ck(cudaMemcpyAsync(h_step_out, d_step_out, (kDraftLen + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
         "MS step D2H");
      ck(cudaStreamSynchronize(stream), "MS step sync");
      int n_commit = h_step_out[0];
      host_pos += n_commit;
      bool hit_eos = false;
      for (int i = 0; i < n_commit; ++i) {
        int tok = h_step_out[1 + i];
        res.tokens.push_back(tok);
        if (tok < 0 || (eos_id >= 0 && tok == eos_id) || static_cast<int>(res.tokens.size()) >= max_tokens) {
          hit_eos = true;
          break;
        }
      }
      if (hit_eos) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    int st[4] = {};
    ck(cudaMemcpyAsync(st, d_vstats, 4 * sizeof(int), cudaMemcpyDeviceToHost, stream), "MS vstats D2H");
    ck(cudaStreamSynchronize(stream), "MS vstats sync");
    res.rounds = st[0];
    res.proposed = st[1];
    res.accepted = st[2];
    return res;
  }

  // External-draft verify (R=5 or R=9, greedy `UX` or exact Leviathan sampled `UXS`, skips draft propose_graph!).
  SpecResult run_ext_verify_step(const std::vector<int>& toks, int max_emit, int stop0, int stop1,
                                 const SampleParams* sp) {
    const int R = static_cast<int>(toks.size());
    if ((R != 5 && R != 9) || max_emit < 1 || max_emit > R || host_pos + R > max_ctx)
      throw std::invalid_argument("invalid UX/UXS ext verify request");
    for (int t : toks)
      if (t < 0 || t >= kVocab) throw std::invalid_argument("invalid UX/UXS token id");
    const bool sampled = (sp != nullptr && sp->temp > 0.f);
    const bool short_c = (host_pos + R <= kWindow);
    cudaGraphExec_t gx = nullptr;
    if (R == 5) {
      gx = sampled ? (short_c ? gx_ver5_ext_samp_short : gx_ver5_ext_samp_long)
                   : (short_c ? gx_ver5_ext_short : gx_ver5_ext_long);
    } else {
      gx = sampled ? (short_c ? gx_ver9_ext_samp_short : gx_ver9_ext_samp_long)
                   : (short_c ? gx_ver9_ext_short : gx_ver9_ext_long);
    }
    if (!gx) throw std::runtime_error("UX/UXS external verify graph not captured");

    auto t0 = std::chrono::steady_clock::now();
    ck(cudaMemcpyAsync(d_toks, toks.data(), static_cast<size_t>(R) * sizeof(int), cudaMemcpyHostToDevice, stream),
       "UX toks");
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "UX pos");
    if (sampled) {
      ck(cudaMemcpyAsync(d_samp_params, sp, sizeof(*sp), cudaMemcpyHostToDevice, stream), "UXS sp");
      glm53_pdl::launch(k_fill_dirac_draft_q, dim3(1), 256, 0, stream,
                        d_toks, R - 1, d_draft_q_ids, d_draft_q_probs);
    }
    int vp[4] = {max_emit, stop0, stop1, 0};
    ck(cudaMemcpyAsync(d_vparams, vp, sizeof(vp), cudaMemcpyHostToDevice, stream), "UX vparams");
    ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "UX stats zero");
    ck(cudaGraphLaunch(gx, stream), "UX launch graph");
    ck(cudaMemcpyAsync(h_step_out, d_step_out, static_cast<size_t>(R + 1) * sizeof(int), cudaMemcpyDeviceToHost, stream),
       "UX step D2H");
    int st[4] = {};
    ck(cudaMemcpyAsync(st, d_vstats, sizeof(st), cudaMemcpyDeviceToHost, stream), "UX stats D2H");
    ck(cudaStreamSynchronize(stream), "UX step sync");
    auto t1 = std::chrono::steady_clock::now();

    SpecResult res;
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.rounds = st[0];
    res.proposed = st[1];
    res.accepted = st[2];
    const int n_commit = std::clamp(h_step_out[0], 1, max_emit);
    res.tokens.resize(n_commit);
    for (int i = 0; i < n_commit; ++i) res.tokens[i] = h_step_out[1 + i];
    host_pos += n_commit;
    spec_primed = false;
    spec_primed_sampled = false;
    spec_primed_anchor = -1;
    spec_primed_pos = -1;
    return res;
  }

  TurnCache turn_cache;

  // The volatile images and the NVMe roots must cover precisely the same state.
  template <typename Visit>
  bool prefix_tensors(int n, Visit tensor) {
    bool ok = true;
    const int n_loc = dcp_local_count(n, rank);
    for (auto& ly : stack) {
      if (!ok) break;
      if (ly.kda) {
        ok = tensor(ly.kda->state, kKdaStateBytes);
      } else if (n_loc > 0) {
        auto& c = ly.dsa->cache;
        ok = tensor(c.kv_fp8, static_cast<size_t>(n_loc) * kCdim) &&
             tensor(c.kv_sc, static_cast<size_t>(n_loc) * 4 * sizeof(__half)) &&
             tensor(c.k_pe, static_cast<size_t>(n_loc) * kRope * sizeof(BF)) &&
             tensor(c.idx_fp8, static_cast<size_t>(n_loc) * kIdxDim) &&
             tensor(c.idx_sc, static_cast<size_t>(n_loc) * sizeof(__half));
      }
    }
    if (ok && draft)
      ok = tensor(draft->ring, DFlash2V2::kRingElems * sizeof(BF));
    return ok;
  }

  static size_t available_bytes() {
    std::ifstream mem("/proc/meminfo");
    std::string label, unit;
    size_t kib = 0;
    while (mem >> label >> kib >> unit)
      if (label == "MemAvailable:" && unit == "kB") return kib * 1024;
    return 0;
  }

  bool turn_cache_op(char op, int slot, int n, const std::string& header) {
    std::vector<std::pair<uint8_t*, size_t>> tensors;
    size_t bytes = 0;
    prefix_tensors(n, [&](void* device, size_t len) {
      tensors.emplace_back(static_cast<uint8_t*>(device), len);
      bytes += len;
      return true;
    });
    if (op == 'H') return turn_cache.has(slot, header, bytes);
    const bool save = op == 'W';
    auto copy_range = [&](uint8_t* host, size_t off, size_t len) -> bool {
      size_t cursor = 0, done = 0;
      for (const auto& [dev, tlen] : tensors) {
        if (done == len) break;
        if (cursor + tlen <= off + done) {
          cursor += tlen;
          continue;
        }
        const size_t t_off = (off + done) - cursor;
        const size_t nbytes = std::min(len - done, tlen - t_off);
        if (save)
          ck(cudaMemcpyAsync(host + done, dev + t_off, nbytes, cudaMemcpyDeviceToHost, stream), "turn D2H");
        else
          ck(cudaMemcpyAsync(dev + t_off, host + done, nbytes, cudaMemcpyHostToDevice, stream), "turn H2D");
        done += nbytes;
        cursor += tlen;
      }
      ck(cudaStreamSynchronize(stream), "turn chunk sync");
      return done == len;
    };
    if (save) {
      if (host_pos != n) return false;
      flush_kda_pending();
      return turn_cache.put_chunked(slot, header, bytes, available_bytes(), copy_range);
    }
    bool started = false;
    const bool ok = turn_cache.take_chunked(slot, header, bytes, [&](const uint8_t* src, size_t off, size_t len) {
      if (!started) {
        reset_state();
        started = true;
      }
      return copy_range(const_cast<uint8_t*>(src), off, len);
    });
    if (ok) {
      host_pos = n;
      ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "turn position");
      ck(cudaStreamSynchronize(stream), "turn sync");
    } else if (started) {
      reset_state();
    }
    return ok;
  }

  std::string precision_cache_tag() const {
    std::string tag;
    auto append = [&](const std::string& item) {
      if (!tag.empty()) tag += ':';
      tag += item;
    };
    const char* env_ar_sp = std::getenv("MIRAGE_K31_ATTNRES_SP");
    if (env_ar_sp && env_ar_sp[0] == '0') append("attnres_sp=0");
    if (blas.disallow_reduced_precision_reduction) append("blas_no_reduced_red=1");
    const KdaWyMode wm = kda_wy_mode();
    if (wm != KdaWyMode::kBf16Pipe) append(std::string("kda_wy=") + kda_wy_mode_name(wm));
    if (blas.disable_q8_tile) append("q8_no_tile=1");
    if (blas.use_w8a8) append("w8a8=1");
    return tag;
  }

  std::string prefix_cache_header(int n, const std::string& key) const {
    const std::string prec = precision_cache_tag();
    std::string hdr = "K31-V2 " + std::to_string(rank) + " " + std::to_string(n) + " " +
                      (use_draft ? "1 " : "0 ") + key;
    if (!prec.empty()) hdr += " " + prec;
    hdr += "\n";
    return hdr;
  }

  std::string prefix_cache_file(const char* dir, int slot) const {
    const std::string prec = precision_cache_tag();
    if (prec.empty()) {
      return std::string(dir) + "/prefix-" + std::to_string(slot) + ".bin";
    }
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : prec) h = (h ^ static_cast<uint64_t>(c)) * 1099511628211ull;
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    return std::string(dir) + "/prefix-" + std::to_string(slot) + "-" + hex + ".bin";
  }

  bool turn_cache_swap(int save_slot, int save_n, const std::string& save_key,
                       int load_slot, int load_n, const std::string& load_key, bool probe) {
    const char* dir = std::getenv("MIRAGE_K31_PREFIX_DIR");
    if (!dir || !dir[0]) return false;
    auto valid_key = [](const std::string& k) {
      return k.size() == 64 && k.find_first_not_of("0123456789abcdef") == std::string::npos;
    };
    if ((save_slot != 2 && save_slot != 3) || (load_slot != 2 && load_slot != 3) || save_slot == load_slot ||
        save_n < 1024 || save_n > 131072 || save_n > max_ctx ||
        load_n < 1024 || load_n > 131072 || load_n > max_ctx ||
        !valid_key(save_key) || !valid_key(load_key) || host_pos != save_n)
      return false;

    const std::string save_header = prefix_cache_header(save_n, save_key);
    const std::string load_header = prefix_cache_header(load_n, load_key);

    std::vector<uint8_t*> ptrs;
    std::vector<std::pair<size_t, size_t>> shapes;
    size_t save_bytes = 0, load_bytes = 0;
    const int s_loc = dcp_local_count(save_n, rank);
    const int l_loc = dcp_local_count(load_n, rank);
    auto add = [&](void* dev, size_t sb, size_t lb) {
      ptrs.push_back(static_cast<uint8_t*>(dev));
      shapes.emplace_back(sb, lb);
      save_bytes += sb;
      load_bytes += lb;
    };
    for (auto& ly : stack) {
      if (ly.kda) {
        add(ly.kda->state, kKdaStateBytes, kKdaStateBytes);
      } else {
        auto& c = ly.dsa->cache;
        add(c.kv_fp8, static_cast<size_t>(s_loc) * kCdim, static_cast<size_t>(l_loc) * kCdim);
        add(c.kv_sc, static_cast<size_t>(s_loc) * 4 * sizeof(__half), static_cast<size_t>(l_loc) * 4 * sizeof(__half));
        add(c.k_pe, static_cast<size_t>(s_loc) * kRope * sizeof(BF), static_cast<size_t>(l_loc) * kRope * sizeof(BF));
        add(c.idx_fp8, static_cast<size_t>(s_loc) * kIdxDim, static_cast<size_t>(l_loc) * kIdxDim);
        add(c.idx_sc, static_cast<size_t>(s_loc) * sizeof(__half), static_cast<size_t>(l_loc) * sizeof(__half));
      }
    }
    if (draft) add(draft->ring, DFlash2V2::kRingElems * sizeof(BF), DFlash2V2::kRingElems * sizeof(BF));

    if (probe)
      return turn_cache.can_swap(save_slot - 2, save_bytes, load_slot - 2, load_header, load_bytes,
                                 available_bytes(), shapes);
    flush_kda_pending();
    bool started = false;
    const bool ok = turn_cache.swap(
        static_cast<size_t>(save_slot - 2), save_header, save_bytes,
        static_cast<size_t>(load_slot - 2), load_header, load_bytes,
        available_bytes(), shapes,
        [&](size_t tid, size_t off, uint8_t* stage_save, size_t s_len,
            const uint8_t* stage_load, size_t l_len) -> bool {
          if (!started) {
            std::fill(ckpt_pos.begin(), ckpt_pos.end(), -1);
            spec_primed = false;
            spec_primed_sampled = false;
            spec_primed_anchor = -1;
            spec_primed_pos = -1;
            ck(cudaMemsetAsync(d_n_pend, 0, sizeof(int), stream), "swap npend zero");
            ck(cudaMemsetAsync(d_vstats, 0, 4 * sizeof(int), stream), "swap vstats zero");
            ck(cudaMemsetAsync(d_invalid, 0, sizeof(int), stream), "swap invalid zero");
            started = true;
          }
          if (s_len > 0) {
            ck(cudaMemcpyAsync(stage_save, ptrs[tid] + off, s_len, cudaMemcpyDeviceToHost, stream), "swap D2H");
            ck(cudaStreamSynchronize(stream), "swap D2H sync");
          }
          if (l_len > 0) {
            ck(cudaMemcpyAsync(ptrs[tid] + off, stage_load, l_len, cudaMemcpyHostToDevice, stream), "swap H2D");
            ck(cudaStreamSynchronize(stream), "swap H2D sync");
          }
          return true;
        });
    if (ok) {
      host_pos = load_n;
      ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "swap position");
      ck(cudaStreamSynchronize(stream), "swap finish sync");
    } else if (started) {
      reset_state();
    }
    return ok;
  }

  // Worker-local DCP=4 NVMe prefix cache (`H`/`I`/`W <slot> <n> <64-hex-sha>`).
  bool prefix_cache_op(char op, int slot, int n, const std::string& key) {
    const char* dir = std::getenv("MIRAGE_K31_PREFIX_DIR");
    if (!dir || !dir[0]) return false;
    if (slot < 0 || slot > 3 || n < 1024 || n > (slot < 2 ? 32768 : 131072) ||
        n > max_ctx || key.size() != 64 ||
        key.find_first_not_of("0123456789abcdef") != std::string::npos)
      return false;
    const std::string file = prefix_cache_file(dir, slot);
    const std::string header = prefix_cache_header(n, key);
    if (slot >= 2) return turn_cache_op(op, slot - 2, n, header);
    if (op == 'H') {
      std::ifstream in(file, std::ios::binary);
      std::string h(header.size(), '\0');
      return static_cast<bool>(in.read(h.data(), static_cast<std::streamsize>(h.size()))) && h == header;
    }
    const bool save = (op == 'W');
    if (save) {
      flush_kda_pending();
      ck(cudaStreamSynchronize(stream), "prefix W sync");
      if (host_pos != n) return false;
    } else {
      reset_state();
      ck(cudaStreamSynchronize(stream), "prefix I reset sync");
    }
    const std::string temp = file + ".tmp";
    const std::string& path = save ? temp : file;
    int fd = ::open(path.c_str(), (save ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY) | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    std::vector<uint8_t> buffer(4u << 20);
    glm53_media::Sha256 sha;
    auto io = [&](uint8_t* p, size_t bytes) -> bool {
      while (bytes > 0) {
        ssize_t moved = save ? ::write(fd, p, bytes) : ::read(fd, p, bytes);
        if (moved < 0 && errno == EINTR) continue;
        if (moved <= 0) return false;
        p += moved;
        bytes -= static_cast<size_t>(moved);
      }
      return true;
    };
    auto tensor = [&](void* base, size_t bytes) -> bool {
      auto* ptr = static_cast<uint8_t*>(base);
      while (bytes > 0) {
        const size_t take = std::min(bytes, buffer.size());
        if (save) ck(cudaMemcpy(buffer.data(), ptr, take, cudaMemcpyDeviceToHost), "prefix D2H");
        if (!io(buffer.data(), take)) return false;
        sha.update(buffer.data(), take);
        if (!save) ck(cudaMemcpy(ptr, buffer.data(), take, cudaMemcpyHostToDevice), "prefix H2D");
        bytes -= take;
        ptr += take;
      }
      return true;
    };
    std::string h = header;
    bool ok = io(reinterpret_cast<uint8_t*>(h.data()), h.size()) && h == header;
    sha.update(header.data(), header.size());
    if (ok) ok = prefix_tensors(n, tensor);
    auto expected = sha.finish();
    auto digest = expected;
    ok = ok && io(digest.data(), digest.size()) && digest == expected;
    if (ok && save) ok = (::fdatasync(fd) == 0);
    if (!save && ok) {
      uint8_t extra = 0;
      ok = (::read(fd, &extra, 1) == 0);
    }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ok = (::close(fd) == 0) && ok;
    if (save) {
      if (ok) ok = (::rename(temp.c_str(), file.c_str()) == 0);
      if (!ok) ::unlink(temp.c_str());
    } else {
      if (ok) {
        host_pos = n;
        spec_primed = false;
        spec_primed_sampled = false;
        spec_primed_anchor = -1;
        spec_primed_pos = -1;
        ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "prefix I pos");
        ck(cudaStreamSynchronize(stream), "prefix I pos sync");
      } else {
        reset_state();
        ck(cudaStreamSynchronize(stream), "prefix I fail reset sync");
      }
    }
    return ok;
  }

  void fill_synthetic_1m(int target_pos) {
    if (target_pos < 0 || target_pos >= max_ctx) throw std::invalid_argument("bad synthetic pos");
    reset_state();
    int n_loc = dcp_local_count(target_pos, rank);
    for (auto& ly : stack) {
      if (!ly.dsa) continue;
      auto& c = ly.dsa->cache;
      if (n_loc > 0)
        k_fill_synthetic_dsa_cache<<<n_loc, 256, 0, stream>>>(
            c.kv_fp8, c.kv_sc, c.k_pe, c.idx_fp8, c.idx_sc, n_loc);
    }
    host_pos = target_pos;
    ck(cudaMemcpyAsync(d_pos, &host_pos, sizeof(int), cudaMemcpyHostToDevice, stream), "synth pos");
    ck(cudaStreamSynchronize(stream), "synth sync");
  }

  void run_profile(int mode, int pos) {
    if (mode == 0) {
      // Bit-exact RdmaFabric self-test + latency/bandwidth microbenchmark!
      uint8_t* d_in = prefill_ws_mem;
      uint8_t* d_out = prefill_ws_mem + (64ull << 20);
      auto verify_a2a = [&](const char* name, RdmaFabric& rg, size_t slice_bytes) {
        std::vector<uint32_t> hin(kWorld * slice_bytes / 4), hout(kWorld * slice_bytes / 4, 0);
        for (uint32_t d = 0; d < kWorld; ++d)
          for (size_t i = 0; i < slice_bytes / 4; ++i)
            hin[d * (slice_bytes / 4) + i] = (static_cast<uint32_t>(rank) << 28) | (d << 24) | static_cast<uint32_t>(i & 0xffffffu);
        ck(cudaMemcpy(d_in, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice), "a2a H2D");
        ck(cudaMemset(d_out, 0, hout.size() * 4), "a2a zero");
        if (!rg.alltoall(d_in, d_out, slice_bytes, stream)) throw std::runtime_error(std::string(name) + " failed");
        ck(cudaStreamSynchronize(stream), "a2a sync");
        ck(cudaMemcpy(hout.data(), d_out, hout.size() * 4, cudaMemcpyDeviceToHost), "a2a D2H");
        int bad = 0;
        for (uint32_t p = 0; p < kWorld; ++p)
          for (size_t i = 0; i < slice_bytes / 4; ++i) {
            uint32_t exp = (p << 28) | (static_cast<uint32_t>(rank) << 24) | static_cast<uint32_t>(i & 0xffffffu);
            if (hout[p * (slice_bytes / 4) + i] != exp) ++bad;
          }
        if (bad) throw std::runtime_error(std::string(name) + " bit mismatch: " + std::to_string(bad));
      };
      auto verify_ar_bf16 = [&](const char* name, RdmaFabric& rg, size_t bytes, bool in_place) {
        size_t n = bytes / 2;
        std::vector<BF> hin(n), hout(n);
        for (size_t i = 0; i < n; ++i)
          hin[i] = __float2bfloat16_rn(float(rank + 1) * (0.25f + float(i % 7) * 0.125f));
        ck(cudaMemcpy(d_in, hin.data(), bytes, cudaMemcpyHostToDevice), "ar H2D");
        uint8_t* dst = in_place ? d_in : d_out;
        if (!rg.allreduce_bf16(d_in, dst, bytes, stream)) throw std::runtime_error(std::string(name) + " failed");
        ck(cudaStreamSynchronize(stream), "ar sync");
        ck(cudaMemcpy(hout.data(), dst, bytes, cudaMemcpyDeviceToHost), "ar D2H");
        int bad = 0;
        for (size_t i = 0; i < n; ++i) {
          float exp = 10.f * (0.25f + float(i % 7) * 0.125f);  // 1+2+3+4 = 10
          if (fabsf(__bfloat162float(hout[i]) - exp) > 1e-2f) ++bad;
        }
        if (bad) throw std::runtime_error(std::string(name) + " value mismatch: " + std::to_string(bad));
      };
      verify_a2a("decode a2a 24KB", *decode_ring, kDcpSliceRowBytes);
      verify_a2a("decode a2a 120KB", *decode_ring, 5 * kDcpSliceRowBytes);
      verify_a2a("bulk a2a 3.0MB", *bulk_ring, 128 * kDcpSliceRowBytes);
      verify_ar_bf16("decode ar 14KB (1dev)", *decode_ring, kHidden * 2, false);
      verify_ar_bf16("decode ar 70KB (2dev)", *decode_ring, 5 * kHidden * 2, false);
      verify_ar_bf16("bulk ar_rsag 28MB inplace", *bulk_ring, 2048ull * kHidden * 2, true);
      {
        const size_t n_rows = 2048, n = n_rows * kHidden, bytes = n * 2;
        std::vector<BF> hin(n), hout(n);
        for (size_t i = 0; i < n; ++i)
          hin[i] = __float2bfloat16_rn(float(rank + 1) * (0.25f + float(i % 7) * 0.125f));
        ck(cudaMemcpy(d_in, hin.data(), bytes, cudaMemcpyHostToDevice), "ar_s H2D");
        void* ag_ev[kMaxAgWaves];
        for (int i = 0; i < kMaxAgWaves; ++i) ag_ev[i] = ev_ag[i];
        RdmaFabric::AgWaveRange ranges[kMaxAgWaves]{};
        int num_ag = 0;
        if (!bulk_ring->allreduce_bf16_rs_ag_streamed(d_in, d_in, int(n_rows), kHidden * 2, stream,
                                                      ev_bulk, ag_ev, ranges, kMaxAgWaves, &num_ag))
          throw std::runtime_error("bulk ar_rsag_streamed 28MB failed");
        ck(cudaStreamSynchronize(stream), "ar_s sync");
        ck(cudaMemcpy(hout.data(), d_in, bytes, cudaMemcpyDeviceToHost), "ar_s D2H");
        int bad = 0;
        for (size_t i = 0; i < n; ++i) {
          float exp = 10.f * (0.25f + float(i % 7) * 0.125f);
          if (fabsf(__bfloat162float(hout[i]) - exp) > 1e-2f) ++bad;
        }
        if (bad || num_ag <= 0)
          throw std::runtime_error("bulk ar_rsag_streamed mismatch: bad=" + std::to_string(bad) +
                                   " num_ag=" + std::to_string(num_ag));
      }
      // Verify exact FP32->BF16 AllReduce (decode + bulk 2-phase RS(FP32)+AG(BF16)) and gather_rows/gather_rows2!
      auto verify_ar_f32_to_bf16 = [&](const char* name, RdmaFabric& rg, size_t num_elems) {
        std::vector<float> hin(num_elems);
        std::vector<uint16_t> hout(num_elems, 0);
        for (size_t i = 0; i < num_elems; ++i)
          hin[i] = float(rank + 1) * (0.125f + float(i % 13) * 0.0625f) * ((i & 1) ? -1.0f : 1.0f);
        ck(cudaMemcpy(d_in, hin.data(), num_elems * sizeof(float), cudaMemcpyHostToDevice), "arf32 H2D");
        ck(cudaMemset(d_out, 0, num_elems * 2), "arf32 zero");
        if (!rg.allreduce_f32_to_bf16(reinterpret_cast<const float*>(d_in), d_out, num_elems, stream))
          throw std::runtime_error(std::string(name) + " failed");
        ck(cudaStreamSynchronize(stream), "arf32 sync");
        ck(cudaMemcpy(hout.data(), d_out, num_elems * 2, cudaMemcpyDeviceToHost), "arf32 D2H");
        int bad = 0;
        for (size_t i = 0; i < num_elems; ++i) {
          float base = (0.125f + float(i % 13) * 0.0625f) * ((i & 1) ? -1.0f : 1.0f);
          float s = (((1.0f * base) + (2.0f * base)) + (3.0f * base)) + (4.0f * base);
          uint16_t exp = __bfloat16_as_ushort(__float2bfloat16_rn(s));
          if (hout[i] != exp) ++bad;
        }
        if (bad) throw std::runtime_error(std::string(name) + " bit mismatch: " + std::to_string(bad));
      };
      verify_ar_f32_to_bf16("decode ar_f32_bf16 32KB", *decode_ring, 8 * 1024);
      verify_ar_f32_to_bf16("bulk ar_f32_bf16 16MB", *bulk_ring, 1024ull * 4096);
      {
        // gather_rows & gather_rows2 bit-exact verification (GLM 8-row / 16-row verify layout)
        constexpr size_t R = 16, row_elems = 4096, row_bytes = row_elems * sizeof(float);
        std::vector<uint32_t> hin(R * row_elems), hout(kWorld * R * row_elems, 0);
        for (size_t r = 0; r < R; ++r)
          for (size_t i = 0; i < row_elems; ++i)
            hin[r * row_elems + i] = (static_cast<uint32_t>(rank) << 28) | (static_cast<uint32_t>(r) << 16) | static_cast<uint32_t>(i);
        int* d_r0 = reinterpret_cast<int*>(prefill_ws_mem + (120ull << 20));
        int* d_r1 = d_r0 + 1;
        int h_r[2] = {3, 5};
        ck(cudaMemcpy(d_r0, h_r, sizeof(h_r), cudaMemcpyHostToDevice), "gr H2D");
        ck(cudaMemcpy(d_in, hin.data(), R * row_bytes, cudaMemcpyHostToDevice), "gr in");
        ck(cudaMemset(d_out, 0, kWorld * R * row_bytes), "gr zero");
        if (!decode_ring->gather_rows(d_in, d_out, R * row_bytes, row_bytes, d_r0, stream))
          throw std::runtime_error("gather_rows failed");
        ck(cudaStreamSynchronize(stream), "gr sync");
        ck(cudaMemcpy(hout.data(), d_out, kWorld * R * row_bytes, cudaMemcpyDeviceToHost), "gr D2H");
        int bad = 0;
        for (uint32_t p = 0; p < kWorld; ++p)
          for (size_t r = 0; r < 3; ++r)
            for (size_t i = 0; i < row_elems; ++i) {
              uint32_t exp = (p << 28) | (static_cast<uint32_t>(r) << 16) | static_cast<uint32_t>(i);
              if (hout[(p * R + r) * row_elems + i] != exp) ++bad;
            }
        if (bad) throw std::runtime_error("gather_rows bit mismatch: " + std::to_string(bad));

        ck(cudaMemset(d_out, 0, kWorld * R * row_bytes), "gr2 zero");
        if (!decode_ring->gather_rows2(d_in, d_out, R * row_bytes, row_bytes, d_r0, d_r1, 8, stream))
          throw std::runtime_error("gather_rows2 failed");
        ck(cudaStreamSynchronize(stream), "gr2 sync");
        ck(cudaMemcpy(hout.data(), d_out, kWorld * R * row_bytes, cudaMemcpyDeviceToHost), "gr2 D2H");
        for (uint32_t p = 0; p < kWorld; ++p) {
          for (size_t r = 0; r < 3; ++r)
            for (size_t i = 0; i < row_elems; ++i)
              if (hout[(p * R + r) * row_elems + i] != ((p << 28) | (static_cast<uint32_t>(r) << 16) | static_cast<uint32_t>(i))) ++bad;
          for (size_t r = 8; r < 13; ++r)
            for (size_t i = 0; i < row_elems; ++i)
              if (hout[(p * R + r) * row_elems + i] != ((p << 28) | (static_cast<uint32_t>(r) << 16) | static_cast<uint32_t>(i))) ++bad;
        }
        if (bad) throw std::runtime_error("gather_rows2 bit mismatch: " + std::to_string(bad));
      }
      if (rank == 0) std::cerr << "  [RDMA] ALL SELF-TESTS PASSED BIT-EXACT (A2A + RS+AG + F32->BF16 + gather_rows/2)!\n" << std::flush;

      auto bench_fn = [&](const char* name, int iters, double payload_gb, auto fn) {
        for (int i = 0; i < 3; ++i)
          if (!fn()) throw std::runtime_error(std::string(name) + " warm failed");
        ck(cudaStreamSynchronize(stream), "rdma warm");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
        ck(cudaEventRecord(e0, stream), "r0");
        for (int i = 0; i < iters; ++i)
          if (!fn()) throw std::runtime_error(std::string(name) + " bench failed");
        ck(cudaEventRecord(e1, stream), "r1");
        ck(cudaStreamSynchronize(stream), "rdma sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "rdma el");
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        if (rank == 0) {
          double us = (ms * 1000.0) / iters;
          double bw = payload_gb / (us * 1e-6);
          std::cerr << "  [RDMA] " << std::left << std::setw(24) << name
                    << std::right << std::setw(8) << std::fixed << std::setprecision(1) << us << " us"
                    << " (" << std::setprecision(2) << bw << " GB/s eff)\n" << std::flush;
        }
      };
      bench_fn("dec ar_f32 14.3KB", 100, 14336.0 * 3 / 1e9, [&]{ return decode_ring->allreduce_bf16_to_f32(d_in, reinterpret_cast<float*>(d_out), 14336, stream); });
      bench_fn("dec ar_f32 71.7KB", 100, 71680.0 * 3 / 1e9, [&]{ return decode_ring->allreduce_bf16_to_f32(d_in, reinterpret_cast<float*>(d_out), 71680, stream); });
      bench_fn("dec a2a 24.7KB (R=1)", 100, kDcpSliceRowBytes * 3.0 / 1e9, [&]{ return decode_ring->alltoall(d_in, d_out, kDcpSliceRowBytes, stream); });
      bench_fn("dec a2a 123KB (R=5)", 100, 5.0 * kDcpSliceRowBytes * 3.0 / 1e9, [&]{ return decode_ring->alltoall(d_in, d_out, 5 * kDcpSliceRowBytes, stream); });
      bench_fn("bulk gather 28MB", 5, 2048.0 * kHidden * 2 * 3 / 1e9, [&]{ return bulk_ring->gather(d_in, d_out, 2048ull * kHidden * 2, stream); });
      bench_fn("bulk rs_ag 28MB", 5, 2048.0 * kHidden * 2 * 3 / 1e9, [&]{ return bulk_ring->allreduce_bf16(d_in, d_in, 2048ull * kHidden * 2, stream); });
      bench_fn("bulk a2a 3.0MB (S=128)", 10, 128.0 * kDcpSliceRowBytes * 3 / 1e9, [&]{ return bulk_ring->alltoall(d_in, d_out, 128 * kDcpSliceRowBytes, stream); });
      return;
    }
    if (mode == 99) {
      // Exact 5-step R=1 vs 1-step R=5 layer-by-layer parity debugger!
      fill_synthetic_1m(pos);
      const int toks[5] = {100, 200, 300, 400, 500};
      const bool short_c = (pos + 5 <= kWindow);
      snapshot(0, true);
      ck(cudaStreamSynchronize(stream), "p99 snap");

      std::vector<std::vector<std::vector<float>>> r1_dbg(5);
      int r1_pred[5] = {};
      for (int step = 0; step < 5; ++step) {
        ck(cudaMemcpyAsync(d_toks, &toks[step], sizeof(int), cudaMemcpyHostToDevice, stream), "p99 t1");
        record_step(1, false, short_c, nullptr, &r1_dbg[step]);
        ck(cudaMemcpyAsync(&r1_pred[step], d_pred_ids, sizeof(int), cudaMemcpyDeviceToHost, stream), "p99 p1");
        ck(cudaStreamSynchronize(stream), "p99 s1");
        host_pos += 1;
      }
      snapshot(0, false);
      ck(cudaStreamSynchronize(stream), "p99 rest");

      std::vector<std::vector<float>> r5_dbg;
      ck(cudaMemcpyAsync(d_toks, toks, sizeof(toks), cudaMemcpyHostToDevice, stream), "p99 t5");
      record_step(5, true, short_c, nullptr, &r5_dbg);
      int r5_pred[5] = {};
      ck(cudaMemcpyAsync(r5_pred, d_pred_ids, sizeof(r5_pred), cudaMemcpyDeviceToHost, stream), "p99 p5");
      ck(cudaStreamSynchronize(stream), "p99 s5");

      if (rank == 0) {
        std::cerr << "=== PARITY T99 (pos=" << pos << ", short=" << short_c << ") ===\n";
        std::cerr << "  R1 preds: " << r1_pred[0] << " " << r1_pred[1] << " " << r1_pred[2] << " " << r1_pred[3] << " " << r1_pred[4] << "\n";
        std::cerr << "  R5 preds: " << r5_pred[0] << " " << r5_pred[1] << " " << r5_pred[2] << " " << r5_pred[3] << " " << r5_pred[4] << "\n";
        for (int row = 0; row < 5; ++row)
          if (r5_pred[row] != r1_pred[row] || r5_dbg.size() != 2 * kLayers + 1 ||
              r1_dbg[row].size() != r5_dbg.size())
            throw std::runtime_error("T99 token or checkpoint count mismatch");
        int shown = 0;
        for (size_t pt = 0; pt < r5_dbg.size() && shown < 12; ++pt) {
          float me[5] = {};
          for (int row = 0; row < 5; ++row) {
            for (int c = 0; c < kHidden; ++c) {
              float a = r1_dbg[row][pt][c];
              float b = r5_dbg[pt][static_cast<size_t>(row) * kHidden + c];
              if (!std::isfinite(a) || !std::isfinite(b))
                throw std::runtime_error("T99 non-finite checkpoint");
              if (a == b && std::signbit(a) != std::signbit(b))
                throw std::runtime_error("T99 signed-zero mismatch");
              me[row] = fmaxf(me[row], fabsf(a - b));
            }
          }
          if (me[0] > 0 || me[1] > 0 || me[2] > 0 || me[3] > 0 || me[4] > 0) {
            std::cerr << "  pt=" << pt << " (L" << (pt == 0 ? -1 : int((pt - 1) / 2))
                      << ((pt == 0) ? " embed" : ((pt - 1) % 2 == 0 ? " post-attn" : " post-ffn")) << "): max_err="
                      << std::scientific << std::setprecision(2)
                      << me[0] << " " << me[1] << " " << me[2] << " " << me[3] << " " << me[4] << "\n";
            ++shown;
          }
        }
        if (shown) throw std::runtime_error("T99 checkpoint mismatch");
        std::cerr << "  ALL " << r5_dbg.size() << " CHECKPOINTS 100% BIT-EXACT (0.00e+00)!\n";
        std::cerr << std::flush;
      }
      return;
    }
    fill_synthetic_1m(pos);
    EventProf prof(stream, 4096);
    if (mode == 1 || mode == 5 || mode == 9) {
      int toks[9] = {100, 200, 300, 400, 500, 600, 700, 800, 900};
      ck(cudaMemcpyAsync(d_toks, toks, static_cast<size_t>(mode) * sizeof(int), cudaMemcpyHostToDevice, stream), "p toks");
      ck(cudaStreamSynchronize(stream), "p pre");
      prof.start();
      record_step(mode, mode > 1, pos + mode <= kWindow, &prof, nullptr, false, mode == 9);
      std::string ttl = "DECODE R=" + std::to_string(mode) + " pos=" + std::to_string(pos);
      prof.dump(ttl.c_str(), rank);
    } else {
      std::vector<int> toks(mode, 100);
      for (int i = 0; i < mode; ++i) toks[i] = 100 + (i % 500);
      int nxt = -1;
      prof.start();
      prefill_chunk(toks.data(), mode, false, 0, &nxt, &prof);
      std::string ttl = "PREFILL n=" + std::to_string(mode) + " pos=" + std::to_string(pos);
      prof.dump(ttl.c_str(), rank);
    }
  }
};

void reply(int pos, const std::vector<int>& ids = {}, double ms = 0.0, int r = 0, int prop = 0, int acc = 0) {
  std::cout << "ok " << pos << " " << ids.size() << " " << std::fixed << std::setprecision(3) << ms
            << " " << r << " " << prop << " " << acc << "\n";
  if (!ids.empty())
    std::cout.write(reinterpret_cast<const char*>(ids.data()),
                    static_cast<std::streamsize>(ids.size() * sizeof(int)));
  std::cout.flush();
}

}  // namespace
}  // namespace mirage::k31::v2

int main(int argc, char** argv) try {
  // Wave-6D: Default PDL OFF unless user explicitly sets MIRAGE_GLM53_PDL=1 (-3.2 ms R=1 / -4.9 ms R=5!).
  setenv("MIRAGE_GLM53_PDL", "0", /*overwrite=*/0);
  if (argc != 7 && argc != 8)
    throw std::invalid_argument("usage: k31_v2 TP4_DIR COL_DIR [EXP_DIR] RANK CAPACITY SNAPSHOTS DFLASH");
  std::ios::sync_with_stdio(false);
  using namespace mirage::k31::v2;
  std::string tp4_dir = argv[1];
  std::string col_dir = argv[2];
  std::string exp_dir;
  int aoff = 0;
  if (argc == 8) {
    exp_dir = argv[3];
    aoff = 1;
  } else {
    exp_dir = col_dir;
    auto p = exp_dir.rfind("tp4_v2_col");
    if (p != std::string::npos) exp_dir.replace(p, 10, "tp4_v2_exp");
    else exp_dir = "tp4_v2_exp/rank" + std::string(argv[3]);
  }
  EngineV2 eng(tp4_dir, col_dir, exp_dir, std::stoi(argv[3 + aoff]), std::stoi(argv[4 + aoff]),
               std::stoi(argv[5 + aoff]), std::stoi(argv[6 + aoff]) != 0);
  // Older frontends read the first seven fields. Older workers ignore
  // trailing P arguments, so advertise SNAP support before accepting work.
  std::cout << "ok 0 0 0.000 0 0 0 SNAP1\n" << std::flush;

  std::string line;
  while (true) {
    eng.idle_gate.set_idle();
    if (!std::getline(std::cin, line)) break;
    eng.idle_gate.activate();
    std::istringstream in(line);
    std::string op;
    if (!(in >> op)) continue;
    if (op == "Q") break;
    if (op == "R") {
      eng.reset_state();
      reply(eng.host_pos);
    } else if (op == "S" || op == "L") {
      int slot = 0;
      if (!(in >> slot)) throw std::invalid_argument("missing slot");
      eng.snapshot(slot, op == "S");
      ck(cudaStreamSynchronize(eng.stream), "snap sync");
      reply(eng.host_pos);
    } else if (op == "Z") {
      int target_pos = 0;
      if (!(in >> target_pos)) throw std::invalid_argument("missing target_pos");
      eng.fill_synthetic_1m(target_pos);
      reply(eng.host_pos);
    } else if (op == "P" || op == "G" || op == "F") {
      int pos = 0, n = 0, chunk_sz = 1024;
      if (!(in >> pos >> n)) throw std::invalid_argument("bad P/G/F args");
      int snap_slot = -1, snap_pos = -1;
      if (in >> chunk_sz) {
        std::string opt_kw;
        if (in >> opt_kw) {
          if (opt_kw != "SNAP" || !(in >> snap_slot >> snap_pos))
            throw std::invalid_argument("bad P/G/F SNAP args");
          if (snap_slot < 0 || snap_slot >= eng.slots || snap_pos <= pos || snap_pos >= pos + n)
            throw std::invalid_argument("bad P/G/F SNAP slot or pos");
        }
      }
      chunk_sz = std::clamp(chunk_sz, 64, kPrefillMaxChunk);
      std::vector<int> tokens(n);
      if (!std::cin.read(reinterpret_cast<char*>(tokens.data()), static_cast<std::streamsize>(n * sizeof(int))))
        throw std::runtime_error("short P/G/F token stream");
      int total_vis = 0;
      for (int t : tokens)
        if (t == -1) ++total_vis;
      std::vector<float> vis_rows;
      if (total_vis > 0 && eng.rank == 0) {
        vis_rows.resize(static_cast<size_t>(total_vis) * kHidden);
        if (!std::cin.read(reinterpret_cast<char*>(vis_rows.data()),
                           static_cast<std::streamsize>(vis_rows.size() * sizeof(float))))
          throw std::runtime_error("short P/G/F vision stream");
      }
      if (pos != eng.host_pos) throw std::invalid_argument("prefill pos mismatch");
      if (op == "F" && n == 1 && total_vis == 0) {
        auto [logits, ms] = eng.forward_single_logits(tokens[0]);
        if (eng.rank == 0) {
          std::cout << "ok " << eng.host_pos << " " << kVocab << " " << std::fixed << std::setprecision(3) << ms
                    << " 0 0 0\n";
          std::cout.write(reinterpret_cast<const char*>(logits.data()),
                          static_cast<std::streamsize>(logits.size() * sizeof(float)));
          std::cout.flush();
        } else {
          reply(eng.host_pos, {}, ms);
        }
      } else {
        auto t0 = std::chrono::steady_clock::now();
        int next_tok = -1;
        int vis_off = 0;
        for (int off = 0; off < n; ) {
          int c = std::min(chunk_sz, n - off);
          // Align first cold chunk to kWindow=2048 when starting at pos==0 so [0..2048) skips DSA indexer!
          if (eng.host_pos == 0 && c > kWindow && (n - off) > kWindow) c = kWindow;
          int rem_after = n - (off + c);
          bool is_last = (rem_after == 0);
          int tap_keep = eng.use_draft ? std::max(0, kDraftWindow - rem_after) : 0;
          if (eng.use_draft && snap_slot >= 0 && eng.host_pos + c <= snap_pos) {
            int snap_rem = snap_pos - (eng.host_pos + c);
            tap_keep = std::max(tap_keep, std::max(0, kDraftWindow - snap_rem));
          }
          int c_snap_slot = -1, c_snap_local = -1;
          bool snap_at_end = false;
          if (snap_slot >= 0 && snap_pos > eng.host_pos && snap_pos <= eng.host_pos + c) {
            if (snap_pos == eng.host_pos + c) {
              snap_at_end = true;
            } else {
              c_snap_slot = snap_slot;
              c_snap_local = snap_pos - eng.host_pos;
            }
          }
          int c_vis = 0;
          for (int j = 0; j < c; ++j)
            if (tokens[off + j] == -1) ++c_vis;
          const float* vptr = (eng.rank == 0 && c_vis > 0)
                                  ? (vis_rows.data() + static_cast<size_t>(vis_off) * kHidden)
                                  : nullptr;
          eng.prefill_chunk(tokens.data() + off, c, (op == "G" || op == "F") && is_last, tap_keep,
                            &next_tok, nullptr, vptr, c_vis, c_snap_slot, c_snap_local);
          if (snap_at_end) {
            eng.snapshot(snap_slot, true);
            ck(cudaStreamSynchronize(eng.stream), "in-chunk boundary snap sync");
          }
          vis_off += c_vis;
          off += c;
        }
        if (op == "F") {
          auto logits = eng.gather_full_logits();
          auto t1 = std::chrono::steady_clock::now();
          double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (eng.rank == 0) {
            std::cout << "ok " << eng.host_pos << " " << kVocab << " " << std::fixed << std::setprecision(3) << ms
                      << " 0 0 0\n";
            std::cout.write(reinterpret_cast<const char*>(logits.data()),
                            static_cast<std::streamsize>(logits.size() * sizeof(float)));
            std::cout.flush();
          } else {
            reply(eng.host_pos, {}, ms);
          }
        } else {
          auto t1 = std::chrono::steady_clock::now();
          double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          if (op == "G") reply(eng.host_pos, {next_tok}, ms);
          else reply(eng.host_pos, {}, ms);
        }
      }
    } else if (op == "U") {
      int anchor = 0, max_emit = kDraftLen, stop0 = -1, stop1 = -1;
      if (!(in >> anchor >> max_emit >> stop0 >> stop1)) throw std::invalid_argument("bad U args");
      auto res = eng.run_verify_step(anchor, max_emit, stop0, stop1);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else if (op == "US") {
      int anchor = 0, max_emit = kDraftLen, stop0 = -1, stop1 = -1, top_k = 0;
      float temp = 0.f, top_p = 1.f;
      uint64_t seed = 0;
      if (!(in >> anchor >> max_emit >> stop0 >> stop1 >> temp >> top_p >> top_k >> seed))
        throw std::invalid_argument("bad US args");
      SampleParams sp{temp, top_p, top_k, 0, seed, 0ULL};
      auto res = eng.run_verify_sampled_step(anchor, max_emit, stop0, stop1, sp);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else if (op == "UX") {
      int R = 0, max_emit = 0, stop0 = -1, stop1 = -1;
      if (!(in >> R >> max_emit >> stop0 >> stop1) || (R != 5 && R != 9))
        throw std::invalid_argument("bad UX args");
      std::vector<int> toks(R);
      for (int i = 0; i < R; ++i)
        if (!(in >> toks[i])) throw std::invalid_argument("short UX token list");
      auto res = eng.run_ext_verify_step(toks, max_emit, stop0, stop1, nullptr);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else if (op == "UXS") {
      int R = 0, max_emit = 0, stop0 = -1, stop1 = -1, top_k = 0;
      float temp = 0.f, top_p = 1.f;
      uint64_t seed = 0;
      if (!(in >> R >> max_emit >> stop0 >> stop1 >> temp >> top_p >> top_k >> seed) || (R != 5 && R != 9))
        throw std::invalid_argument("bad UXS args");
      std::vector<int> toks(R);
      for (int i = 0; i < R; ++i)
        if (!(in >> toks[i])) throw std::invalid_argument("short UXS token list");
      SampleParams sp{temp, top_p, top_k, 0, seed, 0ULL};
      auto res = eng.run_ext_verify_step(toks, max_emit, stop0, stop1, &sp);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else if (op == "AS") {
      int tok = 0, top_k = 0;
      float temp = 0.f, top_p = 1.f;
      uint64_t seed = 0;
      if (!(in >> tok >> temp >> top_p >> top_k >> seed)) throw std::invalid_argument("bad AS args");
      SampleParams sp{temp, top_p, top_k, 0, seed, 0ULL};
      auto [chosen, ms] = eng.run_ar_sampled_step(tok, sp);
      reply(eng.host_pos, {chosen}, ms);
    } else if (op == "H" || op == "I" || op == "W") {
      int slot = 0, n = 0;
      std::string key;
      if (!(in >> slot >> n >> key)) throw std::invalid_argument("bad H/I/W args");
      auto t0 = std::chrono::steady_clock::now();
      bool ok = eng.prefix_cache_op(op[0], slot, n, key);
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      reply(eng.host_pos, {ok ? 1 : 0}, ms);
    } else if (op == "X" || op == "X?") {
      int save_slot = 0, save_n = 0, load_slot = 0, load_n = 0;
      std::string save_key, load_key;
      if (!(in >> save_slot >> save_n >> save_key >> load_slot >> load_n >> load_key))
        throw std::invalid_argument("bad X args");
      auto t0 = std::chrono::steady_clock::now();
      bool ok = eng.turn_cache_swap(save_slot, save_n, save_key, load_slot, load_n, load_key, op == "X?");
      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      reply(eng.host_pos, {ok ? 1 : 0}, ms);
    } else if (op == "D") {
      int slot = 0;
      if (!(in >> slot) || slot < 2 || slot > 3) throw std::invalid_argument("bad D args");
      eng.turn_cache.drop(static_cast<size_t>(slot - 2));
      reply(eng.host_pos, {1}, 0.0);
    } else if (op == "T") {
      int mode = 0, pos = 0;
      if (!(in >> mode >> pos)) throw std::invalid_argument("bad T args");
      eng.run_profile(mode, pos);
      reply(eng.host_pos);
    } else if (op == "E") {
      std::string k, v;
      if (!(in >> k >> v)) throw std::invalid_argument("bad E args");
      setenv(k.c_str(), v.c_str(), 1);
      reply(eng.host_pos);
    } else if (op == "A") {
      int first_tok = 0, steps = 0, eos_id = -1;
      if (!(in >> first_tok >> steps)) throw std::invalid_argument("bad A args");
      in >> eos_id;
      auto [toks, ms] = eng.run_ar_decode(first_tok, steps, eos_id);
      reply(eng.host_pos, toks, ms);
    } else if (op == "M") {
      int first_tok = 0, max_toks = 0, eos_id = -1;
      if (!(in >> first_tok >> max_toks)) throw std::invalid_argument("bad M args");
      in >> eos_id;
      auto res = eng.run_spec_decode(first_tok, max_toks, eos_id);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else if (op == "MS") {
      int first_tok = 0, max_toks = 0, eos_id = -1, top_k = 0;
      float temp = 0.f, top_p = 1.f;
      uint64_t seed = 0;
      if (!(in >> first_tok >> max_toks >> eos_id >> temp >> top_p >> top_k >> seed))
        throw std::invalid_argument("bad MS args");
      SampleParams sp{temp, top_p, top_k, 0, seed, 0ULL};
      auto res = eng.run_spec_decode_sampled(first_tok, max_toks, eos_id, sp);
      reply(eng.host_pos, res.tokens, res.ms, res.rounds, res.proposed, res.accepted);
    } else {
      throw std::invalid_argument("unknown v2 command: " + op);
    }
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "k31_v2 fatal: " << e.what() << "\n";
  return 1;
}

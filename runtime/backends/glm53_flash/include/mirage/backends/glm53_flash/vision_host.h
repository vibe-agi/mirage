// GLM-5.3-Flash (glm5_next) vision tower, host side (roadmap #4 phase 2; docs: vision-design.md section 1): the
// strict weight loader (the 347 BF16 model.visual.* tensors of the checkpoint, read straight from its safetensors
// file), the layouts the GPU kernels use, the patch order and normalization of the front's canvas, the 2D RoPE table,
// and an FP32 CPU forward of the whole tower (the reference the GPU unit tests and the CPU host check compare with).
// Plain C++20 + nlohmann/json; no CUDA.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace glm53_vision {

constexpr int kHidden = 1024, kHeads = 16, kHeadDim = 64, kInter = 4096, kDepth = 24, kPatch = 14, kMerge = 2;
constexpr int kTemporal = 2, kInDim = 3 * kTemporal * kPatch * kPatch /* 1176 */, kOut = 4096, kProjInter = 10240;
constexpr int kTensors = 347;
constexpr float kEps = 1e-5f, kLimit = 10.0f, kTheta = 10000.0f;
constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
// The normalization constants exactly as glm_media.pixel_values / torchvision: fl32(fl32(mean) * 255), likewise std,
// folded at compile time (IEEE round-to-nearest), so the pixel path has no multiply at run time and FP contraction
// cannot fuse it (aarch64 g++ contracts by default: a fused u - mean * 255 changes 187 of the 768 values).
constexpr float kMean255[3] = {kClipMean[0] * 255.0f, kClipMean[1] * 255.0f, kClipMean[2] * 255.0f};
constexpr float kStd255[3] = {kClipStd[0] * 255.0f, kClipStd[1] * 255.0f, kClipStd[2] * 255.0f};

inline float bf16_to_f32(std::uint16_t h) {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline std::uint16_t f32_to_bf16(float f) {  // round to nearest even, as __float2bfloat16_rn / torch
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

// ------------------------------------------------------------------------------------------------ the weights
// Kernel layouts (BF16 bit patterns; the checkpoint's values unchanged, only reordered):
//   patch_w [1024][1176] (the Conv3d weight flattened (c, t, ph, pw) = the patch vector order), patch_b [1024]
//   per block: qkv_w [3072][1024] (rows q | k | v, each head-major 16 x 64), gu_w [8192][1024] = gate rows 0..4095 then
//   up rows 4096..8191 (gu_b likewise), down_w [1024][4096]
//   ds_w [4096][2][2][1024] (Conv2d weight [o][c][kh][kw] permuted to [o][kh][kw][c]: its input row is the 4 consecutive
//   patch rows of a merge window), m_gu [20480][4096] = merger gate rows then up rows
struct Block {
  std::vector<std::uint16_t> norm1, norm2, qkv_w, qkv_b, q_norm, k_norm, proj_w, proj_b, gu_w, gu_b, down_w, down_b;
};
struct TowerWeights {
  std::vector<std::uint16_t> patch_w, patch_b, post_norm, ds_w, ds_b, m_proj, m_ln_w, m_ln_b, m_gu, m_down;
  std::vector<Block> blocks;
  std::uint64_t bytes() const {
    std::uint64_t n = patch_w.size() + patch_b.size() + post_norm.size() + ds_w.size() + ds_b.size() + m_proj.size() +
                      m_ln_w.size() + m_ln_b.size() + m_gu.size() + m_down.size();
    for (const Block& b : blocks)
      n += b.norm1.size() + b.norm2.size() + b.qkv_w.size() + b.qkv_b.size() + b.q_norm.size() + b.k_norm.size() +
           b.proj_w.size() + b.proj_b.size() + b.gu_w.size() + b.gu_b.size() + b.down_w.size() + b.down_b.size();
    return 2 * n;
  }
};

// A safetensors file: the header index; tensors read with pread (nothing else of the file is touched).
class SafeTensors {
 public:
  struct Entry {
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t begin = 0, end = 0;
  };
  explicit SafeTensors(const std::string& path) : path_(path) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("vision weights: cannot open " + path);
    std::uint64_t n = 0;
    if (::pread(fd_, &n, 8, 0) != 8 || n == 0 || n > (std::uint64_t{64} << 20)) fail("bad header length");
    std::string hdr(n, '\0');
    if (static_cast<std::uint64_t>(::pread(fd_, hdr.data(), n, 8)) != n) fail("short header");
    data_ = 8 + n;
    struct stat st {};
    if (::fstat(fd_, &st) != 0) fail("stat");
    const auto j = nlohmann::json::parse(hdr);
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      Entry e;
      e.dtype = it.value().at("dtype").get<std::string>();
      e.shape = it.value().at("shape").get<std::vector<std::int64_t>>();
      const auto off = it.value().at("data_offsets").get<std::vector<std::uint64_t>>();
      if (off.size() != 2 || off[1] < off[0] || data_ + off[1] > static_cast<std::uint64_t>(st.st_size))
        fail("bad offsets of " + it.key());
      e.begin = off[0];
      e.end = off[1];
      index_.emplace(it.key(), std::move(e));
    }
  }
  ~SafeTensors() {
    if (fd_ >= 0) ::close(fd_);
  }
  SafeTensors(const SafeTensors&) = delete;
  SafeTensors& operator=(const SafeTensors&) = delete;
  const std::map<std::string, Entry>& index() const { return index_; }
  // A BF16 tensor of exactly this shape, as its bit patterns.
  std::vector<std::uint16_t> bf16(const std::string& name, const std::vector<std::int64_t>& shape) const {
    const auto it = index_.find(name);
    if (it == index_.end()) fail("missing tensor " + name);
    const Entry& e = it->second;
    if (e.dtype != "BF16") fail(name + " is " + e.dtype + ", not BF16");
    if (e.shape != shape) fail(name + " has another shape");
    std::uint64_t count = 1;
    for (const auto d : shape) count *= static_cast<std::uint64_t>(d);
    if (e.end - e.begin != 2 * count) fail(name + ": byte count differs from its shape");
    std::vector<std::uint16_t> out(count);
    auto* p = reinterpret_cast<char*>(out.data());
    for (std::uint64_t got = 0; got < 2 * count;) {
      const ssize_t r = ::pread(fd_, p + got, 2 * count - got, static_cast<off_t>(data_ + e.begin + got));
      if (r <= 0) fail("read " + name);
      got += static_cast<std::uint64_t>(r);
    }
    return out;
  }

 private:
  [[noreturn]] void fail(const std::string& what) const {
    throw std::runtime_error("vision weights (" + path_ + "): " + what);
  }
  std::string path_;
  int fd_ = -1;
  std::uint64_t data_ = 0;
  std::map<std::string, Entry> index_;
};

// The checkpoint file that holds model.visual.*: PATH itself when it is a file, else (a model directory) the one file
// model.safetensors.index.json maps every model.visual.* tensor to.
inline std::string weights_file(const std::string& path) {
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0) throw std::runtime_error("vision weights: no " + path);
  if (S_ISREG(st.st_mode)) return path;
  const std::string idx = path + "/model.safetensors.index.json";
  const int fd = ::open(idx.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("vision weights: no " + idx);
  std::string text;
  char buf[1 << 16];
  for (ssize_t r; (r = ::read(fd, buf, sizeof buf)) > 0;) text.append(buf, static_cast<size_t>(r));
  ::close(fd);
  const auto j = nlohmann::json::parse(text);
  std::string file;
  for (auto it = j.at("weight_map").begin(); it != j.at("weight_map").end(); ++it) {
    if (it.key().rfind("model.visual.", 0) != 0) continue;
    const std::string f = it.value().get<std::string>();
    if (!file.empty() && f != file) throw std::runtime_error("vision weights: model.visual.* spans several files");
    file = f;
  }
  if (file.empty()) throw std::runtime_error("vision weights: the index maps no model.visual.* tensor");
  return path + "/" + file;
}

// Strict load: exactly the 347 model.visual.* tensors of the expected names, shapes and dtype (BF16).
inline TowerWeights load_weights(const std::string& path) {
  const SafeTensors st(weights_file(path));
  const std::string P = "model.visual.";
  int seen = 0;
  for (const auto& [name, e] : st.index())
    if (name.rfind(P, 0) == 0) ++seen;
  if (seen != kTensors)
    throw std::runtime_error("vision weights: " + std::to_string(seen) + " model.visual.* tensors, expected 347");
  using S = std::vector<std::int64_t>;
  TowerWeights w;
  w.patch_w = st.bf16(P + "patch_embed.proj.weight", S{kHidden, 3, kTemporal, kPatch, kPatch});
  w.patch_b = st.bf16(P + "patch_embed.proj.bias", S{kHidden});
  w.blocks.resize(kDepth);
  for (int i = 0; i < kDepth; ++i) {
    const std::string b = P + "blocks." + std::to_string(i) + ".";
    Block& k = w.blocks[i];
    k.norm1 = st.bf16(b + "norm1.weight", S{kHidden});
    k.norm2 = st.bf16(b + "norm2.weight", S{kHidden});
    k.qkv_w = st.bf16(b + "attn.qkv.weight", S{3 * kHidden, kHidden});
    k.qkv_b = st.bf16(b + "attn.qkv.bias", S{3 * kHidden});
    k.q_norm = st.bf16(b + "attn.q_norm.weight", S{kHeadDim});
    k.k_norm = st.bf16(b + "attn.k_norm.weight", S{kHeadDim});
    k.proj_w = st.bf16(b + "attn.proj.weight", S{kHidden, kHidden});
    k.proj_b = st.bf16(b + "attn.proj.bias", S{kHidden});
    auto g = st.bf16(b + "mlp.gate_proj.weight", S{kInter, kHidden});
    auto u = st.bf16(b + "mlp.up_proj.weight", S{kInter, kHidden});
    k.gu_w.reserve(g.size() + u.size());
    k.gu_w.insert(k.gu_w.end(), g.begin(), g.end());
    k.gu_w.insert(k.gu_w.end(), u.begin(), u.end());
    auto gb = st.bf16(b + "mlp.gate_proj.bias", S{kInter});
    auto ub = st.bf16(b + "mlp.up_proj.bias", S{kInter});
    k.gu_b = gb;
    k.gu_b.insert(k.gu_b.end(), ub.begin(), ub.end());
    k.down_w = st.bf16(b + "mlp.down_proj.weight", S{kHidden, kInter});
    k.down_b = st.bf16(b + "mlp.down_proj.bias", S{kHidden});
  }
  w.post_norm = st.bf16(P + "post_layernorm.weight", S{kHidden});
  const auto ds = st.bf16(P + "downsample.weight", S{kOut, kHidden, kMerge, kMerge});
  w.ds_w.resize(ds.size());
  for (int o = 0; o < kOut; ++o)
    for (int c = 0; c < kHidden; ++c)
      for (int kh = 0; kh < kMerge; ++kh)
        for (int kw = 0; kw < kMerge; ++kw)
          w.ds_w[((static_cast<size_t>(o) * kMerge + kh) * kMerge + kw) * kHidden + c] =
              ds[((static_cast<size_t>(o) * kHidden + c) * kMerge + kh) * kMerge + kw];
  w.ds_b = st.bf16(P + "downsample.bias", S{kOut});
  w.m_proj = st.bf16(P + "merger.proj.weight", S{kOut, kOut});
  w.m_ln_w = st.bf16(P + "merger.post_projection_norm.weight", S{kOut});
  w.m_ln_b = st.bf16(P + "merger.post_projection_norm.bias", S{kOut});
  auto mg = st.bf16(P + "merger.gate_proj.weight", S{kProjInter, kOut});
  auto mu = st.bf16(P + "merger.up_proj.weight", S{kProjInter, kOut});
  w.m_gu = std::move(mg);
  w.m_gu.insert(w.m_gu.end(), mu.begin(), mu.end());
  w.m_down = st.bf16(P + "merger.down_proj.weight", S{kOut, kProjInter});
  return w;
}

// ------------------------------------------------------------------------------------------------ canvas -> patches
// Canvas H x W x 3 uint8 (H, W multiples of 28). Patch p of merged token m = (bh, bw) (row-major over H/28 x W/28),
// sub-patch (mh, mw): p = 4m + 2mh + mw at patch-grid position (h, w) = (2bh + mh, 2bw + mw). Element e of its 1176
// vector = c * 392 + t * 196 + ph * 14 + pw reads canvas[h * 14 + ph][w * 14 + pw][c], t = 0, 1 the same frame.
struct Grid {
  int height = 0, width = 0, gh = 0, gw = 0, patches = 0, tokens = 0;
};
inline Grid grid_of(int height, int width) {
  if (height <= 0 || width <= 0 || height % 28 || width % 28) throw std::runtime_error("vision: canvas not 28-aligned");
  Grid g;
  g.height = height;
  g.width = width;
  g.gh = height / kPatch;
  g.gw = width / kPatch;
  g.patches = g.gh * g.gw;
  g.tokens = g.patches / 4;
  return g;
}
inline void patch_pos(const Grid& g, int p, int& h, int& w) {
  const int m = p / 4, s = p % 4, bh = m / (g.gw / 2), bw = m % (g.gw / 2);
  h = 2 * bh + s / 2;
  w = 2 * bw + s % 2;
}
inline float norm_mean(int c) { return kMean255[c]; }
inline float norm_std(int c) { return kStd255[c]; }
// One channel value: (float(u) - mean255) / std255, a subtraction and a division (neither contractible).
inline float normalize(std::uint8_t u, int c) { return (static_cast<float>(u) - kMean255[c]) / kStd255[c]; }
inline float pixel_value(const std::uint8_t* canvas, const Grid& g, int p, int e) {
  int h, w;
  patch_pos(g, p, h, w);
  const int c = e / 392, ph = (e % 196) / kPatch, pw = e % kPatch;
  return normalize(canvas[(static_cast<size_t>(h * kPatch + ph) * g.width + (w * kPatch + pw)) * 3 + c], c);
}
// inv_freq_i = 1 / 10000^(i / 16) in FP32 (torch: 1.0 / theta ** (arange(0, 32, 2, float32) / 32))
inline std::array<float, 16> inv_freq() {
  std::array<float, 16> f{};
  for (int i = 0; i < 16; ++i) {
    const float ex = static_cast<float>(2 * i) / 32.0f;
    f[i] = 1.0f / std::pow(kTheta, ex);
  }
  return f;
}
// angle of pair (j, j + 32), j < 32: h * inv_freq_j (j < 16), w * inv_freq_(j - 16) (16 <= j < 32), FP32 product
inline float rope_angle(int h, int w, int j, const std::array<float, 16>& f) {
  return j < 16 ? static_cast<float>(h) * f[j] : static_cast<float>(w) * f[j - 16];
}

// ------------------------------------------------------------------------------------------------ FP32 CPU forward
namespace cpu {
inline void parallel(int n, int threads, const std::function<void(int, int)>& body) {  // body(begin, end)
  threads = std::max(1, std::min(threads, n));
  std::vector<std::thread> ts;
  for (int t = 0; t < threads; ++t) {
    const int b = static_cast<int>(static_cast<long long>(n) * t / threads);
    const int e = static_cast<int>(static_cast<long long>(n) * (t + 1) / threads);
    ts.emplace_back(body, b, e);
  }
  for (auto& t : ts) t.join();
}
inline std::vector<float> to_f32(const std::vector<std::uint16_t>& v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]);
  return o;
}
inline float dot(const float* a, const float* b, int k) {  // 8 accumulators (vectorizable without -ffast-math)
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= k; i += 8)
    for (int j = 0; j < 8; ++j) s[j] += a[i + j] * b[i + j];
  float r = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
  for (; i < k; ++i) r += a[i] * b[i];
  return r;
}
// y[M][N] (= / +=) x[M][K] . w[N][K]^T + b[N]
inline void linear(const float* x, int M, int K, const std::vector<std::uint16_t>& w, int N, const std::uint16_t* b,
                   float* y, bool accumulate, int threads) {
  const std::vector<float> wf = to_f32(w);
  std::vector<float> bf(N, 0.0f);
  if (b)
    for (int n = 0; n < N; ++n) bf[n] = bf16_to_f32(b[n]);
  parallel(M, threads, [&](int m0, int m1) {
    for (int m = m0; m < m1; ++m)
      for (int n = 0; n < N; ++n) {
        const float v = dot(x + static_cast<size_t>(m) * K, wf.data() + static_cast<size_t>(n) * K, K) + bf[n];
        float& o = y[static_cast<size_t>(m) * N + n];
        o = accumulate ? o + v : v;
      }
  });
}
inline void rmsnorm(const float* x, int M, int D, const std::vector<std::uint16_t>& w, float* y) {
  for (int m = 0; m < M; ++m) {
    const float* r = x + static_cast<size_t>(m) * D;
    double ss = 0;
    for (int d = 0; d < D; ++d) ss += static_cast<double>(r[d]) * r[d];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + kEps);
    for (int d = 0; d < D; ++d) y[static_cast<size_t>(m) * D + d] = r[d] * inv * bf16_to_f32(w[d]);
  }
}
inline float silu(float g) { return g / (1.0f + std::exp(-g)); }
inline float swiglu(float g, float u) {
  g = std::min(g, kLimit);
  u = std::min(std::max(u, -kLimit), kLimit);
  return silu(g) * u;
}
inline float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

// The tower in FP32 on the CPU: rows [T][4096]. `stages` (optional) receives every stage's output (patch embed, the 24
// blocks, post-norm, downsample, merger), as vision_ref.py --block-errors captures them.
inline std::vector<float> tower(const TowerWeights& W, const std::uint8_t* canvas, int height, int width, int threads,
                                std::vector<std::vector<float>>* stages = nullptr) {
  const Grid g = grid_of(height, width);
  const int P = g.patches, T = g.tokens;
  std::vector<float> pv(static_cast<size_t>(P) * kInDim);
  for (int p = 0; p < P; ++p)
    for (int e = 0; e < kInDim; ++e) pv[static_cast<size_t>(p) * kInDim + e] = pixel_value(canvas, g, p, e);
  std::vector<float> x(static_cast<size_t>(P) * kHidden), h(x.size()), qkv(static_cast<size_t>(P) * 3 * kHidden);
  std::vector<float> att(x.size()), gu(static_cast<size_t>(P) * 2 * kInter), act(static_cast<size_t>(P) * kInter);
  linear(pv.data(), P, kInDim, W.patch_w, kHidden, W.patch_b.data(), x.data(), false, threads);
  if (stages) stages->push_back(x);
  const auto f = inv_freq();
  std::vector<float> cs(static_cast<size_t>(P) * 32), sn(cs.size());
  for (int p = 0; p < P; ++p) {
    int hh, ww;
    patch_pos(g, p, hh, ww);
    for (int j = 0; j < 32; ++j) {
      const float a = rope_angle(hh, ww, j, f);
      cs[static_cast<size_t>(p) * 32 + j] = std::cos(a);
      sn[static_cast<size_t>(p) * 32 + j] = std::sin(a);
    }
  }
  std::vector<float> q(static_cast<size_t>(kHeads) * P * kHeadDim), k(q.size()), v(q.size());
  for (int blk = 0; blk < kDepth; ++blk) {
    const Block& B = W.blocks[blk];
    rmsnorm(x.data(), P, kHidden, B.norm1, h.data());
    linear(h.data(), P, kHidden, B.qkv_w, 3 * kHidden, B.qkv_b.data(), qkv.data(), false, threads);
    const std::vector<float> qn = to_f32(B.q_norm), kn = to_f32(B.k_norm);
    for (int p = 0; p < P; ++p)
      for (int hd = 0; hd < kHeads; ++hd)
        for (int which = 0; which < 3; ++which) {
          const float* src = qkv.data() + static_cast<size_t>(p) * 3 * kHidden + which * kHidden + hd * kHeadDim;
          float* dst = (which == 0 ? q : which == 1 ? k : v).data() + (static_cast<size_t>(hd) * P + p) * kHeadDim;
          if (which == 2) {
            std::copy(src, src + kHeadDim, dst);
            continue;
          }
          float t[kHeadDim];
          double ss = 0;
          for (int d = 0; d < kHeadDim; ++d) ss += static_cast<double>(src[d]) * src[d];
          const float inv = 1.0f / std::sqrt(static_cast<float>(ss / kHeadDim) + kEps);
          const std::vector<float>& nw = which == 0 ? qn : kn;
          for (int d = 0; d < kHeadDim; ++d) t[d] = src[d] * inv * nw[d];
          for (int j = 0; j < 32; ++j) {
            const float c = cs[static_cast<size_t>(p) * 32 + j], s = sn[static_cast<size_t>(p) * 32 + j];
            dst[j] = t[j] * c - t[j + 32] * s;
            dst[j + 32] = t[j + 32] * c + t[j] * s;
          }
        }
    parallel(kHeads * P, threads, [&](int i0, int i1) {
      std::vector<float> sc(P);
      for (int i = i0; i < i1; ++i) {
        const int hd = i / P, p = i % P;
        const float* qq = q.data() + (static_cast<size_t>(hd) * P + p) * kHeadDim;
        float mx = -INFINITY;
        for (int j = 0; j < P; ++j) {
          sc[j] = dot(qq, k.data() + (static_cast<size_t>(hd) * P + j) * kHeadDim, kHeadDim) * 0.125f;
          mx = std::max(mx, sc[j]);
        }
        double l = 0;
        for (int j = 0; j < P; ++j) {
          sc[j] = std::exp(sc[j] - mx);
          l += sc[j];
        }
        float o[kHeadDim] = {};
        for (int j = 0; j < P; ++j) {
          const float* vv = v.data() + (static_cast<size_t>(hd) * P + j) * kHeadDim;
          for (int d = 0; d < kHeadDim; ++d) o[d] += sc[j] * vv[d];
        }
        for (int d = 0; d < kHeadDim; ++d)
          att[static_cast<size_t>(p) * kHidden + hd * kHeadDim + d] = static_cast<float>(o[d] / l);
      }
    });
    linear(att.data(), P, kHidden, B.proj_w, kHidden, B.proj_b.data(), x.data(), true, threads);
    rmsnorm(x.data(), P, kHidden, B.norm2, h.data());
    linear(h.data(), P, kHidden, B.gu_w, 2 * kInter, B.gu_b.data(), gu.data(), false, threads);
    for (int p = 0; p < P; ++p)
      for (int i = 0; i < kInter; ++i)
        act[static_cast<size_t>(p) * kInter + i] = swiglu(gu[static_cast<size_t>(p) * 2 * kInter + i],
                                                          gu[static_cast<size_t>(p) * 2 * kInter + kInter + i]);
    linear(act.data(), P, kInter, B.down_w, kHidden, B.down_b.data(), x.data(), true, threads);
    if (stages) stages->push_back(x);
  }
  rmsnorm(x.data(), P, kHidden, W.post_norm, h.data());
  if (stages) stages->push_back(h);
  // downsample: the 4 consecutive patch rows of a merge window are one 4096-wide input row (ds_w's [kh][kw][c] order)
  std::vector<float> y(static_cast<size_t>(T) * kOut), z(y.size()), mg(static_cast<size_t>(T) * 2 * kProjInter);
  linear(h.data(), T, 4 * kHidden, W.ds_w, kOut, W.ds_b.data(), y.data(), false, threads);
  if (stages) stages->push_back(y);
  linear(y.data(), T, kOut, W.m_proj, kOut, nullptr, z.data(), false, threads);
  for (int t = 0; t < T; ++t) {
    float* r = z.data() + static_cast<size_t>(t) * kOut;
    double mean = 0, var = 0;
    for (int d = 0; d < kOut; ++d) mean += r[d];
    mean /= kOut;
    for (int d = 0; d < kOut; ++d) var += (r[d] - mean) * (r[d] - mean);
    var /= kOut;
    const float inv = 1.0f / std::sqrt(static_cast<float>(var) + kEps);
    for (int d = 0; d < kOut; ++d)
      r[d] = gelu((r[d] - static_cast<float>(mean)) * inv * bf16_to_f32(W.m_ln_w[d]) + bf16_to_f32(W.m_ln_b[d]));
  }
  linear(z.data(), T, kOut, W.m_gu, 2 * kProjInter, nullptr, mg.data(), false, threads);
  std::vector<float> ma(static_cast<size_t>(T) * kProjInter);
  for (int t = 0; t < T; ++t)
    for (int i = 0; i < kProjInter; ++i)
      ma[static_cast<size_t>(t) * kProjInter + i] = swiglu(mg[static_cast<size_t>(t) * 2 * kProjInter + i],
                                                           mg[static_cast<size_t>(t) * 2 * kProjInter + kProjInter + i]);
  std::vector<float> rows(static_cast<size_t>(T) * kOut);
  linear(ma.data(), T, kProjInter, W.m_down, kOut, nullptr, rows.data(), false, threads);
  if (stages) stages->push_back(rows);
  return rows;
}
}  // namespace cpu

// Row comparison: per-row cosine (min, mean) and the relative L2 of x against ref, both [T][D].
struct Compare {
  double cos_min = 1, cos_mean = 1, rel_l2 = 0;
};
inline Compare compare(const float* x, const float* ref, int T, int D) {
  Compare c;
  double num = 0, den = 0, sum_cos = 0;
  c.cos_min = 2;
  for (int t = 0; t < T; ++t) {
    double xx = 0, rr = 0, xr = 0;
    for (int d = 0; d < D; ++d) {
      const double a = x[static_cast<size_t>(t) * D + d], b = ref[static_cast<size_t>(t) * D + d];
      xx += a * a;
      rr += b * b;
      xr += a * b;
      num += (a - b) * (a - b);
    }
    den += rr;
    const double cs = (xx > 0 && rr > 0) ? xr / std::sqrt(xx * rr) : (xx == rr ? 1.0 : 0.0);
    c.cos_min = std::min(c.cos_min, cs);
    sum_cos += cs;
  }
  c.cos_mean = T ? sum_cos / T : 1.0;
  c.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
  return c;
}

}  // namespace glm53_vision

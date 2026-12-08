// vision_host.h (GLM vision tower, host side), CPU only:
//   vision_host_test                      local checks on synthetic data: BF16 rounding, the pixel values against
//                                         the exact table of glm_media.pixel_values (all 768 channel values, by
//                                         rational arithmetic, independent of any compiler), a probe that this file
//                                         is built without FP contraction (build.sh: -ffp-contract=off), the patch
//                                         order against an independent stride port of glm_media.pixel_values, the
//                                         RoPE table, the
//                                         safetensors reader (a small file it writes), the downsample permutation, the
//                                         row comparison, the FP32 tower on random weights (runs, deterministic)
//   vision_host_test --weights MODEL_OR_FILE --ref32 DIR [--images a,b] [--threads N] [--max-tokens N]
//                                         the host check of the architecture: the FP32 CPU tower on step-ref32's
//                                         canvases (DIR/canvas/<key>.rgb) against transformers' FP32 rows
//                                         (DIR/rows/<key>.f32); PASS iff every image's relative L2 <= --bound (1e-3:
//                                         FP32 vs FP32 in another summation order; a layout, order, RoPE or
//                                         permutation mistake gives O(1)). Also reports the HF BF16 rows
//                                         (--ref DIR/rows/<key>.bf16) against the same FP32 rows.
#include "mirage/backends/glm53_flash/vision_host.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

namespace v = glm53_vision;
static int failures = 0;
static void expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

// glm_media.pixel_values' float32 semantics exactly (numpy: the float32 product mean * 255, a float32 subtract and a
// float32 divide), computed once by exact rational arithmetic with round-to-nearest-even (Python fractions), so no
// compiler or FMA can move it: the constants' bits and an FNV-1a 64 of the 768 values' bits (c = 0..2, u = 0..255,
// little-endian), with three spot values. A fused u - mean * 255 would change 187 of them.
constexpr std::uint32_t kMeanBits[3] = {0x42f58ab9u, 0x42e97df6u, 0x42d02ffeu};
constexpr std::uint32_t kStdBits[3] = {0x42890046u, 0x428543abu, 0x428ca575u};
constexpr std::uint64_t kTableFnv = 0xf24aedcdde026049ull;
static std::uint32_t bits_of(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
// Contraction probe: with a = b = 1 + 2^-12 and c = -(1 + 2^-11), a * b + c is 0 when the product is rounded first
// and 2^-24 when fused. The operands come through volatile loads, so nothing is folded at compile time.
static float probe_mul_add() {
  volatile float va = 1.0f + 0x1p-12f, vb = 1.0f + 0x1p-12f, vc = -(1.0f + 0x1p-11f);
  const float a = va, b = vb, c = vc;
  return a * b + c;
}

// An independent port of glm_media.pixel_values (numpy reshape / transpose / broadcast) through explicit strides.
static std::vector<float> pixel_values_strides(const std::vector<std::uint8_t>& rgb, int H, int W) {
  const int gh = H / 14, gw = W / 14;
  // x[h][w][c] -> transpose(2, 0, 1) -> [3][H][W] -> reshape (3, gh/2, 2, 14, gw/2, 2, 14)
  // -> transpose (1, 4, 2, 5, 0, 3, 6) = (bh, bw, mh, mw, c, ph, pw) -> broadcast t after c -> reshape (gh*gw, 1176)
  std::vector<float> out(static_cast<size_t>(gh) * gw * 1176);
  size_t o = 0;
  for (int bh = 0; bh < gh / 2; ++bh)
    for (int bw = 0; bw < gw / 2; ++bw)
      for (int mh = 0; mh < 2; ++mh)
        for (int mw = 0; mw < 2; ++mw)
          for (int c = 0; c < 3; ++c)
            for (int t = 0; t < 2; ++t)
              for (int ph = 0; ph < 14; ++ph)
                for (int pw = 0; pw < 14; ++pw) {
                  const int y = (bh * 2 + mh) * 14 + ph, x = (bw * 2 + mw) * 14 + pw;
                  volatile float vm = v::kClipMean[c], vs = v::kClipStd[c];  // numpy's rounded product, unfused
                  vm = vm * 255.0f;
                  vs = vs * 255.0f;
                  const float m = vm, s = vs;
                  out[o++] = (static_cast<float>(rgb[(static_cast<size_t>(y) * W + x) * 3 + c]) - m) / s;
                  (void)t;
                }
  return out;
}

static void write_safetensors(const std::string& path,
                              const std::vector<std::pair<std::string, std::vector<std::int64_t>>>& tensors,
                              std::vector<std::vector<std::uint16_t>>& data) {
  nlohmann::json h;
  std::uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    std::uint64_t n = 1;
    for (auto d : tensors[i].second) n *= d;
    data.emplace_back(n);
    for (std::uint64_t k = 0; k < n; ++k) data.back()[k] = static_cast<std::uint16_t>((i * 7919 + k * 31) & 0xffff);
    h[tensors[i].first] = {{"dtype", "BF16"}, {"shape", tensors[i].second}, {"data_offsets", {off, off + 2 * n}}};
    off += 2 * n;
  }
  h["__metadata__"] = {{"format", "pt"}};
  std::string hs = h.dump();
  while (hs.size() % 8) hs.push_back(' ');
  std::ofstream f(path, std::ios::binary);
  const std::uint64_t len = hs.size();
  f.write(reinterpret_cast<const char*>(&len), 8);
  f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  for (auto& d : data) f.write(reinterpret_cast<const char*>(d.data()), static_cast<std::streamsize>(2 * d.size()));
}

static v::TowerWeights random_weights(unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  auto fill = [&](std::vector<std::uint16_t>& w, size_t n, float scale, float bias = 0.0f) {
    w.resize(n);
    for (auto& x : w) x = v::f32_to_bf16(bias + scale * nd(rng));
  };
  v::TowerWeights W;
  fill(W.patch_w, static_cast<size_t>(v::kHidden) * v::kInDim, 0.03f);
  fill(W.patch_b, v::kHidden, 0.02f);
  W.blocks.resize(v::kDepth);
  for (auto& b : W.blocks) {
    fill(b.norm1, v::kHidden, 0.05f, 1.0f);
    fill(b.norm2, v::kHidden, 0.05f, 1.0f);
    fill(b.qkv_w, static_cast<size_t>(3) * v::kHidden * v::kHidden, 0.03f);
    fill(b.qkv_b, 3 * v::kHidden, 0.02f);
    fill(b.q_norm, v::kHeadDim, 0.05f, 1.0f);
    fill(b.k_norm, v::kHeadDim, 0.05f, 1.0f);
    fill(b.proj_w, static_cast<size_t>(v::kHidden) * v::kHidden, 0.02f);
    fill(b.proj_b, v::kHidden, 0.02f);
    fill(b.gu_w, static_cast<size_t>(2) * v::kInter * v::kHidden, 0.03f);
    fill(b.gu_b, 2 * v::kInter, 0.02f);
    fill(b.down_w, static_cast<size_t>(v::kHidden) * v::kInter, 0.015f);
    fill(b.down_b, v::kHidden, 0.02f);
  }
  fill(W.post_norm, v::kHidden, 0.05f, 1.0f);
  fill(W.ds_w, static_cast<size_t>(v::kOut) * 4 * v::kHidden, 0.015f);
  fill(W.ds_b, v::kOut, 0.02f);
  fill(W.m_proj, static_cast<size_t>(v::kOut) * v::kOut, 0.015f);
  fill(W.m_ln_w, v::kOut, 0.05f, 1.0f);
  fill(W.m_ln_b, v::kOut, 0.02f);
  fill(W.m_gu, static_cast<size_t>(2) * v::kProjInter * v::kOut, 0.015f);
  fill(W.m_down, static_cast<size_t>(v::kOut) * v::kProjInter, 0.01f);
  return W;
}

static int local_checks() {
  // BF16 rounding: RNE, ties to even, NaN
  expect(v::f32_to_bf16(1.0f) == 0x3f80 && v::bf16_to_f32(0x3f80) == 1.0f, "bf16 1.0");
  {
    float f;
    std::uint32_t u = 0x3f808000u;  // halfway between 0x3f80 and 0x3f81: to even (0x3f80)
    std::memcpy(&f, &u, 4);
    expect(v::f32_to_bf16(f) == 0x3f80, "bf16 tie to even (down)");
    u = 0x3f818000u;  // halfway between 0x3f81 and 0x3f82: to even (0x3f82)
    std::memcpy(&f, &u, 4);
    expect(v::f32_to_bf16(f) == 0x3f82, "bf16 tie to even (up)");
    expect(v::f32_to_bf16(std::nanf("")) == 0x7fc0, "bf16 NaN");
  }
  // the pixel values: the exact table (no compiler can move it), and this file built without contraction
  {
    bool cbits = true;
    for (int c = 0; c < 3; ++c) cbits = cbits && bits_of(v::kMean255[c]) == kMeanBits[c] && bits_of(v::kStd255[c]) == kStdBits[c];
    expect(cbits, "normalization constants = fl32(fl32(mean | std) * 255), bit for bit");
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (int c = 0; c < 3; ++c)
      for (int u = 0; u < 256; ++u) {
        const std::uint32_t b = bits_of(v::normalize(static_cast<std::uint8_t>(u), c));
        for (int k = 0; k < 4; ++k) {
          h ^= (b >> (8 * k)) & 0xffu;
          h *= 0x100000001b3ull;
        }
      }
    expect(h == kTableFnv, "pixel values = glm_media.pixel_values' exact table (768 values)");
    expect(bits_of(v::normalize(0, 0)) == 0xbfe568dcu && bits_of(v::normalize(128, 1)) == 0x3e2cf360u &&
               bits_of(v::normalize(255, 2)) == 0x40095661u, "pixel values: spot values");
    expect(probe_mul_add() == 0.0f, "built without FP contraction (a * b + c rounded twice; build.sh -ffp-contract=off)");
  }
  // patch order + normalization against the stride port, on a random 84 x 112 canvas (3 x 4 tokens, 48 patches)
  {
    const int H = 84, W = 112;
    std::mt19937 rng(1);
    std::vector<std::uint8_t> rgb(static_cast<size_t>(H) * W * 3);
    for (auto& b : rgb) b = static_cast<std::uint8_t>(rng() & 0xff);
    const auto ref = pixel_values_strides(rgb, H, W);
    const v::Grid g = v::grid_of(H, W);
    expect(g.patches == 48 && g.tokens == 12 && g.gh == 6 && g.gw == 8, "grid of 84 x 112");
    size_t bad = 0;
    for (int p = 0; p < g.patches; ++p)
      for (int e = 0; e < v::kInDim; ++e) {
        const float a = v::pixel_value(rgb.data(), g, p, e), b = ref[static_cast<size_t>(p) * v::kInDim + e];
        std::uint32_t ua, ub;
        std::memcpy(&ua, &a, 4);
        std::memcpy(&ub, &b, 4);
        if (ua != ub) ++bad;
      }
    expect(bad == 0, "pixel values bit-equal to the stride port (" + std::to_string(bad) + " differ)");
    int h, w;
    v::patch_pos(g, 5, h, w);  // token 1 = (bh 0, bw 1), sub-patch 1 = (mh 0, mw 1) -> (0, 3)
    expect(h == 0 && w == 3, "patch 5 at (0, 3)");
    v::patch_pos(g, 4 * 5 + 2, h, w);  // token 5 = (bh 1, bw 1), sub-patch 2 = (1, 0) -> (3, 2)
    expect(h == 3 && w == 2, "patch 22 at (3, 2)");
  }
  // RoPE: inv_freq_i = 10000^(-i/16)
  {
    const auto f = v::inv_freq();
    bool ok = true;
    for (int i = 0; i < 16; ++i) ok = ok && std::fabs(f[i] - std::pow(10000.0, -i / 16.0)) <= 1e-7 * std::pow(10000.0, -i / 16.0) + 1e-12;
    expect(ok && f[0] == 1.0f, "inv_freq");
    expect(v::rope_angle(3, 5, 0, f) == 3.0f && v::rope_angle(3, 5, 16, f) == 5.0f && v::rope_angle(3, 5, 17, f) == 5.0f * f[1],
           "rope angles: j < 16 from h, j >= 16 from w");
  }
  // safetensors reader on a small file; refusals
  {
    const std::string path = "/tmp/vision_host_test.safetensors";
    std::vector<std::vector<std::uint16_t>> data;
    write_safetensors(path, {{"a.weight", {3, 4}}, {"b.bias", {5}}}, data);
    v::SafeTensors st(path);
    const auto a = st.bf16("a.weight", {3, 4});
    expect(a == data[0] && st.bf16("b.bias", {5}) == data[1], "safetensors values");
    bool threw = false;
    try {
      (void)st.bf16("a.weight", {4, 3});
    } catch (const std::exception&) {
      threw = true;
    }
    expect(threw, "safetensors refuses another shape");
    threw = false;
    try {
      (void)st.bf16("c", {1});
    } catch (const std::exception&) {
      threw = true;
    }
    expect(threw, "safetensors refuses a missing tensor");
    threw = false;
    try {
      (void)v::load_weights(path);
    } catch (const std::exception& e) {
      threw = std::string(e.what()).find("347") != std::string::npos;
    }
    expect(threw, "load_weights refuses a file without the 347 tensors");
    std::remove(path.c_str());
  }
  // compare: identical rows, a scaled row, an orthogonal row
  {
    std::vector<float> a = {1, 0, 0, 1}, b = {1, 0, 0, 1};
    auto c = v::compare(a.data(), b.data(), 2, 2);
    expect(c.rel_l2 == 0 && c.cos_min == 1, "compare identical");
    std::vector<float> x = {0, 1, 0, 2};
    c = v::compare(x.data(), b.data(), 2, 2);
    expect(std::fabs(c.cos_min - 0.0) < 1e-12 && std::fabs(c.cos_mean - 0.5) < 1e-12, "compare cosines");
  }
  // the FP32 tower on random weights: runs, is deterministic, gives T x 4096 finite rows, and the threads do not
  // change the result (each output is one thread's own dot product)
  {
    const auto W = random_weights(7);
    const int H = 56, Wd = 56;  // 4 tokens, 16 patches
    std::mt19937 rng(3);
    std::vector<std::uint8_t> rgb(static_cast<size_t>(H) * Wd * 3);
    for (auto& b : rgb) b = static_cast<std::uint8_t>(rng() & 0xff);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> stages;
    const auto r1 = v::cpu::tower(W, rgb.data(), H, Wd, 4, &stages);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto r2 = v::cpu::tower(W, rgb.data(), H, Wd, 1);
    bool finite = r1.size() == 4u * v::kOut;
    for (float f : r1) finite = finite && std::isfinite(f);
    expect(finite, "tower rows finite, 4 x 4096");
    expect(r1 == r2, "tower deterministic across thread counts");
    expect(stages.size() == 1 + 24 + 3, "stage outputs: patch embed, 24 blocks, post-norm, downsample, merger");
    std::printf("cpu tower on random weights, 56 x 56 (4 tokens): %.1f s\n", s);
  }
  std::printf("vision host: %s\n", failures ? "FAILED" : "ALL PASS");
  return failures ? 1 : 0;
}

static std::string arg(int argc, char** argv, const std::string& k, const std::string& d) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == k) return argv[i + 1];
  return d;
}

static std::vector<char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static int host_check(int argc, char** argv) {
  const std::string ref32 = arg(argc, argv, "--ref32", ""), ref = arg(argc, argv, "--ref", "");
  const int threads = std::stoi(arg(argc, argv, "--threads", "16"));
  const int max_tokens = std::stoi(arg(argc, argv, "--max-tokens", "1500"));
  const double bound = std::stod(arg(argc, argv, "--bound", "1e-3"));
  std::string want = "," + arg(argc, argv, "--images", "") + ",";
  const auto t0 = std::chrono::steady_clock::now();
  const v::TowerWeights W = v::load_weights(arg(argc, argv, "--weights", ""));
  std::printf("weights: 347 tensors, %.3f GB, %.1f s\n", W.bytes() / 1e9,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  const auto rep = nlohmann::json::parse(std::string(read_file(ref32 + "/ref32_report.json").data(),
                                                     read_file(ref32 + "/ref32_report.json").size()));
  nlohmann::json out = nlohmann::json::array();
  int checked = 0, bad = 0;
  for (const auto& im : rep.at("images")) {
    const std::string name = im.at("name");
    const int T = im.at("tokens"), H = im.at("height"), Wd = im.at("width");
    if (want != ",," && want.find("," + name + ",") == std::string::npos) continue;
    if (T > max_tokens) {
      std::printf("skip %-12s T=%d > --max-tokens %d\n", name.c_str(), T, max_tokens);
      continue;
    }
    const std::string key = im.at("canvas_key");
    const auto canvas = read_file(ref32 + "/canvas/" + key + ".rgb");
    const auto f32 = read_file(ref32 + "/rows/" + key + ".f32");
    if (canvas.size() != static_cast<size_t>(H) * Wd * 3 || f32.size() != static_cast<size_t>(T) * v::kOut * 4)
      throw std::runtime_error(name + ": canvas or FP32 rows of the wrong size");
    const auto t1 = std::chrono::steady_clock::now();
    const auto rows = v::cpu::tower(W, reinterpret_cast<const std::uint8_t*>(canvas.data()), H, Wd, threads);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    const auto c = v::compare(rows.data(), reinterpret_cast<const float*>(f32.data()), T, v::kOut);
    nlohmann::json r = {{"name", name}, {"tokens", T}, {"seconds", sec}, {"cpu_fp32_vs_hf_fp32",
                        {{"rel_l2", c.rel_l2}, {"cos_min", c.cos_min}, {"cos_mean", c.cos_mean}}}};
    std::string extra;
    if (!ref.empty()) {
      const auto b16 = read_file(ref + "/rows/" + key + ".bf16");
      std::vector<float> hb(static_cast<size_t>(T) * v::kOut);
      for (size_t i = 0; i < hb.size(); ++i) hb[i] = v::bf16_to_f32(reinterpret_cast<const std::uint16_t*>(b16.data())[i]);
      const auto cb = v::compare(hb.data(), reinterpret_cast<const float*>(f32.data()), T, v::kOut);
      r["hf_bf16_vs_hf_fp32"] = {{"rel_l2", cb.rel_l2}, {"cos_min", cb.cos_min}, {"cos_mean", cb.cos_mean}};
      char b[160];
      std::snprintf(b, sizeof b, "; HF BF16 vs FP32 rel L2 %.4f", cb.rel_l2);
      extra = b;
    }
    const bool ok = c.rel_l2 <= bound;
    r["pass"] = ok;
    out.push_back(r);
    ++checked;
    bad += ok ? 0 : 1;
    std::printf("%-12s T=%-5d CPU FP32 tower vs HF FP32: rel L2 %.3e, cos min %.7f mean %.8f (%.0f s) %s%s\n",
                name.c_str(), T, c.rel_l2, c.cos_min, c.cos_mean, sec, ok ? "ok" : "FAIL", extra.c_str());
    std::fflush(stdout);
  }
  const std::string jpath = arg(argc, argv, "--json", "");
  if (!jpath.empty()) std::ofstream(jpath) << out.dump(1);
  std::printf("vision host check: %s (%d images, bound %.0e)\n", checked && !bad ? "PASS" : "FAIL", checked, bound);
  return checked && !bad ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    if (arg(argc, argv, "--weights", "").empty()) return local_checks();
    return host_check(argc, argv);
  } catch (const std::exception& e) {
    std::printf("vision_host_test: %s\n", e.what());
    return 2;
  }
}

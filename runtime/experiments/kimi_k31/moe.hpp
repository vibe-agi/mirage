#pragma once

#include "jangt.hpp"
#include <algorithm>
#include <numeric>

namespace mirage::k31 {
constexpr int hidden = 7168, latent = 3584, intermediate = 3072, shared = 6144;
constexpr int experts = 896, top = 16;

// One post-attention, normalized activation. The default input is exactly
// representable in BF16 and is also used to choose the small download fixture.
inline Vec probe_input() {
  Vec x(hidden);
  for (int i = 0; i < hidden; ++i)
    x[i] = float((73 * i + 19) % 256 - 128) / 128.f;
  return x;
}

struct Route {
  int id;
  float weight;
};

inline std::array<Route, top> route(const Vec& gate, const Vec& bias, const Vec& x) {
  std::array<float, experts> scores{};
  std::array<int, experts> ids{};
  std::iota(ids.begin(), ids.end(), 0);
  for (int e = 0; e < experts; ++e) {
    double dot = 0;
    for (int i = 0; i < hidden; ++i)
      dot += double(gate[size_t(e) * hidden + i]) * x[i];
    scores[e] = 1.f / (1.f + std::exp(-float(dot)));
  }
  // Correction bias ranks candidates. The selected weights use the original sigmoid.
  std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [&](int a, int b) {
    float u = scores[a] + bias[a], v = scores[b] + bias[b];
    return u == v ? a < b : u > v;
  });
  float total = 0;
  for (int j = 0; j < top; ++j)
    total += scores[ids[j]];
  if (!(total > 0))
    throw std::runtime_error("router score sum is zero");
  std::array<Route, top> routes{};
  for (int j = 0; j < top; ++j)
    routes[j] = {ids[j], scores[ids[j]] / total};
  return routes;
}

inline float situ(float gate, float up) {
  return 4.f * std::tanh(gate / 4.f) / (1.f + std::exp(-gate)) * (25.f * std::tanh(up / 25.f));
}

struct Expert {
  Matrix w1, w2, w3;

  Expert(const Reader& r, const std::string& name, Rate rate, const std::vector<int8_t>& gu,
         const std::vector<int8_t>& dn)
      : w1(r, name + ".w1", rate, intermediate, latent, gu),
        w2(r, name + ".w2", rate, latent, intermediate, dn),
        w3(r, name + ".w3", rate, intermediate, latent, gu) {
    if (w1.pre != w3.pre)
      throw std::runtime_error("W1/W3 rotations differ in " + name);
  }

  Vec operator()(const Vec& x) const {
    Vec rot = rotate(x, w1.pre);
    Vec g = project(w1, rot), u = project(w3, rot);
    for (int i = 0; i < intermediate; ++i)
      g[i] = situ(g[i], u[i]);
    return project(w2, rotate(g, w2.pre));
  }
};

struct Q8 {
  int rows, cols;
  std::vector<int8_t> data;
  Vec scale;

  Q8(const Reader& r, const std::string& key, int out, int in)
      : rows(out), cols(in), data(raw<int8_t>(r, key + ".q8_weight", "I8", {rows, cols})),
        scale(floats(r, key + ".q8_scale", {rows})) {}
  Vec operator()(const Vec& x) const {
    if (int(x.size()) != cols)
      throw std::invalid_argument("wrong Q8 input width");
    Vec y(rows);
    for (int i = 0; i < rows; ++i) {
      double sum = 0;
      for (int j = 0; j < cols; ++j)
        sum += double(data[i * cols + j]) * x[j];
      y[i] = float(sum * scale[i]);
    }
    return y;
  }
};

struct Q6 {
  int rows, cols;
  std::vector<uint8_t> packed;
  Vec scale, bias;

  Q6(const Reader& r, const std::string& key, int out, int in)
      : rows(out), cols(in), packed(raw<uint8_t>(r, key + ".q6_packed", "U8", {rows, cols / 4 * 3})),
        scale(floats(r, key + ".q6_scale", {rows, cols / 64})),
        bias(floats(r, key + ".q6_bias", {rows, cols / 64})) {}

  Vec operator()(const Vec& x) const {
    if (int(x.size()) != cols)
      throw std::invalid_argument("wrong Q6 input width");
    Vec y(rows);
    for (int i = 0; i < rows; ++i) {
      double sum = 0;
      for (int j = 0; j < cols; j += 4) {
        const int index = (i * cols + j) / 64;
        const uint8_t* b = packed.data() + (i * cols + j) / 4 * 3;
        unsigned bits = b[0] | (b[1] << 8) | (b[2] << 16);
        for (int k = 0; k < 4; ++k, bits >>= 6)
          sum += double(float(bits & 63) * scale[index] + bias[index]) * x[j + k];
      }
      y[i] = float(sum);
    }
    return y;
  }
};

struct Moe {
  std::string name;
  Vec gate, bias, bits;
  std::vector<int8_t> gu, dn;
  Q8 compress;

  Moe(const Reader& r, int layer)
      : name("language_model.model.layers." + std::to_string(layer) + ".block_sparse_moe."),
        gate(floats(r, name + "gate.weight", {experts, hidden}, "BF16")),
        bias(floats(r, name + "gate.e_score_correction_bias", {experts}, "F32")),
        bits(floats(r, name + "experts.jt_kbits", {experts})),
        gu(raw<int8_t>(r, name + "experts.jt_su_gu", "I8", {latent})),
        dn(raw<int8_t>(r, name + "experts.jt_su_dn", "I8", {intermediate})),
        compress(r, name + "routed_expert_down_proj", latent, hidden) {
    for (float k : bits)
      Rate::from_bits(k);
  }

  Expert load(const Reader& r, int id) const {
    return Expert(r, name + "experts." + std::to_string(id), Rate::from_bits(bits.at(id)), gu, dn);
  }
};

struct Output {
  Vec norm;
  Q8 expand;
  Q6 gate_proj, up_proj, down_proj;

  Output(const Reader& r, const std::string& name)
      : norm(floats(r, name + "routed_expert_norm.weight", {latent}, "BF16")),
        expand(r, name + "routed_expert_up_proj", hidden, latent),
        gate_proj(r, name + "shared_experts.gate_proj", shared, hidden),
        up_proj(r, name + "shared_experts.up_proj", shared, hidden),
        down_proj(r, name + "shared_experts.down_proj", hidden, shared) {}

  Vec combine(const Vec& routed, const Vec& x) const {
    // A TP implementation must reduce routed partials BEFORE this RMSNorm.
    double ss = 0;
    for (float y : routed)
      ss += double(y) * y;
    float inv = float(1.0 / std::sqrt(ss / latent + 1e-5));
    Vec normalized(latent);
    for (int i = 0; i < latent; ++i)
      normalized[i] = routed[i] * inv * norm[i];
    Vec out = expand(normalized);
    Vec g = gate_proj(x), u = up_proj(x);
    for (int i = 0; i < shared; ++i)
      g[i] = situ(g[i], u[i]);
    Vec residual = down_proj(g);
    for (int i = 0; i < hidden; ++i)
      out[i] += residual[i];
    return out;
  }
};

} // namespace mirage::k31

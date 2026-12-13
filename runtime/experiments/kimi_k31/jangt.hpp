#pragma once

// Mirage's reader for the Kimi K3.1 jangt_l12_v2_ragged checkpoint.
// A row is a little-endian bitstream of overlapping 12-bit states.
// The state at step t emits weights 2t and 2t+1. Its last lookahead
// word is part of the stored row, including for a word-aligned tail.
#include "../ergo/ergo_safetensors.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::k31 {
using Reader = mirage::ergo::SafetensorsReader;
using Vec = std::vector<float>;
static_assert(std::endian::native == std::endian::little);

#ifdef __CUDACC__
#define K31_HD __host__ __device__
#else
#define K31_HD
#endif

// q = 4 * bits per weight. Two successive transitions add floor(q/2)
// and ceil(q/2) bits to the initial state, in that order.
struct Rate {
  int q;
  static Rate from_bits(float bits) {
    for (int n : {3, 4, 5, 6, 8})
      if (bits == 0.25f * n)
        return {n};
    throw std::runtime_error("unsupported jt_kbits value: " + std::to_string(bits));
  }

  K31_HD int offset(int t) const { return (t / 2) * q + (t % 2) * (q / 2); }
  int words(int cols) const {
    if (cols <= 0 || cols % 128 != 0)
      throw std::invalid_argument("expected complete H128 blocks");
    return (offset(cols / 2 - 1) + 12 + 31) / 32 + 1;
  }

  K31_HD unsigned state(const uint32_t* row, int t) const {
    int pos = offset(t);
    int w = pos / 32;
    uint64_t pair = uint64_t(row[w]) | (uint64_t(row[w + 1]) << 32);
    return (pair >> (pos % 32)) & 4095u;
  }
};
#undef K31_HD

struct alignas(8) Pair {
  float lo, hi;
};
using Book = std::array<Pair, 4096>;

inline Book make_book() {
  Book book{};
  Pair sum{};
  auto value = [](uint32_t x) { return Reader::f16_to_f32((x & 0x8fffu) | 0x3000u); };
  for (uint32_t s = 0; s < book.size(); ++s) {
    const uint32_t h = s * 636231159u;
    book[s] = {value(h), value(h >> 16)};
    sum.lo += book[s].lo;
    sum.hi += book[s].hi;
  }
  Pair squares{};
  for (Pair& p : book) {
    p.lo -= sum.lo / 4096.f;
    p.hi -= sum.hi / 4096.f;
    squares.lo += p.lo * p.lo;
    squares.hi += p.hi * p.hi;
  }
  const float a = 1.f / std::sqrt(squares.lo / 4096.f);
  const float b = 1.f / std::sqrt(squares.hi / 4096.f);
  for (Pair& p : book) {
    p.lo *= a;
    p.hi *= b;
  }
  return book;
}

// Validate both the shape and byte extent before using the existing pread reader.
inline void check(const Reader& r, const std::string& key, const char* dtype, std::vector<int64_t> shape,
                  size_t item_bytes) {
  const auto& t = r.info(key);
  size_t size = item_bytes;
  for (int64_t dim : shape)
    size *= static_cast<size_t>(dim);
  if (t.dtype != dtype || t.shape != shape || t.data_end < t.data_begin || t.nbytes() != size)
    throw std::runtime_error("invalid tensor type, shape or length: " + key);
}

template <class T>
std::vector<T> raw(const Reader& r, const std::string& key, const char* dtype, std::vector<int64_t> shape) {
  check(r, key, dtype, shape, sizeof(T));
  std::vector<T> data(r.info(key).nbytes() / sizeof(T));
  r.read_raw(key, data.data());
  return data;
}

inline Vec floats(const Reader& r, const std::string& key, std::vector<int64_t> shape,
                  const char* dtype = "F16") {
  check(r, key, dtype, shape, std::string(dtype) == "F32" ? 4 : 2);
  Vec data = r.read_f32(key);
  for (float x : data)
    if (!std::isfinite(x))
      throw std::runtime_error("non-finite value in " + key);
  return data;
}

struct Matrix {
  Rate rate;
  int rows, cols, words;
  std::vector<uint32_t> packed;
  Vec scale;
  Vec pre;

  Matrix(const Reader& file, const std::string& key, Rate k, int out, int in,
         const std::vector<int8_t>& signs)
      : rate(k), rows(out), cols(in), words(k.words(in)),
        packed(raw<uint32_t>(file, key + ".jt_packed", "I32", {rows, words})),
        scale(floats(file, key + ".jt_scale", {rows})), pre(floats(file, key + ".jt_inv_dpre", {cols})) {
    if (signs.size() != pre.size())
      throw std::invalid_argument("wrong rotation width");
    for (int i = 0; i < cols; ++i) {
      if (std::abs(int(signs[i])) != 1)
        throw std::runtime_error("invalid rotation sign: " + key);
      pre[i] *= signs[i];
    }
  }
};

inline Vec rotate(const Vec& x, const Vec& pre) {
  if (x.size() != pre.size() || x.size() % 128 != 0)
    throw std::invalid_argument("wrong H128 input");
  Vec v(x.size());
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = x[i] * pre[i];
  for (size_t start = 0; start < v.size(); start += 128) {
    for (int step = 1; step < 128; step *= 2)
      for (int base = 0; base < 128; base += 2 * step)
        for (int j = 0; j < step; ++j) {
          float* p = v.data() + start + base + j;
          float a = *p, b = p[step];
          *p = a + b;
          p[step] = a - b;
        }
  }
  for (float& a : v)
    a *= 1.f / std::sqrt(128.f);
  return v;
}

inline Vec project(const Matrix& m, const Vec& rotated) {
  static const Book book = make_book();
  if (int(rotated.size()) != m.cols)
    throw std::invalid_argument("wrong projection width");
  Vec y(m.rows);
  for (int r = 0; r < m.rows; ++r) {
    const uint32_t* row = m.packed.data() + size_t(r) * m.words;
    double sum = 0;
    for (int t = 0; t < m.cols / 2; ++t) {
      const auto v = book[m.rate.state(row, t)];
      sum += double(v.lo) * rotated[2 * t] + double(v.hi) * rotated[2 * t + 1];
    }
    y[r] = float(sum * m.scale[r]);
  }
  return y;
}
} // namespace mirage::k31

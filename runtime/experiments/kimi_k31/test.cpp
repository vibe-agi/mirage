#include "moe.hpp"
#include <cstdio>
#include <random>

using namespace mirage::k31;

namespace {
void expect(bool ok, const char* what) {
  if (!ok)
    throw std::runtime_error(what);
}

void bitstreams() {
  std::mt19937 gen(123);
  int states = 0;
  for (auto q : {3, 4, 5, 6, 8}) {
    Rate rate = Rate::from_bits(float(q) / 4);
    for (auto width : {3584, 3072}) {
      for (int n = 0; n < 16; ++n) {
        std::vector<uint32_t> packed(rate.words(width));
        int bit = 0;
        unsigned state = 0;
        // Advance one bit at a time, independently of the random-access formula.
        for (int t = 0; t < width / 2; ++t) {
          int newly_written = t == 0 ? 12 : (t % 2 ? q / 2 : (q + 1) / 2);
          for (int i = 0; i < newly_written; ++i) {
            uint32_t next = gen() & 1u;
            packed.at(bit / 32) |= next << (bit % 32);
            ++bit;
            state = (state >> 1) | (next << 11);
          }
          expect(rate.state(packed.data(), t) == state, "transition mismatch");
          ++states;
        }
        expect(rate.words(width) == (bit + 31) / 32 + 1, "wrong row padding");
      }
    }
  }
  expect(states == 266240, "incomplete rate coverage");
  bool refused = false;
  try {
    (void)Rate::from_bits(1.125f);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  expect(refused, "unrecognized rate should not round to a supported rate");
}

void transforms() {
  Book table = make_book();
  for (int i : {0, 1}) {
    double mu = 0, ss = 0;
    for (auto p : table) {
      float v = i ? p.hi : p.lo;
      mu += v;
      ss += double(v) * v;
    }
    expect(std::abs(mu / 4096) < 1e-5 && std::abs(ss / 4096 - 1) < 1e-5, "wrong code distribution");
  }
  Vec x(256), pre(256, 1);
  x[1] = 2;
  x[128] = 1;
  pre[1] = -0.5f;
  auto h = rotate(x, pre);
  for (int i = 0; i < 256; ++i) {
    float sign = i < 128 && i % 2 == 0 ? -1.f : 1.f;
    expect(std::abs(h[i] - sign / std::sqrt(128.f)) < 1e-7, "rotation crossed a block or used wrong signs");
  }
  expect(situ(0, 100) == 0.f && situ(-1, 1) < 0 && situ(400, 400) <= 100, "SiTU");
}

void routing() {
  Vec gate(size_t(experts) * hidden), bias(experts), x(hidden);
  x[0] = 1;
  // Force expert 895 into the first position solely by bias. The
  // remaining 15 winners tie. Unbiased scores determine the mixture.
  gate[(experts - 1) * hidden] = -std::log(3.f);
  bias.back() = 1;
  const auto out = route(gate, bias, x);
  expect(out[0].id == experts - 1, "correction bias ignored");
  float total = out[0].weight;
  for (int i = 1; i < top; ++i) {
    expect(out[i].id == i - 1, "unstable routing tie");
    expect(std::abs(out[i].weight - 2 * out[0].weight) < 1e-6, "bias entered route weights");
    total += out[i].weight;
  }
  expect(std::abs(total - 1.f) < 1e-6, "selected probabilities not normalized");
}
} // namespace

int main() {
  bitstreams();
  transforms();
  routing();
  std::puts("PASS: 266240 states, codebook, H128, SiTU and top-16 routing");
}

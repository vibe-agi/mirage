// Host bit-exact algorithmic verification of Prefill #1 (register-resident chunk KDA + n_pend > 0 multi-turn flush):
// Emulates the exact FP32 / BF16 rounding, warp-shuffle norm order, and double-buffered pipeline of span.cu's
// kda_conv_span / kda_recurrent_span (16-row sub-spans) against kda_conv_chunk / kda_recurrent_chunk (single launch,
// in-place out_new == x_new), verifying bit-for-bit equality (memcmp == 0) of output, conv_state, and rec_state for
// n_pend in {0, 1, 3, 7, 16} and chunk sizes on and off the 16-row boundary.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kD = 128;

uint16_t f2bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t exp = u & 0x7f800000U;
  if (exp == 0x7f800000U) {
    if ((u & 0x007fffffU) != 0) return static_cast<uint16_t>((u >> 16) | 0x0040U);  // NaN
    return static_cast<uint16_t>(u >> 16);
  }
  u += 0x7fffU + ((u >> 16) & 1U);
  return static_cast<uint16_t>(u >> 16);
}

float bf162f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float bf16r(float x) { return bf162f(f2bf16(x)); }
float sigmoidf_(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Exact model of kda_conv_span (16-row sub-span, commit_all = 1).
void conv_span_ref(const std::vector<uint16_t>& x_pend, const uint16_t* x_new, int np, int rows, int channels,
                   std::vector<uint16_t>& state, const std::vector<uint16_t>& w, std::vector<uint16_t>& out) {
  const int total = np + rows;
  out.resize(static_cast<size_t>(total) * channels);
  for (int c = 0; c < channels; ++c) {
    uint16_t win[3 + 32];
    win[0] = state[4 * c + 1];
    win[1] = state[4 * c + 2];
    win[2] = state[4 * c + 3];
    for (int t = 0; t < np; ++t) win[3 + t] = x_pend[static_cast<size_t>(t) * channels + c];
    for (int t = 0; t < rows; ++t) win[3 + np + t] = x_new[static_cast<size_t>(t) * channels + c];
    float wc[4];
    for (int j = 0; j < 4; ++j) wc[j] = bf162f(w[4 * c + j]);
    for (int t = 0; t < total; ++t) {
      float y = 0.0f;
      for (int j = 0; j < 4; ++j) y = std::fma(wc[j], bf162f(win[t + j]), y);
      const float yb = bf16r(y);
      out[static_cast<size_t>(t) * channels + c] = f2bf16(yb * sigmoidf_(yb));
    }
    if (total > 0) {
      for (int j = 0; j < 4; ++j) state[4 * c + j] = win[total - 1 + j];
    }
  }
}

// Exact model of kda_conv_chunk (in-place out_new == x_new).
void conv_chunk_model(const std::vector<uint16_t>& x_pend, std::vector<uint16_t>& x_new_inplace, int np, int rows,
                      int channels, std::vector<uint16_t>& state, const std::vector<uint16_t>& w,
                      std::vector<uint16_t>& out_pend) {
  out_pend.resize(static_cast<size_t>(np) * channels);
  for (int c = 0; c < channels; ++c) {
    const float wc0 = bf162f(w[4 * c + 0]);
    const float wc1 = bf162f(w[4 * c + 1]);
    const float wc2 = bf162f(w[4 * c + 2]);
    const float wc3 = bf162f(w[4 * c + 3]);
    uint16_t w0 = state[4 * c + 0], w1 = state[4 * c + 1], w2 = state[4 * c + 2], w3 = state[4 * c + 3];
    for (int t = 0; t < np; ++t) {
      w0 = w1; w1 = w2; w2 = w3;
      w3 = x_pend[static_cast<size_t>(t) * channels + c];
      float y = 0.0f;
      y = std::fma(wc0, bf162f(w0), y);
      y = std::fma(wc1, bf162f(w1), y);
      y = std::fma(wc2, bf162f(w2), y);
      y = std::fma(wc3, bf162f(w3), y);
      const float yb = bf16r(y);
      out_pend[static_cast<size_t>(t) * channels + c] = f2bf16(yb * sigmoidf_(yb));
    }
    for (int t = 0; t < rows; ++t) {
      w0 = w1; w1 = w2; w2 = w3;
      w3 = x_new_inplace[static_cast<size_t>(t) * channels + c];
      float y = 0.0f;
      y = std::fma(wc0, bf162f(w0), y);
      y = std::fma(wc1, bf162f(w1), y);
      y = std::fma(wc2, bf162f(w2), y);
      y = std::fma(wc3, bf162f(w3), y);
      const float yb = bf16r(y);
      x_new_inplace[static_cast<size_t>(t) * channels + c] = f2bf16(yb * sigmoidf_(yb));
    }
    if (np + rows > 0) {
      state[4 * c + 0] = w0;
      state[4 * c + 1] = w1;
      state[4 * c + 2] = w2;
      state[4 * c + 3] = w3;
    }
  }
}

float warp_norm_ref(const uint16_t* src) {
  float lane_ss[32];
  for (int lane = 0; lane < 32; ++lane) {
    float ss = 0.0f;
    for (int i = lane; i < kD; i += 32) {
      const float tt = bf162f(src[i]);
      ss = std::fma(tt, tt, ss);
    }
    lane_ss[lane] = ss;
  }
  for (int off = 16; off > 0; off >>= 1) {
    float next[32];
    for (int lane = 0; lane < 32; ++lane) next[lane] = lane_ss[lane] + lane_ss[lane ^ off];
    std::memcpy(lane_ss, next, sizeof next);
  }
  return std::sqrt(lane_ss[0] + 1e-6f);
}

void rec_step_core(const uint16_t* q, const uint16_t* k, const uint16_t* vv, const uint16_t* f_h, uint16_t b_h,
                   const float* dtb_h, float rate, float lower, float qscale, float* S_h, uint16_t* out_h) {
  const float nq = warp_norm_ref(q);
  const float nk = warp_norm_ref(k);
  float qs[kD], ks[kD], dec[kD];
  for (int i = 0; i < kD; ++i) {
    dec[i] = std::exp(lower * sigmoidf_(rate * (bf162f(f_h[i]) + dtb_h[i])));
    qs[i] = (bf162f(q[i]) / nq) * qscale;
    ks[i] = bf162f(k[i]) / nk;
  }
  const float beta = bf16r(sigmoidf_(bf162f(b_h)));
  for (int v = 0; v < kD; ++v) {
    float red_m[4];
    for (int w = 0; w < 4; ++w) {
      float m = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const int kr = w * 32 + j;
        S_h[kr * kD + v] = S_h[kr * kD + v] * dec[kr];
        m = std::fma(S_h[kr * kD + v], ks[kr], m);
      }
      red_m[w] = m;
    }
    const float m = ((red_m[0] + red_m[1]) + red_m[2]) + red_m[3];
    const float delta = (bf162f(vv[v]) - m) * beta;
    float red_o[4];
    for (int w = 0; w < 4; ++w) {
      float o = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const int kr = w * 32 + j;
        S_h[kr * kD + v] = std::fma(ks[kr], delta, S_h[kr * kD + v]);
        o = std::fma(S_h[kr * kD + v], qs[kr], o);
      }
      red_o[w] = o;
    }
    if (out_h) {
      const float o = ((red_o[0] + red_o[1]) + red_o[2]) + red_o[3];
      out_h[v] = f2bf16(o);
    }
  }
}

void rec_span_ref(const std::vector<uint16_t>& qkv, int qkv_ld, int heads, const std::vector<uint16_t>& f_pend,
                  const uint16_t* f_new, int f_ld, const std::vector<uint16_t>& b_pend, const uint16_t* b_new, int b_ld,
                  const std::vector<float>& dt_bias, const std::vector<float>& a_log, float lower,
                  std::vector<float>& state, uint16_t* out, int out_ld, int np, int rows) {
  const int qkv_dim = heads * kD;
  const float qscale = 1.0f / std::sqrt(static_cast<float>(kD));
  for (int h = 0; h < heads; ++h) {
    const float rate = std::exp(a_log[h]);
    float* S_h = state.data() + static_cast<size_t>(h) * kD * kD;
    for (int t = 0; t < np + rows; ++t) {
      const uint16_t* q = qkv.data() + static_cast<size_t>(t) * qkv_ld + h * kD;
      const uint16_t* k = q + qkv_dim;
      const uint16_t* vv = q + 2 * qkv_dim;
      const uint16_t* f = (t < np ? f_pend.data() + static_cast<size_t>(t) * f_ld
                                  : f_new + static_cast<size_t>(t - np) * f_ld) +
                          h * kD;
      const uint16_t b = (t < np ? b_pend[static_cast<size_t>(t) * b_ld + h]
                                 : b_new[static_cast<size_t>(t - np) * b_ld + h]);
      uint16_t* oh = t >= np ? out + static_cast<size_t>(t - np) * out_ld + h * kD : nullptr;
      rec_step_core(q, k, vv, f, b, dt_bias.data() + h * kD, rate, lower, qscale, S_h, oh);
    }
  }
}

// Exact model of kda_recurrent_chunk (double-buffered smem, 3-sync pipeline, single load/store of S).
void rec_chunk_model(const std::vector<uint16_t>& qkv_pend, const std::vector<uint16_t>& qkv_new, int qkv_ld,
                     int heads, const std::vector<uint16_t>& f_pend, const std::vector<uint16_t>& f_new, int f_ld,
                     const std::vector<uint16_t>& b_pend, const std::vector<uint16_t>& b_new, int b_ld,
                     const std::vector<float>& dt_bias, const std::vector<float>& a_log, float lower,
                     std::vector<float>& state, std::vector<uint16_t>& out, int out_ld, int np, int rows) {
  const int qkv_dim = heads * kD;
  const int total = np + rows;
  const float qscale = 1.0f / std::sqrt(static_cast<float>(kD));
  for (int h = 0; h < heads; ++h) {
    const float rate = std::exp(a_log[h]);
    std::vector<float> S(state.begin() + static_cast<size_t>(h) * kD * kD,
                         state.begin() + static_cast<size_t>(h + 1) * kD * kD);
    float qs[2][kD], ks[2][kD], decay[2][kD], norms[2][2];
    float qf_cur[kD], kf_cur[kD], qf_nxt[kD], kf_nxt[kD];
    auto prep = [&](int t, int slot, float* qf, float* kf) {
      const uint16_t* q = (t < np ? qkv_pend.data() + static_cast<size_t>(t) * qkv_ld
                                  : qkv_new.data() + static_cast<size_t>(t - np) * qkv_ld) +
                          h * kD;
      const uint16_t* k = q + qkv_dim;
      const uint16_t* f = (t < np ? f_pend.data() + static_cast<size_t>(t) * f_ld
                                  : f_new.data() + static_cast<size_t>(t - np) * f_ld) +
                          h * kD;
      norms[slot][0] = warp_norm_ref(q);
      norms[slot][1] = warp_norm_ref(k);
      for (int i = 0; i < kD; ++i) {
        decay[slot][i] = std::exp(lower * sigmoidf_(rate * (bf162f(f[i]) + dt_bias[h * kD + i])));
        qf[i] = bf162f(q[i]);
        kf[i] = bf162f(k[i]);
      }
    };
    if (total > 0) prep(0, 0, qf_cur, kf_cur);
    for (int t = 0; t < total; ++t) {
      const int cur = t & 1, nxt = cur ^ 1;
      for (int i = 0; i < kD; ++i) {
        qs[cur][i] = (qf_cur[i] / norms[cur][0]) * qscale;
        ks[cur][i] = kf_cur[i] / norms[cur][1];
      }
      if (t + 1 < total) prep(t + 1, nxt, qf_nxt, kf_nxt);
      const uint16_t* q = (t < np ? qkv_pend.data() + static_cast<size_t>(t) * qkv_ld
                                  : qkv_new.data() + static_cast<size_t>(t - np) * qkv_ld) +
                          h * kD;
      const uint16_t* vv = q + 2 * qkv_dim;
      const uint16_t bh = (t < np ? b_pend[static_cast<size_t>(t) * b_ld + h]
                                  : b_new[static_cast<size_t>(t - np) * b_ld + h]);
      const float beta = bf16r(sigmoidf_(bf162f(bh)));
      for (int v = 0; v < kD; ++v) {
        float red_m[4];
        for (int w = 0; w < 4; ++w) {
          float m = 0.0f;
          for (int j = 0; j < 32; ++j) {
            const int kr = w * 32 + j;
            S[kr * kD + v] = S[kr * kD + v] * decay[cur][kr];
            m = std::fma(S[kr * kD + v], ks[cur][kr], m);
          }
          red_m[w] = m;
        }
        const float m = ((red_m[0] + red_m[1]) + red_m[2]) + red_m[3];
        const float delta = (bf162f(vv[v]) - m) * beta;
        float red_o[4];
        for (int w = 0; w < 4; ++w) {
          float o = 0.0f;
          for (int j = 0; j < 32; ++j) {
            const int kr = w * 32 + j;
            S[kr * kD + v] = std::fma(ks[cur][kr], delta, S[kr * kD + v]);
            o = std::fma(S[kr * kD + v], qs[cur][kr], o);
          }
          red_o[w] = o;
        }
        if (t >= np) {
          const float o = ((red_o[0] + red_o[1]) + red_o[2]) + red_o[3];
          out[static_cast<size_t>(t - np) * out_ld + h * kD + v] = f2bf16(o);
        }
      }
      std::memcpy(qf_cur, qf_nxt, sizeof qf_cur);
      std::memcpy(kf_cur, kf_nxt, sizeof kf_cur);
    }
    std::copy(S.begin(), S.end(), state.begin() + static_cast<size_t>(h) * kD * kD);
  }
}

}  // namespace

int main() {
  std::mt19937 rng(20261215);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const int heads = 2, n = heads * kD, ch = 3 * n;
  const float lower = -10.0f;
  int failures = 0, cases = 0;
  for (int np : {0, 1, 3, 7, 16}) {
    for (int C : {1, 7, 15, 16, 17, 33, 64}) {
      std::vector<uint16_t> conv_w(4 * ch), conv_s0(4 * ch);
      std::vector<uint16_t> x_pend(static_cast<size_t>(np) * ch), x_new(static_cast<size_t>(C) * ch);
      std::vector<uint16_t> f_pend(static_cast<size_t>(np) * n), f_new(static_cast<size_t>(C) * n);
      std::vector<uint16_t> b_pend(static_cast<size_t>(np) * heads), b_new(static_cast<size_t>(C) * heads);
      std::vector<float> dt_bias(n), a_log(heads), rec_s0(static_cast<size_t>(heads) * kD * kD);
      for (auto& v : conv_w) v = f2bf16(0.5f * nd(rng));
      for (auto& v : conv_s0) v = f2bf16(nd(rng));
      for (auto& v : x_pend) v = f2bf16(nd(rng));
      for (auto& v : x_new) v = f2bf16(nd(rng));
      for (auto& v : f_pend) v = f2bf16(nd(rng));
      for (auto& v : f_new) v = f2bf16(nd(rng));
      for (auto& v : b_pend) v = f2bf16(nd(rng));
      for (auto& v : b_new) v = f2bf16(nd(rng));
      for (auto& v : dt_bias) v = 0.2f * nd(rng);
      for (auto& v : a_log) v = -0.5f + 0.2f * nd(rng);
      for (auto& v : rec_s0) v = 0.1f * nd(rng);

      // Reference: 16-row sub-spans (ss == 0 flushes np pending rows; ss > 0 has np = 0).
      auto conv_s_ref = conv_s0;
      auto rec_s_ref = rec_s0;
      std::vector<uint16_t> out_ref(static_cast<size_t>(C) * n, 0);
      const int nsub = (C + 15) / 16;
      for (int ss = 0; ss < nsub; ++ss) {
        const int off = ss * 16, R = std::min(16, C - off);
        const int ss_np = ss == 0 ? np : 0;
        std::vector<uint16_t> conv_out;
        conv_span_ref(x_pend, x_new.data() + static_cast<size_t>(off) * ch, ss_np, R, ch, conv_s_ref, conv_w, conv_out);
        rec_span_ref(conv_out, ch, heads, f_pend, f_new.data() + static_cast<size_t>(off) * n, n, b_pend,
                     b_new.data() + static_cast<size_t>(off) * heads, heads, dt_bias, a_log, lower, rec_s_ref,
                     out_ref.data() + static_cast<size_t>(off) * n, n, ss_np, R);
      }

      // Chunk path (single launch, in-place conv_new).
      auto conv_s_chk = conv_s0;
      auto rec_s_chk = rec_s0;
      auto x_new_inplace = x_new;
      std::vector<uint16_t> out_pend;
      std::vector<uint16_t> out_chk(static_cast<size_t>(C) * n, 0);
      conv_chunk_model(x_pend, x_new_inplace, np, C, ch, conv_s_chk, conv_w, out_pend);
      rec_chunk_model(out_pend, x_new_inplace, ch, heads, f_pend, f_new, n, b_pend, b_new, heads, dt_bias, a_log,
                      lower, rec_s_chk, out_chk, n, np, C);

      const bool ok_out = std::memcmp(out_ref.data(), out_chk.data(), out_ref.size() * 2) == 0;
      const bool ok_cs = std::memcmp(conv_s_ref.data(), conv_s_chk.data(), conv_s_ref.size() * 2) == 0;
      const bool ok_rs = std::memcmp(rec_s_ref.data(), rec_s_chk.data(), rec_s_ref.size() * 4) == 0;
      if (!ok_out || !ok_cs || !ok_rs) {
        std::printf("FAIL np=%d C=%d: out=%d conv_state=%d rec_state=%d\n", np, C, ok_out, ok_cs, ok_rs);
        ++failures;
      }
      ++cases;
    }
  }
  std::printf("kda_chunk_host_test: %d cases, %d failures (%s)\n", cases, failures, failures == 0 ? "PASS" : "FAIL");
  return failures == 0 ? 0 : 1;
}

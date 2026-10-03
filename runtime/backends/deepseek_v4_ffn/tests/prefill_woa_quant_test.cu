// Zero-tolerance gates for the WO-A input quant of the prefill attention side:
//  1. the CUDA replica (src/prefill_woa_quant.cu) against the frozen Triton
//     cubin (woa-native/quant-aot/quant.cubin, _fused_inv_rope_fp8_quant_per_head)
//     at grid (padded M, 32): every FP8 byte and every word of the padded scale
//     array, over value mixes (ordinary, wide exponents, huge, tiny/denormal,
//     signed zeros, all-zero blocks, NaN/inf, e4m3 ties, scale boundaries),
//     special cos/sin tables and arbitrary positions;
//  2. the fused sparse attention + WO-A quant entry
//     (mirage_deepseek_v4_prefill_sparse_attention_woa), whole chunk and row
//     subsets, against the decode chain it replaces: the admitted sparse cubin
//     per query at grid (1, 1) with the query's own list length, then the
//     Triton cubin at tokens = M with positions p0 + r; plus the unfused twin +
//     replica chain.
// --bench: Triton cubin vs replica at M = 2048 (and 4096, 8192); fused vs
// sparse + quant at M = 2048 with realistic lists (--bench-only skips the gates).
// Usage: prefill_woa_quant_test --reports DIR [--bench | --bench-only] [--quick]
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v4_prefill_woa_quant(const void* input, const long long* positions,
                                                          const float* cos_sin, void* fp8, int* scales, int tokens,
                                                          int padded_tokens, int heads, int o_token, int o_head,
                                                          int cs_stride, int x_group, int x_token, int s_group,
                                                          int s_k, cudaStream_t stream);
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention(
    const void* sink, const void* kv_ring, const void* kv_chunk, const void* kv_compressed, int chunk_rows,
    void* out, const void* q, const void* idxs, int width, int topk, const int* query_topk, int rows,
    cudaStream_t stream);
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_woa(
    const void* sink, const void* kv_ring, const void* kv_chunk, const void* kv_compressed, int chunk_rows,
    const void* q, const void* idxs, int width, int topk, const int* query_topk, int rows, const float* cos_sin,
    int cs_stride, int position_base, void* woa_fp8, int* woa_scale, int scale_stride, int pad_rows,
    cudaStream_t stream);
extern "C" cudaError_t mirage_deepseek_v4_prefill_sparse_attention_prepare();
extern "C" void mirage_deepseek_v4_prefill_sparse_attention_variant(int value);

namespace {

constexpr int kHeads = 32, kDim = 512;
constexpr std::size_t kRowElems = static_cast<std::size_t>(kHeads) * kDim;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
void check(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* text = nullptr;
    cuGetErrorString(status, &text);
    throw std::runtime_error(std::string(what) + ": " + (text ? text : "?"));
  }
}

struct Rng {
  std::uint64_t state;
  std::uint64_t next() {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return (next() >> 11) * 0x1.0p-53; }
  int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
  double normal() {
    const double u = std::max(uniform(), 1e-300), v = uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
  }
};

std::uint16_t to_bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}
float from_bits(std::uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct Module {
  CUmodule module{};
  CUfunction function{};
  Module(const std::string& path, const char* entry, int shared) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<unsigned char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (image.empty()) throw std::runtime_error("cannot read " + path);
    check(cuModuleLoadData(&module, image.data()), "load cubin");
    check(cuModuleGetFunction(&function, module, entry), "entry");
    if (shared > 0)
      check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared), "smem attribute");
  }
  ~Module() { cuModuleUnload(module); }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
};

struct Buffer {
  void* p{};
  std::size_t bytes{};
  explicit Buffer(std::size_t n) : bytes(n) { check(cudaMalloc(&p, std::max<std::size_t>(n, 16)), "malloc"); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  CUdeviceptr ptr() const { return reinterpret_cast<CUdeviceptr>(p); }
  // Pageable H2D copies may return before the data lands, and the gate runs on
  // a non-blocking stream: synchronize the device after every upload.
  template <class T> void upload(const std::vector<T>& host) const {
    check(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    check(cudaDeviceSynchronize(), "upload sync");
  }
  std::vector<std::uint8_t> download(std::size_t n) const {
    std::vector<std::uint8_t> host(n);
    check(cudaMemcpy(host.data(), p, n, cudaMemcpyDeviceToHost), "download");
    return host;
  }
};

struct Tally {
  std::size_t cases{}, failed{}, bytes{}, mismatched{};
};
Tally replica_tally, fused_tally, unfused_tally;

bool compare(const std::vector<std::uint8_t>& ref, const std::vector<std::uint8_t>& got, const char* label,
             Tally& tally) {
  std::size_t bad = 0, first = ref.size();
  for (std::size_t i = 0; i < ref.size(); ++i)
    if (ref[i] != got[i]) {
      ++bad;
      first = std::min(first, i);
    }
  ++tally.cases;
  tally.bytes += ref.size();
  tally.mismatched += bad;
  if (bad) {
    ++tally.failed;
    if (tally.failed <= 12)
      std::printf("  MISMATCH %s: %zu of %zu bytes, first at %zu (ref 0x%02x got 0x%02x)\n", label, bad, ref.size(),
                  first, ref[first], got[first]);
  }
  return bad == 0;
}

// Triton quant launch, the prefill_layer parameters (grid (padded, 32)).
void triton_quant(const Module& quant, CUdeviceptr in, CUdeviceptr pos, CUdeviceptr cos_sin, CUdeviceptr fp8,
                  CUdeviceptr scales, int m, int padded, cudaStream_t stream) {
  CUdeviceptr null{};
  std::uint32_t tokens = m, o_token = kHeads * 512, o_head = 512, cache_pos = 64, x_group = 4096,
                x_token = kHeads / 8 * 4096, s_group = 8 * padded, s_k = padded;
  std::array<void*, 15> args{&in, &pos, &cos_sin, &fp8, &scales, &tokens, &o_token, &o_head, &cache_pos,
                             &x_group, &x_token, &s_group, &s_k, &null, &null};
  check(cuLaunchKernel(quant.function, padded, kHeads, 1, 128, 1, 1, 16, reinterpret_cast<CUstream>(stream),
                       args.data(), nullptr),
        "triton quant");
}
void replica_quant(const void* in, const void* pos, const void* cos_sin, void* fp8, void* scales, int m, int padded,
                   cudaStream_t stream) {
  check(mirage_deepseek_v4_prefill_woa_quant(in, static_cast<const long long*>(pos), static_cast<const float*>(cos_sin),
                                             fp8, static_cast<int*>(scales), m, padded, kHeads, kHeads * 512, 512, 64,
                                             4096, kHeads / 8 * 4096, 8 * padded, padded, stream),
        "replica quant");
}

// ------------------------------------------------------------ 1. replica
enum Mix { ordinary, wide, huge, tiny, zeros, specials, boundaries, mix_count };
const char* mix_name(int mix) {
  static const char* names[] = {"ordinary", "wide", "huge", "tiny", "zeros", "specials", "boundaries"};
  return names[mix];
}

std::vector<std::uint16_t> make_rows(Rng& rng, int m, int mix) {
  std::vector<std::uint16_t> o(static_cast<std::size_t>(m) * kRowElems);
  const double sigma = std::exp2(rng.below(41) - 20);
  for (std::size_t block = 0; block < o.size() / 128; ++block) {
    std::uint16_t* b = o.data() + block * 128;
    const int kind = rng.below(16);
    for (int i = 0; i < 128; ++i) {
      std::uint16_t v;
      switch (mix) {
        case wide: v = to_bf16(static_cast<float>(rng.normal() * std::exp2(rng.below(200) - 100))); break;
        case huge: {
          const int r = rng.below(8);
          v = r == 0 ? static_cast<std::uint16_t>(0x7f00 | rng.below(0x80) | (rng.below(2) << 15))
                     : to_bf16(static_cast<float>(rng.normal() * 1e37));
          break;
        }
        case tiny: {
          const int r = rng.below(4);
          v = r == 0 ? static_cast<std::uint16_t>(rng.below(0x80) | (rng.below(2) << 15))
              : r == 1 ? to_bf16(static_cast<float>(rng.normal() * 1e-36))
                       : to_bf16(static_cast<float>(rng.normal() * 1e-30));
          break;
        }
        case zeros:
          v = kind < 4 ? 0x0000 : kind < 8 ? 0x8000 : kind < 10 ? static_cast<std::uint16_t>(rng.below(2) << 15)
                                                   : to_bf16(static_cast<float>(rng.normal() * sigma));
          break;
        case specials: {
          const int r = rng.below(kind < 4 ? 8 : 256);
          v = r == 0 ? 0x7f80 : r == 1 ? 0xff80 : r == 2 ? 0x7fc0 : r == 3 ? 0xffc1 : r == 4 ? 0x7f81
                                                                                     : to_bf16(static_cast<float>(rng.normal() * sigma));
          if (kind == 15) v = rng.below(2) ? 0x7fc0 : 0xffff;  // all-NaN block
          break;
        }
        case boundaries: {
          // One element pins amax at 448 * 2^k * (1 + d), d in {-1, 0, +1} bf16 ulps;
          // the others land on e4m3 grid points and midpoints of that scale.
          const int k = rng.below(60) - 30;
          if (i == 0) {
            const std::uint16_t base = to_bf16(static_cast<float>(448.0 * std::exp2(k)));
            v = static_cast<std::uint16_t>(base + (rng.below(3) - 1));
          } else {
            const double grid = std::exp2(rng.below(9) - 6) * (1.0 + rng.below(16) / 16.0);
            v = to_bf16(static_cast<float>((rng.below(2) ? -1 : 1) * grid * std::exp2(k)));
          }
          break;
        }
        default: v = to_bf16(static_cast<float>(rng.normal() * sigma)); break;
      }
      b[i] = v;
    }
  }
  return o;
}

std::vector<float> make_cos_sin(Rng& rng, int positions, bool special) {
  std::vector<float> cs(static_cast<std::size_t>(positions) * 64);
  for (int p = 0; p < positions; ++p)
    for (int j = 0; j < 32; ++j) {
      const double angle = p * std::pow(10000.0, -j / 32.0);
      cs[p * 64 + j] = static_cast<float>(std::cos(angle));
      cs[p * 64 + 32 + j] = static_cast<float>(std::sin(angle));
    }
  if (special) {
    const float edge[] = {INFINITY, -INFINITY, NAN, 0.0F, -0.0F, 1e30F, -1e-30F, 1.0F, -1.0F, from_bits(1)};
    for (int i = 0; i < positions; ++i) cs[rng.below(positions * 64)] = edge[rng.below(10)];
  }
  return cs;
}

void replica_case(const Module& quant, Rng& rng, int m, int mix, bool special_table, cudaStream_t stream) {
  const int padded = (m + 3) / 4 * 4;
  const int table = 4096 + rng.below(4096);
  const auto o = make_rows(rng, m, mix);
  const auto cs = make_cos_sin(rng, table, special_table);
  std::vector<long long> pos(m);
  const int p0 = rng.below(table);
  for (int i = 0; i < m; ++i) pos[i] = rng.below(4) ? (p0 + i) % table : rng.below(table);
  Buffer d_o(o.size() * 2), d_cs(cs.size() * 4), d_pos(m * 8ULL), ref_q(m * kRowElems), got_q(m * kRowElems),
      ref_s(kHeads * 4ULL * padded), got_s(kHeads * 4ULL * padded);
  d_o.upload(o);
  d_cs.upload(cs);
  d_pos.upload(pos);
  check(cudaMemsetAsync(ref_q.p, 0xa5, ref_q.bytes, stream), "memset");
  check(cudaMemsetAsync(got_q.p, 0xa5, got_q.bytes, stream), "memset");
  check(cudaMemsetAsync(ref_s.p, 0x5a, ref_s.bytes, stream), "memset");
  check(cudaMemsetAsync(got_s.p, 0x5a, got_s.bytes, stream), "memset");
  triton_quant(quant, d_o.ptr(), d_pos.ptr(), d_cs.ptr(), ref_q.ptr(), ref_s.ptr(), m, padded, stream);
  replica_quant(d_o.p, d_pos.p, d_cs.p, got_q.p, got_s.p, m, padded, stream);
  check(cudaStreamSynchronize(stream), "replica case");
  char label[96];
  std::snprintf(label, sizeof(label), "replica M=%d %s%s fp8", m, mix_name(mix), special_table ? " special-table" : "");
  compare(ref_q.download(ref_q.bytes), got_q.download(got_q.bytes), label, replica_tally);
  std::snprintf(label, sizeof(label), "replica M=%d %s%s scales", m, mix_name(mix), special_table ? " special-table" : "");
  compare(ref_s.download(ref_s.bytes), got_s.download(got_s.bytes), label, replica_tally);
}

// ------------------------------------------------------------- 2. fused
struct Frozen {
  const Module& sparse;
  void launch(CUdeviceptr sink, CUdeviceptr kv, CUdeviceptr out, CUdeviceptr q, CUdeviceptr idx, int m, int n,
              int topk, cudaStream_t stream) const {
    int b = 1;
    std::array<void*, 9> args{&sink, &kv, &out, &q, &idx, &b, &m, &n, &topk};
    check(cuLaunchKernel(sparse.function, static_cast<unsigned>(m), 1, 1, 128, 1, 1, 51696,
                         reinterpret_cast<CUstream>(stream), args.data(), nullptr),
          "frozen sparse");
  }
};

// Prefill-shaped lists: window (chronological, -1 before position 0) then
// compressed rows (score order), per-query lengths (p == 0 ? 1 : 128) + count.
void fused_case(const Module& quant, const Frozen& frozen, Rng& rng, int m, int ratio, int mix, cudaStream_t stream) {
  const int p0 = rng.below(2) ? 0 : rng.below(3000);
  const int chunk_rows = m, ring = 128;
  const int compressed_rows = ratio ? (p0 + m) / ratio + 1 : 1;
  const int n = ring + chunk_rows + compressed_rows;  // flat rows: ring, chunk, compressed
  const int width = 128 + (ratio == 4 ? 512 : ratio == 128 ? compressed_rows : 0);
  const int padded = (m + 3) / 4 * 4;
  const double sigma = 0.25 + rng.uniform() * 3.0;
  auto value = [&]() -> std::uint16_t {
    if (mix == specials && rng.below(2048) == 0) {
      const std::uint16_t s[] = {0x7f80, 0xff80, 0x7fc0, 0x0000, 0x8000};
      return s[rng.below(5)];
    }
    if (mix == huge && rng.below(64) == 0) return to_bf16(static_cast<float>(rng.normal() * 1e30));
    return to_bf16(static_cast<float>(rng.normal() * sigma));
  };
  std::vector<std::uint16_t> q(m * kRowElems), kv(static_cast<std::size_t>(n) * kDim);
  for (auto& v : q) v = value();
  for (auto& v : kv) v = value();
  std::vector<float> sink(kHeads);
  for (auto& s : sink) s = static_cast<float>(rng.normal() * 2.0);
  std::vector<int> lists(static_cast<std::size_t>(m) * width, -1), flat(lists.size(), -1), lengths(m);
  for (int r = 0; r < m; ++r) {
    const int p = p0 + r;
    int* list = lists.data() + static_cast<std::size_t>(r) * width;
    int* fl = flat.data() + static_cast<std::size_t>(r) * width;
    const int first = p > 127 ? p - 127 : 0;
    for (int i = 0; i < 128; ++i) {
      const int position = first + i;
      if (position > p) continue;
      list[i] = position < p0 ? position % 128 : 128 + position - p0;
      fl[i] = list[i];  // flat rows: ring 0..127, chunk 128.., compressed after
    }
    const int visible = ratio == 4 ? std::min(512, (p + 1) / 4) : ratio == 128 ? (p + 1) / 128 : 0;
    for (int c = 0; c < visible; ++c) {
      const int row = ratio == 4 ? rng.below(std::max((p + 1) / 4, 1)) : c;
      list[128 + c] = 128 + chunk_rows + row;
      fl[128 + c] = 128 + chunk_rows + row;
    }
    lengths[r] = (p == 0 ? 1 : 128) + visible;
  }
  const auto cs = make_cos_sin(rng, p0 + m + 8, mix == specials);
  std::vector<long long> pos(m);
  for (int i = 0; i < m; ++i) pos[i] = p0 + i;
  Buffer d_q(q.size() * 2), d_kv(kv.size() * 2), d_sink(kHeads * 4), d_lists(lists.size() * 4 + 64),
      d_flat(flat.size() * 4 + 64), d_len(m * 4ULL), d_cs(cs.size() * 4), d_pos(m * 8ULL), ref_o(q.size() * 2),
      got_o(q.size() * 2), ref_q(m * kRowElems), got_q(m * kRowElems), un_q(m * kRowElems),
      ref_s(kHeads * 4ULL * padded), got_s(kHeads * 4ULL * padded), un_s(kHeads * 4ULL * padded);
  d_q.upload(q);
  d_kv.upload(kv);
  d_sink.upload(sink);
  d_lists.upload(lists);
  d_flat.upload(flat);
  d_len.upload(lengths);
  d_cs.upload(cs);
  d_pos.upload(pos);
  for (const Buffer* b : {&ref_q, &got_q, &un_q}) check(cudaMemsetAsync(b->p, 0xa5, b->bytes, stream), "memset");
  for (const Buffer* b : {&ref_s, &got_s, &un_s}) check(cudaMemsetAsync(b->p, 0x5a, b->bytes, stream), "memset");
  // Reference: cubin per query (the decode launch), then the Triton quant.
  for (int r = 0; r < m; ++r)
    frozen.launch(d_sink.ptr(), d_kv.ptr(), ref_o.ptr() + r * kRowElems * 2, d_q.ptr() + r * kRowElems * 2,
                  d_flat.ptr() + static_cast<std::size_t>(r) * width * 4, 1, n, lengths[r], stream);
  triton_quant(quant, ref_o.ptr(), d_pos.ptr(), d_cs.ptr(), ref_q.ptr(), ref_s.ptr(), m, padded, stream);
  check(cudaStreamSynchronize(stream), "reference");
  const auto want_q = ref_q.download(ref_q.bytes), want_s = ref_s.download(ref_s.bytes);
  const auto* kvb = static_cast<const unsigned char*>(d_kv.p);
  char label[96];
  // Fused entry (three-base prefill addressing): the whole chunk in one call,
  // then the prefill layer's row subsets (pointers offset to r0, rows = n,
  // position_base = p0 + r0, pad words only with the chunk's last subset).
  for (const int split : {0, 1}) {
    check(cudaMemsetAsync(got_q.p, 0xa5, got_q.bytes, stream), "memset");
    check(cudaMemsetAsync(got_s.p, 0x5a, got_s.bytes, stream), "memset");
    const int block = split ? std::max(1, m / 3) : m;
    for (int r0 = 0; r0 < m; r0 += block) {
      const int n = std::min(block, m - r0);
      check(mirage_deepseek_v4_prefill_sparse_attention_woa(
                d_sink.p, kvb, kvb + 128 * 1024, kvb + (128 + chunk_rows) * 1024ULL, chunk_rows,
                static_cast<const std::uint16_t*>(d_q.p) + static_cast<std::size_t>(r0) * kRowElems,
                static_cast<const int*>(d_lists.p) + static_cast<std::size_t>(r0) * width, width, width,
                static_cast<const int*>(d_len.p) + r0, n, static_cast<const float*>(d_cs.p), 64, p0 + r0,
                static_cast<unsigned char*>(got_q.p) + static_cast<std::size_t>(r0) * kRowElems,
                static_cast<int*>(got_s.p) + r0, padded, r0 + n == m ? padded - m : 0, stream),
            "fused");
    }
    check(cudaStreamSynchronize(stream), "fused");
    std::snprintf(label, sizeof(label), "fused%s M=%d ratio=%d p0=%d %s fp8", split ? " (row subsets)" : "", m,
                  ratio, p0, mix_name(mix));
    compare(want_q, got_q.download(got_q.bytes), label, fused_tally);
    std::snprintf(label, sizeof(label), "fused%s M=%d ratio=%d p0=%d %s scales", split ? " (row subsets)" : "", m,
                  ratio, p0, mix_name(mix));
    compare(want_s, got_s.download(got_s.bytes), label, fused_tally);
  }
  // Unfused twin chain: BF16 sparse output, then the replica.
  check(mirage_deepseek_v4_prefill_sparse_attention(d_sink.p, kvb, kvb + 128 * 1024, kvb + (128 + chunk_rows) * 1024ULL,
                                                    chunk_rows, got_o.p, d_q.p, d_lists.p, width, width,
                                                    static_cast<const int*>(d_len.p), m, stream),
        "twin");
  replica_quant(got_o.p, d_pos.p, d_cs.p, un_q.p, un_s.p, m, padded, stream);
  check(cudaStreamSynchronize(stream), "fused case");
  std::snprintf(label, sizeof(label), "twin+replica M=%d ratio=%d p0=%d %s fp8", m, ratio, p0, mix_name(mix));
  compare(want_q, un_q.download(un_q.bytes), label, unfused_tally);
  std::snprintf(label, sizeof(label), "twin+replica M=%d ratio=%d p0=%d %s scales", m, ratio, p0, mix_name(mix));
  compare(want_s, un_s.download(un_s.bytes), label, unfused_tally);
}

// --------------------------------------------------------------- bench
template <class Launch>
double time_us(Launch launch, cudaStream_t stream, int repeats) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start), "event");
  check(cudaEventCreate(&stop), "event");
  for (int i = 0; i < 2; ++i) launch();
  check(cudaStreamSynchronize(stream), "warmup");
  std::vector<float> samples;
  for (int r = 0; r < repeats; ++r) {
    check(cudaEventRecord(start, stream), "record");
    launch();
    check(cudaEventRecord(stop, stream), "record");
    check(cudaEventSynchronize(stop), "sync");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
    samples.push_back(ms * 1000.0F);
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void bench(const Module& quant, cudaStream_t stream) {
  Rng rng{0xbe7c4ULL};
  std::printf("WO-A quant bench (us, median of 9; tokens x 32 heads x 512):\n");
  for (int m : {2048, 4096, 8192}) {
    const int padded = (m + 3) / 4 * 4;
    std::vector<std::uint16_t> o(m * kRowElems);
    for (auto& v : o) v = to_bf16(static_cast<float>(rng.normal()));
    const auto cs = make_cos_sin(rng, m + 8, false);
    std::vector<long long> pos(m);
    for (int i = 0; i < m; ++i) pos[i] = i;
    Buffer d_o(o.size() * 2), d_cs(cs.size() * 4), d_pos(m * 8ULL), q1(m * kRowElems), q2(m * kRowElems),
        s1(kHeads * 4ULL * padded), s2(kHeads * 4ULL * padded);
    d_o.upload(o);
    d_cs.upload(cs);
    d_pos.upload(pos);
    const double triton = time_us([&] {
      triton_quant(quant, d_o.ptr(), d_pos.ptr(), d_cs.ptr(), q1.ptr(), s1.ptr(), m, padded, stream);
    }, stream, 9);
    const double replica = time_us([&] { replica_quant(d_o.p, d_pos.p, d_cs.p, q2.p, s2.p, m, padded, stream); },
                                   stream, 9);
    check(cudaStreamSynchronize(stream), "bench");
    const bool same = q1.download(q1.bytes) == q2.download(q2.bytes) && s1.download(s1.bytes) == s2.download(s2.bytes);
    const double gbytes = (m * kRowElems * 3.0) / 1e9;
    std::printf("  M=%5d  triton %8.1f  replica %8.1f  (%.0f / %.0f GB/s)  bytes_ok %s\n", m, triton, replica,
                gbytes / (triton * 1e-6), gbytes / (replica * 1e-6), same ? "yes" : "NO");
  }
}

// Sparse attention + WO-A quant at M = 2048 with realistic lists (as the
// sparse bench: window + compressed rows, every query of length L): the
// prefill layer's current chain (BF16 o, then the Triton quant), the chain
// with the replica, and the fused entry.
void bench_fused(const Module& quant, cudaStream_t stream) {
  Rng rng{0xf05edULL};
  std::printf("sparse + WO-A quant (us, median of 9, M = 2048):\n");
  std::printf("  %6s %8s %14s %14s %10s %8s %10s\n", "L", "p0", "sparse+triton", "sparse+replica", "fused",
              "speedup", "bytes_ok");
  struct Shape {
    int length, p0;
  };
  for (const Shape shape : {Shape{128, 0}, Shape{640, 32768}, Shape{1152, 131072}}) {
    const int m = 2048, length = shape.length, p0 = shape.p0, padded = m;
    const int ratio = length == 640 ? 4 : length == 1152 ? 128 : 0;
    const int pool = ratio ? (p0 + m) / ratio + 1 : 1;
    std::vector<std::uint16_t> q(m * kRowElems), kv((128ULL + m + pool) * kDim);
    for (auto& v : q) v = to_bf16(static_cast<float>(rng.normal()));
    for (auto& v : kv) v = to_bf16(static_cast<float>(rng.normal()));
    std::vector<float> sink(kHeads);
    for (auto& v : sink) v = static_cast<float>(rng.normal());
    std::vector<int> idx(static_cast<std::size_t>(m) * length, -1);
    for (int r = 0; r < m; ++r) {
      const int p = p0 + r;
      int* list = idx.data() + static_cast<std::size_t>(r) * length;
      for (int i = 0; i < 128; ++i) {
        const int position = p - 127 + i;
        list[i] = position < 0 ? -1 : position < p0 ? position % 128 : 128 + position - p0;
      }
      for (int c = 0; c < length - 128; ++c)
        list[128 + c] = 128 + m + (ratio == 128 ? c : rng.below(std::max((p + 1) / 4, 1)));
    }
    const auto cs = make_cos_sin(rng, p0 + m + 8, false);
    std::vector<long long> pos(m);
    for (int i = 0; i < m; ++i) pos[i] = p0 + i;
    Buffer d_q(q.size() * 2), d_kv(kv.size() * 2), d_sink(kHeads * 4), d_idx(idx.size() * 4), d_cs(cs.size() * 4),
        d_pos(m * 8ULL), d_o(q.size() * 2), q1(m * kRowElems), s1(kHeads * 4ULL * padded), q2(m * kRowElems),
        s2(kHeads * 4ULL * padded), q3(m * kRowElems), s3(kHeads * 4ULL * padded);
    d_q.upload(q);
    d_kv.upload(kv);
    d_sink.upload(sink);
    d_idx.upload(idx);
    d_cs.upload(cs);
    d_pos.upload(pos);
    const auto* kvb = static_cast<const unsigned char*>(d_kv.p);
    auto sparse = [&] {
      check(mirage_deepseek_v4_prefill_sparse_attention(d_sink.p, kvb, kvb + 128 * 1024, kvb + (128ULL + m) * 1024, m,
                                                        d_o.p, d_q.p, d_idx.p, length, length, nullptr, m, stream),
            "sparse");
    };
    const double a = time_us([&] {
      sparse();
      triton_quant(quant, d_o.ptr(), d_pos.ptr(), d_cs.ptr(), q1.ptr(), s1.ptr(), m, padded, stream);
    }, stream, 9);
    const double b = time_us([&] {
      sparse();
      replica_quant(d_o.p, d_pos.p, d_cs.p, q2.p, s2.p, m, padded, stream);
    }, stream, 9);
    const double c = time_us([&] {
      check(mirage_deepseek_v4_prefill_sparse_attention_woa(d_sink.p, kvb, kvb + 128 * 1024, kvb + (128ULL + m) * 1024,
                                                            m, d_q.p, d_idx.p, length, length, nullptr, m,
                                                            static_cast<const float*>(d_cs.p), 64, p0, q3.p,
                                                            static_cast<int*>(s3.p), padded, padded - m, stream),
            "fused");
    }, stream, 9);
    check(cudaStreamSynchronize(stream), "bench");
    const auto r1 = q1.download(q1.bytes), w1 = s1.download(s1.bytes);
    const bool same = r1 == q2.download(q2.bytes) && w1 == s2.download(s2.bytes) && r1 == q3.download(q3.bytes) &&
                      w1 == s3.download(s3.bytes);
    std::printf("  %6d %8d %14.1f %14.1f %10.1f %7.2fx %10s\n", length, p0, a, b, c, a / c, same ? "yes" : "NO");
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string reports;
  bool run_bench = false, quick = false, gates = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--reports" && i + 1 < argc) reports = argv[++i];
    else if (arg == "--bench") run_bench = true;
    else if (arg == "--bench-only") run_bench = true, gates = false;
    else if (arg == "--quick") quick = true;
  }
  if (reports.empty()) {
    std::fprintf(stderr, "usage: %s --reports DIR [--bench] [--quick]\n", argv[0]);
    return 2;
  }
  const std::string parity = reports + "/deepseek-v4-0731-vllm-parity-20260927";
  try {
    check(cuInit(0), "cuInit");
    check(cudaFree(nullptr), "context");
    check(mirage_deepseek_v4_prefill_sparse_attention_prepare(), "prepare");
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Module quant(parity + "/woa-native/quant-aot/quant.cubin", "_fused_inv_rope_fp8_quant_per_head", 0);
    const Module sparse(parity + "/sparse-tp2/aot/cubins/sparse_tp2.cubin", "sparse_attn_kernel__kernel", 51696);
    Rng rng{0x20260929aULL};
    for (int m : {1, 3, 4, 37, 128, 2048})
      for (int mix = 0; mix < mix_count && gates; ++mix) {
        if (quick && m > 128 && mix != ordinary) continue;
        replica_case(quant, rng, m, mix, false, stream);
        replica_case(quant, rng, m, mix, true, stream);
      }
    std::printf("gate replica: %zu cases, %zu failed, %zu of %zu bytes mismatched\n", replica_tally.cases,
                replica_tally.failed, replica_tally.mismatched, replica_tally.bytes);
    const Frozen frozen{sparse};
    for (int m : {1, 5, 37, 300})
      for (int ratio = 0; ratio <= 128 && gates; ratio = ratio ? ratio * 32 : 4)
        for (int mix : {ordinary, specials, huge}) {
          if (quick && m > 37 && mix != ordinary) continue;
          fused_case(quant, frozen, rng, m, ratio, mix, stream);
        }
    std::printf("gate fused: %zu cases, %zu failed, %zu of %zu bytes mismatched\n", fused_tally.cases,
                fused_tally.failed, fused_tally.mismatched, fused_tally.bytes);
    std::printf("gate twin+replica: %zu cases, %zu failed, %zu of %zu bytes mismatched\n", unfused_tally.cases,
                unfused_tally.failed, unfused_tally.mismatched, unfused_tally.bytes);
    if (run_bench) {
      bench(quant, stream);
      bench_fused(quant, stream);
    }
    cudaStreamDestroy(stream);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  const bool pass = replica_tally.failed == 0 && fused_tally.failed == 0 && unfused_tally.failed == 0;
  std::printf("%s\n", pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}

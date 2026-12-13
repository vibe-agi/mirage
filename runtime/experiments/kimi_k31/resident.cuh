#pragma once
#include "moe_gpu.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <filesystem>
#include <map>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace mirage::k31 {
namespace {
using BF = __nv_bfloat16;
constexpr int heads = 96, dim = 128, wide = heads * dim, qrank = 1536, cdim = 512, rope = 64;
constexpr int window = 2048, vocab = 163840;
constexpr float epsilon = 1.e-5f;
inline std::string shard_path(const std::string& root, int layer) {
  std::ostringstream f;
  f << root << "/model-" << std::setw(5) << std::setfill('0') << layer + 1 << "-of-00096.safetensors";
  return f.str();
}
inline std::string layer_prefix(int layer) {
  return "language_model.model.layers." + std::to_string(layer) + ".";
}

// Keep matrix encodings unchanged. One allocation per shard,
// with bounded host staging. Pointers returned by get() belong to the arena.
struct Shard {
  Reader r;
  Arena& arena;
  uint8_t* gpu;
  size_t bytes;
  std::string root;
  // PP files contain all rows. A TP file stores one contiguous quarter of
  // each row-parallel output and the corresponding range of expert IDs.
  int partition;
  int rows(int n) const { return partition < 0 ? n : n / 4; }
  static constexpr size_t duplicate_bytes = latent * sizeof(__half);
  std::map<size_t, size_t> rotations;
  size_t resident_offset(size_t original) const {
    if (rotations.empty())
      return original;
    if (auto it = rotations.find(original); it != rotations.end())
      original = it->second;
    size_t lo = 0, hi = omitted.size();
    while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (omitted[mid] < original)
        lo = mid + 1;
      else
        hi = mid;
    }
    return original - lo * duplicate_bytes;
  }
  std::vector<size_t> omitted;
  void share_rotations() {
    const auto prefix = root + "block_sparse_moe.experts.";
    if (!r.has(prefix + "jt_kbits"))
      return;
    std::array<uint16_t, latent> w1, w3;
    for (int e = 0; e < rows(experts); e++) {
      auto base = prefix + std::to_string(e) + ".";
      auto left = base + "w1.jt_inv_dpre", right = base + "w3.jt_inv_dpre";
      for (auto& name : {left, right})
        check(r, name, "F16", {latent}, sizeof(__half));
      r.read_raw(left, w1.data());
      r.read_raw(right, w3.data());
      auto a = r.info(left).data_begin, b = r.info(right).data_begin;
      if (w1 != w3 || a == b || a + duplicate_bytes > bytes || b + duplicate_bytes > bytes)
        throw std::runtime_error("invalid JANGT rotation: " + base);
      rotations.emplace(b, a);
    }
    for (auto [off, src] : rotations) {
      if ((!omitted.empty() && off < omitted.back() + duplicate_bytes) || rotations.count(src))
        throw std::runtime_error("overlapping JANGT rotation");
      omitted.push_back(off);
    }
  }
  Shard(Arena& a, const std::string& path, std::string prefix, bool selective = false, int rank = -1)
      : r(path), arena(a), gpu(nullptr), root(std::move(prefix)), partition(rank) {
    if (rank < -1 || rank >= 4)
      throw std::invalid_argument("invalid Kimi partition");
    std::ifstream f(path, std::ios::binary);
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    const auto len = std::filesystem::file_size(path);
    if (!f || n >= len - 8)
      throw std::runtime_error("bad shard " + path);
    f.seekg(n + 8);
    bytes = len - n - 8;
    if (selective)
      return;
    // w1 and w3 use the same rotation. Prove byte identity before
    // aliasing it. No weights are recoded or removed from the files.
    share_rotations();
    const auto size = bytes - omitted.size() * duplicate_bytes;
    gpu = arena.alloc<uint8_t>(size);
    size_t written = 0, skip = 0;
    std::vector<char> buf(std::min<size_t>(bytes, 32u << 20));
    for (size_t off = 0; off < bytes; off += buf.size()) {
      size_t take = std::min(bytes - off, buf.size());
      if (!f.read(buf.data(), take))
        throw std::runtime_error("short read " + path);
      size_t cursor = 0, dst = 0;
      while (skip < omitted.size() && omitted[skip] < off + take) {
        size_t start = std::max(omitted[skip], off) - off;
        size_t end = std::min(omitted[skip] + duplicate_bytes, off + take) - off;
        if (start > cursor)
          std::memmove(buf.data() + dst, buf.data() + cursor, start - cursor);
        dst += start - cursor;
        cursor = end;
        if (omitted[skip] + duplicate_bytes > off + take)
          break;
        ++skip;
      }
      if (cursor < take && cursor != dst)
        std::memmove(buf.data() + dst, buf.data() + cursor, take - cursor);
      dst += take - cursor;
      if (dst > size - written)
        throw std::runtime_error("invalid resident span");
      if (dst)
        checked(cudaMemcpy(gpu + written, buf.data(), dst, cudaMemcpyHostToDevice));
      written += dst;
    }
    if (written != size)
      throw std::runtime_error("incomplete resident image");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }
  template <class T> const T* get(const std::string& name, std::vector<int64_t> shape) const {
    const char* type = std::is_same_v<T, BF>         ? "BF16"
                       : std::is_same_v<T, __half>   ? "F16"
                       : std::is_same_v<T, float>    ? "F32"
                       : std::is_same_v<T, uint32_t> ? "I32"
                       : std::is_same_v<T, int8_t>   ? "I8"
                                                     : "U8";
    std::string key = root + name;
    check(r, key, type, std::move(shape), sizeof(T));
    const auto& entry = r.info(key);
    if (entry.data_end > bytes || entry.data_begin % sizeof(T))
      throw std::runtime_error("out of range: " + key);
    if (gpu) {
      size_t off = resident_offset(entry.data_begin);
      if (off + entry.nbytes() > bytes - omitted.size() * duplicate_bytes)
        throw std::runtime_error("bad compacted offset: " + key);
      return reinterpret_cast<const T*>(gpu + off);
    }
    T* data = arena.alloc<T>(entry.nbytes() / sizeof(T));
    std::vector<char> block(std::min<size_t>(entry.nbytes(), 16u << 20));
    for (size_t pos = 0; pos < entry.nbytes(); pos += block.size()) {
      const auto take = std::min<size_t>(block.size(), entry.nbytes() - pos);
      r.read_raw_slice(key, pos, take, block.data());
      checked(cudaMemcpy(reinterpret_cast<char*>(data) + pos, block.data(), take, cudaMemcpyHostToDevice));
    }
    return data;
  }
  bool has(const std::string& name) const { return r.has(root + name); }
};

template <class T, class U>
__global__ void gemv(const T* w, const __half* sc, const float* x, U* y, int cols) {
  int r = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  float val = 0;
  size_t start = size_t(r) * cols;
#pragma unroll 8
  for (int j = lane; j < cols; j += 32)
    val = fmaf(float(w[start + j]), x[j], val);
  val = reduce(val);
  if (lane == 0)
    y[r] = U(sc ? val * float(sc[r]) : val);
}
// Store the four weights consumed successively by a warp lane in a
// single aligned word. The source shard stays unchanged on disk.
__global__ void pack_q8_lanes(int8_t* w) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int off = (i / 32) * 128 + i % 32;
  char4 p = make_char4(w[off], w[off + 32], w[off + 64], w[off + 96]);
  __syncwarp();
  reinterpret_cast<char4*>(w)[i] = p;
}
template <class U>
__global__ void word_gemv(const char4* w, const __half* sc, const float* x, U* y, int cols) {
  int r = blockIdx.x * warps + threadIdx.x / 32, lane = threadIdx.x % 32;
  float val = 0;
  auto* row = w + size_t(r) * (cols / 4);
#pragma unroll 4
  for (int j = lane; j < cols; j += 128) {
    auto p = row[(j / 128) * 32 + lane];
    val = fmaf(float(p.x), x[j], val);
    val = fmaf(float(p.y), x[j + 32], val);
    val = fmaf(float(p.z), x[j + 64], val);
    val = fmaf(float(p.w), x[j + 96], val);
  }
  val = reduce(val);
  if (!lane)
    y[r] = U(val * float(sc[r]));
}
struct Linear {
  const char4* words = nullptr;
  const int8_t* w = nullptr;
  const __half* sc = nullptr;
  const BF* bf = nullptr;
  int rows = 0, cols = 0;
  Linear() = default;
  Linear(const Shard& f, const std::string& key, int out, int in, bool project = true) : rows(out), cols(in) {
    if (rows % warps)
      throw std::runtime_error("unaligned projection " + key);
    if (f.has(key + ".q8_weight")) {
      w = f.get<int8_t>(key + ".q8_weight", {rows, cols});
      sc = f.get<__half>(key + ".q8_scale", {rows});
#ifdef K31_TENSOR
      if (project &&
          (rows * cols > hidden * experts || (f.partition >= 0 && rows * cols == hidden * experts))) {
        if (cols % 128 || rows % 8 || reinterpret_cast<uintptr_t>(w) % 4)
          throw std::runtime_error("unaligned Q8 word projection: " + key);
        pack_q8_lanes<<<rows * cols / (4 * threads), threads>>>(const_cast<int8_t*>(w));
        checked(cudaGetLastError());
        words = reinterpret_cast<const char4*>(w);
        w = nullptr;
      }
#else
      (void)project;
#endif
    } else
      bf = f.get<BF>(key + ".weight", {rows, cols});
  }
  template <class T> void operator()(const float* x, T* y) const {
    if (words)
      word_gemv<<<rows / warps, threads>>>(words, sc, x, y, cols);
    else if (w)
      gemv<<<rows / warps, threads>>>(w, sc, x, y, cols);
    else
      gemv<<<rows / warps, threads>>>(bf, nullptr, x, y, cols);
  }
};

__device__ float block_sum(float x) {
  __shared__ float work[warps];
  float s = reduce(x);
  if (threadIdx.x % 32 == 0)
    work[threadIdx.x / 32] = s;
  __syncthreads();
  float v = threadIdx.x < warps ? work[threadIdx.x] : 0.f;
  v = reduce(v);
  __syncthreads();
  if (threadIdx.x == 0)
    work[0] = v;
  __syncthreads();
  float result = work[0];
  __syncthreads();
  return result;
}
__global__ void rms(const float* x, const BF* weight, float* y, int n, float eps = epsilon) {
  float ss = 0;
  for (int i = threadIdx.x; i < n; i += threads)
    ss = fmaf(x[i], x[i], ss);
  float inv = rsqrtf(block_sum(ss) / n + eps);
  for (int i = threadIdx.x; i < n; i += threads)
    y[i] = x[i] * inv * float(weight[i]);
}
template <class T, class U> __global__ void convert(const T* x, U* y, int n) {
  int i = blockIdx.x * threads + threadIdx.x;
  if (i < n)
    y[i] = U(float(x[i]));
}
template <class T, class U> inline void cast(const T* x, U* y, int n) {
  convert<<<(n + threads - 1) / threads, threads>>>(x, y, n);
}

// Scratch is shared by all layers. No cudaMalloc inside a token walk.
struct Scratch {
  float *a, *b, *c, *d, *g, *tmp, *input, *out;
  BF *conv, *raw, *f, *beta, *gate, *att;
  Scratch(Arena& ar) {
    a = ar.alloc(65536);
    b = ar.alloc(65536);
    c = ar.alloc(65536);
    d = ar.alloc(65536);
    g = ar.alloc(wide);
    tmp = ar.alloc(65536);
    input = ar.alloc(hidden);
    out = ar.alloc(hidden);
    raw = ar.alloc<BF>(3 * wide);
    conv = ar.alloc<BF>(3 * wide);
    f = ar.alloc<BF>(wide);
    beta = ar.alloc<BF>(heads);
    gate = ar.alloc<BF>(wide);
    att = ar.alloc<BF>(wide);
  }
};
inline Vec read_back(const float* d, int n) {
  Vec out(n);
  checked(cudaMemcpy(out.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
  return out;
}
} // namespace
} // namespace mirage::k31

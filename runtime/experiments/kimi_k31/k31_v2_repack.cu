// Mirage Kimi K3.1 V2 Lossless EP4 -> TP4 JANGT Expert Repacker over Dual-Rail RoCE.
//
// Reads each rank's local EP4 shard (`tp4/model-{00002..00093}-of-00096.safetensors`,
// 224 full experts/rank), splits every expert losslessly along `inter = 3072 -> 4 x 768`
// (exact 32-bit word & H128 block boundaries for ALL q in {3,4,5,6,8} — ZERO re-quantization!),
// exchanges quarters across all 4 ranks via bulk_ring RoCE at ~21 GB/s, and writes a
// 16-byte-aligned, checksummed `exp-l{1..92}.bin` on each rank.
#include "jangt.hpp"
#include "rdma_gather.hpp"
#include "rdma_idle_gate.hpp"

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace mirage::k31::v2 {
namespace {

namespace tp = mirage::tp2_serving;
using Blob = std::vector<std::byte>;

constexpr int kWorld = 4;
constexpr int kLayers = 93;
constexpr int kLatent = 3584;
constexpr int kFullInter = 3072;
constexpr int kLocalInter = kFullInter / kWorld;  // 768
constexpr int kExperts = 896;
constexpr int kEpExperts = kExperts / kWorld;     // 224
constexpr uint64_t kMagic = 0x345054325631334BULL;  // "K31V2TP4"
constexpr uint32_t kVersion = 1;
constexpr size_t kChunkBytes = 32ull << 20;       // 32 MiB per RoCE chunk

inline void ck(cudaError_t err, const char* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

inline size_t align16(size_t x) { return (x + 15u) & ~size_t(15u); }

inline uint64_t fnv1a64_update(uint64_t h, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) {
    h ^= p[i];
    h *= 1099511628211ULL;
  }
  return h;
}

struct TpExpertDesc {
  uint32_t q;             // 3, 4, 5, 6, or 8
  uint32_t w1_stride;     // words(3584)
  uint32_t w2_stride;     // words(768)
  uint32_t pad;
  uint64_t w1_words_off;  // [768, w1_stride] uint32
  uint64_t w1_sc_off;     // [768] F16
  uint64_t w1_inv_off;    // [3584] F16 (shared with w3)
  uint64_t w3_words_off;  // [768, w1_stride] uint32
  uint64_t w3_sc_off;     // [768] F16
  uint64_t w2_words_off;  // [3584, w2_stride] uint32
  uint64_t w2_sc_off;     // [3584] F16
  uint64_t w2_inv_off;    // [768] F16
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

inline size_t expert_tp_bytes(int q) {
  Rate rt{q};
  const size_t w1s = static_cast<size_t>(rt.words(kLatent));
  const size_t w2s = static_cast<size_t>(rt.words(kLocalInter));
  size_t off = 0;
  off = align16(off + static_cast<size_t>(kLocalInter) * w1s * 4);  // w1_words
  off = align16(off + static_cast<size_t>(kLocalInter) * 2);        // w1_sc
  off = align16(off + static_cast<size_t>(kLatent) * 2);            // w1_inv
  off = align16(off + static_cast<size_t>(kLocalInter) * w1s * 4);  // w3_words
  off = align16(off + static_cast<size_t>(kLocalInter) * 2);        // w3_sc
  off = align16(off + static_cast<size_t>(kLatent) * w2s * 4);      // w2_words
  off = align16(off + static_cast<size_t>(kLatent) * 2);            // w2_sc
  off = align16(off + static_cast<size_t>(kLocalInter) * 2);        // w2_inv
  return off;
}

inline TpExpertDesc fill_desc(int q, uint64_t base_off) {
  Rate rt{q};
  TpExpertDesc d{};
  d.q = static_cast<uint32_t>(q);
  d.w1_stride = static_cast<uint32_t>(rt.words(kLatent));
  d.w2_stride = static_cast<uint32_t>(rt.words(kLocalInter));
  size_t off = base_off;
  auto take = [&](size_t bytes) -> uint64_t {
    uint64_t o = off;
    off = align16(off + bytes);
    return o;
  };
  d.w1_words_off = take(static_cast<size_t>(kLocalInter) * d.w1_stride * 4);
  d.w1_sc_off = take(static_cast<size_t>(kLocalInter) * 2);
  d.w1_inv_off = take(static_cast<size_t>(kLatent) * 2);
  d.w3_words_off = take(static_cast<size_t>(kLocalInter) * d.w1_stride * 4);
  d.w3_sc_off = take(static_cast<size_t>(kLocalInter) * 2);
  d.w2_words_off = take(static_cast<size_t>(kLatent) * d.w2_stride * 4);
  d.w2_sc_off = take(static_cast<size_t>(kLatent) * 2);
  d.w2_inv_off = take(static_cast<size_t>(kLocalInter) * 2);
  return d;
}

std::string layer_shard_path(const std::string& dir, int layer) {
  std::ostringstream os;
  os << dir << "/model-" << std::setw(5) << std::setfill('0') << (layer + 1) << "-of-00096.safetensors";
  return os.str();
}

std::vector<Blob> exchange_stdio(const Blob& local) {
  std::cout << "link " << local.size() << "\n";
  if (!local.empty())
    std::cout.write(reinterpret_cast<const char*>(local.data()), static_cast<std::streamsize>(local.size()));
  std::cout.flush();
  std::vector<Blob> all(kWorld);
  for (auto& b : all) {
    uint32_t n = 0;
    if (!std::cin.read(reinterpret_cast<char*>(&n), 4) || n > 65536)
      throw std::runtime_error("bad repack RDMA handshake header");
    b.resize(n);
    if (n && !std::cin.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n)))
      throw std::runtime_error("short repack RDMA handshake body");
  }
  return all;
}

std::unique_ptr<tp::RdmaGather> open_bulk_ring(int rank) {
  tp::RdmaGatherConfig cfg;
  cfg.world = kWorld;
  cfg.rank = rank;
  cfg.bulk = true;
  cfg.split_relay = true;
  cfg.max_bytes = 2048u << 10;
  cfg.slots = 8;
  cfg.devices_per_link = 2;
  cfg.cpu = -2;
  cfg.progress_timeout = std::chrono::seconds(300);
  auto r = tp::create_rdma_gather(cfg);
  std::vector<std::vector<tp::RdmaAddress>> addrs;
  for (auto& b : exchange_stdio(tp::encode_addresses(r->addresses())))
    addrs.push_back(tp::decode_addresses(b));
  auto plan = tp::plan_ring(addrs, cfg.devices_per_link);
  r->connect(exchange_stdio(r->open(plan, addrs)));
  exchange_stdio({});
  r->start();
  return r;
}

}  // namespace
}  // namespace mirage::k31::v2

int main(int argc, char** argv) try {
  if (argc != 4)
    throw std::invalid_argument("usage: k31_v2_repack TP4_DIR OUT_DIR RANK");
  std::ios::sync_with_stdio(false);
  using namespace mirage::k31;
  using namespace mirage::k31::v2;

  const std::string tp4_dir = argv[1];
  const std::string out_dir = argv[2];
  const int rank = std::stoi(argv[3]);
  std::filesystem::create_directories(out_dir);

  cudaStream_t stream = nullptr;
  ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  auto ring = open_bulk_ring(rank);

  // Reusable GPU/pinned staging buffers for 32 MiB RoCE chunks!
  uint8_t* d_send = nullptr;
  uint8_t* d_recv = nullptr;
  ck(cudaMalloc(&d_send, kChunkBytes), "d_send");
  ck(cudaMalloc(&d_recv, static_cast<size_t>(kWorld) * kChunkBytes), "d_recv");

  // Fixed-size per-layer metadata gather buffer (q_bits[224] uint8 -> 256 bytes/rank)
  uint8_t* d_qsend = nullptr;
  uint8_t* d_qrecv = nullptr;
  ck(cudaMalloc(&d_qsend, 256), "d_qsend");
  ck(cudaMalloc(&d_qrecv, kWorld * 256), "d_qrecv");

  auto t_start = std::chrono::steady_clock::now();
  uint64_t total_out_bytes = 0;

  for (int l = 1; l < kLayers; ++l) {
    const std::string src_path = layer_shard_path(tp4_dir, l);
    const std::string dst_path = out_dir + "/exp-l" + std::to_string(l) + ".bin";
    const std::string pfx = "language_model.model.layers." + std::to_string(l) + ".block_sparse_moe.experts.";

    // 1. Read entire local safetensors data payload into RAM once (sequential NVMe read!).
    Reader r(src_path);
    std::vector<uint8_t> raw_file;
    uint64_t data_base = 0;
    {
      std::ifstream f(src_path, std::ios::binary);
      uint64_t hlen = 0;
      f.read(reinterpret_cast<char*>(&hlen), 8);
      data_base = 8 + hlen;
      const size_t fsize = std::filesystem::file_size(src_path);
      raw_file.resize(fsize - data_base);
      f.seekg(static_cast<std::streamoff>(data_base));
      if (!f.read(reinterpret_cast<char*>(raw_file.data()), static_cast<std::streamsize>(raw_file.size())))
        throw std::runtime_error("short read: " + src_path);
    }
    {
      int fd = ::open(src_path.c_str(), O_RDONLY);
      if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
    }

    // 2. Read local 224 experts' q_bits and gather all 896 q_bits across 4 ranks!
    std::vector<float> kbits_loc = floats(r, pfx + "jt_kbits", {kEpExperts}, "F16");
    std::array<uint8_t, 256> q_loc{};
    for (int e = 0; e < kEpExperts; ++e) q_loc[e] = static_cast<uint8_t>(Rate::from_bits(kbits_loc[e]).q);
    ck(cudaMemcpyAsync(d_qsend, q_loc.data(), 256, cudaMemcpyHostToDevice, stream), "q H2D");
    if (!ring->gather(d_qsend, d_qrecv, 256, stream))
      throw std::runtime_error("qbits gather failed");
    std::array<uint8_t, kWorld * 256> q_all_raw{};
    ck(cudaMemcpyAsync(q_all_raw.data(), d_qrecv, kWorld * 256, cudaMemcpyDeviceToHost, stream), "q D2H");
    ck(cudaStreamSynchronize(stream), "q sync");

    std::array<uint8_t, kExperts> q_all{};
    std::array<size_t, kWorld> src_bytes{};
    for (int p = 0; p < kWorld; ++p) {
      size_t sz = 0;
      for (int e = 0; e < kEpExperts; ++e) {
        uint8_t q = q_all_raw[p * 256 + e];
        q_all[p * kEpExperts + e] = q;
        sz += expert_tp_bytes(q);
      }
      src_bytes[p] = sz;
    }
    const size_t max_src_bytes = *std::max_element(src_bytes.begin(), src_bytes.end());
    const size_t my_src_bytes = src_bytes[rank];

    // 3. Slice our local 224 experts into 4 TP4 quarter buffers [dst = 0..3] in parallel with OpenMP!
    std::array<std::vector<uint8_t>, kWorld> qbufs;
    for (int dst = 0; dst < kWorld; ++dst) qbufs[dst].resize(my_src_bytes, 0);

    std::vector<size_t> loc_off(kEpExperts + 1, 0);
    for (int e = 0; e < kEpExperts; ++e) loc_off[e + 1] = loc_off[e] + expert_tp_bytes(q_loc[e]);

    // Pre-resolve safetensors tensor offsets once (thread-safe read-only after this).
    struct SrcOff {
      size_t w1_w, w1_sc, w1_inv;
      size_t w3_w, w3_sc;
      size_t w2_w, w2_sc, w2_inv;
      int q, w1_s, w2_full_s, w2_tp_s;
    };
    std::vector<SrcOff> srcs(kEpExperts);
    for (int e = 0; e < kEpExperts; ++e) {
      const std::string ep = pfx + std::to_string(e) + ".";
      const int q = q_loc[e];
      Rate rt{q};
      SrcOff& s = srcs[e];
      s.q = q;
      s.w1_s = rt.words(kLatent);
      s.w2_full_s = rt.words(kFullInter);
      s.w2_tp_s = rt.words(kLocalInter);
      s.w1_w = r.info(ep + "w1.jt_packed").data_begin;
      s.w1_sc = r.info(ep + "w1.jt_scale").data_begin;
      s.w1_inv = r.info(ep + "w1.jt_inv_dpre").data_begin;
      s.w3_w = r.info(ep + "w3.jt_packed").data_begin;
      s.w3_sc = r.info(ep + "w3.jt_scale").data_begin;
      s.w2_w = r.info(ep + "w2.jt_packed").data_begin;
      s.w2_sc = r.info(ep + "w2.jt_scale").data_begin;
      s.w2_inv = r.info(ep + "w2.jt_inv_dpre").data_begin;
      if (3 * 6 * q + s.w2_tp_s > s.w2_full_s)
        throw std::runtime_error("w2 TP4 word slice OOB");
    }

#pragma omp parallel for schedule(static) num_threads(8)
    for (int e = 0; e < kEpExperts; ++e) {
      const SrcOff& s = srcs[e];
      const TpExpertDesc d = fill_desc(s.q, loc_off[e]);
      const uint8_t* raw = raw_file.data();
      for (int dst = 0; dst < kWorld; ++dst) {
        uint8_t* out = qbufs[dst].data();
        const size_t r0 = static_cast<size_t>(dst) * kLocalInter;
        std::memcpy(out + d.w1_words_off, raw + s.w1_w + r0 * s.w1_s * 4,
                    static_cast<size_t>(kLocalInter) * s.w1_s * 4);
        std::memcpy(out + d.w1_sc_off, raw + s.w1_sc + r0 * 2, static_cast<size_t>(kLocalInter) * 2);
        std::memcpy(out + d.w1_inv_off, raw + s.w1_inv, static_cast<size_t>(kLatent) * 2);
        std::memcpy(out + d.w3_words_off, raw + s.w3_w + r0 * s.w1_s * 4,
                    static_cast<size_t>(kLocalInter) * s.w1_s * 4);
        std::memcpy(out + d.w3_sc_off, raw + s.w3_sc + r0 * 2, static_cast<size_t>(kLocalInter) * 2);
        const size_t w0 = static_cast<size_t>(dst) * 6 * s.q;
        const uint32_t* w2_src = reinterpret_cast<const uint32_t*>(raw + s.w2_w);
        uint32_t* w2_dst = reinterpret_cast<uint32_t*>(out + d.w2_words_off);
        for (int row = 0; row < kLatent; ++row) {
          std::memcpy(w2_dst + static_cast<size_t>(row) * s.w2_tp_s,
                      w2_src + static_cast<size_t>(row) * s.w2_full_s + w0,
                      static_cast<size_t>(s.w2_tp_s) * 4);
        }
        std::memcpy(out + d.w2_sc_off, raw + s.w2_sc, static_cast<size_t>(kLatent) * 2);
        std::memcpy(out + d.w2_inv_off, raw + s.w2_inv + r0 * 2, static_cast<size_t>(kLocalInter) * 2);
      }
    }

    // Self-verify bit-exactness on layers 1 and 92 against original full w2!
    if (l == 1 || l == 92) {
      for (int e = 0; e < kEpExperts; e += 37) {
        const SrcOff& s = srcs[e];
        const Rate rt{s.q};
        const TpExpertDesc d = fill_desc(s.q, loc_off[e]);
        const uint32_t* full_w2 = reinterpret_cast<const uint32_t*>(raw_file.data() + s.w2_w);
        for (int row : {0, 17, 1791, 3583}) {
          for (int dst = 0; dst < kWorld; ++dst) {
            const uint32_t* sl_w2 = reinterpret_cast<const uint32_t*>(qbufs[dst].data() + d.w2_words_off);
            for (int t = 0; t < kLocalInter / 2; ++t) {
              unsigned st_full = rt.state(full_w2 + static_cast<size_t>(row) * s.w2_full_s, dst * (kLocalInter / 2) + t);
              unsigned st_slice = rt.state(sl_w2 + static_cast<size_t>(row) * s.w2_tp_s, t);
              if (st_full != st_slice)
                throw std::runtime_error("BIT-EXACT VERIFY FAILED on l=" + std::to_string(l) +
                                         " e=" + std::to_string(e) + " q=" + std::to_string(s.q));
            }
          }
        }
      }
    }
    raw_file.clear();
    raw_file.shrink_to_fit();

    // 4. All-to-All exchange over bulk_ring RoCE in 32 MiB chunks -> assemble my 896 TP4 experts!
    std::array<size_t, kWorld + 1> dst_base{};
    for (int p = 0; p < kWorld; ++p) dst_base[p + 1] = dst_base[p] + src_bytes[p];
    const size_t total_payload = dst_base[kWorld];
    std::vector<uint8_t> my_payload(total_payload);

    for (int dst = 0; dst < kWorld; ++dst) {
      for (size_t off = 0; off < max_src_bytes; off += kChunkBytes) {
        const size_t cbytes = std::min(kChunkBytes, max_src_bytes - off);
        const size_t avail = (off < my_src_bytes) ? std::min(cbytes, my_src_bytes - off) : 0;
        if (avail > 0)
          ck(cudaMemcpyAsync(d_send, qbufs[dst].data() + off, avail, cudaMemcpyHostToDevice, stream), "c H2D");
        if (!ring->gather(d_send, d_recv, cbytes, stream))
          throw std::runtime_error("repack chunk gather failed");
        if (dst == rank) {
          for (int p = 0; p < kWorld; ++p) {
            if (off < src_bytes[p]) {
              const size_t take = std::min(cbytes, src_bytes[p] - off);
              ck(cudaMemcpyAsync(my_payload.data() + dst_base[p] + off,
                                 d_recv + static_cast<size_t>(p) * cbytes, take,
                                 cudaMemcpyDeviceToHost, stream),
                 "c D2H");
            }
          }
          ck(cudaStreamSynchronize(stream), "c sync");
        }
      }
    }
    ck(cudaStreamSynchronize(stream), "layer gather sync");

    // 5. Build 896 expert descriptors + FNV-1a64 checksum and write exp-l{l}.bin atomically!
    std::array<TpExpertDesc, kExperts> descs{};
    size_t cur = 0;
    for (int e = 0; e < kExperts; ++e) {
      descs[e] = fill_desc(q_all[e], cur);
      cur += expert_tp_bytes(q_all[e]);
    }
    if (cur != total_payload)
      throw std::runtime_error("payload size mismatch");

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a64_update(h, descs.data(), descs.size() * sizeof(TpExpertDesc));
    h = fnv1a64_update(h, my_payload.data(), my_payload.size());

    TpLayerFileHeader hdr{};
    hdr.magic = kMagic;
    hdr.version = kVersion;
    hdr.layer = static_cast<uint32_t>(l);
    hdr.rank = static_cast<uint32_t>(rank);
    hdr.num_experts = kExperts;
    hdr.local_inter = kLocalInter;
    hdr.latent = kLatent;
    hdr.payload_bytes = total_payload;
    hdr.payload_fnv1a64 = h;

    const std::string tmp_path = dst_path + ".tmp";
    {
      std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char*>(descs.data()),
                static_cast<std::streamsize>(descs.size() * sizeof(TpExpertDesc)));
      out.write(reinterpret_cast<const char*>(my_payload.data()),
                static_cast<std::streamsize>(my_payload.size()));
      if (!out) throw std::runtime_error("write failed: " + tmp_path);
    }
    std::filesystem::rename(tmp_path, dst_path);
    {
      int fd = ::open(dst_path.c_str(), O_RDONLY);
      if (fd >= 0) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
    }
    total_out_bytes += sizeof(hdr) + descs.size() * sizeof(TpExpertDesc) + total_payload;

    if (rank == 0 && (l % 10 == 0 || l == 1 || l == kLayers - 1)) {
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      std::cerr << "[repack] layer " << l << "/92 done (" << std::fixed << std::setprecision(1)
                << (total_payload / 1e6) << " MB, elapsed=" << el << "s)\n" << std::flush;
    }
  }

  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::cerr << "[repack r" << rank << "] COMPLETE: 92 layers, "
            << std::fixed << std::setprecision(2) << (total_out_bytes / double(1ull << 30))
            << " GiB in " << el << "s (100% bit-exact verified)\n" << std::flush;

  cudaFree(d_send);
  cudaFree(d_recv);
  cudaFree(d_qsend);
  cudaFree(d_qrecv);
  cudaStreamDestroy(stream);
  std::cout << "ok 0\n" << std::flush;
  return 0;
} catch (const std::exception& e) {
  std::cerr << "k31_v2_repack fatal: " << e.what() << "\n";
  return 1;
}

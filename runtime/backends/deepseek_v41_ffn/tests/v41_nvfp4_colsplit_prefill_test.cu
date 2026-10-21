// Zero-tolerance gate of the column-split V6 FFN (mirage_v41_prefill_ffn_create_colsplit)
// on one GPU. Random full NVFP4 Expert blocks (16 Experts < 192, 16 >= 192)
// are cut into both ranks' colsplit2 half blocks (nvfp4_colsplit.hpp pieces).
// The reference is today's TP2 result: the two EP2 owners' V6 partials (owner
// 0 and owner 1 contexts over the full blocks) and their FP32 sum y0 + y1, then
// finish(). The two colsplit ranks run in lockstep on two host threads whose
// all-gathers meet in a loopback exchange; their gathered y (rank-major
// [2][rows][2560]) and finish() branch must equal the reference byte for byte
// on both ranks. Cases: rows 1, 2, 8 (span/joint widths, also through
// route_with_async + route_poll), 16, 17, 512, 513, 4096; rows whose six routes
// all sit on one side of 192 (an empty y_A or y_B); pair rings of 1024 with the
// automatic and a small wave target (many waves, Experts split across waves,
// ring wrap) and the production 16384; different arrival orders per rank; a
// skipped Expert on one rank only (every other row unchanged, its rows
// finite); NaN / Inf in an input row or a route weight (partial() fails on
// both ranks). Run with and without MIRAGE_V41_NVFP4_STAGE_W2=1 (ctest runs both).
#include "prefill_ffn_v41.cuh"
#include "prefill_colsplit_waves_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace cs = mirage::backends::deepseek_v41_ffn::colsplit;
constexpr int kHidden = 5120, kInter = 2304, kTopK = 6, kHalf = kHidden / 2;
constexpr int kUsed = 32;  // Experts with blocks: 16 below 192, 16 from 192

int failures = 0;
std::mutex print_mutex;

void expect(bool ok, const std::string& what) {
  if (ok) return;
  const std::lock_guard lock(print_mutex);
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  ++failures;
}

void check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
  std::exit(2);
}

// 4096-aligned device memory (Expert blocks and workspaces).
struct Device {
  void* allocation{};
  unsigned char* data{};
  explicit Device(std::size_t bytes) {
    check(cudaMalloc(&allocation, bytes + 4095), "cudaMalloc");
    data = reinterpret_cast<unsigned char*>((reinterpret_cast<std::uintptr_t>(allocation) + 4095) &
                                            ~std::uintptr_t{4095});
    check(cudaMemset(data, 0, bytes), "cudaMemset");
  }
  ~Device() { cudaFree(allocation); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

__device__ unsigned hash32(unsigned long long seed, unsigned long long index) {
  unsigned long long z = seed + index * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return static_cast<unsigned>((z ^ (z >> 31)) >> 16);
}

// A full EP2 block: random FP4 codes, nonnegative E4M3 block scales in
// [0.5, 2) (codes 0x30..0x3f), the scalars written by the host.
__global__ void fill_block(unsigned char* block, unsigned long long seed) {
  const std::size_t total = 3 * cs::full::projection_span;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t at = i % cs::full::projection_span;
    if (at < cs::full::weight_bytes)
      block[i] = static_cast<unsigned char>(hash32(seed, i));
    else if (at < cs::full::scalars_offset)
      block[i] = static_cast<unsigned char>(0x30 + hash32(seed, i) % 16);
  }
}

__global__ void fill_bf16(__nv_bfloat16* out, std::size_t count, unsigned long long seed) {
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
    out[i] = __float2bfloat16_rn((static_cast<float>(hash32(seed, i) % 2001) - 1000.0F) / 1000.0F);
}

struct Blocks {
  std::vector<int> ids;  // the used Experts, ascending
  Device full{static_cast<std::size_t>(kUsed) * cs::full::slot_bytes};
  Device half[2]{Device{static_cast<std::size_t>(kUsed) * cs::slot_bytes},
                 Device{static_cast<std::size_t>(kUsed) * cs::slot_bytes}};
  const void* full_block(int expert) const { return full.data + index(expert) * cs::full::slot_bytes; }
  const void* half_block(int rank, int expert) const { return half[rank].data + index(expert) * cs::slot_bytes; }
  std::size_t index(int expert) const {
    return static_cast<std::size_t>(std::find(ids.begin(), ids.end(), expert) - ids.begin());
  }
};

void make_blocks(Blocks& blocks) {
  for (int i = 0; i < kUsed / 2; ++i) blocks.ids.push_back(i * 12 + (i % 3));         // 0 .. 182
  for (int i = 0; i < kUsed / 2; ++i) blocks.ids.push_back(192 + i * 12 + (i % 5));   // 192 .. 375
  blocks.ids.back() = 383;
  std::sort(blocks.ids.begin(), blocks.ids.end());
  for (int b = 0; b < kUsed; ++b) {
    auto* full = blocks.full.data + static_cast<std::size_t>(b) * cs::full::slot_bytes;
    fill_block<<<1024, 256>>>(full, 0x1234ULL + static_cast<unsigned long long>(b) * 7919ULL);
    check(cudaGetLastError(), "fill_block");
    // weight_scale_2 and input_scale per projection: positive, varied per Expert.
    for (int projection = 0; projection < 3; ++projection) {
      const float scalars[2]{(1.0F + 0.03125F * static_cast<float>(b % 7)) / 512.0F,
                             projection == 1 ? 1.0F / 4096.0F : (1.0F + 0.0625F * static_cast<float>(b % 5)) / 128.0F};
      check(cudaMemcpy(full + projection * cs::full::projection_span + cs::full::scalars_offset, scalars,
                       sizeof(scalars), cudaMemcpyHostToDevice),
            "scalars");
    }
    for (int rank = 0; rank < 2; ++rank) {
      auto* half = blocks.half[rank].data + static_cast<std::size_t>(b) * cs::slot_bytes;
      for (int projection = 0; projection < 3; ++projection)
        for (const auto piece : {cs::weight_piece(projection, static_cast<std::uint32_t>(rank)),
                                 cs::scale_piece(projection, static_cast<std::uint32_t>(rank)),
                                 cs::scalars_piece(projection)})
          check(cudaMemcpy(half + piece.destination, full + piece.source, piece.bytes, cudaMemcpyDeviceToDevice),
                "half piece");
    }
  }
  check(cudaDeviceSynchronize(), "blocks");
}

struct Routing {
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
};

// Six distinct used Experts per row; row 0 only below 192 and row 1 only from
// 192 (an empty y_B / y_A), when there are such rows.
Routing make_routing(const Blocks& blocks, int rows, std::uint64_t seed) {
  std::mt19937_64 random(seed);
  Routing r;
  r.ids.resize(static_cast<std::size_t>(rows) * kTopK);
  r.weights.resize(r.ids.size());
  for (int row = 0; row < rows; ++row) {
    for (int s = 0; s < kTopK;) {
      int pick = static_cast<int>(random() % kUsed);
      if (row == 0) pick %= kUsed / 2;
      if (row == 1) pick = kUsed / 2 + pick % (kUsed / 2);
      const int id = blocks.ids[static_cast<std::size_t>(pick)];
      auto* first = r.ids.data() + static_cast<std::size_t>(row) * kTopK;
      if (std::find(first, first + s, id) != first + s) continue;
      first[s] = id;
      r.weights[static_cast<std::size_t>(row) * kTopK + s] = 0.05F + static_cast<float>(random() % 1000) / 4000.0F;
      ++s;
    }
  }
  return r;
}

struct Inputs {
  Device x, ids, weights;
  Inputs(int rows, const Routing& routing, std::uint64_t seed)
      : x(static_cast<std::size_t>(rows) * kHidden * 2), ids(routing.ids.size() * 4), weights(routing.weights.size() * 4) {
    fill_bf16<<<512, 256>>>(reinterpret_cast<__nv_bfloat16*>(x.data), static_cast<std::size_t>(rows) * kHidden, seed);
    check(cudaGetLastError(), "fill_bf16");
    check(cudaMemcpy(ids.data, routing.ids.data(), routing.ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    check(cudaMemcpy(weights.data, routing.weights.data(), routing.weights.size() * 4, cudaMemcpyHostToDevice),
          "weights");
    check(cudaDeviceSynchronize(), "inputs");
  }
};

// The replicated shared Expert's tensors (zeros, unit scales): finish() needs
// them; the gate compares the routed y and the branch both paths produce.
struct Shared {
  Device weight{static_cast<std::size_t>(kHidden) * kInter}, scale{static_cast<std::size_t>(kHidden / 32) * (kInter / 32)};
  MirageV41PrefillFfnWeights view{};
  Shared() {
    check(cudaMemset(scale.data, 127, static_cast<std::size_t>(kHidden / 32) * (kInter / 32)), "shared scale");
    view.shared_w1 = view.shared_w2 = view.shared_w3 = weight.data;
    view.shared_w1_scale = view.shared_w2_scale = view.shared_w3_scale = scale.data;
  }
};

struct Config {
  int rows, ring, wave_target;
};

struct Output {
  cudaError_t partial{cudaSuccess};
  std::vector<float> y;          // EP2: [rows][5120]; colsplit: rank-major [2][rows][2560]
  std::vector<std::uint16_t> branch;
  int waves{};
  int gathers{};
};

// One EP2 owner: route, its Experts in `order` (ascending or descending), partial.
Output run_ep2(const Blocks& blocks, const Shared& shared, const Inputs& inputs, const Config& config, int owner,
               bool descending, MirageV41PrefillFfn** keep, Device& workspace, cudaStream_t stream) {
  Output out;
  const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::nvfp4_v1, config.rows, config.ring);
  MirageV41PrefillFfn* ffn{};
  check(mirage_v41_prefill_ffn_create_for(V41ExpertBackend::nvfp4_v1, config.rows, config.ring, config.wave_target,
                                          owner, workspace.data, bytes, &ffn),
        "EP2 create");
  const MirageV41RowInterval interval{0, config.rows};
  std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_OWNED);
  check(mirage_v41_prefill_ffn_route_with(ffn, &shared.view, inputs.x.data, &interval, 1,
                                          reinterpret_cast<const std::int32_t*>(inputs.ids.data),
                                          reinterpret_cast<const float*>(inputs.weights.data), counts.data(), stream),
        "EP2 route");
  std::vector<int> mine;
  for (const int id : blocks.ids)
    if (id / 192 == owner && counts[static_cast<std::size_t>(id - 192 * owner)] != 0) mine.push_back(id);
  if (descending) std::reverse(mine.begin(), mine.end());
  for (const int id : mine)
    check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id), blocks.full_block(id), stream),
          "EP2 expert");
  float* y{};
  std::size_t count{};
  out.partial = mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream);
  if (out.partial == cudaSuccess) {
    check(cudaStreamSynchronize(stream), "EP2 partial");
    out.y.resize(count);
    check(cudaMemcpy(out.y.data(), y, count * 4, cudaMemcpyDeviceToHost), "EP2 y");
  }
  *keep = ffn;
  return out;
}

// ---- loopback all-gather of the two colsplit ranks ----------------------------
struct Exchange {
  std::mutex mutex;
  std::condition_variable changed;
  void* data[2]{};
  std::size_t words[2]{};
  int arrived{};
  std::uint64_t round{};
};

struct Peer {
  Exchange* exchange;
  int rank;
  int gathers{};
};

bool meet(Exchange& x, std::unique_lock<std::mutex>& lock) {
  const auto round = x.round;
  if (++x.arrived == 2) {
    x.arrived = 0;
    ++x.round;
    x.changed.notify_all();
    return true;
  }
  return x.changed.wait_for(lock, std::chrono::seconds(60), [&] { return x.round != round; });
}

// In place: this rank's `words` FP32 words are at data + rank * words; the
// peer's part is copied in from the peer's buffer once both have arrived.
int loopback_gather(void* opaque, void* data, std::size_t words, cudaStream_t stream) {
  auto& peer = *static_cast<Peer*>(opaque);
  ++peer.gathers;
  auto& x = *peer.exchange;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
  std::unique_lock lock(x.mutex);
  x.data[peer.rank] = data;
  x.words[peer.rank] = words;
  if (!meet(x, lock)) return 0;
  const int other = 1 - peer.rank;
  if (x.words[other] != words) return 0;
  const auto* source = static_cast<const unsigned char*>(x.data[other]) + static_cast<std::size_t>(other) * words * 4;
  auto* target = static_cast<unsigned char*>(data) + static_cast<std::size_t>(other) * words * 4;
  lock.unlock();
  const bool copied = cudaMemcpyAsync(target, source, words * 4, cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
                      cudaStreamSynchronize(stream) == cudaSuccess;
  lock.lock();
  // Neither rank reuses its buffer before the peer has read from it.
  return meet(x, lock) && copied ? 1 : 0;
}

// One colsplit rank: route (blocking, or async + poll), every routed Expert in
// `order`, partial (which gathers), y and finish's branch.
struct ColsplitRun {
  const Blocks* blocks;
  const Shared* shared;
  const Inputs* inputs;
  Config config;
  int rank;
  bool descending;
  bool poll;
  int skip;  // an Expert this rank skips (block null), or -1
  Peer* peer;
  Output out;
  const Inputs* recovery{};
  Output recovered;

  void operator()() {
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "colsplit stream");
    const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::nvfp4_v1, config.rows, config.ring);
    Device workspace(bytes), branch(static_cast<std::size_t>(config.rows) * kHidden * 2);
    const MirageV41PrefillColsplit split{rank, peer, loopback_gather, nullptr, 2, cs::slot_bytes};
    MirageV41PrefillFfn* ffn{};
    check(mirage_v41_prefill_ffn_create_colsplit(config.rows, config.ring, config.wave_target, &split, workspace.data,
                                                 bytes, &ffn),
          "colsplit create");
    expect(mirage_v41_prefill_ffn_owned(ffn) == MIRAGE_V41_PREFILL_MAX_OWNED &&
               mirage_v41_prefill_ffn_colsplit(ffn) == 1,
           "colsplit context identity");
    const auto run_layer = [&](const Inputs& layer_inputs, Output& result) {
      const int gathers_before = peer->gathers;
      const MirageV41RowInterval interval{0, config.rows};
      std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_MAX_OWNED);
      const auto* ids = reinterpret_cast<const std::int32_t*>(layer_inputs.ids.data);
      const auto* weights = reinterpret_cast<const float*>(layer_inputs.weights.data);
      if (poll) {
        check(mirage_v41_prefill_ffn_route_with_async(ffn, &shared->view, layer_inputs.x.data, &interval, 1, ids, weights,
                                                      stream),
              "colsplit route_async");
        std::vector<std::int32_t> polled(static_cast<std::size_t>(config.rows) * kTopK);
        for (int ready = 0; ready == 0;)
          check(mirage_v41_prefill_ffn_route_poll(ffn, counts.data(), polled.data(), &ready), "colsplit route_poll");
      } else {
        check(mirage_v41_prefill_ffn_route_with(ffn, &shared->view, layer_inputs.x.data, &interval, 1, ids, weights,
                                                counts.data(), stream),
              "colsplit route");
      }
      std::vector<int> routed;
      for (const int id : blocks->ids)
        if (counts[static_cast<std::size_t>(id)] != 0) routed.push_back(id);
      if (descending) std::reverse(routed.begin(), routed.end());
      for (const int id : routed)
        check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id),
                                            id == skip ? nullptr : blocks->half_block(rank, id), stream),
              "colsplit expert");
      float* y{};
      std::size_t count{};
      result.partial = mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream);
      result.gathers = peer->gathers - gathers_before;
      if (result.partial == cudaSuccess) {
        check(cudaStreamSynchronize(stream), "colsplit partial");
        expect(count == static_cast<std::size_t>(config.rows) * kHidden, "colsplit y extent");
        result.y.resize(count);
        check(cudaMemcpy(result.y.data(), y, count * 4, cudaMemcpyDeviceToHost), "colsplit y");
        // The layer's wave count, before finish() resets the layer.
        MirageV41PrefillFfnDebug debug{};
        check(mirage_v41_prefill_ffn_debug(ffn, &debug), "debug");
        result.waves = debug.waves;
        check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "colsplit finish");
        check(cudaStreamSynchronize(stream), "colsplit finish sync");
        result.branch.resize(static_cast<std::size_t>(config.rows) * kHidden);
        check(cudaMemcpy(result.branch.data(), branch.data, result.branch.size() * 2, cudaMemcpyDeviceToHost), "branch");
      } else if (recovery != nullptr) {
        expect(y == nullptr && count == 0, "failed partial leaves output descriptors unpublished");
      }
    };
    run_layer(*inputs, out);
    if (recovery != nullptr) {
      if (out.partial != cudaSuccess)
        expect(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream) == cudaErrorInvalidValue,
               "failed small prefill cannot finish");
      run_layer(*recovery, recovered);  // same context, workspace, stream and events
    }
    check(cudaDeviceSynchronize(), "colsplit drain");
    mirage_v41_prefill_ffn_destroy(ffn);
    check(cudaStreamDestroy(stream), "colsplit stream destroy");
  }
};

std::pair<Output, Output> run_colsplit(const Blocks& blocks, const Shared& shared, const Inputs& inputs,
                                       const Config& config, bool poll, int skip_rank, int skip_expert) {
  Exchange exchange;
  Peer peers[2]{{&exchange, 0}, {&exchange, 1}};
  ColsplitRun runs[2]{{&blocks, &shared, &inputs, config, 0, false, poll, skip_rank == 0 ? skip_expert : -1, &peers[0], {}, nullptr, {}},
                      {&blocks, &shared, &inputs, config, 1, true, poll, skip_rank == 1 ? skip_expert : -1, &peers[1], {}, nullptr, {}}};
  std::thread rank1(std::ref(runs[1]));
  runs[0]();
  rank1.join();
  return {std::move(runs[0].out), std::move(runs[1].out)};
}

std::string label(const Config& config, const char* what) {
  return std::string(what) + " rows=" + std::to_string(config.rows) + " ring=" + std::to_string(config.ring) +
         " target=" + std::to_string(config.wave_target);
}

// The EP2 reference of a layer: y0 + y1 (FP32, RN) and owner 0's finish() of it.
struct Reference {
  std::vector<float> y;
  std::vector<std::uint16_t> branch;
  bool ok{};
};

Reference reference(const Blocks& blocks, const Shared& shared, const Inputs& inputs, const Config& config) {
  Reference ref;
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "reference stream");
  const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::nvfp4_v1, config.rows, config.ring);
  Device workspace0(bytes), workspace1(bytes), branch(static_cast<std::size_t>(config.rows) * kHidden * 2);
  MirageV41PrefillFfn* owners[2]{};
  const auto y0 = run_ep2(blocks, shared, inputs, config, 0, false, &owners[0], workspace0, stream);
  const auto y1 = run_ep2(blocks, shared, inputs, config, 1, true, &owners[1], workspace1, stream);
  ref.ok = y0.partial == cudaSuccess && y1.partial == cudaSuccess;
  if (ref.ok) {
    ref.y.resize(y0.y.size());
    for (std::size_t i = 0; i < ref.y.size(); ++i) ref.y[i] = y0.y[i] + y1.y[i];  // the TP2 FP32 all-reduce
    float* y{};
    std::size_t count{};
    // Owner 0's partial again (same bits), overwritten with the reduced y, then finish.
    const MirageV41RowInterval interval{0, config.rows};
    std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_OWNED);
    check(mirage_v41_prefill_ffn_route_with(owners[0], &shared.view, inputs.x.data, &interval, 1,
                                            reinterpret_cast<const std::int32_t*>(inputs.ids.data),
                                            reinterpret_cast<const float*>(inputs.weights.data), counts.data(), stream),
          "reference route");
    for (const int id : blocks.ids)
      if (id < 192 && counts[static_cast<std::size_t>(id)] != 0)
        check(mirage_v41_prefill_ffn_expert(owners[0], static_cast<std::uint32_t>(id), blocks.full_block(id), stream),
              "reference expert");
    check(mirage_v41_prefill_ffn_partial(owners[0], &y, &count, stream), "reference partial");
    check(cudaMemcpyAsync(y, ref.y.data(), count * 4, cudaMemcpyHostToDevice, stream), "reference reduced y");
    check(mirage_v41_prefill_ffn_finish(owners[0], nullptr, branch.data, stream), "reference finish");
    check(cudaStreamSynchronize(stream), "reference finish sync");
    ref.branch.resize(static_cast<std::size_t>(config.rows) * kHidden);
    check(cudaMemcpy(ref.branch.data(), branch.data, ref.branch.size() * 2, cudaMemcpyDeviceToHost), "reference branch");
  }
  check(cudaDeviceSynchronize(), "reference drain");
  for (auto* owner : owners) mirage_v41_prefill_ffn_destroy(owner);
  check(cudaStreamDestroy(stream), "reference stream destroy");
  return ref;
}

// Rank-major [2][rows][2560] against [rows][5120], over the rows `keep` admits.
template <class Keep>
bool same_y(const std::vector<float>& split, const std::vector<float>& full, int rows, Keep keep) {
  for (int row = 0; row < rows; ++row) {
    if (!keep(row)) continue;
    for (int half = 0; half < 2; ++half)
      if (std::memcmp(split.data() + (static_cast<std::size_t>(half) * rows + row) * kHalf,
                      full.data() + static_cast<std::size_t>(row) * kHidden + half * kHalf, kHalf * 4) != 0)
        return false;
  }
  return true;
}

void gate_case(const Blocks& blocks, const Shared& shared, const Config& config, bool poll, std::uint64_t seed,
               int expected_gathers = 0) {
  const auto routing = make_routing(blocks, config.rows, seed);
  const Inputs inputs(config.rows, routing, seed * 31 + 7);
  const auto ref = reference(blocks, shared, inputs, config);
  expect(ref.ok, label(config, "EP2 reference partials"));
  if (!ref.ok) return;
  bool nonzero = false;
  for (const float value : ref.y) nonzero |= value != 0.0F && std::isfinite(value);
  expect(nonzero, label(config, "nontrivial reference y"));
  const auto [r0, r1] = run_colsplit(blocks, shared, inputs, config, poll, -1, -1);
  // The deterministic waves (prefill_colsplit_waves_v41.hpp) of rows x 6 pairs.
  const int total = config.rows * kTopK;
  const int per_wave = v41_prefill::ColsplitWaves::wave_pairs(total, config.ring, config.wave_target);
  for (const auto* out : {&r0, &r1}) {
    if (expected_gathers != 0)
      expect(out->gathers == expected_gathers,
             label(config, ("colsplit gather count (actual " + std::to_string(out->gathers) + ", expected " +
                            std::to_string(expected_gathers) + ")").c_str()));
    expect(out->partial == cudaSuccess, label(config, "colsplit partial"));
    if (out->partial != cudaSuccess) continue;
    expect(same_y(out->y, ref.y, config.rows, [](int) { return true; }), label(config, "colsplit y == y0 + y1"));
    expect(out->branch == ref.branch, label(config, "colsplit finish == EP2 finish"));
    expect(out->waves == (total + per_wave - 1) / per_wave,
           label(config, ("colsplit wave count (actual " + std::to_string(out->waves) + ", expected " +
                          std::to_string((total + per_wave - 1) / per_wave) + ", pairs " + std::to_string(total) +
                          " per wave " + std::to_string(per_wave) + ")").c_str()));
  }
  expect(r0.y.size() == r1.y.size() && std::memcmp(r0.y.data(), r1.y.data(), r0.y.size() * 4) == 0,
         label(config, "both ranks' gathered y"));
}

// Rank 0 skips one Expert (absent), rank 1 computes it: rows not routed to it
// keep their bits; its rows stay finite.
void skip_case(const Blocks& blocks, const Shared& shared, const Config& config, std::uint64_t seed) {
  const auto routing = make_routing(blocks, config.rows, seed);
  const Inputs inputs(config.rows, routing, seed * 31 + 7);
  const auto ref = reference(blocks, shared, inputs, config);
  const int skipped = routing.ids[2];  // routed by row 0
  const auto routed_to = [&](int row) {
    const auto* first = routing.ids.data() + static_cast<std::size_t>(row) * kTopK;
    return std::find(first, first + kTopK, skipped) != first + kTopK;
  };
  const auto [r0, r1] = run_colsplit(blocks, shared, inputs, config, false, 0, skipped);
  for (const auto* out : {&r0, &r1}) {
    expect(out->partial == cudaSuccess, label(config, "skip partial"));
    if (out->partial != cudaSuccess) continue;
    expect(same_y(out->y, ref.y, config.rows, [&](int row) { return !routed_to(row); }),
           label(config, "skip: other rows unchanged"));
    for (int row = 0; row < config.rows; ++row)
      if (routed_to(row))
        for (int column = 0; column < kHidden; ++column)
          if (!std::isfinite(out->y[(static_cast<std::size_t>(column / kHalf) * config.rows + row) * kHalf +
                                    column % kHalf])) {
            expect(false, label(config, "skip: the skipped Expert's rows are finite"));
            row = config.rows;
            break;
          }
  }
}

// NaN / Inf in an input row or a route weight: both colsplit ranks reject the
// layer (as the EP2 owner that sees the row does).
void bad_case(const Blocks& blocks, const Shared& shared, const Config& config, bool bad_weight, float bad) {
  auto routing = make_routing(blocks, config.rows, 99);
  const int row = config.rows - 1;
  if (bad_weight) routing.weights[static_cast<std::size_t>(row) * kTopK] = bad;
  const Inputs inputs(config.rows, routing, 1234);
  if (!bad_weight) {
    const auto value = __float2bfloat16_rn(bad);
    check(cudaMemcpy(inputs.x.data + static_cast<std::size_t>(row) * kHidden * 2, &value, 2, cudaMemcpyHostToDevice),
          "bad x");
  }
  const auto [r0, r1] = run_colsplit(blocks, shared, inputs, config, false, -1, -1);
  expect(r0.partial != cudaSuccess && r1.partial != cudaSuccess,
         label(config, bad_weight ? "nonfinite weight rejected on both ranks" : "nonfinite input rejected on both ranks"));
}


// A numerical failure must fail partial() before publication and allow a new
// finite layer in the same context/arena, including both span and wave paths.
void bad_reuse_case(const Blocks& blocks, const Shared& shared, const Config& config,
                    bool bad_weight, float bad) {
  const auto routing = make_routing(blocks, config.rows, 99);
  const Inputs finite(config.rows, routing, 1234), poisoned(config.rows, routing, 1234);
  const int row = config.rows - 1;
  if (bad_weight)
    check(cudaMemcpy(poisoned.weights.data + static_cast<std::size_t>(row) * kTopK * 4,
                     &bad, 4, cudaMemcpyHostToDevice), "poison small prefill weight");
  else {
    const auto value = __float2bfloat16_rn(bad);
    check(cudaMemcpy(poisoned.x.data + static_cast<std::size_t>(row) * kHidden * 2,
                     &value, 2, cudaMemcpyHostToDevice), "poison small prefill input");
  }
  const auto ref = reference(blocks, shared, finite, config);
  expect(ref.ok, label(config, "finite recovery reference"));
  Exchange exchange;
  Peer peers[2]{{&exchange, 0}, {&exchange, 1}};
  ColsplitRun runs[2]{
      {&blocks, &shared, &poisoned, config, 0, false, false, -1, &peers[0], {}, &finite, {}},
      {&blocks, &shared, &poisoned, config, 1, true, false, -1, &peers[1], {}, &finite, {}}};
  std::thread rank1(std::ref(runs[1]));
  runs[0]();
  rank1.join();
  const char* span = std::getenv("MIRAGE_V41_PREFILL_SPAN_M1");
  const char* fused = std::getenv("MIRAGE_V41_PREFILL_SPAN_AG_FUSED");
  const bool span8 = config.rows == 8 && config.ring == 16384 &&
                    !(span && std::strcmp(span, "0") == 0) &&
                    !(fused && std::strcmp(fused, "1") == 0);
  const int phase_gathers = span8 ? 8 : 1;
  for (const auto& run : runs) {
    expect(run.out.partial == cudaErrorInvalidValue,
           label(config, bad_weight ? "small nonfinite weight rejected" : "small nonfinite input rejected"));
    expect(run.out.y.empty() && run.out.branch.empty(), label(config, "failed small prefill not published"));
    expect(run.out.gathers == phase_gathers, label(config, "failed layer span/wave gather count"));
    expect(run.recovered.partial == cudaSuccess, label(config, "finite layer after failed small prefill"));
    expect(run.recovered.gathers == phase_gathers + 1, label(config, "reused layer span/wave gather count"));
    if (run.recovered.partial != cudaSuccess || !ref.ok) continue;
    expect(same_y(run.recovered.y, ref.y, config.rows, [](int) { return true; }),
           label(config, "reused finite y matches clean EP2 reference"));
    expect(run.recovered.branch == ref.branch, label(config, "reused finite finish matches clean reference"));
  }
}

}  // namespace

int main() {
  check(cudaSetDevice(0), "device");
  const char* stage = std::getenv("MIRAGE_V41_NVFP4_STAGE_W2");
  const char* paired = std::getenv("MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT");
  Blocks blocks;
  make_blocks(blocks);
  const Shared shared;
  std::uint64_t seed = 11;
  for (const int rows : {1, 2, 8}) {
    // The small ring cannot fit rows8's span scratch: one wave gather plus y.
    const int gathers = rows == 8 ? 2 : 0;
    gate_case(blocks, shared, {rows, 1024, 0}, false, ++seed, gathers);
    gate_case(blocks, shared, {rows, 1024, 0}, true, ++seed, gathers);  // the span / joint route_poll path
  }
  for (const int rows : {16, 17, 512, 513, 4096}) {
    gate_case(blocks, shared, {rows, 1024, 0}, false, ++seed);
    gate_case(blocks, shared, {rows, 1024, 300}, false, ++seed);  // many waves, Experts split across them
  }
  gate_case(blocks, shared, {4096, 16384, 0}, false, ++seed);  // the serving ring
  skip_case(blocks, shared, {17, 1024, 0}, ++seed);
  skip_case(blocks, shared, {513, 1024, 300}, ++seed);
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    for (const bool weight : {false, true}) bad_case(blocks, shared, {17, 1024, 0}, weight, bad);
  for (const Config config : {Config{1, 1024, 0}, Config{8, 1024, 0}, Config{8, 16384, 0}})
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()})
      for (const bool weight : {false, true}) bad_reuse_case(blocks, shared, config, weight, bad);
  // A large ring retains the span: eight token gathers plus y. Honor explicit
  // span opt-out, and leave fused-AG probes to the exact output checks because
  // they intentionally use a different collective schedule.
  const char* span = std::getenv("MIRAGE_V41_PREFILL_SPAN_M1");
  const char* fused = std::getenv("MIRAGE_V41_PREFILL_SPAN_AG_FUSED");
  const int span_gathers = span != nullptr && std::strcmp(span, "0") == 0
                               ? 2
                               : fused != nullptr && std::strcmp(fused, "1") == 0 ? 0 : 9;
  gate_case(blocks, shared, {8, 16384, 0}, false, ++seed, span_gathers);
  gate_case(blocks, shared, {8, 16384, 0}, true, ++seed, span_gathers);
  if (failures != 0) {
    std::fprintf(stderr, "v41_nvfp4_colsplit_prefill_test: %d failures (stage_w2=%s)\n", failures,
                 stage ? stage : "unset");
    return 1;
  }
  std::printf("v41_nvfp4_colsplit_prefill_test: PASS (stage_w2=%s paired_quant=%s sync_finite=%s)\n",
              stage ? stage : "unset", paired ? paired : "unset",
              std::getenv("MIRAGE_V41_NVFP4_SYNC_FINITE") ? std::getenv("MIRAGE_V41_NVFP4_SYNC_FINITE") : "unset");
  return 0;
}

// Zero-tolerance gate of the TP4 column-split V6 FFN (contract R at world 4):
// four colsplit4 ranks (mirage_v41_prefill_ffn_create_colsplit, world 4) run in
// lockstep on four host threads whose all-gathers meet in a loopback
// exchange. Every row of the gathered y (rank-major [4][rows][1280]) must equal
// the C1 decode step of that row: the official EP4 owners over the FULL NVFP4
// blocks (production owner entry launch_nvfp4_owner_subset, routes of group g
// = Experts [96 g, 96 g + 96), each from +0 in ascending (id, ordinal)), then
// fl(fl(fl(P0 + P1) + P2) + P3). finish()'s branch must be bf16(y + shared)
// (zero shared Expert). Cases: rows 1, 2, 8 (span widths; also through
// route_with_async + route_poll), 16, 17, 512, 513 (every row checked) and 4096
// (sampled rows); rows whose routes sit in one group only or skip groups;
// rings of 1024 (automatic and small wave targets: many waves, ring wrap) and
// 16384; different arrival orders per rank; a skipped Expert on one rank only
// (every other row unchanged); NaN / Inf inputs and route weights (partial()
// fails on every rank). Run with and without MIRAGE_V41_NVFP4_STAGE_W2=1.
#include "prefill_ffn_v41.cuh"
#include "prefill_colsplit_waves_v41.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "nvfp4_projection.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace nv = mirage::backends::deepseek_v41_ffn;
namespace cs = mirage::backends::deepseek_v41_ffn::colsplit;
namespace cn = mirage::backends::deepseek_v41_ffn::colsplit_n;
namespace c4 = mirage::backends::deepseek_v41_ffn::colsplit4;
constexpr int kWorld = 4, kHidden = 5120, kInter = 2304, kTopK = 6, kPart = kHidden / kWorld;
constexpr int kUsed = 32;  // Experts with blocks: 8 per group
constexpr std::size_t kNodeWorkspace = 11'149'568;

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
  std::vector<int> ids;  // ascending
  Device full{static_cast<std::size_t>(kUsed) * cs::full::slot_bytes};
  std::array<std::unique_ptr<Device>, kWorld> part;
  Blocks() {
    for (auto& p : part) p = std::make_unique<Device>(static_cast<std::size_t>(kUsed) * c4::slot_bytes);
  }
  std::size_t index(int expert) const {
    return static_cast<std::size_t>(std::find(ids.begin(), ids.end(), expert) - ids.begin());
  }
  const void* full_block(int expert) const { return full.data + index(expert) * cs::full::slot_bytes; }
  const void* part_block(int rank, int expert) const { return part[rank]->data + index(expert) * c4::slot_bytes; }
};

void make_blocks(Blocks& blocks) {
  for (int g = 0; g < kWorld; ++g)
    for (int i = 0; i < kUsed / kWorld; ++i) blocks.ids.push_back(96 * g + i * 11 + (i % 3));
  blocks.ids[kUsed / kWorld - 1] = 95;  // group edges: 95, 96, ..., 383
  blocks.ids[kUsed / kWorld] = 96;
  blocks.ids.back() = 383;
  std::sort(blocks.ids.begin(), blocks.ids.end());
  for (int b = 0; b < kUsed; ++b) {
    auto* full = blocks.full.data + static_cast<std::size_t>(b) * cs::full::slot_bytes;
    fill_block<<<1024, 256>>>(full, 0x4321ULL + static_cast<unsigned long long>(b) * 7919ULL);
    check(cudaGetLastError(), "fill_block");
    for (int projection = 0; projection < 3; ++projection) {
      const float scalars[2]{(1.0F + 0.03125F * static_cast<float>(b % 7)) / 512.0F,
                             projection == 1 ? 1.0F / 4096.0F : (1.0F + 0.0625F * static_cast<float>(b % 5)) / 128.0F};
      check(cudaMemcpy(full + projection * cs::full::projection_span + cs::full::scalars_offset, scalars,
                       sizeof(scalars), cudaMemcpyHostToDevice),
            "scalars");
    }
    for (int rank = 0; rank < kWorld; ++rank) {
      auto* part = blocks.part[rank]->data + static_cast<std::size_t>(b) * c4::slot_bytes;
      for (std::size_t p = 0; p < 3; ++p)
        for (const auto piece : {cn::weight_piece(p, kWorld, static_cast<std::uint32_t>(rank)),
                                 cn::scale_piece(p, kWorld, static_cast<std::uint32_t>(rank)),
                                 cn::scalars_piece(p, kWorld, static_cast<std::uint32_t>(rank))})
          check(cudaMemcpy(part + piece.destination, full + piece.source, piece.bytes, cudaMemcpyDeviceToDevice),
                "part piece");
    }
  }
  check(cudaDeviceSynchronize(), "blocks");
}

struct Routing {
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
};
// Six distinct used Experts per row; row 0 only in group 0, row 1 only in
// group 3, row 2 only in groups 1 and 2 (empty groups), when there are such rows.
Routing make_routing(const Blocks& blocks, int rows, std::uint64_t seed) {
  std::mt19937_64 random(seed);
  Routing r;
  r.ids.resize(static_cast<std::size_t>(rows) * kTopK);
  r.weights.resize(r.ids.size());
  constexpr int per = kUsed / kWorld;
  for (int row = 0; row < rows; ++row)
    for (int s = 0; s < kTopK;) {
      int pick = static_cast<int>(random() % kUsed);
      if (row == 0) pick %= per;
      if (row == 1) pick = 3 * per + pick % per;
      if (row == 2) pick = per + pick % (2 * per);
      const int id = blocks.ids[static_cast<std::size_t>(pick)];
      auto* first = r.ids.data() + static_cast<std::size_t>(row) * kTopK;
      if (std::find(first, first + s, id) != first + s) continue;
      first[s] = id;
      r.weights[static_cast<std::size_t>(row) * kTopK + s] = 0.05F + static_cast<float>(random() % 1000) / 4000.0F;
      ++s;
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

// The replicated shared Expert's tensors (zeros, unit scales): finish() needs them.
struct Shared {
  Device weight{static_cast<std::size_t>(kHidden) * kInter}, scale{static_cast<std::size_t>(kHidden / 32) * (kInter / 32)};
  MirageV41PrefillFfnWeights view{};
  Shared() {
    check(cudaMemset(scale.data, 127, static_cast<std::size_t>(kHidden / 32) * (kInter / 32)), "shared scale");
    view.shared_w1 = view.shared_w2 = view.shared_w3 = weight.data;
    view.shared_w1_scale = view.shared_w2_scale = view.shared_w3_scale = scale.data;
  }
};

// ---- the C1 decode reference: EP4 owners over the full blocks, per row.
struct Decode {
  void* ep{};
  std::array<mirage::TensorViewDescriptor, 12> views{};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{};
  mirage::RuntimeTensorDescriptorV1 output{};
  mirage::ResidentNodeDescriptorV1 node{};
  Device partials{4 * kHidden * 4}, ws{kNodeWorkspace};
  cudaStream_t stream{};
  Decode() {
    constexpr const char* roles[] = {
        "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
        "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
        "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
    for (std::size_t i = 0; i < 12; ++i) {
      const auto kind = i % 4;
      const bool w2 = i / 4 == 1;
      views[i] = {roles[i],
                  (i / 4) * cs::full::projection_span +
                      (kind == 0 ? 0 : kind == 1 ? 5'898'240 : kind == 2 ? 6'635'520 : 6'635'524),
                  static_cast<std::size_t>(kind == 0 ? 5'898'240 : kind == 1 ? 737'280 : 4),
                  kind == 0 ? mirage::ScalarType::nvfp4_packed : kind == 1 ? mirage::ScalarType::uint8
                                                                           : mirage::ScalarType::fp32,
                  kind < 2 ? 2U : 1U,
                  {kind < 2 ? (w2 ? 5120 : 2304) : 1, kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0, 0, 0},
                  {kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 1, kind < 2 ? 1 : 0, 0, 0}};
    }
    const mirage::PackageKernelDescriptor package{"deepseek_v41.nvfp4_routed_expert.v1", "sm_121",
        "nvfp4-e2m1-e4m3-group16-w4a4-v1", cs::full::slot_bytes, kNodeWorkspace, views.data(), views.size(), 4096, 1};
    inputs[0] = {"input", 5120 * 2, mirage::ScalarType::bf16, 2, {1, 5120, 0, 0}, {5120, 1, 0, 0}};
    inputs[1] = {"route_ids", 6 * 4, mirage::ScalarType::int32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    inputs[2] = {"route_weights", 6 * 4, mirage::ScalarType::fp32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    output = {"output", 5120 * 4, mirage::ScalarType::fp32, 2, {1, 5120, 0, 0}, {5120, 1, 0, 0}};
    node = {"layer.0.experts", "deepseek_v41.nvfp4_routed_expert.v1", "sm_121", kNodeWorkspace, 256,
            inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
    setenv("MIRAGE_V41_NVFP4_BATCHED_OWNER", "1", 1);
    const char* reason = nullptr;
    ep = nv::nvfp4_routed_plugin().create(nullptr, &package, &reason);
    unsetenv("MIRAGE_V41_NVFP4_BATCHED_OWNER");
    if (ep == nullptr) {
      std::fprintf(stderr, "decode reference create: %s\n", reason ? reason : "?");
      std::exit(3);
    }
    check(cudaStreamCreate(&stream), "decode stream");
  }
  ~Decode() {
    nv::nvfp4_routed_plugin().destroy(ep);
    cudaStreamDestroy(stream);
  }
  // Row `row` of the layer: y [5120] (false: the decode step rejects it).
  bool row(const Blocks& blocks, const Inputs& in, const Routing& routing, int row, std::vector<float>& y) {
    const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
    auto* p = reinterpret_cast<float*>(partials.data);
    for (int g = 0; g < kWorld; ++g) {
      std::array<mirage::RoutedExpertBindingV1, 6> routes{};
      std::array<std::uint32_t, 6> ordinals{}, ids{};
      std::size_t count = 0;
      for (int o = 0; o < kTopK; ++o) {
        const int expert = routing.ids[static_cast<std::size_t>(row) * kTopK + o];
        if (expert / 96 != g) continue;
        routes[count] = {0, static_cast<std::uint32_t>(expert), static_cast<std::size_t>(o), 1,
                         blocks.full_block(expert), cs::full::slot_bytes};
        ordinals[count] = static_cast<std::uint32_t>(o);
        ids[count] = static_cast<std::uint32_t>(expert);
        ++count;
      }
      const nv::RoutedOwnerSubsetLaunch request{&node, &domain, routes.data(), ordinals.data(), ids.data(), count, 1,
          static_cast<std::uint32_t>(g / 2),
          reinterpret_cast<const __nv_bfloat16*>(in.x.data) + static_cast<std::size_t>(row) * kHidden,
          reinterpret_cast<const float*>(in.weights.data) + static_cast<std::size_t>(row) * kTopK, p + g * kHidden,
          ws.data, kNodeWorkspace, stream};
      if (nv::launch_nvfp4_owner_subset(ep, request) != mirage::KernelStatusV1::success) return false;
    }
    for (int g = 1; g < kWorld; ++g)
      check(nv::nvfp4_add_fp32(p + g * kHidden, p, kHidden, stream), "decode fold");
    check(cudaStreamSynchronize(stream), "decode row");
    y.resize(kHidden);
    check(cudaMemcpy(y.data(), p, kHidden * 4, cudaMemcpyDeviceToHost), "decode y");
    return true;
  }
};

struct Config {
  int rows, ring, wave_target;
};
std::string label(const Config& config, const char* what) {
  return std::string(what) + " rows=" + std::to_string(config.rows) + " ring=" + std::to_string(config.ring) +
         " target=" + std::to_string(config.wave_target);
}

// ---- loopback all-gather of the four ranks ----------------------------------
struct Exchange {
  std::mutex mutex;
  std::condition_variable changed;
  void* data[kWorld]{};
  std::size_t words[kWorld]{};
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
  if (++x.arrived == kWorld) {
    x.arrived = 0;
    ++x.round;
    x.changed.notify_all();
    return true;
  }
  return x.changed.wait_for(lock, std::chrono::seconds(120), [&] { return x.round != round; });
}
int loopback_gather(void* opaque, void* data, std::size_t words, cudaStream_t stream) {
  auto& peer = *static_cast<Peer*>(opaque);
  ++peer.gathers;
  auto& x = *peer.exchange;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return 0;
  std::unique_lock lock(x.mutex);
  x.data[peer.rank] = data;
  x.words[peer.rank] = words;
  if (!meet(x, lock)) return 0;
  bool same = true;
  for (int r = 0; r < kWorld; ++r) same = same && x.words[r] == words;
  if (!same) return 0;
  void* sources[kWorld];
  std::copy(std::begin(x.data), std::end(x.data), sources);
  lock.unlock();
  bool copied = true;
  for (int other = 0; other < kWorld; ++other)
    if (other != peer.rank)
      copied = copied &&
               cudaMemcpyAsync(static_cast<unsigned char*>(data) + static_cast<std::size_t>(other) * words * 4,
                               static_cast<const unsigned char*>(sources[other]) + static_cast<std::size_t>(other) * words * 4,
                               words * 4, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
  copied = copied && cudaStreamSynchronize(stream) == cudaSuccess;
  lock.lock();
  return meet(x, lock) && copied ? 1 : 0;
}

struct Output {
  cudaError_t partial{cudaSuccess};
  std::vector<float> y;  // rank-major [4][rows][1280]
  std::vector<std::uint16_t> branch;
  int waves{};
};

struct Run {
  const Blocks* blocks;
  const Shared* shared;
  const Inputs* inputs;
  Config config;
  int rank;
  int order;  // 0 ascending, 1 descending, 2 interleaved
  bool poll;
  int skip;
  Peer* peer;
  Output out;
  void operator()() {
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, c4::slot_bytes, config.rows, config.ring);
    Device workspace(bytes), branch(static_cast<std::size_t>(config.rows) * kHidden * 2);
    const MirageV41PrefillColsplit split{rank, peer, loopback_gather, nullptr, kWorld, c4::slot_bytes};
    MirageV41PrefillFfn* ffn{};
    check(mirage_v41_prefill_ffn_create_colsplit(config.rows, config.ring, config.wave_target, &split,
                                                 workspace.data, bytes, &ffn),
          "create colsplit4");
    const MirageV41RowInterval interval{0, config.rows};
    std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_MAX_OWNED);
    const auto* ids = reinterpret_cast<const std::int32_t*>(inputs->ids.data);
    const auto* weights = reinterpret_cast<const float*>(inputs->weights.data);
    if (poll) {
      check(mirage_v41_prefill_ffn_route_with_async(ffn, &shared->view, inputs->x.data, &interval, 1, ids, weights,
                                                    stream),
            "route_async");
      std::vector<std::int32_t> polled(static_cast<std::size_t>(config.rows) * kTopK);
      for (int ready = 0; ready == 0;)
        check(mirage_v41_prefill_ffn_route_poll(ffn, counts.data(), config.rows <= 8 ? polled.data() : nullptr, &ready),
              "route_poll");
    } else {
      check(mirage_v41_prefill_ffn_route_with(ffn, &shared->view, inputs->x.data, &interval, 1, ids, weights,
                                              counts.data(), stream),
            "route");
    }
    std::vector<int> routed;
    for (const int id : blocks->ids)
      if (counts[static_cast<std::size_t>(id)] != 0) routed.push_back(id);
    if (order == 1) std::reverse(routed.begin(), routed.end());
    if (order == 2)
      for (std::size_t i = 0; i + 1 < routed.size(); i += 2) std::swap(routed[i], routed[i + 1]);
    for (const int id : routed)
      check(mirage_v41_prefill_ffn_expert(ffn, static_cast<std::uint32_t>(id),
                                          id == skip ? nullptr : blocks->part_block(rank, id), stream),
            "expert");
    float* y{};
    std::size_t count{};
    out.partial = mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream);
    if (out.partial == cudaSuccess) {
      check(cudaStreamSynchronize(stream), "partial");
      expect(count == static_cast<std::size_t>(config.rows) * kHidden, label(config, "y extent"));
      out.y.resize(count);
      check(cudaMemcpy(out.y.data(), y, count * 4, cudaMemcpyDeviceToHost), "y");
      MirageV41PrefillFfnDebug debug{};
      check(mirage_v41_prefill_ffn_debug(ffn, &debug), "debug");
      out.waves = debug.waves;
      check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "finish");
      check(cudaStreamSynchronize(stream), "finish sync");
      out.branch.resize(static_cast<std::size_t>(config.rows) * kHidden);
      check(cudaMemcpy(out.branch.data(), branch.data, out.branch.size() * 2, cudaMemcpyDeviceToHost), "branch");
    }
    check(cudaDeviceSynchronize(), "drain");
    mirage_v41_prefill_ffn_destroy(ffn);
    check(cudaStreamDestroy(stream), "stream destroy");
  }
};

std::array<Output, kWorld> run_split(const Blocks& blocks, const Shared& shared, const Inputs& inputs,
                                     const Config& config, bool poll, int skip_rank, int skip_expert) {
  Exchange exchange;
  std::array<Peer, kWorld> peers{{{&exchange, 0}, {&exchange, 1}, {&exchange, 2}, {&exchange, 3}}};
  std::array<Run, kWorld> runs{};
  for (int r = 0; r < kWorld; ++r)
    runs[r] = Run{&blocks, &shared, &inputs, config, r, r % 3, poll, skip_rank == r ? skip_expert : -1, &peers[r], {}};
  std::vector<std::thread> threads;
  for (int r = 1; r < kWorld; ++r) threads.emplace_back(std::ref(runs[r]));
  runs[0]();
  for (auto& thread : threads) thread.join();
  std::array<Output, kWorld> out;
  for (int r = 0; r < kWorld; ++r) out[r] = std::move(runs[r].out);
  return out;
}

// Row `row` of the rank-major [4][rows][1280] y.
std::vector<float> split_row(const std::vector<float>& y, int rows, int row) {
  std::vector<float> result(kHidden);
  for (int part = 0; part < kWorld; ++part)
    std::memcpy(result.data() + part * kPart,
                y.data() + (static_cast<std::size_t>(part) * rows + row) * kPart, kPart * 4);
  return result;
}

void gate_case(const Blocks& blocks, const Shared& shared, Decode& decode, const Config& config, bool poll,
               std::uint64_t seed) {
  const auto routing = make_routing(blocks, config.rows, seed);
  const Inputs inputs(config.rows, routing, seed * 31 + 7);
  const auto outs = run_split(blocks, shared, inputs, config, poll, -1, -1);
  const int total = config.rows * kTopK;
  const int per_wave = v41_prefill::ColsplitWaves::wave_pairs(total, config.ring, config.wave_target);
  const int stride = config.rows <= 513 ? 1 : 41;
  for (int r = 0; r < kWorld; ++r) {
    expect(outs[r].partial == cudaSuccess, label(config, "partial"));
    if (outs[r].partial != cudaSuccess) return;
    expect(outs[r].y == outs[0].y, label(config, "every rank's gathered y"));
    expect(outs[r].branch == outs[0].branch, label(config, "every rank's branch"));
    if (config.rows > 8)  // spans may take the decode-structured M1 path (one launch)
      expect(outs[r].waves == (total + per_wave - 1) / per_wave, label(config, "wave count"));
  }
  bool nonzero = false;
  std::vector<int> checked;
  for (int row = 0; row < config.rows; row += stride) checked.push_back(row);
  if (checked.back() != config.rows - 1) checked.push_back(config.rows - 1);
  for (const int row : checked) {
    std::vector<float> expected;
    expect(decode.row(blocks, inputs, routing, row, expected), label(config, "decode row"));
    const auto actual = split_row(outs[0].y, config.rows, row);
    if (std::memcmp(actual.data(), expected.data(), kHidden * 4) != 0) {
      for (int c = 0; c < kHidden; ++c)
        if (std::memcmp(&actual[c], &expected[c], 4) != 0) {
          std::fprintf(stderr, "row %d column %d: prefill %.9g decode %.9g\n", row, c, actual[c], expected[c]);
          break;
        }
      expect(false, label(config, ("prefill row == decode row " + std::to_string(row)).c_str()));
    }
    for (int c = 0; c < kHidden; ++c) {
      nonzero |= expected[c] != 0.0F;
      const auto bits = __bfloat16_as_ushort(__float2bfloat16_rn(expected[c] + 0.0F));
      if (outs[0].branch[static_cast<std::size_t>(row) * kHidden + c] != bits) {
        expect(false, label(config, "branch == bf16(y + shared)"));
        break;
      }
    }
  }
  expect(nonzero, label(config, "nontrivial y"));
}

void skip_case(const Blocks& blocks, const Shared& shared, Decode& decode, const Config& config, std::uint64_t seed) {
  const auto routing = make_routing(blocks, config.rows, seed);
  const Inputs inputs(config.rows, routing, seed * 31 + 7);
  const int skipped = routing.ids[2];  // routed by row 0
  const auto outs = run_split(blocks, shared, inputs, config, false, 0, skipped);
  for (int r = 0; r < kWorld; ++r) expect(outs[r].partial == cudaSuccess, label(config, "skip partial"));
  if (outs[0].partial != cudaSuccess) return;
  for (int row = 0; row < config.rows; ++row) {
    const auto* first = routing.ids.data() + static_cast<std::size_t>(row) * kTopK;
    const auto actual = split_row(outs[0].y, config.rows, row);
    if (std::find(first, first + kTopK, skipped) != first + kTopK) {
      expect(std::all_of(actual.begin(), actual.end(), [](float v) { return std::isfinite(v); }),
             label(config, "skip: the skipped Expert's rows are finite"));
      continue;
    }
    if (row % 7 != 0) continue;  // sampled decode rows
    std::vector<float> expected;
    expect(decode.row(blocks, inputs, routing, row, expected), label(config, "skip decode row"));
    expect(std::memcmp(actual.data(), expected.data(), kHidden * 4) == 0, label(config, "skip: other rows unchanged"));
  }
}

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
  const auto outs = run_split(blocks, shared, inputs, config, false, -1, -1);
  for (int r = 0; r < kWorld; ++r)
    expect(outs[r].partial != cudaSuccess, label(config, bad_weight ? "nonfinite weight rejected" : "nonfinite input rejected"));
}

}  // namespace

int main() {
  check(cudaSetDevice(0), "device");
  const char* stage = std::getenv("MIRAGE_V41_NVFP4_STAGE_W2");
  expect(mirage_v41_prefill_ffn_workspace_bytes_colsplit(2, cs::slot_bytes, 4096, 16384) ==
             mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::nvfp4_v1, 4096, 16384),
         "world-2 workspace unchanged");
  expect(mirage_v41_prefill_ffn_workspace_bytes_colsplit(4, c4::slot_bytes, 4096, 16384) >
             mirage_v41_prefill_ffn_workspace_bytes_for(V41ExpertBackend::nvfp4_v1, 4096, 16384),
         "world-4 workspace holds the wider SwiGLU parts");
  {
    // create() refuses a world, rank or block size that is not colsplit4's.
    Device workspace(mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, c4::slot_bytes, 16, 1024));
    Exchange exchange;
    Peer peer{&exchange, 0};
    for (const int change : {0, 1, 2, 3}) {
      MirageV41PrefillColsplit split{0, &peer, loopback_gather, nullptr, kWorld, c4::slot_bytes};
      if (change == 0) split.world = 3;
      if (change == 1) split.rank = kWorld;
      if (change == 2) split.block_bytes = cs::slot_bytes;
      if (change == 3) split.world = 0;
      MirageV41PrefillFfn* ffn{};
      expect(mirage_v41_prefill_ffn_create_colsplit(16, 1024, 0, &split, workspace.data,
                                                    mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, c4::slot_bytes, 16, 1024),
                                                    &ffn) == cudaErrorInvalidValue && ffn == nullptr,
             "create refuses a bad split " + std::to_string(change));
    }
  }
  Blocks blocks;
  make_blocks(blocks);
  const Shared shared;
  Decode decode;
  std::uint64_t seed = 41;
  for (const int rows : {1, 2, 8}) {
    gate_case(blocks, shared, decode, {rows, 1024, 0}, false, ++seed);
    gate_case(blocks, shared, decode, {rows, 1024, 0}, true, ++seed);
    gate_case(blocks, shared, decode, {rows, 16384, 0}, true, ++seed);  // the span M1 path
  }
  for (const int rows : {16, 17, 512, 513}) {
    gate_case(blocks, shared, decode, {rows, 1024, 0}, false, ++seed);
    gate_case(blocks, shared, decode, {rows, 1024, 300}, false, ++seed);  // many waves, Experts split across them
  }
  gate_case(blocks, shared, decode, {4096, 1024, 300}, false, ++seed);  // ring wrap
  gate_case(blocks, shared, decode, {4096, 16384, 0}, false, ++seed);   // the serving ring
  skip_case(blocks, shared, decode, {17, 1024, 0}, ++seed);
  skip_case(blocks, shared, decode, {513, 1024, 300}, ++seed);
  for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
    for (const bool weight : {false, true}) {
      bad_case(blocks, shared, {17, 1024, 0}, weight, bad);
      bad_case(blocks, shared, {8, 16384, 0}, weight, bad);
    }
  if (failures != 0) {
    std::fprintf(stderr, "v41_nvfp4_colsplit4_prefill_test: %d failures (stage_w2=%s)\n", failures,
                 stage ? stage : "unset");
    return 1;
  }
  std::printf("v41_nvfp4_colsplit4_prefill_test: PASS (stage_w2=%s)\n", stage ? stage : "unset");
  return 0;
}

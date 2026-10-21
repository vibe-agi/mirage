// Zero-tolerance GPU gate of the TP4 column split (colsplit4, plan
// docs/plans/deepseek-v41-tp4-dspark.md §3.1) on one GPU, against the
// official EP4 arithmetic computed independently from the FULL NVFP4 blocks:
//   reference(token) = fl(fl(fl(P_0 + P_1) + P_2) + P_3), P_g = the production
//   owner entry (launch_nvfp4_owner_subset, full blocks) over the token's
//   routes with expert id in [96 g, 96 g + 96), each from +0 in ascending
//   (expert id, ordinal) order; nonfinite iff some P_g is nonfinite.
// Cases:
//   1. contract: colsplit4 plugin / package identity, per-rank views, cross
//      rejection with colsplit2 and the full layout, create() world / rank;
//   2. M = 1 kernels (m1_up, a 4-way staging exchange, m1_down) on all four
//      ranks: random, zero, subnormal, NaN / Inf inputs, a NaN route weight,
//      0..6 routes per group, a W1 overflow inside one rank's rows (W2 error
//      flag on every rank), and a fold-only overflow (accepted, as today);
//   3. spans M = 2..8: span_up / span_up_mx and span_down / span_down_mx write
//      exactly the per-token M = 1 staging and partial bytes;
//   4. the plugin entry on four host threads with a loopback all-gather /
//      side gather (tokens 1, 2, 8, 16; synchronous and deferred finite
//      checks), routed only and with the shared Expert fused, whose output must
//      equal the replicated shared Expert (FP8 M=1 twins, glue SwiGLU twin).
// Usage: mirage_deepseek_v41_nvfp4_colsplit4_test [--quick]
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "nvfp4_projection.cuh"
#include "prefill_ffn_v41.cuh"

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
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void* a, const void* b, void* c,
                                                       const void* scales_a, const void* scales_b,
                                                       int n, int k, cudaStream_t stream);

namespace {

namespace nv = mirage::backends::deepseek_v41_ffn;
namespace cn = mirage::backends::deepseek_v41_ffn::colsplit_n;
namespace c4 = mirage::backends::deepseek_v41_ffn::colsplit4;
constexpr std::uint32_t kWorld = 4;
constexpr std::size_t kHidden = 5120, kInter = 2304, kFullSlot = 19'910'656, kFullSpan = 6'635'528;
constexpr std::size_t kNodeWorkspace = 11'149'568;

int failures = 0;
bool quick = false;

void expect(bool ok, const std::string& what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  ++failures;
}
void check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
  std::exit(2);
}

// 4096-aligned device memory.
struct Buf {
  void* allocation{};
  unsigned char* data{};
  std::size_t bytes{};
  explicit Buf(std::size_t size) : bytes(size) {
    check(cudaMalloc(&allocation, size + 4095), "cudaMalloc");
    data = reinterpret_cast<unsigned char*>((reinterpret_cast<std::uintptr_t>(allocation) + 4095) &
                                            ~std::uintptr_t{4095});
    check(cudaMemset(data, 0, size), "cudaMemset");
  }
  ~Buf() { cudaFree(allocation); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  template <class T> T* as() const { return reinterpret_cast<T*>(data); }
};

std::uint64_t mix(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// A full NVFP4 block whose codes and block scales vary per output row, so a
// part cut from the wrong rows or tiles cannot reproduce the reference.
std::vector<unsigned char> full_block(unsigned seed) {
  std::vector<unsigned char> block(kFullSlot, 0);
  std::uint64_t state = 0x7e40000ULL + seed * 0x10000ULL;
  for (int p = 0; p < 3; ++p) {
    auto* base = block.data() + p * kFullSpan;
    for (std::size_t i = 0; i < 5'898'240; i += 8) {
      const auto word = mix(state++);
      std::memcpy(base + i, &word, 8);
    }
    for (std::size_t i = 0; i < 737'280; ++i) base[5'898'240 + i] = static_cast<unsigned char>(0x30 + mix(state++) % 16);
    const float weight_scale = std::ldexp(1.f, -9 - p - static_cast<int>(seed % 3));
    const float input_scale = std::ldexp(1.f, (p == 1 ? -6 : -4) + static_cast<int>(seed % 2));
    std::memcpy(base + 6'635'520, &weight_scale, 4);
    std::memcpy(base + 6'635'524, &input_scale, 4);
  }
  return block;
}

// Rank r's colsplit4 block cut from a full device block (the nine pieces).
void cut(const void* full, void* part, std::uint32_t rank) {
  check(cudaMemset(part, 0, c4::slot_bytes), "cut clear");
  for (std::size_t p = 0; p < 3; ++p)
    for (const auto piece : {cn::weight_piece(p, kWorld, rank), cn::scale_piece(p, kWorld, rank),
                             cn::scalars_piece(p, kWorld, rank)})
      check(cudaMemcpy(static_cast<unsigned char*>(part) + piece.destination,
                       static_cast<const unsigned char*>(full) + piece.source, piece.bytes,
                       cudaMemcpyDeviceToDevice),
            "cut piece");
}

mirage::PackageKernelDescriptor full_package(std::array<mirage::TensorViewDescriptor, 12>& views,
                                             std::size_t capacity) {
  constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  for (std::size_t i = 0; i < views.size(); ++i) {
    const auto kind = i % 4;
    const bool w2 = i / 4 == 1;
    views[i].role = roles[i];
    views[i].offset = (i / 4) * kFullSpan + (kind == 0 ? 0 : kind == 1 ? 5'898'240 : kind == 2 ? 6'635'520 : 6'635'524);
    views[i].bytes = kind == 0 ? 5'898'240 : kind == 1 ? 737'280 : 4;
    views[i].dtype = kind == 0 ? mirage::ScalarType::nvfp4_packed :
                     kind == 1 ? mirage::ScalarType::uint8 : mirage::ScalarType::fp32;
    views[i].rank = kind < 2 ? 2 : 1;
    views[i].shape[0] = kind < 2 ? (w2 ? 5120 : 2304) : 1;
    views[i].shape[1] = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0;
    views[i].element_strides[0] = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 1;
    views[i].element_strides[1] = kind < 2 ? 1 : 0;
  }
  return {"deepseek_v41.nvfp4_routed_expert.v1", "sm_121", "nvfp4-e2m1-e4m3-group16-w4a4-v1", kFullSlot,
          kNodeWorkspace, views.data(), views.size(), 4096, capacity};
}

struct Node {
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{};
  mirage::RuntimeTensorDescriptorV1 output{};
  mirage::ResidentNodeDescriptorV1 node{};
  Node(const char* kernel_id, std::size_t capacity) {
    const auto rows = static_cast<std::int64_t>(capacity);
    inputs[0] = {"input", capacity * 5120 * 2, mirage::ScalarType::bf16, 2, {rows, 5120, 0, 0}, {5120, 1, 0, 0}};
    inputs[1] = {"route_ids", capacity * 6 * 4, mirage::ScalarType::int32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    inputs[2] = {"route_weights", capacity * 6 * 4, mirage::ScalarType::fp32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    output = {"output", capacity * 5120 * 4, mirage::ScalarType::fp32, 2, {rows, 5120, 0, 0}, {5120, 1, 0, 0}};
    node = {"layer.0.experts", kernel_id, "sm_121", capacity * kNodeWorkspace, 256,
            inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
  }
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;
};

struct Env {
  std::string name, saved;
  bool had{};
  Env(const char* key, const char* value) : name(key) {
    const char* old = std::getenv(key);
    had = old != nullptr;
    if (had) saved = old;
    setenv(key, value, 1);
  }
  ~Env() {
    if (had) setenv(name.c_str(), saved.c_str(), 1);
    else unsetenv(name.c_str());
  }
};

// ---- the fixture: up to 16 routed Experts (route slot s of token t runs
// block (t * 6 + s) % kBlocks) and the inputs of up to 16 tokens.
constexpr unsigned kBlocks = 8;
struct Fixture {
  std::array<std::vector<unsigned char>, kBlocks> host;
  std::array<std::unique_ptr<Buf>, kBlocks> full;
  std::array<std::array<std::unique_ptr<Buf>, kBlocks>, kWorld> part;
  Buf x{16 * kHidden * 2}, weights{16 * 6 * 4};
  std::vector<__nv_bfloat16> host_x = std::vector<__nv_bfloat16>(16 * kHidden);
  std::array<float, 96> host_weights{};
  std::uint64_t state = 0x7e4c0157ULL;
  Fixture() {
    for (unsigned b = 0; b < kBlocks; ++b) {
      host[b] = full_block(b);
      full[b] = std::make_unique<Buf>(kFullSlot);
      for (std::uint32_t r = 0; r < kWorld; ++r) part[r][b] = std::make_unique<Buf>(c4::slot_bytes);
      upload(b);
    }
  }
  void upload(unsigned b) {
    check(cudaMemcpy(full[b]->data, host[b].data(), kFullSlot, cudaMemcpyHostToDevice), "upload");
    for (std::uint32_t r = 0; r < kWorld; ++r) cut(full[b]->data, part[r][b]->data, r);
  }
  float uniform(float low, float high) {
    return low + (high - low) * static_cast<float>(mix(state++) >> 40) / 16777216.f;
  }
  enum Input { random_x, zero_x, subnormal_x, nan_x, inf_x, nan_weight, positive_x };
  void set_inputs(Input kind) {
    for (std::size_t i = 0; i < host_x.size(); ++i) {
      float value = kind == positive_x ? uniform(.5f, 2.f) : uniform(-2.f, 2.f);
      if (kind == zero_x) value = 0.f;
      if (kind == subnormal_x) value = (i % 2 ? -1.f : 1.f) * 1e-39f * static_cast<float>(1 + i % 5);
      host_x[i] = __float2bfloat16_rn(value);
    }
    for (auto& value : host_weights) value = uniform(.05f, .4f);
    if (kind == nan_x) host_x[17] = __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN());
    if (kind == inf_x) host_x[4096] = __float2bfloat16_rn(std::numeric_limits<float>::infinity());
    if (kind == nan_weight) host_weights[2] = std::numeric_limits<float>::quiet_NaN();
    check(cudaMemcpy(x.data, host_x.data(), host_x.size() * 2, cudaMemcpyHostToDevice), "x");
    check(cudaMemcpy(weights.data, host_weights.data(), sizeof(host_weights), cudaMemcpyHostToDevice), "weights");
  }
};

unsigned block_of(std::size_t token, unsigned slot) { return static_cast<unsigned>((token * 6 + slot) % kBlocks); }

// Six distinct expert ids per token with counts[g] of them in group g (sum 6),
// in a top-k order that differs from expert order; `twist` varies the ids.
std::array<std::uint32_t, 6> experts_for(const std::array<unsigned, 4>& counts, unsigned twist) {
  std::array<std::uint32_t, 6> chosen{};
  unsigned at = 0;
  for (unsigned g = 0; g < 4; ++g)
    for (unsigned i = 0; i < counts[g]; ++i) {
      // Group edges included: 96 g, 96 g + 95.
      const std::uint32_t offsets[6] = {0, 95, 17, 60, 33, 81};
      chosen[at++] = 96 * g + offsets[(i + twist) % 6];
    }
  constexpr std::array<unsigned, 6> shuffle{3, 0, 5, 1, 4, 2};
  std::array<std::uint32_t, 6> by_ordinal{};
  for (unsigned o = 0; o < 6; ++o) by_ordinal[o] = chosen[shuffle[(o + twist) % 6]];
  return by_ordinal;
}

// The official EP4 result of token `token` (full blocks, production owner entry).
struct Reference {
  void* ep{};
  std::array<mirage::TensorViewDescriptor, 12> views{};
  Node node{"deepseek_v41.nvfp4_routed_expert.v1", 1};
  Buf partials{4 * kHidden * 4}, ws{kNodeWorkspace};
  cudaStream_t stream{};
  Reference() {
    const auto package = full_package(views, 1);
    Env batched("MIRAGE_V41_NVFP4_BATCHED_OWNER", "1"), deferred("MIRAGE_V41_NVFP4_SYNC_FINITE", "0");
    const char* reason = nullptr;
    ep = nv::nvfp4_routed_plugin().create(nullptr, &package, &reason);
    if (ep == nullptr) std::exit(3);
    check(cudaStreamCreate(&stream), "stream");
  }
  ~Reference() {
    nv::nvfp4_routed_plugin().destroy(ep);
    cudaStreamDestroy(stream);
  }
  std::vector<float> run(Fixture& f, std::size_t token, const std::array<std::uint32_t, 6>& experts,
                         bool& nonfinite) {
    const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
    float* p = partials.as<float>();
    for (unsigned g = 0; g < kWorld; ++g) {
      std::array<mirage::RoutedExpertBindingV1, 6> routes{};
      std::array<std::uint32_t, 6> ordinals{}, ids{};
      std::size_t count = 0;
      for (unsigned o = 0; o < 6; ++o) {
        if (experts[o] / 96 != g) continue;
        routes[count] = {0, experts[o], o, 1, f.full[block_of(token, o)]->data, kFullSlot};
        ordinals[count] = o;
        ids[count] = experts[o];
        ++count;
      }
      const nv::RoutedOwnerSubsetLaunch request{&node.node, &domain, routes.data(), ordinals.data(), ids.data(),
          count, 1, g / 2, f.x.as<__nv_bfloat16>() + token * kHidden, f.weights.as<float>() + token * 6,
          p + g * kHidden, ws.data, kNodeWorkspace, stream};
      if (nv::launch_nvfp4_owner_subset(ep, request) != mirage::KernelStatusV1::success) std::exit(4);
    }
    // R4: ((P0 + P1) + P2) + P3, one round-to-nearest add each.
    for (unsigned g = 1; g < kWorld; ++g)
      check(nv::nvfp4_add_fp32(p + g * kHidden, p, static_cast<int>(kHidden), stream), "fold");
    check(cudaStreamSynchronize(stream), "reference");
    nonfinite = nv::nvfp4_owner_nonfinite(ep);
    std::vector<float> result(kHidden);
    check(cudaMemcpy(result.data(), p, kHidden * 4, cudaMemcpyDeviceToHost), "reference y");
    return result;
  }
};

bool same_bits(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& what) {
  if (std::memcmp(actual.data(), expected.data(), expected.size() * 4) == 0) return true;
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (std::memcmp(&actual[i], &expected[i], 4) != 0) {
      std::fprintf(stderr, "mismatch (%s) at column %zu: colsplit4 %.9g reference %.9g\n", what.c_str(), i,
                   actual[i], expected[i]);
      break;
    }
  expect(false, what);
  return false;
}

// The batch of rank r for token `token` (routes in expert order).
nv::Nvfp4ColsplitBatchM1 batch_for(Fixture& f, std::uint32_t rank, std::size_t token,
                                   const std::array<std::uint32_t, 6>& experts) {
  std::array<unsigned, 6> order{0, 1, 2, 3, 4, 5};
  std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return experts[a] != experts[b] ? experts[a] < experts[b] : a < b;
  });
  nv::Nvfp4ColsplitBatchM1 batch{};
  batch.count = 6;
  batch.rank = rank;
  batch.world = kWorld;
  std::array<unsigned, 6> sorted{};
  for (unsigned i = 0; i < 6; ++i) {
    batch.blocks[i] = f.part[rank][block_of(token, order[i])]->data;
    batch.ordinals[i] = order[i];
    sorted[i] = experts[order[i]];
  }
  nv::nvfp4_colsplit_set_groups(batch, sorted.data());
  return batch;
}

// Every rank's part of a staging slot from every rank's own staging (the
// in-place all-gather, done by copies).
void exchange(const std::array<unsigned char*, kWorld>& staging, std::size_t rank_bytes, cudaStream_t stream) {
  for (std::uint32_t to = 0; to < kWorld; ++to)
    for (std::uint32_t from = 0; from < kWorld; ++from)
      if (to != from)
        check(cudaMemcpyAsync(staging[to] + from * rank_bytes, staging[from] + from * rank_bytes, rank_bytes,
                              cudaMemcpyDeviceToDevice, stream),
              "exchange");
}

// ---- 1. contract ----------------------------------------------------------
void test_contract() {
  const auto& plugin = nv::nvfp4_colsplit4_routed_plugin();
  const auto& two = nv::nvfp4_colsplit_routed_plugin();
  expect(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.nvfp4.colsplit4.v1") == 0 &&
             std::strcmp(plugin.plugin_id, two.plugin_id) != 0 && plugin.kernel_count == 1 &&
             std::strcmp(plugin.kernel_ids[0], c4::kernel_id) == 0,
         "colsplit4 plugin identity");
  const char* reason = nullptr;
  for (std::uint32_t r = 0; r < kWorld; ++r) {
    const auto package = nv::nvfp4_colsplit4_package_descriptor(r, 2);
    expect(plugin.validate_package(&package, &reason), "colsplit4 package admitted");
    expect(!two.validate_package(&package, &reason), "colsplit2 refuses colsplit4");
    expect(package.slot_bytes == c4::slot_bytes, "colsplit4 slot");
    for (std::size_t i = 0; i < 12; ++i) {
      const auto& view = package.views[i];
      const std::size_t p = i / 4, kind = i % 4;
      const auto offset = kind == 0 ? cn::projection_offset(p, kWorld, r) : kind == 1 ? cn::scale_offset(p, kWorld, r)
                          : kind == 2 ? cn::weight_scale_2_offset(p, kWorld, r) : cn::input_scale_offset(p, kWorld, r);
      expect(view.offset == offset, "colsplit4 view offset");
      if (kind < 2)
        expect(view.shape[0] == static_cast<std::int64_t>(cn::projection_rows(p, kWorld, r)), "colsplit4 view rows");
    }
    auto bad = package;
    bad.slot_bytes = nv::colsplit::slot_bytes;
    expect(!plugin.validate_package(&bad, &reason), "colsplit4 refuses the colsplit2 slot");
  }
  const auto two_package = nv::nvfp4_colsplit_package_descriptor(2);
  expect(!plugin.validate_package(&two_package, &reason), "colsplit4 refuses colsplit2");
  std::array<mirage::TensorViewDescriptor, 12> views{};
  const auto full = full_package(views, 2);
  expect(!plugin.validate_package(&full, &reason), "colsplit4 refuses the full layout");
  // create(): world 4, rank inside it, a gather hook and the rank's views.
  nv::ActivationInput activation{};
  activation.tensor_parallel_world = 4;
  activation.tensor_parallel_rank = 2;
  activation.all_gather_fp32 = [](void*, const void*, void*, std::size_t, void*) noexcept { return false; };
  const auto narrow = nv::nvfp4_colsplit4_package_descriptor(2, 2), wide = nv::nvfp4_colsplit4_package_descriptor(0, 2);
  void* instance = plugin.create(&activation, &narrow, &reason);
  expect(instance != nullptr, "colsplit4 create rank 2");
  if (instance != nullptr) plugin.destroy(instance);
  reason = nullptr;
  expect(plugin.create(&activation, &wide, &reason) == nullptr && reason != nullptr, "rank 2 refuses rank 0 views");
  for (const int change : {0, 1, 2}) {
    auto bad = activation;
    if (change == 0) bad.tensor_parallel_world = 2;
    if (change == 1) bad.tensor_parallel_rank = 4;
    if (change == 2) bad.all_gather_fp32 = nullptr;
    reason = nullptr;
    expect(plugin.create(&bad, &narrow, &reason) == nullptr && reason != nullptr, "colsplit4 create refuses");
  }
  activation.tensor_parallel_world = 2;
  activation.tensor_parallel_rank = 0;
  expect(two.create(&activation, &wide, &reason) == nullptr, "colsplit2 create refuses a colsplit4 package");
}

// ---- 2. M = 1 kernels -----------------------------------------------------
struct M1 {
  std::array<std::unique_ptr<Buf>, kWorld> ws, parts;
  Buf flags{256};
  cudaStream_t stream{};
  M1() {
    for (std::uint32_t r = 0; r < kWorld; ++r) {
      ws[r] = std::make_unique<Buf>(kNodeWorkspace);
      parts[r] = std::make_unique<Buf>(kHidden * 4);
    }
    check(cudaStreamCreate(&stream), "stream");
  }
  ~M1() { cudaStreamDestroy(stream); }
  // Every rank's two phases, the gather by copies; the assembled row.
  std::vector<float> run(Fixture& f, std::size_t token, const std::array<std::uint32_t, 6>& experts, bool& nonfinite) {
    std::array<nv::Nvfp4ColsplitBatchM1, kWorld> batch{};
    std::array<unsigned char*, kWorld> staging{};
    check(cudaMemset(flags.data, 0, 256), "flags");
    for (std::uint32_t r = 0; r < kWorld; ++r) {
      check(cudaMemset(parts[r]->data, 0x5a, kHidden * 4), "parts");
      batch[r] = batch_for(f, r, token, experts);
      staging[r] = static_cast<unsigned char*>(nv::nvfp4_colsplit_m1_staging(ws[r]->data, kWorld));
      check(nv::nvfp4_colsplit_m1_up(f.x.as<__nv_bfloat16>() + token * kHidden, f.weights.as<float>() + token * 6,
                                     batch[r], ws[r]->data, kNodeWorkspace, stream),
            "m1_up");
    }
    exchange(staging, nv::nvfp4_colsplit_staging_rank_elements(batch[0]) * 2, stream);
    for (std::uint32_t r = 0; r < kWorld; ++r)
      check(nv::nvfp4_colsplit_m1_down(batch[r], parts[r]->as<float>(), flags.as<int>() + r, ws[r]->data,
                                       kNodeWorkspace, stream),
            "m1_down");
    check(cudaStreamSynchronize(stream), "m1");
    std::vector<float> result(kHidden);
    for (std::uint32_t r = 0; r < kWorld; ++r) {
      std::vector<float> host(kHidden);
      check(cudaMemcpy(host.data(), parts[r]->data, kHidden * 4, cudaMemcpyDeviceToHost), "part");
      for (std::size_t c = 0; c < kHidden; ++c) {
        const bool mine = c / 1280 == r;
        std::uint32_t bits;
        std::memcpy(&bits, &host[c], 4);
        if (!mine && bits != 0x5a5a5a5aU) {
          expect(false, "a rank wrote outside its 1280 columns");
          break;
        }
        if (mine) result[c] = host[c];
      }
    }
    std::array<int, kWorld> host_flags{};
    check(cudaMemcpy(host_flags.data(), flags.data, sizeof(host_flags), cudaMemcpyDeviceToHost), "flags");
    nonfinite = std::any_of(host_flags.begin(), host_flags.end(), [](int v) { return v != 0; });
    return result;
  }
};

std::vector<std::array<unsigned, 4>> group_counts() {
  std::vector<std::array<unsigned, 4>> all;
  for (unsigned a = 0; a <= 6; ++a)
    for (unsigned b = 0; a + b <= 6; ++b)
      for (unsigned c = 0; a + b + c <= 6; ++c) all.push_back({a, b, c, 6 - a - b - c});
  return all;
}

void test_m1(Fixture& f, Reference& ref, M1& m1) {
  const auto compare = [&](std::size_t token, const std::array<std::uint32_t, 6>& experts, const std::string& what) {
    bool ref_bad = false, split_bad = false;
    const auto expected = ref.run(f, token, experts, ref_bad);
    const auto actual = m1.run(f, token, experts, split_bad);
    same_bits(actual, expected, what);
    expect(ref_bad == split_bad, what + ": nonfinite flags agree");
    return expected;
  };
  const auto counts = group_counts();  // 84 distributions of six routes over four groups
  for (const auto kind : {Fixture::random_x, Fixture::zero_x, Fixture::subnormal_x, Fixture::nan_x, Fixture::inf_x,
                          Fixture::nan_weight}) {
    f.set_inputs(kind);
    for (std::size_t c = 0; c < counts.size(); c += (kind == Fixture::random_x && !quick) ? 1 : 7)
      for (std::size_t token = 0; token < 2; ++token) {
        const auto expected = compare(token, experts_for(counts[c], static_cast<unsigned>(c % 3)),
                                      "m1 inputs kind " + std::to_string(kind) + " case " + std::to_string(c));
        const bool finite = std::all_of(expected.begin(), expected.end(), [](float v) { return std::isfinite(v); });
        if (kind == Fixture::random_x)
          expect(finite && std::any_of(expected.begin(), expected.end(), [](float v) { return v != 0.f; }),
                 "random reference nontrivial");
        if (kind == Fixture::nan_x || kind == Fixture::inf_x || kind == Fixture::nan_weight)
          expect(token == 0 ? std::all_of(expected.begin(), expected.end(), [](float v) { return std::isnan(v); })
                            : finite,
                 "a bad input NaNs only its token");
      }
  }
  // One activation column overflows inside one rank's W1 rows (rows 37 of
  // rank 0, 1300 of rank 2): every rank's full-row W2 quantization flags it
  // and all 5120 columns are NaN, as in the full layout.
  f.set_inputs(Fixture::positive_x);
  for (const std::size_t row : {std::size_t{37}, std::size_t{1300}, std::size_t{2303}}) {
    auto& block = f.host[4];
    for (std::size_t i = 0; i < 5120 / 2; ++i) block[row * 2560 + i] = 0x77;
    for (int group = 0; group < 320; ++group)
      block[5'898'240 + nv::nvfp4_scale_offset(static_cast<int>(row), group, 2304, 5120)] = 0x7e;
    const float huge = std::ldexp(1.f, 110);
    std::memcpy(block.data() + 6'635'520, &huge, 4);
    f.upload(4);
    for (const auto& c : {std::array<unsigned, 4>{6, 0, 0, 0}, {1, 2, 2, 1}, {0, 0, 0, 6}}) {
      const auto expected = compare(0, experts_for(c, 1), "activation overflow row " + std::to_string(row));
      expect(std::all_of(expected.begin(), expected.end(), [](float v) { return std::isnan(v); }),
             "activation overflow NaNs every column");
    }
    block = full_block(4);
    f.upload(4);
  }
}

// ---- 3. spans --------------------------------------------------------------
void test_spans(Fixture& f) {
  f.set_inputs(Fixture::random_x);
  cudaStream_t stream{};
  check(cudaStreamCreate(&stream), "stream");
  const std::size_t span_bytes = 8 * kNodeWorkspace;
  Buf seq(span_bytes), alt(span_bytes), seq_out(8 * kHidden * 4), alt_out(8 * kHidden * 4);
  const auto counts = group_counts();
  for (std::uint32_t rank = 0; rank < kWorld; ++rank)
    for (const int tokens : {1, 2, 5, 8}) {
      std::array<nv::Nvfp4ColsplitBatchM1, 8> batches{};
      std::array<int, 48> ids{};
      std::array<void*, 8> s_rows{}, a_rows{};
      for (int t = 0; t < tokens; ++t) {
        const auto experts = experts_for(counts[(t * 13 + rank * 5) % counts.size()], static_cast<unsigned>(t));
        batches[t] = batch_for(f, rank, static_cast<std::size_t>(t), experts);
        std::array<unsigned, 6> order{0, 1, 2, 3, 4, 5};
        std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
          return experts[a] != experts[b] ? experts[a] < experts[b] : a < b;
        });
        // span MX keys experts by id; share blocks between tokens by id.
        for (int r = 0; r < 6; ++r) ids[t * 6 + r] = static_cast<int>(experts[order[r]]);
        s_rows[t] = nv::nvfp4_colsplit_m1_staging(seq.data, kWorld, static_cast<unsigned>(t));
        a_rows[t] = nv::nvfp4_colsplit_m1_staging(alt.data, kWorld, static_cast<unsigned>(t));
      }
      // Blocks keyed by expert id across tokens (MX shares one W per id).
      for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < 6; ++r) batches[t].blocks[r] = f.part[rank][static_cast<unsigned>(ids[t * 6 + r]) % kBlocks]->data;
      const auto stage_bytes = static_cast<std::size_t>(tokens) * nv::nvfp4_colsplit_m1_staging_stride(kWorld);
      for (const bool mx : {false, true}) {
        check(cudaMemset(seq.data, 0x5a, span_bytes), "seq");
        check(cudaMemset(alt.data, 0x5a, span_bytes), "alt");
        for (int t = 0; t < tokens; ++t)
          check(nv::nvfp4_colsplit_m1_up(f.x.as<__nv_bfloat16>() + t * kHidden, f.weights.as<float>() + t * 6,
                                         batches[t], seq.data, span_bytes, stream, s_rows[t]),
                "seq up");
        check(mx ? nv::nvfp4_colsplit_span_up_mx(f.x.as<__nv_bfloat16>(), int(kHidden), f.weights.as<float>(), 6,
                                                 batches.data(), tokens, ids.data(), 6, alt.data, span_bytes, stream,
                                                 a_rows.data())
                 : nv::nvfp4_colsplit_span_up(f.x.as<__nv_bfloat16>(), int(kHidden), f.weights.as<float>(), 6,
                                              batches.data(), tokens, alt.data, span_bytes, stream, a_rows.data()),
              "span up");
        check(cudaStreamSynchronize(stream), "span up sync");
        // This rank's part of every token's staging (the rest is the peers').
        const std::size_t rank_bytes = nv::nvfp4_colsplit_staging_rank_elements(batches[0]) * 2;
        const std::size_t width = cn::up_rows(kWorld, rank) * 2;
        bool same = true;
        for (int t = 0; t < tokens && same; ++t)
          for (int r = 0; r < 6; ++r) {
            std::vector<unsigned char> a(width), b(width);
            const std::size_t at = rank * rank_bytes + static_cast<std::size_t>(r) * cn::up_stride(kWorld) * 2;
            check(cudaMemcpy(a.data(), static_cast<unsigned char*>(s_rows[t]) + at, width, cudaMemcpyDeviceToHost), "a");
            check(cudaMemcpy(b.data(), static_cast<unsigned char*>(a_rows[t]) + at, width, cudaMemcpyDeviceToHost), "b");
            same = same && a == b;
          }
        expect(same, "span up == m1 up (rank " + std::to_string(rank) + ", tokens " + std::to_string(tokens) +
                         (mx ? ", mx)" : ")"));
        // Down from identical staging (fill the peers' parts with the same bytes in both).
        for (int t = 0; t < tokens; ++t)
          check(cudaMemcpy(a_rows[t], s_rows[t], nv::nvfp4_colsplit_m1_staging_stride(kWorld), cudaMemcpyDeviceToDevice),
                "same staging");
        check(cudaMemset(seq_out.data, 0x5a, 8 * kHidden * 4), "seq out");
        check(cudaMemset(alt_out.data, 0x5a, 8 * kHidden * 4), "alt out");
        for (int t = 0; t < tokens; ++t)
          check(nv::nvfp4_colsplit_m1_down(batches[t], seq_out.as<float>() + t * kHidden, nullptr, seq.data, span_bytes,
                                           stream, s_rows[t]),
                "seq down");
        check(mx ? nv::nvfp4_colsplit_span_down_mx(batches.data(), tokens, alt_out.as<float>(), int(kHidden), ids.data(),
                                                   6, alt.data, span_bytes, stream, a_rows.data())
                 : nv::nvfp4_colsplit_span_down(batches.data(), tokens, alt_out.as<float>(), int(kHidden), alt.data,
                                                span_bytes, stream, a_rows.data()),
              "span down");
        check(cudaStreamSynchronize(stream), "span down sync");
        std::vector<unsigned char> a(8 * kHidden * 4), b(8 * kHidden * 4);
        check(cudaMemcpy(a.data(), seq_out.data, a.size(), cudaMemcpyDeviceToHost), "a out");
        check(cudaMemcpy(b.data(), alt_out.data, b.size(), cudaMemcpyDeviceToHost), "b out");
        expect(a == b, "span down == m1 down (rank " + std::to_string(rank) + ", tokens " + std::to_string(tokens) +
                           (mx ? ", mx)" : ")"));
        static_cast<void>(stage_bytes);
      }
    }
  cudaStreamDestroy(stream);
}

// ---- 4. the plugin entry on four threads ----------------------------------
struct Loopback {
  std::mutex mutex;
  std::condition_variable changed;
  int arrived{}, generation{};
  std::array<void*, kWorld> outputs{};
  std::array<std::size_t, kWorld> counts{};
  std::size_t calls{};
  bool meet() {
    std::unique_lock lock(mutex);
    const int current = generation;
    if (++arrived == static_cast<int>(kWorld)) {
      arrived = 0;
      ++generation;
      changed.notify_all();
      return true;
    }
    return changed.wait_for(lock, std::chrono::seconds(60), [&] { return generation != current; });
  }
};
struct Peer {
  Loopback* loopback{};
  std::uint32_t rank{};
};
// In place, as NCCL: rank r's `count` floats at output + r * count.
bool loopback_gather(void* opaque, const void* input, void* output, std::size_t count, void* stream) noexcept {
  auto* peer = static_cast<Peer*>(opaque);
  auto& loop = *peer->loopback;
  if (input != static_cast<const float*>(output) + peer->rank * count ||
      cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) != cudaSuccess)
    return false;
  {
    const std::lock_guard lock(loop.mutex);
    loop.outputs[peer->rank] = output;
    loop.counts[peer->rank] = count;
    ++loop.calls;
  }
  if (!loop.meet()) return false;
  bool copied = true;
  for (std::uint32_t other = 0; other < kWorld; ++other)
    if (other != peer->rank)
      copied = copied && loop.counts[other] == count &&
               cudaMemcpyAsync(static_cast<float*>(output) + other * count,
                               static_cast<const float*>(loop.outputs[other]) + other * count, count * sizeof(float),
                               cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)) == cudaSuccess;
  // A device-to-device cudaMemcpy may return before the copy completes: finish
  // it before the peers may reuse their buffers.
  copied = cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) == cudaSuccess && copied;
  return loop.meet() && copied;
}
bool loopback_side_gather(void* opaque, void* const* outputs, const std::size_t* counts, std::size_t n,
                          void* stream) noexcept {
  for (std::size_t i = 0; i < n; ++i)
    if (!loopback_gather(opaque, static_cast<float*>(outputs[i]) + static_cast<Peer*>(opaque)->rank * counts[i],
                         outputs[i], counts[i], stream))
      return false;
  return true;
}

// The shared Expert's FP8 operands and the replicated reference (the shared
// node's M=1 twins: act_quant, FP8 GEMV, glue SwiGLU twin, act_quant, GEMV).
struct SharedExpert {
  Buf w1{2304 * 5120}, w3{2304 * 5120}, w2{5120 * 2304}, s1{72 * 160}, s3{72 * 160}, s2{160 * 72};
  SharedExpert() {
    std::vector<unsigned char> host(2304 * 5120);
    std::uint64_t state = 0x5a4ed;
    auto fill = [&](Buf& buffer, std::size_t bytes, bool scale) {
      for (std::size_t i = 0; i < bytes; ++i) {
        const auto v = mix(state++);
        host[i] = scale ? static_cast<unsigned char>(118 + v % 8)                 // UE8M0 2^-9 .. 2^-2
                        : static_cast<unsigned char>((v & 0x7f) == 0x7f ? 0x3c : v);  // E4M3, no NaN codes
      }
      check(cudaMemcpy(buffer.data, host.data(), bytes, cudaMemcpyHostToDevice), "shared fill");
    };
    fill(w1, w1.bytes, false);
    fill(w3, w3.bytes, false);
    fill(w2, w2.bytes, false);
    fill(s1, s1.bytes, true);
    fill(s3, s3.bytes, true);
    fill(s2, s2.bytes, true);
  }
  nv::RoutedColsplitShared view(void* output) const {
    return {w1.data, s1.data, w2.data, s2.data, w3.data, s3.data, output};
  }
  std::vector<std::uint16_t> reference(const Fixture& f, std::size_t tokens) const {
    Buf xq(5120), xs(256), gate(2304 * 2), up(2304 * 2), h(2304 * 2), hq(2304), hs(256), out(5120 * 2);
    std::vector<std::uint16_t> result(tokens * 5120);
    for (std::size_t t = 0; t < tokens; ++t) {
      check(mirage_v41_act_quant(f.x.as<__nv_bfloat16>() + t * kHidden, xq.data, xs.data, 1, 5120, nullptr), "x quant");
      check(mirage_deepseek_v41_fp8_gemv_m1(xq.data, w1.data, gate.data, xs.data, s1.data, 2304, 5120, nullptr), "w1");
      check(mirage_deepseek_v41_fp8_gemv_m1(xq.data, w3.data, up.data, xs.data, s3.data, 2304, 5120, nullptr), "w3");
      check(mirage_v41_prefill_swiglu_probe(gate.as<std::uint16_t>(), up.as<std::uint16_t>(), nullptr,
                                            h.as<std::uint16_t>(), 2304, nullptr),
            "swiglu");
      check(mirage_v41_act_quant(h.data, hq.data, hs.data, 1, 2304, nullptr), "h quant");
      check(mirage_deepseek_v41_fp8_gemv_m1(hq.data, w2.data, out.data, hs.data, s2.data, 5120, 2304, nullptr), "w2");
      check(cudaMemcpy(result.data() + t * 5120, out.data, 5120 * 2, cudaMemcpyDeviceToHost), "shared out");
    }
    return result;
  }
};

void test_plugin(Fixture& f, Reference& ref) {
  Loopback loopback;
  std::array<Peer, kWorld> peers{};
  std::array<nv::ActivationInput, kWorld> activations{};
  for (std::uint32_t r = 0; r < kWorld; ++r) {
    peers[r] = {&loopback, r};
    activations[r].tensor_parallel_world = kWorld;
    activations[r].tensor_parallel_rank = r;
    activations[r].tensor_parallel_opaque = &peers[r];
    activations[r].all_gather_fp32 = &loopback_gather;
  }
  const auto& plugin = nv::nvfp4_colsplit4_routed_plugin();
  constexpr std::size_t capacity = 16;
  Node node(c4::kernel_id, capacity);
  const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
  const SharedExpert shared;
  std::array<std::unique_ptr<Buf>, kWorld> outs, wss, shared_outs;
  std::array<cudaStream_t, kWorld> streams{};
  for (std::uint32_t r = 0; r < kWorld; ++r) {
    outs[r] = std::make_unique<Buf>(capacity * kHidden * 4);
    shared_outs[r] = std::make_unique<Buf>(capacity * kHidden * 2);
    wss[r] = std::make_unique<Buf>(capacity * kNodeWorkspace);
    check(cudaStreamCreate(&streams[r]), "stream");
  }
  const auto counts = group_counts();
  for (const bool side : {false, true})
    for (const bool sync : {true, false}) {
      std::array<void*, kWorld> instances{};
      for (std::uint32_t r = 0; r < kWorld; ++r) {
        activations[r].side_gather_fp32 = side ? &loopback_side_gather : nullptr;
        Env finite("MIRAGE_V41_NVFP4_SYNC_FINITE", sync ? "1" : "0");
        const auto package = nv::nvfp4_colsplit4_package_descriptor(r, capacity);
        const char* reason = nullptr;
        instances[r] = plugin.create(&activations[r], &package, &reason);
        if (instances[r] == nullptr || !plugin.validate_node(instances[r], &node.node, &domain, &reason)) std::exit(5);
      }
      for (const auto kind : {Fixture::random_x, Fixture::nan_x, Fixture::random_x})
        for (const std::size_t tokens : {std::size_t{1}, std::size_t{2}, std::size_t{8}, std::size_t{16}})
          for (const bool fused : {false, true}) {
            if (quick && tokens == 16 && !fused) continue;
            f.set_inputs(kind);
            std::vector<std::array<std::uint32_t, 6>> experts(tokens);
            std::vector<std::vector<float>> expected(tokens);
            bool ref_bad = false;
            for (std::size_t t = 0; t < tokens; ++t) {
              experts[t] = experts_for(counts[(t * 31 + tokens) % counts.size()], static_cast<unsigned>(t % 3));
              bool bad = false;
              expected[t] = ref.run(f, t, experts[t], bad);
              ref_bad = ref_bad || bad;
            }
            const auto shared_expected = fused ? shared.reference(f, tokens) : std::vector<std::uint16_t>{};
            std::array<mirage::KernelStatusV1, kWorld> status{};
            const auto launch_rank = [&](std::uint32_t r) {
              check(cudaMemset(outs[r]->data, 0x5a, capacity * kHidden * 4), "out");
              check(cudaMemset(shared_outs[r]->data, 0x5a, capacity * kHidden * 2), "shared out");
              // Bindings in a scrambled order: the launch restores expert order per token.
              std::vector<mirage::RoutedExpertBindingV1> routes(tokens * 6);
              std::vector<std::uint32_t> ordinals(tokens * 6);
              for (std::size_t i = 0; i < tokens * 6; ++i) {
                const std::size_t ordinal = (i * 7 + 3) % (tokens * 6);
                const std::size_t t = ordinal / 6, slot = ordinal % 6;
                routes[i] = {0, experts[t][slot], i, 1, f.part[r][block_of(t, static_cast<unsigned>(slot))]->data,
                             c4::slot_bytes};
                ordinals[i] = static_cast<std::uint32_t>(ordinal);
              }
              const auto shared_view = shared.view(shared_outs[r]->data);
              nv::RoutedColsplitLaunch request{&node.node, &domain, routes.data(), ordinals.data(), tokens * 6, tokens,
                  f.x.data, f.weights.data, outs[r]->data, wss[r]->data, capacity * kNodeWorkspace, streams[r]};
              request.shared = fused ? &shared_view : nullptr;
              status[r] = nv::launch_nvfp4_colsplit(instances[r], request);
              check(cudaStreamSynchronize(streams[r]), "launch");
            };
            std::vector<std::thread> threads;
            for (std::uint32_t r = 1; r < kWorld; ++r) threads.emplace_back(launch_rank, r);
            launch_rank(0);
            for (auto& thread : threads) thread.join();
            const std::string what = std::string("plugin tokens ") + std::to_string(tokens) + (fused ? " fused" : "") +
                                     (side ? " side" : "") + (sync ? " sync" : " deferred") + " kind " +
                                     std::to_string(kind);
            bool split_bad = false;
            for (std::uint32_t r = 0; r < kWorld; ++r) {
              if (sync)
                expect(status[r] == (ref_bad ? mirage::KernelStatusV1::launch_failure : mirage::KernelStatusV1::success),
                       what + ": status");
              else {
                expect(status[r] == mirage::KernelStatusV1::success, what + ": deferred status");
                split_bad = nv::nvfp4_owner_nonfinite(instances[r]) || split_bad;
              }
              if (status[r] != mirage::KernelStatusV1::success) continue;
              for (std::size_t t = 0; t < tokens; ++t) {
                std::vector<float> row(kHidden);
                check(cudaMemcpy(row.data(), outs[r]->as<float>() + t * kHidden, kHidden * 4, cudaMemcpyDeviceToHost),
                      "row");
                same_bits(row, expected[t], what + " rank " + std::to_string(r) + " token " + std::to_string(t));
              }
              if (fused) {
                std::vector<std::uint16_t> actual(tokens * 5120);
                check(cudaMemcpy(actual.data(), shared_outs[r]->data, actual.size() * 2, cudaMemcpyDeviceToHost),
                      "shared");
                expect(actual == shared_expected, what + ": fused shared == replicated shared, rank " + std::to_string(r));
              }
            }
            if (!sync) expect(split_bad == ref_bad, what + ": deferred nonfinite flag");
          }
      for (auto* instance : instances) plugin.destroy(instance);
    }
  for (auto stream : streams) cudaStreamDestroy(stream);
}

}  // namespace

int main(int argc, char** argv) {
  quick = argc == 2 && std::strcmp(argv[1], "--quick") == 0;
  if (argc > 2 || (argc == 2 && !quick)) {
    std::fputs("usage: mirage_deepseek_v41_nvfp4_colsplit4_test [--quick]\n", stderr);
    return 2;
  }
  check(cudaSetDevice(0), "device");
  test_contract();
  Fixture fixture;
  Reference reference;
  M1 m1;
  test_m1(fixture, reference, m1);
  test_spans(fixture);
  test_plugin(fixture, reference);
  if (failures != 0) {
    std::fprintf(stderr, "mirage_deepseek_v41_nvfp4_colsplit4_test: %d failures\n", failures);
    return 1;
  }
  std::printf("mirage_deepseek_v41_nvfp4_colsplit4_test: PASS%s\n", quick ? " (quick)" : "");
  return 0;
}

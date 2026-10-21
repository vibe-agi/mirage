// Zero-tolerance GPU gate of the served TP4 FFN: the official MXFP4 routed
// experts in the colsplit4 layout (mxfp4_colsplit.hpp) with the shared Expert
// fused, decode and layer-major prefill, on one GPU with four ranks in
// lockstep on host threads (loopback all-gathers).
//
// Reference (independent of every colsplit code path): the admitted EP2 MXFP4
// owner entry over the FULL blocks, launch_routed_owner_subset on a
// routed_plugin() instance created with MIRAGE_V41_AOT_FP4_GEMM=1 (the AOT
// gemm_up / gemm_down / quant / glue cubins), once per routed group g
// (experts [96 g, +96), owner g / 2), P_g FP32 from +0; then
// y = fl(fl(fl(P_0 + P_1) + P_2) + P_3). The shared Expert's reference is the
// replicated chain of the decode twins (act_quant, FP8 GEMV, glue SwiGLU twin,
// act_quant, FP8 GEMV) over the whole shared Expert.
//
//   --decode  (default with --prefill): the Plugin's direct and generic
//             entries, tokens 1 / 2 / 8 / 16 (spans and capacities), routed
//             only and with the fused shared Expert, random / zero /
//             subnormal / NaN / Inf inputs, route distributions over all 84
//             splits of six routes into four groups; outputs of every rank.
//   --prefill rows 1, 2, 8, 16, 17, 513 (every row) and 4096 (sampled) of the
//             V6 colsplit4 context (mxfp4 backend): gathered y == decode
//             reference row (contract R) and finish() == bf16(y + shared).
//   --checkpoint DIR --layer L: the experts and shared Expert of layer L of
//             the official checkpoint (DIR: DeepSeek-V4.1-Flash-1017, read
//             from its safetensors) instead of random blocks.
//   --quick   fewer cases.
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "prefill_colsplit_waves_v41.hpp"
#include "prefill_ffn_v41.cuh"

#include <cuda.h>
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
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void* a, const void* b, void* c,
                                                       const void* scales_a, const void* scales_b,
                                                       int n, int k, cudaStream_t stream);

namespace {

namespace nv = mirage::backends::deepseek_v41_ffn;
namespace mx = mirage::backends::deepseek_v41_ffn::mxfp4_colsplit4;
constexpr int kWorld = 4, kHidden = 5120, kInter = 2304, kTopK = 6;
constexpr std::size_t kFullBlock = mx::full_block_bytes, kEp2Workspace = 52'480;
constexpr std::size_t kTokenWorkspace = nv::mxfp4_colsplit4_workspace_bytes_per_token;

int failures = 0;
bool quick = false;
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
  std::size_t bytes{};
  explicit Device(std::size_t size) : bytes(size) {
    check(cudaMalloc(&allocation, size + 4095), "cudaMalloc");
    data = reinterpret_cast<unsigned char*>((reinterpret_cast<std::uintptr_t>(allocation) + 4095) & ~std::uintptr_t{4095});
    check(cudaMemset(data, 0, size), "cudaMemset");
  }
  ~Device() { cudaFree(allocation); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  template <class T> T* as() const { return reinterpret_cast<T*>(data); }
};

std::uint64_t mix(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

// ---- official checkpoint (safetensors) ----------------------------------------
struct Checkpoint {
  std::string dir;
  std::string index;
  explicit Checkpoint(std::string d) : dir(std::move(d)) {
    std::ifstream in(dir + "/model.safetensors.index.json");
    std::stringstream ss;
    ss << in.rdbuf();
    index = ss.str();
    if (index.empty()) {
      std::fprintf(stderr, "cannot read %s/model.safetensors.index.json\n", dir.c_str());
      std::exit(3);
    }
  }
  // The raw bytes of tensor `name` (header search, no JSON library).
  std::vector<unsigned char> tensor(const std::string& name) const {
    const auto key = "\"" + name + "\"";
    auto at = index.find(key);
    if (at == std::string::npos) throw std::runtime_error("tensor not in index: " + name);
    at = index.find('"', index.find(':', at + key.size()) + 1);
    const auto file = index.substr(at + 1, index.find('"', at + 1) - at - 1);
    std::ifstream in(dir + "/" + file, std::ios::binary);
    std::uint64_t header_bytes = 0;
    in.read(reinterpret_cast<char*>(&header_bytes), 8);
    std::string header(header_bytes, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_bytes));
    auto entry = header.find(key);
    if (entry == std::string::npos) throw std::runtime_error("tensor not in shard: " + name);
    const auto offsets = header.find("\"data_offsets\"", entry);
    const auto open = header.find('[', offsets);
    std::size_t begin = 0, end = 0;
    std::sscanf(header.c_str() + open, "[%zu,%zu]", &begin, &end);
    std::vector<unsigned char> bytes(end - begin);
    in.seekg(static_cast<std::streamoff>(8 + header_bytes + begin));
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("short read: " + name);
    return bytes;
  }
};

// Every expert id the cases use: the decode distributions (offsets 0, 17,
// 33, 60, 81, 95 of each 96-expert group) and the prefill pool.
std::vector<std::uint32_t> used_experts() {
  std::vector<std::uint32_t> ids;
  for (std::uint32_t g = 0; g < 4; ++g) {
    for (const std::uint32_t o : {0U, 17U, 33U, 60U, 81U, 95U}) ids.push_back(96 * g + o);
    for (std::uint32_t i = 0; i < 8; ++i) ids.push_back(96 * g + (i == 7 ? 95 : i * 11 + i % 3));
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

// ---- the fixture: one full MXFP4 block per used expert, its four rank cuts,
// the shared Expert (random, or the official checkpoint's layer L).
struct Fixture {
  std::map<std::uint32_t, std::size_t> index;
  std::vector<std::unique_ptr<Device>> full;
  std::array<std::vector<std::unique_ptr<Device>>, kWorld> part;
  Device w1{2304 * 5120}, w3{2304 * 5120}, w2{5120 * 2304}, s1{72 * 160}, s3{72 * 160}, s2{160 * 72};
  std::string source = "random";
  const void* full_block(std::uint32_t expert) const { return full.at(index.at(expert))->data; }
  const void* part_block(int rank, std::uint32_t expert) const { return part[rank].at(index.at(expert))->data; }
  Fixture(const Checkpoint* checkpoint, int layer) {
    std::vector<unsigned char> host(kFullBlock);
    for (const std::uint32_t expert : used_experts()) {
      const std::size_t b = full.size();
      index[expert] = b;
      if (checkpoint != nullptr) {
        // The layer's expert: w1, w1 scale, w2, w2 scale, w3, w3 scale (the full block's order).
        const std::string prefix = "layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(expert) + ".";
        const char* names[6] = {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale"};
        for (std::size_t v = 0; v < 6; ++v) {
          const auto bytes = checkpoint->tensor(prefix + names[v]);
          if (bytes.size() != mx::full_view_bytes(v)) throw std::runtime_error("unexpected tensor size");
          std::memcpy(host.data() + mx::full_offset(v), bytes.data(), bytes.size());
        }
      } else {
        std::uint64_t state = 0x7e4f0000ULL + static_cast<std::uint64_t>(b) * 0x10000ULL;
        for (std::size_t v = 0; v < 6; ++v)
          for (std::size_t i = 0; i < mx::full_view_bytes(v); ++i) {
            const auto r = mix(state++);
            host[mx::full_offset(v) + i] = mx::view_scale(v) ? static_cast<unsigned char>(116 + r % 8)
                                                            : static_cast<unsigned char>(r);
          }
      }
      full.push_back(std::make_unique<Device>(kFullBlock));
      check(cudaMemcpy(full[b]->data, host.data(), kFullBlock, cudaMemcpyHostToDevice), "full block");
      for (std::uint32_t r = 0; r < kWorld; ++r) {
        const auto cut = mx::cut(host.data(), r);
        part[r].push_back(std::make_unique<Device>(mx::slot_bytes));
        check(cudaMemcpy(part[r][b]->data, cut.data(), cut.size(), cudaMemcpyHostToDevice), "rank block");
      }
    }
    if (checkpoint != nullptr) {
      source = "checkpoint layer " + std::to_string(layer);
      const std::string prefix = "layers." + std::to_string(layer) + ".ffn.shared_experts.";
      const std::pair<const char*, Device*> tensors[6] = {{"w1.weight", &w1}, {"w1.scale", &s1}, {"w2.weight", &w2},
                                                          {"w2.scale", &s2}, {"w3.weight", &w3}, {"w3.scale", &s3}};
      for (const auto& [name, buffer] : tensors) {
        const auto bytes = checkpoint->tensor(prefix + name);
        if (bytes.size() != buffer->bytes) throw std::runtime_error("unexpected shared tensor size");
        check(cudaMemcpy(buffer->data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "shared");
      }
    } else {
      std::uint64_t state = 0x5a4edULL;
      for (Device* buffer : {&w1, &w3, &w2, &s1, &s3, &s2}) {
        const bool scale = buffer == &s1 || buffer == &s2 || buffer == &s3;
        std::vector<unsigned char> bytes(buffer->bytes);
        for (auto& byte : bytes) {
          const auto v = mix(state++);
          byte = scale ? static_cast<unsigned char>(118 + v % 8) : static_cast<unsigned char>((v & 0x7f) == 0x7f ? 0x3c : v);
        }
        check(cudaMemcpy(buffer->data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "shared");
      }
    }
  }
  const void* shared_operand(int i) const {
    const Device* views[6] = {&w1, &s1, &w2, &s2, &w3, &s3};
    return views[i]->data;
  }
};

// ---- the EP2 MXFP4 reference (AOT cubins through the admitted owner entry)
struct Reference {
  std::array<mirage::TensorViewDescriptor, 6> views{};
  mirage::PackageKernelDescriptor package{};
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{};
  mirage::RuntimeTensorDescriptorV1 output{};
  mirage::ResidentNodeDescriptorV1 node{};
  mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
  nv::ActivationInput activation{};
  void* instance{};
  Device workspace{kEp2Workspace}, partials{4 * kHidden * 4}, hidden{kHidden * 2}, weights{256};
  cudaStream_t stream{};
  Reference() {
    using mirage::ScalarType;
    constexpr std::array<const char*, 6> roles{"w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
                                               "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
    constexpr std::array<std::int64_t, 6> rows{kInter, kInter, kHidden, kHidden, kInter, kInter};
    constexpr std::array<std::int64_t, 6> columns{kHidden, 160, kInter, 72, kHidden, 160};
    for (std::size_t i = 0; i < 6; ++i)
      views[i] = {roles[i], mx::full_offset(i), mx::full_view_bytes(i),
                  i % 2 == 0 ? ScalarType::nvfp4_packed : ScalarType::uint8, 2, {rows[i], columns[i], 0, 0},
                  {columns[i], 1, 0, 0}};
    package = {"deepseek_v41.fp4_routed_expert.v1", "sm_121", "fp4-e2m1-ue8m0-group32-v1", kFullBlock,
               kEp2Workspace, views.data(), views.size(), 4096, 1};
    inputs[0] = {"hidden", kHidden * 2, ScalarType::bf16, 2, {1, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    inputs[1] = {"ids", 24, ScalarType::int32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    inputs[2] = {"weights", 24, ScalarType::fp32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}};
    output = {"output", kHidden * 4, ScalarType::fp32, 2, {1, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    node = {"layer.0.ffn.experts", "deepseek_v41.fp4_routed_expert.v1", "sm_121", kEp2Workspace, 256,
            inputs.data(), inputs.size(), &output, 1, nullptr, 0, nullptr, 0};
    CUcontext context{};
    if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) std::exit(4);
    static const int anchor = 0;
    activation.expected_context = context;
    activation.context_owner = std::shared_ptr<const void>(&anchor, [](const void*) {});
    setenv("MIRAGE_V41_AOT_FP4_GEMM", "1", 1);  // the admitted cubins, not the twin
    const char* reason = nullptr;
    instance = nv::routed_plugin().create(&activation, &package, &reason);
    unsetenv("MIRAGE_V41_AOT_FP4_GEMM");
    if (instance == nullptr) {
      std::fprintf(stderr, "EP2 reference create: %s\n", reason ? reason : "?");
      std::exit(4);
    }
    check(cudaStreamCreate(&stream), "stream");
  }
  ~Reference() {
    nv::routed_plugin().destroy(instance);
    cudaStreamDestroy(stream);
  }
  // One token: hidden BF16 [5120], its 6 route weights and expert ids.
  std::vector<float> run(const Fixture& f, const void* x, const float* route_weights,
                         const std::array<std::uint32_t, 6>& experts, bool& nonfinite) {
    check(cudaMemcpyAsync(hidden.data, x, kHidden * 2, cudaMemcpyDeviceToDevice, stream), "hidden");
    check(cudaMemcpyAsync(weights.data, route_weights, 24, cudaMemcpyDeviceToDevice, stream), "weights");
    float* p = partials.as<float>();
    for (std::uint32_t g = 0; g < kWorld; ++g) {
      std::array<mirage::RoutedExpertBindingV1, 6> routes{};
      std::array<std::uint32_t, 6> ordinals{}, ids{};
      std::size_t count = 0;
      for (std::uint32_t o = 0; o < 6; ++o) {  // ascending ordinals
        if (experts[o] / 96 != g) continue;
        routes[count] = {0, experts[o], static_cast<std::size_t>(experts[o]), 1, f.full_block(experts[o]), kFullBlock};
        ordinals[count] = o;
        ids[count] = experts[o];
        ++count;
      }
      nv::RoutedOwnerSubsetLaunch request{};
      request.descriptor = &node;
      request.domain = &domain;
      request.routes = routes.data();
      request.ordinals = ordinals.data();
      request.expected_expert_ids = ids.data();
      request.route_count = count;
      request.tokens = 1;
      request.owner = g / 2;
      request.hidden = hidden.data;
      request.route_weights = weights.data;
      request.partial = p + g * kHidden;
      request.workspace = workspace.data;
      request.workspace_bytes = kEp2Workspace;
      request.stream = stream;
      if (nv::launch_routed_owner_subset(instance, request) != mirage::KernelStatusV1::success) {
        std::fprintf(stderr, "EP2 reference launch failed\n");
        std::exit(4);
      }
    }
    check(cudaStreamSynchronize(stream), "reference");
    std::vector<float> host(4 * kHidden), y(kHidden);
    check(cudaMemcpy(host.data(), p, host.size() * 4, cudaMemcpyDeviceToHost), "partials");
    nonfinite = false;
    for (int c = 0; c < kHidden; ++c) {
      float sum = host[c];
      for (int g = 0; g < kWorld; ++g) nonfinite = nonfinite || !std::isfinite(host[g * kHidden + c]);
      for (int g = 1; g < kWorld; ++g) sum = sum + host[g * kHidden + c];  // R4: one RN add each
      y[c] = sum;
    }
    return y;
  }
  // The replicated shared Expert of one token (the decode twins' chain).
  std::vector<std::uint16_t> shared(const Fixture& f, const void* x) {
    Device xq(5120), xs(256), gate(2304 * 2), up(2304 * 2), h(2304 * 2), hq(2304), hs(256), out(5120 * 2);
    check(mirage_v41_act_quant(x, xq.data, xs.data, 1, 5120, stream), "x quant");
    check(mirage_deepseek_v41_fp8_gemv_m1(xq.data, f.w1.data, gate.data, xs.data, f.s1.data, 2304, 5120, stream), "w1");
    check(mirage_deepseek_v41_fp8_gemv_m1(xq.data, f.w3.data, up.data, xs.data, f.s3.data, 2304, 5120, stream), "w3");
    check(mirage_v41_prefill_swiglu_probe(gate.as<std::uint16_t>(), up.as<std::uint16_t>(), nullptr,
                                          h.as<std::uint16_t>(), 2304, stream),
          "swiglu");
    check(mirage_v41_act_quant(h.data, hq.data, hs.data, 1, 2304, stream), "h quant");
    check(mirage_deepseek_v41_fp8_gemv_m1(hq.data, f.w2.data, out.data, hs.data, f.s2.data, 5120, 2304, stream), "w2");
    std::vector<std::uint16_t> result(5120);
    check(cudaMemcpyAsync(result.data(), out.data, 5120 * 2, cudaMemcpyDeviceToHost, stream), "shared out");
    check(cudaStreamSynchronize(stream), "shared");
    return result;
  }
};

bool same_bits(const void* a, const void* b, std::size_t bytes, const std::string& what) {
  if (std::memcmp(a, b, bytes) == 0) return true;
  for (std::size_t i = 0; i < bytes / 4; ++i)
    if (std::memcmp(static_cast<const char*>(a) + 4 * i, static_cast<const char*>(b) + 4 * i, 4) != 0) {
      std::fprintf(stderr, "mismatch (%s) at word %zu\n", what.c_str(), i);
      break;
    }
  expect(false, what);
  return false;
}

// Nonfinite inputs: the admitted cubins and the twins agree on which outputs
// are NaN, but NaN payloads are not part of the gated contract, so those
// cases compare NaN-ness and the finite values' bits.
bool same_values(const float* a, const float* b, std::size_t count, const std::string& what) {
  for (std::size_t i = 0; i < count; ++i) {
    const bool nan_a = std::isnan(a[i]), nan_b = std::isnan(b[i]);
    if (nan_a != nan_b || (!nan_a && std::memcmp(a + i, b + i, 4) != 0)) {
      std::fprintf(stderr, "mismatch (%s) at column %zu: %.9g vs %.9g\n", what.c_str(), i, a[i], b[i]);
      expect(false, what);
      return false;
    }
  }
  return true;
}

// ---- loopback all-gather of the four ranks (in place, as NCCL) ---------------
struct Exchange {
  std::mutex mutex;
  std::condition_variable changed;
  void* data[kWorld]{};
  std::size_t words[kWorld]{};
  int arrived{};
  std::uint64_t round{};
  bool meet(std::unique_lock<std::mutex>& lock) {
    const auto current = round;
    if (++arrived == kWorld) {
      arrived = 0;
      ++round;
      changed.notify_all();
      return true;
    }
    return changed.wait_for(lock, std::chrono::seconds(120), [&] { return round != current; });
  }
  // This rank's words at data + rank * words; the peers' are copied in.
  bool gather(int rank, void* data, std::size_t count, cudaStream_t stream) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    std::unique_lock lock(mutex);
    this->data[rank] = data;
    words[rank] = count;
    if (!meet(lock)) return false;
    bool ok = true;
    void* sources[kWorld];
    for (int r = 0; r < kWorld; ++r) {
      ok = ok && words[r] == count;
      sources[r] = this->data[r];
    }
    lock.unlock();
    // On this rank's stream, then synchronized: a device-to-device cudaMemcpy
    // may return before the copy completes, and neither this rank's next
    // kernels (non-blocking stream) nor the peers' next writes to their source
    // buffers (released by the second meet) may overlap it.
    for (int other = 0; other < kWorld && ok; ++other)
      if (other != rank)
        ok = cudaMemcpyAsync(static_cast<unsigned char*>(data) + static_cast<std::size_t>(other) * count * 4,
                             static_cast<const unsigned char*>(sources[other]) + static_cast<std::size_t>(other) * count * 4,
                             count * 4, cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
    ok = cudaStreamSynchronize(stream) == cudaSuccess && ok;
    lock.lock();
    return meet(lock) && ok;
  }
};
struct Peer {
  Exchange* exchange;
  int rank;
  int gathers{};
};
bool plugin_gather(void* opaque, const void* input, void* output, std::size_t count, void* stream) noexcept {
  auto* peer = static_cast<Peer*>(opaque);
  if (input != static_cast<const float*>(output) + peer->rank * count) return false;
  ++peer->gathers;
  return peer->exchange->gather(peer->rank, output, count, static_cast<cudaStream_t>(stream));
}
bool plugin_side_gather(void* opaque, void* const* outputs, const std::size_t* counts, std::size_t n,
                        void* stream) noexcept {
  auto* peer = static_cast<Peer*>(opaque);
  for (std::size_t i = 0; i < n; ++i)
    if (!peer->exchange->gather(peer->rank, outputs[i], counts[i], static_cast<cudaStream_t>(stream))) return false;
  ++peer->gathers;
  return true;
}
int prefill_gather(void* opaque, void* data, std::size_t words, cudaStream_t stream) {
  auto* peer = static_cast<Peer*>(opaque);
  ++peer->gathers;
  return peer->exchange->gather(peer->rank, data, words, stream) ? 1 : 0;
}

std::vector<std::array<unsigned, 4>> group_counts() {
  std::vector<std::array<unsigned, 4>> all;
  for (unsigned a = 0; a <= 6; ++a)
    for (unsigned b = 0; a + b <= 6; ++b)
      for (unsigned c = 0; a + b + c <= 6; ++c) all.push_back({a, b, c, 6 - a - b - c});
  return all;
}
// Six distinct expert ids with counts[g] in group g, in a top-k order unlike id order.
std::array<std::uint32_t, 6> experts_for(const std::array<unsigned, 4>& counts, unsigned twist) {
  std::array<std::uint32_t, 6> chosen{};
  unsigned at = 0;
  constexpr std::uint32_t offsets[6] = {0, 95, 17, 60, 33, 81};
  for (unsigned g = 0; g < 4; ++g)
    for (unsigned i = 0; i < counts[g]; ++i) chosen[at++] = 96 * g + offsets[(i + twist) % 6];
  constexpr std::array<unsigned, 6> shuffle{3, 0, 5, 1, 4, 2};
  std::array<std::uint32_t, 6> by_ordinal{};
  for (unsigned o = 0; o < 6; ++o) by_ordinal[o] = chosen[shuffle[(o + twist) % 6]];
  return by_ordinal;
}

// ---- decode -------------------------------------------------------------------
struct DecodeNode {
  std::array<mirage::RuntimeTensorDescriptorV1, 3> inputs{};
  std::array<mirage::RuntimeTensorDescriptorV1, 2> outputs{};
  std::array<mirage::ResidentOperandDescriptorV1, 6> operands{};
  mirage::ResidentNodeDescriptorV1 node{};
  explicit DecodeNode(std::size_t capacity) {
    using mirage::ScalarType;
    const auto rows = static_cast<std::int64_t>(capacity);
    inputs[0] = {"ffn_input", capacity * kHidden * 2, ScalarType::bf16, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    inputs[1] = {"route_ids", capacity * 24, ScalarType::int32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    inputs[2] = {"route_weights", capacity * 24, ScalarType::fp32, 2, {rows, 6, 0, 0}, {6, 1, 0, 0}};
    outputs[0] = {"routed", capacity * kHidden * 4, ScalarType::fp32, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    outputs[1] = {"shared", capacity * kHidden * 2, ScalarType::bf16, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    constexpr std::array<std::int64_t, 6> r{2304, 72, 5120, 160, 2304, 72}, c{5120, 160, 2304, 72, 5120, 160};
    for (std::size_t i = 0; i < 6; ++i)
      operands[i] = {"layer.0.shared", 0, static_cast<std::size_t>(r[i] * c[i]),
                     i % 2 == 0 ? ScalarType::fp8_e4m3 : ScalarType::uint8, 2, {r[i], c[i], 0, 0}, {c[i], 1, 0, 0}};
    node = {"layer.0.ffn.experts", mx::kernel_id, "sm_121", capacity * kTokenWorkspace, 256, inputs.data(),
            inputs.size(), outputs.data(), outputs.size(), nullptr, 0, operands.data(), operands.size()};
  }
};

void test_contract() {
  const auto& plugin = nv::mxfp4_colsplit4_routed_plugin();
  expect(std::strcmp(plugin.plugin_id, "mirage.deepseek_v41.mxfp4.colsplit4.v1") == 0 && plugin.kernel_count == 1 &&
             std::strcmp(plugin.kernel_ids[0], mx::kernel_id) == 0,
         "plugin identity");
  const char* reason = nullptr;
  nv::ActivationInput activation{};
  activation.tensor_parallel_world = 4;
  activation.all_gather_fp32 = [](void*, const void*, void*, std::size_t, void*) noexcept { return false; };
  for (std::uint32_t r = 0; r < kWorld; ++r) {
    const auto package = nv::mxfp4_colsplit4_package_descriptor(r, 16);
    expect(plugin.validate_package(&package, &reason) && package.slot_bytes == mx::slot_bytes &&
               package.workspace_bytes_per_token == kTokenWorkspace,
           "package admitted");
    for (std::size_t v = 0; v < 6; ++v)
      expect(package.views[v].offset == mx::view_offset(v, r) && package.views[v].bytes == mx::view_bytes(v, r),
             "package view");
    activation.tensor_parallel_rank = r;
    void* instance = plugin.create(&activation, &package, &reason);
    expect(instance != nullptr, "create on its rank");
    if (instance != nullptr) {
      const DecodeNode node(16);
      const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
      expect(plugin.validate_node(instance, &node.node, &domain, &reason), "M2's TP4 node admitted");
      plugin.destroy(instance);
    }
    activation.tensor_parallel_rank = (r + 2) % 4;
    reason = nullptr;
    expect(plugin.create(&activation, &package, &reason) == nullptr && reason != nullptr,
           "a rank refuses the other rank pair's package");
  }
  auto bad = nv::mxfp4_colsplit4_package_descriptor(0, 16);
  bad.slot_bytes = kFullBlock;
  expect(!plugin.validate_package(&bad, &reason), "refuses the full block slot");
  activation.tensor_parallel_world = 2;
  activation.tensor_parallel_rank = 0;
  const auto package = nv::mxfp4_colsplit4_package_descriptor(0, 16);
  expect(plugin.create(&activation, &package, &reason) == nullptr, "refuses world 2");
}

struct Inputs {
  Device x{16 * kHidden * 2}, weights{16 * 6 * 4};
  std::vector<__nv_bfloat16> host_x = std::vector<__nv_bfloat16>(16 * kHidden);
  std::array<float, 96> host_weights{};
  std::uint64_t state = 0x7e4c0157ULL;
  float uniform(float low, float high) { return low + (high - low) * static_cast<float>(mix(state++) >> 40) / 16777216.f; }
  enum Kind { random_x, zero_x, subnormal_x, nan_x, inf_x, nan_weight };
  void set(Kind kind) {
    for (std::size_t i = 0; i < host_x.size(); ++i) {
      float value = uniform(-2.f, 2.f);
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

void test_decode(const Fixture& f, Reference& ref) {
  const auto& plugin = nv::mxfp4_colsplit4_routed_plugin();
  constexpr std::size_t capacity = 16;
  const DecodeNode node(capacity);
  const mirage::RoutedDomainDescriptorV1 domain{0, 0, 384, 6};
  Inputs in;
  const auto counts = group_counts();
  for (const bool side : {false, true}) {
    Exchange exchange;
    std::array<Peer, kWorld> peers{{{&exchange, 0}, {&exchange, 1}, {&exchange, 2}, {&exchange, 3}}};
    std::array<nv::ActivationInput, kWorld> activations{};
    std::array<void*, kWorld> instances{};
    std::array<std::unique_ptr<Device>, kWorld> out, shared_out, workspace;
    std::array<cudaStream_t, kWorld> streams{};
    for (int r = 0; r < kWorld; ++r) {
      activations[r].tensor_parallel_world = 4;
      activations[r].tensor_parallel_rank = static_cast<std::uint32_t>(r);
      activations[r].tensor_parallel_opaque = &peers[r];
      activations[r].all_gather_fp32 = &plugin_gather;
      activations[r].side_gather_fp32 = side ? &plugin_side_gather : nullptr;
      const auto package = nv::mxfp4_colsplit4_package_descriptor(static_cast<std::uint32_t>(r), capacity);
      const char* reason = nullptr;
      instances[r] = plugin.create(&activations[r], &package, &reason);
      if (instances[r] == nullptr) std::exit(5);
      out[r] = std::make_unique<Device>(capacity * kHidden * 4);
      shared_out[r] = std::make_unique<Device>(capacity * kHidden * 2);
      workspace[r] = std::make_unique<Device>(capacity * kTokenWorkspace);
      check(cudaStreamCreate(&streams[r]), "stream");
    }
    for (const auto kind : {Inputs::random_x, Inputs::zero_x, Inputs::subnormal_x, Inputs::nan_x, Inputs::inf_x,
                            Inputs::nan_weight})
      for (const std::size_t tokens : {std::size_t{1}, std::size_t{2}, std::size_t{8}, std::size_t{16}})
        for (const int entry : {0, 1, 2}) {  // 0 direct routed only, 1 direct fused, 2 generic (fused)
          if (quick && (kind != Inputs::random_x || tokens == 8)) continue;
          if (kind != Inputs::random_x && tokens > 2) continue;
          in.set(kind);
          const int cases = kind == Inputs::random_x && tokens == 1 && !quick ? static_cast<int>(counts.size()) : 3;
          for (int c = 0; c < cases; ++c) {
            std::vector<std::array<std::uint32_t, 6>> experts(tokens);
            std::vector<std::vector<float>> expected(tokens);
            std::vector<std::vector<std::uint16_t>> expected_shared(tokens);
            bool ref_bad = false;
            for (std::size_t t = 0; t < tokens; ++t) {
              experts[t] = experts_for(counts[(c * 13 + t * 31 + tokens) % counts.size()], static_cast<unsigned>((c + t) % 3));
              bool bad = false;
              expected[t] = ref.run(f, in.x.as<__nv_bfloat16>() + t * kHidden, in.weights.as<float>() + t * 6, experts[t], bad);
              ref_bad = ref_bad || bad;
              if (entry != 0) expected_shared[t] = ref.shared(f, in.x.as<__nv_bfloat16>() + t * kHidden);
            }
            std::array<mirage::KernelStatusV1, kWorld> status{};
            const auto launch_rank = [&](int r) {
              check(cudaMemset(out[r]->data, 0x5a, capacity * kHidden * 4), "out");
              check(cudaMemset(shared_out[r]->data, 0x5a, capacity * kHidden * 2), "shared out");
              std::vector<mirage::RoutedExpertBindingV1> routes(tokens * 6);
              std::vector<std::uint32_t> ordinals(tokens * 6);
              for (std::size_t i = 0; i < tokens * 6; ++i) {
                // The generic entry takes routes in ordinal order; the direct one any order.
                const std::size_t ordinal = entry == 2 ? i : (i * 7 + 3) % (tokens * 6);
                const auto expert = experts[ordinal / 6][ordinal % 6];
                routes[i] = {0, expert, static_cast<std::size_t>(expert) + 1000 * (ordinal / 6), 1,
                             f.part_block(r, expert), mx::slot_bytes};
                ordinals[i] = static_cast<std::uint32_t>(ordinal);
              }
              if (entry == 2) {
                const void* inputs[] = {in.x.data, nullptr, in.weights.data};
                void* outputs[] = {out[r]->data, shared_out[r]->data};
                const void* operands[6];
                for (int i = 0; i < 6; ++i) operands[i] = f.shared_operand(i);
                const mirage::RoutedExpertLaunchV1 request{&node.node, &domain, routes.data(), routes.size(), inputs,
                                                           outputs, nullptr, operands, workspace[r]->data,
                                                           capacity * kTokenWorkspace, tokens, 0, 0, streams[r]};
                status[r] = plugin.launch(instances[r], &request) == 0 ? mirage::KernelStatusV1::success
                                                                         : mirage::KernelStatusV1::launch_failure;
              } else {
                const nv::RoutedColsplitShared shared{f.shared_operand(0), f.shared_operand(1), f.shared_operand(2),
                                                      f.shared_operand(3), f.shared_operand(4), f.shared_operand(5),
                                                      shared_out[r]->data};
                nv::RoutedColsplitLaunch request{&node.node, &domain, routes.data(), ordinals.data(), tokens * 6, tokens,
                                                 in.x.data, in.weights.data, out[r]->data, workspace[r]->data,
                                                 capacity * kTokenWorkspace, streams[r]};
                request.shared = entry == 1 ? &shared : nullptr;
                status[r] = nv::launch_mxfp4_colsplit4(instances[r], request);
              }
              check(cudaStreamSynchronize(streams[r]), "launch");
            };
            std::vector<std::thread> threads;
            for (int r = 1; r < kWorld; ++r) threads.emplace_back(launch_rank, r);
            launch_rank(0);
            for (auto& thread : threads) thread.join();
            const std::string what = "decode kind " + std::to_string(kind) + " tokens " + std::to_string(tokens) +
                                     " entry " + std::to_string(entry) + (side ? " side" : "") + " case " +
                                     std::to_string(c);
            bool split_bad = false;
            for (int r = 0; r < kWorld; ++r) {
              expect(status[r] == mirage::KernelStatusV1::success, what + ": status");
              split_bad = nv::mxfp4_colsplit4_nonfinite(instances[r]) || split_bad;
              for (std::size_t t = 0; t < tokens; ++t) {
                std::vector<float> row(kHidden);
                check(cudaMemcpy(row.data(), out[r]->as<float>() + t * kHidden, kHidden * 4, cudaMemcpyDeviceToHost), "row");
                const std::string label = what + " rank " + std::to_string(r) + " token " + std::to_string(t);
                if (kind == Inputs::nan_x || kind == Inputs::inf_x || kind == Inputs::nan_weight)
                  same_values(row.data(), expected[t].data(), kHidden, label);
                else
                  same_bits(row.data(), expected[t].data(), kHidden * 4, label);
                if (entry != 0) {
                  std::vector<std::uint16_t> shared_row(kHidden);
                  check(cudaMemcpy(shared_row.data(), shared_out[r]->as<std::uint16_t>() + t * kHidden, kHidden * 2,
                                   cudaMemcpyDeviceToHost),
                        "shared row");
                  expect(shared_row == expected_shared[t], what + ": fused shared == replicated, rank " + std::to_string(r));
                }
              }
            }
            expect(split_bad == ref_bad, what + ": nonfinite group sums agree with the EP4 partials");
          }
        }
    for (int r = 0; r < kWorld; ++r) {
      plugin.destroy(instances[r]);
      cudaStreamDestroy(streams[r]);
    }
  }
}

// ---- prefill --------------------------------------------------------------------
struct PrefillLayer {
  int rows;
  std::vector<std::int32_t> ids;
  std::vector<float> weights;
  Device x, d_ids, d_weights;
  PrefillLayer(int n, std::uint64_t seed)
      : rows(n), ids(static_cast<std::size_t>(n) * 6), weights(ids.size()), x(static_cast<std::size_t>(n) * kHidden * 2),
        d_ids(ids.size() * 4), d_weights(ids.size() * 4) {
    std::mt19937_64 random(seed);
    std::vector<__nv_bfloat16> host(static_cast<std::size_t>(n) * kHidden);
    for (auto& v : host) v = __float2bfloat16_rn((static_cast<float>(random() % 2001) - 1000.0F) / 1000.0F);
    // A small id pool (32 experts, 8 per group) so experts hold many rows;
    // row 0 only in group 0, row 1 only in group 3, row 2 in groups 1-2.
    std::vector<std::uint32_t> pool;
    for (std::uint32_t g = 0; g < 4; ++g)
      for (std::uint32_t i = 0; i < 8; ++i) pool.push_back(96 * g + (i == 7 ? 95 : i * 11 + i % 3));
    for (int row = 0; row < n; ++row)
      for (int s = 0; s < 6;) {
        int pick = static_cast<int>(random() % 32);
        if (row == 0) pick %= 8;
        if (row == 1) pick = 24 + pick % 8;
        if (row == 2) pick = 8 + pick % 16;
        const auto id = static_cast<std::int32_t>(pool[static_cast<std::size_t>(pick)]);
        auto* first = ids.data() + static_cast<std::size_t>(row) * 6;
        if (std::find(first, first + s, id) != first + s) continue;
        first[s] = id;
        weights[static_cast<std::size_t>(row) * 6 + s] = 0.05F + static_cast<float>(random() % 1000) / 4000.0F;
        ++s;
      }
    check(cudaMemcpy(x.data, host.data(), host.size() * 2, cudaMemcpyHostToDevice), "x");
    check(cudaMemcpy(d_ids.data, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    check(cudaMemcpy(d_weights.data, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice), "weights");
  }
};

struct PrefillOut {
  cudaError_t partial{cudaSuccess};
  std::vector<float> y;  // [4][rows][1280]
  std::vector<std::uint16_t> branch;
};

void prefill_case(const Fixture& f, Reference& ref, int rows, int ring, int target, std::uint64_t seed) {
  const PrefillLayer layer(rows, seed);
  // A zero shared Expert (unit scales): branch = bf16(y + 0).
  Device zero_w(static_cast<std::size_t>(kHidden) * kInter), zero_s(160 * 72);
  check(cudaMemset(zero_s.data, 127, 160 * 72), "scale");
  MirageV41PrefillFfnWeights weights{};
  weights.shared_w1 = weights.shared_w2 = weights.shared_w3 = zero_w.data;
  weights.shared_w1_scale = weights.shared_w2_scale = weights.shared_w3_scale = zero_s.data;
  Exchange exchange;
  std::array<Peer, kWorld> peers{{{&exchange, 0}, {&exchange, 1}, {&exchange, 2}, {&exchange, 3}}};
  std::array<PrefillOut, kWorld> outs;
  const auto run_rank = [&](int r) {
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, mx::slot_bytes, rows, ring);
    if (bytes == 0) std::exit(6);
    Device workspace(bytes), branch(static_cast<std::size_t>(rows) * kHidden * 2);
    const MirageV41PrefillColsplit split{r, &peers[r], prefill_gather, nullptr, kWorld, mx::slot_bytes};
    MirageV41PrefillFfn* ffn{};
    check(mirage_v41_prefill_ffn_create_colsplit(rows, ring, target, &split, workspace.data, bytes, &ffn), "create");
    const MirageV41RowInterval interval{0, rows};
    std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_MAX_OWNED);
    check(mirage_v41_prefill_ffn_route_with(ffn, &weights, layer.x.data, &interval, 1,
                                            reinterpret_cast<const std::int32_t*>(layer.d_ids.data),
                                            reinterpret_cast<const float*>(layer.d_weights.data), counts.data(), stream),
          "route");
    std::vector<std::uint32_t> routed;
    for (std::uint32_t e = 0; e < 384; ++e)
      if (counts[e] != 0) routed.push_back(e);
    if (r % 2 == 1) std::reverse(routed.begin(), routed.end());  // arrival order differs per rank
    for (const auto e : routed)
      check(mirage_v41_prefill_ffn_expert(ffn, e, f.part_block(r, e), stream), "expert");
    float* y{};
    std::size_t count{};
    outs[r].partial = mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream);
    if (outs[r].partial == cudaSuccess) {
      check(cudaStreamSynchronize(stream), "partial");
      outs[r].y.resize(count);
      check(cudaMemcpy(outs[r].y.data(), y, count * 4, cudaMemcpyDeviceToHost), "y");
      check(mirage_v41_prefill_ffn_finish(ffn, nullptr, branch.data, stream), "finish");
      check(cudaStreamSynchronize(stream), "finish sync");
      outs[r].branch.resize(static_cast<std::size_t>(rows) * kHidden);
      check(cudaMemcpy(outs[r].branch.data(), branch.data, outs[r].branch.size() * 2, cudaMemcpyDeviceToHost), "branch");
    }
    check(cudaDeviceSynchronize(), "drain");
    mirage_v41_prefill_ffn_destroy(ffn);
    cudaStreamDestroy(stream);
  };
  std::vector<std::thread> threads;
  for (int r = 1; r < kWorld; ++r) threads.emplace_back(run_rank, r);
  run_rank(0);
  for (auto& thread : threads) thread.join();
  const std::string what = "prefill rows " + std::to_string(rows) + " ring " + std::to_string(ring) + " target " +
                           std::to_string(target);
  for (int r = 0; r < kWorld; ++r) {
    expect(outs[r].partial == cudaSuccess, what + ": partial");
    if (outs[r].partial != cudaSuccess) return;
    expect(outs[r].y == outs[0].y && outs[r].branch == outs[0].branch, what + ": every rank's y and branch");
  }
  const int stride = rows <= 513 ? 1 : 37;
  std::vector<int> checked;
  for (int row = 0; row < rows; row += stride) checked.push_back(row);
  if (checked.back() != rows - 1) checked.push_back(rows - 1);
  bool nonzero = false;
  for (const int row : checked) {
    std::array<std::uint32_t, 6> experts{};
    for (int s = 0; s < 6; ++s) experts[s] = static_cast<std::uint32_t>(layer.ids[static_cast<std::size_t>(row) * 6 + s]);
    bool bad = false;
    const auto expected = ref.run(f, layer.x.as<__nv_bfloat16>() + static_cast<std::size_t>(row) * kHidden,
                                  layer.d_weights.as<float>() + static_cast<std::size_t>(row) * 6, experts, bad);
    std::vector<float> actual(kHidden);
    for (int p = 0; p < kWorld; ++p)
      std::memcpy(actual.data() + p * 1280, outs[0].y.data() + (static_cast<std::size_t>(p) * rows + row) * 1280, 1280 * 4);
    same_bits(actual.data(), expected.data(), kHidden * 4, what + ": prefill row == decode row " + std::to_string(row));
    for (int c = 0; c < kHidden; ++c) {
      nonzero |= expected[c] != 0.0F;
      if (outs[0].branch[static_cast<std::size_t>(row) * kHidden + c] !=
          __bfloat16_as_ushort(__float2bfloat16_rn(expected[c] + 0.0F))) {
        expect(false, what + ": branch == bf16(y + shared)");
        break;
      }
    }
  }
  expect(nonzero, what + ": nontrivial y");
}

void test_prefill(const Fixture& f, Reference& ref) {
  std::uint64_t seed = 71;
  for (const int rows : {1, 2, 8}) prefill_case(f, ref, rows, 1024, 0, ++seed);  // rows kernels (small layers)
  for (const int rows : {16, 17, 513}) {
    prefill_case(f, ref, rows, 1024, 0, ++seed);
    if (!quick) prefill_case(f, ref, rows, 1024, 300, ++seed);  // many waves, Experts split across them
  }
  prefill_case(f, ref, 4096, 1024, 300, ++seed);  // ring wrap
  if (!quick) prefill_case(f, ref, 4096, 16384, 0, ++seed);
}

}  // namespace

int main(int argc, char** argv) {
  bool decode = false, prefill = false;
  std::string checkpoint_dir;
  int layer = 3;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--decode") decode = true;
    else if (arg == "--prefill") prefill = true;
    else if (arg == "--quick") quick = true;
    else if (arg == "--checkpoint" && i + 1 < argc) checkpoint_dir = argv[++i];
    else if (arg == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
    else {
      std::fputs("usage: mirage_deepseek_v41_mxfp4_colsplit4_test [--decode] [--prefill] [--quick] "
                 "[--checkpoint DIR [--layer L]]\n", stderr);
      return 2;
    }
  }
  if (!decode && !prefill) decode = prefill = true;
  check(cudaSetDevice(0), "device");
  check(cudaFree(nullptr), "context");
  std::unique_ptr<Checkpoint> checkpoint;
  if (!checkpoint_dir.empty()) checkpoint = std::make_unique<Checkpoint>(checkpoint_dir);
  test_contract();
  const Fixture fixture(checkpoint.get(), layer);
  Reference reference;
  if (decode) test_decode(fixture, reference);
  if (prefill) test_prefill(fixture, reference);
  if (failures != 0) {
    std::fprintf(stderr, "mirage_deepseek_v41_mxfp4_colsplit4_test: %d failures (%s)\n", failures, fixture.source.c_str());
    return 1;
  }
  std::printf("mirage_deepseek_v41_mxfp4_colsplit4_test: PASS (%s%s%s%s)\n", fixture.source.c_str(),
              decode ? ", decode" : "", prefill ? ", prefill" : "", quick ? ", quick" : "");
  return 0;
}

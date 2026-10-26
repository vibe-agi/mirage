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
//   --rows    the device-routed Windows: the one-token production path and the
//             multi-row path (rows 1, 2, 5, 6, 8; top-6 over 384 experts and
//             the drafter's top-3 over 128 with 32-expert groups; experts
//             repeated across rows; invalid ids -> status bit 1; NaN -> bit 2),
//             every row against the EP2 reference row, at the kernel level
//             and through the Plugin's resident Window extension (target
//             nodes at tokens 1 / 2 / 6, the drafter node at 5 rows with
//             quarter-shaped shared operands).
//   --checkpoint DIR --layer L: the experts and shared Expert of layer L of
//             the official checkpoint (DIR: DeepSeek-V4.1-Flash-1017, read
//             from its safetensors) instead of random blocks.
//   --quick   fewer cases.
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mxfp4_colsplit_v41.cuh"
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
#include <utility>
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
  // parts_only: the rank cuts without the full blocks (the P1 branch gate,
  // whose reference is the default prefill path, not the EP2 owner entry).
  Fixture(const Checkpoint* checkpoint, int layer, bool parts_only = false) {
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
      full.push_back(std::make_unique<Device>(parts_only ? 0 : kFullBlock));
      if (!parts_only) check(cudaMemcpy(full[b]->data, host.data(), kFullBlock, cudaMemcpyHostToDevice), "full block");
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
    return run(f, x, route_weights, std::vector<std::uint32_t>(experts.begin(), experts.end()), 96, nonfinite);
  }
  // k routes (top-k order) with the EP4 groups `group` experts wide (96 for
  // the target's 384 experts, 32 for the drafter's 128).
  std::vector<float> run(const Fixture& f, const void* x, const float* route_weights,
                         const std::vector<std::uint32_t>& experts, std::uint32_t group, bool& nonfinite) {
    const auto k = static_cast<std::uint32_t>(experts.size());
    check(cudaMemcpyAsync(hidden.data, x, kHidden * 2, cudaMemcpyDeviceToDevice, stream), "hidden");
    check(cudaMemcpyAsync(weights.data, route_weights, k * 4, cudaMemcpyDeviceToDevice, stream), "weights");
    float* p = partials.as<float>();
    for (std::uint32_t g = 0; g < kWorld; ++g) {
      std::array<mirage::RoutedExpertBindingV1, 6> routes{};
      std::array<std::uint32_t, 6> ordinals{}, ids{};
      std::size_t count = 0;
      for (std::uint32_t o = 0; o < k; ++o) {  // ascending ordinals
        if (experts[o] / group != g) continue;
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
      request.owner = g * group / 192;  // the EP2 owner of the group's experts (g / 2 for 96-groups, 0 for 32-groups)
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
  // top_k routes per row; `quarters`: the shared operands are this rank's row
  // quarters (the drafter package) instead of the whole tensors.
  explicit DecodeNode(std::size_t capacity, std::int64_t top_k = 6, bool quarters = false) {
    using mirage::ScalarType;
    const auto rows = static_cast<std::int64_t>(capacity);
    const auto k = static_cast<std::size_t>(top_k);
    inputs[0] = {"ffn_input", capacity * kHidden * 2, ScalarType::bf16, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    inputs[1] = {"route_ids", capacity * k * 4, ScalarType::int32, 2, {rows, top_k, 0, 0}, {top_k, 1, 0, 0}};
    inputs[2] = {"route_weights", capacity * k * 4, ScalarType::fp32, 2, {rows, top_k, 0, 0}, {top_k, 1, 0, 0}};
    outputs[0] = {"routed", capacity * kHidden * 4, ScalarType::fp32, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    outputs[1] = {"shared", capacity * kHidden * 2, ScalarType::bf16, 2, {rows, kHidden, 0, 0}, {kHidden, 1, 0, 0}};
    constexpr std::array<std::int64_t, 6> full{2304, 72, 5120, 160, 2304, 72}, quarter{576, 18, 1280, 40, 576, 18},
        c{5120, 160, 2304, 72, 5120, 160};
    const auto& r = quarters ? quarter : full;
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

// P1 gate: the shared-Expert column split + BF16 branch gather
// (mirage_v41_prefill_ffn_branch_gather) against the default path (replicated
// shared Expert, FP32 y parts), four ranks, the fixture's shared Expert (random
// or the checkpoint's): finish()'s branch rows and its hc_post rows equal
// byte for byte on every rank.
struct BranchOut {
  std::vector<std::uint16_t> branch, hc;
  cudaError_t status{cudaSuccess};
};
void prefill_branch_case(const Fixture& f, int rows, int ring, std::uint64_t seed, bool skip = false) {
  const PrefillLayer layer(rows, seed);
  MirageV41PrefillFfnWeights weights{};
  weights.shared_w1 = f.shared_operand(0);
  weights.shared_w1_scale = f.shared_operand(1);
  weights.shared_w2 = f.shared_operand(2);
  weights.shared_w2_scale = f.shared_operand(3);
  weights.shared_w3 = f.shared_operand(4);
  weights.shared_w3_scale = f.shared_operand(5);
  Device residual(static_cast<std::size_t>(rows) * 4 * kHidden * 2), post(static_cast<std::size_t>(rows) * 16),
      comb(static_cast<std::size_t>(rows) * 64);
  {
    std::mt19937_64 random(seed ^ 0x9e37ULL);
    std::vector<__nv_bfloat16> r(static_cast<std::size_t>(rows) * 4 * kHidden);
    for (auto& v : r) v = __float2bfloat16_rn((static_cast<float>(random() % 2001) - 1000.0F) / 500.0F);
    std::vector<float> p(static_cast<std::size_t>(rows) * 4), c(static_cast<std::size_t>(rows) * 16);
    for (auto& v : p) v = static_cast<float>(random() % 1000) / 700.0F;
    for (auto& v : c) v = static_cast<float>(random() % 1000) / 1500.0F;
    check(cudaMemcpy(residual.data, r.data(), r.size() * 2, cudaMemcpyHostToDevice), "residual");
    check(cudaMemcpy(post.data, p.data(), p.size() * 4, cudaMemcpyHostToDevice), "post");
    check(cudaMemcpy(comb.data, c.data(), c.size() * 4, cudaMemcpyHostToDevice), "comb");
  }
  std::array<std::array<BranchOut, kWorld>, 4> outs;
  for (const int mode : {0, 1, 2, 3}) {
    Exchange exchange;
    std::array<Peer, kWorld> peers{{{&exchange, 0}, {&exchange, 1}, {&exchange, 2}, {&exchange, 3}}};
    const auto run_rank = [&](int r) {
      check(cudaSetDevice(0), "device");
      cudaStream_t stream{};
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
      const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, mx::slot_bytes, rows, ring);
      Device workspace(bytes), branch(static_cast<std::size_t>(rows) * kHidden * 2),
          hc_out(static_cast<std::size_t>(rows) * 4 * kHidden * 2);
      const MirageV41PrefillColsplit split{r, &peers[r], prefill_gather, nullptr, kWorld, mx::slot_bytes};
      MirageV41PrefillFfn* ffn{};
      check(mirage_v41_prefill_ffn_create_colsplit(rows, ring, 0, &split, workspace.data, bytes, &ffn), "create");
      check(mirage_v41_prefill_ffn_branch_gather(ffn, mode == 1 || mode == 2 ? 1 : 0), "branch_gather");
      check(mirage_v41_prefill_ffn_parts_fp8(ffn, mode >= 2 ? 1 : 0), "parts_fp8");
      const MirageV41RowInterval interval{0, rows};
      for (const int pass : {0, 1}) {  // pass 0: branch rows, pass 1: hc_post rows
        std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_MAX_OWNED);
        check(mirage_v41_prefill_ffn_route_with(ffn, &weights, layer.x.data, &interval, 1,
                                                reinterpret_cast<const std::int32_t*>(layer.d_ids.data),
                                                reinterpret_cast<const float*>(layer.d_weights.data), counts.data(),
                                                stream),
              "route");
        bool skipped = false;
        for (std::uint32_t e = 0; e < 384; ++e)
          if (counts[e] != 0) {
            // skip: the first routed Expert is absent (expert(id, nullptr): +0 parts).
            const void* block = skip && !skipped ? nullptr : f.part_block(r, e);
            skipped = true;
            check(mirage_v41_prefill_ffn_expert(ffn, e, block, stream), "expert");
          }
        float* y{};
        std::size_t count{};
        outs[mode][r].status = mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream);
        if (outs[mode][r].status != cudaSuccess) break;
        // The path under test ran: the branch mode publishes no y above 16 rows.
        if ((y == nullptr) != ((mode == 1 || mode == 2) && rows > 16)) outs[mode][r].status = cudaErrorUnknown;
        const MirageV41PrefillHc hc{residual.data, post.as<float>(), comb.as<float>(), hc_out.data};
        check(mirage_v41_prefill_ffn_finish(ffn, pass == 1 ? &hc : nullptr, pass == 0 ? branch.data : nullptr, stream),
              "finish");
        check(cudaStreamSynchronize(stream), "finish sync");
      }
      outs[mode][r].branch.resize(static_cast<std::size_t>(rows) * kHidden);
      outs[mode][r].hc.resize(static_cast<std::size_t>(rows) * 4 * kHidden);
      check(cudaMemcpy(outs[mode][r].branch.data(), branch.data, outs[mode][r].branch.size() * 2,
                       cudaMemcpyDeviceToHost),
            "branch");
      check(cudaMemcpy(outs[mode][r].hc.data(), hc_out.data, outs[mode][r].hc.size() * 2, cudaMemcpyDeviceToHost),
            "hc");
      check(cudaDeviceSynchronize(), "drain");
      mirage_v41_prefill_ffn_destroy(ffn);
      cudaStreamDestroy(stream);
    };
    std::vector<std::thread> threads;
    for (int r = 1; r < kWorld; ++r) threads.emplace_back(run_rank, r);
    run_rank(0);
    for (auto& thread : threads) thread.join();
  }
  const std::string what =
      "branch gather rows " + std::to_string(rows) + " ring " + std::to_string(ring) + (skip ? " skip" : "");
  bool nonzero = false;
  for (const auto v : outs[0][0].branch) nonzero |= (v & 0x7fffU) != 0;
  expect(nonzero, what + ": nontrivial branch");
  static constexpr const char* modes[4] = {"default", "branch", "branch+fp8 parts", "fp8 parts"};
  for (int m = 1; m < 4; ++m)
    for (int r = 0; r < kWorld; ++r) {
      const std::string label = what + " " + modes[m] + ": rank " + std::to_string(r);
      expect(outs[0][r].status == cudaSuccess && outs[m][r].status == cudaSuccess, label + " partial");
      expect(outs[m][r].branch == outs[0][r].branch, label + " branch == default");
      expect(outs[m][r].hc == outs[0][r].hc, label + " hc_post == default");
      expect(outs[m][r].branch == outs[m][0].branch, label + " == rank 0");
    }
  std::printf("%s: %s\n", what.c_str(), failures == 0 ? "PASS" : "FAIL so far");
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
  // P1: shared split + branch gather (16 rows: below the threshold, both modes default).
  for (const int rows : {16, 17, 513}) prefill_branch_case(f, rows, 1024, ++seed);
  prefill_branch_case(f, 4096, 1024, ++seed);   // several shared chunks of the 1,024-pair ring
  if (!quick) prefill_branch_case(f, 4096, 16384, ++seed);
}

// ---- device-routed Windows ----------------------------------------------------------
// The one-token production path (up_routed / down_routed) and the multi-row
// path (rows_up / rows_down), driven at the kernel level by four rank threads
// with the loopback gathers, then through the Plugin's resident extension.
// Every row's routed output must equal the EP2 reference row (the admitted
// cubins) bit for bit, every shared row the replicated twins' chain.
struct Pools {
  std::vector<std::uint32_t> target, drafter;  // used ids (384-domain), used ids below 128 (128-domain)
  Pools() {
    target = used_experts();
    for (const auto id : target)
      if (id < 128) drafter.push_back(id);
  }
};
// Case c of w rows x k routes from `pool`: distinct within a row; row i
// shares about half its experts with row i - 1 (repeats across rows), in a
// top-k order unlike id order.
std::vector<std::int32_t> rows_ids(const std::vector<std::uint32_t>& pool, unsigned rows, unsigned k, unsigned c) {
  std::mt19937_64 random(0x5eedULL + c * 977ULL + rows * 31ULL + k);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(rows) * k);
  for (unsigned i = 0; i < rows; ++i)
    for (unsigned j = 0; j < k; ++j) {
      auto* first = ids.data() + static_cast<std::size_t>(i) * k;
      for (unsigned attempt = 0;; ++attempt) {  // one copy attempt, then random picks
        const std::int32_t id = i > 0 && j % 2 == 1 && attempt == 0
                                    ? ids[(i - 1) * k + (j + c) % k]
                                    : static_cast<std::int32_t>(pool[random() % pool.size()]);
        if (std::find(first, first + j, id) != first + j) continue;
        first[j] = id;
        break;
      }
    }
  return ids;
}
// This rank's rows of the fixture's shared Expert under the up split `low`
// (W1 / W3 from mx::shared_up_begin(low, rank), W2 from 1280 rank).
mx::SharedWeights shared_quarter_of(const Fixture& f, int rank, unsigned low = mx::shared_up_quarter) {
  const std::size_t up = mx::shared_up_begin(low, static_cast<unsigned>(rank)), down = 1280UL * rank;
  const std::array<std::size_t, 6> offsets{up * 5120, up / 32 * 160, down * 2304, down / 32 * 72, up * 5120,
                                           up / 32 * 160};
  std::array<const void*, 6> at{};
  for (std::size_t i = 0; i < 6; ++i)
    at[i] = static_cast<const unsigned char*>(f.shared_operand(static_cast<int>(i))) + offsets[i];
  return {at[0], at[1], at[2], at[3], at[4], at[5]};
}
// The expected rows: EP2 reference per row (groups of experts / 4) and the shared twins' chain.
struct Expected {
  std::vector<std::vector<float>> partial;
  std::vector<std::vector<std::uint16_t>> shared;
  bool nonfinite{};
};
Expected expected_rows(const Fixture& f, Reference& ref, const Inputs& in, const std::vector<std::int32_t>& ids,
                       const std::vector<float>& weights, unsigned rows, unsigned k, unsigned experts) {
  Expected e;
  Device device_weights(static_cast<std::size_t>(rows) * k * 4);
  check(cudaMemcpy(device_weights.data, weights.data(), static_cast<std::size_t>(rows) * k * 4, cudaMemcpyHostToDevice),
        "weights");
  for (unsigned i = 0; i < rows; ++i) {
    std::vector<std::uint32_t> row(k);
    for (unsigned j = 0; j < k; ++j) row[j] = static_cast<std::uint32_t>(ids[i * k + j]);
    bool bad = false;
    e.partial.push_back(ref.run(f, in.x.as<__nv_bfloat16>() + i * kHidden, device_weights.as<float>() + i * k, row,
                                experts / 4, bad));
    e.nonfinite = e.nonfinite || bad;
    e.shared.push_back(ref.shared(f, in.x.as<__nv_bfloat16>() + i * kHidden));
  }
  return e;
}
void compare_rows(const Expected& e, const float* partial, const std::uint16_t* shared, unsigned rows, bool nan_aware,
                  const std::string& what) {
  for (unsigned i = 0; i < rows; ++i) {
    std::vector<float> row(kHidden);
    std::vector<std::uint16_t> shared_row(kHidden);
    check(cudaMemcpy(row.data(), partial + i * kHidden, kHidden * 4, cudaMemcpyDeviceToHost), "row");
    check(cudaMemcpy(shared_row.data(), shared + i * kHidden, kHidden * 2, cudaMemcpyDeviceToHost), "shared row");
    const std::string label = what + " row " + std::to_string(i);
    if (nan_aware) same_values(row.data(), e.partial[i].data(), kHidden, label);
    else same_bits(row.data(), e.partial[i].data(), kHidden * 4, label);
    expect(shared_row == e.shared[i], label + ": shared == replicated");
  }
}

// Per rank: the Window table of `experts` entries (unused experts point at a
// used block: never routed), a status word and the buffers of max_rows rows.
struct RankState {
  int rank;
  Device table, status, ids, weights, workspace, partial, shared, one_token_workspace;
  cudaStream_t stream{};
  RankState(const Fixture& f, int r, unsigned experts)
      : rank(r), table(experts * sizeof(void*)), status(4), ids(mx::max_rows * 6 * 4), weights(mx::max_rows * 6 * 4),
        workspace(mx::rows_workspace_bytes(mx::max_rows, 6)), partial(mx::max_rows * kHidden * 4),
        shared(mx::max_rows * kHidden * 2), one_token_workspace(kTokenWorkspace) {
    std::vector<const void*> host(experts);
    const auto used = used_experts();
    for (unsigned e = 0; e < experts; ++e) host[e] = f.part_block(r, f.index.count(e) != 0 ? e : used[0]);
    check(cudaMemcpy(table.data, host.data(), experts * sizeof(void*), cudaMemcpyHostToDevice), "table");
    check(cudaStreamCreate(&stream), "stream");
  }
  ~RankState() { cudaStreamDestroy(stream); }
  void load(const std::vector<std::int32_t>& id_values, const std::vector<float>& weight_values) {
    check(cudaMemset(status.data, 0, 4), "status");
    check(cudaMemset(partial.data, 0x5a, mx::max_rows * kHidden * 4), "partial");
    check(cudaMemset(shared.data, 0x5a, mx::max_rows * kHidden * 2), "shared");
    check(cudaMemcpy(ids.data, id_values.data(), id_values.size() * 4, cudaMemcpyHostToDevice), "ids");
    check(cudaMemcpy(weights.data, weight_values.data(), weight_values.size() * 4, cudaMemcpyHostToDevice), "weights");
  }
  unsigned status_word() {
    unsigned value{};
    check(cudaMemcpy(&value, status.data, 4, cudaMemcpyDeviceToHost), "status");
    return value;
  }
};

void test_rows(const Fixture& f, Reference& ref) {
  const Pools pools;
  Inputs in;
  in.set(Inputs::random_x);
  const std::vector<float> all_weights = [] {
    std::vector<float> w(mx::max_rows * 6);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.05F + 0.35F * static_cast<float>((i * 7919) % 101) / 100.0F;
    return w;
  }();
  for (const unsigned k : {6U, 3U}) {
    const unsigned experts = k == 6 ? 384 : 128;
    const auto& pool = k == 6 ? pools.target : pools.drafter;
    std::vector<std::unique_ptr<RankState>> ranks;
    for (int r = 0; r < kWorld; ++r) ranks.push_back(std::make_unique<RankState>(f, r, experts));
    Exchange exchange;
    // The multi-row path on every rank for the loaded ids under the shared up
    // split `low` (rank 3 may stage under `low3`: the tag check); returns
    // each rank's status word.
    const auto run_rows = [&](unsigned rows, unsigned low = mx::shared_up_quarter, unsigned low3 = ~0U) {
      std::array<unsigned, kWorld> status{};
      std::array<bool, kWorld> ok{};
      const auto rank_thread = [&](int r) {
        RankState& s = *ranks[r];
        const mx::RowsRoute route{s.ids.as<std::int32_t>(), s.table.as<const void*>(), s.status.as<unsigned>(), experts,
                                  k};
        const unsigned mine = r == 3 && low3 != ~0U ? low3 : low;
        const auto quarter = shared_quarter_of(f, r, mine);
        bool good = mx::rows_up(in.x.as<__nv_bfloat16>(), s.weights.as<float>(), static_cast<unsigned>(r), rows, quarter,
                                mine, s.workspace.data, route, s.stream) == cudaSuccess;
        good = good && exchange.gather(r, mx::rows_staging(s.workspace.data, rows, k),
                                       mx::rows_staging_words(rows, k, mine), s.stream);
        good = good && mx::rows_down(static_cast<unsigned>(r), rows, quarter, mine, s.workspace.data, route,
                                     s.stream) == cudaSuccess;
        good = good && exchange.gather(r, mx::rows_pack(s.workspace.data, rows, k), mx::rows_output_words(rows), s.stream);
        good = good && mx::rows_unpack(mx::rows_pack(s.workspace.data, rows, k), rows, s.partial.as<float>(),
                                       s.shared.as<__nv_bfloat16>(), s.stream) == cudaSuccess;
        good = good && cudaStreamSynchronize(s.stream) == cudaSuccess;
        ok[r] = good;
        status[r] = s.status_word();
      };
      std::vector<std::thread> threads;
      for (int r = 1; r < kWorld; ++r) threads.emplace_back(rank_thread, r);
      rank_thread(0);
      for (auto& thread : threads) thread.join();
      for (int r = 0; r < kWorld; ++r) expect(ok[r], "rows path launched, rank " + std::to_string(r));
      return status;
    };
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 6U, 8U, 9U, 11U, 12U, 15U, 16U}) {  // D2: w <= 16
      const int cases = quick ? 2 : 5;
      for (int c = 0; c < cases; ++c) {
        const auto ids = rows_ids(pool, rows, k, static_cast<unsigned>(c));
        const std::vector<float> weights(all_weights.begin(), all_weights.begin() + rows * k);
        const auto e = expected_rows(f, ref, in, ids, weights, rows, k, experts);
        expect(!e.nonfinite, "finite reference");
        // Every shared up split (M13) computes the same bits: the even
        // quarter, one-line and two-line splits, ranks 0 / 1 without shared rows.
        for (const unsigned low : {576U, 544U, 512U, 320U, 192U, 64U, 0U}) {
          for (auto& s : ranks) s->load(ids, weights);
          const auto status = run_rows(rows, low);
          const std::string what = "rows " + std::to_string(rows) + " k " + std::to_string(k) + " low " +
                                   std::to_string(low) + " case " + std::to_string(c);
          for (int r = 0; r < kWorld; ++r) {
            expect(status[r] == 0, what + ": status clear, rank " + std::to_string(r));
            compare_rows(e, ranks[r]->partial.as<float>(), ranks[r]->shared.as<std::uint16_t>(), rows, false,
                         what + " rank " + std::to_string(r));
          }
        }
      }
    }
    // A rank staging under another split (same line count, so the gathers
    // still meet): every rank's tag check fails the step closed (bit 1).
    for (const auto& [low, low3] : {std::pair{192U, 256U}, std::pair{576U, 544U}, std::pair{0U, 32U}}) {
      constexpr unsigned rows = 4;
      const auto ids = rows_ids(pool, rows, k, 3);
      const std::vector<float> weights(all_weights.begin(), all_weights.begin() + rows * k);
      for (auto& s : ranks) s->load(ids, weights);
      const auto status = run_rows(rows, low, low3);
      for (int r = 0; r < kWorld; ++r)
        expect((status[r] & mx::status_invalid_route) != 0,
               "split mismatch " + std::to_string(low) + "/" + std::to_string(low3) + " k " + std::to_string(k) +
                   ": status bit 1, rank " + std::to_string(r));
    }
    // Invalid splits are refused before anything is enqueued.
    {
      RankState& s = *ranks[0];
      const mx::RowsRoute route{s.ids.as<std::int32_t>(), s.table.as<const void*>(), s.status.as<unsigned>(), experts, k};
      const auto quarter = shared_quarter_of(f, 0);
      for (const unsigned low : {577U, 608U, 100U})
        expect(mx::rows_up(in.x.as<__nv_bfloat16>(), s.weights.as<float>(), 0, 2, quarter, low, s.workspace.data, route,
                           s.stream) == cudaErrorInvalidValue &&
                   mx::rows_down(0, 2, quarter, low, s.workspace.data, route, s.stream) == cudaErrorInvalidValue,
               "split " + std::to_string(low) + " refused");
    }
    // Invalid routes (status bit 1, nothing else checked): an id repeated
    // within a row, one at expert_count, a negative one.
    for (const int variant : {0, 1, 2}) {
      constexpr unsigned rows = 5;
      auto ids = rows_ids(pool, rows, k, 11);
      if (variant == 0) ids[3 * k + 1] = ids[3 * k + 0];
      if (variant == 1) ids[1 * k + 2] = static_cast<std::int32_t>(experts);
      if (variant == 2) ids[4 * k + 0] = -1;
      const std::vector<float> weights(all_weights.begin(), all_weights.begin() + rows * k);
      for (auto& s : ranks) s->load(ids, weights);
      const auto status = run_rows(rows);
      for (int r = 0; r < kWorld; ++r)
        expect(status[r] == mx::status_invalid_route,
               "invalid route variant " + std::to_string(variant) + " k " + std::to_string(k) +
                   ": status bit 1 only, rank " + std::to_string(r));
    }
    // A NaN in row 0 (Inputs::nan_x): bit 2 iff the reference's group sums
    // are nonfinite; the other rows stay exact.
    {
      constexpr unsigned rows = 5;
      in.set(Inputs::nan_x);
      const auto ids = rows_ids(pool, rows, k, 23);
      const std::vector<float> weights(all_weights.begin(), all_weights.begin() + rows * k);
      const auto e = expected_rows(f, ref, in, ids, weights, rows, k, experts);
      for (auto& s : ranks) s->load(ids, weights);
      const auto status = run_rows(rows);
      for (int r = 0; r < kWorld; ++r) {
        expect(status[r] == (e.nonfinite ? mx::status_nonfinite : 0U),
               "NaN row: status bit 2 agrees with the reference, k " + std::to_string(k) + " rank " + std::to_string(r));
        compare_rows(e, ranks[r]->partial.as<float>(), ranks[r]->shared.as<std::uint16_t>(), rows, true,
                     "NaN row k " + std::to_string(k) + " rank " + std::to_string(r));
      }
      in.set(Inputs::random_x);
    }
    // The one-token production path (up_routed / down_routed) on the same
    // harness: its first kernel-level gate.
    if (k == 6) {
      for (int c = 0; c < (quick ? 2 : 6); ++c) {
        const auto ids = rows_ids(pool, 1, 6, static_cast<unsigned>(c));
        const std::vector<float> weights(all_weights.begin(), all_weights.begin() + 6);
        const auto e = expected_rows(f, ref, in, ids, weights, 1, 6, 384);
        for (auto& s : ranks) s->load(ids, weights);
        std::array<unsigned, kWorld> status{};
        const auto rank_thread = [&](int r) {
          RankState& s = *ranks[r];
          const mx::RoutedIds route{s.ids.as<std::int32_t>(), s.table.as<const void*>(), s.status.as<unsigned>()};
          const mx::SharedWeights shared{f.shared_operand(0), f.shared_operand(1), f.shared_operand(2),
                                         f.shared_operand(3), f.shared_operand(4), f.shared_operand(5)};
          void* ws = s.one_token_workspace.data;
          bool good = mx::up_routed(in.x.as<__nv_bfloat16>(), s.weights.as<float>(), static_cast<unsigned>(r), &shared, ws,
                                    route, s.stream) == cudaSuccess;
          good = good && exchange.gather(r, mx::staging(ws), mx::staging_words(true), s.stream);
          good = good && mx::down_routed(static_cast<unsigned>(r), &shared, ws,
                                         mx::pack(ws) + static_cast<std::size_t>(r) * mx::output_words(true), route,
                                         s.stream) == cudaSuccess;
          good = good && exchange.gather(r, mx::pack(ws), mx::output_words(true), s.stream);
          good = good && mx::unpack(mx::pack(ws), s.partial.as<float>(), s.shared.as<__nv_bfloat16>(), s.stream) ==
                             cudaSuccess;
          good = good && cudaStreamSynchronize(s.stream) == cudaSuccess;
          expect(good, "one-token device-routed path launched");
          status[r] = s.status_word();
        };
        std::vector<std::thread> threads;
        for (int r = 1; r < kWorld; ++r) threads.emplace_back(rank_thread, r);
        rank_thread(0);
        for (auto& thread : threads) thread.join();
        for (int r = 0; r < kWorld; ++r) {
          expect(status[r] == 0, "one-token device-routed: status clear");
          compare_rows(e, ranks[r]->partial.as<float>(), ranks[r]->shared.as<std::uint16_t>(), 1, false,
                       "one-token device-routed case " + std::to_string(c) + " rank " + std::to_string(r));
        }
      }
    }
  }
}

// The Plugin's resident extension: Windows of the target node (layer 0,
// top-6, capacity 8; tokens 1 = the production path, 2 and 6 = rows) and of
// the drafter node (layer 40, top-3 over 128, capacity 5 = its rows, quarter
// shared operands, launch.tokens = E not a row count), and the admission.
void test_window(const Fixture& f, Reference& ref) {
  const auto& plugin = nv::mxfp4_colsplit4_routed_plugin();
  const Pools pools;
  Inputs in;
  in.set(Inputs::random_x);
  std::vector<float> all_weights(8 * 6);
  for (std::size_t i = 0; i < all_weights.size(); ++i) all_weights[i] = 0.05F + static_cast<float>((i * 31) % 37) / 100.0F;
  Exchange exchange;
  std::array<Peer, kWorld> peers{{{&exchange, 0}, {&exchange, 1}, {&exchange, 2}, {&exchange, 3}}};
  std::array<nv::ActivationInput, kWorld> activations{};
  std::array<void*, kWorld> instances{};
  std::vector<std::unique_ptr<RankState>> ranks;
  for (int r = 0; r < kWorld; ++r) {
    activations[r].tensor_parallel_world = 4;
    activations[r].tensor_parallel_rank = static_cast<std::uint32_t>(r);
    activations[r].tensor_parallel_opaque = &peers[r];
    activations[r].all_gather_fp32 = &plugin_gather;
    const auto package = nv::mxfp4_colsplit4_package_descriptor(static_cast<std::uint32_t>(r), 16);
    const char* reason = nullptr;
    instances[r] = plugin.create(&activations[r], &package, &reason);
    if (instances[r] == nullptr) std::exit(5);
    ranks.push_back(std::make_unique<RankState>(f, r, 384));
  }
  struct Case {
    std::uint32_t layer, experts, top_k;
    std::size_t capacity, tokens;
    unsigned rows;
  };
  const Case cases[]{{0, 384, 6, 8, 1, 1}, {0, 384, 6, 8, 2, 2}, {0, 384, 6, 8, 6, 6}, {40, 128, 3, 5, 3, 5}};
  for (const auto& c : cases) {
    const bool drafter = c.layer >= 40;
    const DecodeNode node(c.capacity, c.top_k, drafter);
    const mirage::RoutedDomainDescriptorV1 domain{c.layer, 0, c.experts, c.top_k};
    const auto ids = rows_ids(drafter ? pools.drafter : pools.target, c.rows, c.top_k, 5 + c.rows);
    const std::vector<float> weights(all_weights.begin(), all_weights.begin() + c.rows * c.top_k);
    const auto e = expected_rows(f, ref, in, ids, weights, c.rows, c.top_k, c.experts);
    const std::string what = "Window layer " + std::to_string(c.layer) + " tokens " + std::to_string(c.tokens);
    std::array<unsigned, kWorld> status{};
    std::array<std::int32_t, kWorld> results{};
    const auto rank_thread = [&](int r) {
      RankState& s = *ranks[r];
      s.load(ids, weights);
      const char* reason = nullptr;
      expect(plugin.validate_node(instances[r], &node.node, &domain, &reason), what + ": node admitted");
      std::vector<mirage::RoutedExpertBindingV1> bindings(c.experts);
      const auto used = used_experts();
      for (std::uint32_t expert = 0; expert < c.experts; ++expert)
        bindings[expert] = {c.layer, expert, expert, 1, f.part_block(r, f.index.count(expert) != 0 ? expert : used[0]),
                            mx::slot_bytes};
      const mirage::ResidentRoutedWindowV1 request{&node.node, &domain, bindings.data(), bindings.size(), nullptr, 0,
                                                   256U * 1024U};
      void* window = plugin.resident.create(instances[r], &request, &reason);
      expect(window != nullptr, what + ": Window created" + (reason ? std::string(": ") + reason : ""));
      if (window == nullptr) return;
      Device workspace(c.capacity * kTokenWorkspace);
      const void* inputs[] = {in.x.data, s.ids.data, s.weights.data};
      void* outputs[] = {s.partial.data, s.shared.data};
      const void* operands[6];
      const auto quarter = shared_quarter_of(f, r);
      const void* quarters[6] = {quarter.w1, quarter.w1_scale, quarter.w2, quarter.w2_scale, quarter.w3, quarter.w3_scale};
      for (int i = 0; i < 6; ++i) operands[i] = drafter ? quarters[i] : f.shared_operand(i);
      const mirage::ResidentLaunchV1 launch{&node.node, inputs, outputs, nullptr, operands, workspace.data, c.tokens, 0, 0,
                                            s.stream, nullptr};
      const mirage::ResidentRoutedLaunchV1 routed{&launch, s.status.data};
      results[r] = plugin.resident.launch(window, &routed);
      check(cudaStreamSynchronize(s.stream), "window launch");
      status[r] = s.status_word();
      if (!drafter && c.tokens == 1) {  // rows beyond the capacity / the Window's limit are refused before enqueue
        const mirage::ResidentLaunchV1 too_many{&node.node, inputs, outputs, nullptr, operands, workspace.data, 9, 0, 0,
                                                s.stream, nullptr};
        const mirage::ResidentRoutedLaunchV1 bad{&too_many, s.status.data};
        expect(plugin.resident.launch(window, &bad) == static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch),
               what + ": 9 tokens refused");
      }
      plugin.resident.destroy(window);
    };
    std::vector<std::thread> threads;
    for (int r = 1; r < kWorld; ++r) threads.emplace_back(rank_thread, r);
    rank_thread(0);
    for (auto& thread : threads) thread.join();
    for (int r = 0; r < kWorld; ++r) {
      expect(results[r] == 0, what + ": launch status, rank " + std::to_string(r));
      expect(status[r] == 0, what + ": device status clear, rank " + std::to_string(r));
      compare_rows(e, ranks[r]->partial.as<float>(), ranks[r]->shared.as<std::uint16_t>(), c.rows, false,
                   what + " rank " + std::to_string(r));
    }
  }
  // Admission: the drafter pairing is exact; layer 43 and mixed pairs are refused; capacity 5 is admitted.
  {
    const char* reason = nullptr;
    const DecodeNode drafter_node(5, 3, true), target_node(16), five(5);
    const mirage::RoutedDomainDescriptorV1 good{42, 0, 128, 3}, late{43, 0, 128, 3}, mixed{40, 0, 384, 6},
        mixed2{0, 0, 128, 3}, target{0, 0, 384, 6};
    expect(plugin.validate_node(instances[0], &drafter_node.node, &good, &reason), "drafter node at layer 42 admitted");
    expect(!plugin.validate_node(instances[0], &drafter_node.node, &late, &reason), "layer 43 refused");
    expect(!plugin.validate_node(instances[0], &target_node.node, &mixed, &reason), "384 experts at layer 40 refused");
    expect(!plugin.validate_node(instances[0], &drafter_node.node, &mixed2, &reason), "128 experts at layer 0 refused");
    expect(plugin.validate_node(instances[0], &five.node, &target, &reason), "capacity 5 admitted");
    // The TP4 expert pools declare workspace max_tokens 1: Windows up to
    // kernels::max_rows rows are still admitted (they run from the node's workspace).
    const auto package1 = nv::mxfp4_colsplit4_package_descriptor(0, 1);
    void* small = plugin.create(&activations[0], &package1, &reason);
    expect(small != nullptr, "max_tokens 1 package instance");
    if (small != nullptr) {
      const DecodeNode eight(8);
      expect(plugin.validate_node(small, &drafter_node.node, &good, &reason), "drafter node admitted on a max_tokens 1 pool");
      expect(plugin.validate_node(small, &eight.node, &target, &reason), "capacity 8 admitted on a max_tokens 1 pool");
      // D2: kernels::max_rows is 16, so the capacity-16 span node is admitted on the
      // small pool too (it runs from its own workspace); 17 exceeds kMaxTokens.
      expect(plugin.validate_node(small, &target_node.node, &target, &reason), "capacity 16 admitted on a max_tokens 1 pool");
      const DecodeNode seventeen(17);
      expect(!plugin.validate_node(small, &seventeen.node, &target, &reason), "capacity 17 refused on a max_tokens 1 pool");
      plugin.destroy(small);
    }
  }
  for (int r = 0; r < kWorld; ++r) plugin.destroy(instances[r]);
}

}  // namespace

// ---- P1 bench (timing only): one rank of the V6 colsplit4 prefill FFN over
// `rows` rows with uniform random top-6 routes over all 384 experts, the
// collectives replaced by no-ops (each rank's own work; the ring gathers are
// measured separately). 96 distinct random rank blocks serve the 384 ids
// (e -> e % 96: every launch still streams its weights from DRAM). Prints the
// stream time of route, routed waves (expert submission .. partial) and
// shared + finish, median of 5.
int bench_gather(void*, void*, std::size_t, cudaStream_t) { return 1; }
void bench_prefill(int rank, const std::vector<int>& sizes, int branch_mode) {
  constexpr int kDistinct = 96;
  std::vector<unsigned char> host(kFullBlock);
  std::uint64_t state = 0x31337ULL;
  for (std::size_t v = 0; v < 6; ++v)
    for (std::size_t i = 0; i < mx::full_view_bytes(v); ++i) {
      const auto r = mix(state++);
      host[mx::full_offset(v) + i] =
          mx::view_scale(v) ? static_cast<unsigned char>(116 + r % 8) : static_cast<unsigned char>(r & 0x77);
    }
  const auto cut = mx::cut(host.data(), static_cast<std::uint32_t>(rank));
  Device blocks(kDistinct * mx::slot_bytes);
  for (int b = 0; b < kDistinct; ++b)
    check(cudaMemcpy(blocks.data + static_cast<std::size_t>(b) * mx::slot_bytes, cut.data(), cut.size(),
                     cudaMemcpyHostToDevice),
          "bench block");
  Device shared_w(static_cast<std::size_t>(kHidden) * kInter * 3), shared_s(160 * 72 * 3);
  {
    std::vector<unsigned char> bytes(shared_w.bytes);
    for (auto& byte : bytes) byte = static_cast<unsigned char>(mix(state++) & 0x77);
    check(cudaMemcpy(shared_w.data, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "bench shared");
    check(cudaMemset(shared_s.data, 120, shared_s.bytes), "bench shared scales");
  }
  MirageV41PrefillFfnWeights weights{};
  weights.shared_w1 = shared_w.data;
  weights.shared_w3 = shared_w.data + static_cast<std::size_t>(kHidden) * kInter;
  weights.shared_w2 = shared_w.data + 2 * static_cast<std::size_t>(kHidden) * kInter;
  weights.shared_w1_scale = shared_s.data;
  weights.shared_w3_scale = shared_s.data + 160 * 72;
  weights.shared_w2_scale = shared_s.data + 2 * 160 * 72;
  for (const int rows : sizes) {
    std::mt19937_64 random(static_cast<std::uint64_t>(rows));
    std::vector<std::int32_t> ids(static_cast<std::size_t>(rows) * 6);
    std::vector<float> route_weights(ids.size());
    std::vector<__nv_bfloat16> x(static_cast<std::size_t>(rows) * kHidden);
    for (auto& v : x) v = __float2bfloat16_rn((static_cast<float>(random() % 2001) - 1000.0F) / 1000.0F);
    for (int row = 0; row < rows; ++row)
      for (int k = 0; k < 6;) {
        const auto id = static_cast<std::int32_t>(random() % 384);
        auto* first = ids.data() + static_cast<std::size_t>(row) * 6;
        if (std::find(first, first + k, id) != first + k) continue;
        first[k] = id;
        route_weights[static_cast<std::size_t>(row) * 6 + k] = 0.1F;
        ++k;
      }
    Device d_x(x.size() * 2), d_ids(ids.size() * 4), d_weights(ids.size() * 4);
    check(cudaMemcpy(d_x.data, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "bench x");
    check(cudaMemcpy(d_ids.data, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "bench ids");
    check(cudaMemcpy(d_weights.data, route_weights.data(), ids.size() * 4, cudaMemcpyHostToDevice), "bench w");
    constexpr int ring = 16384;  // the serve's V6 max_wave_pairs
    const auto bytes = mirage_v41_prefill_ffn_workspace_bytes_colsplit(kWorld, mx::slot_bytes, rows, ring);
    Device workspace(bytes), hc_rows(static_cast<std::size_t>(rows) * 4 * kHidden * 2),
        post(static_cast<std::size_t>(rows) * 16), comb(static_cast<std::size_t>(rows) * 64);
    const MirageV41PrefillColsplit split{rank, nullptr, bench_gather, nullptr, kWorld, mx::slot_bytes};
    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bench stream");
    MirageV41PrefillFfn* ffn{};
    check(mirage_v41_prefill_ffn_create_colsplit(rows, ring, 0, &split, workspace.data, bytes, &ffn), "bench create");
    check(mirage_v41_prefill_ffn_branch_gather(ffn, branch_mode & 1), "bench branch_gather");
    check(mirage_v41_prefill_ffn_parts_fp8(ffn, branch_mode >> 1), "bench parts_fp8");
    const MirageV41RowInterval interval{0, rows};
    const MirageV41PrefillHc hc{hc_rows.data, post.as<float>(), comb.as<float>(), hc_rows.data};
    std::vector<std::uint32_t> counts(MIRAGE_V41_PREFILL_MAX_OWNED);
    cudaEvent_t e0, e1, e2, e3;
    for (auto* e : {&e0, &e1, &e2, &e3}) check(cudaEventCreate(e), "bench event");
    std::vector<double> route_ms, routed_ms, finish_ms, total_ms, host_ms;
    for (int rep = 0; rep < 6; ++rep) {
      check(cudaStreamSynchronize(stream), "bench sync");
      const auto started = std::chrono::steady_clock::now();
      check(cudaEventRecord(e0, stream), "e0");
      check(mirage_v41_prefill_ffn_route_with(ffn, &weights, d_x.data, &interval, 1, d_ids.as<std::int32_t>(),
                                              d_weights.as<float>(), counts.data(), stream),
            "bench route");
      check(cudaEventRecord(e1, stream), "e1");
      for (std::uint32_t e = 0; e < 384; ++e)
        if (counts[e] != 0)
          check(mirage_v41_prefill_ffn_expert(ffn, e,
                                              blocks.data + static_cast<std::size_t>(e % kDistinct) * mx::slot_bytes,
                                              stream),
                "bench expert");
      float* y{};
      std::size_t count{};
      check(mirage_v41_prefill_ffn_partial(ffn, &y, &count, stream), "bench partial");
      check(cudaEventRecord(e2, stream), "e2");
      check(mirage_v41_prefill_ffn_finish(ffn, &hc, nullptr, stream), "bench finish");
      check(cudaEventRecord(e3, stream), "e3");
      check(cudaEventSynchronize(e3), "bench e3");
      const double host_elapsed =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
      if (rep == 0) continue;
      float a = 0, b = 0, c = 0, t = 0;
      check(cudaEventElapsedTime(&a, e0, e1), "t");
      check(cudaEventElapsedTime(&b, e1, e2), "t");
      check(cudaEventElapsedTime(&c, e2, e3), "t");
      check(cudaEventElapsedTime(&t, e0, e3), "t");
      route_ms.push_back(a);
      routed_ms.push_back(b);
      finish_ms.push_back(c);
      total_ms.push_back(t);
      host_ms.push_back(host_elapsed);
    }
    auto median = [](std::vector<double> v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    const double flops = 2.0 * rows * (6.0 * 3 * kHidden * kInter / 4 + 3.0 * kHidden * kInter);
    std::printf("bench-prefill-ffn branch=%d rank %d rows=%d: total %.2f ms (%.2f us/row, %.1f TFLOPS incl. replicated shared) "
                "route %.2f routed %.2f shared+finish %.2f host %.2f\n",
                branch_mode, rank, rows, median(total_ms), median(total_ms) * 1000.0 / rows,
                flops / median(total_ms) / 1e9,
                median(route_ms), median(routed_ms), median(finish_ms), median(host_ms));
    std::fflush(stdout);
    for (auto* e : {&e0, &e1, &e2, &e3}) cudaEventDestroy(*e);
    mirage_v41_prefill_ffn_destroy(ffn);
    cudaStreamDestroy(stream);
  }
}

int main(int argc, char** argv) {
  bool decode = false, prefill = false, rows = false;
  std::string checkpoint_dir;
  int layer = 3;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--decode") decode = true;
    else if (arg == "--prefill") prefill = true;
    else if (arg == "--rows") rows = true;
    else if (arg == "--quick") quick = true;
    else if (arg == "--checkpoint" && i + 1 < argc) checkpoint_dir = argv[++i];
    else if (arg == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
    else if (arg == "--branch") {
      // P1 gate alone (parts-only fixture, < 2 GB): branch gather == default path.
      check(cudaSetDevice(0), "device");
      check(cudaFree(nullptr), "context");
      std::unique_ptr<Checkpoint> branch_checkpoint;
      for (int j = i + 1; j + 1 < argc; ++j)
        if (std::string(argv[j]) == "--checkpoint") branch_checkpoint = std::make_unique<Checkpoint>(argv[j + 1]);
      const Fixture parts(branch_checkpoint.get(), layer, true);
      std::uint64_t seed = 171;
      for (const int rows : {16, 17, 513, 2048, 4096}) prefill_branch_case(parts, rows, 1024, ++seed);
      for (const int rows : {17, 513}) prefill_branch_case(parts, rows, 1024, ++seed, true);
      if (failures != 0) {
        std::fprintf(stderr, "mirage_deepseek_v41_mxfp4_colsplit4_test --branch: %d failures\n", failures);
        return 1;
      }
      std::printf("mirage_deepseek_v41_mxfp4_colsplit4_test --branch: PASS (%s)\n", parts.source.c_str());
      return 0;
    }
    else if (arg.rfind("--bench-prefill=", 0) == 0) {
      std::vector<int> sizes;
      std::stringstream in(arg.substr(16));
      for (std::string item; std::getline(in, item, ',');) sizes.push_back(std::stoi(item));
      check(cudaSetDevice(0), "device");
      for (const int branch_mode : {0, 1, 3})
        for (const int rank : {0, 2}) bench_prefill(rank, sizes, branch_mode);
      return 0;
    } else {
      std::fputs("usage: mirage_deepseek_v41_mxfp4_colsplit4_test [--decode] [--prefill] [--rows] [--quick] "
                 "[--checkpoint DIR [--layer L]]\n", stderr);
      return 2;
    }
  }
  if (!decode && !prefill && !rows) decode = prefill = rows = true;
  check(cudaSetDevice(0), "device");
  check(cudaFree(nullptr), "context");
  std::unique_ptr<Checkpoint> checkpoint;
  if (!checkpoint_dir.empty()) checkpoint = std::make_unique<Checkpoint>(checkpoint_dir);
  test_contract();
  const Fixture fixture(checkpoint.get(), layer);
  Reference reference;
  if (decode) test_decode(fixture, reference);
  if (prefill) test_prefill(fixture, reference);
  if (rows) {
    test_rows(fixture, reference);
    test_window(fixture, reference);
  }
  if (failures != 0) {
    std::fprintf(stderr, "mirage_deepseek_v41_mxfp4_colsplit4_test: %d failures (%s)\n", failures, fixture.source.c_str());
    return 1;
  }
  std::printf("mirage_deepseek_v41_mxfp4_colsplit4_test: PASS (%s%s%s%s%s)\n", fixture.source.c_str(),
              decode ? ", decode" : "", prefill ? ", prefill" : "", rows ? ", rows" : "", quick ? ", quick" : "");
  return 0;
}

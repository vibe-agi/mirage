#include "generation.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "token_backend_service.hpp"
#include "session_backend_service.hpp"
#include "session_replica.hpp"
#include "tp2_link.hpp"
#include "v4_sampler.hpp"
#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"
#include "mirage/package_runtime.hpp"
#include "peer_connection.hpp"
#include "v4_prefill_chunk.hpp"
#include "v4_session_state.hpp"
#ifdef MIRAGE_V4_USE_RDMA
#include "rdma_peer.hpp"
#endif
#ifdef MIRAGE_V4_USE_NCCL
#include "spmd_collective.hpp"
#endif

#include <cuda.h>
#include <nvtx3/nvToolsExt.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace model = mirage::model_runtime_candidate;

extern "C" void mirage_deepseek_v4_set_variant_override(int);
namespace gpu = model::cuda;
namespace native = mirage::backends::deepseek_v4_ffn;
namespace wire = mirage::expert_transport;
namespace gen = mirage::experiments::full_target_runtime;
namespace service = mirage::model_service;
namespace v4s = mirage::experiments::deepseek_v4;
namespace v4p = mirage::experiments::deepseek_v4_prefill;
namespace v4st = mirage::experiments::deepseek_v4_state;
namespace tp2 = mirage::tp2_serving;
namespace {
#ifdef MIRAGE_V4_USE_RDMA
using ClusterPeer = wire::RdmaPeer;
#else
using ClusterPeer = wire::PeerConnection;
#endif
constexpr std::size_t hidden_bytes = 4096 * sizeof(std::uint16_t);
constexpr std::size_t partial_bytes = 4096 * sizeof(float);
constexpr std::size_t route_count = 6;
constexpr std::size_t request_bytes = hidden_bytes +
    route_count * (sizeof(std::uint32_t) + sizeof(float));
constexpr wire::FrameLimits wire_limits{partial_bytes, route_count, 1};
constexpr std::size_t expert_block_bytes = 13'369'344;
constexpr std::size_t expert_workspace_bytes = 65'536;
using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point started) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started)
          .count());
}

void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
void cuda(CUresult status, const char* why) {
  if (status != CUDA_SUCCESS) throw std::runtime_error(why);
}
std::vector<char> read(const fs::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("ModelRuntime Oracle extent differs: " +
                             path.string());
  std::vector<char> value(bytes);
  stream.seekg(0);
  require(static_cast<bool>(stream.read(value.data(), value.size())),
          "ModelRuntime Oracle read failed");
  return value;
}
std::vector<char> read_all(const fs::path& path) {
  return read(path, static_cast<std::size_t>(fs::file_size(path)));
}
std::vector<char> read_optional_all(const fs::path& path) {
  return fs::exists(path) ? read_all(path) : std::vector<char>{};
}
struct Context final {
  CUdevice device{};
  CUcontext value{};
  Context() {
    require(cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&device, 0) == CUDA_SUCCESS,
            "CUDA device is unavailable");
    int major{}, minor{}, sms{};
    require(cuDeviceGetAttribute(&major,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&minor,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&sms,
                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) == CUDA_SUCCESS &&
            major == 12 && minor == 1 && sms == 48,
            "V4 ModelRuntime gate requires GB10 sm_121/48-SM");
    require(cuDevicePrimaryCtxRetain(&value, device) == CUDA_SUCCESS,
            "retain CUDA context failed");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push CUDA context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
// Model-private shared-FFN overlap: one non-blocking side stream and two
// disable-timing events. V4 Plugins fork the shared FFN through ActivationInput
// and join it before every routed Expert launch, so the side work is always
// ordered after the main stream's prior work and back into it within a layer.
struct SharedOverlap final {
  std::shared_ptr<Context> context;
  CUstream side{};
  CUevent ready{}, done{};
  bool forked{};
  explicit SharedOverlap(std::shared_ptr<Context> owner) : context(std::move(owner)) {
    cuda(cuStreamCreate(&side, CU_STREAM_NON_BLOCKING), "V4 shared side stream failed");
    cuda(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING), "V4 shared ready event failed");
    cuda(cuEventCreate(&done, CU_EVENT_DISABLE_TIMING), "V4 shared done event failed");
  }
  ~SharedOverlap() {
    if (cuStreamSynchronize(side) != CUDA_SUCCESS ||
        cuEventDestroy(done) != CUDA_SUCCESS || cuEventDestroy(ready) != CUDA_SUCCESS ||
        cuStreamDestroy(side) != CUDA_SUCCESS) std::terminate();
  }
  static bool fork(void* opaque, void* main, void** side_stream) noexcept {
    auto* self = static_cast<SharedOverlap*>(opaque);
    if (!self || !main || !side_stream) return false;
    // A fork left unjoined by a failed step is joined here before reuse.
    if (self->forked && !join(opaque, main)) return false;
    const auto stream = static_cast<CUstream>(main);
    if (cuEventRecord(self->ready, stream) != CUDA_SUCCESS ||
        cuStreamWaitEvent(self->side, self->ready, 0) != CUDA_SUCCESS) return false;
    self->forked = true;
    *side_stream = self->side;
    return true;
  }
  static bool join(void* opaque, void* main) noexcept {
    auto* self = static_cast<SharedOverlap*>(opaque);
    if (!self || !main) return false;
    if (!self->forked) return true;
    const auto stream = static_cast<CUstream>(main);
    if (cuEventRecord(self->done, self->side) != CUDA_SUCCESS) return false;
    self->forked = false;
    return cuStreamWaitEvent(stream, self->done, 0) == CUDA_SUCCESS;
  }
};
// Activation-time device placement of the verified Resident image. The bytes are
// copied unchanged and read back; the loader keeps its mapped source image.
struct DeviceResidentImage final {
  std::shared_ptr<Context> context;
  CUdeviceptr base{};
  ~DeviceResidentImage() {
    if (!base) return;
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) std::terminate();
    const bool push = current != context->value;
    if ((push && cuCtxPushCurrent(context->value) != CUDA_SUCCESS) ||
        cuMemFree(base) != CUDA_SUCCESS ||
        (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != context->value)))
      std::terminate();
  }
};
struct DeviceBuffer final {
  CUdeviceptr value{};
  explicit DeviceBuffer(std::size_t bytes) { cuda(cuMemAlloc(&value, bytes), "CUDA allocation failed"); }
  DeviceBuffer(const fs::path& path, std::size_t bytes) {
    cuda(cuMemAlloc(&value, bytes), "CUDA file allocation failed");
    try {
      std::ifstream stream(path, std::ios::binary | std::ios::ate);
      require(stream && stream.tellg() == static_cast<std::streamoff>(bytes),
              "CUDA-ready owner operand extent differs");
      stream.seekg(0);
      constexpr std::size_t chunk_bytes = 64ULL * 1024 * 1024;
      std::vector<char> chunk(std::min(bytes, chunk_bytes));
      for (std::size_t offset = 0; offset < bytes;) {
        const auto count = std::min(chunk.size(), bytes - offset);
        require(static_cast<bool>(stream.read(chunk.data(), count)),
                "CUDA-ready owner operand read failed");
        cuda(cuMemcpyHtoD(value + offset, chunk.data(), count),
             "CUDA-ready owner operand upload failed");
        offset += count;
      }
    } catch (...) {
      static_cast<void>(cuMemFree(value));
      value = 0;
      throw;
    }
  }
  ~DeviceBuffer() { if (value && cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
};

struct FusedOwnerSet final {
  std::uint32_t owner{};
  std::vector<std::array<std::unique_ptr<DeviceBuffer>, 4>> storage;
  std::vector<native::FusedOwnerLayer> layers;
};

struct PackedTpSet final {
  std::uint32_t rank{};
  std::vector<std::array<std::unique_ptr<DeviceBuffer>, 6>> storage;
  std::vector<native::PackedTpLayer> layers;
};

std::unique_ptr<PackedTpSet> load_packed_tp(int rank) {
  const auto* encoded_root = std::getenv("MIRAGE_V4_B12X_TP_ROOT");
  if (!encoded_root) return {};
  require(rank == 0 || rank == 1,
          "V4 packed TP activation requires an SPMD rank");
  const fs::path root(encoded_root);
  require(fs::is_directory(root) && !fs::is_symlink(root),
          "V4 packed TP root differs");
  auto result = std::make_unique<PackedTpSet>();
  result->rank = static_cast<std::uint32_t>(rank);
  result->storage.reserve(43);
  result->layers.reserve(43);
  constexpr std::array<const char*, 6> names{
      "w13.i32", "w13_scale.u8", "w13_global_scale.f32",
      "w2.i32", "w2_scale.u8", "w2_global_scale.f32"};
  constexpr std::array<std::size_t, 6> sizes{
      1'073'741'824, 67'108'864, 1'024,
      536'870'912, 33'554'432, 1'024};
  for (std::size_t layer = 0; layer < 43; ++layer) {
    const auto directory = root / ("layer-" + std::to_string(layer));
    if (!fs::is_directory(directory)) break;
    const auto receipt_bytes = read_all(directory / "receipt.json");
    const auto receipt = nlohmann::json::parse(receipt_bytes.begin(),
                                                receipt_bytes.end());
    require(receipt.at("schema_version") == 1 &&
                receipt.at("layer") == layer &&
                receipt.at("rank") == rank &&
                receipt.at("target_sm") == "sm_121" &&
                receipt.at("provider_layout") ==
                    "b12x-w4a16-packed-tp2-e256-i1024-e8m0-k32",
            "V4 packed TP receipt differs");
    std::array<std::unique_ptr<DeviceBuffer>, 6> buffers;
    for (std::size_t index = 0; index < names.size(); ++index) {
      const auto& artifact = receipt.at("artifacts").at(names[index]);
      require(artifact.at("bytes") == sizes[index],
              "V4 packed TP artifact receipt differs");
      buffers[index] = std::make_unique<DeviceBuffer>(directory / names[index],
                                                       sizes[index]);
    }
    result->layers.push_back({
        reinterpret_cast<const void*>(buffers[0]->value),
        reinterpret_cast<const void*>(buffers[1]->value),
        reinterpret_cast<const void*>(buffers[2]->value),
        reinterpret_cast<const void*>(buffers[3]->value),
        reinterpret_cast<const void*>(buffers[4]->value),
        reinterpret_cast<const void*>(buffers[5]->value)});
    result->storage.push_back(std::move(buffers));
    std::cerr << "V4 packed TP loaded layer " << layer << '\n';
  }
  require(!result->layers.empty(), "V4 packed TP layer sequence is empty");
  for (std::size_t layer = result->layers.size(); layer < 43; ++layer)
    require(!fs::exists(root / ("layer-" + std::to_string(layer))),
            "V4 packed TP layer sequence has a gap");
  return result;
}

std::unique_ptr<FusedOwnerSet> load_fused_owner() {
  const auto* encoded_root = std::getenv("MIRAGE_V4_B12X_OWNER_ROOT");
  const auto* encoded_owner = std::getenv("MIRAGE_V4_B12X_OWNER_ID");
  if (!encoded_root && !encoded_owner) return {};
  require(encoded_root && encoded_owner,
          "V4 fused owner activation is only partially configured");
  unsigned owner{};
  const auto* end = encoded_owner + std::strlen(encoded_owner);
  const auto parsed = std::from_chars(encoded_owner, end, owner);
  require(parsed.ec == std::errc{} && parsed.ptr == end && owner < 2,
          "V4 fused owner identity differs");

  const fs::path root(encoded_root);
  require(fs::is_directory(root) && !fs::is_symlink(root),
          "V4 fused owner root differs");
  auto result = std::make_unique<FusedOwnerSet>();
  result->owner = owner;
  result->storage.reserve(43);
  result->layers.reserve(43);
  constexpr std::array<const char*, 4> names{
      "w13.u8", "w13_scale.u8", "w2.u8", "w2_scale.u8"};
  constexpr std::array<std::size_t, 4> sizes{
      1'073'741'824, 67'108'864, 536'870'912, 33'554'432};
  for (std::size_t layer = 0; layer < 43; ++layer) {
    const auto directory = root / ("layer-" + std::to_string(layer));
    if (!fs::is_directory(directory)) break;
    const auto receipt_bytes = read_all(directory / "receipt.json");
    const auto receipt = nlohmann::json::parse(receipt_bytes.begin(),
                                                receipt_bytes.end());
    require(receipt.at("schema_version") == 1 &&
                receipt.at("layer") == layer && receipt.at("owner") == owner &&
                receipt.at("global_expert_start") == owner * 128 &&
                receipt.at("experts") == 128 &&
                receipt.at("target_sm") == "sm_121" &&
                receipt.at("provider_layout") ==
                    "b12x-w4a16-modelopt-w31-e8m0-k32",
            "V4 fused owner receipt differs");
    std::array<std::unique_ptr<DeviceBuffer>, 4> buffers;
    for (std::size_t index = 0; index < names.size(); ++index) {
      const auto& artifact = receipt.at("artifacts").at(names[index]);
      require(artifact.at("bytes") == sizes[index],
              "V4 fused owner artifact receipt differs");
      buffers[index] = std::make_unique<DeviceBuffer>(directory / names[index],
                                                       sizes[index]);
    }
    result->layers.push_back({
        reinterpret_cast<const void*>(buffers[0]->value),
        reinterpret_cast<const void*>(buffers[1]->value),
        reinterpret_cast<const void*>(buffers[2]->value),
        reinterpret_cast<const void*>(buffers[3]->value)});
    result->storage.push_back(std::move(buffers));
    std::cerr << "V4 fused owner loaded layer " << layer << '\n';
  }
  require(!result->layers.empty(), "V4 fused owner layer sequence is empty");
  for (std::size_t layer = result->layers.size(); layer < 43; ++layer)
    require(!fs::exists(root / ("layer-" + std::to_string(layer))),
            "V4 fused owner layer sequence has a gap");
  return result;
}
int configured_spmd_rank() {
  const auto* encoded = std::getenv("MIRAGE_V4_SPMD_RANK");
  if (!encoded) return -1;
  unsigned rank{};
  const auto* end = encoded + std::strlen(encoded);
  const auto parsed = std::from_chars(encoded, end, rank);
  require(parsed.ec == std::errc{} && parsed.ptr == end && rank < 2,
          "V4 SPMD rank differs");
  return static_cast<int>(rank);
}
struct Stream final {
  CUstream value{};
  Stream() { cuda(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "CUDA stream creation failed"); }
  ~Stream() {
    if (value && (cuStreamSynchronize(value) != CUDA_SUCCESS ||
                  cuStreamDestroy(value) != CUDA_SUCCESS)) std::terminate();
  }
};
struct PinnedBuffer final {
  void* value{};
  explicit PinnedBuffer(std::size_t bytes) { cuda(cuMemHostAlloc(&value, bytes, 0), "pinned allocation failed"); }
  ~PinnedBuffer() { if (value && cuMemFreeHost(value) != CUDA_SUCCESS) std::terminate(); }
};

const mirage::TensorViewDescriptor expert_views[]{
    {"w1_weight_fp4", 0, 4'194'304, mirage::ScalarType::nvfp4_packed, 2,
     {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
    {"w1_scale_e8m0", 4'194'304, 262'144, mirage::ScalarType::uint8, 2,
     {2048, 128, 0, 0}, {128, 1, 0, 0}},
    {"w2_weight_fp4", 4'456'448, 4'194'304, mirage::ScalarType::nvfp4_packed, 2,
     {4096, 2048, 0, 0}, {2048, 1, 0, 0}},
    {"w2_scale_e8m0", 8'650'752, 262'144, mirage::ScalarType::uint8, 2,
     {4096, 64, 0, 0}, {64, 1, 0, 0}},
    {"w3_weight_fp4", 8'912'896, 4'194'304, mirage::ScalarType::nvfp4_packed, 2,
     {2048, 4096, 0, 0}, {4096, 1, 0, 0}},
    {"w3_scale_e8m0", 13'107'200, 262'144, mirage::ScalarType::uint8, 2,
     {2048, 128, 0, 0}, {128, 1, 0, 0}},
};
const mirage::PackageKernelDescriptor expert_package{
    "deepseek_v4.fp4_routed_expert.v1", "sm_121",
    "fp4-e2m1-ue8m0-a128-w32-v1", expert_block_bytes,
    expert_workspace_bytes, expert_views, std::size(expert_views), 4096, 1};
const mirage::RuntimeTensorDescriptorV1 owner_inputs[]{
    {"owner.hidden", hidden_bytes, mirage::ScalarType::bf16, 2,
     {1, 4096, 0, 0}, {4096, 1, 0, 0}},
    {"owner.route_ids", route_count * sizeof(std::int32_t),
     mirage::ScalarType::int32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}},
    {"owner.route_weights", route_count * sizeof(float),
     mirage::ScalarType::fp32, 2, {1, 6, 0, 0}, {6, 1, 0, 0}},
};
const mirage::RuntimeTensorDescriptorV1 owner_output{
    "owner.partial", partial_bytes, mirage::ScalarType::fp32, 2,
    {1, 4096, 0, 0}, {4096, 1, 0, 0}};
const mirage::ResidentNodeDescriptorV1 owner_node{
    "layer.0.experts", "deepseek_v4.fp4_routed_expert.v1", "sm_121",
    expert_workspace_bytes, 256, owner_inputs, std::size(owner_inputs),
    &owner_output, 1, nullptr, 0, nullptr, 0};
const mirage::RoutedDomainDescriptorV1 owner_domain{0, 0, 256, route_count};

// The pair's endpoints and frame identity (tp2_serving/tp2_link.hpp).
using EndpointConfig = tp2::EndpointConfig;
using tp2::endpoint_config;
wire::Deadline deadline() {
  return std::chrono::steady_clock::now() + std::chrono::seconds(300);
}
wire::FrameHeader frame(wire::MessageKind kind, const EndpointConfig& config,
                        std::uint64_t sequence, std::uint64_t session,
                        std::uint64_t position, bool data,
                        std::uint32_t node = 0, std::uint32_t domain = 0) {
  return {kind, config.deployment, config.connection, sequence, session,
          position, 1, node, domain, data ? 1U : 0U, data ? 6U : 0U,
          wire::RemoteStatus::success};
}
void send(ClusterPeer& peer, const EndpointConfig& config,
          const wire::FrameHeader& header, std::span<const std::byte> payload,
          const std::atomic_bool& cancelled) {
#ifdef MIRAGE_V4_USE_RDMA
  require(peer.send(config.key, header, payload, deadline(), cancelled) ==
              wire::IoStatus::success,
          "V4 cluster send failed");
#else
  require(wire::send_frame(peer.fd(), config.key, header, payload, wire_limits,
                           deadline(), cancelled) == wire::IoStatus::success,
          "V4 cluster send failed");
#endif
}
wire::ReceivedFrame receive(ClusterPeer& peer,
                            const EndpointConfig& config,
                            std::span<std::byte> payload,
                            const std::atomic_bool& cancelled) {
#ifdef MIRAGE_V4_USE_RDMA
  const auto result = peer.receive(config.key, payload, deadline(), cancelled);
#else
  const auto result = wire::receive_frame(peer.fd(), config.key, payload,
                                          wire_limits, deadline(), cancelled);
#endif
  require(result.status == wire::IoStatus::success,
          "V4 cluster receive failed");
  return result;
}

struct OwnerBindings final {
  std::array<mirage::RoutedExpertBindingV1, route_count> bindings{};
  std::array<std::uint32_t, route_count> ordinals{}, ids{};
  std::size_t count{};
  bool acquired{};
};
OwnerBindings select_owner(std::uint32_t owner, std::uint32_t layer,
                           std::span<const std::uint32_t> route_ids) {
  require(owner < 2 && layer < 43 && route_ids.size() == route_count,
          "V4 owner route set differs");
  OwnerBindings result;
  for (std::size_t ordinal = 0; ordinal < route_ids.size(); ++ordinal) {
    const auto expert = route_ids[ordinal];
    require(expert < 256, "V4 route ID differs");
    if (expert / 128 != owner) continue;
    for (std::size_t prior = 0; prior < ordinal; ++prior)
      require(route_ids[prior] != expert, "V4 route row repeats an Expert");
    result.ordinals[result.count] = static_cast<std::uint32_t>(ordinal);
    result.ids[result.count] = expert;
    ++result.count;
  }
  return result;
}
OwnerBindings acquire_owner(model::PackageRuntimeExpertStore& store,
                            std::uint32_t owner, std::uint32_t layer,
                            std::span<const std::uint32_t> route_ids,
                            const std::atomic_bool& cancelled) {
  auto result = select_owner(owner, layer, route_ids);
  if (!result.count) return result;
  std::array<mirage::ExpertKey, route_count> keys{};
  for (std::size_t index = 0; index < result.count; ++index)
    keys[index] = {layer, result.ids[index]};
  store.acquire(0, std::span(keys).first(result.count), cancelled);
  result.acquired = true;
  try {
    const auto experts = store.experts(0);
    require(experts.size() == result.count,
            "V4 owner Lease cardinality differs");
    for (std::size_t index = 0; index < result.count; ++index) {
      const auto found = std::find_if(experts.begin(), experts.end(), [&](const auto& item) {
        return item.key == keys[index];
      });
      require(found != experts.end() && found->generation != 0 &&
                  found->block_bytes == expert_block_bytes,
              "V4 owner Lease identity differs");
      result.bindings[index] = {layer, result.ids[index], found->page_index,
                                found->generation, found->device_block,
                                found->block_bytes};
    }
  } catch (...) {
    store.release(0);
    throw;
  }
  return result;
}

struct ClusterDomain {
  std::uint32_t layer{}, node{};
};
std::vector<ClusterDomain> cluster_domains(const model::PlanSpec& plan) {
  // The position limit is the Package's own capacity (Plan max_positions,
  // which the Plugin validates per node against its tables and state).
  require(plan.max_sessions == 1 && plan.max_positions > 0 &&
              !plan.routed_domains.empty() &&
              plan.routed_domains.size() <= 43,
          "V4 bounded cluster Plan differs");
  std::vector<ClusterDomain> result;
  result.reserve(plan.routed_domains.size());
  for (const auto& domain : plan.routed_domains) {
    require(domain.layer_id < 43 && domain.expert_id_start == 0 &&
                domain.expert_count == 256 && domain.top_k == route_count &&
                domain.expert_pool == 0 && domain.expert_node < plan.nodes.size() &&
                (result.empty() || result.back().layer < domain.layer_id),
            "V4 cluster domain geometry/order differs");
    result.push_back({domain.layer_id, static_cast<std::uint32_t>(domain.expert_node)});
  }
  return result;
}
class BoundedClusterStore final : public model::ExpertStorePort {
 public:
  static constexpr std::size_t additional_allocation_reserve =
      64ULL * 1024 * 1024;
  BoundedClusterStore(std::unique_ptr<mirage::PackageRuntime> pool,
                     const model::PlanSpec& plan,
                     std::shared_ptr<const native::ActivationInput> activation,
                     EndpointConfig config)
      : domains_(cluster_domains(plan)), positions_(plan.max_positions),
        config_(std::move(config)), local_(std::move(pool), 1),
        activation_(std::move(activation)), remote_(partial_bytes),
        staging_(request_bytes + partial_bytes),
        peer_(false,
#ifdef MIRAGE_V4_USE_RDMA
              config_.endpoint.local_ip, config_.endpoint.peer_ip,
              config_.endpoint.port, wire_limits,
#else
              config_.endpoint,
#endif
              deadline(), cancelled_),
        admitted_(domains_.size()) {
    const auto contract = local_.contract();
    require(contract.kernel_id == expert_package.kernel_id &&
                contract.target_sm == expert_package.target_sm &&
                contract.quantization_id == expert_package.quantization_id &&
                contract.block_alignment == 4096 &&
                contract.block_bytes == expert_block_bytes &&
                contract.workspace_bytes_per_token == expert_workspace_bytes &&
                contract.workspace_max_tokens == 1 &&
                contract.session_capacity == 1 && contract.supports_routed_launch,
            "V4 cluster Expert contract differs");
    const auto& plugin = native::routed_plugin();
    const char* reason{};
    instance_.reset(plugin.create(activation_.get(), &expert_package, &reason));
    require(instance_ != nullptr,
            reason == nullptr ? "V4 cluster Plugin activation failed" : reason);
    send(peer_, config_, frame(wire::MessageKind::hello, config_, 1, 0, 0, false),
         {}, cancelled_);
    const auto ready = receive(peer_, config_, {}, cancelled_);
    require(ready.header == frame(wire::MessageKind::ready, config_, 1, 0, 0, false) &&
                ready.payload_bytes == 0,
            "V4 Worker ready identity differs");
  }

  ~BoundedClusterStore() override {
    peer_.close();
    if (pending_) {
      if (cuCtxSynchronize() != CUDA_SUCCESS) std::terminate();
      local_.release(0);
    }
  }

  model::ExpertStoreContract contract() const noexcept override {
    return local_.contract();
  }

  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    const auto found = std::find_if(domains_.begin(), domains_.end(), [&](const auto& value) {
      return value.layer == domain.layer_id;
    });
    require(found != domains_.end(), "V4 cluster routed domain is absent");
    const auto index = static_cast<std::size_t>(found - domains_.begin());
    require(admitted_[index] == nullptr && requests_ == 0,
            "V4 cluster routed node repeated/sealed");
    local_.validate_routed_node(node, domain);
    const char* reason{};
    require(native::routed_plugin().validate_node(instance_.get(), &node, &domain, &reason),
            reason == nullptr ? "V4 cluster routed node rejected" : reason);
    admitted_[index] = &node;
  }

  void dispatch_routed(std::size_t slot, const model::RoutedDispatch& input,
                       const std::atomic_bool& cancelled) override {
    require(slot == 0 && !pending_ && !poisoned_ && !finished_ &&
                cursor_ < domains_.size() && input.domain != nullptr &&
                input.domain->layer_id == domains_[cursor_].layer &&
                input.launch.descriptor == admitted_[cursor_] &&
                input.launch.inputs != nullptr && input.launch.outputs != nullptr &&
                input.launch.workspace != nullptr && input.launch.stream != nullptr &&
                input.launch.tokens == 1 && input.route_ids.size() == route_count &&
                input.demand.size() == route_count && input.launch.session_id != 0 &&
                input.launch.position < positions_ &&
                next_sequence_ < std::numeric_limits<std::uint64_t>::max() &&
                (cursor_ == 0 || (step_session_ == input.launch.session_id &&
                                 step_position_ == input.launch.position)),
            "V4 cluster dispatch differs");
    if (cancelled.load(std::memory_order_acquire))
      throw model::ExpertStoreError(model::ExpertStoreErrorCode::cancelled,
                                    "V4 cluster dispatch cancelled");
    auto* host = static_cast<std::byte*>(staging_.value);
    try {
      if (cursor_ == 0) {
        step_session_ = input.launch.session_id;
        step_position_ = input.launch.position;
      }
      const auto domain = domains_[cursor_];
      for (std::size_t index = 0; index < route_count; ++index) {
        require(input.route_ids[index] < 256,
                "V4 cluster route ID is outside the domain");
        require(std::count(input.demand.begin(), input.demand.end(),
                           mirage::ExpertKey{domain.layer, input.route_ids[index]}) == 1,
                "V4 cluster demand identity differs");
        std::memcpy(host + index * sizeof(std::uint32_t),
                    &input.route_ids[index], sizeof(std::uint32_t));
      }
      const auto stream = static_cast<CUstream>(input.launch.stream);
      auto phase = Clock::now();
      cuda(cuMemcpyDtoHAsync(host + route_count * sizeof(std::uint32_t),
                             reinterpret_cast<CUdeviceptr>(input.launch.inputs[2]),
                             route_count * sizeof(float), stream),
           "V4 cluster weight readback failed");
      cuda(cuMemcpyDtoHAsync(host + route_count *
                                 (sizeof(std::uint32_t) + sizeof(float)),
                             reinterpret_cast<CUdeviceptr>(input.launch.inputs[0]),
                             hidden_bytes, stream),
           "V4 cluster hidden readback failed");
      cuda(cuStreamSynchronize(stream), "V4 cluster upstream drain failed");
      drain_ns_ += elapsed_ns(phase);

      const auto execute = frame(wire::MessageKind::execute, config_, next_sequence_,
                                 input.launch.session_id, input.launch.position, true,
                                 domain.node, domain.layer);
      phase = Clock::now();
      send(peer_, config_, execute, std::span(host, request_bytes), cancelled);
      send_ns_ += elapsed_ns(phase);

      phase = Clock::now();
      auto local = activation_->fused_owner_layer_count
                       ? select_owner(0, domain.layer, input.route_ids)
                       : acquire_owner(local_, 0, domain.layer, input.route_ids,
                                       cancelled);
      pending_ = true;
      pending_acquired_ = local.acquired;
      local_routes_ += local.count;
      remote_routes_ += route_count - local.count;
      empty_remote_ += local.count == route_count;
      const native::OwnerSubsetLaunch launch{
          input.launch.descriptor, input.domain, local.bindings.data(),
          local.ordinals.data(), local.ids.data(), local.count, 0,
          input.launch.inputs[0], input.launch.inputs[1], input.launch.inputs[2],
          input.launch.outputs[0],
          input.launch.workspace, input.workspace_bytes, input.launch.stream};
      require(native::launch_owner_subset(instance_.get(), launch) ==
                  mirage::KernelStatusV1::success,
              "V4 Head owner subset failed");
      local_enqueue_ns_ += elapsed_ns(phase);

      phase = Clock::now();
      auto response = receive(peer_, config_,
                              std::span(host + request_bytes, partial_bytes),
                              cancelled);
      receive_ns_ += elapsed_ns(phase);
      require(response.header == frame(wire::MessageKind::result, config_,
                                       next_sequence_, input.launch.session_id,
                                       input.launch.position, true,
                  domain.node, domain.layer) &&
                  response.payload_bytes == partial_bytes,
              "V4 Worker result identity differs");
      phase = Clock::now();
      cuda(cuMemcpyHtoDAsync(remote_.value, host + request_bytes, partial_bytes,
                             stream),
           "V4 Worker partial upload failed");
      require(native::add_owner_partial(
                  instance_.get(), reinterpret_cast<const void*>(remote_.value),
                  input.launch.outputs[0], input.launch.stream) ==
                  mirage::KernelStatusV1::success,
              "V4 owner partial reduction failed");
      reduce_enqueue_ns_ += elapsed_ns(phase);
      ++next_sequence_;
      ++requests_;
      cursor_ = (cursor_ + 1) % domains_.size();
    } catch (...) {
      poisoned_ = true;
      peer_.close();
      throw;
    }
  }

  void release(std::size_t slot) noexcept override {
    if (slot != 0 || !pending_) return;
    if (pending_acquired_) local_.release(0);
    pending_ = pending_acquired_ = false;
  }

  void shutdown() noexcept override {
    cancelled_.store(true, std::memory_order_release);
    if (!finished_) peer_.close();
    local_.shutdown();
  }

  void finish() {
    require(!pending_ && !poisoned_ && !finished_ && cursor_ == 0,
            "V4 cluster close requires an idle healthy store");
    send(peer_, config_, frame(wire::MessageKind::close, config_, next_sequence_,
                               0, 0, false), {}, cancelled_);
    const auto closed = receive(peer_, config_, {}, cancelled_);
    require(closed.header == frame(wire::MessageKind::close, config_,
                                   next_sequence_, 0, 0, false) &&
                closed.payload_bytes == 0,
            "V4 Worker close identity differs");
    peer_.close();
    finished_ = true;
    if (requests_)
      std::cerr << "V4 Head phase mean_ms: requests=" << requests_
                << " drain=" << drain_ns_ / requests_ / 1.0e6
                << " send=" << send_ns_ / requests_ / 1.0e6
                << " local_enqueue=" << local_enqueue_ns_ / requests_ / 1.0e6
                << " receive=" << receive_ns_ / requests_ / 1.0e6
                << " reduce_enqueue=" << reduce_enqueue_ns_ / requests_ / 1.0e6
                << '\n';
  }

  std::size_t requests() const noexcept { return requests_; }
  std::size_t local_routes() const noexcept { return local_routes_; }
  std::size_t remote_routes() const noexcept { return remote_routes_; }
  std::size_t empty_remote() const noexcept { return empty_remote_; }

 private:
  std::vector<ClusterDomain> domains_;
  std::uint64_t positions_{};
  EndpointConfig config_;
  model::PackageRuntimeExpertStore local_;
  std::shared_ptr<const native::ActivationInput> activation_;
  std::unique_ptr<void, mirage::DestroyRoutedKernelV1> instance_{
      nullptr, native::routed_plugin().destroy};
  DeviceBuffer remote_;
  PinnedBuffer staging_;
  std::atomic_bool cancelled_{false};
  ClusterPeer peer_;
  mutable std::vector<const mirage::ResidentNodeDescriptorV1*> admitted_;
  bool pending_{}, pending_acquired_{}, poisoned_{}, finished_{};
  std::uint64_t next_sequence_{2};
  std::uint64_t step_session_{}, step_position_{};
  std::size_t cursor_{};
  std::size_t requests_{}, local_routes_{}, remote_routes_{}, empty_remote_{};
  std::uint64_t drain_ns_{}, send_ns_{}, local_enqueue_ns_{}, receive_ns_{},
      reduce_enqueue_ns_{};
};

#ifdef MIRAGE_V4_USE_NCCL
// The pair's NCCL collectives (tp2_serving/spmd_collective.hpp), bootstrapped
// over this harness's cluster peer with its frame limits.
using SpmdCollective = tp2::SpmdCollective<ClusterPeer>;

bool spmd_all_reduce_fp32(void* opaque, const void* input, void* output,
                          std::size_t count, void* stream) noexcept {
  return SpmdCollective::reduce_fp32(opaque, input, output, count, stream);
}
bool spmd_all_reduce_bf16(void* opaque, const void* input, void* output,
                          std::size_t count, void* stream) noexcept {
  return SpmdCollective::reduce_bf16(opaque, input, output, count, stream);
}
bool spmd_all_gather_fp32(void* opaque, const void* input, void* output,
                          std::size_t count, void* stream) noexcept {
  return SpmdCollective::gather_fp32(opaque, input, output, count, stream);
}
bool spmd_side_all_gather_fp32(void* opaque, void* const* outputs,
                               const std::size_t* counts, std::size_t count,
                               void* stream) noexcept {
  return SpmdCollective::side_gather_fp32(opaque, outputs, counts, count, stream);
}

class SpmdTpStore final : public model::ExpertStorePort {
 public:
  static constexpr std::size_t additional_allocation_reserve =
      64ULL * 1024 * 1024;

  SpmdTpStore(std::unique_ptr<mirage::PackageRuntime> pool,
                 const model::PlanSpec& plan,
                 std::shared_ptr<const native::ActivationInput> activation,
                 std::shared_ptr<SpmdCollective> collective)
      : domains_(cluster_domains(plan)), positions_(plan.max_positions),
        local_(std::move(pool), 1), activation_(std::move(activation)),
        collective_(std::move(collective)),
        admitted_(domains_.size()) {
    const auto deferred = static_cast<std::size_t>(std::count_if(
        plan.nodes.begin(), plan.nodes.end(), [](const auto& node) {
          return node.kernel_id == "deepseek_v4.ffn_combine_tp2.v1" ||
                 node.kernel_id == "deepseek_v4.ffn_combine_tp2_bf16.v1";
        }));
    require(deferred == 0 || deferred == domains_.size(),
            "V4 SPMD local FFN reduction closure differs");
    defer_ffn_reduce_ = deferred != 0;
    // A bounded nonzero-layer Plan may use its already frozen packed prefix.
    // Native shard lookup uses the checkpoint layer ID, not Plan ordinal zero.
    require(collective_ && !domains_.empty() &&
                domains_.back().layer < activation_->packed_tp_layer_count &&
                activation_->tensor_parallel_rank == collective_->rank() &&
                activation_->tensor_parallel_world == 2,
            "V4 SPMD packed TP activation differs");
    const auto contract = local_.contract();
    require(contract.kernel_id == expert_package.kernel_id &&
                contract.target_sm == expert_package.target_sm &&
                contract.quantization_id == expert_package.quantization_id &&
                contract.block_alignment == 4096 &&
                contract.block_bytes == expert_block_bytes &&
                contract.workspace_bytes_per_token == expert_workspace_bytes &&
                contract.workspace_max_tokens == 1 &&
                contract.session_capacity == 1 && contract.supports_routed_launch,
            "V4 SPMD Expert contract differs");
    const auto& plugin = native::routed_plugin();
    const char* reason{};
    instance_.reset(plugin.create(activation_.get(), &expert_package, &reason));
    require(instance_ != nullptr,
            reason == nullptr ? "V4 SPMD Plugin activation failed" : reason);
  }

  ~SpmdTpStore() override {
    if (pending_ && cuCtxSynchronize() != CUDA_SUCCESS) std::terminate();
  }

  model::ExpertStoreContract contract() const noexcept override {
    return local_.contract();
  }

  void validate_routed_node(const mirage::ResidentNodeDescriptorV1& node,
                            const mirage::RoutedDomainDescriptorV1& domain) const override {
    const auto found = std::find_if(domains_.begin(), domains_.end(), [&](const auto& value) {
      return value.layer == domain.layer_id;
    });
    require(found != domains_.end(), "V4 SPMD routed domain is absent");
    const auto index = static_cast<std::size_t>(found - domains_.begin());
    require(admitted_[index] == nullptr && launches_ == 0,
            "V4 SPMD routed node repeated/sealed");
    local_.validate_routed_node(node, domain);
    const char* reason{};
    require(native::routed_plugin().validate_node(instance_.get(), &node, &domain, &reason),
            reason == nullptr ? "V4 SPMD routed node rejected" : reason);
    admitted_[index] = &node;
  }

  void dispatch_routed(std::size_t slot, const model::RoutedDispatch& input,
                       const std::atomic_bool& cancelled) override {
    require(!device_routes_ && slot == 0 && !pending_ && input.domain &&
                input.route_ids.size() == route_count &&
                input.demand.size() == route_count &&
                input.workspace_bytes == expert_workspace_bytes,
            "V4 SPMD host dispatch differs");
    for (const auto expert : input.route_ids)
      require(expert < 256 &&
                  std::count(input.demand.begin(), input.demand.end(),
                             mirage::ExpertKey{input.domain->layer_id, expert}) == 1,
              "V4 SPMD route identity differs");
    submit(input.launch, *input.domain, input.route_ids.data(), cancelled);
  }

  void begin_step(std::size_t slot, model::StreamHandle stream,
                  bool graph_replay) override {
    require(slot == 0 && !pending_ && !poisoned_ && !finished_ &&
                cursor_ == 0 && stream > 2,
            "V4 SPMD step lifecycle differs");
    step_stream_ = stream;
    capture_step_ = false;
    if (graph_replay) {
      require(device_routes_, "V4 SPMD graph requires device routes");
      pending_ = true;
    } else if (device_routes_)
      cuda(cuMemsetD32Async(device_status_.value, 0, 1,
                           reinterpret_cast<CUstream>(stream)),
           "V4 SPMD device status initialization failed");
  }

  bool try_dispatch_resident(std::size_t slot, const mirage::ResidentLaunchV1& launch,
                              const mirage::RoutedDomainDescriptorV1& domain,
                              const std::atomic_bool& cancelled) override {
    if (!device_routes_) return false;
    require(slot == 0 && reinterpret_cast<model::StreamHandle>(launch.stream) == step_stream_,
            "V4 SPMD device dispatch stream differs");
    submit(launch, domain, nullptr, cancelled);
    return true;
  }

  void complete_step(std::size_t slot) override {
    if (!device_routes_) return;
    require(slot == 0 && pending_ && !poisoned_ && cursor_ == 0,
            "V4 SPMD device step is incomplete");
    std::uint32_t status{};
    cuda(cuMemcpyDtoH(&status, device_status_.value, sizeof(status)),
         "V4 SPMD device status read failed");
    if (status) {
      poisoned_ = true;
      throw model::ExpertStoreError(model::ExpertStoreErrorCode::launch_failure,
                                    "V4 SPMD device Router validation failed");
    }
    // ModelRuntime has drained the stream before this completion hook. Unlike
    // the host-demand path, a successful resident step has no per-node release.
    pending_ = false;
  }

 private:
  void submit(const mirage::ResidentLaunchV1& input,
              const mirage::RoutedDomainDescriptorV1& domain,
              const std::uint32_t* expected_ids,
              const std::atomic_bool& cancelled) {
    require(!poisoned_ && !finished_ && cursor_ < domains_.size() &&
                domain.layer_id == domains_[cursor_].layer &&
                input.descriptor == admitted_[cursor_] &&
                input.inputs && input.outputs && input.workspace && input.stream &&
                input.tokens == 1 && input.session_id != 0 &&
                input.position < positions_ &&
                (cursor_ == 0 || (step_session_ == input.session_id &&
                                 step_position_ == input.position)),
            "V4 SPMD dispatch differs");
    if (cancelled.load(std::memory_order_acquire))
      throw model::ExpertStoreError(model::ExpertStoreErrorCode::cancelled,
                                    "V4 SPMD dispatch cancelled");
    try {
      if (cursor_ == 0) {
        step_session_ = input.session_id;
        step_position_ = input.position;
      }
      const auto* chunk = activation_->prefill_chunk;
      if (chunk && chunk->rows) {
        // Chunked prefill (PrefillChunkV1): the staged rows through the
        // Plugin's row entry (device routes: the Router wrote the rows' IDs on
        // the device), then, without the local FFN reduction, each row's FP32
        // all-reduce.
        require(!expected_ids && chunk->ffn_input && chunk->route_ids &&
                    chunk->route_weights && chunk->routed &&
                    input.position == chunk->position,
                "V4 SPMD chunked prefill dispatch differs");
        const native::TpShardLaunch first_row{
            input.descriptor, &domain, nullptr, route_count, chunk->ffn_input,
            chunk->route_ids, chunk->route_weights, chunk->routed, input.workspace,
            expert_workspace_bytes, input.stream,
            reinterpret_cast<void*>(device_status_.value)};
        require(native::launch_tp_shard_rows(instance_.get(), first_row, chunk->rows) ==
                    mirage::KernelStatusV1::success,
                "V4 SPMD packed TP shard rows failed");
        require(defer_ffn_reduce_ ||
                    input.descriptor->outputs[0].dtype == mirage::ScalarType::fp32,
                "V4 SPMD BF16 routed partial requires the local FFN reduction");
        for (std::size_t index = 0; !defer_ffn_reduce_ && index < chunk->rows; ++index) {
          void* partial = static_cast<std::byte*>(chunk->routed) + index * partial_bytes;
          require(collective_->all_reduce_fp32(partial, partial, partial_bytes / sizeof(float),
                                               input.stream),
                  "V4 SPMD Expert all-reduce failed");
        }
      } else {
        const native::TpShardLaunch launch{
            input.descriptor, &domain, expected_ids, route_count,
            input.inputs[0], input.inputs[1], input.inputs[2],
            input.outputs[0], input.workspace, expert_workspace_bytes,
            input.stream,
            expected_ids ? nullptr : reinterpret_cast<void*>(device_status_.value)};
        require(native::launch_tp_shard(instance_.get(), launch) ==
                    mirage::KernelStatusV1::success,
                "V4 SPMD packed TP shard failed");
        require(defer_ffn_reduce_ ||
                    input.descriptor->outputs[0].dtype == mirage::ScalarType::fp32,
                "V4 SPMD BF16 routed partial requires the local FFN reduction");
        require(defer_ffn_reduce_ || collective_->all_reduce_fp32(
                    input.outputs[0], input.outputs[0],
                    partial_bytes / sizeof(float), input.stream),
                "V4 SPMD Expert all-reduce failed");
      }
      CUstreamCaptureStatus capture{};
      cuda(cuStreamIsCapturing(static_cast<CUstream>(input.stream), &capture),
           "V4 SPMD capture status query failed");
      capture_step_ = capture != CU_STREAM_CAPTURE_STATUS_NONE;
      pending_ = !capture_step_;
      ++launches_;
      cursor_ = (cursor_ + 1) % domains_.size();
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }

 public:
  void release(std::size_t slot) noexcept override {
    if (slot != 0) return;
    // ModelRuntime reaches this on every failure/reset/close path. With device
    // routes there is no per-node release, so an abandoned step (for example a
    // graph capture that failed in a later node) must not leave the layer
    // cursor wedged; poisoned_ still keeps a store-side failure fail-closed.
    if (device_routes_) {
      cursor_ = 0;
      capture_step_ = false;
    }
    pending_ = false;
  }

  void shutdown() noexcept override {
    local_.shutdown();
  }

  void finish(std::uint64_t proof) {
    require(!pending_ && !poisoned_ && !finished_ && cursor_ == 0,
            "V4 SPMD close requires an idle healthy store");
    collective_->finish(proof);
    finished_ = true;
  }

  bool defers_ffn_reduce() const noexcept { return defer_ffn_reduce_; }

 private:
  std::vector<ClusterDomain> domains_;
  std::uint64_t positions_{};
  model::PackageRuntimeExpertStore local_;
  std::shared_ptr<const native::ActivationInput> activation_;
  std::shared_ptr<SpmdCollective> collective_;
  std::unique_ptr<void, mirage::DestroyRoutedKernelV1> instance_{
      nullptr, native::routed_plugin().destroy};
  mutable std::vector<const mirage::ResidentNodeDescriptorV1*> admitted_;
  bool defer_ffn_reduce_{}, pending_{}, capture_step_{}, poisoned_{}, finished_{};
  const bool device_routes_{std::getenv("MIRAGE_V4_DEVICE_ROUTES") != nullptr};
  DeviceBuffer device_status_{sizeof(std::uint32_t)};
  model::StreamHandle step_stream_{};
  std::uint64_t step_session_{}, step_position_{};
  std::size_t cursor_{}, launches_{};
};
#endif

int run_worker(const fs::path& activation, EndpointConfig config) {
  auto context = std::make_shared<Context>();
  auto fused_owner = load_fused_owner();
  require(!fused_owner || fused_owner->owner == 1,
          "V4 Worker fused owner identity differs");
  auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api(gpu::HostMemoryPolicy::registered));
  mirage::KernelRegistry registry;
  native::ActivationInput activation_value{context->value, context};
  if (fused_owner) {
    activation_value.fused_owner_layers = fused_owner->layers.data();
    activation_value.fused_owner_layer_count = fused_owner->layers.size();
    activation_value.fused_owner = fused_owner->owner;
  }
  auto activation_input = std::make_shared<const native::ActivationInput>(
      std::move(activation_value));
  registry.register_resident_plugin(native::router_plugin(), activation_input);
  registry.register_resident_plugin(native::shared_ffn_plugin(), activation_input);
  registry.register_resident_plugin(native::layer_shell_plugin(), activation_input);
  registry.register_routed_expert_plugin(native::routed_plugin(), activation_input);
  std::shared_ptr<model::PackageRuntimeExpertStore> store;
  mirage::PackageRuntime* pool_identity{};
  std::vector<ClusterDomain> domains;
  std::uint64_t positions{};
  std::vector<std::string> operations;
  std::vector<mirage::ResidentNodeDescriptorV1> nodes;
  std::vector<mirage::RoutedDomainDescriptorV1> descriptors;
  const model::ExpertStoreFactory factory{
      0, [&](std::unique_ptr<mirage::PackageRuntime> pool,
             const model::PlanSpec& plan, std::size_t index)
          -> std::shared_ptr<model::ExpertStorePort> {
        require(index == 0 && !store && plan.max_sessions == 1,
                "V4 Worker Expert pool differs");
        pool_identity = pool.get();
        domains = cluster_domains(plan);
        positions = plan.max_positions;
        operations.resize(domains.size());
        nodes.resize(domains.size(), owner_node);
        descriptors.resize(domains.size(), owner_domain);
        for (std::size_t i = 0; i < domains.size(); ++i) {
          operations[i] = plan.nodes[domains[i].node].operation_id;
          nodes[i].operation_id = operations[i].c_str();
          descriptors[i].layer_id = domains[i].layer;
        }
        store = std::make_shared<model::PackageRuntimeExpertStore>(
            std::move(pool), plan.max_sessions);
        return store;
      }};
  auto runtime = model::activate_model_package(
      activation, registry, platform, &factory);
  require(store != nullptr, "V4 Worker Expert store was not activated");
  require(!fused_owner || fused_owner->layers.size() == domains.size(),
          "V4 Worker fused owner/Plan layer counts differ");
  const auto& plugin = native::routed_plugin();
  const char* reason{};
  std::unique_ptr<void, mirage::DestroyRoutedKernelV1> instance(
      plugin.create(activation_input.get(), &expert_package, &reason), plugin.destroy);
  require(instance != nullptr,
          reason == nullptr ? "V4 Worker Plugin activation failed" : reason);
  std::atomic_bool cancelled{false};
  ClusterPeer peer(true,
#ifdef MIRAGE_V4_USE_RDMA
                   config.endpoint.local_ip, config.endpoint.peer_ip,
                   config.endpoint.port, wire_limits,
#else
                   config.endpoint,
#endif
                   deadline(), cancelled);
  PinnedBuffer staging(request_bytes + partial_bytes);
  DeviceBuffer hidden(hidden_bytes), route_ids(route_count * sizeof(std::int32_t)),
      weights(route_count * sizeof(float));
  DeviceBuffer partial(partial_bytes), workspace(expert_workspace_bytes);
  Stream stream;
  std::size_t requests{}, empty{};
  std::uint64_t execute_ns{}, send_ns{};
  std::vector<std::array<bool, 256>> touched(domains.size());
  std::size_t cursor{};
  std::uint64_t expected_sequence = 2, session_id{}, step_position{};
  try {
    auto hello = receive(peer, config, {}, cancelled);
    require(hello.header == frame(wire::MessageKind::hello, config, 1, 0, 0, false) &&
                hello.payload_bytes == 0,
            "V4 Head hello identity differs");
    send(peer, config, frame(wire::MessageKind::ready, config, 1, 0, 0, false),
         {}, cancelled);
    auto* host = static_cast<std::byte*>(staging.value);
    while (true) {
      auto incoming = receive(peer, config, std::span(host, partial_bytes), cancelled);
      require(expected_sequence < std::numeric_limits<std::uint64_t>::max() &&
                  incoming.header.sequence == expected_sequence,
              "V4 Worker stale/exhausted sequence");
      if (incoming.header.kind == wire::MessageKind::close) {
        require(cursor == 0 && incoming.header == frame(wire::MessageKind::close, config,
                                         expected_sequence, 0, 0, false) &&
                    incoming.payload_bytes == 0,
                "V4 Head close identity differs");
        send(peer, config, incoming.header, {}, cancelled);
        peer.close();
        break;
      }
      require(incoming.header == frame(wire::MessageKind::execute, config,
                                       expected_sequence,
                                       incoming.header.session_id,
                                       incoming.header.position, true,
                                       domains[cursor].node, domains[cursor].layer) &&
                  incoming.payload_bytes == request_bytes &&
                  incoming.header.session_id != 0 &&
                  incoming.header.position < positions &&
                  (cursor == 0 || (session_id == incoming.header.session_id &&
                                   step_position == incoming.header.position)),
              "V4 Worker request identity differs");
      session_id = incoming.header.session_id;
      step_position = incoming.header.position;
      std::array<std::uint32_t, route_count> ids{};
      std::memcpy(ids.data(), host, route_count * sizeof(std::uint32_t));
      auto phase = Clock::now();
      auto selected = activation_input->fused_owner_layer_count
                          ? select_owner(1, domains[cursor].layer, ids)
                          : acquire_owner(*store, 1, domains[cursor].layer, ids,
                                          cancelled);
      empty += selected.count == 0;
      for (std::size_t i = 0; i < selected.count; ++i)
        touched[cursor][selected.ids[i]] = true;
      cuda(cuMemcpyHtoDAsync(weights.value,
                             host + route_count * sizeof(std::uint32_t),
                             route_count * sizeof(float), stream.value),
           "V4 Worker weights upload failed");
      cuda(cuMemcpyHtoDAsync(route_ids.value, ids.data(), sizeof(ids), stream.value),
           "V4 Worker route ID upload failed");
      cuda(cuMemcpyHtoDAsync(hidden.value,
                             host + route_count *
                                 (sizeof(std::uint32_t) + sizeof(float)),
                             hidden_bytes, stream.value),
           "V4 Worker hidden upload failed");
      const native::OwnerSubsetLaunch launch{
          &nodes[cursor], &descriptors[cursor], selected.bindings.data(),
          selected.ordinals.data(), selected.ids.data(), selected.count, 1,
          reinterpret_cast<const void*>(hidden.value),
          reinterpret_cast<const void*>(route_ids.value),
          reinterpret_cast<const void*>(weights.value),
          reinterpret_cast<void*>(partial.value),
          reinterpret_cast<void*>(workspace.value), expert_workspace_bytes,
          stream.value};
      require(native::launch_owner_subset(instance.get(), launch) ==
                  mirage::KernelStatusV1::success,
              "V4 Worker owner subset failed");
      cuda(cuMemcpyDtoHAsync(host + request_bytes, partial.value, partial_bytes,
                             stream.value),
           "V4 Worker partial readback failed");
      cuda(cuStreamSynchronize(stream.value), "V4 Worker completion failed");
      execute_ns += elapsed_ns(phase);
      if (selected.acquired) store->release(0);
      auto result = incoming.header;
      result.kind = wire::MessageKind::result;
      phase = Clock::now();
      send(peer, config, result,
           std::span(host + request_bytes, partial_bytes), cancelled);
      send_ns += elapsed_ns(phase);
      ++requests;
      ++expected_sequence;
      cursor = (cursor + 1) % domains.size();
    }
  } catch (...) {
    peer.close();
    throw;
  }
  std::size_t unique{};
  for (const auto& row : touched)
    unique += std::count(row.begin(), row.end(), true);
  const auto warm = pool_identity->snapshot();
  if (fused_owner)
    require(warm.ready_pages == 0 && warm.pinned_pages == 0 &&
                warm.loading_pages == 0 && warm.filesystem_reads == 0 &&
                warm.filesystem_bytes == 0 && warm.acquisitions == 0 &&
                warm.faults == 0,
            "V4 Worker fused path unexpectedly touched the pageable store");
  else
    require(warm.ready_pages <= unique && warm.ready_pages <= warm.arena_slots &&
                warm.pinned_pages == 0 && warm.loading_pages == 0 &&
                warm.filesystem_reads == warm.faults && warm.faults >= unique &&
                warm.filesystem_bytes == warm.filesystem_reads * expert_block_bytes &&
                warm.acquisitions == requests - empty,
            "V4 Worker warm cache/Lease counters differ");
  instance.reset();
  runtime->shutdown();
  std::cout << "V4 bounded Worker: " << requests
            << " authenticated requests, " << empty << " empty-owner requests, "
            << unique << " distinct Experts, " << warm.faults << " faults, "
            << warm.ready_pages << " resident Experts\n";
  if (requests)
    std::cerr << "V4 Worker phase mean_ms: requests=" << requests
              << " execute=" << execute_ns / requests / 1.0e6
              << " send=" << send_ns / requests / 1.0e6 << '\n';
  return 0;
}
std::uint32_t bf16_max_ulp(const std::vector<char>& actual,
                           const std::vector<char>& expected) {
  if (actual.size() != expected.size() || actual.size() % 2) return 65536;
  std::uint32_t observed_max{};
  for (std::size_t offset = 0; offset < actual.size(); offset += 2) {
    std::uint16_t left{}, right{};
    std::memcpy(&left, actual.data() + offset, sizeof(left));
    std::memcpy(&right, expected.data() + offset, sizeof(right));
    if ((left & 0x7f80) == 0x7f80 || (right & 0x7f80) == 0x7f80)
      return 65536;
    if (left == right || ((left == 0 || left == 0x8000) &&
                          (right == 0 || right == 0x8000))) continue;
    if ((left ^ right) & 0x8000) return 65536;
    observed_max = std::max<std::uint32_t>(
        observed_max, static_cast<std::uint32_t>(
            std::abs(static_cast<int>(left) - static_cast<int>(right))));
  }
  return observed_max;
}
float bf16_max_abs(const std::vector<char>& actual,
                   const std::vector<char>& expected) {
  if (actual.size() != expected.size() || actual.size() % 2)
    return std::numeric_limits<float>::infinity();
  float maximum{};
  for (std::size_t offset = 0; offset < actual.size(); offset += 2) {
    std::uint16_t left16{}, right16{};
    std::memcpy(&left16, actual.data() + offset, sizeof(left16));
    std::memcpy(&right16, expected.data() + offset, sizeof(right16));
    const std::uint32_t left32 = static_cast<std::uint32_t>(left16) << 16,
                        right32 = static_cast<std::uint32_t>(right16) << 16;
    float left{}, right{};
    std::memcpy(&left, &left32, sizeof(left));
    std::memcpy(&right, &right32, sizeof(right));
    if (!std::isfinite(left) || !std::isfinite(right))
      return std::numeric_limits<float>::infinity();
    maximum = std::max(maximum, std::abs(left - right));
  }
  return maximum;
}
bool bf16_within(const std::vector<char>& actual,
                 const std::vector<char>& expected,
                 std::uint16_t maximum_ulp) {
  return maximum_ulp && bf16_max_ulp(actual, expected) <= maximum_ulp;
}
// FP32 reference bytes -> BF16 bytes, refusing any value BF16 cannot hold exactly.
std::vector<char> narrow_exact_bf16(const std::vector<char>& wide, const char* role) {
  require(wide.size() % sizeof(float) == 0, "narrow reference extent differs");
  std::vector<char> narrow(wide.size() / 2);
  for (std::size_t i = 0; i < wide.size() / sizeof(float); ++i) {
    std::uint32_t bits{};
    std::memcpy(&bits, wide.data() + i * sizeof(float), sizeof(bits));
    require((bits & 0xffffU) == 0, (std::string(role) + " is not BF16-exact").c_str());
    const auto high = static_cast<std::uint16_t>(bits >> 16);
    std::memcpy(narrow.data() + i * 2, &high, sizeof(high));
  }
  return narrow;
}
void compare(const model::BufferView& view, const std::vector<char>& expected,
             mirage::ScalarType dtype,
             std::initializer_list<std::int64_t> shape,
             std::uint16_t maximum_bf16_ulp = 0,
             const char* role = "ModelRuntime output",
             float maximum_fp32_abs = 0.0F) {
  require(view.device && view.bytes == expected.size() &&
              view.dtype == dtype && view.rank == shape.size(),
          "ModelRuntime output descriptor differs");
  std::size_t axis{};
  std::int64_t stride = 1;
  for (auto it = shape.end(); it != shape.begin();) {
    --it;
    const auto index = shape.size() - 1 - axis++;
    require(view.shape[index] == *it && view.element_strides[index] == stride,
            "ModelRuntime output shape/stride differs");
    stride *= *it;
  }
  std::vector<char> actual(view.bytes);
  require(cuMemcpyDtoH(actual.data(),
                       reinterpret_cast<CUdeviceptr>(view.device), view.bytes) ==
              CUDA_SUCCESS,
          "ModelRuntime output readback failed");
  const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
  if (mismatch.first != actual.end() && dtype == mirage::ScalarType::bf16 &&
      bf16_within(actual, expected, maximum_bf16_ulp)) return;
  if (mismatch.first != actual.end()) {
    std::string detail;
    if (dtype == mirage::ScalarType::fp32) {
      float maximum{};
      for (std::size_t offset = 0; offset < actual.size(); offset += sizeof(float)) {
        float left{}, right{};
        std::memcpy(&left, actual.data() + offset, sizeof(left));
        std::memcpy(&right, expected.data() + offset, sizeof(right));
        maximum = std::max(maximum, std::abs(left - right));
      }
      detail = ", max_abs_x1e9=" + std::to_string(maximum * 1.0e9F);
      if (maximum_fp32_abs > 0.0F && maximum <= maximum_fp32_abs) return;
    }
    throw std::runtime_error(std::string(role) + " differs at byte " +
                             std::to_string(mismatch.first - actual.begin()) +
                             detail);
  }
}
void compare_trace(CUdeviceptr source, const std::vector<char>& expected,
                   const char* role, float maximum_abs = 0.0F,
                   std::uint16_t maximum_bf16_ulp = 0) {
  std::vector<char> actual(expected.size());
  cuda(cuMemcpyDtoH(actual.data(), source, actual.size()),
       "ModelRuntime trace readback failed");
  const auto mismatch = std::mismatch(actual.begin(), actual.end(), expected.begin());
  if (mismatch.first != actual.end()) {
    if (bf16_within(actual, expected, maximum_bf16_ulp)) return;
    float tolerance_observed{};
    if (maximum_abs > 0.0F && expected.size() % sizeof(float) == 0) {
      float observed_max{};
      for (std::size_t offset = 0; offset < expected.size();
           offset += sizeof(float)) {
        float left{}, right{};
        std::memcpy(&left, actual.data() + offset, sizeof(left));
        std::memcpy(&right, expected.data() + offset, sizeof(right));
        if (left == right) continue;
        if (!std::isfinite(left) || !std::isfinite(right)) {
          observed_max = std::numeric_limits<float>::infinity();
          break;
        }
        observed_max = std::max(observed_max, std::abs(left - right));
      }
      if (observed_max <= maximum_abs) return;
      tolerance_observed = observed_max;
    }
    std::string detail;
    if (std::string_view(role) == "ModelRuntime sparse indices") {
      const auto offset = static_cast<std::size_t>(mismatch.first - actual.begin());
      std::int32_t observed{}, wanted{};
      std::memcpy(&observed, actual.data() + offset / 4 * 4, 4);
      std::memcpy(&wanted, expected.data() + offset / 4 * 4, 4);
      detail = ", actual=" + std::to_string(observed) +
               ", expected=" + std::to_string(wanted);
    }
    if (expected.size() % sizeof(float) == 0 && expected.size() <= 64) {
      float observed{}, wanted{};
      const auto offset = static_cast<std::size_t>(mismatch.first - actual.begin());
      const auto scalar = offset / sizeof(float) * sizeof(float);
      std::memcpy(&observed, actual.data() + scalar, sizeof(float));
      std::memcpy(&wanted, expected.data() + scalar, sizeof(float));
      std::uint32_t observed_bits{}, wanted_bits{};
      std::memcpy(&observed_bits, &observed, sizeof(observed_bits));
      std::memcpy(&wanted_bits, &wanted, sizeof(wanted_bits));
      detail = ", actual=" + std::to_string(observed) +
               ", expected=" + std::to_string(wanted) +
               ", actual_bits=" + std::to_string(observed_bits) +
               ", expected_bits=" + std::to_string(wanted_bits);
    }
    if (maximum_abs > 0.0F)
      detail += ", max_abs_x1e9=" +
                std::to_string(tolerance_observed * 1.0e9F);
    if (maximum_bf16_ulp)
    {
      const auto offset = static_cast<std::size_t>(mismatch.first - actual.begin());
      const auto scalar = offset / 2 * 2;
      std::uint16_t observed16{}, wanted16{};
      std::memcpy(&observed16, actual.data() + scalar, sizeof(observed16));
      std::memcpy(&wanted16, expected.data() + scalar, sizeof(wanted16));
      const std::uint32_t observed32 = static_cast<std::uint32_t>(observed16) << 16,
                          wanted32 = static_cast<std::uint32_t>(wanted16) << 16;
      float observed{}, wanted{};
      std::memcpy(&observed, &observed32, sizeof(observed));
      std::memcpy(&wanted, &wanted32, sizeof(wanted));
      detail += ", actual=" + std::to_string(observed) +
                ", expected=" + std::to_string(wanted) +
                ", actual_bits=" + std::to_string(observed16) +
                ", expected_bits=" + std::to_string(wanted16) +
                ", max_bf16_ulp=" +
                std::to_string(bf16_max_ulp(actual, expected)) +
                ", max_bf16_abs_x1e9=" +
                std::to_string(bf16_max_abs(actual, expected) * 1.0e9F);
    }
    throw std::runtime_error(std::string(role) + " differs at byte " +
                             std::to_string(mismatch.first - actual.begin()) + detail);
  }
}
bool write_i64(void*, void* target, std::int64_t value) noexcept {
  return cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(target), &value,
                      sizeof(value)) == CUDA_SUCCESS;
}

bool read_i64(void*, const void* source, std::int64_t* value) noexcept {
  return cuMemcpyDtoH(value, reinterpret_cast<CUdeviceptr>(source),
                      sizeof(*value)) == CUDA_SUCCESS;
}

bool synchronize_inputs(void*) noexcept {
  return cuCtxSynchronize() == CUDA_SUCCESS;
}

class V4TokenBackend final : public service::TokenBackend {
 public:
  explicit V4TokenBackend(model::ModelRuntime& runtime) : runtime_(runtime) {
    auto probe = runtime_.open_session();
    const auto snapshot = probe.snapshot();
    const auto input = probe.input(0);
    const auto logits = probe.output(1);
    require(snapshot.position == 0 && snapshot.max_positions != 0 &&
                input.rank == 1 && input.shape[0] == 1 &&
                logits.rank == 2 && logits.shape[0] == 1 &&
                logits.shape[1] > 0,
            "V4 service ports differ");
    info_ = {"deepseek-ai/DeepSeek-V4-Flash-0731",
             static_cast<std::uint64_t>(logits.shape[1]),
             snapshot.max_positions};
  }

  service::TokenBackendInfo info() const override { return info_; }

  service::TokenCompletion infer(const service::TokenRequest& request,
                                 service::TokenSink sink) override {
    struct Bridge final {
      service::TokenSink sink;
      static bool emit(void* context, std::int64_t token) noexcept {
        const auto target = static_cast<Bridge*>(context)->sink;
        return target.emit && target.emit(target.context, token);
      }
    } bridge{sink};
    auto session = runtime_.open_session();
    gen::Progress progress;
    gen::DeviceIo io{&bridge, &write_i64, &read_i64, &synchronize_inputs};
    io.emit_token = &Bridge::emit;
    gen::generate(session,
                  {request.prompt_ids, request.eos_ids,
                   request.max_new_tokens},
                  io, progress);
    require(progress.complete, "V4 service generation did not complete");
    const auto visible_tokens =
        progress.generated_ids.size() -
        (progress.stop_reason == gen::StopReason::eos ? 1U : 0U);
    return {progress.stop_reason == gen::StopReason::eos
                ? service::TokenStopReason::eos
                : service::TokenStopReason::max_new_tokens,
            request.prompt_ids.size(), visible_tokens,
            progress.steps.size()};
  }

 private:
  model::ModelRuntime& runtime_;
  service::TokenBackendInfo info_;
};

// ---- Protocol-v2 session service (docs/plans/deepseek-v4-0731-serving.md) --
// One persistent ModelSession per rank. It carries the main history and, with
// MIRAGE_V4_AUX_POSITIONS, a small auxiliary history multiplexed on the same
// state buffers; rollback restores a checkpoint of the window ring and the
// compressor tails and replays the rest (M8, v4_session_state.hpp). Rank 0
// serves the JSON-lines protocol on stdio (SessionEngine: committed history,
// prefix keep, rollback, cancel) and sends every state change to rank 1 over
// an authenticated TCP control link on PORT + 1. Rank 1 replays them so both
// ranks stay in NCCL lockstep and checks that both ranks produced the same
// token (greedy or sampled) and position. A sampled step carries the sampling
// parameters (3 words), so the follower draws with the same parameters from
// bit-identical logits.
// The command stream, its opcodes and the replay loop are shared with the
// V4.1 server: tp2_serving/tp2_link.hpp (SessionLink, TCP on PORT + 1) and
// tp2_serving/session_replica.hpp (SessionReplica, ReplicaSlotModel).

// One scalar forward on either rank. The previous step completes before the
// token port is overwritten (the session stream is non-blocking: pageable
// cuMemcpyHtoD does not order against it), and the upload lands before run().
std::int64_t v4_session_step(model::ModelSession& session, std::int64_t token,
                             bool want_greedy, bool allow_state_only) {
  const auto port = session.input(0);
  require(port.device && port.bytes == sizeof(token), "V4 session token port differs");
  cuda(cuCtxSynchronize(), "V4 session previous step failed");
  cuda(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(port.device), &token, sizeof(token)),
       "V4 session token upload failed");
  cuda(cuCtxSynchronize(), "V4 session token upload failed");
  if (!want_greedy && allow_state_only && session.supports_state_only())
    session.run_state_only(1);
  else
    session.run(1);
  if (!want_greedy) return -1;
  cuda(cuCtxSynchronize(), "V4 session step failed");
  const auto result = session.output(2);
  std::int64_t greedy{};
  require(result.device && result.bytes == sizeof(greedy) &&
              result.dtype == mirage::ScalarType::int64,
          "V4 session greedy port differs");
  cuda(cuMemcpyDtoH(&greedy, reinterpret_cast<CUdeviceptr>(result.device), sizeof(greedy)),
       "V4 session greedy download failed");
  return greedy;
}

class V4SessionPort final : public v4st::SessionPort {
 public:
  explicit V4SessionPort(model::ModelSession& session) : session_(session) {}
  std::uint64_t position() const override { return session_.snapshot().position; }
  std::uint64_t max_positions() const override { return session_.snapshot().max_positions; }
  bool poisoned() const override { return session_.snapshot().poisoned; }
  void set_position(std::uint64_t position) override { session_.set_position(position); }
  void reset() override { session_.reset(); }
  std::vector<v4st::StateView> states() const override {
    std::vector<v4st::StateView> views;
    for (std::size_t index = 0; index < session_.state_count(); ++index) {
      const auto view = session_.state(index);
      require(view.device && view.rank >= 1 && view.shape[0] > 0, "V4 session-state view differs");
      views.push_back({session_.state_id(index), view.device, view.bytes,
                       static_cast<std::size_t>(view.shape[0])});
    }
    return views;
  }

 private:
  model::ModelSession& session_;
};

// Driver-API byte operations of the state bookkeeping. Copies are queued on
// the legacy stream; fence() drains the context because the session stream is
// non-blocking and does not order against them by itself.
v4st::DeviceOps v4_state_ops() {
  v4st::DeviceOps ops;
  ops.allocate = [](std::size_t bytes) {
    const auto size = std::max<std::size_t>(bytes, 256);
    CUdeviceptr pointer{};
    cuda(cuMemAlloc(&pointer, size), "V4 session-state allocation failed");
    cuda(cuMemsetD8(pointer, 0, size), "V4 session-state initialization failed");
    return reinterpret_cast<void*>(pointer);
  };
  ops.release = [](void* pointer) {
    static_cast<void>(cuMemFree(reinterpret_cast<CUdeviceptr>(pointer)));
  };
  ops.copy = [](void* to, const void* from, std::size_t bytes) {
    cuda(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(to), reinterpret_cast<CUdeviceptr>(from),
                           bytes, nullptr),
         "V4 session-state copy failed");
  };
  ops.zero = [](void* to, std::size_t bytes) {
    cuda(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(to), 0, bytes, nullptr),
         "V4 session-state zeroing failed");
  };
  ops.fence = [] { cuda(cuCtxSynchronize(), "V4 session-state synchronization failed"); };
  return ops;
}

// MIRAGE_SESSION_AUX_POSITIONS (default 32768, clamped to the Package; 0 = main
// slot only), MIRAGE_SESSION_CHECKPOINTS (per main slot, default 8; 0 = rollback
// resets and replays, backend_ready "recompute"), MIRAGE_SESSION_AUX_CHECKPOINTS
// (4), MIRAGE_SESSION_CHECKPOINT_INTERVAL (periodic checkpoint positions, default
// 8192; 0 = only the engine's rollback points). Both ranks must set the same.
v4st::Config v4_state_config() {
  const auto number = [](const char* generic, const char* legacy, std::uint64_t fallback) {
    const char* text = v4st::session_environment(generic, legacy);
    if (!text || !*text) return fallback;
    const std::string_view value(text);
    std::uint64_t parsed{};
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    require(result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
                parsed <= (1ULL << 30),
            "V4 session-state variable must be a non-negative integer");
    return parsed;
  };
  v4st::Config config;
  config.aux_positions = number("MIRAGE_SESSION_AUX_POSITIONS", "MIRAGE_V4_AUX_POSITIONS", 32768);
  config.checkpoints = static_cast<std::size_t>(number("MIRAGE_SESSION_CHECKPOINTS", "MIRAGE_V4_CHECKPOINTS", 8));
  config.aux_checkpoints = static_cast<std::size_t>(number("MIRAGE_SESSION_AUX_CHECKPOINTS", "MIRAGE_V4_AUX_CHECKPOINTS", 4));
  config.interval = number("MIRAGE_SESSION_CHECKPOINT_INTERVAL", "MIRAGE_V4_CHECKPOINT_INTERVAL", 8192);
  require(config.aux_positions != 1, "MIRAGE_SESSION_AUX_POSITIONS must be 0 or at least 2");
  return config;
}

// The V4 model behind the shared session replica: the one-token step
// (state-only when no token is wanted, unless MIRAGE_V4_SESSION_FULL_PREFILL),
// the chunked prefill arena, and the token sampler (three words on the link).
tp2::ReplicaHooks v4_replica_hooks(model::ModelSession& session, v4p::PrefillArena* arena,
                                   v4s::TokenSampler* sampler) {
  const bool state_only = std::getenv("MIRAGE_V4_SESSION_FULL_PREFILL") == nullptr;
  tp2::ReplicaHooks hooks;
  hooks.label = "V4";
  hooks.position = [&session] { return session.snapshot().position; };
  hooks.poisoned = [&session] { return session.snapshot().poisoned; };
  hooks.step = [&session, state_only](std::int64_t token, bool want_token) {
    return v4_session_step(session, token, want_token, state_only);
  };
  if (arena) {
    hooks.chunk = [&session, arena](std::span<const std::int64_t> tokens) {
      arena->run(session, tokens);
    };
    if (state_only) hooks.max_run_tokens = arena->capacity();
  }
  if (sampler) {
    hooks.draw = [&session, sampler](const tp2::SamplingWords& words, std::uint64_t position) {
      return sampler->draw(session.output(1), v4s::decode_sampling(words.data()), position);
    };
  }
  hooks.encode = [](const service::SamplingParams& sampling) -> std::optional<tp2::SamplingWords> {
    const v4s::SamplingSettings settings{sampling.temperature, sampling.top_p, sampling.top_k,
                                         sampling.seed};
    if (settings.greedy()) return std::nullopt;
    tp2::SamplingWords words{};
    v4s::encode_sampling(settings, words.data());
    return words;
  };
  return hooks;
}

// Both ranks: the session, its logical slots (M8 state store) and the shared
// replica. Rank 0 decides (engine calls through ReplicaSlotModel), sends the
// command, then does the same locally; rank 1 runs follow().
struct V4Session final {
  V4SessionPort port;
  v4st::SessionStates states;
  tp2::SessionReplica<v4st::SessionStates> backend;
  V4Session(model::ModelSession& session, tp2::ControlLink* link, v4p::PrefillArena* arena,
            v4s::TokenSampler* sampler, const v4st::Config& config)
      : port(session), states(port, v4_state_ops(), config),
        backend(states, link, v4_replica_hooks(session, arena, sampler)) {}
};
using V4SlotModel = tp2::ReplicaSlotModel<v4st::SessionStates>;

// M8 rollback gate (--generate with MIRAGE_V4_ROLLBACK_GATE=P1,P2,..; both
// ranks run the same sequence, no control link): the V4 slots behind the
// generic SessionEngine, driven like the frontend does (keep + digest +
// append). A main prompt (MIRAGE_V4_ROLLBACK_PROMPT tokens, synthetic from the
// seed) is prefilled and `generate` tokens decoded; then, for every target P
// (descending), an auxiliary turn runs first (MIRAGE_V4_AUX_POSITIONS > 0),
// and the main history is rolled back to P and continued with a divergent
// token X_P plus MIRAGE_V4_ROLLBACK_CONTINUE greedy tokens. Then (M8b) a
// conversation whose request names a shared-prefix rollback point at
// MIRAGE_V4_ROLLBACK_SHARED (default prompt * 2 / 3) is followed by a new
// conversation that shares only that prefix plus 3 tokens: it must restore the
// shared-prefix checkpoint exactly there. Every continuation (main and
// auxiliary) must equal a fresh run of the same full prompt from an empty slot,
// computed first: greedy tokens and the FNV-1a hash of the final hidden state
// after every token step, bit for bit. Prints one line per check and
// "v4_rollback_gate_result=PASS|FAIL"; returns a proof over all tokens.
std::uint64_t run_rollback_gate(model::ModelSession& session, v4p::PrefillArena* arena,
                                v4s::TokenSampler* sampler, std::int64_t seed,
                                std::size_t generate, std::ostream& out, bool& passed) {
  auto targets = v4p::environment_list("MIRAGE_V4_ROLLBACK_GATE");
  std::sort(targets.begin(), targets.end(), std::greater<>());
  const auto prompt_list = v4p::environment_list("MIRAGE_V4_ROLLBACK_PROMPT");
  const auto continue_list = v4p::environment_list("MIRAGE_V4_ROLLBACK_CONTINUE");
  const std::size_t prompt_length = prompt_list.empty() ? 150 : prompt_list.front();
  const std::size_t continuation = continue_list.empty() ? 8 : continue_list.front();
  const auto shared_list = v4p::environment_list("MIRAGE_V4_ROLLBACK_SHARED");
  const std::size_t shared_prefix = shared_list.empty() ? prompt_length * 2 / 3 : shared_list.front();
  require(shared_prefix + 3 < prompt_length, "MIRAGE_V4_ROLLBACK_SHARED must lie inside the prompt");
  V4Session v4(session, nullptr, arena, sampler, v4_state_config());
  auto& backend = v4.backend;
  backend.describe(out);
  const auto logits = session.output(1);
  const auto vocab = static_cast<std::uint64_t>(logits.shape[1]);
  std::vector<std::uint64_t> hashes;
  const auto hidden = session.output(0);
  std::vector<unsigned char> bytes(hidden.bytes);
  backend.on_token_step = [&] {
    cuda(cuMemcpyDtoH(bytes.data(), reinterpret_cast<CUdeviceptr>(hidden.device), bytes.size()),
         "V4 rollback gate hidden download failed");
    hashes.push_back(v4p::fnv1a(bytes.data(), bytes.size()));
  };
  const auto slots = backend.states().slot_count();
  std::vector<std::unique_ptr<V4SlotModel>> models;
  std::vector<service::SlotModel*> pointers;
  for (std::size_t slot = 0; slot < slots; ++slot) {
    models.push_back(std::make_unique<V4SlotModel>(backend, slot));
    pointers.push_back(models.back().get());
  }
  service::SessionEngine engine(pointers, vocab);
  std::atomic_bool cancel{false};
  struct Outcome final {
    std::vector<std::int64_t> tokens;
    std::vector<std::uint64_t> hidden;
    service::GenerateResult result;
    std::vector<std::int64_t> history;
  };
  std::uint64_t request = 0;
  // The frontend's request: keep `keep` tokens of the slot's history, append,
  // decode `count` tokens. EOS = the last vocabulary id, which no synthetic
  // prompt contains (a model emitting it would stop a run and its reference alike).
  const auto generate_on = [&](std::size_t slot, std::size_t keep, std::vector<std::int64_t> append,
                               std::size_t count, std::vector<std::uint64_t> points = {}) {
    const auto history = engine.history(slot);
    require(keep <= history.size(), "V4 rollback gate keep differs");
    std::uint64_t digest = service::history_digest_seed;
    for (std::size_t index = 0; index < keep; ++index)
      digest = service::history_digest_push(digest, history[index]);
    service::GenerateCommand command{"gate-" + std::to_string(request++), slot, keep, digest,
                                     std::move(append), {static_cast<std::int64_t>(vocab - 1)},
                                     count, {}, std::move(points)};
    Outcome outcome;
    hashes.clear();
    service::GenerateObserver observer;
    observer.token = [&](std::int64_t token) {
      outcome.tokens.push_back(token);
      return true;
    };
    outcome.result = engine.generate(command, observer, cancel);
    outcome.hidden = hashes;
    const auto after = engine.history(slot);
    outcome.history.assign(after.begin(), after.end());
    return outcome;
  };
  const auto fresh = [&](std::vector<std::int64_t> prompt, std::size_t count) {
    return generate_on(0, 0, std::move(prompt), count);
  };
  const auto prefix = [](const std::vector<std::int64_t>& tokens, std::size_t length) {
    return std::vector<std::int64_t>(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(length));
  };
  const auto concat = [](std::vector<std::int64_t> left, const std::vector<std::int64_t>& right) {
    left.insert(left.end(), right.begin(), right.end());
    return left;
  };
  std::uint64_t proof = 1469598103934665603ULL;
  std::size_t checks = 0, mismatches = 0;
  const auto compare = [&](const std::string& label, const Outcome& got, const Outcome& want,
                           const std::string& extra) {
    const bool same = got.tokens == want.tokens && got.hidden == want.hidden &&
                      got.history == want.history && !got.tokens.empty();
    ++checks;
    mismatches += same ? 0 : 1;
    for (const auto token : got.tokens) proof = v4p::fnv1a(&token, sizeof(token), proof);
    std::uint64_t hidden_hash = 1469598103934665603ULL;
    for (const auto value : got.hidden) hidden_hash = v4p::fnv1a(&value, sizeof(value), hidden_hash);
    out << "v4_rollback_gate " << label << extra << " steps=" << got.result.forward_steps
        << " first_token=" << (got.tokens.empty() ? -1 : got.tokens.front())
        << " hidden_hash=" << hidden_hash << " match=" << (same ? "yes" : "NO") << " tokens=";
    for (std::size_t i = 0; i < got.tokens.size(); ++i) out << (i ? "," : "") << got.tokens[i];
    out << std::endl;
  };

  const auto main_prompt = v4p::synthetic_prompt(seed, prompt_length, vocab - 1);
  const auto divergent = [&](std::size_t target) {
    return v4p::synthetic_prompt(seed * 131 + static_cast<std::int64_t>(target), 1, vocab - 1);
  };
  // Auxiliary schedule: turn 0 a fresh prompt, then alternately a continuation
  // and a rollback into the previous completion, 4 new tokens and 4 decoded.
  const bool aux = slots > 1;
  const auto aux_capacity = aux ? backend.states().capacity(1) : 0;
  struct AuxTurn final {
    std::size_t keep{};
    std::vector<std::int64_t> append;
    Outcome reference;
  };
  std::vector<AuxTurn> aux_turns;

  // ---- references, each from an empty main slot ----
  const auto reference = fresh(main_prompt, generate);
  const auto history = reference.history;
  require(history.size() == prompt_length + generate - 1, "V4 rollback gate history differs");
  std::vector<Outcome> references;
  for (const auto target : targets) {
    require(target > 0 && target < history.size(), "MIRAGE_V4_ROLLBACK_GATE targets must lie inside the history");
    references.push_back(fresh(concat(prefix(history, target), divergent(target)), continuation));
  }
  std::vector<std::int64_t> aux_history;
  for (std::size_t turn = 0; aux && turn <= targets.size(); ++turn) {
    AuxTurn next;
    const auto fresh_tokens = v4p::synthetic_prompt(seed * 7 + static_cast<std::int64_t>(turn), turn ? 4 : 24,
                                                    vocab - 1);
    next.keep = turn == 0 ? std::size_t{0} : turn % 2 ? aux_history.size() : aux_history.size() - 2;
    next.append = fresh_tokens;
    const auto full = concat(prefix(aux_history, next.keep), next.append);
    if (full.size() + 4 > aux_capacity) break;
    next.reference = fresh(full, 4);
    aux_history = next.reference.history;
    aux_turns.push_back(std::move(next));
  }
  const auto final_extra = v4p::synthetic_prompt(seed * 3 + 1, 1, vocab - 1);
  const auto& last_history = targets.empty() ? history : references.back().history;
  const auto final_reference = fresh(concat(last_history, final_extra), continuation);
  // New conversation sharing the first shared_prefix + 3 tokens of the main prompt.
  const auto other_prompt = concat(prefix(main_prompt, shared_prefix + 3),
                                   v4p::synthetic_prompt(seed * 11 + 5, 20, vocab - 1));
  const auto other_reference = fresh(other_prompt, continuation);

  // ---- the same through rollback and slot switching ----
  const auto rerun = generate_on(0, 0, main_prompt, generate);
  compare("main", rerun, reference, " prompt=" + std::to_string(prompt_length));
  std::size_t aux_turn = 0;
  const auto run_aux_turn = [&] {
    if (aux_turn >= aux_turns.size()) return;
    const auto& turn = aux_turns[aux_turn];
    const auto got = generate_on(1, turn.keep, turn.append, 4);
    compare("aux", got, turn.reference,
            " turn=" + std::to_string(aux_turn) + " keep=" + std::to_string(turn.keep) +
                " reused=" + std::to_string(got.result.reused));
    ++aux_turn;
  };
  for (std::size_t index = 0; index < targets.size(); ++index) {
    run_aux_turn();
    const auto target = targets[index];
    const auto checkpoints = backend.states().checkpoints(0);
    const auto got = generate_on(0, target, divergent(target), continuation);
    std::string list;
    for (const auto position : checkpoints) list += (list.empty() ? "" : ",") + std::to_string(position);
    compare("rollback", got, references[index],
            " target=" + std::to_string(target) + " restored=" + std::to_string(got.result.reused) +
                " replayed=" + std::to_string(target - got.result.reused) + " checkpoints=" + list);
  }
  run_aux_turn();
  const auto continued = generate_on(0, engine.history(0).size(), final_extra, continuation);
  compare("continue", continued, final_reference, " after_aux_turns=" + std::to_string(aux_turn));
  // Shared prefix: a conversation that names the boundary, then a new one that
  // shares it; the second must restore exactly there (then replay 3 tokens).
  const std::vector<std::uint64_t> points{shared_prefix};
  generate_on(0, 0, main_prompt, 2, points);
  const auto shared_kinds = backend.states().checkpoint_kinds(0);
  const auto shared_positions = backend.states().checkpoints(0);
  const auto other = generate_on(0, shared_prefix + 3,
                                 std::vector<std::int64_t>(other_prompt.begin() +
                                                               static_cast<std::ptrdiff_t>(shared_prefix + 3),
                                                           other_prompt.end()),
                                 continuation, points);
  bool shared_checkpoint = false;
  for (std::size_t index = 0; index < shared_positions.size(); ++index)
    shared_checkpoint |= shared_positions[index] == shared_prefix &&
                         shared_kinds[index] == v4st::CheckpointKind::shared_prefix;
  const bool shared_restored = shared_checkpoint && other.result.reused == shared_prefix;
  compare("shared", other, other_reference,
          " shared_prefix=" + std::to_string(shared_prefix) + " restored=" +
              std::to_string(other.result.reused) + " shared_checkpoint=" +
              (shared_checkpoint ? "yes" : "NO"));
  if (!shared_restored) ++mismatches;
  passed = mismatches == 0 && checks == 3 + targets.size() + aux_turn;
  out << "v4_rollback_gate_result=" << (passed ? "PASS" : "FAIL") << " checks=" << checks
      << " mismatches=" << mismatches << " targets=" << targets.size() << " aux_turns=" << aux_turn
      << " swaps=" << backend.states().swaps() << " checkpoints_taken=" << backend.states().checkpoints_taken()
      << " restores=" << backend.states().restores() << std::endl;
  return proof;
}

// Both ranks: one persistent session for the process lifetime.
// `gather`: the TP2 all-gather for the token sampler (null on one rank).
// MIRAGE_V4_SAMPLER=0 serves greedy decoding only.
std::uint64_t run_session_service(model::ModelRuntime& runtime, const EndpointConfig* config,
                                  int spmd_rank, v4p::PrefillArena* arena,
                                  native::SamplerAllGather gather = nullptr,
                                  void* gather_opaque = nullptr) {
  auto session = runtime.open_session();
  const auto logits = session.output(1);
  require(session.input_count() == 1 && session.output_count() == 3 &&
              logits.rank == 2 && logits.shape[1] > 0,
          "V4 session service ports differ");
  const auto vocab = static_cast<std::uint64_t>(logits.shape[1]);
  std::unique_ptr<tp2::SessionLink> link;
  if (spmd_rank >= 0) {
    require(config != nullptr, "V4 TP2 session service requires --cluster");
    link = std::make_unique<tp2::SessionLink>(*config, static_cast<std::uint32_t>(spmd_rank));
  }
  if (std::getenv("MIRAGE_V4_DEVICE_GRAPH")) session.prepare_device_graph();
  std::unique_ptr<v4s::TokenSampler> sampler;
  const char* sampler_switch = std::getenv("MIRAGE_V4_SAMPLER");
  if (!(sampler_switch && std::string_view(sampler_switch) == "0") &&
      (spmd_rank < 0 || gather != nullptr))
    sampler = std::make_unique<v4s::TokenSampler>(gather, gather_opaque);
  V4Session v4(session, spmd_rank == 1 ? nullptr : link.get(), arena, sampler.get(),
               v4_state_config());
  auto& backend = v4.backend;
  backend.describe(std::cerr);
  if (spmd_rank == 1) return backend.follow(*link);
  tp2::serve_leader(
      backend, "deepseek-ai/DeepSeek-V4-Flash-0731", vocab,
      [&](std::ostream& log, const std::vector<std::uint64_t>& positions) {
        log << "V4 session service ready: max_positions=" << positions.front()
            << " slots=" << positions.size() << " vocab=" << vocab << " tp_rank=" << spmd_rank
            << " state_only=" << session.supports_state_only()
            << " sampling=" << (sampler != nullptr)
            << " prefill_chunk=" << backend.max_run_tokens() << std::endl;
      },
      std::cin, std::cout, std::cerr);
  if (sampler && sampler->draws())
    std::cerr << "V4 session sampler: draws=" << sampler->draws()
              << " mean_us=" << sampler->mean_us()
              << " paths(resolved/owner/full)=" << sampler->paths() << std::endl;
  std::cerr << "V4 session state: swaps=" << backend.states().swaps()
            << " checkpoints_taken=" << backend.states().checkpoints_taken()
            << " restores=" << backend.states().restores()
            << " reserved_bytes=" << backend.states().reserved_bytes() << std::endl;
  backend.close();
  return backend.steps();
}

struct ExpectedStep {
  std::vector<char> hidden;
  std::vector<char> token;
  std::vector<char> final;
  std::vector<char> routed;
  std::vector<char> ids;
  std::vector<char> ffn_input;
  std::vector<char> shared;
  std::vector<char> ffn_branch;
  std::vector<char> ffn_residual;
  std::vector<char> ffn_post;
  std::vector<char> ffn_comb;
  std::vector<char> attention_output;
  std::vector<char> sparse_output;
  std::vector<char> sparse_q;
  std::vector<char> sparse_kv;
  std::vector<char> sparse_indices;
  std::vector<char> compressor_kv_tail;
  std::vector<char> compressor_score_tail;
  std::vector<char> indexer_kv_tail;
  std::vector<char> indexer_score_tail;
  std::vector<char> compressed_kv;
  std::vector<char> indexer_kv;
  std::array<std::vector<char>, 3> prefix_layer_outputs;
};
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 9 && std::string_view(argv[1]) == "--worker")
    return run_worker(argv[2], endpoint_config(
        argv[3], argv[4], argv[5], argv[6], argv[7], argv[8]));
  const bool session_mode = std::string_view(argc > 2 ? argv[2] : "") ==
                                "--serve-session" &&
                            (argc == 3 ||
                             (argc == 10 &&
                              std::string_view(argv[3]) == "--cluster"));
  const bool service_mode = session_mode ||
                            (std::string_view(argc > 2 ? argv[2] : "") ==
                                 "--serve-stdio" &&
                             (argc == 3 ||
                              (argc == 10 &&
                               std::string_view(argv[3]) == "--cluster")));
  const bool body_smoke = (argc == 5 || argc == 12) &&
                          std::string_view(argv[1]) == "--smoke";
  const bool token_smoke = (argc == 4 || argc == 11) &&
                           std::string_view(argv[1]) == "--token-smoke";
  const bool spmd_ffn_oracle = argc == 11 &&
                               std::string_view(argv[1]) ==
                                   "--spmd-ffn-oracle" &&
                               std::string_view(argv[4]) == "--cluster";
  const bool spmd_layer_oracle = argc == 11 &&
                                 std::string_view(argv[1]) ==
                                     "--spmd-layer-oracle" &&
                                 std::string_view(argv[4]) == "--cluster";
  const bool spmd_oracle = spmd_ffn_oracle || spmd_layer_oracle;
  const bool generate = (argc == 5 || argc == 12) &&
                        std::string_view(argv[1]) == "--generate";
  const bool scalar_prefill = (argc == 5 || argc == 12) &&
                              std::string_view(argv[1]) == "--prefill-scalar";
  const bool smoke = body_smoke || token_smoke || generate || scalar_prefill;
  const bool clustered = spmd_oracle ? true
                         : service_mode ? argc == 10
                         : token_smoke ? argc == 11 &&
                                           std::string_view(argv[4]) == "--cluster"
                         : (body_smoke || generate || scalar_prefill) ? argc == 12 &&
                                           std::string_view(argv[5]) == "--cluster"
                                      : argc == 11 &&
                                           std::string_view(argv[4]) == "--cluster";
  require(smoke || spmd_oracle || service_mode || argc == 3 || argc == 4 ||
              clustered,
          "usage: layer0_ffn_model_runtime ACTIVATION --serve-stdio [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | ACTIVATION --serve-session [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --generate ACTIVATION TOKEN_ID TOKENS [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --prefill-scalar ACTIVATION TOKEN_ID TOKENS [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --token-smoke ACTIVATION TOKEN_ID [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --smoke ACTIVATION HIDDEN_BF16 TOKEN_ID [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --spmd-ffn-oracle ACTIVATION FFN_ORACLE --cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION | ACTIVATION LAYER_OR_FFN_ORACLE [FFN_ORACLE [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION]]");
  const fs::path activation(smoke || spmd_oracle ? argv[2] : argv[1]);
  const fs::path oracle(smoke || service_mode ? fs::path{} :
                        fs::path(spmd_oracle ? argv[3] : argv[2]));
  const bool full_layer = !spmd_ffn_oracle &&
                          (service_mode || smoke || argc == 4 || clustered);
  const fs::path ffn_oracle(smoke || service_mode ? fs::path{} :
                            fs::path(spmd_oracle ? argv[3]
                                     : full_layer ? argv[3] : argv[2]));
  std::unique_ptr<EndpointConfig> cluster_config;
  if (clustered) {
    const int base = service_mode ? 4 :
                     (body_smoke || generate || scalar_prefill) ? 6 : 5;
    cluster_config = std::make_unique<EndpointConfig>(endpoint_config(
        argv[base], argv[base + 1], argv[base + 2], argv[base + 3],
        argv[base + 4], argv[base + 5]));
  }
  const int spmd_rank = configured_spmd_rank();
  require(spmd_rank < 0 ||
              (clustered && (generate || scalar_prefill || spmd_oracle || session_mode)),
          "V4 SPMD requires bounded generation/prefill/Oracle or --serve-session");
#ifndef MIRAGE_V4_USE_NCCL
  require(spmd_rank < 0, "V4 SPMD runtime was built without NCCL");
#endif
  // Long-position Attention gate (layer0_full_oracle.py --checkpoints): the
  // Oracle holds only checkpoint positions of a `steps`-long sequence with one
  // common input. Every step replays that input; each checkpoint compares the
  // official Attention-side traces (Q, KV rows, index list, sparse output,
  // compressor state and rows). FFN/WO outputs are provider-bound and gated
  // by the bounded references.
  std::vector<std::size_t> checkpoints;
  std::size_t long_steps{};
  if (spmd_layer_oracle && fs::exists(oracle / "checkpoints.json")) {
    const auto text = read_all(oracle / "checkpoints.json");
    const auto meta = nlohmann::json::parse(text.begin(), text.end());
    long_steps = meta.at("steps").get<std::size_t>();
    for (const auto& item : meta.at("checkpoints"))
      checkpoints.push_back(item.get<std::size_t>());
    require(!checkpoints.empty() &&
                std::is_sorted(checkpoints.begin(), checkpoints.end()) &&
                std::adjacent_find(checkpoints.begin(), checkpoints.end()) ==
                    checkpoints.end() &&
                checkpoints.back() < long_steps,
            "V4 long-position checkpoints differ");
  }
  std::size_t sequence_steps{};
  if (full_layer && !smoke && !service_mode && !long_steps)
    while (sequence_steps < 256 && fs::is_directory(
        oracle / ("position-" + std::to_string(sequence_steps))))
      ++sequence_steps;
  const bool sequence = sequence_steps != 0 || long_steps != 0;
  std::vector<ExpectedStep> expected;
  for (std::size_t entry = 0;
       entry < (smoke || service_mode ? 0 : long_steps ? checkpoints.size()
                                        : sequence ? sequence_steps : 1);
       ++entry) {
    const auto position = long_steps ? checkpoints[entry] : entry;
    const auto layer = sequence ? oracle / ("position-" + std::to_string(position))
                                : oracle;
    const auto ffn = sequence ? ffn_oracle / ("position-" + std::to_string(position))
                              : ffn_oracle;
    expected.push_back({
        read(layer / (full_layer ? "expanded_input_bf16.bin" : "input_bf16.bin"),
             (full_layer ? 4 : 1) * 4096 * 2),
        read(ffn / "token_i64.bin", sizeof(std::int64_t)),
        read(layer / (full_layer ? "layer_output_bf16.bin" : "ffn_bf16.bin"),
             (full_layer ? 4 : 1) * 4096 * 2),
        read(ffn / "routed_fp32.bin", 4096 * 4),
        read(ffn / "route_ids_i32.bin", 6 * 4),
        read(layer / (full_layer ? "ffn_input_bf16.bin" : "input_bf16.bin"),
             4096 * 2),
        read(ffn / "shared_bf16.bin", 4096 * 2),
        read(ffn / "ffn_bf16.bin", 4096 * 2),
        full_layer ? read(layer / "ffn_residual_bf16.bin", 4 * 4096 * 2)
                   : std::vector<char>{},
        full_layer ? read(layer / "ffn_post_fp32.bin", 4 * sizeof(float))
                   : std::vector<char>{},
        full_layer ? read(layer / "ffn_comb_fp32.bin", 16 * sizeof(float))
                   : std::vector<char>{},
        full_layer ? read(layer / "attention_output_bf16.bin", hidden_bytes)
                   : std::vector<char>{},
        full_layer ? read(layer / "sparse_output_bf16.bin",
                          64 * 512 * 2) : std::vector<char>{},
        full_layer ? read_all(layer / "sparse_q_bf16.bin") : std::vector<char>{},
        full_layer ? read_all(layer / "sparse_kv_bf16.bin") : std::vector<char>{},
        full_layer ? read_all(layer / "sparse_indices_i32.bin") : std::vector<char>{},
        read_optional_all(layer / "compressor_kv_state_fp32.bin"),
        read_optional_all(layer / "compressor_score_state_fp32.bin"),
        read_optional_all(layer / "indexer_compressor_kv_state_fp32.bin"),
        read_optional_all(layer / "indexer_compressor_score_state_fp32.bin"),
        read_optional_all(layer / "compressed_kv_bf16.bin"),
        read_optional_all(layer / "indexer_kv_bf16.bin"),
        {{read_optional_all(layer / "layer0_output_bf16.bin"),
          read_optional_all(layer / "layer1_output_bf16.bin"),
          read_optional_all(layer / "layer2_output_bf16.bin")}}});
  }
  for (const auto& step : expected)
    require(!long_steps || (step.hidden == expected.front().hidden &&
                            step.token == expected.front().token),
            "V4 long-position checkpoints must share one input");

  auto context = std::make_shared<Context>();
  // Opt-in; outlives the ModelRuntime declared below (reverse destruction).
  const auto prefill_arena = v4p::PrefillArena::from_environment();
  require(!prefill_arena || spmd_rank >= 0,
          "V4 chunked prefill requires the SPMD TP2 serving Package (MIRAGE_V4_SPMD_RANK)");
  std::unique_ptr<SharedOverlap> shared_overlap;
  if (std::getenv("MIRAGE_V4_SHARED_OVERLAP"))
    shared_overlap = std::make_unique<SharedOverlap>(context);
  auto fused_owner = load_fused_owner();
  auto packed_tp = load_packed_tp(spmd_rank);
  require(!fused_owner ||
              (clustered && fused_owner->owner ==
                                static_cast<std::uint32_t>(spmd_rank < 0 ? 0 : spmd_rank)),
          "V4 fused owner/rank differs");
  require(!packed_tp || (!fused_owner && clustered && spmd_rank >= 0 &&
                         packed_tp->rank == static_cast<std::uint32_t>(spmd_rank)),
          "V4 packed TP/rank differs");
#ifdef MIRAGE_V4_USE_NCCL
  std::shared_ptr<SpmdCollective> spmd_collective;
  if (spmd_rank >= 0)
    spmd_collective = std::make_shared<SpmdCollective>(
        *cluster_config, static_cast<std::uint32_t>(spmd_rank),
        std::getenv("MIRAGE_V4_SPLIT_COMPRESSOR") != nullptr, wire_limits);
#endif
  DeviceBuffer ffn_input_trace(hidden_bytes), shared_trace(hidden_bytes),
      ffn_branch_trace(hidden_bytes), ffn_residual_trace(4 * hidden_bytes),
      ffn_post_trace(4 * sizeof(float)), ffn_comb_trace(16 * sizeof(float)),
      attention_output_trace(hidden_bytes),
      sparse_output_trace(64 * 512 * 2),
      sparse_q_trace(64 * 512 * 2), sparse_kv_trace(1152 * 512 * 2),
      sparse_indices_trace(640 * sizeof(std::int32_t)),
      compressor_kv_tail_trace(128 * 512 * 4),
      compressor_score_tail_trace(128 * 512 * 4),
      indexer_kv_tail_trace(8 * 256 * 4),
      indexer_score_tail_trace(8 * 256 * 4),
      // Sized for the p256 compressed rows; p16 references compare a prefix.
      compressed_kv_trace(64 * 512 * 2), indexer_kv_trace(64 * 128 * 2),
      prefix_layer0_trace(4 * hidden_bytes),
      prefix_layer1_trace(4 * hidden_bytes),
      prefix_layer2_trace(4 * hidden_bytes);
  auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api(gpu::HostMemoryPolicy::registered));
  mirage::KernelRegistry registry;
  // Only Oracle modes read these device traces. Timed generation/Prefill, smoke
  // and service runs pass null, so no debug copies enter the measured stream.
  const bool traced = !(smoke || service_mode);
  const auto trace = [traced](const DeviceBuffer& buffer) -> void* {
    return traced ? reinterpret_cast<void*>(buffer.value) : nullptr;
  };
  native::ActivationInput activation_value{
      context->value, context, trace(ffn_input_trace), trace(shared_trace),
      trace(ffn_branch_trace), trace(ffn_residual_trace), trace(ffn_post_trace),
      trace(ffn_comb_trace), trace(attention_output_trace),
      trace(sparse_output_trace), trace(sparse_q_trace), trace(sparse_kv_trace),
      trace(sparse_indices_trace), trace(compressor_kv_tail_trace),
      trace(compressor_score_tail_trace), trace(indexer_kv_tail_trace),
      trace(indexer_score_tail_trace), trace(compressed_kv_trace),
      trace(indexer_kv_trace)};
  activation_value.prefix_layer_output_traces[0] = trace(prefix_layer0_trace);
  activation_value.prefix_layer_output_traces[1] = trace(prefix_layer1_trace);
  activation_value.prefix_layer_output_traces[2] = trace(prefix_layer2_trace);
  if (fused_owner) {
    activation_value.fused_owner_layers = fused_owner->layers.data();
    activation_value.fused_owner_layer_count = fused_owner->layers.size();
    activation_value.fused_owner = fused_owner->owner;
  }
  if (packed_tp) {
    activation_value.packed_tp_layers = packed_tp->layers.data();
    activation_value.packed_tp_layer_count = packed_tp->layers.size();
  }
  if (shared_overlap) {
    activation_value.shared_overlap_opaque = shared_overlap.get();
    activation_value.shared_fork = &SharedOverlap::fork;
    activation_value.shared_join = &SharedOverlap::join;
  }
  // Opt-in chunked prefill (MIRAGE_V4_PREFILL_CHUNK=M); outlives the ModelRuntime.
  if (prefill_arena) activation_value.prefill_chunk = prefill_arena->control();
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd_collective) {
    activation_value.tensor_parallel_opaque = spmd_collective.get();
    activation_value.all_reduce_fp32 = spmd_all_reduce_fp32;
    activation_value.all_reduce_bf16 = spmd_all_reduce_bf16;
    if (spmd_collective->side())
      activation_value.side_all_gather_fp32 = spmd_side_all_gather_fp32;
    activation_value.tensor_parallel_rank = spmd_collective->rank();
    activation_value.tensor_parallel_world = 2;
  }
#endif
  auto activation_input = std::make_shared<const native::ActivationInput>(
      std::move(activation_value));
  registry.register_resident_plugin(native::router_plugin(), activation_input);
  registry.register_resident_plugin(native::shared_ffn_plugin(), activation_input);
  if (full_layer)
    registry.register_resident_plugin(native::layer_shell_plugin(), activation_input);
  registry.register_routed_expert_plugin(native::routed_plugin(), activation_input);
  mirage::PackageRuntime* pool{};
  std::shared_ptr<BoundedClusterStore> cluster;
#ifdef MIRAGE_V4_USE_NCCL
  std::shared_ptr<SpmdTpStore> spmd;
#endif
  const model::ExpertStoreFactory factory{
      clustered ? BoundedClusterStore::additional_allocation_reserve : 0U,
      [&](std::unique_ptr<mirage::PackageRuntime> value,
             const model::PlanSpec& plan, std::size_t index)
          -> std::shared_ptr<model::ExpertStorePort> {
        require(index == 0 && pool == nullptr && plan.max_sessions == 1,
                "V4 FFN requires one admitted Expert pool");
        pool = value.get();
#ifdef MIRAGE_V4_USE_NCCL
        if (spmd_rank >= 0) {
          spmd = std::make_shared<SpmdTpStore>(
              std::move(value), plan, activation_input, spmd_collective);
          return spmd;
        }
#endif
        if (clustered) {
          cluster = std::make_shared<BoundedClusterStore>(
              std::move(value), plan, activation_input, *cluster_config);
          return cluster;
        }
        return std::make_shared<model::PackageRuntimeExpertStore>(
            std::move(value), plan.max_sessions);
      }};
  // Opt-in: the Activation Manifest ceiling must also admit this second image.
  constexpr std::size_t device_resident_budget = 10ULL << 30;
  const bool device_resident = std::getenv("MIRAGE_V4_RESIDENT_DEVICE_COPY") != nullptr;
  model::ResidentImageFactory resident_factory;
  if (device_resident) {
    resident_factory.additional_allocation_bytes = device_resident_budget;
    // The mapped source image is only needed for verification; drop it so the
    // steady-state footprint is one Resident copy, not two (~9 GB on V4).
    resident_factory.release_source_after_placement = true;
    resident_factory.activate = [context](std::span<const std::byte> bytes,
                                          std::size_t alignment) {
      require(alignment != 0 && (alignment & (alignment - 1)) == 0 &&
                  bytes.size() <= device_resident_budget - alignment,
              "V4 device Resident image exceeds its budget");
      auto owner = std::make_shared<DeviceResidentImage>();
      owner->context = context;
      cuda(cuMemAlloc(&owner->base, bytes.size() + alignment - 1),
           "V4 device Resident allocation failed");
      const auto address = (owner->base + alignment - 1) &
                           ~static_cast<CUdeviceptr>(alignment - 1);
      cuda(cuMemcpyHtoD(address, bytes.data(), bytes.size()),
           "V4 device Resident upload failed");
      std::vector<std::byte> observed(64ULL << 20);
      for (std::size_t offset = 0; offset < bytes.size(); offset += observed.size()) {
        const auto count = std::min(observed.size(), bytes.size() - offset);
        cuda(cuMemcpyDtoH(observed.data(), address + offset, count),
             "V4 device Resident readback failed");
        require(std::memcmp(observed.data(), bytes.data() + offset, count) == 0,
                "V4 device Resident copy differs");
      }
      std::cerr << "V4 Resident image placed in device memory: " << bytes.size()
                << " bytes, read back byte-identical\n";
      return model::ResidentImage{reinterpret_cast<const void*>(address),
                                  bytes.size(), owner};
    };
  }
  auto runtime = model::activate_model_package(
      activation, registry, platform, &factory,
      device_resident ? &resident_factory : nullptr);
  require(pool != nullptr, "V4 FFN Expert pool was not activated");
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd_oracle && spmd && spmd->defers_ffn_reduce() && !long_steps) {
    for (std::size_t position = 0; position < expected.size(); ++position) {
      const auto root = sequence ? oracle / ("position-" + std::to_string(position))
                                 : oracle;
      auto& step = expected[position];
      const auto rank = "rank" + std::to_string(spmd_rank);
      step.routed = read(root / (rank + "_routed_fp32.bin"), 4096 * 4);
      step.shared = read(root / (rank + "_shared_bf16.bin"), 4096 * 2);
      step.ffn_branch = read(root / "local_reduce_ffn_bf16.bin", 4096 * 2);
      step.final = full_layer
          ? read(root / "local_reduce_layer_output_bf16.bin", 4 * 4096 * 2)
          : step.ffn_branch;
    }
  }
#endif
  const auto cold = pool->snapshot();
  const auto layer_count = cold.expert_pages / 256;
  require(!fused_owner || fused_owner->layers.size() == layer_count,
          "V4 Head fused owner/Plan layer counts differ");
  require(!packed_tp || packed_tp->layers.size() >= layer_count,
          "V4 Head packed TP prefix does not cover Plan layers");
  if (!(layer_count >= 1 && layer_count <= 43 &&
        cold.expert_pages == 256 * layer_count &&
        cold.arena_slots >= 8 * layer_count &&
        cold.arena_slots <= cold.expert_pages && cold.ready_pages == 0 &&
        cold.loading_pages == 0 && cold.pinned_pages == 0 &&
        cold.filesystem_reads == 0))
    throw std::runtime_error(
        "V4 FFN cold Expert pool differs: pages=" +
        std::to_string(cold.expert_pages) + ", slots=" +
        std::to_string(cold.arena_slots) + ", ready=" +
        std::to_string(cold.ready_pages));
  if (smoke) {
    const auto greedy_smoke = token_smoke || generate || scalar_prefill;
    const auto hidden = greedy_smoke ? std::vector<char>{}
                                    : read(argv[3], 4 * hidden_bytes);
    std::int64_t token{};
    const std::string_view text(argv[greedy_smoke ? 3 : 4]);
    const auto parsed = std::from_chars(
        text.data(), text.data() + text.size(), token);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
                token >= 0 && token < 129280,
            "V4 smoke token ID differs");
    std::size_t iterations = 2;
    if (generate || scalar_prefill) {
      const std::string_view count(argv[4]);
      const auto parsed_count = std::from_chars(
          count.data(), count.data() + count.size(), iterations);
      require(parsed_count.ec == std::errc{} &&
                  parsed_count.ptr == count.data() + count.size() &&
                  iterations != 0,
              "V4 generation token count differs");
    }
    const auto seed_token = token;
    std::vector<std::uint64_t> elapsed(
        iterations * (generate || scalar_prefill ? 2 : 1));
    std::array<std::vector<std::int64_t>, 2> generated;
    if (generate || scalar_prefill)
      for (auto& sequence : generated)
        sequence.reserve(generate ? iterations : 1);
    std::array<std::int32_t, route_count> route_ids{};
    std::int64_t greedy_token{};
    // MIRAGE_V4_SAMPLE=temperature,top_p,top_k,seed: --generate draws every
    // token with the device sampler (inside the timed step); both ranks must
    // set the same. The draw at position p is keyed by (seed, p), so the cold
    // and warm passes (and stress repeats) must produce the same tokens.
    const auto sample_settings = v4s::sampling_from_env();
    std::unique_ptr<v4s::TokenSampler> sampler;
    if (generate && !sample_settings.greedy()) {
#ifdef MIRAGE_V4_USE_NCCL
      sampler = std::make_unique<v4s::TokenSampler>(
          spmd_collective ? spmd_all_gather_fp32 : nullptr, spmd_collective.get());
#else
      sampler = std::make_unique<v4s::TokenSampler>(nullptr, nullptr);
#endif
    }
    const auto draw = [&](model::ModelSession& active) -> std::int64_t {
      return sampler ? sampler->draw(active.output(1), sample_settings,
                                     active.snapshot().position)
                     : -1;
    };
    // Untimed stress diagnostic: replay the greedy generation
    // MIRAGE_V4_GENERATE_REPEATS more times and compare every pass with the
    // cold one, both the tokens and an FNV-1a hash of the final hidden state
    // after every step (any numeric difference, not only an argmax flip);
    // MIRAGE_V4_GENERATE_REOPEN=1 also reopens the session (and re-captures
    // the graph) before each pass. Both ranks must set the same.
    std::size_t repeats = 0;
    if (const char* text = std::getenv("MIRAGE_V4_GENERATE_REPEATS");
        generate && text) {
      const std::string_view value(text);
      const auto parsed_repeats = std::from_chars(
          value.data(), value.data() + value.size(), repeats);
      require(parsed_repeats.ec == std::errc{} &&
                  parsed_repeats.ptr == value.data() + value.size() &&
                  repeats <= 100000,
              "V4 generation repeat count differs");
    }
    std::vector<std::uint64_t> cold_hidden;
    const auto hidden_hash = [](const model::BufferView& view) {
      std::vector<unsigned char> bytes(view.bytes);
      require(cuMemcpyDtoH(bytes.data(), reinterpret_cast<CUdeviceptr>(view.device),
                           bytes.size()) == CUDA_SUCCESS,
              "V4 stress hidden download failed");
      std::uint64_t hash = 1469598103934665603ULL;
      for (const auto byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
      }
      return hash;
    };
    // Whole warm decode loop wall time: token upload, run, synchronize and token
    // download for steps 1..N-1, i.e. what a streaming client would observe.
    std::chrono::steady_clock::time_point warm_loop_start{}, warm_loop_end{};
    {
      auto session = runtime->open_session();
      require(session.input_count() == (greedy_smoke ? 1 : 2) &&
                  session.output_count() == 3,
              "V4 smoke ModelSession ports differ");
      require(!(generate || scalar_prefill) ||
                  iterations <= session.snapshot().max_positions,
              "V4 generation/prefill exceeds admitted positions");
      require(!scalar_prefill || session.supports_state_only(),
              "V4 scalar Prefill Package lacks a terminal output suffix");
      if (std::getenv("MIRAGE_V4_DEVICE_GRAPH"))
        session.prepare_device_graph();
      // M8 rollback gate: exact rollback and the auxiliary slot through the
      // session engine, against fresh runs (run_rollback_gate).
      if (generate && std::getenv("MIRAGE_V4_ROLLBACK_GATE")) {
        require(session.supports_state_only(), "V4 rollback gate Package lacks a terminal output suffix");
        bool passed = false;
        const auto proof = run_rollback_gate(session, prefill_arena.get(), sampler.get(), seed_token,
                                             iterations, std::cout, passed);
#ifdef MIRAGE_V4_USE_NCCL
        if (spmd) spmd->finish(proof);
#else
        static_cast<void>(proof);
#endif
        if (cluster) cluster->finish();
        require(passed, "V4 rollback gate differs from its fresh references");
        return 0;
      }
      // Chunked prefill: the prompt gate (--generate with MIRAGE_V4_PROMPT_LENGTHS)
      // or a chunked --prefill-scalar of TOKENS copies of TOKEN_ID.
      if ((generate && std::getenv("MIRAGE_V4_PROMPT_LENGTHS")) ||
          (scalar_prefill && prefill_arena)) {
        require(session.supports_state_only(), "V4 chunked prefill Package lacks a terminal output suffix");
        bool passed = true;
        std::uint64_t proof = 1469598103934665603ULL;
        if (generate) {
          proof = v4p::run_prompt_gate(session, prefill_arena.get(), seed_token, iterations,
                                       std::cout, passed);
        } else {
          const std::vector<std::int64_t> prompt(iterations, seed_token);
          const auto cold_run = v4p::run_prompt(session, prefill_arena.get(), prompt,
                                                prefill_arena->capacity(), 1);
          session.reset();
          const auto warm_run = v4p::run_prompt(session, prefill_arena.get(), prompt,
                                                prefill_arena->capacity(), 1);
          proof = v4p::fnv1a(warm_run.tokens.data(), warm_run.tokens.size() * sizeof(std::int64_t));
          passed = cold_run.tokens == warm_run.tokens && cold_run.hidden == warm_run.hidden;
          std::cout << "v4_text_smoke_layers=" << layer_count << " prefill_tokens=" << iterations
                    << " prefill_chunk=" << prefill_arena->capacity()
                    << " chunked_prefill_ms=" << cold_run.prefill_ms
                    << " chunked_prefill_tok_s=" << iterations * 1000.0 / cold_run.prefill_ms
                    << " warm_chunked_prefill_ms=" << warm_run.prefill_ms
                    << " warm_chunked_prefill_tok_s=" << iterations * 1000.0 / warm_run.prefill_ms
                    << " prefill_last_token=" << warm_run.tokens.front()
                    << " prefill_hidden=" << warm_run.hidden.front() << std::endl;
        }
#ifdef MIRAGE_V4_USE_NCCL
        if (spmd) spmd->finish(proof);
#else
        static_cast<void>(proof);
#endif
        if (cluster) cluster->finish();
        require(passed, "V4 chunked prefill differs from its reference");
        return 0;
      }
      for (std::size_t pass = 0; pass < elapsed.size(); ++pass) {
        if ((generate || scalar_prefill) && pass % iterations == 0) {
          if (pass) session.reset();
          token = seed_token;
          if (pass == iterations) nvtxRangePushA("mirage-v4-warm");
        } else if (pass && !(generate || scalar_prefill)) {
          session.reset();
        }
        if (generate && pass == iterations + 1)
          warm_loop_start = std::chrono::steady_clock::now();
        const auto token_port = session.input(greedy_smoke ? 0 : 1);
        require(token_port.bytes == sizeof(token) &&
                    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(token_port.device),
                                 &token, sizeof(token)) == CUDA_SUCCESS,
                "V4 smoke token upload failed");
        if (!greedy_smoke) {
          const auto hidden_port = session.input(0);
          require(hidden_port.bytes == hidden.size() &&
                      cuMemcpyHtoD(
                          reinterpret_cast<CUdeviceptr>(hidden_port.device),
                          hidden.data(), hidden.size()) == CUDA_SUCCESS,
                  "V4 smoke hidden upload failed");
        }
        // A pageable cuMemcpyHtoD may return before its DMA lands, and the
        // session stream is non-blocking: without this the step can read the
        // previous token (the service path's synchronize_inputs does the same).
        require(cuCtxSynchronize() == CUDA_SUCCESS, "V4 smoke input upload failed");
        const auto started = std::chrono::steady_clock::now();
        const bool state_only = scalar_prefill &&
            pass % iterations + 1 != iterations;
        if (state_only) session.run_state_only(1);
        else session.run(1);
        require(cuCtxSynchronize() == CUDA_SUCCESS,
                "V4 smoke synchronization failed");
        const std::int64_t sampled = generate ? draw(session) : -1;
        elapsed[pass] = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count());
        const auto result = session.output(2);
        if (greedy_smoke && !state_only)
          require(result.bytes == sizeof(greedy_token) &&
                      result.dtype == mirage::ScalarType::int64 &&
                      cuMemcpyDtoH(&greedy_token,
                                   reinterpret_cast<CUdeviceptr>(result.device),
                                   sizeof(greedy_token)) == CUDA_SUCCESS,
                  "V4 smoke greedy-token download failed");
        else if (!greedy_smoke)
          require(result.bytes == sizeof(route_ids) &&
                      cuMemcpyDtoH(route_ids.data(),
                                   reinterpret_cast<CUdeviceptr>(result.device),
                                   sizeof(route_ids)) == CUDA_SUCCESS,
                  "V4 smoke route download failed");
        if (sampled >= 0) greedy_token = sampled;
        if (generate) {
          generated[pass / iterations].push_back(greedy_token);
          if (repeats && pass < iterations)
            cold_hidden.push_back(hidden_hash(session.output(0)));
          token = greedy_token;
          if (pass + 1 == elapsed.size())
            warm_loop_end = std::chrono::steady_clock::now();
        } else if (scalar_prefill && !state_only) {
          generated[pass / iterations].push_back(greedy_token);
        }
      }
      if (generate || scalar_prefill) nvtxRangePop();
      const auto print_tokens = [](const std::string& label,
                                   const std::vector<std::int64_t>& tokens) {
        std::cerr << label;
        for (std::size_t index = 0; index < tokens.size(); ++index)
          std::cerr << (index ? "," : "") << tokens[index];
        std::cerr << std::endl;
      };
      const bool warm_changed = (generate || scalar_prefill) &&
                                generated[0] != generated[1];
      if (warm_changed) {
        print_tokens("V4 cold generated_tokens=", generated[0]);
        print_tokens("V4 warm generated_tokens=", generated[1]);
      }
      // One untimed greedy generation from the seed token in the current
      // session: tokens, final-hidden hashes and decode time (steps 1..N-1).
      struct Pass {
        std::vector<std::int64_t> tokens;
        std::vector<std::uint64_t> hidden;
        std::uint64_t decode_ns{};
      };
      const auto run_pass = [&](bool hashes) {
        Pass pass;
        pass.tokens.reserve(iterations);
        token = seed_token;
        for (std::size_t step = 0; step < iterations; ++step) {
          const auto token_port = session.input(0);
          require(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(token_port.device),
                               &token, sizeof(token)) == CUDA_SUCCESS &&
                      cuCtxSynchronize() == CUDA_SUCCESS,
                  "V4 repeat token upload failed");
          const auto started = std::chrono::steady_clock::now();
          session.run(1);
          require(cuCtxSynchronize() == CUDA_SUCCESS,
                  "V4 repeat synchronization failed");
          const std::int64_t sampled = draw(session);
          if (step)
            pass.decode_ns += static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - started).count());
          const auto result = session.output(2);
          require(cuMemcpyDtoH(&greedy_token,
                               reinterpret_cast<CUdeviceptr>(result.device),
                               sizeof(greedy_token)) == CUDA_SUCCESS,
                  "V4 repeat greedy-token download failed");
          if (sampled >= 0) greedy_token = sampled;
          pass.tokens.push_back(greedy_token);
          if (hashes) pass.hidden.push_back(hidden_hash(session.output(0)));
          token = greedy_token;
        }
        return pass;
      };
      // Destroy (close) the old session before opening its replacement. A/B
      // variant bit 6 (64) runs the reopened session without the device graph.
      const auto reopen_session = [&](int variant = -1) {
        { auto retired = std::move(session); }
        session = runtime->open_session();
        if (std::getenv("MIRAGE_V4_DEVICE_GRAPH") && (variant < 0 || (variant & 64) == 0))
          session.prepare_device_graph();
      };
      std::size_t repeat_mismatches = 0, hidden_mismatches = 0;
      std::vector<std::size_t> first_hidden_step(iterations, 0);
      const bool reopen = std::getenv("MIRAGE_V4_GENERATE_REOPEN") != nullptr;
      for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
        if (reopen) reopen_session();
        else session.reset();
        const auto pass = run_pass(true);
        if (pass.tokens != generated[0] && ++repeat_mismatches <= 4)
          print_tokens("V4 repeat " + std::to_string(repeat) +
                           " generated_tokens=", pass.tokens);
        for (std::size_t step = 0; step < iterations; ++step) {
          if (pass.hidden[step] == cold_hidden[step]) continue;
          ++hidden_mismatches;
          ++first_hidden_step[step];
          break;
        }
      }
      if (repeats) {
        std::cout << "v4_generate_repeats=" << repeats
                  << " reopen=" << reopen
                  << " repeat_mismatches=" << repeat_mismatches
                  << " hidden_mismatches=" << hidden_mismatches
                  << " first_hidden_step=";
        for (std::size_t step = 0; step < iterations; ++step)
          std::cout << (step ? "," : "") << first_hidden_step[step];
        std::cout << std::endl;
      }
      // In-process A/B of bit-exact execution variants on this one loaded
      // model: MIRAGE_V4_AB_VARIANTS=m1,m2,... are Plugin variant-override
      // masks (graph_glue.cu, bits 0-5, 7 and 8) plus bit 6 = no device graph,
      // MIRAGE_V4_AB_ROUNDS=N (default 3). Each round
      // reopens the session and re-captures the graph once per variant, runs
      // one warm-up and one timed generation, and requires the cold tokens.
      std::vector<int> variants;
      std::size_t ab_rounds = 3, ab_mismatches = 0;
      if (const char* text = std::getenv("MIRAGE_V4_AB_VARIANTS"); generate && text) {
        std::string_view list(text);
        while (!list.empty()) {
          const auto comma = list.find(',');
          const auto item = list.substr(0, comma);
          int value{};
          const auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
          require(parsed.ec == std::errc{} && parsed.ptr == item.data() + item.size() &&
                      value >= 0 && value < 524288,
                  "V4 A/B variant list differs");
          variants.push_back(value);
          list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
        }
        if (const char* rounds = std::getenv("MIRAGE_V4_AB_ROUNDS")) {
          const std::string_view value(rounds);
          const auto parsed = std::from_chars(value.data(), value.data() + value.size(), ab_rounds);
          require(parsed.ec == std::errc{} && parsed.ptr == value.data() + value.size() &&
                      ab_rounds != 0 && ab_rounds <= 100,
                  "V4 A/B round count differs");
        }
      }
      std::vector<std::vector<double>> ab_tok_s(variants.size());
      // Per variant: passes whose tokens / any final-hidden hash differ from
      // the cold pass (both passes of every round are checked).
      std::vector<std::size_t> ab_token_bad(variants.size()), ab_hidden_bad(variants.size());
      const auto check_pass = [&](std::size_t index, const Pass& pass) {
        if (pass.tokens != generated[0]) {
          ++ab_token_bad[index];
          if (++ab_mismatches <= 4)
            print_tokens("V4 A/B variant " + std::to_string(variants[index]) +
                             " generated_tokens=", pass.tokens);
        }
        if (pass.hidden != cold_hidden) ++ab_hidden_bad[index];
      };
      if (!variants.empty() && cold_hidden.empty())
        throw std::runtime_error("V4 A/B needs MIRAGE_V4_GENERATE_REPEATS >= 1");
      for (std::size_t round = 0; round < (variants.empty() ? 0 : ab_rounds); ++round) {
        for (std::size_t index = 0; index < variants.size(); ++index) {
          mirage_deepseek_v4_set_variant_override(variants[index] & ~64);
          reopen_session(variants[index]);
          check_pass(index, run_pass(true));  // untimed warm-up after capture
          session.reset();
          const auto pass = run_pass(true);
          check_pass(index, pass);
          ab_tok_s[index].push_back(
              iterations > 1 ? (iterations - 1) * 1.0e9 / pass.decode_ns : 0.0);
        }
      }
      mirage_deepseek_v4_set_variant_override(-1);
      for (std::size_t index = 0; index < variants.size(); ++index) {
        auto sorted = ab_tok_s[index];
        std::sort(sorted.begin(), sorted.end());
        std::cout << "v4_ab variant=" << variants[index] << " rounds=" << ab_rounds
                  << " median_tok_s=" << sorted[sorted.size() / 2]
                  << " token_mismatch_passes=" << ab_token_bad[index]
                  << " hidden_mismatch_passes=" << ab_hidden_bad[index] << " tok_s=";
        for (std::size_t round = 0; round < ab_tok_s[index].size(); ++round)
          std::cout << (round ? "," : "") << ab_tok_s[index][round];
        std::cout << std::endl;
      }
      std::size_t ab_hidden_total = 0;
      for (const auto count : ab_hidden_bad) ab_hidden_total += count;
      require(ab_mismatches == 0 && ab_hidden_total == 0,
              "V4 A/B variants changed the generation");
      // M7b: MIRAGE_V4_SAMPLER_BENCH=N times the sampler's exchanges and draws
      // on the last logits (both ranks run the same sequence).
      if (sampler && std::getenv("MIRAGE_V4_SAMPLER_BENCH"))
        sampler->bench(session.output(1), sample_settings, std::cout);
      require(!warm_changed, "V4 repeated generation/prefill changed");
      require(repeat_mismatches == 0 && hidden_mismatches == 0,
              "V4 stress repeats changed the generation");
    }
#ifdef MIRAGE_V4_USE_NCCL
    if (spmd) {
      std::uint64_t proof = 1469598103934665603ULL;
      for (const auto value : generated[1]) {
        proof ^= static_cast<std::uint64_t>(value);
        proof *= 1099511628211ULL;
      }
      spmd->finish(proof);
    }
#endif
    if (cluster) cluster->finish();
    const auto warm = pool->snapshot();
    std::cout << "v4_text_smoke_layers=" << layer_count
              << " cold_ms=" << elapsed[0] / 1.0e6;
    if (generate) {
      std::uint64_t decode_ns{}, warm_decode_ns{};
      for (std::size_t index = 1; index < iterations; ++index) {
        decode_ns += elapsed[index];
        warm_decode_ns += elapsed[iterations + index];
      }
      std::cout << " decode_ms=" << decode_ns / 1.0e6
                << " decode_tok_s="
                << (iterations == 1 ? 0.0 :
                    (iterations - 1) * 1.0e9 / decode_ns)
                << " warm_first_ms=" << elapsed[iterations] / 1.0e6
                << " warm_decode_ms=" << warm_decode_ns / 1.0e6
                << " warm_decode_tok_s="
                << (iterations == 1 ? 0.0 :
                    (iterations - 1) * 1.0e9 / warm_decode_ns);
      if (iterations > 1) {
        const auto loop_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            warm_loop_end - warm_loop_start).count();
        std::cout << " warm_loop_ms=" << loop_ns / 1.0e6
                  << " warm_loop_tok_s=" << (iterations - 1) * 1.0e9 / loop_ns;
      }
    } else if (scalar_prefill) {
      std::uint64_t cold_ns{}, warm_ns{};
      for (std::size_t index = 0; index < iterations; ++index) {
        cold_ns += elapsed[index];
        warm_ns += elapsed[iterations + index];
      }
      std::cout << " prefill_tokens=" << iterations
                << " scalar_prefill_ms=" << cold_ns / 1.0e6
                << " scalar_prefill_tok_s=" << iterations * 1.0e9 / cold_ns
                << " warm_scalar_prefill_ms=" << warm_ns / 1.0e6
                << " warm_scalar_prefill_tok_s="
                << iterations * 1.0e9 / warm_ns
                << " prefill_last_token=" << generated[1][0];
    } else {
      std::cout << " warm_ms=" << elapsed[1] / 1.0e6;
    }
    std::cout
              << " faults=" << warm.faults
              << " filesystem_bytes=" << warm.filesystem_bytes
              << " ready_pages=" << warm.ready_pages;
    if (sampler)
      std::cout << " sample=" << sample_settings.temperature << ',' << sample_settings.top_p
                << ',' << sample_settings.top_k << ',' << sample_settings.seed
                << " sampler_draws=" << sampler->draws()
                << " sampler_mean_us=" << sampler->mean_us()
                << " sampler_paths=" << sampler->paths();
    if (generate) {
      std::cout << " generated_tokens=";
      for (std::size_t index = 0; index < generated[1].size(); ++index)
        std::cout << (index ? "," : "") << generated[1][index];
    } else if (!scalar_prefill) {
      if (token_smoke)
        std::cout << " greedy_token=" << greedy_token;
      else {
        std::cout << " route_ids=";
        for (std::size_t index = 0; index < route_ids.size(); ++index)
          std::cout << (index ? "," : "") << route_ids[index];
      }
    }
    std::cout << std::endl;
    return 0;
  }
  if (session_mode) {
#ifdef MIRAGE_V4_USE_NCCL
    const auto proof = run_session_service(
        *runtime, cluster_config.get(), spmd_rank, prefill_arena.get(),
        spmd_collective ? spmd_all_gather_fp32 : nullptr, spmd_collective.get());
#else
    const auto proof = run_session_service(*runtime, cluster_config.get(), spmd_rank,
                                           prefill_arena.get());
#endif
#ifdef MIRAGE_V4_USE_NCCL
    if (spmd) spmd->finish(proof);
#else
    static_cast<void>(proof);
#endif
    if (cluster) cluster->finish();
    const auto retired = runtime->snapshot();
    std::cerr << "V4 session service closed: steps=" << proof
              << " failed_steps=" << retired.failed_steps << std::endl;
    require(retired.active_sessions == 0, "V4 session service did not retire its session");
    runtime.reset();
    cluster.reset();
    return 0;
  }
  if (service_mode) {
    {
      V4TokenBackend backend(*runtime);
      service::serve_stdio(backend, std::cin, std::cout);
    }
    require(runtime->snapshot().active_sessions == 0 &&
                runtime->snapshot().failed_steps == 0,
            "V4 service sessions did not retire successfully");
    if (cluster) cluster->finish();
    runtime.reset();
    cluster.reset();
    return 0;
  }
  {
    auto session = runtime->open_session();
    require(session.input_count() == 2 && session.output_count() == 3,
            "V4 FFN ModelSession ports differ");
    if (std::getenv("MIRAGE_V4_DEVICE_GRAPH"))
      session.prepare_device_graph();
    require(!long_steps || spmd_rank >= 0,
            "V4 long-position gate runs the SPMD layer Oracle");
    const std::size_t replay_steps = long_steps ? long_steps : expected.size();
    for (int pass = 0; pass < 2; ++pass) {
      if (pass) session.reset();
      std::size_t next_checkpoint = 0;
      for (std::size_t position = 0; position < replay_steps; ++position) {
        try {
        const auto hidden_port = session.input(0);
        const auto token_port = session.input(1);
        const bool checked = !long_steps || (next_checkpoint < checkpoints.size() &&
                                             checkpoints[next_checkpoint] == position);
        const auto& step = long_steps ? expected[checked ? next_checkpoint : 0]
                                      : expected[position];
        if (long_steps && checked) ++next_checkpoint;
        require(hidden_port.device && hidden_port.bytes == step.hidden.size() &&
                    token_port.device && token_port.bytes == step.token.size(),
                "V4 FFN input descriptors differ");
        require(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(hidden_port.device),
                             step.hidden.data(), step.hidden.size()) == CUDA_SUCCESS &&
                    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(token_port.device),
                                 step.token.data(), step.token.size()) == CUDA_SUCCESS &&
                    cuCtxSynchronize() == CUDA_SUCCESS,
                "V4 FFN input upload failed");
        session.run(1);
        if (long_steps) {
          require(session.snapshot().position == position + 1,
                  "V4 long-position ModelSession position differs");
          if (!checked) continue;
          // Official Attention-side traces only (see the checkpoints note).
          const auto bytes = step.sparse_q.size() / 2;
          const auto offset = static_cast<std::size_t>(spmd_rank) * bytes;
          require(step.sparse_q.size() == 64 * 512 * 2 &&
                      step.sparse_output.size() == 64 * 512 * 2,
                  "V4 long-position Attention trace shape differs");
          compare_trace(sparse_q_trace.value + offset,
              std::vector<char>(step.sparse_q.begin() + offset,
                                step.sparse_q.begin() + offset + bytes),
              "long-position sparse Q", 0.0F, 1);
          compare_trace(sparse_kv_trace.value, step.sparse_kv,
                        "long-position sparse KV rows", 0.0F, 1);
          compare_trace(sparse_indices_trace.value, step.sparse_indices,
                        "long-position sparse indices");
          compare_trace(sparse_output_trace.value + offset,
              std::vector<char>(step.sparse_output.begin() + offset,
                                step.sparse_output.begin() + offset + bytes),
              "long-position sparse output", 0.0F, 1);
          if (!step.compressor_kv_tail.empty()) {
            compare_trace(compressor_kv_tail_trace.value, step.compressor_kv_tail,
                          "long-position compressor KV tail", 1.25e-7F);
            compare_trace(compressor_score_tail_trace.value, step.compressor_score_tail,
                          "long-position compressor score tail", 1.25e-7F);
            compare_trace(compressed_kv_trace.value, step.compressed_kv,
                          "long-position compressed KV");
            if (!step.indexer_kv_tail.empty()) {
              compare_trace(indexer_kv_tail_trace.value, step.indexer_kv_tail,
                            "long-position indexer KV tail", 1.25e-7F);
              compare_trace(indexer_score_tail_trace.value, step.indexer_score_tail,
                            "long-position indexer score tail", 1.25e-7F);
              compare_trace(indexer_kv_trace.value, step.indexer_kv,
                            "long-position indexer KV");
            }
          }
          std::cout << "long-position checkpoint " << position << " pass " << pass
                    << " matched" << std::endl;
          continue;
        }
        compare(session.output(2), step.ids, mirage::ScalarType::int32,
                {1, 6}, 0, "ModelRuntime route IDs");
        if (full_layer) {
          const std::array<CUdeviceptr, 3> prefix_traces{
              prefix_layer0_trace.value, prefix_layer1_trace.value,
              prefix_layer2_trace.value};
          constexpr std::array<const char*, 3> prefix_roles{
              "ModelRuntime layer 0 output", "ModelRuntime layer 1 output",
              "ModelRuntime layer 2 output"};
          for (std::size_t layer = 0; layer < prefix_traces.size(); ++layer)
            if (!step.prefix_layer_outputs[layer].empty())
              compare_trace(prefix_traces[layer],
                            step.prefix_layer_outputs[layer],
                            prefix_roles[layer], 0.0F, 1);
          const auto compare_heads = [&](CUdeviceptr pointer, const std::vector<char>& value,
                                          const char* role) {
            if (spmd_rank < 0) {
              compare_trace(pointer, value, role, 0.0F, 1);
              return;
            }
            // Both ranks together must cover all 64 heads. Do not reconstruct
            // a full tensor via an extra collective merely for test readback.
            require(value.size() == 64 * 512 * 2, "SPMD Attention trace shape differs");
            const auto bytes = value.size() / 2;
            const auto offset = static_cast<std::size_t>(spmd_rank) * bytes;
            compare_trace(pointer + offset,
                std::vector<char>(value.begin() + offset, value.begin() + offset + bytes),
                role, 0.0F, 1);
          };
          compare_heads(sparse_q_trace.value, step.sparse_q, "ModelRuntime sparse Q");
          compare_trace(sparse_kv_trace.value, step.sparse_kv,
                        "ModelRuntime sparse KV", 0.0F, 1);
          compare_trace(sparse_indices_trace.value, step.sparse_indices,
                        "ModelRuntime sparse indices");
          compare_heads(sparse_output_trace.value, step.sparse_output,
                        "ModelRuntime sparse output");
          compare_trace(attention_output_trace.value, step.attention_output,
                        "ModelRuntime attention output", 0.0F, 1);
          compare_trace(ffn_residual_trace.value, step.ffn_residual,
                        "ModelRuntime FFN residual", 0.0F, 1);
          compare_trace(ffn_input_trace.value, step.ffn_input,
                        "ModelRuntime FFN input");
          compare_trace(ffn_post_trace.value, step.ffn_post,
                        "ModelRuntime FFN post", 1.25e-7F);
          compare_trace(ffn_comb_trace.value, step.ffn_comb,
                        "ModelRuntime FFN comb", 1.25e-7F);
        }
        compare_trace(shared_trace.value, step.shared,
                      "ModelRuntime shared Expert");
        compare_trace(ffn_branch_trace.value, step.ffn_branch,
                      "ModelRuntime FFN branch");
        if (!step.compressor_kv_tail.empty()) {
          compare_trace(compressor_kv_tail_trace.value,
                        step.compressor_kv_tail,
                        "ModelRuntime compressor KV tail",
                        1.25e-7F);
          compare_trace(compressor_score_tail_trace.value,
                        step.compressor_score_tail,
                        "ModelRuntime compressor score tail", 1.25e-7F);
          compare_trace(indexer_kv_tail_trace.value, step.indexer_kv_tail,
                        "ModelRuntime indexer KV tail", 1.25e-7F);
          compare_trace(indexer_score_tail_trace.value,
                        step.indexer_score_tail,
                        "ModelRuntime indexer score tail", 1.25e-7F);
          compare_trace(compressed_kv_trace.value, step.compressed_kv,
                        "ModelRuntime compressed KV");
          compare_trace(indexer_kv_trace.value, step.indexer_kv,
                        "ModelRuntime indexer KV");
        }
        if (session.output(1).dtype == mirage::ScalarType::bf16)
          compare(session.output(1), narrow_exact_bf16(step.routed, "routed reference"),
                  mirage::ScalarType::bf16, {1, 4096}, 0, "ModelRuntime routed output");
        else
          compare(session.output(1), step.routed, mirage::ScalarType::fp32,
                  {1, 4096}, 0, "ModelRuntime routed output");
        compare(session.output(0), step.final, mirage::ScalarType::bf16,
                full_layer ? std::initializer_list<std::int64_t>{1, 4, 4096}
                           : std::initializer_list<std::int64_t>{1, 4096},
                full_layer ? 1 : 0, "ModelRuntime final output");
        require(session.snapshot().position == position + 1,
                "V4 FFN ModelSession position differs");
        } catch (const std::exception& error) {
          throw std::runtime_error("pass " + std::to_string(pass) +
                                   ", position " + std::to_string(position) +
                                   ": " + error.what());
        }
      }
    }
  }
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd) spmd->finish(0x763466666eULL);
#endif
  if (cluster) cluster->finish();
  const auto warm = pool->snapshot();
  const auto snapshot = runtime->snapshot();
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd) {
    require(warm.ready_pages == 0 && warm.loading_pages == 0 &&
                warm.pinned_pages == 0 && warm.filesystem_reads == 0 &&
                warm.filesystem_bytes == 0 && warm.acquisitions == 0 &&
                warm.faults == 0 && snapshot.active_sessions == 0 &&
                snapshot.successful_steps ==
                    2 * (long_steps ? long_steps : expected.size()) &&
                snapshot.failed_steps == 0,
            "V4 SPMD FFN Oracle runtime counters differ");
    runtime->shutdown();
    std::cout << "V4 SPMD packed TP " << (full_layer ? "layer" : "FFN")
              << (long_steps ? ": long-position Attention gate passed ("
                                   + std::to_string(checkpoints.size()) + " checkpoints over "
                                   + std::to_string(long_steps) + " positions)"
                             : std::string(": zero-I/O sequential numeric gate passed"))
              << std::endl;
    return 0;
  }
#endif
  // Offline harness metadata; no Oracle/JSON parsing enters Generic Runtime.
  nlohmann::json reference;
  if (layer_count > 1) {
    const auto metadata = read_all(oracle / "receipt.json");
    reference = nlohmann::json::parse(metadata.begin(), metadata.end());
    require(reference.at("layer_ids").size() == layer_count,
            "V4 Oracle layer closure differs");
  }
  std::array<std::array<bool, 256>, 4> pages{};
  std::size_t expected_acquisitions{}, local_routes{}, remote_routes{}, empty_remote{};
  for (const auto& step : expected) {
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
      std::array<std::uint32_t, route_count> ids{};
      if (layer + 1 == layer_count) {
        require(step.ids.size() == sizeof(ids), "V4 Oracle route extent differs");
        std::memcpy(ids.data(), step.ids.data(), sizeof(ids));
      } else {
        const auto layer_id = reference.at("layer_ids").at(layer).get<std::uint32_t>();
        const auto& row = reference.at("route_ids").at(std::to_string(layer_id));
        require(row.is_array() && row.size() == route_count,
                "V4 Oracle static route extent differs");
        for (std::size_t slot = 0; slot < route_count; ++slot)
          ids[slot] = row.at(slot).get<std::uint32_t>();
      }
      std::size_t head_routes{};
      for (std::size_t slot = 0; slot < route_count; ++slot) {
        const auto expert = ids[slot];
        require(expert < 256 && std::find(ids.begin(), ids.begin() + slot, expert) ==
                                    ids.begin() + slot,
                "V4 Oracle route ID differs/repeats");
        head_routes += expert < 128;
        if (!clustered || expert < 128) pages[layer][expert] = true;
      }
      local_routes += head_routes;
      remote_routes += route_count - head_routes;
      empty_remote += head_routes == route_count;
      expected_acquisitions += !clustered || head_routes != 0;
    }
  }
  std::size_t expected_ready_pages{};
  for (const auto& row : pages)
    expected_ready_pages += std::count(row.begin(), row.end(), true);
  expected_acquisitions *= 2;
  if (clustered)
    require(cluster->requests() == 2 * expected.size() * layer_count &&
                cluster->local_routes() == 2 * local_routes &&
                cluster->remote_routes() == 2 * remote_routes &&
                cluster->empty_remote() == 2 * empty_remote,
            "V4 cluster route accounting differs");
  require(warm.ready_pages == expected_ready_pages && warm.pinned_pages == 0 &&
              warm.filesystem_reads == expected_ready_pages &&
              warm.filesystem_bytes == expected_ready_pages * expert_block_bytes &&
              warm.acquisitions == expected_acquisitions &&
              warm.faults == expected_ready_pages &&
              snapshot.active_sessions == 0 &&
              snapshot.successful_steps == 2 * expected.size() &&
              snapshot.failed_steps == 0,
          "V4 FFN warm cache/Runtime counters differ");
  runtime->shutdown();
  std::cout << (clustered
      ? "V4 dual-node ModelRuntime: sequential numeric gate passed\n"
      : full_layer
      ? "V4 ModelRuntime window layer: cold fault + warm hit, sequential numeric gate passed\n"
      : "V4 ModelRuntime FFN: cold fault + warm hit, three outputs bit-exact\n")
            << std::flush;
  return 0;
} catch (const std::exception& error) {
  std::cerr << "V4 ModelRuntime FFN gate failed: " << error.what() << '\n';
  return 1;
}

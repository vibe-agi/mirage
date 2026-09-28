#include "generation.hpp"
#include "model_package_loader.hpp"
#include "package_runtime_adapter.hpp"
#include "cuda_execution_platform.hpp"
#include "cuda_runtime_api.hpp"
#include "token_backend_service.hpp"
#include "mirage/backends/deepseek_v4_ffn/plugin.hpp"
#include "mirage/package_runtime.hpp"
#include "peer_connection.hpp"
#ifdef MIRAGE_V4_USE_RDMA
#include "rdma_peer.hpp"
#endif
#ifdef MIRAGE_V4_USE_NCCL
#include <nccl.h>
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
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
namespace model = mirage::model_runtime_candidate;
namespace gpu = model::cuda;
namespace native = mirage::backends::deepseek_v4_ffn;
namespace wire = mirage::expert_transport;
namespace gen = mirage::experiments::full_target_runtime;
namespace service = mirage::model_service;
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
#ifdef MIRAGE_V4_USE_NCCL
void nccl(ncclResult_t status, const char* why) {
  if (status != ncclSuccess)
    throw std::runtime_error(std::string(why) + ": " + ncclGetErrorString(status));
}
#endif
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

struct EndpointConfig final {
  wire::PeerEndpoint endpoint;
  wire::Digest key{}, deployment{}, connection{};
};
EndpointConfig endpoint_config(const char* local, const char* peer,
                               const char* encoded_port, const char* key,
                               const char* deployment, const char* connection) {
  unsigned port{};
  const auto* end = encoded_port + std::strlen(encoded_port);
  const auto parsed = std::from_chars(encoded_port, end, port);
  require(parsed.ec == std::errc{} && parsed.ptr == end &&
              port >= 1024 && port <= 65535,
          "V4 cluster port differs");
  return {{local, peer, static_cast<std::uint16_t>(port)},
          wire::private_key(key), wire::parse_digest(deployment),
          wire::parse_digest(connection)};
}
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
  require(plan.max_sessions == 1 && plan.max_positions > 0 &&
              plan.max_positions <= 128 && !plan.routed_domains.empty() &&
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
class SpmdCollective final {
 public:
  SpmdCollective(EndpointConfig config, std::uint32_t rank)
      : config_(std::move(config)), rank_(rank),
        peer_(rank == 1, config_.endpoint.local_ip, config_.endpoint.peer_ip,
              config_.endpoint.port, wire_limits, deadline(), cancelled_) {
    require(rank_ < 2, "V4 SPMD collective rank differs");
    ncclUniqueId id{};
    const auto bytes = std::span(reinterpret_cast<std::byte*>(&id), sizeof(id));
    if (rank_ == 0) {
      nccl(ncclGetUniqueId(&id), "create V4 SPMD NCCL identity");
      send(peer_, config_, frame(wire::MessageKind::hello, config_, 1, 0, 0, true),
           bytes, cancelled_);
    } else {
      const auto hello = receive(peer_, config_, bytes, cancelled_);
      require(hello.header ==
                      frame(wire::MessageKind::hello, config_, 1, 0, 0, true) &&
                  hello.payload_bytes == sizeof(id),
              "V4 SPMD NCCL identity differs");
    }
    nccl(ncclCommInitRank(&comm_, 2, id, static_cast<int>(rank_)),
         "initialize V4 SPMD NCCL rank");
    if (rank_ == 1) {
      send(peer_, config_, frame(wire::MessageKind::ready, config_, 1, 0, 0, false),
           {}, cancelled_);
    } else {
      const auto ready = receive(peer_, config_, {}, cancelled_);
      require(ready.header ==
                      frame(wire::MessageKind::ready, config_, 1, 0, 0, false) &&
                  ready.payload_bytes == 0,
              "V4 SPMD peer readiness differs");
    }
  }

  ~SpmdCollective() {
    peer_.close();
    if (comm_ && ncclCommDestroy(comm_) != ncclSuccess) std::terminate();
  }

  [[nodiscard]] std::uint32_t rank() const noexcept { return rank_; }

  [[nodiscard]] bool all_reduce_fp32(const void* input, void* output,
                                     std::size_t count,
                                     void* stream) noexcept {
    return comm_ && input && output && count && stream &&
           ncclAllReduce(input, output, count, ncclFloat32, ncclSum, comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  [[nodiscard]] bool all_reduce_bf16(const void* input, void* output,
                                     std::size_t count,
                                     void* stream) noexcept {
    return comm_ && input && output && count && stream &&
           ncclAllReduce(input, output, count, ncclBfloat16, ncclSum, comm_,
                         reinterpret_cast<cudaStream_t>(stream)) == ncclSuccess;
  }

  void finish(std::uint64_t proof) {
    require(!finished_, "V4 SPMD collective already closed");
    const auto close = frame(wire::MessageKind::close, config_, 2, 0, proof, false);
    if (rank_ == 0) {
      send(peer_, config_, close, {}, cancelled_);
      const auto closed = receive(peer_, config_, {}, cancelled_);
      require(closed.header == close && closed.payload_bytes == 0,
              "V4 SPMD peer proof differs");
    } else {
      const auto incoming = receive(peer_, config_, {}, cancelled_);
      require(incoming.header == close && incoming.payload_bytes == 0,
              "V4 SPMD Head proof differs");
      send(peer_, config_, close, {}, cancelled_);
    }
    peer_.close();
    finished_ = true;
  }

 private:
  EndpointConfig config_;
  std::uint32_t rank_{};
  std::atomic_bool cancelled_{false};
  ClusterPeer peer_;
  ncclComm_t comm_{};
  bool finished_{};
};

bool spmd_all_reduce_fp32(void* opaque, const void* input, void* output,
                          std::size_t count, void* stream) noexcept {
  return opaque && static_cast<SpmdCollective*>(opaque)->all_reduce_fp32(
                       input, output, count, stream);
}
bool spmd_all_reduce_bf16(void* opaque, const void* input, void* output,
                          std::size_t count, void* stream) noexcept {
  return opaque && static_cast<SpmdCollective*>(opaque)->all_reduce_bf16(
                       input, output, count, stream);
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
          return node.kernel_id == "deepseek_v4.ffn_combine_tp2.v1";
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
      const native::TpShardLaunch launch{
          input.descriptor, &domain, expected_ids, route_count,
          input.inputs[0], input.inputs[1], input.inputs[2],
          input.outputs[0], input.workspace, expert_workspace_bytes,
          input.stream,
          expected_ids ? nullptr : reinterpret_cast<void*>(device_status_.value)};
      require(native::launch_tp_shard(instance_.get(), launch) ==
                  mirage::KernelStatusV1::success,
              "V4 SPMD packed TP shard failed");
      require(defer_ffn_reduce_ || collective_->all_reduce_fp32(
                  input.outputs[0], input.outputs[0],
                  partial_bytes / sizeof(float), input.stream),
              "V4 SPMD Expert all-reduce failed");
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
    if (slot != 0 || !pending_) return;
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
  const bool service_mode = std::string_view(argc > 2 ? argv[2] : "") ==
                                "--serve-stdio" &&
                            (argc == 3 ||
                             (argc == 10 &&
                              std::string_view(argv[3]) == "--cluster"));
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
          "usage: layer0_ffn_model_runtime ACTIVATION --serve-stdio [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --generate ACTIVATION TOKEN_ID TOKENS [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --prefill-scalar ACTIVATION TOKEN_ID TOKENS [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --token-smoke ACTIVATION TOKEN_ID [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --smoke ACTIVATION HIDDEN_BF16 TOKEN_ID [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION] | --spmd-ffn-oracle ACTIVATION FFN_ORACLE --cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION | ACTIVATION LAYER_OR_FFN_ORACLE [FFN_ORACLE [--cluster LOCAL_IP PEER_IP PORT KEY DEPLOYMENT CONNECTION]]");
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
              (clustered && (generate || scalar_prefill || spmd_oracle)),
          "V4 SPMD requires bounded generation/prefill/Oracle");
#ifndef MIRAGE_V4_USE_NCCL
  require(spmd_rank < 0, "V4 SPMD runtime was built without NCCL");
#endif
  std::size_t sequence_steps{};
  if (full_layer && !smoke && !service_mode)
    while (sequence_steps < 128 && fs::is_directory(
        oracle / ("position-" + std::to_string(sequence_steps))))
      ++sequence_steps;
  const bool sequence = sequence_steps != 0;
  std::vector<ExpectedStep> expected;
  for (std::size_t position = 0;
       position < (smoke || service_mode ? 0 : sequence ? sequence_steps : 1);
       ++position) {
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

  auto context = std::make_shared<Context>();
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
        *cluster_config, static_cast<std::uint32_t>(spmd_rank));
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
      compressed_kv_trace(4 * 512 * 2), indexer_kv_trace(4 * 128 * 2),
      prefix_layer0_trace(4 * hidden_bytes),
      prefix_layer1_trace(4 * hidden_bytes),
      prefix_layer2_trace(4 * hidden_bytes);
  auto platform = std::make_shared<gpu::CudaExecutionPlatform>(
      gpu::make_cuda_runtime_api(gpu::HostMemoryPolicy::registered));
  mirage::KernelRegistry registry;
  native::ActivationInput activation_value{
      context->value, context, reinterpret_cast<void*>(ffn_input_trace.value),
      reinterpret_cast<void*>(shared_trace.value),
      reinterpret_cast<void*>(ffn_branch_trace.value),
      reinterpret_cast<void*>(ffn_residual_trace.value),
      reinterpret_cast<void*>(ffn_post_trace.value),
      reinterpret_cast<void*>(ffn_comb_trace.value),
      reinterpret_cast<void*>(attention_output_trace.value),
      reinterpret_cast<void*>(sparse_output_trace.value),
      reinterpret_cast<void*>(sparse_q_trace.value),
      reinterpret_cast<void*>(sparse_kv_trace.value),
      reinterpret_cast<void*>(sparse_indices_trace.value),
      reinterpret_cast<void*>(compressor_kv_tail_trace.value),
      reinterpret_cast<void*>(compressor_score_tail_trace.value),
      reinterpret_cast<void*>(indexer_kv_tail_trace.value),
      reinterpret_cast<void*>(indexer_score_tail_trace.value),
      reinterpret_cast<void*>(compressed_kv_trace.value),
      reinterpret_cast<void*>(indexer_kv_trace.value)};
  activation_value.prefix_layer_output_traces[0] =
      reinterpret_cast<void*>(prefix_layer0_trace.value);
  activation_value.prefix_layer_output_traces[1] =
      reinterpret_cast<void*>(prefix_layer1_trace.value);
  activation_value.prefix_layer_output_traces[2] =
      reinterpret_cast<void*>(prefix_layer2_trace.value);
  if (fused_owner) {
    activation_value.fused_owner_layers = fused_owner->layers.data();
    activation_value.fused_owner_layer_count = fused_owner->layers.size();
    activation_value.fused_owner = fused_owner->owner;
  }
  if (packed_tp) {
    activation_value.packed_tp_layers = packed_tp->layers.data();
    activation_value.packed_tp_layer_count = packed_tp->layers.size();
  }
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd_collective) {
    activation_value.tensor_parallel_opaque = spmd_collective.get();
    activation_value.all_reduce_fp32 = spmd_all_reduce_fp32;
    activation_value.all_reduce_bf16 = spmd_all_reduce_bf16;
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
  auto runtime = model::activate_model_package(
      activation, registry, platform, &factory);
  require(pool != nullptr, "V4 FFN Expert pool was not activated");
#ifdef MIRAGE_V4_USE_NCCL
  if (spmd_oracle && spmd && spmd->defers_ffn_reduce()) {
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
      for (std::size_t pass = 0; pass < elapsed.size(); ++pass) {
        if ((generate || scalar_prefill) && pass % iterations == 0) {
          if (pass) session.reset();
          token = seed_token;
          if (pass == iterations) nvtxRangePushA("mirage-v4-warm");
        } else if (pass && !(generate || scalar_prefill)) {
          session.reset();
        }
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
        const auto started = std::chrono::steady_clock::now();
        const bool state_only = scalar_prefill &&
            pass % iterations + 1 != iterations;
        if (state_only) session.run_state_only(1);
        else session.run(1);
        require(cuCtxSynchronize() == CUDA_SUCCESS,
                "V4 smoke synchronization failed");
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
        if (generate) {
          generated[pass / iterations].push_back(greedy_token);
          token = greedy_token;
        } else if (scalar_prefill && !state_only) {
          generated[pass / iterations].push_back(greedy_token);
        }
      }
      require(!(generate || scalar_prefill) || generated[0] == generated[1],
              "V4 repeated generation/prefill changed");
      if (generate || scalar_prefill) nvtxRangePop();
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
    std::cout << '\n';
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
    for (int pass = 0; pass < 2; ++pass) {
      if (pass) session.reset();
      for (std::size_t position = 0; position < expected.size(); ++position) {
        try {
        const auto hidden_port = session.input(0);
        const auto token_port = session.input(1);
        const auto& step = expected[position];
        require(hidden_port.device && hidden_port.bytes == step.hidden.size() &&
                    token_port.device && token_port.bytes == step.token.size(),
                "V4 FFN input descriptors differ");
        require(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(hidden_port.device),
                             step.hidden.data(), step.hidden.size()) == CUDA_SUCCESS &&
                    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(token_port.device),
                                 step.token.data(), step.token.size()) == CUDA_SUCCESS,
                "V4 FFN input upload failed");
        session.run(1);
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
                snapshot.successful_steps == 2 * expected.size() &&
                snapshot.failed_steps == 0,
            "V4 SPMD FFN Oracle runtime counters differ");
    runtime->shutdown();
    std::cout << "V4 SPMD packed TP " << (full_layer ? "layer" : "FFN")
              << ": zero-I/O sequential numeric gate passed\n";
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
      : "V4 ModelRuntime FFN: cold fault + warm hit, three outputs bit-exact\n");
  return 0;
} catch (const std::exception& error) {
  std::cerr << "V4 ModelRuntime FFN gate failed: " << error.what() << '\n';
  return 1;
}

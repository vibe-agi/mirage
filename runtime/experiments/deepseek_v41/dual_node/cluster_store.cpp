#include "cluster_store.hpp"

#include "owner_executor.hpp"
#include "route_wire.hpp"
#include "../../../modules/expert_transport/peer_connection.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "expert_binding.hpp"
#include "package_runtime_adapter.hpp"
#include "sha256.hpp"
#include "strict_json.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace mirage::experiments::deepseek_v41::dual_node {
namespace {
namespace m = model_runtime_candidate;
namespace native = backends::deepseek_v41_ffn;
namespace t = expert_transport;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;

constexpr std::size_t layer_count = 40;
constexpr std::uint32_t expert_count = 384;
constexpr std::uint32_t experts_per_owner = expert_count / 2;
constexpr std::size_t weight_row_bytes = routes_per_token * sizeof(float);
constexpr std::size_t hidden_capacity_bytes = maximum_tokens * hidden_bytes;
constexpr std::size_t weights_capacity_bytes =
    maximum_tokens * weight_row_bytes;
constexpr std::size_t partial_capacity_bytes = maximum_tokens * partial_bytes;
constexpr std::size_t weights_offset = hidden_capacity_bytes;
constexpr std::size_t local_partial_offset =
    weights_offset + weights_capacity_bytes;
constexpr std::size_t remote_partial_offset =
    local_partial_offset + partial_capacity_bytes;
constexpr std::size_t staging_bytes =
    remote_partial_offset + partial_capacity_bytes;
constexpr std::size_t idle_slot = std::numeric_limits<std::size_t>::max();
constexpr char model_id[] = "deepseek-ai/DeepSeek-V4.1-Flash";
constexpr char revision[] = "dba1be0a40aa45a94ad051997016db3960a90277";
constexpr char nvfp4_model_id[] = "nvidia/DeepSeek-V4.1-Flash-NVFP4";
constexpr char nvfp4_revision[] =
    "3431dde3247c13b5957f682b1e3c6fcae2566079";
constexpr char deployment_kind[] = "deepseek-v41-dual-node-v1";
constexpr char kernel_id[] = "deepseek_v41.fp4_routed_expert.v1";
constexpr char target_sm[] = "sm_121";
constexpr char quantization_id[] = "fp4-e2m1-ue8m0-group32-v1";
constexpr std::size_t workspace_bytes_per_token = 52'480;

constexpr TensorViewDescriptor expert_views[]{
    {"w1_weight_fp4", 0, 5'898'240, ScalarType::nvfp4_packed, 2,
     {2'304, 5'120, 0, 0}, {5'120, 1, 0, 0}},
    {"w1_scale_e8m0", 5'898'240, 368'640, ScalarType::uint8, 2,
     {2'304, 160, 0, 0}, {160, 1, 0, 0}},
    {"w2_weight_fp4", 6'266'880, 5'898'240, ScalarType::nvfp4_packed, 2,
     {5'120, 2'304, 0, 0}, {2'304, 1, 0, 0}},
    {"w2_scale_e8m0", 12'165'120, 368'640, ScalarType::uint8, 2,
     {5'120, 72, 0, 0}, {72, 1, 0, 0}},
    {"w3_weight_fp4", 12'533'760, 5'898'240, ScalarType::nvfp4_packed, 2,
     {2'304, 5'120, 0, 0}, {5'120, 1, 0, 0}},
    {"w3_scale_e8m0", 18'432'000, 368'640, ScalarType::uint8, 2,
     {2'304, 160, 0, 0}, {160, 1, 0, 0}},
};

void require(const bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}

void cuda(const CUresult status, const char* operation) {
  if (status != CUDA_SUCCESS) {
    throw RuntimeError(RuntimeErrorCode::kernel_launch_failure, operation);
  }
}

std::uint64_t elapsed(const Clock::time_point begin) noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin)
          .count());
}

t::Digest hash(const std::span<const std::byte> bytes) {
  detail::Sha256 state;
  state.update(bytes.data(), bytes.size());
  return state.finish();
}

t::Digest hash(const std::string& bytes) {
  return hash(std::as_bytes(std::span(bytes)));
}

std::string hex(const std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result(bytes.size() * 2, '0');
  for (std::size_t index = 0; index < bytes.size(); ++index) {
    const auto value = std::to_integer<unsigned>(bytes[index]);
    result[index * 2] = digits[value >> 4];
    result[index * 2 + 1] = digits[value & 15];
  }
  return result;
}

void exact_fields(const Json& value,
                  const std::initializer_list<const char*> names) {
  require(value.is_object() && value.size() == names.size(),
          "DeepSeek deployment fields differ");
  for (const auto* name : names) {
    require(value.contains(name), "DeepSeek deployment field is absent");
  }
}

std::uint64_t integer(const Json& value, const std::uint64_t low,
                      const std::uint64_t high) {
  require(value.is_number_integer() && value >= low && value <= high,
          "DeepSeek deployment integer differs");
  return value.get<std::uint64_t>();
}

bool lowercase_hex(const std::string_view value) noexcept {
  return std::all_of(value.begin(), value.end(), [](const char character) {
    return (character >= '0' && character <= '9') ||
           (character >= 'a' && character <= 'f');
  });
}

struct Domain final {
  std::uint32_t layer{};
  std::uint32_t node{};
};

struct Owner final {
  std::string ip;
  std::string uuid;
  t::Digest activation{};
  std::uint16_t port{};
  std::uint32_t expert_begin{};
  std::uint32_t expert_count{};
};

struct Configuration final {
  t::Digest deployment{};
  t::Digest connection{};
  t::Digest key_sha{};
  std::vector<Owner> owners;
  std::vector<Domain> domains;
  std::uint32_t positions{};
  std::uint32_t sessions{};
  std::uint32_t timeout_ms{};
  bool nvfp4_target{};

  explicit Configuration(const std::filesystem::path& path) {
    const auto raw = t::read_regular_file(path, 1024 * 1024);
    deployment = hash(raw);
    const auto document = detail::parse_strict_json(raw);
    exact_fields(document,
                 {"schema_version", "kind", "model_id", "revision",
                  "connection", "key_sha256", "owners", "domains",
                  "positions", "sessions", "timeout_ms"});
    require(integer(document.at("schema_version"), 1, 1) == 1 &&
                document.at("kind") == deployment_kind,
            "DeepSeek deployment model identity differs");
    const bool legacy_target = document.at("model_id") == model_id &&
                               document.at("revision") == revision;
    const bool nv_target = document.at("model_id") == nvfp4_model_id &&
                           document.at("revision") == nvfp4_revision;
    require(legacy_target || nv_target,
            "DeepSeek deployment model identity differs");
    nvfp4_target = nv_target;
    connection = t::parse_digest(document.at("connection").get<std::string>());
    key_sha = t::parse_digest(document.at("key_sha256").get<std::string>());
    positions = static_cast<std::uint32_t>(
        integer(document.at("positions"), 1, 1'048'576));
    sessions =
        static_cast<std::uint32_t>(integer(document.at("sessions"), 1, 1));
    timeout_ms = static_cast<std::uint32_t>(
        integer(document.at("timeout_ms"), 1'000, 600'000));

    const auto& owner_list = document.at("owners");
    require(owner_list.is_array() && owner_list.size() == 2,
            "DeepSeek deployment requires exactly two Owners");
    for (std::size_t rank = 0; rank < owner_list.size(); ++rank) {
      const auto& item = owner_list[rank];
      exact_fields(item, {"rank", "ip", "port", "activation_sha256",
                          "gpu_uuid_hex", "expert_begin", "expert_count"});
      require(integer(item.at("rank"), 0, 1) == rank,
              "DeepSeek Owner ranks must be ordered 0,1");
      const auto port = integer(item.at("port"), rank == 0 ? 0 : 1024,
                                rank == 0 ? 0 : 65535);
      Owner owner{item.at("ip").get<std::string>(),
                  item.at("gpu_uuid_hex").get<std::string>(),
                  t::parse_digest(
                      item.at("activation_sha256").get<std::string>()),
                  static_cast<std::uint16_t>(port),
                  static_cast<std::uint32_t>(
                      integer(item.at("expert_begin"), rank * 192,
                              rank * 192)),
                  static_cast<std::uint32_t>(
                      integer(item.at("expert_count"), 192, 192))};
      require(!owner.ip.empty() && owner.uuid.size() == 32 &&
                  lowercase_hex(owner.uuid),
              "DeepSeek Owner endpoint or GPU UUID differs");
      if (!owners.empty()) {
        require(owners.front().ip != owner.ip &&
                    owners.front().uuid != owner.uuid,
                "DeepSeek Owners duplicate an endpoint or GPU");
      }
      owners.push_back(std::move(owner));
    }

    const auto& domain_list = document.at("domains");
    require(domain_list.is_array() && domain_list.size() == layer_count,
            "DeepSeek deployment routed-domain count differs");
    for (std::size_t index = 0; index < domain_list.size(); ++index) {
      const auto& item = domain_list[index];
      exact_fields(item, {"layer", "node"});
      Domain domain{
          static_cast<std::uint32_t>(integer(item.at("layer"), 0, 39)),
          static_cast<std::uint32_t>(integer(
              item.at("node"), 0,
              std::numeric_limits<std::uint32_t>::max()))};
      require(domain.layer == index &&
                  std::none_of(domains.begin(), domains.end(),
                               [&](const Domain& prior) {
                                 return prior.node == domain.node;
                               }),
              "DeepSeek deployment domains must be ordered layers 0..39 with unique nodes");
      domains.push_back(domain);
    }
  }

  void validate_plan(const m::PlanSpec& plan) const {
    require(plan.target_sm == target_sm && plan.max_positions == positions &&
                plan.max_sessions == sessions &&
                plan.routed_domains.size() == domains.size(),
            "DeepSeek deployment and Model Plan differ");
    for (std::size_t index = 0; index < domains.size(); ++index) {
      const auto& actual = plan.routed_domains[index];
      const auto& expected = domains[index];
      require(actual.layer_id == expected.layer &&
                  actual.expert_node == expected.node &&
                  actual.expert_pool == 0 && actual.expert_id_start == 0 &&
                  actual.expert_count == expert_count &&
                  actual.top_k == routes_per_token,
              "DeepSeek ordered routed Plan domain differs");
    }
  }

  void admit(const std::size_t rank,
             const std::filesystem::path& activation) const {
    require(rank < owners.size() &&
                hash(t::read_regular_file(activation, 4 * 1024 * 1024)) ==
                    owners[rank].activation,
            "DeepSeek Owner activation SHA differs");
  }

  [[nodiscard]] std::vector<std::uint32_t> layers() const {
    std::vector<std::uint32_t> result;
    result.reserve(domains.size());
    for (const auto domain : domains) result.push_back(domain.layer);
    return result;
  }

  [[nodiscard]] t::Deadline deadline() const {
    return Clock::now() + std::chrono::milliseconds(timeout_ms);
  }

  [[nodiscard]] t::PeerEndpoint endpoint(const bool head) const {
    return {owners[head ? 0 : 1].ip, owners[head ? 1 : 0].ip,
            owners[1].port};
  }

  [[nodiscard]] t::FrameHeader control(const t::MessageKind kind,
                                       const std::uint64_t sequence) const {
    return {kind, deployment, connection, sequence, 0, 0, 1, 0, 0, 0, 0,
            t::RemoteStatus::success};
  }
};

void check_transport(const t::IoStatus status) {
  if (status == t::IoStatus::success) return;
  const auto code = status == t::IoStatus::cancelled
                        ? m::ExpertStoreErrorCode::cancelled
                        : m::ExpertStoreErrorCode::io_failure;
  throw m::ExpertStoreError(
      code, "DeepSeek Owner transport failed; connection quarantined, status=" +
                std::to_string(static_cast<unsigned>(status)));
}

void send(t::PeerConnection& peer, const t::Digest& key,
          const t::FrameHeader& header, const std::span<const std::byte> body,
          const t::Deadline deadline, const std::atomic_bool& cancelled) {
  check_transport(t::send_frame(peer.fd(), key, header, body, wire_limits,
                                deadline, cancelled));
}

t::ReceivedFrame receive(t::PeerConnection& peer, const t::Digest& key,
                         const std::span<std::byte> body,
                         const t::Deadline deadline,
                         const std::atomic_bool& cancelled) {
  auto result = t::receive_frame(peer.fd(), key, body, wire_limits, deadline,
                                 cancelled);
  check_transport(result.status);
  return result;
}

struct Routes final {
  std::array<Route, maximum_routes> values{};
  std::size_t count{};

  [[nodiscard]] std::span<const Route> span() const noexcept {
    return std::span(values).first(count);
  }
};

struct Totals final {
  OwnerMetrics metrics{};
  std::uint64_t requests{};
  std::uint64_t routes{};

  void add(const OwnerMetrics& value, const std::size_t route_count,
           const std::size_t unique, const RouteWireIdentity& identity) {
    require(validate_metrics(value, unique, identity),
            "DeepSeek Owner unique fault/hit metrics differ");
    const auto accumulate = [](std::uint64_t& target,
                               const std::uint64_t delta) {
      require(delta <= std::numeric_limits<std::uint64_t>::max() - target,
              "DeepSeek Owner statistics overflow");
      target += delta;
    };
    accumulate(requests, 1);
    accumulate(routes, route_count);
    accumulate(metrics.filesystem_reads, value.filesystem_reads);
    accumulate(metrics.filesystem_bytes, value.filesystem_bytes);
    accumulate(metrics.hit_experts, value.hit_experts);
    accumulate(metrics.acquire_ns, value.acquire_ns);
    accumulate(metrics.compute_readback_ns, value.compute_readback_ns);
  }

  [[nodiscard]] Json json() const {
    return {{"requests", requests},
            {"routes", routes},
            {"unique_faults", metrics.filesystem_reads},
            {"fault_bytes", metrics.filesystem_bytes},
            {"unique_hits", metrics.hit_experts},
            {"acquire_ns", metrics.acquire_ns},
            {"compute_readback_ns", metrics.compute_readback_ns}};
  }
};

struct CurrentContext final {
  CUcontext expected{};
  explicit CurrentContext(CUcontext context) : expected(context) {
    cuda(cuCtxPushCurrent(context), "DeepSeek cluster context push failed");
  }
  ~CurrentContext() {
    CUcontext actual{};
    if (cuCtxPopCurrent(&actual) != CUDA_SUCCESS || actual != expected) {
      std::terminate();
    }
  }
};

struct StepIdentity final {
  std::size_t slot{};
  std::uint64_t session{};
  std::uint64_t position{};
  std::uint32_t tokens{};
};

bool supported_tokens(const std::size_t tokens) noexcept {
  return tokens == 1 || tokens == 2 || tokens == maximum_tokens;
}

void validate_owner_contract(const ExpertPoolRuntimeContractV1& contract) {
  const bool nv = contract.kernel_id == "deepseek_v41.nvfp4_routed_expert.v1";
  require(contract.target_sm == target_sm && contract.block_alignment == 4'096 &&
              (nv ? nvfp4_owner_quantization_matches(
                             contract.quantization_id) &&
                         contract.block_bytes == nvfp4_identity.block_bytes &&
                         contract.workspace_bytes_per_token ==
                             nvfp4_identity.workspace_bytes_per_token
                  : contract.kernel_id == kernel_id &&
                        contract.quantization_id == quantization_id &&
                        contract.block_bytes == expert_block_bytes &&
                        contract.workspace_bytes_per_token == workspace_bytes_per_token) &&
              contract.workspace_max_tokens == maximum_tokens &&
              contract.supports_routed_launch,
          "DeepSeek Owner Pool contract differs");
}

}  // namespace

struct ClusterStore::Impl final {
  Configuration config;
  t::Digest key;
  std::unique_ptr<OwnerExecutor> owner;
  std::unique_ptr<t::PeerConnection> peer;
  std::vector<std::byte> outgoing;
  std::vector<std::byte> incoming;
  std::array<Routes, 2> routes{};
  std::array<std::size_t, 2> unique{};
  std::array<Totals, 2> totals{};
  RouteWireIdentity wire_identity{legacy_identity};
  std::vector<std::pair<const ResidentNodeDescriptorV1*, std::uint32_t>>
      admitted;
  std::shared_ptr<const void> add_context_owner;
  native::ActivationInput add_activation{};
  void* add_instance{};
  bool native_nvfp4{};
  CUcontext context{};
  CUdeviceptr remote_partial_device{};
  void* staging{};
  std::atomic_size_t pending{idle_slot};
  std::atomic_bool stopped{false};
  std::atomic_flag busy = ATOMIC_FLAG_INIT;
  bool poisoned{};
  bool finished{};
  std::uint64_t next_sequence{2};
  std::size_t cursor{};
  StepIdentity step{};
  std::uint64_t completed_layers{};
  std::uint64_t completed_steps{};
  std::uint64_t dispatch_ns{};
  std::uint64_t send_ns{};
  std::uint64_t receive_ns{};
  std::uint64_t input_readback_ns{};
  std::uint64_t result_completion_ns{};
  ClusterDispatchRecord last{};

  Impl(const std::filesystem::path& deployment,
       const std::filesystem::path& key_path)
      : config(deployment), key(t::private_key(key_path)) {
    require(hash(std::span<const std::byte>(key)) == config.key_sha,
            "DeepSeek Peer key SHA differs");
  }

  void quarantine() noexcept {
    poisoned = true;
    stopped.store(true, std::memory_order_release);
    if (peer) peer->close();
  }

  ~Impl() {
    quarantine();
    if (context == nullptr) return;
    CurrentContext current(context);
    if (cuCtxSynchronize() != CUDA_SUCCESS) std::terminate();
    if (add_instance != nullptr) {
      (native_nvfp4 ? native::nvfp4_routed_plugin() : native::routed_plugin()).destroy(add_instance);
      add_instance = nullptr;
    }
    add_context_owner.reset();
    owner.reset();
    if (remote_partial_device != 0 &&
        cuMemFree(remote_partial_device) != CUDA_SUCCESS) {
      std::terminate();
    }
    if (staging != nullptr && cuMemFreeHost(staging) != CUDA_SUCCESS) {
      std::terminate();
    }
  }

  void initialize(std::unique_ptr<PackageRuntime> pool, const m::PlanSpec& plan,
                  const std::filesystem::path& head_activation) {
    require(pool != nullptr,
            "DeepSeek Head requires the Loader-admitted Expert Pool");
    config.validate_plan(plan);
    config.admit(0, head_activation);
    cuda(cuCtxGetCurrent(&context), "DeepSeek cluster context query failed");
    require(context != nullptr, "DeepSeek cluster current context is absent");

    owner = std::make_unique<OwnerExecutor>(std::move(pool), config.layers(), 0);
    validate_owner_contract(owner->contract());
    native_nvfp4 = owner->contract().kernel_id == "deepseek_v41.nvfp4_routed_expert.v1";
    require(config.nvfp4_target == native_nvfp4,
            "DeepSeek deployment and owner target identity differ");
    wire_identity = native_nvfp4 ? nvfp4_identity : legacy_identity;
    require(hex(owner->device_uuid()) == config.owners[0].uuid,
            "DeepSeek Head GPU UUID differs");

    // add_routed_owner_partial shares the Head context but intentionally has
    // its own private Plugin instance; OwnerExecutor remains the Lease owner.
    add_context_owner =
        std::shared_ptr<const void>(owner.get(), [](const void*) noexcept {});
    add_activation.expected_context = context;
    add_activation.context_owner = add_context_owner;
    PackageKernelDescriptor package{};
    if (native_nvfp4) {
      const auto contract = owner->contract();
      package = nvfp4_package_descriptor({contract.block_bytes,
                                          contract.workspace_bytes_per_token,
                                          contract.block_alignment, contract.workspace_max_tokens,
                                          {0, 6'635'528, 13'271'056},
                                          {5'898'240, 5'898'240, 5'898'240},
                                          {737'280, 737'280, 737'280}});
    } else {
      package = {kernel_id, target_sm, quantization_id,
                 static_cast<std::size_t>(expert_block_bytes), workspace_bytes_per_token,
                 expert_views, std::size(expert_views), 4'096, maximum_tokens};
    }
    const char* reason{};
    add_instance =
        (native_nvfp4 ? native::nvfp4_routed_plugin() : native::routed_plugin())
            .create(&add_activation, &package, &reason);
    require(add_instance != nullptr,
            reason == nullptr ? "DeepSeek Head add Plugin activation failed"
                              : reason);

    cuda(cuMemAlloc(&remote_partial_device, partial_capacity_bytes),
         "DeepSeek Head remote partial allocation failed");
    cuda(cuMemHostAlloc(&staging, staging_bytes, 0),
         "DeepSeek Head staging allocation failed");
    outgoing.resize(maximum_payload + identity_bytes);
    incoming.resize(maximum_payload + identity_bytes);
    admitted.reserve(config.domains.size());

    const auto deadline = config.deadline();
    peer = std::make_unique<t::PeerConnection>(false, config.endpoint(true),
                                               deadline, stopped);
    const auto hello = config.control(t::MessageKind::hello, 1);
    require(encode_identity(wire_identity, outgoing) == identity_bytes,
            "DeepSeek route identity encoding failed");
    send(*peer, key, hello, std::span(outgoing).first(identity_bytes), deadline,
         stopped);
    const auto ready = receive(*peer, key, incoming, deadline, stopped);
    require(ready.status == t::IoStatus::success &&
                ready.header == config.control(t::MessageKind::ready, 1) &&
                ready.payload_bytes == identity_bytes,
            "DeepSeek Worker ready identity differs");
    RouteWireIdentity remote_identity{};
    require(ready.payload_bytes == identity_bytes &&
                decode_identity(std::span(incoming).first(ready.payload_bytes),
                                remote_identity) &&
                remote_identity == wire_identity,
            "DeepSeek Worker route target geometry differs");
  }

  void check_dispatchable(const std::atomic_bool& cancelled) const {
    require(!poisoned && !finished,
            "DeepSeek cluster is not dispatchable after failure or finish");
    if (stopped.load(std::memory_order_acquire)) {
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::shutting_down,
                                "DeepSeek cluster has shut down");
    }
    if (cancelled.load(std::memory_order_acquire)) {
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,
                                "DeepSeek cluster dispatch was cancelled");
    }
  }

  void dispatch(const std::size_t slot, const m::RoutedDispatch& input,
                const std::atomic_bool& cancelled) {
    require(!busy.test_and_set(std::memory_order_acquire),
            "Concurrent DeepSeek cluster dispatch rejected");
    struct BusyGuard final {
      std::atomic_flag& value;
      ~BusyGuard() { value.clear(std::memory_order_release); }
    } busy_guard{busy};
    require(pending.load(std::memory_order_acquire) == idle_slot,
            "Previous DeepSeek cluster layer has not retired");

    const auto dispatch_begin = Clock::now();
    try {
      check_dispatchable(cancelled);
      require(cursor < config.domains.size(),
              "DeepSeek ordered-domain cursor is invalid");
      const auto& launch = input.launch;
      const auto tokens = launch.tokens;
      require(slot < config.sessions && input.domain != nullptr &&
                  launch.descriptor != nullptr && supported_tokens(tokens) &&
                  launch.position < config.positions &&
                  tokens <= config.positions - launch.position &&
                  input.route_ids.size() == tokens * routes_per_token &&
                  launch.inputs != nullptr && launch.outputs != nullptr &&
                  launch.stream != nullptr,
              "DeepSeek cluster dispatch shape differs");
      const auto& expected_domain = config.domains[cursor];
      require(input.domain->layer_id == expected_domain.layer &&
                  input.domain->expert_id_start == 0 &&
                  input.domain->expert_count == expert_count &&
                  input.domain->top_k == routes_per_token &&
                  std::any_of(
                      admitted.begin(), admitted.end(), [&](const auto& value) {
                        return value.first == launch.descriptor &&
                               value.second == expected_domain.layer;
                      }),
              "DeepSeek cluster routed node/domain is not the ordered admission");
      require(launch.inputs[0] != nullptr && launch.inputs[1] != nullptr &&
                  launch.inputs[2] != nullptr && launch.outputs[0] != nullptr,
              "DeepSeek cluster routed operand is absent");

      const StepIdentity actual_step{slot, launch.session_id, launch.position,
                                     static_cast<std::uint32_t>(tokens)};
      if (cursor == 0) {
        step = actual_step;
      } else {
        require(step.slot == actual_step.slot &&
                    step.session == actual_step.session &&
                    step.position == actual_step.position &&
                    step.tokens == actual_step.tokens,
                "DeepSeek layer changed session/position/tokens mid-step");
      }

      for (auto& owner_routes : routes) owner_routes.count = 0;
      unique = {};
      std::array<bool, expert_count> seen{};
      std::size_t all_unique{};
      for (std::size_t ordinal = 0; ordinal < input.route_ids.size();
           ++ordinal) {
        const auto expert = input.route_ids[ordinal];
        require(expert < expert_count,
                "DeepSeek Router emitted an Expert outside [0,384)");
        const auto row_begin =
            ordinal - ordinal % static_cast<std::size_t>(routes_per_token);
        for (std::size_t prior = row_begin; prior < ordinal; ++prior) {
          require(input.route_ids[prior] != expert,
                  "DeepSeek Router repeated an Expert within one token");
        }
        const auto owner_index = expert < experts_per_owner ? 0U : 1U;
        auto& owner_routes = routes[owner_index];
        owner_routes.values[owner_routes.count++] = {
            static_cast<std::uint32_t>(ordinal), expert, 0};
        if (!seen[expert]) {
          seen[expert] = true;
          ++all_unique;
          ++unique[owner_index];
          require(std::count(input.demand.begin(), input.demand.end(),
                             ExpertKey{expected_domain.layer, expert}) == 1,
                  "DeepSeek stable-unique Demand differs from routes");
        }
      }
      require(all_unique == input.demand.size(),
              "DeepSeek stable-unique Demand contains an extra Expert");

      CurrentContext current(context);
      const auto stream = static_cast<CUstream>(launch.stream);
      auto* const host = static_cast<std::byte*>(staging);
      const auto hidden =
          std::span(host, static_cast<std::size_t>(tokens) * hidden_bytes);
      const auto weights = std::span(
          host + weights_offset,
          static_cast<std::size_t>(tokens) * weight_row_bytes);
      const auto local_partial = std::span(
          host + local_partial_offset,
          static_cast<std::size_t>(tokens) * partial_bytes);
      const auto remote_partial = std::span(
          host + remote_partial_offset,
          static_cast<std::size_t>(tokens) * partial_bytes);
      const auto deadline = config.deadline();
      auto started = Clock::now();
      cuda(cuMemcpyDtoHAsync(
               hidden.data(), reinterpret_cast<CUdeviceptr>(launch.inputs[0]),
               hidden.size(), stream),
           "DeepSeek Head hidden readback failed");
      cuda(cuMemcpyDtoHAsync(
               weights.data(), reinterpret_cast<CUdeviceptr>(launch.inputs[2]),
               weights.size(), stream),
           "DeepSeek Head route-weight readback failed");
      cuda(cuStreamSynchronize(stream),
           "DeepSeek Head upstream completion failed");
      const auto readback_ns = elapsed(started);
      input_readback_ns += readback_ns;

      for (auto& owner_routes : routes) {
        for (std::size_t index = 0; index < owner_routes.count; ++index) {
          auto& route = owner_routes.values[index];
          std::memcpy(&route.weight_bits,
                      weights.data() +
                          static_cast<std::size_t>(route.ordinal) *
                              sizeof(route.weight_bits),
                      sizeof(route.weight_bits));
        }
      }

      require(next_sequence < std::numeric_limits<std::uint64_t>::max(),
              "DeepSeek Owner sequence is exhausted");
      pending.store(slot, std::memory_order_release);
      const t::FrameHeader request{
          t::MessageKind::execute,
          config.deployment,
          config.connection,
          next_sequence,
          launch.session_id,
          launch.position,
          1,
          expected_domain.node,
          expected_domain.layer,
          static_cast<std::uint32_t>(tokens),
          static_cast<std::uint32_t>(routes[1].count),
          t::RemoteStatus::success,
      };
      const auto request_bytes = encode_request(
          routes[1].span(), static_cast<std::uint32_t>(tokens), hidden,
          outgoing);
      require(request_bytes != 0,
              "DeepSeek remote request encoding failed");
      started = Clock::now();
      send(*peer, key, request, std::span(outgoing).first(request_bytes),
           deadline, cancelled);
      const auto request_ns = elapsed(started);
      send_ns += request_ns;

      const auto local_metrics = owner->execute(
          expected_domain.layer, static_cast<std::uint32_t>(tokens), 0,
          routes[0].span(), hidden, local_partial, cancelled);

      started = Clock::now();
      const auto received =
          receive(*peer, key, incoming, deadline, cancelled);
      const auto wait_ns = elapsed(started);
      receive_ns += wait_ns;
      require(response_matches(request, received, t::MessageKind::result),
              "DeepSeek Worker result identity differs");
      ResultView result{};
      require(decode_result(std::span(incoming).first(received.payload_bytes),
                            static_cast<std::uint32_t>(tokens),
                            routes[1].span(), result, wire_identity),
              "DeepSeek Worker result body differs");
      std::memcpy(remote_partial.data(), result.partial.data(),
                  remote_partial.size());

      check_dispatchable(cancelled);
      if (Clock::now() >= deadline) {
        throw m::ExpertStoreError(
            m::ExpertStoreErrorCode::io_failure,
            "DeepSeek cluster deadline expired before owner add");
      }
      started = Clock::now();
      cuda(cuMemcpyHtoDAsync(
               reinterpret_cast<CUdeviceptr>(launch.outputs[0]),
               local_partial.data(), local_partial.size(), stream),
           "DeepSeek Head owner0 partial upload failed");
      cuda(cuMemcpyHtoDAsync(remote_partial_device, remote_partial.data(),
                             remote_partial.size(), stream),
           "DeepSeek Head owner1 partial upload failed");
      const auto add_status = native_nvfp4
          ? native::add_nvfp4_owner_partial(
          {reinterpret_cast<const void*>(remote_partial_device), launch.outputs[0], tokens, launch.stream})
          : native::add_routed_owner_partial(
          add_instance,
          {reinterpret_cast<const void*>(remote_partial_device),
           launch.outputs[0], tokens, launch.stream});
      if (add_status != KernelStatusV1::success) {
        throw RuntimeError(RuntimeErrorCode::kernel_launch_failure,
                           "DeepSeek exact owner partial add failed");
      }
      cuda(cuStreamSynchronize(stream),
           "DeepSeek exact owner partial add completion failed");
      check_dispatchable(cancelled);
      if (Clock::now() >= deadline) {
        throw m::ExpertStoreError(
            m::ExpertStoreErrorCode::io_failure,
            "DeepSeek cluster deadline expired during owner add");
      }
      const auto completion_ns = elapsed(started);
      result_completion_ns += completion_ns;

      auto next_totals = totals;
      next_totals[0].add(local_metrics, routes[0].count, unique[0],
                          wire_identity);
      next_totals[1].add(result.metrics, routes[1].count, unique[1],
                          wire_identity);
      totals = next_totals;
      ++completed_layers;
      ++next_sequence;
      ++cursor;
      if (cursor == config.domains.size()) {
        cursor = 0;
        step = {};
        ++completed_steps;
      }
      const auto total_ns = elapsed(dispatch_begin);
      dispatch_ns += total_ns;
      const auto owner_record = [&](const OwnerMetrics& value,
                                    const std::size_t index) {
        return OwnerDispatchMetrics{routes[index].count,
                                    value.filesystem_reads,
                                    value.filesystem_bytes,
                                    value.hit_experts,
                                    value.acquire_ns,
                                    value.compute_readback_ns};
      };
      last = {expected_domain.layer,
              static_cast<std::uint32_t>(tokens),
              {owner_record(local_metrics, 0), owner_record(result.metrics, 1)},
              readback_ns,
              request_ns,
              wait_ns,
              completion_ns,
              total_ns};
      // ModelRuntime still records/completes this stream before release(slot).
    } catch (...) {
      quarantine();
      throw;
    }
  }
};

ClusterStore::ClusterStore(std::unique_ptr<PackageRuntime> pool,
                           const m::PlanSpec& plan,
                           const std::filesystem::path& head_activation,
                           const std::filesystem::path& deployment,
                           const std::filesystem::path& key)
    : impl_(std::make_unique<Impl>(deployment, key)) {
  impl_->initialize(std::move(pool), plan, head_activation);
}

ClusterStore::~ClusterStore() = default;

m::ExpertStoreContract ClusterStore::contract() const noexcept {
  const auto source = impl_->owner->contract();
  return {source.kernel_id,
          source.target_sm,
          source.quantization_id,
          source.block_alignment,
          source.block_bytes,
          source.workspace_bytes_per_token,
          source.workspace_max_tokens,
          impl_->config.sessions,
          source.supports_routed_launch};
}

void ClusterStore::validate_routed_node(
    const ResidentNodeDescriptorV1& node,
    const RoutedDomainDescriptorV1& domain) const {
  const auto configured = std::find_if(
      impl_->config.domains.begin(), impl_->config.domains.end(),
      [&](const Domain& value) { return value.layer == domain.layer_id; });
  require(configured != impl_->config.domains.end() &&
              domain.expert_id_start == 0 &&
              domain.expert_count == expert_count &&
              domain.top_k == routes_per_token &&
              impl_->completed_layers == 0 &&
              impl_->admitted.size() < impl_->config.domains.size(),
          "DeepSeek cluster routed admission differs");
  require(std::none_of(
              impl_->admitted.begin(), impl_->admitted.end(),
              [&](const auto& prior) {
                return prior.first == &node || prior.second == domain.layer_id;
              }),
          "DeepSeek cluster repeats a routed-node admission");
  try {
    impl_->owner->validate_routed_node(node, domain);
  } catch (const RuntimeError& error) {
    throw m::translate_package_runtime_error(error);
  }
  impl_->admitted.emplace_back(&node, domain.layer_id);
}

void ClusterStore::dispatch_routed(
    const std::size_t slot, const m::RoutedDispatch& request,
    const std::atomic_bool& cancelled) {
  try {
    impl_->dispatch(slot, request, cancelled);
  } catch (const RuntimeError& error) {
    throw m::translate_package_runtime_error(error);
  } catch (const std::system_error& error) {
    if (error.code() == std::errc::operation_canceled) {
      throw m::ExpertStoreError(m::ExpertStoreErrorCode::cancelled,
                                error.what());
    }
    throw;
  }
}

void ClusterStore::release(const std::size_t slot) noexcept {
  auto expected = slot;
  impl_->pending.compare_exchange_strong(expected, idle_slot,
                                         std::memory_order_acq_rel);
}

void ClusterStore::shutdown() noexcept {
  impl_->stopped.store(true, std::memory_order_release);
  if (impl_->owner) impl_->owner->shutdown();
}

void ClusterStore::finish() {
  require(!impl_->busy.test_and_set(std::memory_order_acquire),
          "DeepSeek cluster close requires an idle store");
  struct BusyGuard final {
    std::atomic_flag& value;
    ~BusyGuard() { value.clear(std::memory_order_release); }
  } guard{impl_->busy};
  require(impl_->pending.load(std::memory_order_acquire) == idle_slot &&
              impl_->cursor == 0 && !impl_->poisoned && !impl_->finished &&
              !impl_->stopped.load(std::memory_order_acquire),
          "DeepSeek cluster close requires a retired layer-cycle boundary");
  try {
    require(impl_->next_sequence < std::numeric_limits<std::uint64_t>::max(),
            "DeepSeek close sequence is exhausted");
    const auto deadline = impl_->config.deadline();
    const auto close = impl_->config.control(t::MessageKind::close,
                                             impl_->next_sequence);
    send(*impl_->peer, impl_->key, close, {}, deadline, impl_->stopped);
    const auto acknowledgement = receive(*impl_->peer, impl_->key,
                                         impl_->incoming, deadline,
                                         impl_->stopped);
    require(response_matches(close, acknowledgement, t::MessageKind::close),
            "DeepSeek Worker close identity differs");
    ++impl_->next_sequence;
    impl_->peer->close();
    impl_->finished = true;
  } catch (...) {
    impl_->quarantine();
    throw;
  }
}

std::string ClusterStore::statistics() const {
  require(!impl_->busy.test_and_set(std::memory_order_acquire),
          "DeepSeek cluster statistics require an idle store");
  struct BusyGuard final {
    std::atomic_flag& value;
    ~BusyGuard() { value.clear(std::memory_order_release); }
  } guard{impl_->busy};
  require(impl_->pending.load(std::memory_order_acquire) == idle_slot &&
              impl_->cursor == 0 && !impl_->poisoned,
          "DeepSeek cluster statistics require a completed layer cycle");
  Json owners = Json::array();
  for (const auto& total : impl_->totals) owners.push_back(total.json());
  return Json{{"kind", "deepseek-v41-exact-owner-control-v1"},
              {"owners", std::move(owners)},
              {"completed_layers", impl_->completed_layers},
              {"completed_steps", impl_->completed_steps},
              {"next_sequence", impl_->next_sequence},
              {"transport", "tcp"},
              {"dispatch_ns", impl_->dispatch_ns},
              {"send_ns", impl_->send_ns},
              {"receive_wait_ns", impl_->receive_ns},
              {"input_readback_ns", impl_->input_readback_ns},
              {"partial_upload_add_completion_ns",
               impl_->result_completion_ns},
              {"deployment_sha256", hex(impl_->config.deployment)},
              {"authenticated_close", impl_->finished}}
      .dump();
}

ClusterDispatchRecord ClusterStore::last_dispatch() const noexcept {
  return impl_->last;
}

int run_owner_worker(const std::filesystem::path& activation,
                     const std::filesystem::path& deployment,
                     const std::filesystem::path& key_path) {
  Configuration config(deployment);
  config.admit(1, activation);
  const auto key = t::private_key(key_path);
  require(hash(std::span<const std::byte>(key)) == config.key_sha,
          "DeepSeek Peer key SHA differs");
  OwnerExecutor owner(activation, config.layers(), 1);
  validate_owner_contract(owner.contract());
  const bool native_nvfp4 =
      owner.contract().kernel_id == "deepseek_v41.nvfp4_routed_expert.v1";
  const RouteWireIdentity wire_identity =
      native_nvfp4 ? nvfp4_identity : legacy_identity;
  require(config.nvfp4_target == native_nvfp4,
          "DeepSeek deployment and owner target identity differ");
  require(hex(owner.device_uuid()) == config.owners[1].uuid,
          "DeepSeek Worker GPU UUID differs");

  std::vector<std::byte> incoming(maximum_payload + identity_bytes);
  std::vector<std::byte> outgoing(maximum_payload + identity_bytes);
  std::vector<std::byte> partial(partial_capacity_bytes);
  std::array<Route, maximum_routes> route_storage{};
  std::atomic_bool cancelled{false};
  auto deadline = config.deadline();
  t::PeerConnection peer(true, config.endpoint(false), deadline, cancelled);
  const auto hello = receive(peer, key, incoming, deadline, cancelled);
  require(hello.header == config.control(t::MessageKind::hello, 1) &&
              hello.payload_bytes == identity_bytes,
          "DeepSeek Worker hello identity differs");
  RouteWireIdentity remote_identity{};
  require(decode_identity(std::span(incoming).first(hello.payload_bytes),
                          remote_identity) &&
              remote_identity == wire_identity,
          "DeepSeek Worker route target geometry differs");
  require(encode_identity(wire_identity, outgoing) == identity_bytes,
          "DeepSeek route identity encoding failed");
  send(peer, key, config.control(t::MessageKind::ready, 1),
       std::span(outgoing).first(identity_bytes), deadline, cancelled);

  std::uint64_t next_sequence = 2;
  std::size_t cursor{};
  StepIdentity step{};
  Totals totals{};
  std::uint64_t completed_steps{};
  for (;;) {
    deadline = config.deadline();
    const auto received = receive(peer, key, incoming, deadline, cancelled);
    const auto& header = received.header;
    require(next_sequence < std::numeric_limits<std::uint64_t>::max() &&
                header.sequence == next_sequence,
            "DeepSeek Worker received a stale or exhausted sequence");
    if (header.kind == t::MessageKind::close) {
      require(cursor == 0 &&
                  header == config.control(t::MessageKind::close,
                                           next_sequence) &&
                  received.payload_bytes == 0,
              "DeepSeek Worker close is not at a layer-cycle boundary");
      send(peer, key, header, {}, deadline, cancelled);
      ++next_sequence;
      peer.close();
      break;
    }

    require(cursor < config.domains.size(),
            "DeepSeek Worker ordered-domain cursor is invalid");
    const auto& expected_domain = config.domains[cursor];
    require(header.kind == t::MessageKind::execute &&
                header.deployment == config.deployment &&
                header.connection == config.connection && header.owner == 1 &&
                header.status == t::RemoteStatus::success &&
                supported_tokens(header.tokens) &&
                header.position < config.positions &&
                header.tokens <= config.positions - header.position &&
                header.node == expected_domain.node &&
                header.domain == expected_domain.layer,
            "DeepSeek Worker execute identity/domain differs");
    const StepIdentity actual_step{0, header.session_id, header.position,
                                   header.tokens};
    if (cursor == 0) {
      step = actual_step;
    } else {
      require(step.session == actual_step.session &&
                  step.position == actual_step.position &&
                  step.tokens == actual_step.tokens,
              "DeepSeek Worker step identity changed between layers");
    }

    RequestView request{};
    require(decode_request(std::span(incoming).first(received.payload_bytes),
                           header.tokens, header.route_count, 1, route_storage,
                           request),
            "DeepSeek Worker request shape/ownership differs");
    auto output = std::span(partial).first(
        static_cast<std::size_t>(header.tokens) * partial_bytes);
    const auto metrics =
        owner.execute(header.domain, header.tokens, 1, request.routes,
                      request.hidden, output, cancelled);
    const auto response_bytes = encode_result(
        request.routes, header.tokens, metrics, output, outgoing,
        wire_identity);
    require(response_bytes != 0,
            "DeepSeek Worker result encoding failed");
    auto response = header;
    response.kind = t::MessageKind::result;
    send(peer, key, response, std::span(outgoing).first(response_bytes),
         deadline, cancelled);

    std::array<bool, expert_count> seen{};
    std::size_t unique{};
    for (const auto route : request.routes) {
      if (!seen[route.expert_id]) {
        seen[route.expert_id] = true;
        ++unique;
      }
    }
    auto next_totals = totals;
    next_totals.add(metrics, request.routes.size(), unique, wire_identity);
    totals = next_totals;
    ++next_sequence;
    ++cursor;
    if (cursor == config.domains.size()) {
      cursor = 0;
      step = {};
      ++completed_steps;
    }
  }

  owner.shutdown();
  auto statistics = totals.json();
  statistics["kind"] = "deepseek-v41-owner-worker-v1";
  statistics["completed_steps"] = completed_steps;
  statistics["next_sequence"] = next_sequence;
  statistics["authenticated_close"] = true;
  statistics["transport"] = "tcp";
  statistics["deployment_sha256"] = hex(config.deployment);
  std::cout << statistics.dump() << '\n';
  require(std::cout.good(), "DeepSeek Worker statistics output failed");
  return 0;
}

}  // namespace mirage::experiments::deepseek_v41::dual_node

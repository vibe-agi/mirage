// Host-only lifecycle regression through the actual DeepSeek ClusterStore.
// Framing, HMAC, deployment parsing, route codecs and cursor logic are real.
// Only CUDA, Owner execution, Plugin arithmetic and connection establishment
// are synthetic; this is not Package/CUDA/numerical qualification.
#include "cluster_store.hpp"
#include "owner_executor.hpp"
#include "route_wire.hpp"
#include "../../../modules/expert_transport/peer_connection.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include "sha256.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ct {
namespace d = mirage::experiments::deepseek_v41::dual_node;
namespace m = mirage::model_runtime_candidate;
namespace native = mirage::backends::deepseek_v41_ffn;
namespace t = mirage::expert_transport;
using namespace std::chrono_literals;

void check(const bool condition, const char* reason) {
  if (!condition) throw std::runtime_error(reason);
}

template <class Function>
void rejected(Function&& function, const std::string_view reason) {
  try {
    function();
  } catch (const std::runtime_error& error) {
    check(std::string_view(error.what()).find(reason) != std::string_view::npos,
          "lifecycle rejection reason differs");
    return;
  }
  throw std::runtime_error("expected lifecycle rejection");
}

struct State final {
  int offered_fd{-1};
  int client_fd{-1};
  std::atomic_uint connections{};
  std::atomic_uint fd_calls{};
  std::atomic_uint closes{};
  std::atomic_uint owner_calls{};
  std::atomic_uint add_calls{};
  std::atomic_uint zero_add_calls{};
  std::atomic_uint shutdowns{};
  std::atomic_bool fail_next_stream_sync{};
  std::atomic_uint stream_sync_failures{};
  unsigned allocations{};
  unsigned plugin_instances{};
} state;

void reset_state() {
  check(state.offered_fd < 0 && state.allocations == 0 &&
            state.plugin_instances == 0,
        "prior lifecycle fixture leaked resources");
  state.client_fd = -1;
  state.connections = 0;
  state.fd_calls = 0;
  state.closes = 0;
  state.owner_calls = 0;
  state.add_calls = 0;
  state.zero_add_calls = 0;
  state.shutdowns = 0;
  state.fail_next_stream_sync = false;
  state.stream_sync_failures = 0;
}

std::size_t unique_routes(const std::span<const d::Route> routes) {
  std::array<bool, 384> seen{};
  std::size_t unique{};
  for (const auto route : routes) {
    if (!seen[route.expert_id]) {
      seen[route.expert_id] = true;
      ++unique;
    }
  }
  return unique;
}

}  // namespace ct

CUresult cuCtxGetCurrent(CUcontext* output) {
  *output = &ct::state;
  return CUDA_SUCCESS;
}
CUresult cuCtxPushCurrent(CUcontext context) {
  return context == &ct::state ? CUDA_SUCCESS : 1;
}
CUresult cuCtxPopCurrent(CUcontext* output) {
  *output = &ct::state;
  return CUDA_SUCCESS;
}
CUresult cuCtxSynchronize() { return CUDA_SUCCESS; }
CUresult cuStreamSynchronize(CUstream) {
  if (ct::state.fail_next_stream_sync.exchange(false)) {
    ++ct::state.stream_sync_failures;
    return 1;
  }
  return CUDA_SUCCESS;
}
CUresult cuMemAlloc(CUdeviceptr* output, const std::size_t bytes) {
  auto* allocation = std::malloc(bytes);
  if (allocation == nullptr) return 1;
  *output = reinterpret_cast<CUdeviceptr>(allocation);
  ++ct::state.allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemFree(const CUdeviceptr allocation) {
  std::free(reinterpret_cast<void*>(allocation));
  --ct::state.allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemHostAlloc(void** output, const std::size_t bytes, unsigned) {
  *output = std::malloc(bytes);
  if (*output == nullptr) return 1;
  ++ct::state.allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemFreeHost(void* allocation) {
  std::free(allocation);
  --ct::state.allocations;
  return CUDA_SUCCESS;
}
CUresult cuMemcpyDtoHAsync(void* output, const CUdeviceptr input,
                          const std::size_t bytes, CUstream) {
  std::memcpy(output, reinterpret_cast<const void*>(input), bytes);
  return CUDA_SUCCESS;
}
CUresult cuMemcpyHtoDAsync(const CUdeviceptr output, const void* input,
                          const std::size_t bytes, CUstream) {
  std::memcpy(reinterpret_cast<void*>(output), input, bytes);
  return CUDA_SUCCESS;
}

namespace mirage::experiments::deepseek_v41::dual_node {

class LifecycleOwner final {
 public:
  LifecycleOwner(std::unique_ptr<PackageRuntime> pool,
                 const std::span<const std::uint32_t> layers,
                 const std::uint32_t owner) {
    ct::check(pool != nullptr && owner == 0 && !layers.empty() &&
                  layers.size() <= 40,
              "synthetic Head Owner construction differs");
    static_cast<void>(pool.release());
  }
  LifecycleOwner(const std::filesystem::path&,
                 std::span<const std::uint32_t>, std::uint32_t) {
    throw std::runtime_error("Worker execution is outside this Head fixture");
  }
  ~LifecycleOwner() = default;

  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept {
    return {"deepseek_v41.fp4_routed_expert.v1", "sm_121",
            "fp4-e2m1-ue8m0-group32-v1", 4'096, expert_block_bytes, 52'480,
            maximum_tokens, true};
  }
  [[nodiscard]] std::array<std::byte, 16> device_uuid() const noexcept {
    return {};
  }
  void validate_routed_node(const ResidentNodeDescriptorV1&,
                            const RoutedDomainDescriptorV1&) const {}
  [[nodiscard]] OwnerMetrics execute(
      const std::uint32_t, const std::uint32_t tokens,
      const std::uint32_t owner, const std::span<const Route> routes,
      const std::span<const std::byte> hidden,
      const std::span<std::byte> partial,
      const std::atomic_bool& cancelled) {
    ct::check(owner == 0 && tokens >= 1 &&
                  hidden.size() == static_cast<std::size_t>(tokens) * hidden_bytes &&
                  partial.size() == static_cast<std::size_t>(tokens) * partial_bytes &&
                  !cancelled.load(),
              "synthetic Head Owner shape differs");
    for (const auto route : routes) {
      ct::check(route.expert_id < 192,
                "synthetic Head received a remote Expert");
    }
    std::fill_n(reinterpret_cast<float*>(partial.data()),
                partial.size() / sizeof(float), 1.0F);
    ++ct::state.owner_calls;
    return {0, 0, ct::unique_routes(routes), 0, 0};
  }
  void shutdown() noexcept { ++ct::state.shutdowns; }
};

}  // namespace mirage::experiments::deepseek_v41::dual_node

namespace mirage::expert_transport {

class LifecyclePeer final {
 public:
  LifecyclePeer(bool, const PeerEndpoint&, Deadline,
                const std::atomic_bool&)
      : fd_(std::exchange(ct::state.offered_fd, -1)) {
    ct::check(fd_ >= 0, "fixture socket must be offered exactly once");
    ct::state.client_fd = fd_;
    ++ct::state.connections;
  }
  ~LifecyclePeer() { close(); }
  [[nodiscard]] int fd() const noexcept {
    ++ct::state.fd_calls;
    return fd_;
  }
  void close() noexcept {
    const auto owned = std::exchange(fd_, -1);
    if (owned >= 0) {
      ++ct::state.closes;
      ::close(owned);
    }
  }

 private:
  int fd_{-1};
};

}  // namespace mirage::expert_transport

namespace mirage::backends::deepseek_v41_ffn {
namespace {
void* lifecycle_create(const void* input,
                       const PackageKernelDescriptor* package,
                       const char**) noexcept {
  const auto* activation = static_cast<const ActivationInput*>(input);
  if (activation == nullptr || activation->expected_context != &ct::state ||
      !activation->context_owner || package == nullptr ||
      std::string_view(package->kernel_id) !=
          "deepseek_v41.fp4_routed_expert.v1") {
    return nullptr;
  }
  ++ct::state.plugin_instances;
  return &ct::state;
}
void lifecycle_destroy(void* instance) noexcept {
  if (instance == &ct::state) --ct::state.plugin_instances;
}
}  // namespace

const RoutedExpertKernelPluginV1& lifecycle_routed_plugin() noexcept {
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "lifecycle", nullptr, 0, nullptr,
      &lifecycle_create, &lifecycle_destroy, nullptr, nullptr, {}};
  return plugin;
}

KernelStatusV1 lifecycle_add_routed_owner_partial(
    void* instance, const RoutedOwnerAddLaunch& launch) noexcept {
  if (instance != &ct::state || launch.rank0 == nullptr ||
      launch.rank1 == nullptr || launch.tokens == 0 ||
      launch.tokens > 16 || launch.stream != &ct::state) {
    return KernelStatusV1::invalid_launch;
  }
  const auto count = launch.tokens * 5'120;
  const auto* rank1 = static_cast<const float*>(launch.rank1);
  auto* rank0 = static_cast<float*>(launch.rank0);
  const auto zero = std::all_of(rank1, rank1 + count,
                                [](const float value) { return value == 0; });
  for (std::size_t index = 0; index < count; ++index) {
    rank0[index] += rank1[index];
  }
  ++ct::state.add_calls;
  if (zero) ++ct::state.zero_add_calls;
  return KernelStatusV1::success;
}

}  // namespace mirage::backends::deepseek_v41_ffn

// Headers precede these substitutions. The real Store statements, deployment
// parser, route codec and transport framing remain unchanged.
#define OwnerExecutor LifecycleOwner
#define PeerConnection LifecyclePeer
#define routed_plugin lifecycle_routed_plugin
#define add_routed_owner_partial lifecycle_add_routed_owner_partial
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsubobject-linkage"
#endif
#include "cluster_store.cpp"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#undef add_routed_owner_partial
#undef routed_plugin
#undef PeerConnection
#undef OwnerExecutor

namespace ct {
using Json = nlohmann::json;

Json deployment_document(const std::string& activation,
                         const std::string& key_bytes,
                         const std::uint32_t sessions = 1,
                         const std::size_t domain_count = 40,
                         const bool reorder = false) {
  Json result{
      {"schema_version", 1},
      {"kind", "deepseek-v41-dual-node-v1"},
      {"model_id", "deepseek-ai/DeepSeek-V4.1-Flash"},
      {"revision", "dba1be0a40aa45a94ad051997016db3960a90277"},
      {"connection", std::string(64, '1')},
      {"key_sha256", mirage::detail::sha256_hex(key_bytes)},
      {"owners",
       Json::array({
           {{"rank", 0},
            {"ip", "10.1.0.1"},
            {"port", 0},
            {"activation_sha256", mirage::detail::sha256_hex(activation)},
            {"gpu_uuid_hex", std::string(32, '0')},
            {"expert_begin", 0},
            {"expert_count", 192}},
           {{"rank", 1},
            {"ip", "10.1.0.2"},
            {"port", 12'345},
            {"activation_sha256", mirage::detail::sha256_hex(activation)},
            {"gpu_uuid_hex", std::string(32, '1')},
            {"expert_begin", 192},
            {"expert_count", 192}},
       })},
      {"domains", Json::array()},
      {"positions", 8},
      {"sessions", sessions},
      {"timeout_ms", 3'000},
  };
  for (std::size_t index = 0; index < domain_count; ++index) {
    auto layer = index;
    if (reorder && index < 2) layer = 1 - index;
    result["domains"].push_back({{"layer", layer}, {"node", 100 + index}});
  }
  return result;
}

struct Fixture final {
  std::filesystem::path root;
  int remote{-1};
  t::Digest key{};
  std::atomic_bool cancelled{false};
  std::unique_ptr<d::ClusterStore> store;
  m::PlanSpec plan{};
  std::array<mirage::ResidentNodeDescriptorV1, 40> nodes{};
  std::array<mirage::RoutedDomainDescriptorV1, 40> domains{};
  std::array<std::uint32_t, d::routes_per_token> ids{};
  std::array<mirage::ExpertKey, d::routes_per_token> demand{};
  std::array<std::byte, d::hidden_bytes> hidden{};
  std::array<float, d::routes_per_token> weights{};
  std::array<float, 5'120> output{};
  const void* inputs[3]{hidden.data(), ids.data(), weights.data()};
  void* outputs[1]{output.data()};
  std::array<std::byte, d::maximum_payload> incoming{};
  std::array<std::byte, d::maximum_payload> outgoing{};
  std::uint64_t sequence{2};

  explicit Fixture(const std::uint32_t timeout_ms = 3'000) {
    reset_state();
    auto name = (std::filesystem::temp_directory_path() /
                 "mirage-deepseek-cluster-life.XXXXXX")
                    .string();
    check(::mkdtemp(name.data()) != nullptr, "mkdtemp failed");
    root = std::filesystem::canonical(name);
    std::future<void> ready;
    try {
      const std::string activation = "activation";
      const std::string key_bytes(32, 'Z');
      write("activation", activation);
      write("key", key_bytes);
      key = t::private_key(root / "key");

      auto deployment = deployment_document(activation, key_bytes);
      deployment["timeout_ms"] = timeout_ms;
      plan.target_sm = "sm_121";
      plan.max_positions = 8;
      plan.max_sessions = 1;
      for (std::size_t index = 0; index < domains.size(); ++index) {
        plan.routed_domains.push_back(
            {"deepseek-routed", static_cast<std::uint32_t>(index), 0,
             100 + index, 0, 0, 0, 384, d::routes_per_token,
             "deepseek_v41.fp4_routed_expert.v1",
             "fp4-e2m1-ue8m0-group32-v1", 0});
        nodes[index].input_count = 3;
        nodes[index].output_count = 1;
        domains[index] = {static_cast<std::uint32_t>(index), 0, 384,
                          d::routes_per_token};
      }
      write("deployment", deployment.dump());
      hidden.fill(std::byte{0x5a});
      weights = {0.5F, -0.25F, 0.125F, 1.0F, -2.0F, 4.0F};
      split_routes(0);

      int sockets[2]{};
      check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0,
            "socketpair failed");
      state.offered_fd = sockets[0];
      remote = sockets[1];
      check(t::prepare_socket(sockets[0]) && t::prepare_socket(remote),
            "socket preparation failed");
      ready = std::async(std::launch::async, [&] {
        const auto hello = receive();
        check(hello.header.kind == t::MessageKind::hello &&
                  hello.header.sequence == 1 &&
                  hello.payload_bytes == d::identity_bytes,
              "DeepSeek hello differs");
        d::RouteWireIdentity identity{};
        check(d::decode_identity(
                  std::span(incoming).first(hello.payload_bytes), identity) &&
                  identity == d::legacy_identity,
              "DeepSeek legacy hello target identity differs");
        std::array<std::byte, d::identity_bytes> ready_body{};
        check(d::encode_identity(d::legacy_identity, ready_body) ==
                  d::identity_bytes,
              "DeepSeek legacy ready identity encoding failed");
        auto response = hello.header;
        response.kind = t::MessageKind::ready;
        send(response, ready_body);
      });

      auto pool = std::unique_ptr<mirage::PackageRuntime>(
          reinterpret_cast<mirage::PackageRuntime*>(std::uintptr_t{1}));
      store = std::make_unique<d::ClusterStore>(
          std::move(pool), plan, root / "activation", root / "deployment",
          root / "key");
      ready.get();
      for (std::size_t index = 0; index < domains.size(); ++index) {
        store->validate_routed_node(nodes[index], domains[index]);
      }
    } catch (...) {
      if (remote >= 0) ::shutdown(remote, SHUT_RDWR);
      if (ready.valid()) {
        try {
          ready.get();
        } catch (...) {
        }
      }
      cleanup();
      throw;
    }
  }

  ~Fixture() { cleanup(); }

  void write(const char* name, const std::string& bytes) {
    std::ofstream output_file(root / name,
                              std::ios::binary | std::ios::trunc);
    output_file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output_file.close();
    check(output_file.good() && ::chmod((root / name).c_str(), 0600) == 0,
          "fixture write failed");
  }

  void cleanup() noexcept {
    store.reset();
    if (remote >= 0) ::close(std::exchange(remote, -1));
    if (state.offered_fd >= 0) ::close(std::exchange(state.offered_fd, -1));
    for (const auto* name : {"activation", "key", "deployment"}) {
      ::unlink((root / name).c_str());
    }
    if (!root.empty()) ::rmdir(root.c_str());
  }

  [[nodiscard]] t::Deadline deadline() const {
    return std::chrono::steady_clock::now() + 4s;
  }

  [[nodiscard]] t::ReceivedFrame receive() {
    static const std::atomic_bool active{false};
    const auto result = t::receive_frame(remote, key, incoming, d::wire_limits,
                                         deadline(), active);
    check(result.status == t::IoStatus::success,
          "fixture Peer receive failed");
    return result;
  }

  void send(const t::FrameHeader& header,
            const std::span<const std::byte> body) {
    static const std::atomic_bool active{false};
    check(t::send_frame(remote, key, header, body, d::wire_limits, deadline(),
                        active) == t::IoStatus::success,
          "fixture Peer send failed");
  }

  void split_routes(const std::uint32_t layer, const bool remote_empty = false) {
    ids = remote_empty ? std::array<std::uint32_t, d::routes_per_token>{
                             0, 1, 2, 3, 4, 5}
                       : std::array<std::uint32_t, d::routes_per_token>{
                             0, 192, 1, 193, 2, 194};
    for (std::size_t index = 0; index < demand.size(); ++index) {
      demand[index] = {layer, ids[index]};
    }
  }

  [[nodiscard]] m::RoutedDispatch request(
      const std::size_t layer, const std::uint64_t session = 77,
      const std::uint64_t position = 3, const std::size_t tokens = 1) {
    m::RoutedDispatch result{};
    result.launch.descriptor = &nodes[layer];
    result.launch.inputs = inputs;
    result.launch.outputs = outputs;
    result.launch.tokens = tokens;
    result.launch.session_id = session;
    result.launch.position = position;
    result.launch.stream = &state;
    result.domain = &domains[layer];
    result.route_ids = ids;
    result.demand = demand;
    return result;
  }

  void dispatch(const std::size_t layer, const std::uint64_t session = 77,
                const std::uint64_t position = 3) {
    auto value = request(layer, session, position);
    store->dispatch_routed(0, value, cancelled);
  }

  [[nodiscard]] d::RequestView decode_request(
      const t::ReceivedFrame& received,
      std::array<d::Route, d::maximum_routes>& storage) {
    d::RequestView view{};
    check(d::decode_request(std::span(incoming).first(received.payload_bytes),
                            received.header.tokens,
                            received.header.route_count, 1, storage, view),
          "actual DeepSeek request codec rejected");
    return view;
  }

  void valid_result(const t::ReceivedFrame& received,
                    const d::RequestView& request) {
    std::array<float, 5'120> partial{};
    if (!request.routes.empty()) partial.fill(0.25F);
    const auto unique = unique_routes(request.routes);
    const d::OwnerMetrics metrics{0, 0, unique, 0, 0};
    const auto bytes = d::encode_result(
        request.routes, received.header.tokens, metrics,
        std::as_bytes(std::span(partial)), outgoing);
    check(bytes != 0, "valid DeepSeek result encoding failed");
    auto response = received.header;
    response.kind = t::MessageKind::result;
    send(response, std::span(outgoing).first(bytes));
  }

  void finish() {
    auto close = std::async(std::launch::async, [&] { store->finish(); });
    const auto received = receive();
    check(received.header.kind == t::MessageKind::close &&
              received.header.sequence == sequence &&
              received.payload_bytes == 0,
          "authenticated close identity differs");
    send(received.header, {});
    close.get();
  }
};

std::vector<std::byte> encoded_result(
    Fixture& fixture, const t::FrameHeader& header,
    const std::span<const std::byte> body) {
  struct Pair final {
    int fd[2]{-1, -1};
    ~Pair() {
      for (const auto item : fd) {
        if (item >= 0) ::close(item);
      }
    }
  } pair;
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair.fd) == 0 &&
            t::prepare_socket(pair.fd[0]) && t::prepare_socket(pair.fd[1]),
        "wire-capture socket failed");
  const int capacity =
      2 * static_cast<int>(d::maximum_payload + t::wire_header_bytes);
  check(::setsockopt(pair.fd[0], SOL_SOCKET, SO_SNDBUF, &capacity,
                     sizeof(capacity)) == 0,
        "wire-capture socket capacity failed");
  static const std::atomic_bool active{false};
  check(t::send_frame(pair.fd[0], fixture.key, header, body, d::wire_limits,
                      fixture.deadline(), active) == t::IoStatus::success,
        "real wire encoder failed");
  std::vector<std::byte> wire(t::wire_header_bytes + body.size());
  std::size_t used{};
  while (used < wire.size()) {
    const auto count = ::recv(pair.fd[1], wire.data() + used,
                              wire.size() - used, 0);
    if (count < 0 && errno == EINTR) continue;
    check(count > 0, "wire capture was truncated");
    used += static_cast<std::size_t>(count);
  }
  return wire;
}

void send_wire(Fixture& fixture, const std::span<const std::byte> wire) {
  const auto until = fixture.deadline();
  std::size_t sent{};
  while (sent < wire.size()) {
#if defined(__linux__)
    constexpr int flags = MSG_NOSIGNAL;
#else
    constexpr int flags = 0;
#endif
    const auto count =
        ::send(fixture.remote, wire.data() + sent, wire.size() - sent, flags);
    if (count < 0 && errno == EINTR) continue;
    if (count > 0) {
      sent += static_cast<std::size_t>(count);
      continue;
    }
    check(count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
              std::chrono::steady_clock::now() < until,
          "fault wire send failed");
    std::this_thread::sleep_for(1ms);
  }
}

void invalid_session_capacity_and_domain_list_are_rejected() {
  auto name = (std::filesystem::temp_directory_path() /
               "mirage-deepseek-deployment-life.XXXXXX")
                  .string();
  check(::mkdtemp(name.data()) != nullptr, "deployment mkdtemp failed");
  const auto root = std::filesystem::canonical(name);
  const auto path = root / "deployment";
  const std::string activation = "activation";
  const std::string key_bytes(32, 'Z');
  const auto write = [&](const Json& document) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    const auto bytes = document.dump();
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.close();
    check(output.good() && ::chmod(path.c_str(), 0600) == 0,
          "deployment fixture write failed");
  };
  try {
    write(deployment_document(activation, key_bytes, 2));
    rejected([&] { static_cast<void>(d::Configuration(path)); },
             "deployment integer differs");
    write(deployment_document(activation, key_bytes, 1, 39));
    rejected([&] { static_cast<void>(d::Configuration(path)); },
             "routed-domain count differs");
    write(deployment_document(activation, key_bytes, 1, 40, true));
    rejected([&] { static_cast<void>(d::Configuration(path)); },
             "ordered layers 0..39");
  } catch (...) {
    ::unlink(path.c_str());
    ::rmdir(root.c_str());
    throw;
  }
  ::unlink(path.c_str());
  ::rmdir(root.c_str());
}

void ordered_domains_include_authenticated_r0_and_exact_add() {
  Fixture fixture;
  for (std::size_t layer = 0; layer < fixture.domains.size(); ++layer) {
    const bool remote_empty = layer == 17;
    fixture.split_routes(static_cast<std::uint32_t>(layer), remote_empty);
    std::fill(fixture.output.begin(), fixture.output.end(), -7.0F);
    auto run = std::async(std::launch::async,
                          [&] { fixture.dispatch(layer); });
    const auto received = fixture.receive();
    check(received.header.kind == t::MessageKind::execute &&
              received.header.sequence == fixture.sequence++ &&
              received.header.session_id == 77 &&
              received.header.position == 3 && received.header.tokens == 1 &&
              received.header.domain == layer &&
              received.header.node == 100 + layer &&
              received.header.route_count == (remote_empty ? 0 : 3),
          "ordered execute identity/sequence differs");
    std::array<d::Route, d::maximum_routes> storage{};
    const auto request = fixture.decode_request(received, storage);
    check(request.routes.size() == received.header.route_count &&
              request.hidden.size() == d::hidden_bytes &&
              request.hidden.front() == std::byte{0x5a},
          "execute body lost R=0 or hidden input");
    for (const auto route : request.routes) {
      check(route.expert_id >= 192 &&
                route.weight_bits ==
                    std::bit_cast<std::uint32_t>(fixture.weights[route.ordinal]),
            "execute changed owner or exact route-weight bits");
    }
    fixture.valid_result(received, request);
    run.get();
    check(std::all_of(fixture.output.begin(), fixture.output.end(),
                      [&](const float value) {
                        return value == (remote_empty ? 1.0F : 1.25F);
                      }),
          "synthetic one-add did not consume both complete FP32 partials");
    check(state.add_calls == layer + 1 &&
              state.zero_add_calls == (layer >= 17 ? 1U : 0U),
          "R=0 bypassed or duplicated the exact owner partial add");
    // Per-dispatch diagnostic record: both owners' reported metrics for this
    // layer (owner 1 as decoded from the Worker result) and Head wall times.
    const auto last = fixture.store->last_dispatch();
    check(last.layer == layer && last.tokens == 1 &&
              last.owners[0].routes == (remote_empty ? 6U : 3U) &&
              last.owners[1].routes == (remote_empty ? 0U : 3U) &&
              last.owners[0].unique_hits == last.owners[0].routes &&
              last.owners[1].unique_hits == last.owners[1].routes &&
              last.owners[0].unique_faults == 0 &&
              last.owners[1].unique_faults == 0 &&
              last.owners[1].fault_bytes == 0 && last.dispatch_ns > 0 &&
              last.dispatch_ns >= last.input_readback_ns + last.send_ns +
                                      last.receive_wait_ns +
                                      last.partial_upload_add_completion_ns,
          "per-dispatch cluster record differs");
    fixture.store->release(0);
    if (layer == 0) {
      rejected([&] { fixture.store->finish(); }, "layer-cycle boundary");
    }
  }
  const auto statistics = Json::parse(fixture.store->statistics());
  check(statistics.at("completed_layers") == 40 &&
            statistics.at("completed_steps") == 1 &&
            statistics.at("owners")[0].at("requests") == 40 &&
            statistics.at("owners")[1].at("requests") == 40 &&
            statistics.at("owners")[1].at("routes") == 117 &&
            statistics.at("next_sequence") == 42,
        "completed cycle omitted ordered or R=0 owner requests");
  fixture.finish();
  check(Json::parse(fixture.store->statistics()).at("authenticated_close") ==
            true &&
            state.owner_calls == 40 && state.add_calls == 40 &&
            state.zero_add_calls == 1 && state.connections == 1 &&
            state.closes == 1,
        "normal cycle close/add lifecycle differs");
}

void cursor_zero_locks_session_position_and_tokens() {
  for (const unsigned field : {0U, 1U, 2U}) {
    Fixture fixture;
    fixture.split_routes(0);
    auto first = std::async(std::launch::async, [&] { fixture.dispatch(0); });
    const auto received = fixture.receive();
    std::array<d::Route, d::maximum_routes> storage{};
    const auto request = fixture.decode_request(received, storage);
    fixture.valid_result(received, request);
    first.get();
    fixture.store->release(0);
    fixture.split_routes(1);
    const auto fd_calls = state.fd_calls.load();
    if (field == 0) {
      rejected([&] { fixture.dispatch(1, 78, 3); },
               "session/position/tokens mid-step");
    } else if (field == 1) {
      rejected([&] { fixture.dispatch(1, 77, 4); },
               "session/position/tokens mid-step");
    } else {
      // T=2 is otherwise a supported shape: 12 ordered routes, 12 unique
      // demands and position+tokens within the deployment bound. It must be
      // rejected specifically because cursor0 locked T=1 for this step.
      std::array<std::uint32_t, 2 * d::routes_per_token> ids{
          0, 192, 1, 193, 2, 194, 3, 195, 4, 196, 5, 197};
      std::array<mirage::ExpertKey, 2 * d::routes_per_token> demand{};
      for (std::size_t index = 0; index < demand.size(); ++index) {
        demand[index] = {1, ids[index]};
      }
      auto changed = fixture.request(1, 77, 3, 2);
      changed.route_ids = ids;
      changed.demand = demand;
      rejected(
          [&] { fixture.store->dispatch_routed(0, changed, fixture.cancelled); },
          "session/position/tokens mid-step");
    }
    check(state.add_calls == 1 && state.fd_calls == fd_calls &&
              state.closes == 1,
          "identity violation published a partial or reused the FD");
  }
}

void late_add_completion_failure_cannot_commit_the_layer() {
  Fixture fixture;
  fixture.split_routes(0);
  auto run = std::async(std::launch::async, [&] {
    try {
      fixture.dispatch(0);
    } catch (const m::ExpertStoreError& error) {
      check(error.code() == m::ExpertStoreErrorCode::launch_failure &&
                std::string_view(error.what()).find("partial add completion") !=
                    std::string_view::npos,
            "late CUDA completion failure classification differs");
      return;
    }
    throw std::runtime_error("late CUDA completion failure was accepted");
  });
  const auto received = fixture.receive();
  std::array<d::Route, d::maximum_routes> storage{};
  const auto request = fixture.decode_request(received, storage);

  // The upstream synchronization has already completed before execute is
  // visible to the Peer. Fail exactly the next synchronization, after the
  // response has caused both uploads and the one-add to be enqueued.
  state.fail_next_stream_sync.store(true);
  fixture.valid_result(received, request);
  run.get();
  check(state.owner_calls == 1 && state.add_calls == 1 &&
            state.stream_sync_failures == 1 && state.connections == 1 &&
            state.closes == 1,
        "late CUDA failure did not quarantine after exactly one add");

  fixture.store->release(0);
  rejected([&] { static_cast<void>(fixture.store->statistics()); },
           "completed layer cycle");
  rejected([&] { fixture.store->finish(); }, "layer-cycle boundary");
  const auto fd_calls = state.fd_calls.load();
  rejected([&] { fixture.dispatch(0); }, "not dispatchable");
  check(state.connections == 1 && state.closes == 1 &&
            state.fd_calls == fd_calls && state.add_calls == 1 &&
            state.stream_sync_failures == 1,
        "late CUDA failure published success or reused its failed FD");
}

enum class ResultFault {
  remote_error,
  authentication,
  truncated,
  deadline,
  cancellation,
};

void result_fault_is_quarantined(const ResultFault fault) {
  Fixture fixture(fault == ResultFault::deadline ? 1'000 : 3'000);
  fixture.split_routes(0);
  fixture.output.fill(-7.0F);
  auto run = std::async(std::launch::async, [&] {
    try {
      fixture.dispatch(0);
    } catch (const std::runtime_error&) {
      return;
    }
    throw std::runtime_error("faulted dispatch unexpectedly succeeded");
  });
  const auto received = fixture.receive();
  std::array<d::Route, d::maximum_routes> storage{};
  const auto request = fixture.decode_request(received, storage);

  if (fault == ResultFault::cancellation) {
    fixture.cancelled.store(true);
    fixture.store->shutdown();
  } else if (fault != ResultFault::deadline) {
    std::array<float, 5'120> partial{};
    partial.fill(0.25F);
    const d::OwnerMetrics metrics{0, 0, unique_routes(request.routes), 0, 0};
    const auto bytes = d::encode_result(
        request.routes, received.header.tokens, metrics,
        std::as_bytes(std::span(partial)), fixture.outgoing);
    check(bytes != 0, "fault result encoding failed");
    auto header = received.header;
    header.kind = t::MessageKind::result;
    if (fault == ResultFault::remote_error) {
      header.status = t::RemoteStatus::execution_failed;
      fixture.send(header, std::span(fixture.outgoing).first(bytes));
    } else {
      auto wire = encoded_result(
          fixture, header, std::span(fixture.outgoing).first(bytes));
      if (fault == ResultFault::authentication) {
        wire[t::wire_header_bytes - 1] ^= std::byte{1};
        send_wire(fixture, wire);
      } else {
        send_wire(fixture,
                  std::span(wire).first(t::wire_header_bytes + 1));
        check(::shutdown(fixture.remote, SHUT_WR) == 0,
              "truncated result EOF failed");
      }
    }
  }
  run.get();
  check(state.add_calls == 0 &&
            std::all_of(fixture.output.begin(), fixture.output.end(),
                        [](const float value) { return value == -7.0F; }) &&
            state.connections == 1 && state.closes == 1,
        "failed result published a partial or escaped quarantine");
  fixture.store->release(0);
  fixture.cancelled.store(false);
  const auto fd_calls = state.fd_calls.load();
  rejected([&] { fixture.dispatch(0); }, "not dispatchable");
  check(state.connections == 1 && state.closes == 1 &&
            state.fd_calls == fd_calls && state.add_calls == 0,
        "quarantined session reconnected or reused its failed FD");
}

void transport_failures_never_publish_partial_or_reuse_fd() {
  for (const auto fault : {ResultFault::remote_error,
                           ResultFault::authentication,
                           ResultFault::truncated, ResultFault::deadline,
                           ResultFault::cancellation}) {
    result_fault_is_quarantined(fault);
  }
}

}  // namespace ct

int main() {
  try {
    ct::invalid_session_capacity_and_domain_list_are_rejected();
    ct::ordered_domains_include_authenticated_r0_and_exact_add();
    ct::cursor_zero_locks_session_position_and_tokens();
    ct::late_add_completion_failure_cannot_commit_the_layer();
    ct::transport_failures_never_publish_partial_or_reuse_fd();
    std::cout << "DeepSeek ClusterStore host lifecycle PASS; "
                 "actual Package/CUDA/numerical qualification=false\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

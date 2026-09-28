// D3 routed-only hardware experiment. No checkpoint/Oracle is mounted on Worker.
// Physical host + both local UUID receipts are joined independently by Main.
#include "owner_executor.hpp"
#include "route_wire.hpp"
#include "subset_fixture.hpp"
#include "mirage/backends/deepgemm_aot/routed/driver_routed_bundle.hpp"

#include <cuda.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <charconv>
#include <csignal>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <sys/socket.h>

namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace t = mirage::expert_transport;
namespace r = mirage::backends::deepgemm_aot::routed;
using Json = nlohmann::json;
using d::fixture::Fd;
using d::fixture::require;
using Clock = std::chrono::steady_clock;
namespace {
constexpr std::uint32_t layer = 3, node = 55;
constexpr std::size_t rounds = 3;
constexpr std::array<std::uint32_t, 1> layers{layer};
constexpr std::array<std::int32_t, 8> expected_ids{250,82,183,102,248,140,160,211};
constexpr auto route_sha = "5c42a091e4f0f0519f5ccf8db9422c07d284b80a8161255079bcff9ddc3549fc";
constexpr auto output_sha = "3ff5e1ec3458dd858d97928acb241596da7c4bbeba219a7372d3eeef5b35b024";
std::atomic_bool cancelled{false};
static_assert(std::atomic_bool::is_always_lock_free);
extern "C" void cancel_handler(int) { cancelled.store(true, std::memory_order_relaxed); }

void live(t::Deadline deadline) {
  require(!cancelled.load(std::memory_order_acquire), "D3 cancelled");
  require(Clock::now() < deadline, "D3 absolute deadline expired");
}
std::uint64_t ns(Clock::time_point begin) {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
}
std::string hex(std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result(bytes.size() * 2, '0');
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    const auto value = std::to_integer<unsigned>(bytes[i]);
    result[i * 2] = digits[value >> 4]; result[i * 2 + 1] = digits[value & 15];
  }
  return result;
}
bool nonzero(std::span<const std::byte> bytes) {
  return std::any_of(bytes.begin(), bytes.end(), [](auto value) { return value != std::byte{}; });
}
t::Digest digest(std::string_view text) {
  require(text.size() == 64, "D3 digest must be 64 lowercase hexadecimal characters");
  t::Digest result{};
  for (std::size_t i = 0; i < result.size(); ++i) {
    unsigned value{};
    const auto parsed = std::from_chars(text.data() + i * 2, text.data() + i * 2 + 2, value, 16);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + i * 2 + 2,
            "Invalid D3 hexadecimal digest");
    result[i] = static_cast<std::byte>(value);
  }
  require(hex(result) == text && nonzero(result), "D3 digest must be nonzero canonical hexadecimal");
  return result;
}
unsigned number(std::string_view text, unsigned low, unsigned high) {
  unsigned value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && value >= low && value <= high,
          "D3 port/timeout is outside its explicit bounds");
  return value;
}
in_addr private_ipv4(const char* text) {
  in_addr result{};
  require(::inet_pton(AF_INET, text, &result) == 1, "D3 requires explicit IPv4, not DNS");
  const auto ip = ntohl(result.s_addr);
  require((ip >> 24) == 10 || (ip >> 20) == 0xac1 || (ip >> 16) == 0xc0a8,
          "D3 permits only an explicit RFC1918 private interconnect");
  return result;
}
struct Config {
  bool head;
  const char *activation, *bundle, *key_file, *local_text, *peer_text, *capture;
  in_addr local{}, peer{};
  unsigned port{}, timeout_ms{};
  t::Digest deployment{}, connection{};
  t::Deadline deadline() const { return Clock::now() + std::chrono::milliseconds(timeout_ms); }
};
Config arguments(int argc, char** argv) {
  require(argc >= 2, "usage: two_node_harness head|worker ACTIVATION AOT KEY LOCAL_IP PEER_IP PORT DEPLOYMENT_SHA CONNECTION_SHA TIMEOUT_MS [HEAD_CAPTURE]");
  const bool head = std::string_view(argv[1]) == "head";
  require((head && argc == 12) || (std::string_view(argv[1]) == "worker" && argc == 11),
          "D3 expects exact head/worker arguments; only Head accepts a capture");
  Config result{head, argv[2], argv[3], argv[4], argv[5], argv[6], head ? argv[11] : nullptr};
  result.local = private_ipv4(result.local_text); result.peer = private_ipv4(result.peer_text);
  require(result.local.s_addr != result.peer.s_addr, "D3 local and peer addresses must differ");
  result.port = number(argv[7], 1024, 65535); result.timeout_ms = number(argv[10], 1000, 3'600'000);
  result.deployment = digest(argv[8]); result.connection = digest(argv[9]);
  return result;
}
t::Digest read_key(const char* path) {
  Fd fd(::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
  require(fd.value >= 0, "Cannot open D3 private key");
  struct stat before{}, after{};
  require(::fstat(fd.value, &before) == 0 && S_ISREG(before.st_mode) && before.st_size == 32 &&
          (before.st_mode & 07777) == 0600 && (before.st_uid == ::geteuid() || ::geteuid() == 0),
          "D3 key requires a private 0600 regular 32-byte file");
  t::Digest key{}; d::fixture::read_exact(fd.value, key);
  require(::fstat(fd.value, &after) == 0 && d::fixture::unchanged(before, after) && nonzero(key),
          "D3 private key changed or is invalid");
  return key; // Never serialized, logged, or transmitted.
}

void wait_socket(int fd, short events, t::Deadline deadline) {
  for (;;) {
    live(deadline);
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
    pollfd item{fd, events, 0};
    const auto result = ::poll(&item, 1, static_cast<int>(std::clamp<std::int64_t>(left, 0, 25)));
    if (result < 0 && errno == EINTR) continue;
    require(result >= 0 && !(item.revents & POLLNVAL), "D3 socket poll failed");
    if (result && (item.revents & (events | POLLHUP | POLLERR))) { live(deadline); return; }
  }
}
void prepare(int fd) {
  require(fd >= 0 && ::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0 && t::prepare_socket(fd),
          "D3 cannot prepare bounded stream socket");
}
sockaddr_in address(in_addr ip, unsigned port) {
  sockaddr_in result{}; result.sin_family = AF_INET; result.sin_addr = ip;
  result.sin_port = htons(static_cast<std::uint16_t>(port)); return result;
}
void endpoint(int fd, const Config& config) {
  sockaddr_in local{}, peer{}; socklen_t n = sizeof(local), m = sizeof(peer);
  require(::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &n) == 0 && n == sizeof(local) &&
          ::getpeername(fd, reinterpret_cast<sockaddr*>(&peer), &m) == 0 && m == sizeof(peer) &&
          local.sin_family == AF_INET && peer.sin_family == AF_INET &&
          local.sin_addr.s_addr == config.local.s_addr && peer.sin_addr.s_addr == config.peer.s_addr,
          "D3 actual local/peer endpoint is not authorized");
}
Fd connection(const Config& config, t::Deadline deadline) {
  Fd socket(::socket(AF_INET, SOCK_STREAM, 0)); prepare(socket.value);
  const auto local = address(config.local, config.head ? 0 : config.port);
  require(::bind(socket.value, reinterpret_cast<const sockaddr*>(&local), sizeof(local)) == 0,
          "D3 explicit local bind failed");
  live(deadline);
  if (config.head) {
    const auto peer = address(config.peer, config.port);
    const auto status = ::connect(socket.value, reinterpret_cast<const sockaddr*>(&peer), sizeof(peer));
    require(status == 0 || errno == EINPROGRESS, "D3 connect failed; no retry");
    if (status != 0) wait_socket(socket.value, POLLOUT, deadline);
    int error{}; socklen_t bytes = sizeof(error);
    require(::getsockopt(socket.value, SOL_SOCKET, SO_ERROR, &error, &bytes) == 0 &&
            bytes == sizeof(error) && error == 0, "D3 connect completion failed; no retry");
    endpoint(socket.value, config); live(deadline); return socket;
  }
  require(::listen(socket.value, 1) == 0, "D3 listen failed");
  for (;;) {
    live(deadline);
    const int accepted = ::accept(socket.value, nullptr, nullptr);
    if (accepted >= 0) {
      Fd peer(accepted); prepare(peer.value); endpoint(peer.value, config); live(deadline);
      return peer; // Listener closes now; one connection only, even on failure.
    }
    if (errno == EINTR) continue;
    require(errno == EAGAIN || errno == EWOULDBLOCK, "D3 accept failed");
    wait_socket(socket.value, POLLIN, deadline);
  }
}
t::FrameHeader header(const Config& config, t::MessageKind kind, std::uint64_t sequence, std::uint32_t count = 0) {
  return {kind, config.deployment, config.connection, sequence, 1, 0, 1, node, layer,
          kind == t::MessageKind::execute ? 1U : 0U, count, t::RemoteStatus::success};
}
void send(int fd, const t::Digest& key, const t::FrameHeader& h, std::span<const std::byte> body, t::Deadline deadline) {
  require(t::send_frame(fd, key, h, body, d::wire_limits, deadline, cancelled) == t::IoStatus::success,
          "D3 authenticated frame send failed; connection quarantined");
}
t::ReceivedFrame receive(int fd, const t::Digest& key, std::span<std::byte> body, t::Deadline deadline) {
  const auto result = t::receive_frame(fd, key, body, d::wire_limits, deadline, cancelled);
  require(result.status == t::IoStatus::success, "D3 authenticated frame receive failed; connection quarantined");
  return result;
}
void cache_gate(const d::OwnerMetrics& metrics, std::size_t count, bool cold) {
  const auto reads = cold ? count : 0;
  require(metrics.filesystem_reads == reads && metrics.hit_experts == count - reads &&
          metrics.filesystem_bytes == reads * 38'043'648ULL, "D3 real cold/warm cache metrics differ");
}
Json metrics(const d::OwnerMetrics& value) {
  return { {"filesystem_reads", value.filesystem_reads}, {"filesystem_bytes", value.filesystem_bytes},
      {"hit_experts", value.hit_experts}, {"acquire_ns", value.acquire_ns},
      {"compute_readback_ns", value.compute_readback_ns} };
}
Json report(const Config& config, std::array<std::byte, 16> uuid) {
  require(nonzero(uuid), "D3 actual device UUID is missing");
  return {{"kind", "private-two-node-routed-harness"}, {"schema_version", 1},
      {"role", config.head ? "head" : "worker"}, {"gpu_uuid_hex", hex(uuid)},
      {"deployment", hex(config.deployment)}, {"connection", hex(config.connection)},
      {"local_ip", config.local_text}, {"peer_ip", config.peer_text}, {"port", config.port},
      {"timeout_ms", config.timeout_ms}, {"layer", layer}, {"position", 0}, {"rounds", Json::array()},
      {"full_model_executed", false}, {"full_layer", false}, {"generic_runtime_integrated", false},
      {"physical_host_and_peer_uuid_review", "Main joins both local receipts and actual host identity"},
      {"hmac_encryption", false}};
}

void cuda(CUresult value, const char* operation) { require(value == CUDA_SUCCESS, operation); }
struct Current final {
  CUcontext context;
  explicit Current(CUcontext value) : context(value) { cuda(cuCtxPushCurrent(context), "D3 context push failed"); }
  ~Current() { CUcontext popped{}; if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context) std::terminate(); }
};
struct Drain final {
  CUstream stream;
  ~Drain() { if (cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate(); }
};
struct Reduction final {
  CUdevice device{}; CUcontext context{}; CUstream stream{};
  CUdeviceptr routes{}, weights{}, output{}; void* staging{};
  std::unique_ptr<r::DriverRoutedM1Bundle> primitives;
  void initialize(const char* bundle) {
    cuda(cuInit(0), "D3 reduction cuInit failed"); cuda(cuDeviceGet(&device, 0), "D3 reduction device failed");
    cuda(cuDevicePrimaryCtxRetain(&context, device), "D3 reduction primary retain failed");
    Current current(context); primitives = r::DriverRoutedM1Bundle::activate(bundle);
    cuda(cuMemAlloc(&routes, 8 * d::hidden_bytes), "D3 reduction route allocation failed");
    cuda(cuMemAlloc(&weights, 32), "D3 reduction weights allocation failed");
    cuda(cuMemAlloc(&output, d::hidden_bytes), "D3 reduction output allocation failed");
    cuda(cuMemHostAlloc(&staging, 9 * d::hidden_bytes + 32, 0), "D3 reduction pinned staging failed");
    cuda(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "D3 reduction stream failed");
  }
  ~Reduction() {
    if (!context) return;
    {
      Current current(context);
      if (stream && cuStreamSynchronize(stream) != CUDA_SUCCESS) std::terminate();
      primitives.reset();
      if (stream && cuStreamDestroy(stream) != CUDA_SUCCESS) std::terminate();
      for (const auto pointer : {output, weights, routes}) if (pointer && cuMemFree(pointer) != CUDA_SUCCESS) std::terminate();
      if (staging && cuMemFreeHost(staging) != CUDA_SUCCESS) std::terminate();
    }
    if (cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
  void execute(std::span<const std::byte> rows, std::span<const std::byte> route_weights,
               std::span<std::byte> result) {
    require(rows.size() == 8 * d::hidden_bytes && route_weights.size() == 32 && result.size() == d::hidden_bytes,
            "D3 complete reduction capacity differs");
    Current current(context); Drain drain{stream};
    auto* host = static_cast<std::byte*>(staging);
    std::memcpy(host, rows.data(), rows.size()); std::memcpy(host + rows.size(), route_weights.data(), 32);
    cuda(cuMemcpyHtoDAsync(routes, host, rows.size(), stream), "D3 reduction routes upload failed");
    cuda(cuMemcpyHtoDAsync(weights, host + rows.size(), 32, stream), "D3 reduction weights upload failed");
    require(primitives->weighted_reduce({routes, rows.size(), weights, 32, output, result.size(), stream}) ==
            mirage::KernelStatusV1::success, "D3 original weighted reduction failed");
    cuda(cuMemcpyDtoHAsync(host + rows.size() + 32, output, result.size(), stream), "D3 reduced output readback failed");
    cuda(cuStreamSynchronize(stream), "D3 reduction completion failed");
    std::memcpy(result.data(), host + rows.size() + 32, result.size());
  }
};

Json worker(const Config& config, const t::Digest& key, t::Deadline startup) {
  live(startup);
  d::OwnerExecutor owner(config.activation, config.bundle, layers, 1, 2);
  auto result = report(config, owner.device_uuid());
  std::array<std::byte, d::maximum_payload> incoming{}, outgoing{};
  std::array<std::byte, 8 * d::hidden_bytes> outputs{};
  auto socket = connection(config, startup);
  const auto hello = header(config, t::MessageKind::hello, 1);
  const auto received = receive(socket.value, key, incoming, startup);
  require(received.header == hello && received.payload_bytes == 0, "D3 hello identity/shape differs");
  auto ready = hello; ready.kind = t::MessageKind::ready; send(socket.value, key, ready, {}, startup);
  for (std::size_t round = 0; round < rounds; ++round) {
    const auto deadline = config.deadline();
    const auto request = receive(socket.value, key, incoming, deadline);
    const auto expected = header(config, t::MessageKind::execute, round + 2, request.header.route_count);
    require(request.header == expected, "D3 execute sequence/identity differs");
    d::RequestView view;
    require(d::decode_request(std::span(incoming).first(request.payload_bytes), request.header.route_count, 1, 2, view),
            "D3 Worker request shape/ownership differs");
    const auto routes = std::span(view.routes).first(view.count);
    const auto local_output = std::span(outputs).first(view.count * d::hidden_bytes);
    const auto actual = owner.execute(layer, routes, view.hidden, local_output, cancelled);
    const auto bytes = d::encode_result(routes, actual, local_output, outgoing);
    require(bytes != 0, "D3 cannot encode complete Worker result");
    auto response = request.header; response.kind = t::MessageKind::result;
    send(socket.value, key, response, std::span(outgoing).first(bytes), deadline);
    Json ids = Json::array(); for (const auto& route : routes) ids.push_back({route.ordinal, route.expert_id});
    result["rounds"].push_back({{"sequence", request.header.sequence}, {"routes", ids}, {"metrics", metrics(actual)},
        {"input_sha256", mirage::detail::sha256_hex(view.hidden)},
        {"local_outputs_sha256", mirage::detail::sha256_hex(local_output)},
        {"received_frame_bytes", t::wire_header_bytes + request.payload_bytes},
        {"sent_frame_bytes", t::wire_header_bytes + bytes}});
  }
  const auto deadline = config.deadline();
  const auto close = header(config, t::MessageKind::close, rounds + 2);
  const auto received_close = receive(socket.value, key, incoming, deadline);
  require(d::response_matches(close, received_close, t::MessageKind::close), "D3 close identity differs");
  send(socket.value, key, close, {}, deadline);
  result["authenticated_close_completed"] = true; result["oracle_read"] = false;
  return result;
}

Json head(const Config& config, const t::Digest& key, t::Deadline startup) {
  live(startup);
  const auto raw = d::fixture::read_sequence(config.capture);
  const auto hidden = d::fixture::role(raw, "ffn_input"), weights = d::fixture::role(raw, "route_weights");
  const auto expected = d::fixture::role(raw, "routed_expert_output"), ids = d::fixture::role(raw, "route_ids");
  require(hidden.size() == d::hidden_bytes && weights.size() == 32 && ids.size() == 32 &&
          expected.size() == d::hidden_bytes && mirage::detail::sha256_hex(expected) == output_sha,
          "D3 frozen p0 operand shape or identity differs");
  std::array<std::int32_t, 8> actual_ids{}; std::memcpy(actual_ids.data(), ids.data(), ids.size());
  require(actual_ids == expected_ids, "D3 actual p0 Router IDs differ");
  std::array<d::Route, 8> all{}, local{}, remote{}; std::size_t nl{}, nr{};
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i] = {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(actual_ids[i])};
    if (all[i].expert_id % 2 == 0) local[nl++] = all[i]; else remote[nr++] = all[i];
  }
  require(nl == 6 && nr == 2, "D3 fixed global ownership is not Head6/Worker2");
  std::array<std::byte, 8 * d::hidden_bytes> control{}, local_output{}, combined{};
  std::array<std::byte, d::hidden_bytes> reduced{};
  d::OwnerMetrics control_metrics{}; std::array<std::byte, 16> control_uuid{};
  live(startup);
  {
    d::OwnerExecutor owner(config.activation, config.bundle, layers, 0, 1);
    control_uuid = owner.device_uuid(); control_metrics = owner.execute(layer, all, hidden, control, cancelled);
    cache_gate(control_metrics, all.size(), true);
    require(mirage::detail::sha256_hex(control) == route_sha, "D3 full8 control differs from frozen D2 per-route bytes");
  } // Candidate starts with a fresh local Arena, not warmed by full8 control.
  live(startup);
  Reduction reduction; reduction.initialize(config.bundle); reduction.execute(control, weights, reduced);
  require(std::equal(reduced.begin(), reduced.end(), expected.begin()), "D3 full8 original reduction differs from reference");
  live(startup);
  d::OwnerExecutor owner(config.activation, config.bundle, layers, 0, 2);
  require(owner.device_uuid() == control_uuid, "D3 Head device changed after control");
  auto result = report(config, owner.device_uuid());
  result["control"] = {{"route_outputs_sha256", route_sha}, {"output_sha256", output_sha},
      {"metrics", metrics(control_metrics)}, {"bit_exact", true}};
  result["source_sequence_sha256"] = d::fixture::sequence_sha;
  result["input_sha256"] = mirage::detail::sha256_hex(hidden);
  result["weights_sha256"] = mirage::detail::sha256_hex(weights);
  std::array<std::byte, d::maximum_payload> incoming{}, outgoing{};
  auto socket = connection(config, startup);
  const auto hello = header(config, t::MessageKind::hello, 1);
  send(socket.value, key, hello, {}, startup);
  require(d::response_matches(hello, receive(socket.value, key, incoming, startup), t::MessageKind::ready),
          "D3 ready identity/shape differs");
  const auto local_routes = std::span(local).first(nl), remote_routes = std::span(remote).first(nr);
  for (std::size_t round = 0; round < rounds; ++round) {
    const auto started = Clock::now(); const auto deadline = config.deadline();
    const auto request = header(config, t::MessageKind::execute, round + 2, static_cast<std::uint32_t>(nr));
    const auto bytes = d::encode_request(remote_routes, hidden, outgoing);
    require(bytes != 0, "D3 request encoding failed");
    send(socket.value, key, request, std::span(outgoing).first(bytes), deadline);
    const auto encode_send_ns = ns(started);
    const auto local_started = Clock::now();
    const auto local_bytes = std::span(local_output).first(nl * d::hidden_bytes);
    const auto local_metrics = owner.execute(layer, local_routes, hidden, local_bytes, cancelled);
    const auto local_wall_ns = ns(local_started);
    const auto receive_started = Clock::now();
    const auto response = receive(socket.value, key, incoming, deadline);
    const auto wait_receive_ns = ns(receive_started);
    require(d::response_matches(request, response, t::MessageKind::result), "D3 result identity or complete size differs");
    d::ResultView view;
    require(d::decode_result(std::span(incoming).first(response.payload_bytes), remote_routes, view),
            "D3 returned routes/metrics differ");
    cache_gate(local_metrics, nl, round == 0); cache_gate(view.metrics, nr, round == 0);
    unsigned seen{};
    const auto place = [&](std::span<const d::Route> routes, std::span<const std::byte> outputs) {
      require(outputs.size() == routes.size() * d::hidden_bytes, "D3 owner rows are incomplete");
      for (std::size_t i = 0; i < routes.size(); ++i) {
        const auto ordinal = routes[i].ordinal;
        require(ordinal < 8 && !(seen & (1U << ordinal)), "D3 duplicate output ordinal");
        seen |= 1U << ordinal;
        std::memcpy(combined.data() + ordinal * d::hidden_bytes, outputs.data() + i * d::hidden_bytes, d::hidden_bytes);
      }
    };
    place(local_routes, local_bytes); place(remote_routes, view.outputs);
    require(seen == 255 && combined == control, "D3 complete dual-node per-route outputs are not bit-exact");
    const auto reduction_started = Clock::now();
    reduction.execute(combined, weights, reduced); live(deadline);
    require(std::equal(reduced.begin(), reduced.end(), expected.begin()), "D3 final reduction is not bit-exact");
    const auto reduction_wall_ns = ns(reduction_started);
    const auto wall_ns = ns(started);
    Json routes_json = Json::array();
    for (const auto& route : all) routes_json.push_back({{"ordinal", route.ordinal}, {"expert_id", route.expert_id},
        {"owner", route.expert_id % 2}, {"sha256", mirage::detail::sha256_hex(
          std::span(combined).subspan(route.ordinal * d::hidden_bytes, d::hidden_bytes))}});
    result["rounds"].push_back({{"sequence", request.sequence}, {"cache", round == 0 ? "cold" : "warm"},
        {"head_metrics", metrics(local_metrics)}, {"worker_metrics", metrics(view.metrics)},
        {"routes", routes_json}, {"route_outputs_sha256", mirage::detail::sha256_hex(combined)},
        {"output_sha256", mirage::detail::sha256_hex(reduced)}, {"bit_exact", true},
        {"request_encode_send_ns", encode_send_ns}, {"local_owner_wall_ns", local_wall_ns},
        {"worker_wait_receive_ns", wait_receive_ns}, {"reduction_validate_wall_ns", reduction_wall_ns},
        {"dispatch_through_reduction_wall_ns", wall_ns}, {"sent_frame_bytes", t::wire_header_bytes + bytes},
        {"received_frame_bytes", t::wire_header_bytes + response.payload_bytes}});
  }
  const auto deadline = config.deadline(); const auto close = header(config, t::MessageKind::close, rounds + 2);
  send(socket.value, key, close, {}, deadline);
  require(d::response_matches(close, receive(socket.value, key, incoming, deadline), t::MessageKind::close),
          "D3 close acknowledgement differs");
  result["authenticated_close_completed"] = true;
  result["remote_uuid_received"] = false; result["two_node_routed_protocol_completed"] = true;
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto config = arguments(argc, argv); const auto startup = config.deadline();
    struct sigaction action{}; action.sa_handler = cancel_handler;
    require(sigemptyset(&action.sa_mask) == 0 && ::sigaction(SIGINT, &action, nullptr) == 0 &&
            ::sigaction(SIGTERM, &action, nullptr) == 0,
            "D3 cancellation handler installation failed");
    const auto key = read_key(config.key_file);
    const auto result = config.head ? head(config, key, startup) : worker(config, key, startup);
    std::cout << result.dump(2) << '\n'; return 0;
  } catch (const std::exception& error) {
    std::cerr << "D3 two-node harness: " << error.what() << '\n'; return 1;
  }
}

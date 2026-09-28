// Private CPU-only communication experiment, not an Owner or a model benchmark.
// Use a fresh RFC1918 interconnect port for each pair; start Worker before Head.
// The fixed public key/identities and payloads are synthetic, NOT secure session
// credentials. Main joins both reports to verify the two actual NODELAY settings.
// Link existing peer_connection, route_wire, expert_transport and their native
// SHA dependency. No CUDA, new transport implementation, threads, or retries.
#include "peer_connection.hpp"
#include "route_wire.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
namespace d = mirage::experiments::glm_moe_dsa::dual_node;
namespace t = mirage::expert_transport;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr std::size_t warmups = 64, measured = 256, cycles = warmups + measured;
constexpr std::uint32_t route_count = 4;
constexpr std::size_t request_bytes = route_count * 8 + d::hidden_bytes;
constexpr std::size_t response_bytes = d::metric_bytes + route_count * (8 + d::hidden_bytes);
static_assert(request_bytes == 12'320 && response_bytes == 49'224);
constexpr t::FrameLimits request_limits{request_bytes, route_count, 1};
constexpr t::FrameLimits response_limits{response_bytes, route_count, 1};
constexpr unsigned watchdog_seconds = 180;
constexpr auto connect_timeout = 30s, rpc_timeout = 5s;
const std::atomic_bool not_cancelled{false};

constexpr t::Digest fixed_digest(unsigned seed) {
  t::Digest result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<std::byte>(seed + i);
  return result;
}
constexpr auto deployment = fixed_digest(0x40), connection = fixed_digest(0x80);
constexpr auto public_test_key = fixed_digest(0xb0);
constexpr std::array<d::Route, route_count> routes{{{0, 1}, {2, 3}, {5, 5}, {7, 7}}};

void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
void io(t::IoStatus status, const char* reason) {
  if (status != t::IoStatus::success)
    throw std::runtime_error(std::string(reason) + "; IoStatus=" +
                             std::to_string(static_cast<unsigned>(status)));
}
extern "C" void watchdog_expired(int) { ::_exit(124); }
class Watchdog final {
 public:
  Watchdog() {
    struct sigaction action{};
    action.sa_handler = watchdog_expired;
    require(::sigemptyset(&action.sa_mask) == 0 &&
                ::sigaction(SIGALRM, &action, &previous_) == 0,
            "cannot arm process watchdog");
    ::alarm(watchdog_seconds);
  }
  ~Watchdog() {
    ::alarm(0);
    static_cast<void>(::sigaction(SIGALRM, &previous_, nullptr));
  }
  Watchdog(const Watchdog&) = delete;
  Watchdog& operator=(const Watchdog&) = delete;
 private:
  struct sigaction previous_{};
};
unsigned number(std::string_view text, unsigned low, unsigned high) {
  unsigned value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
              value >= low && value <= high, "invalid bounded integer argument");
  return value;
}
void live(t::Deadline deadline) {
  require(Clock::now() < deadline, "probe absolute deadline expired; no retry");
}
t::Deadline next_deadline(t::Deadline total) {
  live(total);
  return std::min(total, Clock::now() + rpc_timeout);
}
std::uint64_t ns(Clock::time_point begin, Clock::time_point end) {
  const auto value = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
  require(value >= 0, "steady clock moved backwards");
  return static_cast<std::uint64_t>(value);
}
int socket_option(int fd, int level, int option) {
  int value{};
  socklen_t length = sizeof(value);
  require(::getsockopt(fd, level, option, &value, &length) == 0 && length == sizeof(value),
          "getsockopt failed");
  return value;
}
struct Endpoint {
  std::array<char, INET_ADDRSTRLEN> ip{};
  std::uint16_t port{};
};
Endpoint endpoint(int fd, bool local) {
  sockaddr_in address{};
  socklen_t length = sizeof(address);
  const auto status = local ? ::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length)
                            : ::getpeername(fd, reinterpret_cast<sockaddr*>(&address), &length);
  require(status == 0 && length == sizeof(address) && address.sin_family == AF_INET,
          "cannot read actual TCP endpoint");
  Endpoint result;
  require(::inet_ntop(AF_INET, &address.sin_addr, result.ip.data(), result.ip.size()),
          "cannot format actual IPv4 endpoint");
  result.port = ntohs(address.sin_port);
  return result;
}

struct Buffers {
  std::array<std::byte, request_bytes> request{};
  std::array<std::byte, response_bytes> response{}, received{};
  std::array<std::uint64_t, measured> samples{};
  Buffers() {
    // Deterministic, finite, little-endian BF16 bit patterns; no FP computation.
    std::array<std::byte, d::hidden_bytes> hidden{};
    std::array<std::byte, route_count * d::hidden_bytes> rows{};
    for (std::size_t i = 0; i < hidden.size() / 2; ++i) {
      const auto bits = 0x3e00U + static_cast<unsigned>(i % 64);
      hidden[2 * i] = static_cast<std::byte>(bits);
      hidden[2 * i + 1] = static_cast<std::byte>(bits >> 8);
    }
    for (std::size_t row = 0; row < route_count; ++row)
      for (std::size_t i = 0; i < d::hidden_bytes / 2; ++i) {
        const auto bits = 0x3f00U + static_cast<unsigned>(row * 32 + i % 32);
        const auto at = row * d::hidden_bytes + 2 * i;
        rows[at] = static_cast<std::byte>(bits);
        rows[at + 1] = static_cast<std::byte>(bits >> 8);
      }
    require(d::encode_request(routes, hidden, request) == request.size(),
            "cannot prepare fixed request with existing codec");
    require(d::encode_result(routes, {0, 0, route_count, 0, 0}, rows, response) == response.size(),
            "cannot prepare fixed response with existing codec");
  }
};
t::FrameHeader control(t::MessageKind kind, std::uint64_t sequence) {
  return {kind, deployment, connection, sequence, 0, 0, 1, 0, 0, 0, 0, t::RemoteStatus::success};
}
t::FrameHeader request_header(std::size_t cycle) {
  return {t::MessageKind::execute, deployment, connection, cycle + 2, 1, cycle,
          1, 55, 3, 1, route_count, t::RemoteStatus::success};
}
void send(int fd, const t::FrameHeader& header, std::span<const std::byte> body,
          t::FrameLimits limits, t::Deadline deadline) {
  io(t::send_frame(fd, public_test_key, header, body, limits, deadline, not_cancelled),
     "probe send failed; close connection");
}
t::ReceivedFrame receive(int fd, Buffers& buffers, t::FrameLimits limits, t::Deadline deadline) {
  auto value = t::receive_frame(fd, public_test_key, buffers.received, limits, deadline, not_cancelled);
  io(value.status, "probe receive failed; close connection");
  return value;
}
void expected_request(const t::ReceivedFrame& actual, const t::FrameHeader& expected,
                      const Buffers& buffers, std::span<const std::byte> payload) {
  require(actual.status == t::IoStatus::success && actual.header == expected &&
              actual.payload_bytes == payload.size(), "request identity/status/length differs");
  require(payload.empty() || std::memcmp(buffers.received.data(), payload.data(), payload.size()) == 0,
          "request fixed payload bytes differ");
}
void expected_response(const t::ReceivedFrame& actual, const t::FrameHeader& request,
                       t::MessageKind kind, const Buffers& buffers,
                       std::span<const std::byte> payload) {
  require(d::response_matches(request, actual, kind) && actual.payload_bytes == payload.size(),
          "response identity/status/sequence/length differs");
  require(payload.empty() || std::memcmp(buffers.received.data(), payload.data(), payload.size()) == 0,
          "response fixed payload bytes differ");
}
void report(bool head, int before, int actual, const Endpoint& local, const Endpoint& peer,
            int send_buffer, int receive_buffer, std::uint64_t setup_ns, std::uint64_t run_ns,
            const Buffers& buffers, std::size_t completed) {
  auto sorted = buffers.samples;
  std::sort(sorted.begin(), sorted.end());
  long double sum{};
  for (auto sample : sorted) sum += sample;
  const auto median = (static_cast<long double>(sorted[measured / 2 - 1]) + sorted[measured / 2]) / 2;
  constexpr auto p95_index = (95 * measured + 99) / 100 - 1;
  std::cout << std::fixed << std::setprecision(3)
      << "{\"kind\":\"synthetic-peer-latency-probe-v1\",\"role\":\"" << (head ? "head" : "worker")
      << "\",\"actual_local_ip\":\"" << local.ip.data() << "\",\"actual_local_port\":" << local.port
      << ",\"actual_peer_ip\":\"" << peer.ip.data() << "\",\"actual_peer_port\":" << peer.port
      << ",\"tcp_nodelay_before\":" << before << ",\"tcp_nodelay_actual\":" << actual
      << ",\"socket_send_buffer_bytes\":" << send_buffer << ",\"socket_receive_buffer_bytes\":" << receive_buffer
      << ",\"request_payload_bytes\":" << request_bytes << ",\"response_payload_bytes\":" << response_bytes
      << ",\"frame_header_bytes\":" << t::wire_header_bytes << ",\"warmup_cycles\":" << warmups
      << ",\"measured_cycles\":" << measured << ",\"completed_cycles\":" << completed
      << ",\"successful_frames_sent\":" << completed + 2 << ",\"successful_frames_received\":" << completed + 2
      << ",\"first_request_sequence\":2,\"last_request_sequence\":" << cycles + 1
      << ",\"close_sequence\":" << cycles + 2 << ",\"local_close_exchange_completed\":true"
      << ",\"connection_setup_ns\":" << setup_ns << ",\"run_including_warmup_and_close_ns\":" << run_ns
      << ",\"rpc_deadline_seconds\":5,\"connect_deadline_seconds\":30,\"process_watchdog_seconds\":" << watchdog_seconds
      << ",\"timing_scope\":\"" << (head ? "send_to_authenticated_response_return_excludes_final_payload_check"
                                              : "authenticated_request_return_to_reply_send_return_includes_payload_check")
      << "\",\"timing_ns\":{\"mean\":" << sum / measured << ",\"p50\":" << median
      << ",\"p95\":" << sorted[p95_index] << ",\"min\":" << sorted.front() << ",\"max\":" << sorted.back()
      << ",\"samples\":[";
  for (std::size_t i = 0; i < measured; ++i) std::cout << (i ? "," : "") << buffers.samples[i];
  std::cout << "]},\"fixed_payload_bytes_checked\":true,\"synthetic_public_key_and_identities\":true,"
               "\"peer_nodelay_must_be_joined_from_other_report\":true,\"gpu_used\":false,"
               "\"model_compute_performed\":false,\"decode_speedup_proven\":false}\n";
  std::cout.flush();
  require(std::cout.good(), "cannot write complete probe result");
}

int run(bool head, const d::PeerEndpoint& config, int nodelay) {
  Watchdog watchdog;
  const auto total = Clock::now() + std::chrono::seconds(watchdog_seconds);
  Buffers buffers; // All request/response/sample storage exists before connection/measurement.
  const auto setup_begin = Clock::now();
  d::PeerConnection socket(!head, config, std::min(total, setup_begin + connect_timeout), not_cancelled);
  const auto setup_ns = ns(setup_begin, Clock::now());
  const int fd = socket.fd();
  const int before = socket_option(fd, IPPROTO_TCP, TCP_NODELAY);
  require(before == 0 || before == 1, "unexpected preexisting TCP_NODELAY value");
  require(::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)) == 0 &&
              socket_option(fd, IPPROTO_TCP, TCP_NODELAY) == nodelay, "cannot set actual probe TCP_NODELAY");
  const auto local = endpoint(fd, true), peer = endpoint(fd, false);
  const int send_buffer = socket_option(fd, SOL_SOCKET, SO_SNDBUF);
  const int receive_buffer = socket_option(fd, SOL_SOCKET, SO_RCVBUF);
  require(send_buffer > 0 && receive_buffer > 0, "unexpected socket buffer size");
  const auto run_begin = Clock::now();
  const auto hello = control(t::MessageKind::hello, 1);
  auto deadline = next_deadline(total);
  if (head) {
    send(fd, hello, {}, request_limits, deadline);
    expected_response(receive(fd, buffers, response_limits, deadline), hello, t::MessageKind::ready, buffers, {});
  } else {
    expected_request(receive(fd, buffers, request_limits, deadline), hello, buffers, {});
    auto ready = hello; ready.kind = t::MessageKind::ready;
    send(fd, ready, {}, response_limits, deadline);
  }
  live(deadline);
  std::size_t completed{};
  for (; completed < cycles; ++completed) {
    const auto request = request_header(completed);
    deadline = next_deadline(total); // Same absolute deadline for both frame directions and validation.
    Clock::time_point begin, end;
    if (head) {
      begin = Clock::now();
      send(fd, request, buffers.request, request_limits, deadline);
      const auto response = receive(fd, buffers, response_limits, deadline);
      end = Clock::now();
      expected_response(response, request, t::MessageKind::result, buffers, buffers.response);
    } else {
      const auto received = receive(fd, buffers, request_limits, deadline);
      begin = Clock::now(); // Do not mislabel waiting for the next request as Worker service time.
      expected_request(received, request, buffers, buffers.request);
      auto response = request; response.kind = t::MessageKind::result;
      send(fd, response, buffers.response, response_limits, deadline);
      end = Clock::now();
    }
    live(deadline);
    if (completed >= warmups) buffers.samples[completed - warmups] = ns(begin, end);
  }
  const auto close = control(t::MessageKind::close, cycles + 2);
  deadline = next_deadline(total);
  if (head) {
    send(fd, close, {}, request_limits, deadline);
    expected_response(receive(fd, buffers, response_limits, deadline), close, t::MessageKind::close, buffers, {});
  } else {
    expected_request(receive(fd, buffers, request_limits, deadline), close, buffers, {});
    send(fd, close, {}, response_limits, deadline);
  }
  live(deadline);
  const auto run_ns = ns(run_begin, Clock::now());
  const int actual = socket_option(fd, IPPROTO_TCP, TCP_NODELAY);
  require(actual == nodelay && completed == cycles, "probe option or cycle count changed");
  socket.close(); // No result is emitted before the full local protocol retires.
  report(head, before, actual, local, peer, send_buffer, receive_buffer, setup_ns, run_ns, buffers, completed);
  return 0;
}
} // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 6, "usage: peer_latency_probe head|worker LOCAL_IP PEER_IP PORT NODELAY(0|1)");
    const std::string_view role(argv[1]);
    require(role == "head" || role == "worker", "role must be head or worker");
    const auto port = static_cast<std::uint16_t>(number(argv[4], 1024, 65535));
    require(std::string_view(argv[5]) == "0" || std::string_view(argv[5]) == "1", "NODELAY must be exactly 0 or 1");
    return run(role == "head", {argv[2], argv[3], port}, argv[5][0] - '0');
  } catch (const std::exception& error) {
    std::cerr << "peer_latency_probe_failed=" << error.what() << '\n';
    return 1;
  }
}

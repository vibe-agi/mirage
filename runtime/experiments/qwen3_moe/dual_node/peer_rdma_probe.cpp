// CPU-only Qwen wire control. Public synthetic key/payloads, never model data.
// Same authenticated bytes over TCP and RC; not evidence of model acceleration.
#include "route_wire.hpp"
#include "rdma_peer.hpp"
#include "../../../modules/expert_transport/peer_connection.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
namespace t = mirage::expert_transport;
namespace q = mirage::experiments::qwen3_moe::dual_node;
namespace c = mirage::expert_transport;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
const std::atomic_bool live{false};
void require(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
t::Digest digest(unsigned seed) {
  t::Digest d{};
  for (std::size_t i = 0; i < d.size(); ++i) d[i] = static_cast<std::byte>(seed + i);
  return d;
}
const auto key = digest(1), deployment = digest(64), connection = digest(128);
struct Channel {
  std::unique_ptr<c::PeerConnection> tcp;
  std::unique_ptr<t::RdmaPeer> rdma;
  Channel(bool server, bool native, const c::PeerEndpoint& ep) {
    if (native) rdma = std::make_unique<t::RdmaPeer>(server, ep.local_ip, ep.peer_ip,
        ep.port, q::wire_limits, Clock::now() + 20s, live);
    else tcp = std::make_unique<c::PeerConnection>(server, ep, Clock::now() + 20s, live);
  }
  t::IoStatus send(const t::FrameHeader& h, std::span<const std::byte> body,
                   t::Deadline deadline, const t::Digest& secret = key,
                   const std::atomic_bool& cancel = live) {
    return rdma ? rdma->send(secret, h, body, deadline, cancel)
                : t::send_frame(tcp->fd(), secret, h, body, q::wire_limits, deadline, cancel);
  }
  t::ReceivedFrame receive(std::span<std::byte> body, t::Deadline deadline,
                           const std::atomic_bool& cancel = live) {
    return rdma ? rdma->receive(key, body, deadline, cancel)
                : t::receive_frame(tcp->fd(), key, body, q::wire_limits, deadline, cancel);
  }
  void close() {
    if (rdma) {
      rdma->close(); rdma->close();
      require(rdma->registered_bytes() == 0, "closed RDMA peer retains registered buffers");
      require(rdma->receive(key, {}, Clock::now() + 1s, live).status == t::IoStatus::closed,
              "closed RDMA peer can still receive");
    }
    if (tcp) tcp->close();
  }
};
t::FrameHeader control(t::MessageKind kind, std::uint64_t seq) {
  return {kind, deployment, connection, seq, 0, 0, 1, 0, 0, 0, 0, t::RemoteStatus::success};
}
void expected(t::ReceivedFrame got, const t::FrameHeader& h,
              std::span<const std::byte> actual, std::span<const std::byte> body) {
  require(got.status == t::IoStatus::success && got.header == h && got.payload_bytes == body.size(),
          "authenticated frame identity/length differs");
  require(std::equal(body.begin(), body.end(), actual.begin()), "payload differs");
}
int run(bool head, bool native, const c::PeerEndpoint& ep, std::string_view mode) {
  const bool maximum = mode == "maximum";
  require(mode == "normal" || maximum || mode == "bad-key" || mode == "bounds" ||
          mode == "timeout" || mode == "cancel" || mode == "live-cancel" ||
          mode == "send-cancel" || mode == "peer-close", "unknown probe mode");
  require(mode != "send-cancel" || native, "RNR send-cancel probe requires RDMA");
  const std::uint32_t tokens = maximum ? 1024 : 1, top = maximum ? 8 : 4;
  std::vector<q::Route> routes;
  for (std::uint32_t token = 0; token < tokens; ++token)
    for (std::uint32_t slot = 0; slot < top; ++slot) routes.push_back({token * 8 + slot, slot * 2 + 1});
  std::vector<std::byte> hidden(tokens * q::hidden_bytes, std::byte{0x3f});
  std::vector<std::byte> rows(routes.size() * q::hidden_bytes, std::byte{0x40});
  std::vector<std::byte> request(routes.size() * 8 + hidden.size());
  std::vector<std::byte> response(q::metric_bytes + routes.size() * (8 + q::hidden_bytes));
  std::vector<std::byte> received(response.size(), std::byte{0x55});
  require(q::encode_request(routes, tokens, hidden, request) == request.size(), "Qwen request codec differs");
  require(q::encode_result(routes, tokens, {0, 0, top, 0, 0}, rows, response) == response.size(),
          "Qwen response codec differs");
  const std::size_t warmups = maximum ? 2 : 64, samples = maximum ? 4 : 256;
  std::vector<std::uint64_t> timing(samples);
  Channel channel(!head, native, ep);
  const auto hello = control(t::MessageKind::hello, 1), ready = control(t::MessageKind::ready, 1);
  auto deadline = Clock::now() + 5s;
  if (head) {
    require(channel.send(hello, {}, deadline) == t::IoStatus::success, "hello send failed");
    expected(channel.receive(received, deadline), ready, received, {});
  } else {
    expected(channel.receive(received, deadline), hello, received, {});
    require(channel.send(ready, {}, deadline) == t::IoStatus::success, "ready send failed");
  }
  if (mode != "normal" && !maximum) {
    const auto h = control(t::MessageKind::execute, 2);
    if (head) {
      std::fill(received.begin(), received.end(), std::byte{0x55});
      std::atomic_bool cancelled{mode == "cancel"};
      const auto until = Clock::now() + (mode == "timeout" ? 50ms : 5s);
      const auto capacity = mode == "bounds" ? std::span(received).first(1) : std::span(received);
      if (mode == "send-cancel")
        require(channel.send(h, request, until) == t::IoStatus::success,
                "first SEND must consume the peer's sole posted RECV");
      std::jthread trigger;
      if (mode == "live-cancel" || mode == "send-cancel") trigger = std::jthread([&] {
        std::this_thread::sleep_for(20ms); cancelled.store(true, std::memory_order_release);
      });
      const auto result = mode == "send-cancel"
          ? t::ReceivedFrame{channel.send(h, request, until, key, cancelled)}
          : channel.receive(capacity, until, cancelled);
      if (trigger.joinable()) trigger.join();
      const auto wanted = mode == "bad-key" ? t::IoStatus::authentication_failed :
          mode == "bounds" ? t::IoStatus::invalid_frame :
          (mode == "cancel" || mode == "live-cancel" || mode == "send-cancel") ? t::IoStatus::cancelled :
          mode == "peer-close" ? t::IoStatus::closed : t::IoStatus::timeout;
      require((result.status == wanted || (mode == "peer-close" && result.status == t::IoStatus::io_failure)) &&
              result.payload_bytes == 0 && result.header == t::FrameHeader{},
              "expected closed failure status/empty frame differs");
      // RDMA never publishes unauthenticated ingress into caller storage.
      if (native) require(std::all_of(received.begin(), received.end(),
          [](auto b) { return b == std::byte{0x55}; }), "failed RDMA frame changed caller guard");
      channel.close();
    } else {
      if (mode == "peer-close" || mode == "send-cancel") {
        // Test only: do not consume/repost the one NIC ingress slot. A second
        // SEND must wait for RNR, and Head cancels its outstanding operation.
        if (mode == "send-cancel") std::this_thread::sleep_for(250ms);
      } else {
        if (mode == "bad-key" || mode == "bounds")
        require(channel.send(h, response, Clock::now() + 5s,
            mode == "bad-key" ? digest(2) : key) == t::IoStatus::success, "negative test frame send failed");
        const auto result = channel.receive(received, Clock::now() + 5s);
        require(result.status == t::IoStatus::closed || result.status == t::IoStatus::io_failure,
                "peer did not observe receiver closing after rejection");
      }
      channel.close();
    }
    std::cout << "{\"expected_rejection_passed\":true,\"mode\":\"" << mode << "\",\"model_used\":false}\n";
    require(std::cout.good(), "negative probe receipt write failed");
    return 0;
  }
  for (std::size_t cycle = 0; cycle < warmups + samples; ++cycle) {
    const t::FrameHeader h{t::MessageKind::execute, deployment, connection, cycle + 2,
        1, cycle, 1, 55, 3, tokens, static_cast<std::uint32_t>(routes.size()), t::RemoteStatus::success};
    auto reply = h; reply.kind = t::MessageKind::result;
    deadline = Clock::now() + 5s;
    const auto begin = Clock::now();
    if (head) {
      require(channel.send(h, request, deadline) == t::IoStatus::success, "request send failed");
      const auto got = channel.receive(received, deadline);
      if (cycle >= warmups) timing[cycle - warmups] =
          std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
      expected(got, reply, received, response);
    } else {
      expected(channel.receive(received, deadline), h, received, request);
      require(channel.send(reply, response, deadline) == t::IoStatus::success, "reply send failed");
    }
  }
  const auto closing = control(t::MessageKind::close, warmups + samples + 2);
  deadline = Clock::now() + 5s;
  if (head) {
    require(channel.send(closing, {}, deadline) == t::IoStatus::success, "close send failed");
    expected(channel.receive(received, deadline), closing, received, {});
  } else {
    expected(channel.receive(received, deadline), closing, received, {});
    require(channel.send(closing, {}, deadline) == t::IoStatus::success, "close ack failed");
  }
  auto sorted = timing; std::sort(sorted.begin(), sorted.end());
  std::cout << "{\"transport\":\"" << (native ? "rdma" : "tcp") << "\",\"role\":\""
      << (head ? "head" : "worker") << "\",\"mode\":\"" << mode << "\",\"warmups\":" << warmups
      << ",\"measured\":" << samples << ",\"request_bytes\":" << request.size()
      << ",\"response_bytes\":" << response.size() << ",\"header_bytes\":" << t::wire_header_bytes
      << ",\"registered_bytes\":" << (native ? channel.rdma->registered_bytes() : 0)
      << ",\"rdma_device\":\"" << (native ? channel.rdma->device_name() : "")
      << "\",\"rdma_port\":" << (native ? unsigned(channel.rdma->port_number()) : 0)
      << ",\"head_rtt_p50_ns\":" << (sorted[samples / 2 - 1] + sorted[samples / 2]) / 2
      << ",\"head_rtt_p95_ns\":" << sorted[(samples * 95 + 99) / 100 - 1]
      << ",\"head_rtt_samples_ns\":[";
  for (std::size_t i = 0; i < samples; ++i) std::cout << (i ? "," : "") << timing[i];
  channel.close();
  std::cout << "],\"authenticated_close\":true,\"fixed_payloads_checked\":true,"
      "\"public_synthetic_key\":true,\"model_used\":false,\"model_speedup_proven\":false}\n";
  require(std::cout.good(), "probe receipt write failed");
  return 0;
}
std::array<std::uint64_t, 3> resources() {
  std::array<std::uint64_t, 3> result{};
  auto* dir = ::opendir("/proc/self/fd");
  require(dir, "cannot inspect process FD count");
  while (const auto* entry = ::readdir(dir)) if (entry->d_name[0] != '.') ++result[0];
  require(::closedir(dir) == 0, "FD inspection close failed");
  std::ifstream status("/proc/self/status");
  std::string line;
  unsigned fields{};
  while (std::getline(status, line)) {
    if (line.starts_with("VmLck:") || line.starts_with("VmPin:")) {
      const auto begin = line.find_first_of("0123456789");
      require(begin != std::string::npos, "missing pinned memory counter");
      result[line.starts_with("VmLck:") ? 1 : 2] = std::stoull(line.substr(begin));
      ++fields;
    }
  }
  require(status.eof() && fields == 2, "cannot inspect pinned memory counters");
  return result;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    require(argc == 7, "usage: probe head|worker tcp|rdma LOCAL_IP PEER_IP PORT MODE");
    const std::string_view role = argv[1], transport = argv[2], port = argv[5];
    require(role == "head" || role == "worker", "invalid role");
    require(transport == "tcp" || transport == "rdma", "invalid transport");
    unsigned value{};
    const auto parsed = std::from_chars(port.data(), port.data() + port.size(), value);
    require(parsed.ec == std::errc{} && parsed.ptr == port.data() + port.size() &&
            value >= 1024 && value <= 65535, "invalid port");
    if (std::string_view(argv[6]) != "lifecycle")
      return run(role == "head", transport == "rdma", {argv[3], argv[4], static_cast<std::uint16_t>(value)}, argv[6]);
    require(value <= 65528, "lifecycle needs eight consecutive ports");
    std::array<std::uint64_t, 3> baseline{};
    for (unsigned cycle = 0; cycle < 8; ++cycle) {
      // Startup slack outside all timed RPCs; every cycle owns a NEW CM ID/QP.
      if (role == "head") std::this_thread::sleep_for(100ms);
      run(role == "head", transport == "rdma", {argv[3], argv[4], static_cast<std::uint16_t>(value + cycle)}, "normal");
      const auto current = resources();
      if (!cycle) baseline = current; // Provider first-use initialization is separate.
      require(current == baseline, "FD/pinned-memory count grows across peer lifecycles");
    }
    std::cout << "{\"eight_lifecycles_passed\":true,\"post_warm_fd_count\":" << baseline[0]
        << ",\"post_warm_vm_lck_kb\":" << baseline[1] << ",\"post_warm_vm_pin_kb\":" << baseline[2]
        << ",\"complete_driver_resource_ledger\":false}\n";
    require(std::cout.good(), "lifecycle probe receipt write failed");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "peer_rdma_probe_failed=" << e.what() << '\n'; return 1;
  }
}

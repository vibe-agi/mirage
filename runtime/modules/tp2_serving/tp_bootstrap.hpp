// Transport helpers of the TP collectives' bootstrap star, free of NCCL: the
// peer connect (with optional retry), authenticated frame send/receive over
// either Peer transport (the TCP expert_transport::PeerConnection or the RDMA
// expert_transport::RdmaPeer) and the bootstrap frame identity. Shared by the
// NCCL SpmdCollective (spmd_collective.hpp) and the NCCL-free SocketCollective
// (socket_collective.hpp); moved here unchanged from spmd_collective.hpp.
#pragma once

#include "tp2_link.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

namespace mirage::tp2_serving {

// Rank 0's connects to the listening followers: fail at once (the caller
// starts the followers first), or retry until the activation deadline (a
// follower may still be starting; the transport itself never retries).
enum class ConnectRetry : std::uint8_t { none, until_deadline };

namespace detail {

inline void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}
inline void require(bool condition, const std::string& why) {
  if (!condition) throw std::runtime_error(why);
}

template <class Peer>
std::unique_ptr<Peer> connect_once(bool server, const EndpointConfig& config,
                                   wire::Deadline deadline, const std::atomic_bool& cancelled,
                                   wire::FrameLimits limits) {
  if constexpr (std::is_constructible_v<Peer, bool, const wire::PeerEndpoint&, wire::Deadline,
                                        const std::atomic_bool&>) {
    static_cast<void>(limits);
    return std::make_unique<Peer>(server, config.endpoint, deadline, cancelled);
  } else {
    return std::make_unique<Peer>(server, config.endpoint.local_ip, config.endpoint.peer_ip,
                                  config.endpoint.port, limits, deadline, cancelled);
  }
}

template <class Peer>
std::unique_ptr<Peer> connect_peer(bool server, const EndpointConfig& config,
                                   wire::Deadline deadline, const std::atomic_bool& cancelled,
                                   wire::FrameLimits limits, ConnectRetry retry) {
  for (;;) {
    try {
      return connect_once<Peer>(server, config, deadline, cancelled, limits);
    } catch (const std::exception&) {
      if (server || retry == ConnectRetry::none ||
          std::chrono::steady_clock::now() >= deadline || cancelled.load())
        throw;
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
}

template <class Peer>
void send_frame(Peer& peer, const EndpointConfig& config, const wire::FrameHeader& header,
                std::span<const std::byte> payload, wire::FrameLimits limits,
                wire::Deadline deadline, const std::atomic_bool& cancelled) {
  wire::IoStatus status{};
  if constexpr (requires { peer.fd(); })
    status = wire::send_frame(peer.fd(), config.key, header, payload, limits, deadline, cancelled);
  else
    status = peer.send(config.key, header, payload, deadline, cancelled);
  require(status == wire::IoStatus::success, "TP2 bootstrap send failed");
}

template <class Peer>
wire::ReceivedFrame receive_frame(Peer& peer, const EndpointConfig& config,
                                  std::span<std::byte> payload, wire::FrameLimits limits,
                                  wire::Deadline deadline, const std::atomic_bool& cancelled) {
  wire::ReceivedFrame result;
  if constexpr (requires { peer.fd(); })
    result = wire::receive_frame(peer.fd(), config.key, payload, limits, deadline, cancelled);
  else
    result = peer.receive(config.key, payload, deadline, cancelled);
  require(result.status == wire::IoStatus::success, "TP2 bootstrap receive failed");
  return result;
}

inline wire::FrameHeader bootstrap_frame(wire::MessageKind kind, const EndpointConfig& config,
                                         std::uint64_t sequence, std::uint64_t position,
                                         bool data) {
  return {kind, config.deployment, config.connection, sequence, 0, position, 1, 0, 0,
          data ? 1U : 0U, data ? 6U : 0U, wire::RemoteStatus::success};
}

}  // namespace detail
}  // namespace mirage::tp2_serving

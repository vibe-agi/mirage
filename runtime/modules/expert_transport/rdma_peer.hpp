#pragma once
// Experimental Linux native RC SEND/RECV peer; NOT a POSIX socket/FD Adapter.
// No model logic, GPU memory, remote reads/writes, reconnect or TCP fallback.
#include "transport.hpp"
#include <memory>
#include <string_view>

namespace mirage::expert_transport {
class RdmaPeer final {
 public:
  // Activation only: explicit distinct RFC1918 IPv4 endpoints; port >= 1024.
  // Both immutable-capacity HOST buffers, MR, PD, RC QP and CQ exist before return.
  // CM connectivity is not authentication; callers still exchange and validate
  // the existing authenticated hello/ready and each request/response identity.
  RdmaPeer(bool server, std::string_view local_ip, std::string_view peer_ip,
           std::uint16_t port, FrameLimits, Deadline, const std::atomic_bool&);
  ~RdmaPeer();
  RdmaPeer(const RdmaPeer&) = delete;
  RdmaPeer& operator=(const RdmaPeer&) = delete;

  // Serialized calls only; no concurrent close. Failed operations poison/close
  // the peer, never retry an application frame. No allocation/registration here.
  // Immutable caller bytes are copied into owned TX staging; a matching SEND
  // completion retires local DMA, not remote authentication or execution.
  [[nodiscard]] IoStatus send(const Digest&, const FrameHeader&,
      std::span<const std::byte>, Deadline, const std::atomic_bool&) noexcept;
  // Unlike STREAM receive_frame, NIC first writes endpoint-owned, untrusted
  // ingress. After matching RECV completion, header/actual-length/bounds checks
  // precede reading body, then full HMAC precedes caller payload publication.
  // Failure makes all output untrusted; no successful frame/header is published.
  [[nodiscard]] ReceivedFrame receive(const Digest&, std::span<std::byte>,
      Deadline, const std::atomic_bool&) noexcept;
  // Owner-thread quiet idle wait; receive() still authenticates under its
  // finite operation deadline. Uses the same posted RX/MR and no extra buffer.
  [[nodiscard]] IoStatus wait_receive(const std::atomic_bool&) noexcept;
  // Synchronous NIC retirement BEFORE deregistration/free; idempotent. Fatal
  // cleanup failure must not free a buffer still accessible to hardware.
  void close() noexcept;
  [[nodiscard]] const char* device_name() const noexcept;
  [[nodiscard]] std::uint8_t port_number() const noexcept;
  // Cached from the established QP address vector, never inferred from env.
  [[nodiscard]] std::uint8_t gid_index() const noexcept;
  [[nodiscard]] std::size_t registered_bytes() const noexcept;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace mirage::expert_transport

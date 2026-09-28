#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mirage::expert_transport {

using Digest = std::array<std::byte, 32>;
using Deadline = std::chrono::steady_clock::time_point;

enum class MessageKind : std::uint32_t {
  hello = 1,
  ready = 2,
  execute = 3,
  result = 4,
  close = 5,
};

enum class RemoteStatus : std::uint32_t {
  success = 0,
  rejected = 1,
  execution_failed = 2,
};

enum class IoStatus : std::uint8_t {
  success,
  closed,
  timeout,
  cancelled,
  invalid_frame,
  authentication_failed,
  io_failure,
};

// Internal native execution protocol, not a wire C++ struct. All integers on
// wire are unsigned big-endian. No pointer, device handle, filename or offset
// into a weight pack is transmitted. Caller checks deployment/connection and
// request identity before any dispatch, and never reuses sequence after reset.
struct FrameHeader {
  MessageKind kind{MessageKind::hello};
  Digest deployment{};
  Digest connection{};
  std::uint64_t sequence{};
  std::uint64_t session_id{};
  std::uint64_t position{};
  std::uint32_t owner{};
  std::uint32_t node{};
  std::uint32_t domain{};
  std::uint32_t tokens{};
  std::uint32_t route_count{};
  RemoteStatus status{RemoteStatus::success};

  friend bool operator==(const FrameHeader&, const FrameHeader&) = default;
};

struct FrameLimits {
  std::size_t payload_bytes{};
  std::uint32_t routes{};
  std::uint32_t tokens{};
};

struct ReceivedFrame {
  IoStatus status{IoStatus::io_failure};
  FrameHeader header{};
  std::size_t payload_bytes{};
};

// Wire: magic[8] "MIRAGE01", version:u32=1, kind:u32, payload_bytes:u64,
// deployment[32], connection[32], sequence/session/position:u64 each,
// owner/node/domain/tokens/routes/status:u32 each, HMAC-SHA256[32].
// HMAC covers the preceding 136 bytes followed by the entire payload.
inline constexpr std::size_t wire_header_bytes = 168;

// Borrowed socket; activation calls this once. Do not change process SIGPIPE
// disposition. Runtime must close/quarantine it after ANY failed frame: partial
// transfers are not resumable at the frame boundary and are never retried.
[[nodiscard]] bool prepare_socket(int fd) noexcept;

// Shared nonzero 32-byte random key is supplied out-of-band during activation,
// never sent/logged by this module. HMAC authenticates, but does NOT encrypt;
// the first deployment remains confined to the explicit private interconnect.
// Caller owns fixed buffers; no heap allocation in these operations. A single
// absolute monotonic deadline covers header AND payload; cancellation is polled.
// One writer and one reader per connection direction. The FD must stay open
// and unreused for the call; send buffers must remain immutable until return.
[[nodiscard]] IoStatus send_frame(
    int fd, const Digest& key, const FrameHeader& header,
    std::span<const std::byte> payload, FrameLimits limits, Deadline deadline,
    const std::atomic_bool& cancelled) noexcept;

// An unsuccessful result makes all payload bytes untrusted/unusable. Bounds and
// enum validation occur before payload read; authentication precedes success.
[[nodiscard]] ReceivedFrame receive_frame(
    int fd, const Digest& key, std::span<std::byte> payload, FrameLimits limits,
    Deadline deadline, const std::atomic_bool& cancelled) noexcept;

}  // namespace mirage::expert_transport

#include "transport.hpp"
#include "frame_codec.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <type_traits>

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>

namespace mirage::expert_transport {
namespace {

constexpr std::size_t prefix_bytes = wire_header_bytes - Digest{}.size();
constexpr std::size_t hash_block_bytes = 64;
constexpr std::size_t chunk_bytes = 16 * 1024;
constexpr char magic[] = "MIRAGE01";
static_assert(prefix_bytes == 136);

IoStatus interrupted(Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  if (cancelled.load(std::memory_order_acquire)) return IoStatus::cancelled;
  return std::chrono::steady_clock::now() >= deadline ? IoStatus::timeout
                                                     : IoStatus::success;
}

bool valid_kind(MessageKind kind) noexcept {
  return kind >= MessageKind::hello && kind <= MessageKind::close;
}

bool valid_status(RemoteStatus status) noexcept {
  return status <= RemoteStatus::execution_failed;
}

bool valid_key(const Digest& key) noexcept {
  std::byte combined{};
  for (auto byte : key) combined |= byte;
  return combined != std::byte{};
}

bool valid_frame(const FrameHeader& header, std::uint64_t bytes,
                 FrameLimits limits) noexcept {
  return valid_kind(header.kind) && valid_status(header.status) &&
         header.tokens <= limits.tokens && header.route_count <= limits.routes &&
         bytes <= limits.payload_bytes &&
         bytes <= std::numeric_limits<std::size_t>::max() - wire_header_bytes &&
         bytes <= UINT64_MAX / 8 - hash_block_bytes - prefix_bytes;
}

bool stream_socket(int fd) noexcept {
  int type = 0;
  socklen_t bytes = sizeof(type);
  return ::getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &bytes) == 0 &&
         bytes == sizeof(type) && type == SOCK_STREAM;
}

bool prepared_socket(int fd) noexcept {
  const auto flags = ::fcntl(fd, F_GETFL);
  if (flags < 0 || !(flags & O_NONBLOCK) || !stream_socket(fd)) return false;
#if defined(__APPLE__)
  int no_sigpipe = 0;
  socklen_t bytes = sizeof(no_sigpipe);
  if (::getsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &no_sigpipe, &bytes) != 0 ||
      bytes != sizeof(no_sigpipe) || no_sigpipe != 1) return false;
#endif
  return true;
}

template <class Integer>
void store_be(std::byte* output, Integer value) noexcept {
  for (std::size_t i = 0; i < sizeof(value); ++i) {
    output[sizeof(value) - 1 - i] = static_cast<std::byte>(value & 0xffU);
    value >>= 8;
  }
}

template <class Integer>
Integer load_be(const std::byte* input) noexcept {
  Integer result{};
  for (std::size_t i = 0; i < sizeof(result); ++i)
    result = static_cast<Integer>((result << 8) | std::to_integer<unsigned>(input[i]));
  return result;
}

void encode(const FrameHeader& header, std::size_t bytes,
            std::array<std::byte, wire_header_bytes>& wire) noexcept {
  std::memcpy(wire.data(), magic, 8);
  store_be<std::uint32_t>(wire.data() + 8, 1);
  store_be(wire.data() + 12, static_cast<std::uint32_t>(header.kind));
  store_be<std::uint64_t>(wire.data() + 16, bytes);
  std::copy(header.deployment.begin(), header.deployment.end(), wire.begin() + 24);
  std::copy(header.connection.begin(), header.connection.end(), wire.begin() + 56);
  store_be(wire.data() + 88, header.sequence);
  store_be(wire.data() + 96, header.session_id);
  store_be(wire.data() + 104, header.position);
  store_be(wire.data() + 112, header.owner);
  store_be(wire.data() + 116, header.node);
  store_be(wire.data() + 120, header.domain);
  store_be(wire.data() + 124, header.tokens);
  store_be(wire.data() + 128, header.route_count);
  store_be(wire.data() + 132, static_cast<std::uint32_t>(header.status));
}

bool decode(const std::array<std::byte, wire_header_bytes>& wire,
            FrameHeader& header, std::uint64_t& bytes) noexcept {
  if (std::memcmp(wire.data(), magic, 8) != 0 ||
      load_be<std::uint32_t>(wire.data() + 8) != 1) return false;
  header.kind = static_cast<MessageKind>(load_be<std::uint32_t>(wire.data() + 12));
  bytes = load_be<std::uint64_t>(wire.data() + 16);
  std::copy_n(wire.begin() + 24, 32, header.deployment.begin());
  std::copy_n(wire.begin() + 56, 32, header.connection.begin());
  header.sequence = load_be<std::uint64_t>(wire.data() + 88);
  header.session_id = load_be<std::uint64_t>(wire.data() + 96);
  header.position = load_be<std::uint64_t>(wire.data() + 104);
  header.owner = load_be<std::uint32_t>(wire.data() + 112);
  header.node = load_be<std::uint32_t>(wire.data() + 116);
  header.domain = load_be<std::uint32_t>(wire.data() + 120);
  header.tokens = load_be<std::uint32_t>(wire.data() + 124);
  header.route_count = load_be<std::uint32_t>(wire.data() + 128);
  header.status = static_cast<RemoteStatus>(load_be<std::uint32_t>(wire.data() + 132));
  return true;
}

template <bool Sending>
IoStatus transfer(int fd,
                  std::span<std::conditional_t<Sending, const std::byte, std::byte>> bytes,
                  Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  std::size_t done = 0;
  while (done < bytes.size()) {
    auto status = interrupted(deadline, cancelled);
    if (status != IoStatus::success) return status;
    const auto count = std::min(bytes.size() - done, chunk_bytes);
    ssize_t transferred;
    if constexpr (Sending) {
#if defined(__linux__)
      constexpr int flags = MSG_DONTWAIT | MSG_NOSIGNAL;
#else
      constexpr int flags = MSG_DONTWAIT;
#endif
      transferred = ::send(fd, bytes.data() + done, count, flags);
    } else {
      transferred = ::recv(fd, bytes.data() + done, count, MSG_DONTWAIT);
    }
    if (transferred > 0) {
      done += static_cast<std::size_t>(transferred);
      continue;
    }
    if (transferred == 0) return IoStatus::closed;
    if (errno == EINTR) continue;
    if (errno == EPIPE || errno == ECONNRESET || errno == ENOTCONN)
      return IoStatus::closed;
    if (errno != EAGAIN && errno != EWOULDBLOCK) return IoStatus::io_failure;

    // A single deadline includes all short transfers and the payload. Never
    // restart its budget; bound each wait so cancellation remains observable.
    const auto now = std::chrono::steady_clock::now();
    if (cancelled.load(std::memory_order_acquire)) return IoStatus::cancelled;
    if (now >= deadline) return IoStatus::timeout;
    const auto remaining = deadline - now;
    const auto quantum = std::chrono::duration_cast<Deadline::duration>(
        std::chrono::milliseconds(25));
    const auto wait = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::min(remaining, quantum));
    // Floor to milliseconds: poll must not sleep beyond the absolute deadline.
    pollfd item{fd, static_cast<short>(Sending ? POLLOUT : POLLIN), 0};
    const auto result = ::poll(&item, 1, static_cast<int>(wait.count()));
    if (result < 0 && errno != EINTR) return IoStatus::io_failure;
    if (result > 0 && (item.revents & POLLNVAL)) return IoStatus::io_failure;
    // HUP may accompany unread data; recv, not poll, decides whether it is EOF.
  }
  return interrupted(deadline, cancelled);
}

IoStatus hash_bytes(mirage::detail::Sha256& digest,
                    std::span<const std::byte> bytes, Deadline deadline,
                    const std::atomic_bool& cancelled) noexcept {
  for (std::size_t done = 0; done < bytes.size();) {
    const auto status = interrupted(deadline, cancelled);
    if (status != IoStatus::success) return status;
    const auto count = std::min(bytes.size() - done, chunk_bytes);
    digest.update(bytes.data() + done, count);
    done += count;
  }
  return interrupted(deadline, cancelled);
}

bool equal_tag(const Digest& expected, const std::byte* received) noexcept {
  // Fixed 32 loads/comparisons; no mismatch-dependent early exit or memcmp.
  volatile unsigned difference = 0;
  for (std::size_t i = 0; i < expected.size(); ++i)
    difference = difference | std::to_integer<unsigned>(expected[i] ^ received[i]);
  return difference == 0;
}

}  // namespace

namespace detail {

// Internal test seam for RFC 4231 vectors; not part of the transport Interface.
IoStatus hmac_sha256(const Digest& key, std::span<const std::byte> prefix,
                     std::span<const std::byte> payload, Digest& tag,
                     Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  if (!valid_key(key)) return IoStatus::authentication_failed;
  constexpr auto maximum = UINT64_MAX / 8 - hash_block_bytes;
  if (prefix.size() > maximum || payload.size() > maximum - prefix.size() ||
      (!prefix.empty() && prefix.data() == nullptr) ||
      (!payload.empty() && payload.data() == nullptr)) return IoStatus::invalid_frame;
  auto status = interrupted(deadline, cancelled);
  if (status != IoStatus::success) return status;
  std::array<std::byte, hash_block_bytes> pad{};
  for (std::size_t i = 0; i < pad.size(); ++i)
    pad[i] = (i < key.size() ? key[i] : std::byte{}) ^ std::byte{0x36};
  mirage::detail::Sha256 inner;
  inner.update(pad.data(), pad.size());
  status = hash_bytes(inner, prefix, deadline, cancelled);
  if (status != IoStatus::success) return status;
  status = hash_bytes(inner, payload, deadline, cancelled);
  if (status != IoStatus::success) return status;
  const auto inner_tag = inner.finish();
  for (auto& byte : pad) byte ^= std::byte{0x36 ^ 0x5c};
  mirage::detail::Sha256 outer;
  outer.update(pad.data(), pad.size());
  outer.update(inner_tag.data(), inner_tag.size());
  const auto result = outer.finish();
  status = interrupted(deadline, cancelled);
  if (status == IoStatus::success) tag = result;
  return status;
}

IoStatus seal_header(const Digest& key, const FrameHeader& header,
                     std::span<const std::byte> payload, FrameLimits limits,
                     WireHeader& wire, Deadline deadline,
                     const std::atomic_bool& cancelled) noexcept {
  if (!valid_frame(header, payload.size(), limits) ||
      (!payload.empty() && payload.data() == nullptr)) return IoStatus::invalid_frame;
  encode(header, payload.size(), wire);
  Digest tag{};
  const auto status = hmac_sha256(key, {wire.data(), prefix_bytes}, payload, tag,
                                  deadline, cancelled);
  if (status == IoStatus::success)
    std::copy(tag.begin(), tag.end(), wire.begin() + prefix_bytes);
  return status;
}

bool admit_header(const WireHeader& wire, FrameLimits limits, std::size_t capacity,
                  FrameHeader& header, std::size_t& payload_bytes) noexcept {
  FrameHeader parsed;
  std::uint64_t bytes{};
  if (!decode(wire, parsed, bytes) || !valid_frame(parsed, bytes, limits) ||
      bytes > capacity) return false;
  header = parsed;
  payload_bytes = static_cast<std::size_t>(bytes);
  return true;
}

IoStatus authenticate_body(const Digest& key, const WireHeader& wire,
                           std::span<const std::byte> body, Deadline deadline,
                           const std::atomic_bool& cancelled) noexcept {
  Digest tag{};
  const auto status = hmac_sha256(key, {wire.data(), prefix_bytes}, body, tag,
                                  deadline, cancelled);
  if (status != IoStatus::success) return status;
  return equal_tag(tag, wire.data() + prefix_bytes) ? IoStatus::success
                                                 : IoStatus::authentication_failed;
}

}  // namespace detail

bool prepare_socket(int fd) noexcept {
  if (!stream_socket(fd)) return false;
  int flags;
  do { flags = ::fcntl(fd, F_GETFL); } while (flags < 0 && errno == EINTR);
  if (flags < 0) return false;
#if defined(__APPLE__)
  const int enabled = 1;
  if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled)) != 0)
    return false;
#endif
  int result;
  do { result = ::fcntl(fd, F_SETFL, flags | O_NONBLOCK); }
  while (result < 0 && errno == EINTR);
  return result == 0;
}

IoStatus send_frame(int fd, const Digest& key, const FrameHeader& header,
                    std::span<const std::byte> payload, FrameLimits limits,
                    Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  if (!valid_frame(header, payload.size(), limits) ||
      (!payload.empty() && payload.data() == nullptr)) return IoStatus::invalid_frame;
  if (!valid_key(key)) return IoStatus::authentication_failed;
  const auto initial = interrupted(deadline, cancelled);
  if (initial != IoStatus::success) return initial;
  if (!prepared_socket(fd)) return IoStatus::io_failure;
  std::array<std::byte, wire_header_bytes> wire{};
  auto status = detail::seal_header(key, header, payload, limits, wire, deadline, cancelled);
  if (status != IoStatus::success) return status;
  status = transfer<true>(fd, wire, deadline, cancelled);
  if (status != IoStatus::success) return status;
  return transfer<true>(fd, payload, deadline, cancelled);
}

ReceivedFrame receive_frame(int fd, const Digest& key, std::span<std::byte> payload,
                            FrameLimits limits, Deadline deadline,
                            const std::atomic_bool& cancelled) noexcept {
  if (!valid_key(key)) return {IoStatus::authentication_failed};
  const auto initial = interrupted(deadline, cancelled);
  if (initial != IoStatus::success) return {initial};
  if (!prepared_socket(fd)) return {IoStatus::io_failure};
  std::array<std::byte, wire_header_bytes> wire{};
  auto status = transfer<false>(fd, wire, deadline, cancelled);
  if (status != IoStatus::success) return {status};
  FrameHeader header;
  std::size_t bytes = 0;
  if (!detail::admit_header(wire, limits, payload.size(), header, bytes) ||
      (bytes != 0 && payload.data() == nullptr))
    return {IoStatus::invalid_frame};
  const auto size = static_cast<std::size_t>(bytes);
  const auto body = payload.first(size);
  status = transfer<false>(fd, body, deadline, cancelled);
  if (status != IoStatus::success) return {status};
  status = detail::authenticate_body(key, wire, body, deadline, cancelled);
  if (status != IoStatus::success) return {status};
  return {IoStatus::success, header, size};
}

}  // namespace mirage::expert_transport

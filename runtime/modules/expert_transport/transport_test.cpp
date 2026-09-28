#include "transport.hpp"
#include "frame_codec.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
thread_local bool count_allocations = false;
thread_local std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
  if (count_allocations) ++allocations;
  void* pointer = nullptr;
  if (alignment == 0) pointer = std::malloc(bytes == 0 ? 1 : bytes);
  else if (::posix_memalign(&pointer, alignment, bytes == 0 ? 1 : bytes) != 0)
    pointer = nullptr;
  if (!pointer) throw std::bad_alloc();
  return pointer;
}
}  // namespace

void* operator new(std::size_t bytes) { return allocate(bytes); }
void* operator new[](std::size_t bytes) { return allocate(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  return allocate(bytes, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return allocate(bytes, static_cast<std::size_t>(alignment));
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

namespace mirage::expert_transport::detail {
IoStatus hmac_sha256(const Digest&, std::span<const std::byte>,
                     std::span<const std::byte>, Digest&, Deadline,
                     const std::atomic_bool&) noexcept;
}

namespace {
using namespace mirage::expert_transport;
using namespace std::chrono_literals;
const std::atomic_bool not_cancelled{false};
constexpr FrameLimits limits{65536, 16, 16};
constexpr std::array<std::byte, 5> body{
    std::byte{0}, std::byte{1}, std::byte{0x80}, std::byte{0xff}, std::byte{4}};
using Wire = std::array<std::byte, wire_header_bytes + body.size()>;

void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "expert_transport test: %s\n", message);
    std::exit(1);
  }
}

template <class Function>
auto without_heap(Function function) {
  allocations = 0;
  count_allocations = true;
  auto result = function();
  count_allocations = false;
  require(allocations == 0, "transport allocated C++ heap storage");
  return result;
}

Deadline later() { return std::chrono::steady_clock::now() + 3s; }

Digest key() {
  Digest result{};
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = static_cast<std::byte>(i + 1);
  return result;
}

FrameHeader header() {
  FrameHeader value;
  value.kind = MessageKind::execute;
  for (std::size_t i = 0; i < 32; ++i) {
    value.deployment[i] = static_cast<std::byte>(0xa0 + i);
    value.connection[i] = static_cast<std::byte>(0xc0 + i);
  }
  value.sequence = 0x0102030405060708;
  value.session_id = 0x1112131415161718;
  value.position = 0x2122232425262728;
  value.owner = 0x31323334;
  value.node = 0x41424344;
  value.domain = 0x51525354;
  value.tokens = 2;
  value.route_count = 3;
  return value;
}

struct Pair {
  int descriptors[2]{-1, -1};
  explicit Pair(bool tcp = false, bool prepared = true) {
    if (!tcp) {
      require(::socketpair(AF_UNIX, SOCK_STREAM, 0, descriptors) == 0, "socketpair");
    } else {
      const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
      require(listener >= 0, "TCP listener");
      sockaddr_in address{};
      address.sin_family = AF_INET;
      address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      require(::bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0 &&
                  ::listen(listener, 1) == 0, "TCP bind/listen");
      socklen_t bytes = sizeof(address);
      require(::getsockname(listener, reinterpret_cast<sockaddr*>(&address), &bytes) == 0,
              "TCP assigned port");
      descriptors[0] = ::socket(AF_INET, SOCK_STREAM, 0);
      require(descriptors[0] >= 0 &&
                  ::connect(descriptors[0], reinterpret_cast<sockaddr*>(&address), bytes) == 0,
              "TCP connect");
      descriptors[1] = ::accept(listener, nullptr, nullptr);
      require(descriptors[1] >= 0 && ::close(listener) == 0, "TCP accept");
    }
    if (prepared) {
      for (int fd : descriptors)
        require(prepare_socket(fd) && (::fcntl(fd, F_GETFL) & O_NONBLOCK), "prepare socket");
    }
  }
  ~Pair() { for (int fd : descriptors) if (fd >= 0) ::close(fd); }
  Pair(const Pair&) = delete;
  Pair& operator=(const Pair&) = delete;
  void close(std::size_t i) {
    require(::close(descriptors[i]) == 0, "close peer");
    descriptors[i] = -1;
  }
  int operator[](std::size_t i) const { return descriptors[i]; }
};

void raw_write(int fd, std::span<const std::byte> bytes) {
  const auto deadline = later();
  std::size_t done = 0;
  while (done < bytes.size()) {
#if defined(__linux__)
    constexpr int flags = MSG_DONTWAIT | MSG_NOSIGNAL;
#else
    constexpr int flags = MSG_DONTWAIT;
#endif
    const auto count = ::send(fd, bytes.data() + done, bytes.size() - done, flags);
    if (count > 0) { done += static_cast<std::size_t>(count); continue; }
    require(count < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK),
            "raw send");
    require(std::chrono::steady_clock::now() < deadline, "raw send timed out");
    pollfd item{fd, POLLOUT, 0};
    static_cast<void>(::poll(&item, 1, 5));
  }
}

void raw_read(int fd, std::span<std::byte> bytes) {
  std::size_t done = 0;
  while (done < bytes.size()) {
    const auto count = ::recv(fd, bytes.data() + done, bytes.size() - done, MSG_DONTWAIT);
    require(count > 0, "raw read of already-sent bytes");
    done += static_cast<std::size_t>(count);
  }
}

Wire encoded_frame() {
  Pair pair;
  require(without_heap([&] { return send_frame(pair[0], key(), header(), body, limits,
                                              later(), not_cancelled); }) == IoStatus::success,
          "encode/send frame");
  Wire result{};
  raw_read(pair[1], result);
  return result;
}

void rfc4231() {
  // RFC 4231 sections 4.2/4.3/4.4. Padding their shorter keys with zeros to
  // 32 bytes preserves the HMAC 64-byte block key; these are not SHA digests.
  constexpr std::array<std::string_view, 3> expected{
      "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
      "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
      "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"};
  const std::array<std::string_view, 2> messages{"Hi There", "what do ya want for nothing?"};
  std::array<std::byte, 50> repeated{};
  repeated.fill(std::byte{0xdd});
  for (std::size_t test = 0; test < expected.size(); ++test) {
    Digest secret{};
    if (test == 1) std::memcpy(secret.data(), "Jefe", 4);
    else std::fill_n(secret.begin(), 20, test == 0 ? std::byte{0x0b} : std::byte{0xaa});
    const auto message = test == 2 ? std::span<const std::byte>(repeated)
        : std::as_bytes(std::span(messages[test].data(), messages[test].size()));
    Digest tag{};
    require(without_heap([&] {
      return detail::hmac_sha256(secret, message.first(3), message.subspan(3), tag,
                                 later(), not_cancelled);
    }) == IoStatus::success, "RFC HMAC status");
    constexpr char digits[] = "0123456789abcdef";
    for (std::size_t i = 0; i < tag.size(); ++i) {
      const auto byte = std::to_integer<unsigned>(tag[i]);
      require(expected[test][i * 2] == digits[byte >> 4] &&
                  expected[test][i * 2 + 1] == digits[byte & 15], "RFC HMAC known vector");
    }
  }
}

void normal_and_layout() {
  for (bool tcp : {false, true}) {
    Pair pair(tcp);
    for (bool empty : {false, true}) {
      const auto payload = empty ? std::span<const std::byte>{} : std::span<const std::byte>(body);
      require(without_heap([&] { return send_frame(pair[0], key(), header(), payload,
                                                  limits, later(), not_cancelled); }) == IoStatus::success,
              "normal send");
      std::array<std::byte, 16> received{};
      received.fill(std::byte{0x55});
      const auto result = without_heap([&] {
        return receive_frame(pair[1], key(), received, limits, later(), not_cancelled);
      });
      require(result.status == IoStatus::success && result.header == header() &&
                  result.payload_bytes == payload.size() &&
                  std::equal(payload.begin(), payload.end(), received.begin()) &&
                  received[payload.size()] == std::byte{0x55}, "normal receive/bounds");
    }
  }
  const auto wire = encoded_frame();
  require(std::memcmp(wire.data(), "MIRAGE01", 8) == 0 && wire[11] == std::byte{1} &&
              wire[15] == std::byte{3} && wire[23] == std::byte{5}, "wire prefix");
  for (std::size_t i : {8U, 9U, 10U, 12U, 13U, 14U, 16U, 17U, 18U, 19U, 20U, 21U, 22U})
    require(wire[i] == std::byte{}, "wire integer leading bytes");
  for (std::size_t i = 0; i < 32; ++i)
    require(wire[24 + i] == static_cast<std::byte>(0xa0 + i) &&
                wire[56 + i] == static_cast<std::byte>(0xc0 + i), "wire digest offsets");
  for (std::size_t i = 0; i < 24; ++i)
    require(wire[88 + i] == static_cast<std::byte>(1 + (i / 8) * 16 + i % 8),
            "wire uint64 big endian");
  for (std::size_t i = 0; i < 12; ++i)
    require(wire[112 + i] == static_cast<std::byte>(0x31 + (i / 4) * 16 + i % 4),
            "wire uint32 big endian");
  require(wire[127] == std::byte{2} && wire[131] == std::byte{3} &&
              wire[135] == std::byte{} && std::equal(body.begin(), body.end(), wire.begin() + 168),
          "wire suffix/payload offsets");
}

void authentication_and_bounds() {
  const auto wire = encoded_frame();
  for (std::size_t offset : {15U, 23U, 24U, 55U, 56U, 87U, 88U, 96U, 104U,
                             115U, 119U, 123U, 127U, 131U, 135U, 136U, 167U, 168U, 172U}) {
    Pair pair;
    auto changed = wire;
    changed[offset] ^= std::byte{1};
    raw_write(pair[0], changed);
    std::array<std::byte, 8> received{};
    const auto result = without_heap([&] {
      return receive_frame(pair[1], key(), received, limits, later(), not_cancelled);
    });
    require(result.status == IoStatus::authentication_failed && result.payload_bytes == 0,
            "metadata/tag/payload tamper accepted");
    require(::fcntl(pair[1], F_GETFD) >= 0, "receive closed borrowed socket");
    // The failed frame's socket is quarantined by Pair destruction, never reused.
  }
  {
    Pair pair;
    raw_write(pair[0], wire);
    auto wrong = key();
    wrong[0] ^= std::byte{1};
    std::array<std::byte, 8> received{};
    require(without_heap([&] { return receive_frame(pair[1], wrong, received, limits,
                                                   later(), not_cancelled); }).status ==
                IoStatus::authentication_failed, "wrong key accepted");
  }
  for (unsigned test = 0; test < 9; ++test) {
    Pair pair;
    auto changed = wire;
    auto bounded = limits;
    std::array<std::byte, 8> received{};
    auto destination = std::span<std::byte>(received);
    if (test == 0) changed[0] ^= std::byte{1};
    if (test == 1) changed[11] = std::byte{2};
    if (test == 2) changed[15] = std::byte{6};
    if (test == 3) changed[135] = std::byte{3};
    if (test == 4) bounded.payload_bytes = body.size() - 1;
    if (test == 5) bounded.tokens = 1;
    if (test == 6) bounded.routes = 2;
    if (test == 7) {
      std::fill(changed.begin() + 16, changed.begin() + 24, std::byte{0xff});
      bounded.payload_bytes = std::numeric_limits<std::size_t>::max();
    }
    if (test == 8) destination = destination.first(body.size() - 1);
    raw_write(pair[0], changed);
    require(without_heap([&] { return receive_frame(pair[1], key(), destination, bounded,
                                                   later(), not_cancelled); }).status ==
                IoStatus::invalid_frame, "invalid header/cap accepted");
    std::array<std::byte, body.size()> unread{};
    raw_read(pair[1], unread);
    require(unread == body, "payload consumed before header/cap validation");
  }
  for (unsigned test = 0; test < 5; ++test) {
    Pair pair;
    auto invalid = header();
    auto bounded = limits;
    if (test == 0) invalid.kind = static_cast<MessageKind>(0);
    if (test == 1) invalid.status = static_cast<RemoteStatus>(3);
    if (test == 2) bounded.payload_bytes = 4;
    if (test == 3) bounded.routes = 2;
    if (test == 4) bounded.tokens = 1;
    require(without_heap([&] { return send_frame(pair[0], key(), invalid, body, bounded,
                                                later(), not_cancelled); }) == IoStatus::invalid_frame,
            "invalid send frame accepted");
    std::byte marker{};
    require(::recv(pair[1], &marker, 1, MSG_DONTWAIT) < 0 &&
                (errno == EAGAIN || errno == EWOULDBLOCK), "invalid send wrote data");
  }
}

void shared_codec() {
  detail::WireHeader wire{};
  require(without_heap([&] { return detail::seal_header(key(), header(), body,
      limits, wire, later(), not_cancelled); }) == IoStatus::success, "shared header seal");
  const auto streamed = encoded_frame();
  require(std::equal(wire.begin(), wire.end(), streamed.begin()), "STREAM/shared header differ");
  FrameHeader admitted{};
  std::size_t bytes = 0;
  require(detail::admit_header(wire, limits, body.size(), admitted, bytes) &&
          admitted == header() && bytes == body.size(), "shared header admission");
  require(without_heap([&] { return detail::authenticate_body(key(), wire, body,
      later(), not_cancelled); }) == IoStatus::success, "shared body authentication");
  for (bool bad_version : {false, true}) {
    auto bad = wire;
    if (bad_version) bad[11] = std::byte{2};
    admitted = {}; bytes = 123;
    require(!detail::admit_header(bad, limits, bad_version ? body.size() : 0, admitted, bytes) &&
            admitted == FrameHeader{} && bytes == 123, "failed admission changed outputs");
  }
  wire.back() ^= std::byte{1};
  require(detail::admit_header(wire, limits, body.size(), admitted, bytes),
          "header admission wrongly claims authentication");
  require(detail::authenticate_body(key(), wire, body, later(), not_cancelled) ==
          IoStatus::authentication_failed, "shared codec accepted bad MAC");
  const std::atomic_bool cancelled{true};
  require(detail::authenticate_body(key(), wire, body, later(), cancelled) == IoStatus::cancelled,
          "shared authentication ignored cancel");
}

void fragmentation_and_eof() {
  const auto wire = encoded_frame();
  {
    Pair pair;
    std::thread writer([&] {
      for (std::size_t offset = 0; offset < wire.size(); offset += 7) {
        raw_write(pair[0], std::span(wire).subspan(offset, std::min(std::size_t{7}, wire.size() - offset)));
        std::this_thread::sleep_for(1ms);
      }
      require(::shutdown(pair[0], SHUT_WR) == 0, "fragmented shutdown");
    });
    std::array<std::byte, 8> received{};
    const auto result = without_heap([&] {
      return receive_frame(pair[1], key(), received, limits, later(), not_cancelled);
    });
    writer.join();
    require(result.status == IoStatus::success && result.header == header() &&
                std::equal(body.begin(), body.end(), received.begin()), "fragmented frame");
  }
  for (std::size_t bytes : {0U, 1U, 167U, 168U, 172U}) {
    Pair pair;
    raw_write(pair[0], std::span(wire).first(bytes));
    require(::shutdown(pair[0], SHUT_WR) == 0, "truncated shutdown");
    std::array<std::byte, 8> received{};
    require(without_heap([&] { return receive_frame(pair[1], key(), received, limits,
                                                   later(), not_cancelled); }).status == IoStatus::closed,
            "truncated/EOF frame accepted");
  }
}

void deadlines_and_cancellation() {
  const auto wire = encoded_frame();
  for (bool already_cancelled : {false, true}) {
    Pair pair;
    const std::atomic_bool cancelled{already_cancelled};
    const auto deadline = already_cancelled ? later() : std::chrono::steady_clock::now() - 1ms;
    const auto expected = already_cancelled ? IoStatus::cancelled : IoStatus::timeout;
    std::array<std::byte, 8> received{};
    require(without_heap([&] { return send_frame(pair[0], key(), header(), body, limits,
                                                deadline, cancelled); }) == expected,
            "send ignored initial cancel/deadline");
    require(without_heap([&] { return receive_frame(pair[1], key(), received, limits,
                                                   deadline, cancelled); }).status == expected,
            "receive ignored initial cancel/deadline");
  }
  {
    Pair pair;
    std::array<std::byte, 8> received{};
    require(without_heap([&] { return receive_frame(pair[1], key(), received, limits,
        std::chrono::steady_clock::now() + 20ms, not_cancelled); }).status == IoStatus::timeout,
        "empty receive did not time out");
  }
  {
    Pair pair;
    std::atomic_bool header_sent{false};
    const auto deadline = std::chrono::steady_clock::now() + 200ms;
    std::thread writer([&] {
      std::this_thread::sleep_for(120ms);
      raw_write(pair[0], std::span(wire).first(wire_header_bytes));
      header_sent.store(true);
      std::this_thread::sleep_for(160ms);
      raw_write(pair[0], std::span(wire).subspan(wire_header_bytes));
    });
    std::array<std::byte, 8> received{};
    const auto result = without_heap([&] {
      return receive_frame(pair[1], key(), received, limits, deadline, not_cancelled);
    });
    const bool did_receive_header = header_sent.load();
    writer.join();
    require(result.status == IoStatus::timeout && did_receive_header,
            "header completion restarted payload deadline");
  }
  {
    Pair pair;
    std::atomic_bool cancelled{false};
    std::thread cancel([&] { std::this_thread::sleep_for(40ms); cancelled.store(true); });
    std::array<std::byte, 8> received{};
    const auto begin = std::chrono::steady_clock::now();
    const auto result = without_heap([&] {
      return receive_frame(pair[1], key(), received, limits, later(), cancelled);
    });
    cancel.join();
    require(result.status == IoStatus::cancelled &&
                std::chrono::steady_clock::now() - begin < 500ms, "receive cancellation");
  }
}

void backpressure() {
  std::array<std::byte, 65536> large{};
  for (std::size_t i = 0; i < large.size(); ++i) large[i] = static_cast<std::byte>(i);
  for (bool timeout : {false, true}) {
    Pair pair;
    const int small = 1024;
    require(::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)) == 0,
            "set bounded send buffer");
    if (timeout) {
      require(without_heap([&] { return send_frame(pair[0], key(), header(), large, limits,
          std::chrono::steady_clock::now() + 150ms, not_cancelled); }) == IoStatus::timeout,
          "backpressured send did not time out");
      std::array<std::byte, 8> prefix{};
      raw_read(pair[1], prefix);
      require(std::memcmp(prefix.data(), "MIRAGE01", 8) == 0,
              "send timeout occurred before exercising socket backpressure");
    } else {
      std::array<std::byte, 65536> received{};
      ReceivedFrame result;
      std::thread reader([&] {
        std::this_thread::sleep_for(20ms);
        result = without_heap([&] {
          return receive_frame(pair[1], key(), received, limits, later(), not_cancelled);
        });
      });
      const auto sent = without_heap([&] {
        return send_frame(pair[0], key(), header(), large, limits, later(), not_cancelled);
      });
      reader.join();
      require(sent == IoStatus::success && result.status == IoStatus::success &&
                  result.payload_bytes == large.size() && received == large, "short-write recovery");
    }
  }
  {
    Pair pair;
    const int small = 1024;
    require(::setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &small, sizeof(small)) == 0,
            "set cancellation send buffer");
    std::atomic_bool cancelled{false};
    std::thread cancel([&] { std::this_thread::sleep_for(80ms); cancelled.store(true); });
    const auto begin = std::chrono::steady_clock::now();
    const auto result = without_heap([&] {
      return send_frame(pair[0], key(), header(), large, limits, later(), cancelled);
    });
    cancel.join();
    require(result == IoStatus::cancelled &&
                std::chrono::steady_clock::now() - begin < 500ms, "send cancellation");
    std::array<std::byte, 8> prefix{};
    raw_read(pair[1], prefix);
    require(std::memcmp(prefix.data(), "MIRAGE01", 8) == 0,
            "send cancellation did not exercise socket backpressure");
  }
}

volatile sig_atomic_t signal_count = 0;
void interrupt_poll(int) { signal_count = signal_count + 1; }

void eintr() {
  // Only this isolated test process installs/restores SIGUSR1. The module never
  // changes any process signal handler; SIGPIPE disposition is checked below.
  struct sigaction action{}, prior{};
  action.sa_handler = interrupt_poll;
  require(sigemptyset(&action.sa_mask) == 0 && ::sigaction(SIGUSR1, &action, &prior) == 0,
          "install test interruption");
  Pair pair;
  const auto wire = encoded_frame();
  const auto target = ::pthread_self();
  std::thread writer([&] {
    std::this_thread::sleep_for(20ms);
    require(::pthread_kill(target, SIGUSR1) == 0, "interrupt receive poll");
    std::this_thread::sleep_for(20ms);
    raw_write(pair[0], wire);
  });
  std::array<std::byte, 8> received{};
  const auto result = without_heap([&] {
    return receive_frame(pair[1], key(), received, limits, later(), not_cancelled);
  });
  writer.join();
  require(::sigaction(SIGUSR1, &prior, nullptr) == 0, "restore test signal handler");
  require(signal_count > 0 && result.status == IoStatus::success, "EINTR recovery");
}

void invalid_fd_key_and_closed_peer() {
  require(!prepare_socket(-1), "invalid fd prepared");
  const int ordinary = ::open("/dev/null", O_RDONLY);
  require(ordinary >= 0 && !prepare_socket(ordinary) && ::fcntl(ordinary, F_GETFD) >= 0,
          "ordinary FD accepted/closed");
  require(::close(ordinary) == 0, "close ordinary FD");
  int datagrams[2];
  require(::socketpair(AF_UNIX, SOCK_DGRAM, 0, datagrams) == 0 &&
              !prepare_socket(datagrams[0]), "datagram accepted");
  require(::close(datagrams[0]) == 0 && ::close(datagrams[1]) == 0, "close datagrams");
  {
    Pair pair(false, false);
    std::array<std::byte, 8> received{};
    require(without_heap([&] { return receive_frame(pair[1], key(), received, limits,
                                                   later(), not_cancelled); }).status == IoStatus::io_failure,
            "unprepared blocking socket accepted");
  }
  {
    Pair pair;
    std::array<std::byte, 8> received{};
    const Digest zero{};
    require(without_heap([&] { return send_frame(pair[0], zero, header(), body, limits,
                                                later(), not_cancelled); }) == IoStatus::authentication_failed,
            "zero send key accepted");
    require(without_heap([&] { return receive_frame(pair[1], zero, received, limits,
                                                   later(), not_cancelled); }).status == IoStatus::authentication_failed,
            "zero receive key accepted");
  }
  {
    Pair pair;
    pair.close(1);
    require(without_heap([&] { return send_frame(pair[0], key(), header(), body, limits,
                                                later(), not_cancelled); }) == IoStatus::closed,
            "closed peer/SIGPIPE");
    require(::fcntl(pair[0], F_GETFD) >= 0, "send closed borrowed socket");
  }
  std::array<std::byte, 8> received{};
  require(without_heap([&] { return send_frame(-1, key(), header(), body, limits,
                                              later(), not_cancelled); }) == IoStatus::io_failure,
          "invalid send fd accepted");
  require(without_heap([&] { return receive_frame(-1, key(), received, limits,
                                                 later(), not_cancelled); }).status == IoStatus::io_failure,
          "invalid receive fd accepted");
}

}  // namespace

int main() {
  struct sigaction before{}, after{};
  require(::sigaction(SIGPIPE, nullptr, &before) == 0, "read SIGPIPE disposition");
  rfc4231();
  normal_and_layout();
  authentication_and_bounds();
  shared_codec();
  fragmentation_and_eof();
  deadlines_and_cancellation();
  backpressure();
  eintr();
  invalid_fd_key_and_closed_peer();
  require(::sigaction(SIGPIPE, nullptr, &after) == 0 &&
              before.sa_handler == after.sa_handler && before.sa_flags == after.sa_flags,
          "transport changed global SIGPIPE disposition");
  for (int signal = 1; signal < NSIG; ++signal)
    require(sigismember(&before.sa_mask, signal) == sigismember(&after.sa_mask, signal),
            "transport changed SIGPIPE mask");
  std::puts("expert_transport: RFC4231 x3, framing/socketpair/TCP, bounds/authentication, "
            "fragmentation/EOF, deadline/cancel/backpressure/EINTR/SIGPIPE, C++ no-heap PASS");
}

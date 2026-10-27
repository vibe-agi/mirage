#include "peer_connection.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace mirage::expert_transport {
namespace {
using Clock = std::chrono::steady_clock;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Fd final {
  int value{-1};
  explicit Fd(const int fd) : value(fd) {}
  ~Fd() {
    if (value >= 0) ::close(value);
  }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};

bool nonzero(const Digest& value) noexcept {
  std::byte combined{};
  for (const auto byte : value) combined |= byte;
  return combined != std::byte{};
}

bool unchanged(const struct stat& left, const struct stat& right) noexcept {
#if defined(__APPLE__)
  const auto left_mtime = left.st_mtimespec;
  const auto right_mtime = right.st_mtimespec;
  const auto left_ctime = left.st_ctimespec;
  const auto right_ctime = right.st_ctimespec;
#else
  const auto left_mtime = left.st_mtim;
  const auto right_mtime = right.st_mtim;
  const auto left_ctime = left.st_ctim;
  const auto right_ctime = right.st_ctim;
#endif
  return left.st_dev == right.st_dev && left.st_ino == right.st_ino &&
         left.st_size == right.st_size && left.st_mode == right.st_mode &&
         left.st_uid == right.st_uid && left.st_gid == right.st_gid &&
         left.st_nlink == right.st_nlink &&
         left_mtime.tv_sec == right_mtime.tv_sec &&
         left_mtime.tv_nsec == right_mtime.tv_nsec &&
         left_ctime.tv_sec == right_ctime.tv_sec &&
         left_ctime.tv_nsec == right_ctime.tv_nsec;
}

std::filesystem::path checked_path(const std::filesystem::path& input) {
  require(!input.empty() && input.native().find('\0') == std::string::npos,
          "Peer file path is empty or contains NUL");
  for (const auto& component : input) {
    require(component != "..", "Peer file path traversal rejected");
  }
  const auto absolute = std::filesystem::absolute(input);
  std::filesystem::path prefix;
  for (const auto& component : absolute) {
    prefix /= component;
    struct stat item {};
    require(::lstat(prefix.c_str(), &item) == 0 && !S_ISLNK(item.st_mode),
            "Peer file symlink component or missing path rejected");
  }
  return absolute;
}

struct RegularFile final {
  std::filesystem::path path;
  Fd fd;
  struct stat before {};

  RegularFile(const std::filesystem::path& input, const std::size_t maximum)
      : path(checked_path(input)),
        fd(::open(path.c_str(),
                  O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW)) {
    require(fd.value >= 0, "Cannot open Peer regular input");
    require(::fstat(fd.value, &before) == 0 && S_ISREG(before.st_mode),
            "Peer input requires an actual regular file FD");
    require(before.st_size >= 0 &&
                static_cast<std::uintmax_t>(before.st_size) <= maximum,
            "Peer input exceeds its size bound");
  }

  void finish() const {
    struct stat after {};
    struct stat named {};
    require(::fstat(fd.value, &after) == 0 && unchanged(before, after),
            "Peer input FD changed during read");
    const auto current = checked_path(path);
    require(::lstat(current.c_str(), &named) == 0 && unchanged(before, named),
            "Peer input path no longer names the opened FD");
  }
};

void read_exact(const int fd, const std::span<std::byte> bytes) {
  std::size_t offset{};
  while (offset < bytes.size()) {
    const auto count = ::pread(
        fd, bytes.data() + offset,
        std::min<std::size_t>(bytes.size() - offset, 64 * 1024),
        static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    require(count > 0, "Short Peer regular input");
    offset += static_cast<std::size_t>(count);
  }
}

void live(const Deadline deadline, const std::atomic_bool& cancelled) {
  require(!cancelled.load(std::memory_order_acquire),
          "Peer connection cancelled");
  require(Clock::now() < deadline,
          "Peer connection absolute deadline expired");
}

bool loopback_ipv4(const in_addr address) noexcept {
  return (ntohl(address.s_addr) >> 24) == 127;
}

// An explicit RFC1918 interconnect address, or a 127.0.0.0/8 loopback
// address: several TP rank processes on one host (virtual ranks, module A3)
// reach each other over loopback, which never leaves the host. The
// constructor requires both ends of a connection to be loopback or both
// RFC1918.
in_addr private_ipv4(const std::string& text) {
  in_addr result{};
  require(text.find('\0') == std::string::npos &&
              ::inet_pton(AF_INET, text.c_str(), &result) == 1,
          "Peer requires explicit IPv4, not DNS");
  const auto ip = ntohl(result.s_addr);
  require((ip >> 24) == 10 || (ip >> 20) == 0xac1 ||
              (ip >> 16) == 0xc0a8 || loopback_ipv4(result),
          "Peer permits only an explicit RFC1918 interconnect (or host loopback)");
  return result;
}

sockaddr_in address(const in_addr ip, const std::uint16_t port) noexcept {
  sockaddr_in result{};
  result.sin_family = AF_INET;
  result.sin_addr = ip;
  result.sin_port = htons(port);
  return result;
}

void prepare(const int fd) {
  require(fd >= 0, "Cannot create Peer stream socket");
  const auto flags = ::fcntl(fd, F_GETFD);
  require(flags >= 0 && ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0 &&
              prepare_socket(fd),
          "Cannot prepare bounded Peer stream socket");
  const int enabled = 1;
  require(::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled,
                       sizeof(enabled)) == 0,
          "Cannot enable low-latency Peer TCP socket");
}

void wait_socket(const int fd, const short events, const Deadline deadline,
                 const std::atomic_bool& cancelled) {
  for (;;) {
    live(deadline, cancelled);
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - Clock::now())
                          .count();
    pollfd item{fd, events, 0};
    const auto result = ::poll(
        &item, 1, static_cast<int>(std::clamp<std::int64_t>(left, 0, 25)));
    if (result < 0 && errno == EINTR) continue;
    require(result >= 0 && !(item.revents & POLLNVAL),
            "Peer socket poll failed");
    if (result && (item.revents & (events | POLLHUP | POLLERR))) {
      live(deadline, cancelled);
      return;
    }
  }
}

void endpoint(const int fd, const in_addr expected_local,
              const in_addr expected_peer, const std::uint16_t port,
              const bool server) {
  sockaddr_in local{};
  sockaddr_in peer{};
  socklen_t local_bytes = sizeof(local);
  socklen_t peer_bytes = sizeof(peer);
  require(::getsockname(fd, reinterpret_cast<sockaddr*>(&local),
                        &local_bytes) == 0 &&
              local_bytes == sizeof(local) &&
              ::getpeername(fd, reinterpret_cast<sockaddr*>(&peer),
                            &peer_bytes) == 0 &&
              peer_bytes == sizeof(peer) && local.sin_family == AF_INET &&
              peer.sin_family == AF_INET &&
              local.sin_addr.s_addr == expected_local.s_addr &&
              peer.sin_addr.s_addr == expected_peer.s_addr &&
              local.sin_port != 0 && peer.sin_port != 0 &&
              (server ? local.sin_port : peer.sin_port) == htons(port),
          "Peer actual local/remote endpoint is not authorized");
}

}  // namespace

Digest parse_digest(const std::string_view text) {
  require(text.size() == 64,
          "Peer digest requires 64 lowercase hexadecimal characters");
  const auto nibble = [](const char value) -> unsigned {
    if (value >= '0' && value <= '9') {
      return static_cast<unsigned>(value - '0');
    }
    require(value >= 'a' && value <= 'f',
            "Peer digest is not canonical lowercase hexadecimal");
    return static_cast<unsigned>(value - 'a' + 10);
  };
  Digest result{};
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<std::byte>(
        (nibble(text[index * 2]) << 4) | nibble(text[index * 2 + 1]));
  }
  require(nonzero(result), "Peer digest must be nonzero");
  return result;
}

Digest private_key(const std::filesystem::path& path) {
  RegularFile file(path, Digest{}.size());
  require(file.before.st_size == 32 &&
              (file.before.st_mode & 07777) == 0600 &&
              (file.before.st_uid == ::geteuid() || ::geteuid() == 0),
          "Peer key requires a private 0600 regular 32-byte file owned by this user");
  Digest result{};
  read_exact(file.fd.value, result);
  file.finish();
  require(nonzero(result), "Peer private key is invalid");
  return result;
}

std::string read_regular_file(const std::filesystem::path& path,
                              const std::size_t maximum_bytes) {
  RegularFile file(path, maximum_bytes);
  std::string result(static_cast<std::size_t>(file.before.st_size), '\0');
  read_exact(file.fd.value,
             {reinterpret_cast<std::byte*>(result.data()), result.size()});
  file.finish();
  return result;
}

PeerConnection::PeerConnection(const bool server, const PeerEndpoint& config,
                               const Deadline deadline,
                               const std::atomic_bool& cancelled) {
  const auto local_ip = private_ipv4(config.local_ip);
  const auto peer_ip = private_ipv4(config.peer_ip);
  require(local_ip.s_addr != peer_ip.s_addr,
          "Peer local and remote addresses must differ");
  require(loopback_ipv4(local_ip) == loopback_ipv4(peer_ip),
          "Peer loopback admits only loopback ends (both 127.0.0.0/8)");
  require(config.port >= 1024, "Peer port must be in [1024,65535]");
  live(deadline, cancelled);
  Fd socket(::socket(AF_INET, SOCK_STREAM, 0));
  prepare(socket.value);
  if (server) {
    // A restarted server must rebind its port at once, while its previous
    // connections on it may sit in TIME_WAIT for a minute. SO_REUSEADDR (not
    // SO_REUSEPORT) never lets a second socket listen on the port.
    const int enabled = 1;
    require(::setsockopt(socket.value, SOL_SOCKET, SO_REUSEADDR, &enabled,
                         sizeof(enabled)) == 0,
            "Cannot enable Peer listener address reuse");
  }
  const auto local = address(local_ip, server ? config.port : 0);
  require(::bind(socket.value, reinterpret_cast<const sockaddr*>(&local),
                 sizeof(local)) == 0,
          "Peer explicit local bind failed");
  live(deadline, cancelled);
  if (!server) {
    const auto peer = address(peer_ip, config.port);
    const auto status = ::connect(socket.value,
                                  reinterpret_cast<const sockaddr*>(&peer),
                                  sizeof(peer));
    require(status == 0 || errno == EINPROGRESS,
            "Peer connect failed; no retry");
    if (status != 0) {
      wait_socket(socket.value, POLLOUT, deadline, cancelled);
    }
    int error{};
    socklen_t bytes = sizeof(error);
    require(::getsockopt(socket.value, SOL_SOCKET, SO_ERROR, &error, &bytes) ==
                    0 &&
                bytes == sizeof(error) && error == 0,
            "Peer connect completion failed; no retry");
    endpoint(socket.value, local_ip, peer_ip, config.port, server);
    live(deadline, cancelled);
    fd_ = std::exchange(socket.value, -1);
    return;
  }
  require(::listen(socket.value, 1) == 0, "Peer listen failed");
  for (;;) {
    live(deadline, cancelled);
    const auto accepted = ::accept(socket.value, nullptr, nullptr);
    if (accepted >= 0) {
      Fd peer(accepted);
      prepare(peer.value);
      endpoint(peer.value, local_ip, peer_ip, config.port, server);
      live(deadline, cancelled);
      fd_ = std::exchange(peer.value, -1);
      return;
    }
    if (errno == EINTR) continue;
    require(errno == EAGAIN || errno == EWOULDBLOCK,
            "Peer accept failed");
    wait_socket(socket.value, POLLIN, deadline, cancelled);
  }
}

PeerConnection::~PeerConnection() { close(); }

void PeerConnection::close() noexcept {
  const int owned = std::exchange(fd_, -1);
  if (owned >= 0) ::close(owned);
}

}  // namespace mirage::expert_transport

#include "peer_connection.hpp"  // modules/expert_transport

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <iostream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <arpa/inet.h>

namespace d = mirage::expert_transport;
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
template <class Function>
void rejected(Function function, std::string_view reason = {}) {
  try { function(); }
  catch (const std::runtime_error& e) {
    require(reason.empty() || std::string_view(e.what()).find(reason) != std::string_view::npos,
            "Input rejected for an unexpected reason");
    return;
  }
  throw std::runtime_error("Invalid input was accepted");
}
struct Fd {
  int value;
  explicit Fd(int fd) : value(fd) { require(value >= 0, "Cannot open test FD"); }
  ~Fd() { ::close(value); }
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};
struct Fixture {
  std::filesystem::path root;
  Fixture() {
    std::string pattern = (std::filesystem::temp_directory_path() / "mirage-peer-host.XXXXXX").string();
    require(::mkdtemp(pattern.data()) != nullptr, "Cannot create private test directory");
    // /tmp itself is a symlink on macOS. Resolve only our newly created test
    // directory; the production reader must still reject symlink paths.
    root = std::filesystem::canonical(pattern);
  }
  ~Fixture() {
    for (const auto* name : {"file", "empty", "fifo", "file-link", "dir-link", "real/key"})
      ::unlink((root / name).c_str());
    ::rmdir((root / "real").c_str());
    ::rmdir(root.c_str());
  }
  void write(std::string_view content, mode_t mode = 0600) const {
    require(::chmod((root / "file").c_str(), 0600) == 0 || errno == ENOENT,
            "Cannot restore private test file mode");
    Fd fd(::open((root / "file").c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600));
    std::size_t offset{};
    while (offset < content.size()) {
      const auto count = ::write(fd.value, content.data() + offset, content.size() - offset);
      if (count < 0 && errno == EINTR) continue;
      require(count > 0, "Cannot write test file");
      offset += static_cast<std::size_t>(count);
    }
    require(::fchmod(fd.value, mode) == 0, "Cannot set test file mode");
  }
};
std::size_t fd_count() {
  DIR* directory = ::opendir("/dev/fd");
  require(directory != nullptr, "Cannot enumerate actual process FDs");
  std::size_t result{};
  while (const auto* item = ::readdir(directory)) {
    const std::string_view name(item->d_name);
    if (!name.empty() && std::all_of(name.begin(), name.end(), [](char c) { return c >= '0' && c <= '9'; }))
      ++result;
  }
  require(::closedir(directory) == 0, "Cannot close FD enumeration");
  return result;
}

// A regression to blocking open on FIFO must fail this test, not hang ctest.
template <class Function>
void quick_rejection(Function function) {
  const auto child = ::fork();
  require(child >= 0, "Cannot fork FIFO rejection check");
  if (child == 0) {
    try { rejected(function); ::_exit(0); }
    catch (...) { ::_exit(2); }
  }
  const auto deadline = Clock::now() + 1s;
  for (;;) {
    int status{};
    const auto result = ::waitpid(child, &status, WNOHANG);
    if (result == child) {
      require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "FIFO was not rejected");
      return;
    }
    require(result == 0 || (result < 0 && errno == EINTR), "Cannot observe FIFO test child");
    if (Clock::now() >= deadline) {
      ::kill(child, SIGKILL);
      while (::waitpid(child, &status, 0) < 0 && errno == EINTR) {}
      throw std::runtime_error("FIFO rejection blocked for one second");
    }
    ::usleep(1000);
  }
}

void files_and_digests() {
  constexpr std::string_view canonical = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  const auto parsed = d::parse_digest(canonical);
  constexpr std::array<std::byte, 8> repeated{std::byte{0x01}, std::byte{0x23}, std::byte{0x45},
      std::byte{0x67}, std::byte{0x89}, std::byte{0xab}, std::byte{0xcd}, std::byte{0xef}};
  for (std::size_t i = 0; i < parsed.size(); ++i)
    require(parsed[i] == repeated[i % repeated.size()], "Canonical digest decoded incorrectly");
  for (auto bad : {std::string{}, std::string(63, '1'), std::string(65, '1'), std::string(64, '0'),
                   std::string(64, 'A'), std::string(64, 'g'), std::string(64, ' '),
                   std::string(64, '+'), std::string(64, '\0')})
    rejected([&] { (void)d::parse_digest(bad); });
  for (const auto c : {'A', 'G', ' ', '\0'}) {
    auto bad = std::string(canonical);
    bad[31] = c;
    rejected([&] { (void)d::parse_digest(bad); });
  }

  Fixture fixture;
  const auto file = fixture.root / "file";
  const std::string content(32, '\x5a');  // Synthetic key, never printed.
  fixture.write(content);
  const auto key = d::private_key(file);
  require(std::all_of(key.begin(), key.end(), [](auto byte) { return byte == std::byte{0x5a}; }),
          "Private file bytes differ");
  require(d::read_regular_file(file, 32) == content, "Bounded regular file read differs");
  rejected([&] { (void)d::read_regular_file(file, 31); });
  rejected([&] { (void)d::read_regular_file(file, 0); });
  for (const mode_t mode : {0644, 0400, 0700, 0660, 04600}) {
    fixture.write(content, mode);
    rejected([&] { (void)d::private_key(file); });
  }
  for (const std::size_t size : {0, 31, 33}) {
    fixture.write(std::string(size, '\x5a'));
    rejected([&] { (void)d::private_key(file); });
  }
  fixture.write(std::string(32, '\0'));
  rejected([&] { (void)d::private_key(file); });
  fixture.write(std::string(4096, 'x'));
  rejected([&] { (void)d::read_regular_file(file, 32); });
  fixture.write(content);
  { Fd empty(::open((fixture.root / "empty").c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600)); }
  require(d::read_regular_file(fixture.root / "empty", 0).empty(), "Empty bounded file read differs");
  require(::mkfifo((fixture.root / "fifo").c_str(), 0600) == 0, "Cannot create actual test FIFO");
  quick_rejection([&] { (void)d::read_regular_file(fixture.root / "fifo", 64); });
  quick_rejection([&] { (void)d::private_key(fixture.root / "fifo"); });
  require(::mkdir((fixture.root / "real").c_str(), 0700) == 0 &&
          ::link(file.c_str(), (fixture.root / "real/key").c_str()) == 0 &&
          ::symlink(file.c_str(), (fixture.root / "file-link").c_str()) == 0 &&
          ::symlink((fixture.root / "real").c_str(), (fixture.root / "dir-link").c_str()) == 0,
          "Cannot create test path boundaries");
  const auto descriptors = fd_count();
  for (int repetition = 0; repetition < 16; ++repetition) {
    for (const auto& path : {fixture.root / "fifo", fixture.root / "file-link",
                            fixture.root / "dir-link/key", fixture.root / "real/../file",
                            fixture.root, fixture.root / "missing", std::filesystem::path("/dev/null"),
                            std::filesystem::path{}, std::filesystem::path(file.string() + std::string(1, '\0') + "suffix")}) {
      rejected([&] { (void)d::read_regular_file(path, 64); });
      rejected([&] { (void)d::private_key(path); });
    }
    rejected([&] { (void)d::read_regular_file(file, 1); });
  }
  require(fd_count() == descriptors, "Rejected file input leaked a process FD");
}

std::set<std::string> local_ipv4() {
  ifaddrs* interfaces{};
  require(::getifaddrs(&interfaces) == 0, "Cannot inspect actual local interfaces");
  std::set<std::string> result;
  for (const auto* item = interfaces; item; item = item->ifa_next) {
    if (!item->ifa_addr || item->ifa_addr->sa_family != AF_INET) continue;
    char text[INET_ADDRSTRLEN]{};
    const auto* value = reinterpret_cast<const sockaddr_in*>(item->ifa_addr);
    if (::inet_ntop(AF_INET, &value->sin_addr, text, sizeof(text))) result.emplace(text);
  }
  ::freeifaddrs(interfaces);
  return result;
}
bool private_address(const std::string& text) {
  in_addr value{};
  if (::inet_pton(AF_INET, text.c_str(), &value) != 1) return false;
  const auto ip = ntohl(value.s_addr);
  return (ip >> 24) == 10 || (ip >> 20) == 0xac1 || (ip >> 16) == 0xc0a8;
}
std::uint16_t unused_port(const std::string& local) {
  Fd fd(::socket(AF_INET, SOCK_STREAM, 0));
  sockaddr_in value{};
  value.sin_family = AF_INET;
  require(::inet_pton(AF_INET, local.c_str(), &value.sin_addr) == 1 &&
          ::bind(fd.value, reinterpret_cast<const sockaddr*>(&value), sizeof(value)) == 0,
          "Cannot reserve a temporary test port");
  socklen_t size = sizeof(value);
  require(::getsockname(fd.value, reinterpret_cast<sockaddr*>(&value), &size) == 0 &&
          size == sizeof(value) && ntohs(value.sin_port) >= 1024, "Invalid temporary test port");
  return ntohs(value.sin_port);
}
bool connection_failures() {
  static_assert(!std::is_copy_constructible_v<d::PeerConnection>);
  static_assert(std::is_nothrow_destructible_v<d::PeerConnection>);
  static_assert(noexcept(std::declval<d::PeerConnection&>().close()));
  const std::atomic_bool cancelled{true}, active{false};
  const auto later = [] { return Clock::now() + 2s; };
  const d::PeerEndpoint valid{"198.51.100.11", "198.51.100.12", 65432};
  for (const auto& ip : {std::string("127.0.0.1"), std::string("8.8.8.8"), std::string("0.0.0.0"),
                        std::string("100.64.1.1"), std::string("172.15.1.1"), std::string("172.32.1.1"),
                        std::string("192.169.1.1"), std::string("localhost"), std::string("::1"),
                        std::string("10.0.0.256"), std::string("10.0.0.1\0suffix", 15)}) {
    rejected([&] { d::PeerConnection peer(true, {ip, valid.peer_ip, valid.port}, later(), active); });
    rejected([&] { d::PeerConnection peer(false, {valid.local_ip, ip, valid.port}, later(), active); });
  }
  for (const auto* ip : {"10.1.2.3", "172.16.0.1", "172.31.255.1", "192.168.0.1"})
    rejected([&] { d::PeerConnection peer(true, {ip, valid.peer_ip, valid.port}, later(), cancelled); }, "cancelled");
  for (const std::uint16_t port : {0, 1, 1023})
    rejected([&] { d::PeerConnection peer(true, {valid.local_ip, valid.peer_ip, port}, later(), active); }, "port");
  rejected([&] { d::PeerConnection peer(true, {valid.local_ip, valid.local_ip, valid.port}, later(), active); }, "differ");
  rejected([&] { d::PeerConnection peer(true, valid, later(), cancelled); }, "cancelled");
  rejected([&] { d::PeerConnection peer(true, valid, Clock::now() - 1ms, active); }, "deadline");

  const auto interfaces = local_ipv4();
  std::string unassigned;
  for (int n = 254; n > 0; --n) {
    auto candidate = std::string("10.254.254.") + std::to_string(n);
    if (!interfaces.contains(candidate)) { unassigned = candidate; break; }
  }
  require(!unassigned.empty(), "No unassigned private address for negative test");
  const auto descriptors = fd_count();
  // Server only: normally fails bind; nonlocal-bind hosts must reach deadline.
  // Never connect to a remote or relax the production RFC1918 gate for tests.
  for (int repetition = 0; repetition < 32; ++repetition)
    rejected([&] { d::PeerConnection peer(true, {unassigned, valid.peer_ip, valid.port}, Clock::now() + 10ms, active); });
  require(fd_count() == descriptors, "Failed Peer construction leaked a socket FD");

  const auto local = std::find_if(interfaces.begin(), interfaces.end(), private_address);
  if (local == interfaces.end()) return false;
  const d::PeerEndpoint listener{*local, unassigned, unused_port(*local)};
  std::atomic_bool stop{false};
  {
    std::jthread cancel([&] { std::this_thread::sleep_for(10ms); stop.store(true, std::memory_order_release); });
    rejected([&] { d::PeerConnection peer(true, listener, later(), stop); }, "cancelled");
  }
  stop.store(false, std::memory_order_release);
  const auto deadline = Clock::now() + 30ms;
  rejected([&] { d::PeerConnection peer(true, listener, deadline, stop); }, "deadline");
  require(Clock::now() < deadline + 1s, "Peer deadline was not bounded");
  require(fd_count() == descriptors, "Cancelled or timed-out listener leaked a socket FD");
  return true;
}

sockaddr_in endpoint_of(const std::string& local, const std::uint16_t port) {
  sockaddr_in value{};
  value.sin_family = AF_INET;
  value.sin_port = htons(port);
  require(::inet_pton(AF_INET, local.c_str(), &value.sin_addr) == 1, "Invalid test address");
  return value;
}
// A listener on (local, port) with SO_REUSEADDR, as a PeerConnection server.
int reusable_listener(const std::string& local, const std::uint16_t port) {
  const auto at = endpoint_of(local, port);
  const int enabled = 1;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  require(fd >= 0 &&
              ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)) == 0 &&
              ::bind(fd, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) == 0 &&
              ::listen(fd, 1) == 0,
          "Cannot open the test listener");
  return fd;
}
// One connection on (local, port) that the server side closes first, as at a
// backend's exit: the server side's socket then holds the port in TIME_WAIT.
void leave_time_wait(const std::string& local, const std::uint16_t port) {
  Fd listener(reusable_listener(local, port));
  Fd client(::socket(AF_INET, SOCK_STREAM, 0));
  const auto at = endpoint_of(local, port);
  require(::connect(client.value, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) == 0,
          "Cannot connect to the test listener");
  { Fd accepted(::accept(listener.value, nullptr, nullptr)); }
  char byte{};
  require(::recv(client.value, &byte, 1, 0) == 0, "The test server's close did not arrive");
}
// A restarted server rebinds its port within milliseconds while its previous
// connection there is in TIME_WAIT, but never while another socket listens on
// the port. Needs a local RFC1918 interface (else skipped).
bool restart_rebinds() {
  const auto interfaces = local_ipv4();
  const auto local = std::find_if(interfaces.begin(), interfaces.end(), private_address);
  if (local == interfaces.end()) return false;
  std::string unassigned;
  for (int n = 254; n > 0; --n) {
    auto candidate = std::string("10.254.254.") + std::to_string(n);
    if (!interfaces.contains(candidate)) { unassigned = candidate; break; }
  }
  require(!unassigned.empty(), "No unassigned private address for the rebind test");
  const std::atomic_bool active{false};
  const auto descriptors = fd_count();
  const auto port = unused_port(*local);
  leave_time_wait(*local, port);
  std::this_thread::sleep_for(20ms);
  {
    // Control: without SO_REUSEADDR the port is still taken.
    Fd plain(::socket(AF_INET, SOCK_STREAM, 0));
    const auto at = endpoint_of(*local, port);
    require(::bind(plain.value, reinterpret_cast<const sockaddr*>(&at), sizeof(at)) != 0 &&
                errno == EADDRINUSE,
            "The test connection left no TIME_WAIT on its port");
  }
  // The server binds and listens: it then waits for its peer until the deadline.
  rejected([&] { d::PeerConnection peer(true, {*local, unassigned, port}, Clock::now() + 30ms, active); },
           "deadline");
  {
    // Never a second listener on a port.
    const auto taken = unused_port(*local);
    Fd listening(reusable_listener(*local, taken));
    rejected([&] { d::PeerConnection peer(true, {*local, unassigned, taken}, Clock::now() + 30ms, active); },
             "bind");
  }
  require(fd_count() == descriptors, "The rebind test leaked a socket FD");
  return true;
}
// Module A3: rank processes on one host connect over loopback; both ends
// must be 127.0.0.0/8 and distinct, never a loopback end with an RFC1918 one.
void loopback_pairs() {
  const std::atomic_bool active{false};
  const auto later = [] { return Clock::now() + 2s; };
  rejected([&] { d::PeerConnection peer(true, {"127.0.0.1", "127.0.0.1", 65431}, later(), active); }, "differ");
  rejected([&] { d::PeerConnection peer(true, {"127.0.0.1", "198.51.100.12", 65431}, later(), active); }, "loopback");
  rejected([&] { d::PeerConnection peer(false, {"198.51.100.11", "127.0.0.2", 65431}, later(), active); }, "loopback");
  const auto descriptors = fd_count();
  const auto port = unused_port("127.0.0.1");
  std::unique_ptr<d::PeerConnection> server;
  std::string server_error;
  {
    std::jthread listen([&] {
      try {
        server = std::make_unique<d::PeerConnection>(true, d::PeerEndpoint{"127.0.0.1", "127.0.0.2", port},
                                                     later(), active);
      } catch (const std::exception& error) {
        server_error = error.what();
      }
    });
    std::unique_ptr<d::PeerConnection> client;
    for (int attempt = 0; attempt < 100 && !client; ++attempt) {
      try {
        client = std::make_unique<d::PeerConnection>(false, d::PeerEndpoint{"127.0.0.2", "127.0.0.1", port},
                                                     later(), active);
      } catch (const std::exception&) {
        std::this_thread::sleep_for(10ms);
      }
    }
    require(client != nullptr, "loopback client could not connect");
    listen.join();
    require(server != nullptr && server_error.empty(), "loopback server did not accept");
    const char byte = 'x';
    char received{};
    require(::send(client->fd(), &byte, 1, MSG_NOSIGNAL) == 1, "loopback send failed");
    for (int attempt = 0; attempt < 200 && ::recv(server->fd(), &received, 1, MSG_DONTWAIT) != 1; ++attempt)
      std::this_thread::sleep_for(5ms);
    require(received == 'x', "loopback byte did not arrive");
  }
  server.reset();
  require(fd_count() == descriptors, "The loopback test leaked a socket FD");
}
}  // namespace

int main() {
  try {
    files_and_digests();
    const bool listeners = connection_failures();
    const bool rebinds = restart_rebinds();
    loopback_pairs();
    std::cout << "Peer file/digest/negative connection boundaries passed; RFC1918 listener cancellation/deadline "
              << (listeners ? "passed" : "skipped (no local RFC1918 interface)")
              << "; server rebind over TIME_WAIT "
              << (rebinds ? "passed" : "skipped (no local RFC1918 interface)")
              << "; loopback pair (127.0.0.1 <-> 127.0.0.2) passed"
              << "; successful cross-host connection NOT tested.\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "peer_connection_test: " << e.what() << '\n';
    return 1;
  }
}

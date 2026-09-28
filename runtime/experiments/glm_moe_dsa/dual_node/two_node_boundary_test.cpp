// CPU-only checks of the actual private harness helpers. Link the real CUDA
// SDK/Owner libraries; never invoke the renamed hardware entry point.
#define main d3_harness_unused_entry
#include "two_node_harness.cpp"
#undef main

#include <cstdio>
#include <cstdlib>

namespace {
template<class F> void rejected(F operation) {
  bool failed = false;
  try { operation(); } catch (const std::exception&) { failed = true; }
  require(failed, "negative boundary was accepted");
}
struct TemporaryDirectory final {
  char path[sizeof("/tmp/mirage-two-node-boundary.XXXXXX")] = "/tmp/mirage-two-node-boundary.XXXXXX";
  int fd{-1};
  TemporaryDirectory() {
    require(::mkdtemp(path) != nullptr, "create private test directory");
    fd = ::open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) { ::rmdir(path); throw std::runtime_error("open private test directory"); }
  }
  ~TemporaryDirectory() {
    for (const char* name : {"fixture-key.bin", "fixture-link", "fixture-fifo"}) ::unlinkat(fd, name, 0);
    ::close(fd); ::rmdir(path);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
};

void check_boundaries() {
  for (const char* ip : {"10.20.30.40", "172.16.0.1", "172.31.255.254", "192.168.1.2"})
    static_cast<void>(private_ipv4(ip));
  for (const char* ip : {"0.0.0.0", "127.0.0.1", "8.8.8.8", "100.64.0.1", "172.32.0.1", "example.invalid"})
    rejected([&] { static_cast<void>(private_ipv4(ip)); });
  require(number("8888", 1024, 65535) == 8888, "numeric port");
  for (const char* text : {"-1", "+1024", "65536", "1junk", ""})
    rejected([&] { static_cast<void>(number(text, 1024, 65535)); });
  require(nonzero(digest(std::string(64, '1'))), "valid digest rejected");
  for (const std::string& text : {std::string(64, '0'), std::string(64, 'A'), std::string(64, 'g'), std::string(63, '1')})
    rejected([&] { static_cast<void>(digest(text)); });

  Config config{false, "unused", "unused", "unused", "10.0.0.2", "10.0.0.1", nullptr};
  config.deployment = digest(std::string(64, '1')); config.connection = digest(std::string(64, '2'));
  const auto request = header(config, t::MessageKind::execute, 2, 2);
  auto result_header = request; result_header.kind = t::MessageKind::result;
  t::ReceivedFrame response{t::IoStatus::success, result_header, d::metric_bytes + 2 * (8 + d::hidden_bytes)};
  require(d::response_matches(request, response, t::MessageKind::result), "real codec header integration");
  ++response.header.sequence;
  require(!d::response_matches(request, response, t::MessageKind::result), "stale sequence accepted");
  response.header = result_header; response.header.deployment[0] ^= std::byte{1};
  require(!d::response_matches(request, response, t::MessageKind::result), "deployment mismatch accepted");
  response.header = result_header; ++response.payload_bytes;
  require(!d::response_matches(request, response, t::MessageKind::result), "oversized result accepted");
  rejected([&] { wait_socket(-1, POLLIN, Clock::now() - std::chrono::milliseconds(1)); });
  cancelled.store(true);
  rejected([&] { wait_socket(-1, POLLIN, Clock::now() + std::chrono::seconds(1)); });
  cancelled.store(false);

  TemporaryDirectory directory;
  const std::string base = directory.path, key_path = base + "/fixture-key.bin",
                    link_path = base + "/fixture-link", fifo_path = base + "/fixture-fifo";
  Fd file(::open(key_path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600));
  require(file.value >= 0, "create temporary key fixture");
  std::array<std::byte, 32> bytes{}; bytes.fill(std::byte{0x5a});
  require(::write(file.value, bytes.data(), bytes.size()) == 32 && ::fchmod(file.value, 0600) == 0,
          "write synthetic key fixture");
  require(read_key(key_path.c_str()) == bytes, "actual FD key reader rejected valid bytes");
  for (mode_t mode : {mode_t{0644}, mode_t{0700}, mode_t{0400}}) {
    require(::fchmod(file.value, mode) == 0, "fixture chmod");
    rejected([&] { static_cast<void>(read_key(key_path.c_str())); });
  }
  require(::fchmod(file.value, 0600) == 0 && ::symlink(key_path.c_str(), link_path.c_str()) == 0 &&
          ::mkfifo(fifo_path.c_str(), 0600) == 0, "negative filesystem fixtures");
  const auto began = Clock::now();
  for (const auto& path : {link_path, fifo_path, base})
    rejected([&] { static_cast<void>(read_key(path.c_str())); });
  for (const auto& path : {link_path, fifo_path, key_path, base})
    rejected([&] { static_cast<void>(d::fixture::read_sequence(path.c_str())); });
  require(Clock::now() - began < std::chrono::seconds(1), "non-regular input blocked");
  require(::ftruncate(file.value, 31) == 0, "short key fixture");
  rejected([&] { static_cast<void>(read_key(key_path.c_str())); });
  require(::ftruncate(file.value, 33) == 0, "long key fixture");
  rejected([&] { static_cast<void>(read_key(key_path.c_str())); });
  require(::ftruncate(file.value, 32) == 0, "zero-key fixture"); bytes.fill(std::byte{});
  require(::pwrite(file.value, bytes.data(), bytes.size(), 0) == 32, "write zero-key fixture");
  rejected([&] { static_cast<void>(read_key(key_path.c_str())); });
}
}  // namespace

int main() {
  try {
    check_boundaries();
    std::puts("D3 local boundary checks passed; no sockets connected, no CUDA executed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "D3 local boundary checks: %s\n", error.what()); return 1;
  }
}

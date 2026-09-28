#pragma once
// D3 capture reader, copied from D2's already qualified FD/role reader.
// D2 stays unchanged. Worker uses only FD helpers for its key, never capture data.
#include "prefix3_probe.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace mirage::experiments::glm_moe_dsa::dual_node::fixture {
inline constexpr std::size_t sequence_bytes = 63'369'800;
inline constexpr const char* sequence_sha = "06101687cfc8acc75fd4179f158ea66b549c36cb1e36b8b2919b1033a6a21eec";
namespace p = mirage::experiments::prefix3_probe;
static_assert(65 * p::frame_bytes == sequence_bytes);
inline void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
struct Fd final {
  int value{-1};
  explicit Fd(int fd) : value(fd) {}
  ~Fd() { if (value >= 0) ::close(value); }
  Fd(Fd&& other) noexcept : value(std::exchange(other.value, -1)) {}
  Fd(const Fd&) = delete;
  Fd& operator=(const Fd&) = delete;
};
inline bool unchanged(const struct stat& a, const struct stat& b) noexcept {
#if defined(__APPLE__)
  const auto am = a.st_mtimespec, bm = b.st_mtimespec;
  const auto ac = a.st_ctimespec, bc = b.st_ctimespec;
#else
  const auto am = a.st_mtim, bm = b.st_mtim;
  const auto ac = a.st_ctim, bc = b.st_ctim;
#endif
  return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
      a.st_mode == b.st_mode && a.st_uid == b.st_uid && a.st_gid == b.st_gid &&
      am.tv_sec == bm.tv_sec && am.tv_nsec == bm.tv_nsec &&
      ac.tv_sec == bc.tv_sec && ac.tv_nsec == bc.tv_nsec;
}
inline void read_exact(int fd, std::span<std::byte> bytes) {
  std::size_t offset{};
  while (offset < bytes.size()) {
    const auto count = ::pread(fd, bytes.data() + offset, bytes.size() - offset, static_cast<off_t>(offset));
    if (count < 0 && errno == EINTR) continue;
    require(count > 0, "short bounded regular input");
    offset += static_cast<std::size_t>(count);
  }
}
inline std::vector<std::byte> read_sequence(const char* path) {
  Fd fd(::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
  require(fd.value >= 0, "open qualified sequence failed");
  struct stat before{}, after{};
  require(::fstat(fd.value, &before) == 0 && S_ISREG(before.st_mode) &&
          before.st_size == static_cast<off_t>(sequence_bytes), "qualified sequence is not a bounded regular file");
  std::vector<std::byte> raw(sequence_bytes);
  read_exact(fd.value, raw);
  require(::fstat(fd.value, &after) == 0 && unchanged(before, after), "qualified sequence changed during read");
  require(mirage::detail::sha256_hex(raw) == sequence_sha, "qualified sequence SHA differs");
  return raw;
}
inline std::span<const std::byte> role(std::span<const std::byte> raw, std::string_view name) {
  const auto found = std::find_if(p::roles.begin(), p::roles.end(), [&](const auto& value) {
    return value.layer == 3 && value.name == name;
  });
  require(raw.size() == sequence_bytes && found != p::roles.end() &&
          found->offset <= p::frame_bytes && found->bytes <= p::frame_bytes - found->offset,
          "qualified p0 role bounds differ");
  return raw.subspan(found->offset, found->bytes);
}
}  // namespace mirage::experiments::glm_moe_dsa::dual_node::fixture

// Same-host transport of the NCCL-free TP collective (module S2 of
// docs/plans/2026-10-27-optimization-round.md; MIRAGE_V41_COLLECTIVE=shm):
// the rank processes that share one host exchange their round inputs through
// POSIX shared memory instead of TCP; only ranks on different hosts still
// exchange over the authenticated data links (one frame per remote host and
// round: hierarchical). socket_collective.hpp owns the collective itself (the
// same rounds, the same [world][n] table, the same R4 device fold, so the same
// bits); this header holds the pieces it needs:
//
//   - ShmHostPlan: which host each rank runs on (contiguous rank groups, the
//     group's lowest rank its leader), encoded into rank 0's hello so every
//     rank runs the same plan; derived by the serve from the --cluster links
//     (shm_plan_from_links) and checked by every follower against its own link
//     (shm_plan_admits_follower).
//   - ShmSegment: one segment per rank process, created by its owner at
//     construction (the stale one of an earlier run unlinked first; O_EXCL,
//     mode 0600), named from the deployment's secret key, deployment, group
//     identity and rank (shm_segment_digest: unpredictable without the key,
//     never logged), opened by the co-located peers at connect and unlinked by
//     its owner once every peer has mapped it (first round) or at close, so an
//     exit (also a crash) leaves nothing behind. Layout: a header page (tag,
//     round counters, abort flag, the two round shapes, a process-shared
//     robust "alive" mutex held by the owner for its lifetime) and the
//     double-buffered table [2][world][chunk] (a round's parts dense at q x n,
//     as the TCP table). The stream-ordered mode (module S4,
//     stream_collective.hpp) uses the same segment with another ShmLayout: an
//     extra region after the header page (its per-slot words and records) and
//     a ring of `tables` slots instead of two.
//   - futex waits with a timeout slice (never an unbounded block): a waiter
//     re-checks the abort flags, its peers' alive mutexes (EOWNERDEAD: the
//     owner died) and its TCP links every slice.
#pragma once

#include "tp2_link.hpp"
#include "tp_bootstrap.hpp"

#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <arpa/inet.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mirage::tp2_serving {

// ---- Host plan --------------------------------------------------------------
// host[r] for every rank: hosts numbered in order of first appearance (rank 0
// on host 0) and every host's ranks contiguous, so a host group is a rank
// range [first, last] and its leader is `first`. Encoded 4 bits per rank.
struct ShmHostPlan final {
  std::uint32_t world{};
  std::array<std::uint8_t, 8> host{};

  [[nodiscard]] bool valid() const noexcept {
    if (world < 2 || world > host.size() || host[0] != 0) return false;
    for (std::uint32_t rank = 1; rank < world; ++rank)
      if (host[rank] != host[rank - 1] && host[rank] != host[rank - 1] + 1) return false;  // contiguous, ordered
    return true;
  }
  [[nodiscard]] std::uint32_t first(std::uint32_t rank) const noexcept {
    while (rank > 0 && host[rank - 1] == host[rank]) --rank;
    return rank;
  }
  [[nodiscard]] std::uint32_t last(std::uint32_t rank) const noexcept {
    while (rank + 1 < world && host[rank + 1] == host[rank]) ++rank;
    return rank;
  }
  [[nodiscard]] std::uint32_t size(std::uint32_t rank) const noexcept { return last(rank) - first(rank) + 1; }
  [[nodiscard]] bool leader(std::uint32_t rank) const noexcept { return first(rank) == rank; }
  [[nodiscard]] bool same_host(std::uint32_t a, std::uint32_t b) const noexcept { return host[a] == host[b]; }
  // Every rank on one host: no TCP data round at all.
  [[nodiscard]] bool single_host() const noexcept { return host[world - 1] == 0; }
  // Some host runs two or more ranks (otherwise shm buys nothing).
  [[nodiscard]] bool co_located() const noexcept {
    for (std::uint32_t rank = 1; rank < world; ++rank)
      if (host[rank] == host[rank - 1]) return true;
    return false;
  }
  [[nodiscard]] std::uint64_t code() const noexcept {
    std::uint64_t value = world;
    for (std::uint32_t rank = 0; rank < world; ++rank) value |= std::uint64_t{host[rank]} << (8 + 4 * rank);
    return value;
  }
  [[nodiscard]] static std::optional<ShmHostPlan> decode(std::uint64_t code) noexcept {
    ShmHostPlan plan;
    plan.world = static_cast<std::uint32_t>(code & 0xff);
    if (plan.world < 2 || plan.world > plan.host.size()) return std::nullopt;
    for (std::uint32_t rank = 0; rank < plan.world; ++rank)
      plan.host[rank] = static_cast<std::uint8_t>((code >> (8 + 4 * rank)) & 0xf);
    if (!plan.valid() || plan.code() != code) return std::nullopt;
    return plan;
  }
  // "0,1|2,3": ranks joined by ',' within a host, hosts by '|'.
  [[nodiscard]] std::string describe() const {
    std::string text;
    for (std::uint32_t rank = 0; rank < world; ++rank) {
      if (rank > 0) text += host[rank] == host[rank - 1] ? "," : "|";
      text += std::to_string(rank);
    }
    return text;
  }
  friend bool operator==(const ShmHostPlan&, const ShmHostPlan&) = default;
};

// From host ids per rank (any labels): refuses a placement whose hosts are not
// contiguous rank ranges.
[[nodiscard]] inline ShmHostPlan shm_plan_from_hosts(std::span<const std::uint32_t> labels) {
  ShmHostPlan plan;
  if (labels.size() < 2 || labels.size() > plan.host.size())
    throw std::runtime_error("TP shm collective plan: world " + std::to_string(labels.size()) + " is not admitted");
  plan.world = static_cast<std::uint32_t>(labels.size());
  for (std::uint32_t rank = 1; rank < plan.world; ++rank) {
    if (labels[rank] == labels[rank - 1]) {
      plan.host[rank] = plan.host[rank - 1];
      continue;
    }
    for (std::uint32_t before = 0; before < rank; ++before)
      if (labels[before] == labels[rank])
        throw std::runtime_error("TP shm collective plan: the ranks of one host must be contiguous (rank " +
                                 std::to_string(rank) + " shares a host with rank " + std::to_string(before) +
                                 " but not with rank " + std::to_string(rank - 1) + ")");
    plan.host[rank] = static_cast<std::uint8_t>(plan.host[rank - 1] + 1);
  }
  return plan;
}

[[nodiscard]] inline bool loopback_address(const std::string& text) noexcept {
  in_addr address{};
  return ::inet_pton(AF_INET, text.c_str(), &address) == 1 && (ntohl(address.s_addr) >> 24) == 127;
}

// Rank 0's plan from its star links (index f - 1 for follower f): a follower
// reached over loopback runs on rank 0's host; followers that listen on the
// same non-loopback address share a host (the launch recipe: two followers on
// one other machine share its ring address and differ by port).
[[nodiscard]] inline ShmHostPlan shm_plan_from_links(std::span<const EndpointConfig> links) {
  std::vector<std::uint32_t> labels{0};
  std::vector<std::string> addresses;
  for (const auto& link : links) {
    if (loopback_address(link.endpoint.peer_ip)) {
      labels.push_back(0);
      continue;
    }
    std::uint32_t label = 0;
    for (std::size_t known = 0; known < addresses.size() && label == 0; ++known)
      if (addresses[known] == link.endpoint.peer_ip) label = static_cast<std::uint32_t>(known + 1);
    if (label == 0) {
      addresses.push_back(link.endpoint.peer_ip);
      label = static_cast<std::uint32_t>(addresses.size());
    }
    labels.push_back(label);
  }
  return shm_plan_from_hosts(labels);
}

// A follower's own evidence: its link to rank 0 is a loopback pair exactly
// when it runs on rank 0's host.
[[nodiscard]] inline bool shm_plan_admits_follower(const ShmHostPlan& plan, std::uint32_t rank,
                                                   const EndpointConfig& link) noexcept {
  return plan.valid() && rank > 0 && rank < plan.world &&
         plan.same_host(0, rank) == loopback_address(link.endpoint.local_ip);
}

// ---- Segment ----------------------------------------------------------------
// A waiter spins this long before it sleeps on the futex (decode rounds are
// tens of microseconds apart when every rank is ready), then sleeps in slices
// of shm_slice between its liveness checks.
inline constexpr std::chrono::microseconds shm_spin{50};
inline constexpr std::chrono::microseconds shm_slice{10000};

namespace shm_detail {

inline constexpr std::uint64_t magic = 0x4d49524147455348ULL;  // "MIRAGESH"
inline constexpr std::size_t header_bytes = 4096;

// The identity of one round as every rank's call names it (the TCP frame's
// fields): a disagreement fails the call on every rank.
struct RoundShape final {
  std::uint64_t sequence{};  // the call
  std::uint64_t count{};     // the call's elements (bytes for a broadcast)
  std::uint64_t offset{};    // this round's first element
  std::uint64_t n{};         // this round's elements
  std::uint32_t kind{};
  std::uint32_t root{};
  std::uint64_t element{};
  friend bool operator==(const RoundShape&, const RoundShape&) = default;
};

struct Header final {
  std::uint64_t magic{};
  std::uint32_t world{}, rank{};
  std::uint64_t chunk_bytes{}, bytes{};
  std::uint32_t tables{}, extra_bytes{};  // ShmLayout: tables, extra region after the header page
  std::array<std::byte, 32> tag{};
  alignas(64) std::atomic<std::uint32_t> arrived{};   // last round this rank's input is in (futex word)
  alignas(64) std::atomic<std::uint32_t> complete{};  // leader: last round its assembled table is final
  alignas(64) std::atomic<std::uint32_t> abort{};     // nonzero: the owner (or a peer that saw it die) failed
  alignas(64) RoundShape shape[2]{};
  alignas(64) pthread_mutex_t alive{};  // robust, process-shared; held by the owner while it runs
};
static_assert(sizeof(Header) <= header_bytes);
static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

// Wrap-safe "counter reached round".
[[nodiscard]] inline bool reached(std::uint32_t counter, std::uint32_t round) noexcept {
  return static_cast<std::int32_t>(counter - round) >= 0;
}

inline void futex_wake(std::atomic<std::uint32_t>& word) noexcept {
  static_cast<void>(::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word), FUTEX_WAKE, INT_MAX, nullptr,
                              nullptr, 0));
}
// Shared (not PRIVATE) futex: the word lives in a MAP_SHARED mapping that
// other processes map at other addresses.
inline void futex_wait(std::atomic<std::uint32_t>& word, std::uint32_t expected,
                       std::chrono::microseconds slice) noexcept {
  timespec timeout{static_cast<time_t>(slice.count() / 1000000), static_cast<long>(slice.count() % 1000000) * 1000};
  static_cast<void>(::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&word), FUTEX_WAIT, expected, &timeout,
                              nullptr, 0));
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline std::string hex_name(const wire::Digest& digest) {
  constexpr char digits[] = "0123456789abcdef";
  std::string name = "/mirage-tp-";
  for (std::size_t index = 0; index < 16; ++index) {
    const auto value = std::to_integer<unsigned>(digest[index]);
    name += digits[value >> 4];
    name += digits[value & 15];
  }
  return name;
}

}  // namespace shm_detail

// How a segment is laid out after its header page: `extra` bytes (a multiple
// of 4096; the stream mode's words and records), then `tables` tables of
// world x chunk bytes. S2 (shm): two tables, no extra region.
struct ShmLayout final {
  std::uint32_t tables{2};
  std::uint32_t extra{0};
  friend bool operator==(const ShmLayout&, const ShmLayout&) = default;
};

// One rank's segment, as its owner (create) or a co-located peer (open).
class ShmSegment final {
 public:
  using Header = shm_detail::Header;

  [[nodiscard]] static std::size_t bytes_for(std::uint32_t world, std::size_t chunk, ShmLayout layout = {}) noexcept {
    return shm_detail::header_bytes + layout.extra + std::size_t{layout.tables} * world * chunk;
  }

  // The owner: unlinks a stale segment of an earlier run under this name,
  // creates it (O_EXCL, 0600), touches every page (so the caller's Rule H
  // window measures it) and locks the alive mutex on the calling thread.
  static ShmSegment create(const wire::Digest& name_digest, std::uint32_t world, std::uint32_t rank,
                           std::size_t chunk, ShmLayout layout = {}) {
    detail::require(layout.tables >= 2 && layout.extra % 4096 == 0, "TP shm collective segment layout differs");
    ShmSegment segment;
    segment.name_ = shm_detail::hex_name(name_digest);
    segment.bytes_ = bytes_for(world, chunk, layout);
    segment.owner_ = true;
    static_cast<void>(::shm_unlink(segment.name_.c_str()));  // a stale one of an earlier run
    const int fd = ::shm_open(segment.name_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) throw std::runtime_error("TP shm collective segment create failed: " + std::string(std::strerror(errno)));
    segment.linked_ = true;
    // Allocated now (Rule H measures it; a full /dev/shm fails here with
    // ENOSPC, never later with SIGBUS); the pages read as zero.
    int error = ::fchmod(fd, S_IRUSR | S_IWUSR) == 0 ? 0 : errno;
    if (error == 0) error = ::posix_fallocate(fd, 0, static_cast<off_t>(segment.bytes_));
    if (error == 0) {
      segment.map(fd);
      if (segment.base_ == nullptr) error = errno;
    }
    ::close(fd);
    if (error != 0) {
      segment.unlink();
      throw std::runtime_error("TP shm collective segment of " + std::to_string(segment.bytes_) +
                               " bytes failed (/dev/shm size?): " + std::strerror(error));
    }
    auto* header = new (segment.base_) Header{};
    header->world = world;
    header->rank = rank;
    header->chunk_bytes = chunk;
    header->bytes = segment.bytes_;
    header->tables = layout.tables;
    header->extra_bytes = layout.extra;
    header->tag = name_digest;
    pthread_mutexattr_t attributes;
    pthread_mutexattr_init(&attributes);
    pthread_mutexattr_setpshared(&attributes, PTHREAD_PROCESS_SHARED);
    pthread_mutexattr_setrobust(&attributes, PTHREAD_MUTEX_ROBUST);
    const bool alive = pthread_mutex_init(&header->alive, &attributes) == 0 && pthread_mutex_lock(&header->alive) == 0;
    pthread_mutexattr_destroy(&attributes);
    if (!alive) {
      segment.unlink();
      throw std::runtime_error("TP shm collective alive mutex failed");
    }
    segment.locked_ = true;
    std::atomic_thread_fence(std::memory_order_release);
    std::atomic_ref<std::uint64_t>(header->magic).store(shm_detail::magic, std::memory_order_release);
    return segment;
  }

  // A co-located peer's segment (it exists: every rank creates its own before
  // it accepts or makes a TCP connection). Fails if it is missing (that rank
  // runs on another host, in another IPC namespace, or under another group
  // identity) or its header differs.
  static ShmSegment open(const wire::Digest& name_digest, std::uint32_t world, std::uint32_t rank, std::size_t chunk,
                         ShmLayout layout = {}) {
    ShmSegment segment;
    segment.name_ = shm_detail::hex_name(name_digest);
    segment.bytes_ = bytes_for(world, chunk, layout);
    const int fd = ::shm_open(segment.name_.c_str(), O_RDWR | O_CLOEXEC, 0);
    if (fd < 0)
      throw std::runtime_error("TP shm collective: rank " + std::to_string(rank) +
                               "'s segment is not on this host (" + std::strerror(errno) +
                               "): the plan places it here, so its process runs elsewhere, in another IPC "
                               "namespace (containers need a shared /dev/shm, e.g. --ipc=host) or with another "
                               "deployment identity");
    struct stat status {};
    const bool sized = ::fstat(fd, &status) == 0 && static_cast<std::size_t>(status.st_size) == segment.bytes_ &&
                       (status.st_mode & 0777) == 0600;
    if (sized) segment.map(fd);
    ::close(fd);
    detail::require(sized && segment.base_ != nullptr,
                    "TP shm collective: rank " + std::to_string(rank) + "'s segment size or mode differs");
    auto* header = segment.header();
    detail::require(std::atomic_ref<std::uint64_t>(header->magic).load(std::memory_order_acquire) ==
                            shm_detail::magic &&
                        header->world == world && header->rank == rank && header->chunk_bytes == chunk &&
                        header->bytes == segment.bytes_ && header->tables == layout.tables &&
                        header->extra_bytes == layout.extra && header->tag == name_digest,
                    "TP shm collective: rank " + std::to_string(rank) + "'s segment header differs");
    return segment;
  }

  ShmSegment() = default;
  ShmSegment(ShmSegment&& other) noexcept { *this = std::move(other); }
  ShmSegment& operator=(ShmSegment&& other) noexcept {
    if (this != &other) {
      release();
      name_ = std::move(other.name_);
      base_ = std::exchange(other.base_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
      owner_ = std::exchange(other.owner_, false);
      linked_ = std::exchange(other.linked_, false);
      locked_ = std::exchange(other.locked_, false);
    }
    return *this;
  }
  ShmSegment(const ShmSegment&) = delete;
  ShmSegment& operator=(const ShmSegment&) = delete;
  ~ShmSegment() { release(); }

  [[nodiscard]] Header* header() const noexcept { return static_cast<Header*>(base_); }
  // The [world][n] table of rounds with this parity (world x chunk bytes);
  // the stream mode: of ring slot `parity` (0 .. tables - 1).
  [[nodiscard]] std::byte* table(std::uint32_t parity) const noexcept {
    const auto* h = header();
    return static_cast<std::byte*>(base_) + shm_detail::header_bytes + h->extra_bytes +
           std::size_t{parity} * h->world * h->chunk_bytes;
  }
  // The extra region after the header page (ShmLayout::extra bytes).
  [[nodiscard]] std::byte* extra() const noexcept { return static_cast<std::byte*>(base_) + shm_detail::header_bytes; }
  [[nodiscard]] void* base() const noexcept { return base_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] const std::string& name() const noexcept { return name_; }
  [[nodiscard]] bool linked() const noexcept { return linked_; }

  // The owner removes the name once every peer mapped it (and at close); the
  // mapping stays valid until every process unmapped it.
  void unlink() noexcept {
    if (owner_ && linked_) static_cast<void>(::shm_unlink(name_.c_str()));
    linked_ = false;
  }

  // A peer's liveness: false once its owner process died (EOWNERDEAD; also
  // marks the segment aborted so other waiters see it without the lock) or
  // released it (closed). Any thread.
  [[nodiscard]] bool owner_alive() noexcept {
    auto* h = header();
    if (h->abort.load(std::memory_order_acquire) != 0) return false;
    const int status = pthread_mutex_trylock(&h->alive);
    if (status == EBUSY) return true;
    if (status == EOWNERDEAD || status == 0) {
      // A dead owner cannot unlink its name any more: the first peer that
      // sees it does (a closed owner already did).
      if (status == EOWNERDEAD) static_cast<void>(::shm_unlink(name_.c_str()));
      h->abort.store(2, std::memory_order_release);
      wake_all();
      static_cast<void>(pthread_mutex_unlock(&h->alive));
    }
    return false;
  }
  void wake_all() noexcept {
    auto* h = header();
    shm_detail::futex_wake(h->arrived);
    shm_detail::futex_wake(h->complete);
  }

 private:
  void map(int fd) noexcept {
    void* base = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    base_ = base == MAP_FAILED ? nullptr : base;
  }
  void release() noexcept {
    if (base_ != nullptr && owner_ && locked_) static_cast<void>(pthread_mutex_unlock(&header()->alive));
    locked_ = false;
    unlink();
    if (base_ != nullptr) static_cast<void>(::munmap(base_, bytes_));
    base_ = nullptr;
  }

  std::string name_;
  void* base_{};
  std::size_t bytes_{};
  bool owner_{}, linked_{}, locked_{};
};

}  // namespace mirage::tp2_serving

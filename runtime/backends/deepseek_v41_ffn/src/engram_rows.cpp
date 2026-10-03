#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"

#include <linux/io_uring.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

// Older uapi headers lack these (kernel 6.0 / 6.1); the ring falls back when the
// running kernel rejects them.
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif

namespace mirage::backends::deepseek_v41_ffn {
namespace {

constexpr std::size_t kRefsPerPosition = engram_tables * engram_columns;  // 48
constexpr std::uint32_t kNoSlot = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint8_t kFree = 0, kPending = 1, kReady = 2, kError = 3;
constexpr std::size_t kPlanBatch = 64;  // positions per planner lock hold

bool fail(std::string* reason, const std::string& text) {
  if (reason != nullptr) *reason = text;
  return false;
}

std::uint64_t now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

std::size_t latency_bucket(std::uint64_t nanoseconds) noexcept {
  // Quarter-octave buckets over microseconds: 4 * log2(us), clamped.
  const double microseconds = static_cast<double>(nanoseconds) / 1000.0;
  if (microseconds < 1.0) return 0;
  const auto bucket = static_cast<std::size_t>(4.0 * std::log2(microseconds));
  return std::min(bucket, engram_latency_buckets - 1);
}

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
  return (value + alignment - 1) / alignment * alignment;
}

bool valid_parameters(const EngramHashParameters& parameters, std::string* reason) {
  if (parameters.token_map.size() != engram_vocab ||
      parameters.primes.size() != engram_tables * engram_columns ||
      parameters.offsets.size() != engram_tables * engram_columns ||
      parameters.multipliers.size() != engram_tables * engram_max_ngram) {
    return fail(reason, "Engram hash parameter shapes differ");
  }
  std::int64_t largest = parameters.pad_id;
  for (const auto token : parameters.token_map) {
    if (token < 0) return fail(reason, "Engram token map holds a negative ID");
    largest = std::max<std::int64_t>(largest, token);
  }
  if (parameters.pad_id < 0) return fail(reason, "Engram pad ID is negative");
  for (const auto multiplier : parameters.multipliers) {
    // The official bound keeps token * multiplier inside int64.
    if (multiplier <= 0 || multiplier > std::numeric_limits<std::int64_t>::max() / (largest + 1))
      return fail(reason, "Engram hash multiplier exceeds the int64 bound");
  }
  for (const auto prime : parameters.primes)
    if (prime <= 0) return fail(reason, "Engram hash modulus is not positive");
  for (const auto offset : parameters.offsets)
    if (offset < 0) return fail(reason, "Engram hash offset is negative");
  return true;
}

// Compressed IDs of positions position-3 .. position+count-1 are read through
// `compressed(p)`; position < shift pads exactly like the official clamp+mask.
template <typename Compressed>
void hash_table_positions(const EngramHashParameters& parameters, std::size_t table,
                          std::uint64_t position, std::size_t count,
                          const Compressed& compressed, std::int64_t* output,
                          std::size_t output_stride) {
  const auto* multipliers = parameters.multipliers.data() + table * engram_max_ngram;
  const auto* primes = parameters.primes.data() + table * engram_columns;
  const auto* offsets = parameters.offsets.data() + table * engram_columns;
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t current = position + index;
    std::int64_t rolling[engram_max_ngram];
    bool blocked = false;
    std::int64_t product = 0;
    for (std::size_t shift = 0; shift < engram_max_ngram; ++shift) {
      blocked = blocked || current < shift;
      const std::int64_t token = blocked ? parameters.pad_id : compressed(current - shift);
      product = shift == 0 ? token * multipliers[0] : (product ^ (token * multipliers[shift]));
      rolling[shift] = product;
    }
    auto* row = output + index * output_stride;
    for (std::size_t column = 0; column < engram_columns; ++column) {
      const std::int64_t value = rolling[column / 8 + 1];
      row[column] = value % primes[column] + offsets[column];
    }
  }
}

// ---- io_uring (raw syscalls, one ring per I/O thread) ----------------------------

class Ring {
 public:
  Ring() = default;
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  ~Ring() { close(); }

  bool open(unsigned entries, std::span<const int> files, std::string* reason) {
    io_uring_params parameters{};
    // Created on the thread that submits: SINGLE_ISSUER + DEFER_TASKRUN keep
    // completion work on this thread; fall back to plain rings on old kernels.
    parameters.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_DEFER_TASKRUN;
    fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &parameters));
    if (fd_ < 0 && errno == EINVAL) {
      parameters = io_uring_params{};
      fd_ = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &parameters));
    }
    if (fd_ < 0) return fail(reason, "io_uring_setup: " + std::string(std::strerror(errno)));
    sq_bytes_ = parameters.sq_off.array + parameters.sq_entries * sizeof(unsigned);
    cq_bytes_ = parameters.cq_off.cqes + parameters.cq_entries * sizeof(io_uring_cqe);
    sqe_bytes_ = parameters.sq_entries * sizeof(io_uring_sqe);
    sq_ = ::mmap(nullptr, sq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                 IORING_OFF_SQ_RING);
    cq_ = ::mmap(nullptr, cq_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_,
                 IORING_OFF_CQ_RING);
    sqes_ = static_cast<io_uring_sqe*>(::mmap(nullptr, sqe_bytes_, PROT_READ | PROT_WRITE,
                                              MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES));
    if (sq_ == MAP_FAILED || cq_ == MAP_FAILED || sqes_ == MAP_FAILED)
      return fail(reason, "io_uring mmap failed");
    auto* sq = static_cast<char*>(sq_);
    auto* cq = static_cast<char*>(cq_);
    sq_tail_ = reinterpret_cast<unsigned*>(sq + parameters.sq_off.tail);
    sq_mask_ = *reinterpret_cast<unsigned*>(sq + parameters.sq_off.ring_mask);
    sq_array_ = reinterpret_cast<unsigned*>(sq + parameters.sq_off.array);
    cq_head_ = reinterpret_cast<unsigned*>(cq + parameters.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(cq + parameters.cq_off.tail);
    cq_mask_ = *reinterpret_cast<unsigned*>(cq + parameters.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(cq + parameters.cq_off.cqes);
    entries_ = parameters.sq_entries;
    if (::syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, files.data(),
                  static_cast<unsigned>(files.size())) != 0)
      return fail(reason, "IORING_REGISTER_FILES: " + std::string(std::strerror(errno)));
    return true;
  }

  [[nodiscard]] unsigned entries() const noexcept { return entries_; }

  void prepare_read(unsigned file, void* buffer, unsigned bytes, std::uint64_t offset,
                    std::uint64_t data) noexcept {
    const unsigned tail = *sq_tail_ + pending_;
    const unsigned index = tail & sq_mask_;
    io_uring_sqe& sqe = sqes_[index];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ;
    sqe.flags = IOSQE_FIXED_FILE;
    sqe.fd = static_cast<int>(file);
    sqe.addr = reinterpret_cast<std::uint64_t>(buffer);
    sqe.len = bytes;
    sqe.off = offset;
    sqe.user_data = data;
    sq_array_[index] = index;
    ++pending_;
  }

  // Submits prepared SQEs and waits for `wait` completions. Returns false on a
  // hard error (the caller poisons the service).
  bool enter(unsigned wait) noexcept {
    if (pending_ != 0) __atomic_store_n(sq_tail_, *sq_tail_ + pending_, __ATOMIC_RELEASE);
    unsigned submit = pending_;
    pending_ = 0;
    for (;;) {
      const long result = ::syscall(__NR_io_uring_enter, fd_, submit, wait,
                                    wait != 0 ? IORING_ENTER_GETEVENTS : 0u, nullptr, 0);
      if (result >= 0) {
        submit -= static_cast<unsigned>(result);
        if (submit == 0) return true;
        continue;  // partial submission: push the rest
      }
      if (errno == EINTR || errno == EAGAIN || errno == EBUSY) {
        if (submit == 0 && wait == 0) return true;
        continue;
      }
      return false;
    }
  }

  template <typename Handler>
  unsigned reap(const Handler& handler) noexcept {
    unsigned head = *cq_head_;
    const unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    unsigned count = 0;
    for (; head != tail; ++head, ++count) {
      const io_uring_cqe& completion = cqes_[head & cq_mask_];
      handler(completion.user_data, completion.res);
    }
    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    return count;
  }

  void close() noexcept {
    if (sqes_ != nullptr && sqes_ != MAP_FAILED) ::munmap(sqes_, sqe_bytes_);
    if (cq_ != nullptr && cq_ != MAP_FAILED) ::munmap(cq_, cq_bytes_);
    if (sq_ != nullptr && sq_ != MAP_FAILED) ::munmap(sq_, sq_bytes_);
    if (fd_ >= 0) ::close(fd_);
    sqes_ = nullptr;
    cq_ = sq_ = nullptr;
    fd_ = -1;
  }

 private:
  int fd_{-1};
  void* sq_{};
  void* cq_{};
  io_uring_sqe* sqes_{};
  std::size_t sq_bytes_{}, cq_bytes_{}, sqe_bytes_{};
  unsigned* sq_tail_{};
  unsigned sq_mask_{};
  unsigned* sq_array_{};
  unsigned* cq_head_{};
  unsigned* cq_tail_{};
  unsigned cq_mask_{};
  io_uring_cqe* cqes_{};
  unsigned entries_{};
  unsigned pending_{};
};

// ---- layout of the single activation-time mapping ---------------------------------

struct Layout {
  std::size_t slots{}, index_capacity{}, ring_positions{}, token_capacity{};
  std::size_t alignment{}, weight_span{}, scale_span{}, rows_per_thread{}, io_threads{};
  std::size_t slot_data{}, slot_key{}, slot_pins{}, slot_state{}, slot_clock{}, index{},
      refs{}, tokens{}, jobs{}, token_map{}, bounce{}, total{};
};

Layout make_layout(const EngramRowServiceConfig& config, std::size_t alignment) {
  Layout layout;
  layout.slots = config.cache_rows;
  layout.index_capacity = 1;
  while (layout.index_capacity < 2 * layout.slots) layout.index_capacity <<= 1;
  layout.ring_positions = 2 * config.window_positions;
  layout.token_capacity = config.max_request_tokens;
  layout.alignment = alignment;
  // A 256 B weight row straddles at most one alignment boundary; 8 B scale rows
  // never do (offsets are 8-aligned).
  layout.weight_span = align_up(engram_weight_row_bytes, alignment) + alignment;
  layout.scale_span = alignment;
  layout.rows_per_thread = std::max<std::size_t>(1, config.queue_depth / 2);
  layout.io_threads = config.io_threads;
  std::size_t cursor = 0;
  const auto take = [&](std::size_t bytes, std::size_t align) {
    cursor = align_up(cursor, align);
    const std::size_t at = cursor;
    cursor += bytes;
    return at;
  };
  layout.slot_data = take(layout.slots * engram_row_bytes, 4096);
  layout.slot_key = take(layout.slots * sizeof(std::uint32_t), 64);
  layout.slot_pins = take(layout.slots * sizeof(std::uint32_t), 64);
  layout.slot_state = take(layout.slots, 64);
  layout.slot_clock = take(layout.slots, 64);
  layout.index = take(layout.index_capacity * sizeof(std::uint64_t), 64);
  layout.refs = take(layout.ring_positions * kRefsPerPosition * sizeof(std::uint32_t), 64);
  layout.tokens = take(layout.token_capacity * sizeof(std::int32_t), 64);
  layout.jobs = take(layout.slots * sizeof(std::uint32_t), 64);
  layout.token_map = take(engram_vocab * sizeof(std::int32_t), 64);
  layout.bounce = take(layout.io_threads * layout.rows_per_thread *
                           (layout.weight_span + layout.scale_span),
                       std::max<std::size_t>(alignment, 4096));
  layout.total = align_up(cursor, 4096);
  return layout;
}

bool open_direct(int source, int* direct, std::uint64_t* file_bytes, std::size_t* alignment,
                 std::string* reason) {
  struct stat original{};
  if (source < 0 || ::fstat(source, &original) != 0 || !S_ISREG(original.st_mode))
    return fail(reason, "Engram table descriptor is not a regular file");
  const std::string path = "/proc/self/fd/" + std::to_string(source);
  const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0) return fail(reason, "Engram O_DIRECT reopen failed: " + std::string(std::strerror(errno)));
  struct stat reopened{};
  if (::fstat(fd, &reopened) != 0 || reopened.st_dev != original.st_dev ||
      reopened.st_ino != original.st_ino) {
    ::close(fd);
    return fail(reason, "Engram O_DIRECT reopen changed file identity");
  }
  const auto size = static_cast<std::uint64_t>(reopened.st_size);
  // Smallest offset/length/memory alignment this file accepts for O_DIRECT,
  // probed on the file itself (512 B logical blocks on the Head's NVMe).
  std::size_t required = 0;
  void* probe = nullptr;
  if (size >= 8192 && ::posix_memalign(&probe, 4096, 8192) == 0) {
    for (const std::size_t candidate : {std::size_t{512}, std::size_t{4096}}) {
      auto* buffer = static_cast<char*>(probe) + candidate;
      if (::pread(fd, buffer, candidate, static_cast<off_t>(candidate)) ==
          static_cast<ssize_t>(candidate)) {
        required = candidate;
        break;
      }
    }
    std::free(probe);
  }
  if (required == 0) {
    ::close(fd);
    return fail(reason, "Engram table does not support O_DIRECT reads");
  }
  *alignment = std::max(*alignment, required);
  *direct = fd;
  *file_bytes = size;
  return true;
}

bool same_file(int left, int right) noexcept {
  struct stat a{}, b{};
  return ::fstat(left, &a) == 0 && ::fstat(right, &b) == 0 && a.st_dev == b.st_dev &&
         a.st_ino == b.st_ino;
}

bool valid_table(const EngramRowTable& table, std::uint64_t weight_file_bytes,
                 std::uint64_t scale_file_bytes, bool one_file, std::string* reason) {
  const std::uint64_t rows = table.rows;
  if (rows == 0 || rows >= (std::uint64_t{1} << 31) ||
      table.scale_offset % engram_scale_row_bytes != 0 ||
      table.weight_offset > weight_file_bytes ||
      rows > (weight_file_bytes - table.weight_offset) / engram_weight_row_bytes ||
      table.scale_offset > scale_file_bytes ||
      rows > (scale_file_bytes - table.scale_offset) / engram_scale_row_bytes)
    return fail(reason, "Engram table extent differs from its file");
  // In one shard the tensors must not overlap (catches a wrong row count).
  const std::uint64_t weight_end = table.weight_offset + rows * engram_weight_row_bytes;
  const std::uint64_t scale_end = table.scale_offset + rows * engram_scale_row_bytes;
  if (one_file && !(weight_end <= table.scale_offset || scale_end <= table.weight_offset))
    return fail(reason, "Engram weight and scale tensors overlap");
  return true;
}

class Service final : public EngramRowService {
 public:
  ~Service() override { shutdown(); }

  bool start(const EngramRowServiceConfig& config, std::string* reason) {
    config_ = config;
    if (!valid_parameters(config.hash, reason)) return false;
    if (config.window_positions == 0 || config.io_threads == 0 || config.io_threads > 16 ||
        config.queue_depth < 2 || config.queue_depth > 4096 || config.max_request_tokens == 0)
      return fail(reason, "Engram service configuration is invalid");
    if (config.cache_rows < minimum_slots(config) || config.cache_rows >= kNoSlot)
      return fail(reason, "Engram cache must hold two full windows plus in-flight rows");
    std::size_t alignment = 512;
    for (std::size_t table = 0; table < engram_tables; ++table) {
      const EngramRowTable& source = config.tables[table];
      std::uint64_t weight_bytes = 0, scale_bytes = 0;
      if (!open_direct(source.weight_fd, &direct_[2 * table], &weight_bytes, &alignment, reason) ||
          !open_direct(source.scale_fd, &direct_[2 * table + 1], &scale_bytes, &alignment, reason) ||
          !valid_table(source, weight_bytes, scale_bytes,
                       same_file(direct_[2 * table], direct_[2 * table + 1]), reason))
        return false;
      tables_[table] = source;
    }
    layout_ = make_layout(config, alignment);
    void* base = ::mmap(nullptr, layout_.total, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    if (base == MAP_FAILED) return fail(reason, "Engram service memory reservation failed");
    base_ = static_cast<std::byte*>(base);
    slot_data_ = base_ + layout_.slot_data;
    slot_key_ = reinterpret_cast<std::uint32_t*>(base_ + layout_.slot_key);
    slot_pins_ = reinterpret_cast<std::uint32_t*>(base_ + layout_.slot_pins);
    slot_state_ = reinterpret_cast<std::uint8_t*>(base_ + layout_.slot_state);
    slot_clock_ = reinterpret_cast<std::uint8_t*>(base_ + layout_.slot_clock);
    index_ = reinterpret_cast<std::uint64_t*>(base_ + layout_.index);
    refs_ = reinterpret_cast<std::uint32_t*>(base_ + layout_.refs);
    tokens_ = reinterpret_cast<std::int32_t*>(base_ + layout_.tokens);
    jobs_ = reinterpret_cast<std::uint32_t*>(base_ + layout_.jobs);
    auto* token_map = reinterpret_cast<std::int32_t*>(base_ + layout_.token_map);
    std::copy(config.hash.token_map.begin(), config.hash.token_map.end(), token_map);
    max_compressed_ = std::max<std::int64_t>(
        config.hash.pad_id, *std::max_element(config.hash.token_map.begin(), config.hash.token_map.end()));
    std::copy(config.hash.primes.begin(), config.hash.primes.end(), primes_.begin());
    std::copy(config.hash.offsets.begin(), config.hash.offsets.end(), offsets_.begin());
    std::copy(config.hash.multipliers.begin(), config.hash.multipliers.end(), multipliers_.begin());
    parameters_ = EngramHashParameters{
        std::span<const std::int32_t>(token_map, engram_vocab), primes_, offsets_,
        multipliers_, config.hash.pad_id};
    index_bits_ = 0;
    while ((std::size_t{1} << index_bits_) < layout_.index_capacity) ++index_bits_;
    index_mask_ = layout_.index_capacity - 1;
    // All slots start free (kFree, unpinned, clock 0) courtesy of the zeroed map.
    unpinned_ = layout_.slots;

    try {
      planner_ = std::thread([this] { plan_loop(); });
      for (std::size_t index = 0; index < layout_.io_threads; ++index)
        workers_.emplace_back([this, index] { io_loop(index); });
    } catch (...) {
      return fail(reason, "Engram service thread start failed");
    }
    std::unique_lock lock(mutex_);
    started_cv_.wait(lock, [&] { return workers_started_ == layout_.io_threads; });
    if (!start_error_.empty()) return fail(reason, start_error_);
    return true;
  }

  static std::size_t minimum_slots(const EngramRowServiceConfig& config) {
    return 2 * config.window_positions * kRefsPerPosition +
           static_cast<std::size_t>(config.io_threads) * std::max(1u, config.queue_depth / 2);
  }
  static std::size_t bytes(const EngramRowServiceConfig& config) {
    return make_layout(config, 4096).total;  // upper bound over O_DIRECT alignments
  }

  bool submit(std::uint64_t position, std::span<const std::int32_t> context,
              std::span<const std::int32_t> tokens, std::string* reason) override {
    return submit_any(position, context, {}, tokens, reason);
  }
  bool submit_compressed(std::uint64_t position, std::span<const std::int64_t> compressed_context,
                         std::span<const std::int32_t> tokens, std::string* reason) override {
    return submit_any(position, {}, compressed_context, tokens, reason);
  }

  bool submit_any(std::uint64_t position, std::span<const std::int32_t> raw,
                  std::span<const std::int64_t> compressed, std::span<const std::int32_t> tokens,
                  std::string* reason) {
    const auto valid_token = [](std::int32_t token) {
      return token >= 0 && static_cast<std::size_t>(token) < engram_vocab;
    };
    if (!std::all_of(tokens.begin(), tokens.end(), valid_token))
      return fail(reason, "Engram token ID outside the vocabulary");
    if (!std::all_of(raw.begin(), raw.end(), valid_token))
      return fail(reason, "Engram context token outside the vocabulary");
    for (const auto id : compressed)
      if (id < 0 || id > max_compressed_) return fail(reason, "Engram compressed context ID is invalid");
    {
      std::unique_lock lock(mutex_);
      if (poisoned_) return fail(reason, "Engram service is poisoned by an I/O failure");
      std::array<std::int64_t, 3> context{};
      std::size_t count = 0;
      if (!lookback_locked(position, raw, compressed, &context, &count, reason)) return false;
      bool append = active_ && position == end_;
      for (std::size_t index = 0; append && index < count; ++index)
        append = compressed_locked(position - count + index) == context[index];
      if (!append) restart_locked(position, context, count);
      if (tokens.size() > layout_.token_capacity - (end_ - begin_)) compact_locked();
      if (tokens.size() > layout_.token_capacity - (end_ - begin_))
        return fail(reason, "Engram request exceeds max_request_tokens");
      std::copy(tokens.begin(), tokens.end(), tokens_ + (end_ - begin_));
      end_ += tokens.size();
      stats_.submitted_positions.fetch_add(tokens.size(), std::memory_order_relaxed);
    }
    plan_cv_.notify_one();
    return true;
  }

  bool fill(std::size_t table, std::uint64_t position, std::size_t tokens, std::byte* weight,
            std::byte* scale, std::string* reason) override {
    if (table >= engram_tables || weight == nullptr || scale == nullptr)
      return fail(reason, "Engram fill arguments are invalid");
    const std::uint64_t end = position + tokens;
    const std::uint64_t start_ns = now_ns();
    bool waited = false;
    {
      std::unique_lock lock(mutex_);
      if (!active_ || position < start_ || end > end_ || position < released_[table])
        return fail(reason, "Engram fill range is outside the submitted positions");
      if (tokens > layout_.ring_positions / 2)
        return fail(reason, "Engram fill exceeds one planning window");
      release_locked(table, position);
      plan_cv_.notify_one();
      if (end > std::min(released_[0], released_[1]) + layout_.ring_positions)
        return fail(reason, "Engram fill is more than two windows ahead of the other table");
      if (planned_[table] < end) {
        waited = true;
        plan_done_cv_.wait(lock, [&] { return planned_[table] >= end || poisoned_ || stopping_; });
      }
      if (poisoned_ || stopping_) return fail(reason, "Engram service stopped or poisoned");
    }
    // Planned refs of [position, end) are pinned and cannot move until this
    // consumer releases them or restarts (same thread), so no lock is needed
    // while waiting for reads and copying.
    for (std::uint64_t current = position; current < end; ++current) {
      const std::uint32_t* refs = ring_refs(current, table);
      const std::size_t row = static_cast<std::size_t>(current - position);
      for (std::size_t column = 0; column < engram_columns; ++column) {
        const std::uint32_t slot = refs[column];
        if (state(slot) == kPending) {
          waited = true;
          wait_ready(slot);
        }
        if (state(slot) != kReady) return fail(reason, "Engram row read failed");
        const std::byte* source = slot_data_ + static_cast<std::size_t>(slot) * engram_row_bytes;
        std::memcpy(weight + (row * engram_columns + column) * engram_weight_row_bytes, source,
                    engram_weight_row_bytes);
        std::memcpy(scale + (row * engram_columns + column) * engram_scale_row_bytes,
                    source + engram_weight_row_bytes, engram_scale_row_bytes);
      }
    }
    stats_.fills.fetch_add(1, std::memory_order_relaxed);
    stats_.filled_rows.fetch_add(tokens * engram_columns, std::memory_order_relaxed);
    if (waited) stats_.fill_wait_ns.fetch_add(now_ns() - start_ns, std::memory_order_relaxed);
    return true;
  }

  void release(std::size_t table, std::uint64_t position_end) noexcept override {
    if (table >= engram_tables) return;
    {
      std::lock_guard lock(mutex_);
      if (!active_) return;
      release_locked(table, std::min(position_end, end_));
    }
    plan_cv_.notify_one();
  }

  bool hashes(std::uint64_t position, std::size_t tokens,
              std::span<std::int64_t> output) const override {
    std::lock_guard lock(mutex_);
    if (!active_ || position < begin_ || position + tokens > end_ ||
        output.size() != tokens * kRefsPerPosition)
      return false;
    for (std::size_t table = 0; table < engram_tables; ++table)
      hash_table_positions(parameters_, table, position, tokens,
                           [&](std::uint64_t p) { return compressed_locked(p); },
                           output.data() + table * engram_columns, kRefsPerPosition);
    return true;
  }

  std::size_t backlog_rows() const noexcept override {
    return pending_rows_[0].load(std::memory_order_relaxed) +
           pending_rows_[1].load(std::memory_order_relaxed);
  }
  EngramIoPressure pressure() const noexcept override {
    if (pending_rows_[0].load(std::memory_order_relaxed) != 0 ||
        (waiting_fills_.load(std::memory_order_relaxed) != 0 && backlog_rows() != 0))
      return EngramIoPressure::urgent;
    return pending_rows_[1].load(std::memory_order_relaxed) != 0 ? EngramIoPressure::background
                                                                  : EngramIoPressure::idle;
  }
  EngramRowStats stats() const noexcept override {
    EngramRowStats result;
    const auto get = [](const std::atomic<std::uint64_t>& value) {
      return value.load(std::memory_order_relaxed);
    };
    result.submitted_positions = get(stats_.submitted_positions);
    result.row_refs = get(stats_.row_refs);
    result.cache_hits = get(stats_.cache_hits);
    result.row_reads = get(stats_.row_reads);
    result.read_ios = get(stats_.read_ios);
    result.read_bytes = get(stats_.read_bytes);
    result.evictions = get(stats_.evictions);
    result.window_restarts = get(stats_.window_restarts);
    result.fills = get(stats_.fills);
    result.filled_rows = get(stats_.filled_rows);
    result.fill_wait_ns = get(stats_.fill_wait_ns);
    result.max_backlog_rows = get(stats_.max_backlog_rows);
    result.planner_capacity_waits = get(stats_.planner_capacity_waits);
    result.read_errors = get(stats_.read_errors);
    for (std::size_t bucket = 0; bucket < engram_latency_buckets; ++bucket)
      result.read_latency[bucket] = get(stats_.read_latency[bucket]);
    return result;
  }

 private:
  struct Counters {
    std::atomic<std::uint64_t> submitted_positions{}, row_refs{}, cache_hits{}, row_reads{},
        read_ios{}, read_bytes{}, evictions{}, window_restarts{}, fills{}, filled_rows{},
        fill_wait_ns{}, max_backlog_rows{}, planner_capacity_waits{}, read_errors{};
    std::array<std::atomic<std::uint64_t>, engram_latency_buckets> read_latency{};
  };

  std::uint8_t state(std::uint32_t slot) const noexcept {
    return std::atomic_ref<std::uint8_t>(slot_state_[slot]).load(std::memory_order_acquire);
  }
  void set_state(std::uint32_t slot, std::uint8_t value) noexcept {
    std::atomic_ref<std::uint8_t>(slot_state_[slot]).store(value, std::memory_order_release);
  }
  std::uint32_t* ring_refs(std::uint64_t position, std::size_t table) const noexcept {
    return refs_ + ((position % layout_.ring_positions) * engram_tables + table) * engram_columns;
  }

  std::int64_t compressed_locked(std::uint64_t position) const noexcept {
    return position >= begin_
               ? parameters_.token_map[static_cast<std::size_t>(tokens_[position - begin_])]
               : context_[static_cast<std::size_t>(context_count_ - (begin_ - position))];
  }

  // True when the retained sequence holds the compressed look-back of `position`.
  bool holds_lookback_locked(std::uint64_t position) const noexcept {
    const std::uint64_t need = std::min<std::uint64_t>(position, 3);
    return active_ && position <= end_ && position - need + context_count_ >= begin_;
  }

  // Resolves the compressed look-back of `position` from the caller (raw or
  // compressed) or, when the caller passes none, from the retained sequence.
  bool lookback_locked(std::uint64_t position, std::span<const std::int32_t> raw,
                       std::span<const std::int64_t> compressed, std::array<std::int64_t, 3>* out,
                       std::size_t* count, std::string* reason) const noexcept {
    const std::size_t need = static_cast<std::size_t>(std::min<std::uint64_t>(position, 3));
    *count = need;
    if (raw.empty() && compressed.empty()) {
      if (need != 0 && !holds_lookback_locked(position))
        return fail(reason, "Engram look-back is not retained: pass the context");
      for (std::size_t index = 0; index < need; ++index)
        (*out)[index] = compressed_locked(position - need + index);
      return true;
    }
    if (raw.size() + compressed.size() != need)
      return fail(reason, "Engram context must hold min(position, 3) tokens");
    for (std::size_t index = 0; index < need; ++index)
      (*out)[index] = raw.empty() ? compressed[index]
                                  : parameters_.token_map[static_cast<std::size_t>(raw[index])];
    return true;
  }

  // ---- slot index (linear probing, backward-shift deletion) ----
  std::size_t home(std::uint32_t key) const noexcept {
    return static_cast<std::size_t>((static_cast<std::uint64_t>(key) * 0x9E3779B97F4A7C15ull) >>
                                    (64 - index_bits_));
  }
  std::uint32_t find(std::uint32_t key) const noexcept {
    const std::uint64_t tag = static_cast<std::uint64_t>(key) + 1;
    for (std::size_t at = home(key);; at = (at + 1) & index_mask_) {
      const std::uint64_t entry = index_[at];
      if (entry == 0) return kNoSlot;
      if ((entry >> 32) == tag) return static_cast<std::uint32_t>(entry);
    }
  }
  void insert(std::uint32_t key, std::uint32_t slot) noexcept {
    std::size_t at = home(key);
    while (index_[at] != 0) at = (at + 1) & index_mask_;
    index_[at] = ((static_cast<std::uint64_t>(key) + 1) << 32) | slot;
  }
  void erase(std::uint32_t key) noexcept {
    const std::uint64_t tag = static_cast<std::uint64_t>(key) + 1;
    std::size_t hole = home(key);
    while ((index_[hole] >> 32) != tag) hole = (hole + 1) & index_mask_;
    for (std::size_t next = (hole + 1) & index_mask_;; next = (next + 1) & index_mask_) {
      const std::uint64_t entry = index_[next];
      if (entry == 0) break;
      const std::size_t wanted = home(static_cast<std::uint32_t>((entry >> 32) - 1));
      // Move `entry` into the hole unless its home lies cyclically in (hole, next].
      const bool stays = hole <= next ? (wanted > hole && wanted <= next)
                                      : (wanted > hole || wanted <= next);
      if (!stays) {
        index_[hole] = entry;
        hole = next;
      }
    }
    index_[hole] = 0;
  }

  // CLOCK over unpinned, settled slots. Returns kNoSlot when every unpinned slot
  // is still being read (transient after a restart).
  std::uint32_t victim_locked() noexcept {
    for (std::size_t tries = 0; tries < 2 * layout_.slots; ++tries) {
      const auto slot = static_cast<std::uint32_t>(hand_);
      hand_ = hand_ + 1 == layout_.slots ? 0 : hand_ + 1;
      const std::uint8_t current = state(slot);
      if (slot_pins_[slot] != 0 || current == kPending) continue;
      if (slot_clock_[slot] != 0) {
        slot_clock_[slot] = 0;
        continue;
      }
      if (current != kFree) {
        erase(slot_key_[slot]);
        stats_.evictions.fetch_add(1, std::memory_order_relaxed);
      }
      set_state(slot, kFree);
      return slot;
    }
    return kNoSlot;
  }

  void pin_locked(std::uint32_t slot) noexcept {
    if (slot_pins_[slot]++ == 0) --unpinned_;
    slot_clock_[slot] = 1;
  }
  void unpin_locked(std::uint32_t slot) noexcept {
    if (--slot_pins_[slot] == 0) ++unpinned_;
  }

  void release_locked(std::size_t table, std::uint64_t position_end) noexcept {
    const std::uint64_t planned_end = std::min(position_end, planned_[table]);
    for (std::uint64_t position = released_[table]; position < planned_end; ++position) {
      const std::uint32_t* refs = ring_refs(position, table);
      for (std::size_t column = 0; column < engram_columns; ++column) unpin_locked(refs[column]);
    }
    released_[table] = std::max(released_[table], position_end);
    planned_[table] = std::max(planned_[table], released_[table]);  // skip unneeded rows
  }

  void restart_locked(std::uint64_t position, const std::array<std::int64_t, 3>& context,
                      std::size_t count) noexcept {
    if (active_) {
      for (std::size_t table = 0; table < engram_tables; ++table) release_locked(table, end_);
      stats_.window_restarts.fetch_add(1, std::memory_order_relaxed);
    }
    active_ = true;
    start_ = begin_ = end_ = position;
    context_count_ = count;
    context_ = context;
    planned_ = {position, position};
    released_ = {position, position};
  }

  // Moves begin_ up to the first position that can still be hashed (3 look-back
  // tokens before the least planned position) and keeps those 3 as context.
  void compact_locked() noexcept {
    const std::uint64_t oldest = std::min(planned_[0], planned_[1]);
    const std::uint64_t keep_from = oldest > begin_ + 3 ? oldest - 3 : begin_;
    if (keep_from <= begin_) return;
    std::array<std::int64_t, 3> context{};
    const std::size_t count = static_cast<std::size_t>(std::min<std::uint64_t>(keep_from, 3));
    for (std::size_t index = 0; index < count; ++index)
      context[index] = compressed_locked(keep_from - count + index);
    std::memmove(tokens_, tokens_ + (keep_from - begin_),
                 static_cast<std::size_t>(end_ - keep_from) * sizeof(std::int32_t));
    context_ = context;
    context_count_ = count;
    begin_ = keep_from;
  }

  // ---- planner ----
  // Next (table, first position, count) in consumption order, or count 0.
  // Per window of W positions: table 0 up to the window end, then table 1.
  struct Work {
    std::size_t table{}, count{};
    std::uint64_t first{};
  };
  Work next_work_locked() const noexcept {
    const std::uint64_t window = config_.window_positions;
    const std::uint64_t lag_window_end =
        start_ + ((planned_[1] - start_) / window + 1) * window;
    const std::uint64_t ring_limit =
        std::min(released_[0], released_[1]) + layout_.ring_positions;
    const std::uint64_t t0_target = std::min({end_, lag_window_end, ring_limit});
    if (planned_[0] < t0_target)
      return {0, static_cast<std::size_t>(std::min<std::uint64_t>(t0_target - planned_[0], kPlanBatch)),
              planned_[0]};
    if (planned_[1] < planned_[0]) {
      const std::uint64_t t1_target = std::min(planned_[0], ring_limit);
      if (planned_[1] < t1_target)
        return {1, static_cast<std::size_t>(std::min<std::uint64_t>(t1_target - planned_[1], kPlanBatch)),
                planned_[1]};
    }
    return {};
  }
  bool capacity_blocked_locked() const noexcept {
    const std::uint64_t ring_limit =
        std::min(released_[0], released_[1]) + layout_.ring_positions;
    return (planned_[0] < end_ && planned_[0] >= ring_limit) ||
           (planned_[1] < planned_[0] && planned_[1] >= ring_limit);
  }

  void plan_loop() noexcept {
    std::array<std::int64_t, kPlanBatch * engram_columns> hashes{};
    std::array<std::uint32_t, kPlanBatch * engram_columns> fresh{};
    std::unique_lock lock(mutex_);
    while (!stopping_) {
      Work work = next_work_locked();
      if (work.count == 0 || poisoned_) {
        if (capacity_blocked_locked())
          stats_.planner_capacity_waits.fetch_add(1, std::memory_order_relaxed);
        plan_cv_.wait(lock);
        continue;
      }
      hash_table_positions(parameters_, work.table, work.first, work.count,
                           [&](std::uint64_t p) { return compressed_locked(p); }, hashes.data(),
                           engram_columns);
      std::size_t fresh_count = 0, planned = 0;
      bool starved = false;
      for (; planned < work.count; ++planned) {
        if (!plan_position(work.table, work.first + planned,
                           hashes.data() + planned * engram_columns, fresh.data(), &fresh_count)) {
          starved = !poisoned_;
          break;
        }
      }
      planned_[work.table] = work.first + planned;
      if (fresh_count != 0) push_jobs_locked(fresh.data(), fresh_count);
      const bool progressed = planned != 0;
      if (starved) stats_.planner_capacity_waits.fetch_add(1, std::memory_order_relaxed);
      lock.unlock();
      if (fresh_count != 0) {
        work_cv_.notify_all();
        update_pressure();
      }
      if (progressed) plan_done_cv_.notify_all();
      lock.lock();
      if (starved && !stopping_) {
        // Wait for a release or a read completion to free a slot.
        plan_cv_.wait_for(lock, std::chrono::milliseconds(1));
      }
    }
  }

  // Plans one position of one table: phase 1 pins a slot for every column (hit,
  // failed row to re-read, or a fresh victim) and rolls back if any victim is
  // missing; phase 2 commits index entries, reads and stats. Columns of one
  // position address disjoint bucket ranges, so they never share a row.
  bool plan_position(std::size_t table, std::uint64_t position, const std::int64_t* rows,
                     std::uint32_t* fresh, std::size_t* fresh_count) noexcept {
    std::array<std::uint32_t, engram_columns> slots{};
    std::array<std::uint8_t, engram_columns> kind{};  // 0 hit, 1 re-read, 2 fresh
    for (std::size_t column = 0; column < engram_columns; ++column) {
      if (static_cast<std::uint64_t>(rows[column]) >= tables_[table].rows) {
        poison_locked();  // hash parameters do not match this table
        return false;
      }
    }
    for (std::size_t column = 0; column < engram_columns; ++column) {
      const auto key = static_cast<std::uint32_t>((table << 31) | static_cast<std::uint64_t>(rows[column]));
      std::uint32_t slot = find(key);
      if (slot != kNoSlot) {
        kind[column] = state(slot) == kError && slot_pins_[slot] == 0 ? 1 : 0;
      } else {
        slot = victim_locked();
        if (slot == kNoSlot) {  // only in-flight unpinned rows remain: roll back
          for (std::size_t undo = 0; undo < column; ++undo) unpin_locked(slots[undo]);
          return false;
        }
        kind[column] = 2;
      }
      pin_locked(slot);  // also keeps later victims of this position away from it
      slots[column] = slot;
    }
    std::uint32_t* refs = ring_refs(position, table);
    for (std::size_t column = 0; column < engram_columns; ++column) {
      const std::uint32_t slot = slots[column];
      if (kind[column] == 2) {
        const auto key = static_cast<std::uint32_t>((table << 31) | static_cast<std::uint64_t>(rows[column]));
        slot_key_[slot] = key;
        insert(key, slot);
      }
      if (kind[column] != 0) {
        set_state(slot, kPending);
        pending_rows_[table].fetch_add(1, std::memory_order_relaxed);
        fresh[(*fresh_count)++] = slot;
        stats_.row_reads.fetch_add(1, std::memory_order_relaxed);
      } else {
        stats_.cache_hits.fetch_add(1, std::memory_order_relaxed);
      }
      refs[column] = slot;
    }
    stats_.row_refs.fetch_add(engram_columns, std::memory_order_relaxed);
    return true;
  }

  void push_jobs_locked(const std::uint32_t* slots, std::size_t count) noexcept {
    std::lock_guard jobs(jobs_mutex_);
    for (std::size_t index = 0; index < count; ++index) {
      jobs_[(job_head_ + job_count_) % layout_.slots] = slots[index];
      ++job_count_;
    }
    const std::uint64_t backlog = backlog_rows();
    std::uint64_t peak = stats_.max_backlog_rows.load(std::memory_order_relaxed);
    while (backlog > peak && !stats_.max_backlog_rows.compare_exchange_weak(peak, backlog)) {
    }
  }

  void poison_locked() noexcept {
    poisoned_.store(true, std::memory_order_relaxed);
    plan_done_cv_.notify_all();
    work_cv_.notify_all();
  }

  // ---- I/O threads ----
  void io_loop(std::size_t thread) noexcept {
    // Everything this thread needs is allocated before it reports ready, so the
    // request path never allocates (Rule H2).
    const std::size_t rows = layout_.rows_per_thread;
    std::byte* bounce = base_ + layout_.bounce +
                        thread * rows * (layout_.weight_span + layout_.scale_span);
    // Per bounce row: slot, parts outstanding, failure, submit time.
    std::vector<std::uint32_t> row_slot(rows, kNoSlot);
    std::vector<std::uint8_t> row_parts(rows, 0), row_failed(rows, 0);
    std::vector<std::uint64_t> row_started(rows, 0);
    std::vector<std::uint32_t> free_rows(rows);
    for (std::size_t index = 0; index < rows; ++index)
      free_rows[index] = static_cast<std::uint32_t>(rows - 1 - index);
    std::size_t free_count = rows, in_flight = 0;
    std::vector<std::uint32_t> popped(rows);
    Ring ring;
    std::string error;
    const std::array<int, 2 * engram_tables> files = direct_;
    const bool ok = ring.open(static_cast<unsigned>(std::max<std::size_t>(2, 2 * rows)), files, &error);
    {
      std::lock_guard lock(mutex_);
      if (!ok && start_error_.empty()) start_error_ = error;
      ++workers_started_;
    }
    started_cv_.notify_all();
    if (!ok) return;
    for (;;) {
      std::size_t taken = 0;
      {
        std::unique_lock jobs(jobs_mutex_);
        if (in_flight == 0) {
          work_cv_.wait(jobs, [&] { return job_count_ != 0 || io_stop_; });
          if (job_count_ == 0 && io_stop_) break;
        }
        while (taken < free_count && job_count_ != 0) {
          popped[taken++] = jobs_[job_head_];
          job_head_ = (job_head_ + 1) % layout_.slots;
          --job_count_;
        }
      }
      for (std::size_t index = 0; index < taken; ++index) {
        const std::uint32_t slot = popped[index];
        const std::uint32_t row_index = free_rows[--free_count];
        const std::uint32_t key = slot_key_[slot];
        const std::size_t table = key >> 31;
        const std::uint64_t row = key & 0x7FFF'FFFFu;
        const EngramRowTable& source = tables_[table];
        std::byte* weight_buffer = bounce + row_index * (layout_.weight_span + layout_.scale_span);
        std::byte* scale_buffer = weight_buffer + layout_.weight_span;
        const std::uint64_t weight_at = source.weight_offset + row * engram_weight_row_bytes;
        const std::uint64_t scale_at = source.scale_offset + row * engram_scale_row_bytes;
        const std::uint64_t weight_start = weight_at / layout_.alignment * layout_.alignment;
        const std::uint64_t scale_start = scale_at / layout_.alignment * layout_.alignment;
        const auto weight_bytes = static_cast<unsigned>(
            align_up(static_cast<std::size_t>(weight_at - weight_start) + engram_weight_row_bytes,
                     layout_.alignment));
        row_slot[row_index] = slot;
        row_started[row_index] = now_ns();
        row_parts[row_index] = 2;
        row_failed[row_index] = 0;
        ring.prepare_read(static_cast<unsigned>(2 * table), weight_buffer, weight_bytes, weight_start,
                          (static_cast<std::uint64_t>(row_index) << 1) | 0u);
        ring.prepare_read(static_cast<unsigned>(2 * table + 1), scale_buffer,
                          static_cast<unsigned>(layout_.alignment), scale_start,
                          (static_cast<std::uint64_t>(row_index) << 1) | 1u);
        stats_.read_ios.fetch_add(2, std::memory_order_relaxed);
        stats_.read_bytes.fetch_add(weight_bytes + layout_.alignment, std::memory_order_relaxed);
        ++in_flight;
      }
      if (!ring.enter(in_flight != 0 ? 1u : 0u)) {
        std::lock_guard lock(mutex_);
        poison_locked();
        break;
      }
      std::size_t completed = 0;
      std::array<std::size_t, engram_tables> done{};
      ring.reap([&](std::uint64_t data, int result) {
        const auto row_index = static_cast<std::uint32_t>(data >> 1);
        const bool is_scale = (data & 1u) != 0;
        const std::uint32_t slot = row_slot[row_index];
        const std::uint32_t key = slot_key_[slot];
        const std::uint64_t row = key & 0x7FFF'FFFFu;
        const EngramRowTable& source = tables_[key >> 31];
        std::byte* weight_buffer = bounce + row_index * (layout_.weight_span + layout_.scale_span);
        std::byte* target = slot_data_ + static_cast<std::size_t>(slot) * engram_row_bytes;
        if (!is_scale) {
          const std::uint64_t at = source.weight_offset + row * engram_weight_row_bytes;
          const std::uint64_t skew = at % layout_.alignment;
          if (result < 0 || static_cast<std::uint64_t>(result) < skew + engram_weight_row_bytes)
            row_failed[row_index] = 1;
          else
            std::memcpy(target, weight_buffer + skew, engram_weight_row_bytes);
        } else {
          const std::uint64_t at = source.scale_offset + row * engram_scale_row_bytes;
          const std::uint64_t skew = at % layout_.alignment;
          if (result < 0 || static_cast<std::uint64_t>(result) < skew + engram_scale_row_bytes)
            row_failed[row_index] = 1;
          else
            std::memcpy(target + engram_weight_row_bytes,
                        weight_buffer + layout_.weight_span + skew, engram_scale_row_bytes);
        }
        if (--row_parts[row_index] == 0) {
          stats_.read_latency[latency_bucket(now_ns() - row_started[row_index])].fetch_add(
              1, std::memory_order_relaxed);
          if (row_failed[row_index] != 0)
            stats_.read_errors.fetch_add(1, std::memory_order_relaxed);
          set_state(slot, row_failed[row_index] != 0 ? kError : kReady);
          done[key >> 31] += 1;
          free_rows[free_count++] = row_index;
          --in_flight;
          ++completed;
        }
      });
      if (completed != 0) {
        for (std::size_t table = 0; table < engram_tables; ++table)
          if (done[table] != 0) pending_rows_[table].fetch_sub(done[table], std::memory_order_relaxed);
        // Pairs with the fence in wait_ready(): either the waiter sees kReady
        // or this thread sees the waiter and notifies (store-buffer pattern).
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (waiting_fills_.load(std::memory_order_relaxed) != 0) {
          { std::lock_guard wait(wait_mutex_); }
          ready_cv_.notify_all();
        }
        update_pressure();
      }
    }
    // Drain: no read may still target this thread's bounce buffers.
    while (in_flight != 0) {
      if (!ring.enter(1)) break;
      ring.reap([&](std::uint64_t data, int) {
        const auto row_index = static_cast<std::uint32_t>(data >> 1);
        if (--row_parts[row_index] == 0) {
          set_state(row_slot[row_index], kError);
          --in_flight;
        }
      });
    }
  }

  void wait_ready(std::uint32_t slot) noexcept {
    waiting_fills_.fetch_add(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    update_pressure();
    {
      std::unique_lock wait(wait_mutex_);
      // The timed wait is only a safety net; completions notify.
      while (state(slot) == kPending && !poisoned_.load(std::memory_order_relaxed))
        ready_cv_.wait_for(wait, std::chrono::milliseconds(2));
    }
    waiting_fills_.fetch_sub(1, std::memory_order_relaxed);
    update_pressure();
  }

  void update_pressure() noexcept {
    if (config_.pressure_hook == nullptr) return;
    std::lock_guard lock(pressure_mutex_);
    const EngramIoPressure current = pressure();
    if (current != last_pressure_) {
      last_pressure_ = current;
      config_.pressure_hook(config_.pressure_context, current);
    }
  }

  void shutdown() noexcept {
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
    }
    plan_cv_.notify_all();
    plan_done_cv_.notify_all();
    if (planner_.joinable()) planner_.join();
    {
      std::lock_guard jobs(jobs_mutex_);
      io_stop_ = true;
      job_count_ = 0;
    }
    work_cv_.notify_all();
    for (auto& worker : workers_)
      if (worker.joinable()) worker.join();
    { std::lock_guard wait(wait_mutex_); }
    ready_cv_.notify_all();
    if (base_ != nullptr) ::munmap(base_, layout_.total);
    for (auto& fd : direct_)
      if (fd >= 0) ::close(fd);
    base_ = nullptr;
    direct_ = {-1, -1, -1, -1};
    if (config_.pressure_hook != nullptr && last_pressure_ != EngramIoPressure::idle)
      config_.pressure_hook(config_.pressure_context, EngramIoPressure::idle);
  }

  EngramRowServiceConfig config_{};
  std::array<EngramRowTable, engram_tables> tables_{};
  std::array<int, 2 * engram_tables> direct_{-1, -1, -1, -1};  // t0 w, t0 s, t1 w, t1 s
  Layout layout_{};
  std::byte* base_{};
  std::byte* slot_data_{};
  std::uint32_t* slot_key_{};
  std::uint32_t* slot_pins_{};
  std::uint8_t* slot_state_{};
  std::uint8_t* slot_clock_{};
  std::uint64_t* index_{};
  std::size_t index_mask_{}, index_bits_{};
  std::uint32_t* refs_{};
  std::int32_t* tokens_{};
  std::uint32_t* jobs_{};
  std::array<std::int64_t, engram_tables * engram_columns> primes_{}, offsets_{};
  std::array<std::int64_t, engram_tables * engram_max_ngram> multipliers_{};
  EngramHashParameters parameters_{};
  std::int64_t max_compressed_{};

  mutable std::mutex mutex_;  // sequence, index, pins, refs, planner state
  std::condition_variable plan_cv_, plan_done_cv_, started_cv_;
  bool active_{false}, stopping_{false};
  std::atomic<bool> poisoned_{false};
  // start_: restart position (window alignment, fill range); begin_: first
  // position held in tokens_ (moves up when a long sequence is compacted).
  std::uint64_t start_{}, begin_{}, end_{};
  std::array<std::int64_t, 3> context_{};  // compressed IDs before begin_
  std::size_t context_count_{};
  std::array<std::uint64_t, engram_tables> planned_{}, released_{};
  std::size_t unpinned_{}, hand_{};
  std::size_t workers_started_{};
  std::string start_error_;

  std::mutex jobs_mutex_;  // job FIFO
  std::condition_variable work_cv_;
  std::size_t job_head_{}, job_count_{};
  bool io_stop_{false};

  std::mutex wait_mutex_;  // fill() waits for rows
  std::condition_variable ready_cv_;
  std::atomic<std::uint32_t> waiting_fills_{};
  std::array<std::atomic<std::size_t>, engram_tables> pending_rows_{};

  std::mutex pressure_mutex_;
  EngramIoPressure last_pressure_{EngramIoPressure::idle};

  Counters stats_{};
  std::thread planner_;
  std::vector<std::thread> workers_;
};

}  // namespace

bool engram_hash_positions(const EngramHashParameters& parameters, std::uint64_t position,
                           std::span<const std::int32_t> context,
                           std::span<const std::int32_t> tokens, std::span<std::int64_t> hashes,
                           std::string* reason) {
  if (!valid_parameters(parameters, reason)) return false;
  if (context.size() != std::min<std::uint64_t>(position, 3))
    return fail(reason, "Engram context must hold min(position, 3) tokens");
  if (hashes.size() != tokens.size() * kRefsPerPosition)
    return fail(reason, "Engram hash output size differs");
  const auto valid = [](std::int32_t token) {
    return token >= 0 && static_cast<std::size_t>(token) < engram_vocab;
  };
  if (!std::all_of(context.begin(), context.end(), valid) ||
      !std::all_of(tokens.begin(), tokens.end(), valid))
    return fail(reason, "Engram token ID outside the vocabulary");
  const auto compressed = [&](std::uint64_t p) -> std::int64_t {
    const std::int32_t token = p >= position ? tokens[static_cast<std::size_t>(p - position)]
                                             : context[context.size() - (position - p)];
    return parameters.token_map[static_cast<std::size_t>(token)];
  };
  for (std::size_t table = 0; table < engram_tables; ++table)
    hash_table_positions(parameters, table, position, tokens.size(), compressed,
                         hashes.data() + table * engram_columns, kRefsPerPosition);
  return true;
}

double engram_latency_bucket_floor_us(std::size_t bucket) noexcept {
  return bucket == 0 ? 0.0 : std::exp2(static_cast<double>(bucket) / 4.0);
}

std::unique_ptr<EngramRowService> EngramRowService::open(const EngramRowServiceConfig& config,
                                                         std::string* reason) {
  auto service = std::make_unique<Service>();
  if (!service->start(config, reason)) return nullptr;
  return service;
}

std::size_t EngramRowService::memory_bytes(const EngramRowServiceConfig& config) {
  return Service::bytes(config);
}

}  // namespace mirage::backends::deepseek_v41_ffn

#pragma once

// DeepSeek-V4.1 Engram row service (module V9).
//
// Layers 1 and 14 each look up 24 rows per token (n-grams 2..4 x 8 heads) in a
// ~384M-row table (256 B FP8 E4M3 weight + 8 B UE8M0 scale per row; 202.8 GB for
// both tables, left in the official safetensors shards on NVMe). Hash IDs depend
// only on token IDs, so every row of a prompt is known at request start: the
// service hashes on the CPU, deduplicates against a bounded row cache, and reads
// misses with batched io_uring O_DIRECT reads in consumption order (per window:
// table 0 = layer 1 first, then table 1 = layer 14). A decode step submits its
// token before layer 0 and the reads finish while layers 0..13 run.
//
// TP2 exchange contract (agreed with V3, P1 = both tables bound on rank 0):
//   rank 0: fill(table, position, tokens, weight, scale) into the Engram node's
//           staging -> H2D -> admitted deepseek_v41_engram_dequantize_rows ->
//           BF16 [tokens, 24, 256]
//   rank 1: writes +0 into the same BF16 buffer (no row store)
//   both:   one BF16 all-reduce (NCCL sum, NCCL_PROTO=Simple) over [tokens*6144]
// This is the official ParallelEngramEmbedding: each element is value + (+0), so
// -0 becomes +0 and every other value is unchanged; which rank supplies the value
// does not matter because a + b == b + a bitwise. The same collective serves any
// later ownership (row halves, or layer 14 moved to the Worker). Prefill uses
// the same contract over M rows: prefill_engram_v41.h.
//
// Memory (Rule H): everything is allocated in open(); request paths never
// allocate. memory_bytes() is the host footprint for the H1 budget (upper
// bound: 1,071,378,432 B for the default config).
//
// Threads: submit()/fill()/release() belong to one consumer thread (the rank-0
// serve loop); stats()/backlog_rows()/pressure() may be called from any thread.
// The consumer consumes (fill or release) both tables in position order; at
// most two windows stay pinned, and a fill() more than two windows ahead of the
// other table's releases fails at once instead of waiting forever.
//
// I/O arbitration: small Engram reads starve behind 18.8 MB Expert streaming
// (NVMe round robin; measured on the Head: 1.53M -> 81K IOPS at stream depth 8).
// Wire pressure_hook to the Expert store's bulk-read limit (urgent -> 0, else
// unlimited). With cold layer-0/1 Experts a 15K first prompt still stalls
// ~0.25 s (the NVMe work due before layer 1's FFN exceeds its compute); keeping
// layers 0-1's owned Experts resident measured <= 0.1 s.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace mirage::backends::deepseek_v41_ffn {

inline constexpr std::size_t engram_tables = 2;            // layer 1, layer 14
inline constexpr std::size_t engram_columns = 24;          // (4 - 1) n-grams x 8 heads
inline constexpr std::size_t engram_weight_row_bytes = 256;
inline constexpr std::size_t engram_scale_row_bytes = 8;
inline constexpr std::size_t engram_row_bytes =
    engram_weight_row_bytes + engram_scale_row_bytes;
inline constexpr std::size_t engram_vocab = 129'280;
inline constexpr std::size_t engram_max_ngram = 4;

// Host copies of the Package's resident.engram.{token_map,primes,offsets,multipliers}
// (the official NgramHashState buffers).
struct EngramHashParameters final {
  std::span<const std::int32_t> token_map;    // [129280] -> compressed IDs
  std::span<const std::int64_t> primes;       // [2 tables, 3 n-grams, 8 heads]
  std::span<const std::int64_t> offsets;      // [2 tables, 24 columns]
  std::span<const std::int64_t> multipliers;  // [2 tables, 4 look-backs]
  std::int64_t pad_id{2};                     // token_map[engram_pad_token_id]
};

// CPU twin of the official NgramHashState for text tokens (no DEAD spans):
// hashes[(i * 2 + table) * 24 + column] for positions position + i. `context`
// holds the min(position, 3) tokens immediately before `position`.
[[nodiscard]] bool engram_hash_positions(
    const EngramHashParameters& parameters, std::uint64_t position,
    std::span<const std::int32_t> context, std::span<const std::int32_t> tokens,
    std::span<std::int64_t> hashes, std::string* reason = nullptr);

// One official table (mirrors ActivationInput::EngramTableInput). The fds are
// any readable descriptors of the bound shard(s); the service reopens each one
// O_DIRECT through /proc/self/fd (same inode) and never touches the originals.
struct EngramRowTable final {
  int weight_fd{-1};
  std::uint64_t weight_offset{};  // absolute byte offset of embed.weight
  int scale_fd{-1};
  std::uint64_t scale_offset{};   // absolute byte offset of embed.scale
  std::uint64_t rows{};
};

enum class EngramIoPressure : std::uint8_t {
  idle = 0,        // no Engram read queued or in flight
  background = 1,  // only reads that are not yet needed (table 1 ahead of time)
  urgent = 2,      // table-0 reads pending, or a fill() is waiting on a read
};
// Called on pressure transitions from a service thread (never under a service
// lock that fill() needs). Must be fast and allocation-free, e.g. V7's
// PackageRuntime::set_stream_read_limit(urgent ? 0 : SIZE_MAX).
using EngramIoPressureHook = void (*)(void* context, EngramIoPressure) noexcept;

struct EngramRowServiceConfig final {
  std::array<EngramRowTable, engram_tables> tables{};
  EngramHashParameters hash{};
  // Row cache slots (264 B each). Must hold two full windows: see open().
  std::size_t cache_rows{3'538'944};
  // Planning window = the largest prefill super-chunk the consumer uses. Rows are
  // read window by window (table 0, then table 1); at most two windows are pinned.
  std::size_t window_positions{32'768};
  // Longest token sequence one submit() may start (tokens are copied).
  std::size_t max_request_tokens{1'048'576};
  unsigned io_threads{2};
  unsigned queue_depth{256};  // io_uring entries per I/O thread (2 per row)
  EngramIoPressureHook pressure_hook{};
  void* pressure_context{};
};

// Row read latency (both reads of a row, submit to completion) histogram:
// bucket b covers [2^(b/4), 2^((b+1)/4)) microseconds.
inline constexpr std::size_t engram_latency_buckets = 96;
[[nodiscard]] double engram_latency_bucket_floor_us(std::size_t bucket) noexcept;

struct EngramRowStats final {
  std::uint64_t submitted_positions{};
  std::uint64_t row_refs{};          // planned (position, table, column) references
  std::uint64_t cache_hits{};        // refs served by a ready or in-flight row
  std::uint64_t row_reads{};         // rows read from NVMe
  std::uint64_t read_ios{};          // io_uring reads (2 per row)
  std::uint64_t read_bytes{};        // device bytes including O_DIRECT alignment
  std::uint64_t evictions{};
  std::uint64_t window_restarts{};
  std::uint64_t fills{};
  std::uint64_t filled_rows{};
  std::uint64_t fill_wait_ns{};      // time fill() spent blocked on reads
  std::uint64_t max_backlog_rows{};  // peak rows queued + in flight
  std::uint64_t planner_capacity_waits{};
  std::uint64_t read_errors{};
  std::array<std::uint64_t, engram_latency_buckets> read_latency{};
};

class EngramRowService {
 public:
  // Fails closed (nullptr + reason) on a bad descriptor, a short or misaligned
  // table, cache_rows < 2 * window_positions * 48 (the deadlock-free minimum), or
  // any allocation/io_uring failure.
  [[nodiscard]] static std::unique_ptr<EngramRowService> open(
      const EngramRowServiceConfig& config, std::string* reason);
  // Host bytes open() allocates for `config` (Rule H1 budget line).
  [[nodiscard]] static std::size_t memory_bytes(const EngramRowServiceConfig& config);

  virtual ~EngramRowService() = default;
  EngramRowService(const EngramRowService&) = delete;
  EngramRowService& operator=(const EngramRowService&) = delete;

  // Request start (whole prompt) or decode step (one token). If `position`
  // equals the end of the current sequence (and the look-back agrees) the
  // tokens are appended; otherwise the sequence restarts at `position` (new
  // session slot, rollback): earlier pins are dropped, cached rows stay.
  // `context` = the min(position, 3) token IDs before `position`, or EMPTY when
  // the service's retained sequence still holds them (append, or a restart
  // inside it); fails when it does not. Returns at once; hashing and reads run
  // on service threads.
  [[nodiscard]] virtual bool submit(std::uint64_t position,
                                    std::span<const std::int32_t> context,
                                    std::span<const std::int32_t> tokens,
                                    std::string* reason = nullptr) = 0;
  // Same, with the look-back given as COMPRESSED IDs (token_map[id], the values
  // the official NgramHashState caches, i.e. state.engram.token_cache[p]).
  [[nodiscard]] virtual bool submit_compressed(std::uint64_t position,
                                               std::span<const std::int64_t> compressed_context,
                                               std::span<const std::int32_t> tokens,
                                               std::string* reason = nullptr) = 0;

  // Copies the rows of `table` for [position, position + tokens) into the Engram
  // node staging layout: weight [tokens, 24, 256] then scale [tokens, 24, 8].
  // Blocks only while those rows are still being read. Releases this table's
  // positions below `position` (the consumer never goes back). tokens <= one
  // window.
  [[nodiscard]] virtual bool fill(std::size_t table, std::uint64_t position,
                                  std::size_t tokens, std::byte* weight,
                                  std::byte* scale, std::string* reason = nullptr) = 0;

  // Unpins this table's positions below `position_end` (end of request/step).
  virtual void release(std::size_t table, std::uint64_t position_end) noexcept = 0;

  // Hash IDs the service uses for [position, position + tokens) (same layout as
  // engram_hash_positions); for gate-time cross-checks against the GPU hash.
  [[nodiscard]] virtual bool hashes(std::uint64_t position, std::size_t tokens,
                                    std::span<std::int64_t> output) const = 0;

  [[nodiscard]] virtual std::size_t backlog_rows() const noexcept = 0;
  [[nodiscard]] virtual EngramIoPressure pressure() const noexcept = 0;
  [[nodiscard]] virtual EngramRowStats stats() const noexcept = 0;

 protected:
  EngramRowService() = default;
};

}  // namespace mirage::backends::deepseek_v41_ffn

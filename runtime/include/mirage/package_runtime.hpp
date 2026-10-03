#pragma once

#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage {

struct ExpertKey {
  std::uint32_t layer_id;
  std::uint32_t expert_id;

  friend bool operator==(const ExpertKey&, const ExpertKey&) = default;
  friend auto operator<=>(const ExpertKey&, const ExpertKey&) = default;
};

enum class RuntimeErrorCode : std::uint8_t {
  invalid_manifest,
  invalid_package,
  stale_binding,
  incompatible_package,
  unsupported_kernel,
  unsupported_io,
  resource_exhausted,
  unavailable_expert,
  io_failure,
  kernel_launch_failure,
  stale_completion,
  shutting_down,
};

class RuntimeError final : public std::runtime_error {
 public:
  RuntimeError(RuntimeErrorCode code, std::string message);

  [[nodiscard]] RuntimeErrorCode code() const noexcept { return code_; }

 private:
  RuntimeErrorCode code_;
};

// Where a missing Expert Block is placed.
// cache: the LRU (decode misses, predictor prefetches). A hit refreshes
//   recency; a hit in the streaming ring promotes the block into the LRU
//   (metadata only, no copy).
// stream: the scan-resistant streaming ring (prefill). A streamed read never
//   evicts an LRU block (it may only take a free LRU slot while the LRU is not
//   yet full), and a hit leaves LRU order unchanged.
enum class ExpertAdmission : std::uint8_t { cache, stream };
// Cache-region eviction (PackageRuntime::set_eviction).
enum class ExpertEviction : std::uint8_t { lru, lfu };

struct LeasedExpert {
  ExpertKey key;
  std::size_t page_index;
  std::uint64_t generation;
  const void* device_block{nullptr};
  std::size_t block_bytes{0};
};

struct ExpertPoolRuntimeContractV1 {
  std::string_view kernel_id;
  std::string_view target_sm;
  std::string_view quantization_id;
  std::size_t block_alignment;
  std::size_t block_bytes;
  std::size_t workspace_bytes_per_token;
  std::size_t workspace_max_tokens;
  bool supports_routed_launch;
};

struct FaultReadMetric {
  ExpertKey key;
  std::size_t bytes;
  std::uint64_t latency_ns;  // submission to completion
};

// Reads issued by one acquire_set.
struct DemandMetrics {
  std::size_t filesystem_reads;
  std::uint64_t useful_bytes;
  std::uint64_t io_elapsed_ns;  // time this acquire_set waited for Expert I/O
};

// Statistics counters of one Expert store (a pool; one per TP2 rank), all
// monotonic since activation. The statistics of an interval, e.g. one request,
// are the difference of two snapshots. Plain integers updated under the
// store's lock (no per-token cost); times are wall-clock nanoseconds.
struct ExpertStoreCounters {
  // decode: acquire_set (any batch), one count per unique Block of a set.
  std::uint64_t decode_sets;         // calls
  std::uint64_t decode_lookups;      // unique Blocks requested
  std::uint64_t decode_hits;         // resident in the LRU
  std::uint64_t decode_ring_hits;    // resident in the streaming ring (promoted, no read)
  std::uint64_t decode_inflight;     // already being read for another caller: waited for it
  std::uint64_t decode_misses;       // reads started
  std::uint64_t decode_miss_bytes;   // bytes those reads delivered
  std::uint64_t decode_waits;        // calls that blocked on Expert I/O
  std::uint64_t decode_stall_ns;     // time they blocked (the caller's critical path)
  // resident-only keys of acquire_set(keys, required) and acquire_resident,
  // one count per unique Block that no required key of the set names.
  std::uint64_t decode_resident_only_lookups;
  std::uint64_t decode_resident_only_absent;  // not ready at the call: no read, nullptr entry
  // prefill: acquire_stream, try_acquire_stream and acquire_stream_any
  // (layer-major streaming), one count per key and layer.
  std::uint64_t prefill_lookups;     // keys looked up
  std::uint64_t prefill_cache_hits;  // resident in the LRU
  std::uint64_t prefill_ready;       // in the ring and ready (prefetched in time)
  std::uint64_t prefill_inflight;    // still being read (prefetched too late): waited
  std::uint64_t prefill_on_demand;   // not prefetched: read by the call itself
  std::uint64_t prefill_waits;       // blocking calls that waited
  std::uint64_t prefill_stall_ns;    // time they blocked (the prefill's critical path)
  std::uint64_t prefill_prefetched;  // reads started by prefetch(keys, stream)
  std::uint64_t prefill_used;        // of those, Blocks a later acquire used (each read once)
  std::uint64_t prefill_reads;       // streamed reads delivered (prefetched and on demand)
  std::uint64_t prefill_bytes;
  // prewarm (asynchronous, profile order).
  std::uint64_t prewarm_reads;
  std::uint64_t prewarm_bytes;
  // io: the engine, all origins.
  std::uint64_t io_reads;            // reads delivered
  std::uint64_t io_bytes;
  std::uint64_t io_failures;         // failed, short or cancelled reads
  std::uint64_t io_busy_ns;          // wall time with >= 1 read in the engine
  std::uint64_t io_bulk_busy_ns;     // ... with >= 1 streamed or prewarm read
  // limiter: set_stream_read_limit (the Engram row service's NVMe pressure).
  std::uint64_t limiter_pauses;      // changes of the limit to 0
  std::uint64_t limiter_paused_ns;   // time the limit was 0
  std::uint64_t limiter_throttled_ns;  // time streamed/prewarm reads waited for the limit
  // churn of the two regions.
  std::uint64_t churn_evictions;     // LRU evictions
  std::uint64_t churn_promotions;    // ring -> LRU
  std::uint64_t churn_ring_recycles;
  std::uint64_t churn_ring_steals;   // unclaimed prefetched ring blocks taken by a decode
  // spec: speculative decode reads (speculate(), e.g. the lookahead Router).
  std::uint64_t spec_issued;         // ring reads started, behind demand
  std::uint64_t spec_used;           // of those, Blocks a decode acquire used
  std::uint64_t spec_promoted;       // demanded while still queued: moved ahead as demand
  std::uint64_t spec_cancelled;      // still queued when their layer passed: never read
  std::uint64_t spec_wasted;         // read, then recycled unused
  // prefill_spec: speculative prefill reads (speculate_prefill(), e.g. layer
  // L+1's predicted Experts during layer L), same meanings as spec.
  std::uint64_t prefill_spec_issued;
  std::uint64_t prefill_spec_used;
  std::uint64_t prefill_spec_promoted;
  std::uint64_t prefill_spec_cancelled;
  std::uint64_t prefill_spec_wasted;
};

// Every ExpertStoreCounters field once, in declaration order: generic
// differences, serialization and flat exchange (e.g. a TP2 gather).
using ExpertStoreCounterMember = std::uint64_t ExpertStoreCounters::*;
struct ExpertStoreCounterField {
  std::string_view group;
  std::string_view name;
  ExpertStoreCounterMember member;
};
inline constexpr std::array<ExpertStoreCounterField, 46> expert_store_counter_fields{{
    {"decode", "sets", &ExpertStoreCounters::decode_sets},
    {"decode", "lookups", &ExpertStoreCounters::decode_lookups},
    {"decode", "hits", &ExpertStoreCounters::decode_hits},
    {"decode", "ring_hits", &ExpertStoreCounters::decode_ring_hits},
    {"decode", "inflight", &ExpertStoreCounters::decode_inflight},
    {"decode", "misses", &ExpertStoreCounters::decode_misses},
    {"decode", "miss_bytes", &ExpertStoreCounters::decode_miss_bytes},
    {"decode", "waits", &ExpertStoreCounters::decode_waits},
    {"decode", "stall_ns", &ExpertStoreCounters::decode_stall_ns},
    {"decode", "resident_only_lookups", &ExpertStoreCounters::decode_resident_only_lookups},
    {"decode", "resident_only_absent", &ExpertStoreCounters::decode_resident_only_absent},
    {"prefill", "lookups", &ExpertStoreCounters::prefill_lookups},
    {"prefill", "cache_hits", &ExpertStoreCounters::prefill_cache_hits},
    {"prefill", "ready", &ExpertStoreCounters::prefill_ready},
    {"prefill", "inflight", &ExpertStoreCounters::prefill_inflight},
    {"prefill", "on_demand", &ExpertStoreCounters::prefill_on_demand},
    {"prefill", "waits", &ExpertStoreCounters::prefill_waits},
    {"prefill", "stall_ns", &ExpertStoreCounters::prefill_stall_ns},
    {"prefill", "prefetched", &ExpertStoreCounters::prefill_prefetched},
    {"prefill", "used", &ExpertStoreCounters::prefill_used},
    {"prefill", "reads", &ExpertStoreCounters::prefill_reads},
    {"prefill", "bytes", &ExpertStoreCounters::prefill_bytes},
    {"prewarm", "reads", &ExpertStoreCounters::prewarm_reads},
    {"prewarm", "bytes", &ExpertStoreCounters::prewarm_bytes},
    {"io", "reads", &ExpertStoreCounters::io_reads},
    {"io", "bytes", &ExpertStoreCounters::io_bytes},
    {"io", "failures", &ExpertStoreCounters::io_failures},
    {"io", "busy_ns", &ExpertStoreCounters::io_busy_ns},
    {"io", "bulk_busy_ns", &ExpertStoreCounters::io_bulk_busy_ns},
    {"limiter", "pauses", &ExpertStoreCounters::limiter_pauses},
    {"limiter", "paused_ns", &ExpertStoreCounters::limiter_paused_ns},
    {"limiter", "throttled_ns", &ExpertStoreCounters::limiter_throttled_ns},
    {"churn", "evictions", &ExpertStoreCounters::churn_evictions},
    {"churn", "promotions", &ExpertStoreCounters::churn_promotions},
    {"churn", "ring_recycles", &ExpertStoreCounters::churn_ring_recycles},
    {"churn", "ring_steals", &ExpertStoreCounters::churn_ring_steals},
    {"spec", "issued", &ExpertStoreCounters::spec_issued},
    {"spec", "used", &ExpertStoreCounters::spec_used},
    {"spec", "promoted", &ExpertStoreCounters::spec_promoted},
    {"spec", "cancelled", &ExpertStoreCounters::spec_cancelled},
    {"spec", "wasted", &ExpertStoreCounters::spec_wasted},
    {"prefill_spec", "issued", &ExpertStoreCounters::prefill_spec_issued},
    {"prefill_spec", "used", &ExpertStoreCounters::prefill_spec_used},
    {"prefill_spec", "promoted", &ExpertStoreCounters::prefill_spec_promoted},
    {"prefill_spec", "cancelled", &ExpertStoreCounters::prefill_spec_cancelled},
    {"prefill_spec", "wasted", &ExpertStoreCounters::prefill_spec_wasted},
}};
static_assert(sizeof(ExpertStoreCounters) ==
              expert_store_counter_fields.size() * sizeof(std::uint64_t));

using ExpertStoreCounterWords = std::array<std::uint64_t, expert_store_counter_fields.size()>;

[[nodiscard]] constexpr ExpertStoreCounterWords counter_words(
    const ExpertStoreCounters& counters) noexcept {
  ExpertStoreCounterWords words{};
  for (std::size_t index = 0; index < words.size(); ++index)
    words[index] = counters.*expert_store_counter_fields[index].member;
  return words;
}

[[nodiscard]] constexpr ExpertStoreCounters counters_from_words(
    const ExpertStoreCounterWords& words) noexcept {
  ExpertStoreCounters counters{};
  for (std::size_t index = 0; index < words.size(); ++index)
    counters.*expert_store_counter_fields[index].member = words[index];
  return counters;
}

// end - begin, field by field (wraps instead of underflowing, so a reset
// counter shows as a huge value rather than undefined behaviour).
[[nodiscard]] constexpr ExpertStoreCounters counters_delta(
    const ExpertStoreCounters& end, const ExpertStoreCounters& begin) noexcept {
  ExpertStoreCounters delta{};
  for (const auto& field : expert_store_counter_fields)
    delta.*field.member = end.*field.member - begin.*field.member;
  return delta;
}

// One JSON object, grouped: {"decode":{"sets":N,...},"prefill":{...},...}.
[[nodiscard]] std::string counters_json(const ExpertStoreCounters& counters);

// Counters are cumulative since activation unless noted.
struct RuntimeSnapshot {
  std::size_t packages;
  std::size_t expert_pages;  // admitted (owner-filtered) Expert Blocks
  std::size_t open_files;
  std::size_t arena_slots;   // cache_slots + ring_slots
  std::size_t arena_slot_bytes;
  std::size_t demand_slots;
  std::size_t queue_depth;
  std::size_t activation_prewarm_reads;  // prewarm reads completed so far
  std::uint64_t activation_prewarm_ns;   // prewarm wall time, once done
  std::size_t ready_pages;
  std::size_t pinned_pages;
  std::size_t loading_pages;
  std::uint64_t acquisitions;       // acquire_set and acquire_stream calls
  std::uint64_t faults;             // reads started (all origins)
  std::uint64_t coalesced_faults;   // acquisitions that waited on another read
  std::uint64_t filesystem_reads;   // reads completed successfully
  std::uint64_t filesystem_bytes;
  std::uint64_t last_io_elapsed_ns; // I/O wait of the latest acquisition that waited
  std::string_view io_mode;
  bool fixed_files;
  bool fixed_buffers;
  // The host Arena is write-combined (retained-fd faults in a streaming pool:
  // the CPU never reads it); otherwise cached memory registered for the device.
  bool arena_write_combined;
  // Expert store v2.
  std::size_t cache_slots;
  std::size_t ring_slots;
  std::size_t queued_pages;         // streamed reads waiting for a ring slot
  std::uint64_t cache_hits;         // unique pages found in the LRU
  std::uint64_t ring_hits;          // unique pages found in the ring
  std::uint64_t cache_misses;       // reads started by cache-admission demand
  std::uint64_t stream_misses;      // reads started by stream-admission demand
  std::uint64_t stall_ns;           // total acquisition wait for Expert I/O
  std::uint64_t read_failures;
  std::uint64_t promotions;         // ring -> LRU
  std::uint64_t cache_evictions;
  std::uint64_t ring_recycles;
  std::uint64_t ring_steals;        // prefetched ring blocks taken by a demand
  std::uint64_t prefetch_requested;
  std::uint64_t prefetch_present;
  std::uint64_t prefetch_in_flight;
  std::uint64_t prefetch_rejected;
  std::uint64_t prefetch_issued;
  std::uint64_t prefetch_completed;
  std::uint64_t prefetch_failed;
  std::size_t prewarm_planned;
  bool prewarm_done;
  std::size_t bulk_in_flight;       // streamed and prewarm reads in flight
  std::size_t stream_read_limit;    // SIZE_MAX: unlimited
  ExpertStoreCounters counters;     // per-path statistics (decode, prefill, I/O)
};

// Progress of one prefetch call. present/in_flight/rejected keys start no read.
struct PrefetchStatus {
  std::size_t requested{0};
  std::size_t present{0};    // already resident
  std::size_t in_flight{0};  // already being read (or queued) for someone else
  std::size_t rejected{0};   // not in this pool, or no evictable cache slot
  std::size_t issued{0};     // reads started, or queued for a ring slot
  std::size_t completed{0};  // of issued
  std::size_t failed{0};     // of issued
  bool done{false};          // completed + failed == issued
};

namespace detail {
struct RuntimeState;
struct RuntimeTestAccess;
struct PackageRuntimeActivation;
struct ResidentWindowState;
}

class ResidentExpertWindow final {
 public:
  ResidentExpertWindow() noexcept;
  ~ResidentExpertWindow();
  ResidentExpertWindow(ResidentExpertWindow&&) noexcept;
  ResidentExpertWindow& operator=(ResidentExpertWindow&&) noexcept;
  ResidentExpertWindow(const ResidentExpertWindow&) = delete;
  ResidentExpertWindow& operator=(const ResidentExpertWindow&) = delete;
  // Caller owns stream, argument buffers and status through completion. Drain
  // before destruction; the Window retains its own private Lease and parent
  // Kernel instance even after the originating PackageRuntime is destroyed.
  void launch(const ResidentLaunchV1&, void* device_status) const;
  [[nodiscard]] bool empty() const noexcept;
 private:
  friend class PackageRuntime;
  explicit ResidentExpertWindow(std::unique_ptr<detail::ResidentWindowState>) noexcept;
  std::unique_ptr<detail::ResidentWindowState> state_;
};

// Pins of one acquire_set, in the caller's key order, until release.
class ExpertLeaseSet {
 public:
  ExpertLeaseSet() noexcept = default;
  ~ExpertLeaseSet() noexcept;

  ExpertLeaseSet(const ExpertLeaseSet&) = delete;
  ExpertLeaseSet& operator=(const ExpertLeaseSet&) = delete;
  ExpertLeaseSet(ExpertLeaseSet&& other) noexcept;
  ExpertLeaseSet& operator=(ExpertLeaseSet&& other) noexcept;

  [[nodiscard]] std::span<const LeasedExpert> experts() const noexcept;
  [[nodiscard]] const void* device_page_table() const noexcept;
  void launch_routed(const RoutedExpertLaunchV1& launch) const;
  void launch(std::size_t demand_index, const void* input, void* output,
              std::size_t tokens, void* stream) const;
  [[nodiscard]] DemandMetrics metrics() const noexcept;
  [[nodiscard]] std::span<const FaultReadMetric> read_metrics() const noexcept;
  [[nodiscard]] bool empty() const noexcept;
  // The caller's device work that reads these blocks must be complete.
  void release();

 private:
  friend class PackageRuntime;
  ExpertLeaseSet(std::shared_ptr<detail::RuntimeState> state,
                 std::size_t demand_slot) noexcept;

  std::shared_ptr<detail::RuntimeState> state_;
  std::size_t demand_slot_{0};
};

// One non-blocking prefetch. Dropping the handle does not cancel its reads.
class ExpertPrefetch {
 public:
  ExpertPrefetch() noexcept = default;
  ~ExpertPrefetch() noexcept;
  ExpertPrefetch(const ExpertPrefetch&) = delete;
  ExpertPrefetch& operator=(const ExpertPrefetch&) = delete;
  ExpertPrefetch(ExpertPrefetch&& other) noexcept;
  ExpertPrefetch& operator=(ExpertPrefetch&& other) noexcept;

  [[nodiscard]] PrefetchStatus status() const;
  // Blocks until every read this prefetch issued has completed or failed.
  PrefetchStatus wait();
  [[nodiscard]] bool empty() const noexcept { return state_ == nullptr; }

 private:
  friend class PackageRuntime;
  ExpertPrefetch(std::shared_ptr<detail::RuntimeState> state,
                 std::uint32_t index, std::uint32_t generation) noexcept;
  std::shared_ptr<detail::RuntimeState> state_;
  std::uint32_t index_{0};
  std::uint32_t generation_{0};
};

struct DeviceArenaCopyReceipt {
  std::size_t copied_bytes;
  std::size_t allocation_bytes;
  bool byte_verified;
};

// The owner-local Expert store of one host (one Activation pool): an LRU cache
// of Expert Blocks plus a scan-resistant streaming ring in one mapped host
// Arena, filled by one I/O engine (io-uring-direct, or direct-pread where the
// container forbids io_uring) owned by one I/O thread. Only Expert IDs the
// Activation admits (owner filter) exist; every other key is rejected before
// any read. Nothing is allocated after activation (Memory Rule H2).
class PackageRuntime final {
 public:
  static std::unique_ptr<PackageRuntime> activate(
      const std::filesystem::path& activation_manifest,
      KernelRegistry& kernels);

  ~PackageRuntime();
  PackageRuntime(const PackageRuntime&) = delete;
  PackageRuntime& operator=(const PackageRuntime&) = delete;
  PackageRuntime(PackageRuntime&&) = delete;
  PackageRuntime& operator=(PackageRuntime&&) = delete;

  // Pins every key (duplicates allowed; order kept). Resident keys are hits;
  // keys already being read are waited for; missing keys are read as one I/O
  // batch into the region chosen by admission. Waits only for its own keys,
  // never for unrelated prefetch or prewarm reads. At most max_keys distinct
  // pages and demand_slots live Lease Sets.
  [[nodiscard]] ExpertLeaseSet acquire_set(
      std::span<const ExpertKey> keys,
      ExpertAdmission admission = ExpertAdmission::cache);
  // Speculative verify: keys[0, required) exactly as acquire_set (misses are
  // read and waited for). keys[required, size) are resident-only: a Block
  // ready at the call (cache or ring) is pinned before any required miss or
  // ring promotion picks a victim and stays valid until release; any other
  // (absent, queued, loading) gets no read, no wait, no promotion, and its
  // entry has device_block == nullptr and generation 0. A key also in the
  // required part is required. Only required keys change eviction state (LRU
  // touch, LFU access); resident-only ring hits stay in the ring. Launch
  // validation rejects routes to absent entries.
  [[nodiscard]] ExpertLeaseSet acquire_set(
      std::span<const ExpertKey> keys, std::size_t required,
      ExpertAdmission admission = ExpertAdmission::cache);
  // acquire_set(keys, 0) that never throws and never reads: an empty set when
  // it cannot run (shutting down, no free Demand slot, no keys or more than
  // max_keys); keys this pool does not hold come back absent.
  [[nodiscard]] ExpertLeaseSet acquire_resident(std::span<const ExpertKey> keys) noexcept;

  // Non-blocking: starts (or queues for a ring slot) a read of every key that
  // is not resident. stream: ring, protected until acquired or until
  // release_stream_layer(layer); cache: LRU, most recently used end.
  [[nodiscard]] ExpertPrefetch prefetch(std::span<const ExpertKey> keys,
                                        ExpertAdmission admission);

  // Layer-major prefill. Pins one block with stream admission until
  // release_stream_layer(key.layer_id); idempotent per key. Blocks only for
  // this key.
  [[nodiscard]] LeasedExpert acquire_stream(ExpertKey key);
  // Non-blocking acquire_stream: pins `key` the same way and returns true when
  // its Block is ready now (a cache hit or a landed ring read); otherwise
  // returns false and reads, waits for and pins nothing. Throws as
  // acquire_stream for a failed read of a Block it had pinned.
  [[nodiscard]] bool try_acquire_stream(ExpertKey key, LeasedExpert& out);
  // Completion order: blocks until a key of `pending` is ready, pins it as
  // acquire_stream does, writes it to `out` and returns its index (the lowest
  // ready index, for reproducible traces). Every call scans all of `pending`
  // once: a key that is absent and not queued (e.g. a prefetch without a ring
  // slot) gets its on-demand read then, so the wait cannot deadlock. A lookup
  // counts once per key and layer across all three stream calls.
  [[nodiscard]] std::size_t acquire_stream_any(std::span<const ExpertKey> pending,
                                               LeasedExpert& out);
  // After the caller's device fence for the layer: unpins its streamed blocks,
  // unprotects its unused prefetched blocks and cancels its queued reads.
  void release_stream_layer(std::uint32_t layer_id) noexcept;

  // Asynchronous prewarm of the Activation's prewarm_blocks in its profile
  // order (most popular first), only into free LRU slots. Idempotent; call
  // after the rest of startup (e.g. after NCCL initialization).
  void start_prewarm();
  void wait_prewarm();
  // Caps in-flight streamed and prewarm reads (0 pauses them; SIZE_MAX, the
  // default, is unlimited). Demand misses of cache admission are never capped.
  void set_stream_read_limit(std::size_t max_in_flight) noexcept;
  // Speculative decode reads (e.g. a lookahead Router's guesses for the next
  // layers), candidates in priority order: skips resident and in-flight
  // Blocks, starts at most `cap` ring reads behind every demand read, never
  // evicts the LRU and never waits. A guess still queued when its layer is
  // demanded becomes demand; one still queued after its layer passed is
  // dropped unread. Returns the reads started. Counted under "spec".
  std::size_t speculate(std::span<const ExpertKey> candidates, std::size_t cap);
  // Speculative layer-major prefill reads (e.g. layer L+1's predicted owned
  // Experts, issued during layer L): speculate's placement (a free or
  // recyclable ring slot, else a free cache slot; never an LRU eviction, a
  // steal or a pin; stops at the first key without a slot, never queues).
  // prefetch(stream), acquire_stream and acquire_stream_any of a guess still
  // queued make it demand. Once the stream calls reach a later layer, or a
  // decode step begins, a queued guess for a layer that is not ahead is
  // dropped unread. Counted under "prefill_spec".
  std::size_t speculate_prefill(std::span<const ExpertKey> candidates, std::size_t cap);
  // Cache-region eviction: least recently used (the default), or decayed LFU
  // (decode accesses, half-life in decode tokens, prior 1 / (1 + rank / 64)
  // over the prewarm profile order). Throws invalid_manifest for a half-life
  // outside 1..1e6.
  void set_eviction(ExpertEviction policy, double half_life_tokens = 128.0);
  // Decayed LFU only: a layer-major prefill hit on a cache-resident Block
  // (acquire_stream, try_acquire_stream, acquire_stream_any) adds `score` x
  // the current LFU weight, once per key and layer pass; 1 counts it like one
  // decode access. 0 (the default) keeps the LFU decode-only. No admission,
  // pin, placement or victim-choice change. Throws invalid_manifest outside
  // [0, 64].
  void set_prefill_lfu(double score);
  // Speculative reads in `chunks` sequential 4 KiB-aligned parts (1..16; 1,
  // the default, reads a Block whole), each queued behind demand again: a
  // decode miss then shares the drive with at most one part. Throws
  // invalid_manifest outside 1..16.
  void set_speculation_chunks(std::size_t chunks);

  [[nodiscard]] ExpertPoolRuntimeContractV1 contract() const noexcept;
  void validate_routed_node(const ResidentNodeDescriptorV1& node,
                            const RoutedDomainDescriptorV1& domain) const;
  [[nodiscard]] RuntimeSnapshot snapshot() const;
  // Activation-only, opt-in fully resident placement. Caller reserves this
  // extra bound before activation and keeps the owning CUDA context current.
  // Requires a fully resident, idle pool without a streaming ring and no
  // prior acquisition. Retains original host storage; exact device bytes are
  // verified before publishing addresses. Leases retain both allocations past
  // Runtime shutdown.
  [[nodiscard]] DeviceArenaCopyReceipt copy_resident_arena_to_device(
      std::size_t max_additional_bytes);
  // Preparation, not online demand. Never reads a missing Expert: the entire
  // domain must be ready and one bounded demand slot is held for this Window.
  // An existing validation receipt is required. Validate all intended nodes
  // before the first Window seals node admission; no descriptor copy is charged
  // implicitly to this Window's additional-allocation bound.
  [[nodiscard]] ResidentExpertWindow prepare_resident_window(
      const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&,
      std::size_t max_additional_bytes);
  void shutdown() noexcept;

 private:
  friend struct detail::RuntimeTestAccess;
  friend struct detail::PackageRuntimeActivation;
  explicit PackageRuntime(std::shared_ptr<detail::RuntimeState> state) noexcept;
  std::shared_ptr<detail::RuntimeState> state_;
};

}  // namespace mirage

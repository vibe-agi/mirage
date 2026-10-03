#pragma once

#include "mirage/arena.hpp"
#include "mirage/package_runtime.hpp"
#include "io_engine.hpp"
#include "package_catalog.hpp"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

namespace mirage::detail {

inline constexpr std::size_t no_index = std::numeric_limits<std::size_t>::max();

// Device Page Table hook. Called with the store mutex held; must not block,
// allocate, throw or reenter the store.
struct PagePublisher {
  void* context{nullptr};
  void (*publish)(void*, std::size_t page, std::uintptr_t address,
                  std::uint64_t generation) noexcept {nullptr};
  void (*invalidate)(void*, std::size_t page) noexcept {nullptr};
};

// speculative: a decode read ahead of its layer (speculate()): a ring read
// behind every demand read, never protected, cancelled once its layer passed.
enum class ReadOrigin : std::uint8_t { demand, stream, prefetch, prewarm, speculative };
// Eviction of the cache region: least recently used, or decayed LFU (decode
// accesses only, half-life in decode tokens, profile-order prior).
enum class EvictionPolicy : std::uint8_t { lru, lfu };
// absent: a resident-only page that was not ready at the call (never pinned).
enum class PageWait : std::uint8_t { ready, io, queued, absent };

// One unique page of an acquire_set.
struct DemandPage {
  std::size_t page{0};
  LeaseToken token{};
  PageWait wait{PageWait::queued};
  bool pinned{false};
  bool optional{false};  // resident-only: no key of the required part names it
  bool reserved{false};  // token owns an unissued fault (no external I/O yet)
};

// A bounded acquire_set context. Allocated once at activation; the Lease Set
// that owns it borrows these arrays until release.
struct DemandContext {
  bool in_use{false};
  std::uint64_t epoch{0};
  ExpertAdmission admission{ExpertAdmission::cache};
  std::size_t count{0};
  std::vector<LeasedExpert> entries;
  // Page index -> one entry index, for O(routes) launch validation.
  std::vector<std::size_t> entry_by_page;
  std::vector<std::uint64_t> route_seen_epoch;
  std::uint64_t route_epoch{0};
  std::vector<std::size_t> key_pages;
  std::vector<DemandPage> pages;
  std::size_t unique{0};
  std::vector<FaultReadMetric> read_metrics;
  std::size_t read_count{0};
  std::uint64_t read_bytes{0};
  std::uint64_t io_elapsed_ns{0};
  // The first failed read this context issued, reported by acquire().
  bool read_failed{false};
  bool failed_digest{false};
  std::size_t failed_read{0};
  int failed_errno{0};
  std::int64_t failed_returned{0};
  std::uint64_t failed_expected{0};
};

struct StoreCounters {
  std::uint64_t acquisitions{0};
  std::uint64_t cache_hits{0};
  std::uint64_t ring_hits{0};
  std::uint64_t cache_misses{0};
  std::uint64_t stream_misses{0};
  std::uint64_t coalesced{0};
  std::uint64_t stall_ns{0};
  std::uint64_t last_stall_ns{0};
  std::uint64_t reads_completed{0};
  std::uint64_t bytes_read{0};
  std::uint64_t read_failures{0};
  std::uint64_t prefetch_requested{0};
  std::uint64_t prefetch_present{0};
  std::uint64_t prefetch_in_flight{0};
  std::uint64_t prefetch_rejected{0};
  std::uint64_t prefetch_issued{0};
  std::uint64_t prefetch_completed{0};
  std::uint64_t prefetch_failed{0};
  std::size_t prewarm_planned{0};
  std::size_t prewarm_completed{0};
  std::uint64_t prewarm_ns{0};
  bool prewarm_done{false};
  std::size_t bulk_in_flight{0};
  std::size_t stream_read_limit{0};
  std::size_t stream_pins{0};
  std::size_t demand_contexts{0};
  ArenaSnapshot arena{};
  ExpertStoreCounters stats{};  // per-path statistics, intervals closed at "now"
};

// Upper bounds of the store's host metadata, shared with the Loader's
// allocation ledger and mirrored by src/mirage/cache_sizing.py. The
// static_asserts in expert_store.cpp keep them above the real layouts.
struct StoreLedger {
  static constexpr std::uint64_t fixed = 64 * 1024;
  static constexpr std::uint64_t per_slot = 512;          // slot + I/O records
  static constexpr std::uint64_t per_page = 256;          // Page Table, queue, pins
  static constexpr std::uint64_t per_demand_key = 160;    // per demand context
  static constexpr std::uint64_t per_demand_page = 24;    // per demand context
  static constexpr std::uint64_t per_prefetch = 128;
  static constexpr std::uint64_t per_queue_entry = 128;   // io_uring SQE+CQE maps
  static constexpr std::uint64_t per_prewarm_block = 8;
  static constexpr std::uint64_t prefetch_handles = 64;

  // Host metadata of one store (the Arena slots themselves are separate).
  [[nodiscard]] static std::uint64_t bytes(const ActivationSettings& settings,
                                           std::uint64_t pages) noexcept;
};

// The generic Expert store behind PackageRuntime: an LRU cache, a
// scan-resistant streaming ring, one I/O engine owned by one I/O thread,
// non-blocking prefetch, layer-scoped streaming pins and asynchronous
// prewarm. No CUDA: the caller supplies the host Arena and the device alias
// published in Leases. The constructor allocates everything; later calls do
// not allocate (a thrown RuntimeError carries a message).
class ExpertStore {
 public:
  static constexpr std::size_t prefetch_handles = StoreLedger::prefetch_handles;
  static constexpr std::size_t prewarm_window = 8;
  static constexpr std::size_t submit_chunk = 32;

  struct PrefetchId {
    std::uint32_t index;
    std::uint32_t generation;
  };

  // catalog must outlive the store. host_base holds catalog.settings
  // arena_slots + stream_slots slots of catalog.kernel.slot_bytes each.
  // prewarm_pages is the prewarm order (distinct admitted pages).
  ExpertStore(const PackageCatalog& catalog, std::byte* host_base,
              std::uintptr_t device_base, PagePublisher publisher,
              std::unique_ptr<IoEngine> engine,
              std::vector<std::size_t> prewarm_pages);
  ~ExpertStore();
  ExpertStore(const ExpertStore&) = delete;
  ExpertStore& operator=(const ExpertStore&) = delete;

  // acquire_set: returns the demand context the caller must release(). Without
  // allow_io a required key that is not ready fails with unavailable_expert,
  // no read. keys[required, size) are resident-only (PackageRuntime::
  // acquire_set(keys, required)); required >= size: every key is required.
  [[nodiscard]] std::size_t acquire(std::span<const ExpertKey> keys,
                                    ExpertAdmission admission, bool allow_io,
                                    std::size_t required = no_index);
  // acquire(keys, cache, false, 0) that reports instead of throwing: returns
  // no_index when it cannot run; unknown keys come back absent.
  [[nodiscard]] std::size_t acquire_resident(std::span<const ExpertKey> keys) noexcept;
  [[nodiscard]] const DemandContext& demand(std::size_t context) const noexcept {
    return demands_[context];
  }
  [[nodiscard]] DemandContext& demand(std::size_t context) noexcept {
    return demands_[context];
  }
  void release(std::size_t context) noexcept;

  [[nodiscard]] LeasedExpert acquire_stream(ExpertKey key);
  [[nodiscard]] bool try_acquire_stream(ExpertKey key, LeasedExpert& out);
  [[nodiscard]] std::size_t acquire_stream_any(std::span<const ExpertKey> pending,
                                               LeasedExpert& out);
  void release_stream_layer(std::uint32_t layer_id) noexcept;

  [[nodiscard]] PrefetchId prefetch(std::span<const ExpertKey> keys,
                                    ExpertAdmission admission);
  [[nodiscard]] PrefetchStatus prefetch_status(PrefetchId id) const;
  PrefetchStatus wait_prefetch(PrefetchId id);
  void drop_prefetch(PrefetchId id) noexcept;

  void start_prewarm();
  void wait_prewarm();
  void set_stream_read_limit(std::size_t max_in_flight) noexcept;
  // Speculative decode reads: candidates in priority order (e.g. layer L+1's
  // lookahead top-k by score, then L+2's). Skips every resident, loading or
  // queued Block; starts at most `cap` ring reads, queued behind all demand
  // reads; never evicts the LRU and never waits. Returns the reads started.
  std::size_t speculate(std::span<const ExpertKey> candidates, std::size_t cap,
                        bool prefill = false);
  // Cache-region eviction for decode admissions and promotions. lfu: decayed
  // access counts (decode only, +1 per access, half-life in decode tokens),
  // with the prior 1 / (1 + rank / 64) over the prewarm profile order.
  void set_eviction(EvictionPolicy policy, double half_life_tokens);
  // PackageRuntime::set_prefill_lfu: a prefill cache hit's LFU increment.
  void set_prefill_lfu(double score);
  // Speculative reads in `chunks` sequential 4 KiB-aligned parts (1..16; 1,
  // the default, reads a Block whole). Each part queues behind demand again, so
  // a decode miss shares the drive with at most one part instead of a Block.
  void set_speculation_chunks(std::size_t chunks);

  void shutdown() noexcept;
  [[nodiscard]] bool shutting_down() const;
  [[nodiscard]] StoreCounters counters() const;
  [[nodiscard]] const ExpertRecord* find(ExpertKey key) const noexcept;
  [[nodiscard]] PageSnapshot page(std::size_t page) const;
  // Most to least recently used cache pages; returns the count written.
  std::size_t cache_order(std::span<CachedPage> out) const;
  // No Lease, stream pin, read, queued read or prefetch handle.
  [[nodiscard]] bool idle() const;
  // Moves Lease addresses to a new device alias of the same slots. Requires
  // idle(); used for the activation-time device copy of a resident Arena.
  void rebase_device(std::uintptr_t device_base);
  [[nodiscard]] std::uintptr_t device_base() const;
  [[nodiscard]] std::size_t max_keys() const noexcept { return max_keys_; }
  [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }

 private:
  static void check_ledger() noexcept;
  struct SlotIo {
    bool active{false};
    bool bulk{false};
    bool protect{false};
    bool in_engine{false};  // submitted, not yet completed (I/O busy time)
    bool unused_prefetch{false};  // a stream prefetch read nobody acquired yet
    bool unused_spec{false};      // a speculative read no decode used yet
    bool demanded{false};         // a decode waits for this speculative read
    bool prefill_spec{false};     // a speculative read of speculate_prefill (its counters)
    std::uint16_t chunk{0};       // the chunk in flight or queued next
    std::uint16_t chunks{1};      // sequential chunks of this read (speculative only)
    ExpertAdmission admission{ExpertAdmission::cache};
    ReadOrigin origin{ReadOrigin::demand};
    FaultTicket ticket{};
    std::uint32_t origin_index{0};
    std::uint64_t origin_epoch{0};
    std::size_t metric_index{0};
    std::chrono::steady_clock::time_point submitted{};
  };
  struct PendingRead {
    bool linked{false};
    std::size_t prev{no_index};
    std::size_t next{no_index};
    ExpertAdmission admission{ExpertAdmission::stream};
    ReadOrigin origin{ReadOrigin::demand};
    std::uint32_t origin_index{0};
    std::uint64_t origin_epoch{0};
    std::size_t demand_page{0};
  };
  struct PrefetchRecord {
    bool in_use{false};
    std::uint32_t generation{0};
    PrefetchStatus status{};
  };
  struct StreamPin {
    bool pinned{false};
    bool counted{false};  // looked up (and classified) in this layer pass
    bool late{false};      // a blocking call waited while it was outstanding
    bool on_demand{false};  // its read was started by a stream call, not a prefetch
    LeaseToken token{};
  };
  enum class StreamStep : std::uint8_t { ready, wait };
  struct LayerRange {
    std::uint32_t layer_id;
    std::size_t begin;
    std::size_t end;
  };
  struct Fifo {
    std::vector<std::size_t> items;
    std::size_t head{0};
    std::size_t count{0};
  };

  void io_loop() noexcept;
  void wake_io_locked() noexcept;
  static void push_locked(Fifo& fifo, std::size_t slot) noexcept;
  // Removes `slot` from a FIFO (order kept); true if it was queued there.
  static bool remove_locked(Fifo& fifo, std::size_t slot) noexcept;
  // Decode demand of `layer` begins: queued speculative reads for a layer
  // not ahead (or more than two ahead: an earlier token's) are dropped, except
  // pages of this demand (sorted `demanded`), which are promoted instead.
  void cancel_stale_speculation_locked(std::uint32_t layer,
                                       std::span<const DemandPage> demanded);
  // A demanded page whose speculative read is still queued moves to urgent.
  void promote_speculation_locked(std::size_t slot) noexcept;
  // Decayed LFU: a decode set of `layer` begins (a layer not after the last
  // one starts a new token: the access weight grows by 2^(1/half-life)), and
  // one decode access of `page`.
  void lfu_begin_set_locked(std::uint32_t layer) noexcept;
  void lfu_access_locked(std::size_t page) noexcept;
  static std::size_t pop_locked(Fifo& fifo) noexcept;
  [[nodiscard]] std::optional<FaultTicket> place_locked(
      std::size_t page, ExpertAdmission admission, bool demand);
  bool issue_locked(std::size_t page, ExpertAdmission admission,
                    ReadOrigin origin, std::uint32_t origin_index,
                    std::uint64_t origin_epoch, std::size_t metric_index,
                    std::size_t demand_page);
  void start_read_locked(const FaultTicket& ticket, ExpertAdmission admission,
                         ReadOrigin origin, std::uint32_t origin_index,
                         std::uint64_t origin_epoch, std::size_t metric_index);
  void invalidate_locked(const std::optional<std::size_t>& page) noexcept;
  void engine_started_locked(SlotIo& io, std::chrono::steady_clock::time_point now) noexcept;
  void engine_finished_locked(SlotIo& io, std::chrono::steady_clock::time_point now) noexcept;
  void update_throttle_locked(std::chrono::steady_clock::time_point now) noexcept;
  void note_use_locked(std::size_t slot) noexcept;
  [[nodiscard]] ReadRequest request_for(std::size_t slot) const noexcept;
  [[nodiscard]] bool digest_ok(std::size_t slot) const;
  void complete_locked(const ReadCompletion& completion, bool digest_ok);
  void cancel_commands_locked();
  void pending_push_locked(std::size_t page, ExpertAdmission admission,
                           ReadOrigin origin, std::uint32_t origin_index,
                           std::uint64_t origin_epoch, std::size_t demand_page);
  void pending_remove_locked(std::size_t page) noexcept;
  void cancel_pending_locked(std::size_t page) noexcept;
  void start_pending_read_locked(const FaultTicket& ticket);
  void start_pending_locked();
  void issue_prewarm_locked();
  void promote_locked(std::size_t page);
  StreamStep stream_step_locked(std::size_t page, bool issue);
  // The consumer's current layer (decode acquire_set or a stream call): a queued
  // speculative read for a layer that is not ahead of it is dropped unread.
  void enter_layer_locked(std::uint32_t layer);
  // A speculative read of `page` still queued behind demand becomes demand.
  void promote_queued_guess_locked(std::size_t page) noexcept;
  void count_stream_locked(std::size_t page) noexcept;
  [[nodiscard]] LeasedExpert stream_lease_locked(ExpertKey key, std::size_t page) const noexcept;
  void note_stream_wait_locked(std::chrono::steady_clock::time_point begin, bool waited) noexcept;
  bool reserve_required_locked(std::size_t context_index);
  void issue_reserved_locked(std::size_t context_index);
  void release_reservations_locked(std::size_t context_index);
  void cleanup_demand_locked(std::size_t context_index) noexcept;
  [[nodiscard]] const LayerRange* layer_range(std::uint32_t layer_id) const noexcept;
  [[nodiscard]] PrefetchRecord& record(PrefetchId id);
  [[nodiscard]] const PrefetchRecord& record(PrefetchId id) const;
  [[nodiscard]] std::uintptr_t address(std::size_t slot) const noexcept {
    return device_base_ + slot * slot_bytes_;
  }

  const PackageCatalog& catalog_;
  std::byte* host_base_;
  std::uintptr_t device_base_;
  std::size_t slot_bytes_;
  std::size_t max_keys_;
  PagePublisher publisher_;
  mutable std::mutex mutex_;
  std::condition_variable ready_changed_;
  std::condition_variable io_changed_;
  ExpertArena arena_;
  std::unique_ptr<IoEngine> engine_;
  std::vector<DemandContext> demands_;
  std::vector<PrefetchRecord> prefetches_;
  std::vector<SlotIo> slot_io_;
  std::vector<PendingRead> pending_;
  std::size_t pending_head_{no_index};
  std::size_t pending_tail_{no_index};
  std::vector<StreamPin> stream_pins_;
  std::vector<LayerRange> layers_;
  Fifo urgent_;
  Fifo bulk_;
  std::vector<ReadRequest> batch_;
  std::vector<ReadCompletion> completions_;
  std::vector<char> digests_;
  std::vector<std::size_t> prewarm_pages_;
  std::size_t prewarm_cursor_{0};
  std::size_t prewarm_in_flight_{0};
  bool prewarm_started_{false};
  bool prewarm_done_{false};
  std::chrono::steady_clock::time_point prewarm_start_{};
  std::size_t bulk_in_flight_{0};
  std::size_t spec_queued_{0};  // speculative reads in bulk_, not yet submitted
  std::size_t spec_chunks_{1};
  // The layer of the latest decode demand (none yet: max): a speculative read
  // whose target is no longer ahead of it is dropped between its parts.
  double prefill_lfu_{0.0};  // set_prefill_lfu
  std::uint32_t spec_layer_{std::numeric_limits<std::uint32_t>::max()};
  EvictionPolicy eviction_{EvictionPolicy::lru};
  std::vector<double> lfu_scores_;  // per page, while eviction_ == lfu
  double lfu_weight_{1.0};          // increment of an access now
  double lfu_growth_{1.0};          // weight factor per decode token
  std::uint32_t lfu_last_layer_{std::numeric_limits<std::uint32_t>::max()};
  std::size_t stream_read_limit_{std::numeric_limits<std::size_t>::max()};
  std::size_t live_prefetches_{0};
  std::size_t stream_pin_count_{0};
  bool shutting_down_{false};
  bool stop_{false};
  StoreCounters counters_{};
  // Statistics: open intervals of the busy/paused/throttled times.
  ExpertStoreCounters stats_{};
  std::size_t engine_reads_{0};
  std::size_t engine_bulk_reads_{0};
  std::chrono::steady_clock::time_point io_busy_since_{};
  std::chrono::steady_clock::time_point bulk_busy_since_{};
  std::chrono::steady_clock::time_point paused_since_{};
  std::chrono::steady_clock::time_point throttled_since_{};
  bool throttled_{false};
  std::thread io_thread_;
};

}  // namespace mirage::detail

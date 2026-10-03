#include "expert_store.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <string>
#include <utility>

namespace mirage {

RuntimeError::RuntimeError(const RuntimeErrorCode code, std::string message)
    : std::runtime_error(std::move(message)), code_(code) {}

std::string counters_json(const ExpertStoreCounters& counters) {
  std::string out;
  out.reserve(1024);
  out += '{';
  std::string_view group;
  for (const auto& field : expert_store_counter_fields) {
    if (field.group != group) {
      if (!group.empty()) out += "},";
      out += '"';
      out += field.group;
      out += "\":{";
      group = field.group;
    } else {
      out += ',';
    }
    out += '"';
    out += field.name;
    out += "\":";
    out += std::to_string(counters.*field.member);
  }
  if (!group.empty()) out += '}';
  out += '}';
  return out;
}

}  // namespace mirage

namespace mirage::detail {
namespace {

using Clock = std::chrono::steady_clock;

// Bytes [begin, end) of part `chunk` of `chunks` of a `bytes` read, whole
// 4 KiB pages per part (the last part takes the remainder).
std::pair<std::size_t, std::size_t> chunk_range(const std::size_t bytes, const std::size_t chunk,
                                                const std::size_t chunks) noexcept {
  if (chunks <= 1) return {0, bytes};
  const std::size_t pages = bytes / 4096;
  const std::size_t per = (pages + chunks - 1) / chunks;
  const std::size_t begin = std::min(pages, chunk * per) * 4096;
  const std::size_t end = chunk + 1 >= chunks ? bytes : std::min(pages, (chunk + 1) * per) * 4096;
  return {begin, end};
}

std::uint64_t elapsed_ns(const Clock::time_point begin, const Clock::time_point end) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}

bool digest_matches(const std::byte* data, const std::size_t bytes,
                    const std::string& expected) {
  Sha256 digest;
  digest.update(data, bytes);
  const auto value = digest.finish();
  constexpr char digits[] = "0123456789abcdef";
  if (expected.size() != value.size() * 2) return false;
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto byte = std::to_integer<unsigned char>(value[index]);
    if (expected[index * 2] != digits[byte >> 4U] ||
        expected[index * 2 + 1] != digits[byte & 0x0fU]) {
      return false;
    }
  }
  return true;
}

[[noreturn]] void fail(const RuntimeErrorCode code, const char* message) {
  throw RuntimeError(code, message);
}

// A demand read failed: report the context's own failed read (errno, bytes
// returned, bytes expected) or, for a read issued by another request, the
// fact alone.
[[noreturn]] void fail_read(const DemandContext& context) {
  if (!context.read_failed) {
    fail(RuntimeErrorCode::io_failure, "Expert Fault read failed (shared read)");
  }
  if (context.failed_digest) {
    fail(RuntimeErrorCode::io_failure, "Expert Fault block SHA-256 differs");
  }
  throw RuntimeError(RuntimeErrorCode::io_failure,
                     "Expert Fault read " + std::to_string(context.failed_read) +
                         " failed: errno=" + std::to_string(context.failed_errno) +
                         " returned=" + std::to_string(context.failed_returned) +
                         " expected=" + std::to_string(context.failed_expected));
}

}  // namespace

std::uint64_t StoreLedger::bytes(const ActivationSettings& settings,
                                 const std::uint64_t pages) noexcept {
  const std::uint64_t slots = settings.arena_slots + settings.stream_slots;
  std::uint64_t queue = 1;
  while (queue < settings.queue_depth) queue <<= 1U;
  return fixed + slots * per_slot + pages * per_page +
         settings.demand_slots * (slots * per_demand_key + pages * per_demand_page) +
         prefetch_handles * per_prefetch + queue * 3 * per_queue_entry +
         settings.prewarm_blocks * per_prewarm_block;
}

ExpertStore::ExpertStore(const PackageCatalog& catalog, std::byte* host_base,
                         const std::uintptr_t device_base,
                         const PagePublisher publisher,
                         std::unique_ptr<IoEngine> engine,
                         std::vector<std::size_t> prewarm_pages)
    : catalog_(catalog),
      host_base_(host_base),
      device_base_(device_base),
      slot_bytes_(catalog.kernel.slot_bytes),
      max_keys_(catalog.settings.arena_slots + catalog.settings.stream_slots),
      publisher_(publisher),
      arena_(catalog.experts.size(), catalog.settings.arena_slots,
             catalog.kernel.slot_bytes, catalog.settings.stream_slots),
      engine_(std::move(engine)),
      prewarm_pages_(std::move(prewarm_pages)) {
  const auto pages = catalog.experts.size();
  const auto slots = arena_.slot_count();
  if (host_base == nullptr || engine_ == nullptr || catalog.settings.demand_slots == 0) {
    fail(RuntimeErrorCode::resource_exhausted, "Expert store needs an Arena, an engine and demand slots");
  }
  for (std::size_t page = 0; page < pages; ++page) {
    const auto& record = catalog.experts[page];
    if (record.page_index != page || record.bytes != slot_bytes_ ||
        (page != 0 && !(catalog.experts[page - 1].key < record.key))) {
      fail(RuntimeErrorCode::invalid_package, "Expert store catalog is not a sorted page table");
    }
    if (layers_.empty() || layers_.back().layer_id != record.key.layer_id) {
      layers_.push_back(LayerRange{record.key.layer_id, page, page + 1});
    } else {
      layers_.back().end = page + 1;
    }
  }
  if (std::any_of(prewarm_pages_.begin(), prewarm_pages_.end(),
                  [pages](const std::size_t page) { return page >= pages; })) {
    fail(RuntimeErrorCode::invalid_manifest, "prewarm order names a page outside the pool");
  }
  std::size_t widest = 0;
  for (const auto& layer : layers_) widest = std::max(widest, layer.end - layer.begin);
  if (catalog.settings.stream_slots != 0 && catalog.settings.stream_slots < widest) {
    // A layer-major prefill pins a whole layer until release_stream_layer.
    fail(RuntimeErrorCode::invalid_manifest,
         "stream_slots must hold every admitted Expert of one layer");
  }
  demands_.resize(catalog.settings.demand_slots);
  for (auto& context : demands_) {
    context.entries.resize(max_keys_);
    context.entry_by_page.assign(pages, no_index);
    context.route_seen_epoch.assign(pages, 0);
    context.key_pages.resize(max_keys_);
    context.pages.resize(max_keys_);
    context.read_metrics.resize(max_keys_);
  }
  prefetches_.resize(prefetch_handles);
  slot_io_.resize(slots);
  pending_.resize(pages);
  stream_pins_.resize(pages);
  urgent_.items.resize(slots);
  bulk_.items.resize(slots);
  batch_.resize(slots);
  completions_.resize(slots);
  digests_.resize(slots);
  counters_.prewarm_planned = prewarm_pages_.size();
  io_thread_ = std::thread([this] { io_loop(); });
}

ExpertStore::~ExpertStore() {
  {
    std::lock_guard lock(mutex_);
    shutting_down_ = true;
    stop_ = true;
    for (auto page = pending_head_; page != no_index;) {
      const auto next = pending_[page].next;
      cancel_pending_locked(page);
      page = next;
    }
    wake_io_locked();
  }
  ready_changed_.notify_all();
  io_thread_.join();
}

// ---------------------------------------------------------------- helpers --

void ExpertStore::wake_io_locked() noexcept {
  io_changed_.notify_one();
  engine_->wake();
}

void ExpertStore::push_locked(Fifo& fifo, const std::size_t slot) noexcept {
  fifo.items[(fifo.head + fifo.count) % fifo.items.size()] = slot;
  ++fifo.count;
}

std::size_t ExpertStore::pop_locked(Fifo& fifo) noexcept {
  const auto slot = fifo.items[fifo.head];
  fifo.head = (fifo.head + 1) % fifo.items.size();
  --fifo.count;
  return slot;
}

bool ExpertStore::remove_locked(Fifo& fifo, const std::size_t slot) noexcept {
  bool found = false;
  for (std::size_t remaining = fifo.count; remaining != 0; --remaining) {
    const auto item = pop_locked(fifo);
    if (!found && item == slot) {
      found = true;
      continue;
    }
    push_locked(fifo, item);
  }
  return found;
}

// ----------------------------------------------------------- speculation --

void ExpertStore::cancel_stale_speculation_locked(const std::uint32_t layer,
                                                  const std::span<const DemandPage> demanded) {
  bool cancelled = false;
  for (std::size_t remaining = bulk_.count; remaining != 0; --remaining) {
    const auto slot = pop_locked(bulk_);
    auto& io = slot_io_[slot];
    if (io.origin == ReadOrigin::speculative) {
      const auto page = io.ticket.page;
      const auto target = catalog_.experts[page].key.layer_id;
      const bool ahead = target > layer && target - layer <= 2;
      const auto at = std::lower_bound(
          demanded.begin(), demanded.end(), page,
          [](const DemandPage& entry, const std::size_t value) { return entry.page < value; });
      const bool wanted = at != demanded.end() && at->page == page && !at->optional;
      if (!ahead && !wanted) {
        // Never submitted: the slot is freed and the page becomes absent again.
        --spec_queued_;
        ++(io.prefill_spec ? stats_.prefill_spec_cancelled : stats_.spec_cancelled);
        io.active = false;
        io.unused_spec = false;
        static_cast<void>(arena_.fail_fault(io.ticket));
        invalidate_locked(page);
        cancelled = true;
        continue;
      }
    }
    push_locked(bulk_, slot);
  }
  if (cancelled) {
    update_throttle_locked(Clock::now());
    start_pending_locked();
  }
}

void ExpertStore::promote_queued_guess_locked(const std::size_t page) noexcept {
  const auto state = arena_.page(page);
  if (state.state == PageState::loading) promote_speculation_locked(state.slot);
}

void ExpertStore::enter_layer_locked(const std::uint32_t layer) {
  if (layer == spec_layer_) return;
  spec_layer_ = layer;
  if (spec_queued_ != 0) cancel_stale_speculation_locked(layer, {});
}

void ExpertStore::promote_speculation_locked(const std::size_t slot) noexcept {
  auto& io = slot_io_[slot];
  if (!io.active || io.origin != ReadOrigin::speculative || io.demanded) return;
  io.demanded = true;  // its remaining parts (if any) go as demand
  if (!io.bulk || io.in_engine) return;  // a part on the drive: the rest follows as demand
  if (!remove_locked(bulk_, slot)) return;
  --spec_queued_;
  ++(io.prefill_spec ? stats_.prefill_spec_promoted : stats_.spec_promoted);
  io.bulk = false;  // never counted in bulk_in_flight_: it was not submitted as bulk
  push_locked(urgent_, slot);
  update_throttle_locked(Clock::now());
}

void ExpertStore::set_speculation_chunks(const std::size_t chunks) {
  if (chunks == 0 || chunks > 16) {
    fail(RuntimeErrorCode::invalid_manifest, "speculative read chunks must be 1..16");
  }
  std::lock_guard lock(mutex_);
  spec_chunks_ = chunks;
}

std::size_t ExpertStore::speculate(const std::span<const ExpertKey> candidates,
                                   const std::size_t cap, const bool prefill) {
  std::lock_guard lock(mutex_);
  if (shutting_down_ || cap == 0) return 0;
  std::size_t issued = 0;
  for (const auto key : candidates) {
    if (issued == cap) break;
    const auto* found = find(key);
    if (found == nullptr) continue;
    const auto page = found->page_index;
    if (arena_.page(page).state != PageState::absent) continue;  // resident or in flight
    // A ring slot (or a free cache slot); never an LRU eviction or a steal.
    const auto ticket = place_locked(page, ExpertAdmission::stream, false);
    if (!ticket.has_value()) break;
    start_read_locked(*ticket, ExpertAdmission::stream, ReadOrigin::speculative, 0, 0, 0);
    slot_io_[ticket->slot].prefill_spec = prefill;
    ++issued;
  }
  (prefill ? stats_.prefill_spec_issued : stats_.spec_issued) += issued;
  if (issued != 0) wake_io_locked();
  return issued;
}

// ------------------------------------------------------------ decayed LFU --

void ExpertStore::set_eviction(const EvictionPolicy policy, const double half_life_tokens) {
  std::lock_guard lock(mutex_);
  if (policy == EvictionPolicy::lfu) {
    if (!(half_life_tokens >= 1.0 && half_life_tokens <= 1e6)) {
      fail(RuntimeErrorCode::invalid_manifest, "LFU half-life must be 1..1e6 decode tokens");
    }
    lfu_scores_.assign(catalog_.experts.size(), 0.0);
    for (std::size_t rank = 0; rank < prewarm_pages_.size(); ++rank) {
      lfu_scores_[prewarm_pages_[rank]] = 1.0 / (1.0 + static_cast<double>(rank) / 64.0);
    }
    lfu_weight_ = 1.0;
    lfu_growth_ = std::exp2(1.0 / half_life_tokens);
    lfu_last_layer_ = std::numeric_limits<std::uint32_t>::max();
    arena_.set_eviction_scores(lfu_scores_.data());
  } else {
    arena_.set_eviction_scores(nullptr);
  }
  eviction_ = policy;
}

void ExpertStore::set_prefill_lfu(const double score) {
  if (!(score >= 0.0 && score <= 64.0)) {
    fail(RuntimeErrorCode::invalid_manifest, "prefill LFU score must be in [0, 64]");
  }
  std::lock_guard lock(mutex_);
  prefill_lfu_ = score;
}

void ExpertStore::lfu_begin_set_locked(const std::uint32_t layer) noexcept {
  if (eviction_ != EvictionPolicy::lfu) return;
  const bool first = lfu_last_layer_ == std::numeric_limits<std::uint32_t>::max();
  if (!first && layer <= lfu_last_layer_) {
    lfu_weight_ *= lfu_growth_;
    if (lfu_weight_ > 1e100) {  // renormalize: the order of all scores is kept
      for (auto& score : lfu_scores_) score /= lfu_weight_;
      lfu_weight_ = 1.0;
    }
  }
  lfu_last_layer_ = layer;
}

void ExpertStore::lfu_access_locked(const std::size_t page) noexcept {
  if (eviction_ == EvictionPolicy::lfu) lfu_scores_[page] += lfu_weight_;
}

const ExpertRecord* ExpertStore::find(const ExpertKey key) const noexcept {
  const auto& experts = catalog_.experts;
  const auto found = std::lower_bound(
      experts.begin(), experts.end(), key,
      [](const ExpertRecord& record, const ExpertKey expected) { return record.key < expected; });
  return found == experts.end() || found->key != key ? nullptr : &*found;
}

const ExpertStore::LayerRange* ExpertStore::layer_range(
    const std::uint32_t layer_id) const noexcept {
  const auto found = std::lower_bound(
      layers_.begin(), layers_.end(), layer_id,
      [](const LayerRange& range, const std::uint32_t id) { return range.layer_id < id; });
  return found == layers_.end() || found->layer_id != layer_id ? nullptr : &*found;
}

void ExpertStore::invalidate_locked(const std::optional<std::size_t>& page) noexcept {
  if (page.has_value() && publisher_.invalidate != nullptr) {
    publisher_.invalidate(publisher_.context, *page);
  }
}

// Stream placement: a free or recyclable ring slot; then a FREE cache slot
// (cold start, the LRU is not full; never an eviction); then, for a demand
// only, the oldest prefetched ring block nobody claimed yet.
std::optional<FaultTicket> ExpertStore::place_locked(const std::size_t page,
                                                     const ExpertAdmission admission,
                                                     const bool demand) {
  if (admission == ExpertAdmission::cache) {
    return arena_.begin_fault(page, SlotRegion::cache, FaultPolicy{true, false});
  }
  if (auto ticket = arena_.begin_fault(page, SlotRegion::ring, FaultPolicy{false, false})) {
    return ticket;
  }
  if (auto ticket = arena_.begin_fault(page, SlotRegion::cache, FaultPolicy{false, false})) {
    return ticket;
  }
  if (demand) {
    return arena_.begin_fault(page, SlotRegion::ring, FaultPolicy{false, true});
  }
  return std::nullopt;
}

void ExpertStore::start_read_locked(const FaultTicket& ticket,
                                    const ExpertAdmission admission,
                                    const ReadOrigin origin,
                                    const std::uint32_t origin_index,
                                    const std::uint64_t origin_epoch,
                                    const std::size_t metric_index) {
  invalidate_locked(ticket.evicted_page);
  auto& io = slot_io_[ticket.slot];
  if (io.unused_spec) {  // its last speculative read was never used
    ++(io.prefill_spec ? stats_.prefill_spec_wasted : stats_.spec_wasted);
  }
  io.unused_spec = origin == ReadOrigin::speculative;
  io.prefill_spec = false;  // speculate_prefill sets it after this call
  if (origin == ReadOrigin::speculative) ++spec_queued_;
  io.demanded = false;
  io.chunk = 0;
  io.chunks = 1;
  if (origin == ReadOrigin::speculative && spec_chunks_ > 1) {
    const auto bytes = catalog_.experts[ticket.page].bytes;
    if (bytes % 4096 == 0 && bytes / 4096 >= spec_chunks_) {
      io.chunks = static_cast<std::uint16_t>(spec_chunks_);
    }
  }
  io.active = true;
  io.bulk = admission == ExpertAdmission::stream || origin == ReadOrigin::prewarm;
  io.protect = origin == ReadOrigin::prefetch && admission == ExpertAdmission::stream;
  io.admission = admission;
  io.origin = origin;
  io.ticket = ticket;
  io.origin_index = origin_index;
  io.origin_epoch = origin_epoch;
  io.metric_index = metric_index;
  io.unused_prefetch = origin == ReadOrigin::prefetch && admission == ExpertAdmission::stream;
  push_locked(io.bulk ? bulk_ : urgent_, ticket.slot);
  if (io.bulk) update_throttle_locked(Clock::now());
}

// A pin that uses a Block: the first use of a stream prefetch read counts it
// as used (prefetched - used = what streaming read for nothing).
void ExpertStore::note_use_locked(const std::size_t slot) noexcept {
  auto& io = slot_io_[slot];
  if (io.unused_spec) {
    io.unused_spec = false;
    ++(io.prefill_spec ? stats_.prefill_spec_used : stats_.spec_used);
  }
  if (!io.unused_prefetch) return;
  io.unused_prefetch = false;
  ++stats_.prefill_used;
}

void ExpertStore::engine_started_locked(SlotIo& io, const Clock::time_point now) noexcept {
  io.in_engine = true;
  if (engine_reads_++ == 0) io_busy_since_ = now;
  if (io.bulk && engine_bulk_reads_++ == 0) bulk_busy_since_ = now;
}

void ExpertStore::engine_finished_locked(SlotIo& io, const Clock::time_point now) noexcept {
  if (!io.in_engine) return;  // cancelled before submission
  io.in_engine = false;
  if (--engine_reads_ == 0) stats_.io_busy_ns += elapsed_ns(io_busy_since_, now);
  if (io.bulk && --engine_bulk_reads_ == 0) {
    stats_.io_bulk_busy_ns += elapsed_ns(bulk_busy_since_, now);
  }
}

// Streamed/prewarm reads are waiting and only the stream read limit holds
// them back (the Engram service's NVMe pressure).
void ExpertStore::update_throttle_locked(const Clock::time_point now) noexcept {
  const bool throttled = bulk_.count != 0 && bulk_in_flight_ >= stream_read_limit_;
  if (throttled == throttled_) return;
  throttled_ = throttled;
  if (throttled) {
    throttled_since_ = now;
  } else {
    stats_.limiter_throttled_ns += elapsed_ns(throttled_since_, now);
  }
}

// Starts a read of an absent page, or queues it until a slot can be taken
// (a ring slot is released, or a loading cache slot completes). Returns
// false when queued. A demand that could only wait for its own pins fails.
bool ExpertStore::issue_locked(const std::size_t page, const ExpertAdmission admission,
                               const ReadOrigin origin, const std::uint32_t origin_index,
                               const std::uint64_t origin_epoch,
                               const std::size_t metric_index,
                               const std::size_t demand_page) {
  const bool demand = origin != ReadOrigin::prefetch;
  if (auto ticket = place_locked(page, admission, demand)) {
    start_read_locked(*ticket, admission, origin, origin_index, origin_epoch, metric_index);
    return true;
  }
  if (admission == ExpertAdmission::cache && !arena_.cache_can_progress()) {
    fail(RuntimeErrorCode::resource_exhausted, "Arena has no slot for the complete Demand Set");
  }
  if (admission == ExpertAdmission::stream && demand && !arena_.stream_can_progress()) {
    fail(RuntimeErrorCode::resource_exhausted,
         "streaming ring is exhausted by pinned Experts; release a layer first");
  }
  arena_.mark_queued(page);
  pending_push_locked(page, admission, origin, origin_index, origin_epoch, demand_page);
  return false;
}

void ExpertStore::pending_push_locked(const std::size_t page, const ExpertAdmission admission,
                                      const ReadOrigin origin,
                                      const std::uint32_t origin_index,
                                      const std::uint64_t origin_epoch,
                                      const std::size_t demand_page) {
  auto& entry = pending_[page];
  entry = PendingRead{true, pending_tail_, no_index, admission, origin, origin_index,
                      origin_epoch, demand_page};
  if (pending_tail_ != no_index) {
    pending_[pending_tail_].next = page;
  } else {
    pending_head_ = page;
  }
  pending_tail_ = page;
}

void ExpertStore::pending_remove_locked(const std::size_t page) noexcept {
  auto& entry = pending_[page];
  if (!entry.linked) return;
  if (entry.prev != no_index) {
    pending_[entry.prev].next = entry.next;
  } else {
    pending_head_ = entry.next;
  }
  if (entry.next != no_index) {
    pending_[entry.next].prev = entry.prev;
  } else {
    pending_tail_ = entry.prev;
  }
  entry = PendingRead{};
}

void ExpertStore::cancel_pending_locked(const std::size_t page) noexcept {
  pending_remove_locked(page);
  try {
    arena_.unmark_queued(page);
  } catch (...) {
    std::terminate();
  }
  // A waiter on this page re-issues it (or sees shutdown).
  ready_changed_.notify_all();
}

void ExpertStore::start_pending_read_locked(const FaultTicket& ticket) {
  const auto page = ticket.page;
  const auto entry = pending_[page];
  pending_remove_locked(page);
  std::size_t metric = 0;
  if (entry.origin == ReadOrigin::demand) {
    auto& context = demands_[entry.origin_index];
    if (context.in_use && context.epoch == entry.origin_epoch) metric = context.read_count++;
  }
  start_read_locked(ticket, entry.admission, entry.origin, entry.origin_index,
                    entry.origin_epoch, metric);
  // The requester's pin is taken now: the block cannot be recycled between
  // its completion and the requester's wake-up.
  if (entry.origin == ReadOrigin::demand) {
    auto& context = demands_[entry.origin_index];
    if (context.in_use && context.epoch == entry.origin_epoch) {
      auto& target = context.pages[entry.demand_page];
      target.token = arena_.pin(page, false, true);
      target.pinned = true;
      target.wait = PageWait::io;
    }
  } else if (entry.origin == ReadOrigin::stream && !stream_pins_[page].pinned) {
    stream_pins_[page].token = arena_.pin(page, false, true);
    stream_pins_[page].pinned = true;
    ++stream_pin_count_;
  }
}

void ExpertStore::start_pending_locked() {
  if (shutting_down_) return;
  bool prefetch_blocked = false;
  bool stream_blocked = false;
  bool cache_blocked = false;
  for (auto page = pending_head_; page != no_index;) {
    const auto entry = pending_[page];
    const auto next = entry.next;
    const bool demand = entry.origin != ReadOrigin::prefetch;
    const bool cache = entry.admission == ExpertAdmission::cache;
    if ((cache && cache_blocked) ||
        (!cache && (stream_blocked || (!demand && prefetch_blocked)))) {
      page = next;
      continue;
    }
    const auto ticket = place_locked(page, entry.admission, demand);
    if (!ticket.has_value()) {
      if (cache) {
        cache_blocked = true;
      } else if (demand) {
        stream_blocked = true;  // not even a steal: no streamed read can start
      } else {
        prefetch_blocked = true;
      }
      page = next;
      continue;
    }
    start_pending_read_locked(*ticket);
    page = next;
  }
}

void ExpertStore::issue_prewarm_locked() {
  if (!prewarm_started_ || prewarm_done_) return;
  if (shutting_down_) prewarm_cursor_ = prewarm_pages_.size();
  while (prewarm_in_flight_ < prewarm_window && prewarm_cursor_ < prewarm_pages_.size()) {
    const auto page = prewarm_pages_[prewarm_cursor_];
    if (arena_.page(page).state != PageState::absent) {
      ++prewarm_cursor_;
      continue;
    }
    // Prewarm never evicts: it stops once the LRU is full.
    const auto ticket = arena_.begin_fault(page, SlotRegion::cache, FaultPolicy{false, false});
    if (!ticket.has_value()) {
      prewarm_cursor_ = prewarm_pages_.size();
      break;
    }
    ++prewarm_cursor_;
    start_read_locked(*ticket, ExpertAdmission::cache, ReadOrigin::prewarm, 0, 0, 0);
    ++prewarm_in_flight_;
  }
  if (prewarm_cursor_ >= prewarm_pages_.size() && prewarm_in_flight_ == 0) {
    prewarm_done_ = true;
    counters_.prewarm_ns = elapsed_ns(prewarm_start_, Clock::now());
    ready_changed_.notify_all();
  }
}

void ExpertStore::promote_locked(const std::size_t page) {
  const auto state = arena_.page(page);
  if (state.state != PageState::ready || arena_.region(state.slot) != SlotRegion::ring) return;
  if (const auto promotion = arena_.promote(page)) invalidate_locked(promotion->evicted_page);
}

// ----------------------------------------------------------------- I/O --

ReadRequest ExpertStore::request_for(const std::size_t slot) const noexcept {
  const auto& io = slot_io_[slot];
  const auto& record = catalog_.experts[io.ticket.page];
  const auto [begin, end] = chunk_range(record.bytes, io.chunk, io.chunks);
  return ReadRequest{record.file_index, record.offset + begin, end - begin,
                     host_base_ + slot * slot_bytes_ + begin, slot + 1};
}

bool ExpertStore::digest_ok(const std::size_t slot) const {
  if (catalog_.settings.fault_integrity != FaultIntegrity::sha256) return true;
  if (slot_io_[slot].chunk + 1 < slot_io_[slot].chunks) return true;  // checked after the last part
  const auto& record = catalog_.experts[slot_io_[slot].ticket.page];
  return digest_matches(host_base_ + slot * slot_bytes_, record.bytes, record.sha256);
}

void ExpertStore::complete_locked(const ReadCompletion& completion, const bool digest_ok) {
  const auto slot = static_cast<std::size_t>(completion.identity - 1);
  if (completion.identity == 0 || slot >= slot_io_.size() || !slot_io_[slot].active) {
    std::terminate();  // the engine returned a read this store does not own
  }
  auto& io = slot_io_[slot];
  io.active = false;
  const auto page = io.ticket.page;
  const auto& record = catalog_.experts[page];
  const auto [part_begin, part_end] = chunk_range(record.bytes, io.chunk, io.chunks);
  const bool ok = completion.error_number == 0 && digest_ok &&
                  completion.result_bytes == static_cast<std::int64_t>(part_end - part_begin);
  if (io.bulk) --bulk_in_flight_;
  const auto now = Clock::now();
  const auto latency = elapsed_ns(io.submitted, now);
  engine_finished_locked(io, now);
  if (ok && io.chunk + 1 < io.chunks) {
    // An intermediate part of a chunked speculative read: queue the next part
    // behind demand again (as demand once a consumer waits for this Block), or
    // drop the read if the consumer (decode or prefill) has passed its layer.
    const auto target = record.key.layer_id;
    if (!io.demanded && spec_layer_ != std::numeric_limits<std::uint32_t>::max() &&
        !(target > spec_layer_ && target - spec_layer_ <= 2)) {
      ++(io.prefill_spec ? stats_.prefill_spec_cancelled : stats_.spec_cancelled);
      io.unused_spec = false;
      static_cast<void>(arena_.fail_fault(io.ticket));
      invalidate_locked(page);
      update_throttle_locked(now);
      start_pending_locked();
      return;
    }
    ++io.chunk;
    io.active = true;
    if (io.demanded) {
      io.bulk = false;
      push_locked(urgent_, slot);
    } else {
      push_locked(bulk_, slot);
      ++spec_queued_;
    }
    update_throttle_locked(now);
    return;
  }
  if (ok) {
    ++stats_.io_reads;
    stats_.io_bytes += record.bytes;
    if (io.origin == ReadOrigin::demand) {
      stats_.decode_miss_bytes += record.bytes;
    } else if (io.origin == ReadOrigin::prewarm) {
      ++stats_.prewarm_reads;
      stats_.prewarm_bytes += record.bytes;
    } else if (io.origin == ReadOrigin::speculative) {
      // counted by spec_issued / spec_used / spec_wasted
    } else if (io.admission == ExpertAdmission::stream) {
      ++stats_.prefill_reads;
      stats_.prefill_bytes += record.bytes;
    }
  } else {
    ++stats_.io_failures;
  }
  if (ok) {
    const bool cold_end =
        io.origin == ReadOrigin::prewarm || io.admission == ExpertAdmission::stream;
    arena_.complete_fault(io.ticket, cold_end, io.protect);
    if (publisher_.publish != nullptr) {
      publisher_.publish(publisher_.context, page, address(slot), io.ticket.generation);
    }
    ++counters_.reads_completed;
    counters_.bytes_read += record.bytes;
  } else {
    static_cast<void>(arena_.fail_fault(io.ticket));
    invalidate_locked(page);
    ++counters_.read_failures;
    io.unused_spec = false;  // a failed read is not a wasted one
  }
  switch (io.origin) {
    case ReadOrigin::demand: {
      auto& context = demands_[io.origin_index];
      if (context.in_use && context.epoch == io.origin_epoch &&
          io.metric_index < context.read_metrics.size()) {
        if (ok) {
          context.read_metrics[io.metric_index] =
              FaultReadMetric{record.key, record.bytes, latency};
          context.read_bytes += record.bytes;
        } else if (!context.read_failed) {
          context.read_failed = true;
          context.failed_digest =
              completion.error_number == 0 &&
              completion.result_bytes == static_cast<std::int64_t>(record.bytes);
          context.failed_read = io.metric_index;
          context.failed_errno = completion.error_number;
          context.failed_returned = completion.result_bytes;
          context.failed_expected = record.bytes;
        }
      }
      break;
    }
    case ReadOrigin::prefetch: {
      ok ? ++counters_.prefetch_completed : ++counters_.prefetch_failed;
      auto& entry = prefetches_[io.origin_index];
      if (entry.in_use && entry.generation == io.origin_epoch) {
        ok ? ++entry.status.completed : ++entry.status.failed;
        entry.status.done =
            entry.status.completed + entry.status.failed == entry.status.issued;
      }
      break;
    }
    case ReadOrigin::prewarm:
      --prewarm_in_flight_;
      if (ok) ++counters_.prewarm_completed;
      break;
    case ReadOrigin::stream:
    case ReadOrigin::speculative:
      break;
  }
}

void ExpertStore::cancel_commands_locked() {
  for (auto* fifo : {&urgent_, &bulk_}) {
    while (fifo->count != 0) {
      const auto slot = pop_locked(*fifo);
      // Never submitted: fail it exactly like an I/O error (no read runs).
      if (slot_io_[slot].bulk) ++bulk_in_flight_;  // balanced by complete_locked
      if (slot_io_[slot].origin == ReadOrigin::speculative && slot_io_[slot].bulk) --spec_queued_;
      complete_locked(ReadCompletion{slot + 1, -1, ECANCELED}, true);
    }
  }
  update_throttle_locked(Clock::now());
}

void ExpertStore::io_loop() noexcept {
  try {
    std::unique_lock lock(mutex_);
    for (;;) {
      if (shutting_down_) cancel_commands_locked();
      // Submit in chunks: the device starts on the first reads while the
      // rest of a large streamed burst is still being prepared, and
      // completions keep flowing in between. Urgent (decode) reads go first.
      std::size_t count = 0;
      const auto now = Clock::now();
      while (urgent_.count != 0 && count < submit_chunk) {
        const auto slot = pop_locked(urgent_);
        slot_io_[slot].submitted = now;
        engine_started_locked(slot_io_[slot], now);
        batch_[count++] = request_for(slot);
      }
      while (bulk_.count != 0 && bulk_in_flight_ < stream_read_limit_ && count < submit_chunk) {
        const auto slot = pop_locked(bulk_);
        if (slot_io_[slot].origin == ReadOrigin::speculative) --spec_queued_;
        slot_io_[slot].submitted = now;
        engine_started_locked(slot_io_[slot], now);
        batch_[count++] = request_for(slot);
        ++bulk_in_flight_;
      }
      update_throttle_locked(now);
      const bool more = urgent_.count != 0 ||
                        (bulk_.count != 0 && bulk_in_flight_ < stream_read_limit_);
      lock.unlock();
      if (count != 0) engine_->submit({batch_.data(), count});
      std::size_t reaped = 0;
      if (engine_->in_flight() != 0) {
        reaped = engine_->reap(completions_, !more);
        // Destinations are owned by this thread until completion: verify
        // integrity without the store mutex.
        for (std::size_t index = 0; index < reaped; ++index) {
          const auto slot = static_cast<std::size_t>(completions_[index].identity - 1);
          digests_[index] = completions_[index].error_number == 0 &&
                            slot < slot_io_.size() && digest_ok(slot);
        }
      }
      lock.lock();
      for (std::size_t index = 0; index < reaped; ++index) {
        complete_locked(completions_[index], digests_[index] != 0);
      }
      if (reaped != 0) update_throttle_locked(Clock::now());
      if (reaped != 0) {
        start_pending_locked();
        issue_prewarm_locked();
        ready_changed_.notify_all();
      }
      const bool submittable = urgent_.count != 0 ||
                               (bulk_.count != 0 && bulk_in_flight_ < stream_read_limit_) ||
                               (shutting_down_ && bulk_.count != 0);
      if (engine_->in_flight() == 0 && !submittable) {
        if (stop_) break;
        io_changed_.wait(lock, [&] {
          return stop_ || urgent_.count != 0 ||
                 (bulk_.count != 0 && (bulk_in_flight_ < stream_read_limit_ || shutting_down_));
        });
      }
    }
  } catch (...) {
    // Losing the I/O thread would strand reads into Arena memory.
    std::terminate();
  }
}

// -------------------------------------------------------------- acquire --

// Reserve the whole required set while holding the store mutex. Existing
// pages are pinned first, so a later placement cannot evict a required hit.
// No read, promotion, claim or access statistic is published until it fits.
bool ExpertStore::reserve_required_locked(const std::size_t context_index) {
  auto& context = demands_[context_index];
  bool evicted = false;
  for (std::size_t item = 0; item < context.unique; ++item) {
    auto& entry = context.pages[item];
    if (entry.optional) continue;
    const auto state = arena_.page(entry.page);
    if (state.state == PageState::ready || state.state == PageState::loading) {
      entry.token = arena_.pin(entry.page, false, false);
      entry.pinned = true;
      entry.wait = state.state == PageState::ready ? PageWait::ready : PageWait::io;
    }
  }
  for (std::size_t item = 0; item < context.unique; ++item) {
    auto& entry = context.pages[item];
    if (entry.optional || entry.pinned) continue;
    // A queued read may use this demand's placement privileges. Keep its
    // pending owner linked until commit so rollback can restore the queue.
    if (const auto ticket = place_locked(entry.page, context.admission, true)) {
      entry.token = LeaseToken{ticket->page, ticket->slot, ticket->generation};
      entry.reserved = true;
      invalidate_locked(ticket->evicted_page);
      // This eviction is real even if a later reservation cannot fit.
      // Account for a discarded guess now rather than at I/O submission.
      auto& io = slot_io_[ticket->slot];
      if (ticket->evicted_page.has_value() && io.unused_spec) {
        ++(io.prefill_spec ? stats_.prefill_spec_wasted : stats_.spec_wasted);
        io.unused_spec = false;
      }
      evicted = evicted || ticket->evicted_page.has_value();
      continue;
    }
    release_reservations_locked(context_index);
    // Rollback can turn an evicted cache slot into a free slot usable by a
    // queued stream read. Let its original owner place it and wake waiters
    // whose feasible capacity changed; mere temporary pins need no wakeup.
    start_pending_locked();
    if (evicted) ready_changed_.notify_all();
    if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
    return false;
  }
  return true;
}

void ExpertStore::release_reservations_locked(const std::size_t context_index) {
  auto& context = demands_[context_index];
  for (std::size_t item = 0; item < context.unique; ++item) {
    auto& entry = context.pages[item];
    if (entry.reserved) {
      static_cast<void>(arena_.fail_fault(
          FaultTicket{entry.token.page, entry.token.slot, entry.token.generation, std::nullopt}));
      if (pending_[entry.page].linked) arena_.mark_queued(entry.page);
      entry.reserved = false;
    }
    if (entry.pinned) static_cast<void>(arena_.unpin(entry.token));
    entry.pinned = false;
    entry.wait = PageWait::queued;
  }
}

void ExpertStore::issue_reserved_locked(const std::size_t context_index) {
  auto& context = demands_[context_index];
  for (std::size_t item = 0; item < context.unique; ++item) {
    auto& entry = context.pages[item];
    if (entry.optional) continue;
    if (entry.reserved) {
      const FaultTicket ticket{entry.token.page, entry.token.slot,
                               entry.token.generation, std::nullopt};
      if (pending_[entry.page].linked) {
        // The placement belongs to this complete set, but the read still
        // belongs to its original prefetch/stream requester.
        start_pending_read_locked(ticket);
        note_use_locked(ticket.slot);
        ++counters_.coalesced;
        ++stats_.decode_inflight;
      } else {
        start_read_locked(ticket, context.admission, ReadOrigin::demand,
                          static_cast<std::uint32_t>(context_index), context.epoch,
                          context.read_count++);
        context.admission == ExpertAdmission::cache ? ++counters_.cache_misses
                                                    : ++counters_.stream_misses;
        ++stats_.decode_misses;
      }
      entry.reserved = false;  // the I/O thread now owns the fault
      entry.token = arena_.pin(entry.page, false, true);
      entry.pinned = true;
      entry.wait = PageWait::io;
    } else {
      note_use_locked(entry.token.slot);
      static_cast<void>(arena_.unprotect(entry.page));
      if (entry.wait == PageWait::io) {
        promote_speculation_locked(entry.token.slot);
        ++counters_.coalesced;
        ++stats_.decode_inflight;
      } else if (arena_.region(entry.token.slot) == SlotRegion::cache) {
        if (context.admission == ExpertAdmission::cache) arena_.touch(entry.page);
        ++counters_.cache_hits;
        ++stats_.decode_hits;
      } else {
        ++counters_.ring_hits;
        ++stats_.decode_ring_hits;
      }
    }
  }
  // Optional pages may only consume resources after every required page is
  // secured. Their eviction during reservation is reported as absence.
  for (std::size_t item = 0; item < context.unique; ++item) {
    auto& entry = context.pages[item];
    if (!entry.optional) continue;
    if (arena_.page(entry.page).state == PageState::ready) {
      entry.token = arena_.pin(entry.page, false, true);
      entry.pinned = true;
      entry.wait = PageWait::ready;
      note_use_locked(entry.token.slot);
    } else {
      entry.wait = PageWait::absent;
      ++stats_.decode_resident_only_absent;
    }
  }
  for (std::size_t item = 0; item < context.unique; ++item) {
    const auto& entry = context.pages[item];
    if (!entry.optional && entry.wait == PageWait::ready &&
        context.admission == ExpertAdmission::cache &&
        arena_.region(entry.token.slot) == SlotRegion::ring) promote_locked(entry.page);
  }
}

void ExpertStore::cleanup_demand_locked(const std::size_t context_index) noexcept {
  auto& context = demands_[context_index];
  try {
    release_reservations_locked(context_index);
  } catch (...) {
    std::terminate();
  }
  for (auto page = pending_head_; page != no_index;) {
    const auto next = pending_[page].next;
    const auto& entry = pending_[page];
    if (entry.origin == ReadOrigin::demand && entry.origin_index == context_index &&
        entry.origin_epoch == context.epoch) {
      cancel_pending_locked(page);
    }
    page = next;
  }
  context.count = 0;
  context.unique = 0;
  context.read_count = 0;
  context.read_bytes = 0;
  context.io_elapsed_ns = 0;
  context.in_use = false;
  ready_changed_.notify_all();
  try {
    start_pending_locked();
  } catch (...) {
    std::terminate();
  }
  if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
}

std::size_t ExpertStore::acquire(const std::span<const ExpertKey> keys,
                                 const ExpertAdmission admission, const bool allow_io,
                                 const std::size_t required_keys) {
  if (keys.empty() || keys.size() > max_keys_) {
    fail(RuntimeErrorCode::resource_exhausted,
         "Demand Set size exceeds its bounded request storage");
  }
  // keys[required, size) are resident-only (speculative verify rows).
  const auto required = std::min(required_keys, keys.size());
  std::unique_lock lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  auto index = no_index;
  for (std::size_t candidate = 0; candidate < demands_.size(); ++candidate) {
    if (!demands_[candidate].in_use) {
      index = candidate;
      break;
    }
  }
  if (index == no_index) {
    fail(RuntimeErrorCode::resource_exhausted, "all bounded Demand slots are in use");
  }
  auto& context = demands_[index];
  context.in_use = true;
  ++context.epoch;
  context.admission = admission;
  context.count = keys.size();
  context.unique = 0;
  context.read_count = 0;
  context.read_bytes = 0;
  context.io_elapsed_ns = 0;
  context.read_failed = false;
  const auto begin = Clock::now();
  bool waited = false;
  try {
    std::size_t known = 0;
    std::size_t unknown = 0;
    for (std::size_t key = 0; key < keys.size(); ++key) {
      const auto* record = find(keys[key]);
      if (record == nullptr) {
        if (key >= required) {  // resident-only: not in this pool means absent
          context.key_pages[key] = no_index;
          ++unknown;
          continue;
        }
        fail(RuntimeErrorCode::unavailable_expert,
             "Demand Set contains an unavailable Expert Key");
      }
      context.key_pages[key] = record->page_index;
      context.pages[known++] =
          DemandPage{record->page_index, {}, PageWait::queued, false, key >= required};
    }
    // By page, the required occurrence first: a page any required key names
    // stays required after the merge.
    const auto first = context.pages.begin();
    const auto last = first + static_cast<std::ptrdiff_t>(known);
    std::sort(first, last, [](const DemandPage& left, const DemandPage& right) {
      return left.page != right.page ? left.page < right.page : left.optional < right.optional;
    });
    context.unique = static_cast<std::size_t>(
        std::unique(first, last, [](const DemandPage& left, const DemandPage& right) {
          return left.page == right.page;
        }) - first);
    std::size_t required_unique = 0;
    for (std::size_t item = 0; item < context.unique; ++item)
      required_unique += context.pages[item].optional ? 0 : 1;
    if (required_unique != 0) {
      ++stats_.decode_sets;
      stats_.decode_lookups += required_unique;
    }
    stats_.decode_resident_only_lookups += context.unique - required_unique + unknown;
    stats_.decode_resident_only_absent += unknown;
    if (admission == ExpertAdmission::cache && required_unique != 0) {
      const auto layer = keys.front().layer_id;  // keys[0] is required here
      spec_layer_ = layer;
      const std::span<const DemandPage> demanded(context.pages.data(), context.unique);
      if (spec_queued_ != 0) cancel_stale_speculation_locked(layer, demanded);
      if (eviction_ == EvictionPolicy::lfu) {
        lfu_begin_set_locked(layer);
        for (const auto& entry : demanded)
          if (!entry.optional) lfu_access_locked(entry.page);
      }
    }
    // Preparation-only callers (resident windows) never wait for a read.
    if (!allow_io) {
      for (std::size_t item = 0; item < context.unique; ++item) {
        if (!context.pages[item].optional &&
            arena_.page(context.pages[item].page).state != PageState::ready) {
          fail(RuntimeErrorCode::unavailable_expert, "Expert is not resident and I/O is not allowed");
        }
      }
    }
    // Reject sets that cannot fit even without competing demand pins.
    if (required_unique != 0) {
      std::size_t outside_cache = 0;
      for (std::size_t item = 0; item < context.unique; ++item) {
        const auto state = arena_.page(context.pages[item].page);
        const bool in_cache =
            state.state == PageState::ready && arena_.region(state.slot) == SlotRegion::cache;
        if (!context.pages[item].optional) {
          outside_cache += in_cache ? 0 : 1;
        }
      }
      const auto capacity = admission == ExpertAdmission::cache
                                ? catalog_.settings.arena_slots
                                : catalog_.settings.stream_slots + arena_.free_cache_slots();
      if ((admission == ExpertAdmission::cache ? required_unique
                                               : outside_cache) > capacity) {
        fail(RuntimeErrorCode::resource_exhausted,
             admission == ExpertAdmission::cache
                 ? "Demand Set is larger than the Expert cache"
                 : "streamed Demand Set is larger than the streaming ring");
      }
    }
    while (!reserve_required_locked(index)) {
      waited = true;
      ready_changed_.wait(lock);
      if (shutting_down_) {
        fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during Expert reservation");
      }
    }
    issue_reserved_locked(index);
    if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
    for (;;) {
      if (shutting_down_) {
        fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during Expert Fault");
      }
      bool done = true;
      for (std::size_t item = 0; item < context.unique; ++item) {
        auto& entry = context.pages[item];
        if (entry.wait == PageWait::ready || entry.wait == PageWait::absent) continue;
        const auto state = arena_.page(entry.page);
        if (entry.wait == PageWait::io) {
          const bool same =
              state.slot == entry.token.slot && state.generation == entry.token.generation;
          if (state.state == PageState::ready && same) {
            entry.wait = PageWait::ready;
            if (admission == ExpertAdmission::cache) {
              if (arena_.region(state.slot) == SlotRegion::cache) {
                arena_.touch(entry.page);
              } else {
                promote_locked(entry.page);
              }
            }
          } else if (state.state == PageState::loading && same) {
            done = false;
          } else {
            fail_read(context);
          }
          continue;
        }
        // Every required page owns either a resident pin or a submitted read.
        std::terminate();
      }
      if (done) break;
      waited = true;
      ready_changed_.wait(lock);
    }
  } catch (...) {
    cleanup_demand_locked(index);
    throw;
  }
  for (std::size_t key = 0; key < keys.size(); ++key) {
    const auto page = context.key_pages[key];
    if (page == no_index) {  // resident-only key this pool does not hold
      context.entries[key] = LeasedExpert{keys[key], no_index, 0, nullptr, slot_bytes_};
      continue;
    }
    const auto found = std::lower_bound(
        context.pages.begin(), context.pages.begin() + static_cast<std::ptrdiff_t>(context.unique),
        page, [](const DemandPage& entry, const std::size_t value) { return entry.page < value; });
    if (found->wait == PageWait::absent) {
      context.entries[key] = LeasedExpert{keys[key], page, 0, nullptr, slot_bytes_};
      continue;
    }
    const auto& token = found->token;
    context.entries[key] = LeasedExpert{keys[key], page, token.generation,
                                        reinterpret_cast<const void*>(address(token.slot)),
                                        slot_bytes_};
    context.entry_by_page[page] = key;
  }
  const auto stall = waited ? elapsed_ns(begin, Clock::now()) : 0;
  context.io_elapsed_ns = stall;
  ++counters_.acquisitions;
  counters_.stall_ns += stall;
  if (waited) {
    counters_.last_stall_ns = stall;
    ++stats_.decode_waits;
    stats_.decode_stall_ns += stall;
  }
  return index;
}

std::size_t ExpertStore::acquire_resident(const std::span<const ExpertKey> keys) noexcept {
  if (keys.empty() || keys.size() > max_keys_) return no_index;
  {
    std::lock_guard lock(mutex_);
    if (shutting_down_) return no_index;
    if (std::none_of(demands_.begin(), demands_.end(),
                     [](const DemandContext& context) { return !context.in_use; })) {
      return no_index;
    }
  }
  // With no required key, acquire() neither reads, waits nor fails on a
  // missing Block; only a race for the last Demand slot or a shutdown that
  // began in between can still throw here.
  try {
    return acquire(keys, ExpertAdmission::cache, false, 0);
  } catch (...) {
    return no_index;
  }
}

void ExpertStore::release(const std::size_t context_index) noexcept {
  std::lock_guard lock(mutex_);
  auto& context = demands_[context_index];
  for (std::size_t key = 0; key < context.count; ++key) {
    if (context.key_pages[key] != no_index) context.entry_by_page[context.key_pages[key]] = no_index;
  }
  cleanup_demand_locked(context_index);
}

// ------------------------------------------------------------ streaming --

// One non-blocking step of a streamed acquire of `page` under the lock.
// ready: pinned and ready. wait: loading or queued (pinned while loading
// unless `issue` is false); with `issue`, an absent page gets its read here.
// A pinned page whose read failed is unpinned and reported (io_failure).
ExpertStore::StreamStep ExpertStore::stream_step_locked(const std::size_t page, const bool issue) {
  auto& pin = stream_pins_[page];
  const auto state = arena_.page(page);
  if (pin.pinned) {
    const bool same = state.slot == pin.token.slot && state.generation == pin.token.generation;
    if (state.state == PageState::ready && same) return StreamStep::ready;
    if (state.state == PageState::loading && same) return StreamStep::wait;
    bool freed = false;
    try {
      freed = arena_.unpin(pin.token);
    } catch (...) {
      std::terminate();
    }
    pin = StreamPin{};
    --stream_pin_count_;
    if (freed) start_pending_locked();
    if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
    fail(RuntimeErrorCode::io_failure, "streamed Expert read failed");
  }
  if (state.state == PageState::ready ||
      (issue && state.state == PageState::loading)) {
    pin.token = arena_.pin(page, false, true);
    pin.pinned = true;
    ++stream_pin_count_;
    note_use_locked(state.slot);
    return state.state == PageState::ready ? StreamStep::ready : StreamStep::wait;
  }
  if (issue && state.state == PageState::absent) {
    if (issue_locked(page, ExpertAdmission::stream, ReadOrigin::stream, 0, 0, 0, 0)) {
      pin.token = arena_.pin(page, false, true);
      pin.pinned = true;
      ++stream_pin_count_;
    }
    pin.on_demand = true;
    ++counters_.stream_misses;
    wake_io_locked();
  }
  return StreamStep::wait;
}

// A streamed key's lookup, once per key and layer pass, classified when it is
// acquired: read on demand by a stream call; late (a blocking call waited
// while it was outstanding); else a cache hit or a ring block ready in time.
void ExpertStore::count_stream_locked(const std::size_t page) noexcept {
  auto& pin = stream_pins_[page];
  if (pin.counted) return;
  pin.counted = true;
  ++stats_.prefill_lookups;
  if (pin.on_demand) {
    ++stats_.prefill_on_demand;
  } else if (pin.late) {
    ++counters_.coalesced;
    ++stats_.prefill_inflight;
  } else if (arena_.region(pin.token.slot) == SlotRegion::cache) {
    ++counters_.cache_hits;
    ++stats_.prefill_cache_hits;
    // A cache-resident prefill hit keeps its Block against decode-miss
    // evictions (M3: prompt-hot prewarmed Blocks otherwise sit at their prior).
    if (eviction_ == EvictionPolicy::lfu && prefill_lfu_ > 0.0) {
      lfu_scores_[page] += prefill_lfu_ * lfu_weight_;
    }
  } else {
    ++counters_.ring_hits;
    ++stats_.prefill_ready;
  }
}

LeasedExpert ExpertStore::stream_lease_locked(const ExpertKey key, const std::size_t page) const noexcept {
  const auto& pin = stream_pins_[page];
  return LeasedExpert{key, page, pin.token.generation,
                      reinterpret_cast<const void*>(address(pin.token.slot)), slot_bytes_};
}

LeasedExpert ExpertStore::acquire_stream(const ExpertKey key) {
  const auto* record = find(key);
  if (record == nullptr) {
    fail(RuntimeErrorCode::unavailable_expert, "streamed Expert Key is not in this pool");
  }
  const auto page = record->page_index;
  std::unique_lock lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  promote_queued_guess_locked(page);
  enter_layer_locked(key.layer_id);
  const auto begin = Clock::now();
  bool waited = false;
  for (;;) {
    if (shutting_down_) {
      fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during a streamed read");
    }
    if (stream_step_locked(page, true) == StreamStep::ready) break;
    stream_pins_[page].late = true;
    waited = true;
    ready_changed_.wait(lock);
  }
  count_stream_locked(page);
  note_stream_wait_locked(begin, waited);
  return stream_lease_locked(key, page);
}

bool ExpertStore::try_acquire_stream(const ExpertKey key, LeasedExpert& out) {
  const auto* record = find(key);
  if (record == nullptr) {
    fail(RuntimeErrorCode::unavailable_expert, "streamed Expert Key is not in this pool");
  }
  const auto page = record->page_index;
  std::lock_guard lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  promote_queued_guess_locked(page);
  enter_layer_locked(key.layer_id);
  if (stream_step_locked(page, false) != StreamStep::ready) return false;
  count_stream_locked(page);
  ++counters_.acquisitions;
  out = stream_lease_locked(key, page);
  return true;
}

std::size_t ExpertStore::acquire_stream_any(const std::span<const ExpertKey> pending,
                                            LeasedExpert& out) {
  if (pending.empty()) {
    fail(RuntimeErrorCode::unavailable_expert, "acquire_stream_any needs a pending key");
  }
  for (const auto key : pending) {
    if (find(key) == nullptr) {
      fail(RuntimeErrorCode::unavailable_expert, "streamed Expert Key is not in this pool");
    }
  }
  std::unique_lock lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  for (const auto key : pending) promote_queued_guess_locked(find(key)->page_index);
  enter_layer_locked(pending.front().layer_id);
  const auto begin = Clock::now();
  bool waited = false;
  auto chosen = no_index;
  for (;;) {
    if (shutting_down_) {
      fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during a streamed read");
    }
    // Every key once per pass: absent ones get their read now; the lowest
    // ready index wins (reproducible).
    for (std::size_t index = 0; index < pending.size(); ++index) {
      const auto page = find(pending[index])->page_index;
      if (stream_step_locked(page, true) == StreamStep::ready && chosen == no_index) chosen = index;
    }
    if (chosen != no_index) break;
    if (!waited) {
      for (const auto key : pending) stream_pins_[find(key)->page_index].late = true;
    }
    waited = true;
    ready_changed_.wait(lock);
  }
  const auto page = find(pending[chosen])->page_index;
  count_stream_locked(page);
  note_stream_wait_locked(begin, waited);
  out = stream_lease_locked(pending[chosen], page);
  return chosen;
}

void ExpertStore::note_stream_wait_locked(const Clock::time_point begin, const bool waited) noexcept {
  const auto stall = waited ? elapsed_ns(begin, Clock::now()) : 0;
  ++counters_.acquisitions;
  counters_.stall_ns += stall;
  if (waited) {
    counters_.last_stall_ns = stall;
    ++stats_.prefill_waits;
    stats_.prefill_stall_ns += stall;
  }
}

void ExpertStore::release_stream_layer(const std::uint32_t layer_id) noexcept {
  std::lock_guard lock(mutex_);
  const auto* range = layer_range(layer_id);
  if (range == nullptr) return;
  bool freed = false;
  try {
    for (auto page = range->begin; page < range->end; ++page) {
      auto& pin = stream_pins_[page];
      if (pin.pinned) {
        freed = arena_.unpin(pin.token) || freed;
        --stream_pin_count_;
      }
      pin = StreamPin{};  // also the pass's lookup flags (counted, late, on demand)
      const auto state = arena_.page(page).state;
      if (state == PageState::ready) {
        freed = arena_.unprotect(page) || freed;
      } else if (state == PageState::loading) {
        auto& io = slot_io_[arena_.page(page).slot];
        io.protect = false;
        static_cast<void>(arena_.unprotect(page));
      } else if (state == PageState::queued && pending_[page].origin == ReadOrigin::prefetch &&
                 pending_[page].admission == ExpertAdmission::stream) {
        cancel_pending_locked(page);
      }
    }
    if (freed) start_pending_locked();
  } catch (...) {
    std::terminate();
  }
  ready_changed_.notify_all();
  if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
}

// ------------------------------------------------------------- prefetch --

ExpertStore::PrefetchRecord& ExpertStore::record(const PrefetchId id) {
  if (id.index >= prefetches_.size() || !prefetches_[id.index].in_use ||
      prefetches_[id.index].generation != id.generation) {
    fail(RuntimeErrorCode::stale_completion, "prefetch handle is stale");
  }
  return prefetches_[id.index];
}

const ExpertStore::PrefetchRecord& ExpertStore::record(const PrefetchId id) const {
  return const_cast<ExpertStore*>(this)->record(id);
}

ExpertStore::PrefetchId ExpertStore::prefetch(const std::span<const ExpertKey> keys,
                                              const ExpertAdmission admission) {
  std::unique_lock lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  std::uint32_t index = 0;
  while (index < prefetches_.size() && prefetches_[index].in_use) ++index;
  if (index == prefetches_.size()) {
    fail(RuntimeErrorCode::resource_exhausted, "all prefetch handles are in use");
  }
  auto& entry = prefetches_[index];
  entry.in_use = true;
  if (++entry.generation == 0) ++entry.generation;
  entry.status = PrefetchStatus{};
  entry.status.requested = keys.size();
  ++live_prefetches_;
  auto& status = entry.status;
  for (const auto key : keys) {
    const auto* found = find(key);
    if (found == nullptr) {
      ++status.rejected;
      continue;
    }
    const auto page = found->page_index;
    const auto state = arena_.page(page);
    if (state.state == PageState::ready || state.state == PageState::loading) {
      state.state == PageState::ready ? ++status.present : ++status.in_flight;
      if (admission == ExpertAdmission::stream && state.state == PageState::loading) {
        promote_speculation_locked(state.slot);  // a queued guess is demand now
      }
      if (arena_.region(state.slot) == SlotRegion::ring) {
        if (admission == ExpertAdmission::stream) {
          arena_.protect(page);
        } else if (state.state == PageState::ready) {
          promote_locked(page);  // expected decode use: into the LRU, no I/O
        }
      } else if (admission == ExpertAdmission::cache && state.state == PageState::ready) {
        arena_.touch(page);  // expected decode use refreshes recency
      }
      continue;
    }
    if (state.state == PageState::queued) {
      ++status.in_flight;
      continue;
    }
    if (admission == ExpertAdmission::cache) {
      // Predictor prefetch: may evict the LRU tail, never a pinned block.
      if (const auto ticket = place_locked(page, admission, false)) {
        start_read_locked(*ticket, admission, ReadOrigin::prefetch, index, entry.generation, 0);
        ++status.issued;
      } else {
        ++status.rejected;
      }
      continue;
    }
    if (catalog_.settings.stream_slots == 0 && arena_.free_cache_slots() == 0) {
      ++status.rejected;  // no ring: a queued read could never start
      continue;
    }
    static_cast<void>(
        issue_locked(page, admission, ReadOrigin::prefetch, index, entry.generation, 0, 0));
    ++status.issued;
  }
  status.done = status.completed + status.failed == status.issued;
  counters_.prefetch_requested += status.requested;
  counters_.prefetch_present += status.present;
  counters_.prefetch_in_flight += status.in_flight;
  counters_.prefetch_rejected += status.rejected;
  counters_.prefetch_issued += status.issued;
  if (admission == ExpertAdmission::stream) stats_.prefill_prefetched += status.issued;
  if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
  return PrefetchId{index, entry.generation};
}

PrefetchStatus ExpertStore::prefetch_status(const PrefetchId id) const {
  std::lock_guard lock(mutex_);
  return record(id).status;
}

PrefetchStatus ExpertStore::wait_prefetch(const PrefetchId id) {
  std::unique_lock lock(mutex_);
  auto& entry = record(id);
  ready_changed_.wait(lock, [&] { return entry.status.done || shutting_down_; });
  if (!entry.status.done) {
    fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during a prefetch");
  }
  return entry.status;
}

void ExpertStore::drop_prefetch(const PrefetchId id) noexcept {
  std::lock_guard lock(mutex_);
  if (id.index >= prefetches_.size()) return;
  auto& entry = prefetches_[id.index];
  if (!entry.in_use || entry.generation != id.generation) return;
  entry.in_use = false;
  --live_prefetches_;
}

// -------------------------------------------------------------- prewarm --

void ExpertStore::start_prewarm() {
  std::lock_guard lock(mutex_);
  if (shutting_down_) fail(RuntimeErrorCode::shutting_down, "PackageRuntime is shutting down");
  if (prewarm_started_) return;
  prewarm_started_ = true;
  prewarm_start_ = Clock::now();
  issue_prewarm_locked();
  if (urgent_.count != 0 || bulk_.count != 0) wake_io_locked();
}

void ExpertStore::wait_prewarm() {
  start_prewarm();
  std::unique_lock lock(mutex_);
  ready_changed_.wait(lock, [&] { return prewarm_done_ || shutting_down_; });
  if (!prewarm_done_) {
    fail(RuntimeErrorCode::shutting_down, "PackageRuntime shut down during prewarm");
  }
}

void ExpertStore::set_stream_read_limit(const std::size_t max_in_flight) noexcept {
  std::lock_guard lock(mutex_);
  const auto now = Clock::now();
  if (stream_read_limit_ != 0 && max_in_flight == 0) {
    ++stats_.limiter_pauses;
    paused_since_ = now;
  } else if (stream_read_limit_ == 0 && max_in_flight != 0) {
    stats_.limiter_paused_ns += elapsed_ns(paused_since_, now);
  }
  stream_read_limit_ = max_in_flight;
  update_throttle_locked(now);
  wake_io_locked();
}

// ---------------------------------------------------------------- state --

void ExpertStore::shutdown() noexcept {
  {
    std::lock_guard lock(mutex_);
    shutting_down_ = true;
    for (auto page = pending_head_; page != no_index;) {
      const auto next = pending_[page].next;
      cancel_pending_locked(page);
      page = next;
    }
    try {
      issue_prewarm_locked();
    } catch (...) {
      std::terminate();
    }
    wake_io_locked();
  }
  ready_changed_.notify_all();
}

bool ExpertStore::shutting_down() const {
  std::lock_guard lock(mutex_);
  return shutting_down_;
}

StoreCounters ExpertStore::counters() const {
  std::lock_guard lock(mutex_);
  auto result = counters_;
  result.prewarm_done = prewarm_done_;
  result.bulk_in_flight = bulk_in_flight_;
  result.stream_read_limit = stream_read_limit_;
  result.stream_pins = stream_pin_count_;
  result.demand_contexts = static_cast<std::size_t>(std::count_if(
      demands_.begin(), demands_.end(), [](const DemandContext& context) { return context.in_use; }));
  result.arena = arena_.snapshot();
  const auto now = Clock::now();
  auto& stats = result.stats;
  stats = stats_;
  if (engine_reads_ != 0) stats.io_busy_ns += elapsed_ns(io_busy_since_, now);
  if (engine_bulk_reads_ != 0) stats.io_bulk_busy_ns += elapsed_ns(bulk_busy_since_, now);
  if (stream_read_limit_ == 0) stats.limiter_paused_ns += elapsed_ns(paused_since_, now);
  if (throttled_) stats.limiter_throttled_ns += elapsed_ns(throttled_since_, now);
  stats.churn_evictions = result.arena.evictions;
  stats.churn_promotions = result.arena.promotions;
  stats.churn_ring_recycles = result.arena.recycles;
  stats.churn_ring_steals = result.arena.steals;
  return result;
}

PageSnapshot ExpertStore::page(const std::size_t page) const {
  std::lock_guard lock(mutex_);
  return arena_.page(page);
}

std::size_t ExpertStore::cache_order(const std::span<CachedPage> out) const {
  std::lock_guard lock(mutex_);
  return arena_.cache_order(out);
}

bool ExpertStore::idle() const {
  std::lock_guard lock(mutex_);
  const auto arena = arena_.snapshot();
  return arena.loading == 0 && arena.pinned == 0 && arena.queued == 0 &&
         urgent_.count == 0 && bulk_.count == 0 && stream_pin_count_ == 0 &&
         live_prefetches_ == 0 &&
         std::none_of(demands_.begin(), demands_.end(),
                      [](const DemandContext& context) { return context.in_use; });
}

void ExpertStore::rebase_device(const std::uintptr_t device_base) {
  std::lock_guard lock(mutex_);
  device_base_ = device_base;
}

std::uintptr_t ExpertStore::device_base() const {
  std::lock_guard lock(mutex_);
  return device_base_;
}

void ExpertStore::check_ledger() noexcept {
  // Per slot: I/O record, command FIFOs, batch/completion/digest entries, the
  // Arena slot record, two free-list entries and the engine's identity state.
  static_assert(sizeof(SlotIo) + 2 * sizeof(std::size_t) + sizeof(ReadRequest) +
                    sizeof(ReadCompletion) + 1 + 96 + 2 * sizeof(std::size_t) +
                    sizeof(ReadCompletion) + 1 <=
                StoreLedger::per_slot);
  static_assert(sizeof(PendingRead) + sizeof(StreamPin) + sizeof(PageSnapshot) +
                    sizeof(LayerRange) <=
                StoreLedger::per_page);
  static_assert(sizeof(LeasedExpert) + sizeof(std::size_t) + sizeof(DemandPage) +
                    sizeof(FaultReadMetric) <=
                StoreLedger::per_demand_key);
  static_assert(sizeof(std::size_t) + sizeof(std::uint64_t) <= StoreLedger::per_demand_page);
  static_assert(sizeof(PrefetchRecord) <= StoreLedger::per_prefetch);
}

}  // namespace mirage::detail

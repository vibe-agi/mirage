#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace mirage {

// Slot and Page metadata of one Expert Arena. Not thread-safe: the owning
// Expert store serializes every call. All storage is allocated by the
// constructor; no member function allocates afterwards.
//
// The Arena has two regions of equally sized slots:
// - cache: an LRU of decode misses, prewarm and cache prefetches;
// - ring: a scan-resistant FIFO that holds only streamed (prefill) Experts,
//   so a streamed scan never evicts a cache slot.
// A ready ring slot can move into the cache by promotion. Promotion swaps the
// region of two slots (metadata only); both region sizes stay constant.

enum class PageState : std::uint8_t {
  absent,   // no slot and no read requested
  queued,   // a streamed read waits for a free ring slot
  loading,  // a read owns a slot
  ready,
};

enum class SlotRegion : std::uint8_t { cache, ring };

inline constexpr std::size_t no_slot = std::numeric_limits<std::size_t>::max();

struct PageSnapshot {
  PageState state;
  std::size_t slot;  // no_slot unless loading or ready
  std::uint64_t generation;
};

// One started read. The ticket holds an I/O pin on its slot until
// complete_fault or fail_fault. evicted_page lost its slot to this fault.
struct FaultTicket {
  std::size_t page;
  std::size_t slot;
  std::uint64_t generation;
  std::optional<std::size_t> evicted_page;
};

struct LeaseToken {
  std::size_t page;
  std::size_t slot;
  std::uint64_t generation;
};

struct FaultPolicy {
  bool evict{true};   // cache: may evict the least recently used unpinned page
  bool steal{false};  // ring: may recycle a prefetched page no one claimed yet
};

struct Promotion {
  std::optional<std::size_t> evicted_page;
};

struct CachedPage {
  std::size_t page;
  std::size_t slot;
  std::uint64_t generation;
};

struct ArenaSnapshot {
  std::size_t pages;
  std::size_t slots;
  std::size_t cache_slots;
  std::size_t ring_slots;
  std::size_t slot_bytes;
  std::size_t loading;
  std::size_t ready;
  std::size_t pinned;
  std::size_t queued;
  std::size_t ring_ready;
  std::uint64_t faults;
  std::uint64_t publications;
  std::uint64_t aborts;
  std::uint64_t evictions;     // cache pages that lost their slot
  std::uint64_t recycles;      // ring pages that lost their slot
  std::uint64_t steals;        // recycles of unclaimed, protected ring pages
  std::uint64_t promotions;
};

class ExpertArena {
 public:
  ExpertArena(std::size_t page_count, std::size_t cache_slots,
              std::size_t slot_bytes, std::size_t ring_slots = 0);

  ExpertArena(const ExpertArena&) = delete;
  ExpertArena& operator=(const ExpertArena&) = delete;

  [[nodiscard]] PageSnapshot page(std::size_t page) const;
  [[nodiscard]] bool ready(std::size_t page) const;
  [[nodiscard]] SlotRegion region(std::size_t slot) const;
  [[nodiscard]] std::size_t slot_count() const noexcept { return slots_.size(); }
  [[nodiscard]] std::size_t page_count() const noexcept { return pages_.size(); }
  [[nodiscard]] ArenaSnapshot snapshot() const noexcept;
  // Cache pages from most to least recently used; returns the number written
  // (at most out.size()).
  std::size_t cache_order(std::span<CachedPage> out) const noexcept;

  // absent <-> queued for a streamed read that has no ring slot yet.
  void mark_queued(std::size_t page);
  void unmark_queued(std::size_t page);

  // absent|queued -> loading with one I/O pin. Returns nullopt when the
  // region has no usable slot under this policy.
  [[nodiscard]] std::optional<FaultTicket> begin_fault(std::size_t page,
                                                       SlotRegion region,
                                                       FaultPolicy policy);
  // loading -> ready; drops the I/O pin. A cache page lands at the most
  // recently used end, or at the least recently used end when cold_end is set
  // (prewarm in popularity order, streamed pages in free cache slots).
  // prefetched keeps an unclaimed ring page from recycling (only a demand may
  // steal it) until a claiming pin or unprotect.
  void complete_fault(const FaultTicket& ticket, bool cold_end, bool prefetched);
  // The page becomes absent; drops the I/O pin. The slot is reused once no
  // waiter still pins it. Returns true if the slot became free now.
  bool fail_fault(const FaultTicket& ticket);

  // Pins a ready or loading page. touch moves a ready cache page to the most
  // recently used end; claim ends the prefetch protection of a ring page.
  [[nodiscard]] LeaseToken pin(std::size_t page, bool touch, bool claim);
  // Returns true when this made a slot free or a ring slot recyclable.
  bool unpin(const LeaseToken& token);
  // Moves a ready cache page to the most recently used end.
  void touch(std::size_t page);
  [[nodiscard]] std::size_t free_cache_slots() const noexcept { return free_cache_.size(); }

  // Moves a ready ring page into the cache. Takes a free cache slot or evicts
  // the least recently used unpinned cache page; that slot joins the ring as
  // free. nullopt when every cache slot is pinned or loading.
  [[nodiscard]] std::optional<Promotion> promote(std::size_t page);
  // Protects a loading or ready ring page for a streamed prefetch.
  void protect(std::size_t page);
  // Ends the protection of a ring page; true if it became recyclable.
  bool unprotect(std::size_t page);
  [[nodiscard]] bool is_protected(std::size_t page) const;
  // False when every ring slot is pinned by a Lease (none loading, free or
  // recyclable, even by stealing) and no cache slot is free: a streamed read
  // can then only proceed after a caller releases.
  [[nodiscard]] bool stream_can_progress() const noexcept;
  // True when a cache slot is free or still loading (it becomes evictable).
  [[nodiscard]] bool cache_can_progress() const noexcept;
  // Eviction choice of the cache region. nullptr (the default): least recently
  // used. Otherwise the caller-owned per-page scores (one per page, alive while
  // set): the unpinned cache page with the lowest score goes, the least
  // recently used one among equal scores (decayed LFU).
  void set_eviction_scores(const double* scores) noexcept { scores_ = scores; }

 private:
  enum class SlotState : std::uint8_t { free, loading, ready, failed };

  struct Page {
    PageState state{PageState::absent};
    std::size_t slot{no_slot};
    std::uint64_t generation{0};
  };

  struct Slot {
    SlotRegion region{SlotRegion::cache};
    SlotState state{SlotState::free};
    bool prefetched{false};
    std::size_t page{no_slot};
    std::uint64_t generation{0};
    std::size_t pins{0};
    std::size_t prev{no_slot};
    std::size_t next{no_slot};
    bool linked{false};
  };

  struct List {
    std::size_t head{no_slot};  // cache: most recently used; ring: oldest fill
    std::size_t tail{no_slot};
  };

  void require_page(std::size_t page) const;
  void require_ticket(const FaultTicket& ticket) const;
  void link_front(List& list, std::size_t slot) noexcept;
  void link_back(List& list, std::size_t slot) noexcept;
  void unlink(List& list, std::size_t slot) noexcept;
  [[nodiscard]] bool recyclable(const Slot& slot, bool steal) const noexcept;
  void release_slot(std::size_t slot) noexcept;
  std::optional<std::size_t> take_cache_slot(bool evict,
                                             std::optional<std::size_t>& evicted);
  std::optional<std::size_t> take_ring_slot(bool steal,
                                            std::optional<std::size_t>& evicted);

  std::vector<Page> pages_;
  std::vector<Slot> slots_;
  std::vector<std::size_t> free_cache_;
  std::vector<std::size_t> free_ring_;
  List lru_;
  List ring_;
  std::size_t cache_slots_;
  std::size_t ring_slots_;
  std::size_t slot_bytes_;
  std::size_t queued_{0};
  std::uint64_t faults_{0};
  std::uint64_t publications_{0};
  std::uint64_t aborts_{0};
  std::uint64_t evictions_{0};
  std::uint64_t recycles_{0};
  std::uint64_t steals_{0};
  std::uint64_t promotions_{0};
  const double* scores_{nullptr};
};

}  // namespace mirage

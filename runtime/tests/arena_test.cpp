#include "mirage/arena.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
std::atomic_bool count_allocations{false};
std::atomic<std::uint64_t> allocations{0};
}  // namespace

void* operator new(const std::size_t size) {
  if (count_allocations.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (void* pointer = std::malloc(size); pointer != nullptr) return pointer;
  throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using mirage::ExpertArena;
using mirage::FaultPolicy;
using mirage::PageState;
using mirage::SlotRegion;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_throws(Function&& function, const char* message) {
  try {
    function();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(message);
}

// Faults page into region and publishes it (hot end for the cache).
mirage::FaultTicket load(ExpertArena& arena, const std::size_t page,
                         const SlotRegion region = SlotRegion::cache,
                         const bool cold_end = false, const bool prefetched = false) {
  const auto ticket = arena.begin_fault(page, region, FaultPolicy{}).value();
  arena.complete_fault(ticket, cold_end, prefetched);
  return ticket;
}

std::vector<std::size_t> cache_pages(const ExpertArena& arena) {
  std::vector<mirage::CachedPage> order(arena.slot_count());
  order.resize(arena.cache_order(order));
  std::vector<std::size_t> pages;
  for (const auto& entry : order) pages.push_back(entry.page);
  return pages;
}

void test_lru_order_and_pins_prevent_eviction() {
  ExpertArena arena(8, 3, 4096);
  load(arena, 0);
  load(arena, 1);
  load(arena, 2);
  require(cache_pages(arena) == std::vector<std::size_t>{2, 1, 0},
          "cache order is not most-recent first");
  const auto lease = arena.pin(0, true, true);  // touch: 0 becomes MRU
  require(cache_pages(arena) == std::vector<std::size_t>{0, 2, 1},
          "touching pin did not move the page to the MRU end");
  const auto fault = arena.begin_fault(3, SlotRegion::cache, FaultPolicy{}).value();
  require(fault.evicted_page == 1, "LRU page was not the eviction victim");
  arena.complete_fault(fault, false, false);
  const auto untouched = arena.pin(2, false, true);  // no touch
  require(cache_pages(arena) == std::vector<std::size_t>{3, 0, 2},
          "a non-touching pin changed the LRU order");
  const auto second = arena.begin_fault(4, SlotRegion::cache, FaultPolicy{});
  require(!second.has_value() || second->evicted_page == 3,
          "eviction skipped the only unpinned page");
  arena.complete_fault(*second, false, false);
  require(arena.ready(0) && arena.ready(2) && !arena.ready(3),
          "a pinned page was evicted");
  const auto third = arena.begin_fault(5, SlotRegion::cache, FaultPolicy{});
  require(third->evicted_page == 4, "LRU skipped the unpinned MRU page");
  arena.complete_fault(*third, false, false);
  static_cast<void>(arena.unpin(lease));
  static_cast<void>(arena.unpin(untouched));
  const auto snapshot = arena.snapshot();
  require(snapshot.evictions == 3 && snapshot.pinned == 0 && snapshot.ready == 3,
          "eviction accounting differs");
}

void test_full_pinned_cache_refuses_and_policy_without_eviction() {
  ExpertArena arena(4, 2, 4096);
  load(arena, 0);
  load(arena, 1);
  require(!arena.begin_fault(2, SlotRegion::cache, FaultPolicy{false, false}),
          "no-eviction policy evicted a ready page");
  const auto a = arena.pin(0, false, false);
  const auto b = arena.pin(1, false, false);
  require(!arena.begin_fault(2, SlotRegion::cache, FaultPolicy{}),
          "full pinned cache allowed an eviction");
  require(arena.page(2).state == PageState::absent, "refused fault changed its page");
  static_cast<void>(arena.unpin(a));
  static_cast<void>(arena.unpin(b));
}

void test_cold_end_keeps_popularity_order() {
  ExpertArena arena(8, 3, 4096);
  // Prewarm reads the most popular page first and places each at the cold
  // end, so the least popular page is evicted first.
  load(arena, 5, SlotRegion::cache, true);
  load(arena, 6, SlotRegion::cache, true);
  load(arena, 7, SlotRegion::cache, true);
  require(cache_pages(arena) == std::vector<std::size_t>{5, 6, 7},
          "cold-end placement lost the popularity order");
  const auto fault = arena.begin_fault(0, SlotRegion::cache, FaultPolicy{}).value();
  require(fault.evicted_page == 7, "least popular page was not evicted first");
  arena.complete_fault(fault, false, false);
  require(cache_pages(arena) == std::vector<std::size_t>{0, 5, 6},
          "demand page is not most recently used");
}

void test_ring_never_touches_cache_and_recycles_fifo() {
  ExpertArena arena(16, 2, 4096, 3);
  load(arena, 0);
  load(arena, 1);
  const auto before = cache_pages(arena);
  std::array<mirage::LeaseToken, 3> leases{};
  for (std::size_t page = 2; page < 5; ++page) {
    const auto ticket = arena.begin_fault(page, SlotRegion::ring, FaultPolicy{}).value();
    require(arena.region(ticket.slot) == SlotRegion::ring, "streamed page left the ring");
    leases[page - 2] = arena.pin(page, false, true);
    arena.complete_fault(ticket, false, false);
  }
  require(!arena.begin_fault(5, SlotRegion::ring, FaultPolicy{}),
          "ring recycled a pinned page");
  for (const auto& lease : leases) {
    require(arena.unpin(lease), "released claimed ring page is not recyclable");
  }
  // FIFO: the oldest fill (page 2) is recycled first.
  const auto ticket = arena.begin_fault(5, SlotRegion::ring, FaultPolicy{}).value();
  require(ticket.evicted_page == 2, "ring did not recycle its oldest page");
  arena.complete_fault(ticket, false, false);
  require(cache_pages(arena) == before, "streamed pages changed the cache");
  const auto snapshot = arena.snapshot();
  require(snapshot.evictions == 0 && snapshot.recycles == 1 && snapshot.ring_ready == 3,
          "ring accounting differs");
}

void test_prefetched_ring_pages_are_protected_until_claim_or_unprotect() {
  ExpertArena arena(16, 1, 4096, 2);
  load(arena, 0, SlotRegion::ring, false, true);
  load(arena, 1, SlotRegion::ring, false, true);
  require(!arena.begin_fault(2, SlotRegion::ring, FaultPolicy{}),
          "a prefetch recycled another unclaimed prefetch");
  // A demand may steal the oldest unclaimed prefetch rather than wait.
  const auto stolen = arena.begin_fault(2, SlotRegion::ring, FaultPolicy{false, true}).value();
  require(stolen.evicted_page == 0, "steal did not take the oldest prefetch");
  arena.complete_fault(stolen, false, false);
  // Claiming ends protection; release then makes it recyclable.
  const auto claim = arena.pin(1, false, true);
  require(arena.unpin(claim), "claimed prefetch did not become recyclable");
  require(!arena.unprotect(2), "unprotect of an unprotected page reported a change");
  const auto next = arena.begin_fault(3, SlotRegion::ring, FaultPolicy{}).value();
  require(next.evicted_page == 1, "claimed prefetch was not recycled first");
  arena.complete_fault(next, false, true);
  require(arena.unprotect(3), "unprotect did not release a prefetched page");
  require(arena.snapshot().steals == 1, "steal accounting differs");
}

void test_promotion_swaps_regions_without_io() {
  ExpertArena arena(16, 2, 4096, 2);
  load(arena, 0);
  load(arena, 1);
  const auto streamed = arena.begin_fault(2, SlotRegion::ring, FaultPolicy{}).value();
  arena.complete_fault(streamed, false, false);
  const auto lease = arena.pin(2, false, true);
  const auto promotion = arena.promote(2);
  require(promotion.has_value() && promotion->evicted_page == 0,
          "promotion did not evict the cache LRU page");
  require(arena.region(streamed.slot) == SlotRegion::cache &&
              arena.page(2).slot == streamed.slot &&
              arena.page(2).generation == streamed.generation,
          "promotion moved the page or changed its generation");
  require(cache_pages(arena) == std::vector<std::size_t>{2, 1},
          "promoted page is not most recently used");
  static_cast<void>(arena.unpin(lease));
  const auto snapshot = arena.snapshot();
  require(snapshot.cache_slots == 2 && snapshot.ring_slots == 2 &&
              snapshot.promotions == 1 && snapshot.evictions == 1,
          "promotion changed region sizes or its accounting");
  // The freed cache slot now serves the ring.
  const auto first = arena.begin_fault(3, SlotRegion::ring, FaultPolicy{}).value();
  const auto second = arena.begin_fault(4, SlotRegion::ring, FaultPolicy{}).value();
  require(arena.region(first.slot) == SlotRegion::ring &&
              arena.region(second.slot) == SlotRegion::ring,
          "ring lost a slot after promotion");
  arena.complete_fault(first, false, false);
  arena.complete_fault(second, false, false);
}

void test_failed_fault_waits_for_last_waiter() {
  ExpertArena arena(4, 1, 4096);
  const auto ticket = arena.begin_fault(0, SlotRegion::cache, FaultPolicy{}).value();
  const auto waiter = arena.pin(0, false, true);
  require(!arena.fail_fault(ticket), "failed slot was freed under a waiter");
  require(arena.page(0).state == PageState::absent, "failed page stayed resident");
  require(!arena.begin_fault(1, SlotRegion::cache, FaultPolicy{}),
          "failed slot was reused while a waiter still pinned it");
  require(arena.unpin(waiter), "last waiter did not free the failed slot");
  const auto retry = arena.begin_fault(0, SlotRegion::cache, FaultPolicy{}).value();
  require(retry.generation != ticket.generation, "slot generation did not advance");
  require_throws([&] { arena.complete_fault(ticket, false, false); },
                 "stale ticket published a page");
  require_throws([&] { static_cast<void>(arena.unpin(waiter)); },
                 "stale lease was accepted twice");
  arena.complete_fault(retry, false, false);
  require(arena.snapshot().aborts == 1, "abort accounting differs");
}

void test_queued_pages_and_progress() {
  ExpertArena arena(8, 1, 4096, 1);
  load(arena, 0);  // cache full
  arena.mark_queued(3);
  require(arena.page(3).state == PageState::queued && arena.snapshot().queued == 1,
          "queued state differs");
  require_throws([&] { arena.mark_queued(3); }, "a page was queued twice");
  const auto ring = arena.begin_fault(3, SlotRegion::ring, FaultPolicy{}).value();
  require(arena.snapshot().queued == 0, "starting a queued read left it queued");
  const auto lease = arena.pin(3, false, true);
  arena.complete_fault(ring, false, false);
  const auto cache = arena.pin(0, false, false);
  require(!arena.stream_can_progress(), "pinned ring and cache still reported progress");
  static_cast<void>(arena.unpin(lease));
  require(arena.stream_can_progress(), "released ring slot did not allow progress");
  static_cast<void>(arena.unpin(cache));
  arena.mark_queued(4);
  arena.unmark_queued(4);
  require(arena.page(4).state == PageState::absent, "cancelled queue kept its page");
}

void test_ten_thousand_cycles_allocate_nothing() {
  ExpertArena arena(64, 5, 4096, 3);
  allocations.store(0);
  count_allocations.store(true);
  for (std::size_t iteration = 0; iteration < 10'000; ++iteration) {
    const auto page = (iteration * 7) % 64;
    const bool stream = iteration % 3 == 0;
    const auto state = arena.page(page).state;
    if (state == PageState::absent) {
      const auto ticket = arena.begin_fault(
          page, stream ? SlotRegion::ring : SlotRegion::cache, FaultPolicy{}).value();
      arena.complete_fault(ticket, false, false);
    }
    const auto lease = arena.pin(page, !stream, true);
    if (!stream && arena.region(lease.slot) == SlotRegion::ring) {
      static_cast<void>(arena.promote(page));
    }
    static_cast<void>(arena.unpin(lease));
  }
  count_allocations.store(false);
  const auto snapshot = arena.snapshot();
  require(allocations.load() == 0, "Arena allocated after construction");
  require(snapshot.pinned == 0 && snapshot.loading == 0 &&
              snapshot.ready == snapshot.slots && snapshot.faults > 5'000,
          "cycles leaked state or did not fault enough");
}

}  // namespace

int main() {
  try {
    test_lru_order_and_pins_prevent_eviction();
    test_full_pinned_cache_refuses_and_policy_without_eviction();
    test_cold_end_keeps_popularity_order();
    test_ring_never_touches_cache_and_recycles_fifo();
    test_prefetched_ring_pages_are_protected_until_claim_or_unprotect();
    test_promotion_swaps_regions_without_io();
    test_failed_fault_waits_for_last_waiter();
    test_queued_pages_and_progress();
    test_ten_thousand_cycles_allocate_nothing();
    std::cout << "mirage_arena_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_arena_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

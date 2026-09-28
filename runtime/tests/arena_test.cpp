#include "mirage/arena.hpp"

#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <stdexcept>

namespace {
std::atomic_bool forbid_allocations{false};
}

void* operator new(const std::size_t size) {
  if (forbid_allocations.load(std::memory_order_relaxed)) {
    throw std::bad_alloc();
  }
  if (void* pointer = std::malloc(size); pointer != nullptr) {
    return pointer;
  }
  throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

void require(const bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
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

void test_pins_prevent_eviction() {
  mirage::ExpertArena arena(4, 2, 4096);
  const auto first_fault = arena.begin_fault(0, true).value();
  arena.publish_ready(first_fault);
  const auto first_lease = arena.acquire_ready(0);
  const auto second_fault = arena.begin_fault(1, true).value();
  arena.publish_ready(second_fault);

  const auto third_fault = arena.begin_fault(2, true).value();
  require(third_fault.evicted_page == 1,
          "evicted Page must be reported to the Runtime");
  require(third_fault.slot == second_fault.slot,
          "LRU eviction replaced a pinned slot");
  arena.publish_ready(third_fault);
  require(arena.ready(0), "pinned page was evicted");
  require(!arena.ready(1), "unpinned LRU page survived eviction");
  arena.release(first_lease);
}

void test_full_pinned_arena_fails_closed() {
  mirage::ExpertArena arena(3, 2, 4096);
  const auto a = arena.begin_fault(0, true).value();
  arena.publish_ready(a);
  const auto b = arena.begin_fault(1, true).value();
  arena.publish_ready(b);
  const auto lease_a = arena.acquire_ready(0);
  const auto lease_b = arena.acquire_ready(1);
  require_throws([&] { static_cast<void>(arena.begin_fault(2, true)); },
                 "full pinned Arena allowed an eviction");
  arena.release(lease_a);
  arena.release(lease_b);
}

void test_prefetch_never_evicts_ready_state() {
  mirage::ExpertArena arena(2, 1, 4096);
  const auto demand = arena.begin_fault(0, true).value();
  arena.publish_ready(demand);
  const auto prefetch = arena.begin_fault(1, false);
  require(!prefetch.has_value(), "prefetch evicted demand state");
  require(arena.ready(0), "prefetch changed ready demand state");
}

void test_stale_ticket_and_lease_are_rejected() {
  mirage::ExpertArena arena(3, 1, 4096);
  const auto failed = arena.begin_fault(0, true).value();
  arena.abort_fault(failed);
  const auto replacement = arena.begin_fault(1, true).value();
  require(replacement.generation != failed.generation,
          "slot generation did not advance");
  require_throws([&] { arena.publish_ready(failed); },
                 "stale fault ticket published a page");
  arena.publish_ready(replacement);
  const auto lease = arena.acquire_ready(1);
  arena.release(lease);
  require_throws([&] { arena.release(lease); },
                 "double release was accepted");
}

void test_fault_transaction_aborts_unpublished_io() {
  mirage::ExpertArena arena(2, 1, 4096);
  {
    const auto ticket = arena.begin_fault(0, true).value();
    mirage::FaultTransaction transaction(arena, ticket);
    // Simulated short read/exception: leave scope without publication.
  }
  const auto failed = arena.snapshot();
  require(failed.loading == 0, "failed I/O leaked a loading page");
  require(failed.ready == 0, "failed I/O published a ready page");
  require(failed.aborts == 1, "failed I/O did not record an abort");

  const auto ticket = arena.begin_fault(1, true).value();
  mirage::FaultTransaction transaction(arena, ticket);
  transaction.publish_ready();
  require(arena.ready(1), "successful transaction did not publish ready state");
}

void test_loading_reservation_pins_after_publication() {
  mirage::ExpertArena arena(3, 1, 4096);
  const auto fault = arena.begin_fault(0, true).value();
  const auto reservation = arena.reserve_loading(0);
  arena.publish_ready(fault);
  require_throws([&] { static_cast<void>(arena.begin_fault(1, true)); },
                 "published waiter reservation did not prevent eviction");
  const auto lease = arena.claim_ready(reservation);
  arena.release(lease);
  const auto replacement = arena.begin_fault(1, true).value();
  require(replacement.evicted_page == 0,
          "released waiter reservation did not permit eviction");
}

void test_loading_reservation_can_be_cancelled() {
  mirage::ExpertArena arena(2, 1, 4096);
  const auto fault = arena.begin_fault(0, true).value();
  const auto reservation = arena.reserve_loading(0);
  require(arena.cancel_reservation(reservation),
          "live loading reservation was not cancelled");
  arena.publish_ready(fault);
  const auto replacement = arena.begin_fault(1, true).value();
  require(replacement.evicted_page == 0,
          "cancelled loading reservation retained a pin");
  require(!arena.cancel_reservation(reservation),
          "stale loading reservation was cancelled twice");
}

void test_ten_thousand_bounded_cycles() {
  mirage::ExpertArena arena(17, 3, 4096);
  forbid_allocations.store(true, std::memory_order_relaxed);
  for (std::size_t iteration = 0; iteration < 10'000; ++iteration) {
    const auto page = iteration % 17;
    if (!arena.ready(page)) {
      const auto fault = arena.begin_fault(page, true).value();
      arena.publish_ready(fault);
    }
    const auto lease = arena.acquire_ready(page);
    arena.release(lease);
    const auto state = arena.snapshot();
    require(state.slots == 3, "Arena slot count changed");
    require(state.ready <= state.slots, "ready pages exceeded fixed slots");
    require(state.loading == 0, "cycle leaked a loading slot");
    require(state.pinned == 0, "cycle leaked a pin");
  }
  forbid_allocations.store(false, std::memory_order_relaxed);
  const auto state = arena.snapshot();
  require(state.faults > 9'000, "test did not exercise enough Expert Faults");
  require(state.evictions > 9'000, "test did not exercise enough evictions");
}

}  // namespace

int main() {
  try {
    test_pins_prevent_eviction();
    test_full_pinned_arena_fails_closed();
    test_prefetch_never_evicts_ready_state();
    test_stale_ticket_and_lease_are_rejected();
    test_fault_transaction_aborts_unpublished_io();
    test_loading_reservation_pins_after_publication();
    test_loading_reservation_can_be_cancelled();
    test_ten_thousand_bounded_cycles();
    std::cout << "mirage_arena_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_arena_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

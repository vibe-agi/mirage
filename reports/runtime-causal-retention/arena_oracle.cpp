#include "mirage/arena.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using Pages = std::vector<std::size_t>;

void require(bool value, const char* message) {
  if (!value) {
    throw std::runtime_error(message);
  }
}

void print_pages(const Pages& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) std::cout << ',';
    std::cout << values[index];
  }
  std::cout << ']';
}

Pages ready_pages(const mirage::ExpertArena& arena, std::size_t page_count) {
  Pages result;
  for (std::size_t page = 0; page < page_count; ++page) {
    if (arena.ready(page)) result.push_back(page);
  }
  return result;
}

void run_case(std::size_t identity, std::size_t page_count,
              std::size_t slot_count, const std::vector<Pages>& demands) {
  constexpr std::size_t block_bytes = 4096;
  mirage::ExpertArena arena(page_count, slot_count, block_bytes);
  bool rejected = false;
  for (std::size_t step = 0; step < demands.size(); ++step) {
    require(!rejected, "a rejected Demand must terminate its test case");
    auto demand = demands[step];
    std::sort(demand.begin(), demand.end());
    require(!demand.empty(), "empty Demand is not part of this native oracle");
    require(std::adjacent_find(demand.begin(), demand.end()) == demand.end(),
            "duplicate Demand page");
    require(demand.back() < page_count, "unknown Demand page");
    const auto publications_before = arena.snapshot().publications;
    Pages hits;
    Pages misses;
    Pages evicted;
    std::vector<mirage::LeaseToken> leases;
    std::vector<mirage::FaultTicket> tickets;

    // Native PackageRuntime ordering: pin/touch ALL sorted Ready hits first.
    for (const auto page : demand) {
      const auto state = arena.page_snapshot(page).state;
      require(state != mirage::PageState::loading,
              "Loading is excluded from this synchronous oracle");
      if (state == mirage::PageState::ready) {
        hits.push_back(page);
        leases.push_back(arena.acquire_ready(page));
      } else {
        misses.push_back(page);
      }
    }

    // Reserve ALL absent pages before any publication. Actual ExpertArena
    // chooses victims; no replacement policy is reproduced in this harness.
    try {
      for (const auto page : misses) {
        const auto ticket = arena.begin_fault(page, true);
        require(ticket.has_value(), "demand fault unexpectedly refused");
        tickets.push_back(*ticket);
        if (ticket->evicted_page.has_value()) {
          evicted.push_back(*ticket->evicted_page);
        }
      }
    } catch (const std::runtime_error&) {
      if (demand.size() <= slot_count) throw;
      for (const auto& ticket : tickets) arena.abort_fault(ticket);
      for (const auto& lease : leases) arena.release(lease);
      const auto after = arena.snapshot();
      require(after.loading == 0 && after.pinned == 0,
              "oversized Demand cleanup leaked metadata state");
      require(after.publications == publications_before,
              "oversized Demand published before complete reservation");
      std::cout << "{\"case\":" << identity << ",\"event\":" << step
                << ",\"rejected\":true,\"publication_attempted\":false}\n";
      rejected = true;
      continue;
    }
    require(demand.size() <= slot_count,
            "native Arena admitted an oversized complete Demand");

    // Metadata-only successful materialization assumption: no I/O is invoked.
    // Keep publication/acquire interleaved exactly as PackageRuntime does.
    for (const auto& ticket : tickets) {
      arena.publish_ready(ticket);
      leases.push_back(arena.acquire_ready(ticket.page));
    }
    for (const auto& lease : leases) arena.release(lease);
    const auto state = arena.snapshot();
    require(state.loading == 0 && state.pinned == 0,
            "completed synchronous Demand leaked a Loading slot or pin");
    require(state.ready <= state.slots, "native capacity invariant failed");

    std::cout << "{\"case\":" << identity << ",\"event\":" << step
              << ",\"rejected\":false,\"hits\":";
    print_pages(hits);
    std::cout << ",\"misses\":";
    print_pages(misses);
    std::cout << ",\"evicted\":";
    print_pages(evicted);
    std::cout << ",\"resident\":";
    print_pages(ready_pages(arena, page_count));
    std::cout << ",\"faults\":" << state.faults
              << ",\"publications\":" << state.publications
              << ",\"evictions\":" << state.evictions << "}\n";
  }
  std::cout << "{\"case\":" << identity << ",\"final\":true,\"rejected\":"
            << (rejected ? "true" : "false") << ",\"resident\":";
  print_pages(ready_pages(arena, page_count));
  std::cout << "}\n";
}

}  // namespace

int main() {
  try {
    std::size_t cases = 0;
    require(static_cast<bool>(std::cin >> cases), "missing case count");
    for (std::size_t identity = 0; identity < cases; ++identity) {
      std::size_t page_count = 0;
      std::size_t slot_count = 0;
      std::size_t event_count = 0;
      require(static_cast<bool>(std::cin >> page_count >> slot_count >> event_count),
              "invalid case header");
      std::vector<Pages> demands(event_count);
      for (auto& demand : demands) {
        std::size_t count = 0;
        require(static_cast<bool>(std::cin >> count), "invalid Demand count");
        demand.resize(count);
        for (auto& page : demand) {
          require(static_cast<bool>(std::cin >> page), "invalid Demand page");
        }
      }
      run_case(identity, page_count, slot_count, demands);
    }
    std::cin >> std::ws;
    require(std::cin.eof(), "trailing oracle input");
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "arena oracle failure: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

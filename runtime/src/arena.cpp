#include "mirage/arena.hpp"

#include <stdexcept>

namespace mirage {

ExpertArena::ExpertArena(const std::size_t page_count,
                         const std::size_t cache_slots,
                         const std::size_t slot_bytes,
                         const std::size_t ring_slots)
    : cache_slots_(cache_slots), ring_slots_(ring_slots), slot_bytes_(slot_bytes) {
  if (page_count == 0 || cache_slots == 0 || slot_bytes == 0 ||
      ring_slots > std::numeric_limits<std::size_t>::max() - cache_slots) {
    throw std::invalid_argument("Arena dimensions must be positive");
  }
  pages_.resize(page_count);
  slots_.resize(cache_slots + ring_slots);
  free_cache_.reserve(slots_.size());
  free_ring_.reserve(slots_.size());
  // Pop order is ascending slot index, which keeps first placements readable.
  for (std::size_t index = cache_slots; index-- != 0;) {
    slots_[index].region = SlotRegion::cache;
    free_cache_.push_back(index);
  }
  for (std::size_t index = slots_.size(); index-- != cache_slots;) {
    slots_[index].region = SlotRegion::ring;
    free_ring_.push_back(index);
  }
}

void ExpertArena::require_page(const std::size_t page) const {
  if (page >= pages_.size()) {
    throw std::out_of_range("Expert page is outside the Page Table");
  }
}

PageSnapshot ExpertArena::page(const std::size_t page) const {
  require_page(page);
  const auto& entry = pages_[page];
  return PageSnapshot{entry.state, entry.slot, entry.generation};
}

bool ExpertArena::ready(const std::size_t page) const {
  require_page(page);
  return pages_[page].state == PageState::ready;
}

SlotRegion ExpertArena::region(const std::size_t slot) const {
  if (slot >= slots_.size()) {
    throw std::out_of_range("Arena slot is outside the Arena");
  }
  return slots_[slot].region;
}

void ExpertArena::link_front(List& list, const std::size_t slot) noexcept {
  auto& entry = slots_[slot];
  entry.prev = no_slot;
  entry.next = list.head;
  if (list.head != no_slot) slots_[list.head].prev = slot;
  list.head = slot;
  if (list.tail == no_slot) list.tail = slot;
  entry.linked = true;
}

void ExpertArena::link_back(List& list, const std::size_t slot) noexcept {
  auto& entry = slots_[slot];
  entry.next = no_slot;
  entry.prev = list.tail;
  if (list.tail != no_slot) slots_[list.tail].next = slot;
  list.tail = slot;
  if (list.head == no_slot) list.head = slot;
  entry.linked = true;
}

void ExpertArena::unlink(List& list, const std::size_t slot) noexcept {
  auto& entry = slots_[slot];
  if (!entry.linked) return;
  if (entry.prev != no_slot) {
    slots_[entry.prev].next = entry.next;
  } else {
    list.head = entry.next;
  }
  if (entry.next != no_slot) {
    slots_[entry.next].prev = entry.prev;
  } else {
    list.tail = entry.prev;
  }
  entry.prev = entry.next = no_slot;
  entry.linked = false;
}

bool ExpertArena::recyclable(const Slot& slot, const bool steal) const noexcept {
  return slot.state == SlotState::ready && slot.pins == 0 &&
         (steal || !slot.prefetched);
}

void ExpertArena::release_slot(const std::size_t index) noexcept {
  auto& slot = slots_[index];
  if (slot.region == SlotRegion::ring) {
    unlink(ring_, index);
    free_ring_.push_back(index);
  } else {
    unlink(lru_, index);
    free_cache_.push_back(index);
  }
  slot.state = SlotState::free;
  slot.page = no_slot;
  slot.prefetched = false;
}

std::optional<std::size_t> ExpertArena::take_cache_slot(
    const bool evict, std::optional<std::size_t>& evicted) {
  if (!free_cache_.empty()) {
    const auto index = free_cache_.back();
    free_cache_.pop_back();
    return index;
  }
  if (!evict) return std::nullopt;
  auto chosen = no_slot;
  if (scores_ != nullptr) {
    // Decayed LFU: the lowest-scored unpinned ready cache page, by a
    // sequential pass over the slots (the list walk costs ~5x more; ties go
    // to the lower slot index, as V10's replay broke them by key).
    for (std::size_t index = 0; index < slots_.size(); ++index) {
      const auto& slot = slots_[index];
      if (slot.region != SlotRegion::cache || slot.state != SlotState::ready || slot.pins != 0) continue;
      if (chosen == no_slot || scores_[slot.page] < scores_[slots_[chosen].page]) chosen = index;
    }
    if (chosen != no_slot && (pages_[slots_[chosen].page].slot != chosen ||
                              pages_[slots_[chosen].page].generation != slots_[chosen].generation)) {
      throw std::logic_error("Arena/Page Table state diverged during eviction");
    }
  }
  // Victim: the least recently used unpinned page.
  for (auto index = lru_.tail; scores_ == nullptr && index != no_slot; index = slots_[index].prev) {
    const auto& slot = slots_[index];
    if (slot.pins != 0) continue;
    if (slot.state != SlotState::ready || pages_[slot.page].slot != index ||
        pages_[slot.page].generation != slot.generation) {
      throw std::logic_error("Arena/Page Table state diverged during eviction");
    }
    chosen = index;
    break;
  }
  if (chosen != no_slot) {
    const auto index = chosen;
    auto& slot = slots_[index];
    unlink(lru_, index);
    evicted = slot.page;
    pages_[slot.page] = Page{};
    slot.state = SlotState::free;
    slot.page = no_slot;
    ++evictions_;
    return index;
  }
  return std::nullopt;
}

std::optional<std::size_t> ExpertArena::take_ring_slot(
    const bool steal, std::optional<std::size_t>& evicted) {
  if (!free_ring_.empty()) {
    const auto index = free_ring_.back();
    free_ring_.pop_back();
    return index;
  }
  auto chosen = no_slot;
  for (auto index = ring_.head; index != no_slot; index = slots_[index].next) {
    if (recyclable(slots_[index], false)) {
      chosen = index;
      break;
    }
  }
  if (chosen == no_slot && steal) {
    for (auto index = ring_.head; index != no_slot; index = slots_[index].next) {
      if (recyclable(slots_[index], true)) {
        chosen = index;
        ++steals_;
        break;
      }
    }
  }
  if (chosen == no_slot) return std::nullopt;
  auto& slot = slots_[chosen];
  if (pages_[slot.page].slot != chosen ||
      pages_[slot.page].generation != slot.generation) {
    throw std::logic_error("Arena/Page Table state diverged during ring reuse");
  }
  unlink(ring_, chosen);
  evicted = slot.page;
  pages_[slot.page] = Page{};
  slot.state = SlotState::free;
  slot.page = no_slot;
  ++recycles_;
  return chosen;
}

void ExpertArena::mark_queued(const std::size_t page) {
  require_page(page);
  if (pages_[page].state != PageState::absent) {
    throw std::logic_error("only an absent Expert page can be queued");
  }
  pages_[page].state = PageState::queued;
  ++queued_;
}

void ExpertArena::unmark_queued(const std::size_t page) {
  require_page(page);
  if (pages_[page].state != PageState::queued) {
    throw std::logic_error("Expert page is not queued");
  }
  pages_[page] = Page{};
  --queued_;
}

std::optional<FaultTicket> ExpertArena::begin_fault(const std::size_t page,
                                                    const SlotRegion region,
                                                    const FaultPolicy policy) {
  require_page(page);
  auto& entry = pages_[page];
  if (entry.state != PageState::absent && entry.state != PageState::queued) {
    throw std::logic_error("Expert Fault began for a resident page");
  }
  std::optional<std::size_t> evicted;
  const auto chosen = region == SlotRegion::cache
                          ? take_cache_slot(policy.evict, evicted)
                          : take_ring_slot(policy.steal, evicted);
  if (!chosen.has_value()) return std::nullopt;
  auto& slot = slots_[*chosen];
  if (++slot.generation == 0) ++slot.generation;
  slot.state = SlotState::loading;
  slot.page = page;
  slot.pins = 1;
  slot.prefetched = false;
  if (slot.region == SlotRegion::ring) link_back(ring_, *chosen);
  if (entry.state == PageState::queued) --queued_;
  entry = Page{PageState::loading, *chosen, slot.generation};
  ++faults_;
  return FaultTicket{page, *chosen, slot.generation, evicted};
}

void ExpertArena::require_ticket(const FaultTicket& ticket) const {
  require_page(ticket.page);
  if (ticket.slot >= slots_.size()) {
    throw std::out_of_range("Fault ticket slot is outside the Arena");
  }
  const auto& page = pages_[ticket.page];
  const auto& slot = slots_[ticket.slot];
  if (page.state != PageState::loading || slot.state != SlotState::loading ||
      page.slot != ticket.slot || slot.page != ticket.page ||
      page.generation != ticket.generation ||
      slot.generation != ticket.generation || slot.pins == 0) {
    throw std::logic_error("Fault ticket is stale or does not own the slot");
  }
}

void ExpertArena::complete_fault(const FaultTicket& ticket, const bool cold_end,
                                 const bool prefetched) {
  require_ticket(ticket);
  pages_[ticket.page].state = PageState::ready;
  auto& slot = slots_[ticket.slot];
  slot.state = SlotState::ready;
  --slot.pins;
  if (slot.region == SlotRegion::cache) {
    if (cold_end) {
      link_back(lru_, ticket.slot);
    } else {
      link_front(lru_, ticket.slot);
    }
  } else {
    // A prefetch may protect a page while it is still loading for another
    // reader; keep that protection.
    slot.prefetched = slot.prefetched || prefetched;
  }
  ++publications_;
}

bool ExpertArena::fail_fault(const FaultTicket& ticket) {
  require_ticket(ticket);
  pages_[ticket.page] = Page{};
  auto& slot = slots_[ticket.slot];
  slot.state = SlotState::failed;
  slot.page = no_slot;
  --slot.pins;
  ++aborts_;
  if (slot.pins != 0) return false;
  release_slot(ticket.slot);
  return true;
}

LeaseToken ExpertArena::pin(const std::size_t page, const bool touch,
                            const bool claim) {
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::ready && entry.state != PageState::loading) {
    throw std::logic_error("Expert page is not resident");
  }
  auto& slot = slots_[entry.slot];
  if (slot.page != page || slot.generation != entry.generation ||
      (entry.state == PageState::ready) != (slot.state == SlotState::ready)) {
    throw std::logic_error("Page Table entry does not match its Arena slot");
  }
  ++slot.pins;
  if (entry.state == PageState::ready && touch &&
      slot.region == SlotRegion::cache && lru_.head != entry.slot) {
    unlink(lru_, entry.slot);
    link_front(lru_, entry.slot);
  }
  if (claim) slot.prefetched = false;
  return LeaseToken{page, entry.slot, entry.generation};
}

bool ExpertArena::unpin(const LeaseToken& token) {
  if (token.slot >= slots_.size()) {
    throw std::out_of_range("Lease slot is outside the Arena");
  }
  auto& slot = slots_[token.slot];
  const bool resident = (slot.state == SlotState::ready ||
                         slot.state == SlotState::loading) &&
                        slot.page == token.page;
  if (slot.generation != token.generation || slot.pins == 0 ||
      (!resident && slot.state != SlotState::failed)) {
    throw std::logic_error("Expert Lease is stale or already released");
  }
  --slot.pins;
  if (slot.pins != 0) return false;
  if (slot.state == SlotState::failed) {
    release_slot(token.slot);
    return true;
  }
  return slot.region == SlotRegion::ring && recyclable(slot, false);
}

void ExpertArena::touch(const std::size_t page) {
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::ready) {
    throw std::logic_error("only a ready Expert page can be touched");
  }
  if (slots_[entry.slot].region == SlotRegion::cache && lru_.head != entry.slot) {
    unlink(lru_, entry.slot);
    link_front(lru_, entry.slot);
  }
}

std::optional<Promotion> ExpertArena::promote(const std::size_t page) {
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::ready ||
      slots_[entry.slot].region != SlotRegion::ring) {
    throw std::logic_error("only a ready ring page can be promoted");
  }
  const auto ring_index = entry.slot;
  std::optional<std::size_t> evicted;
  const auto cache_index = take_cache_slot(true, evicted);
  if (!cache_index.has_value()) return std::nullopt;
  auto& moved = slots_[ring_index];
  unlink(ring_, ring_index);
  moved.region = SlotRegion::cache;
  moved.prefetched = false;
  link_front(lru_, ring_index);
  auto& freed = slots_[*cache_index];
  freed.region = SlotRegion::ring;
  freed.state = SlotState::free;
  freed.page = no_slot;
  freed.prefetched = false;
  free_ring_.push_back(*cache_index);
  ++promotions_;
  return Promotion{evicted};
}

void ExpertArena::protect(const std::size_t page) {
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::ready && entry.state != PageState::loading) {
    throw std::logic_error("only a resident Expert page can be protected");
  }
  auto& slot = slots_[entry.slot];
  if (slot.region == SlotRegion::ring) slot.prefetched = true;
}

bool ExpertArena::unprotect(const std::size_t page) {
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::ready && entry.state != PageState::loading) {
    return false;
  }
  auto& slot = slots_[entry.slot];
  if (slot.region != SlotRegion::ring || !slot.prefetched) return false;
  slot.prefetched = false;
  return recyclable(slot, false);
}

bool ExpertArena::is_protected(const std::size_t page) const {
  require_page(page);
  const auto& entry = pages_[page];
  return (entry.state == PageState::ready || entry.state == PageState::loading) &&
         slots_[entry.slot].prefetched;
}

bool ExpertArena::cache_can_progress() const noexcept {
  if (!free_cache_.empty()) return true;
  for (const auto& slot : slots_) {
    if (slot.region == SlotRegion::cache && slot.state == SlotState::loading) return true;
  }
  return false;
}

bool ExpertArena::stream_can_progress() const noexcept {
  if (!free_ring_.empty() || !free_cache_.empty()) return true;
  for (auto index = ring_.head; index != no_slot; index = slots_[index].next) {
    const auto& slot = slots_[index];
    if (slot.state == SlotState::loading || recyclable(slot, true)) return true;
  }
  return false;
}

ArenaSnapshot ExpertArena::snapshot() const noexcept {
  std::size_t loading = 0;
  std::size_t ready_count = 0;
  std::size_t pinned = 0;
  std::size_t ring_ready = 0;
  for (const auto& slot : slots_) {
    loading += slot.state == SlotState::loading ? 1 : 0;
    ready_count += slot.state == SlotState::ready ? 1 : 0;
    pinned += slot.pins > 0 ? 1 : 0;
    ring_ready += slot.state == SlotState::ready && slot.region == SlotRegion::ring;
  }
  return ArenaSnapshot{pages_.size(), slots_.size(), cache_slots_, ring_slots_,
                       slot_bytes_,   loading,       ready_count,  pinned,
                       queued_,       ring_ready,    faults_,      publications_,
                       aborts_,       evictions_,    recycles_,    steals_,
                       promotions_};
}

std::size_t ExpertArena::cache_order(const std::span<CachedPage> out) const noexcept {
  std::size_t count = 0;
  for (auto index = lru_.head; index != no_slot && count < out.size();
       index = slots_[index].next) {
    out[count++] = CachedPage{slots_[index].page, index, slots_[index].generation};
  }
  return count;
}

}  // namespace mirage

#include "mirage/arena.hpp"

#include <limits>
#include <stdexcept>

namespace mirage {

ExpertArena::ExpertArena(const std::size_t page_count,
                         const std::size_t slot_count,
                         const std::size_t slot_bytes)
    : pages_(page_count), slots_(slot_count), slot_bytes_(slot_bytes) {
  if (page_count == 0 || slot_count == 0 || slot_bytes == 0) {
    throw std::invalid_argument("Arena dimensions must be positive");
  }
}

void ExpertArena::require_page(const std::size_t page) const {
  if (page >= pages_.size()) {
    throw std::out_of_range("Expert page is outside the Page Table");
  }
}

void ExpertArena::touch(Slot& slot) { slot.last_use = ++clock_; }

bool ExpertArena::ready(const std::size_t page) const {
  std::lock_guard lock(mutex_);
  require_page(page);
  return pages_[page].state == PageState::ready;
}

PageSnapshot ExpertArena::page_snapshot(const std::size_t page) const {
  std::lock_guard lock(mutex_);
  require_page(page);
  const auto& entry = pages_[page];
  return PageSnapshot{entry.state, entry.slot, entry.generation};
}

std::optional<ExpertArena::SlotChoice> ExpertArena::choose_slot(
    const bool allow_eviction) {
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    if (slots_[index].state == PageState::absent) {
      return SlotChoice{index, std::nullopt};
    }
  }
  if (!allow_eviction) {
    return std::nullopt;
  }

  std::optional<std::size_t> victim;
  auto oldest = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    const auto& slot = slots_[index];
    if (slot.state == PageState::ready && slot.pins == 0 &&
        slot.last_use < oldest) {
      oldest = slot.last_use;
      victim = index;
    }
  }
  if (!victim.has_value()) {
    throw std::runtime_error("Arena has no evictable slot");
  }

  auto& slot = slots_[*victim];
  const auto evicted_page = slot.page;
  auto& old_page = pages_[slot.page];
  if (old_page.state != PageState::ready || old_page.slot != *victim ||
      old_page.generation != slot.generation) {
    throw std::logic_error("Arena/Page Table state diverged during eviction");
  }
  old_page = Page{};
  slot.state = PageState::absent;
  ++evictions_;
  return SlotChoice{*victim, evicted_page};
}

std::optional<FaultTicket> ExpertArena::begin_fault(
    const std::size_t page, const bool allow_eviction) {
  std::lock_guard lock(mutex_);
  require_page(page);
  if (pages_[page].state != PageState::absent) {
    throw std::logic_error("Expert Fault began for a non-absent page");
  }
  const auto selected = choose_slot(allow_eviction);
  if (!selected.has_value()) {
    return std::nullopt;
  }

  auto& slot = slots_[selected->slot];
  ++slot.generation;
  if (slot.generation == 0) {
    ++slot.generation;
  }
  slot.state = PageState::loading;
  slot.page = page;
  slot.pins = 0;
  touch(slot);
  pages_[page] =
      Page{PageState::loading, selected->slot, slot.generation};
  ++faults_;
  return FaultTicket{page, selected->slot, slot.generation,
                     selected->evicted_page};
}

void ExpertArena::require_ticket(const FaultTicket& ticket) const {
  require_page(ticket.page);
  if (ticket.slot >= slots_.size()) {
    throw std::out_of_range("Fault ticket slot is outside the Arena");
  }
  const auto& page = pages_[ticket.page];
  const auto& slot = slots_[ticket.slot];
  if (page.state != PageState::loading || slot.state != PageState::loading ||
      page.slot != ticket.slot || slot.page != ticket.page ||
      page.generation != ticket.generation ||
      slot.generation != ticket.generation) {
    throw std::logic_error("Fault ticket is stale or does not own the slot");
  }
}

void ExpertArena::publish_ready(const FaultTicket& ticket) {
  std::lock_guard lock(mutex_);
  require_ticket(ticket);
  pages_[ticket.page].state = PageState::ready;
  auto& slot = slots_[ticket.slot];
  slot.state = PageState::ready;
  touch(slot);
  ++publications_;
}

void ExpertArena::abort_fault(const FaultTicket& ticket) {
  std::lock_guard lock(mutex_);
  require_ticket(ticket);
  pages_[ticket.page] = Page{};
  slots_[ticket.slot].state = PageState::absent;
  slots_[ticket.slot].pins = 0;
  ++aborts_;
}

LeaseToken ExpertArena::acquire_ready(const std::size_t page) {
  std::lock_guard lock(mutex_);
  require_page(page);
  auto& entry = pages_[page];
  if (entry.state != PageState::ready) {
    throw std::runtime_error("Expert page is not ready");
  }
  auto& slot = slots_[entry.slot];
  if (slot.state != PageState::ready || slot.page != page ||
      slot.generation != entry.generation) {
    throw std::logic_error("Ready Page Table entry does not match its Arena slot");
  }
  ++slot.pins;
  touch(slot);
  return LeaseToken{page, entry.slot, entry.generation};
}

LoadingReservation ExpertArena::reserve_loading(const std::size_t page) {
  std::lock_guard lock(mutex_);
  require_page(page);
  const auto& entry = pages_[page];
  if (entry.state != PageState::loading) {
    throw std::logic_error("Expert page is not loading");
  }
  auto& slot = slots_[entry.slot];
  if (slot.state != PageState::loading || slot.page != page ||
      slot.generation != entry.generation) {
    throw std::logic_error("Loading Page Table entry differs from Arena slot");
  }
  ++slot.pins;
  return LoadingReservation{page, entry.slot, entry.generation};
}

LeaseToken ExpertArena::claim_ready(
    const LoadingReservation& reservation) {
  std::lock_guard lock(mutex_);
  require_page(reservation.page);
  if (reservation.slot >= slots_.size()) {
    throw std::out_of_range("Loading reservation slot is outside the Arena");
  }
  const auto& page = pages_[reservation.page];
  auto& slot = slots_[reservation.slot];
  if (page.state != PageState::ready || slot.state != PageState::ready ||
      page.slot != reservation.slot || slot.page != reservation.page ||
      page.generation != reservation.generation ||
      slot.generation != reservation.generation || slot.pins == 0) {
    throw std::logic_error("Loading reservation is stale or not ready");
  }
  touch(slot);
  return LeaseToken{reservation.page, reservation.slot,
                    reservation.generation};
}

bool ExpertArena::cancel_reservation(
    const LoadingReservation& reservation) noexcept {
  std::lock_guard lock(mutex_);
  if (reservation.page >= pages_.size() ||
      reservation.slot >= slots_.size()) {
    return false;
  }
  const auto& page = pages_[reservation.page];
  auto& slot = slots_[reservation.slot];
  if ((page.state != PageState::loading && page.state != PageState::ready) ||
      (slot.state != PageState::loading && slot.state != PageState::ready) ||
      page.slot != reservation.slot || slot.page != reservation.page ||
      page.generation != reservation.generation ||
      slot.generation != reservation.generation || slot.pins == 0) {
    return false;
  }
  --slot.pins;
  return true;
}

void ExpertArena::release(const LeaseToken& lease) {
  std::lock_guard lock(mutex_);
  require_page(lease.page);
  if (lease.slot >= slots_.size()) {
    throw std::out_of_range("Lease slot is outside the Arena");
  }
  const auto& page = pages_[lease.page];
  auto& slot = slots_[lease.slot];
  if (page.state != PageState::ready || slot.state != PageState::ready ||
      page.slot != lease.slot || slot.page != lease.page ||
      page.generation != lease.generation ||
      slot.generation != lease.generation || slot.pins == 0) {
    throw std::logic_error("Expert Lease is stale or already released");
  }
  --slot.pins;
}

ArenaSnapshot ExpertArena::snapshot() const {
  std::lock_guard lock(mutex_);
  std::size_t loading = 0;
  std::size_t ready_count = 0;
  std::size_t pinned = 0;
  for (const auto& slot : slots_) {
    loading += slot.state == PageState::loading ? 1 : 0;
    ready_count += slot.state == PageState::ready ? 1 : 0;
    pinned += slot.pins > 0 ? 1 : 0;
  }
  return ArenaSnapshot{pages_.size(),  slots_.size(), slot_bytes_, loading,
                       ready_count,    pinned,        faults_,   publications_,
                       aborts_,        evictions_};
}

FaultTransaction::FaultTransaction(ExpertArena& arena,
                                   const FaultTicket ticket) noexcept
    : arena_(&arena), ticket_(ticket) {}

FaultTransaction::~FaultTransaction() noexcept {
  if (!resolved_) {
    try {
      arena_->abort_fault(ticket_);
    } catch (...) {
      std::terminate();
    }
  }
}

void FaultTransaction::publish_ready() {
  if (resolved_) {
    throw std::logic_error("Fault transaction is already resolved");
  }
  arena_->publish_ready(ticket_);
  resolved_ = true;
}

void FaultTransaction::abort() {
  if (resolved_) {
    throw std::logic_error("Fault transaction is already resolved");
  }
  arena_->abort_fault(ticket_);
  resolved_ = true;
}

}  // namespace mirage

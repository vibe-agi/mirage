#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

namespace mirage {

enum class PageState : std::uint8_t { absent, loading, ready };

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

struct LoadingReservation {
  std::size_t page;
  std::size_t slot;
  std::uint64_t generation;
};

struct ArenaSnapshot {
  std::size_t pages;
  std::size_t slots;
  std::size_t slot_bytes;
  std::size_t loading;
  std::size_t ready;
  std::size_t pinned;
  std::uint64_t faults;
  std::uint64_t publications;
  std::uint64_t aborts;
  std::uint64_t evictions;
};

struct PageSnapshot {
  PageState state;
  std::size_t slot;
  std::uint64_t generation;
};

class ExpertArena {
 public:
  ExpertArena(std::size_t page_count, std::size_t slot_count,
              std::size_t slot_bytes);

  ExpertArena(const ExpertArena&) = delete;
  ExpertArena& operator=(const ExpertArena&) = delete;

  [[nodiscard]] bool ready(std::size_t page) const;
  [[nodiscard]] PageSnapshot page_snapshot(std::size_t page) const;
  [[nodiscard]] std::optional<FaultTicket> begin_fault(
      std::size_t page, bool allow_eviction);
  void publish_ready(const FaultTicket& ticket);
  void abort_fault(const FaultTicket& ticket);
  [[nodiscard]] LeaseToken acquire_ready(std::size_t page);
  [[nodiscard]] LoadingReservation reserve_loading(std::size_t page);
  [[nodiscard]] LeaseToken claim_ready(const LoadingReservation& reservation);
  [[nodiscard]] bool cancel_reservation(
      const LoadingReservation& reservation) noexcept;
  void release(const LeaseToken& lease);
  [[nodiscard]] ArenaSnapshot snapshot() const;

 private:
  struct Page {
    PageState state{PageState::absent};
    std::size_t slot{0};
    std::uint64_t generation{0};
  };

  struct Slot {
    PageState state{PageState::absent};
    std::size_t page{0};
    std::uint64_t generation{0};
    std::uint64_t last_use{0};
    std::size_t pins{0};
  };

  void require_page(std::size_t page) const;
  void require_ticket(const FaultTicket& ticket) const;
  struct SlotChoice {
    std::size_t slot;
    std::optional<std::size_t> evicted_page;
  };

  [[nodiscard]] std::optional<SlotChoice> choose_slot(bool allow_eviction);
  void touch(Slot& slot);

  mutable std::mutex mutex_;
  std::vector<Page> pages_;
  std::vector<Slot> slots_;
  std::size_t slot_bytes_;
  std::uint64_t clock_{0};
  std::uint64_t faults_{0};
  std::uint64_t publications_{0};
  std::uint64_t aborts_{0};
  std::uint64_t evictions_{0};
};

class FaultTransaction {
 public:
  FaultTransaction(ExpertArena& arena, FaultTicket ticket) noexcept;
  ~FaultTransaction() noexcept;

  FaultTransaction(const FaultTransaction&) = delete;
  FaultTransaction& operator=(const FaultTransaction&) = delete;
  FaultTransaction(FaultTransaction&&) = delete;
  FaultTransaction& operator=(FaultTransaction&&) = delete;

  [[nodiscard]] const FaultTicket& ticket() const noexcept { return ticket_; }
  void publish_ready();
  void abort();

 private:
  ExpertArena* arena_;
  FaultTicket ticket_;
  bool resolved_{false};
};

}  // namespace mirage

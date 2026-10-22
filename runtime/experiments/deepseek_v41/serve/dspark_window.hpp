#pragma once

// DSpark drafter window state, host side (plan docs/plans/deepseek-v41-dspark-drafter.md
// §2, M3a's Plan contract). The drafter keeps, per slot, three rings of W = 128 rows
// (`state.dspark.kv.{40,41,42}`, BF16 [W, 512]) and the slot map
// `state.dspark.slot_position` (int64 [W]): entry s holds q + 1 for the position q
// whose row occupies ring slot s = q mod W, 0 = empty. The Plan's `window.append`
// writes it; everything the Plan cannot express (truncate, validity for a draft at
// anchor P) is this header's pure arithmetic, shared by the serve and its tests.

#include <cstddef>
#include <cstdint>
#include <span>

namespace mirage::experiments::deepseek_v41::serve::dspark {

// The slot map entry of position q.
constexpr std::int64_t slot_entry(const std::uint64_t position) noexcept {
  return static_cast<std::int64_t>(position) + 1;
}

// The position a slot map entry stands for (entry != 0).
constexpr std::uint64_t entry_position(const std::int64_t entry) noexcept {
  return static_cast<std::uint64_t>(entry - 1);
}

// The ring slot of position q (W = slots.size()).
constexpr std::size_t ring_slot(const std::uint64_t position, const std::size_t window) noexcept {
  return static_cast<std::size_t>(position % window);
}

// What `window.append` leaves in the slot map after rows at positions
// P - E + 1 .. P (the reference for tests; the Plan's kernel does the same).
inline void append_slot_map(const std::span<std::int64_t> slots, const std::uint64_t anchor,
                            const std::size_t rows) noexcept {
  const auto window = slots.size();
  for (std::size_t row = 0; row < rows; ++row) {
    const std::uint64_t position = anchor + 1 + row - rows;
    slots[ring_slot(position, window)] = slot_entry(position);
  }
}

// `truncate(L)`: positions >= L leave the window (a session truncate or rollback
// below the committed position); entries below L stay. Returns the count removed.
inline std::size_t truncate_slot_map(const std::span<std::int64_t> slots,
                                     const std::uint64_t length) noexcept {
  std::size_t removed = 0;
  for (auto& entry : slots) {
    if (entry != 0 && entry_position(entry) >= length) {
      entry = 0;
      ++removed;
    }
  }
  return removed;
}

// Slot s is valid for a draft at anchor P iff it holds the one position q in
// (P - W, P] with q mod W == s (the official get_dspark_topk_idxs list; invalid
// slots enter it as -1).
inline bool slot_valid(const std::span<const std::int64_t> slots, const std::size_t slot,
                       const std::uint64_t anchor) noexcept {
  const auto window = slots.size();
  if (slot >= window || slots[slot] <= 0) return false;
  const auto position = entry_position(slots[slot]);
  return position <= anchor && anchor - position < window && ring_slot(position, window) == slot;
}

inline std::size_t valid_slot_count(const std::span<const std::int64_t> slots,
                                    const std::uint64_t anchor) noexcept {
  std::size_t count = 0;
  for (std::size_t slot = 0; slot < slots.size(); ++slot) count += slot_valid(slots, slot, anchor) ? 1 : 0;
  return count;
}

}  // namespace mirage::experiments::deepseek_v41::serve::dspark

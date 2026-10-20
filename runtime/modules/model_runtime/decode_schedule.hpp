#pragma once

// Placement for one decode rank, read from package facts. Callers pass shapes,
// ceilings, and arena sizes. Nothing here matches a model id or a kernel name.
// A new checkpoint with the same graph is a new package. A new subgraph is a
// new plan node and its kernel; it does not grow this file.

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mirage::model_runtime_candidate {

struct ExpertSlice {
  std::uint32_t start{};
  std::uint32_t count{};
};

// Rank `rank` of `world` owns a contiguous id range. Null when the expert
// count does not divide the world, or the rank is outside it.
[[nodiscard]] constexpr std::optional<ExpertSlice> expert_slice(
    std::uint32_t expert_count, std::uint32_t world, std::uint32_t rank) noexcept {
  if (world == 0 || rank >= world || expert_count == 0 || expert_count % world != 0)
    return std::nullopt;
  const auto count = expert_count / world;
  return ExpertSlice{rank * count, count};
}

// Every rank holds every expert. The routed all-reduce is then redundant.
[[nodiscard]] constexpr bool replicated_ownership(std::uint32_t expert_count,
                                                  std::uint32_t owned_start,
                                                  std::uint32_t owned_count) noexcept {
  return expert_count != 0 && owned_start == 0 && owned_count == expert_count;
}

struct ColumnHalves {
  std::uint64_t up{};    // shared intermediate / world
  std::uint64_t down{};  // hidden / world
};

// Column split of one shared expert. Null when either dimension does not
// divide the world (world < 2 included).
[[nodiscard]] constexpr std::optional<ColumnHalves> shared_column_halves(
    std::uint64_t hidden, std::uint64_t intermediate, std::uint32_t world) noexcept {
  if (world < 2 || hidden == 0 || intermediate == 0 || hidden % world != 0 ||
      intermediate % world != 0)
    return std::nullopt;
  return ColumnHalves{intermediate / world, hidden / world};
}

// Bytes reserved to place `resident_bytes` in device memory, including the
// alignment slack the loader asks for. Zero when there is no resident image.
[[nodiscard]] constexpr std::uint64_t resident_device_budget(
    std::uint64_t resident_bytes) noexcept {
  if (resident_bytes == 0) return 0;
  constexpr std::uint64_t slack = 2ULL << 20;
  constexpr std::uint64_t mib = 1ULL << 20;
  return (resident_bytes + slack + mib - 1) & ~(mib - 1);
}

// Copy the resident image when its budget fits in the activation ceiling.
// The expert arena is not part of `resident_bytes`; a paged arena stays paged.
[[nodiscard]] constexpr bool resident_fits_device(std::uint64_t resident_bytes,
                                                  std::uint64_t ceiling_bytes) noexcept {
  const auto budget = resident_device_budget(resident_bytes);
  return budget != 0 && ceiling_bytes >= budget;
}

// Lookahead prefetch is for a catalog that does not fit in the arena.
[[nodiscard]] constexpr bool paged_experts(std::uint64_t catalog_pages,
                                           std::uint64_t arena_slots) noexcept {
  return arena_slots != 0 && catalog_pages > arena_slots;
}

// Unset or empty keeps `derived`. "0" and "1" force the bit. Anything else
// is a bad override (nullopt); the caller rejects it.
[[nodiscard]] inline std::optional<bool> flag_override(const char* text,
                                                       bool derived) noexcept {
  if (text == nullptr || *text == '\0') return derived;
  if (text[1] != '\0') return std::nullopt;
  if (text[0] == '0') return false;
  if (text[0] == '1') return true;
  return std::nullopt;
}

}  // namespace mirage::model_runtime_candidate

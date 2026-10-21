// Tensor-parallel world size configuration (MIRAGE_V41_TP_WORLD).
// Default 2 (the two-host TP2 / colsplit2 layout). Even values only; the
// collectives and the control plane admit 2 and 4 (four-Spark TP4,
// docs/plans/deepseek-v41-tp4-dspark.md). Layouts check their own world.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::tp2_serving {

// The pair layout (colsplit2, vocab halves, EP2): the world of every model
// path that still has pair geometry. Not a substitute for reading
// MIRAGE_V41_TP_WORLD — use configured_tp_world() at call sites.
inline constexpr std::uint32_t kPairTpWorld = 2;

// Worlds the N-rank collectives (SpmdCollective, LoopbackCollective) and the
// star control plane (SessionStar) admit.
[[nodiscard]] constexpr bool admitted_tp_world(std::uint32_t world) noexcept {
  return world == 2 || world == 4;
}

[[nodiscard]] inline std::uint32_t configured_tp_world() {
  const char* text = std::getenv("MIRAGE_V41_TP_WORLD");
  if (text == nullptr || *text == '\0') return kPairTpWorld;
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || (end != nullptr && *end != '\0') || value < 2 || value > 64 ||
      (value % 2) != 0) {
    throw std::runtime_error(
        "MIRAGE_V41_TP_WORLD must be an even integer in [2, 64] (unset defaults to 2)");
  }
  return static_cast<std::uint32_t>(value);
}

// Call after configured_tp_world() when entering serve/cluster/loopback.
inline void require_admitted_tp_world(std::uint32_t world) {
  if (admitted_tp_world(world)) return;
  throw std::runtime_error("MIRAGE_V41_TP_WORLD=" + std::to_string(world) +
                           " is not admitted: the collectives and control plane run 2 or 4 ranks");
}

[[nodiscard]] inline std::uint32_t configured_tp_rank(std::uint32_t world) {
  const char* text = std::getenv("MIRAGE_V41_TP_RANK");
  if (text == nullptr || *text == '\0') {
    throw std::runtime_error("MIRAGE_V41_TP_RANK is required (0 .. world-1)");
  }
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || (end != nullptr && *end != '\0') || value >= world) {
    throw std::runtime_error("MIRAGE_V41_TP_RANK must be an integer in [0, " +
                             std::to_string(world) + ")");
  }
  return static_cast<std::uint32_t>(value);
}

}  // namespace mirage::tp2_serving

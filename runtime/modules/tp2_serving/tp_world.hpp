// Tensor-parallel world size configuration (MIRAGE_V41_TP_WORLD).
// Default 2 (today's TP2 / colsplit2). Even values only; N>2 needs multi-Spark R1/R2.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace mirage::tp2_serving {

// Layouts admitted today (colsplit2 / pair NCCL bootstrap). Not a substitute for
// reading MIRAGE_V41_TP_WORLD — use configured_tp_world() at call sites.
inline constexpr std::uint32_t kAdmittedTpWorld = 2;

[[nodiscard]] inline std::uint32_t configured_tp_world() {
  const char* text = std::getenv("MIRAGE_V41_TP_WORLD");
  if (text == nullptr || *text == '\0') return kAdmittedTpWorld;
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || (end != nullptr && *end != '\0') || value < 2 || value > 64 ||
      (value % 2) != 0) {
    throw std::runtime_error(
        "MIRAGE_V41_TP_WORLD must be an even integer in [2, 64] (unset defaults to 2)");
  }
  return static_cast<std::uint32_t>(value);
}

// Pair path only until R1 (NCCL ring) + R2 (column-split-N). Call after
// configured_tp_world() when entering serve/cluster/loopback.
inline void require_admitted_tp_world(std::uint32_t world) {
  if (world == kAdmittedTpWorld) return;
  throw std::runtime_error(
      "MIRAGE_V41_TP_WORLD=" + std::to_string(world) +
      " needs multi-Spark R1/R2 (NCCL ring + layout); admitted now: " +
      std::to_string(kAdmittedTpWorld));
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

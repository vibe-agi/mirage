#pragma once

#include "sampling_params.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mirage::model_service {
inline constexpr std::size_t max_joint_rows = 8;
struct JointStateSnapshot final {
  std::uint64_t generation{}, position{}, max_positions{};
  bool healthy{};
};
struct JointDecodeRow final {
  std::size_t slot{};
  std::uint64_t generation{}, position{};
  std::int64_t token{};
  SamplingParams sampling{};
};
struct JointDecodeDraw final {
  std::size_t slot{};
  std::uint64_t generation{}, position{};
  std::int64_t token{};
};
struct JointDecodeResult final {
  std::array<JointDecodeDraw, max_joint_rows> rows{};
  std::size_t count{};
};
struct JointCursorAuthority final {
  std::uint64_t revision{}, generation{}, position{}, digest{};
  friend bool operator==(const JointCursorAuthority&, const JointCursorAuthority&) = default;
};
struct JointCursorRef final {
  std::uint64_t cursor{};
  JointCursorAuthority expected{};
};
class JointExecutor {
 public:
  virtual ~JointExecutor() = default;
  [[nodiscard]] virtual std::size_t max_rows() const noexcept = 0;
  virtual void validate(std::span<const JointDecodeRow> rows) = 0;
  virtual JointDecodeResult run(std::span<const JointDecodeRow> rows) = 0;
  virtual void poison() noexcept = 0;
};
}  // namespace mirage::model_service

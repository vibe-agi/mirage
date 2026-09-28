#pragma once

#include "owner_executor.hpp"

#include <vector>

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Private experiment input: known future routes, not an online predictor or
// permission to skip the real Router. All allocation/parsing is startup-only.
struct OracleStep {
  std::uint32_t layer{};
  std::array<Route, 8> routes{};
  std::size_t count{};
  bool request_end{};
};

class OracleTrace final {
 public:
  OracleTrace(const std::filesystem::path&, std::uint32_t owner_index,
              std::uint32_t owner_count);
  // Exact original order, including route ordinals. Does not advance cursor.
  [[nodiscard]] const OracleStep& expect(
      std::size_t cursor, std::uint32_t layer, std::span<const Route>) const;
  // A valid current cursor is required. Never cross a request/reset boundary.
  [[nodiscard]] const OracleStep* next(std::size_t cursor) const;
  [[nodiscard]] std::size_t size() const noexcept { return steps_.size(); }

 private:
  std::vector<OracleStep> steps_;
};

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

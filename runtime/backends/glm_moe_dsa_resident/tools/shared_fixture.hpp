#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace mirage::backends::glm_moe_dsa_resident::acceptance {

struct Fixture final {
  std::string receipt_sha256;
  nlohmann::json receipt;
  std::map<std::string, std::vector<std::byte>> artifacts;
};

// Accepts the existing Bridge fixture, not a second model schema. The external
// receipt digest anchors every consumed byte. No route IDs enter this tool.
[[nodiscard]] Fixture load_fixture(const std::filesystem::path& root,
                                   const std::string& expected_receipt_sha256);
// Router expectations are acceptance data only, never injected demand. Load
// only its input, final operands and three independently captured outputs.
[[nodiscard]] Fixture load_router_fixture(
    const std::filesystem::path& root,
    const std::string& expected_receipt_sha256);
[[nodiscard]] nlohmann::json compare_bf16(std::span<const std::byte> actual,
                                        std::span<const std::byte> expected);

}  // namespace mirage::backends::glm_moe_dsa_resident::acceptance

#pragma once

#include "owner_executor.hpp"
#include "transport.hpp"

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Private M=1 GLM FP8 operand protocol. Tensor bytes are opaque, little-endian
// BF16; scalar metadata is big-endian. These are not Generic Runtime constants.
inline constexpr std::size_t hidden_bytes = 12'288;
inline constexpr std::size_t maximum_routes = 8;
inline constexpr std::size_t metric_bytes = 5 * sizeof(std::uint64_t);
inline constexpr std::size_t maximum_payload =
    maximum_routes * (8 + hidden_bytes) + metric_bytes;
inline constexpr expert_transport::FrameLimits wire_limits{maximum_payload, 8, 1};

struct RequestView {
  std::array<Route, maximum_routes> routes{};
  std::size_t count{};
  std::span<const std::byte> hidden;
};
struct ResultView {
  OwnerMetrics metrics{};
  std::span<const std::byte> outputs;
};

// All codecs return zero/false on failure, allocate nothing, and validate
// exact sizes/unique ordinals/Expert IDs before exposing a decoded view.
// Output view is unchanged on failure. Callers must authenticate the frame
// before decoding; an unsuccessful frame/codec quarantines the connection.
// Request body: count x (ordinal:u32, expert_id:u32), then one hidden vector.
[[nodiscard]] std::size_t encode_request(
    std::span<const Route> routes, std::span<const std::byte> hidden,
    std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_request(
    std::span<const std::byte> body, std::uint32_t count,
    std::uint32_t owner_index, std::uint32_t owner_count,
    RequestView& result) noexcept;

// Result body: five OwnerMetrics u64 fields in declaration order; the exact
// request Route list; one unweighted BF16 vector for each local-list entry.
[[nodiscard]] std::size_t encode_result(
    std::span<const Route> routes, const OwnerMetrics& metrics,
    std::span<const std::byte> outputs, std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_result(
    std::span<const std::byte> body, std::span<const Route> expected_routes,
    ResultView& result) noexcept;

// Expected response is request identity with kind changed, status=success.
// This checks authenticated transport status, not merely the parsed header.
[[nodiscard]] bool response_matches(
    const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response,
    expert_transport::MessageKind kind) noexcept;

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

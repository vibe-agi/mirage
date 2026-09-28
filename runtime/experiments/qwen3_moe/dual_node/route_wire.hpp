#pragma once
#include "transport.hpp"
#include <span>

namespace mirage::experiments::qwen3_moe::dual_node {
// Private Qwen operand codec. Reuses the native authenticated frame protocol;
// no model dimensions or dtype dispatch enter Generic ModelRuntime/transport.
inline constexpr std::size_t hidden_bytes = 4096, maximum_tokens = 1024;
inline constexpr std::size_t routes_per_token = 8;
inline constexpr std::size_t maximum_routes = maximum_tokens * routes_per_token;
inline constexpr std::size_t metric_bytes = 5 * sizeof(std::uint64_t);
inline constexpr std::uint64_t expert_block_bytes = 4'759'552;
inline constexpr std::size_t maximum_payload = metric_bytes + maximum_routes * (8 + hidden_bytes);
inline constexpr expert_transport::FrameLimits wire_limits{maximum_payload, maximum_routes, maximum_tokens};
struct Route {
  std::uint32_t ordinal{}, expert_id{}; // original token-major ordinal: token*8+k
  friend bool operator==(const Route&, const Route&) = default;
};
struct OwnerMetrics {
  std::uint64_t filesystem_reads{}, filesystem_bytes{}, hit_experts{};
  std::uint64_t acquire_ns{}, compute_readback_ns{};
};
struct RequestView {
  std::span<const Route> routes;
  std::span<const std::byte> hidden;
};
struct ResultView {
  OwnerMetrics metrics;
  std::span<const std::byte> outputs; // unweighted BF16 rows in request order
};
// Strictly ascending ordinals, no duplicate Expert within a token; an Expert
// may repeat across tokens. Counts and metrics refer to unique Expert Keys
// in this one layer, never to the number of token-route pairs.
[[nodiscard]] std::size_t unique_experts(std::span<const Route>, std::uint32_t tokens) noexcept;
[[nodiscard]] std::size_t encode_request(std::span<const Route>, std::uint32_t tokens,
    std::span<const std::byte> hidden, std::span<std::byte> destination) noexcept;
// Caller preallocates Route storage. Storage and result remain unchanged on
// rejection. Body must already be authenticated; any failure quarantines its
// connection, rather than retrying a partially processed frame.
[[nodiscard]] bool decode_request(std::span<const std::byte> body, std::uint32_t tokens,
    std::uint32_t count, std::uint32_t owner, std::uint32_t owners,
    std::span<Route> storage, RequestView&) noexcept;
[[nodiscard]] std::size_t encode_result(std::span<const Route>, std::uint32_t tokens,
    const OwnerMetrics&, std::span<const std::byte> outputs, std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_result(std::span<const std::byte>, std::uint32_t tokens,
    std::span<const Route> expected, ResultView&) noexcept;
[[nodiscard]] bool response_matches(const expert_transport::FrameHeader&,
    const expert_transport::ReceivedFrame&, expert_transport::MessageKind) noexcept;
} // namespace mirage::experiments::qwen3_moe::dual_node

#pragma once

#include "transport.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace mirage::experiments::deepseek_v41::dual_node {

inline constexpr std::size_t hidden_bytes = 5'120 * sizeof(std::uint16_t);
inline constexpr std::size_t partial_bytes = 5'120 * sizeof(float);
inline constexpr std::size_t maximum_tokens = 16;
inline constexpr std::size_t routes_per_token = 6;
inline constexpr std::size_t maximum_routes = maximum_tokens * routes_per_token;
inline constexpr std::size_t metric_bytes = 5 * sizeof(std::uint64_t);
inline constexpr std::uint64_t expert_block_bytes = 18'800'640;
inline constexpr std::size_t maximum_payload =
    metric_bytes + maximum_routes * (2 * sizeof(std::uint32_t)) +
    maximum_tokens * partial_bytes;
inline constexpr expert_transport::FrameLimits wire_limits{
    maximum_payload, maximum_routes, maximum_tokens};

struct Route {
  std::uint32_t ordinal{};
  std::uint32_t expert_id{};
  std::uint32_t weight_bits{};

  friend bool operator==(const Route&, const Route&) = default;
};

struct OwnerMetrics {
  std::uint64_t filesystem_reads{};
  std::uint64_t filesystem_bytes{};
  std::uint64_t hit_experts{};
  std::uint64_t acquire_ns{};
  std::uint64_t compute_readback_ns{};

  friend bool operator==(const OwnerMetrics&, const OwnerMetrics&) = default;
};

struct RequestView {
  std::span<const Route> routes;
  std::span<const std::byte> hidden;
};

struct ResultView {
  OwnerMetrics metrics;
  std::span<const std::byte> partial;
};

// Request body: Route records as three u32 big-endian fields, followed by raw
// little-endian BF16 hidden rows. Empty route lists are valid no-work requests.
[[nodiscard]] std::size_t encode_request(
    std::span<const Route> routes, std::uint32_t tokens,
    std::span<const std::byte> hidden,
    std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_request(
    std::span<const std::byte> body, std::uint32_t tokens,
    std::uint32_t route_count, std::uint32_t owner,
    std::span<Route> route_storage, RequestView& result) noexcept;

// Result body: five OwnerMetrics u64 big-endian fields, each request route's
// ordinal/expert_id pair, then one raw little-endian FP32 partial per token.
// A no-work result must contain an all-zero partial.
[[nodiscard]] std::size_t encode_result(
    std::span<const Route> routes, std::uint32_t tokens,
    const OwnerMetrics& metrics, std::span<const std::byte> partial,
    std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_result(
    std::span<const std::byte> body, std::uint32_t tokens,
    std::span<const Route> expected_routes, ResultView& result) noexcept;

[[nodiscard]] bool response_matches(
    const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response,
    expert_transport::MessageKind kind) noexcept;

}  // namespace mirage::experiments::deepseek_v41::dual_node

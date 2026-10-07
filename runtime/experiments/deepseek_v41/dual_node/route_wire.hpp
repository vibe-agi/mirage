#pragma once

#include "transport.hpp"

#include <cstddef>
#include <cstdint>
#include <array>
#include <span>

namespace mirage::experiments::deepseek_v41::dual_node {

inline constexpr std::size_t hidden_bytes = 5'120 * sizeof(std::uint16_t);
inline constexpr std::size_t partial_bytes = 5'120 * sizeof(float);
inline constexpr std::size_t maximum_tokens = 16;
inline constexpr std::size_t routes_per_token = 6;
inline constexpr std::size_t maximum_routes = maximum_tokens * routes_per_token;
inline constexpr std::size_t metric_bytes = 5 * sizeof(std::uint64_t);
inline constexpr std::uint64_t expert_block_bytes = 18'800'640;
struct RouteWireIdentity final {
  std::uint32_t schema{2};
  std::uint32_t target_kind{}; // 0 legacy, 1 NVFP4
  std::uint64_t block_bytes{expert_block_bytes};
  std::uint64_t workspace_bytes_per_token{52'480};
  std::array<std::byte, 32> layout_sha256{};
  friend bool operator==(const RouteWireIdentity&, const RouteWireIdentity&) = default;
};
inline constexpr std::size_t identity_bytes = 56;
inline constexpr RouteWireIdentity legacy_identity{};
inline constexpr RouteWireIdentity nvfp4_identity{
    2, 1, 19'910'656, 11'149'568,
    {std::byte{0x29},std::byte{0x7e},std::byte{0xc0},std::byte{0xff},std::byte{0x95},std::byte{0xe4},std::byte{0x1a},std::byte{0x73},std::byte{0xbf},std::byte{0x4a},std::byte{0x86},std::byte{0xc7},std::byte{0x61},std::byte{0x74},std::byte{0x7f},std::byte{0x52},std::byte{0x88},std::byte{0x1e},std::byte{0x71},std::byte{0x65},std::byte{0x87},std::byte{0xa6},std::byte{0xc3},std::byte{0x20},std::byte{0x75},std::byte{0x3e},std::byte{0x35},std::byte{0x3f},std::byte{0xff},std::byte{0xfd},std::byte{0x25},std::byte{0x10}}};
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

[[nodiscard]] bool validate_identity(const RouteWireIdentity&) noexcept;
[[nodiscard]] bool validate_metrics(const OwnerMetrics&, std::size_t unique,
                                    const RouteWireIdentity&) noexcept;
[[nodiscard]] std::size_t encode_identity(const RouteWireIdentity&, std::span<std::byte>) noexcept;
[[nodiscard]] bool decode_identity(std::span<const std::byte>, RouteWireIdentity&) noexcept;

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
[[nodiscard]] std::size_t encode_result(
    std::span<const Route> routes, std::uint32_t tokens,
    const OwnerMetrics& metrics, std::span<const std::byte> partial,
    std::span<std::byte> destination, const RouteWireIdentity& identity) noexcept;
[[nodiscard]] bool decode_result(
    std::span<const std::byte> body, std::uint32_t tokens,
    std::span<const Route> expected_routes, ResultView& result) noexcept;
[[nodiscard]] bool decode_result(
    std::span<const std::byte> body, std::uint32_t tokens,
    std::span<const Route> expected_routes, ResultView& result,
    const RouteWireIdentity& identity) noexcept;

[[nodiscard]] bool response_matches(
    const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response,
    expert_transport::MessageKind kind) noexcept;

}  // namespace mirage::experiments::deepseek_v41::dual_node

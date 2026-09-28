#pragma once

#include "route_wire.hpp"

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Experiment-private response extension. The ordinary routed result remains
// byte-for-byte the prefix; one exact BF16 shared-Expert result follows it.
inline constexpr std::size_t shared_maximum_payload =
    maximum_payload + hidden_bytes;
inline constexpr expert_transport::FrameLimits shared_wire_limits{
    shared_maximum_payload, 8, 1};

struct SharedResultView final {
  ResultView routed;
  std::span<const std::byte> shared;
};

[[nodiscard]] std::size_t encode_shared_result(
    std::span<const Route> routes, const OwnerMetrics& metrics,
    std::span<const std::byte> outputs, std::span<const std::byte> shared,
    std::span<std::byte> destination) noexcept;
[[nodiscard]] bool decode_shared_result(
    std::span<const std::byte> body, std::span<const Route> expected_routes,
    SharedResultView& result) noexcept;
[[nodiscard]] bool shared_response_matches(
    const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response,
    expert_transport::MessageKind kind) noexcept;

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

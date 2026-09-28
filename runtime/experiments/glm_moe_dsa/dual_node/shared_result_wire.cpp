#include "shared_result_wire.hpp"

#include <cstring>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {

bool overlaps(const void* left, const std::size_t left_bytes,
              const void* right, const std::size_t right_bytes) noexcept {
  if (left_bytes == 0 || right_bytes == 0) return false;
  const auto a = reinterpret_cast<std::uintptr_t>(left);
  const auto b = reinterpret_cast<std::uintptr_t>(right);
  return a <= b ? b - a < left_bytes : a - b < right_bytes;
}

}  // namespace

std::size_t encode_shared_result(
    const std::span<const Route> routes, const OwnerMetrics& metrics,
    const std::span<const std::byte> outputs,
    const std::span<const std::byte> shared,
    const std::span<std::byte> destination) noexcept {
  if (routes.empty() || routes.size() > maximum_routes) return 0;
  const auto routed_bytes = metric_bytes + routes.size() * (8 + hidden_bytes);
  const auto bytes = routed_bytes + hidden_bytes;
  if (shared.size() != hidden_bytes || shared.data() == nullptr ||
      destination.size() < bytes || destination.data() == nullptr ||
      overlaps(destination.data(), bytes, shared.data(), shared.size()))
    return 0;
  const auto encoded =
      encode_result(routes, metrics, outputs, destination.first(routed_bytes));
  if (encoded != routed_bytes) return 0;
  std::memcpy(destination.data() + encoded, shared.data(), hidden_bytes);
  return bytes;
}

bool decode_shared_result(const std::span<const std::byte> body,
                          const std::span<const Route> expected_routes,
                          SharedResultView& result) noexcept {
  if (expected_routes.empty() || expected_routes.size() > maximum_routes)
    return false;
  const auto routed_bytes =
      metric_bytes + expected_routes.size() * (8 + hidden_bytes);
  if (body.size() != routed_bytes + hidden_bytes || body.data() == nullptr ||
      overlaps(body.data(), body.size(), &result, sizeof(result)))
    return false;
  SharedResultView candidate;
  if (!decode_result(body.first(routed_bytes), expected_routes,
                     candidate.routed))
    return false;
  candidate.shared = body.subspan(routed_bytes, hidden_bytes);
  result = candidate;
  return true;
}

bool shared_response_matches(
    const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response,
    const expert_transport::MessageKind kind) noexcept {
  if (kind != expert_transport::MessageKind::result)
    return response_matches(request, response, kind);
  if (response.payload_bytes < hidden_bytes) return false;
  auto routed = response;
  routed.payload_bytes -= hidden_bytes;
  return response_matches(request, routed, kind);
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

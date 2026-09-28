#include "route_wire.hpp"

#include <cstring>

namespace mirage::experiments::glm_moe_dsa::dual_node {
namespace {
constexpr std::uint64_t expert_block_bytes = 38'043'648;
constexpr std::size_t route_bytes = 2 * sizeof(std::uint32_t);

// Compare integer distances, not unrelated pointers or overflowing end addresses.
bool overlaps(const void* left, std::size_t left_bytes, const void* right,
              std::size_t right_bytes) noexcept {
  if (left_bytes == 0 || right_bytes == 0) return false;
  const auto a = reinterpret_cast<std::uintptr_t>(left);
  const auto b = reinterpret_cast<std::uintptr_t>(right);
  return a <= b ? b - a < left_bytes : a - b < right_bytes;
}

bool valid_routes(std::span<const Route> routes) noexcept {
  if (routes.empty() || routes.size() > maximum_routes || !routes.data())
    return false;
  std::uint32_t ordinals = 0;
  for (std::size_t i = 0; i < routes.size(); ++i) {
    if (routes[i].ordinal >= maximum_routes || routes[i].expert_id >= 256)
      return false;
    const auto bit = std::uint32_t{1} << routes[i].ordinal;
    if (ordinals & bit) return false;
    ordinals |= bit;
    for (std::size_t j = 0; j < i; ++j)
      if (routes[j].expert_id == routes[i].expert_id) return false;
  }
  return true;
}

bool valid_metrics(const OwnerMetrics& metrics, std::size_t count) noexcept {
  return metrics.filesystem_reads <= count && metrics.hit_experts <= count &&
         metrics.filesystem_reads + metrics.hit_experts == count &&
         metrics.filesystem_bytes == metrics.filesystem_reads * expert_block_bytes;
}

template <class Integer>
void put(std::byte*& destination, Integer value) noexcept {
  for (std::size_t i = sizeof(Integer); i != 0; --i)
    *destination++ = static_cast<std::byte>(value >> ((i - 1) * 8));
}

template <class Integer>
Integer take(const std::byte*& source) noexcept {
  Integer result = 0;
  for (std::size_t i = 0; i < sizeof(Integer); ++i)
    result = static_cast<Integer>((result << 8) | std::to_integer<unsigned>(*source++));
  return result;
}

void put_routes(std::byte*& destination, std::span<const Route> routes) noexcept {
  for (const auto& route : routes) {
    put(destination, route.ordinal);
    put(destination, route.expert_id);
  }
}

Route take_route(const std::byte*& source) noexcept {
  const auto ordinal = take<std::uint32_t>(source);
  const auto expert = take<std::uint32_t>(source);
  return {ordinal, expert};
}
}  // namespace

std::size_t encode_request(std::span<const Route> routes,
                           std::span<const std::byte> hidden,
                           std::span<std::byte> destination) noexcept {
  if (!valid_routes(routes) || hidden.size() != hidden_bytes || !hidden.data())
    return 0;
  const auto bytes = routes.size() * route_bytes + hidden_bytes;
  if (destination.size() < bytes || !destination.data() ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes()) ||
      overlaps(destination.data(), bytes, hidden.data(), hidden.size()))
    return 0;
  auto* output = destination.data();
  put_routes(output, routes);
  std::memcpy(output, hidden.data(), hidden_bytes);
  return bytes;
}

bool decode_request(std::span<const std::byte> body, std::uint32_t count,
                    std::uint32_t owner_index, std::uint32_t owner_count,
                    RequestView& result) noexcept {
  if (count == 0 || count > maximum_routes || owner_count == 0 ||
      owner_index >= owner_count || body.size() != count * route_bytes + hidden_bytes ||
      !body.data() || overlaps(body.data(), body.size(), &result, sizeof(result)))
    return false;
  RequestView candidate;
  auto* input = body.data();
  for (std::size_t i = 0; i < count; ++i) {
    candidate.routes[i] = take_route(input);
    if (candidate.routes[i].expert_id % owner_count != owner_index) return false;
  }
  if (!valid_routes(std::span(candidate.routes).first(count))) return false;
  candidate.count = count;
  candidate.hidden = {input, hidden_bytes};
  result = candidate;
  return true;
}

std::size_t encode_result(std::span<const Route> routes, const OwnerMetrics& metrics,
                         std::span<const std::byte> outputs,
                         std::span<std::byte> destination) noexcept {
  if (!valid_routes(routes) || !valid_metrics(metrics, routes.size()) ||
      outputs.size() != routes.size() * hidden_bytes || !outputs.data())
    return 0;
  const auto bytes = metric_bytes + routes.size() * route_bytes + outputs.size();
  if (destination.size() < bytes || !destination.data() ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes()) ||
      overlaps(destination.data(), bytes, outputs.data(), outputs.size()) ||
      overlaps(destination.data(), bytes, &metrics, sizeof(metrics)))
    return 0;
  auto* output = destination.data();
  put(output, metrics.filesystem_reads);
  put(output, metrics.filesystem_bytes);
  put(output, metrics.hit_experts);
  put(output, metrics.acquire_ns);
  put(output, metrics.compute_readback_ns);
  put_routes(output, routes);
  std::memcpy(output, outputs.data(), outputs.size());
  return bytes;
}

bool decode_result(std::span<const std::byte> body,
                   std::span<const Route> expected_routes, ResultView& result) noexcept {
  if (!valid_routes(expected_routes) ||
      body.size() != metric_bytes + expected_routes.size() * (route_bytes + hidden_bytes) ||
      !body.data() || overlaps(body.data(), body.size(), &result, sizeof(result)) ||
      overlaps(expected_routes.data(), expected_routes.size_bytes(), &result, sizeof(result)))
    return false;
  ResultView candidate;
  auto* input = body.data();
  candidate.metrics.filesystem_reads = take<std::uint64_t>(input);
  candidate.metrics.filesystem_bytes = take<std::uint64_t>(input);
  candidate.metrics.hit_experts = take<std::uint64_t>(input);
  candidate.metrics.acquire_ns = take<std::uint64_t>(input);
  candidate.metrics.compute_readback_ns = take<std::uint64_t>(input);
  if (!valid_metrics(candidate.metrics, expected_routes.size())) return false;
  for (const auto& expected : expected_routes)
    if (take_route(input) != expected) return false;
  candidate.outputs = {input, expected_routes.size() * hidden_bytes};
  result = candidate;
  return true;
}

bool response_matches(const expert_transport::FrameHeader& request,
                      const expert_transport::ReceivedFrame& response,
                      expert_transport::MessageKind kind) noexcept {
  using expert_transport::IoStatus;
  using expert_transport::MessageKind;
  using expert_transport::RemoteStatus;
  if (response.status != IoStatus::success || request.status != RemoteStatus::success)
    return false;
  std::size_t bytes = 0;
  switch (request.kind) {
    case MessageKind::hello:
      if (kind != MessageKind::ready || request.tokens != 0 || request.route_count != 0)
        return false;
      break;
    case MessageKind::execute:
      if (kind != MessageKind::result || request.tokens != 1 ||
          request.route_count == 0 || request.route_count > maximum_routes)
        return false;
      bytes = metric_bytes + request.route_count * (route_bytes + hidden_bytes);
      break;
    case MessageKind::close:
      if (kind != MessageKind::close || request.tokens != 0 || request.route_count != 0)
        return false;
      break;
    default:
      return false;
  }
  auto expected = request;
  expected.kind = kind;
  return response.header == expected && response.payload_bytes == bytes;
}

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

#include "route_wire.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace mirage::experiments::deepseek_v41::dual_node {
namespace {

constexpr std::size_t request_route_bytes = 3 * sizeof(std::uint32_t);
constexpr std::size_t result_route_bytes = 2 * sizeof(std::uint32_t);
constexpr std::uint32_t expert_count = 384;
constexpr std::uint32_t experts_per_owner = expert_count / 2;

bool overlaps(const void* left, std::size_t left_bytes, const void* right,
              std::size_t right_bytes) noexcept {
  if (left_bytes == 0 || right_bytes == 0) return false;
  const auto a = reinterpret_cast<std::uintptr_t>(left);
  const auto b = reinterpret_cast<std::uintptr_t>(right);
  return a <= b ? b - a < left_bytes : a - b < right_bytes;
}

bool summarize_routes(std::span<const Route> routes, std::uint32_t tokens,
                      int owner, std::size_t& unique) noexcept {
  if (tokens == 0 || tokens > maximum_tokens ||
      routes.size() > static_cast<std::size_t>(tokens) * routes_per_token ||
      (!routes.empty() && !routes.data()))
    return false;

  std::array<std::uint8_t, expert_count> last_token{};
  unique = 0;
  for (std::size_t i = 0; i < routes.size(); ++i) {
    const auto& route = routes[i];
    if (route.ordinal >= tokens * routes_per_token ||
        route.expert_id >= expert_count ||
        (i != 0 && route.ordinal <= routes[i - 1].ordinal) ||
        (owner >= 0 && route.expert_id / experts_per_owner !=
                           static_cast<std::uint32_t>(owner)))
      return false;
    const auto token = static_cast<std::uint8_t>(route.ordinal / routes_per_token + 1);
    if (last_token[route.expert_id] == token) return false;
    if (last_token[route.expert_id] == 0) ++unique;
    last_token[route.expert_id] = token;
  }
  return true;
}

bool all_zero(std::span<const std::byte> bytes) noexcept {
  return std::all_of(bytes.begin(), bytes.end(),
                     [](std::byte value) { return value == std::byte{}; });
}

template <class Integer>
void put(std::byte*& destination, Integer value) noexcept {
  for (std::size_t i = sizeof(Integer); i != 0; --i)
    *destination++ = static_cast<std::byte>(value >> ((i - 1) * 8));
}

template <class Integer>
Integer take(const std::byte*& source) noexcept {
  Integer result{};
  for (std::size_t i = 0; i < sizeof(Integer); ++i)
    result = static_cast<Integer>(
        (result << 8) | std::to_integer<unsigned>(*source++));
  return result;
}

void put_request_routes(std::byte*& destination,
                        std::span<const Route> routes) noexcept {
  for (const auto& route : routes) {
    put(destination, route.ordinal);
    put(destination, route.expert_id);
    put(destination, route.weight_bits);
  }
}

void put_result_routes(std::byte*& destination,
                       std::span<const Route> routes) noexcept {
  for (const auto& route : routes) {
    put(destination, route.ordinal);
    put(destination, route.expert_id);
  }
}

}  // namespace

bool validate_identity(const RouteWireIdentity& identity) noexcept {
  return identity.schema == 2 &&
         ((identity.target_kind == 0 && identity.block_bytes == expert_block_bytes &&
           identity.workspace_bytes_per_token == 52'480 &&
           identity.layout_sha256 == legacy_identity.layout_sha256) ||
          (identity.target_kind == 1 && identity.block_bytes == 19'910'656 &&
           identity.workspace_bytes_per_token == 11'149'568 &&
           identity.layout_sha256 == nvfp4_identity.layout_sha256));
}

bool validate_metrics(const OwnerMetrics& metrics, std::size_t unique,
                      const RouteWireIdentity& identity) noexcept {
  return validate_identity(identity) && metrics.filesystem_reads <= unique &&
         metrics.hit_experts <= unique &&
         metrics.filesystem_reads + metrics.hit_experts == unique &&
         metrics.filesystem_bytes == metrics.filesystem_reads * identity.block_bytes;
}

std::size_t encode_identity(const RouteWireIdentity& identity,
                            std::span<std::byte> out) noexcept {
  if (!validate_identity(identity) || out.size() < identity_bytes) return 0;
  auto* p = out.data();
  put(p, identity.schema); put(p, identity.target_kind);
  put(p, identity.block_bytes); put(p, identity.workspace_bytes_per_token);
  std::memcpy(p, identity.layout_sha256.data(), identity.layout_sha256.size());
  return identity_bytes;
}

bool decode_identity(std::span<const std::byte> in,
                     RouteWireIdentity& identity) noexcept {
  if (in.size() != identity_bytes || !in.data()) return false;
  const auto* p = in.data();
  identity.schema = take<std::uint32_t>(p);
  identity.target_kind = take<std::uint32_t>(p);
  identity.block_bytes = take<std::uint64_t>(p);
  identity.workspace_bytes_per_token = take<std::uint64_t>(p);
  std::memcpy(identity.layout_sha256.data(), p, identity.layout_sha256.size());
  return validate_identity(identity);
}

std::size_t encode_request(std::span<const Route> routes,
                           std::uint32_t tokens,
                           std::span<const std::byte> hidden,
                           std::span<std::byte> destination) noexcept {
  std::size_t unique{};
  if (!summarize_routes(routes, tokens, -1, unique) || !hidden.data() ||
      hidden.size() != static_cast<std::size_t>(tokens) * hidden_bytes)
    return 0;
  const auto bytes = routes.size() * request_route_bytes + hidden.size();
  if (!destination.data() || destination.size() < bytes ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes()) ||
      overlaps(destination.data(), bytes, hidden.data(), hidden.size()))
    return 0;

  auto* output = destination.data();
  put_request_routes(output, routes);
  std::memcpy(output, hidden.data(), hidden.size());
  return bytes;
}

bool decode_request(std::span<const std::byte> body, std::uint32_t tokens,
                    std::uint32_t route_count, std::uint32_t owner,
                    std::span<Route> route_storage,
                    RequestView& result) noexcept {
  if (tokens == 0 || tokens > maximum_tokens || owner >= 2 ||
      route_count > tokens * routes_per_token ||
      body.size() != static_cast<std::size_t>(route_count) *
                             request_route_bytes +
                         static_cast<std::size_t>(tokens) * hidden_bytes ||
      !body.data() || route_storage.size() < route_count ||
      (route_count != 0 && !route_storage.data()) ||
      overlaps(body.data(), body.size(), route_storage.data(),
               static_cast<std::size_t>(route_count) * sizeof(Route)) ||
      overlaps(body.data(), body.size(), &result, sizeof(result)) ||
      overlaps(route_storage.data(),
               static_cast<std::size_t>(route_count) * sizeof(Route), &result,
               sizeof(result)))
    return false;

  std::array<Route, maximum_routes> candidate{};
  auto* input = body.data();
  for (std::size_t i = 0; i < route_count; ++i) {
    candidate[i].ordinal = take<std::uint32_t>(input);
    candidate[i].expert_id = take<std::uint32_t>(input);
    candidate[i].weight_bits = take<std::uint32_t>(input);
  }
  std::size_t unique{};
  if (!summarize_routes(std::span(candidate).first(route_count), tokens,
                        static_cast<int>(owner), unique))
    return false;

  if (route_count != 0)
    std::memcpy(route_storage.data(), candidate.data(),
                static_cast<std::size_t>(route_count) * sizeof(Route));
  result = {route_storage.first(route_count),
            {input, static_cast<std::size_t>(tokens) * hidden_bytes}};
  return true;
}

std::size_t encode_result(std::span<const Route> routes,
                          std::uint32_t tokens,
                          const OwnerMetrics& metrics,
                          std::span<const std::byte> partial,
                          std::span<std::byte> destination) noexcept {
  return encode_result(routes, tokens, metrics, partial, destination,
                       legacy_identity);
}

std::size_t encode_result(std::span<const Route> routes,
                          std::uint32_t tokens,
                          const OwnerMetrics& metrics,
                          std::span<const std::byte> partial,
                          std::span<std::byte> destination,
                          const RouteWireIdentity& identity) noexcept {
  std::size_t unique{};
  if (!summarize_routes(routes, tokens, -1, unique) ||
      !validate_metrics(metrics, unique, identity) || !partial.data() ||
      partial.size() != static_cast<std::size_t>(tokens) * partial_bytes ||
      (routes.empty() && !all_zero(partial)))
    return 0;
  const auto bytes = metric_bytes + routes.size() * result_route_bytes +
                     partial.size();
  if (!destination.data() || destination.size() < bytes ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes()) ||
      overlaps(destination.data(), bytes, &metrics, sizeof(metrics)) ||
      overlaps(destination.data(), bytes, partial.data(), partial.size()))
    return 0;

  auto* output = destination.data();
  put(output, metrics.filesystem_reads);
  put(output, metrics.filesystem_bytes);
  put(output, metrics.hit_experts);
  put(output, metrics.acquire_ns);
  put(output, metrics.compute_readback_ns);
  put_result_routes(output, routes);
  std::memcpy(output, partial.data(), partial.size());
  return bytes;
}

bool decode_result(std::span<const std::byte> body, std::uint32_t tokens,
                   std::span<const Route> expected_routes,
                   ResultView& result) noexcept {
  return decode_result(body, tokens, expected_routes, result, legacy_identity);
}

bool decode_result(std::span<const std::byte> body, std::uint32_t tokens,
                   std::span<const Route> expected_routes,
                   ResultView& result,
                   const RouteWireIdentity& identity) noexcept {
  std::size_t unique{};
  if (!summarize_routes(expected_routes, tokens, -1, unique) ||
      body.size() != metric_bytes +
                         expected_routes.size() * result_route_bytes +
                         static_cast<std::size_t>(tokens) * partial_bytes ||
      !body.data() ||
      overlaps(body.data(), body.size(), &result, sizeof(result)) ||
      overlaps(expected_routes.data(), expected_routes.size_bytes(), &result,
               sizeof(result)))
    return false;

  ResultView candidate{};
  auto* input = body.data();
  candidate.metrics.filesystem_reads = take<std::uint64_t>(input);
  candidate.metrics.filesystem_bytes = take<std::uint64_t>(input);
  candidate.metrics.hit_experts = take<std::uint64_t>(input);
  candidate.metrics.acquire_ns = take<std::uint64_t>(input);
  candidate.metrics.compute_readback_ns = take<std::uint64_t>(input);
  if (!validate_metrics(candidate.metrics, unique, identity)) return false;
  for (const auto& expected : expected_routes) {
    if (take<std::uint32_t>(input) != expected.ordinal ||
        take<std::uint32_t>(input) != expected.expert_id)
      return false;
  }
  candidate.partial = {
      input, static_cast<std::size_t>(tokens) * partial_bytes};
  if (expected_routes.empty() && !all_zero(candidate.partial)) return false;
  result = candidate;
  return true;
}

bool response_matches(const expert_transport::FrameHeader& request,
                      const expert_transport::ReceivedFrame& response,
                      expert_transport::MessageKind kind) noexcept {
  using expert_transport::IoStatus;
  using expert_transport::MessageKind;
  using expert_transport::RemoteStatus;
  if (response.status != IoStatus::success ||
      request.status != RemoteStatus::success)
    return false;

  std::size_t bytes{};
  switch (request.kind) {
    case MessageKind::hello:
      if (kind != MessageKind::ready || request.tokens != 0 ||
          request.route_count != 0)
        return false;
      break;
    case MessageKind::execute:
      if (kind != MessageKind::result || request.owner >= 2 ||
          request.tokens == 0 || request.tokens > maximum_tokens ||
          request.route_count > request.tokens * routes_per_token)
        return false;
      bytes = metric_bytes +
              static_cast<std::size_t>(request.route_count) *
                  result_route_bytes +
              static_cast<std::size_t>(request.tokens) * partial_bytes;
      break;
    case MessageKind::close:
      if (kind != MessageKind::close || request.tokens != 0 ||
          request.route_count != 0)
        return false;
      break;
    default:
      return false;
  }
  auto expected = request;
  expected.kind = kind;
  return response.header == expected && response.payload_bytes == bytes;
}

}  // namespace mirage::experiments::deepseek_v41::dual_node

#include "route_wire.hpp"
#include <array>
#include <cstring>

namespace mirage::experiments::qwen3_moe::dual_node {
namespace {
bool count_valid(std::size_t count, std::uint32_t tokens) noexcept {
  return tokens && tokens <= maximum_tokens && count && count <= tokens * routes_per_token;
}
bool overlaps(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
  if (!na || !nb) return false;
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x < na : x - y < nb;
}
template<class T> void put(std::byte*& output, T value) noexcept {
  for (std::size_t i = sizeof(T); i; --i) *output++ = static_cast<std::byte>(value >> ((i - 1) * 8));
}
template<class T> T take(const std::byte*& input) noexcept {
  T result{};
  for (std::size_t i = 0; i < sizeof(T); ++i)
    result = static_cast<T>((result << 8) | std::to_integer<unsigned>(*input++));
  return result;
}
void put_routes(std::byte*& out, std::span<const Route> routes) noexcept {
  for (const auto& r : routes) { put(out, r.ordinal); put(out, r.expert_id); }
}
Route take_route(const std::byte*& input) noexcept {
  const auto ordinal = take<std::uint32_t>(input), expert = take<std::uint32_t>(input);
  return {ordinal, expert};
}
bool metrics_valid(const OwnerMetrics& m, std::size_t unique) noexcept {
  return m.filesystem_reads <= unique && m.hit_experts <= unique &&
      m.filesystem_reads + m.hit_experts == unique &&
      m.filesystem_bytes == m.filesystem_reads * expert_block_bytes;
}
} // namespace
std::size_t unique_experts(std::span<const Route> routes, std::uint32_t tokens) noexcept {
  if (!count_valid(routes.size(), tokens) || !routes.data()) return 0;
  std::array<std::uint32_t, 128> last_token{};
  std::size_t unique{};
  for (std::size_t i = 0; i < routes.size(); ++i) {
    const auto& r = routes[i];
    if (r.ordinal >= tokens * routes_per_token || r.expert_id >= last_token.size() ||
        (i && r.ordinal <= routes[i - 1].ordinal)) return 0;
    const auto token = r.ordinal / routes_per_token + 1;
    if (last_token[r.expert_id] == token) return 0;
    if (!last_token[r.expert_id]) ++unique;
    last_token[r.expert_id] = static_cast<std::uint32_t>(token);
  }
  return unique;
}
std::size_t encode_request(std::span<const Route> routes, std::uint32_t tokens,
    std::span<const std::byte> hidden, std::span<std::byte> destination) noexcept {
  if (!unique_experts(routes, tokens) || !hidden.data() || hidden.size() != tokens * hidden_bytes) return 0;
  const auto bytes = routes.size() * 8 + hidden.size();
  if (!destination.data() || destination.size() < bytes ||
      overlaps(destination.data(), bytes, hidden.data(), hidden.size()) ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes())) return 0;
  auto* out = destination.data();
  put_routes(out, routes); std::memcpy(out, hidden.data(), hidden.size());
  return bytes;
}
bool decode_request(std::span<const std::byte> body, std::uint32_t tokens, std::uint32_t count,
    std::uint32_t owner, std::uint32_t owners, std::span<Route> storage, RequestView& result) noexcept {
  if (!count_valid(count, tokens) || !owners || owner >= owners || !body.data() ||
      body.size() != count * 8 + tokens * hidden_bytes || !storage.data() || storage.size() < count ||
      overlaps(body.data(), body.size(), storage.data(), count * sizeof(Route)) ||
      overlaps(body.data(), body.size(), &result, sizeof(result)) ||
      overlaps(storage.data(), count * sizeof(Route), &result, sizeof(result))) return false;
  std::array<Route, maximum_routes> candidate{};
  auto* input = body.data();
  for (std::size_t i = 0; i < count; ++i) {
    candidate[i] = take_route(input);
    if (candidate[i].expert_id % owners != owner) return false;
  }
  if (!unique_experts(std::span(candidate).first(count), tokens)) return false;
  std::memcpy(storage.data(), candidate.data(), count * sizeof(Route));
  result = {storage.first(count), {input, tokens * hidden_bytes}};
  return true;
}
std::size_t encode_result(std::span<const Route> routes, std::uint32_t tokens, const OwnerMetrics& metrics,
    std::span<const std::byte> outputs, std::span<std::byte> destination) noexcept {
  const auto unique = unique_experts(routes, tokens);
  if (!unique || !metrics_valid(metrics, unique) || !outputs.data() ||
      outputs.size() != routes.size() * hidden_bytes) return 0;
  const auto bytes = metric_bytes + routes.size() * 8 + outputs.size();
  if (!destination.data() || destination.size() < bytes ||
      overlaps(destination.data(), bytes, outputs.data(), outputs.size()) ||
      overlaps(destination.data(), bytes, routes.data(), routes.size_bytes()) ||
      overlaps(destination.data(), bytes, &metrics, sizeof(metrics))) return 0;
  auto* out = destination.data();
  put(out, metrics.filesystem_reads); put(out, metrics.filesystem_bytes); put(out, metrics.hit_experts);
  put(out, metrics.acquire_ns); put(out, metrics.compute_readback_ns); put_routes(out, routes);
  std::memcpy(out, outputs.data(), outputs.size());
  return bytes;
}
bool decode_result(std::span<const std::byte> body, std::uint32_t tokens,
    std::span<const Route> expected, ResultView& result) noexcept {
  const auto unique = unique_experts(expected, tokens);
  if (!unique || !body.data() || body.size() != metric_bytes + expected.size() * (8 + hidden_bytes) ||
      overlaps(body.data(), body.size(), &result, sizeof(result)) ||
      overlaps(expected.data(), expected.size_bytes(), &result, sizeof(result))) return false;
  auto* input = body.data();
  const OwnerMetrics m{take<std::uint64_t>(input), take<std::uint64_t>(input), take<std::uint64_t>(input),
      take<std::uint64_t>(input), take<std::uint64_t>(input)};
  if (!metrics_valid(m, unique)) return false;
  for (const auto& r : expected) if (take_route(input) != r) return false;
  result = {m, {input, expected.size() * hidden_bytes}};
  return true;
}
bool response_matches(const expert_transport::FrameHeader& request,
    const expert_transport::ReceivedFrame& response, expert_transport::MessageKind kind) noexcept {
  using namespace expert_transport;
  if (response.status != IoStatus::success || request.status != RemoteStatus::success) return false;
  std::size_t bytes{};
  switch (request.kind) {
    case MessageKind::hello:
      if (kind != MessageKind::ready || request.tokens || request.route_count) return false;
      break;
    case MessageKind::execute:
      if (kind != MessageKind::result || !count_valid(request.route_count, request.tokens)) return false;
      bytes = metric_bytes + request.route_count * (8 + hidden_bytes);
      break;
    case MessageKind::close:
      if (kind != MessageKind::close || request.tokens || request.route_count) return false;
      break;
    default: return false;
  }
  auto expected = request; expected.kind = kind;
  return response.header == expected && response.payload_bytes == bytes;
}
} // namespace mirage::experiments::qwen3_moe::dual_node

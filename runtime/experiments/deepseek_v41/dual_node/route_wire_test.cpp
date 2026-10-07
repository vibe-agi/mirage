#include "route_wire.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace {
using namespace mirage::experiments::deepseek_v41::dual_node;
using namespace mirage::expert_transport;

static_assert(maximum_payload == 328'488);
static_assert(maximum_routes == 96);

void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "DeepSeek V4.1 route wire test: %s\n", message);
    std::exit(1);
  }
}

void put_be(std::span<std::byte> bytes, std::size_t offset,
            std::uint64_t value, std::size_t width) {
  for (std::size_t i = 0; i < width; ++i) {
    bytes[offset + width - 1 - i] = static_cast<std::byte>(value & 255);
    value >>= 8;
  }
}

template <class T>
bool same_span(std::span<T> left, std::span<T> right) {
  return left.data() == right.data() && left.size() == right.size();
}

void known_bytes() {
  constexpr std::array<Route, 2> routes{{
      {3, 202, 0x3e658f93},
      {4, 315, 0x3e64ebcc},
  }};
  constexpr std::array<unsigned char, 24> route_bytes{{
      0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0xca,
      0x3e, 0x65, 0x8f, 0x93, 0x00, 0x00, 0x00, 0x04,
      0x00, 0x00, 0x01, 0x3b, 0x3e, 0x64, 0xeb, 0xcc,
  }};
  std::array<std::byte, hidden_bytes> hidden{};
  std::array<std::byte, partial_bytes> partial{};
  std::array<std::byte, 21'000> body{};
  for (std::size_t i = 0; i < hidden.size(); ++i)
    hidden[i] = static_cast<std::byte>((i * 37 + 11) & 255);
  for (std::size_t i = 0; i < partial.size(); ++i)
    partial[i] = static_cast<std::byte>((i * 53 + 7) & 255);

  auto bytes = encode_request(routes, 1, hidden, body);
  require(bytes == route_bytes.size() + hidden.size(), "known request size");
  require(std::memcmp(body.data(), route_bytes.data(), route_bytes.size()) == 0,
          "known request Route bytes");
  require(std::memcmp(body.data() + route_bytes.size(), hidden.data(),
                      hidden.size()) == 0,
          "known request changed BF16 bytes");
  std::array<Route, maximum_routes> storage{};
  RequestView request;
  require(decode_request(std::span(body).first(bytes), 1, routes.size(), 1,
                         storage, request),
          "known request rejected");
  require(std::equal(routes.begin(), routes.end(), storage.begin()) &&
              request.routes[0].weight_bits == 0x3e658f93 &&
              request.routes[1].weight_bits == 0x3e64ebcc,
          "weight bits were not preserved");

  const OwnerMetrics metrics{1, expert_block_bytes, 1,
                             0x0123456789abcdef,
                             0xfedcba9876543210};
  bytes = encode_result(routes, 1, metrics, partial, body);
  require(bytes == metric_bytes + 16 + partial.size(), "known result size");
  std::array<std::byte, metric_bytes + 16> expected{};
  const std::array<std::uint64_t, 5> metric_values{{
      metrics.filesystem_reads, metrics.filesystem_bytes,
      metrics.hit_experts, metrics.acquire_ns,
      metrics.compute_readback_ns,
  }};
  for (std::size_t i = 0; i < metric_values.size(); ++i)
    put_be(expected, i * 8, metric_values[i], 8);
  put_be(expected, 40, 3, 4);
  put_be(expected, 44, 202, 4);
  put_be(expected, 48, 4, 4);
  put_be(expected, 52, 315, 4);
  require(std::memcmp(body.data(), expected.data(), expected.size()) == 0,
          "known result metadata bytes");
  require(std::memcmp(body.data() + expected.size(), partial.data(),
                      partial.size()) == 0,
          "known result changed FP32 bytes");
  ResultView result;
  require(decode_result(std::span(body).first(bytes), 1, routes, result) &&
              result.metrics == metrics && result.partial.size() == partial.size() &&
              std::memcmp(result.partial.data(), partial.data(), partial.size()) == 0,
          "known result round trip");
}

struct BatchFixture {
  std::array<Route, maximum_routes> routes{};
  std::array<Route, maximum_routes> storage{};
  std::array<std::byte, maximum_tokens * hidden_bytes> hidden{};
  std::array<std::byte, maximum_tokens * partial_bytes> partial{};
  std::array<std::byte, maximum_payload + 1> body{};

  BatchFixture() {
    for (std::size_t i = 0; i < hidden.size(); ++i)
      hidden[i] = static_cast<std::byte>((i * 17 + 3) & 255);
    for (std::size_t i = 0; i < partial.size(); ++i)
      partial[i] = static_cast<std::byte>((i * 29 + 5) & 255);
    for (std::uint32_t ordinal = 0; ordinal < maximum_routes; ++ordinal)
      routes[ordinal] = {ordinal,
                         static_cast<std::uint32_t>(
                             192 + ordinal % routes_per_token),
                         0x80000000u ^ (ordinal * 0x01010101u)};
  }
};

void round_trip(std::uint32_t tokens) {
  BatchFixture fixture;
  const auto count = static_cast<std::size_t>(tokens) * routes_per_token;
  const auto routes = std::span(fixture.routes).first(count);
  const auto hidden =
      std::span(fixture.hidden).first(static_cast<std::size_t>(tokens) * hidden_bytes);
  const auto partial =
      std::span(fixture.partial).first(static_cast<std::size_t>(tokens) * partial_bytes);

  fixture.body.fill(std::byte{0x5a});
  auto bytes = encode_request(routes, tokens, hidden, fixture.body);
  require(bytes == count * 12 + hidden.size(), "batch request size");
  require(fixture.body[bytes] == std::byte{0x5a},
          "batch request wrote past body");
  RequestView request;
  require(decode_request(std::span(fixture.body).first(bytes), tokens, count, 1,
                         fixture.storage, request),
          "batch request rejected");
  require(std::equal(routes.begin(), routes.end(), fixture.storage.begin()) &&
              request.hidden.size() == hidden.size() &&
              std::memcmp(request.hidden.data(), hidden.data(), hidden.size()) == 0,
          "batch request changed routes/hidden");

  const OwnerMetrics metrics{3, 3 * expert_block_bytes, 3, 17, 19};
  fixture.body.fill(std::byte{0x5a});
  bytes = encode_result(routes, tokens, metrics, partial, fixture.body);
  require(bytes == metric_bytes + count * 8 + partial.size(),
          "batch result size");
  require(fixture.body[bytes] == std::byte{0x5a},
          "batch result wrote past body");
  ResultView result;
  require(decode_result(std::span(fixture.body).first(bytes), tokens, routes,
                        result) &&
              result.metrics == metrics && result.partial.size() == partial.size() &&
              std::memcmp(result.partial.data(), partial.data(), partial.size()) == 0,
          "batch result changed metrics/partial");
  if (tokens == maximum_tokens)
    require(bytes == maximum_payload, "C16 maximum payload differs");
}

void no_work() {
  BatchFixture fixture;
  const auto hidden = std::span(fixture.hidden).first(2 * hidden_bytes);
  std::array<std::byte, 2 * partial_bytes> zero_partial{};
  const OwnerMetrics metrics{0, 0, 0, 17, 19};

  auto bytes = encode_request({}, 2, hidden, fixture.body);
  require(bytes == hidden.size(), "no-work request omitted hidden");
  RequestView request;
  for (const auto owner : {0u, 1u})
    require(decode_request(std::span(fixture.body).first(bytes), 2, 0, owner,
                           {}, request) &&
                request.routes.empty() && request.hidden.size() == hidden.size(),
            "no-work request rejected");

  bytes = encode_result({}, 2, metrics, zero_partial, fixture.body);
  require(bytes == metric_bytes + zero_partial.size(),
          "no-work result omitted zero partial");
  ResultView result;
  require(decode_result(std::span(fixture.body).first(bytes), 2, {}, result) &&
              result.metrics == metrics &&
              std::all_of(result.partial.begin(), result.partial.end(),
                          [](std::byte value) {
                            return value == std::byte{};
                          }),
          "no-work result rejected");
  zero_partial.back() = std::byte{1};
  require(encode_result({}, 2, metrics, zero_partial, fixture.body) == 0,
          "nonzero no-work partial encoded");
  fixture.body[bytes - 1] = std::byte{1};
  const auto before = result;
  require(!decode_result(std::span(fixture.body).first(bytes), 2, {}, result) &&
              result.metrics == before.metrics &&
              same_span(result.partial, before.partial),
          "nonzero no-work partial decoded or changed view");
}

void owner_boundaries() {
  BatchFixture fixture;
  constexpr std::array<Route, 2> owner0{{
      {0, 0, 0x3f000000},
      {1, 191, 0x3f800000},
  }};
  constexpr std::array<Route, 2> owner1{{
      {0, 192, 0x40000000},
      {1, 383, 0x40400000},
  }};
  const auto hidden = std::span(fixture.hidden).first(hidden_bytes);
  for (const auto& routes : {owner0, owner1}) {
    const auto bytes = encode_request(routes, 1, hidden, fixture.body);
    std::array<Route, maximum_routes> storage{};
    RequestView request;
    const auto owner = routes[0].expert_id / 192;
    require(bytes != 0 &&
                decode_request(std::span(fixture.body).first(bytes), 1,
                               routes.size(), owner, storage, request) &&
                std::equal(routes.begin(), routes.end(), storage.begin()) &&
                !decode_request(std::span(fixture.body).first(bytes), 1,
                                routes.size(), 1 - owner, storage, request),
            "contiguous owner endpoint validation differs");
  }
}

void malformed() {
  BatchFixture fixture;
  const std::array<Route, 4> routes{{
      {0, 192, 0x7fc12345},
      {2, 193, 0x80000000},
      {6, 192, 0x7f800000},
      {8, 194, 0x00000001},
  }};
  const auto hidden = std::span(fixture.hidden).first(2 * hidden_bytes);
  const auto partial = std::span(fixture.partial).first(2 * partial_bytes);
  const OwnerMetrics metrics{1, expert_block_bytes, 2, 0, 0};
  const auto request_bytes = encode_request(routes, 2, hidden, fixture.body);
  require(request_bytes != 0, "raw weight bit fixture rejected");
  std::array<Route, maximum_routes> storage{};
  RequestView request;
  require(decode_request(std::span(fixture.body).first(request_bytes), 2,
                         routes.size(), 1, storage, request) &&
              std::equal(routes.begin(), routes.end(), storage.begin()),
          "NaN/negative-zero/infinity weight bits changed");
  const auto result_bytes =
      encode_result(routes, 2, metrics, partial, fixture.body);
  require(result_bytes != 0, "valid unique metrics rejected");

  for (const auto tokens : {0u, 17u, std::numeric_limits<std::uint32_t>::max()}) {
    require(encode_request(routes, tokens, hidden, fixture.body) == 0 &&
                encode_result(routes, tokens, metrics, partial, fixture.body) == 0,
            "invalid token count encoded");
  }
  require(encode_request(routes, 2, std::span(hidden).first(hidden.size() - 1),
                         fixture.body) == 0 &&
              encode_result(routes, 2, metrics,
                            std::span(partial).first(partial.size() - 1),
                            fixture.body) == 0,
          "short tensor encoded");

  for (unsigned issue = 0; issue < 5; ++issue) {
    auto bad = routes;
    if (issue == 0) bad[1].ordinal = bad[0].ordinal;
    if (issue == 1) std::swap(bad[0], bad[1]);
    if (issue == 2) bad[3].ordinal = 12;
    if (issue == 3) bad[1].expert_id = bad[0].expert_id;
    if (issue == 4) bad[3].expert_id = 384;
    fixture.body.fill(std::byte{0x5a});
    require(encode_request(bad, 2, hidden, fixture.body) == 0 &&
                encode_result(bad, 2, metrics, partial, fixture.body) == 0 &&
                std::all_of(fixture.body.begin(), fixture.body.end(),
                            [](std::byte value) {
                              return value == std::byte{0x5a};
                            }),
            "invalid route encoded or changed destination");
  }

  const auto good_request = encode_request(routes, 2, hidden, fixture.body);
  require(good_request != 0, "request fixture rebuild");
  auto reject_request = [&](std::span<const std::byte> body, std::uint32_t count,
                            std::uint32_t owner) {
    RequestView sentinel{{storage.data(), 1}, body.first(std::min<std::size_t>(1, body.size()))};
    const auto before = sentinel;
    const auto saved_storage = storage;
    require(!decode_request(body, 2, count, owner, storage, sentinel) &&
                storage == saved_storage &&
                same_span(sentinel.routes, before.routes) &&
                same_span(sentinel.hidden, before.hidden),
            "invalid request decoded or changed view");
  };
  reject_request(std::span(fixture.body).first(good_request - 1), routes.size(), 1);
  reject_request(std::span(fixture.body).first(good_request), routes.size(), 0);
  reject_request(std::span(fixture.body).first(good_request), 13, 1);
  reject_request(std::span(fixture.body).first(good_request), routes.size(), 2);
  put_be(fixture.body, 12, 0, 4);
  reject_request(std::span(fixture.body).first(good_request), routes.size(), 1);

  const auto good_result = encode_result(routes, 2, metrics, partial, fixture.body);
  require(good_result != 0, "result fixture rebuild");
  ResultView result{{91, 92, 93, 94, 95},
                    std::span(fixture.body).first(1)};
  const auto old_result = result;
  require(!decode_result(std::span(fixture.body).first(good_result - 1), 2,
                         routes, result) &&
              result.metrics == old_result.metrics &&
              same_span(result.partial, old_result.partial),
          "short result decoded or changed view");
  fixture.body[44] ^= std::byte{1};
  require(!decode_result(std::span(fixture.body).first(good_result), 2, routes,
                         result),
          "wrong echoed Expert decoded");
  require(encode_result(routes, 2, metrics, partial, fixture.body) == good_result,
          "result fixture restore");
  put_be(fixture.body, 0, 4, 8);
  require(!decode_result(std::span(fixture.body).first(good_result), 2, routes,
                         result),
          "per-route rather than unique-Expert metrics decoded");

  for (const OwnerMetrics bad : {
           OwnerMetrics{4, 4 * expert_block_bytes, 0, 0, 0},
           OwnerMetrics{1, expert_block_bytes - 1, 2, 0, 0},
           OwnerMetrics{1, expert_block_bytes, 1, 0, 0},
       })
    require(encode_result(routes, 2, bad, partial, fixture.body) == 0,
            "invalid unique-Expert metrics encoded");
}

void aliases() {
  BatchFixture fixture;
  const std::array<Route, 2> routes{{
      {0, 192, 0x3f000000},
      {1, 193, 0x3f800000},
  }};
  const OwnerMetrics metrics{0, 0, 2, 0, 0};
  const auto hidden = std::span(fixture.hidden).first(hidden_bytes);
  const auto partial = std::span(fixture.partial).first(partial_bytes);

  require(encode_request(routes, 1,
                         std::span(fixture.body).first(hidden_bytes),
                         fixture.body) == 0 &&
              encode_result(routes, 1, metrics,
                            std::span(fixture.body).first(partial_bytes),
                            fixture.body) == 0,
          "aliased tensor encoded");
  struct RouteAlias {
    std::array<Route, 2> routes;
    std::array<std::byte, 21'000> tail{};
  } route_alias{routes};
  const auto saved_routes = route_alias.routes;
  require(encode_request(route_alias.routes, 1, hidden,
                         std::as_writable_bytes(std::span(&route_alias, 1))) == 0 &&
              route_alias.routes == saved_routes,
          "aliased Route metadata encoded");
  struct MetricAlias {
    OwnerMetrics metrics;
    std::array<std::byte, 21'000> tail{};
  } metric_alias{metrics};
  const auto saved_metrics = metric_alias.metrics;
  require(encode_result(routes, 1, metric_alias.metrics, partial,
                        std::as_writable_bytes(std::span(&metric_alias, 1))) == 0 &&
              metric_alias.metrics == saved_metrics,
          "aliased metrics encoded");

  const auto bytes = encode_request(routes, 1, hidden, fixture.body);
  require(bytes != 0, "alias request fixture");
  RequestView request;
  std::array<Route, 900> overlapping{};
  std::memcpy(overlapping.data(), fixture.body.data(), bytes);
  const auto overlapping_body = std::as_bytes(std::span(overlapping)).first(bytes);
  require(!decode_request(overlapping_body, 1, routes.size(), 1, overlapping,
                          request),
          "body/storage overlap decoded");

  struct ResultAlias {
    std::array<std::byte, 56> metadata{};
    ResultView view;
    std::array<std::byte, partial_bytes - sizeof(ResultView)> tail{};
  } result_alias{};
  static_assert(sizeof(result_alias) == metric_bytes + 16 + partial_bytes);
  const auto result_bytes = encode_result(routes, 1, metrics, partial,
                                          std::as_writable_bytes(
                                              std::span(&result_alias, 1)));
  require(result_bytes == sizeof(result_alias), "result alias fixture");
  result_alias.view = {metrics, partial};
  const auto before = result_alias.view;
  require(!decode_result(std::as_bytes(std::span(&result_alias, 1)), 1, routes,
                         result_alias.view) &&
              result_alias.view.metrics == before.metrics &&
              same_span(result_alias.view.partial, before.partial),
          "body/result-view overlap decoded or changed view");
}

FrameHeader header(MessageKind kind, std::uint32_t tokens = 0,
                   std::uint32_t routes = 0) {
  FrameHeader result;
  result.kind = kind;
  result.deployment.fill(std::byte{0x19});
  result.connection.fill(std::byte{0x37});
  result.sequence = 0x1234567890abcdef;
  result.session_id = 0x2134567890abcdef;
  result.position = 4096;
  result.owner = 1;
  result.node = 11;
  result.domain = 7;
  result.tokens = tokens;
  result.route_count = routes;
  return result;
}

ReceivedFrame reply(const FrameHeader& request, MessageKind kind) {
  ReceivedFrame result{IoStatus::success, request, 0};
  result.header.kind = kind;
  if (kind == MessageKind::result)
    result.payload_bytes = metric_bytes +
                           static_cast<std::size_t>(request.route_count) * 8 +
                           static_cast<std::size_t>(request.tokens) * partial_bytes;
  return result;
}

void responses() {
  for (const auto routes : {0u, 1u, 96u}) {
    const auto tokens = routes == 96 ? 16u : 1u;
    const auto request = header(MessageKind::execute, tokens, routes);
    require(response_matches(request, reply(request, MessageKind::result),
                             MessageKind::result),
            "valid result identity rejected");
  }
  for (const auto& pair : {
           std::pair{MessageKind::hello, MessageKind::ready},
           std::pair{MessageKind::close, MessageKind::close},
       }) {
    const auto request = header(pair.first);
    require(response_matches(request, reply(request, pair.second), pair.second),
            "valid control identity rejected");
  }

  const auto request = header(MessageKind::execute, 2, 4);
  const auto good = reply(request, MessageKind::result);
  auto reject = [&](const ReceivedFrame& response) {
    require(!response_matches(request, response, MessageKind::result),
            "bad response identity accepted");
  };
  auto bad = good;
  ++bad.payload_bytes;
  reject(bad);
  bad = good;
  ++bad.header.sequence;
  reject(bad);
  bad = good;
  bad.status = IoStatus::authentication_failed;
  reject(bad);
  bad = good;
  bad.header.kind = MessageKind::ready;
  reject(bad);

  for (const auto tokens : {0u, 17u}) {
    const auto invalid = header(MessageKind::execute, tokens, 0);
    require(!response_matches(invalid, reply(invalid, MessageKind::result),
                              MessageKind::result),
            "invalid response token bound accepted");
  }
  for (const auto routes : {7u, 97u}) {
    const auto invalid = header(MessageKind::execute, 1, routes);
    require(!response_matches(invalid, reply(invalid, MessageKind::result),
                              MessageKind::result),
            "invalid response route bound accepted");
  }
  auto invalid_owner = header(MessageKind::execute, 1, 0);
  invalid_owner.owner = 2;
  require(!response_matches(invalid_owner,
                            reply(invalid_owner, MessageKind::result),
                            MessageKind::result),
          "invalid owner accepted");
}

void identity_round_trip() {
  std::array<std::byte, identity_bytes> encoded{};
  require(encode_identity(nvfp4_identity, encoded) == identity_bytes,
          "NVFP4 route identity encoded");
  RouteWireIdentity decoded{};
  require(decode_identity(encoded, decoded) && decoded == nvfp4_identity,
          "NVFP4 route identity decoded");
  encoded[3] = std::byte{0};
  require(!decode_identity(encoded, decoded),
          "route identity schema downgrade accepted");
  auto bad = nvfp4_identity;
  bad.layout_sha256[0] = std::byte{0};
  require(!validate_identity(bad), "route identity digest mismatch accepted");

  const std::array<Route, 1> routes{{{0, 192, 0}}};
  std::array<std::byte, partial_bytes> partial{};
  std::array<std::byte, metric_bytes + 8 + partial_bytes> body{};
  const OwnerMetrics metrics{1, nvfp4_identity.block_bytes, 0, 0, 0};
  const auto bytes = encode_result(routes, 1, metrics, partial, body,
                                   nvfp4_identity);
  require(bytes == body.size(), "NVFP4 metrics result encoded");
  ResultView result{};
  require(decode_result(std::span(body), 1, routes, result, nvfp4_identity) &&
              result.metrics == metrics,
          "NVFP4 metrics result decoded");
}

}  // namespace

int main() {
  require(validate_identity(legacy_identity), "legacy identity rejected");
  require(validate_identity(nvfp4_identity), "NVFP4 identity rejected");
  require(validate_metrics(OwnerMetrics{1, 19'910'656, 0, 0, 0}, 1,
                           nvfp4_identity), "NVFP4 metric geometry rejected");
  known_bytes();
  round_trip(1);
  round_trip(2);
  round_trip(16);
  no_work();
  owner_boundaries();
  malformed();
  aliases();
  responses();
  identity_round_trip();
  std::puts("DeepSeek V4.1 route wire: BE metadata, opaque tensors, C1/C2/C16, no-work, bounds/alias/identity PASS");
}

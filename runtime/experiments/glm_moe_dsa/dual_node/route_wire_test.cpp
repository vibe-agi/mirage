#include "route_wire.hpp"
#include "shared_result_wire.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

namespace {
bool count_allocations = false;
std::size_t allocations = 0;
void* allocate(std::size_t bytes, std::size_t alignment = 0) {
  if (count_allocations) ++allocations;
  void* pointer = nullptr;
  if (alignment == 0) pointer = std::malloc(bytes == 0 ? 1 : bytes);
  else if (::posix_memalign(&pointer, alignment, bytes == 0 ? 1 : bytes) != 0)
    pointer = nullptr;
  if (!pointer) throw std::bad_alloc();
  return pointer;
}
}  // namespace

void* operator new(std::size_t bytes) { return allocate(bytes); }
void* operator new[](std::size_t bytes) { return allocate(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  return allocate(bytes, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) {
  return allocate(bytes, static_cast<std::size_t>(alignment));
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

namespace {
using namespace mirage::experiments::glm_moe_dsa::dual_node;
using namespace mirage::expert_transport;
constexpr std::uint64_t block_bytes = 38'043'648;

void require(bool condition, const char* message) {
  if (!condition) {
    std::fprintf(stderr, "route_wire test: %s\n", message);
    std::exit(1);
  }
}

bool same_metrics(const OwnerMetrics& a, const OwnerMetrics& b) {
  return a.filesystem_reads == b.filesystem_reads &&
         a.filesystem_bytes == b.filesystem_bytes && a.hit_experts == b.hit_experts &&
         a.acquire_ns == b.acquire_ns && a.compute_readback_ns == b.compute_readback_ns;
}

RequestView request_sentinel() {
  RequestView value;
  value.count = 99;
  value.routes[3] = {37, 42};
  return value;
}

void reject_request(std::span<const std::byte> body, std::uint32_t count,
                    std::uint32_t owner = 2, std::uint32_t owners = 3) {
  auto value = request_sentinel();
  value.hidden = body.first(std::min(body.size(), std::size_t{1}));
  const auto before = value;
  require(!decode_request(body, count, owner, owners, value), "invalid request accepted");
  require(value.count == before.count && value.routes == before.routes &&
              value.hidden.data() == before.hidden.data() &&
              value.hidden.size() == before.hidden.size(), "failed request changed view");
}

void reject_result(std::span<const std::byte> body, std::span<const Route> routes) {
  ResultView value{{91, 92, 93, 94, 95}, body.first(std::min(body.size(), std::size_t{1}))};
  const auto before = value;
  require(!decode_result(body, routes, value), "invalid result accepted");
  require(same_metrics(value.metrics, before.metrics) &&
              value.outputs.data() == before.outputs.data() &&
              value.outputs.size() == before.outputs.size(), "failed result changed view");
}

// Independent byte fixture writer: it does not call the production codec.
void overwrite_be(std::span<std::byte> bytes, std::size_t offset,
                  std::uint64_t value, std::size_t width) {
  for (std::size_t i = 0; i < width; ++i) {
    bytes[offset + width - 1 - i] = static_cast<std::byte>(value & 255);
    value >>= 8;
  }
}

struct Fixture {
  std::array<Route, 8> routes{{{7, 254}, {1, 2}, {6, 251}, {0, 5},
                              {5, 248}, {2, 8}, {4, 245}, {3, 11}}};
  std::array<std::byte, hidden_bytes> hidden{};
  std::array<std::byte, hidden_bytes * maximum_routes> outputs{};
  std::array<std::byte, shared_maximum_payload + 1> body{};

  Fixture() {
    for (std::size_t i = 0; i < hidden.size(); ++i)
      hidden[i] = static_cast<std::byte>((i * 37 + 255) & 255);
    for (std::size_t i = 0; i < outputs.size(); ++i)
      outputs[i] = static_cast<std::byte>((i * 53 + i / hidden_bytes) & 255);
  }
};

FrameHeader request_header(MessageKind kind);
ReceivedFrame reply(const FrameHeader& request, MessageKind kind);

void shared_result_round_trip() {
  Fixture f;
  std::array<std::byte, hidden_bytes> shared{};
  for (std::size_t i = 0; i < shared.size(); ++i)
    shared[i] = static_cast<std::byte>((i * 71 + 9) & 255);
  const OwnerMetrics metrics{3, 3 * block_bytes, 5, 17, 19};
  const auto bytes =
      encode_shared_result(f.routes, metrics, f.outputs, shared, f.body);
  require(bytes == maximum_payload + hidden_bytes,
          "shared result size differs");
  require(f.body[bytes] == std::byte{}, "shared result wrote past body");
  SharedResultView result;
  require(decode_shared_result(std::span(f.body).first(bytes), f.routes,
                               result),
          "valid shared result rejected");
  require(same_metrics(result.routed.metrics, metrics) &&
              result.routed.outputs.size() == f.outputs.size() &&
              std::memcmp(result.routed.outputs.data(), f.outputs.data(),
                          f.outputs.size()) == 0 &&
              result.shared.size() == shared.size() &&
              std::memcmp(result.shared.data(), shared.data(), shared.size()) ==
                  0,
          "shared result changed routed/shared bytes");

  auto sentinel = result;
  const auto before = sentinel;
  require(!decode_shared_result(std::span(f.body).first(bytes - 1), f.routes,
                                sentinel) &&
              sentinel.routed.outputs.data() == before.routed.outputs.data() &&
              sentinel.shared.data() == before.shared.data(),
          "failed shared decode changed output view");
  require(encode_shared_result(f.routes, metrics, f.outputs, {}, f.body) == 0 &&
              encode_shared_result(f.routes, metrics, f.outputs,
                                   std::span(shared).first(hidden_bytes - 1),
                                   f.body) == 0 &&
              encode_shared_result(
                  f.routes, metrics, f.outputs,
                  std::span(f.body).subspan(maximum_payload, hidden_bytes),
                  f.body) == 0,
          "invalid/overlapping shared result encoded");

  const auto request = request_header(MessageKind::execute);
  auto response = reply(request, MessageKind::result);
  require(!shared_response_matches(request, response, MessageKind::result),
          "ordinary response accepted as shared response");
  response.payload_bytes += hidden_bytes;
  require(shared_response_matches(request, response, MessageKind::result),
          "shared response identity rejected");
  ++response.payload_bytes;
  require(!shared_response_matches(request, response, MessageKind::result),
          "oversized shared response accepted");
}

void round_trips() {
  Fixture f;
  for (std::size_t count = 1; count <= maximum_routes; ++count) {
    const auto routes = std::span(f.routes).first(count);
    f.body.fill(std::byte{0x5a});
    auto bytes = encode_request(routes, f.hidden, f.body);
    require(bytes == count * 8 + hidden_bytes, "request size");
    require(f.body[bytes] == std::byte{0x5a}, "request wrote beyond encoded body");
    std::array<std::byte, 64> metadata{};
    for (std::size_t i = 0; i < count; ++i) {
      overwrite_be(metadata, i * 8, routes[i].ordinal, 4);
      overwrite_be(metadata, i * 8 + 4, routes[i].expert_id, 4);
    }
    require(std::memcmp(f.body.data(), metadata.data(), count * 8) == 0, "request BE order");
    require(std::memcmp(f.body.data() + count * 8, f.hidden.data(), hidden_bytes) == 0,
            "request changed BF16 bytes");
    RequestView request;
    require(decode_request(std::span(f.body).first(bytes), static_cast<std::uint32_t>(count),
                           2, 3, request), "N=3 request rejected");
    require(request.count == count && std::equal(routes.begin(), routes.end(), request.routes.begin()) &&
                request.hidden.data() == f.body.data() + count * 8 &&
                request.hidden.size() == hidden_bytes, "request view");
    require(decode_request(std::span(f.body).first(bytes), static_cast<std::uint32_t>(count),
                           0, 1, request), "N=1 request rejected");

    for (std::size_t reads = 0; reads <= count; ++reads) {
      const OwnerMetrics metrics{reads, reads * block_bytes, count - reads,
                                 0x0123456789abcdef, 0xfedcba9876543210};
      const auto outputs = std::span(f.outputs).first(count * hidden_bytes);
      f.body.fill(std::byte{0x5a});
      bytes = encode_result(routes, metrics, outputs, f.body);
      require(bytes == metric_bytes + count * (8 + hidden_bytes), "result size");
      require(f.body[bytes] == std::byte{0x5a}, "result wrote beyond encoded body");
      const std::array<std::uint64_t, 5> values{
          metrics.filesystem_reads, metrics.filesystem_bytes, metrics.hit_experts,
          metrics.acquire_ns, metrics.compute_readback_ns};
      std::array<std::byte, metric_bytes> expected{};
      for (std::size_t i = 0; i < values.size(); ++i)
        overwrite_be(expected, i * 8, values[i], 8);
      require(std::memcmp(f.body.data(), expected.data(), metric_bytes) == 0, "metrics BE order");
      require(std::memcmp(f.body.data() + metric_bytes, metadata.data(), count * 8) == 0,
              "result route order");
      ResultView result;
      require(decode_result(std::span(f.body).first(bytes), routes, result), "valid result rejected");
      require(same_metrics(result.metrics, metrics) && result.outputs.size() == outputs.size() &&
                  result.outputs.data() == f.body.data() + metric_bytes + count * 8 &&
                  std::memcmp(result.outputs.data(), outputs.data(), outputs.size()) == 0,
              "result changed metrics or BF16 bytes");
    }
  }
  for (const auto expert : {std::uint32_t{0}, std::uint32_t{255}}) {
    const std::array<Route, 1> route{{{7, expert}}};
    const auto bytes = encode_request(route, f.hidden, f.body);
    RequestView request;
    require(bytes != 0 && decode_request(std::span(f.body).first(bytes), 1, expert,
                                         std::numeric_limits<std::uint32_t>::max(), request),
            "full-domain or N>2 placement was hardcoded");
  }
}

void malformed_requests() {
  Fixture f;
  const auto bytes = encode_request(f.routes, f.hidden, f.body);
  auto body = std::span(f.body).first(bytes);
  reject_request({}, 8);
  reject_request(body, 0);
  reject_request(body, 9);
  reject_request(body, std::numeric_limits<std::uint32_t>::max());
  reject_request(body, 8, 0, 0);
  reject_request(body, 8, 3, 3);
  reject_request(body, 8, 0, 3);
  reject_request(body.first(bytes - 1), 8);
  reject_request(std::span(f.body).first(bytes + 1), 8);
  reject_request(body, 7);
  const auto pristine = f.body;
  for (const auto& [offset, value] : std::array<std::pair<std::size_t, std::uint32_t>, 6>{
           {{56, 8}, {60, 256}, {56, 7}, {60, 254}, {60, 12}, {60, 0xffffffff}}}) {
    f.body = pristine;
    overwrite_be(body, offset, value, 4);
    reject_request(body, 8);
  }
  f.body = pristine;
  auto invalid = f.routes;
  for (unsigned issue = 0; issue < 4; ++issue) {
    invalid = f.routes;
    if (issue == 0) invalid[7].ordinal = 8;
    if (issue == 1) invalid[7].expert_id = 256;
    if (issue == 2) invalid[7].ordinal = invalid[0].ordinal;
    if (issue == 3) invalid[7].expert_id = invalid[0].expert_id;
    require(encode_request(invalid, f.hidden, f.body) == 0, "invalid route encoded");
    require(encode_result(invalid, {0, 0, 8, 0, 0}, f.outputs, f.body) == 0,
            "invalid result route encoded");
    require(f.body == pristine, "invalid request partially wrote destination");
  }
  const std::array<Route, 9> nine{};
  require(encode_request({}, f.hidden, f.body) == 0 &&
              encode_request(nine, f.hidden, f.body) == 0 &&
              encode_request(f.routes, {}, f.body) == 0 &&
              encode_request(f.routes, std::span(f.hidden).first(hidden_bytes - 1), f.body) == 0 &&
              encode_request(f.routes, f.hidden, {}) == 0 &&
              encode_request(f.routes, f.hidden, body.first(bytes - 1)) == 0,
          "empty/incorrect-sized request encoded");
}

void malformed_results() {
  Fixture f;
  const OwnerMetrics metrics{3, 3 * block_bytes, 5, 0, 0};
  const auto bytes = encode_result(f.routes, metrics, f.outputs, f.body);
  auto body = std::span(f.body).first(bytes);
  const auto pristine = f.body;
  reject_result({}, f.routes);
  reject_result(body, {});
  reject_result(body.first(bytes - 1), f.routes);
  reject_result(f.body, f.routes);
  reject_result(body, std::span(f.routes).first(7));
  for (const auto& [offset, value] : std::array<std::pair<std::size_t, std::uint64_t>, 9>{
           {{0, 9}, {16, 9}, {0, 2}, {8, 3 * block_bytes - 1}, {8, 0},
            {0, 0xffffffffffffffff}, {8, 0xffffffffffffffff},
            {16, 0xffffffffffffffff}, {16, 4}}}) {
    f.body = pristine;
    overwrite_be(body, offset, value, 8);
    reject_result(body, f.routes);
  }
  for (const auto& [offset, value] : std::array<std::pair<std::size_t, std::uint32_t>, 5>{
           {{96, 8}, {100, 256}, {96, 7}, {100, 254}, {100, 14}}}) {
    f.body = pristine;
    overwrite_be(body, offset, value, 4);
    reject_result(body, f.routes);
  }
  f.body = pristine;
  for (std::size_t i = 0; i < 8; ++i)
    std::swap(f.body[metric_bytes + i], f.body[metric_bytes + 8 + i]);
  reject_result(body, f.routes);
  f.body = pristine;
  auto expected = f.routes;
  std::swap(expected[0], expected[1]);
  reject_result(body, expected);
  expected = f.routes;
  expected[7].expert_id = expected[0].expert_id;
  reject_result(body, expected);
  expected = f.routes;
  expected[7].ordinal = 8;
  reject_result(body, expected);
  auto bad_metrics = metrics;
  for (unsigned issue = 0; issue < 5; ++issue) {
    bad_metrics = metrics;
    if (issue == 0) bad_metrics.filesystem_reads = 9;
    if (issue == 1) bad_metrics.hit_experts = 9;
    if (issue == 2) --bad_metrics.hit_experts;
    if (issue == 3) --bad_metrics.filesystem_bytes;
    if (issue == 4) bad_metrics.filesystem_reads = std::numeric_limits<std::uint64_t>::max();
    require(encode_result(f.routes, bad_metrics, f.outputs, f.body) == 0, "bad metrics encoded");
    require(f.body == pristine, "invalid result partially wrote destination");
  }
  require(encode_result({}, metrics, f.outputs, f.body) == 0 &&
              encode_result(f.routes, metrics, {}, f.body) == 0 &&
              encode_result(f.routes, metrics, std::span(f.outputs).first(f.outputs.size() - 1), f.body) == 0 &&
              encode_result(f.routes, metrics, f.outputs, {}) == 0 &&
              encode_result(f.routes, metrics, f.outputs, body.first(bytes - 1)) == 0,
          "empty/incorrect-sized result encoded");
}

void overlapping_buffers() {
  Fixture f;
  const OwnerMetrics metrics{0, 0, 8, 0, 0};
  const auto before = f.body;
  for (std::size_t offset : {std::size_t{0}, std::size_t{1}, std::size_t{64}}) {
    require(encode_request(f.routes, std::span(f.body).subspan(offset, hidden_bytes), f.body) == 0,
            "request overlap accepted");
    require(encode_result(f.routes, metrics,
                           std::span(f.body).subspan(offset, f.outputs.size()), f.body) == 0,
            "result overlap accepted");
    require(f.body == before, "overlapping encode partially wrote destination");
  }
  require(encode_request(f.routes, std::span(f.body).first(hidden_bytes),
                           std::span(f.body).subspan(1)) == 0 &&
              encode_result(f.routes, metrics, std::span(f.body).first(f.outputs.size()),
                            std::span(f.body).subspan(1)) == 0,
          "reverse-direction overlap accepted");
  const auto request_bytes = f.routes.size() * 8 + hidden_bytes;
  auto adjacent_hidden = std::span(f.body).subspan(request_bytes, hidden_bytes);
  std::copy(f.hidden.begin(), f.hidden.end(), adjacent_hidden.begin());
  require(encode_request(f.routes, adjacent_hidden, std::span(f.body).first(request_bytes)) == request_bytes &&
              std::memcmp(adjacent_hidden.data(), f.hidden.data(), hidden_bytes) == 0,
          "non-overlapping adjacent buffers rejected or overwritten");
  // The byte view is over a real object representation, not an invalid forged span.
  struct RouteStorage {
    std::array<Route, 8> routes;
    std::array<std::byte, maximum_payload> tail{};
  } route_storage{f.routes};
  const auto route_destination = std::as_writable_bytes(std::span(&route_storage, 1));
  require(encode_request(route_storage.routes, f.hidden, route_destination) == 0 &&
              encode_result(route_storage.routes, metrics, f.outputs, route_destination) == 0,
          "route metadata overlap accepted");
  struct MetricStorage {
    OwnerMetrics metrics;
    std::array<std::byte, maximum_payload> tail{};
  } metric_storage{metrics};
  require(encode_result(f.routes, metric_storage.metrics, f.outputs,
                          std::as_writable_bytes(std::span(&metric_storage, 1))) == 0,
          "metric source overlap accepted");
  struct RequestStorage {
    RequestView view;
    std::array<std::byte, maximum_payload> tail{};
  } request_storage{request_sentinel()};
  const auto request_before = request_storage.view;
  require(!decode_request(std::as_bytes(std::span(&request_storage, 1)).first(8 + hidden_bytes),
                           1, 0, 1, request_storage.view), "request view/body overlap accepted");
  require(request_storage.view.routes == request_before.routes &&
              request_storage.view.count == request_before.count, "overlap changed request view");
  struct ResultStorage {
    ResultView view;
    std::array<std::byte, maximum_payload> tail{};
  } result_storage{{metrics, {}}};
  require(!decode_result(std::as_bytes(std::span(&result_storage, 1)).first(maximum_payload),
                          f.routes, result_storage.view), "result view/body overlap accepted");
  require(same_metrics(result_storage.view.metrics, metrics) && result_storage.view.outputs.empty(),
          "overlap changed result view");
}

FrameHeader request_header(MessageKind kind) {
  FrameHeader result;
  result.kind = kind;
  for (std::size_t i = 0; i < 32; ++i) {
    result.deployment[i] = static_cast<std::byte>(i);
    result.connection[i] = static_cast<std::byte>(i + 32);
  }
  result.sequence = 0x1234567890abcdef;
  result.session_id = 0x2134567890abcdef;
  result.position = 0x3124567890abcdef;
  result.owner = 13;
  result.node = 29;
  result.domain = 47;
  if (kind == MessageKind::execute) {
    result.tokens = 1;
    result.route_count = 8;
  }
  return result;
}

ReceivedFrame reply(const FrameHeader& request, MessageKind kind) {
  ReceivedFrame result{IoStatus::success, request, 0};
  result.header.kind = kind;
  if (kind == MessageKind::result)
    result.payload_bytes = metric_bytes + request.route_count * (8 + hidden_bytes);
  return result;
}

void response_identities() {
  for (std::uint32_t from = 0; from <= 6; ++from) {
    const auto request = request_header(static_cast<MessageKind>(from));
    for (std::uint32_t to = 0; to <= 6; ++to) {
      const auto kind = static_cast<MessageKind>(to);
      const auto response = reply(request, kind);
      const bool legal = (from == 1 && to == 2) || (from == 3 && to == 4) || (from == 5 && to == 5);
      require(response_matches(request, response, kind) == legal, "message-kind pair not strict");
    }
  }
  const auto request = request_header(MessageKind::execute);
  const auto response = reply(request, MessageKind::result);
  for (const auto kind : {MessageKind::ready, MessageKind::execute, static_cast<MessageKind>(99)}) {
    auto wrong = response;
    wrong.header.kind = kind;
    require(!response_matches(request, wrong, MessageKind::result), "actual response kind ignored");
  }
  for (std::size_t i = 0; i < 32; ++i) {
    auto wrong = response;
    wrong.header.deployment[i] ^= std::byte{1};
    require(!response_matches(request, wrong, MessageKind::result), "deployment byte ignored");
    wrong = response;
    wrong.header.connection[i] ^= std::byte{1};
    require(!response_matches(request, wrong, MessageKind::result), "connection byte ignored");
  }
  for (const auto member : {&FrameHeader::sequence, &FrameHeader::session_id, &FrameHeader::position}) {
    auto wrong = response;
    ++(wrong.header.*member);
    require(!response_matches(request, wrong, MessageKind::result), "u64 identity ignored");
  }
  for (const auto member : {&FrameHeader::owner, &FrameHeader::node, &FrameHeader::domain,
                            &FrameHeader::tokens, &FrameHeader::route_count}) {
    auto wrong = response;
    ++(wrong.header.*member);
    require(!response_matches(request, wrong, MessageKind::result), "u32 identity ignored");
  }
  for (unsigned status = 1; status <= 3; ++status) {
    auto wrong = response;
    wrong.header.status = static_cast<RemoteStatus>(status);
    require(!response_matches(request, wrong, MessageKind::result), "remote failure accepted");
    auto failed_request = request;
    failed_request.status = wrong.header.status;
    require(!response_matches(failed_request, wrong, MessageKind::result), "failed request accepted");
  }
  for (unsigned status = 1; status <= 7; ++status) {
    auto wrong = response;
    wrong.status = static_cast<IoStatus>(status);
    require(!response_matches(request, wrong, MessageKind::result), "unauthenticated transport accepted");
  }
  for (const auto bytes : {std::size_t{0}, response.payload_bytes - 1, response.payload_bytes + 1,
                           std::numeric_limits<std::size_t>::max()}) {
    auto wrong = response;
    wrong.payload_bytes = bytes;
    require(!response_matches(request, wrong, MessageKind::result), "result payload size ignored");
  }
  for (const auto kind : {MessageKind::hello, MessageKind::execute, MessageKind::close}) {
    const auto response_kind = kind == MessageKind::hello ? MessageKind::ready :
                               kind == MessageKind::execute ? MessageKind::result : MessageKind::close;
    for (std::uint32_t tokens : {0u, 1u, 2u, 0xffffffffu}) {
      for (std::uint32_t count : {0u, 1u, 8u, 9u, 0xffffffffu}) {
        auto input = request_header(kind);
        input.tokens = tokens;
        input.route_count = count;
        const auto output = reply(input, response_kind);
        const bool legal = kind == MessageKind::execute ? tokens == 1 && count >= 1 && count <= 8 :
                                                         tokens == 0 && count == 0;
        require(response_matches(input, output, response_kind) == legal, "message-shape combination not strict");
      }
    }
    auto input = request_header(kind);
    auto output = reply(input, response_kind);
    ++output.payload_bytes;
    require(!response_matches(input, output, response_kind), "extra response payload accepted");
  }
}
}  // namespace

int main() {
  count_allocations = true;
  round_trips();
  shared_result_round_trip();
  malformed_requests();
  malformed_results();
  overlapping_buffers();
  response_identities();
  count_allocations = false;
  require(allocations == 0, "codec or host checks allocated C++ heap storage");
  std::puts("route_wire: BE/opaque-byte round trips, N-owner validation, fail-closed bounds/metrics/identity/overlap and zero C++ allocations PASS");
}

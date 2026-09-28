// A single fresh-connection fault experiment. This entry point never constructs
// an OwnerExecutor or CUDA object; it reuses the frozen private harness helpers.
#define main d3_harness_unused_entry
#include "two_node_harness.cpp"
#undef main

namespace {
struct FaultConfig {
  std::string_view scenario;
  Config connection;
};

FaultConfig fault_arguments(int argc, char** argv) {
  require(argc >= 2, "usage: two_node_fault_client bad-mac|wrong-sequence|replay|truncated-payload KEY LOCAL_IP PEER_IP PORT DEPLOYMENT_SHA CONNECTION_SHA TIMEOUT_MS [REPLAY_HEAD_CAPTURE]");
  const std::string_view scenario = argv[1];
  const bool replay = scenario == "replay";
  require(replay || scenario == "bad-mac" || scenario == "wrong-sequence" || scenario == "truncated-payload",
          "unknown D3 fault case");
  require(argc == (replay ? 10 : 9), "only replay accepts and requires the pinned Head capture");
  // Reuse all frozen key/IP/port/digest/timeout argument positions and checks.
  // The unused activation/AOT operands are never opened by this client.
  char worker_role[] = "worker", unused[] = "unused";
  std::array<char*, 11> transport_argv{
      argv[0], worker_role, unused, unused, argv[2], argv[3], argv[4], argv[5], argv[6], argv[7], argv[8]};
  auto config = arguments(static_cast<int>(transport_argv.size()), transport_argv.data());
  config.head = true; config.activation = nullptr; config.bundle = nullptr;
  config.capture = replay ? argv[9] : nullptr;
  return {scenario, config};
}

struct LocalPair final {
  Fd writer, reader;
  LocalPair() : LocalPair(make()) {}
 private:
  static std::array<int, 2> make() {
    std::array<int, 2> pair{};
    require(::socketpair(AF_UNIX, SOCK_STREAM, 0, pair.data()) == 0, "local wire encoder socketpair failed");
    return pair;
  }
  explicit LocalPair(std::array<int, 2> pair) : writer(pair[0]), reader(pair[1]) {
    prepare(writer.value); prepare(reader.value);
    const int capacity = 64 * 1024;
    require(::setsockopt(writer.value, SOL_SOCKET, SO_SNDBUF, &capacity, sizeof(capacity)) == 0,
            "local wire encoder send capacity failed");
  }
};

// Obtain the exact wire bytes from the existing encoder, not a second copy of
// the protocol/HMAC implementation. The bounded request fits the local queue.
std::vector<std::byte> encoded_wire(const t::Digest& key, const t::FrameHeader& request,
                                   std::span<const std::byte> payload, t::Deadline deadline) {
  require(!payload.empty() && payload.size() <= d::hidden_bytes + 8 * d::maximum_routes,
          "fault encoder expects one bounded execute request");
  LocalPair pair;
  send(pair.writer.value, key, request, payload, deadline);
  std::vector<std::byte> wire(t::wire_header_bytes + payload.size());
  std::size_t done{};
  while (done < wire.size()) {
    live(deadline);
    const auto count = ::recv(pair.reader.value, wire.data() + done, wire.size() - done, MSG_DONTWAIT);
    if (count > 0) { done += static_cast<std::size_t>(count); continue; }
    if (count < 0 && errno == EINTR) continue;
    require(count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK), "local wire capture failed");
    wait_socket(pair.reader.value, POLLIN, deadline);
  }
  return wire;
}

// Deliberately malformed/truncated frames cannot use send_frame. This copies
// already encoded bytes only; no header, authentication, or tensor validation.
void send_wire(int fd, std::span<const std::byte> wire, t::Deadline deadline) {
  std::size_t done{};
  while (done < wire.size()) {
    live(deadline);
#if defined(__linux__)
    constexpr int flags = MSG_DONTWAIT | MSG_NOSIGNAL;
#else
    constexpr int flags = MSG_DONTWAIT; // prepare() sets SO_NOSIGPIPE on macOS.
#endif
    const auto count = ::send(fd, wire.data() + done, wire.size() - done, flags);
    if (count > 0) { done += static_cast<std::size_t>(count); continue; }
    if (count < 0 && errno == EINTR) continue;
    require(count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK), "fault bytes not fully sent");
    wait_socket(fd, POLLOUT, deadline);
  }
}

void require_empty_eof(int fd, t::Deadline deadline) {
  for (;;) {
    live(deadline);
    std::byte byte{};
    const auto count = ::recv(fd, &byte, 1, MSG_DONTWAIT);
    if (count == 0) return;
    require(count < 0, "fault was followed by response bytes: rejection FAILED");
    if (errno == EINTR) continue;
    require(errno == EAGAIN || errno == EWOULDBLOCK, "fault ended in an I/O error, not verified EOF");
    wait_socket(fd, POLLIN, deadline);
  }
}

Json run_fault(const FaultConfig& fault) {
  const auto& config = fault.connection;
  const auto startup = config.deadline();
  const auto key = read_key(config.key_file);
  std::array<d::Route, d::maximum_routes> selected{}; std::size_t selected_count{};
  for (std::size_t i = 0; i < expected_ids.size(); ++i)
    if (expected_ids[i] % 2 == 1)
      selected[selected_count++] = {static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(expected_ids[i])};
  require(selected_count == 2, "frozen p0 Worker route count differs");
  const auto routes = std::span(selected).first(selected_count);
  std::array<std::byte, d::hidden_bytes> hidden{};
  if (fault.scenario == "replay") {
    const auto raw = d::fixture::read_sequence(config.capture);
    const auto input = d::fixture::role(raw, "ffn_input"), ids = d::fixture::role(raw, "route_ids");
    require(input.size() == hidden.size() && ids.size() == sizeof(expected_ids), "pinned replay operand shape differs");
    std::array<std::int32_t, 8> actual_ids{}; std::memcpy(actual_ids.data(), ids.data(), ids.size());
    require(actual_ids == expected_ids, "pinned replay Router IDs differ");
    std::copy(input.begin(), input.end(), hidden.begin());
  }
  std::array<std::byte, d::maximum_payload> outgoing{}, incoming{};
  const auto bytes = d::encode_request(routes, hidden, outgoing);
  require(bytes != 0, "fault request encoding failed");
  const auto payload = std::span(outgoing).first(bytes);
  const auto sequence = fault.scenario == "wrong-sequence" ? 3U : 2U;
  const auto request = header(config, t::MessageKind::execute, sequence, static_cast<std::uint32_t>(routes.size()));
  auto wire = encoded_wire(key, request, payload, startup);
  if (fault.scenario == "bad-mac") wire[t::wire_header_bytes - 1] ^= std::byte{1};
  auto socket = connection(config, startup);
  const auto hello = header(config, t::MessageKind::hello, 1);
  send(socket.value, key, hello, {}, startup);
  require(d::response_matches(hello, receive(socket.value, key, incoming, startup), t::MessageKind::ready),
          "fault client did not complete the original authenticated handshake");

  Json result{{"kind", "private-two-node-routed-fault-client"}, {"schema_version", 1},
      {"case", fault.scenario}, {"deployment", hex(config.deployment)}, {"connection", hex(config.connection)},
      {"local_ip", config.local_text}, {"peer_ip", config.peer_text}, {"port", config.port},
      {"timeout_ms", config.timeout_ms}, {"layer", layer}, {"position", 0},
      {"handshake_completed", true}, {"valid_results_before_fault", 0},
      {"fault_sequence", request.sequence}, {"request_payload_bytes", bytes},
      {"client_gpu_executed", false}, {"full_model_executed", false}, {"full_layer", false},
      {"worker_nonexecution_verified", false}, {"worker_terminal_evidence_required", true}};
  if (fault.scenario == "replay") {
    const auto deadline = config.deadline();
    send(socket.value, key, request, payload, deadline);
    const auto response = receive(socket.value, key, incoming, deadline);
    require(d::response_matches(request, response, t::MessageKind::result), "first valid result identity/shape differs");
    d::ResultView first;
    require(d::decode_result(std::span(incoming).first(response.payload_bytes), routes, first),
            "first valid result routes/metrics/tensor capacity differ");
    cache_gate(first.metrics, routes.size(), true);
    result["valid_results_before_fault"] = 1;
    result["first_result"] = {{"sequence", response.header.sequence}, {"payload_bytes", response.payload_bytes},
        {"metrics", metrics(first.metrics)}, {"local_outputs_sha256", mirage::detail::sha256_hex(first.outputs)},
        {"input_sha256", mirage::detail::sha256_hex(hidden)}, {"capture_sha256", d::fixture::sequence_sha}};
  }
  const auto deadline = config.deadline();
  const auto sent = fault.scenario == "truncated-payload" ? t::wire_header_bytes + bytes / 2 : wire.size();
  send_wire(socket.value, std::span(wire).first(sent), deadline);
  if (fault.scenario == "truncated-payload")
    require(::shutdown(socket.value, SHUT_WR) == 0, "truncated request write-half shutdown failed");
  require_empty_eof(socket.value, deadline);
  result["sent_fault_wire_bytes"] = sent;
  result["write_half_closed"] = fault.scenario == "truncated-payload";
  result["post_fault_response_bytes"] = 0;
  result["peer_eof_observed"] = true;
  result["client_rejection_gate_passed"] = true;
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const auto config = fault_arguments(argc, argv);
    struct sigaction action{}; action.sa_handler = cancel_handler;
    require(sigemptyset(&action.sa_mask) == 0 && ::sigaction(SIGINT, &action, nullptr) == 0 &&
            ::sigaction(SIGTERM, &action, nullptr) == 0, "fault client cancellation handler failed");
    const auto result = run_fault(config);
    std::cout << result.dump(2) << '\n'; return 0;
  } catch (const std::exception& error) {
    std::cerr << "D3 fault client: " << error.what() << '\n'; return 1;
  }
}

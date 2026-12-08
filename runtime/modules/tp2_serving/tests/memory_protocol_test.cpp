// Real authenticated TCP frames: only the peer's policy/model are substituted.
#include "session_replica.hpp"
#include "pipeline_serving.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cassert>
#include <chrono>
#include <exception>
#include <iostream>
#include <optional>
#include <thread>

namespace tp2 = mirage::tp2_serving;
namespace wire = mirage::expert_transport;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

namespace mirage::tp2_serving {
struct SessionLinkTestAccess {
  static std::unique_ptr<SessionLink> attach(const EndpointConfig& config, std::uint32_t rank, int fd) {
    return std::unique_ptr<SessionLink>(new SessionLink(config, rank, fd));
  }
};
} // namespace mirage::tp2_serving

namespace {
struct States {
  std::size_t active() const { return 0; }
  std::size_t slot_count() const { return 1; }
  std::uint64_t capacity(std::size_t) const { return 100; }
  bool lost(std::size_t) const { return false; }
  std::uint64_t best(std::size_t, std::uint64_t) const { return 0; }
  enum class Kind { periodic };
  std::optional<Kind> wanted(std::uint64_t) const { return std::nullopt; }
};

tp2::ReplicaHooks hooks() {
  tp2::ReplicaHooks result;
  result.position = [] { return 23; };
  result.poisoned = [] { return false; };
  result.step = [](std::int64_t, bool) { return -1; };
  return result;
}

struct Listener {
  int fd{::socket(AF_INET, SOCK_STREAM, 0)};
  std::uint16_t port{};
  Listener() {
    assert(fd >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    assert(::listen(fd, 1) == 0);
    socklen_t size = sizeof(address);
    assert(::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &size) == 0);
    port = ntohs(address.sin_port);
    assert(port > 1024);
  }
  ~Listener() { if (fd >= 0) ::close(fd); }
};

// The fixture owns real localhost TCP sockets; the private seam only skips
// production address establishment, never framing, authentication or direction.
struct TcpPair {
  Listener listener;
  int client{::socket(AF_INET, SOCK_STREAM, 0)}, server{-1};
  TcpPair() {
    assert(client >= 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(listener.port);
    assert(::connect(client, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0);
    server = ::accept(listener.fd, nullptr, nullptr);
    assert(server >= 0 && wire::prepare_socket(client) && wire::prepare_socket(server));
  }
  ~TcpPair() { ::close(client); if (server >= 0) ::close(server); }
};

tp2::EndpointConfig config(std::uint16_t port) {
  tp2::EndpointConfig result{{"127.0.0.1", "127.0.0.1", static_cast<std::uint16_t>(port - 1)}};
  result.key.fill(std::byte{0x31});
  result.deployment.fill(std::byte{0x42});
  result.connection.fill(std::byte{0x53});
  return result;
}

void tcp_fault(const std::string& fault) {
  TcpPair pair;
  const auto endpoint = config(pair.listener.port);
  std::exception_ptr error;
  std::thread peer([&] {
    const int fd = pair.server;
    try {
      std::atomic_bool cancelled{false};
      std::array<std::int64_t, 8> buffer{};
      constexpr wire::FrameLimits limits{sizeof(buffer), 0, 0};
      const int rounds = fault == "replay" ? 2 : 1;
      for (int round = 0; round < rounds; ++round) {
        const auto request = wire::receive_frame(fd, endpoint.key,
            std::as_writable_bytes(std::span(buffer)), limits, Clock::now() + 2s, cancelled);
        assert(request.status == wire::IoStatus::success && request.payload_bytes == 0);
        assert(request.header.sequence == 16U + round && request.header.domain == 0 &&
               request.header.owner == tp2::session_health && request.header.position == 23);
        if (fault == "closed") break;
        wire::FrameHeader reply{wire::MessageKind::execute, endpoint.deployment, endpoint.connection,
                               16, 0, 23, tp2::session_health_reply, 0,
                               tp2::session_reply_domain | 3U, 0, 0, wire::RemoteStatus::success};
        std::vector<std::int64_t> words{10LL << 30, 0, 0};
        if (fault == "direction") reply.domain = 3;
        if (fault == "domain_count") reply.domain = tp2::session_reply_domain | 4U;
        if (fault == "sequence") reply.sequence = 17;
        if (fault == "position") reply.position = 24;
        if (fault == "deployment") reply.deployment[0] ^= std::byte{1};
        if (fault == "connection") reply.connection[0] ^= std::byte{1};
        if (fault == "session") reply.session_id = 1;
        if (fault == "opcode") reply.owner = tp2::session_run;
        if (fault == "flags") reply.node = 1;
        if (fault == "kind") reply.kind = wire::MessageKind::result;
        if (fault == "short") words.pop_back();
        if (fault == "long") words.push_back(0);
        if (fault == "negative") words[0] = -1;
        if (fault == "refuse") words[1] = 2;
        if (fault == "cancel") words[2] = -1;
        auto key = endpoint.key;
        if (fault == "authentication") key[0] ^= std::byte{1};
        assert(wire::send_frame(fd, key, reply, std::as_bytes(std::span(words)),
                               limits, Clock::now() + 2s, cancelled) == wire::IoStatus::success);
      }
    } catch (...) { error = std::current_exception(); }
    ::shutdown(fd, SHUT_RDWR);
  });
  bool failed = false;
  const auto start = Clock::now();
  {
    auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
    States states;
    tp2::SessionReplica<States> replica(states, link.get(), hooks());
    try {
      if (fault == "replay") {
        const auto healthy = replica.peer_memory();
        assert(healthy && healthy->available == 10ULL << 30 && !healthy->refuse && !healthy->cancel);
      }
      static_cast<void>(replica.peer_memory());
    } catch (const std::runtime_error&) { failed = true; }
    assert(replica.position() == 23 && replica.steps() == 0);
  }
  peer.join();
  if (error) std::rethrow_exception(error);
  assert(failed && Clock::now() - start < 5s);
  std::cout << "authenticated TCP rejected " << fault << '\n';
}

void tcp_roundtrip() {
  TcpPair pair;
  const auto endpoint = config(pair.listener.port);
  std::exception_ptr error;
  std::thread worker([&] {
    try {
      auto link = tp2::SessionLinkTestAccess::attach(endpoint, 1, pair.server);
      for (int i = 0; i < 3; ++i) {
        const auto command = link->receive();
        assert(command.opcode == tp2::session_health && command.position == 23 && command.values.empty());
        const std::array<std::int64_t, 3> words{(10LL - i) << 30, 0, 0};
        link->reply(tp2::session_health_reply, 0, command.position, words);
        const auto next = link->receive();
        assert(next.opcode == tp2::session_checkpoint && next.position == 23);
      }
    } catch (...) { error = std::current_exception(); }
  });
  {
    auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
    States states;
    tp2::SessionReplica<States> replica(states, link.get(), hooks());
    for (int i = 0; i < 3; ++i) {
      const auto health = replica.peer_memory();
      assert(health && health->available == static_cast<std::uint64_t>(10 - i) << 30);
      link->send(tp2::session_checkpoint, 0, 23, {});
    }
    assert(replica.steps() == 0 && replica.position() == 23);
  }
  worker.join();
  if (error) std::rethrow_exception(error);
}

// Real SessionReplica negotiation and dispatch over authenticated TCP.
struct BankStates {
  enum class Kind { periodic };
  std::vector<std::uint64_t> positions, generations;
  explicit BankStates(std::size_t count=2):positions(count),generations(count,(1ULL<<63)+7) {}
  std::size_t selected{};
  std::size_t active() const { return selected; }
  std::size_t slot_count() const { return positions.size(); }
  std::uint64_t capacity(std::size_t) const { return 100; }
  bool lost(std::size_t) const { return false; }
  std::uint64_t best(std::size_t, std::uint64_t) const { return 0; }
  // This scalar fixture has no checkpoint storage and never requests one.
  std::size_t checkpoint_limit(std::size_t) const { return 0; }
  std::optional<Kind> wanted(std::uint64_t) const { return std::nullopt; }
  std::uint64_t next_boundary(std::uint64_t, std::uint64_t to) const { return to; }
  void checkpoint(Kind) {}
  void select(std::size_t slot) { selected = slot; }
  void reset(std::size_t slot, bool) { selected = slot; positions[slot] = 0; ++generations[slot]; }
  void restore(std::uint64_t) { reset(selected, false); }
  void fork(std::size_t target, std::size_t, std::uint64_t) { reset(target, false); }
};
tp2::ReplicaHooks bank_hooks(BankStates& states) {
  auto result = hooks();
  result.position = [&] { return states.positions[states.active()]; };
  result.state_snapshot = [&](std::size_t slot) {
    return tp2::ReplicaStateSnapshot{states.generations[slot], states.positions[slot], states.capacity(slot)};
  };
  result.step = [&](std::int64_t token, bool want) {
    ++states.positions[states.active()]; return want ? token + 1 : -1;
  };
  return result;
}

void tcp_bank_roundtrip(std::size_t count) {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  BankStates hs(count), ws(count); std::exception_ptr error; std::uint64_t proof{};
  std::ostringstream log;
  tp2::MemoryGuard guard({}, "worker", log, [] { return 10ULL << 30; });
  std::thread worker([&] {
    try {
      auto link = tp2::SessionLinkTestAccess::attach(endpoint, 1, pair.server);
      tp2::SessionReplica<BankStates> replica(ws, nullptr, bank_hooks(ws));
      proof = replica.follow(*link, &guard);
    } catch (...) { error = std::current_exception(); ::shutdown(pair.server, SHUT_RDWR); }
  });
  try {
    auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
    tp2::SessionReplica<BankStates> replica(hs, link.get(), bank_hooks(hs));
    replica.negotiate();
    for (std::size_t i = 0; i < 8; ++i)
      assert(replica.run(i % count, std::array<std::int64_t, 1>{7}, true, {}) == 8);
    assert(replica.peer_memory()->available == 10ULL << 30);
    replica.reset(count-1); replica.close();
  } catch (...) { ::shutdown(pair.client, SHUT_RDWR); worker.join(); throw; }
  worker.join(); if (error) std::rethrow_exception(error);
  assert(proof == 8 && hs.positions == ws.positions && hs.generations == ws.generations);
}

// D2: a verify span of resident_protocol::max_verify_rows (16) rows over
// authenticated TCP: the leader's VERIFY carries 16 rows (within the frame's
// committed bound, max_run_tokens), the follower replays it, a HEALTH probe
// runs at the provisional position, the accepted rows are served without a
// forward and the COMMIT keeps them; both ranks end at the same position.
// `narrow`: the follower's hooks keep the 8-row cap (an older binary), so the
// first wider VERIFY fails closed on both sides.
struct VerifyStates : BankStates {
  using BankStates::BankStates;
  std::size_t pending{};
};
tp2::ReplicaHooks verify_hooks(VerifyStates& states, std::size_t verify_rows) {
  auto result = bank_hooks(states);
  constexpr auto rows = tp2::resident_protocol::max_verify_rows;
  result.max_run_tokens = rows;  // the resident frame's committed bound covers the span
  result.chunk = [&states](std::span<const std::int64_t> tokens) {
    states.positions[states.active()] += tokens.size();
  };
  result.max_verify_rows = verify_rows;
  result.verify = [&states](std::span<const std::int64_t> inputs, const std::optional<tp2::SamplingWords>&) {
    states.pending = inputs.size();
    states.positions[states.active()] += inputs.size();
    std::vector<std::int64_t> drawn;
    for (const auto token : inputs) drawn.push_back(token + 1);  // row j accepts input j + 1
    return drawn;
  };
  result.commit = [&states](std::size_t accepted) {
    states.positions[states.active()] -= states.pending - accepted;
    states.pending = 0;
  };
  return result;
}
void tcp_verify_roundtrip(bool narrow) {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  constexpr auto rows = tp2::resident_protocol::max_verify_rows;
  VerifyStates hs(2), ws(2); std::exception_ptr error; std::uint64_t proof{};
  bool follower_failed = false, leader_failed = false;
  // The HEALTH probe below needs the follower's memory guard (as tcp_bank_roundtrip).
  std::ostringstream log;
  tp2::MemoryGuard guard({}, "worker", log, [] { return 10ULL << 30; });
  std::thread worker([&] {
    try {
      auto link = tp2::SessionLinkTestAccess::attach(endpoint, 1, pair.server);
      tp2::SessionReplica<VerifyStates> replica(ws, nullptr, verify_hooks(ws, narrow ? 8 : rows));
      proof = replica.follow(*link, &guard);
    } catch (const std::runtime_error& failure) {
      follower_failed = true;
      if (!narrow) std::cerr << "tcp verify roundtrip follower: " << failure.what() << '\n';
      ::shutdown(pair.server, SHUT_RDWR);
    } catch (...) { error = std::current_exception(); ::shutdown(pair.server, SHUT_RDWR); }
  });
  try {
    auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
    tp2::SessionReplica<VerifyStates> replica(hs, link.get(), verify_hooks(hs, rows));
    replica.negotiate();
    std::vector<std::int64_t> inputs(rows);
    for (std::size_t i = 0; i < rows; ++i) inputs[i] = static_cast<std::int64_t>(7 + i);
    assert(replica.verify(0, inputs, std::nullopt) == 8 && hs.positions[0] == rows);
    // The probe while the 16 rows are provisional (the narrow follower died
    // on the VERIFY: its reply never comes and the link fails).
    assert(replica.peer_memory()->available == 10ULL << 30);
    for (std::size_t i = 1; i < rows; ++i) {
      const auto served = replica.take_pending(0, inputs[i]);
      assert(served && *served == inputs[i] + 1);
    }
    replica.resolve();
    assert(hs.positions[0] == rows && replica.steps() == 1);
    replica.close();
  } catch (const std::runtime_error& failure) {
    leader_failed = true;
    if (!narrow) std::cerr << "tcp verify roundtrip leader: " << failure.what() << '\n';
    ::shutdown(pair.client, SHUT_RDWR);
  } catch (...) { ::shutdown(pair.client, SHUT_RDWR); worker.join(); throw; }
  worker.join(); if (error) std::rethrow_exception(error);
  if (narrow) {
    assert(leader_failed && follower_failed);
    std::cout << "tcp 16-row verify refused by an 8-row follower on both sides\n";
    return;
  }
  assert(!leader_failed && !follower_failed && proof == 1 && hs.positions == ws.positions &&
         hs.positions[0] == rows && hs.pending == 0 && ws.pending == 0);
  std::cout << "tcp 16-row verify roundtrip\n";
}

// G1: SessionLink::pending over real sockets: false while idle, true once a
// frame is queued (and receive() returns it), true after the peer shut down
// (and receive() fails).
void tcp_pending() {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  auto leader = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
  auto follower = tp2::SessionLinkTestAccess::attach(endpoint, 1, pair.server);
  const auto start = Clock::now();
  assert(!follower->pending(50ms) && Clock::now() - start >= 40ms && Clock::now() - start < 2s);
  leader->send(tp2::session_checkpoint, 0, 23, std::array<std::int64_t, 1>{1});
  assert(follower->pending(500ms));
  const auto command = follower->receive();
  assert(command.opcode == tp2::session_checkpoint && command.position == 23 && command.values.size() == 1);
  assert(!follower->pending(0ms));
  ::shutdown(pair.client, SHUT_RDWR);
  assert(follower->pending(500ms));
  bool failed = false;
  try { static_cast<void>(follower->receive()); } catch (const std::runtime_error&) { failed = true; }
  assert(failed);
  std::cout << "tcp pending\n";
}

void tcp_hello_fault(const std::string& fault) {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  std::exception_ptr error;
  std::thread peer([&] {
    try {
      std::atomic_bool cancelled{false}; std::array<std::int64_t, 32> buffer{};
      constexpr wire::FrameLimits limits{sizeof(buffer), 0, 0};
      const auto request = wire::receive_frame(pair.server, endpoint.key,
          std::as_writable_bytes(std::span(buffer)), limits, Clock::now() + 2s, cancelled);
      assert(request.status == wire::IoStatus::success && request.header.owner == tp2::session_bank_hello &&
             request.payload_bytes == 12 * sizeof(std::int64_t));
      std::vector<std::int64_t> words(buffer.begin(), buffer.begin() + 12);
      wire::FrameHeader reply{wire::MessageKind::execute, endpoint.deployment, endpoint.connection,
          16, 0, 0, tp2::session_bank_hello_reply, 0, tp2::session_reply_domain | 12U,
          0, 0, wire::RemoteStatus::success};
      if (fault == "opcode") reply.owner = tp2::session_bank_hello;
      if (fault == "direction") reply.domain = 12;
      if (fault == "sequence") reply.sequence++;
      if (fault == "position") reply.position++;
      if (fault == "flags") reply.node = 1;
      if (fault == "version") words[0]++;
      if (fault == "count") words[1] = 9;
      if (fault == "zero_count") words[1] = 0;
      if (fault == "rank_count") {
        words.resize(16,0); words[1]=3;
        words[12]=3; words[13]=1; words[15]=100;
        reply.domain=tp2::session_reply_domain|16U;
      }
      if (fault == "negative_count") words[1] = -1;
      if (fault == "overflow_count") words[1] = std::numeric_limits<std::int64_t>::max();
      if (fault == "generation") words[5]++;
      if (fault == "capacity") words[7]++;
      if (fault == "features") words[3] = 4;
      if (fault == "short") words.pop_back();
      if (fault == "long") words.push_back(0);
      if (fault == "deployment") reply.deployment[0] ^= std::byte{1};
      if (fault == "connection") reply.connection[0] ^= std::byte{1};
      if (fault == "health_opcode") { reply.owner = tp2::session_health_reply; }
      auto key = endpoint.key;
      if (fault == "authentication") key[0] ^= std::byte{1};
      assert(wire::send_frame(pair.server, key, reply, std::as_bytes(std::span(words)),
          limits, Clock::now() + 2s, cancelled) == wire::IoStatus::success);
    } catch (...) { error = std::current_exception(); }
    ::shutdown(pair.server, SHUT_RDWR);
  });
  auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
  BankStates states;
  tp2::SessionReplica<BankStates> replica(states, link.get(), bank_hooks(states));
  bool rejected = false;
  try { replica.negotiate(); } catch (const std::runtime_error&) { rejected = true; }
  peer.join(); if (error) std::rethrow_exception(error);
  assert(rejected && replica.steps() == 0 && states.positions[0] == 0 && states.positions[1] == 0);
  std::cout << "authenticated TCP hello rejected " << fault << '\n';
}

void tcp_malformed_hello() {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  BankStates states; bool rejected = false;
  std::thread worker([&] {
    try {
      auto link = tp2::SessionLinkTestAccess::attach(endpoint, 1, pair.server);
      tp2::SessionReplica<BankStates> replica(states, nullptr, bank_hooks(states));
      replica.follow(*link);
    } catch (const std::runtime_error&) { rejected = true; ::shutdown(pair.server, SHUT_RDWR); }
  });
  auto link = tp2::SessionLinkTestAccess::attach(endpoint, 0, pair.client);
  link->send(tp2::session_bank_hello, 0, 0, std::array<std::int64_t, 4>{1, 2, 1, 0});
  bool waiter_aborted = false;
  try { static_cast<void>(link->receive_reply()); }
  catch (const std::runtime_error&) { waiter_aborted = true; }
  worker.join(); assert(rejected && waiter_aborted && states.positions[0] == 0);
}

// Exercise the authenticated reader itself at every new negotiated extent.
void tcp_joint_reply(std::uint32_t opcode, std::size_t n, const std::string& fault = "") {
  TcpPair pair; const auto endpoint = config(pair.listener.port);
  std::vector<std::int64_t> words;
  if (opcode == tp2::session_bank_hello_reply) {
    tp2::resident_protocol::Bank bank;
    bank.version = 2; bank.features = 8; bank.max_joint_rows = 8; bank.max_run_tokens = 1;
    for (std::size_t i = 0; i < n; ++i) bank.states.push_back({{i+1,0,100},-1});
    words = tp2::resident_protocol::hello(bank);
  } else if (opcode == tp2::session_pipeline_agreed) {
    words.resize(tp2::session_pipeline_agreement_words); words[0]=1;
  } else if (opcode == tp2::session_command_complete) {
    words = {1,7,tp2::session_run,2};
    for (std::size_t i=0;i<4;++i) words.insert(words.end(),{static_cast<std::int64_t>(i+1),9,1048576});
    words.push_back(42);
  } else {
    words = {2,1,static_cast<std::int64_t>(n),0};
    if (opcode == tp2::session_joint_reply)
      for (std::size_t i = 0; i < n; ++i)
        words.insert(words.end(), {static_cast<std::int64_t>(i),static_cast<std::int64_t>(i+1),1,9});
  }
  if (fault == "version") words[0] = 2;
  if (fault == "long") words.push_back(0);
  if (fault == "short") words.pop_back();
  if (fault == "count") words[2] = 9;
  std::exception_ptr error;
  std::thread peer([&] {
    try {
      std::atomic_bool cancelled{false};
      constexpr wire::FrameLimits limits{512,0,0};
      wire::FrameHeader header{wire::MessageKind::execute,endpoint.deployment,endpoint.connection,
          16,0,0,opcode,0,tp2::session_reply_domain | static_cast<std::uint32_t>(words.size()),
          0,0,wire::RemoteStatus::success};
      if (fault == "direction") header.domain &= ~tp2::session_reply_domain;
      if (fault == "opcode") header.owner = tp2::session_joint_run;
      if (fault == "flags") header.node = 1;
      if (fault == "domain_count") header.domain++;
      const auto result = wire::send_frame(pair.server, endpoint.key, header, std::as_bytes(std::span(words)),
          limits, Clock::now()+2s, cancelled);
      assert(result == wire::IoStatus::success);
    } catch (...) { error = std::current_exception(); }
    ::shutdown(pair.server, SHUT_RDWR);
  });
  const auto start = Clock::now();bool rejected = false;
  auto link = tp2::SessionLinkTestAccess::attach(endpoint,0,pair.client);
  try {const auto received = link->receive_reply();assert(received.opcode == opcode && received.values == words);}
  catch (const std::runtime_error&) {rejected = true;}
  peer.join();if (error) std::rethrow_exception(error);
  assert(rejected == !fault.empty() && Clock::now()-start < 5s);
}

// Real SessionLink framing under the already-running pipeline operation's
// absolute deadline. A delayed cleanup makes a regression bounded for the test
// without substituting an adapter timeout for production agreement behavior.
void pipeline_agreement_deadline(std::uint32_t rank,bool partial) {
  namespace pipeline=mirage::experiments::deepseek_v41::serve;
  TcpPair pair;const auto endpoint=config(pair.listener.port);
  const int local=rank==0?pair.client:pair.server,remote=rank==0?pair.server:pair.client;
  auto link=tp2::SessionLinkTestAccess::attach(endpoint,rank,local);
  pipeline::PipelineAgreement agree(*link,rank);
  pipeline::Message message;message.descriptor.operation=pipeline::Operation::select;
  message.descriptor.key={1,1,0,0,rank};message.mutation.operation=pipeline::Operation::select;
  if(partial) {const char byte='x';assert(::send(remote,&byte,1,0)==1);}
  const auto deadline=Clock::now()+150ms;
  std::this_thread::sleep_for(100ms); // Receiving the pipeline frame consumed this part.
  std::mutex mutex;std::condition_variable changed;bool done=false,cleanup=false;
  std::thread fallback([&]{std::unique_lock lock(mutex);if(!changed.wait_for(lock,1s,[&]{return done;})) {
    cleanup=true;link->abort();
  }});
  const auto start=Clock::now();bool rejected=false;
  try {agree(message,deadline);} catch(const std::exception&) {rejected=true;}
  const auto elapsed=Clock::now()-start;
  {std::lock_guard lock(mutex);done=true;}changed.notify_all();fallback.join();
  assert(rejected && !cleanup && elapsed>=30ms && elapsed<300ms);
  assert(tp2::peer_closed(remote)); // Agreement failure poisons the real socket.
}
void pipeline_agreement_success_and_legacy_idle() {
  namespace pipeline=mirage::experiments::deepseek_v41::serve;
  TcpPair pair;const auto endpoint=config(pair.listener.port);
  auto head=tp2::SessionLinkTestAccess::attach(endpoint,0,pair.client);
  auto tail=tp2::SessionLinkTestAccess::attach(endpoint,1,pair.server);
  // The legacy idle command reader keeps its existing semantics.
  std::thread idle([&]{const auto command=tail->receive();assert(command.opcode==tp2::session_select);});
  std::this_thread::sleep_for(200ms);head->send(tp2::session_select,0,0,{});idle.join();
  pipeline::PipelineAgreement a(*head,0),b(*tail,1);
  pipeline::Message left;left.descriptor.operation=pipeline::Operation::select;left.descriptor.key={1,1,0,0,0};
  left.mutation.operation=pipeline::Operation::select;
  auto right=left;right.descriptor.key.tp_rank=1;
  const auto deadline=Clock::now()+1s;std::exception_ptr error;
  std::thread worker([&]{try{b(right,deadline);}catch(...){error=std::current_exception();}});
  a(left,deadline);worker.join();if(error)std::rethrow_exception(error);
}

void production_endpoint_rejection() {
  // Production endpoints are an RFC1918 interconnect, or (A3: TP ranks sharing a host) a pair of distinct
  // 127.0.0.0/8 addresses; a public address or a loopback/RFC1918 mix is refused before any connect.
  std::atomic_bool cancelled{false};
  const auto refused = [&](const char* local, const char* peer, const char* reason) {
    try {
      wire::PeerConnection connection(false, {local, peer, 12345}, Clock::now() + 1s, cancelled);
    } catch (const std::runtime_error& error) {
      return reason == nullptr || std::string(error.what()).find(reason) != std::string::npos;
    }
    return false;
  };
  assert(refused("8.8.8.8", "1.1.1.1", "RFC1918"));
  assert(refused("198.51.100.11", "127.0.0.2", nullptr));
}

void loopback_abort() {
  tp2::LoopbackLink link;
  std::atomic<unsigned> started{}, failed{};
  std::thread forward([&] {
    ++started;
    try { static_cast<void>(link.end(1).receive()); }
    catch (const std::runtime_error&) { ++failed; }
  });
  std::thread reverse([&] {
    ++started;
    try { static_cast<void>(link.end(0).receive_reply()); }
    catch (const std::runtime_error&) { ++failed; }
  });
  while (started != 2) std::this_thread::yield();
  link.abort();
  forward.join();
  reverse.join();
  assert(failed == 2);
}
} // namespace

int main() {
  for(std::uint32_t rank:{0U,1U}) for(bool partial:{false,true}) pipeline_agreement_deadline(rank,partial);
  pipeline_agreement_success_and_legacy_idle();
  ::alarm(25); // A protocol regression must fail in finite time, including deadlocks.
  production_endpoint_rejection();
  tcp_joint_reply(tp2::session_bank_hello_reply,8); // exact maximum: 37 words
  for (const auto* fault : {"long","short","direction","opcode","flags","domain_count"})
    tcp_joint_reply(tp2::session_bank_hello_reply,8,fault);
  tcp_joint_reply(tp2::session_joint_ready,8);
  for (const auto* fault : {"long","short","direction","opcode","flags","domain_count"})
    tcp_joint_reply(tp2::session_joint_ready,8,fault);
  for (std::size_t n=2;n<=8;++n) tcp_joint_reply(tp2::session_joint_reply,n);
  for (const auto* fault : {"long","short","direction","opcode","flags","domain_count","count"})
    tcp_joint_reply(tp2::session_joint_reply,8,fault);
  tcp_joint_reply(tp2::session_pipeline_agreed,4);
  for (const auto* fault : {"version","long","short","direction","opcode","flags","domain_count"})
    tcp_joint_reply(tp2::session_pipeline_agreed,4,fault);
  tcp_joint_reply(tp2::session_command_complete,4);
  for (const auto* fault : {"long","short","direction","opcode","flags","domain_count","version"})
    tcp_joint_reply(tp2::session_command_complete,4,fault);
  tcp_roundtrip();
  for(std::size_t count=1;count<=8;++count) tcp_bank_roundtrip(count);
  tcp_verify_roundtrip(false);
  tcp_verify_roundtrip(true);
  tcp_pending();
  tcp_malformed_hello();
  for (const auto* fault : {"opcode", "direction", "sequence", "position", "flags", "version", "count",
        "zero_count", "rank_count", "negative_count", "overflow_count", "generation", "capacity", "features", "short", "long",
        "deployment", "connection", "authentication", "health_opcode"}) tcp_hello_fault(fault);
  for (const auto* fault : {"direction", "domain_count", "sequence", "replay", "position", "deployment",
                            "connection", "session", "opcode", "flags", "kind", "short", "long",
                            "negative", "refuse", "cancel", "authentication", "closed"}) tcp_fault(fault);
  loopback_abort();
  std::cout << "tp2 memory protocol test passed\n";
}

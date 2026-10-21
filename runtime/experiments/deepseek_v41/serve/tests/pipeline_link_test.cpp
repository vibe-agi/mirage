#include "pipeline_link.hpp"

#include <sys/socket.h>
#include <unistd.h>

#include <cstdlib>
#include <iostream>
#include <new>
#include <thread>
#include <vector>

#include "../../../modules/expert_transport/frame_codec.hpp"
using namespace mirage::experiments::deepseek_v41::serve;
namespace w = mirage::expert_transport;
thread_local bool count_allocations = false;
thread_local std::size_t allocations = 0;
void* allocate(std::size_t n, std::size_t alignment = 0) {
  if (count_allocations) ++allocations;
  void* result = nullptr;
  if (alignment == 0)
    result = std::malloc(n ? n : 1);
  else if (::posix_memalign(&result, alignment, n ? n : 1) != 0)
    result = nullptr;
  if (!result) throw std::bad_alloc();
  return result;
}
void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
  return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void check(bool v) {
  if (!v) throw std::runtime_error("assertion");
}
template <class F>
void rejects(F f) {
  bool caught = false;
  try {
    f();
  } catch (const std::exception&) {
    caught = true;
  }
  check(caught);
}
PipelineConnection config() {
  PipelineConnection c;
  c.authentication_key.fill(std::byte{1});
  c.target.fill(std::byte{2});
  c.connection_nonce.fill(std::byte{3});
  c.contract.fill(std::byte{4});
  c.operation_timeout = std::chrono::milliseconds(500);
  c.shutdown_timeout = std::chrono::milliseconds(50);
  return c;
}
const PipelineKey key{1, 7, 128, 2, 0};
class Fake final : public PipelinePeer {
 public:
  pipeline_wire::IoStatus wait_receive(const std::atomic_bool& cancelled) noexcept override { return cancelled ? pipeline_wire::IoStatus::cancelled : pipeline_wire::IoStatus::success; }
  int fault{};
  bool closed{};
  std::size_t sends{};
  Message request;
  w::FrameHeader header;
  w::IoStatus send(const w::Digest&, const w::FrameHeader& h,
                   std::span<const std::byte> b, w::Deadline,
                   const std::atomic_bool&) noexcept override {
    ++sends;
    header = h;
    try {
      request = decode_message(b);
      auto agreement = worker_command_descriptor(request);
      (void)agreement;
      return w::IoStatus::success;
    } catch (...) {
      return w::IoStatus::invalid_frame;
    }
  }
  w::ReceivedFrame receive(const w::Digest&, std::span<std::byte> b,
                           w::Deadline,
                           const std::atomic_bool&) noexcept override {
    if (fault == 10) return {w::IoStatus::closed, {}, 0};
    if (fault == 11) return {w::IoStatus::timeout, {}, 0};
    auto h = header;
    h.kind = w::MessageKind::result;
    auto r = request;
    r.reply = true;
    r.completion = {r.descriptor.key, r.descriptor.key.position, -1, {}};
    r.completion.bank_digest.fill(std::byte{9});
    if (r.descriptor.operation == Operation::decode)
      r.completion.final_position++;
    if (r.descriptor.operation == Operation::prefill_end)
      r.completion.final_position += r.descriptor.total_rows;
    if (r.descriptor.operation == Operation::draw) r.completion.token = 123;
    if (r.descriptor.operation == Operation::reset)
      r.completion.final_position = 0;
    if (r.descriptor.operation == Operation::fork ||
        r.descriptor.operation == Operation::restore)
      r.completion.final_position = r.mutation.checkpoint_position;
    r.available = 123456;
    r.refuse = true;
    if (fault == 1) h.deployment[0] ^= std::byte{1};
    if (fault == 2) h.connection[0] ^= std::byte{1};
    if (fault == 3) h.sequence++;
    if (fault == 4) r.descriptor.key.generation++;
    if (fault == 5) r.descriptor.key.position++;
    if (fault == 6) r.descriptor.operation = Operation::draw;
    if (fault == 7) r.descriptor.contract[0] ^= std::byte{1};
    if (fault == 8) r.completion.final_position++;
    if (fault == 9) h.status = w::RemoteStatus::execution_failed;
    r.completion.key = r.descriptor.key;
    try {
      auto n = encode_message(b, r);
      if (fault == 12) --n;
      return {w::IoStatus::success, h, n};
    } catch (...) {
      return {w::IoStatus::invalid_frame, {}, 0};
    }
  }
  void close() noexcept override { closed = true; }
  std::size_t registered_bytes() const noexcept override {
    return 2 * (pipeline_body_capacity + w::wire_header_bytes);
  }
};
void fake_cases() {
  std::atomic_bool cancel = false;
  std::vector<std::byte> b(pipeline_body_capacity), hidden(256 * 40960),
      pre(256 * 16);
  Fake peer;
  RegisteredPipelinePeer<Fake> registered(peer);
  PipelineLink link(registered, b, config(), cancel);
  check(link.registered_bytes() == 2 * (pipeline_body_capacity + 168));
  rejects([&] { link.last_completion(); });
  count_allocations = true;
  link.begin_prefill(key, 257, {});
  link.send_boundary({key, 257, 0, 256, hidden, pre});
  link.send_boundary({key, 257, 256, 1, std::span(hidden).first(40960),
                      std::span(pre).first(16)});
  auto c = link.end_prefill(key);
  auto k = key;
  k.transaction = 2;
  k.position = c.final_position;
  auto dc = link.decode(
      {k, 1, 0, 1, std::span(hidden).first(40960), std::span(pre).first(16)}, 3,
      false);
  auto draw = k;
  draw.position = dc.final_position;
  check(link.draw(draw, {1, -1, 3}) == 123);
  const auto health = link.health();
  check(health.available == 123456 && health.refuse && !health.cancel);
  for (unsigned op = 1; op <= 5; ++op) {
    k.transaction++;
    PipelineMutation m;
    m.operation = static_cast<Operation>(op);
    m.key = k;
    link.mutate(m);
  }
  check(link.last_completion().key == k);
  link.shutdown();
  count_allocations = false;
  check(allocations == 0 && peer.closed);
  rejects([&] { link.last_completion(); });
  for (int fault = 1; fault <= 12; ++fault) {
    Fake p;
    PipelineLink l(p, b, config(), cancel);
    l.decode({key, 1, 0, 1, std::span(hidden).first(40960),
              std::span(pre).first(16)},
             3, false);
    p.fault = fault;
    auto next = key;
    next.transaction = 2;
    next.position = 129;
    rejects([&] {
      l.decode({next, 1, 0, 1, std::span(hidden).first(40960),
                std::span(pre).first(16)},
               3, false);
    });
    check(p.closed);
    rejects([&] { l.last_completion(); });
    auto sends = p.sends;
    rejects([&] { l.health(); });
    check(sends == p.sends);
  }
  {
    Fake p;
    PipelineLink l(p, b, config(), cancel);
    l.begin_prefill(key, 1, {});
    rejects([&] { l.health(); });
    check(p.closed);
  }
  {
    Fake p;
    PipelineLink l(p, b, config(), cancel);
    l.begin_prefill(key, 1, {});
    rejects([&] { l.draw(key, {}); });
    check(p.closed);
  }
  {
    Fake p;
    PipelineLink l(p, b, config(), cancel);
    cancel = true;
    rejects([&] { l.health(); });
    check(p.closed && p.sends == 0);
    cancel = false;
  }
  {
    Fake p;
    PipelineLink l(p, b, config(), cancel);
    l.begin_prefill(key, 1, {});
    rejects([&] {
      l.send_boundary({key, 2, 0, 1, std::span(hidden).first(40960),
                       std::span(pre).first(16)});
    });
    check(p.closed);
  }
}
// Tiny stream buffers force partial tensor writes/reads. Reply header and body
// are deliberately fragmented down to seven bytes through the shared HMAC
// codec.
void socket_case(int fault) {
  int fds[2];
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  int size = 1024;
  check(::setsockopt(fds[0], SOL_SOCKET, SO_SNDBUF, &size, sizeof(size)) == 0);
  check(w::prepare_socket(fds[1]));
  auto cfg = config();
  cfg.operation_timeout = std::chrono::milliseconds(5000);
  std::atomic_bool cancelled = false;
  std::vector<std::byte> body(pipeline_body_capacity),
      server(pipeline_body_capacity), hidden(40960), pre(16);
  std::exception_ptr failure;
  std::thread worker([&] {
    try {
      const w::FrameLimits lim{pipeline_body_capacity, 0, 256};
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      auto received = w::receive_frame(fds[1], cfg.authentication_key, server,
                                       lim, deadline, cancelled);
      check(received.status == w::IoStatus::success);
      auto m = decode_message(
          std::span<const std::byte>(server).first(received.payload_bytes));
      check(m.hidden.size() == 40960);
      if (fault == 1) {
        ::shutdown(fds[1], SHUT_RDWR);
        return;
      }
      m.reply = true;
      m.completion = {m.descriptor.key, m.descriptor.key.position + 1, -1, {}};
      auto n = encode_message(server, m);
      auto h = received.header;
      h.kind = w::MessageKind::result;
      w::detail::WireHeader wire;
      check(w::detail::seal_header(cfg.authentication_key, h,
                                   std::span<const std::byte>(server).first(n),
                                   lim, wire, deadline,
                                   cancelled) == w::IoStatus::success);
      if (fault == 2) wire.back() ^= std::byte{1};
      auto fragment = [&](std::span<const std::byte> bytes) {
        std::size_t off = 0;
        while (off < bytes.size()) {
          auto sent = ::send(fds[1], bytes.data() + off,
                             std::min<std::size_t>(7, bytes.size() - off), 0);
          if (sent < 0) {
            std::this_thread::yield();
            continue;
          }
          check(sent > 0);
          off += sent;
        }
      };
      fragment(wire);
      fragment(std::span<const std::byte>(server).first(n));
    } catch (...) {
      failure = std::current_exception();
    }
  });
  {
    SocketPipelinePeer peer(fds[0]);
    PipelineLink link(peer, body, cfg, cancelled);
    check(link.registered_bytes() == 0);
    if (fault) {
      rejects([&] { link.decode({key, 1, 0, 1, hidden, pre}, 1, false); });
      rejects([&] { link.last_completion(); });
    } else {
      auto result = link.decode({key, 1, 0, 1, hidden, pre}, 1, false);
      check(result.final_position == 129);
    }
  }
  worker.join();
  ::close(fds[0]);
  ::close(fds[1]);
  if (failure) std::rethrow_exception(failure);
}
void worker_case(int fault) {
  int fds[2];
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  check(w::prepare_socket(fds[0]));
  auto cfg = config();
  cfg.operation_timeout=std::chrono::milliseconds(50);
  std::atomic_bool cancelled = false;
  std::vector<std::byte> client(pipeline_body_capacity),
      server(pipeline_body_capacity);
  std::exception_ptr failure;
  std::thread worker([&] {
    try {
      SocketPipelinePeer peer(fds[1]);
      PipelineWorkerChannel channel(peer, server, cfg, cancelled);
      if (fault) {
        rejects([&] { channel.receive(); });
        rejects([&] { channel.receive(); });
      } else {
        count_allocations = true;
        auto message = channel.receive(true);
        const auto active_deadline=channel.active_deadline();
        check(active_deadline<=std::chrono::steady_clock::now()+cfg.operation_timeout &&
              channel.active_deadline()==active_deadline);
        check(message.descriptor.operation == Operation::health);
        check(worker_command_descriptor(message).size() == 128);
        message.reply = true;
        message.available = 42;
        channel.respond(message);
        count_allocations = false;
        check(allocations == 0);
        rejects([&]{static_cast<void>(channel.active_deadline());});
      }
    } catch (...) {
      failure = std::current_exception();
    }
  });
  if(!fault) std::this_thread::sleep_for(std::chrono::milliseconds(120));
  Message message;
  message.descriptor.operation = Operation::health;
  message.descriptor.contract = cfg.contract;
  auto n = encode_message(client, message);
  w::FrameHeader h;
  h.kind = w::MessageKind::execute;
  h.deployment = cfg.target;
  h.connection = cfg.connection_nonce;
  h.sequence = 1;
  h.node = static_cast<unsigned>(Operation::health);
  if (fault == 1) h.deployment[0] ^= std::byte{1};
  if (fault == 2) h.connection[0] ^= std::byte{1};
  if (fault == 3) h.sequence = 0;
  if (fault == 4) h.node++;
  if (fault == 5) --n;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  const w::FrameLimits lim{pipeline_body_capacity, 0, 256};
  check(w::send_frame(fds[0], cfg.authentication_key, h,
                      std::span<const std::byte>(client).first(n), lim,
                      deadline, cancelled) == w::IoStatus::success);
  if (!fault) {
    auto r = w::receive_frame(fds[0], cfg.authentication_key, client, lim,
                              deadline, cancelled);
    check(r.status == w::IoStatus::success &&
          r.header.kind == w::MessageKind::result);
    check(decode_message(
              std::span<const std::byte>(client).first(r.payload_bytes), true)
              .available == 42);
  }
  worker.join();
  ::close(fds[0]);
  ::close(fds[1]);
  if (failure) std::rethrow_exception(failure);
}
void idle_partial_frame_timeout() {
  int fds[2];check(::socketpair(AF_UNIX,SOCK_STREAM,0,fds)==0);
  std::atomic_bool cancelled{};std::vector<std::byte> body(pipeline_body_capacity);
  auto cfg=config();cfg.operation_timeout=std::chrono::milliseconds(50);
  SocketPipelinePeer peer(fds[0]);PipelineWorkerChannel channel(peer,body,cfg,cancelled);
  std::thread partial([&]{std::this_thread::sleep_for(std::chrono::milliseconds(120));
    const char byte='x';check(::send(fds[1],&byte,1,0)==1);});
  const auto start=std::chrono::steady_clock::now();
  rejects([&]{channel.receive(true);});
  const auto elapsed=std::chrono::steady_clock::now()-start;
  check(elapsed>=std::chrono::milliseconds(150) && elapsed<std::chrono::seconds(1));
  partial.join();::close(fds[0]);::close(fds[1]);
}
void shutdown_timeout() {
  int fds[2];
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  std::atomic_bool cancelled = false;
  std::vector<std::byte> body(pipeline_body_capacity);
  SocketPipelinePeer peer(fds[0]);
  PipelineLink link(peer, body, config(), cancelled);
  const auto start = std::chrono::steady_clock::now();
  rejects([&] { link.shutdown(); });
  check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1));
  rejects([&] { link.last_completion(); });
  ::close(fds[0]);
  ::close(fds[1]);
}
int main() {
  fake_cases();
  socket_case(0);
  socket_case(1);
  socket_case(2);
  for (int i = 0; i <= 5; ++i) worker_case(i);
  idle_partial_frame_timeout();
  shutdown_timeout();
  std::cout << "pipeline link: PASS (bounded, zero frame allocations, "
               "authenticated fragmented sockets, fail-stop)\n";
}

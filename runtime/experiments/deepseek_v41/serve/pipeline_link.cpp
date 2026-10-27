#include "pipeline_link.hpp"

#include <sys/socket.h>

#include <algorithm>
#include <limits>
#include <poll.h>
#include <cerrno>
#include <stdexcept>

namespace mirage::experiments::deepseek_v41::serve {
namespace w = pipeline_wire;
namespace {
constexpr auto limits=pipeline_frame_limits;
bool nonzero(const w::Digest& d) {
  return std::any_of(d.begin(), d.end(),
                     [](auto b) { return b != std::byte{}; });
}
}  // namespace
SocketPipelinePeer::SocketPipelinePeer(int fd) : fd_(fd) {
  if (!w::prepare_socket(fd))
    throw std::runtime_error("pipeline socket preparation failed");
}
w::IoStatus SocketPipelinePeer::send(const w::Digest& k,
                                     const w::FrameHeader& h,
                                     std::span<const std::byte> b,
                                     w::Deadline d,
                                     const std::atomic_bool& c) noexcept {
  return w::send_frame(fd_, k, h, b, limits, d, c);
}
w::ReceivedFrame SocketPipelinePeer::receive(
    const w::Digest& k, std::span<std::byte> b, w::Deadline d,
    const std::atomic_bool& c) noexcept {
  return w::receive_frame(fd_, k, b, limits, d, c);
}
void SocketPipelinePeer::close() noexcept {
  if (fd_ >= 0) {
    ::shutdown(fd_, SHUT_RDWR);
    fd_ = -1;
  }
}
PipelineWorkerChannel::PipelineWorkerChannel(PipelinePeer& peer,
                                             std::span<std::byte> body,
                                             PipelineConnection config,
                                             const std::atomic_bool& cancelled)
    : peer_(peer), body_(body), config_(config), cancelled_(cancelled) {
  if (body.size() < pipeline_body_capacity ||
      (config.tp_world != 2 && config.tp_world != pipeline_wire_max_tp_world) ||
      config.tp_rank >= config.tp_world ||
      config.operation_timeout.count() <= 0 ||
      config.shutdown_timeout.count() <= 0 ||
      !nonzero(config.authentication_key) || !nonzero(config.target) ||
      !nonzero(config.connection_nonce) || !nonzero(config.contract))
    throw std::invalid_argument("pipeline worker activation differs");
  body_ = body.first(pipeline_body_capacity);
}
PipelineWorkerChannel::~PipelineWorkerChannel() { abort(); }
void PipelineWorkerChannel::abort() noexcept {
  failed_ = true;
  pending_ = false;
  peer_.close();
}
void PipelineWorkerChannel::require(bool v) {
  if (!v) {
    abort();
    throw std::runtime_error("pipeline worker channel failed");
  }
}
w::IoStatus SocketPipelinePeer::wait_receive(const std::atomic_bool& cancelled) noexcept {
  while(!cancelled.load(std::memory_order_acquire)) {
    pollfd descriptor{fd_,POLLIN,0};
    const auto result=::poll(&descriptor,1,100);
    if(result<0) {if(errno==EINTR) continue;return w::IoStatus::io_failure;}
    // Readable + HUP may still contain the final authenticated frame.
    if(result>0) return descriptor.revents&POLLIN ? w::IoStatus::success : w::IoStatus::closed;
  }
  return w::IoStatus::cancelled;
}
Message PipelineWorkerChannel::receive(bool idle) {
  try {
    require(!failed_ && !closed_ && !pending_ && !cancelled_.load() &&
            sequence_ != std::numeric_limits<std::uint64_t>::max());
    if(idle) require(peer_.wait_receive(cancelled_)==w::IoStatus::success);
    deadline_ = std::chrono::steady_clock::now() + config_.operation_timeout;
    const auto frame =
        peer_.receive(config_.authentication_key, body_, deadline_, cancelled_);
    require(frame.status == w::IoStatus::success &&
            frame.payload_bytes <= body_.size());
    auto message = decode_message(
        std::span<const std::byte>(body_).first(frame.payload_bytes));
    const auto& d = message.descriptor;
    w::FrameHeader expected;
    expected.kind = w::MessageKind::execute;
    expected.deployment = config_.target;
    expected.connection = config_.connection_nonce;
    expected.sequence = sequence_ + 1;
    expected.session_id = d.key.transaction;
    expected.position = d.key.position;
    expected.owner = config_.tp_rank;
    expected.node = static_cast<unsigned>(d.operation);
    expected.tokens = d.rows;
    require(frame.header == expected && d.key.tp_rank == config_.tp_rank &&
            d.contract == config_.contract);
    ++sequence_;
    header_ = expected;
    descriptor_ = d;
    pending_ = true;
    return message;
  } catch (...) {
    abort();
    throw;
  }
}
void PipelineWorkerChannel::respond(Message message) {
  try {
    require(!failed_ && !closed_ && pending_ && !cancelled_.load());
    const auto& d = message.descriptor;
    const auto& r = descriptor_;
    require(message.reply && d.operation == r.operation && d.key == r.key &&
            d.total_rows == r.total_rows && d.row_offset == r.row_offset &&
            d.rows == r.rows && d.checkpoint_count == r.checkpoint_count &&
            d.contract == r.contract);
    const auto n = encode_message(body_, message);
    auto header = header_;
    header.kind = w::MessageKind::result;
    if (d.operation == Operation::close)
      deadline_ = std::min(deadline_, std::chrono::steady_clock::now() +
                                          config_.shutdown_timeout);
    require(peer_.send(config_.authentication_key, header, body_.first(n),
                       deadline_, cancelled_) == w::IoStatus::success);
    pending_ = false;
    if (d.operation == Operation::close) {
      closed_ = true;
      peer_.close();
    }
  } catch (...) {
    abort();
    throw;
  }
}
PipelineLink::PipelineLink(PipelinePeer& peer, std::span<std::byte> body,
                           PipelineConnection config,
                           const std::atomic_bool& cancelled)
    : peer_(peer), body_(body), config_(config), cancelled_(cancelled) {
  if (body.size() < pipeline_body_capacity ||
      (config.tp_world != 2 && config.tp_world != pipeline_wire_max_tp_world) ||
      config.tp_rank >= config.tp_world ||
      config.operation_timeout.count() <= 0 ||
      config.shutdown_timeout.count() <= 0 ||
      !nonzero(config.authentication_key) || !nonzero(config.target) ||
      !nonzero(config.connection_nonce) || !nonzero(config.contract))
    throw std::invalid_argument("pipeline activation differs");
  body_ = body.first(pipeline_body_capacity);
}
PipelineLink::~PipelineLink() { abort(); }
void PipelineLink::abort() noexcept {
  valid_last_ = false;
  drawable_ = false;
  failed_ = true;
  transaction_.fail();
  peer_.close();
}
void PipelineLink::require(bool v) {
  if (!v) {
    abort();
    throw std::runtime_error("pipeline link failed");
  }
}
Message PipelineLink::command(Operation op, PipelineKey k) {
  Message m;
  m.descriptor.operation = op;
  m.descriptor.key = k;
  m.descriptor.contract = config_.contract;
  return m;
}
Message PipelineLink::exchange(Message request,
                               std::chrono::milliseconds timeout) {
  try {
    require(!failed_ && !closed_ && !cancelled_.load() &&
            request.descriptor.key.tp_rank == config_.tp_rank &&
            sequence_ != std::numeric_limits<std::uint64_t>::max());
    const auto n = encode_message(body_, request);
    const auto& d = request.descriptor;
    w::FrameHeader header;
    header.kind = w::MessageKind::execute;
    header.deployment = config_.target;
    header.connection = config_.connection_nonce;
    header.sequence = ++sequence_;
    header.session_id = d.key.transaction;
    header.position = d.key.position;
    header.owner = config_.tp_rank;
    header.node = static_cast<unsigned>(d.operation);
    header.tokens = d.rows;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    require(peer_.send(config_.authentication_key, header, body_.first(n),
                       deadline, cancelled_) == w::IoStatus::success);
    const auto frame =
        peer_.receive(config_.authentication_key, body_, deadline, cancelled_);
    auto expected = header;
    expected.kind = w::MessageKind::result;
    require(frame.status == w::IoStatus::success && frame.header == expected &&
            frame.payload_bytes <= body_.size());
    auto reply = decode_message(
        std::span<const std::byte>(body_).first(frame.payload_bytes), true);
    const auto& r = reply.descriptor;
    require(r.operation == d.operation && r.key == d.key &&
            r.contract == d.contract && r.total_rows == d.total_rows &&
            r.row_offset == d.row_offset && r.rows == d.rows &&
            r.checkpoint_count == d.checkpoint_count);
    return reply;
  } catch (...) {
    abort();
    throw;
  }
}
PipelineCompletion PipelineLink::finish(const Message& m,
                                        std::uint64_t final_position,
                                        bool token_allowed) {
  const auto& c = m.completion;
  require(c.final_position == final_position &&
          (token_allowed ? c.token >= -1 : c.token == -1));
  last_ = c;
  valid_last_ = true;
  last_transaction_ = c.key.transaction;
  return c;
}
void PipelineLink::begin_prefill(PipelineKey k, std::uint32_t rows,
                                 std::span<const CheckpointTarget> cp) {
  try {
    transaction_.begin_prefill(k, rows, cp);
    auto m = command(Operation::prefill_begin, k);
    m.descriptor.total_rows = rows;
    m.descriptor.checkpoint_count = cp.size();
    m.checkpoints = cp;
    exchange(m, config_.operation_timeout);
    prefill_rows_ = rows;
    drawable_ = false;
  } catch (...) {
    abort();
    throw;
  }
}
void PipelineLink::send_boundary(const BoundaryPart& p) {
  try {
    transaction_.accept_boundary(p);
    auto m = command(Operation::boundary, p.key);
    m.descriptor.total_rows = p.total_rows;
    m.descriptor.row_offset = p.row_offset;
    m.descriptor.rows = p.rows;
    m.hidden = p.hidden;
    m.pre_mix = p.pre_mix;
    exchange(m, config_.operation_timeout);
  } catch (...) {
    abort();
    throw;
  }
}
PipelineCompletion PipelineLink::end_prefill(PipelineKey k) {
  try {
    transaction_.end_prefill(k, prefill_rows_);
    auto m = command(Operation::prefill_end, k);
    m.descriptor.total_rows = prefill_rows_;
    const auto r = exchange(m, config_.operation_timeout);
    auto c = finish(r, k.position + prefill_rows_, false);
    transaction_.completed();
    return c;
  } catch (...) {
    abort();
    throw;
  }
}
PipelineCompletion PipelineLink::decode(const BoundaryPart& p,
                                        std::int64_t token, bool want) {
  try {
    require(p.total_rows == 1 && p.row_offset == 0 && p.rows == 1);
    transaction_.decode(p.key);
    auto m = command(Operation::decode, p.key);
    m.descriptor.total_rows = 1;
    m.descriptor.rows = 1;
    m.hidden = p.hidden;
    m.pre_mix = p.pre_mix;
    m.token = token;
    m.want = want;
    auto c = finish(exchange(m, config_.operation_timeout), p.key.position + 1,
                    want);
    require(!want || c.token >= 0);
    transaction_.completed();
    drawable_ = true;
    return c;
  } catch (...) {
    abort();
    throw;
  }
}
std::int64_t PipelineLink::draw(
    PipelineKey k, const mirage::tp2_serving::SamplingWords& words) {
  try {
    auto expected = last_.key;
    expected.position = last_.final_position;
    require(transaction_.state() == WorkerState::idle && valid_last_ &&
            drawable_ && k == expected);
    auto m = command(Operation::draw, k);
    m.sampling = words;
    const auto digest = last_.bank_digest;
    auto c = finish(exchange(m, config_.operation_timeout), k.position, true);
    require(c.token >= 0 && c.bank_digest == digest);
    drawable_ = false;
    return c.token;
  } catch (...) {
    abort();
    throw;
  }
}
PipelineCompletion PipelineLink::mutate(const PipelineMutation& mutation) {
  try {
    require(mutation.operation >= Operation::select &&
            mutation.operation <= Operation::checkpoint);
    transaction_.control(mutation.operation, mutation.key);
    auto m = command(mutation.operation, mutation.key);
    m.mutation = mutation;
    auto reply = exchange(m, config_.operation_timeout);
    auto final_position = mutation.key.position;
    if (mutation.operation == Operation::reset) final_position = 0;
    if (mutation.operation == Operation::restore ||
        mutation.operation == Operation::fork)
      final_position = mutation.checkpoint_position;
    // The caller additionally joins the inventory digest against SessionStates
    // before publishing the mirrored mutation.
    auto c = finish(reply, final_position, false);
    transaction_.completed();
    drawable_ = false;
    return c;
  } catch (...) {
    abort();
    throw;
  }
}
mirage::tp2_serving::MemoryGuard::Snapshot PipelineLink::health() {
  try {
    require(transaction_.state() == WorkerState::idle);
    PipelineKey k{};
    k.tp_rank = config_.tp_rank;
    k.transaction = last_transaction_;
    const auto r =
        exchange(command(Operation::health, k), config_.operation_timeout);
    return {r.available, r.refuse, r.cancel};
  } catch (...) {
    abort();
    throw;
  }
}
const PipelineCompletion& PipelineLink::last_completion() const {
  if (!valid_last_ || failed_ || closed_)
    throw std::logic_error("pipeline completion unavailable");
  return last_;
}
void PipelineLink::shutdown() {
  try {
    require(transaction_.state() == WorkerState::idle);
    PipelineKey k{};
    k.tp_rank = config_.tp_rank;
    k.transaction = last_transaction_;
    exchange(command(Operation::close, k), config_.shutdown_timeout);
    valid_last_ = false;
    drawable_ = false;
    closed_ = true;
    transaction_.close();
    peer_.close();
  } catch (...) {
    abort();
    throw;
  }
}
}  // namespace mirage::experiments::deepseek_v41::serve

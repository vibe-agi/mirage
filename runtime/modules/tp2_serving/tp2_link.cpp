#include "tp2_link.hpp"
#include "resident_protocol.hpp"
#include "sha256.hpp"

#include <poll.h>
#include <sys/socket.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace mirage::tp2_serving {
namespace {

using Clock = std::chrono::steady_clock;

void require(bool condition, const char* why) {
  if (!condition) throw std::runtime_error(why);
}

constexpr wire::FrameLimits reply_limits{37 * sizeof(std::int64_t), 0, 0};
constexpr wire::FrameLimits session_limits{session_max_values * sizeof(std::int64_t), 0, 0};

}  // namespace

EndpointConfig endpoint_config(const char* local, const char* peer, const char* encoded_port,
                               const char* key, const char* deployment,
                               const char* connection) {
  unsigned port{};
  const auto* end = encoded_port + std::strlen(encoded_port);
  const auto parsed = std::from_chars(encoded_port, end, port);
  require(parsed.ec == std::errc{} && parsed.ptr == end && port >= 1024 && port <= 65535,
          "TP2 cluster port differs");
  return {{local, peer, static_cast<std::uint16_t>(port)},
          wire::private_key(key), wire::parse_digest(deployment),
          wire::parse_digest(connection)};
}

std::chrono::seconds activation_timeout() {
  static const std::chrono::seconds value = [] {
    const char* text = std::getenv("MIRAGE_TP2_ACTIVATION_DEADLINE_S");
    if (!text || !*text) return std::chrono::seconds(300);
    const std::string_view view(text);
    std::uint64_t seconds{};
    const auto parsed = std::from_chars(view.data(), view.data() + view.size(), seconds);
    require(parsed.ec == std::errc{} && parsed.ptr == view.data() + view.size() &&
                seconds >= 1 && seconds <= 24 * 3600,
            "MIRAGE_TP2_ACTIVATION_DEADLINE_S must be 1..86400 seconds");
    return std::chrono::seconds(seconds);
  }();
  return value;
}

namespace {
std::vector<std::string> split_list(const char* text) {
  std::vector<std::string> items;
  std::string_view rest(text);
  for (;;) {
    const auto comma = rest.find(',');
    items.emplace_back(rest.substr(0, comma));
    require(!items.back().empty(), "TP cluster endpoint list has an empty entry");
    if (comma == std::string_view::npos) return items;
    rest.remove_prefix(comma + 1);
  }
}
}  // namespace

std::vector<EndpointConfig> cluster_endpoints(const char* locals, const char* peers,
                                              const char* encoded_ports, const char* key,
                                              const char* deployment, const char* connection) {
  const auto local = split_list(locals), peer = split_list(peers), port = split_list(encoded_ports);
  require(local.size() == peer.size() && local.size() == port.size() && local.size() <= 63,
          "TP cluster endpoint lists differ in length");
  auto first = endpoint_config(local[0].c_str(), peer[0].c_str(), port[0].c_str(), key, deployment,
                               connection);
  std::vector<EndpointConfig> result;
  for (std::size_t index = 0; index < local.size(); ++index) {
    auto link = first;
    if (index != 0) {
      unsigned value{};
      const auto* end = port[index].data() + port[index].size();
      const auto parsed = std::from_chars(port[index].data(), end, value);
      require(parsed.ec == std::errc{} && parsed.ptr == end && value >= 1024 && value <= 65535,
              "TP2 cluster port differs");
      link.endpoint = {local[index], peer[index], static_cast<std::uint16_t>(value)};
    }
    result.push_back(std::move(link));
  }
  return result;
}

wire::Digest star_connection(const wire::Digest& base, std::uint32_t world, std::uint32_t follower) {
  mirage::detail::Sha256 hash;
  constexpr std::string_view domain{"mirage.tp.star.v1"};
  hash.update(reinterpret_cast<const std::byte*>(domain.data()), domain.size());
  hash.update(base.data(), base.size());
  for (const auto value : {world, follower}) {
    const std::array<std::byte, 4> word{std::byte(value >> 24), std::byte(value >> 16),
                                        std::byte(value >> 8), std::byte(value)};
    hash.update(word.data(), word.size());
  }
  return hash.finish();
}

wire::Digest collective_mode_connection(const wire::Digest& base, std::string_view mode) {
  require(!mode.empty(), "TP collective mode differs");
  mirage::detail::Sha256 hash;
  constexpr std::string_view domain{"mirage.tp.collective-mode.v1"};
  hash.update(reinterpret_cast<const std::byte*>(domain.data()), domain.size());
  hash.update(base.data(), base.size());
  hash.update(reinterpret_cast<const std::byte*>(mode.data()), mode.size());
  return hash.finish();
}

wire::Digest shm_segment_digest(const wire::Digest& key, const wire::Digest& deployment, const wire::Digest& group,
                                std::uint32_t world, std::uint32_t rank) {
  require(rank < world, "TP shm segment rank differs");
  mirage::detail::Sha256 hash;
  constexpr std::string_view domain{"mirage.tp.shm-segment.v1"};
  hash.update(reinterpret_cast<const std::byte*>(domain.data()), domain.size());
  for (const auto* digest : {&key, &deployment, &group}) hash.update(digest->data(), digest->size());
  for (const auto value : {world, rank}) {
    const std::array<std::byte, 4> word{std::byte(value >> 24), std::byte(value >> 16),
                                        std::byte(value >> 8), std::byte(value)};
    hash.update(word.data(), word.size());
  }
  return hash.finish();
}

std::vector<EndpointConfig> star_links(std::vector<EndpointConfig> endpoints, std::uint32_t world,
                                       std::uint32_t rank) {
  require(world >= 2 && rank < world, "TP star world/rank differs");
  require(endpoints.size() == (rank == 0 ? world - 1 : 1U),
          "TP star needs world - 1 follower endpoints on rank 0 and one leader endpoint on a follower");
  if (world == 2) return endpoints;  // the pair keeps its identity
  for (std::size_t index = 0; index < endpoints.size(); ++index) {
    const auto follower = rank == 0 ? static_cast<std::uint32_t>(index + 1) : rank;
    endpoints[index].connection = star_connection(endpoints[index].connection, world, follower);
  }
  return endpoints;
}

wire::Deadline activation_deadline() { return Clock::now() + activation_timeout(); }

wire::Deadline frame_deadline() { return Clock::now() + std::chrono::seconds(300); }

bool peer_closed(int fd) noexcept {
  if (fd < 0) return true;
  pollfd item{fd, static_cast<short>(POLLIN | POLLRDHUP), 0};
  if (::poll(&item, 1, 0) <= 0) return false;
  // TCP reports the peer's close as POLLIN | POLLRDHUP (recv 0), a reset or a
  // socket pair as POLLHUP / POLLERR.
  if ((item.revents & (POLLERR | POLLHUP | POLLRDHUP | POLLNVAL)) != 0) return true;
  if ((item.revents & POLLIN) == 0) return false;
  char byte{};
  const auto peeked = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  return peeked == 0 ||
         (peeked < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

SessionLink::SessionLink(const EndpointConfig& config, std::uint32_t rank)
    : config_(config), rank_(rank), connection_(connect()), fd_(connection_->fd()) {}

SessionLink::SessionLink(const EndpointConfig& config, std::uint32_t rank, int connected_fd)
    : config_(config), rank_(rank), fd_(connected_fd) {
  require(connected_fd >= 0, "TP2 borrowed session endpoint differs");
}

void SessionLink::send(std::uint32_t opcode,std::uint32_t flags,std::uint64_t position,
    std::span<const std::int64_t> values) { send_until(opcode,flags,position,values,frame_deadline()); }
Command SessionLink::receive() { return receive_until(Clock::now()+std::chrono::hours(24*365)); }
bool SessionLink::pending(std::chrono::milliseconds wait) {
  require(rank_ != 0, "TP2 session commands flow from rank 0 to the followers");
  if (cancelled_.load(std::memory_order_acquire) || fd_ < 0) return true;  // receive() reports the failure
  pollfd item{fd_, POLLIN, 0};
  const auto limit = static_cast<int>(std::clamp<std::int64_t>(wait.count(), 0, 1000));
  const int result = ::poll(&item, 1, limit);
  if (result < 0) return errno != EINTR;
  return result > 0;  // readable, hung up or in error: receive() decides
}
void SessionLink::reply(std::uint32_t opcode,std::uint32_t flags,std::uint64_t position,
    std::span<const std::int64_t> values) { reply_until(opcode,flags,position,values,frame_deadline()); }
Command SessionLink::receive_reply() { return receive_reply_until(frame_deadline()); }

void SessionLink::send_until(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                       std::span<const std::int64_t> values,wire::Deadline deadline) try {
  require(rank_ == 0 && values.size() <= session_max_values, "TP2 session command differs");
  const auto sealed = header(sequence_++, opcode, flags, position, values.size());
  require(wire::send_frame(fd_, config_.key, sealed, std::as_bytes(values),
                           session_limits, deadline, cancelled_) ==
              wire::IoStatus::success,
          "TP2 session command send failed");
} catch(...) { abort(); throw; }

// Idle-cheap (poll-based) wait for the next leader step; no busy polling.
Command SessionLink::receive_until(wire::Deadline deadline) try {
  require(rank_ != 0, "TP2 session commands flow from rank 0 to the followers");
  auto& buffer = receive_buffer_;
  const auto frame = wire::receive_frame(
      fd_, config_.key, std::as_writable_bytes(std::span(buffer)),
      session_limits, deadline, cancelled_);
  require(frame.status == wire::IoStatus::success &&
              frame.payload_bytes % sizeof(std::int64_t) == 0,
          "TP2 session command receive failed");
  const auto count = frame.payload_bytes / sizeof(std::int64_t);
  require(frame.header == header(sequence_++, frame.header.owner, frame.header.node,
                                 frame.header.position, count),
          "TP2 session command identity differs");
  return {frame.header.owner, frame.header.node, frame.header.position,
          std::vector<std::int64_t>(buffer.begin(),
                                    buffer.begin() + static_cast<std::ptrdiff_t>(count))};
} catch(...) { abort(); throw; }

bool SessionLink::peer_closed() const noexcept { return tp2_serving::peer_closed(fd_); }

void SessionLink::abort() noexcept {
  cancelled_.store(true, std::memory_order_release);
  if (fd_ >= 0) ::shutdown(fd_, SHUT_RDWR);
}

void SessionLink::reply_until(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                        std::span<const std::int64_t> values,wire::Deadline deadline) try {
  require(rank_ != 0 && values.size() <= session_max_values, "TP2 session reply differs");
  auto sealed = header(reply_sequence_++, opcode, flags, position, values.size());
  sealed.domain |= session_reply_domain;
  require(wire::send_frame(fd_, config_.key, sealed, std::as_bytes(values),
                           session_limits, deadline, cancelled_) == wire::IoStatus::success,
          "TP2 session reply send failed");
} catch(...) { abort(); throw; }

Command SessionLink::receive_reply_until(wire::Deadline deadline) try {
  require(rank_ == 0, "TP2 session replies flow from the followers to rank 0");
  auto& buffer = receive_buffer_;
  const auto frame = wire::receive_frame(
      fd_, config_.key, std::as_writable_bytes(std::span(buffer)),
      reply_limits, deadline, cancelled_);
  require(frame.status == wire::IoStatus::success &&
              frame.payload_bytes % sizeof(std::int64_t) == 0,
          "TP2 session reply receive failed");
  const auto count = frame.payload_bytes / sizeof(std::int64_t);
  const bool health = frame.header.owner == session_health_reply && count == 3;
  const bool hello = frame.header.owner == session_bank_hello_reply && frame.header.position == 0 &&
      count >= 4 && buffer[1] >= 1 && resident_protocol::bank_count(static_cast<std::size_t>(buffer[1])) &&
      ((buffer[0] == 1 && count == 4 + 4 * static_cast<std::size_t>(buffer[1])) ||
       (buffer[0] == 2 && count == 5 + 4 * static_cast<std::size_t>(buffer[1])));
  const bool ready = frame.header.owner == session_joint_ready && count == 4;
  const bool completion = frame.header.owner == session_joint_reply && count >= 12 && count <= 36 &&
      buffer[2] >= 2 && buffer[2] <= 8 && count == 4 + 4 * static_cast<std::size_t>(buffer[2]);
  const bool command_complete = frame.header.owner == session_command_complete &&
      count == session_command_complete_words && buffer[0] == 1;
  const bool pipeline_agreed = frame.header.owner == session_pipeline_agreed &&
      count == session_pipeline_agreement_words && buffer[0] == 1;
  require(health || hello || ready || completion || command_complete || pipeline_agreed, "TP2 session reply opcode or shape differs");
  auto expected = header(reply_sequence_++, frame.header.owner, 0, frame.header.position, count);
  expected.domain |= session_reply_domain;
  require(frame.header == expected, "TP2 session reply identity differs");
  return {frame.header.owner, frame.header.node, frame.header.position,
          std::vector<std::int64_t>(buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(count))};
} catch(...) { abort(); throw; }

std::unique_ptr<wire::PeerConnection> SessionLink::connect() {
  require(config_.endpoint.port < 65535, "TP2 session control port differs");
  const wire::PeerEndpoint endpoint{config_.endpoint.local_ip, config_.endpoint.peer_ip,
                                    static_cast<std::uint16_t>(config_.endpoint.port + 1)};
  const auto until = Clock::now() + std::chrono::minutes(30);
  for (;;) {
    try {
      return std::make_unique<wire::PeerConnection>(rank_ != 0, endpoint, until, cancelled_);
    } catch (const std::exception&) {
      if (rank_ != 0 || Clock::now() >= until) throw;
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }
}

wire::FrameHeader SessionLink::header(std::uint64_t sequence, std::uint32_t opcode,
                                      std::uint32_t flags, std::uint64_t position,
                                      std::size_t count) const {
  return {wire::MessageKind::execute, config_.deployment, config_.connection, sequence,
          0, position, opcode, flags, static_cast<std::uint32_t>(count), 0, 0,
          wire::RemoteStatus::success};
}

void send_long(ControlLink& link, std::uint32_t opcode, std::uint32_t flags,
               std::uint64_t position, std::span<const std::int64_t> values) {
  require((flags & session_continued) == 0, "TP2 session command flags differ");
  do {
    const auto count = std::min(values.size(), session_max_values);
    const bool more = count < values.size();
    link.send(opcode, flags | (more ? session_continued : 0U), position, values.first(count));
    values = values.subspan(count);
  } while (!values.empty());
}

Command receive_long(ControlLink& link, std::size_t max_values) {
  auto command = link.receive();
  const auto bounded = [max_values](const Command& frame, std::size_t accumulated) {
    require(frame.values.size() <= session_max_values && accumulated <= max_values &&
                frame.values.size() <= max_values - accumulated &&
                ((frame.flags & session_continued) == 0 || !frame.values.empty()),
            "TP2 session reassembly exceeds its bound or has an empty continuation");
  };
  bounded(command, 0);
  require(command.opcode != session_health || (command.flags == 0 && command.values.empty()),
          "TP2 session health request differs");
  while ((command.flags & session_continued) != 0) {
    auto next = link.receive();
    require(next.opcode == command.opcode && next.position == command.position &&
                (next.flags & ~session_continued) == (command.flags & ~session_continued),
            "TP2 session multi-frame command differs");
    bounded(next, command.values.size());
    const auto size = command.values.size();
    const auto required = size + next.values.size(); // bounded() proved this sum fits.
    if (required > command.values.capacity()) {
      // Preserve geometric growth for small messages, but cap its backing
      // allocation before insert can apply an unconstrained growth policy.
      const auto growth = std::min(std::max(size, next.values.size()), max_values - size);
      command.values.reserve(size + growth);
    }
    command.values.insert(command.values.end(), next.values.begin(), next.values.end());
    command.flags = next.flags;
  }
  return command;
}

SessionStar::SessionStar(std::vector<std::unique_ptr<SessionLink>> links) : links_(std::move(links)) {
  require(!links_.empty() && links_.size() <= 63, "TP session star needs 1 .. 63 followers");
  for (const auto& link : links_) require(link != nullptr, "TP session star link missing");
}

namespace {
std::vector<std::unique_ptr<SessionLink>> connect_star(std::span<const EndpointConfig> followers) {
  std::vector<std::unique_ptr<SessionLink>> links;
  for (const auto& follower : followers) links.push_back(std::make_unique<SessionLink>(follower, 0));
  return links;
}
}  // namespace

SessionStar::SessionStar(std::span<const EndpointConfig> followers)
    : SessionStar(connect_star(followers)) {}

bool SessionStar::peer_closed() const noexcept {
  return std::any_of(links_.begin(), links_.end(), [](const auto& link) { return link->peer_closed(); });
}

// Every follower gets the frame; a failure on any link (each SessionLink
// aborts itself) aborts the others, so no follower waits on a dead leader.
void SessionStar::send_until(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                             std::span<const std::int64_t> values, wire::Deadline deadline) try {
  for (auto& link : links_) link->send_until(opcode, flags, position, values, deadline);
} catch (...) { abort(); throw; }

void SessionStar::send(std::uint32_t opcode, std::uint32_t flags, std::uint64_t position,
                       std::span<const std::int64_t> values) {
  send_until(opcode, flags, position, values, frame_deadline());
}

Command SessionStar::receive() { throw std::logic_error("TP2 session commands flow from rank 0 to the followers"); }

void SessionStar::reply(std::uint32_t, std::uint32_t, std::uint64_t, std::span<const std::int64_t>) {
  throw std::logic_error("TP2 session replies flow from the followers to rank 0");
}

Command SessionStar::receive_reply() {
  require(links_.size() == 1, "TP2 session star has several followers; read replies per follower");
  return receive_reply_from(0);
}

Command SessionStar::receive_reply_until(wire::Deadline deadline) try {
  require(links_.size() == 1, "TP2 session star has several followers; read replies per follower");
  return links_[0]->receive_reply_until(deadline);
} catch (...) { abort(); throw; }

Command SessionStar::receive_reply_from(std::size_t follower) try {
  require(follower < links_.size(), "TP2 session star follower differs");
  return links_[follower]->receive_reply();
} catch (...) { abort(); throw; }

Command SessionStar::receive_reply_from_until(std::size_t follower, wire::Deadline deadline) try {
  require(follower < links_.size(), "TP2 session star follower differs");
  return links_[follower]->receive_reply_until(deadline);
} catch (...) { abort(); throw; }

void SessionStar::abort() noexcept {
  for (auto& link : links_) link->abort();
}

LoopbackLink::LoopbackLink(std::uint32_t world)
    : world_(world), queues_(world > 1 ? world - 1 : 0), replies_(world > 1 ? world - 1 : 0) {
  require(world >= 2 && world <= 64, "TP2 loopback session world differs");
  for (std::uint32_t rank = 0; rank < world; ++rank) ends_.emplace_back(*this, rank);
}

LoopbackLink::End& LoopbackLink::end(std::uint32_t rank) {
  require(rank < world_, "TP2 loopback session rank differs");
  return ends_[rank];
}

std::size_t LoopbackLink::End::followers() const noexcept { return owner_.world_ - 1; }

void LoopbackLink::End::send(std::uint32_t opcode, std::uint32_t flags,
                             std::uint64_t position,
                             std::span<const std::int64_t> values) {
  require(rank_ == 0 && values.size() <= session_max_values, "TP2 session command differs");
  {
    const std::lock_guard lock(owner_.mutex_);
    require(!owner_.aborted_, "TP2 loopback session link aborted");
    for (auto& queue : owner_.queues_)
      queue.push_back({opcode, flags, position, std::vector<std::int64_t>(values.begin(), values.end())});
  }
  owner_.ready_.notify_all();
}

bool LoopbackLink::End::pending(std::chrono::milliseconds wait) {
  require(rank_ != 0, "TP2 session commands flow from rank 0 to the followers");
  auto& queue = owner_.queues_[rank_ - 1];
  std::unique_lock lock(owner_.mutex_);
  return owner_.ready_.wait_for(lock, wait, [&] { return owner_.aborted_ || !queue.empty(); });
}

Command LoopbackLink::End::receive() {
  require(rank_ != 0, "TP2 session commands flow from rank 0 to the followers");
  auto& queue = owner_.queues_[rank_ - 1];
  std::unique_lock lock(owner_.mutex_);
  owner_.ready_.wait(lock, [&] { return owner_.aborted_ || !queue.empty(); });
  require(!owner_.aborted_, "TP2 loopback session link aborted");
  auto command = std::move(queue.front());
  queue.pop_front();
  return command;
}

void LoopbackLink::End::reply(std::uint32_t opcode, std::uint32_t flags,
                              std::uint64_t position, std::span<const std::int64_t> values) {
  require(rank_ != 0 && values.size() <= session_max_values, "TP2 session reply differs");
  {
    const std::lock_guard lock(owner_.mutex_);
    require(!owner_.aborted_, "TP2 loopback session link aborted");
    owner_.replies_[rank_ - 1].push_back({opcode, flags, position,
                                          std::vector<std::int64_t>(values.begin(), values.end())});
  }
  owner_.ready_.notify_all();
}

Command LoopbackLink::End::receive_reply_from(std::size_t follower) {
  require(rank_ == 0, "TP2 session replies flow from the followers to rank 0");
  require(follower < owner_.replies_.size(), "TP2 loopback session follower differs");
  auto& replies = owner_.replies_[follower];
  std::unique_lock lock(owner_.mutex_);
  owner_.ready_.wait(lock, [&] { return owner_.aborted_ || !replies.empty(); });
  require(!owner_.aborted_, "TP2 loopback session link aborted");
  auto command = std::move(replies.front());
  replies.pop_front();
  return command;
}

Command LoopbackLink::End::receive_reply() {
  require(owner_.world_ == 2, "TP2 loopback session has several followers; read replies per follower");
  return receive_reply_from(0);
}

void LoopbackLink::abort() noexcept {
  {
    const std::lock_guard lock(mutex_);
    aborted_ = true;
  }
  ready_.notify_all();
}

}  // namespace mirage::tp2_serving

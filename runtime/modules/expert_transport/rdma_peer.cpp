#include "rdma_peer.hpp"
#include "frame_codec.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>

#include <arpa/inet.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <poll.h>
#include <rdma/rdma_cma.h>

namespace mirage::expert_transport {
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t copy_chunk = 16 * 1024;

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}
IoStatus interrupted(Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  if (cancelled.load(std::memory_order_acquire)) return IoStatus::cancelled;
  return Clock::now() >= deadline ? IoStatus::timeout : IoStatus::success;
}
void live(Deadline deadline, const std::atomic_bool& cancelled) {
  require(interrupted(deadline, cancelled) == IoStatus::success,
          "RDMA activation cancelled or absolute deadline expired");
}
int remaining_ms(Deadline deadline, const std::atomic_bool& cancelled) {
  live(deadline, cancelled);
  const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
  require(left > 0, "RDMA activation absolute deadline expired");
  return static_cast<int>(std::min<std::int64_t>(left, std::numeric_limits<int>::max()));
}
in_addr private_ipv4(std::string_view text) {
  std::array<char, INET_ADDRSTRLEN> terminated{};
  require(!text.empty() && text.size() < terminated.size() &&
              text.find('\0') == std::string_view::npos,
          "RDMA requires an explicit IPv4 address, not DNS");
  std::memcpy(terminated.data(), text.data(), text.size());
  in_addr result{};
  require(::inet_pton(AF_INET, terminated.data(), &result) == 1,
          "RDMA requires an explicit IPv4 address, not DNS");
  const auto value = ntohl(result.s_addr);
  require((value >> 24) == 10 || (value >> 20) == 0xac1 || (value >> 16) == 0xc0a8,
          "RDMA permits only the explicit RFC1918 interconnect");
  return result;
}
sockaddr_in address(in_addr ip, std::uint16_t port) noexcept {
  sockaddr_in value{};
  value.sin_family = AF_INET;
  value.sin_addr = ip;
  value.sin_port = htons(port);
  return value;
}
bool valid_range(const void* data, std::size_t bytes) noexcept {
  return bytes == 0 || (data && bytes <= std::numeric_limits<std::uintptr_t>::max() -
                                          reinterpret_cast<std::uintptr_t>(data));
}
bool overlaps(const void* a, std::size_t na, const void* b, std::size_t nb) noexcept {
  if (!na || !nb) return false;
  const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
  return x <= y ? y - x < na : x - y < nb;
}
IoStatus copy_bytes(std::byte* output, std::span<const std::byte> input,
                    Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  for (std::size_t offset = 0; offset < input.size();) {
    const auto status = interrupted(deadline, cancelled);
    if (status != IoStatus::success) return status;
    const auto count = std::min(copy_chunk, input.size() - offset);
    std::memcpy(output + offset, input.data() + offset, count);
    offset += count;
  }
  return interrupted(deadline, cancelled);
}
bool nonzero(const Digest& key) noexcept {
  std::byte combined{};
  for (const auto value : key) combined |= value;
  return combined != std::byte{};
}
}  // namespace

struct RdmaPeer::Impl {
  FrameLimits limits{};
  std::size_t capacity{};
  std::unique_ptr<std::byte[]> tx, ingress;
  rdma_event_channel* channel{};
  rdma_cm_id* listener{};
  rdma_cm_id* id{};
  ibv_pd* pd{};
  ibv_cq* cq{};
  ibv_mr* tx_mr{};
  ibv_mr* rx_mr{};
  std::array<char, 64> device{};
  std::uint8_t port{}, gid{};
  std::uint64_t next_wr{1}, tx_wr{}, rx_wr{};
  std::size_t received_bytes{};
  bool tx_pending{}, rx_pending{}, rx_ready{}, connection_started{}, closed{};

  ~Impl() { close(); }

  // Every event obtained from rdma-core is acknowledged before any throwing
  // check or ID destruction. A second connection is rejected, never adopted.
  void discard_event(rdma_cm_event* event) noexcept {
    auto* extra = event->event == RDMA_CM_EVENT_CONNECT_REQUEST &&
                          event->id != id && event->id != listener ? event->id : nullptr;
    if (rdma_ack_cm_event(event) != 0) std::terminate();
    if (extra) {
      (void)rdma_reject(extra, nullptr, 0);
      if (rdma_destroy_id(extra) != 0) std::terminate();
    }
  }
  void close() noexcept {
    if (closed) return;
    closed = true;
    if (id && id->qp) {
      // Notify the remote wait before destroying the local QP. This CM ID is
      // asynchronous, so disconnect initiates teardown without waiting for an
      // event. Peer-already-gone/failed-connect errors do not prevent local
      // retirement; only checked QP destruction authorizes memory reclamation.
      if (connection_started) (void)rdma_disconnect(id);
      ibv_qp_attr error{};
      error.qp_state = IBV_QPS_ERR;
      (void)ibv_modify_qp(id->qp, &error, IBV_QP_STATE);
      // rdma-core 50.0's void rdma_destroy_qp discards this return status.
      // Own the supplied CQ/PD explicitly and check destruction instead: a
      // failed destruction must never be followed by MR/buffer reclamation.
      if (ibv_destroy_qp(id->qp) != 0) std::terminate();
      id->qp = nullptr;
    }
    tx_pending = rx_pending = rx_ready = false;
    if (tx_mr) {
      if (ibv_dereg_mr(tx_mr) != 0) std::terminate();
      tx_mr = nullptr;
    }
    if (rx_mr) {
      if (ibv_dereg_mr(rx_mr) != 0) std::terminate();
      rx_mr = nullptr;
    }
    tx.reset();
    ingress.reset();
    if (cq) {
      if (ibv_destroy_cq(cq) != 0) std::terminate();
      cq = nullptr;
    }
    if (pd) {
      if (ibv_dealloc_pd(pd) != 0) std::terminate();
      pd = nullptr;
    }
    if (id) {
      // Every obtained CM event was already acknowledged in expect_event.
      // Linux destroys unread queued events with their ID (including unread
      // listener requests). Do not call rdma_get_cm_event here: rdma-core 50.0
      // allocates event storage, and an incompletely configured channel could
      // still be blocking. No event is borrowed across an Interface operation.
      if (rdma_destroy_id(id) != 0) std::terminate();
      id = nullptr;
    }
    if (listener) {
      if (rdma_destroy_id(listener) != 0) std::terminate();
      listener = nullptr;
    }
    if (channel) {
      rdma_destroy_event_channel(channel);
      channel = nullptr;
    }
  }
  void expect_event(rdma_cm_event_type wanted, Deadline deadline,
                    const std::atomic_bool& cancelled) {
    for (;;) {
      live(deadline, cancelled);
      pollfd item{channel->fd, POLLIN, 0};
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
      const auto wait = static_cast<int>(std::clamp<std::int64_t>(left, 0, 25));
      const auto count = ::poll(&item, 1, wait);
      if (count < 0 && errno == EINTR) continue;
      require(count >= 0 && !(item.revents & (POLLERR | POLLHUP | POLLNVAL)),
              "RDMA CM event channel failed");
      if (!count) continue;
      rdma_cm_event* event{};
      if (rdma_get_cm_event(channel, &event) != 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
        throw std::runtime_error("RDMA CM event read failed");
      }
      require(event != nullptr, "RDMA CM returned no event");
      if (wanted == RDMA_CM_EVENT_CONNECT_REQUEST &&
          event->event == wanted && event->id && event->id != listener && !id)
        id = event->id; // Own the request even if its status/listener is invalid.
      const bool matched = event->event == wanted && event->status == 0 &&
                           event->id == id &&
                           (wanted != RDMA_CM_EVENT_CONNECT_REQUEST || event->listen_id == listener);
      discard_event(event);
      require(matched, "RDMA unexpected/failed CM event; no reconnect");
      live(deadline, cancelled);
      return;
    }
  }
  void check_endpoint(bool server, in_addr local, in_addr peer, std::uint16_t service_port) {
    const auto* actual_local = rdma_get_local_addr(id);
    const auto* actual_peer = rdma_get_peer_addr(id);
    require(actual_local && actual_peer && actual_local->sa_family == AF_INET &&
                actual_peer->sa_family == AF_INET, "RDMA actual endpoint family differs");
    const auto& a = *reinterpret_cast<const sockaddr_in*>(actual_local);
    const auto& b = *reinterpret_cast<const sockaddr_in*>(actual_peer);
    require(a.sin_addr.s_addr == local.s_addr && b.sin_addr.s_addr == peer.s_addr &&
                a.sin_port != 0 && b.sin_port != 0 &&
                (server ? a.sin_port : b.sin_port) == htons(service_port),
            "RDMA actual local/remote endpoint is not authorized");
  }
  IoStatus post_receive() noexcept {
    if (rx_pending || rx_ready || next_wr == std::numeric_limits<std::uint64_t>::max())
      return IoStatus::io_failure;
    rx_wr = next_wr++;
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uintptr_t>(ingress.get());
    sge.length = static_cast<std::uint32_t>(capacity);
    sge.lkey = rx_mr->lkey;
    ibv_recv_wr wr{}, *bad{};
    wr.wr_id = rx_wr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    if (ibv_post_recv(id->qp, &wr, &bad) != 0) return IoStatus::io_failure;
    rx_pending = true;
    return IoStatus::success;
  }
  void prepare_verbs() {
    require(id && id->verbs && id->verbs->device && id->port_num,
            "RDMA address resolved without a native device/port");
    ibv_device_attr capabilities{};
    require(ibv_query_device(id->verbs, &capabilities) == 0 &&
                capabilities.max_mr_size >= capacity && capabilities.max_qp_wr >= 1 &&
                capabilities.max_sge >= 1 && capabilities.max_cqe >= 2 &&
                capabilities.max_qp >= 1 && capabilities.max_cq >= 1 &&
                capabilities.max_mr >= 2 && capabilities.max_pd >= 1 &&
                id->port_num <= capabilities.phys_port_cnt,
            "RDMA device capacity is insufficient");
    ibv_port_attr properties{};
    require(ibv_query_port(id->verbs, id->port_num, &properties) == 0 &&
                properties.state == IBV_PORT_ACTIVE && properties.link_layer == IBV_LINK_LAYER_ETHERNET &&
                properties.max_msg_sz >= capacity,
            "RDMA requires an active Ethernet port with sufficient message capacity");
    const auto* name = ibv_get_device_name(id->verbs->device);
    const auto name_bytes = name ? ::strnlen(name, device.size()) : device.size();
    require(name_bytes < device.size(), "RDMA device name is invalid");
    std::memcpy(device.data(), name, name_bytes + 1);
    port = id->port_num;
    pd = ibv_alloc_pd(id->verbs);
    require(pd, "RDMA protection domain allocation failed");
    cq = ibv_create_cq(id->verbs, 2, nullptr, nullptr, 0);
    require(cq && cq->cqe >= 2, "RDMA completion queue allocation/capacity failed");
    tx = std::make_unique<std::byte[]>(capacity);
    ingress = std::make_unique<std::byte[]>(capacity);
    tx_mr = ibv_reg_mr(pd, tx.get(), capacity, 0);
    require(tx_mr, "RDMA TX registration failed");
    rx_mr = ibv_reg_mr(pd, ingress.get(), capacity, IBV_ACCESS_LOCAL_WRITE);
    require(rx_mr, "RDMA ingress registration failed");
    ibv_qp_init_attr attributes{};
    attributes.send_cq = attributes.recv_cq = cq;
    attributes.qp_type = IBV_QPT_RC;
    attributes.cap.max_send_wr = attributes.cap.max_recv_wr = 1;
    attributes.cap.max_send_sge = attributes.cap.max_recv_sge = 1;
    require(rdma_create_qp(id, pd, &attributes) == 0 && id->qp,
            "RDMA RC queue pair creation failed");
    require(id->qp->qp_type == IBV_QPT_RC && id->qp->pd == pd &&
                id->qp->send_cq == cq && id->qp->recv_cq == cq &&
                attributes.cap.max_send_wr >= 1 && attributes.cap.max_recv_wr >= 1 &&
                attributes.cap.max_send_sge >= 1 && attributes.cap.max_recv_sge >= 1,
            "RDMA actual queue pair capacity differs");
    require(post_receive() == IoStatus::success, "RDMA initial ingress receive failed");
  }
  void initialize(bool server, std::string_view local_text, std::string_view peer_text,
                  std::uint16_t service_port, FrameLimits bound, Deadline deadline,
                  const std::atomic_bool& cancelled) {
    const auto local_ip = private_ipv4(local_text), peer_ip = private_ipv4(peer_text);
    require(local_ip.s_addr != peer_ip.s_addr && service_port >= 1024,
            "RDMA requires distinct explicit endpoints and port >= 1024");
    require(bound.payload_bytes <= std::numeric_limits<std::uint32_t>::max() - wire_header_bytes &&
                bound.payload_bytes <= std::numeric_limits<std::size_t>::max() / 2 - wire_header_bytes,
            "RDMA frame/registration capacity overflows");
    limits = bound;
    capacity = wire_header_bytes + limits.payload_bytes;
    live(deadline, cancelled);
    channel = rdma_create_event_channel();
    require(channel && channel->fd >= 0, "RDMA CM channel allocation failed");
    const auto flags = ::fcntl(channel->fd, F_GETFL), descriptor_flags = ::fcntl(channel->fd, F_GETFD);
    require(flags >= 0 && descriptor_flags >= 0 &&
                ::fcntl(channel->fd, F_SETFL, flags | O_NONBLOCK) == 0 &&
                ::fcntl(channel->fd, F_SETFD, descriptor_flags | FD_CLOEXEC) == 0,
            "RDMA CM channel cannot become nonblocking/CLOEXEC");
    auto local = address(local_ip, server ? service_port : 0);
    if (server) {
      require(rdma_create_id(channel, &listener, nullptr, RDMA_PS_TCP) == 0 && listener,
              "RDMA listener ID allocation failed");
      require(rdma_bind_addr(listener, reinterpret_cast<sockaddr*>(&local)) == 0 &&
                  rdma_listen(listener, 1) == 0, "RDMA explicit listen failed");
      expect_event(RDMA_CM_EVENT_CONNECT_REQUEST, deadline, cancelled);
      check_endpoint(server, local_ip, peer_ip, service_port);
    } else {
      require(rdma_create_id(channel, &id, nullptr, RDMA_PS_TCP) == 0 && id,
              "RDMA active ID allocation failed");
      auto peer = address(peer_ip, service_port);
      require(rdma_resolve_addr(id, reinterpret_cast<sockaddr*>(&local),
                  reinterpret_cast<sockaddr*>(&peer), remaining_ms(deadline, cancelled)) == 0,
              "RDMA explicit address resolution failed");
      expect_event(RDMA_CM_EVENT_ADDR_RESOLVED, deadline, cancelled);
      require(rdma_resolve_route(id, remaining_ms(deadline, cancelled)) == 0,
              "RDMA route resolution failed");
      expect_event(RDMA_CM_EVENT_ROUTE_RESOLVED, deadline, cancelled);
    }
    live(deadline, cancelled);
    prepare_verbs();
    live(deadline, cancelled);
    rdma_conn_param parameters{};
    // Finite RC hardware retries are not application-frame replay. No READ or
    // atomic resources, no SRQ, no CM private-data identity/key replacement.
    parameters.retry_count = parameters.rnr_retry_count = 6;
    require((server ? rdma_accept(id, &parameters) : rdma_connect(id, &parameters)) == 0,
            "RDMA connection request failed; no reconnect");
    connection_started = true;
    expect_event(RDMA_CM_EVENT_ESTABLISHED, deadline, cancelled);
    ibv_qp_attr actual{};ibv_qp_init_attr initial{};
    require(ibv_query_qp(id->qp,&actual,IBV_QP_AV|IBV_QP_PORT,&initial)==0 &&
                actual.ah_attr.is_global && actual.port_num==port && port!=0,
            "RDMA established QP global address vector/port query failed");
    gid=actual.ah_attr.grh.sgid_index;
    check_endpoint(server, local_ip, peer_ip, service_port);
    if (listener) {
      require(rdma_destroy_id(listener) == 0, "RDMA listener retirement failed");
      listener = nullptr;
    }
    live(deadline, cancelled);
  }
  bool caller_range(const void* data, std::size_t bytes) const noexcept {
    return valid_range(data, bytes) && !overlaps(data, bytes, tx.get(), capacity) &&
           !overlaps(data, bytes, ingress.get(), capacity);
  }
  IoStatus poll_completions() noexcept {
    std::array<ibv_wc, 2> completions{};
    const auto count = ibv_poll_cq(cq, static_cast<int>(completions.size()), completions.data());
    if (count < 0 || count > static_cast<int>(completions.size())) return IoStatus::io_failure;
    for (int i = 0; i < count; ++i) {
      const auto& c = completions[static_cast<std::size_t>(i)];
      // On error only wr_id/status/qp_num/vendor_err are defined by verbs.
      if (c.status != IBV_WC_SUCCESS || c.qp_num != id->qp->qp_num) return IoStatus::io_failure;
      if (tx_pending && c.wr_id == tx_wr && c.opcode == IBV_WC_SEND) {
        tx_pending = false;
      } else if (rx_pending && c.wr_id == rx_wr && c.opcode == IBV_WC_RECV && c.wc_flags == 0) {
        if (c.byte_len > capacity) return IoStatus::invalid_frame;
        rx_pending = false;
        rx_ready = true;
        received_bytes = c.byte_len;
      } else {
        return IoStatus::io_failure; // Stale/duplicate WR or unexpected opcode.
      }
    }
    return IoStatus::success;
  }
  IoStatus wait(bool sending, Deadline deadline, const std::atomic_bool& cancelled, bool idle = false) noexcept {
    for (;;) {
      auto status = interrupted(deadline, cancelled);
      if (status != IoStatus::success) return status;
      if (sending ? !tx_pending : rx_ready) return IoStatus::success;
      status = poll_completions();
      if (status != IoStatus::success) return status;
      // Like STREAM HUP with unread bytes, a completed message is still usable
      // when a disconnect arrives immediately after it. Authenticate it first.
      if (sending ? !tx_pending : rx_ready) return interrupted(deadline, cancelled);
      pollfd event{channel->fd, POLLIN, 0};
      const auto pending = ::poll(&event, 1, idle ? 1 : 0);
      if (pending < 0 && errno != EINTR) return IoStatus::io_failure;
      if (pending > 0) {
        // Close the CQ-poll/CM-readiness race: the final RECV may have become
        // visible between those two observations.
        status = poll_completions();
        if (status != IoStatus::success) return status;
        return (sending ? !tx_pending : rx_ready) ? interrupted(deadline, cancelled)
                                                  : IoStatus::closed;
      }
      // CQ polling uses fixed storage. A pending CM event fails the operation;
      // ID destruction discards it without hot-path CM event allocation.
    }
  }
  IoStatus fail(IoStatus status) noexcept {
    close();
    return status;
  }
  IoStatus send(const Digest& key, const FrameHeader& header, std::span<const std::byte> payload,
                Deadline deadline, const std::atomic_bool& cancelled) noexcept {
    if (closed) return IoStatus::closed;
    if (tx_pending || payload.size() > limits.payload_bytes || !caller_range(payload.data(), payload.size()))
      return fail(IoStatus::invalid_frame);
    detail::WireHeader wire{};
    auto status = detail::seal_header(key, header, payload, limits, wire, deadline, cancelled);
    if (status != IoStatus::success) return fail(status);
    std::memcpy(tx.get(), wire.data(), wire.size());
    status = copy_bytes(tx.get() + wire_header_bytes, payload, deadline, cancelled);
    if (status != IoStatus::success) return fail(status);
    if (next_wr == std::numeric_limits<std::uint64_t>::max()) return fail(IoStatus::io_failure);
    tx_wr = next_wr++;
    ibv_sge sge{};
    sge.addr = reinterpret_cast<std::uintptr_t>(tx.get());
    sge.length = static_cast<std::uint32_t>(wire_header_bytes + payload.size());
    sge.lkey = tx_mr->lkey;
    ibv_send_wr wr{}, *bad{};
    wr.wr_id = tx_wr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED;
    status = interrupted(deadline, cancelled);
    if (status != IoStatus::success) return fail(status);
    if (ibv_post_send(id->qp, &wr, &bad) != 0) return fail(IoStatus::io_failure);
    tx_pending = true;
    status = wait(true, deadline, cancelled);
    return status == IoStatus::success ? status : fail(status);
  }
  ReceivedFrame receive(const Digest& key, std::span<std::byte> output,
                        Deadline deadline, const std::atomic_bool& cancelled) noexcept {
    if (closed) return {IoStatus::closed};
    if (!rx_pending && !rx_ready) return {fail(IoStatus::closed)};
    if (!nonzero(key)) return {fail(IoStatus::authentication_failed)};
    if (!caller_range(output.data(), output.size())) return {fail(IoStatus::invalid_frame)};
    auto status = wait(false, deadline, cancelled);
    if (status != IoStatus::success) return {fail(status)};
    if (received_bytes < wire_header_bytes) return {fail(IoStatus::invalid_frame)};
    detail::WireHeader wire{};
    std::memcpy(wire.data(), ingress.get(), wire.size());
    FrameHeader header;
    std::size_t bytes{};
    if (!detail::admit_header(wire, limits, output.size(), header, bytes) ||
        received_bytes - wire_header_bytes != bytes) return {fail(IoStatus::invalid_frame)};
    const std::span<const std::byte> body(ingress.get() + wire_header_bytes, bytes);
    status = detail::authenticate_body(key, wire, body, deadline, cancelled);
    if (status != IoStatus::success) return {fail(status)};
    status = copy_bytes(output.data(), body, deadline, cancelled);
    if (status != IoStatus::success) return {fail(status)};
    rx_ready = false;
    received_bytes = 0;
    // A valid close/ACK is the last incoming frame. Reposting after it could
    // fail because the peer has already disconnected and incorrectly discard
    // the complete authenticated ACK. Keep TX alive for the caller's close ACK.
    status = header.kind == MessageKind::close ? IoStatus::success : post_receive();
    if (status == IoStatus::success) status = interrupted(deadline, cancelled);
    if (status != IoStatus::success) return {fail(status)};
    return {IoStatus::success, header, bytes};
  }
};

RdmaPeer::RdmaPeer(bool server, std::string_view local_ip, std::string_view peer_ip,
                   std::uint16_t port, FrameLimits limits, Deadline deadline,
                   const std::atomic_bool& cancelled) : impl_(std::make_unique<Impl>()) {
  // If initialization throws, the already-owned Impl retires every successful
  // partial allocation before its buffer members can be destroyed.
  impl_->initialize(server, local_ip, peer_ip, port, limits, deadline, cancelled);
}
RdmaPeer::~RdmaPeer() = default;
IoStatus RdmaPeer::send(const Digest& key, const FrameHeader& header, std::span<const std::byte> payload,
                        Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  return impl_->send(key, header, payload, deadline, cancelled);
}
IoStatus RdmaPeer::wait_receive(const std::atomic_bool& cancelled) noexcept {
  if(impl_->closed) return IoStatus::closed;
  const auto status=impl_->wait(false,Deadline::max(),cancelled,true);
  return status==IoStatus::success ? status : impl_->fail(status);
}
ReceivedFrame RdmaPeer::receive(const Digest& key, std::span<std::byte> payload,
                               Deadline deadline, const std::atomic_bool& cancelled) noexcept {
  return impl_->receive(key, payload, deadline, cancelled);
}
void RdmaPeer::close() noexcept { impl_->close(); }
const char* RdmaPeer::device_name() const noexcept { return impl_->device.data(); }
std::uint8_t RdmaPeer::port_number() const noexcept { return impl_->port; }
std::uint8_t RdmaPeer::gid_index() const noexcept { return impl_->gid; }
std::size_t RdmaPeer::registered_bytes() const noexcept {
  return (impl_->tx_mr ? impl_->capacity : 0) + (impl_->rx_mr ? impl_->capacity : 0);
}
}  // namespace mirage::expert_transport

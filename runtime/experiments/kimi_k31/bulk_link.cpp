#include "bulk_link.hpp"
#include "rdma_gather_plan.hpp"

#include <arpa/inet.h>
#include <infiniband/verbs.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace mirage::k31 {
namespace {
using namespace mirage::tp2_serving;
using namespace std::chrono_literals;
constexpr unsigned ranks = 4;
constexpr size_t capacity = 3u << 20;
using Bytes = std::vector<std::byte>;

void require(bool ok, const char* why) {
  if (!ok)
    throw std::runtime_error(why);
}

// Rank 0's frontend broadcasts four length-delimited records via the
// authenticated worker pipes. No peer discovery service or TCP listener.
std::array<Bytes, ranks> exchange(std::span<const std::byte> local) {
  std::cout << "link " << local.size() << "\n";
  std::cout.write(reinterpret_cast<const char*>(local.data()), local.size()).flush();
  std::array<Bytes, ranks> records;
  for (auto& b : records) {
    uint32_t size = 0;
    require(bool(std::cin.read(reinterpret_cast<char*>(&size), 4)) && size && size <= 65536,
            "bad link record length");
    b.resize(size);
    require(bool(std::cin.read(reinterpret_cast<char*>(b.data()), size)), "short link record");
  }
  return records;
}

struct Devices {
  int count = 0;
  ibv_device** list = ibv_get_device_list(&count);
  ~Devices() {
    if (list)
      ibv_free_device_list(list);
  }
  ibv_context* open(const std::string& name) const {
    for (int i = 0; i < count; i++)
      if (ibv_get_device_name(list[i]) == name)
        return ibv_open_device(list[i]);
    return nullptr;
  }
  std::vector<RdmaAddress> addresses() const {
    std::vector<RdmaAddress> out;
    for (int i = 0; i < count; i++) {
      std::unique_ptr<ibv_context, decltype(&ibv_close_device)> ctx(ibv_open_device(list[i]),
                                                                    ibv_close_device);
      ibv_port_attr port{};
      if (!ctx || ibv_query_port(ctx.get(), 1, &port) != 0 || port.state != IBV_PORT_ACTIVE ||
          port.link_layer != IBV_LINK_LAYER_ETHERNET)
        continue;
      for (int g = 0; g < port.gid_tbl_len && g <= 255; ++g) {
        ibv_gid_entry entry{};
        if (ibv_query_gid_ex(ctx.get(), 1, g, &entry, 0) != 0 || entry.gid_type != IBV_GID_TYPE_ROCE_V2)
          continue;
        in6_addr ip{};
        std::memcpy(&ip, entry.gid.raw, 16);
        if (!IN6_IS_ADDR_V4MAPPED(&ip))
          continue;
        RdmaAddress addr;
        addr.device = ibv_get_device_name(list[i]);
        addr.gid_index = g;
        std::memcpy(&addr.ipv4, ip.s6_addr + 12, 4);
        addr.ipv4 = ntohl(addr.ipv4);
        std::memcpy(addr.gid.data(), ip.s6_addr, 16);
        out.push_back(addr);
      }
    }
    return out;
  }
};

struct Peer {
  uint32_t number = 0, psn = 0, mtu = 0;
};

// Each directed edge has its own RC queue. SEND/RECV exposes no remote
// memory keys. A buffer is reused only following its local completion.
struct Channel {
  ibv_context* context = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  Peer local;
  RdmaAddress from, to;
  ~Channel() {
    if (qp)
      ibv_destroy_qp(qp);
    if (mr)
      ibv_dereg_mr(mr);
    if (cq)
      ibv_destroy_cq(cq);
    if (pd)
      ibv_dealloc_pd(pd);
    if (context)
      ibv_close_device(context);
  }
  void init(const Devices& devices, const RdmaAddress& a, const RdmaAddress& b, void* data) {
    from = a;
    to = b;
    context = devices.open(a.device);
    ibv_port_attr port{};
    require(context && !ibv_query_port(context, a.port, &port), "RoCE port unavailable");
    pd = ibv_alloc_pd(context);
    cq = ibv_create_cq(context, 8, nullptr, nullptr, 0);
    require(pd && cq, "RoCE allocation failed");
    mr = ibv_reg_mr(pd, data, capacity, IBV_ACCESS_LOCAL_WRITE);
    require(mr, "RoCE buffer registration failed");
    ibv_qp_init_attr init{};
    init.send_cq = init.recv_cq = cq;
    init.qp_type = IBV_QPT_RC;
    init.cap.max_send_wr = init.cap.max_recv_wr = 2;
    init.cap.max_send_sge = init.cap.max_recv_sge = 1;
    qp = ibv_create_qp(pd, &init);
    require(qp, "RoCE queue creation failed");
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.port_num = a.port;
    require(!ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
            "RoCE queue INIT failed");
    local = {qp->qp_num, std::random_device{}() & 0xffffffu, static_cast<uint32_t>(port.active_mtu)};
  }
  void connect(Peer remote) {
    require(remote.number && remote.mtu >= IBV_MTU_256 && remote.mtu <= IBV_MTU_4096, "missing RoCE peer");
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_RTR;
    a.path_mtu = static_cast<ibv_mtu>(std::min(local.mtu, remote.mtu));
    a.dest_qp_num = remote.number;
    a.rq_psn = remote.psn;
    a.max_dest_rd_atomic = 1;
    a.min_rnr_timer = 1;
    a.ah_attr.is_global = 1;
    a.ah_attr.port_num = from.port;
    std::memcpy(a.ah_attr.grh.dgid.raw, to.gid.data(), 16);
    a.ah_attr.grh.sgid_index = from.gid_index;
    a.ah_attr.grh.hop_limit = 1;
    require(!ibv_modify_qp(qp, &a,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                               IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
            "RoCE queue RTR failed");
    a = {};
    a.qp_state = IBV_QPS_RTS;
    a.timeout = 14;
    a.retry_cnt = 7;
    a.rnr_retry = 7;
    a.sq_psn = local.psn;
    a.max_rd_atomic = 1;
    require(!ibv_modify_qp(qp, &a,
                           IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                               IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC),
            "RoCE queue RTS failed");
  }
  bool wait(ibv_wc& wc, const std::atomic<bool>& stopped, bool idle = false) const {
    auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; !stopped.load(std::memory_order_relaxed); ++i) {
      int n = ibv_poll_cq(cq, 1, &wc);
      require(n >= 0 && (!n || wc.status == IBV_WC_SUCCESS), "RoCE transfer failed");
      if (n)
        return true;
      if ((i & 255) == 255) {
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (!idle)
          require(elapsed < 30s, "RoCE transfer timed out");
        if (elapsed > 1ms)
          std::this_thread::sleep_for(idle && elapsed > 20ms ? 1ms : 40us);
      }
    }
    return false;
  }
  void send(uint32_t stamp, uint32_t len, const std::atomic<bool>& stopped) const {
    require(len && len <= capacity, "bad RoCE send size");
    ibv_sge sg{reinterpret_cast<uintptr_t>(mr->addr), len, mr->lkey};
    ibv_send_wr wr{}, *bad = nullptr;
    wr.sg_list = &sg;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND_WITH_IMM;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.imm_data = htonl(stamp);
    ibv_wc wc{};
    require(!ibv_post_send(qp, &wr, &bad) && wait(wc, stopped), "RoCE send interrupted");
  }
  bool receive(ibv_wc& wc, const std::atomic<bool>& stopped, bool idle = false) const {
    ibv_sge sg{reinterpret_cast<uintptr_t>(mr->addr), capacity, mr->lkey};
    ibv_recv_wr wr{}, *bad = nullptr;
    wr.sg_list = &sg;
    wr.num_sge = 1;
    require(!ibv_post_recv(qp, &wr, &bad), "RoCE receive failed");
    if (!wait(wc, stopped, idle))
      return false;
    require((wc.wc_flags & IBV_WC_WITH_IMM) && wc.byte_len && wc.byte_len <= capacity, "bad RoCE input");
    return true;
  }
};
} // namespace

struct BulkLink::State {
  Bytes data = Bytes(capacity), relay;
  std::unique_ptr<Channel> input, output, up, down;
  std::atomic<bool> stopped{false};
  std::thread forward;
  explicit State(unsigned rank) {
    require(rank < ranks, "invalid stage rank");
    Devices devices;
    std::vector<std::vector<RdmaAddress>> addresses;
    for (const auto& frame : exchange(encode_addresses(devices.addresses())))
      addresses.push_back(decode_addresses(frame));
    auto plan = plan_ring(addresses, 1);
    constexpr size_t hops = 2 * (ranks - 1);
    std::array<Peer, hops> peers{};
    std::array<Channel*, hops> channels{};
    std::array<unsigned, hops> targets{};
    auto edge = [&](unsigned id, unsigned src, unsigned dst) {
      if (rank != src && rank != dst)
        return;
      unsigned other = rank == src ? dst : src;
      const auto& link = plan.links[rank].at(plan.peer_link(other, rank));
      require(link.peer == other, "RoCE peer mismatch");
      auto device = link.devices.at(0);
      auto& endpoint = rank == src ? (rank == id / 2 ? output : down) : (rank == id / 2 + 1 ? input : up);
      require(!endpoint, "duplicate RoCE channel");
      bool proxy = rank != id / 2 && rank != id / 2 + 1;
      if (proxy && relay.empty())
        relay.resize(capacity);
      endpoint = std::make_unique<Channel>();
      endpoint->init(devices, addresses[rank].at(device.local), addresses[other].at(device.peer),
                     proxy ? relay.data() : data.data());
      channels[id] = endpoint.get();
      targets[id] = other;
      peers[id] = endpoint->local;
    };
    for (unsigned r = 0; r + 1 < ranks; ++r) {
      if (plan.relay_target[r] == r + 1) {
        edge(2 * r, r, plan.relay[r]);
        edge(2 * r + 1, plan.relay[r], r + 1);
      } else
        edge(2 * r, r, r + 1);
    }
    auto remote = exchange(std::as_bytes(std::span(peers)));
    for (size_t i = 0; i < hops; ++i)
      if (channels[i]) {
        const auto& rec = remote[targets[i]];
        require(rec.size() == sizeof(peers), "bad RoCE handshake");
        Peer peer{};
        std::memcpy(&peer, rec.data() + sizeof(Peer) * i, sizeof(Peer));
        channels[i]->connect(peer);
      }
    require(bool(input) == (rank > 0) && bool(output) == (rank < 3) && bool(up) == bool(down),
            "invalid RoCE route");
    if (up)
      forward = std::thread([this]() {
        try {
          ibv_wc wc{};
          while (up->receive(wc, stopped, true))
            down->send(ntohl(wc.imm_data), wc.byte_len, stopped);
        } catch (const std::exception& e) {
          if (!stopped.exchange(true))
            std::cerr << "Kimi RoCE relay: " << e.what() << "\n";
        }
      });
  }
  ~State() {
    stopped = true;
    if (forward.joinable())
      forward.join();
  }
};

BulkLink::BulkLink(unsigned rank) : state(std::make_unique<State>(rank)) {}
BulkLink::~BulkLink() = default;
void* BulkLink::buffer() const { return state->data.data(); }
void BulkLink::receive(uint32_t position, size_t bytes) {
  ibv_wc wc{};
  require(state->input && state->input->receive(wc, state->stopped) && ntohl(wc.imm_data) == position &&
              wc.byte_len == bytes,
          "RoCE activation position or size mismatch");
}
void BulkLink::send(uint32_t position, size_t bytes) {
  require(state->output && bytes <= capacity, "invalid outgoing RoCE activation");
  state->output->send(position, bytes, state->stopped);
}
} // namespace mirage::k31

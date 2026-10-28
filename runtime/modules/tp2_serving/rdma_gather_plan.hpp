// Topology plan of the RDMA decode gather (rdma_gather.hpp): derived from the
// hosts' own RoCE configuration, never from a cabling document. Every rank
// reports the IPv4 RoCE v2 GIDs of its RDMA devices; two ranks whose devices
// share a /24 are joined by a cable (the four-Spark ring has one subnet per
// cable and PCIe function: 10.10.12/13 r0-r1, 10.10.23/24 r1-r2, 10.10.34/35
// r2-r3, 10.10.14/15 r3-r0). The plan is a function of the table alone, so
// every rank computes the same one (the bootstrap compares a digest).
//
// World 4 is a ring: each rank has two links (to next and to prev along the
// cycle from rank 0). The two diagonals (r, r + 2) have no cable; a diagonal
// slot is relayed by one neighbour's proxy thread, which re-posts the received
// bytes unchanged (bit-exact by construction). Origin o is relayed by next[o]
// when o's position on the cycle is even, by prev[o] when odd, so every rank
// relays exactly one origin and every directed link carries two slots per
// gather (its own and one relayed part). World 2 is one link, no relay.
//
// Pure C++20 (no verbs, no CUDA): the host test mirage_tp2_rdma_plan_test
// covers the plan and the codecs.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace mirage::tp2_serving {

// One IPv4 RoCE v2 entry of a local RDMA device's GID table.
struct RdmaAddress final {
  std::string device;                    // ibv device name (rocep1s0f0, roceP2p1s0f0, ..)
  std::uint8_t port{1};
  std::uint8_t gid_index{};
  std::uint32_t ipv4{};                  // host order
  std::array<std::uint8_t, 16> gid{};    // the IPv4-mapped GID (::ffff:a.b.c.d)
  bool operator==(const RdmaAddress&) const = default;
};

struct RdmaLinkDevice final {
  std::size_t local{};   // index into this rank's addresses
  std::size_t peer{};    // index into the peer's addresses
  bool operator==(const RdmaLinkDevice&) const = default;
};

// One cable as this rank uses it: the peer and the device pairs (one queue
// pair each; a slot is split over them in 16-byte units).
struct RdmaLink final {
  std::uint32_t peer{};
  std::vector<RdmaLinkDevice> devices;
  bool operator==(const RdmaLink&) const = default;
};

struct RdmaPlan final {
  std::uint32_t world{};
  std::size_t devices_per_link{};
  std::vector<std::uint32_t> next, prev;              // along the cycle from rank 0
  std::vector<std::vector<RdmaLink>> links;           // per rank: [0] to next, [1] to prev (world 2: one link)
  // relay[o]: the rank that relays origin o to its diagonal (world when none);
  // relay_target[o]: that diagonal.
  std::vector<std::uint32_t> relay, relay_target;

  // The link of `rank` that carries origin `origin`'s bytes in (direct from a
  // neighbour, or from the relaying neighbour). links[rank].size() when none.
  [[nodiscard]] std::size_t inbound_link(std::uint32_t rank, std::uint32_t origin) const noexcept {
    if (rank >= world || origin >= world || origin == rank) return links[rank].size();
    const std::uint32_t via = relay[origin] < world && relay_target[origin] == rank ? relay[origin] : origin;
    for (std::size_t index = 0; index < links[rank].size(); ++index)
      if (links[rank][index].peer == via) return index;
    return links[rank].size();
  }
  // The origin this rank relays (world when none) and the link it forwards on.
  [[nodiscard]] std::uint32_t relayed_origin(std::uint32_t rank) const noexcept {
    for (std::uint32_t origin = 0; origin < world; ++origin)
      if (relay[origin] == rank) return origin;
    return world;
  }
  [[nodiscard]] std::size_t relay_out_link(std::uint32_t rank) const noexcept {
    const auto origin = relayed_origin(rank);
    if (origin >= world) return links[rank].size();
    for (std::size_t index = 0; index < links[rank].size(); ++index)
      if (links[rank][index].peer == relay_target[origin]) return index;
    return links[rank].size();
  }
  // The index of the link on `peer`'s side that faces `rank`.
  [[nodiscard]] std::size_t peer_link(std::uint32_t rank, std::uint32_t peer) const noexcept {
    for (std::size_t index = 0; index < links[peer].size(); ++index)
      if (links[peer][index].peer == rank) return index;
    return links[peer].size();
  }
};

namespace rdma_plan_detail {

inline void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(std::string("RDMA gather plan: ") + why);
}

// Preference among the functions of one physical port: the plain PCIe function
// (rocep1s0f0) before the second one (roceP2p1s0f0), then by name.
inline bool preferred(const RdmaAddress& a, const RdmaAddress& b) {
  const bool a2 = a.device.find("P2") != std::string::npos, b2 = b.device.find("P2") != std::string::npos;
  if (a2 != b2) return !a2;
  return a.device < b.device;
}

class Writer final {
 public:
  void u8(std::uint8_t v) { bytes_.push_back(static_cast<std::byte>(v)); }
  void u32(std::uint32_t v) { for (int i = 0; i < 4; ++i) u8(static_cast<std::uint8_t>(v >> (8 * i))); }
  void u64(std::uint64_t v) { for (int i = 0; i < 8; ++i) u8(static_cast<std::uint8_t>(v >> (8 * i))); }
  void bytes(std::span<const std::uint8_t> v) { for (auto b : v) u8(b); }
  void string(const std::string& s) {
    require(s.size() <= 255, "string too long");
    u8(static_cast<std::uint8_t>(s.size()));
    for (char c : s) u8(static_cast<std::uint8_t>(c));
  }
  void blob(std::span<const std::byte> v) {
    require(v.size() <= 0xffffffffULL, "blob too long");
    u32(static_cast<std::uint32_t>(v.size()));
    bytes_.insert(bytes_.end(), v.begin(), v.end());
  }
  [[nodiscard]] std::vector<std::byte> take() { return std::move(bytes_); }

 private:
  std::vector<std::byte> bytes_;
};

class Reader final {
 public:
  explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}
  std::uint8_t u8() {
    require(at_ < bytes_.size(), "truncated");
    return std::to_integer<std::uint8_t>(bytes_[at_++]);
  }
  std::uint32_t u32() {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(u8()) << (8 * i);
    return v;
  }
  std::uint64_t u64() {
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(u8()) << (8 * i);
    return v;
  }
  template <std::size_t N>
  std::array<std::uint8_t, N> bytes() {
    std::array<std::uint8_t, N> out{};
    for (auto& b : out) b = u8();
    return out;
  }
  std::string string() {
    const auto n = u8();
    std::string s;
    for (std::size_t i = 0; i < n; ++i) s.push_back(static_cast<char>(u8()));
    return s;
  }
  std::vector<std::byte> blob() {
    const auto n = u32();
    require(n <= bytes_.size() - at_, "truncated blob");
    std::vector<std::byte> out(bytes_.begin() + static_cast<std::ptrdiff_t>(at_),
                               bytes_.begin() + static_cast<std::ptrdiff_t>(at_ + n));
    at_ += n;
    return out;
  }
  [[nodiscard]] bool done() const noexcept { return at_ == bytes_.size(); }

 private:
  std::span<const std::byte> bytes_;
  std::size_t at_{};
};

}  // namespace rdma_plan_detail

// ---- codecs (little-endian, bounds-checked; a malformed frame throws) -------

[[nodiscard]] inline std::vector<std::byte> encode_addresses(std::span<const RdmaAddress> addresses) {
  rdma_plan_detail::Writer w;
  w.u32(static_cast<std::uint32_t>(addresses.size()));
  for (const auto& a : addresses) {
    w.string(a.device);
    w.u8(a.port);
    w.u8(a.gid_index);
    w.u32(a.ipv4);
    w.bytes(a.gid);
  }
  return w.take();
}
[[nodiscard]] inline std::vector<RdmaAddress> decode_addresses(std::span<const std::byte> bytes) {
  rdma_plan_detail::Reader r(bytes);
  const auto count = r.u32();
  rdma_plan_detail::require(count <= 64, "too many addresses");
  std::vector<RdmaAddress> out(count);
  for (auto& a : out) {
    a.device = r.string();
    a.port = r.u8();
    a.gid_index = r.u8();
    a.ipv4 = r.u32();
    a.gid = r.bytes<16>();
  }
  rdma_plan_detail::require(r.done(), "trailing bytes");
  return out;
}

// A table of per-rank blobs (the bootstrap's gathered frames).
[[nodiscard]] inline std::vector<std::byte> encode_table(std::span<const std::vector<std::byte>> blobs) {
  rdma_plan_detail::Writer w;
  w.u32(static_cast<std::uint32_t>(blobs.size()));
  for (const auto& b : blobs) w.blob(b);
  return w.take();
}
[[nodiscard]] inline std::vector<std::vector<std::byte>> decode_table(std::span<const std::byte> bytes) {
  rdma_plan_detail::Reader r(bytes);
  const auto count = r.u32();
  rdma_plan_detail::require(count <= 64, "too many table rows");
  std::vector<std::vector<std::byte>> out(count);
  for (auto& b : out) b = r.blob();
  rdma_plan_detail::require(r.done(), "trailing bytes");
  return out;
}

// ---- the plan -----------------------------------------------------------------

// `addresses[r]`: rank r's IPv4 RoCE v2 entries. Throws when the table is not
// a ring of `world` hosts with at least `devices_per_link` device pairs on
// every cable. World 2 and 4 only.
[[nodiscard]] inline RdmaPlan plan_ring(const std::vector<std::vector<RdmaAddress>>& addresses,
                                        std::size_t devices_per_link) {
  using rdma_plan_detail::require;
  const auto world = static_cast<std::uint32_t>(addresses.size());
  require(world == 2 || world == 4, "world must be 2 or 4");
  require(devices_per_link >= 1 && devices_per_link <= 2, "1 or 2 devices per link");
  // Each /24 joins exactly two ranks (a cable), never three (a switch).
  for (std::uint32_t a = 0; a < world; ++a)
    for (const auto& x : addresses[a]) {
      std::uint32_t holders = 0;
      for (std::uint32_t b = 0; b < world; ++b)
        if (std::any_of(addresses[b].begin(), addresses[b].end(),
                        [&](const RdmaAddress& y) { return (y.ipv4 >> 8) == (x.ipv4 >> 8); }))
          ++holders;
      require(holders <= 2, "a subnet joins more than two ranks (not a cable)");
    }
  // Cable candidates per unordered pair, preferred function first.
  auto cable = [&](std::uint32_t a, std::uint32_t b) {
    std::vector<RdmaLinkDevice> pairs;
    std::vector<std::size_t> order(addresses[a].size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) {
      return rdma_plan_detail::preferred(addresses[a][i], addresses[a][j]);
    });
    for (const auto i : order)
      for (std::size_t j = 0; j < addresses[b].size(); ++j)
        if ((addresses[a][i].ipv4 >> 8) == (addresses[b][j].ipv4 >> 8)) pairs.push_back({i, j});
    return pairs;
  };
  std::vector<std::vector<std::uint32_t>> neighbours(world);
  for (std::uint32_t a = 0; a < world; ++a)
    for (std::uint32_t b = 0; b < world; ++b)
      if (a != b && !cable(a, b).empty()) neighbours[a].push_back(b);
  RdmaPlan plan;
  plan.world = world;
  plan.devices_per_link = devices_per_link;
  plan.next.assign(world, world);
  plan.prev.assign(world, world);
  plan.relay.assign(world, world);
  plan.relay_target.assign(world, world);
  plan.links.assign(world, {});
  if (world == 2) {
    require(neighbours[0].size() == 1 && neighbours[1].size() == 1, "world 2 needs one cable");
    plan.next = {1, 0};
    plan.prev = {1, 0};
  } else {
    for (std::uint32_t r = 0; r < world; ++r) require(neighbours[r].size() == 2, "a ring host has two cables");
    // Walk the cycle from rank 0 towards its smaller neighbour.
    std::vector<std::uint32_t> cycle{0};
    std::uint32_t at = 0, from = world;
    for (std::uint32_t step = 0; step < world; ++step) {
      std::uint32_t to = world;
      for (const auto n : neighbours[at])
        if (n != from && (to == world || n < to)) to = n;
      if (step == world - 1) {
        require(to == 0, "cables do not close a ring");
        break;
      }
      require(to != world && std::find(cycle.begin(), cycle.end(), to) == cycle.end(), "cables do not form one ring");
      plan.next[at] = to;
      plan.prev[to] = at;
      cycle.push_back(to);
      from = at;
      at = to;
    }
    require(cycle.size() == world, "cables do not form one ring");
    plan.next[cycle.back()] = 0;
    plan.prev[0] = cycle.back();
    for (std::uint32_t position = 0; position < world; ++position) {
      const auto origin = cycle[position];
      plan.relay[origin] = position % 2 == 0 ? plan.next[origin] : plan.prev[origin];
      plan.relay_target[origin] = plan.next[plan.next[origin]];
    }
  }
  for (std::uint32_t r = 0; r < world; ++r) {
    const std::vector<std::uint32_t> peers = world == 2 ? std::vector<std::uint32_t>{plan.next[r]}
                                                        : std::vector<std::uint32_t>{plan.next[r], plan.prev[r]};
    for (const auto peer : peers) {
      auto pairs = cable(r, peer);
      require(pairs.size() >= devices_per_link, "a cable has fewer device pairs than requested");
      pairs.resize(devices_per_link);
      plan.links[r].push_back({peer, std::move(pairs)});
    }
  }
  // The device pairs of one cable must agree from both ends (the queue pair of
  // device d on one side connects device d on the other).
  for (std::uint32_t r = 0; r < world; ++r)
    for (const auto& link : plan.links[r]) {
      const auto back = plan.peer_link(r, link.peer);
      require(back < plan.links[link.peer].size(), "a cable is one-sided");
      const auto& other = plan.links[link.peer][back];
      for (std::size_t d = 0; d < devices_per_link; ++d)
        require(other.devices[d].local == link.devices[d].peer && other.devices[d].peer == link.devices[d].local,
                "a cable's device pairs differ between its ends");
    }
  return plan;
}

// FNV-1a of the plan's canonical encoding (every rank must hold the same).
[[nodiscard]] inline std::uint64_t plan_digest(const RdmaPlan& plan) {
  rdma_plan_detail::Writer w;
  w.u32(plan.world);
  w.u32(static_cast<std::uint32_t>(plan.devices_per_link));
  for (std::uint32_t r = 0; r < plan.world; ++r) {
    w.u32(plan.next[r]);
    w.u32(plan.prev[r]);
    w.u32(plan.relay[r]);
    w.u32(plan.relay_target[r]);
    w.u32(static_cast<std::uint32_t>(plan.links[r].size()));
    for (const auto& link : plan.links[r]) {
      w.u32(link.peer);
      for (const auto& device : link.devices) {
        w.u64(device.local);
        w.u64(device.peer);
      }
    }
  }
  const auto bytes = w.take();
  std::uint64_t h = 1469598103934665603ULL;
  for (const auto b : bytes) h = (h ^ std::to_integer<std::uint64_t>(b)) * 1099511628211ULL;
  return h;
}

// ---- the bulk gather (prefill-size payloads; rdma_gather.hpp, bulk ring) -------
//
// A bulk gather of B bytes per rank moves as ceil(B / C) sequences of at most C
// bytes (one slot each, C = the bulk ring's chunk). Every sequence travels as
// the decode ring's does (each origin's bytes to both neighbours, split over
// the cable's devices in 16-byte units), except the diagonal: with the split
// relay (world 4) origin o's first half [0, h) reaches its diagonal through
// next[o] and the second half [h, n) through prev[o], h = 16 * floor(n / 32).
// Every directed link then carries 1.5 n per sequence (its own n and half of
// the origin behind it) instead of n or 2 n, so a bandwidth-bound gather takes
// 3/4 of the single relay's time on the busiest cable. Bits are untouched: the
// relays re-post received bytes unchanged at the same slot offsets.

// [offset, offset + length) of a sequence of n bytes.
struct RdmaPart final {
  std::uint64_t offset{}, length{};
  bool operator==(const RdmaPart&) const = default;
};

// Device d's share of `n` bytes over `devices` queue pairs: whole 16-byte units
// a device, the last device takes the rest (the decode ring's split).
[[nodiscard]] inline RdmaPart rdma_device_part(std::uint64_t n, std::uint32_t d, std::uint32_t devices) noexcept {
  const std::uint64_t unit = ((n / 16) / devices) * 16;
  const std::uint64_t offset = unit * d;
  return {offset, d + 1 == devices ? n - offset : unit};
}

// The relayed piece of a sequence of n bytes: half 0 = [0, h), half 1 = [h, n)
// (split relay), whole = [0, n) (the decode ring's single relay).
inline constexpr std::uint32_t rdma_relay_whole = 2;
[[nodiscard]] inline RdmaPart rdma_relay_piece(std::uint64_t n, std::uint32_t half) noexcept {
  if (half == rdma_relay_whole) return {0, n};
  const std::uint64_t h = (n / 32) * 16;
  return half == 0 ? RdmaPart{0, h} : RdmaPart{h, n - h};
}

// One relay a rank performs: origin's piece `half`, received on in_link,
// re-posted on out_link to `target` (the origin's diagonal).
struct RdmaRelayRoute final {
  std::uint32_t origin{}, half{}, target{};
  std::size_t in_link{}, out_link{};
  bool operator==(const RdmaRelayRoute&) const = default;
};
// One inbound stream of an origin's bytes at a rank: the link it arrives on and
// the piece it carries (rdma_relay_whole for a neighbour's direct bytes).
struct RdmaInbound final {
  std::size_t link{};
  std::uint32_t half{};
  bool operator==(const RdmaInbound&) const = default;
};
struct RdmaBulkRoutes final {
  bool split{};
  std::vector<std::vector<RdmaRelayRoute>> relays;             // [rank]: relays in posting order
  std::vector<std::vector<std::vector<RdmaInbound>>> inbound;  // [rank][origin]: streams (none for itself)
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);
  // The stream of `origin` arriving at `rank` on `link` (index into
  // inbound[rank][origin]); npos when that link carries nothing of the origin.
  // A receiver's lanes of an origin are stream * devices + device.
  [[nodiscard]] std::size_t stream(std::uint32_t rank, std::uint32_t origin, std::size_t link) const noexcept {
    if (rank >= inbound.size() || origin >= inbound[rank].size()) return npos;
    const auto& list = inbound[rank][origin];
    for (std::size_t i = 0; i < list.size(); ++i)
      if (list[i].link == link) return i;
    return npos;
  }
};

namespace rdma_plan_detail {
inline std::size_t link_to(const RdmaPlan& plan, std::uint32_t rank, std::uint32_t peer) {
  for (std::size_t index = 0; index < plan.links[rank].size(); ++index)
    if (plan.links[rank][index].peer == peer) return index;
  require(false, "no link between the ranks");
  return 0;
}
}  // namespace rdma_plan_detail

// The routes of a plan: the split relay (world 4 only) or the plan's single
// relay (the decode ring's).
[[nodiscard]] inline RdmaBulkRoutes bulk_routes(const RdmaPlan& plan, bool split) {
  using rdma_plan_detail::link_to;
  using rdma_plan_detail::require;
  const auto world = plan.world;
  RdmaBulkRoutes routes;
  routes.split = split && world == 4;
  routes.relays.assign(world, {});
  routes.inbound.assign(world, std::vector<std::vector<RdmaInbound>>(world));
  for (std::uint32_t rank = 0; rank < world; ++rank)
    for (std::uint32_t origin = 0; origin < world; ++origin) {
      if (origin == rank) continue;
      if (plan.next[rank] == origin || plan.prev[rank] == origin) {
        routes.inbound[rank][origin].push_back({link_to(plan, rank, origin), rdma_relay_whole});
        continue;
      }
      require(world == 4 && plan.next[plan.next[origin]] == rank, "only a world-4 ring has diagonals");
      if (routes.split) {
        routes.inbound[rank][origin].push_back({link_to(plan, rank, plan.next[origin]), 0});
        routes.inbound[rank][origin].push_back({link_to(plan, rank, plan.prev[origin]), 1});
      } else {
        require(plan.relay[origin] < world && plan.relay_target[origin] == rank, "the plan's relay differs");
        routes.inbound[rank][origin].push_back({link_to(plan, rank, plan.relay[origin]), rdma_relay_whole});
      }
    }
  if (world == 4)
    for (std::uint32_t origin = 0; origin < world; ++origin) {
      const auto target = plan.next[plan.next[origin]];
      const auto add = [&](std::uint32_t via, std::uint32_t half) {
        routes.relays[via].push_back({origin, half, target, link_to(plan, via, origin), link_to(plan, via, target)});
      };
      if (routes.split) {
        add(plan.next[origin], 0);
        add(plan.prev[origin], 1);
      } else {
        add(plan.relay[origin], rdma_relay_whole);
      }
    }
  return routes;
}

// Bytes each directed link (rank, link) carries per sequence of n bytes: its
// own n plus the pieces it relays.
[[nodiscard]] inline std::vector<std::vector<std::uint64_t>> bulk_link_bytes(const RdmaPlan& plan,
                                                                            const RdmaBulkRoutes& routes,
                                                                            std::uint64_t n) {
  std::vector<std::vector<std::uint64_t>> bytes(plan.world);
  for (std::uint32_t rank = 0; rank < plan.world; ++rank) {
    bytes[rank].assign(plan.links[rank].size(), n);
    for (const auto& relay : routes.relays[rank])
      bytes[rank][relay.out_link] += rdma_relay_piece(n, relay.half).length;
  }
  return bytes;
}

// The issue order of one bulk gather on its stream: K sequences, at most
// `window` staged ahead of the oldest uncollected one. With window <= slots / 2
// the decode ring's slot-reuse argument holds: a rank's stage of q + slots
// follows its collect of q + slots - window, which needs every peer's stage of
// that sequence, which follows the peer's collect of q + slots - 2 window >= q
// (so every relay and every receive of q has completed). Collect k reads the
// sequence (stages issued so far) - lag, so the kernels need no host counter.
struct RdmaBulkOp final {
  bool stage{};         // stage (true) or collect (false)
  std::size_t chunk{};  // sequence index within the gather
  std::size_t lag{};    // collect only: stages issued after this chunk's stage
  bool operator==(const RdmaBulkOp&) const = default;
};
[[nodiscard]] inline std::size_t bulk_chunks(std::uint64_t bytes, std::uint64_t chunk) noexcept {
  return chunk == 0 ? 0 : static_cast<std::size_t>((bytes + chunk - 1) / chunk);
}
[[nodiscard]] inline RdmaPart bulk_chunk(std::uint64_t bytes, std::uint64_t chunk, std::size_t index) noexcept {
  const std::uint64_t offset = chunk * index;
  return {offset, std::min<std::uint64_t>(chunk, bytes - offset)};
}
// Calls visit(RdmaBulkOp) in issue order (no allocation: the ring's gather
// path); bulk_schedule collects the same ops for tests.
template <class Visit>
bool bulk_visit(std::size_t chunks, std::size_t window, Visit&& visit) {
  if (window < 1) return false;
  const std::size_t ahead = std::min(window, chunks);
  for (std::size_t k = 0; k < ahead; ++k)
    if (!visit(RdmaBulkOp{true, k, 0})) return false;
  for (std::size_t k = 0; k < chunks; ++k) {
    const std::size_t staged = std::min(chunks, k + ahead);  // stages issued before this collect
    if (!visit(RdmaBulkOp{false, k, staged - (k + 1)})) return false;
    if (k + ahead < chunks && !visit(RdmaBulkOp{true, k + ahead, 0})) return false;
  }
  return true;
}
[[nodiscard]] inline std::vector<RdmaBulkOp> bulk_schedule(std::size_t chunks, std::size_t window) {
  rdma_plan_detail::require(window >= 1, "the bulk window needs one sequence");
  std::vector<RdmaBulkOp> ops;
  ops.reserve(2 * chunks);
  bulk_visit(chunks, window, [&](const RdmaBulkOp& op) {
    ops.push_back(op);
    return true;
  });
  return ops;
}

}  // namespace mirage::tp2_serving

// Host-only: the RDMA gather's topology plan (rdma_gather_plan.hpp) over the
// four-Spark ring as the hosts report it (one /24 per cable and PCIe function),
// its relay assignment, the frame codecs, and the fail-closed refusals (a
// switch, a broken ring, a one-sided cable, a short table).
#include "rdma_gather_plan.hpp"

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tp = mirage::tp2_serving;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}
bool throws(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

std::uint32_t ip(unsigned a, unsigned b, unsigned c, unsigned d) { return (a << 24) | (b << 16) | (c << 8) | d; }
tp::RdmaAddress address(const char* device, std::uint8_t gid, std::uint32_t ipv4) {
  tp::RdmaAddress out;
  out.device = device;
  out.port = 1;
  out.gid_index = gid;
  out.ipv4 = ipv4;
  out.gid = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, std::uint8_t(ipv4 >> 24), std::uint8_t(ipv4 >> 16),
             std::uint8_t(ipv4 >> 8), std::uint8_t(ipv4)};
  return out;
}

// The hosts' tables (2026-10-26): node-0 (rank 0), node-1 (1), node-2 (2), node-3 (3).
std::vector<std::vector<tp::RdmaAddress>> four_sparks() {
  return {
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 11)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 11)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 11)), address("rocep1s0f1", 5, ip(10, 10, 14, 11))},
      {address("roceP2p1s0f0", 3, ip(10, 10, 13, 21)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 21)),
       address("rocep1s0f0", 3, ip(10, 10, 12, 21)), address("rocep1s0f1", 5, ip(10, 10, 23, 21))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 31)), address("roceP2p1s0f1", 5, ip(10, 10, 24, 31)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 31)), address("rocep1s0f1", 5, ip(10, 10, 23, 31))},
      {address("roceP2p1s0f0", 5, ip(10, 10, 35, 41)), address("roceP2p1s0f1", 5, ip(10, 10, 15, 41)),
       address("rocep1s0f0", 5, ip(10, 10, 34, 41)), address("rocep1s0f1", 5, ip(10, 10, 14, 41))}};
}

void ring_plan() {
  const auto table = four_sparks();
  const auto plan = tp::plan_ring(table, 1);
  check(plan.world == 4 && plan.devices_per_link == 1, "world 4, one device a link");
  check(plan.next == std::vector<std::uint32_t>{1, 2, 3, 0} && plan.prev == std::vector<std::uint32_t>{3, 0, 1, 2},
        "the cycle 0-1-2-3-0 from the hosts' subnets");
  // Relays: origin 0 via 1 (position even), origin 1 via 0 (odd), 2 via 3, 3 via 2; each rank relays one origin.
  check(plan.relay == std::vector<std::uint32_t>{1, 0, 3, 2}, "relay ranks");
  check(plan.relay_target == std::vector<std::uint32_t>{2, 3, 0, 1}, "relay targets are the diagonals");
  for (std::uint32_t r = 0; r < 4; ++r) {
    check(plan.links[r].size() == 2 && plan.links[r][0].peer == plan.next[r] && plan.links[r][1].peer == plan.prev[r],
          "rank " + std::to_string(r) + " has links to next and prev");
    check(plan.relayed_origin(r) < 4 && plan.relay[plan.relayed_origin(r)] == r,
          "rank " + std::to_string(r) + " relays exactly one origin");
    check(plan.relay_out_link(r) < 2 &&
              plan.links[r][plan.relay_out_link(r)].peer == plan.relay_target[plan.relayed_origin(r)],
          "the relay goes out on the link to the target");
    for (std::uint32_t o = 0; o < 4; ++o) {
      if (o == r) {
        check(plan.inbound_link(r, o) == 2, "no inbound link for oneself");
        continue;
      }
      const auto link = plan.inbound_link(r, o);
      check(link < 2, "every other origin has an inbound link");
      const auto via = plan.links[r][link].peer;
      check(via == o || (plan.relay[o] == via && plan.relay_target[o] == r),
            "origin " + std::to_string(o) + " reaches rank " + std::to_string(r) + " directly or via its relay");
    }
  }
  // The preferred function of every cable: rocep* over roceP2p*, and the pairs agree from both ends.
  for (std::uint32_t r = 0; r < 4; ++r)
    for (const auto& link : plan.links[r]) {
      const auto& local = table[r][link.devices[0].local];
      const auto& peer = table[link.peer][link.devices[0].peer];
      check(local.device.find("P2") == std::string::npos && (local.ipv4 >> 8) == (peer.ipv4 >> 8),
            "cable " + std::to_string(r) + "-" + std::to_string(link.peer) + " uses the plain function, one subnet");
      const auto back = plan.peer_link(r, link.peer);
      check(plan.links[link.peer][back].devices[0].local == link.devices[0].peer, "the cable agrees from both ends");
    }
  const auto two = tp::plan_ring(table, 2);
  check(two.links[0][0].devices.size() == 2 && table[0][two.links[0][0].devices[1].local].device == "roceP2p1s0f0",
        "two devices a link: the P2 function second");
  check(tp::plan_digest(plan) == tp::plan_digest(tp::plan_ring(table, 1)) && tp::plan_digest(plan) != tp::plan_digest(two),
        "the digest identifies the plan");
  // Rank 0's table order is irrelevant for the ring, so a reordered table gives the same cycle.
  auto rotated = table;
  std::swap(rotated[0][0], rotated[0][3]);
  check(tp::plan_ring(rotated, 1).next == plan.next, "address order does not change the cycle");
}

void pair_plan() {
  std::vector<std::vector<tp::RdmaAddress>> pair{{address("rocep1s0f0", 3, ip(10, 10, 12, 11))},
                                                 {address("rocep1s0f0", 3, ip(10, 10, 12, 21))}};
  const auto plan = tp::plan_ring(pair, 1);
  check(plan.world == 2 && plan.links[0].size() == 1 && plan.links[1].size() == 1 && plan.links[0][0].peer == 1,
        "world 2: one link");
  check(plan.relayed_origin(0) == 2 && plan.relayed_origin(1) == 2 && plan.inbound_link(0, 1) == 0,
        "world 2: no relay, the peer arrives on the one link");
}

void refusals() {
  auto table = four_sparks();
  check(throws([&] { static_cast<void>(tp::plan_ring(table, 3)); }), "three devices a link refused");
  check(throws([&] { static_cast<void>(tp::plan_ring({table[0], table[1], table[2]}, 1)); }), "world 3 refused");
  // A switch: a third rank on the 10.10.12 subnet.
  auto switched = table;
  switched[3].push_back(address("rocep1s0f0", 7, ip(10, 10, 12, 41)));
  check(throws([&] { static_cast<void>(tp::plan_ring(switched, 1)); }), "a subnet joining three ranks refused");
  // A missing cable: rank 3 lost its link to rank 0.
  auto broken = table;
  broken[3].erase(broken[3].begin() + 3);
  broken[3].erase(broken[3].begin() + 1);
  check(throws([&] { static_cast<void>(tp::plan_ring(broken, 1)); }), "an open ring refused");
  // Only one function on one cable: two devices a link refused, one accepted.
  auto single = table;
  single[2].erase(single[2].begin());   // node-2's roceP2p1s0f0 (10.10.35)
  check(throws([&] { static_cast<void>(tp::plan_ring(single, 2)); }), "a cable short of a device pair refused at two devices");
  check(!throws([&] { static_cast<void>(tp::plan_ring(single, 1)); }), "..but fine at one device a link");
}

void codecs() {
  const auto table = four_sparks();
  for (const auto& row : table) {
    const auto bytes = tp::encode_addresses(row);
    check(tp::decode_addresses(bytes) == row, "addresses round-trip");
    auto truncated = bytes;
    truncated.pop_back();
    check(throws([&] { static_cast<void>(tp::decode_addresses(truncated)); }), "a truncated address table throws");
    auto extended = bytes;
    extended.push_back(std::byte{1});
    check(throws([&] { static_cast<void>(tp::decode_addresses(extended)); }), "trailing bytes throw");
  }
  std::vector<std::vector<std::byte>> blobs{{std::byte{1}, std::byte{2}}, {}, {std::byte{9}}};
  const auto encoded = tp::encode_table(blobs);
  check(tp::decode_table(encoded) == blobs, "table round-trip incl. an empty row");
  auto bad = encoded;
  bad[4] = std::byte{200};   // the first blob claims 200 bytes
  check(throws([&] { static_cast<void>(tp::decode_table(bad)); }), "a blob longer than the table throws");
  check(tp::decode_table(tp::encode_table({})).empty(), "an empty table");
}
}  // namespace

int main() {
  ring_plan();
  pair_plan();
  refusals();
  codecs();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("rdma_plan_test: OK");
  return 0;
}

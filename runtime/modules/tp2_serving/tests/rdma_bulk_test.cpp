// Host-only: the RDMA bulk gather (prefill-size payloads) over a simulated
// four-Spark ring. The routes (bulk_routes: the split relay and the decode
// ring's single relay), the link balance, the issue schedule (bulk_schedule)
// and the proxy (rdma_bulk_proxy.hpp, the object rdma_gather.cu runs) are
// exercised end to end: four ranks with send / receive rings, the GPU's stage
// and collect kernels as waits on the same words (sent[slot], the flags), one
// FIFO per directed queue pair delivered in random order across pairs, the
// NIC reading the source bytes only at delivery (the latest it may). Checks:
// every rank's output is the rank-ordered concatenation of every rank's input
// for every gather (byte-exact), no slot is overwritten before its consumer
// read it (the window <= slots / 2 rule), no deadlock, and a negative control:
// a window of `slots` is caught overwriting a slot.
#include "rdma_bulk_proxy.hpp"
#include "rdma_gather_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <random>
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
// The hosts' tables (2026-10-26, rdma_plan_test.cpp).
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

void routes() {
  const auto plan = tp::plan_ring(four_sparks(), 2);
  // Without the split: the plan's single relay, the decode ring's routes.
  const auto single = tp::bulk_routes(plan, false);
  for (std::uint32_t r = 0; r < 4; ++r) {
    check(single.relays[r].size() == 1 && single.relays[r][0].origin == plan.relayed_origin(r) &&
              single.relays[r][0].half == tp::rdma_relay_whole &&
              single.relays[r][0].target == plan.relay_target[plan.relayed_origin(r)] &&
              single.relays[r][0].out_link == plan.relay_out_link(r),
          "single relay of rank " + std::to_string(r) + " is the plan's");
    for (std::uint32_t o = 0; o < 4; ++o) {
      if (o == r) {
        check(single.inbound[r][o].empty(), "no stream from oneself");
        continue;
      }
      check(single.inbound[r][o].size() == 1 && single.inbound[r][o][0].link == plan.inbound_link(r, o),
            "single relay: one stream per origin on the plan's inbound link");
    }
  }
  // Split: each rank relays both neighbours (one half each); a diagonal arrives on both links.
  const auto split = tp::bulk_routes(plan, true);
  check(split.split, "split at world 4");
  for (std::uint32_t r = 0; r < 4; ++r) {
    check(split.relays[r].size() == 2, "split: every rank relays two halves");
    std::uint32_t halves = 0;
    for (const auto& route : split.relays[r]) {
      halves |= 1U << route.half;
      check(route.target == plan.next[plan.next[route.origin]], "a relay goes to the origin's diagonal");
      check(plan.links[r][route.in_link].peer == route.origin && plan.links[r][route.out_link].peer == route.target,
            "a relay comes in from the origin and leaves towards the target");
    }
    check(halves == 3, "split: one first and one second half per rank");
    const auto diagonal = plan.next[plan.next[r]];
    check(split.inbound[r][diagonal].size() == 2 && split.inbound[r][diagonal][0].link != split.inbound[r][diagonal][1].link,
          "split: the diagonal arrives on both links");
  }
  // Link balance: 1.5 n everywhere with the split, n or 2 n with the single relay.
  for (const std::uint64_t n : {std::uint64_t{2} << 20, std::uint64_t{4096}, std::uint64_t{48}, std::uint64_t{16}}) {
    const auto balanced = tp::bulk_link_bytes(plan, split, n);
    const auto single_bytes = tp::bulk_link_bytes(plan, single, n);
    std::uint64_t most_split = 0, most_single = 0;
    for (std::uint32_t r = 0; r < 4; ++r)
      for (std::size_t l = 0; l < 2; ++l) {
        most_split = std::max(most_split, balanced[r][l]);
        most_single = std::max(most_single, single_bytes[r][l]);
        check(balanced[r][l] <= n + n / 2 + 16, "split: at most 1.5 n (+16) on every directed link");
      }
    check(most_single == 2 * n, "single relay: the busiest link carries 2 n");
    if (n >= 1024) check(most_split * 4 <= most_single * 3 + 64, "split: 3/4 of the single relay's busiest link");
  }
  // Pieces cover [0, n) exactly; device parts too.
  for (const std::uint64_t n : {std::uint64_t{0}, std::uint64_t{16}, std::uint64_t{17}, std::uint64_t{1000},
                                std::uint64_t{2} << 20}) {
    const auto a = tp::rdma_relay_piece(n, 0), b = tp::rdma_relay_piece(n, 1);
    check(a.offset == 0 && a.length == b.offset && b.offset + b.length == n && a.length % 16 == 0,
          "halves tile the sequence at a 16-byte boundary");
    for (std::uint32_t devices = 1; devices <= 2; ++devices) {
      std::uint64_t at = 0;
      for (std::uint32_t d = 0; d < devices; ++d) {
        const auto part = tp::rdma_device_part(n, d, devices);
        check(part.offset == at, "device parts are contiguous");
        at += part.length;
      }
      check(at == n, "device parts tile the sequence");
    }
  }
  // World 2: no relay either way.
  std::vector<std::vector<tp::RdmaAddress>> pair{{address("rocep1s0f0", 3, ip(10, 10, 12, 11))},
                                                 {address("rocep1s0f0", 3, ip(10, 10, 12, 21))}};
  const auto two = tp::bulk_routes(tp::plan_ring(pair, 1), true);
  check(!two.split && two.relays[0].empty() && two.relays[1].empty() && two.inbound[0][1].size() == 1,
        "world 2: one direct stream, no relays");
}

void schedule() {
  for (std::size_t window : {1U, 2U, 4U})
    for (std::size_t chunks : {1U, 2U, 3U, 5U, 9U}) {
      const auto ops = tp::bulk_schedule(chunks, window);
      check(ops.size() == 2 * chunks, "every chunk staged and collected once");
      std::size_t staged = 0, collected = 0;
      bool ordered = true;
      for (const auto& op : ops) {
        if (op.stage) {
          ordered = ordered && op.chunk == staged && staged < collected + window;
          ++staged;
        } else {
          ordered = ordered && op.chunk == collected && collected < staged && op.lag == staged - (collected + 1);
          ++collected;
        }
      }
      check(ordered, "stages and collects in chunk order, at most `window` ahead, lag = stages since");
    }
  check(tp::bulk_chunks(0, 64) == 0 && tp::bulk_chunks(64, 64) == 1 && tp::bulk_chunks(65, 64) == 2,
        "chunk count");
  check(tp::bulk_chunk(130, 64, 2) == tp::RdmaPart{128, 2}, "the last chunk is the rest");
}

// ---- the simulated ring --------------------------------------------------------

struct Gather final {
  std::uint64_t bytes{};
};

struct Sim final {
  struct Write final {
    tp::RdmaPost post;
    std::uint32_t from{}, to{};
  };
  struct Rank final {
    std::unique_ptr<tp::RdmaBulkProxy> proxy;
    std::vector<unsigned char> send, recv;
    // Owner tags: which (origin, sequence) a byte range of a slot holds.
    std::vector<std::uint64_t> send_tag;            // [slot]: sequence staged there
    std::vector<std::vector<std::uint64_t>> recv_seq;  // [slot * world + origin][byte]: sequence written
    std::vector<std::uint64_t> flags, sent;         // [slot * world + origin], [slot]
    std::uint64_t seq{};                            // the GPU's device counter
    std::vector<std::vector<unsigned char>> inputs, outputs;  // [gather]
    std::size_t gather{}, op{};                     // GPU position
    std::vector<tp::RdmaBulkOp> ops;
    bool done{};
  };
  std::uint32_t world;
  std::uint64_t slots, chunk;
  std::size_t window;
  tp::RdmaPlan plan;
  std::vector<Gather> gathers;
  std::vector<Rank> ranks;
  std::map<std::pair<std::uint32_t, std::pair<std::size_t, std::size_t>>, std::deque<Write>> wire;  // (rank, (link, device))
  std::string error;
  bool hazard{};

  Sim(const tp::RdmaPlan& p, bool split, std::uint64_t s, std::uint64_t c, std::size_t w, std::vector<Gather> g,
      std::uint32_t seed)
      : world(p.world), slots(s), chunk(c), window(w), plan(p), gathers(std::move(g)), ranks(p.world) {
    std::mt19937 fill(seed);
    for (std::uint32_t r = 0; r < world; ++r) {
      auto& rank = ranks[r];
      rank.proxy = std::make_unique<tp::RdmaBulkProxy>(plan, tp::bulk_routes(plan, split), r, slots, chunk);
      rank.send.assign(slots * chunk, 0);
      rank.recv.assign(slots * world * chunk, 0);
      rank.send_tag.assign(slots, 0);
      rank.recv_seq.assign(slots * world, std::vector<std::uint64_t>(chunk, 0));
      rank.flags.assign(slots * world, 0);
      rank.sent.assign(slots, 0);
      for (const auto& gather : gathers) {
        std::vector<unsigned char> input(gather.bytes);
        for (auto& b : input) b = static_cast<unsigned char>(fill());
        rank.inputs.push_back(std::move(input));
        rank.outputs.emplace_back(gather.bytes * world, 0);
      }
      rank.ops = tp::bulk_schedule(tp::bulk_chunks(gathers[0].bytes, chunk), window);
    }
  }

  void post(std::uint32_t r, const std::vector<tp::RdmaPost>& posts) {
    for (const auto& p : posts) {
      const auto to = plan.links[r][p.link].peer;
      wire[{r, {p.link, p.device}}].push_back({p, r, to});
    }
  }
  bool proxy_relays(std::uint32_t r) {
    std::vector<tp::RdmaPost> posts;
    if (!ranks[r].proxy->relays(posts, error)) return false;
    post(r, posts);
    return true;
  }

  // The GPU's next op of rank r if its wait is satisfied.
  bool gpu_ready(std::uint32_t r) const {
    const auto& rank = ranks[r];
    if (rank.done) return false;
    const auto& op = rank.ops[rank.op];
    if (op.stage) {
      const auto q = rank.seq + 1;
      return q <= slots || rank.sent[q % slots] + slots >= q;
    }
    const auto q = rank.seq - op.lag;
    for (std::uint32_t o = 0; o < world; ++o)
      if (o != r && rank.flags[(q % slots) * world + o] < q) return false;
    return true;
  }
  bool gpu_step(std::uint32_t r) {
    auto& rank = ranks[r];
    const auto& op = rank.ops[rank.op];
    const auto bytes = gathers[rank.gather].bytes;
    const auto part = tp::bulk_chunk(bytes, chunk, op.chunk);
    if (op.stage) {
      const auto q = ++rank.seq;
      const auto slot = q % slots;
      std::memcpy(rank.send.data() + slot * chunk, rank.inputs[rank.gather].data() + part.offset, part.length);
      rank.send_tag[slot] = q;
      std::vector<tp::RdmaPost> posts;
      if (!rank.proxy->stage(q, part.length, posts, error)) return false;
      post(r, posts);
      // the own slice (not in place)
      std::memcpy(rank.outputs[rank.gather].data() + r * bytes + part.offset,
                  rank.inputs[rank.gather].data() + part.offset, part.length);
      if (!proxy_relays(r)) return false;
    } else {
      const auto q = rank.seq - op.lag;
      const auto slot = q % slots;
      for (std::uint32_t o = 0; o < world; ++o) {
        if (o == r) continue;
        const auto& tags = rank.recv_seq[slot * world + o];
        for (std::uint64_t b = 0; b < part.length; ++b)
          if (tags[b] != q) {
            hazard = true;
            error = "rank " + std::to_string(r) + " collected origin " + std::to_string(o) + " sequence " +
                    std::to_string(q) + " but its slot holds sequence " + std::to_string(tags[b]);
            return false;
          }
        std::memcpy(rank.outputs[rank.gather].data() + o * bytes + part.offset,
                    rank.recv.data() + (slot * world + o) * chunk, part.length);
      }
    }
    if (++rank.op == rank.ops.size()) {
      rank.op = 0;
      if (++rank.gather == gathers.size()) {
        rank.done = true;
      } else {
        rank.ops = tp::bulk_schedule(tp::bulk_chunks(gathers[rank.gather].bytes, chunk), window);
      }
    }
    return true;
  }

  // Deliver the head write of one queue pair: the NIC reads the source now.
  bool deliver(const std::pair<std::uint32_t, std::pair<std::size_t, std::size_t>>& key) {
    auto& queue = wire[key];
    const auto w = queue.front();
    queue.pop_front();
    auto& from = ranks[w.from];
    auto& to = ranks[w.to];
    const auto& p = w.post;
    const unsigned char* source;
    if (p.relay) {
      const auto region = p.local / chunk, offset = p.local % chunk;
      for (std::uint64_t b = 0; b < p.length; ++b)
        if (from.recv_seq[region][offset + b] != p.sequence) {
          hazard = true;
          error = "rank " + std::to_string(w.from) + " relayed sequence " + std::to_string(p.sequence) +
                  " from a slot that holds " + std::to_string(from.recv_seq[region][offset + b]);
          return false;
        }
      source = from.recv.data() + p.local;
    } else {
      if (from.send_tag[p.local / chunk] != p.sequence) {
        hazard = true;
        error = "rank " + std::to_string(w.from) + " sent sequence " + std::to_string(p.sequence) +
                " from a send slot re-staged with " + std::to_string(from.send_tag[p.local / chunk]);
        return false;
      }
      source = from.send.data() + p.local;
    }
    std::memcpy(to.recv.data() + p.remote, source, p.length);
    const auto region = p.remote / chunk, offset = p.remote % chunk;
    for (std::uint64_t b = 0; b < p.length; ++b) to.recv_seq[region][offset + b] = p.sequence;
    // The receiver's completion: the link on its side faces the sender.
    const auto back = plan.peer_link(w.from, w.to);
    std::vector<std::pair<std::uint32_t, std::uint64_t>> complete;
    if (!to.proxy->receive(back, static_cast<std::uint32_t>(key.second.second), p.immediate, p.length, complete, error))
      return false;
    for (const auto& [origin, q] : complete) to.flags[(q % slots) * world + origin] = q;
    if (!proxy_relays(w.to)) return false;
    // The sender's completion (own writes free the send slot).
    if (!p.relay)
      if (const auto q = from.proxy->sent(p.sequence); q != 0) from.sent[q % slots] = q;
    return true;
  }

  // Random interleaving until every rank finished; false on an error.
  bool run(std::uint32_t seed) {
    std::mt19937 pick(seed);
    for (;;) {
      std::vector<std::function<bool()>> enabled;
      bool all_done = true;
      for (std::uint32_t r = 0; r < world; ++r) {
        all_done = all_done && ranks[r].done;
        if (gpu_ready(r)) enabled.emplace_back([this, r] { return gpu_step(r); });
      }
      for (const auto& [key, queue] : wire)
        if (!queue.empty()) enabled.emplace_back([this, key] { return deliver(key); });
      if (enabled.empty()) {
        if (!all_done) error = "deadlock";
        return all_done;
      }
      if (!enabled[std::uniform_int_distribution<std::size_t>(0, enabled.size() - 1)(pick)]()) return false;
    }
  }

  [[nodiscard]] bool exact() const {
    for (std::uint32_t r = 0; r < world; ++r)
      for (std::size_t g = 0; g < gathers.size(); ++g)
        for (std::uint32_t o = 0; o < world; ++o)
          if (std::memcmp(ranks[r].outputs[g].data() + o * gathers[g].bytes, ranks[o].inputs[g].data(),
                          gathers[g].bytes) != 0)
            return false;
    return true;
  }
};

void simulated(std::uint32_t devices, bool split) {
  const auto plan = tp::plan_ring(four_sparks(), devices);
  const std::string name = std::string(split ? "split" : "single") + " relay, " + std::to_string(devices) + " device(s)";
  // Gathers of many chunks, a partial last chunk, one tiny one (zero-length
  // halves and device parts) and an exact multiple; chunk 256 B, 8 slots.
  const std::vector<Gather> gathers{{2048 + 48}, {16}, {256}, {1024}, {4096 + 16}, {64}};
  for (std::uint32_t seed = 1; seed <= 40; ++seed) {
    Sim sim(plan, split, 8, 256, 4, gathers, seed);
    const bool ok = sim.run(seed * 7919U);
    check(ok, name + " seed " + std::to_string(seed) + ": " + sim.error);
    if (!ok) return;
    check(sim.exact(), name + " seed " + std::to_string(seed) + ": every rank gathered every input byte for byte");
  }
}

void negative_control() {
  // A window of `slots` breaks the slot-reuse argument: the simulator must
  // catch an overwrite under some interleaving (so its checks have teeth).
  const auto plan = tp::plan_ring(four_sparks(), 1);
  const std::vector<Gather> gathers{{256 * 40}};
  bool caught = false;
  for (std::uint32_t seed = 1; seed <= 300 && !caught; ++seed) {
    Sim sim(plan, true, 4, 256, 4, gathers, seed);
    if (!sim.run(seed * 104729U)) caught = sim.hazard;
  }
  check(caught, "a window of `slots` overwrites a slot before it was consumed (caught)");
  // And slots / 2 never does over the same seeds.
  for (std::uint32_t seed = 1; seed <= 100; ++seed) {
    Sim sim(plan, true, 4, 256, 2, gathers, seed);
    const bool ok = sim.run(seed * 104729U);
    check(ok && sim.exact(), "window slots / 2, seed " + std::to_string(seed) + ": " + sim.error);
    if (!ok) return;
  }
}

void proxy_refusals() {
  const auto plan = tp::plan_ring(four_sparks(), 2);
  tp::RdmaBulkProxy proxy(plan, tp::bulk_routes(plan, true), 0, 8, 256);
  std::vector<tp::RdmaPost> posts;
  std::string error;
  check(!proxy.stage(2, 64, posts, error), "a skipped sequence is refused");
  check(!proxy.stage(1, 512, posts, error), "a sequence above the chunk is refused");
  check(proxy.stage(1, 256, posts, error) && posts.size() == 4, "own posts: two links x two devices");
  std::vector<std::pair<std::uint32_t, std::uint64_t>> complete;
  // Rank 2 is rank 0's diagonal: link 0 (to rank 1) carries its first half,
  // link 1 (to rank 3) its second; rank 1 arrives on link 0 only.
  check(!proxy.receive(1, 0, tp::rdma_immediate(1, 1), 128, complete, error), "rank 1 on the link to rank 3 refused");
  check(!proxy.receive(0, 0, tp::rdma_immediate(0, 1), 128, complete, error), "one's own origin refused");
  check(proxy.receive(0, 0, tp::rdma_immediate(1, 1), 128, complete, error) && complete.empty(), "one lane of four");
  check(!proxy.receive(0, 0, tp::rdma_immediate(1, 3), 128, complete, error), "a skipped sequence on a lane refused");
  check(proxy.receive(0, 1, tp::rdma_immediate(1, 1), 128, complete, error) && complete.size() == 1 &&
            complete[0] == std::make_pair(1U, std::uint64_t{1}),
        "both devices in: origin 1's sequence 1 complete");
  // The relay of origin 1's first half towards rank 3 now goes out (rank 0 staged 1).
  posts.clear();
  check(proxy.relays(posts, error) && posts.size() == 2 && posts[0].relay && posts[0].origin == 1 &&
            posts[0].link == 1 && posts[0].length + posts[1].length == 128,
        "the second half of origin 1 relayed on the link to rank 3, split over both devices");
  check(proxy.owed().second == 2, "rank 2 still owes sequence 1");
}

}  // namespace

int main() {
  routes();
  schedule();
  for (std::uint32_t devices = 1; devices <= 2; ++devices) {
    simulated(devices, true);
    simulated(devices, false);
  }
  negative_control();
  proxy_refusals();
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::puts("rdma_bulk_test: OK");
  return 0;
}

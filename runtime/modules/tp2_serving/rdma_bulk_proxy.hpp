// The proxy logic of the RDMA bulk gather (rdma_gather.hpp, MIRAGE_V41_PREFILL_
// RDMA_GATHER): what one rank's CPU proxy posts when a sequence is staged, when
// an origin's bytes arrive (the relays of the routes, bulk_routes in
// rdma_gather_plan.hpp) and which (slot, origin) flags it publishes. Pure C++20,
// no verbs and no CUDA: rdma_gather.cu drives it from its proxy thread with
// ibv_post_send / ibv_poll_cq, and the host test mirage_tp2_rdma_bulk_test
// drives the very same object over a simulated network of four ranks (random
// delivery order per queue pair, the GPU's stage and collect waits), checking
// the gathered bytes and that no slot is overwritten before it was consumed.
//
// Rings (per rank, as the decode ring's): send [slots][chunk], receive
// [slots][world][chunk]; sequence q uses slot q % slots; origin o's bytes of q
// land at receive offset (slot * world + o) * chunk + their offset within the
// sequence on every rank (the relay re-posts from and to the same offset).
// Immediates carry (origin << 28 | q mod 2^28); the receiver extends the 28-bit
// sequence per (origin, lane): a lane (one stream of an origin on one device)
// delivers its writes in sequence order (RC queue pairs are FIFO, and every
// poster posts in sequence order).
#pragma once

#include "rdma_gather_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mirage::tp2_serving {

inline constexpr unsigned rdma_imm_sequence_bits = 28;
inline constexpr std::uint32_t rdma_imm_sequence_mask = (1U << rdma_imm_sequence_bits) - 1;

[[nodiscard]] inline std::uint32_t rdma_immediate(std::uint32_t origin, std::uint64_t sequence) noexcept {
  return (origin << rdma_imm_sequence_bits) | (static_cast<std::uint32_t>(sequence) & rdma_imm_sequence_mask);
}

// One RDMA write with immediate a rank posts.
struct RdmaPost final {
  std::size_t link{}, device{};
  bool relay{};                // from the receive ring (a relay) or the send ring (own bytes)
  std::uint32_t origin{};      // whose bytes (this rank for own posts)
  std::uint64_t sequence{};
  std::uint64_t local{};       // byte offset in the source ring (send ring for own, receive ring for relays)
  std::uint64_t remote{};      // byte offset in the target's receive ring
  std::uint32_t length{};
  std::uint32_t immediate{};   // host order (the verbs layer converts)
  bool operator==(const RdmaPost&) const = default;
};

class RdmaBulkProxy final {
 public:
  RdmaBulkProxy(const RdmaPlan& plan, RdmaBulkRoutes routes, std::uint32_t rank, std::uint64_t slots,
                std::uint64_t chunk)
      : plan_(plan), routes_(std::move(routes)), rank_(rank), world_(plan.world),
        devices_(static_cast<std::uint32_t>(plan.devices_per_link)), slots_(slots), chunk_(chunk) {
    rdma_plan_detail::require(rank_ < world_ && slots_ >= 2 && chunk_ >= 64 && chunk_ % 64 == 0 && devices_ >= 1 &&
                                  routes_.inbound.size() == world_ && routes_.relays.size() == world_,
                              "bulk proxy configuration differs");
    got_.assign(world_, {});
    got_len_.assign(world_, {});
    for (std::uint32_t origin = 0; origin < world_; ++origin) {
      const auto lanes = routes_.inbound[rank_][origin].size() * devices_;
      got_[origin].assign(lanes, 0);
      got_len_[origin].assign(lanes, 0);
    }
    published_.assign(world_, 0);
    relay_posted_.assign(routes_.relays[rank_].size(), 0);
    done_seq_.assign(slots_, 0);
    done_.assign(slots_, 0);
    sizes_.assign(slots_, 0);
  }

  [[nodiscard]] std::uint64_t links() const noexcept { return plan_.links[rank_].size(); }
  [[nodiscard]] std::uint32_t devices() const noexcept { return devices_; }
  [[nodiscard]] std::uint64_t staged() const noexcept { return staged_; }
  [[nodiscard]] std::uint64_t published(std::uint32_t origin) const noexcept { return published_[origin]; }
  // Own writes a sequence posts (their completions free its send slot).
  [[nodiscard]] std::uint64_t own_writes() const noexcept { return links() * devices_; }

  // Sequence q (= staged() + 1) of n bytes was staged: its own posts, every
  // link and device. Fails when q skips a sequence or n exceeds the chunk.
  bool stage(std::uint64_t q, std::uint64_t n, std::vector<RdmaPost>& posts, std::string& error) {
    if (q != staged_ + 1 || n > chunk_) {
      error = "staged sequence " + std::to_string(q) + " of " + std::to_string(n) + " bytes after " +
              std::to_string(staged_);
      return false;
    }
    const auto slot = q % slots_;
    sizes_[slot] = n;
    for (std::uint32_t d = 0; d < devices_; ++d) {
      const auto part = rdma_device_part(n, d, devices_);
      for (std::size_t l = 0; l < links(); ++l)
        posts.push_back({l, d, false, rank_, q, slot * chunk_ + part.offset,
                         (slot * world_ + rank_) * chunk_ + part.offset, static_cast<std::uint32_t>(part.length),
                         rdma_immediate(rank_, q)});
    }
    staged_ = q;
    return true;
  }

  // Every relay whose origin's bytes are in (on all devices of its stream) for
  // a sequence this rank has staged too (so it knows the byte count; the ranks
  // stage the same counts in the same order), in sequence order per route.
  bool relays(std::vector<RdmaPost>& posts, std::string& error) {
    const auto& routes = routes_.relays[rank_];
    for (std::size_t r = 0; r < routes.size(); ++r) {
      const auto& route = routes[r];
      const auto stream = routes_.stream(rank_, route.origin, route.in_link);
      if (stream == RdmaBulkRoutes::npos) {
        error = "a relay without its inbound stream";
        return false;
      }
      std::uint64_t in = got_[route.origin][stream * devices_];
      for (std::uint32_t d = 1; d < devices_; ++d) in = std::min(in, got_[route.origin][stream * devices_ + d]);
      while (relay_posted_[r] < in && relay_posted_[r] < staged_) {
        const std::uint64_t q = relay_posted_[r] + 1;
        const auto slot = q % slots_;
        const std::uint64_t n = sizes_[slot];
        // The inbound stream is the origin's whole sequence (a neighbour):
        // its device parts must be the ones this rank's n implies.
        for (std::uint32_t d = 0; d < devices_; ++d) {
          const auto lane = stream * devices_ + d;
          if (got_[route.origin][lane] == q && got_len_[route.origin][lane] != rdma_device_part(n, d, devices_).length) {
            error = "rank " + std::to_string(route.origin) + " staged " + std::to_string(got_len_[route.origin][lane]) +
                    " bytes on device " + std::to_string(d) + " for sequence " + std::to_string(q) + ", this rank " +
                    std::to_string(n) + " in all";
            return false;
          }
        }
        const auto piece = rdma_relay_piece(n, route.half);
        for (std::uint32_t d = 0; d < devices_; ++d) {
          const auto part = rdma_device_part(piece.length, d, devices_);
          const auto at = (slot * world_ + route.origin) * chunk_ + piece.offset + part.offset;
          posts.push_back({route.out_link, d, true, route.origin, q, at, at, static_cast<std::uint32_t>(part.length),
                           rdma_immediate(route.origin, q)});
        }
        relay_posted_[r] = q;
      }
    }
    return true;
  }

  // A receive completion on (link, device): its immediate and byte count.
  // Appends the (origin, sequence) flags that became complete, in order.
  bool receive(std::size_t link, std::uint32_t device, std::uint32_t immediate, std::uint32_t bytes,
               std::vector<std::pair<std::uint32_t, std::uint64_t>>& complete, std::string& error) {
    const std::uint32_t origin = immediate >> rdma_imm_sequence_bits;
    const auto stream = origin < world_ ? routes_.stream(rank_, origin, link) : RdmaBulkRoutes::npos;
    if (origin >= world_ || origin == rank_ || stream == RdmaBulkRoutes::npos || device >= devices_) {
      error = "a write arrived from an unexpected origin or queue pair";
      return false;
    }
    const auto lane = stream * devices_ + device;
    auto& last = got_[origin][lane];
    std::uint64_t q = (last & ~static_cast<std::uint64_t>(rdma_imm_sequence_mask)) | (immediate & rdma_imm_sequence_mask);
    if (q <= last) q += std::uint64_t{1} << rdma_imm_sequence_bits;
    if (q != last + 1) {
      error = "origin " + std::to_string(origin) + " skipped from sequence " + std::to_string(last) + " to " +
              std::to_string(q);
      return false;
    }
    last = q;
    got_len_[origin][lane] = bytes;
    std::uint64_t in = got_[origin][0];
    for (const auto value : got_[origin]) in = std::min(in, value);
    while (published_[origin] < in) complete.emplace_back(origin, ++published_[origin]);
    return true;
  }

  // An own write of sequence q completed; returns q once every own write of
  // it did (its send slot may be staged again), else 0.
  std::uint64_t sent(std::uint64_t q) {
    const auto slot = q % slots_;
    if (done_seq_[slot] != q) {
      done_seq_[slot] = q;
      done_[slot] = 0;
    }
    return ++done_[slot] == own_writes() ? q : 0;
  }

  // The oldest sequence some origin still owes this rank (staged here, not yet
  // published), and that origin; {0, world} when nothing is owed.
  [[nodiscard]] std::pair<std::uint64_t, std::uint32_t> owed() const noexcept {
    std::uint64_t oldest = 0;
    std::uint32_t who = world_;
    for (std::uint32_t origin = 0; origin < world_; ++origin)
      if (origin != rank_ && published_[origin] < staged_ && (who == world_ || published_[origin] + 1 < oldest)) {
        oldest = published_[origin] + 1;
        who = origin;
      }
    return {oldest, who};
  }

 private:
  RdmaPlan plan_;
  RdmaBulkRoutes routes_;
  std::uint32_t rank_, world_, devices_;
  std::uint64_t slots_, chunk_;
  std::uint64_t staged_{};
  std::vector<std::vector<std::uint64_t>> got_;       // [origin][lane]: last sequence in
  std::vector<std::vector<std::uint32_t>> got_len_;   // [origin][lane]: its byte count
  std::vector<std::uint64_t> published_;              // [origin]
  std::vector<std::uint64_t> relay_posted_;           // [route]
  std::vector<std::uint64_t> done_seq_, sizes_;       // [slot]
  std::vector<std::uint32_t> done_;                   // [slot]
};

}  // namespace mirage::tp2_serving

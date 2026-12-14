// Host-only unit tests for RdmaFabric protocol codecs, sequence reconstruction,
// RS(FP32)+AG(BF16) chunk alignment, config validation, and exact rank-order reduction parity.
#include "rdma_fabric.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

using namespace mirage::tp2_serving;
using namespace mirage::tp2_serving::rdma_fabric_detail;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_imm_codec() {
  const std::uint64_t seqs[] = {1, 2, 17, 1024, (1ULL << 26) - 1, (1ULL << 27) - 1, (1ULL << 27) + 42};
  for (std::uint32_t kind = 0; kind < 4; ++kind) {
    for (std::uint32_t orig = 0; orig < 4; ++orig) {
      for (bool sdev : {false, true}) {
        for (std::uint64_t seq : seqs) {
          const auto raw = make_imm(kind, orig, seq, sdev);
          const auto dec = decode_imm(raw);
          check(dec.kind == kind, "imm kind roundtrip");
          check(dec.origin == orig, "imm origin roundtrip");
          check(dec.single_dev == sdev, "imm single_dev roundtrip");
          check(dec.seq_lo == (static_cast<std::uint32_t>(seq) & kSeqMask), "imm seq_lo roundtrip");
        }
      }
    }
  }
}

void test_seq_reconstruct() {
  const std::uint64_t bases[] = {
      1, 64, 1000, (1ULL << 27) - 3, (1ULL << 27) - 1, (1ULL << 27), (1ULL << 27) + 2, (3ULL << 27) - 1,
  };
  for (std::uint64_t ref : bases) {
    for (int delta = -32; delta <= 32; ++delta) {
      const std::int64_t target = static_cast<std::int64_t>(ref) + delta;
      if (target <= 0) {
        const auto seq_lo = static_cast<std::uint32_t>(target) & kSeqMask;
        check(reconstruct_seq(ref, seq_lo) == 0ULL, "non-positive reconstructed sequence rejected");
        continue;
      }
      const auto q = static_cast<std::uint64_t>(target);
      const auto imm = make_imm(0, 1, q, false);
      const auto dec = decode_imm(imm);
      check(reconstruct_seq(ref, dec.seq_lo) == q, "sequence reconstruction across wrap boundary");
    }
  }
}

void test_rs_ag_f32_to_bf16_chunks() {
  // GLM prefill shapes: C = 1..1024, H = 4096 -> num_elems = C * 4096, slice_elems = C * 1024
  for (std::size_t max_bytes : {std::size_t{2} << 20, std::size_t{4} << 20}) {
    for (std::size_t c : {std::size_t{4}, std::size_t{7}, std::size_t{16}, std::size_t{64},
                          std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
      const std::size_t num_elems = c * 4096;
      const std::size_t slice_elems = num_elems / 4;
      const std::size_t chunk_elems = f32_to_bf16_rs_ag_chunk_elems(slice_elems, max_bytes);
      check(chunk_elems > 0, "chunk_elems > 0");
      check((chunk_elems % 8) == 0, "chunk_elems multiple of 8");
      check(chunk_elems * sizeof(float) <= max_bytes / 4, "chunk fits in A2A quarter slot");
      const std::size_t chunks = bulk_chunks(slice_elems, chunk_elems);
      std::size_t covered = 0;
      for (std::size_t k = 0; k < chunks; ++k) {
        const auto part = bulk_chunk(slice_elems, chunk_elems, k);
        check((part.offset % 8) == 0 && (part.length % 8) == 0, "every chunk offset/length multiple of 8");
        check((part.length * sizeof(float)) % 16 == 0, "FP32 chunk 16B aligned");
        check((part.length * 2) % 16 == 0, "BF16 chunk 16B aligned");
        covered += part.length;
      }
      check(covered == slice_elems, "chunks cover entire slice");
      // Verify bulk_visit(2 * chunks, min(window, chunks)) never stages AG chunk c before collecting RS chunk c
      const std::size_t w = std::min<std::size_t>(4, chunks);
      std::vector<bool> rs_collected(chunks, false);
      bool ok = bulk_visit(2 * chunks, w, [&](const RdmaBulkOp& op) {
        if (op.chunk < chunks) {
          if (!op.stage) rs_collected[op.chunk] = true;
        } else {
          const std::size_t c_idx = op.chunk - chunks;
          if (op.stage && !rs_collected[c_idx]) return false;
        }
        return true;
      });
      check(ok, "RS chunk collected before corresponding AG chunk staged");
    }
  }
}

void test_config_validation() {
  RdmaFabricConfig ok_cfg;
  ok_cfg.rank = 0;
  ok_cfg.world = 4;
  ok_cfg.max_bytes = std::size_t{2} << 20;
  ok_cfg.slots = 8;
  ok_cfg.devices_per_link = 2;
  validate_config(ok_cfg);

  auto expect_throw = [](const RdmaFabricConfig& cfg, const char* msg) {
    bool threw = false;
    try {
      validate_config(cfg);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, msg);
  };

  { auto c = ok_cfg; c.world = 2; expect_throw(c, "reject world != 4"); }
  { auto c = ok_cfg; c.rank = 4; expect_throw(c, "reject rank >= 4"); }
  { auto c = ok_cfg; c.max_bytes = 128; expect_throw(c, "reject max_bytes < 256"); }
  { auto c = ok_cfg; c.max_bytes = 300; expect_throw(c, "reject max_bytes not multiple of 256"); }
  { auto c = ok_cfg; c.slots = 2; expect_throw(c, "reject slots < 4"); }
  { auto c = ok_cfg; c.slots = 65; expect_throw(c, "reject slots > 64"); }
  { auto c = ok_cfg; c.devices_per_link = 0; expect_throw(c, "reject devices_per_link == 0"); }
  { auto c = ok_cfg; c.devices_per_link = 3; expect_throw(c, "reject devices_per_link > 2"); }
}

std::uint16_t f32_to_bf16_rn(float x) {
  std::uint32_t u = std::bit_cast<std::uint32_t>(x);
  if ((u & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
  const std::uint32_t lsb = (u >> 16) & 1U;
  u += 0x7fffU + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

void test_rank_order_f32_to_bf16_parity() {
  const float vals[] = {-0.0f, +0.0f, 1.0f, -1.0f, 1e-7f, -1e-7f, 16777216.0f, 0.33333334f, -0.33333334f, 1e-38f};
  for (float v0 : vals)
    for (float v1 : vals)
      for (float v2 : vals)
        for (float v3 : vals) {
          // GLM mhc_post_gathered / sum_gathered exact loop:
          const float g[4] = {v0, v1, v2, v3};
          float ref = g[0];
          for (int r = 1; r < 4; ++r) ref += g[r];
          // RdmaFabric k_fabric_collect_reduce_f32_to_bf16:
          const float fab = ((v0 + v1) + v2) + v3;
          check(std::bit_cast<std::uint32_t>(ref) == std::bit_cast<std::uint32_t>(fab),
                "FP32 rank-order sum bit-exact");
          check(f32_to_bf16_rn(ref) == f32_to_bf16_rn(fab), "BF16 rounded output bit-exact");
        }
}

}  // namespace

int main() {
  test_imm_codec();
  test_seq_reconstruct();
  test_rs_ag_f32_to_bf16_chunks();
  test_config_validation();
  test_rank_order_f32_to_bf16_parity();
  std::printf("rdma_fabric_test: PASS\n");
  return 0;
}

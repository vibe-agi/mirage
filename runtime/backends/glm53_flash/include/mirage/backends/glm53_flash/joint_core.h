// Host logic of the GLM engine's 2-way joint verify (roadmap #3 phase 1, concurrency design §1.5, §1.7, §4.1): the
// joint verify command (op 14) and its every-rank validation, and the layouts of the copies the joint graphs record
// (the per-bank compaction of the gathered candidates, the bank-1 KDA rows into slot 1's stash buffers). engine.cu
// calls these on every rank; tests/joint_core_test.cpp checks the same code on a CPU, tests/joint_test.cu on a GPU.
//
// The joint step: bank b = rows [8b, 8b + 8) of one 16-row forward, holding slot b's verify block (its anchor and 7
// drafts), verified against slot b's own state, caches, drafter cutoff and sampling template, exactly as slot b's solo
// 8-row verify would (kernel audit: the job's p1/kernel-audit.md). Phase 1: two banks, slots 0 and 1, 8 rows each.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mirage/backends/glm53_flash/slot_core.h"

namespace glm53_joint {

constexpr int kBanks = 2;                       // phase 1: slots 0 and 1
constexpr int kBankRows = 8;                    // rows per bank = solo's --verify 8 (the forward-step counts match)
constexpr int kJointRows = kBanks * kBankRows;  // 16 = engine.cu kRows
constexpr std::int32_t kOpJointVerify = 14;
constexpr int kBankWords = 4;  // payload words per bank: {slot, mode, cap, tau x 1e6}

enum Mode : std::int32_t { kGreedy = 0, kSampled = 1 };

struct Bank {
  std::int32_t slot = 0, mode = kGreedy, cap = kBankRows, tau_e6 = 0;
};

// tau (engine-wide --verify-tau) as the command carries it
inline std::int32_t tau_word(float tau) { return static_cast<std::int32_t>(tau * 1e6f + 0.5f); }

// The pair graph a joint command selects: bit b = bank b sampled (execJ[0] greedy / greedy .. execJ[3] sampled / sampled)
constexpr int pair_index(std::int32_t mode0, std::int32_t mode1) { return (mode0 & 1) | ((mode1 & 1) << 1); }

// Rank 0: a joint verify command: c[0] = 14, c[1] = banks, c[2] = the mode bits, c[3] = payload words, c[4 .. 7] = 0
// (no slot word: the banks name the slots), payload c[8 + 4b ..] = bank b.
inline void fill_joint(std::int32_t* c, const Bank* banks, int nbanks, int slots) {
  if (nbanks != kBanks) throw std::logic_error("joint: phase 1 has " + std::to_string(kBanks) + " banks");
  std::int32_t bits = 0;
  for (int b = 0; b < nbanks; ++b) bits |= (banks[b].mode & 1) << b;
  glm53_slots::fill_header(c, kOpJointVerify, nbanks, bits, kBankWords * nbanks, glm53_slots::kNoSlot, slots);
  for (int b = 0; b < nbanks; ++b) {
    std::int32_t* w = c + glm53_slots::kHeadWords + kBankWords * b;
    w[0] = banks[b].slot;
    w[1] = banks[b].mode;
    w[2] = banks[b].cap;
    w[3] = banks[b].tau_e6;
  }
}

// What a rank checks before it runs a joint command (after glm53_slots::command_slot accepted the header): phase 1's
// fixed shape -- 2 banks on slots 0 and 1 in that order, modes 0 / 1 matching the header's bits, sampled banks only
// with the sampled graphs, cap = the engine's verify width (8), tau = the engine's -- on an engine with joint graphs.
// Anything else throws std::runtime_error (the fail-closed "bad command" path: nothing of the command runs). Returns
// the pair graph index. cmd_words: the command buffer's length (engine.cu kCmdInts); every word past the banks is 0.
inline int check_joint(const std::int32_t* c, int cmd_words, int slots, bool joint_on, bool sampling, int vrows,
                       std::int32_t tau_e6) {
  const auto bad = [&](const std::string& why) {
    throw std::runtime_error("serving: bad joint command: " + why);
  };
  if (c[0] != kOpJointVerify) bad("op " + std::to_string(c[0]));
  if (!joint_on) bad("this engine has no joint graphs (--joint 0 or --slots < 2)");
  if (c[1] != kBanks) bad(std::to_string(c[1]) + " banks");
  if (c[3] != kBankWords * kBanks) bad(std::to_string(c[3]) + " payload words");
  if (slots < kBanks) bad(std::to_string(slots) + " slots");
  if (vrows != kBankRows) bad("verify width " + std::to_string(vrows));
  std::int32_t bits = 0;
  for (int b = 0; b < kBanks; ++b) {
    const std::int32_t* w = c + glm53_slots::kHeadWords + kBankWords * b;
    if (w[0] != b) bad("bank " + std::to_string(b) + " on slot " + std::to_string(w[0]));
    if (w[1] != kGreedy && w[1] != kSampled) bad("bank " + std::to_string(b) + " mode " + std::to_string(w[1]));
    if (w[1] == kSampled && !sampling) bad("a sampled bank without the sampled graphs");
    if (w[2] != kBankRows) bad("bank " + std::to_string(b) + " cap " + std::to_string(w[2]));
    if (w[3] != tau_e6) bad("bank " + std::to_string(b) + " tau " + std::to_string(w[3]));
    bits |= w[1] << b;
  }
  if (c[2] != bits) bad("mode bits " + std::to_string(c[2]) + " vs the banks' " + std::to_string(bits));
  for (int i = glm53_slots::kHeadWords + kBankWords * kBanks; i < cmd_words; ++i)
    if (c[i] != 0) bad("payload word " + std::to_string(i) + " set");
  return pair_index(c[glm53_slots::kHeadWords + 1], c[glm53_slots::kHeadWords + kBankWords + 1]);
}

// ------------------------------------------------------------------------------------------------ copy layouts
// One cudaMemcpy2DAsync (a copy node in the captured joint graph), in bytes from the source / destination bases.
struct Copy2D {
  std::size_t src_off = 0, spitch = 0, dst_off = 0, dpitch = 0, width = 0, height = 0;
};

// The gathered candidates cands [world][16][4] FP32 -> bank b's [world][8][4] (advance_verify and
// advance_verify_sampled stride the candidates by their rows argument).
constexpr Copy2D cands_bank(int b, int world) {
  Copy2D x;
  x.src_off = static_cast<std::size_t>(b) * kBankRows * 4 * sizeof(float);
  x.spitch = static_cast<std::size_t>(kJointRows) * 4 * sizeof(float);
  x.dst_off = 0;
  x.dpitch = static_cast<std::size_t>(kBankRows) * 4 * sizeof(float);
  x.width = static_cast<std::size_t>(kBankRows) * 4 * sizeof(float);
  x.height = static_cast<std::size_t>(world);
  return x;
}

// A KDA stash buffer [layers][2: pending, new][rmax = 16][elems] BF16: bank 1's new rows (rows 8 .. 15 of slot 0's
// new half, where the joint step's 16-row projections wrote them) -> rows 0 .. 7 of slot 1's new half, every layer;
// then kda_stash on slot 1 commits them as it does after slot 1's solo verify.
constexpr Copy2D kda_bank1(int elems, int layers) {
  const std::size_t row = static_cast<std::size_t>(elems) * 2;  // BF16
  const std::size_t layer = 2 * static_cast<std::size_t>(kJointRows) * row;
  Copy2D x;
  x.src_off = (static_cast<std::size_t>(kJointRows) + kBankRows) * row;  // half 1, row 8
  x.spitch = layer;
  x.dst_off = static_cast<std::size_t>(kJointRows) * row;  // half 1, row 0
  x.dpitch = layer;
  x.width = static_cast<std::size_t>(kBankRows) * row;
  x.height = static_cast<std::size_t>(layers);
  return x;
}

// ------------------------------------------------------------------------------------------------ passengers
// What a joint step adds to a slot's decode bookkeeping (engine.cu GlmSlot, design §1.7; tests/joint_session_test.cpp
// runs the same helpers under the real session engine): the slot's pending feed -- the token its run() last returned,
// which the session feeds back first on the request's next advance -- whether its request is live, and its stop rule.
struct Pending {
  std::int64_t last_out = -1;      // the pending feed; -1: none known (no token returned since the last state change)
  bool live = false;               // a request is running (a run returned a token; end_request clears it)
  std::vector<std::int64_t> eos;   // the running request's stop tokens (set_stop_rule)
  std::size_t rule = 0;            // set_stop_rule's remaining: tokens the engine may emit from the next run's result on
  std::size_t left = 0;            // tokens it may still emit after last_out
  void stop_rule(std::span<const std::int64_t> e, std::size_t remaining) {
    eos.assign(e.begin(), e.end());
    rule = remaining;
  }
  void returned(std::int64_t t) {  // a run that wanted a token returned t
    last_out = t;
    left = rule > 0 ? rule - 1 : 0;
    live = true;
  }
  void forget() { last_out = -1; }  // a run without a token, a truncate, a reset, a sampling change
};

// Passenger-ready (design §1.7, J1's "live request, drafts at its position anchored on the token it feeds next,
// budget left"): the slot's next advance will feed last_out at its device position, so a joint step can verify that
// feed's block now and keep the rows for that advance. A wrong answer only wastes a bank (the rows are past the
// history: the next run truncates back to it), except for the history / device-position test, which keeps the
// passenger's next run on its fast path (output_ready) instead of the "history behind the device state" error.
inline bool passenger_ready(const Pending& p, bool ahead_empty, std::int64_t hist, std::int64_t dev, std::int64_t vocab) {
  return p.live && ahead_empty && hist == dev && p.last_out >= 0 && p.last_out < vocab && p.left > 0 &&
         std::find(p.eos.begin(), p.eos.end(), p.last_out) == p.eos.end();
}

// The rows a verify at position p committed (g[0 .. k), k >= 1) as the session will consume them. The driver (lead < 0)
// returns g[0] from its run now and serves g[r + 1] after g[r]; a passenger (lead = its pending feed) is served g[0]
// when its next run feeds the lead, then the same chain: its state after that run equals the driver's after its own.
inline std::deque<std::pair<std::int64_t, std::int64_t>> ahead_rows(const int* g, int k, std::int64_t lead) {
  std::deque<std::pair<std::int64_t, std::int64_t>> a;
  if (lead >= 0) a.emplace_back(lead, g[0]);
  for (int r = 0; r + 1 < k; ++r) a.emplace_back(g[r], g[r + 1]);
  return a;
}

}  // namespace glm53_joint

// Resident TP2 versions 1 and 2. One codec and deterministic transition validator is
// shared by the sending and replaying ranks; no model hooks run here.
#pragma once
#include "tp2_link.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <span>
#include <limits>
#include <stdexcept>

namespace mirage::tp2_serving {
struct ReplicaStateSnapshot final {
  std::uint64_t generation{}, position{}, max_positions{};
  bool operator==(const ReplicaStateSnapshot&) const = default;
};

namespace resident_protocol {
inline constexpr std::int64_t version = 1;
inline constexpr std::uint64_t prefill = 1, chunk = 2, sampling = 4, joint = 8,
                               speculate = 16, dspark = 32, draft_ahead = 64, dspark_coupled = 128,
                               joint_verify = 256, go_word = 512;
// go_word (512, G1, MIRAGE_V41_GO_WORD=1; docs/plans/deepseek-v41-g1-go-word.md):
// after every DSpark VERIFY rank 0 broadcasts one word over the TP collective
// that says whether the next frame is the predicted verify of the same slot
// (and its k); the followers run that verify from their own drafts before the
// frame arrives and check the frame afterwards. Requires draft_ahead (and so
// dspark). Frames are unchanged; the hello must agree on every rank (a rank
// without the word hooks would wait for a word that never comes).
// D2: the row bound of one verify forward on the wire: a VERIFY frame's rows,
// a JOINT_VERIFY's rows per bank and in all, a JOINT_COMMIT's kept rows. The
// serve's verify span (prefill::max_span_rows) must not exceed it
// (v41_serve.cpp static_asserts it; SessionReplica checks its hooks' cap at
// construction). Frames within the old bound of 8 decode as before, byte for
// byte; every rank runs one binary, and a mixed pair fails closed at the first
// frame above the lower side's bound (its require).
inline constexpr std::size_t max_verify_rows = 16;
// dspark (32): every rank holds the DSpark drafter (docs/plans/deepseek-v41-
// dspark-drafter.md §5.5) and runs a draft step when a RUN / PREFILL / COMMIT
// frame carries session_draft; a VERIFY frame with session_draft carries the
// drafter's tokens, which every follower checks against its own. Requires
// speculate. Frames with session_draft (tp2_link.hpp) are refused on a bank
// without the bit.
// draft_ahead (64, M14, MIRAGE_V41_FOLLOWER_AHEAD=1): after a VERIFY with
// session_draft every rank runs the draft step at once over the verify's
// accepted rows (the acceptance bound every rank computes from the same drawn
// tokens), before rank 0's COMMIT names the kept rows; a COMMIT keeping fewer
// carries session_redraft (tp2_link.hpp). Requires dspark. The hello must
// agree on every rank (a mixed session would unbalance the drafter's
// collectives).
// dspark_coupled (128, V2, MIRAGE_V41_DSPARK_COUPLED=1): a sampled request's
// draft steps draw coupled drafts (the target's sampling rule over the
// drafter's logits; the words are those of the frame that drew the anchor
// token, so the wire is unchanged). Requires dspark and sampling. The hello
// must agree on every rank: a coupled Markov step runs other collectives.
// joint_verify (256, J1, MIRAGE_V41_JOINT_VERIFY=2|3): JOINT_VERIFY /
// JOINT_COMMIT (tp2_link.hpp): one verify forward over several banks' DSpark
// rows, each bank provisional until the JOINT_COMMIT names its kept rows.
// Requires dspark. Every rank must advertise it (the hello must agree).
inline void require(bool ok) {
  if (!ok) throw std::runtime_error("TP2 resident protocol differs");
}
// Bit-preserving wire words, including generation/sequence values above INT64_MAX.
inline std::int64_t word(std::uint64_t value) { return std::bit_cast<std::int64_t>(value); }
inline std::uint64_t bits(std::int64_t value) { return std::bit_cast<std::uint64_t>(value); }
inline std::uint64_t count(std::int64_t value) { require(value >= 0); return static_cast<std::uint64_t>(value); }
inline bool bank_count(std::size_t n) { return n >= 1 && n <= 8; }
struct State final {
  ReplicaStateSnapshot snapshot;
  std::int64_t last_drawn_token{-1};
  bool operator==(const State&) const = default;
};
struct Bank final {
  std::vector<State> states;
  std::size_t active{};
  std::uint64_t sequence{1};
  std::size_t max_run_tokens{};
  std::uint64_t features{};
  std::int64_t version{1};
  std::size_t max_joint_rows{};
  // Rows of an in-flight VERIFY still provisional on the active slot (0: none).
  // Rank-local: both sides reconstruct it via transition; not on the hello wire.
  std::size_t provisional_rows{};
  // J1: per slot the rows of an in-flight JOINT_VERIFY (0: none); rank-local
  // like provisional_rows, in the JOINT_VERIFY's bank order (joint_order).
  std::array<std::size_t, 8> joint_rows{};
  std::array<std::size_t, 8> joint_order{};
  std::size_t joint_banks{};
};
inline std::size_t bound(std::size_t max_run_tokens) {
  require(max_run_tokens >= 1 && max_run_tokens <= 32768 &&
          max_run_tokens <= (std::numeric_limits<std::size_t>::max() - 64) / 3);
  return 3 * max_run_tokens + 64;
}
// speculate (16): wire advertisement + VERIFY/COMMIT transitions (provisional
// rows). SessionReplica still fail-closes hooks until transmit path lands.
inline void validate_version(const Bank& bank) {
  require((bank.version == 1 && bank.max_joint_rows == 0 && (bank.features & ~1015ULL) == 0) ||
          (bank.version == 2 && (bank.features & joint) && (bank.features & ~1023ULL) == 0 &&
           bank.max_joint_rows >= 2 && bank.max_joint_rows <= 8));
  require(!(bank.features & dspark) || (bank.features & speculate));
  require(!(bank.features & draft_ahead) || (bank.features & dspark));
  require(!(bank.features & dspark_coupled) || ((bank.features & dspark) && (bank.features & sampling)));
  require(!(bank.features & joint_verify) || (bank.features & dspark));
  require(!(bank.features & go_word) || (bank.features & draft_ahead));
}
inline std::size_t bound(const Bank& bank) {
  validate_version(bank);
  const auto legacy = bound(bank.max_run_tokens);
  require(bank_count(bank.states.size()));
  return bank.version == 1 ? legacy : std::max(legacy, 12 + 5 * bank.states.size() + 10 * bank.max_joint_rows);
}
inline std::vector<std::int64_t> hello(const Bank& bank) {
  require(bank_count(bank.states.size()) && bank.active == 0);
  static_cast<void>(bound(bank));
  // Validation bounds the complete hello to at most 5 + 4 * 8 words.
  const std::size_t header_words = bank.version == 2 ? 5 : 4;
  std::vector<std::int64_t> result(header_words + 4 * bank.states.size());
  result[0] = bank.version;
  result[1] = static_cast<std::int64_t>(bank.states.size());
  result[2] = static_cast<std::int64_t>(bank.max_run_tokens);
  result[3] = word(bank.features);
  if (bank.version == 2) result[4] = static_cast<std::int64_t>(bank.max_joint_rows);
  for (std::size_t slot = 0; slot < bank.states.size(); ++slot) {
    const auto& s = bank.states[slot].snapshot;
    require(s.generation != 0 && s.position == 0 && s.max_positions > 0);
    const auto offset = header_words + 4 * slot;
    result[offset] = static_cast<std::int64_t>(slot + 1);
    result[offset + 1] = word(s.generation);
    result[offset + 2] = word(s.position);
    result[offset + 3] = word(s.max_positions);
  }
  return result;
}
struct Transition final { Bank post; std::uint64_t committed{}; };
inline Transition joint_transition(const Bank& before, const Command& command);
// J1: one bank's part of a JOINT_VERIFY (values layout in tp2_link.hpp).
struct JointVerifyBank final {
  std::size_t slot{}, rows{};
  bool check{}, sample{};
  std::int64_t last{-1};
  std::array<std::int64_t, 3> words{};
  std::span<const std::int64_t> inputs;
};
inline constexpr std::size_t joint_verify_header_words = 8;  // slot, rows, check, last, sample, 3 words
// Structural decode (the bank-independent checks): n in 2..8, distinct slots
// below `slots`, rows >= 1 summing to <= max_verify_rows, flags 0/1 with canonical padding,
// inputs >= 0. The transition adds the bank's own checks.
inline std::size_t decode_joint_verify(std::span<const std::int64_t> v, std::size_t slots,
                                       std::array<JointVerifyBank, 8>& banks) {
  require(!v.empty());
  const auto n = count(v[0]);
  require(n >= 2 && n <= 8 && n <= slots);
  std::size_t at = 1, total = 0;
  for (std::size_t b = 0; b < n; ++b) {
    require(v.size() >= at + joint_verify_header_words);
    auto& bank = banks[b];
    bank.slot = static_cast<std::size_t>(count(v[at]));
    bank.rows = static_cast<std::size_t>(count(v[at + 1]));
    require(bank.slot < slots && bank.rows >= 1 && bank.rows <= max_verify_rows &&
            (v[at + 2] == 0 || v[at + 2] == 1) &&
            (v[at + 4] == 0 || v[at + 4] == 1));
    bank.check = v[at + 2] == 1;
    bank.last = v[at + 3];
    require(bank.check ? bank.last >= 0 : bank.last == -1);
    bank.sample = v[at + 4] == 1;
    for (std::size_t i = 0; i < 3; ++i) bank.words[i] = v[at + 5 + i];
    require(bank.sample || (bank.words[0] == 0 && bank.words[1] == 0 && bank.words[2] == 0));
    for (std::size_t j = 0; j < b; ++j) require(banks[j].slot != bank.slot);
    total += bank.rows;
    require(total <= max_verify_rows && v.size() >= at + joint_verify_header_words + bank.rows);
    bank.inputs = v.subspan(at + joint_verify_header_words, bank.rows);
    for (const auto token : bank.inputs) require(token >= 0);
    at += joint_verify_header_words + bank.rows;
  }
  require(at == v.size());
  return static_cast<std::size_t>(n);
}
// J1: JOINT_COMMIT values [n, per bank: slot, e, t_0 .. t_{e-1}].
struct JointCommitBank final {
  std::size_t slot{}, kept{};
  std::span<const std::int64_t> drawn;
};
inline std::size_t decode_joint_commit(std::span<const std::int64_t> v, std::size_t slots,
                                       std::array<JointCommitBank, 8>& banks) {
  require(!v.empty());
  const auto n = count(v[0]);
  require(n >= 2 && n <= 8 && n <= slots);
  std::size_t at = 1;
  for (std::size_t b = 0; b < n; ++b) {
    require(v.size() >= at + 2);
    auto& bank = banks[b];
    bank.slot = static_cast<std::size_t>(count(v[at]));
    bank.kept = static_cast<std::size_t>(count(v[at + 1]));
    require(bank.slot < slots && bank.kept >= 1 && bank.kept <= max_verify_rows &&
            v.size() >= at + 2 + bank.kept);
    bank.drawn = v.subspan(at + 2, bank.kept);
    for (const auto token : bank.drawn) require(token >= 0);
    at += 2 + bank.kept;
  }
  require(at == v.size());
  return static_cast<std::size_t>(n);
}
inline Transition joint_verify_transition(const Bank& before, const Command& command) {
  require((before.features & joint_verify) && command.flags == session_draft && before.provisional_rows == 0 &&
          before.joint_banks == 0);
  std::array<JointVerifyBank, 8> banks{};
  const auto n = decode_joint_verify(command.values, before.states.size(), banks);
  Transition t{before, 0};
  auto& post = t.post;
  for (std::size_t b = 0; b < n; ++b) {
    const auto& bank = banks[b];
    auto& state = post.states[bank.slot];
    require((!bank.check || bank.last == before.states[bank.slot].last_drawn_token) &&
            (!bank.sample || (before.features & sampling)) &&
            state.snapshot.position <= state.snapshot.max_positions &&
            bank.rows <= state.snapshot.max_positions - state.snapshot.position);
    state.snapshot.position += bank.rows;
    state.last_drawn_token = -1;
    post.joint_rows[bank.slot] = bank.rows;
    post.joint_order[b] = bank.slot;
    t.committed += bank.rows;
  }
  post.joint_banks = n;
  post.sequence = before.sequence == std::numeric_limits<std::uint64_t>::max() ? 0 : before.sequence + 1;
  return t;
}
inline Transition joint_commit_transition(const Bank& before, const Command& command) {
  require((before.features & joint_verify) && command.flags == session_draft && before.joint_banks != 0);
  std::array<JointCommitBank, 8> banks{};
  const auto n = decode_joint_commit(command.values, before.states.size(), banks);
  require(n == before.joint_banks);
  Transition t{before, 0};
  auto& post = t.post;
  for (std::size_t b = 0; b < n; ++b) {
    const auto& bank = banks[b];
    require(bank.slot == before.joint_order[b]);
    const auto rows = before.joint_rows[bank.slot];
    require(rows != 0 && bank.kept <= rows);
    auto& state = post.states[bank.slot].snapshot;
    require(state.position >= rows);
    state.position = state.position - rows + bank.kept;
    post.joint_rows[bank.slot] = 0;
    post.joint_order[b] = 0;
    t.committed += bank.kept;
  }
  post.joint_banks = 0;
  post.sequence = before.sequence == std::numeric_limits<std::uint64_t>::max() ? 0 : before.sequence + 1;
  return t;
}
inline Transition transition(const Bank& before, const Command& command) {
  validate_version(before);
  require(before.sequence != 0 && before.active < before.states.size() &&
          command.position == before.states[before.active].snapshot.position);
  Transition result{before, 0};
  auto& bank = result.post;
  const auto& v = command.values;
  const auto flags = command.flags;
  const auto slot = [&](std::int64_t value) {
    const auto id = count(value); require(id < bank.states.size()); return static_cast<std::size_t>(id);
  };
  const auto invalidate = [&] { bank.states[bank.active].last_drawn_token = -1; };
  // session_draft rides only on RUN / PREFILL / VERIFY / COMMIT of a dspark bank.
  const bool draft = (flags & session_draft) != 0;
  require(!draft || ((before.features & dspark) &&
                     (command.opcode == session_run || command.opcode == session_prefill ||
                      command.opcode == session_verify || command.opcode == session_commit ||
                      command.opcode == session_joint_verify || command.opcode == session_joint_commit)));
  // session_redraft rides only on a COMMIT with session_draft of a draft_ahead bank.
  const bool redraft = (flags & session_redraft) != 0;
  require(!redraft || (draft && command.opcode == session_commit && (before.features & draft_ahead)));
  const auto base = flags & ~(session_draft | session_redraft);  // the opcode's own flags
  const auto reset = [&] {
    auto& state = bank.states[bank.active].snapshot;
    require(state.generation != std::numeric_limits<std::uint64_t>::max());
    ++state.generation; state.position = 0; invalidate();
  };
  // A provisional VERIFY must COMMIT (or the session fail) before any other op.
  // session_health is allowed while provisional: peer_memory probes at the
  // current (possibly provisional) position without resolving (SessionReplica).
  if (command.opcode == session_commit)
    require(before.provisional_rows != 0 && (before.features & speculate));
  else if (command.opcode != session_health)
    require(before.provisional_rows == 0);
  // J1: a JOINT_VERIFY must JOINT_COMMIT before any other op (health excepted).
  if (command.opcode == session_joint_commit) return joint_commit_transition(before, command);
  if (command.opcode != session_health) require(before.joint_banks == 0);
  switch (command.opcode) {
    case session_joint_run: return joint_transition(before, command);
    case session_joint_verify: return joint_verify_transition(before, command);
    case session_run: {
      const bool check = base & session_check_greedy, sample = base & session_sample;
      require((base & ~7U) == 0 && (!sample || (base & session_want_greedy)) &&
              (!sample || (bank.features & sampling)) &&
              v.size() == 1U + (check ? 1U : 0U) + (sample ? 3U : 0U));
      require(v[0] >= 0 && (!check || v[1] == before.states[before.active].last_drawn_token));
      result.committed = 1; invalidate(); break;
    }
    case session_chunk:
      require(flags == 0 && (bank.features & chunk) && v.size() >= 2);
      result.committed = v.size(); invalidate();
      for (auto token : v) require(token >= 0);
      break;
    case session_prefill: {
      require(base == 0 && (bank.features & prefill) && !v.empty());
      const auto pairs = count(v[0]);
      require(pairs <= (v.size() - 1) / 2);
      const auto prefix = 1 + 2 * static_cast<std::size_t>(pairs);
      result.committed = v.size() - prefix;
      require(result.committed >= 2);
      auto previous = command.position;
      require(result.committed <= std::numeric_limits<std::uint64_t>::max() - previous);
      for (std::size_t i = 0; i < pairs; ++i) {
        const auto at = count(v[1 + 2 * i]);
        require(at > previous && at <= command.position + result.committed &&
                v[2 + 2 * i] >= 0 && v[2 + 2 * i] <= 2);
        previous = at;
      }
      for (std::size_t i = prefix; i < v.size(); ++i) require(v[i] >= 0);
      invalidate(); break;
    }
    case session_select:
      require(flags == 0 && v.size() == 1); bank.active = slot(v[0]); break;
    case session_reset:
      require((flags & ~session_full_reset) == 0 && v.size() == 1);
      bank.active = slot(v[0]); reset(); break;
    case session_fork: {
      require(flags == 0 && v.size() == 3);
      const auto target = slot(v[0]), source = slot(v[1]);
      const auto at = count(v[2]);
      require(target != source && at <= before.states[source].snapshot.position &&
              at <= before.states[target].snapshot.max_positions);
      bank.active = target; reset(); bank.states[target].snapshot.position = at; break;
    }
    case session_truncate: {
      require(flags == 0 && v.size() == 1);
      const auto at = count(v[0]);
      require(at < bank.states[bank.active].snapshot.position);
      if (at == 0) reset(); else { bank.states[bank.active].snapshot.position = at; invalidate(); }
      break;
    }
    case session_checkpoint:
      require(flags == 0 && v.size() == 1 && v[0] >= 0 && v[0] <= 2); break;
    case session_health: case session_close:
      require(flags == 0 && v.empty()); break;
    case session_model:
      require((flags == session_stats_begin || flags == session_stats_end) && v.empty());
      invalidate(); break;
    case session_verify: {
      // values = [w, d_0 .. d_{w-1}, (last drawn), (3 sampling words)]
      const bool check = base & session_check_greedy, sample = base & session_sample;
      require((bank.features & speculate) && !v.empty() &&
              (base & ~(session_check_greedy | session_sample)) == 0 &&
              (!sample || (bank.features & sampling)));
      const auto rows = count(v[0]);
      require(rows >= 2 && rows <= max_verify_rows &&
              v.size() == 1U + rows + (check ? 1U : 0U) + (sample ? 3U : 0U));
      for (std::size_t i = 1; i <= rows; ++i) require(v[i] >= 0);
      if (check) require(v[1 + rows] == before.states[before.active].last_drawn_token);
      result.committed = rows;
      bank.provisional_rows = rows;
      invalidate();
      break;
    }
    case session_commit: {
      // values = [e, t_0 .. t_{e-1}]; rewind provisional w then keep e.
      require(base == 0 && !v.empty());
      const auto kept = count(v[0]);
      require(kept >= 1 && kept <= before.provisional_rows && v.size() == 1U + kept);
      for (std::size_t i = 1; i <= kept; ++i) require(v[i] >= 0);
      auto& snap = bank.states[bank.active].snapshot;
      require(snap.position >= before.provisional_rows);
      snap.position -= before.provisional_rows;
      bank.provisional_rows = 0;
      result.committed = kept;
      break;
    }
    default: require(false); // Unknown opcodes.
  }
  require(result.committed <= before.max_run_tokens);
  auto& active = bank.states[bank.active].snapshot;
  require(active.position <= active.max_positions && result.committed <= active.max_positions - active.position);
  active.position += result.committed;
  bank.sequence = before.sequence == std::numeric_limits<std::uint64_t>::max() ? 0 : before.sequence + 1;
  return result;
}

// Header: version, sequence, opcode, flags, active ID, committed count,
// post active ID/generation/position, state count, payload count (11 words).
inline Command encode(const Bank& before, const Command& inner) {
  const auto result = transition(before, inner);
  const auto& after = result.post.states[result.post.active].snapshot;
  std::vector<std::int64_t> v{before.version, word(before.sequence), inner.opcode, inner.flags,
      static_cast<std::int64_t>(before.active + 1), word(result.committed),
      static_cast<std::int64_t>(result.post.active + 1), word(after.generation), word(after.position),
      static_cast<std::int64_t>(before.states.size()), static_cast<std::int64_t>(inner.values.size())};
  for (std::size_t slot = 0; slot < before.states.size(); ++slot) {
    const auto& state = before.states[slot]; const auto& s = state.snapshot;
    v.insert(v.end(), {static_cast<std::int64_t>(slot + 1), word(s.generation), word(s.position),
                      word(s.max_positions), state.last_drawn_token});
  }
  v.insert(v.end(), inner.values.begin(), inner.values.end());
  require(v.size() <= bound(before));
  return {session_bank_command, 0, inner.position, std::move(v)};
}
inline Command decode(const Bank& before, const Command& outer) {
  const auto& v = outer.values;
  require(outer.opcode == session_bank_command && outer.flags == 0 && v.size() >= 11 &&
          v.size() <= bound(before) && v[0] == before.version &&
          count(v[9]) == before.states.size());
  const auto prefix = 11 + 5 * before.states.size();
  require(v.size() >= prefix && count(v[10]) == v.size() - prefix &&
          count(v[2]) <= std::numeric_limits<std::uint32_t>::max() &&
          count(v[3]) <= std::numeric_limits<std::uint32_t>::max());
  Command inner{static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]), outer.position,
                std::vector<std::int64_t>(v.begin() + static_cast<std::ptrdiff_t>(prefix), v.end())};
  // Re-encoding uses the same validator on both ranks and compares every field,
  // including all pre-state snapshots and retained last-drawn tokens.
  require(encode(before, inner).values == v);
  return inner;
}
} // namespace resident_protocol
} // namespace mirage::tp2_serving

#include "resident_joint_protocol.hpp"

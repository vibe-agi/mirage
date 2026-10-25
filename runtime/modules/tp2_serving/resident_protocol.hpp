// Resident TP2 versions 1 and 2. One codec and deterministic transition validator is
// shared by the sending and replaying ranks; no model hooks run here.
#pragma once
#include "tp2_link.hpp"
#include <algorithm>
#include <bit>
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
                               speculate = 16, dspark = 32, draft_ahead = 64, dspark_coupled = 128;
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
};
inline std::size_t bound(std::size_t max_run_tokens) {
  require(max_run_tokens >= 1 && max_run_tokens <= 32768 &&
          max_run_tokens <= (std::numeric_limits<std::size_t>::max() - 64) / 3);
  return 3 * max_run_tokens + 64;
}
// speculate (16): wire advertisement + VERIFY/COMMIT transitions (provisional
// rows). SessionReplica still fail-closes hooks until transmit path lands.
inline void validate_version(const Bank& bank) {
  require((bank.version == 1 && bank.max_joint_rows == 0 && (bank.features & ~247ULL) == 0) ||
          (bank.version == 2 && (bank.features & joint) && (bank.features & ~255ULL) == 0 &&
           bank.max_joint_rows >= 2 && bank.max_joint_rows <= 8));
  require(!(bank.features & dspark) || (bank.features & speculate));
  require(!(bank.features & draft_ahead) || (bank.features & dspark));
  require(!(bank.features & dspark_coupled) || ((bank.features & dspark) && (bank.features & sampling)));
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
                      command.opcode == session_verify || command.opcode == session_commit)));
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
  switch (command.opcode) {
    case session_joint_run: return joint_transition(before, command);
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
      require(rows >= 2 && rows <= 8 &&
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

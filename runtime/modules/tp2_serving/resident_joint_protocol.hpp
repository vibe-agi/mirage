// Joint row framing and deterministic resident-v2 transition. Sampling words
// are opaque model encodings: canonicality here is structural, not model-specific.
#pragma once
#include "resident_protocol.hpp"
#include "joint_decode.hpp"
#include <array>
#include <optional>

namespace mirage::tp2_serving {
using SamplingWords = std::array<std::int64_t, 3>;
struct ReplicaJointRow final {
  std::size_t slot{};
  std::uint64_t generation{}, position{};
  std::int64_t token{};
  std::optional<SamplingWords> sampling;
};
namespace resident_joint_protocol {
namespace rp = resident_protocol;
struct Row final { ReplicaJointRow input; std::optional<std::int64_t> prior_draw; };
struct Rows final {
  std::array<Row, model_service::max_joint_rows> values{};
  std::size_t count{};
  std::span<const Row> span() const { return {values.data(), count}; }
};
inline Rows decode(std::span<const std::int64_t> values, std::size_t maximum) {
  rp::require(!values.empty());
  const auto n = rp::count(values[0]);
  rp::require(n >= 2 && n <= maximum && n <= model_service::max_joint_rows && values.size() == 1 + 10 * n);
  Rows rows; rows.count = static_cast<std::size_t>(n);
  for (std::size_t i = 0; i < rows.count; ++i) {
    const auto v = values.subspan(1 + 10 * i, 10);
    rp::require((v[4] == 0 || v[4] == 1) && (v[6] == 0 || v[6] == 1) &&
                (v[4] ? v[5] >= 0 : v[5] == -1) &&
                (v[6] || (v[7] == 0 && v[8] == 0 && v[9] == 0)) && v[3] >= 0);
    auto& r = rows.values[i];
    r.input = {static_cast<std::size_t>(rp::count(v[0])), rp::bits(v[1]), rp::bits(v[2]), v[3], std::nullopt};
    if (v[4]) r.prior_draw = v[5];
    if (v[6]) r.input.sampling = SamplingWords{v[7], v[8], v[9]};
    for (std::size_t j = 0; j < i; ++j) rp::require(rows.values[j].input.slot != r.input.slot);
  }
  return rows;
}
inline Command command(const rp::Bank& bank, std::span<const ReplicaJointRow> rows) {
  Command c{session_joint_run, 0, bank.states[bank.active].snapshot.position,
            {static_cast<std::int64_t>(rows.size())}};
  for (const auto& row : rows) {
    rp::require(row.slot < bank.states.size());
    const auto prior = bank.states[row.slot].last_drawn_token;
    const auto words = row.sampling.value_or(SamplingWords{});
    c.values.insert(c.values.end(), {static_cast<std::int64_t>(row.slot), rp::word(row.generation),
        rp::word(row.position), row.token, prior >= 0, prior, row.sampling.has_value(), words[0], words[1], words[2]});
  }
  return c;
}
inline std::array<std::int64_t,4> ready(std::uint64_t sequence, std::size_t n, std::size_t active) {
  return {2, rp::word(sequence), static_cast<std::int64_t>(n), static_cast<std::int64_t>(active)};
}
inline std::vector<std::int64_t> completion(std::uint64_t sequence, std::size_t active,
                                           const model_service::JointDecodeResult& result) {
  rp::require(result.count >= 2 && result.count <= model_service::max_joint_rows);
  const auto prefix = ready(sequence, result.count, active);
  std::vector<std::int64_t> v(prefix.begin(), prefix.end());
  for (std::size_t i = 0; i < result.count; ++i) {
    const auto& r = result.rows[i];
    v.insert(v.end(), {static_cast<std::int64_t>(r.slot), rp::word(r.generation), rp::word(r.position), r.token});
  }
  return v;
}
inline void validate_result(std::span<const ReplicaJointRow> rows, const model_service::JointDecodeResult& result) {
  rp::require(result.count == rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& a = rows[i]; const auto& b = result.rows[i];
    rp::require(b.slot == a.slot && b.generation == a.generation && b.position == a.position + 1 && b.token >= 0);
  }
}
} // namespace resident_joint_protocol
namespace resident_protocol {
inline Transition joint_transition(const Bank& before, const Command& command) {
  require(before.version == 2 && (before.features & joint) && command.flags == 0);
  const auto rows = resident_joint_protocol::decode(command.values, before.max_joint_rows);
  Transition t{before, rows.count};
  for (const auto& row : rows.span()) {
    const auto& r = row.input;
    require(r.slot < before.states.size());
    const auto& s = before.states[r.slot];
    require(r.generation == s.snapshot.generation && r.position == s.snapshot.position &&
            r.position < s.snapshot.max_positions &&
            (row.prior_draw ? *row.prior_draw == s.last_drawn_token : s.last_drawn_token == -1) &&
            (!r.sampling || (before.features & sampling)));
    ++t.post.states[r.slot].snapshot.position;
    t.post.states[r.slot].last_drawn_token = -1;
  }
  t.post.sequence = before.sequence == UINT64_MAX ? 0 : before.sequence + 1;
  return t;
}
} // namespace resident_protocol
} // namespace mirage::tp2_serving

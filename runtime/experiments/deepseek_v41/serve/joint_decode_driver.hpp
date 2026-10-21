#pragma once
#include "prefill_driver.hpp"
#include <bit>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace mirage::experiments::deepseek_v41::serve {
inline std::size_t joint_rows_configuration(std::size_t banks, bool cursor, bool speculation,
    const char* text=std::getenv("MIRAGE_V41_JOINT_ROWS")) {
  if(!text) return 0;
  const std::string_view value(text);
  if(value=="0") return 0;
  if(value.size()!=1 || value[0]<'2' || value[0]>'8' || !cursor || speculation ||
      static_cast<std::size_t>(value[0]-'0')>banks)
    throw std::runtime_error("MIRAGE_V41_JOINT_ROWS requires 0 or admitted 2..8, cursor stdio and speculation off");
  return static_cast<std::size_t>(value[0]-'0');
}
struct JointSampling final { float temperature{}, top_p{1}; std::uint32_t top_k{}; std::uint64_t seed{}; };
inline JointSampling validate_joint_sampling(const std::array<std::int64_t,3>& words) {
  const auto packed=static_cast<std::uint64_t>(words[0]);
  JointSampling result{std::bit_cast<float>(static_cast<std::uint32_t>(packed)),
      std::bit_cast<float>(static_cast<std::uint32_t>(packed>>32)),
      static_cast<std::uint32_t>(words[1]),static_cast<std::uint64_t>(words[2])};
  if(!std::isfinite(result.temperature) || result.temperature<0 || result.temperature>1000 ||
     !std::isfinite(result.top_p) || result.top_p<=0 || result.top_p>1 ||
     words[1]<0 || static_cast<std::uint64_t>(words[1])>UINT32_MAX)
    throw std::runtime_error("joint sampling words invalid or noncanonical");
  return result;
}
struct JointModelRow final {
  std::size_t slot{};
  std::uint64_t generation{}, position{};
  std::int64_t token{};
};
// The service owns one mutable sequence. Copy/release BOTH raw table rows
// before the caller submits the next history. Each table is weights then scales.
template<class Service>
void stage_joint_engram(Service& service, const JointModelRow& row, std::size_t compact,
                        std::size_t width, std::span<const std::int64_t> context,
                        std::int32_t token, std::byte* staging) {
  std::string reason;
  if (!service.submit_compressed(row.position, context, {&token,1}, &reason))
    throw std::runtime_error("joint Engram submit: " + reason);
  for (std::size_t table=0;table<2;++table) {
    auto* base=staging+table*width*6336;
    if (!service.fill(table,row.position,1,base+compact*6144,base+width*6144+compact*192,&reason))
      throw std::runtime_error("joint Engram fill: " + reason);
    service.release(table,row.position+1);
  }
}
class JointModelPort : public ModelPort {
 public:
  virtual void joint_prepare(std::span<const JointModelRow>) = 0;
  virtual void joint_engram(std::uint32_t layer, RowInterval rows, CollectivePort&) = 0;
  virtual void joint_attention(std::uint32_t layer, std::size_t compact_row,
                               const JointModelRow&, CollectivePort&) = 0;
};
struct JointDecodeStats final {
  std::uint64_t calls{}, rows{}, failures{}, attention_calls{}, router_calls{}, router_rows{};
  std::uint64_t expert_calls{}, required_experts{}, head_calls{}, head_rows{};
  std::array<std::uint64_t, max_span_rows + 1> widths{};
};
class JointDecodeDriver final {
 public:
  JointDecodeDriver(const PrefillConfig&, JointModelPort&, ExpertStorePort&, CollectivePort&);
  SpanHead run(std::span<const JointModelRow>);
  [[nodiscard]] const JointDecodeStats& stats() const noexcept { return stats_; }
  [[nodiscard]] bool healthy() const noexcept { return !failed_; }
 private:
  const PrefillConfig& config_;
  JointModelPort& model_;
  ExpertStorePort& store_;
  CollectivePort& collective_;
  std::array<std::uint32_t, 384> counts_{};  // the local Experts' (EP2: 192, EP4: 96; column split: 384)
  std::array<std::int32_t, max_span_rows * 6> ids_{};
  std::array<std::uint32_t, max_span_rows * 6> keys_{};
  std::array<const void*, max_span_rows * 6> blocks_{};
  std::array<std::int64_t, max_span_rows> tokens_{};
  std::array<std::uint32_t, 40> live_{};
  std::size_t live_count_{};
  JointDecodeStats stats_{};
  bool failed_{};
  void release_oldest();
};
// Sampling owns the stable head until every draw succeeds; a last-row failure
// poisons the whole exchange and cannot publish an earlier row's token.
template<class Draw, class Poison>
std::array<std::int64_t,max_span_rows> sample_joint_head(std::span<const JointModelRow> rows,
    const SpanHead& head, Draw&& draw, Poison&& poison) {
  try {
    if(rows.empty() || rows.size()>max_span_rows || head.usable_rows!=rows.size() ||
       !head.logits.data || !head.logits.count || head.logits.count%rows.size() ||
       head.row_stride_bytes<head.logits.count/rows.size()*sizeof(float))
      throw std::runtime_error("joint sampling head differs");
    std::array<std::int64_t,max_span_rows> result{};
    for(std::size_t i=0;i<rows.size();++i) {
      const LogitsView view{static_cast<const std::byte*>(head.logits.data)+i*head.row_stride_bytes,
                            head.logits.count/rows.size()};
      result[i]=draw(i,view,rows[i].position+1);
      if(result[i]<0) throw std::runtime_error("joint sampling returned invalid token");
    }
    return result;
  } catch (...) {poison();throw;}
}
// Used only by the exclusive native joint exchange after successful completion.
// Select records the outgoing position; the incoming bank must be restored.
template<class States, class Session>
void finalize_joint_positions(bool& busy, bool& failed, bool completed, States& states,
                              Session& session, std::span<const JointModelRow> rows) {
  if (!busy || failed || !completed)
    throw std::runtime_error("cannot finalize unfinished or failed joint work");
  const auto incoming = states.active();
  busy = false; // private completion boundary, still inside exclusive exchange
  try {
    for (const auto& row : rows) {
      states.select(row.slot);
      session.set_position(row.position + 1);
    }
    states.select(incoming);
  } catch (...) {
    failed = true;
    throw;
  }
}
}

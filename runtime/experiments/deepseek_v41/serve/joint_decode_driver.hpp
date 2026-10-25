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
// J1 (MIRAGE_V41_JOINT_VERIFY=2|3): banks of a joint verify span, 0 off.
// Every rank must use the same value (the hello's joint_verify bit).
inline std::size_t joint_verify_configuration(std::size_t banks, const char* text = std::getenv("MIRAGE_V41_JOINT_VERIFY")) {
  if (!text) return 0;
  const std::string_view value(text);
  if (value == "0") return 0;
  if (value.size() != 1 || value[0] < '2' || value[0] > '3' || static_cast<std::size_t>(value[0] - '0') > banks)
    throw std::runtime_error("MIRAGE_V41_JOINT_VERIFY must be 0, 2 or 3 (at most the resident banks)");
  return static_cast<std::size_t>(value[0] - '0');
}
// J1: one bank's rows [offset, offset + rows) of a joint verify span: the
// bank's inputs at its session position (generation: its native handle's).
struct JointSpanBank final {
  std::size_t slot{};
  std::uint64_t generation{}, position{};
  std::size_t rows{}, offset{};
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
  // ---- J1 joint verify span (JointVerifyDriver; defaults: unsupported) ----
  // Before the span: per bank its journal (the attention calls save what its
  // rows overwrite), its token-cache entries (saved, then the span's
  // compressed tokens) and (rank 0) its Engram rows staged for joint_engram;
  // the chunk is the compact rows [0, total).
  virtual void joint_span_prepare(std::span<const JointSpanBank>, std::span<const std::int64_t>) {
    throw std::runtime_error("joint verify spans are not supported by this port");
  }
  // Bank `index`'s attention of `layer` over its rows, on its own state.
  virtual void joint_span_attention(std::uint32_t, std::size_t, CollectivePort&) {
    throw std::runtime_error("joint verify spans are not supported by this port");
  }
  // J2: every bank's attention of `layer` in one call (the weight-reading
  // steps once over all rows, each bank's rows bit-identical to its own
  // joint_span_attention). false: not offered (MIRAGE_V41_JOINT_ATTENTION_BANKS=0
  // or another port); the driver then calls joint_span_attention per bank.
  virtual bool joint_span_attention_banks(std::uint32_t, CollectivePort&) { return false; }
  // After the span: bank b keeps rows < accepted[b] (journal restore of the
  // rest and of its token-cache entries).
  virtual void joint_span_rollback(std::span<const std::size_t>) {
    throw std::runtime_error("joint verify spans are not supported by this port");
  }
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
// J1: one verify forward over several banks' rows (each bank's rows at its
// own position; the span's FFN through the serve's Windows, every layer):
// embed, per layer the Engram rows of every row, the main_hidden export, each
// bank's attention on its own state, then the w-row Window FFN of all rows,
// and the span head over all rows. Every row is computed exactly (usable ==
// w). run() leaves every bank's rows provisional; rollback() is mandatory
// (nothing else may run on the banks in between). The banks' session
// positions are the caller's (PrefillSession). Fails closed: any failure
// aborts the collective and poisons the driver.
struct JointVerifyStats final {
  std::uint64_t calls{}, banks{}, rows{}, failures{};
  std::uint64_t banked_layers{};  // J2: layers whose attention ran as one call over every bank
};
class JointVerifyDriver final {
 public:
  JointVerifyDriver(const PrefillConfig&, JointModelPort&, CollectivePort&, std::size_t max_banks);
  SpanHead run(std::span<const JointSpanBank> banks, std::span<const std::int64_t> tokens);
  void rollback(std::span<const std::size_t> accepted);
  [[nodiscard]] bool pending() const noexcept { return pending_; }
  [[nodiscard]] bool healthy() const noexcept { return !failed_; }
  [[nodiscard]] std::size_t max_banks() const noexcept { return max_banks_; }
  [[nodiscard]] std::span<const JointSpanBank> banks() const noexcept { return {banks_.data(), count_}; }
  [[nodiscard]] const JointVerifyStats& stats() const noexcept { return stats_; }
 private:
  const PrefillConfig& config_;
  JointModelPort& model_;
  CollectivePort& collective_;
  std::size_t max_banks_;
  std::array<JointSpanBank, max_span_rows> banks_{};
  std::size_t count_{};
  bool pending_{}, failed_{};
  JointVerifyStats stats_{};
  void fail() noexcept;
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

#pragma once
#include "v41_session_state.hpp"
#include "../../../modules/model_runtime/model_runtime.hpp"
#include <array>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace mirage::experiments::deepseek_v41::serve {
namespace resident_model = model_runtime_candidate;
inline std::size_t resident_state_count() {
  const char* raw=deepseek_v4_state::session_environment(
      "MIRAGE_SESSION_RESIDENT_STATES", "MIRAGE_V41_RESIDENT_STATES");
  if(!raw) return 0;
  const std::string_view value(raw);
  deepseek_v4_state::ensure(value.size()==1 && value[0]>='0' && value[0]<='8',
                           "MIRAGE_SESSION_RESIDENT_STATES must be a single digit from 0 through 8");
  return value[0]-'0';
}
inline std::uint64_t resident_budget_term(const std::filesystem::path& manifest,const std::string& name) {
  std::ifstream in(manifest.parent_path()/"memory-budget.json");
  deepseek_v4_state::ensure(in.good(),"resident memory-budget.json missing");
  const auto doc=nlohmann::json::parse(in);
  deepseek_v4_state::ensure(doc.at("terms").is_array(),"resident budget terms malformed");
  std::uint64_t bytes=0;
  bool found=false;
  for(const auto& term:doc.at("terms")) if(term.at("name")==name) {
    deepseek_v4_state::ensure(!found && term.at("bytes").is_number_unsigned(),"resident budget term duplicate/malformed");
    bytes=term.at("bytes").get<std::uint64_t>(); found=true;
  }
  deepseek_v4_state::ensure(found,"resident budget term missing");
  return bytes;
}
// [layer_begin, layer_end): a pipeline stage's layers (module A2); the
// default is the whole model. Lane-local scratch exists only for held layers.
inline resident_model::ConversationStateConfig resident_config(const std::filesystem::path& manifest,
    std::uint32_t layer_begin = 0, std::uint32_t layer_end = 40) {
  resident_model::ConversationStateConfig config;
  config.count=resident_state_count();
  if(!config.count) return config;
  for(const auto names:{std::array<const char*,2>{"MIRAGE_SESSION_SIDE_SLOTS","MIRAGE_V41_SIDE_SLOTS"},
                        std::array<const char*,2>{"MIRAGE_SESSION_AUX_POSITIONS","MIRAGE_V41_AUX_POSITIONS"}}) {
    const auto* value=deepseek_v4_state::session_environment(names[0], names[1]);
    deepseek_v4_state::ensure(value && std::string_view(value)=="0","resident mode requires explicit side_slots=0 and aux_positions=0");
  }
  // SPECULATE=1 is allowed when v41_serve keeps verify/commit hooks (Phase B).
  // Fail-closed production default remains MIRAGE_V41_SPECULATE=0.
  const auto bytes=resident_budget_term(manifest,"runtime_state_bank");
  deepseek_v4_state::ensure(bytes && bytes<=SIZE_MAX,"resident bank budget invalid");
  config.max_reserved_bytes=static_cast<std::size_t>(bytes);
  for(std::uint32_t layer:{2U,8U,14U,20U,24U,28U,32U,36U})
    if(layer>=layer_begin && layer<layer_end)
      config.lane_state_buffers.push_back("state.layer."+std::to_string(layer)+".index_topk");
  if(layer_begin<=20 && layer_end>20) config.lane_state_buffers.push_back("state.layer.20.candidates");
  return config;
}

// KV2: checkpoints per resident bank when MIRAGE_SESSION_CHECKPOINTS is unset
// (every bank alike). The Rule H "checkpoints" term budgets exactly this:
// RESIDENT_CHECKPOINTS in src/mirage/adapters/deepseek_v41_budget.py (a test
// ties the two).
inline constexpr std::size_t resident_checkpoints_default = 10;
// Geometric anchors of the V4.1 checkpoint eviction (Config::anchors): the
// newest checkpoint at or below head - 4K, 16K, 64K and 256K is kept.
inline const std::vector<std::uint64_t>& checkpoint_anchors() {
  static const std::vector<std::uint64_t> anchors{4096, 16384, 65536, 262144};
  return anchors;
}

// Evaluate the complete configured pool before SessionStates allocates it:
// `count` banks x config.checkpoints buffers (resident_checkpoint_buffers).
inline std::size_t admit_resident_checkpoints(const std::vector<deepseek_v4_state::StateView>& views,
    std::uint64_t capacity, std::size_t count, const deepseek_v4_state::Config& config,
    std::uint64_t admitted) {
  using deepseek_v4_state::ensure;
  ensure(count>=1 && count<=8,"resident checkpoint bank count invalid");
  std::size_t bytes=0;
  for(const auto& region:deepseek_v41_state::layout_v41(views,0,capacity)) {
    ensure(region.checkpoint_bytes<=SIZE_MAX-bytes,"resident checkpoint bytes overflow");
    bytes+=region.checkpoint_bytes;
  }
  ensure(!config.side_slots && !config.aux_positions,"resident checkpoints exclude parked slots");
  const auto checkpoints=deepseek_v4_state::resident_checkpoint_buffers(count,config);
  ensure(bytes && checkpoints<=SIZE_MAX/bytes && checkpoints<=admitted/bytes,
         "resident checkpoint budget exceeded");
  return checkpoints*bytes;
}

class ResidentSessionPort final : public deepseek_v4_state::SessionPort,
                                  public deepseek_v4_state::ResidentStatePort {
 public:
  explicit ResidentSessionPort(resident_model::ModelSession& session):session_(session) {
    deepseek_v4_state::ensure(count()>0,"resident bank missing");
    views_.reserve(count());
    for(std::size_t slot=0;slot<count();++slot) {
      session_.bind_state(session_.conversation_state(slot).handle);
      std::vector<deepseek_v4_state::StateView> views;
      for(std::size_t i=0;i<session_.state_count();++i) {
        const auto view=session_.state(i);
        deepseek_v4_state::ensure(view.device && view.rank>=1 && view.shape[0]>0,"resident state view invalid");
        views.push_back({session_.state_id(i),view.device,view.bytes,static_cast<std::size_t>(view.shape[0])});
      }
      views_.push_back(std::move(views));
    }
    session_.bind_state(session_.conversation_state(0).handle);
  }
  void set_binder(std::function<void(std::size_t,std::uint64_t)> binder) { binder_=std::move(binder); }
  std::size_t count() const noexcept override { return session_.conversation_state_count(); }
  std::size_t active() const noexcept override {
    try {
      const auto handle=session_.active_state();
      for(std::size_t i=0;i<count();++i) if(session_.conversation_state(i).handle==handle) return i;
    } catch(...) {}
    return SIZE_MAX;
  }
  deepseek_v4_state::ResidentStateSnapshot snapshot(std::size_t slot) const override {
    const auto value=session_.conversation_state(slot);
    return {value.handle.generation,value.position,value.max_positions};
  }
  std::uint64_t position() const override { return session_.snapshot().position; }
  std::uint64_t max_positions() const override { return session_.snapshot().max_positions; }
  bool poisoned() const override { return session_.snapshot().poisoned; }
  void set_position(std::uint64_t position) override { session_.set_position(position); }
  void reset() override { session_.reset(); }
  std::vector<deepseek_v4_state::StateView> states() const override { return states(active()); }
  std::vector<deepseek_v4_state::StateView> states(std::size_t slot) const override { return views_.at(slot); }
  void bind(std::size_t slot,std::uint64_t generation) override {
    deepseek_v4_state::ensure(slot<count() && snapshot(slot).generation==generation && bool(binder_),
                             "resident bind stale or binder missing");
    binder_(slot,generation);
  }
 private:
  resident_model::ModelSession& session_;
  std::vector<std::vector<deepseek_v4_state::StateView>> views_;
  std::function<void(std::size_t,std::uint64_t)> binder_;
};
} // namespace mirage::experiments::deepseek_v41::serve

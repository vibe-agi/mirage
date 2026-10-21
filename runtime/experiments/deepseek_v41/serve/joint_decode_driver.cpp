#include "joint_decode_driver.hpp"
#include <algorithm>

namespace mirage::experiments::deepseek_v41::serve {
namespace {
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
}
JointDecodeDriver::JointDecodeDriver(const PrefillConfig& c, JointModelPort& m,
    ExpertStorePort& s, CollectivePort& p):config_(c),model_(m),store_(s),collective_(p) {
  // TP world N from PrefillConfig and the CollectivePort (they must agree):
  // EP owners of experts / N, or every Expert with the column split; the span
  // head's staging is [N][rows][vocab / N + 1] (span_head_layout.hpp).
  require(c.layers == 40 && c.experts == 384 && c.world == p.world() && p.world() >= 1 &&
              c.experts % c.world == 0 && p.rank() < p.world() && c.super_chunk_rows >= max_span_rows &&
              c.sub_chunk_rows >= max_span_rows && s.max_sets() > 0 &&
              c.local_experts() <= counts_.size(),
          "joint driver configuration differs");
}
void JointDecodeDriver::release_oldest() {
  model_.wait_fence(live_[0]);
  store_.release_set(live_[0]);
  std::move(live_.begin()+1,live_.begin()+live_count_,live_.begin());
  --live_count_;
}
SpanHead JointDecodeDriver::run(std::span<const JointModelRow> rows) {
  require(!failed_ && !live_count_, "joint driver failed or has unfinished leases");
  require(!rows.empty() && rows.size() <= max_span_rows, "joint width differs");
  for (std::size_t i=0;i<rows.size();++i) {
    require(rows[i].generation && rows[i].position < config_.max_positions && rows[i].token >= 0,
            "joint row invalid");
    for (std::size_t j=0;j<i;++j) require(rows[i].slot != rows[j].slot, "duplicate joint bank");
    tokens_[i]=rows[i].token;
  }
  ++stats_.calls; stats_.rows+=rows.size(); ++stats_.widths[rows.size()];
  try {
    model_.joint_prepare(rows);
    const RowInterval compact{0,rows.size()};
    model_.begin_chunk(compact);
    model_.embed(compact,{tokens_.data(),rows.size()},collective_);
    const std::array<RowInterval,1> interval{compact};
    for (std::uint32_t layer=0;layer<config_.layers;++layer) {
      if (std::find(config_.engram_layers.begin(),config_.engram_layers.end(),layer)!=config_.engram_layers.end())
        model_.joint_engram(layer,compact,collective_);
      for (std::size_t i=0;i<rows.size();++i) {
        model_.joint_attention(layer,i,rows[i],collective_); ++stats_.attention_calls;
      }
      // Local Experts: the EP owner's experts / world (EP2: 192, EP4: 96), or
      // all 384 with the column split (each rank computes its column slice of
      // every routed Expert).
      const auto owned=config_.local_experts();
      const auto first=config_.first_local_expert(collective_.rank());
      model_.route_span(layer,compact,{counts_.data(),owned},{ids_.data(),rows.size()*6});
      ++stats_.router_calls; stats_.router_rows+=rows.size();
      std::size_t n=0;
      // All owned routes are required. Ascending IDs preserve the established
      // FP32 accumulation order and acquire each unique Expert exactly once.
      for (std::uint32_t id=0;id<owned;++id) if (counts_[id]) {
        require(n<keys_.size(),"joint Expert union exceeds six routes per row");
        keys_[n++]=first+id;
      }
      for (std::size_t i=0;i<rows.size()*6;++i) {
        require(ids_[i]>=0 && ids_[i]<384,"joint route ID invalid");
        const auto id=static_cast<std::uint32_t>(ids_[i]);
        require(id<first || id>=first+owned || counts_[id-first],"joint route count missing");
      }
      if (!n) {
        // No owned routed work or lease. Combine still supplies the zero
        // partial, joins the peer and finishes the shared Expert/HC work.
        model_.combine(layer,interval,collective_);
        model_.fence(layer);
        continue;
      }
      while(live_count_>=std::min<std::size_t>(store_.max_sets(),live_.size())) release_oldest();
      store_.acquire_set(layer,{keys_.data(),n},n,{blocks_.data(),n});
      live_[live_count_++]=layer;
      stats_.required_experts+=n;
      for (std::size_t i=0;i<n;++i) {
        require(blocks_[i]!=nullptr,"joint required Expert unavailable");
        model_.expert(layer,keys_[i],blocks_[i]); ++stats_.expert_calls;
      }
      model_.launch(layer);
      model_.combine(layer,interval,collective_);
      model_.fence(layer);
    }
    auto result=model_.span_head(compact,rows.size(),collective_);
    ++stats_.head_calls; stats_.head_rows+=rows.size();
    require(result.usable_rows==rows.size() && result.logits.data && result.logits.count &&
            result.logits.count%rows.size()==0 &&
            result.row_stride_bytes >= result.logits.count/rows.size()*sizeof(float),
            "joint requires complete full-row logits");
    model_.synchronize();
    while(live_count_) release_oldest();
    return result;
  } catch (...) {
    failed_=true; ++stats_.failures;
    // Abort the peer before waiting: it may be blocked in our failed collective.
    collective_.abort();
    bool quiesced=false;
    try {model_.synchronize();quiesced=true;} catch (...) {}
    // A device fault may leave work using the blocks. Keep ownership until
    // lane teardown if completion cannot be established; never optimistic unpin.
    if(quiesced) while(live_count_) {
      try {store_.release_set(live_[live_count_-1]);--live_count_;} catch (...) {break;}
    }
    throw;
  }
}
}

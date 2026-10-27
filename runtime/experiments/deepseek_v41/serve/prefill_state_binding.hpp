// Validated at startup; publication changes only this fixed pointer record.
#pragma once
#include "v41_session_state.hpp"
#include "pipeline_stage.hpp"
#include <array>
#include <climits>

namespace mirage::experiments::deepseek_v41::serve {
struct PrefillLayerState final {
  void* window{};
  void* kv_cache{};
  void* index_cache{};
  float* kv_tail{};
  float* score_tail{};
  int capacity{};
};
struct PrefillStateBinding final {
  std::array<PrefillLayerState,40> layers{};
  std::int64_t* token_cache{};
  std::uint64_t max_positions{};
};
// Inventory validation is shared by full-model and admitted subset entry points.
inline PrefillStateBinding make_prefill_state_binding_range(
    std::span<const deepseek_v4_state::StateView> views, std::uint64_t max_positions,
    int layer_begin, int layer_end) {
  using deepseek_v4_state::ensure;
  ensure((layer_begin==0 && (layer_end==20 || layer_end==40)) ||
         (layer_begin==20 && layer_end==40),"V4.1 prefill stage range invalid");
  ensure(max_positions>=2 && max_positions<=INT_MAX && max_positions%2==0,
         "V4.1 prefill capacity invalid");
  // Validate every view, including scratch, before publishing any address.
  for(std::size_t i=0;i<views.size();++i) {
    const auto& v=views[i];
    const auto begin=reinterpret_cast<std::uintptr_t>(v.device);
    ensure(begin && v.bytes && v.rows && v.bytes%v.rows==0 && v.bytes<=UINTPTR_MAX-begin,
           "V4.1 prefill view extent invalid");
    for(std::size_t j=0;j<i;++j) {
      const auto other=reinterpret_cast<std::uintptr_t>(views[j].device);
      ensure(v.id!=views[j].id && (begin+v.bytes<=other || other+views[j].bytes<=begin),
             "V4.1 prefill views duplicate or overlap");
    }
  }
  static_cast<void>(deepseek_v41_state::layout_v41({views.begin(),views.end()},0,max_positions));
  const auto get=[&](const std::string& id,std::size_t rows,std::size_t width)->void* {
    for(const auto& v:views) if(v.id==id) {
      ensure(v.rows==rows && v.bytes==rows*width && reinterpret_cast<std::uintptr_t>(v.device)%2==0,
             "V4.1 prefill state shape invalid");
      return v.device;
    }
    throw std::runtime_error("V4.1 prefill missing state "+id);
  };
  PrefillStateBinding result{};
  result.max_positions=max_positions;
  if(layer_begin==0) {
    result.token_cache=static_cast<std::int64_t*>(get("state.engram.token_cache",max_positions,8));
    ensure(reinterpret_cast<std::uintptr_t>(result.token_cache)%alignof(std::int64_t)==0,
           "V4.1 token cache alignment invalid");
  }
  for(int l=layer_begin;l<layer_end;++l) {
    auto& a=result.layers[l];
    const auto prefix="state.layer."+std::to_string(l)+".";
    a.window=get(prefix+"window_kv",128,1024);
    if(l<2) continue;
    const int source=l>=20?20:l>=14?14:l>=8?8:2;
    const auto from="state.layer."+std::to_string(source)+".";
    a.capacity=static_cast<int>(max_positions/(l>=20?1:2));
    a.kv_cache=get(from+"compressed_kv",a.capacity,1024);
    a.index_cache=get(from+"index_k",a.capacity,256);
    if(l==2||l==8||l==14) {
      a.kv_tail=static_cast<float*>(get(prefix+"compressor_kv_tail",2,2048));
      a.score_tail=static_cast<float*>(get(prefix+"compressor_score_tail",2,2048));
      ensure(reinterpret_cast<std::uintptr_t>(a.kv_tail)%alignof(float)==0 &&
             reinterpret_cast<std::uintptr_t>(a.score_tail)%alignof(float)==0,"V4.1 tail alignment invalid");
    }
  }
  std::size_t scratch_rows=0;
  for(int l : {2,8,14,20,24,28,32,36}) {
    if(l<layer_begin || l>=layer_end) continue;
    const auto id="state.layer."+std::to_string(l)+".index_topk";
    bool found=false;
    for(const auto& v:views) if(v.id==id) {
      ensure(v.bytes/v.rows==2048 && (!scratch_rows || scratch_rows==v.rows) &&
             reinterpret_cast<std::uintptr_t>(v.device)%alignof(std::int32_t)==0,
             "V4.1 top-k scratch shape differs");
      scratch_rows=v.rows; found=true;
    }
    ensure(found,"V4.1 top-k scratch missing");
  }
  bool candidates=layer_end<=20;
  for(const auto& v:views) if(v.id=="state.layer.20.candidates") {
    ensure(layer_end>20,"V4.1 foreign candidates scratch");
    ensure(v.rows==scratch_rows && v.bytes/v.rows==2049*4 &&
           reinterpret_cast<std::uintptr_t>(v.device)%alignof(std::int32_t)==0,
           "V4.1 candidates scratch shape differs");
    candidates=true;
  }
  ensure(candidates,"V4.1 candidates scratch missing");
  // No extra persistent buffers or misplaced tails/sources are accepted.
  // All required IDs above are unique. Their exact count excludes every
  // foreign layer/source/tail/scratch and the consumer's absent token cache.
  const std::size_t expected=layer_begin==0 ? (layer_end==40 ? 64 : 36) : 28;
  ensure(views.size()==expected,"V4.1 prefill state inventory differs");
  return result;
}
inline PrefillStateBinding make_prefill_state_binding(
    std::span<const deepseek_v4_state::StateView> views, std::uint64_t max_positions) {
  return make_prefill_state_binding_range(views,max_positions,0,40);
}
inline PrefillStateBinding make_prefill_state_binding(
    std::span<const deepseek_v4_state::StateView> views, std::uint64_t max_positions, StageSpec stage) {
  validate_stage_spec(stage);
  return make_prefill_state_binding_range(views,max_positions,stage.layer_begin,stage.layer_end);
}
// A TP-group pipeline stage (module A2): the same range rules at any TP world.
inline PrefillStateBinding make_prefill_state_binding(
    std::span<const deepseek_v4_state::StateView> views, std::uint64_t max_positions,
    const PipelinePlacement& placement) {
  validate_pipeline_placement(placement);
  return make_prefill_state_binding_range(views,max_positions,
      static_cast<int>(placement.layer_begin),static_cast<int>(placement.layer_end));
}
} // namespace mirage::experiments::deepseek_v41::serve

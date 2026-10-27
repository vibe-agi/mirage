#include "prefill_plan.hpp"
#include "prefill_driver.hpp"
#include "prefill_state_binding.hpp"
#include "prefill_checkpoints.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <map>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
namespace sv = mirage::experiments::deepseek_v41::serve;
void check(bool ok) { if (!ok) throw std::runtime_error("pipeline prefill assertion failed"); }
void trace() {
  for (const auto role : {sv::BoundaryRole::producer, sv::BoundaryRole::consumer}) {
    sv::PrefillConfig c;
    c.layer_begin = role == sv::BoundaryRole::producer ? 0 : 20;
    c.layer_end = c.layer_begin + 20;
    c.boundary_role = role;
    c.ced = true; c.super_chunk_rows = 129; c.sub_chunk_rows = 64;
    c.prefetch_min_rows = 1;
    const sv::CheckpointTarget cp[]{{127,2},{128,1},{129,0}};
    const auto p = sv::plan_prefill(c,{1,257,false,cp});
    check(sv::validate(p).empty());
    bool embed=false,e1=false,e14=false,import=false,exported=false,engram_prefetch=false;
    std::uint32_t first=40,last=0;
    for (const auto& s : p.steps) {
      embed |= s.kind==sv::StepKind::embed;
      import |= s.kind==sv::StepKind::boundary_import;
      exported |= s.kind==sv::StepKind::boundary_export;
      engram_prefetch |= s.kind==sv::StepKind::engram_prefetch;
      if(s.kind==sv::StepKind::engram) { e1 |= s.layer==1; e14 |= s.layer==14; }
      if(s.kind==sv::StepKind::attention) { first=std::min(first,std::uint32_t(s.layer)); last=std::max(last,std::uint32_t(s.layer)); }
      if(s.kind==sv::StepKind::expert_prefetch) check(s.layer>=c.layer_begin && s.layer<c.layer_end);
    }
    const bool producer=role==sv::BoundaryRole::producer;
    check(embed==producer && e1==producer && e14==producer && engram_prefetch==producer);
    check(import==!producer && exported==producer);
    check(first==c.layer_begin && last+1==c.layer_end && p.config.layers==40);
    check(p.config.first_decoder_layer==20);
    sv::PrefillConfig full;
    const auto cone=sv::ced_cone(c,6000,20,false),reference=sv::ced_cone(full,6000,20,false);
    check(cone.begin==reference.begin && cone.end==reference.end);
    for(auto& step : p.steps) if(step.kind==sv::StepKind::capture)
      check(step.layer>=c.layer_begin && step.layer<c.layer_end);
  }
}

template<class F> void must_reject(F f) {
  bool caught=false; try { f(); } catch(const std::exception&) { caught=true; } check(caught);
}
// Module A2: a stage plan is the whole-model plan restricted to its layers.
// For every layer the attention spans (project/window/full rows), Engram
// steps, checkpoint captures and FFN row sets with their Expert policy equal
// the full plan's, at TP world 2 and 4 (colsplit), with CED, for boundaries
// 20 (the one split the serve admits) and 24 (a CED layer, to show the plan
// does not depend on the boundary sitting at the first decoder layer).
std::vector<std::string> layer_trace(const sv::PrefillPlan& plan, std::uint32_t layer) {
  std::vector<std::string> out;
  for (const auto& s : plan.steps) {
    if (s.layer != layer) continue;
    switch (s.kind) {
      case sv::StepKind::attention:
        out.push_back("A" + std::to_string(s.begin) + "," + std::to_string(s.window) + "," + std::to_string(s.full) +
                      "," + std::to_string(s.end));
        break;
      case sv::StepKind::engram: out.push_back("E" + std::to_string(s.begin) + "," + std::to_string(s.end)); break;
      case sv::StepKind::capture: out.push_back("C" + std::to_string(s.begin)); break;
      case sv::StepKind::ffn: {
        std::string rows = "F" + std::to_string(s.aux);
        for (const auto& r : plan.ffn_rows(s)) rows += ":" + std::to_string(r.begin) + "-" + std::to_string(r.end);
        out.push_back(rows);
        break;
      }
      default: break;
    }
  }
  return out;
}
std::vector<std::pair<std::uint64_t, std::uint64_t>> chunks(const sv::PrefillPlan& plan) {
  std::vector<std::pair<std::uint64_t, std::uint64_t>> out;
  for (const auto& s : plan.steps) if (s.kind == sv::StepKind::chunk) out.emplace_back(s.begin, s.end);
  return out;
}
void composition() {
  std::size_t compared = 0;
  for (const std::uint32_t world : {2U, 4U})
    for (const std::uint32_t boundary : {20U, 24U})
      for (const bool ced : {false, true}) {
        sv::PrefillConfig full;
        full.world = world; full.colsplit = world == 4; full.ced = ced;
        full.super_chunk_rows = 300; full.sub_chunk_rows = 97; full.prefetch_min_rows = 150;
        full.max_positions = 4096;
        auto first = full, last = full;
        first.layer_end = boundary; first.boundary_role = sv::BoundaryRole::producer;
        last.layer_begin = boundary; last.boundary_role = sv::BoundaryRole::consumer;
        const sv::CheckpointTarget cp[]{{140, 1}, {301, 2}, {700, 0}, {900, 1}};
        // A pipeline prefill never scalar-decodes its last token (the session
        // runs it as a DECODE); compare against the same full-model request.
        const sv::PrefillRequest request{37, 863, false, cp};
        const auto whole = sv::plan_prefill(full, request), head = sv::plan_prefill(first, request),
                   tail = sv::plan_prefill(last, request);
        check(sv::validate(whole).empty() && sv::validate(head).empty() && sv::validate(tail).empty());
        check(chunks(whole) == chunks(head) && chunks(whole) == chunks(tail) && chunks(whole).size() == 3);
        for (std::uint32_t layer = 0; layer < 40; ++layer) {
          const auto& stage = layer < boundary ? head : tail;
          const auto& other = layer < boundary ? tail : head;
          check(layer_trace(whole, layer) == layer_trace(stage, layer) && !layer_trace(whole, layer).empty());
          check(layer_trace(other, layer).empty());
          ++compared;
        }
        std::size_t exports = 0, imports = 0;
        for (const auto& s : head.steps) exports += s.kind == sv::StepKind::boundary_export;
        for (const auto& s : tail.steps) imports += s.kind == sv::StepKind::boundary_import;
        check(exports == 3 && imports == 3);
      }
  check(compared == 2 * 2 * 2 * 40);
  // The plan refuses stages that would lose an Engram layer or leave the model.
  sv::PrefillConfig c; c.world = 4; c.colsplit = true;
  auto bad = c; bad.layer_end = 14; bad.boundary_role = sv::BoundaryRole::producer;
  must_reject([&] { static_cast<void>(sv::plan_prefill(bad, {0, 3, false, {}})); });
  bad = c; bad.layer_begin = 14; bad.boundary_role = sv::BoundaryRole::consumer;
  must_reject([&] { static_cast<void>(sv::plan_prefill(bad, {0, 3, false, {}})); });
  bad = c; bad.world = 3; bad.experts = 384; bad.layer_end = 20; bad.boundary_role = sv::BoundaryRole::producer;
  must_reject([&] { static_cast<void>(sv::plan_prefill(bad, {0, 3, false, {}})); });
}

template<class F> void rejects(F f) {
  bool caught=false; try { f(); } catch(const std::exception&) { caught=true; } check(caught);
}
struct Collective final : sv::CollectivePort {
  std::uint32_t rank() const override { return 0; }
  std::uint32_t world() const override { return 2; }
  void all_reduce_fp32(void*,std::size_t) override {}
  void all_reduce_bf16(void*,std::size_t) override {}
  void all_gather(void*,std::size_t) override {}
  void abort() noexcept override { aborted=true; }
  bool aborted=false;
};
struct Store final : sv::ExpertStorePort {
  void prefetch(std::uint32_t,std::span<const std::uint32_t>) override {}
  const void* acquire(std::uint32_t,std::uint32_t) override { return this; }
  const void* try_acquire(std::uint32_t,std::uint32_t) override { return this; }
  Arrival acquire_any(std::uint32_t,std::span<const std::uint32_t>) override { return {0,this}; }
  void speculate(std::uint32_t l,std::span<const std::uint32_t>) override { check(l<20); }
  void acquire_set(std::uint32_t,std::span<const std::uint32_t>,std::size_t,std::span<const void*>) override { check(false); }
  void release_set(std::uint32_t) override {}
  std::size_t max_sets() const override { return 2; }
  void release_layer(std::uint32_t) override {}
};
struct Checkpoints final : sv::CheckpointPort {
  std::map<std::uint64_t,std::array<bool,40>> captures;
  std::uint32_t begin;
  explicit Checkpoints(std::uint32_t b):begin(b) {}
  void open(std::uint64_t p,std::uint8_t) override { check(captures.emplace(p,std::array<bool,40>{}).second); }
  void capture(std::uint64_t p,std::uint32_t l) override { check(l>=begin && l<begin+20); captures.at(p)[l]=true; }
  void close(std::uint64_t p) override { for(auto l=begin;l<begin+20;++l) check(captures.at(p)[l]); captures.erase(p); }
  void discard() noexcept override {}
};
// Bounded arrays stand in for the stage adapter, with byte-exact native rows.
struct Model final : sv::ModelPort {
  std::uint64_t pos=1;
  sv::RowInterval chunk{};
  bool consumer,prepared=false,imported=false;
  std::uint32_t combined=40, prepares=0;
  std::vector<std::byte> hc=std::vector<std::byte>(129*40960), pre=std::vector<std::byte>(129*16);
  explicit Model(bool c):consumer(c) {}
  void engram_prefetch(std::uint64_t,std::span<const std::int64_t>) override { check(!consumer); }
  void begin_chunk(sv::RowInterval r) override { check(!consumer); chunk=r; combined=40; }
  void begin_boundary_chunk(sv::RowInterval r) override {
    check(consumer);chunk=r;prepared=true;imported=false;++prepares;
    std::fill(hc.begin(),hc.end(),std::byte{});
  }
  void read_boundary_rows(sv::RowInterval r,std::span<std::byte> h,std::span<std::byte> p) override {
    check(!consumer && combined==19 && r.begin>=chunk.begin && r.end<=chunk.end);
    check(h.size()==r.size()*40960 && p.size()==r.size()*16);
    std::memcpy(h.data(),hc.data()+(r.begin-chunk.begin)*40960,h.size());
    std::memcpy(p.data(),pre.data()+(r.begin-chunk.begin)*16,p.size());
  }
  void write_boundary_rows(sv::RowInterval r,std::span<const std::byte> h,std::span<const std::byte> p) override {
    check(consumer && prepared && r.begin>=chunk.begin && r.end<=chunk.end);
    check(h.size()==r.size()*40960 && p.size()==r.size()*16);
    std::memcpy(hc.data()+(r.begin-chunk.begin)*40960,h.data(),h.size());
    std::memcpy(pre.data()+(r.begin-chunk.begin)*16,p.data(),p.size());imported=true;
  }
  void embed(sv::RowInterval,std::span<const std::int64_t>,sv::CollectivePort&) override { check(!consumer); }
  void engram(std::uint32_t,sv::RowInterval,sv::CollectivePort&) override { check(!consumer); }
  void attention(std::uint32_t l,const sv::AttentionSpan& r,sv::CollectivePort&) override {
    check(l>=(consumer?20U:0U) && l<(consumer?40U:20U));
    if(consumer) {
      check(prepared && imported);
      for(auto row=r.begin;row<r.end;++row) {
        check(hc[(row-chunk.begin)*40960]==std::byte{0x53});
        check(pre[(row-chunk.begin)*16]==std::byte{0x29});
      }
    }
  }
  void route(std::uint32_t,std::span<const sv::RowInterval>,std::span<std::uint32_t> c) override { std::fill(c.begin(),c.end(),0); }
  void expert(std::uint32_t,std::uint32_t,const void*) override { check(false); }
  void launch(std::uint32_t) override {}
  bool predict(std::uint32_t l,std::span<const sv::RowInterval>,std::span<std::uint32_t>) override { check(l<19); return true; }
  void combine(std::uint32_t l,std::span<const sv::RowInterval>,sv::CollectivePort&) override {
    combined=l;
    if(!consumer && l==19) { std::fill(hc.begin(),hc.end(),std::byte{0x53});std::fill(pre.begin(),pre.end(),std::byte{0x29}); }
  }
  void synchronize() override {}
  std::uint64_t position() const override { return pos; }
  void set_position(std::uint64_t p) override { pos=p; }
  sv::LogitsView decode(std::int64_t,sv::CollectivePort&) override { throw std::runtime_error("no scalar decode"); }
  void route_span(std::uint32_t,sv::RowInterval,std::span<std::uint32_t>,std::span<std::int32_t>) override { check(false); }
  void begin_verify(std::uint64_t,std::size_t) override { check(false); }
  void rollback_verify(std::size_t) override { check(false); }
  void fence(std::uint32_t) override { check(false); }
  void wait_fence(std::uint32_t) override { check(false); }
  sv::SpanHead span_head(sv::RowInterval,std::size_t,sv::CollectivePort&) override { throw std::runtime_error("no span head"); }
};
void execution() {
  // The original generic full-model API still permits smaller CPU models.
  sv::PrefillConfig toy;toy.layers=2;toy.first_decoder_layer=1;toy.engram_layers={1};
  check(sv::validate(sv::plan_prefill(toy,{0,3,true,{}})).empty());
  sv::PrefillConfig first;
  first.layer_end=20;first.boundary_role=sv::BoundaryRole::producer;
  first.super_chunk_rows=129;first.sub_chunk_rows=64;
  auto last=first;last.layer_begin=20;last.layer_end=40;last.boundary_role=sv::BoundaryRole::consumer;
  Model producer(false),consumer(true);Store store;Collective collective;
  Checkpoints pc(0),cc(20);
  sv::PrefillDriver pd(first,producer,store,collective,pc,258,4),cd(last,consumer,store,collective,cc,258,4);
  pd.set_validate(true);cd.set_validate(true);pd.set_lookahead(true);
  const sv::CheckpointTarget targets[]{{127,2},{128,1}};
  std::vector<std::int64_t> tokens(257,7);
  rejects([&]{pd.run({1,257,false,targets},std::span<const std::int64_t>(tokens).first(256));});
  rejects([&]{pd.run({1,257,false,targets},tokens);}); // missing export callback
  rejects([&]{cd.run_consumer(1,257,targets);}); // missing import callback
  rejects([&]{cd.run({1,257,false,targets},tokens);});
  rejects([&]{pd.run_consumer(1,257,targets);});
  std::vector<std::byte> hidden(129*40960),pre(129*16);
  std::size_t exported=0,imports=0;
  cd.set_boundary_import([&](sv::RowInterval rows,sv::ModelPort& m){
    check(consumer.prepared);
    m.write_boundary_rows(rows,std::span<const std::byte>(hidden).first(rows.size()*40960),
                          std::span<const std::byte>(pre).first(rows.size()*16));++imports;
  });
  pd.set_boundary_export([&](sv::RowInterval rows,sv::ModelPort& m){
    m.read_boundary_rows(rows,std::span<std::byte>(hidden).first(rows.size()*40960),
                         std::span<std::byte>(pre).first(rows.size()*16));
    std::vector<sv::CheckpointTarget> local;
    for(const auto& cp:targets) if(cp.position>rows.begin && cp.position<=rows.end) local.push_back(cp);
    check(cd.run_consumer(rows.begin,rows.size(),local).position==rows.end);++exported;
  });
  check(pd.run({1,257,false,targets},tokens).position==258);
  check(consumer.position()==258 && imports==2 && exported==2 && consumer.prepares==2 && !collective.aborted);
  auto malformed=sv::plan_prefill(first,{258,1,false,{}});
  malformed.steps.erase(std::remove_if(malformed.steps.begin(),malformed.steps.end(),[](const auto& s){return s.kind==sv::StepKind::boundary_export;}),malformed.steps.end());
  check(!sv::validate(malformed).empty());
  rejects([&]{static_cast<void>(sv::plan_prefill(last,{1,3,true,{}}));});
  Model failing(true);Collective failed_collective;Checkpoints failed_cp(20);
  sv::PrefillDriver failed(last,failing,store,failed_collective,failed_cp,258,4);
  failed.set_boundary_import([](sv::RowInterval,sv::ModelPort&){throw std::runtime_error("import failed");});
  rejects([&]{failed.run_consumer(1,1,{});});
  check(failed_collective.aborted && !failed.binding_ready() && failing.position()==1);
}
namespace st = mirage::experiments::deepseek_v4_state;
struct Layout final : st::SessionPort {
  std::uint64_t pos=130;
  std::vector<std::unique_ptr<std::byte[]>> storage;
  std::vector<st::StateView> views;
  void add(std::string id,std::size_t rows,std::size_t width) {
    storage.push_back(std::make_unique<std::byte[]>(rows*width));
    views.push_back({std::move(id),storage.back().get(),rows*width,rows});
  }
  explicit Layout(sv::StageSpec stage) {
    if(stage.stage==0) add("state.engram.token_cache",258,8);
    for(auto l=stage.layer_begin;l<stage.layer_end;++l) {
      const auto p="state.layer."+std::to_string(l)+".";
      add(p+"window_kv",128,1024);
      if(l==2||l==8||l==14||l==20) {
        add(p+"compressed_kv",l==20?258:129,1024);add(p+"index_k",l==20?258:129,256);
        if(l!=20) {add(p+"compressor_kv_tail",2,2048);add(p+"compressor_score_tail",2,2048);}
      }
      if(l==2||l==8||l==14||l==20||l==24||l==28||l==32||l==36) add(p+"index_topk",1,2048);
      if(l==20) add(p+"candidates",1,2049*4);
    }
  }
  bool poisoned() const override { return false; }
  void reset() override { pos=0; }
  std::vector<st::StateView> states() const override { return views; }
  std::uint64_t position() const override { return pos; }
  std::uint64_t max_positions() const override { return 258; }
  void set_position(std::uint64_t p) override { pos=p; }
};
void binding_and_checkpoints() {
  for(auto stage: {sv::StageSpec{0,0,0,20},sv::StageSpec{1,0,20,40}}) {
    std::array<std::unique_ptr<Layout>,4> banks;
    std::array<sv::PrefillStateBinding,4> bindings;
    for(std::size_t bank=0;bank<4;++bank) {
      banks[bank]=std::make_unique<Layout>(stage);
      bindings[bank]=sv::make_prefill_state_binding(banks[bank]->views,258,stage);
      const auto& b=bindings[bank];
      check(bool(b.token_cache)==(stage.stage==0));
      for(std::uint32_t l=0;l<40;++l) check(bool(b.layers[l].window)==(l>=stage.layer_begin && l<stage.layer_end));
      *static_cast<std::byte*>(b.layers[stage.layer_begin].window)=static_cast<std::byte>(bank+1);
      if(stage.stage==1) check(b.layers[20].kv_cache && b.layers[39].kv_cache==b.layers[20].kv_cache && !b.layers[14].kv_cache);
    }
    auto active=bindings[0];
    for(std::size_t bank=0;bank<4;++bank) {
      active=bindings[bank]; // publication changes pointers, no history copy
      check(*static_cast<std::byte*>(active.layers[stage.layer_begin].window)==static_cast<std::byte>(bank+1));
    }
    auto& session=*banks[0];
    for(const auto& id : {stage.stage==1?"state.layer.20.compressed_kv":"state.layer.14.compressed_kv",
                          stage.stage==1?"state.layer.20.candidates":"state.engram.token_cache",
                          stage.stage==1?"state.layer.20.index_k":"state.layer.14.index_k",
                          stage.stage==1?"state.layer.20.index_topk":"state.layer.14.index_topk"}) {
      auto bad=session.views;
      std::erase_if(bad,[&](const auto& v){return v.id==id;});
      rejects([&]{sv::make_prefill_state_binding(bad,258,stage);});
    }
    if(stage.stage==1) {
      Layout foreign({0,0,0,20});auto bad=session.views;
      for(const auto& v:foreign.views) if(v.id=="state.layer.14.compressed_kv") bad.push_back(v);
      rejects([&]{sv::make_prefill_state_binding(bad,258,stage);});
      bad=session.views;bad.push_back(foreign.views.front());
      rejects([&]{sv::make_prefill_state_binding(bad,258,stage);});
    }
    std::size_t copies=0;
    st::DeviceOps ops{
      [](std::size_t n)->void* {return new std::byte[n]();},[](void* p){delete[] static_cast<std::byte*>(p);},
      [&](void* to,const void* from,std::size_t n){++copies;std::memcpy(to,from,n);},
      [](void* p,std::size_t n){std::memset(p,0,n);}, []{}};
    st::Config cfg;cfg.side_slots=0;cfg.aux_positions=0;cfg.checkpoints=4;cfg.interval=0;
    cfg.layout=mirage::experiments::deepseek_v41_state::layout_v41;
    st::SessionStates states(session,ops,cfg);
    std::vector<std::uint32_t> present;
    for(auto l=stage.layer_begin;l<stage.layer_end;++l) present.push_back(l);
    sv::SessionCheckpoints cp(states,40,present);
    auto wrong=present;wrong.pop_back();rejects([&]{sv::SessionCheckpoints bad(states,40,wrong);});
    for(const auto pos:{127U,128U}) {
      cp.open(pos,1);
      for(auto l=stage.layer_begin;l+1<stage.layer_end;++l) cp.capture(pos,l);
      rejects([&]{cp.close(pos);});
      check(states.checkpoint_buffer(0,pos)==nullptr);
      cp.capture(pos,stage.layer_end-1);cp.close(pos);
      check(states.checkpoint_buffer(0,pos)!=nullptr);
      const auto ranges=states.checkpoint_ranges(pos);
      check(ranges.size()==(stage.stage==0 && pos%2 ? 26 : 20));
    }
    check(copies>0 && states.checkpoints(0)==std::vector<std::uint64_t>({127,128}));
    cp.open(129,0);cp.capture(129,stage.layer_begin);cp.discard();
    rejects([&]{cp.close(129);});check(states.open_checkpoints()==0);
  }
}
int main() { try { trace(); composition(); execution(); binding_and_checkpoints(); std::puts("pipeline prefill PASS"); }
catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; } }

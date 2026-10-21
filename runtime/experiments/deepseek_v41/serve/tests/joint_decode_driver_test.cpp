#include "joint_decode_driver.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>
namespace sv = mirage::experiments::deepseek_v41::serve;
namespace {
void check(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
struct Collective final:sv::CollectivePort {
  bool aborted{};
  std::uint32_t owner{};std::size_t reductions{},gathers{},aborts{};
  std::vector<std::vector<float>> partials;
  std::vector<std::string>* events{};
  std::uint32_t size{2};
  explicit Collective(std::uint32_t r=0,std::vector<std::string>* e=nullptr,std::uint32_t n=2):owner(r),events(e),size(n){}
  std::uint32_t rank() const override {return owner;}
  std::uint32_t world() const override {return size;}
  void all_reduce_fp32(void* data,std::size_t count) override {
    auto* p=static_cast<float*>(data);partials.emplace_back(p,p+count);++reductions;
    for(std::size_t i=0;i<count;++i) p[i]+=1; // explicit peer contribution
  }
  void all_reduce_bf16(void*,std::size_t) override {}
  void all_gather(void*,std::size_t) override {++gathers;}
  void abort() noexcept override {aborted=true;++aborts;if(events)events->push_back("abort");}
};
struct Model final:sv::JointModelPort {
 public:
  void begin_boundary_chunk(sv::RowInterval) override {
    throw std::runtime_error("boundary chunks unsupported");
  }
  void read_boundary_rows(sv::RowInterval, std::span<std::byte>, std::span<std::byte>) override {
    throw std::runtime_error("boundary export unsupported");
  }
  void write_boundary_rows(sv::RowInterval, std::span<const std::byte>, std::span<const std::byte>) override {
    throw std::runtime_error("boundary import unsupported");
  }
  std::vector<std::string> events;
  std::array<std::array<int,2>,8> staged{};
  std::array<int,2> mutable_sequence{};
  std::array<float,16> logits{};
  std::array<std::uint64_t,8> history{11,23,37,41,53,67,79,83};
  std::array<std::uint64_t,8> values{};
  std::array<bool,40> owned_layers{};
  std::array<std::size_t,40> experts{},launches{},combines{},fences{},waits{},shared{};
  std::array<float,8> partial{};
  std::array<std::int32_t,48> routes{};
  std::uint32_t owner{};
  std::size_t width{}, attentions{}, routers{}, heads{};
  int fail_row{-1},fail_combine_layer{-1}; bool completed{}, sync_fails{}, bad_head{},observe_ffn{};
  explicit Model(std::uint32_t rank=0):owner(rank){owned_layers.fill(true);}
  void joint_prepare(std::span<const sv::JointModelRow> rows) override {
    width=rows.size(); completed=false;
    experts.fill(0);launches.fill(0);combines.fill(0);fences.fill(0);waits.fill(0);shared.fill(0);
    for(std::size_t i=0;i<width;++i) {
      mutable_sequence={static_cast<int>(history[rows[i].slot]),static_cast<int>(history[rows[i].slot]+1000)};
      events.push_back("submit"+std::to_string(i));
      for(int t=0;t<2;++t) {staged[i][t]=mutable_sequence[t]; events.push_back("fill"+std::to_string(t));}
      events.push_back("release");
    }
  }
  void joint_engram(std::uint32_t l,sv::RowInterval r,sv::CollectivePort&) override {
    check(r.begin==0 && r.size()==width,"Engram width differs");
    for(std::size_t i=0;i<width;++i) values[i]+=staged[i][l==1?0:1];
  }
  void joint_attention(std::uint32_t l,std::size_t i,const sv::JointModelRow& row,sv::CollectivePort&) override {
    check(l==attentions/width && i==attentions%width,"attention not layer-major wire order");
    if(static_cast<int>(i)==fail_row) throw std::runtime_error("injected row failure");
    ++attentions; values[i]+=row.position+history[row.slot];
    events.push_back("attention");
  }
  void begin_chunk(sv::RowInterval r) override {check(r.begin==0&&r.size()==width,"compact chunk differs");}
  void embed(sv::RowInterval r,std::span<const std::int64_t> t,sv::CollectivePort&) override {
    check(r.size()==width&&t.size()==width,"joint embedding width differs");
    for(std::size_t i=0;i<width;++i) values[i]=t[i];
  }
  void route_span(std::uint32_t l,sv::RowInterval r,std::span<std::uint32_t> counts,std::span<std::int32_t> ids) override {
    check(l==routers++ && r.begin==0 && r.size()==width,"real router width differs");
    std::fill(counts.begin(),counts.end(),0);
    partial.fill(0);
    const auto first=(owned_layers[l]?owner:1-owner)*192;
    for(std::size_t i=0;i<width;++i) for(int k=0;k<6;++k) {
      const int local=k==0?3:static_cast<int>(6*i+k+4);
      ids[i*6+k]=static_cast<int>(first)+local;routes[i*6+k]=ids[i*6+k];
      if(owned_layers[l]) ++counts[local];
    }
    events.push_back("route");
  }
  void expert(std::uint32_t l,std::uint32_t id,const void* p) override {
    check(p!=nullptr&&owned_layers[l],"required Expert omitted or foreign work");++experts[l];
    for(std::size_t i=0;i<width;++i) for(int k=0;k<6;++k)
      if(routes[i*6+k]==static_cast<std::int32_t>(id)) partial[i]+=1;
    events.push_back("expert"+std::to_string(id));
  }
  void launch(std::uint32_t l) override {++launches[l];events.push_back("launch");}
  void combine(std::uint32_t l, std::span<const sv::RowInterval> r,sv::CollectivePort& p) override {
    check(r.size()==1&&r[0].size()==width,"combine width differs"); events.push_back("combine");
    if(static_cast<int>(l)==fail_combine_layer) throw std::runtime_error("injected empty-layer combine failure");
    ++combines[l];++shared[l];
    p.all_reduce_fp32(partial.data(),width);
    if(observe_ffn) for(std::size_t i=0;i<width;++i) values[i]+=static_cast<std::uint64_t>(partial[i])+l+1;
  }
  void fence(std::uint32_t l) override {++fences[l];events.push_back("fence"+std::to_string(l));}
  void wait_fence(std::uint32_t l) override {check(fences[l]==1,"wait before layer fence");++waits[l];events.push_back("wait"+std::to_string(l));}
  void synchronize() override {if(sync_fails){events.push_back("sync_failed");throw std::runtime_error("device unquiesced");} completed=true;events.push_back("sync");}
  sv::SpanHead span_head(sv::RowInterval r,std::size_t n,sv::CollectivePort& p) override {
    check(r.size()==width&&n==width,"head width differs"); ++heads;
    for(std::size_t i=0;i<width;++i) logits[i*2]=static_cast<float>(values[i]);
    p.all_gather(logits.data(),width*2*sizeof(float));
    return {{logits.data(),width*2},bad_head?width-1:width,2*sizeof(float)};
  }
  void engram_prefetch(std::uint64_t,std::span<const std::int64_t>) override {throw std::runtime_error("scalar prefetch");}
  void engram(std::uint32_t,sv::RowInterval,sv::CollectivePort&) override {throw std::runtime_error("scalar Engram");}
  void attention(std::uint32_t,const sv::AttentionSpan&,sv::CollectivePort&) override {throw std::runtime_error("scalar attention");}
  void route(std::uint32_t,std::span<const sv::RowInterval>,std::span<std::uint32_t>) override {throw std::runtime_error("scalar route");}
  bool predict(std::uint32_t,std::span<const sv::RowInterval>,std::span<std::uint32_t>) override {throw std::runtime_error("lookahead");}
  std::uint64_t position() const override {return 0;}
  void set_position(std::uint64_t) override {throw std::runtime_error("driver finalized one bank");}
  sv::LogitsView decode(std::int64_t,sv::CollectivePort&) override {throw std::runtime_error("scalar decode");}
  void begin_verify(std::uint64_t,std::size_t) override {throw std::runtime_error("verify");}
  void rollback_verify(std::size_t) override {throw std::runtime_error("rollback");}
};
struct Store final:sv::ExpertStorePort {
  Model& model; std::set<std::uint32_t> live; std::size_t sets{},high{},empty_acquires{};
  std::vector<std::uint32_t> acquired,released;
  std::vector<std::vector<std::uint32_t>> unions;
  explicit Store(Model& m):model(m){}
  void acquire_set(std::uint32_t l,std::span<const std::uint32_t> ids,std::size_t required,std::span<const void*> p) override {
    if(ids.empty()){++empty_acquires;throw std::runtime_error("Demand Set size exceeds its bounded request storage");}
    check(required==ids.size()&&ids.size()==model.width*5+1,"incomplete owned Expert union");
    check(model.owned_layers[l]&&std::is_sorted(ids.begin(),ids.end())&&ids.front()==model.owner*192+3,
          "owned Expert order or owner differs");
    check(std::set<std::uint32_t>(ids.begin(),ids.end()).size()==ids.size(),"duplicate acquisition");
    check(live.insert(l).second,"duplicate layer"); ++sets;high=std::max(high,live.size());check(high<=max_sets(),"lease bound");
    std::fill(p.begin(),p.end(),this); model.events.push_back("acquire"+std::to_string(l));
    acquired.push_back(l);unions.emplace_back(ids.begin(),ids.end());
  }
  void release_set(std::uint32_t l) override {
    check(model.completed||model.waits[l]>0,"release before fence");
    check(live.erase(l)==1,"release missing lease");model.events.push_back("release"+std::to_string(l));
    released.push_back(l);
  }
  std::size_t max_sets() const override {return 2;}
  void prefetch(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("prefetch");}
  const void* acquire(std::uint32_t,std::uint32_t) override {throw std::runtime_error("scalar acquire");}
  const void* try_acquire(std::uint32_t,std::uint32_t) override {throw std::runtime_error("resident-only");}
  Arrival acquire_any(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("arrival");}
  void speculate(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("speculation");}
  void release_layer(std::uint32_t) override {throw std::runtime_error("wrong lease API");}
};
const std::array<sv::JointModelRow,3> rows{{{2,1,127,7},{0,1,2048,13},{1,1,127,19}}};
void independent_histories_share_ffn_and_head() {
  sv::PrefillConfig c; Model m;Store s(m);Collective p;sv::JointDecodeDriver d(c,m,s,p);
  auto result=d.run(rows);check(result.usable_rows==3&&m.attentions==120&&m.routers==40&&m.heads==1,"40 layers and shared head");
  check(s.sets==40&&s.live.empty()&&m.completed,"lease completion");
  for(std::size_t i=0;i<rows.size();++i) check(m.values[i]==static_cast<std::uint64_t>(rows[i].token)+40*(rows[i].position+m.history[rows[i].slot])+2*m.history[rows[i].slot]+1000,"independent history output");
}
void both_engram_tables_survive_next_history() {
  sv::PrefillConfig c; Model m;Store s(m);Collective p;sv::JointDecodeDriver d(c,m,s,p);d.run(rows);
  check(m.staged[0][1]==1037&&m.staged[1][1]==1011&&m.staged[2][1]==1023,"mutable Engram sequence overwritten");
  check(m.events[0]=="submit0"&&m.events[1]=="fill0"&&m.events[2]=="fill1"&&m.events[3]=="release"&&m.events[4]=="submit1","both table fills precede next submit");
}
struct FinalState {
  bool& busy;std::size_t current{3};std::array<std::uint64_t,4> saved{2048,127,127,9};std::uint64_t position{9};
  std::size_t active() const {return current;}
  void select(std::size_t s) {check(!busy,"bind while external busy"); saved[current]=position;current=s;position=saved[s];}
  void set_position(std::uint64_t p) {position=p;}
};
void no_bind_before_external_completion() {
  bool busy=true,failed=false;FinalState s{busy};bool caught=false;
  try {sv::finalize_joint_positions(busy,failed,false,s,s,rows);}catch(...) {caught=true;}
  check(caught&&s.current==3&&s.saved[0]==2048,"unfinished work finalized");
  busy=true;failed=false;sv::finalize_joint_positions(busy,failed,true,s,s,rows);
  check(!busy&&!failed&&s.current==3&&s.saved==std::array<std::uint64_t,4>{2049,128,128,9},"positions or pre-active lost");
}
template<class F> void rejects(F&& f) {bool caught=false;try{f();}catch(...){caught=true;}check(caught,"expected rejection");}
void widths_permutations_and_scratch_reuse() {
  sv::PrefillConfig c;Model m;Store s(m);Collective p;sv::JointDecodeDriver d(c,m,s,p);
  std::array<sv::JointModelRow,8> input{};
  for(std::size_t w:{1U,2U,3U,4U,8U}) for(bool reverse:{false,true}) {
    for(std::size_t i=0;i<w;++i) input[i]={reverse?w-i-1:i,1,i%2?2048ULL:127ULL,static_cast<std::int64_t>(i+1)};
    m.attentions=m.routers=0;
    const auto result=d.run({input.data(),w});check(result.logits.data==m.logits.data(),"head scratch changed");
    for(std::size_t i=0;i<w;++i) check(m.values[i]==static_cast<std::uint64_t>(input[i].token)+40*(input[i].position+m.history[input[i].slot])+2*m.history[input[i].slot]+1000,"compact permutation contaminated history");
  }
  check(d.stats().calls==10 && d.stats().head_calls==10 && d.stats().router_calls==400,"actual kernel boundary accounting");
}
std::array<sv::JointModelRow,8> distinct_rows() {
  std::array<sv::JointModelRow,8> input{};
  for(std::size_t i=0;i<input.size();++i) input[i]={i,1,i%2?2048ULL:127ULL,static_cast<std::int64_t>(7*i+1)};
  return input;
}
void check_owner_round(sv::JointDecodeDriver& d,Model& m,Store& s,Collective& p,
                      std::span<const sv::JointModelRow> input) {
  const auto before=d.stats();m.attentions=m.routers=0;
  const auto result=d.run(input);
  const auto owned=static_cast<std::size_t>(std::count(m.owned_layers.begin(),m.owned_layers.end(),true));
  const auto required=owned*(input.size()*5+1);
  check(d.healthy()&&!p.aborted&&s.empty_acquires==0&&s.live.empty()&&m.completed,"empty owner acquired or poisoned");
  check(m.attentions==40*input.size()&&m.routers==40&&p.reductions==40*m.heads&&p.gathers==m.heads,
        "empty owner skipped attention/router/collective/head");
  check(d.stats().calls==before.calls+1&&d.stats().rows==before.rows+input.size()&&
        d.stats().router_calls==before.router_calls+40&&d.stats().router_rows==before.router_rows+40*input.size()&&
        d.stats().attention_calls==before.attention_calls+40*input.size()&&d.stats().head_calls==before.head_calls+1&&
        d.stats().head_rows==before.head_rows+input.size()&&d.stats().failures==0&&
        d.stats().expert_calls==before.expert_calls+required&&d.stats().required_experts==before.required_experts+required&&
        d.stats().widths[input.size()]==before.widths[input.size()]+1,"empty owner statistics differ");
  std::vector<std::uint32_t> expected_layers;
  for(std::uint32_t l=0;l<40;++l) {
    if(m.owned_layers[l]) expected_layers.push_back(l);
    check(m.combines[l]==1&&m.shared[l]==1&&m.fences[l]==1,"empty layer skipped shared/combine/fence");
    check(m.experts[l]==(m.owned_layers[l]?input.size()*5+1:0)&&
          m.launches[l]==(m.owned_layers[l]?1:0)&&m.waits[l]==(m.owned_layers[l]?1:0),
          "empty layer launched Experts or registered a fence wait");
    const auto& partial=p.partials[p.partials.size()-40+l];
    check(partial.size()==input.size(),"collective partial width differs");
    for(const auto value:partial)
      check(std::bit_cast<std::uint32_t>(value)==std::bit_cast<std::uint32_t>(m.owned_layers[l]?6.0F:0.0F),
            "empty owner did not contribute raw +0");
  }
  check(s.acquired.size()>=owned&&s.released.size()>=owned&&s.high<=s.max_sets(),"owned lease count differs");
  check(std::equal(expected_layers.begin(),expected_layers.end(),s.acquired.end()-owned)&&
        std::equal(expected_layers.begin(),expected_layers.end(),s.released.end()-owned),
        "nonempty lease order changed or empty lease registered");
  constexpr std::array<std::uint32_t,41> local_ids{3,5,6,7,8,9,11,12,13,14,15,17,18,19,20,21,
      23,24,25,26,27,29,30,31,32,33,35,36,37,38,39,41,42,43,44,45,47,48,49,50,51};
  std::vector<std::uint32_t> expected_ids(local_ids.begin(),local_ids.begin()+input.size()*5+1);
  for(auto& id:expected_ids) id+=p.rank()*192;
  for(auto it=s.unions.end()-owned;it!=s.unions.end();++it)
    check(*it==expected_ids,"ascending deduplicated owned union contaminated by empty layer");
  check(result.usable_rows==input.size()&&result.logits.count==input.size()*2,"empty owner lost full head rows");
  for(std::size_t i=0;i<input.size()*2;++i) check(std::isfinite(m.logits[i]),"nonfinite full logits");
  for(std::size_t i=0;i<input.size();++i) {
    const auto expected=static_cast<std::uint64_t>(input[i].token)+40*(input[i].position+m.history[input[i].slot])+
                        2*m.history[input[i].slot]+1000+820+40+6*owned;
    check(m.values[i]==expected&&std::bit_cast<std::uint32_t>(m.logits[i*2])==
          std::bit_cast<std::uint32_t>(static_cast<float>(expected))&&std::bit_cast<std::uint32_t>(m.logits[i*2+1])==0,
          "empty owner lost shared/peer contribution or independent history logits");
  }
}
void peer_only_routes_preserve_all_layers_on_both_owners() {
  const auto input=distinct_rows();
  for(std::uint32_t owner:{0U,1U}) for(std::size_t width:{1U,2U,3U,4U,8U}) {
    sv::PrefillConfig c;Model m(owner);m.owned_layers.fill(false);m.observe_ffn=true;
    Store s(m);Collective p(owner);sv::JointDecodeDriver d(c,m,s,p);
    check_owner_round(d,m,s,p,{input.data(),width});
    check(s.sets==0&&s.high==0&&s.unions.empty(),"peer-only routes allocated an owned lease");
  }
}
void empty_layers_preserve_pending_bound_and_driver_reuse() {
  const auto input=distinct_rows();
  for(std::uint32_t owner:{0U,1U}) for(std::size_t width:{1U,2U,3U,4U,8U}) {
    sv::PrefillConfig c;Model m(owner);m.observe_ffn=true;
    for(std::size_t l=0;l<40;++l) m.owned_layers[l]=l%3!=2;
    Store s(m);Collective p(owner);sv::JointDecodeDriver d(c,m,s,p);
    check_owner_round(d,m,s,p,{input.data(),width});
    const auto fence=std::find(m.events.begin(),m.events.end(),"fence2");
    const auto wait=std::find(m.events.begin(),m.events.end(),"wait0");
    check(fence!=m.events.end()&&wait>fence&&s.high==2,"empty layer displaced a pending lease at the bound");
    // Reuse the same driver, keys, counts, blocks and lease array after empty
    // layers, with a changed ownership pattern and a changed compact width.
    for(std::size_t l=0;l<40;++l) m.owned_layers[l]=l%2==0;
    check_owner_round(d,m,s,p,{input.data(),width==8?std::size_t{1}:std::size_t{8}});
    check(d.stats().calls==2&&m.heads==2,"empty layer left stale driver state on reuse");
  }
}
void empty_layer_failure_quiesces_or_retains_only_real_leases() {
  const auto input=distinct_rows();
  for(std::uint32_t owner:{0U,1U}) for(bool fault:{false,true}) {
    sv::PrefillConfig c;Model m(owner);m.owned_layers[2]=false;m.fail_combine_layer=2;m.sync_fails=fault;
    Store s(m);Collective p(owner,&m.events);sv::JointDecodeDriver d(c,m,s,p);
    bool caught=false;
    try {d.run({input.data(),4});} catch(const std::exception& e) {
      caught=true;check(std::string(e.what())=="injected empty-layer combine failure","failed before the empty-layer collective");
    }
    check(caught&&!d.healthy()&&p.aborted&&p.aborts==1&&d.stats().failures==1,"empty-layer failure escaped fail-stop");
    check(s.empty_acquires==0&&s.acquired==std::vector<std::uint32_t>{0,1}&&
          m.experts[2]==0&&m.launches[2]==0&&m.fences[2]==0&&m.waits[0]==0&&m.waits[1]==0,
          "empty failing layer consumed or evicted a lease");
    check(fault?s.live==std::set<std::uint32_t>{0,1}:s.live.empty(),"unsafe unpin or leaked quiesced empty-layer failure");
    check(fault?s.released.empty():s.released==std::vector<std::uint32_t>{1,0},"cleanup released a fictitious empty lease");
    const auto abort=std::find(m.events.begin(),m.events.end(),"abort");
    const auto sync=std::find(m.events.begin(),m.events.end(),fault?"sync_failed":"sync");
    check(abort!=m.events.end()&&sync>abort,"peer abort did not precede synchronization");
    check(d.stats().attention_calls==12&&d.stats().router_calls==3&&d.stats().router_rows==12&&
          d.stats().expert_calls==42&&d.stats().required_experts==42&&d.stats().head_calls==0&&p.reductions==2,
          "empty failure statistics or collective continuation differ");
    const auto event_count=m.events.size();rejects([&]{d.run({input.data(),4});});
    check(m.events.size()==event_count&&p.aborts==1&&d.stats().calls==1,"failed empty-owner driver was reused");
  }
}
void failures_abort_and_retain_unquiesced_leases() {
  sv::PrefillConfig c;
  {Model m;Store s(m);Collective p;sv::JointDecodeDriver d(c,m,s,p);m.fail_row=1;
   rejects([&]{d.run(rows);});check(m.attentions==1&&p.aborted&&!d.healthy(),"partial row failure escaped");
   rejects([&]{d.run(rows);});}
  for(bool fault:{false,true}) {
    Model m;Store s(m);Collective p;sv::JointDecodeDriver d(c,m,s,p);m.bad_head=true;m.sync_fails=fault;
    rejects([&]{d.run(rows);});check(p.aborted&&d.stats().failures==1,"head failure not fatal");
    check(fault?s.live.size()==2:s.live.empty(),"unsafe unpin or leaked quiesced lease");
  }
}
void last_row_sampling_failure_poisoned() {
  std::array<float,6> logits{1,2,3,4,5,std::numeric_limits<float>::quiet_NaN()};
  sv::SpanHead head{{logits.data(),6},3,8};bool poisoned=false;std::size_t calls=0;
  rejects([&]{static_cast<void>(sv::sample_joint_head(rows,head,[&](std::size_t i,sv::LogitsView view,std::uint64_t position) {
    check(position==rows[i].position+1,"sample used compact position");++calls;
    const auto* values=static_cast<const float*>(view.data);
    if(!std::isfinite(values[1])) throw std::runtime_error("bad last logits");
    return std::int64_t{7};
  },[&]{poisoned=true;}));});
  check(poisoned&&calls==3,"last-row failure published partial result");
}
void canonical_sampling_and_native_flag() {
  for(const char* bad:{"","1","01"," 2","2 ","9","+2","-2","2x"}) rejects([&]{sv::joint_rows_configuration(4,true,false,bad);});
  for(const char* good:{"0","2","3","4"}) check(sv::joint_rows_configuration(4,true,false,good)==static_cast<std::size_t>(good[0]-'0'),"joint flag changed");
  rejects([]{sv::joint_rows_configuration(4,true,false,"8");});rejects([]{sv::joint_rows_configuration(4,false,false,"2");});
  rejects([]{sv::joint_rows_configuration(4,true,true,"2");});
  const auto pack=[](float t,float p){return static_cast<std::int64_t>((static_cast<std::uint64_t>(std::bit_cast<std::uint32_t>(p))<<32)|std::bit_cast<std::uint32_t>(t));};
  const std::array<std::int64_t,3> valid{pack(.7F,.95F),31,-1};
  check(sv::validate_joint_sampling(valid).seed==UINT64_MAX,"seed bits changed");
  for(auto words:std::array<std::array<std::int64_t,3>,6>{{{pack(NAN,1),0,7},{pack(1,0),0,7},{pack(1001,1),0,7},{pack(1,INFINITY),0,7},{pack(1,1),-1,7},{pack(1,1),1LL<<32,7}}})
    rejects([&]{sv::validate_joint_sampling(words);});
}
// Column split: both ranks run every routed Expert's column half, so each
// rank's joint driver routes 384 counts and acquires (and submits, ascending)
// the same union of both halves.
void colsplit_both_ranks_acquire_the_whole_union() {
  struct SplitModel final:sv::JointModelPort {
 public:
  void begin_boundary_chunk(sv::RowInterval) override {
    throw std::runtime_error("boundary chunks unsupported");
  }
  void read_boundary_rows(sv::RowInterval, std::span<std::byte>, std::span<std::byte>) override {
    throw std::runtime_error("boundary export unsupported");
  }
  void write_boundary_rows(sv::RowInterval, std::span<const std::byte>, std::span<const std::byte>) override {
    throw std::runtime_error("boundary import unsupported");
  }
    std::size_t width{}; std::vector<std::size_t> count_sizes; std::vector<std::vector<std::uint32_t>> submitted;
    std::uint32_t first{}; // the rank's first local Expert (EP owners; 0 with the column split)
    std::array<float,16> logits{};
    static std::int32_t route(std::size_t row,int k) {
      constexpr std::array<std::int32_t,6> base{3,191,192,250,383,100};
      return base[static_cast<std::size_t>(k)]+(k==5?static_cast<std::int32_t>(row):0);
    }
    void joint_prepare(std::span<const sv::JointModelRow> rows) override {width=rows.size();}
    void joint_engram(std::uint32_t,sv::RowInterval,sv::CollectivePort&) override {}
    void joint_attention(std::uint32_t,std::size_t,const sv::JointModelRow&,sv::CollectivePort&) override {}
    void begin_chunk(sv::RowInterval) override {}
    void embed(sv::RowInterval,std::span<const std::int64_t>,sv::CollectivePort&) override {}
    void route_span(std::uint32_t,sv::RowInterval r,std::span<std::uint32_t> counts,std::span<std::int32_t> ids) override {
      count_sizes.push_back(counts.size());
      std::fill(counts.begin(),counts.end(),0);
      for(std::size_t i=0;i<r.size();++i) for(int k=0;k<6;++k) {
        ids[i*6+static_cast<std::size_t>(k)]=route(i,k);
        const auto local=static_cast<std::size_t>(route(i,k))-first;
        if(static_cast<std::uint32_t>(route(i,k))>=first && local<counts.size()) ++counts[local];
      }
    }
    void expert(std::uint32_t,std::uint32_t id,const void* p) override {check(p!=nullptr,"block");submitted.back().push_back(id);}
    void launch(std::uint32_t) override {}
    void combine(std::uint32_t,std::span<const sv::RowInterval>,sv::CollectivePort&) override {}
    void fence(std::uint32_t) override {}
    void wait_fence(std::uint32_t) override {}
    void synchronize() override {}
    sv::SpanHead span_head(sv::RowInterval r,std::size_t n,sv::CollectivePort&) override {return {{logits.data(),r.size()*2},n,2*sizeof(float)};}
    void engram_prefetch(std::uint64_t,std::span<const std::int64_t>) override {}
    void engram(std::uint32_t,sv::RowInterval,sv::CollectivePort&) override {}
    void attention(std::uint32_t,const sv::AttentionSpan&,sv::CollectivePort&) override {}
    void route(std::uint32_t,std::span<const sv::RowInterval>,std::span<std::uint32_t>) override {throw std::runtime_error("scalar route");}
    bool predict(std::uint32_t,std::span<const sv::RowInterval>,std::span<std::uint32_t>) override {return false;}
    std::uint64_t position() const override {return 0;}
    void set_position(std::uint64_t) override {}
    sv::LogitsView decode(std::int64_t,sv::CollectivePort&) override {throw std::runtime_error("scalar decode");}
    void begin_verify(std::uint64_t,std::size_t) override {}
    void rollback_verify(std::size_t) override {}
  };
  struct SplitStore final:sv::ExpertStorePort {
    SplitModel& model; std::vector<std::vector<std::uint32_t>> unions;
    explicit SplitStore(SplitModel& m):model(m){}
    void acquire_set(std::uint32_t,std::span<const std::uint32_t> ids,std::size_t required,std::span<const void*> p) override {
      check(required==ids.size(),"colsplit joint keys are all required");
      unions.emplace_back(ids.begin(),ids.end()); model.submitted.emplace_back(); std::fill(p.begin(),p.end(),this);
    }
    void release_set(std::uint32_t) override {}
    std::size_t max_sets() const override {return 2;}
    void prefetch(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("prefetch");}
    const void* acquire(std::uint32_t,std::uint32_t) override {throw std::runtime_error("scalar acquire");}
    const void* try_acquire(std::uint32_t,std::uint32_t) override {throw std::runtime_error("resident-only");}
    Arrival acquire_any(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("arrival");}
    void speculate(std::uint32_t,std::span<const std::uint32_t>) override {throw std::runtime_error("speculation");}
    void release_layer(std::uint32_t) override {throw std::runtime_error("wrong lease API");}
  };
  std::vector<std::vector<std::uint32_t>> per_rank;
  for(std::uint32_t rank:{0U,1U}) {
    sv::PrefillConfig c; c.colsplit=true; SplitModel m; SplitStore s(m); Collective p(rank); sv::JointDecodeDriver d(c,m,s,p);
    const auto result=d.run(rows);
    check(result.usable_rows==rows.size()&&s.unions.size()==40,"colsplit joint layers");
    check(std::all_of(m.count_sizes.begin(),m.count_sizes.end(),[](std::size_t n){return n==384;}),"colsplit joint counts of 384");
    // Rows 0..2: {3, 191, 192, 250, 383} plus 100 + row, ascending and unique.
    const std::vector<std::uint32_t> expected{3,100,101,102,191,192,250,383};
    for(std::size_t l=0;l<40;++l)
      check(s.unions[l]==expected&&m.submitted[l]==expected,"colsplit joint union of both halves, ascending");
    per_rank.push_back(s.unions.front());
  }
  check(per_rank[0]==per_rank[1],"both ranks acquire the same union");
  // TP4 (world 4, the config and the collective agree): colsplit4 ranks each
  // acquire the whole routed union; EP4 owners [96 r, 96 r + 96) only theirs,
  // ascending. A configuration whose world differs from the collective's is
  // refused.
  const std::vector<std::uint32_t> all{3,100,101,102,191,192,250,383};
  for(const bool split:{true,false}) for(std::uint32_t rank=0;rank<4;++rank) {
    sv::PrefillConfig c; c.world=4; c.colsplit=split;
    SplitModel m; m.first=c.first_local_expert(rank); SplitStore s(m); Collective p(rank,nullptr,4);
    sv::JointDecodeDriver d(c,m,s,p);
    const auto result=d.run(rows);
    std::vector<std::uint32_t> expected;
    for(const auto id:all) if(split || id/96==rank) expected.push_back(id);
    check(result.usable_rows==rows.size()&&s.unions.size()==40,"world 4 joint layers");
    check(std::all_of(m.count_sizes.begin(),m.count_sizes.end(),[&](std::size_t n){return n==(split?384U:96U);}),
          "world 4 joint count arrays");
    for(std::size_t l=0;l<40;++l)
      check(s.unions[l]==expected&&m.submitted[l]==expected,"world 4 joint union differs from the rank's routes");
  }
  for(const std::uint32_t config_world:{2U,4U}) {
    sv::PrefillConfig c; c.world=config_world; c.colsplit=true; SplitModel m; SplitStore s(m);
    Collective p(0,nullptr,config_world==2?4U:2U);
    rejects([&]{sv::JointDecodeDriver d(c,m,s,p);});
  }
}
void actual_both_table_copy_helper() {
  struct Service {
    unsigned char history{};std::array<bool,2> pins{};std::size_t submits{},fills{},releases{};
    bool submit_compressed(std::uint64_t,std::span<const std::int64_t> context,std::span<const std::int32_t>,std::string*) {
      check(!pins[0]&&!pins[1],"next submit while table pinned");history=static_cast<unsigned char>(context[0]);pins={true,true};++submits;return true;
    }
    bool fill(std::size_t t,std::uint64_t,std::size_t n,std::byte* weight,std::byte* scale,std::string*) {
      check(n==1&&pins[t],"bad fill");std::memset(weight,history+t,6144);std::memset(scale,history+t+10,192);++fills;return true;
    }
    void release(std::size_t t,std::uint64_t) noexcept {pins[t]=false;++releases;}
  } service;
  std::array<std::byte,2*3*6336+2> bytes{};bytes.front()=bytes.back()=std::byte{0xa5};
  for(std::size_t i=0;i<3;++i) {const std::array<std::int64_t,1> context{static_cast<std::int64_t>(i+1)};
    sv::stage_joint_engram(service,rows[i],i,3,context,7,bytes.data()+1);}
  for(std::size_t t=0;t<2;++t) for(std::size_t i=0;i<3;++i) {
    for(std::size_t j=0;j<6144;++j) check(bytes[1+t*3*6336+i*6144+j]==std::byte(i+1+t),"weight history lost");
    for(std::size_t j=0;j<192;++j) check(bytes[1+t*3*6336+3*6144+i*192+j]==std::byte(i+11+t),"scale history lost");
  }
  check(service.submits==3&&service.fills==6&&service.releases==6&&bytes.front()==std::byte{0xa5}&&bytes.back()==std::byte{0xa5},"table extent/canary failed");
}
}
int main() {
  std::printf("metadata descriptor=%zu driver=%zu head=%zu stats=%zu\n",sizeof(sv::JointModelRow),sizeof(sv::JointDecodeDriver),sizeof(sv::SpanHead),sizeof(sv::JointDecodeStats));
  int failures=0;
  for(const auto& [name,fn]:std::array<std::pair<const char*,std::function<void()>>,12>{{
    {"colsplit_both_ranks_acquire_the_whole_union",colsplit_both_ranks_acquire_the_whole_union},
    {"independent_histories_share_ffn_and_head",independent_histories_share_ffn_and_head},
    {"both_engram_tables_survive_next_history",both_engram_tables_survive_next_history},
    {"no_bind_before_external_completion",no_bind_before_external_completion},
    {"widths_permutations_and_scratch_reuse",widths_permutations_and_scratch_reuse},
    {"peer_only_routes_preserve_all_layers_on_both_owners",peer_only_routes_preserve_all_layers_on_both_owners},
    {"empty_layers_preserve_pending_bound_and_driver_reuse",empty_layers_preserve_pending_bound_and_driver_reuse},
    {"empty_layer_failure_quiesces_or_retains_only_real_leases",empty_layer_failure_quiesces_or_retains_only_real_leases},
    {"failures_abort_and_retain_unquiesced_leases",failures_abort_and_retain_unquiesced_leases},
    {"last_row_sampling_failure_poisoned",last_row_sampling_failure_poisoned},
    {"canonical_sampling_and_native_flag",canonical_sampling_and_native_flag},
    {"actual_both_table_copy_helper",actual_both_table_copy_helper}}}) {
    try {fn();std::printf("PASS %s\n",name);}catch(const std::exception& e){++failures;std::fprintf(stderr,"FAIL %s: %s\n",name,e.what());}
  }
  return failures?1:0;
}

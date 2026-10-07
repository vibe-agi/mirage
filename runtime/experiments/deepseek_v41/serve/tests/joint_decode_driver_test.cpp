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
  std::uint32_t rank() const override {return 0;}
  std::uint32_t world() const override {return 2;}
  void all_reduce_fp32(void*,std::size_t) override {}
  void all_reduce_bf16(void*,std::size_t) override {}
  void all_gather(void*,std::size_t) override {}
  void abort() noexcept override {aborted=true;}
};
struct Model final:sv::JointModelPort {
  std::vector<std::string> events;
  std::array<std::array<int,2>,8> staged{};
  std::array<int,2> mutable_sequence{};
  std::array<float,16> logits{};
  std::array<std::uint64_t,8> history{11,23,37,41,53,67,79,83};
  std::array<std::uint64_t,8> values{};
  std::size_t width{}, attentions{}, routers{}, heads{};
  int fail_row{-1}; bool completed{}, sync_fails{}, bad_head{};
  void joint_prepare(std::span<const sv::JointModelRow> rows) override {
    width=rows.size(); completed=false;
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
    for(std::size_t i=0;i<width;++i) for(int k=0;k<6;++k) {
      int id=k==0?3:static_cast<int>(6*i+k+4); ids[i*6+k]=id; ++counts[id];
    }
    events.push_back("route");
  }
  void expert(std::uint32_t,std::uint32_t id,const void* p) override {check(p!=nullptr,"required Expert omitted");events.push_back("expert"+std::to_string(id));}
  void launch(std::uint32_t) override {events.push_back("launch");}
  void combine(std::uint32_t, std::span<const sv::RowInterval> r,sv::CollectivePort&) override {
    check(r.size()==1&&r[0].size()==width,"combine width differs"); events.push_back("combine");
  }
  void fence(std::uint32_t l) override {events.push_back("fence"+std::to_string(l));}
  void wait_fence(std::uint32_t l) override {events.push_back("wait"+std::to_string(l));}
  void synchronize() override {if(sync_fails) throw std::runtime_error("device unquiesced"); completed=true;events.push_back("sync");}
  sv::SpanHead span_head(sv::RowInterval r,std::size_t n,sv::CollectivePort&) override {
    check(r.size()==width&&n==width,"head width differs"); ++heads;
    for(std::size_t i=0;i<width;++i) logits[i*2]=static_cast<float>(values[i]);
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
  Model& model; std::set<std::uint32_t> live; std::size_t sets{},high{};
  explicit Store(Model& m):model(m){}
  void acquire_set(std::uint32_t l,std::span<const std::uint32_t> ids,std::size_t required,std::span<const void*> p) override {
    check(required==ids.size()&&ids.size()==model.width*5+1,"incomplete owned Expert union");
    check(std::set<std::uint32_t>(ids.begin(),ids.end()).size()==ids.size(),"duplicate acquisition");
    check(live.insert(l).second,"duplicate layer"); ++sets;high=std::max(high,live.size());check(high<=max_sets(),"lease bound");
    std::fill(p.begin(),p.end(),this); model.events.push_back("acquire"+std::to_string(l));
  }
  void release_set(std::uint32_t l) override {
    check(model.completed||std::find(model.events.begin(),model.events.end(),"wait"+std::to_string(l))!=model.events.end(),"release before fence");
    check(live.erase(l)==1,"release missing lease");model.events.push_back("release"+std::to_string(l));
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
  for(const auto& [name,fn]:std::array<std::pair<const char*,std::function<void()>>,8>{{
    {"independent_histories_share_ffn_and_head",independent_histories_share_ffn_and_head},
    {"both_engram_tables_survive_next_history",both_engram_tables_survive_next_history},
    {"no_bind_before_external_completion",no_bind_before_external_completion},
    {"widths_permutations_and_scratch_reuse",widths_permutations_and_scratch_reuse},
    {"failures_abort_and_retain_unquiesced_leases",failures_abort_and_retain_unquiesced_leases},
    {"last_row_sampling_failure_poisoned",last_row_sampling_failure_poisoned},
    {"canonical_sampling_and_native_flag",canonical_sampling_and_native_flag},
    {"actual_both_table_copy_helper",actual_both_table_copy_helper}}}) {
    try {fn();std::printf("PASS %s\n",name);}catch(const std::exception& e){++failures;std::fprintf(stderr,"FAIL %s: %s\n",name,e.what());}
  }
  return failures?1:0;
}

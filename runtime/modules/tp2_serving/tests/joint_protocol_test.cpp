#include "session_replica.hpp"
#include <cassert>
#include <nlohmann/json.hpp>
#include <iostream>
#include <thread>
#include <sstream>
#include <atomic>
#include <unistd.h>

namespace tp = mirage::tp2_serving;
namespace rp = tp::resident_protocol;
namespace ms = mirage::model_service;
namespace {
template<class F> bool rejects(F f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; }
rp::Bank bank(std::size_t n=3) {
  rp::Bank b; b.version=2; b.features=8; b.max_joint_rows=n; b.max_run_tokens=1;
  for(std::size_t i=0;i<n;++i) b.states.push_back({{(1ULL<<63)+i+1,0,100},-1});
  return b;
}
tp::Command joint(const rp::Bank& b, std::span<const std::size_t> slots) {
  tp::Command c{tp::session_joint_run,0,b.states[b.active].snapshot.position,{static_cast<std::int64_t>(slots.size())}};
  for(auto slot:slots) {const auto& st=b.states[slot]; c.values.insert(c.values.end(),{
    static_cast<std::int64_t>(slot),rp::word(st.snapshot.generation),rp::word(st.snapshot.position),
    9,0,-1,0,0,0,0});}
  return c;
}
void codec() {
  auto b=bank(8); const auto h=rp::hello(b); assert(h.size()==37 && h[0]==2 && h[4]==8);
  assert(rp::bound(b)==132);
  const std::array<std::size_t,8> slots{7,6,5,4,3,2,1,0}; const auto c=joint(b,slots);
  const auto wire=rp::encode(b,c); assert(wire.values.size()==132);
  assert(rp::decode(b,wire).values==c.values);
  const auto t=rp::transition(b,c); assert(t.committed==8 && t.post.active==b.active && t.post.sequence==2);
  for(auto& st:t.post.states) assert(st.snapshot.position==1);
  auto overflow=wire; overflow.values.push_back(0); assert(rejects([&]{rp::decode(b,overflow);}));
  rp::Bank one{{{{1,0,100},-1}},0,1,1,0};
  assert(rp::hello(one)==std::vector<std::int64_t>({1,1,1,0,1,1,0,100}));
  const auto scalar=rp::encode(one,{tp::session_run,tp::session_want_greedy,0,{7}});
  assert(scalar.values==std::vector<std::int64_t>({1,1,2,1,1,1,1,1,1,1,1,1,1,0,100,-1,7}));
  auto ordinary=b;ordinary.states[0].snapshot.position=1;
  const auto select=rp::encode(ordinary,{tp::session_select,0,1,{1}});
  assert(select.values[0]==2 && rp::transition(ordinary,rp::decode(ordinary,select)).post.active==1);
  auto legacy=b; legacy.version=1; legacy.features=0; legacy.max_joint_rows=0;
  assert(rp::hello(legacy).size()==36 && rp::bound(legacy)==67);
  assert(rejects([&]{rp::decode(legacy,wire);}));
  assert(rejects([&]{rp::hello(rp::Bank{b.states,0,1,1,16,2,8});}));
  const auto bad=[&](std::size_t at,std::int64_t value) {auto d=c;d.values[at]=value;assert(rejects([&]{rp::encode(b,d);}));};
  bad(0,0);bad(0,9);bad(1+10,7);bad(1+70+1,1);bad(1+70+2,100);bad(1+70+3,-1);
  bad(1+70+4,2);bad(1+70+5,0);bad(1+70+6,2);bad(1+70+7,1);
  auto sampled=b;sampled.features|=rp::sampling;auto sample=c;
  sample.values[7]=1;sample.values[8]=rp::word(1ULL<<63);sample.values[9]=-5;sample.values[10]=42;
  sample.values[17]=1;sample.values[18]=123;sample.values[19]=456;sample.values[20]=789;
  const auto sw=rp::encode(sampled,sample);assert(rp::decode(sampled,sw).values==sample.values);
  assert(rejects([&]{rp::encode(b,sample);}));
  auto prior=b;prior.states[7].last_drawn_token=11;auto pc=c;pc.values[5]=1;pc.values[6]=11;
  assert(rp::decode(prior,rp::encode(prior,pc)).values==pc.values);
  pc.values[6]=12;assert(rejects([&]{rp::encode(prior,pc);}));
  auto wrong=wire;wrong.values[0]=1;assert(rejects([&]{rp::decode(b,wrong);}));
  auto stale=wire;stale.values[1]++;assert(rejects([&]{rp::decode(b,stale);}));
  auto seq=b;seq.sequence=(1ULL<<63)+5;auto w=rp::encode(seq,c);assert(rp::decode(seq,w).values==c.values);
  seq.sequence=UINT64_MAX;assert(rp::transition(seq,c).post.sequence==0);seq.sequence=0;
  assert(rejects([&]{rp::encode(seq,c);}));
  b=bank(3);b.active=2;b.states[0].snapshot.position=4;b.states[1].snapshot.position=9;
  const std::array<std::size_t,2> pair{1,0};const auto after=rp::transition(b,joint(b,pair)).post;
  assert(after.active==2 && after.states[2]==b.states[2] && after.states[0].snapshot.position==5 && after.states[1].snapshot.position==10);
}
struct States {
  enum class Kind { periodic=0,turn=1,shared=2 };
  std::array<tp::ReplicaStateSnapshot,3> snapshots{{{1,0,100},{2,0,100},{3,0,100}}};
  std::array<bool,3> wishes{};
  std::array<Kind,3> wish_kinds{Kind::turn,Kind::turn,Kind::turn};
  std::vector<Kind> checkpoint_kinds; std::size_t selected{}; std::vector<std::size_t> checkpoints; unsigned selections{};
  std::size_t slot_count() const {return 3;} std::size_t active() const {return selected;}
  std::uint64_t capacity(std::size_t s) const {return snapshots[s].max_positions;}
  void select(std::size_t s) {++selections;selected=s;}
  void reset(std::size_t s,bool) {selected=s;++snapshots[s].generation;snapshots[s].position=0;}
  bool exact_rollback() const { return true; }
  bool lost(std::size_t) const {return false;} std::uint64_t best(std::size_t,std::uint64_t) const {return 0;}
  void restore(std::uint64_t p) {snapshots[selected].position=p;}
  void fork(std::size_t t,std::size_t,std::uint64_t p) {reset(t,false);snapshots[t].position=p;}
  // This fixture records checkpoint events in an append-only vector, with
  // no per-slot eviction policy or smaller configured capture budget.
  std::size_t checkpoint_limit(std::size_t) const { return checkpoints.max_size(); }
  std::optional<Kind> wanted(std::uint64_t) const {return wishes[selected]?std::optional(wish_kinds[selected]):std::nullopt;}
  std::uint64_t next_boundary(std::uint64_t,std::uint64_t to) const {return to;}
  void hint(std::size_t slot,std::uint64_t,Kind kind) {wishes[slot]=true;wish_kinds[slot]=kind;}
  void checkpoint(Kind kind) {checkpoints.push_back(selected);checkpoint_kinds.push_back(kind);wishes[selected]=false;}
};
struct Model {
  States states; unsigned calls{},aborts{},scalar{}; unsigned stats_begin{},stats_end{}; bool failed{},throw_abort{},corrupt_nonparticipant{},corrupt_active{}; std::vector<std::size_t> order;
  std::function<void()> during_joint, after_joint;
  std::atomic_bool corrupt_snapshot{};
  std::vector<tp::SamplingWords> samples;
  tp::ReplicaHooks hooks() {
    tp::ReplicaHooks h;h.state_snapshot=[this](auto s){auto out=states.snapshots[s];if(corrupt_snapshot && s==2)++out.generation;return out;};
    h.position=[this]{return states.snapshots[states.selected].position;};h.poisoned=[this]{return failed;};
    h.step=[this](auto t,bool){++scalar;++states.snapshots[states.selected].position;return t+1;};
    h.extension=[this](const tp::Command& c){
      if(c.flags==tp::session_stats_begin)++stats_begin;
      if(c.flags==tp::session_stats_end)++stats_end;};
    h.max_joint_rows=3;h.joint_abort=[this]{++aborts;failed=true;if(throw_abort)throw std::runtime_error("abort hook failure");};
    h.draw=[](const tp::SamplingWords&,std::uint64_t){return 0;};
    h.encode=[](const ms::SamplingParams& s)->std::optional<tp::SamplingWords>{
      if(s.greedy())return std::nullopt;
      return tp::SamplingWords{static_cast<std::int64_t>(s.top_k),rp::word(s.seed),-77};};
    h.joint_step=[this](std::span<const tp::ReplicaJointRow> rows){
      ++calls;if(during_joint)during_joint();ms::JointDecodeResult out;out.count=rows.size();
      for(std::size_t i=0;i<rows.size();++i){auto& r=rows[i];order.push_back(r.slot);if(r.sampling)samples.push_back(*r.sampling);
        assert(states.snapshots[r.slot].position==r.position);++states.snapshots[r.slot].position;
        out.rows[i]={r.slot,r.generation,r.position+1,r.token+10};}
      if(corrupt_nonparticipant)++states.snapshots[2].position;
      if(corrupt_active)states.selected=0;
      if(after_joint)after_joint();
      return out;
    };return h;
  }
};
std::array<ms::JointDecodeRow,2> rows(const Model& m) {
  return {{{1,m.states.snapshots[1].generation,m.states.snapshots[1].position,8,{}},
           {0,m.states.snapshots[0].generation,m.states.snapshots[0].position,3,{}}}};
}
struct FaultLink:tp::ControlLink {
  tp::ControlLink& base; std::string fault; bool ready_seen{},completion_seen{}; unsigned healths{};std::function<void()> receiving_completion;
  explicit FaultLink(tp::ControlLink& b):base(b){}
  void send(std::uint32_t o,std::uint32_t f,std::uint64_t p,std::span<const std::int64_t> v) override {
    if(o==tp::session_bank_command && v.size()>2 && v[2]==tp::session_health)++healths;
    base.send(o,f,p,v);
  }
  tp::Command receive() override{return base.receive();}
  void reply(std::uint32_t o,std::uint32_t f,std::uint64_t p,std::span<const std::int64_t> v) override{base.reply(o,f,p,v);}
  tp::Command receive_reply() override {
    auto c=base.receive_reply();
    if(c.opcode==tp::session_health_reply) {
      if(fault=="health")c.values[1]=2;
      if(fault=="health_lost")throw std::runtime_error("lost admission peer");
    }
    if(c.opcode==tp::session_joint_ready) {ready_seen=true;if(fault=="ready") c.values[1]++;}
    if(c.opcode==tp::session_joint_reply){if(receiving_completion)receiving_completion();completion_seen=true;
      if(fault=="lost")throw std::runtime_error("lost peer");
      if(fault=="token")c.values.back()++;
      if(fault=="missing")c.values.resize(4);
      if(fault=="reordered")for(std::size_t i=0;i<4;++i)std::swap(c.values[4+i],c.values[8+i]);
      if(fault=="sequence")c.values[1]++;
      if(fault=="opcode")c.opcode=tp::session_joint_ready;
      if(fault=="flags")c.flags=1;
      if(fault=="position")c.position++;
      if(fault=="generation")c.values[9]++;
      if(fault=="postposition")c.values[10]++;
    }
    return c;
  }
};
void ranks(const std::string& fault="",bool memory=false,bool sampled=false) {
  tp::LoopbackLink links;FaultLink leader_link(links.end(0));leader_link.fault=fault;
  const bool expect_failure=!fault.empty() && fault!="leader_hint" && fault!="different_hint";
  Model a,b;tp::SessionReplica ra(a.states,&leader_link,a.hooks()),rb(b.states,nullptr,b.hooks());
  std::atomic_uint peer_samples{};std::atomic_bool cancel{};std::atomic<std::uint64_t> peer_available{10ULL<<30};
  std::ostringstream log;
  tp::MemoryGuard leader_guard({},"leader",log,[]{return 10ULL<<30;},std::chrono::hours(1));
  tp::MemoryGuard peer_guard({},"peer",log,[&]{++peer_samples;return peer_available.load();},std::chrono::hours(1));
  leader_guard.watch(&cancel);
  tp::ReplicaJointExecutor executor(ra,memory?&leader_guard:nullptr);
  tp::ReplicaSlotModel slot0(ra,0,nullptr,{},&executor),slot1(ra,1,nullptr,{},&executor);
  assert(slot0.joint_executor()==slot1.joint_executor());
  std::exception_ptr worker_error;std::uint64_t follower_steps{};
  std::thread worker([&]{try{follower_steps=rb.follow(links.end(1),memory?&peer_guard:nullptr);}catch(...){worker_error=std::current_exception();links.abort();}});
  try {
    ra.negotiate();assert(executor.max_rows()==3 && slot0.joint_state()->healthy);
    const std::array<std::int64_t,1> token{7};ra.run(1,token,false,{});ra.select(2);
    a.states.wishes[0]=b.states.wishes[0]=true;a.states.wishes[1]=b.states.wishes[1]=true;
    if(fault=="leader_hint")b.states.wishes[0]=false;
    if(fault=="different_hint")b.states.wish_kinds[0]=States::Kind::periodic;
    if(fault=="checkpoint_follower")a.states.wishes[0]=false;
    if(fault=="snapshot")b.corrupt_snapshot=true;
    if(fault=="nonparticipant")a.corrupt_nonparticipant=true;
    if(fault=="active")a.corrupt_active=true;
    if(fault=="peer_nonparticipant")b.corrupt_nonparticipant=true;
    if(fault=="peer_active")b.corrupt_active=true;
    if(fault=="abort_throws"){a.throw_abort=true;leader_link.fault="token";}
    auto r=rows(a);
    if(sampled){r[0].sampling.temperature=1;r[0].sampling.top_k=7;r[0].sampling.seed=1ULL<<63;
      r[1].sampling.temperature=2;r[1].sampling.top_k=3;r[1].sampling.seed=91;}
    a.during_joint=[&]{assert(leader_link.ready_seen && !leader_link.completion_seen);
      const auto previous=leader_link.healths;assert(rejects([&]{static_cast<void>(ra.peer_memory());}));assert(leader_link.healths==previous);};
    leader_link.receiving_completion=[&]{const auto previous=leader_link.healths;assert(rejects([&]{static_cast<void>(ra.peer_memory());}));assert(leader_link.healths==previous);};
    b.during_joint=[&]{assert(rejects([&]{static_cast<void>(rb.peer_memory());}));};
    if(memory)b.after_joint=[&]{peer_available=5ULL<<30;};
    bool published=false;unsigned token_events{};ra.on_token_step=[&]{assert(leader_link.completion_seen);++token_events;};
    try {const auto out=executor.run(r);published=true;assert(out.count==2 && out.rows[0].position==2 && out.rows[1].position==1);}
    catch(const std::runtime_error&){assert(expect_failure);}
    assert(published==!expect_failure);
    if(!published){assert(a.aborts==1);assert(slot0.joint_executor()==&executor && !slot0.joint_state()->healthy);
      assert(rejects([&]{ra.run(0,token,true,{});}));ra.fail_joint();assert(a.aborts==1);links.abort();}
    else {
      assert(a.calls==1 && a.order==std::vector<std::size_t>({1,0}));assert(a.states.selected==2 && a.states.snapshots[2].position==0);
      assert(a.states.checkpoints==std::vector<std::size_t>({1,0}));assert(ra.steps()==3 && token_events==2);
      if(memory){assert(leader_link.healths==2 && peer_samples==3 && cancel);}
      if(sampled){assert(a.samples.size()==2 && a.samples[0]!=a.samples[1]);}
      ra.close();
    }
  }catch(...){links.abort();worker.join();throw;}
  worker.join();if(!expect_failure){if(worker_error)std::rethrow_exception(worker_error);assert(follower_steps==3 && b.calls==1 && b.order==a.order && b.samples==a.samples && b.states.checkpoint_kinds==a.states.checkpoint_kinds);}
  if(fault=="ready"||fault=="checkpoint_follower"||fault=="snapshot")assert(a.calls==0);
  if(fault=="checkpoint_follower"||fault=="snapshot")assert(b.calls==0);
}
void admission() {
  Model a;tp::SessionReplica ra(a.states,nullptr,a.hooks());ra.negotiate();auto r=rows(a);
  r.back().generation++;const auto selections=a.states.selections;
  assert(rejects([&]{ra.run_joint(r);}));assert(a.calls==0 && a.states.selections==selections && a.aborts==0);
  r=rows(a);r.back().slot=r.front().slot;assert(rejects([&]{ra.validate_joint(r);}));
  std::ostringstream log;tp::MemoryGuard guard({},"leader",log,[]{return 7ULL<<30;},std::chrono::hours(1));
  tp::ReplicaJointExecutor executor(ra,&guard);r=rows(a);assert(rejects([&]{executor.run(r);}));
  assert(a.calls==0 && a.states.selections==selections && a.aborts==0);
  ra.fail_joint();assert(a.aborts==1);
}

void peer_admission(const std::string& fault) {
  tp::LoopbackLink links;
  FaultLink leader_link(links.end(0));leader_link.fault=fault;
  Model a,b;
  tp::SessionReplica ra(a.states,&leader_link,a.hooks()),rb(b.states,nullptr,b.hooks());
  std::ostringstream log;
  tp::MemoryGuard leader_guard({},"leader",log,[]{return 10ULL<<30;},std::chrono::hours(1));
  tp::MemoryGuard peer_guard({},"peer",log,[&]{return (fault=="refuse"?7ULL:10ULL)<<30;},std::chrono::hours(1));
  tp::ReplicaJointExecutor executor(ra,&leader_guard);
  std::exception_ptr worker_error;
  std::thread worker([&]{try{rb.follow(links.end(1),&peer_guard);}catch(...){worker_error=std::current_exception();links.abort();}});
  try {
    ra.negotiate();const auto selected=a.states.selections;
    bool rejected=false;
    try {static_cast<void>(executor.run(rows(a)));}
    catch(const ms::RequestRejected&){assert(fault=="refuse");rejected=true;}
    catch(const std::runtime_error&){assert(fault!="refuse");rejected=true;}
    assert(rejected && a.calls==0 && a.states.selections==selected && !leader_link.ready_seen);
    if(fault=="refuse") {assert(a.aborts==0);ra.close();}
    else {assert(a.aborts==1);assert(rejects([&]{ra.validate_joint(rows(a));}));links.abort();}
  } catch(...) {links.abort();worker.join();throw;}
  worker.join();if(fault=="refuse" && worker_error)std::rethrow_exception(worker_error);
  assert(b.calls==0);
}

// Exercise the accepted generic cursor engine through the production adapters.
void engine_integration(bool bad_completion) {
  tp::LoopbackLink links;FaultLink leader_link(links.end(0));
  if(bad_completion)leader_link.fault="token";
  Model a,b;
  tp::SessionReplica ra(a.states,&leader_link,a.hooks()),rb(b.states,nullptr,b.hooks());
  tp::ReplicaJointExecutor executor(ra);
  tp::ReplicaSlotModel s0(ra,0,nullptr,{},&executor),s1(ra,1,nullptr,{},&executor),s2(ra,2,nullptr,{},&executor);
  ms::SessionEngine engine({&s0,&s1,&s2},100);
  std::atomic_bool cancel{};std::exception_ptr worker_error;
  std::thread worker([&]{try{rb.follow(links.end(1));}catch(...){worker_error=std::current_exception();links.abort();}});
  try {
    ra.negotiate();std::array<ms::JointCursorRef,3> refs{};
    for(std::size_t slot=0;slot<3;++slot) {
      ms::GenerateCommand command;command.slot=slot;command.keep_digest=ms::history_digest_seed;
      command.append={static_cast<std::int64_t>(slot+3),static_cast<std::int64_t>(slot+8)};
      command.eos_ids={1};command.max_new_tokens=1;
      const auto id=engine.begin(command);
      ms::GenerateObserver observer;
      observer.admitted=[&]{ra.run_model(tp::session_stats_begin,{},[&]{++a.stats_begin;});};
      assert(!engine.advance(id,{1,true},observer,cancel));
      assert(engine.joint_authority(id));refs[slot]={id,*engine.joint_authority(id)};
    }
    const auto nonparticipant=a.states.snapshots[2];
    unsigned callbacks{};std::array<ms::GenerateObserver,2> observers{};
    for(auto& observer:observers) {
      observer.prefilled=[&](auto,auto){assert(leader_link.completion_seen);++callbacks;};
      observer.token=[&](auto){assert(leader_link.completion_seen && engine.history(0).size()==2 && engine.history(1).size()==2);++callbacks;return true;};
    }
    bool failed=false;
    try {
      const auto result=engine.advance_joint(std::span(refs).first(2),executor,observers,cancel);
      assert(!bad_completion && result.count==2 && result.rows[0].terminal && result.rows[1].terminal);
      for(std::size_t i=0;i<2;++i)ra.run_model(tp::session_stats_end,{},[&]{++a.stats_end;});
    }catch(const std::runtime_error&){failed=true;if(!bad_completion)throw;}
    assert(failed==bad_completion && a.calls==1 && a.states.snapshots[2]==nonparticipant);
    if(bad_completion) {
      assert(callbacks==0 && engine.history(0).size()==1 && engine.history(1).size()==1);
      for(std::size_t slot=0;slot<3;++slot)assert(engine.needs_recovery(slot) && !engine.joint_authority(refs[slot].cursor));
      assert(a.aborts==1);links.abort();
    } else {
      assert(callbacks==4 && a.stats_begin==3 && a.stats_end==2);
      engine.cancel(refs[2].cursor);
      assert(engine.advance(refs[2].cursor,{1}, {},cancel));
      ra.run_model(tp::session_stats_end,{},[&]{++a.stats_end;});
      assert(a.stats_begin==a.stats_end);ra.close();
    }
  }catch(...){links.abort();worker.join();if(worker_error)std::rethrow_exception(worker_error);throw;}
  worker.join();if(!bad_completion){if(worker_error)std::rethrow_exception(worker_error);
    assert(a.stats_begin==b.stats_begin && a.stats_end==b.stats_end);}
}

void cursor_v4_entry() {
  using Json = nlohmann::json;
  const auto serve = [](Model& model, const std::string& script, bool negotiated = false) {
    tp::SessionReplica replica(model.states, nullptr, model.hooks());
    if (negotiated) replica.negotiate();
    std::istringstream input(script); std::ostringstream output, log;
    tp::serve_leader(replica, "joint-test", 100, {}, input, output, log,
                     nullptr, {}, {}, {}, tp::SessionStdioMode::cursor_v4);
    std::vector<Json> events; std::istringstream lines(output.str()); std::string line;
    while (std::getline(lines, line)) events.push_back(Json::parse(line));
    return events;
  };
  Model probe; const auto ready = serve(probe, "").front();
  assert(ready["schema_version"] == 4 && ready["capabilities"]["joint_max_rows"] == 3);
  std::string script = Json{{"schema_version",4},{"op","hello"},{"sequence",1},
                           {"capabilities",ready["capabilities"]}}.dump() + "\n";
  for (std::size_t slot=0; slot<2; ++slot) {
    const auto id = std::to_string(slot);
    script += Json{{"schema_version",4},{"op","begin"},{"sequence",2+slot*2},
                   {"request_id",id},{"slot",slot},{"keep",0},{"keep_digest","cbf29ce484222325"},
                   {"append",{3,8}},{"eos_ids",{1}},{"max_new_tokens",1}}.dump() + "\n";
    script += Json{{"schema_version",4},{"op","advance"},{"sequence",3+slot*2},
                   {"request_id",id},{"max_input_tokens",1},{"yield_before_draw",true}}.dump() + "\n";
  }
  Model preparation; const auto prepared = serve(preparation, script);
  Json rows = Json::array();
  for (const auto& event : prepared) if (event["event"] == "yield") {
    assert(!event["joint_authority"].is_null());
    rows.push_back({{"request_id",event["request_id"]},{"authority",event["joint_authority"]}});
  }
  assert(rows.size() == 2);
  script += Json{{"schema_version",4},{"op","advance_joint"},{"sequence",6},{"rows",rows}}.dump()+"\n";
  Model actual; const auto events = serve(actual, script, true);
  assert(actual.calls == 1 && actual.scalar == 2 && actual.order == std::vector<std::size_t>({0,1}));
  assert(events.back()["event"] == "joint_complete" && events.back()["request_ids"] == Json::array({"0","1"}));
  unsigned tokens=0, done=0;
  for (const auto& event : events) {
    if (event["event"] == "token") { assert(event["token"] == 18); ++tokens; }
    if (event["event"] == "done") ++done;
  }
  assert(tokens == 2 && done == 2);
}

}
int main(int argc,char** argv) {
  ::alarm(25);const std::string which=argc>1?argv[1]:"all";
  if(which=="cursor_v4_entry"||which=="all")cursor_v4_entry();
  if(which=="codec"||which=="all")codec();
  if(which=="ranks"||which=="all")ranks();
  if(which=="bad_completion_withholds_results"||which=="all")ranks("token");
  if(which=="admission_health"||which=="all")peer_admission("health");
  if(which=="admission_health_lost"||which=="all")peer_admission("health_lost");
  if(which=="engine"||which=="all"){engine_integration(false);engine_integration(true);}
  if(which=="all") {
    for(const auto* fault:{"ready","lost","missing","reordered","sequence","opcode","flags","position",
                           "generation","postposition","leader_hint","different_hint","checkpoint_follower","snapshot",
                           "nonparticipant","active","peer_nonparticipant","peer_active","abort_throws"})ranks(fault);
    ranks("",true);ranks("",false,true);admission();peer_admission("refuse");
  }
  std::cout<<"joint protocol "<<which<<" passed\n";
}

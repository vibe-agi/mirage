#include "pipeline_states.hpp"
#include <cstring>
#include <iostream>
#ifdef MIRAGE_PIPELINE_REPLICA_TEST
#include "../../../modules/tp2_serving/session_replica.hpp"
#include <future>
#include <sstream>
#endif
using namespace mirage::experiments::deepseek_v41::serve;
namespace st = mirage::experiments::deepseek_v4_state;
namespace tp = mirage::tp2_serving;
void check(bool ok) { if (!ok) throw std::runtime_error("pipeline states assertion"); }
template<class F> void rejects(F f) { bool caught=false; try { f(); } catch (const std::exception&) { caught=true; } check(caught); }
// Real SessionStates policy and checkpoint bytes, with a host resident port.
struct Banks final : st::SessionPort, st::ResidentStatePort {
  std::array<st::ResidentStateSnapshot,4> slots{{{1,0,1048576},{1,0,1048576},{1,0,1048576},{1,0,1048576}}};
  std::array<std::array<std::byte,64>,4> data{};
  std::size_t selected{}, bytes, banks{4};
  bool failed{};
  explicit Banks(std::size_t n, std::size_t count=4):bytes(n),banks(count) {}
  std::size_t count() const noexcept override { return banks; }
  std::size_t active() const noexcept override { return selected; }
  st::ResidentStateSnapshot snapshot(std::size_t s) const override { return slots.at(s); }
  std::uint64_t position() const override { return slots[selected].position; }
  std::uint64_t max_positions() const override { return 1048576; }
  bool poisoned() const override { return failed; }
  void set_position(std::uint64_t p) override { check(!failed); slots[selected].position=p; }
  void reset() override { check(!failed); ++slots[selected].generation; slots[selected].position=0; }
  void bind(std::size_t s,std::uint64_t g) override { check(!failed && slots.at(s).generation==g); selected=s; }
  std::vector<st::StateView> states() const override { return states(selected); }
  std::vector<st::StateView> states(std::size_t s) const override {
    return {{"window",const_cast<std::byte*>(data.at(s).data()),bytes,1}};
  }
  tp::ReplicaStateSnapshot actual(std::size_t s) const { auto v=snapshot(s); return {v.generation,v.position,v.max_positions}; }
};
st::Config config() {
  st::Config c; c.side_slots=0; c.interval=4;
  c.layout=[](const auto& views,auto,auto) {
    std::vector<st::Region> r;
    for(const auto& v:views) { st::Region x{}; x.id=v.id; x.device=v.device; x.bytes=v.bytes;
      x.row_bytes=v.bytes; x.role=st::Role::window; x.checkpoint_bytes=v.bytes; r.push_back(x); }
    return r;
  }; return c;
}
st::DeviceOps ops() { return {[](auto n){return std::calloc(1,n);},[](auto p){std::free(p);},
  [](auto a,auto b,auto n){std::memcpy(a,b,n);},[](auto p,auto n){std::memset(p,0,n);},[] {}}; }
struct Remote final : PipelinePeer {
  pipeline_wire::IoStatus wait_receive(const std::atomic_bool& cancelled) noexcept override { return cancelled ? pipeline_wire::IoStatus::cancelled : pipeline_wire::IoStatus::success; }
  PipelineStates* states{};
  Message request;
  pipeline_wire::FrameHeader header;
  bool closed{}, corrupt{}, fail_compute{};
  Banks* banks{};
  std::int64_t drawn{42};
  tp::MemoryGuard::Snapshot memory{100, false, false};
  pipeline_wire::IoStatus send(const pipeline_wire::Digest&,const pipeline_wire::FrameHeader& h,
      std::span<const std::byte> b,pipeline_wire::Deadline,const std::atomic_bool&) noexcept override {
    try { header=h; request=decode_message(b); return pipeline_wire::IoStatus::success; }
    catch(...) { return pipeline_wire::IoStatus::invalid_frame; }
  }
  pipeline_wire::ReceivedFrame receive(const pipeline_wire::Digest&,std::span<std::byte> b,
      pipeline_wire::Deadline,const std::atomic_bool&) noexcept override {
    try {
      auto reply=request; reply.reply=true;
      const auto op=request.descriptor.operation;
      if(op==Operation::health) {reply.available=memory.available;reply.refuse=memory.refuse;reply.cancel=memory.cancel;}
      else {
        std::int64_t token=-1;
        if(op==Operation::decode) {
          banks->set_position(banks->position()+1);
          if(fail_compute) throw std::runtime_error("remote failure after advance");
          if(request.want) token=drawn;
        } else if(op==Operation::draw) token=drawn;
        else states->apply(request.mutation);
        reply.completion=states->completion(request.descriptor.key,token);
      }
      if(corrupt) reply.completion.bank_digest[0]^=std::byte{1};
      auto h=header; h.kind=pipeline_wire::MessageKind::result;
      return {pipeline_wire::IoStatus::success,h,encode_message(b,reply)};
    } catch(...) { return {pipeline_wire::IoStatus::closed,{},0}; }
  }
  void close() noexcept override { closed=true; if(states) states->abort(); }
  std::size_t registered_bytes() const noexcept override { return 0; }
};
PipelineConnection connection(unsigned rank) {
  PipelineConnection c; c.tp_rank=rank; c.authentication_key.fill(std::byte{1}); c.target.fill(std::byte{2});
  c.connection_nonce.fill(std::byte{3}); c.contract.fill(std::byte{4}); return c;
}
struct Lane {
  Banks local{16}, remote{32}; // physical layout differs across pipeline stages
  st::SessionStates ls{local,ops(),config(),&local}, rs{remote,ops(),config(),&remote};
  PipelineStates consumer;
  Remote peer;
  std::vector<std::byte> body=std::vector<std::byte>(pipeline_body_capacity);
  std::atomic_bool cancelled{};
  PipelineLink link;
  PipelineStates producer;
  explicit Lane(unsigned rank):consumer(rs,[&](auto s){return remote.actual(s);},[&]{remote.failed=true;},rank),
      link(peer,body,connection(rank),cancelled),
      producer(ls,[&](auto s){return local.actual(s);},[&]{local.failed=true;},rank,&link) { peer.states=&consumer; peer.banks=&remote; }
  ~Lane() { peer.states=nullptr; }
  void advance(std::uint64_t p) { local.set_position(p); remote.set_position(p); }
};
void bank_operations() {
  Lane a(0),b(1);
  auto equal=[&] { const auto d=a.producer.digest(); check(d==a.consumer.digest() && d==b.producer.digest() && d==b.consumer.digest()); };
  equal();
  for(auto* lane:{&a,&b}) {
    auto& s=lane->producer; s.select(0); lane->advance(4); s.checkpoint(st::CheckpointKind::periodic);
    lane->advance(8); s.checkpoint(st::CheckpointKind::shared_prefix); s.restore(4); s.fork(1,0,4);
    s.select(2); s.reset(2,false); s.select(1);
  }
  equal(); check(a.ls.checkpoints(1)==std::vector<std::uint64_t>{4});
  check(a.local.slots[1].generation==2 && a.remote.slots[1].generation==2);
  check(a.ls.checkpoint_bytes()!=a.rs.checkpoint_bytes());
  // A consumer completion after local compute advanced must be compared with
  // the actual inventory, and fail closed before any progress is published.
  const auto key=a.producer.next_key(); a.advance(5);
  auto completion=a.consumer.completion(key,-1); completion.bank_digest[0]^=std::byte{1};
  rejects([&]{a.producer.completed(completion);});
  check(a.local.failed && a.remote.failed); rejects([&]{a.producer.reset(0,true);});
  // The pair's fail-stop owner propagates that failure to its other lane.
  b.producer.abort(); check(b.local.failed && b.remote.failed);
  Lane c(0); c.producer.select(0); c.advance(4); c.producer.checkpoint(st::CheckpointKind::periodic);
  c.peer.corrupt=true; rejects([&]{c.producer.reset(0,false);});
  check(c.local.failed && c.remote.failed);
  Lane d(0); d.advance(4);
  d.ls.checkpoint(st::CheckpointKind::periodic);d.rs.checkpoint(st::CheckpointKind::shared_prefix);
  check(d.local.actual(0)==d.remote.actual(0));
  check(d.producer.digest()!=d.consumer.digest()); // kind is logical state
  rejects([&]{d.producer.select(0);});
}

// Module A2: four TP4 lanes with the stage's three resident banks. Every
// lane's producer and consumer inventory digests agree after the same
// mutations; the bank count is part of the digest; TP2 keeps exactly four.
struct Tp4Lane {
  Banks local, remote;
  st::SessionStates ls, rs;
  PipelineStates consumer;
  Remote peer;
  std::vector<std::byte> body=std::vector<std::byte>(pipeline_body_capacity);
  std::atomic_bool cancelled{};
  PipelineLink link;
  PipelineStates producer;
  static PipelineConnection tp4_connection(unsigned rank) { auto c=connection(rank); c.tp_world=4; return c; }
  Tp4Lane(unsigned rank,std::size_t banks)
      :local(16,banks),remote(32,banks),ls(local,ops(),config(),&local),rs(remote,ops(),config(),&remote),
       consumer(rs,[&](auto s){return remote.actual(s);},[&]{remote.failed=true;},rank,nullptr,4),
       link(peer,body,tp4_connection(rank),cancelled),
       producer(ls,[&](auto s){return local.actual(s);},[&]{local.failed=true;},rank,&link,4) { peer.states=&consumer; peer.banks=&remote; }
  ~Tp4Lane() { peer.states=nullptr; }
  void advance(std::uint64_t p) { local.set_position(p); remote.set_position(p); }
};
void tp4_banks() {
  std::array<std::unique_ptr<Tp4Lane>,4> lanes;
  for(unsigned r=0;r<4;++r) lanes[r]=std::make_unique<Tp4Lane>(r,3);
  for(auto& lane:lanes) {
    auto& s=lane->producer; s.select(0); lane->advance(4); s.checkpoint(st::CheckpointKind::periodic);
    lane->advance(8); s.restore(4); s.fork(1,0,4); s.select(2); s.reset(2,false); s.select(1);
    check(s.slot_count()==3);
  }
  const auto d=lanes[0]->producer.digest();
  for(auto& lane:lanes) check(lane->producer.digest()==d && lane->consumer.digest()==d);
  // The same history over four banks digests differently (bank count word).
  Tp4Lane four(0,4); auto& s=four.producer; s.select(0); four.advance(4); s.checkpoint(st::CheckpointKind::periodic);
  four.advance(8); s.restore(4); s.fork(1,0,4); s.select(2); s.reset(2,false); s.select(1);
  check(s.digest()!=d);
  // A slot past the admitted banks never reaches the bank policy.
  rejects([&]{lanes[1]->producer.select(3);});
  // TP2 x PP2 keeps four banks and lanes 0/1; a TP4 stage keeps 1..4 banks and lanes 0..3.
  Banks three(16,3); st::SessionStates t(three,ops(),config(),&three);
  const auto snapshot=[&](std::size_t slot){return three.actual(slot);};
  rejects([&]{PipelineStates bad(t,snapshot,[]{},0);});
  rejects([&]{PipelineStates bad(t,snapshot,[]{},4,nullptr,4);});
  rejects([&]{PipelineStates bad(t,snapshot,[]{},0,nullptr,3);});
  rejects([&]{PipelineConnection c=connection(2);PipelineLink bad(lanes[0]->peer,lanes[0]->body,c,lanes[0]->cancelled);});
  PipelineStates fine(t,snapshot,[]{},3,nullptr,4); check(fine.slot_count()==3);
}

#ifdef MIRAGE_PIPELINE_REPLICA_TEST
// The transport wrapper faults only the new command ACK. Hello/health retain
// their own readers; a duplicate remains queued and must fail the next command.
struct ReplyFault final : tp::ControlLink {
  tp::ControlLink& inner;
  enum Mode { none, missing, stale, duplicate, token, close_missing } mode{none};
  std::size_t completions{};
  explicit ReplyFault(tp::ControlLink& link):inner(link) {}
  void send(std::uint32_t o,std::uint32_t f,std::uint64_t p,std::span<const std::int64_t> v) override {inner.send(o,f,p,v);}
  tp::Command receive() override {return inner.receive();}
  tp::Command receive_reply() override {return inner.receive_reply();}
  void abort() noexcept override {inner.abort();}
  void reply(std::uint32_t o,std::uint32_t f,std::uint64_t p,std::span<const std::int64_t> v) override {
    if(o!=tp::session_command_complete) {inner.reply(o,f,p,v);return;}
    ++completions;
    if(mode==missing || (mode==close_missing && v[2]==tp::session_close)) {inner.abort();throw std::runtime_error("missing command ACK");}
    std::vector<std::int64_t> values(v.begin(),v.end());
    if(mode==stale) --values[1];
    if(mode==token) ++values.back();
    inner.reply(o,f,p,values);
    if(mode==duplicate) inner.reply(o,f,p,values);
  }
};
tp::ReplicaHooks lane_hooks(Lane& lane) {
  tp::ReplicaHooks h;
  h.require_command_completion=true; h.command_abort=[&]{lane.producer.abort();};
  h.state_snapshot=[&](auto s){return lane.producer.snapshot(s);};
  h.position=[&]{return lane.local.position();}; h.poisoned=[&]{return lane.local.failed;};
  auto decode=[&](std::int64_t token,bool want) {
    const auto key=lane.producer.next_key(); lane.local.set_position(key.position+1);
    auto hidden=std::span(lane.body).subspan(112,40960), pre=std::span(lane.body).subspan(112+40960,16);
    const auto c=lane.link.decode({key,1,0,1,hidden,pre},token,want);
    lane.producer.completed(c);return c.token;
  };
  h.step=decode;
  h.chunk=[decode](auto tokens){for(auto token:tokens) decode(token,false);}; h.max_run_tokens=4;
  h.draw=[&](const auto& words,auto position) {
    auto key=lane.link.last_completion().key; key.position=position;
    const auto token=lane.link.draw(key,words);lane.producer.completed(lane.link.last_completion());return token;
  };
  h.memory_snapshot=[&]{return merge_memory({100,false,false},lane.link.health());};
  return h;
}
void four_worker_barrier(ReplyFault::Mode mode, bool remote_failure=false, bool draw_disagreement=false) {
  Lane a(0),b(1); tp::LoopbackLink link; ReplyFault reply(link.end(1));reply.mode=mode;
  using Replica=tp::SessionReplica<PipelineStates>;
  Replica leader(a.producer,&link.end(0),lane_hooks(a)),follower(b.producer,nullptr,lane_hooks(b));
  std::exception_ptr follower_error;
  std::thread worker([&]{try {follower.follow(reply);} catch(...) {follower_error=std::current_exception();}});
  bool failed=false,unexpected_success=false;std::size_t published=0,progress=0;
  tp::ReplicaSlotModel<PipelineStates> model(leader,0);
  mirage::model_service::SessionEngine engine({&model},100000);
  leader.on_token_step=[&]{++published;};
  try {
    leader.negotiate();leader.select(0); // passive: no completion to read
    check(leader.peer_memory()->available==100);
    a.peer.fail_compute=remote_failure;
    if(draw_disagreement) b.peer.drawn=43;
    const std::int64_t token=7;
    if(remote_failure) {
      mirage::model_service::GenerateCommand command{"fail",0,0,mirage::model_service::history_digest_seed,
          {7,8,9},{99999},3};
      mirage::model_service::GenerateObserver observer;
      observer.progress=[&](auto){++progress;};observer.prefilled=[&](auto,auto){++progress;};
      observer.token=[&](auto){++published;return true;};
      std::atomic_bool cancel{false};
      engine.generate(command,observer,cancel);
      unexpected_success=true;
    } else leader.run(0,std::span(&token,1),true,tp::SamplingWords{1,2,3});
    if(mode==ReplyFault::duplicate) leader.reset(0,false);
    leader.close();
  } catch(...) {failed=true;link.abort();}
  worker.join();
  if(mode==ReplyFault::none && !remote_failure && !draw_disagreement) {
    check(!failed && !follower_error && published==1 && reply.completions==2);
    const auto d=a.producer.digest();check(d==b.producer.digest() && d==a.consumer.digest() && d==b.consumer.digest());
  } else {
    check(failed && !unexpected_success);
    if(remote_failure) check(progress==0 && engine.history(0).empty() && a.local.position()==1 && a.remote.position()==1);
    check(published==((mode==ReplyFault::duplicate || mode==ReplyFault::close_missing)?1U:0U));
    check(a.local.failed && a.remote.failed);
    check(b.local.failed && b.remote.failed);
    rejects([&]{leader.reset(0,true);});
  }
}
void four_worker_policy() {
  Lane a(0),b(1);tp::LoopbackLink link;
  using Replica=tp::SessionReplica<PipelineStates>;
  auto ah=lane_hooks(a),bh=lane_hooks(b);
  const auto chunk=ah.chunk;
  ah.chunk=[&](auto tokens) {chunk(tokens);a.peer.memory={9,true,true};};
  // A's health includes D and B's health includes C independently.
  a.peer.memory={90,true,false};b.peer.memory={80,true,true};
  Replica leader(a.producer,&link.end(0),std::move(ah)),follower(b.producer,nullptr,std::move(bh));
  std::exception_ptr error;
  std::thread worker([&]{try {follower.follow(link.end(1));} catch(...) {error=std::current_exception();}});
  std::ostringstream log;
  tp::MemoryGuard guard({20,10,0},"four",log,[]{return 100;});
  tp::ReplicaSlotModel<PipelineStates> model(leader,0,&guard);
  std::atomic_bool cancel{false};guard.watch(&cancel);
  try {
    leader.negotiate();check(leader.local_memory()->available==90 && leader.local_memory()->refuse);
    check(leader.peer_memory()->available==80 && leader.peer_memory()->cancel);
    rejects([&]{model.set_sampling({});});
    a.peer.memory={100,false,false};rejects([&]{model.set_sampling({});});
    b.peer.memory={100,false,false};model.set_sampling({});
    mirage::model_service::SessionEngine engine({&model},100000);
    mirage::model_service::GenerateCommand command{"cancel",0,0,mirage::model_service::history_digest_seed,
        std::vector<std::int64_t>(20,7),{99999},3};
    auto result=engine.generate(command,{},cancel);
    check(cancel.load() && result.stop==mirage::model_service::SessionStopReason::cancelled);
    const auto prefix=a.producer.digest();
    check(prefix==a.consumer.digest() && prefix==b.producer.digest() && prefix==b.consumer.digest());
    check(a.local.position()==4 && engine.history(0).size()==4 && !a.local.failed && !b.local.failed);
    leader.close();
  } catch(...) {link.abort();worker.join();throw;}
  guard.watch(nullptr);worker.join();if(error)std::rethrow_exception(error);
}
#endif
int main() {
  bank_operations();
  tp4_banks();
#ifdef MIRAGE_PIPELINE_REPLICA_TEST
  for(auto mode:{ReplyFault::none,ReplyFault::missing,ReplyFault::stale,ReplyFault::duplicate,ReplyFault::token,ReplyFault::close_missing})
    four_worker_barrier(mode);
  four_worker_barrier(ReplyFault::none,true);
  four_worker_barrier(ReplyFault::none,false,true);
  four_worker_policy();
#endif
  std::cout << "pipeline states passed\n";
}

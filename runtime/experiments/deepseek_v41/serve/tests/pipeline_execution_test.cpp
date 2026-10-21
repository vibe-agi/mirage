#include "pipeline_serving.hpp"
#include "../../../../modules/tp2_serving/tp2_link.hpp"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"
#include <sys/socket.h>
#include <unistd.h>
#include <condition_variable>
#include <cstring>
#include <future>
#include <iostream>
#include <mutex>
#include <source_location>

namespace mirage::experiments::deepseek_v41::serve { class PipelineStageSession; }
template<class T> concept CompleteType = requires { sizeof(T); };
static_assert(!CompleteType<mirage::experiments::deepseek_v41::serve::PipelineStageSession>,
              "CPU pipeline controller must not expose the concrete CUDA stage");
using namespace mirage::experiments::deepseek_v41::serve;
namespace mr=mirage::model_runtime_candidate;
void check(bool ok,std::source_location at=std::source_location::current()){if(!ok)throw std::runtime_error("pipeline execution assertion line "+std::to_string(at.line()));}
template<class F>void rejects(F f){bool caught=false;try{f();}catch(const std::exception&){caught=true;}check(caught);}
struct HostPlatform final:mr::ExecutionPlatform {
  mr::MemoryRegion allocate(mr::MemoryKind kind,std::size_t bytes,std::size_t alignment) override {
    void* p{};check(posix_memalign(&p,std::max(alignment,sizeof(void*)),bytes)==0);
    return {p,kind==mr::MemoryKind::host_mapped?p:nullptr,bytes,alignment,reinterpret_cast<std::uintptr_t>(p)};
  }
  void release(mr::MemoryRegion r) noexcept override{free(r.device);}
  mr::StreamHandle create_stream() override{return 1;}
  void destroy_stream(mr::StreamHandle) noexcept override{}
  mr::EventHandle create_event() override{return 1;}
  void destroy_event(mr::EventHandle) noexcept override{}
  void zero(void* p,std::size_t n,mr::StreamHandle) override{std::memset(p,0,n);}
  void record(mr::EventHandle,mr::StreamHandle) override{}
  mr::WaitResult wait(mr::EventHandle,const std::atomic_bool&) override{return mr::WaitResult::complete;}
  void quiesce(mr::StreamHandle) noexcept override{}
};
struct Control {std::mutex mutex;std::condition_variable cv;bool entered{},release{};std::atomic<int> runs{};};
struct BoundaryPort final:ModelPort {
  std::size_t copied{};
  void begin_boundary_chunk(RowInterval)override{copied=0;}
  void read_boundary_rows(RowInterval rows,std::span<std::byte> h,std::span<std::byte> p)override {
    check(rows.size()<=256);std::fill(h.begin(),h.end(),std::byte{0x5a});std::fill(p.begin(),p.end(),std::byte{0x3c});copied+=rows.size();
  }
  void write_boundary_rows(RowInterval rows,std::span<const std::byte> h,std::span<const std::byte> p)override {
    check(rows.size()<=256 && h.size()==rows.size()*40960 && p.size()==rows.size()*16);
    check(std::all_of(h.begin(),h.end(),[](auto b){return b==std::byte{0x5a};}));
    check(std::all_of(p.begin(),p.end(),[](auto b){return b==std::byte{0x3c};}));copied+=rows.size();
  }
  void engram_prefetch(std::uint64_t,std::span<const std::int64_t>)override{throw std::runtime_error("unused");}
  void begin_chunk(RowInterval)override{throw std::runtime_error("unused");}
  void embed(RowInterval,std::span<const std::int64_t>,CollectivePort&)override{throw std::runtime_error("unused");}
  void engram(std::uint32_t,RowInterval,CollectivePort&)override{throw std::runtime_error("unused");}
  void attention(std::uint32_t,const AttentionSpan&,CollectivePort&)override{throw std::runtime_error("unused");}
  void route(std::uint32_t,std::span<const RowInterval>,std::span<std::uint32_t>)override{throw std::runtime_error("unused");}
  void expert(std::uint32_t,std::uint32_t,const void*)override{throw std::runtime_error("unused");}
  void launch(std::uint32_t)override{throw std::runtime_error("unused");}
  bool predict(std::uint32_t,std::span<const RowInterval>,std::span<std::uint32_t>)override{throw std::runtime_error("unused");}
  void combine(std::uint32_t,std::span<const RowInterval>,CollectivePort&)override{throw std::runtime_error("unused");}
  void synchronize()override{}
  std::uint64_t position()const override{return 0;}
  void set_position(std::uint64_t)override{}
  LogitsView decode(std::int64_t,CollectivePort&)override{throw std::runtime_error("unused");}
  void route_span(std::uint32_t,RowInterval,std::span<std::uint32_t>,std::span<std::int32_t>)override{throw std::runtime_error("unused");}
  void begin_verify(std::uint64_t,std::size_t)override{throw std::runtime_error("unused");}
  void rollback_verify(std::size_t)override{throw std::runtime_error("unused");}
  void fence(std::uint32_t)override{}
  void wait_fence(std::uint32_t)override{}
  SpanHead span_head(RowInterval,std::size_t,CollectivePort&)override{throw std::runtime_error("unused");}
};
struct FakeStage final:PipelineStageExecution {
  StageSpec range;
  std::shared_ptr<Control> control;
  mirage::KernelRegistry registry;
  std::unique_ptr<mr::ModelRuntime> runtime;
  mr::ModelSession session;
  bool failed{};
  PrefillDriver::BoundaryTransfer importer,exporter;
  BoundaryPort boundary;
  explicit FakeStage(unsigned stage,std::shared_ptr<Control> c):range{stage,0,stage*20,(stage+1)*20},control(std::move(c)) {
    std::vector<std::size_t> inputs;
    mr::PlanSpec p;p.target_sm="sm_test";p.max_sessions=1;p.max_positions=1048576;
    const auto add=[&](std::string id,mr::BufferStorage storage,mirage::ScalarType dtype,std::initializer_list<std::int64_t> shape,std::size_t bytes) {
      std::array<std::int64_t,4> dims{},strides{};std::copy(shape.begin(),shape.end(),dims.begin());
      std::int64_t stride=1;for(std::size_t i=shape.size();i>0;--i){strides[i-1]=stride;stride*=dims[i-1];}
      p.buffers.push_back({std::move(id),storage,dtype,static_cast<std::uint32_t>(shape.size()),dims,strides,bytes,256,0,0});
    };
    if(stage==0){
      add("token",mr::BufferStorage::input,mirage::ScalarType::int64,{1},8);
      add("hidden",mr::BufferStorage::output,mirage::ScalarType::bf16,{1,4,5120},40960);
      add("pre",mr::BufferStorage::output,mirage::ScalarType::fp32,{1,4},16);inputs={0};p.output_buffers={1,2};
    }else{
      // Match the native derived buffer table, independently checked by the
      // projected-plan regression in pipeline_target_test: pre precedes hidden.
      add("pre",mr::BufferStorage::input,mirage::ScalarType::fp32,{1,4},16);
      add("hidden",mr::BufferStorage::input,mirage::ScalarType::bf16,{1,4,5120},40960);
      add("final",mr::BufferStorage::output,mirage::ScalarType::bf16,{1,5120},10240);
      add("logits",mr::BufferStorage::output,mirage::ScalarType::fp32,{1,129280},517120);
      add("greedy",mr::BufferStorage::output,mirage::ScalarType::int64,{1},8);inputs={1,0};p.output_buffers={2,3,4};
    }
    p.nodes.push_back({"stage",mr::NodeKind::resident,"stage","pipeline.fake",{},inputs,p.output_buffers,{}, {},0,16});
    const char* kernels[]={"pipeline.fake"};
    registry.register_resident_plugin({mirage::kernel_plugin_abi_v1,"pipeline.fake",kernels,1,
      [](const mirage::ResidentNodeDescriptorV1*,const char**){return true;},
      [](const void* user,const mirage::ResidentNodeDescriptorV1* const*,std::size_t,const char**)->void*{return const_cast<void*>(user);},
      [](void*){},
      [](void* user,const mirage::ResidentLaunchV1* launch)->std::int32_t{
        auto& s=*static_cast<FakeStage*>(user);
        if(s.range.stage==0){
          check(s.control->runs.fetch_add(1)==0);
          std::memset(launch->outputs[0],0x5a,40960);std::memset(launch->outputs[1],0x3c,16);
        }else{
          check(s.control->runs.fetch_add(1)==1);
          const auto* hc=static_cast<const unsigned char*>(launch->inputs[0]);const auto* pre=static_cast<const unsigned char*>(launch->inputs[1]);
          for(std::size_t i=0;i<40960;++i)check(hc[i]==0x5a);
          for(std::size_t i=0;i<16;++i)check(pre[i]==0x3c);
          std::unique_lock lock(s.control->mutex);s.control->entered=true;s.control->cv.notify_all();
          s.control->cv.wait(lock,[&]{return s.control->release;});
          *static_cast<std::int64_t*>(launch->outputs[2])=42;
        }return 0;
      }},std::shared_ptr<void>(this,[](void*){}));
    runtime=mr::ModelRuntime::activate({std::move(p),{}},registry,std::make_shared<HostPlatform>(),{});
    session=runtime->open_session();validate_pipeline_ports(range,session);
  }
  static PipelineCopies io(){return {[](void* d,std::span<const std::byte>s){std::memcpy(d,s.data(),s.size());},
    [](std::span<std::byte>d,const void*s){std::memcpy(d.data(),s,d.size());},[]{}};}
  StageSpec spec()const noexcept override{return range;}
  void producer_step(std::int64_t t,std::span<std::byte> h,std::span<std::byte> p)override{pipeline_producer_step(session,t,io(),h,p);}
  std::int64_t consumer_step(std::span<const std::byte> h,std::span<const std::byte> p)override{return pipeline_consumer_step(session,io(),h,p);}
  std::int64_t draw(const mirage::tp2_serving::SamplingWords&,std::uint64_t p)override{check(p==session.snapshot().position);return 43;}
  PrefillResult run_prefill(std::span<const std::int64_t> t,std::span<const CheckpointTarget>)override{
    const auto p=session.snapshot().position;exporter({p,p+t.size()},boundary);session.set_position(p+t.size());return {};
  }
  PrefillResult run_consumer(std::uint64_t p,std::uint64_t n,std::span<const CheckpointTarget> cp)override{
    boundary.begin_boundary_chunk({p,p+n});importer({p,p+n},boundary);
    check(boundary.copied==n && cp.size()==1 && cp[0].position==p+127 && cp[0].kind==1);
    std::unique_lock lock(control->mutex);control->entered=true;control->cv.notify_all();
    control->cv.wait(lock,[&]{return control->release;});session.set_position(p+n);return {};
  }
  void boundary_import(PrefillDriver::BoundaryTransfer f)override{importer=std::move(f);}
  void boundary_export(PrefillDriver::BoundaryTransfer f)override{exporter=std::move(f);}
  mirage::tp2_serving::ReplicaStateSnapshot snapshot(std::size_t slot)const override{check(slot<4);return {7,slot==0?session.snapshot().position:0,1048576};}
  std::size_t active()const override{return 0;}
  void abort()noexcept override{failed=true;}
};
// Bounded paired transport fixture uses the actual agreement helper on both
// lanes. Neither lane may begin native work until complementary control agrees.
struct AgreementLink final:mirage::tp2_serving::ControlLink {
  using Command=mirage::tp2_serving::Command;
  std::mutex mutex;std::condition_variable cv;std::optional<Command> request,response;bool aborted{};
  void send_until(std::uint32_t op,std::uint32_t flags,std::uint64_t position,std::span<const std::int64_t> words,pipeline_wire::Deadline deadline)override {
    check(std::chrono::steady_clock::now()<deadline);
    {std::lock_guard lock(mutex);request=Command{op,flags,position,{words.begin(),words.end()}};}cv.notify_all();
  }
  Command receive_until(pipeline_wire::Deadline deadline)override {std::unique_lock lock(mutex);check(cv.wait_until(lock,deadline,[&]{return request.has_value()||aborted;}));
    check(!aborted);auto value=std::move(*request);request.reset();return value;}
  void reply_until(std::uint32_t op,std::uint32_t flags,std::uint64_t position,std::span<const std::int64_t> words,pipeline_wire::Deadline deadline)override {
    check(std::chrono::steady_clock::now()<deadline);
    {std::lock_guard lock(mutex);response=Command{op,flags,position,{words.begin(),words.end()}};}cv.notify_all();
  }
  Command receive_reply_until(pipeline_wire::Deadline deadline)override {std::unique_lock lock(mutex);check(cv.wait_until(lock,deadline,[&]{return response.has_value()||aborted;}));
    check(!aborted);auto value=std::move(*response);response.reset();return value;}
  void send(std::uint32_t,std::uint32_t,std::uint64_t,std::span<const std::int64_t>)override {throw std::runtime_error("unbounded agreement send");}
  Command receive()override {throw std::runtime_error("unbounded agreement receive");}
  void reply(std::uint32_t,std::uint32_t,std::uint64_t,std::span<const std::int64_t>)override {throw std::runtime_error("unbounded agreement reply");}
  Command receive_reply()override {throw std::runtime_error("unbounded agreement reply receive");}
  void abort()noexcept override {{std::lock_guard lock(mutex);aborted=true;}cv.notify_all();}
};
void graceful_watch_interleaving() {
  int fd[2];check(::socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0);
  SocketPipelinePeer producer(fd[0]),consumer(fd[1]);
  std::vector<std::byte> tx(pipeline_body_capacity),rx(pipeline_body_capacity);
  PipelineConnection config;config.authentication_key.fill(std::byte{1});config.target.fill(std::byte{2});
  config.connection_nonce.fill(std::byte{3});config.contract.fill(std::byte{4});
  std::atomic_bool closing{},cancelled{},failed{};
  PipelineLink link(producer,tx,config,cancelled);PipelineWorkerChannel channel(consumer,rx,config,cancelled);
  std::promise<void> observing,retired;auto peer_retired=retired.get_future();
  std::stop_source stop;
  auto watcher=std::async(std::launch::async,[&]{
    if(pipeline_peer_failed(stop.get_token(),closing,[&]{
      observing.set_value();peer_retired.wait();char byte{};
      return ::recv(fd[1],&byte,1,MSG_PEEK|MSG_DONTWAIT)==0;
    })) {failed=true;cancelled=true;}
  });
  observing.get_future().wait();
  auto worker=std::async(std::launch::async,[&]{
    auto request=channel.receive(true);check(request.descriptor.operation==Operation::close);
    // Production publishes closing after CLOSE agreement and before its reply.
    closing.store(true,std::memory_order_release);request.reply=true;channel.respond(request);
  });
  link.shutdown();worker.get();producer.close();retired.set_value();watcher.get();
  check(!failed && !cancelled);::close(fd[0]);::close(fd[1]);
}
void launch_cases() {
  const std::string release(64,'a'),nonce(64,'b'),target(64,'c');
  std::vector<std::string_view> args{"activation.json","--serve-session","--pipeline-target","pipeline.json","--global-rank","2",
    "--pipeline-release-build-id",release,"--pipeline-auth","private.key",nonce};
  const auto launch=pipeline_launch(args);check(launch && launch->global_rank==2 && launch->key_file=="private.key");
  for(const auto bad:{"4","-1","02"}) {auto invalid=args;invalid[5]=bad;rejects([&]{pipeline_launch(invalid);});}
  auto invalid=args;invalid.push_back("--cluster");rejects([&]{pipeline_launch(invalid);});
  invalid=args;invalid.pop_back();rejects([&]{pipeline_launch(invalid);});
  invalid=args;invalid[7]="missing-release";rejects([&]{pipeline_launch(invalid);});
  check(!pipeline_launch(std::array<std::string_view,2>{"activation.json","--serve-session"}));
  const auto ad=pipeline_connection_identity(target,release,nonce,"pipeline",0,2);
  check(ad==pipeline_connection_identity(target,release,nonce,"pipeline",2,0));
  check(ad!=pipeline_connection_identity(target,release,nonce,"pipeline",1,3));
  check(ad!=pipeline_connection_identity(target,release,nonce,"tp",0,1));
  check(ad!=pipeline_connection_identity(target,nonce,nonce,"pipeline",0,2));
  check(ad!=pipeline_connection_identity(target,release,release,"pipeline",0,2));
  check(pipeline_connection_identity(target,release,nonce,"tp",0,1)!=pipeline_connection_identity(target,release,nonce,"tp-control",0,1));
}
void agreement_cases() {
  AgreementLink transport;PipelineAgreement d(transport,0),c(transport,1);
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
  Message left;left.descriptor.key={1,1,0,0,0};left.descriptor.contract.fill(std::byte{1});
  // A queries D before asking B to query C: this must complete unilaterally.
  left.descriptor.operation=Operation::health;d(left,deadline);check(!transport.request && !transport.response);
  for(const auto op:{Operation::select,Operation::decode,Operation::draw,Operation::prefill_begin,
      Operation::boundary,Operation::prefill_end,Operation::close}) {
    left.descriptor.operation=op;
    const bool tensor=op==Operation::decode || op==Operation::boundary;
    left.descriptor.rows=tensor?1:0;
    left.descriptor.total_rows=(tensor || op==Operation::prefill_begin || op==Operation::prefill_end)?1:0;
    auto right=left;right.descriptor.key.tp_rank=1;
    auto first=std::async(std::launch::async,[&]{d(left,deadline);});
    check(first.wait_for(std::chrono::milliseconds(10))==std::future_status::timeout);
    c(right,deadline);first.get();
  }
  left.descriptor.operation=Operation::select;auto wrong=left;wrong.descriptor.key.tp_rank=1;wrong.descriptor.key.generation++;
  auto first=std::async(std::launch::async,[&]{rejects([&]{d(left,deadline);});});
  rejects([&]{c(wrong,deadline);});first.get();check(transport.aborted);
}
int main()try {
  graceful_watch_interleaving();launch_cases();agreement_cases();
  mirage::backends::deepseek_v41_ffn::ActivationInput activation;
  check(activation.use_lookahead(true));check(!activation.use_lookahead(false));
  activation.lookahead_enabled=false;check(!activation.use_lookahead(true));
  auto control=std::make_shared<Control>();FakeStage producer(0,control),consumer(1,control);
  rejects([&]{validate_pipeline_ports({1,0,20,40},producer.session);});
  rejects([&]{validate_pipeline_ports({0,0,1,20},producer.session);});
  int fd[2];check(socketpair(AF_UNIX,SOCK_STREAM,0,fd)==0);
  struct Sockets{int* fd;~Sockets(){close(fd[0]);close(fd[1]);}}sockets{fd};
  SocketPipelinePeer a(fd[0]),b(fd[1]);std::vector<std::byte> ab(pipeline_body_capacity),bb(pipeline_body_capacity);
  PipelineConnection config;config.authentication_key.fill(std::byte{1});config.target.fill(std::byte{2});config.connection_nonce.fill(std::byte{3});config.contract.fill(std::byte{4});
  std::atomic_bool cancelled{};PipelineLink link(a,ab,config,cancelled);PipelineWorkerChannel channel(b,bb,config,cancelled);
  std::atomic_bool published{};PipelineProducerHooks producer_hooks;
  std::uint64_t transaction=0;
  producer_hooks.next_key=[&] {return PipelineKey{++transaction,7,producer.snapshot(0).position,0,0};};
  producer_hooks.completed=[&](const PipelineCompletion& c){check(c.final_position==consumer.snapshot(0).position);published=true;};
  rejects([&]{PipelineBridge missing(producer,link,ab,{});});
  PipelineBridge bridge(producer,link,ab,std::move(producer_hooks));
  PipelineConsumerHooks consumer_hooks;
  consumer_hooks.agree=[](const Message&){};
  consumer_hooks.completion=[&](PipelineKey k,std::int64_t token){PipelineCompletion c{k,consumer.snapshot(k.slot).position,token,{}};c.bank_digest.fill(std::byte{9});return c;};
  consumer_hooks.mutate=[](const PipelineMutation&){throw std::runtime_error("unused");};
  consumer_hooks.health=[]{return mirage::tp2_serving::MemoryGuard::Snapshot{100,false,false};};
  rejects([&]{PipelineWorker missing(consumer,channel,{});});
  PipelineWorker worker(consumer,channel,std::move(consumer_hooks));
  auto remote=std::async(std::launch::async,[&]{check(worker.serve_one());check(worker.serve_one());check(worker.serve_one());check(!worker.serve_one());});
  auto result=std::async(std::launch::async,[&]{return bridge.step(17,true);});
  {std::unique_lock lock(control->mutex);check(control->cv.wait_for(lock,std::chrono::seconds(2),[&]{return control->entered;}));}
  check(!published);check(result.wait_for(std::chrono::milliseconds(1))==std::future_status::timeout);
  rejects([&]{static_cast<void>(bridge.snapshot(0));});
  {std::lock_guard lock(control->mutex);control->release=true;}control->cv.notify_all();
  check(result.get()==42 && published && bridge.snapshot(0).position==1 && control->runs==2);
  check(bridge.draw({1,2,3},1)==43);
  {std::lock_guard lock(control->mutex);control->entered=false;control->release=false;}published=false;
  std::vector<std::int64_t> prompt(257,17);std::array<CheckpointTarget,1> checkpoints{{{128,1}}};
  auto prefill=std::async(std::launch::async,[&]{return bridge.prefill(prompt,checkpoints);});
  {std::unique_lock lock(control->mutex);check(control->cv.wait_for(lock,std::chrono::seconds(2),[&]{return control->entered;}));}
  check(!published && prefill.wait_for(std::chrono::milliseconds(1))==std::future_status::timeout);
  rejects([&]{static_cast<void>(bridge.snapshot(0));});
  {std::lock_guard lock(control->mutex);control->release=true;}control->cv.notify_all();
  static_cast<void>(prefill.get());check(published && bridge.snapshot(0).position==258 && consumer.boundary.copied==257);
  link.shutdown();remote.get();
  std::cout<<"pipeline execution PASS: ordinary producer/consumer, boundary bytes, delayed completion, real greedy ordinal, DRAW, bounded prefill/END, copied checkpoints, ports and policy\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}

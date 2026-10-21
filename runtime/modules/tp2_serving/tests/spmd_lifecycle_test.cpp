// Actual production SpmdCollective constructor/watch/abort/finish/destructor;
// only its NCCL C interface and the transport device are instrumented CPU peers.
#include "spmd_collective.hpp"
#include <iostream>
using namespace std::chrono_literals;
namespace tp=mirage::tp2_serving;
namespace wire=mirage::expert_transport;
void check(bool ok,const char* why) {if(!ok)throw std::runtime_error(why);}
struct Observation {
  std::thread::id owner=std::this_thread::get_id();
  std::atomic<unsigned> closes{};
  std::atomic_bool wrong_thread{},observed{},reported{};
  std::atomic<std::size_t> registered{8192};
  bool trigger_failure{};
  tp::EndpointConfig config;
};
struct InstrumentedPeer {
  static inline Observation* selected{};
  Observation& state;
  wire::FrameHeader last{};
  InstrumentedPeer(bool,const wire::PeerEndpoint&,wire::Deadline,const std::atomic_bool&):state(*selected) {}
  wire::IoStatus send(const wire::Digest&,const wire::FrameHeader& header,std::span<const std::byte>,wire::Deadline,const std::atomic_bool&) noexcept {
    last=header;return wire::IoStatus::success;
  }
  wire::ReceivedFrame receive(const wire::Digest&,std::span<std::byte>,wire::Deadline,const std::atomic_bool&) noexcept {
    return {wire::IoStatus::success,last.kind==wire::MessageKind::hello ?
      tp::detail::bootstrap_frame(wire::MessageKind::ready,state.config,1,0,false):last,0};
  }
  std::size_t registered_bytes() const noexcept {
    state.observed=true;
    if(state.trigger_failure) {
      spmd_test_nccl::failure_requested=true;
      const auto deadline=std::chrono::steady_clock::now()+1s;
      while(!spmd_test_nccl::aborts && std::chrono::steady_clock::now()<deadline) std::this_thread::sleep_for(1ms);
    }
    return state.registered;
  }
  void close() noexcept {
    if(state.registered.exchange(0)==0)return;
    if(std::this_thread::get_id()!=state.owner)state.wrong_thread=true;
    ++state.closes;
  }
};
using Collective=tp::SpmdCollective<InstrumentedPeer>;
void watchdog_during_ledger() {
  spmd_test_nccl::reset();Observation state;state.trigger_failure=true;InstrumentedPeer::selected=&state;
  {
    Collective collective(state.config,0,false);
    collective.watch([&](const std::string&){state.reported=true;},1ms);
    const auto bytes=collective.registered_bytes();
    // Join the actual watchdog and execute the actual owner abort path.
    collective.abort();
    check(state.observed && state.reported && spmd_test_nccl::aborts==1,"watchdog did not fail during ledger observation");
    check(bytes==8192 && !state.wrong_thread,"watchdog retired peer or raced ledger observation");
    check(state.closes==1 && state.registered==0,"owner abort did not retire peer exactly once");
  }
  check(state.closes==1 && !state.wrong_thread,"destructor retirement differs");
}
void external_abort_and_successful_finish() {
  spmd_test_nccl::reset();Observation state;InstrumentedPeer::selected=&state;
  {
    Collective collective(state.config,0,false);
    std::thread external([&]{collective.abort();});external.join();
    check(state.closes==0 && collective.registered_bytes()==8192,"external abort retired owner transport");
  }
  check(state.closes==1 && !state.wrong_thread,"owner destruction failed to retire transport");
  spmd_test_nccl::reset();Observation healthy;InstrumentedPeer::selected=&healthy;
  {Collective collective(healthy.config,0,false);collective.watch([](const std::string&){throw std::runtime_error("unexpected failure");},1ms);collective.finish(42);}
  check(healthy.closes==1 && !healthy.wrong_thread && spmd_test_nccl::destroys==1,"graceful production finish differs");
}
int main() try {watchdog_during_ledger();external_abort_and_successful_finish();
  std::cout<<"SPMD production lifecycle PASS: asynchronous failure during ledger; owner-only retirement; graceful finish\n";
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}

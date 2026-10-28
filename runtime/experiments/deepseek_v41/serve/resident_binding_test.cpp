#include "prefill_state_binding.hpp"
#include "joint_decode_driver.hpp"
#include "resident_session.hpp"
#include "resident_gate.hpp"
#include <cstdio>
#include <memory>
#include <cstring>
#include <cstdlib>
#include <unistd.h>

// Count all heap use across an ordinary state select, in addition to platform operations.
static std::size_t heap_calls;
// Keep malloc/free behind replacement-function call boundaries. Inlining
// free into STL callers makes GCC diagnose a mismatched new/delete pair.
[[gnu::noinline]] void* operator new(std::size_t n) {
  ++heap_calls;
  if (auto* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace serve = mirage::experiments::deepseek_v41::serve;
namespace st = mirage::experiments::deepseek_v4_state;
void check(bool ok) { if (!ok) throw std::runtime_error("resident binding assertion failed"); }
template<class F> void rejects(F f) { bool caught=false; try { f(); } catch(const std::exception&) { caught=true; } check(caught); }
struct Layout {
  std::vector<std::unique_ptr<unsigned char[]>> storage;
  std::vector<st::StateView> views;
  void add(std::string id, std::size_t rows, std::size_t width) {
    storage.push_back(std::make_unique<unsigned char[]>(rows*width));
    views.push_back({std::move(id),storage.back().get(),rows*width,rows});
  }
  Layout() {
    add("state.engram.token_cache",4096,8);
    for(int l=0;l<40;++l) add("state.layer."+std::to_string(l)+".window_kv",128,1024);
    for(int l : {2,8,14,20}) {
      auto p="state.layer."+std::to_string(l)+".";
      add(p+"compressed_kv",l==20?4096:2048,1024);
      add(p+"index_k",l==20?4096:2048,256);
      if(l!=20) { add(p+"compressor_kv_tail",2,2048); add(p+"compressor_score_tail",2,2048); }
    }
    for(int l : {2,8,14,20,24,28,32,36}) add("state.layer."+std::to_string(l)+".index_topk",1,2048);
    add("state.layer.20.candidates",1,2049*4);
  }
  void* get(const std::string& id) { for(auto& v:views) if(v.id==id) return v.device; throw std::runtime_error("missing"); }
};
namespace mr = mirage::model_runtime_candidate;
struct HostPlatform final : mr::ExecutionPlatform {
  std::size_t operations{};
  mr::MemoryRegion allocate(mr::MemoryKind kind,std::size_t bytes,std::size_t alignment) override {
    ++operations; void* p=nullptr;
    check(posix_memalign(&p,std::max(alignment,sizeof(void*)),bytes)==0);
    return {p,kind==mr::MemoryKind::host_mapped?p:nullptr,bytes,alignment,reinterpret_cast<std::uintptr_t>(p)};
  }
  void release(mr::MemoryRegion r) noexcept override { ++operations; std::free(r.device); }
  mr::StreamHandle create_stream() override { ++operations; return 1; }
  void destroy_stream(mr::StreamHandle) noexcept override { ++operations; }
  mr::EventHandle create_event() override { ++operations; return 1; }
  void destroy_event(mr::EventHandle) noexcept override { ++operations; }
  void zero(void* p,std::size_t n,mr::StreamHandle) override { ++operations; std::memset(p,0,n); }
  void record(mr::EventHandle,mr::StreamHandle) override { ++operations; }
  mr::WaitResult wait(mr::EventHandle,const std::atomic_bool&) override { ++operations; return mr::WaitResult::complete; }
  void quiesce(mr::StreamHandle) noexcept override { ++operations; }
};
void native_port() {
  for(const int stage : {-1,0,1}) {
  for(std::size_t count : {1U,2U,3U,4U,5U,6U,7U,8U}) {
    if(stage>=0 && count!=4) continue;
    Layout shape;
    if(stage>=0) std::erase_if(shape.views,[&](const auto& v) {
      const auto name=mirage::experiments::deepseek_v41_state::parse_state_name(v.id);
      return name.layer<0 ? stage!=0 : name.layer<20*stage || name.layer>=20*(stage+1);
    });
    mr::PlanSpec plan; plan.target_sm="sm_test"; plan.max_sessions=1; plan.max_positions=4096;
    std::vector<std::size_t> mutable_ids;
    std::vector<std::string> scratch;
    for(const auto& v:shape.views) {
      const bool derived=v.id.find("index_topk")!=std::string::npos || v.id.find("candidates")!=std::string::npos;
      if(derived) scratch.push_back(v.id);
      mutable_ids.push_back(plan.buffers.size());
      const bool token_cache=v.id=="state.engram.token_cache";
      const bool tail=v.id.find("_tail")!=std::string::npos;
      const auto dtype=token_cache?mirage::ScalarType::int64:tail?mirage::ScalarType::fp32:
                       derived?mirage::ScalarType::int32:mirage::ScalarType::bf16;
      const std::size_t element=token_cache?8:tail||derived?4:2;
      const auto columns=static_cast<std::int64_t>(v.bytes/v.rows/element);
      plan.buffers.push_back({v.id,mr::BufferStorage::session_state,dtype,token_cache?1U:2U,
                             {static_cast<std::int64_t>(v.rows),token_cache?0:columns,0,0},
                             {columns,token_cache?0:1,0,0},v.bytes,256,0,0});
    }
    const auto output=plan.buffers.size();
    plan.buffers.push_back({"output",mr::BufferStorage::output,mirage::ScalarType::int64,1,{1,0,0,0},{1,0,0,0},8,8,0,0});
    plan.nodes.push_back({"step",mr::NodeKind::resident,"step","binding.test",{}, {},{output},mutable_ids,{},0,16});
    plan.output_buffers={output};
    mirage::KernelRegistry registry;
    const char* kernels[]={"binding.test"};
    registry.register_resident_plugin({mirage::kernel_plugin_abi_v1,"binding.test",kernels,1,
      [](const mirage::ResidentNodeDescriptorV1*,const char**){return true;},
      [](const void*,const mirage::ResidentNodeDescriptorV1* const*,std::size_t,const char**)->void*{return new int;},
      [](void* p){delete static_cast<int*>(p);},
      [](void*,const mirage::ResidentLaunchV1* launch)->std::int32_t {
        static_cast<std::int64_t*>(launch->mutable_state[0])[launch->position]=static_cast<std::int64_t>(launch->position+1);
        *static_cast<std::int64_t*>(launch->outputs[0])=1; return 0;
      }});
    auto platform=std::make_shared<HostPlatform>();
    auto runtime=mr::ModelRuntime::activate({std::move(plan),{}},registry,platform,{}, {count,scratch,1ULL<<30});
    auto session=runtime->open_session();
    serve::ResidentSessionPort port(session);
    std::vector<serve::PrefillStateBinding> records;
    for(std::size_t slot=0;slot<count;++slot) {
      const auto views=port.states(slot);
      records.push_back(stage<0 ? serve::make_prefill_state_binding(views,4096) :
          serve::make_prefill_state_binding(views,4096,serve::StageSpec{
              static_cast<std::uint32_t>(stage),0,static_cast<std::uint32_t>(20*stage),
              static_cast<std::uint32_t>(20*(stage+1))}));
    }
    const auto first_state=[&](const serve::PrefillStateBinding& b) {
      return b.token_cache ? b.token_cache : static_cast<std::int64_t*>(b.layers[20].window);
    };
    serve::PrefillStateBinding published=records[0];
    bool external_busy=false,external_failed=false;
    port.set_binder([&](std::size_t slot,std::uint64_t generation) {
      check(!external_busy&&!external_failed);
      auto handle=session.conversation_state(slot).handle;
      check(handle.generation==generation); session.bind_state(handle); published=records.at(slot);
    });
    std::size_t state_operations=0;
    st::DeviceOps ops{
      [&](std::size_t n)->void* {++state_operations; return new unsigned char[n]();},
      [&](void* p){++state_operations; delete[] static_cast<unsigned char*>(p);},
      [&](void* to,const void* from,std::size_t n){++state_operations; std::memcpy(to,from,n);},
      [&](void* p,std::size_t n){++state_operations; std::memset(p,0,n);}, [&]{++state_operations;}};
    st::Config config; config.side_slots=0; config.aux_positions=0; config.checkpoints=2; config.aux_checkpoints=2;
    config.layout=mirage::experiments::deepseek_v41_state::layout_v41;
    st::SessionStates states(port,ops,config,&port);
    const auto scratch_pointer=port.states(0).back().device;
    *static_cast<std::int32_t*>(scratch_pointer)=123;
    const auto output_pointer=session.output(0).device;
    for(std::size_t slot=0;slot<count;++slot) {
      const auto before=platform->operations;
      const auto state_before=state_operations;
      const auto heap_before=heap_calls;
      states.select(slot);
      check(heap_calls==heap_before && state_operations==state_before);
      check(session.output(0).device==output_pointer && *static_cast<std::int32_t*>(scratch_pointer)==123);
      check(platform->operations==before && port.active()==slot && first_state(published)==first_state(records[slot]));
      check(port.states(slot).back().device==scratch_pointer);
      session.run(1); check(port.snapshot(slot).position==1 && first_state(published)[0]==1);
    }
    if(count>=3) {
      const auto incoming=states.active();
      std::array<serve::JointModelRow,2> rows{{{1,port.snapshot(1).generation,1,7},{0,port.snapshot(0).generation,1,9}}};
      const auto platform_before=platform->operations,state_before=state_operations,heap_before=heap_calls;
      external_busy=true;
      rejects([&]{port.bind(0,port.snapshot(0).generation);});
      rejects([&]{serve::finalize_joint_positions(external_busy,external_failed,false,states,session,rows);});
      check(external_busy&&states.active()==incoming&&port.snapshot(0).position==1);
      serve::finalize_joint_positions(external_busy,external_failed,true,states,session,rows);
      check(!external_busy&&!external_failed&&states.active()==incoming);
      check(port.snapshot(0).position==2&&port.snapshot(1).position==2);
      for(std::size_t slot=2;slot<count;++slot) check(port.snapshot(slot).position==1&&first_state(records[slot])[0]==1);
      check(platform_before==platform->operations&&state_before==state_operations);
      // Exception diagnostics may allocate, successful finalization itself may not.
      const auto final_heap=heap_calls;
      external_busy=true;rows[0].position=2;rows[1].position=2;
      serve::finalize_joint_positions(external_busy,external_failed,true,states,session,rows);
      check(heap_calls==final_heap&&heap_calls>=heap_before&&states.active()==incoming);
      check(port.snapshot(0).position==3&&port.snapshot(1).position==3);
    }
    states.open(1,st::CheckpointKind::turn);
    const auto before_open=platform->operations;
    rejects([&]{states.select(count>1?0:count);});
    check(platform->operations==before_open && port.active()==count-1);
    states.discard_open();
    auto old=port.snapshot(count-1).generation;
    states.reset(count-1,true);
    check(port.snapshot(count-1).generation!=old);
    rejects([&]{port.bind(count-1,old);});
    session.bind_state(session.conversation_state(0).handle);
    check(port.active()==0);
    rejects([&]{states.select(count>1?1:count);});
  }
  }
}
void canonical_environment_counts() {
  const char* original=std::getenv("MIRAGE_V41_RESIDENT_STATES");
  const std::optional<std::string> saved=original?std::optional<std::string>(original):std::nullopt;
  check(unsetenv("MIRAGE_V41_RESIDENT_STATES")==0);
  check(serve::resident_state_count()==0);
  for(unsigned count=0;count<=8;++count) {
    check(setenv("MIRAGE_V41_RESIDENT_STATES",std::to_string(count).c_str(),1)==0);
    check(serve::resident_state_count()==count);
  }
  for(const auto* value:{"","9","-1","+1"," 1","1 ","01","00","10","1\n"}) {
    check(setenv("MIRAGE_V41_RESIDENT_STATES",value,1)==0);
    rejects([]{serve::resident_state_count();});
  }
  if(saved) check(setenv("MIRAGE_V41_RESIDENT_STATES",saved->c_str(),1)==0);
  else check(unsetenv("MIRAGE_V41_RESIDENT_STATES")==0);
}
void admission() {
  Layout layout;
  st::Config config; config.side_slots=0; config.aux_positions=0;
  // KV2: every bank holds config.checkpoints; aux_checkpoints (side slots) is not counted.
  for(const std::size_t per_bank:{std::size_t{8},serve::resident_checkpoints_default}) {
    config.checkpoints=per_bank; config.aux_checkpoints=4;
    for(std::size_t count=1;count<=8;++count) {
      const auto expected=count*per_bank*5267456ULL;
      check(serve::admit_resident_checkpoints(layout.views,4096,count,config,expected)==expected);
      rejects([&]{serve::admit_resident_checkpoints(layout.views,4096,count,config,expected-1);});
    }
  }
  config.checkpoints=8;
  for(auto count:{0U,9U}) rejects([&]{serve::admit_resident_checkpoints(layout.views,4096,count,config,UINT64_MAX);});
  config.checkpoints=SIZE_MAX;
  rejects([&]{serve::admit_resident_checkpoints(layout.views,4096,4,config,UINT64_MAX);});
  config.checkpoints=8;
  char directory[]="/tmp/mirage-resident-binding-XXXXXX";
  check(mkdtemp(directory)!=nullptr);
  const auto manifest=std::filesystem::path(directory)/"activation.json";
  const auto budget=manifest.parent_path()/"memory-budget.json";
  const auto write=[&](const char* json) {std::ofstream out(budget); out<<json;};
  write(R"({"terms":[{"name":"runtime_state_bank","bytes":123}]})");
  check(serve::resident_budget_term(manifest,"runtime_state_bank")==123);
  rejects([&]{serve::resident_budget_term(manifest,"checkpoints");});
  write(R"({"terms":[{"name":"runtime_state_bank","bytes":123},{"name":"runtime_state_bank","bytes":123}]})");
  rejects([&]{serve::resident_budget_term(manifest,"runtime_state_bank");});
  for(const auto* value:{"-1","1.5","\"123\"","18446744073709551616"}) {
    std::ofstream out(budget); out<<"{\"terms\":[{\"name\":\"runtime_state_bank\",\"bytes\":"<<value<<"}]}";out.close();
    rejects([&]{serve::resident_budget_term(manifest,"runtime_state_bank");});
  }
  std::filesystem::remove_all(directory);
}
// Compile the actual gate specialization on the host as well as on native ARM.
template void serve::run_resident_gate<st::SessionStates>(
    mirage::tp2_serving::SessionReplica<st::SessionStates>&,std::uint64_t,
    mirage::tp2_serving::MemoryGuard*,std::ostream&,mirage::tp2_serving::SpeculationConfig);
int main() { try {
  for(int count : {1,2,3,4,5,6,7,8}) {
    std::vector<std::unique_ptr<Layout>> layouts;
    std::vector<serve::PrefillStateBinding> records;
    for(int s=0;s<count;++s) {
      layouts.push_back(std::make_unique<Layout>());
      auto& p=*layouts.back();
      records.push_back(serve::make_prefill_state_binding(p.views,4096));
      const auto& b=records.back();
      for(int l=0;l<40;++l) {
        auto prefix="state.layer."+std::to_string(l)+".";
        check(b.layers[l].window==p.get(prefix+"window_kv"));
        if(l>=2) {
          int source=l>=20?20:l>=14?14:l>=8?8:2;
          auto from="state.layer."+std::to_string(source)+".";
          check(b.layers[l].kv_cache==p.get(from+"compressed_kv"));
          check(b.layers[l].index_cache==p.get(from+"index_k"));
          check(b.layers[l].capacity==(l>=20?4096:2048));
        }
        check(bool(b.layers[l].kv_tail)==(l==2||l==8||l==14));
        check(bool(b.layers[l].score_tail)==(l==2||l==8||l==14));
      }
      b.token_cache[301]=s+1;
    }
    for(int s=0;s<count;++s) check(records[s].token_cache[301]==s+1);
    auto bad=layouts[0]->views;
    bad.erase(bad.begin()); rejects([&]{serve::make_prefill_state_binding(bad,4096);});
    bad=layouts[0]->views; bad[1].device=bad[2].device; rejects([&]{serve::make_prefill_state_binding(bad,4096);});
    bad=layouts[0]->views; bad[1].rows=64; rejects([&]{serve::make_prefill_state_binding(bad,4096);});
    bad=layouts[0]->views; bad[1].device=reinterpret_cast<void*>(UINTPTR_MAX-3); rejects([&]{serve::make_prefill_state_binding(bad,4096);});
    rejects([&]{serve::make_prefill_state_binding(layouts[0]->views,UINT64_MAX);});
  }
  canonical_environment_counts();
  native_port();
  admission();
  std::puts("resident binding PASS"); return 0;
} catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; } }

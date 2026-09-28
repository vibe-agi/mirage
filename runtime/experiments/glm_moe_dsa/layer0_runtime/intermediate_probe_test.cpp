// Synthetic external Plugin/device-copy seam; no model numerical emulation.
#include "intermediate_probe.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace p = mirage::experiments::layer0_intermediate_probe;
using namespace mirage;
namespace {
void require(bool ok, const char* reason) { if (!ok) throw std::runtime_error(reason); }
struct Copy { void* host; const void* device; std::size_t bytes; void* stream; };
std::vector<Copy> pending;
unsigned attempts{}, fail_at{};
bool copy_async(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  if (++attempts == fail_at) return false;
  pending.push_back({host, device, bytes, stream}); return true;
}
void drain() {
  for (const auto& copy : pending) std::memcpy(copy.host, copy.device, copy.bytes);
  pending.clear();
}
int launches{}, creates{}, destroys{};
std::int32_t status{};
bool validate(const ResidentNodeDescriptorV1*, const char**) { return true; }
void* create(const void* owner, const ResidentNodeDescriptorV1* const*, std::size_t, const char**) {
  ++creates; return const_cast<void*>(owner);
}
void destroy(void*) { ++destroys; }
std::int32_t launch(void*, const ResidentLaunchV1*) { ++launches; return status; }
const char* ids[]{"synthetic.intermediate.v1"};
const ResidentKernelPluginV1 delegate{kernel_plugin_abi_v1,"synthetic.intermediate",ids,1,
                                     validate,create,destroy,launch};

struct Fixture {
  alignas(256) std::array<std::byte, 83968> mla{};
  alignas(256) std::array<std::byte, 16896> index{};
  alignas(256) std::array<std::byte, 73728> query{};
  RuntimeTensorDescriptorV1 out{"activation.layer.0.normalized_q_c",4096,ScalarType::bf16,2,
                               {1,2048},{2048,1}};
  RuntimeTensorDescriptorV1 states[2]{
    {"state.layer.0.mla_cache",83968,ScalarType::uint8,3,{2,64,656},{41984,656,1}},
    {"state.layer.0.indexer_cache",16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}}};
  ResidentNodeDescriptorV1 node{"layer.0.norm_rope_cache","glm_moe_dsa.fused_norm_rope_cache.v1",
                               "sm_121",0,256,nullptr,5,&out,1,states,2,nullptr,5};
  void* outputs[1]{query.data()};
  void* mutable_state[2]{mla.data(),index.data()};
  ResidentLaunchV1 request{&node,nullptr,outputs,mutable_state,nullptr,nullptr,1,7,1,
                          reinterpret_cast<void*>(0x2000)};
};

struct FullFixture : Fixture {
  alignas(256) std::array<std::byte, 73728> full_query{};
  alignas(256) std::array<std::byte, 4096> index_query{};
  alignas(256) std::array<std::byte, 128> weights{};
  alignas(256) std::array<std::byte, 8192> selected{};
  alignas(256) std::array<std::byte, 65536> sparse_output{};
  alignas(256) std::array<std::byte, 2105856> workspace{};
  alignas(256) std::array<std::byte, 12288> hidden{}, dense{}, residual{};
  RuntimeTensorDescriptorV1 query_out[3]{
    {"activation.layer.0.mla_query",73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}},
    {"activation.layer.0.index_query_fp8",4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
    {"activation.layer.0.index_query_weight",128,ScalarType::fp32,2,{1,32},{32,1}}};
  RuntimeTensorDescriptorV1 selected_out{
    "activation.layer.0.selected_positions",8192,ScalarType::int32,2,{1,2048},{2048,1}};
  RuntimeTensorDescriptorV1 sparse_out{
    "activation.layer.0.latent_attention",65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}};
  RuntimeTensorDescriptorV1 hidden_view{
    "activation.embedding",12288,ScalarType::bf16,2,{1,6144},{6144,1}};
  ResidentNodeDescriptorV1 query_node{
    "layer.0.query_rope_quant","glm_moe_dsa.fused_query_rope_quant.v1","sm_121",0,256,
    nullptr,5,query_out,3,nullptr,0,nullptr,1};
  ResidentNodeDescriptorV1 selector_node{
    "layer.0.indexer_topk","glm_moe_dsa.sparse_indexer_topk.v1","sm_121",4608,256,
    nullptr,3,&selected_out,1,nullptr,0,nullptr,0};
  ResidentNodeDescriptorV1 sparse_node{
    "layer.0.sparse_attention","glm_moe_dsa.sparse_mla_attention.v1","sm_121",2105856,256,
    nullptr,3,&sparse_out,1,nullptr,0,nullptr,0};
  ResidentNodeDescriptorV1 hidden_node{
    "layer.0.input_residual_rmsnorm","glm_moe_dsa.initialize_residual_rmsnorm.v1","sm_121",0,256,
    &hidden_view,1,nullptr,0,nullptr,0,nullptr,0};
  ResidentNodeDescriptorV1 dense_node{
    "layer.0.dense_swiglu","glm_moe_dsa.fp8_dense_swiglu.v1","sm_121",0,256,
    nullptr,0,&hidden_view,1,nullptr,0,nullptr,0};
  ResidentNodeDescriptorV1 residual_node{
    "layer.0.post_attention_residual_rmsnorm","glm_moe_dsa.post_attention_residual_rmsnorm.v1",
    "sm_121",0,256,nullptr,0,nullptr,0,&hidden_view,1,nullptr,0};
  void* query_outputs[3]{full_query.data(),index_query.data(),weights.data()};
  void* selected_outputs[1]{selected.data()};
  void* sparse_outputs[1]{sparse_output.data()};
  const void* hidden_inputs[1]{hidden.data()};
  void* dense_outputs[1]{dense.data()};
  void* residual_states[1]{residual.data()};
  ResidentLaunchV1 query_request{
    &query_node,nullptr,query_outputs,nullptr,nullptr,nullptr,1,7,1,reinterpret_cast<void*>(0x2000)};
  ResidentLaunchV1 selector_request{
    &selector_node,nullptr,selected_outputs,nullptr,nullptr,workspace.data(),1,7,1,
    reinterpret_cast<void*>(0x2000)};
  ResidentLaunchV1 sparse_request{
    &sparse_node,nullptr,sparse_outputs,nullptr,nullptr,workspace.data(),1,7,1,
    reinterpret_cast<void*>(0x2000)};
  ResidentLaunchV1 hidden_request{
    &hidden_node,hidden_inputs,nullptr,nullptr,nullptr,nullptr,1,7,1,reinterpret_cast<void*>(0x2000)};
  ResidentLaunchV1 dense_request{
    &dense_node,nullptr,dense_outputs,nullptr,nullptr,nullptr,1,7,1,reinterpret_cast<void*>(0x2000)};
  ResidentLaunchV1 residual_request{
    &residual_node,nullptr,nullptr,residual_states,nullptr,nullptr,1,7,1,reinterpret_cast<void*>(0x2000)};
  void position(std::uint64_t value) {
    for (auto* r : {&request,&query_request,&selector_request,&sparse_request,
                    &hidden_request,&dense_request,&residual_request}) r->position = value;
  }
  void pattern(std::uint64_t position) {
    query.fill(std::byte{0x11}); mla.fill(std::byte{0x12}); index.fill(std::byte{0x13});
    full_query.fill(std::byte{0x21}); index_query.fill(std::byte{0x22}); weights.fill(std::byte{0x23});
    selected.fill(std::byte{0x24}); sparse_output.fill(std::byte{0x25});
    hidden.fill(std::byte{0x31}); dense.fill(std::byte{0x32}); residual.fill(std::byte{0x33});
    workspace.fill(std::byte{0xee});
    std::fill_n(workspace.data(),4*(position+1),std::byte{0x26});
    const auto length = static_cast<std::uint32_t>(position+1);
    std::memcpy(workspace.data()+4504,&length,4);
  }
  void sparse_pattern(std::uint64_t position) {
    workspace.fill(std::byte{0xee});
    for (std::size_t head=0;head<64;++head)
      std::fill_n(workspace.data()+head*32768,1024,std::byte(0x40+head));
    std::fill_n(workspace.data()+2097152,8192,std::byte{0x27});
    std::fill_n(workspace.data()+2105344,256,std::byte{0x28});
    const auto length = static_cast<std::uint32_t>(position+1);
    std::memcpy(workspace.data()+2105600,&length,4);
  }
};

struct Observer {
  std::unique_ptr<FullFixture> f{std::make_unique<FullFixture>()};
  std::vector<std::byte> host = std::vector<std::byte>(p::snapshot_bytes);
  std::shared_ptr<p::Probe> probe = std::make_shared<p::Probe>(host,&copy_async);
  ResidentKernelBinding binding = p::observe(delegate,std::make_shared<const int>(9),probe);
  void* instance{};
  Observer() {
    require(pending.empty(),"previous owner destroyed before drain");
    attempts=0; fail_at=0; status=0;
    const ResidentNodeDescriptorV1* nodes[]{&f->node};
    instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
    require(instance!=nullptr,"observer creation failed");
  }
  ~Observer() { drain(); binding.plugin.destroy(instance); }
  std::int32_t run(const ResidentLaunchV1& request) {
    return binding.plugin.launch(instance,&request);
  }
  void start(std::uint64_t position) {
    f->position(position); f->pattern(position);
    require(probe->begin(position),"cannot begin selected frame");
  }
  void complete(std::uint64_t position) {
    for (auto* request : {&f->hidden_request,&f->request,&f->query_request,&f->selector_request}) {
      require(run(*request)==0,"external delegate/capture failed"); drain();
    }
    f->sparse_pattern(position);
    require(run(f->sparse_request)==0,"sparse capture failed"); drain();
    // Runtime reuses the same workspace at the following node. Observations
    // must already be on that stream before its completion event is drained.
    f->workspace.fill(std::byte{0xee});
    for (auto* request : {&f->residual_request,&f->dense_request}) {
      require(run(*request)==0,"legacy capture failed"); drain();
    }
    require(probe->finish(),"complete frame rejected");
  }
};
bool filled(const std::vector<std::byte>& host,std::size_t offset,std::size_t bytes,std::byte value) {
  return std::all_of(host.begin()+offset,host.begin()+offset+bytes,[value](auto b){return b==value;});
}

void full_selected_frames_copy_only_defined_private_workspace_spans() {
  Observer observer;
  for (const auto position : {1U,63U,64U}) {
    observer.start(position);
    const auto before=launches;
    observer.complete(position);
    const auto& host=observer.host;
    require(launches==before+7,"delegate called other than once per node");
    require(filled(host,0,12288,std::byte{0x31}) && filled(host,12288,12288,std::byte{0x32}) &&
            filled(host,24576,12288,std::byte{0x33}) && filled(host,36864,83968,std::byte{0x12}) &&
            filled(host,120832,16896,std::byte{0x13}) && filled(host,137728,8192,std::byte{0x24}),
            "composed six-state prefix changed");
    require(filled(host,145920,4096,std::byte{0x11}) && filled(host,150016,73728,std::byte{0x21}) &&
            filled(host,223744,4096,std::byte{0x22}) && filled(host,227840,128,std::byte{0x23}),
            "full query or indexed query layout changed");
    require(filled(host,227968,4*(position+1),std::byte{0x26}) &&
            filled(host,227968+4*(position+1),260-4*(position+1),std::byte{0}),
            "undefined logits padding copied instead of zeroed");
    for (std::size_t head=0;head<64;++head)
      require(filled(host,228228+head*1024,1024,std::byte(0x40+head)),
              "active split was not packed by physical per-head stride");
    require(filled(host,293764,8192,std::byte{0x27}) && filled(host,301956,65536,std::byte{0x25}) &&
            filled(host,367492,256,std::byte{0x28}),"defined sparse outputs differ");
    std::uint32_t selector_length{},sparse_length{};
    std::memcpy(&selector_length,host.data()+367748,4);
    std::memcpy(&sparse_length,host.data()+367752,4);
    require(selector_length==position+1 && sparse_length==position+1,"runtime lengths differ");
  }
}

void ordinary_positions_keep_the_original_six_state_frame() {
  Observer observer;
  std::size_t total{};
  for (std::uint64_t position=0;position<65;++position) {
    total+=p::frame_bytes(position);
    if (position==1 || position==63 || position==64) continue;
    observer.start(position);
    // New sources can even be absent: the nonselected path must not inspect or
    // copy them. Actual Plugins still own validation of their own launch.
    observer.f->outputs[0]=nullptr;
    observer.f->query_outputs[0]=nullptr;
    observer.f->sparse_request.workspace=nullptr;
    const auto before=attempts;
    observer.complete(position);
    require(attempts-before==6 && p::frame_bytes(position)==145920,
            "ordinary position gained an intermediate copy");
    require(filled(observer.host,145920,p::snapshot_bytes-145920,std::byte{0}),
            "ordinary position exposed stale intermediate bytes");
  }
  require(total==10150308 && p::snapshot_bytes==367756,"frozen sequence size differs");
}

template <class Change>
void rejected_before_real_delegate(Change change) {
  Observer observer;
  observer.start(1);
  const auto& request=change(*observer.f);
  const auto before=launches;
  require(observer.run(request)==static_cast<std::int32_t>(KernelStatusV1::invalid_launch),
          "invalid observation contract was not rejected");
  require(launches==before && pending.empty() && attempts==0,
          "invalid source reached the real delegate or queued a copy");
  require(!observer.probe->finish() && !observer.probe->begin(1),
          "rejected frame could finish or be reused");
}

void copied_source_contracts_are_checked_before_delegating() {
  rejected_before_real_delegate([](auto& f)->auto& {f.out.bytes=4095;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.shape[0]=2;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.element_strides[0]=1;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.shape[3]=1;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.rank=3;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.dtype=ScalarType::fp16;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.out.buffer_id="wrong";return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.outputs[0]=nullptr;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.outputs[0]=f.query.data()+1;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {
    f.outputs[0]=reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{15});
    return f.request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {f.node.target_sm="sm_120";return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.node.kernel_id="wrong";return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.node.operation_id="layer.1.norm_rope_cache";return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.node.input_count=4;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.node.resident_operand_count=4;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.request.position=0;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.request.tokens=2;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.request.stream=nullptr;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {f.request.descriptor=nullptr;return f.request;});
  rejected_before_real_delegate([](auto& f)->auto& {
    f.query_out[2].element_strides[0]=1;return f.query_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.query_outputs[1]=f.full_query.data()+16;return f.query_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.selector_node.workspace_bytes=4516;return f.selector_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.selector_node.workspace_alignment=16;return f.selector_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.sparse_node.workspace_bytes=2105604;return f.sparse_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.sparse_request.workspace=nullptr;return f.sparse_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.sparse_request.workspace=f.workspace.data()+16;return f.sparse_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.sparse_request.workspace=reinterpret_cast<void*>(
      std::numeric_limits<std::uintptr_t>::max()&~std::uintptr_t{255});
    return f.sparse_request;
  });
  rejected_before_real_delegate([](auto& f)->auto& {
    f.sparse_outputs[0]=f.workspace.data();return f.sparse_request;
  });
}

void host_overlap_duplicate_stream_session_and_position_fail_closed() {
  {
    Observer observer; observer.start(1);
    observer.f->outputs[0]=observer.host.data();
    const auto before=launches;
    require(observer.run(observer.f->request)!=0 && launches==before && pending.empty(),
            "snapshot was allowed to alias an observed device source");
  }
  for (const auto mutation : {0,1,2,3}) {
    Observer observer; observer.start(1);
    require(observer.run(observer.f->request)==0,"initial norm observation failed"); drain();
    auto& request=observer.f->query_request;
    if (mutation==0) request.session_id=8;
    if (mutation==1) request.stream=reinterpret_cast<void*>(0x3000);
    if (mutation==2) request.position=63;
    const auto before=launches;
    require(observer.run(mutation==3?observer.f->request:request)!=0 &&
            launches==before && pending.empty(),"frame ownership/duplicate guard failed");
    require(!observer.probe->finish() && !observer.probe->begin(1),"invalid frame reused");
  }
  {
    Observer observer; observer.start(63);
    require(observer.run(observer.f->query_request)==0,"initial query observation failed"); drain();
    const auto before=launches;
    require(observer.run(observer.f->query_request)!=0 && launches==before && pending.empty(),
            "duplicate extra-only role was accepted");
  }
  {
    Observer observer; observer.start(64);
    for (auto* request : {&observer.f->hidden_request,&observer.f->request,
                         &observer.f->selector_request,&observer.f->residual_request,
                         &observer.f->dense_request}) {
      require(observer.run(*request)==0,"legacy six-role prefix failed"); drain();
    }
    require(!observer.probe->finish(),"six states alone incorrectly qualified a selected frame");
  }
  Observer observer;
  require(!observer.probe->begin(65) && !observer.probe->begin(128) && observer.probe->begin(64),
          "bounded probe accepted an unqualified position");
  require(!observer.probe->begin(63),"active frame was overwritten");
}

void partial_copies_and_real_delegate_failure_poison_the_entire_frame() {
  {
    Observer observer; observer.start(1);
    status=static_cast<std::int32_t>(KernelStatusV1::launch_failure);
    const auto before=launches;
    require(observer.run(observer.f->request)==status && launches==before+1 && attempts==0,
            "failed real delegate caused an observation or repeat launch");
    require(!observer.probe->finish() && !observer.probe->begin(1),"delegate failure not terminal");
  }
  {
    Observer observer; observer.start(1); fail_at=2;
    require(observer.run(observer.f->request)==static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
            pending.size()==1,"partial legacy copy was not retained");
    drain();
    require(filled(observer.host,36864,83968,std::byte{0x12}) &&
            filled(observer.host,145920,4096,std::byte{0}) && !observer.probe->finish(),
            "legacy failure advanced into new copies or was accepted");
  }
  for (const auto failure : {1U,4U,64U,65U,68U}) {
    Observer observer; observer.start(1); observer.f->sparse_pattern(1); fail_at=failure;
    const auto before=launches;
    require(observer.run(observer.f->sparse_request)==
              static_cast<std::int32_t>(KernelStatusV1::launch_failure) && launches==before+1 &&
            pending.size()==failure-1,"partial sparse copies were discarded or delegate repeated");
    require(!observer.probe->finish() && !observer.probe->begin(1),
            "copy failure allowed incomplete acceptance or early storage reuse");
    drain();
    if (failure>1) require(filled(observer.host,228228,1024,std::byte{0x40}),
                           "queued first-head observation did not survive until drain");
    require(!observer.probe->finish(),"draining incorrectly recovered a poisoned frame");
  }
}

template <class Call>
void invalid_argument(Call call) {
  bool rejected=false;
  try {call();} catch (const std::invalid_argument&) {rejected=true;}
  require(rejected,"invalid owner/constructor was accepted");
}
void storage_and_activation_owners_are_required_and_retained() {
  std::vector<std::byte> bytes(p::snapshot_bytes);
  invalid_argument([&]{p::Probe probe{std::span<std::byte>{bytes}.first(bytes.size()-1),&copy_async};});
  invalid_argument([&]{p::Probe probe(bytes,nullptr);});
  // A span must itself describe a valid range before crossing this seam.
  // Device-address wrap is tested separately using raw launch pointers.
  invalid_argument([&]{p::Probe probe{std::span<std::byte>{},&copy_async};});
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  auto owner=std::make_shared<const int>(17);
  invalid_argument([&]{p::observe(delegate,{},probe);});
  invalid_argument([&]{p::observe(delegate,owner,{});});
  auto missing_callback=delegate; missing_callback.launch=nullptr;
  invalid_argument([&]{p::observe(missing_callback,owner,probe);});
  auto wrong_abi=delegate; wrong_abi.abi_version=2;
  invalid_argument([&]{p::observe(wrong_abi,owner,probe);});
  std::shared_ptr<const void> no_owner(std::shared_ptr<const void>{},owner.get());
  invalid_argument([&]{p::observe(delegate,no_owner,probe);});
  std::shared_ptr<p::Probe> no_probe_owner(std::shared_ptr<p::Probe>{},probe.get());
  invalid_argument([&]{p::observe(delegate,owner,no_probe_owner);});
  std::weak_ptr<const int> weak_owner=owner;
  std::weak_ptr<p::Probe> weak_probe=probe;
  auto binding=p::observe(delegate,owner,probe);
  invalid_argument([&]{p::observe(binding.plugin,owner,probe);});
  std::vector<std::byte> state_bytes(mirage::experiments::layer0_state_probe::snapshot_bytes);
  auto old_probe=std::make_shared<mirage::experiments::layer0_state_probe::Probe>(state_bytes,&copy_async);
  auto old_binding=mirage::experiments::layer0_state_probe::observe(delegate,owner,old_probe);
  invalid_argument([&]{p::observe(old_binding.plugin,owner,probe);});
  old_binding={};
  const auto before_create=creates,before_destroy=destroys;
  const auto plugin=binding.plugin;
  const ResidentNodeDescriptorV1* nodes[]{nullptr};
  void* instance=plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && creates==before_create+1,"delegate creation not exactly once");
  binding={}; owner.reset(); probe.reset();
  require(!weak_owner.expired() && !weak_probe.expired(),"instance dropped activation/probe owners");
  plugin.destroy(instance);
  require(weak_owner.expired() && weak_probe.expired() && destroys==before_destroy+1,
          "destroy failed to release retained owners exactly once");
}

void selected_frame_composes_the_old_cache_captures_and_new_normalized_query() {
  std::vector<std::byte> bytes(p::snapshot_bytes);
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  auto binding=p::observe(delegate,std::make_shared<const int>(9),probe);
  auto f=std::make_unique<Fixture>();
  const ResidentNodeDescriptorV1* nodes[]{&f->node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && probe->begin(1),"cannot begin intermediate frame");
  f->query.fill(std::byte{0x37}); f->mla.fill(std::byte{0x41}); f->index.fill(std::byte{0x53});
  const auto before=launches;
  require(binding.plugin.launch(instance,&f->request)==0 && launches==before+1,
          "must execute real delegate once");
  require(pending.size()==3 && bytes[145920]==std::byte{0},"copy became visible before drain");
  drain();
  require(bytes[36864]==std::byte{0x41} && bytes[120832]==std::byte{0x53} &&
          std::all_of(bytes.begin()+145920,bytes.begin()+150016,
                      [](auto b){return b==std::byte{0x37};}),"old/new role offset differs");
  require(!probe->finish(),"partial intermediate frame accepted");
  binding.plugin.destroy(instance);
}
}
int main() {
  try {
    pending.reserve(256);
    const std::pair<const char*,void(*)()> tests[]{
      {"composition",&selected_frame_composes_the_old_cache_captures_and_new_normalized_query},
      {"defined workspace spans",&full_selected_frames_copy_only_defined_private_workspace_spans},
      {"ordinary positions",&ordinary_positions_keep_the_original_six_state_frame},
      {"prelaunch rejection",&copied_source_contracts_are_checked_before_delegating},
      {"ownership and duplicate roles",&host_overlap_duplicate_stream_session_and_position_fail_closed},
      {"partial failures",&partial_copies_and_real_delegate_failure_poison_the_entire_frame},
      {"storage and activation lifetime",&storage_and_activation_owners_are_required_and_retained}};
    for (const auto& [name,test] : tests) {test(); std::cout << "PASS " << name << '\n';}
    std::cout << "7 intermediate observation contract tests passed\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}

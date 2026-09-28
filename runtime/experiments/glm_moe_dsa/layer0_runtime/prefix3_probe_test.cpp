// External Plugin + asynchronous device-copy seam, no numerical emulation.
#include "prefix3_probe.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

// External allocation seam: every heap allocation is forbidden in the
// already-created observer's begin/60 launches/drain/finish interval.
bool forbid_prefix3_heap{};
void* operator new(std::size_t bytes) {
  if (forbid_prefix3_heap) throw std::bad_alloc();
  if (auto* p=std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes,std::align_val_t alignment) {
  if (forbid_prefix3_heap) throw std::bad_alloc();
  void* p{};
  if (::posix_memalign(&p,static_cast<std::size_t>(alignment),bytes ? bytes : 1)==0) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes,std::align_val_t alignment) { return ::operator new(bytes,alignment); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
void operator delete(void* p,std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p,std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p,std::size_t,std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t,std::align_val_t) noexcept { std::free(p); }

namespace p=mirage::experiments::prefix3_probe;
using namespace mirage;
namespace {
void require(bool value,const char* message) { if (!value) throw std::runtime_error(message); }
struct Command { void* dst; const void* src; std::size_t bytes; std::byte fill; void* stream; };
std::array<Command,1024> queue{};
std::size_t queued{}, copy_attempts{}, fail_copy_at{};
bool enqueue_copy(void* dst,const void* src,std::size_t bytes,void* stream) noexcept {
  if (++copy_attempts==fail_copy_at || queued==queue.size()) return false;
  queue[queued++]={dst,src,bytes,{},stream}; return true;
}
void enqueue_fill(void* dst,std::size_t bytes,std::byte fill,void* stream) {
  require(queued<queue.size(),"fake external stream capacity exceeded");
  queue[queued++]={dst,nullptr,bytes,fill,stream};
}
void drain() {
  for (std::size_t i=0;i<queued;++i) {
    const auto& q=queue[i];
    if (q.src) std::memcpy(q.dst,q.src,q.bytes);
    else std::memset(q.dst,std::to_integer<int>(q.fill),q.bytes);
  }
  queued=0;
}
struct External { unsigned launches{}, creates{}, destroys{}; };
bool validate(const ResidentNodeDescriptorV1*,const char**) { return true; }
void* create(const void* owner,const ResidentNodeDescriptorV1* const*,std::size_t,const char**) {
  auto* result=const_cast<External*>(static_cast<const External*>(owner)); ++result->creates; return result;
}
void destroy(void* owner) { ++static_cast<External*>(owner)->destroys; }
std::int32_t launch(void* owner,const ResidentLaunchV1* r) {
  ++static_cast<External*>(owner)->launches;
  if (std::strcmp(r->descriptor->operation_id,"layer.0.input_residual_rmsnorm")==0)
    enqueue_fill(r->mutable_state[0],12288,std::byte{0x77},r->stream);
  return 0;
}
const char* ids[]{"external.prefix3.v1"};
const ResidentKernelPluginV1 external{1,"external.prefix3",ids,1,validate,create,destroy,launch};
RuntimeTensorDescriptorV1 hidden(const char* id) {
  return {id,12288,ScalarType::bf16,2,{1,6144},{6144,1}};
}
bool filled(const std::vector<std::byte>& host,std::size_t offset,std::size_t size,std::byte value) {
  return std::all_of(host.begin()+offset,host.begin()+offset+size,[value](auto b){return b==value;});
}

void residual_input_is_copied_before_the_in_place_native_update() {
  std::vector<std::byte> host(p::frame_bytes,std::byte{0xee});
  auto probe=std::make_shared<p::Probe>(host,&enqueue_copy);
  auto owner=std::make_shared<External>();
  auto binding=p::observe(external,owner,probe);
  alignas(256) std::array<std::byte,12288> input{},residual{},output{};
  alignas(256) std::array<std::byte,8> token{};
  alignas(256) std::array<std::byte,256> operand{};
  input.fill(std::byte{0x31}); residual.fill(std::byte{0});
  RuntimeTensorDescriptorV1 token_view{"input.token_ids",8,ScalarType::int64,1,{1},{1}};
  auto input_view=hidden("activation.embedding");
  auto output_view=hidden("activation.layer.0.attention_input");
  auto state_view=hidden("state.residual");
  ResidentOperandDescriptorV1 weight{"resident.test.weight",0,256,ScalarType::bf16,1,{128},{1}};
  ResidentNodeDescriptorV1 embedding{"model.embedding","glm_moe_dsa.embedding.v1","sm_121",0,256,
      &token_view,1,&input_view,1,nullptr,0,&weight,1};
  ResidentNodeDescriptorV1 norm{"layer.0.input_residual_rmsnorm","glm_moe_dsa.initialize_residual_rmsnorm.v1",
      "sm_121",0,256,&input_view,1,&output_view,1,&state_view,1,&weight,1};
  const void* token_ptr[]{token.data()};
  const void* input_ptr[]{input.data()};
  const void* operands[]{operand.data()};
  void* embedding_ptr[]{input.data()};
  void* output_ptr[]{output.data()};
  void* residual_ptr[]{residual.data()};
  auto* stream=reinterpret_cast<void*>(0x1000);
  ResidentLaunchV1 e{&embedding,token_ptr,embedding_ptr,nullptr,operands,nullptr,1,7,0,stream};
  ResidentLaunchV1 n{&norm,input_ptr,output_ptr,residual_ptr,operands,nullptr,1,7,0,stream};
  const ResidentNodeDescriptorV1* nodes[]{&embedding,&norm};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,2,nullptr);
  require(instance!=nullptr && probe->begin(),"observer activation failed");
  require(binding.plugin.launch(instance,&e)==0 && binding.plugin.launch(instance,&n)==0,"launch rejected");
  drain();
  binding.plugin.destroy(instance);
  require(filled(host,0,12288,std::byte{0x31}),"input hidden was not observed");
  require(filled(host,p::roles[27].offset,12288,std::byte{0}),"PRE residual captured after mutation");
  require(residual[0]==std::byte{0x77} && owner->launches==2 && owner->destroys==1,
      "observation skipped or duplicated real native execution");
  require(!probe->finish(),"partial Plan was accepted");
}

struct Memory {
  std::size_t size;
  std::byte* data;
  explicit Memory(std::size_t bytes):size(bytes),data(static_cast<std::byte*>(
      ::operator new(bytes,std::align_val_t{256}))) { std::memset(data,0,size); }
  ~Memory() { ::operator delete(data,std::align_val_t{256}); }
  Memory(const Memory&)=delete;
  Memory& operator=(const Memory&)=delete;
};
struct Buffer {
  RuntimeTensorDescriptorV1 view;
  Memory memory;
  explicit Buffer(RuntimeTensorDescriptorV1 v):view(v),memory(v.bytes) {}
};
struct Node {
  std::string name,kernel;
  std::vector<RuntimeTensorDescriptorV1> inputs,outputs,states;
  std::vector<ResidentOperandDescriptorV1> operands;
  std::vector<const void*> input_ptrs,operand_ptrs;
  std::vector<void*> output_ptrs,state_ptrs;
  ResidentNodeDescriptorV1 descriptor{};
  ResidentLaunchV1 request{};
};
struct FullExternal {
  p::Probe* probe{};
  std::array<std::int32_t,8> route_ids{0,1,2,3,4,5,6,7};
  unsigned step{},resident_calls{},routed_calls{},creates{},destroys{},node_validations{};
  bool wrong_instance{},fail_create{};
  int failure_at{-1},shared_mode{};
  p::Probe* alternate_probe{};
};
bool validate_package(const PackageKernelDescriptor*,const char**) { return true; }
void* full_create(const void* input,const ResidentNodeDescriptorV1* const*,std::size_t,const char**) {
  auto* owner=const_cast<FullExternal*>(static_cast<const FullExternal*>(input));
  ++owner->creates; return owner->fail_create ? nullptr : owner;
}
void* routed_create(const void* input,const PackageKernelDescriptor*,const char**) {
  return full_create(input,nullptr,0,nullptr);
}
void full_destroy(void* input) { ++static_cast<FullExternal*>(input)->destroys; }
FullExternal* expected_external{};
bool routed_validate_node(void* input,const ResidentNodeDescriptorV1*,const RoutedDomainDescriptorV1*,const char**) {
  if (input!=expected_external) { expected_external->wrong_instance=true; return false; }
  ++expected_external->node_validations; return true;
}
std::int32_t full_launch(void* input,const ResidentLaunchV1* r) {
  auto& owner=*static_cast<FullExternal*>(input);
  const auto step=owner.step++;
  ++owner.resident_calls;
  for (std::size_t i=0;i<r->descriptor->output_count;++i) {
    if (step==54 && i==0) {
      if (!enqueue_copy(r->outputs[i],owner.route_ids.data(),32,r->stream)) return 3;
    } else enqueue_fill(r->outputs[i],r->descriptor->outputs[i].bytes,
                        std::byte(step==56 ? 0x6a : step+1),r->stream);
  }
  for (std::size_t i=0;i<r->descriptor->mutable_state_count;++i)
    enqueue_fill(r->mutable_state[i],r->descriptor->mutable_state[i].bytes,
                 std::byte(0x80+step),r->stream);
  if (step==56) {
    if (owner.shared_mode!=5) {
      const void* source=owner.shared_mode==1 ? r->inputs[1] : r->outputs[0];
      void* stream=owner.shared_mode==3 ? reinterpret_cast<void*>(0x2000) : r->stream;
      auto* observer=owner.shared_mode==6 ? owner.alternate_probe : owner.probe;
      if (!p::shared_callback(observer,source,owner.shared_mode==2 ? 12286 : 12288,stream)) return 3;
      if (owner.shared_mode==4 && !p::shared_callback(observer,source,12288,stream)) return 3;
    }
    enqueue_fill(r->outputs[0],12288,std::byte{0x7b},r->stream);
  }
  return owner.failure_at==static_cast<int>(step) ? 17 : 0;
}
std::int32_t routed_launch(void* input,const RoutedExpertLaunchV1* r) {
  auto& owner=*static_cast<FullExternal*>(input);
  ++owner.routed_calls; ++owner.step;
  enqueue_fill(r->outputs[0],12288,std::byte{0x38},r->stream);
  return owner.failure_at==55 ? 17 : 0;
}
const ResidentKernelPluginV1 full_external{1,"external.prefix3",ids,1,validate,full_create,full_destroy,full_launch};
const RoutedExpertKernelPluginV1 routed_external{
    1,"external.routed",ids,1,validate_package,routed_create,full_destroy,routed_validate_node,routed_launch};

struct FullFixture {
  std::vector<std::byte> host=std::vector<std::byte>(p::frame_bytes,std::byte{0xee});
  std::shared_ptr<p::Probe> probe=std::make_shared<p::Probe>(host,&enqueue_copy);
  std::shared_ptr<FullExternal> external=std::make_shared<FullExternal>();
  std::map<std::string,std::unique_ptr<Buffer>> buffers;
  std::vector<std::unique_ptr<Node>> nodes;
  Memory workspace{33554944},operand{256},blocks{8*4096};
  ResidentKernelBinding resident=p::observe(full_external,external,probe);
  RoutedExpertKernelBinding routed=p::observe_routed(routed_external,external,probe);
  void* resident_instance{};
  void* routed_instance{};
  RoutedDomainDescriptorV1 domain{3,0,256,8};
  std::array<RoutedExpertBindingV1,8> routes{};
  RoutedExpertLaunchV1 routed_request{};

  Buffer& buffer(const std::string& name) {
    auto [it,inserted]=buffers.try_emplace(name);
    if (inserted) {
      auto view=hidden(it->first.c_str());
      if (name=="input.token_ids" || name=="input.positions" || name=="output.greedy_token")
        view={it->first.c_str(),8,ScalarType::int64,1,{1},{1}};
      else if (name.ends_with(".mla_cache"))
        view={it->first.c_str(),83968,ScalarType::uint8,3,{2,64,656},{41984,656,1}};
      else if (name.ends_with(".indexer_cache"))
        view={it->first.c_str(),16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}};
      else if (name.ends_with(".selected_positions"))
        view={it->first.c_str(),8192,ScalarType::int32,2,{1,2048},{2048,1}};
      else if (name.ends_with(".route_ids"))
        view={it->first.c_str(),32,ScalarType::int32,2,{1,8},{8,1}};
      else if (name.ends_with(".route_weights"))
        view={it->first.c_str(),32,ScalarType::fp32,2,{1,8},{8,1}};
      else if (name=="output.logits")
        view={it->first.c_str(),309760,ScalarType::bf16,2,{1,154880},{154880,1}};
      it->second=std::make_unique<Buffer>(view);
    }
    return *it->second;
  }
  void add(std::string name,std::string kernel,std::vector<std::string> inputs,
           std::vector<std::string> outputs,std::vector<std::string> states,
           std::size_t operand_count,std::size_t workspace_bytes) {
    auto n=std::make_unique<Node>(); n->name=std::move(name); n->kernel="glm_moe_dsa."+kernel+".v1";
    for (const auto& id:inputs) { auto& b=buffer(id); n->inputs.push_back(b.view); n->input_ptrs.push_back(b.memory.data); }
    for (const auto& id:outputs) { auto& b=buffer(id); n->outputs.push_back(b.view); n->output_ptrs.push_back(b.memory.data); }
    for (const auto& id:states) { auto& b=buffer(id); n->states.push_back(b.view); n->state_ptrs.push_back(b.memory.data); }
    for (std::size_t i=0;i<operand_count;++i) {
      n->operands.push_back({"external.fixture.operand",0,256,ScalarType::bf16,1,{128},{1}});
      n->operand_ptrs.push_back(operand.data);
    }
    n->descriptor={n->name.c_str(),n->kernel.c_str(),"sm_121",workspace_bytes,256,
      n->inputs.data(),n->inputs.size(),n->outputs.data(),n->outputs.size(),
      n->states.data(),n->states.size(),n->operands.data(),n->operands.size()};
    n->request={&n->descriptor,n->input_ptrs.data(),n->output_ptrs.data(),n->state_ptrs.data(),
        n->operand_ptrs.data(),workspace_bytes ? workspace.data : nullptr,1,7,0,reinterpret_cast<void*>(0x1000)};
    nodes.push_back(std::move(n));
  }
  FullFixture() {
    require(queued==0,"previous stream was not drained"); copy_attempts=0; fail_copy_at=0;
    external->probe=probe.get(); expected_external=external.get();
    add("model.embedding","embedding",{"input.token_ids"},{"activation.embedding"},{},1,0);
    for (int layer=0;layer<4;++layer) {
      const auto l="layer."+std::to_string(layer)+".";
      const auto a="activation."+l;
      const auto s="state."+l;
      const auto prev=layer ? "activation.layer."+std::to_string(layer-1)+".ffn_output" : "activation.embedding";
      add(l+"input_residual_rmsnorm",layer ? "input_residual_rmsnorm" : "initialize_residual_rmsnorm",
          {prev},{a+"attention_input"},{"state.residual"},1,0);
      add(l+"qkv_a","fp8_qkv_a",{a+"attention_input"},{a+"q_c",a+"kv_c",a+"k_pe"},{},2,32768);
      if (layer<3) add(l+"full_indexer_kw","full_indexer_kw",{a+"attention_input"},{a+"index_k",a+"index_weights"},{},1,33554944);
      std::vector<std::string> norm_inputs{a+"q_c",a+"kv_c",a+"k_pe","input.positions"};
      std::vector<std::string> norm_states{s+"mla_cache"};
      if (layer<3) { norm_inputs.push_back(a+"index_k"); norm_states.push_back(s+"indexer_cache"); }
      add(l+"norm_rope_cache","fused_norm_rope_cache",norm_inputs,{a+"normalized_q_c"},norm_states,layer<3 ? 5 : 3,0);
      add(l+"q_b","fp8_q_b",{a+"normalized_q_c"},{a+"q"},{},2,2112);
      add(l+"q_latent","q_latent_bmm",{a+"q"},{a+"q_latent"},{},1,33554432);
      if (layer<3) add(l+"indexer_q_b","fp8_indexer_q_b",{a+"normalized_q_c"},{a+"raw_index_query"},{},2,2112);
      std::vector<std::string> query_inputs{a+"q",a+"q_latent","input.positions"};
      std::vector<std::string> query_outputs{a+"mla_query"};
      if (layer<3) {
        query_inputs.insert(query_inputs.end(),{a+"raw_index_query",a+"index_weights"});
        query_outputs.insert(query_outputs.end(),{a+"index_query_fp8",a+"index_query_weight"});
      }
      add(l+"query_rope_quant","fused_query_rope_quant",query_inputs,query_outputs,{},1,0);
      if (layer<3) add(l+"indexer_topk","sparse_indexer_topk",{a+"index_query_fp8",a+"index_query_weight",s+"indexer_cache"},
                       {a+"selected_positions"},{},0,4608);
      add(l+"sparse_attention","sparse_mla_attention",{a+"mla_query",s+"mla_cache",
          layer<3 ? a+"selected_positions" : "activation.layer.2.selected_positions"},{a+"latent_attention"},{},0,2105856);
      add(l+"value_latent","value_latent_bmm",{a+"latent_attention"},{a+"attention_value"},{},1,33554432);
      add(l+"attention_output","fp8_attention_output",{a+"attention_value"},{a+"attention_output"},{},2,16896);
      add(l+"post_attention_residual_rmsnorm","post_attention_residual_rmsnorm",{a+"attention_output"},{a+"ffn_input"},{"state.residual"},1,0);
      if (layer<3) add(l+"dense_swiglu","fp8_dense_swiglu",{a+"ffn_input"},{a+"ffn_output"},{},4,92928);
      else {
        add(l+"router_gate","router_gate_fp32",{a+"ffn_input"},{a+"router_logits"},{},1,0);
        add(l+"router_topk","router_sigmoid_noaux_topk",{a+"router_logits"},{a+"route_ids",a+"route_weights"},{},1,0);
        add(l+"routed_expert","fp8_routed_expert",{a+"ffn_input",a+"route_ids",a+"route_weights"},{a+"routed_output"},{},0,12582912);
        add(l+"shared_expert","fp8_shared_expert",{a+"ffn_input",a+"routed_output"},{a+"ffn_output"},{},4,16896);
      }
    }
    add("model.final_rmsnorm","final_rmsnorm",{"activation.layer.3.ffn_output","state.residual"},{"output.final_hidden"},{},1,0);
    add("model.lm_head","lm_head_logits",{"output.final_hidden"},{"output.logits"},{},1,33554432);
    add("model.greedy_argmax","greedy_argmax",{"output.logits"},{"output.greedy_token"},{},0,0);
    require(nodes.size()==60,"external frozen Plan fixture differs");
    std::vector<const ResidentNodeDescriptorV1*> descriptors;
    for (std::size_t i=0;i<nodes.size();++i) if (i!=55) descriptors.push_back(&nodes[i]->descriptor);
    resident_instance=resident.plugin.create(resident.activation_input.get(),descriptors.data(),descriptors.size(),nullptr);
    PackageKernelDescriptor package{"external.fp8","sm_121","external.fixture",4096,1,nullptr,0,256,1};
    routed_instance=routed.plugin.create(routed.activation_input.get(),&package,nullptr);
    require(resident_instance && routed_instance,"external Plugin activation failed");
    for (std::size_t i=0;i<8;++i) routes[i]={3,static_cast<std::uint32_t>(i),i,1,blocks.data+i*4096,4096};
    auto& n=*nodes[55];
    routed_request={&n.descriptor,&domain,routes.data(),routes.size(),n.input_ptrs.data(),n.output_ptrs.data(),
        nullptr,nullptr,workspace.data,12582912,1,7,0,reinterpret_cast<void*>(0x1000)};
    require(routed.plugin.validate_node(routed_instance,&n.descriptor,&domain,nullptr),"routed native validator rejected instance");
  }
  ~FullFixture() {
    drain();
    resident.plugin.destroy(resident_instance); routed.plugin.destroy(routed_instance);
  }
  std::int32_t run(std::size_t index) {
    return index==55 ? routed.plugin.launch(routed_instance,&routed_request) :
      resident.plugin.launch(resident_instance,&nodes[index]->request);
  }
  bool dispatch(std::span<const std::uint32_t> ids) {
    auto& request=nodes[55]->request;
    if (!probe->before_dispatch(&request,&domain,ids)) return false;
    // External transport/output seam, not a local Routed Plugin invocation.
    ++external->step;
    enqueue_fill(request.outputs[0],12288,std::byte{0x38},request.stream);
    return probe->after_dispatch(&request);
  }
  void start(std::uint64_t position=0) {
    external->step=0;
    for (auto& node:nodes) node->request.position=position;
    routed_request.position=position;
    require(probe->begin(position),"cannot begin external full frame");
  }
  void through(std::size_t first,std::size_t last) {
    for (std::size_t i=first;i<=last;++i) require(run(i)==0,"complete Plan launch rejected");
  }
};

void full_frame_keeps_all_original_states_and_shared_before_add() {
  FullFixture f;
  f.start(); f.through(0,59); drain();
  require(f.probe->finish(),"complete 60-node frame was rejected");
  require(p::roles.size()==35 && p::frame_bytes==974920,"frozen role/byte layout differs");
  constexpr std::size_t offsets[]{0,12288,24576,36864,120832,137728,145920,158208,170496,182784,
      195072,279040,295936,304128,316416,328704,340992,353280,437248,454144,462336,474624,
      486912,499200,511488,595456,603648,603680,615968,628256,628288,640576,652864,665152,974912};
  constexpr unsigned patterns[]{0x01,0x0f,0x8d,0x84,0x84,0x0a,0x0f,0x8d,0x1d,0x9b,
      0x92,0x92,0x18,0x1d,0x9b,0x2b,0xa9,0xa0,0xa0,0x26,0x2b,0xa9,0x7b,0xb4,0xad,
      0x26,0,0,0x35,0x37,0x38,0x6a,0x3a,0x3b,0x3c};
  for (std::size_t i=0;i<35;++i) {
    require(p::roles[i].offset==offsets[i],"immutable observation wire offset differs");
    if (i!=26) require(filled(f.host,offsets[i],p::roles[i].bytes,std::byte(patterns[i])),
        "one frozen observation role did not capture its actual external output");
  }
  for (std::int32_t i=0;i<8;++i) {
    std::int32_t actual{}; std::memcpy(&actual,f.host.data()+offsets[26]+4*static_cast<std::size_t>(i),4);
    require(actual==i,"actual Router ID bytes differ");
  }
  require(filled(f.host,p::roles[7].offset,12288,std::byte{0x8d}),"L1 input residual was copied after in-place norm");
  require(filled(f.host,p::roles[20].offset,12288,std::byte{0x2b}),"L3 input hidden not actual L2 result");
  require(filled(f.host,p::roles[25].offset,8192,std::byte{0x26}),"L3 did not capture same-token L2 TopK");
  require(filled(f.host,p::roles[28].offset,12288,std::byte{0x35}),"L3 normalized FFN input not captured");
  require(filled(f.host,p::roles[30].offset,12288,std::byte{0x38}),"routed output absent");
  require(filled(f.host,p::roles[31].offset,12288,std::byte{0x6a}),"shared result captured after add");
  require(filled(f.host,p::roles[22].offset,12288,std::byte{0x7b}),"combined hidden absent");
  require(filled(f.host,p::roles[32].offset,12288,std::byte{0x3a}) &&
          filled(f.host,p::roles[33].offset,309760,std::byte{0x3b}) &&
          filled(f.host,p::roles[34].offset,8,std::byte{0x3c}),"tail outputs incomplete");
  const auto& e=f.probe->evidence();
  require(e.total_launches==60 && e.resident_launches==59 && e.routed_launches==1 && e.logical_dispatches==0 &&
          e.copies==35 && e.shared_captures==1 && !e.failed,"real launch/copy evidence differs");
  require(e.producer_recorded && e.consumer_recorded && e.producer.order==37 && e.consumer.order==49 &&
      e.producer.pointer==reinterpret_cast<std::uintptr_t>(f.buffer("activation.layer.2.selected_positions").memory.data) &&
      e.consumer.pointer==e.producer.pointer && e.producer.bytes==8192 && e.consumer.bytes==8192 &&
      e.producer.session_id==7 && e.consumer.session_id==7 && e.producer.epoch==e.consumer.epoch &&
      e.producer.stream==e.consumer.stream,"actual producer/consumer evidence incomplete");
  require(f.external->resident_calls==59 && f.external->routed_calls==1 &&
      f.external->node_validations==1 && !f.external->wrong_instance,"actual external v1 delegation differs");
}

void logical_dispatch_preserves_actual_capture_and_plugin_counts() {
  constexpr std::array<std::uint32_t,8> original{7,0,255,3,19,42,2,128};
  std::vector<std::byte> expected;
  {
    FullFixture local;
    for (std::size_t i=0;i<8;++i) {
      local.external->route_ids[i]=static_cast<std::int32_t>(original[i]);
      local.routes[i].expert_id=original[i];
    }
    local.start(); local.through(0,59); drain();
    require(local.probe->finish(),"local capture baseline rejected");
    expected=local.host;
  }
  FullFixture f;
  for (std::size_t i=0;i<8;++i) {
    f.external->route_ids[i]=static_cast<std::int32_t>(original[i]);
    f.routes[i].expert_id=original[i];
  }
  auto ids=original;
  forbid_prefix3_heap=true;
  f.start(); f.through(0,54);
  require(f.dispatch(ids),"logical dispatch rejected");
  ids.fill(256); // Caller scratch may be reused; Evidence must own its copy.
  require(filled(f.host,p::roles[26].offset,32,std::byte{0xee}),
      "logical IDs overwrote undrained actual Router capture");
  f.through(56,59); drain();
  const bool completed=f.probe->finish();
  forbid_prefix3_heap=false;
  const auto& e=f.probe->evidence();
  require(completed && f.host==expected && e.total_launches==59 && e.resident_launches==59 &&
      e.routed_launches==0 && e.logical_dispatches==1 && e.route_ids==original && e.copies==35 &&
      e.shared_captures==1 && !e.failed && f.external->resident_calls==59 && f.external->routed_calls==0,
      "logical dispatch changed numeric captures, route order or local Plugin evidence");
  f.start(); f.through(0,59); drain();
  require(f.probe->finish() && e.total_launches==60 && e.routed_launches==1 && e.logical_dispatches==0 &&
      e.route_ids==std::array<std::uint32_t,8>{},"logical evidence survived a fresh local frame");
}

void malformed_logical_dispatch_fails_before_copy() {
  for (unsigned mode=0;mode<24;++mode) {
    FullFixture f; f.start(); f.through(0,54); drain();
    std::array<std::uint32_t,9> ids{0,1,2,3,4,5,6,7,8};
    std::span<const std::uint32_t> routes{ids.data(),8};
    const ResidentLaunchV1* request=&f.nodes[55]->request;
    const RoutedDomainDescriptorV1* domain=&f.domain;
    switch (mode) {
      case 0: request=nullptr; break;
      case 1: domain=nullptr; break;
      case 2: routes={}; break;
      case 3: routes=routes.first(7); break;
      case 4: routes=ids; break;
      case 5: ids[1]=ids[0]; break;
      case 6: ids[0]=256; break;
      case 7: ids[0]=std::numeric_limits<std::uint32_t>::max(); break;
      case 8: f.domain.layer_id=2; break;
      case 9: f.domain.expert_id_start=1; break;
      case 10: f.domain.expert_count=255; break;
      case 11: f.domain.top_k=7; break;
      case 12: f.nodes[55]->descriptor.operation_id="wrong"; break;
      case 13: f.nodes[55]->outputs[0].shape[0]=2; break;
      case 14: f.nodes[55]->outputs[0].dtype=ScalarType::fp16; break;
      case 15: f.nodes[55]->request.tokens=2; break;
      case 16: f.nodes[55]->request.session_id=8; break;
      case 17: f.nodes[55]->request.position=1; break;
      case 18: f.nodes[55]->request.stream=nullptr; break;
      case 19: f.nodes[55]->request.stream=reinterpret_cast<void*>(0x2000); break;
      case 20: f.nodes[55]->request.workspace=f.workspace.data+1; break;
      case 21: --f.nodes[55]->descriptor.workspace_bytes; break;
      case 22: f.nodes[55]->request.descriptor=nullptr; break;
      case 23: f.nodes[55]->output_ptrs[0]=f.host.data(); break;
    }
    const auto previous=f.probe->evidence();
    require(!f.probe->before_dispatch(request,domain,routes) && queued==0 &&
        f.probe->evidence().copies==previous.copies && f.probe->evidence().total_launches==previous.total_launches &&
        f.probe->evidence().logical_dispatches==0 && f.probe->evidence().failed &&
        !f.probe->finish() && !f.probe->begin(),"invalid logical contract was not fail closed before enqueue");
  }
}

void logical_completion_cannot_be_mixed_or_repeated() {
  constexpr std::array<std::uint32_t,8> ids{0,1,2,3,4,5,6,7};
  for (unsigned mode=0;mode<9;++mode) {
    FullFixture f; f.start(); f.through(0,mode==8 ? 53 : 54); drain();
    auto& request=f.nodes[55]->request;
    if (mode==4) require(f.probe->before_routed(&f.routed_request),"local begin rejected");
    else if (mode==8) require(f.probe->before(&f.nodes[54]->request),"resident begin rejected");
    else if (mode!=7) require(f.probe->before_dispatch(&request,&f.domain,ids),"logical begin rejected");
    const auto copies=f.probe->evidence().copies;
    bool accepted{};
    switch (mode) {
      case 0: accepted=f.probe->after(&request); break;
      case 1: accepted=f.probe->after_routed(&f.routed_request); break;
      case 2: accepted=f.probe->before_routed(&f.routed_request); break;
      case 3: accepted=f.probe->before_dispatch(&request,&f.domain,ids); break;
      case 4: accepted=f.probe->after_dispatch(&request); break;
      case 5: ++request.session_id; accepted=f.probe->after_dispatch(&request); break;
      case 6: accepted=f.probe->after_dispatch(nullptr); break;
      case 7: accepted=f.probe->after_dispatch(&request); break;
      case 8: accepted=f.probe->after_dispatch(&f.nodes[54]->request); break;
    }
    require(!accepted && queued==0 && f.probe->evidence().copies==copies &&
        f.probe->evidence().failed && !f.probe->finish() && !f.probe->begin(),
        "mixed, stale or missing logical completion was accepted");
  }
  FullFixture f; f.start(); f.through(0,54); drain();
  require(f.dispatch(ids),"logical dispatch rejected"); drain();
  const auto copies=f.probe->evidence().copies;
  require(!f.probe->after_dispatch(&f.nodes[55]->request) && queued==0 && f.probe->evidence().failed &&
      f.probe->evidence().copies==copies && !f.probe->finish(),"repeated logical completion recaptured output");
}

void logical_copy_failure_and_router_mismatch_poison_frame() {
  constexpr std::array<std::uint32_t,8> ids{0,1,2,3,4,5,6,7};
  {
    FullFixture f; f.start(); f.through(0,54); drain();
    fail_copy_at=copy_attempts+1;
    require(!f.dispatch(ids) && queued==1 && f.probe->evidence().failed && !f.probe->finish(),
        "logical post-copy failure discarded queued external work or succeeded");
    drain();
    require(f.buffer("activation.layer.3.routed_output").memory.data[0]==std::byte{0x38} &&
        filled(f.host,p::roles[30].offset,12288,std::byte{0xee}) && !f.probe->begin(),
        "failed logical copy fabricated output or lost the external completion");
  }
  {
    FullFixture f; f.start(); f.through(0,54); drain();
    require(f.probe->before_dispatch(&f.nodes[55]->request,&f.domain,ids),"logical begin rejected");
    f.probe->poison(); // Store reports an external transport/owner failure.
    require(!f.probe->after_dispatch(&f.nodes[55]->request) && queued==0 &&
        !f.probe->finish() && !f.probe->begin(),"poisoned dispatch produced successful completion");
  }
  for (bool negative:{false,true}) {
    FullFixture f;
    if (negative) f.external->route_ids[0]=-1;
    auto dispatched=ids;
    if (!negative) std::swap(dispatched[0],dispatched[1]);
    f.start(); f.through(0,54); drain();
    const auto actual=f.external->route_ids;
    require(f.dispatch(dispatched),"well-formed logical request rejected before numeric comparison");
    f.through(56,59); drain();
    require(!std::memcmp(f.host.data()+p::roles[26].offset,actual.data(),32) &&
        !f.probe->finish() && f.probe->evidence().failed && !f.probe->begin() && !f.probe->finish() &&
        !std::memcmp(f.host.data()+p::roles[26].offset,actual.data(),32),
        "mismatching actual Router capture was overwritten, accepted or recoverable");
  }
}

void observation_storage_must_not_alias_a_live_model_input() {
  FullFixture f;
  f.start(); f.through(0,0); drain();
  // Both ranges are actual allocated memory. Accepting this would let the
  // observer overwrite a live model input instead of doing a read-only tap.
  f.nodes[1]->input_ptrs[0]=f.host.data();
  const auto before=f.external->resident_calls;
  require(f.run(1)==1,"observer/model memory alias reached the real delegate");
  require(f.external->resident_calls==before && queued==0 && f.probe->evidence().failed,
      "invalid observation alias enqueued native work");
}

template<class Change>
void rejected_before_delegate(std::size_t index,Change change) {
  FullFixture f; f.start();
  if (index) f.through(0,index-1);
  drain();
  change(f);
  const auto calls=f.external->resident_calls+f.external->routed_calls;
  const auto copies=f.probe->evidence().copies;
  require(f.run(index)==1,"malformed observation contract reached delegate");
  require(f.external->resident_calls+f.external->routed_calls==calls && queued==0 &&
      f.probe->evidence().copies==copies && f.probe->evidence().failed &&
      !f.probe->finish() && !f.probe->begin(),"invalid request was not fail closed");
}

void exact_descriptors_and_stream_context_are_checked_before_enqueue() {
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->descriptor.operation_id="layer.1.input_residual_rmsnorm"; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->descriptor.kernel_id="wrong.v1"; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->descriptor.target_sm="sm_120"; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->descriptor.input_count=2; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->descriptor.mutable_state_count=0; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].buffer_id="activation.wrong"; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].bytes=12286; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].bytes=std::numeric_limits<std::size_t>::max(); });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].dtype=ScalarType::fp16; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].rank=1; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].shape[0]=2; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].element_strides[0]=1; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->inputs[0].shape[3]=1; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->input_ptrs[0]=nullptr; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->request.tokens=2; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->request.position=1; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->request.session_id=8; });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->request.stream=reinterpret_cast<void*>(0x2000); });
  rejected_before_delegate(1,[](auto& f){ f.nodes[1]->request.stream=nullptr; });
  rejected_before_delegate(2,[](auto& f){ f.nodes[2]->descriptor.workspace_bytes=0; });
  rejected_before_delegate(2,[](auto& f){ f.nodes[2]->descriptor.workspace_alignment=128; });
  rejected_before_delegate(2,[](auto& f){ f.nodes[2]->request.workspace=nullptr; });
  rejected_before_delegate(2,[](auto& f){ f.nodes[2]->request.workspace=f.workspace.data+1; });
  rejected_before_delegate(2,[](auto& f){ f.nodes[2]->operands[0].offset=std::numeric_limits<std::size_t>::max(); });
  rejected_before_delegate(45,[](auto& f){ f.nodes[45]->descriptor.input_count=5; });
  rejected_before_delegate(48,[](auto& f){ f.nodes[48]->descriptor.output_count=3; });
  rejected_before_delegate(55,[](auto& f){ f.domain.top_k=7; });
  rejected_before_delegate(55,[](auto& f){ f.domain.layer_id=2; });
  rejected_before_delegate(55,[](auto& f){ f.routed_request.route_count=7; });
  rejected_before_delegate(55,[](auto& f){ f.routed_request.workspace_bytes=12582911; });
  rejected_before_delegate(55,[](auto& f){ f.routes[0].expected_generation=0; });
  rejected_before_delegate(55,[](auto& f){ f.routes[0].expert_id=256; });
}

void layer2_producer_is_required_by_identity_not_equal_bytes() {
  rejected_before_delegate(49,[](auto& f){
    auto& other=f.buffer("activation.layer.1.selected_positions");
    std::memcpy(other.memory.data,f.buffer("activation.layer.2.selected_positions").memory.data,8192);
    f.nodes[49]->input_ptrs[2]=other.memory.data;
  });
  rejected_before_delegate(49,[](auto& f){
    f.nodes[49]->inputs[2].buffer_id="activation.layer.1.selected_positions";
  });
  rejected_before_delegate(39,[](auto& f){
    // A strictly in-bounds subspan of the real producer allocation.
    f.nodes[39]->output_ptrs[0]=f.buffer("activation.layer.2.selected_positions").memory.data+4096;
    f.nodes[39]->outputs[0].bytes=4096;
  });
  {
    FullFixture f; f.start(); f.through(0,36); drain();
    require(f.run(38)==1 && !f.probe->evidence().producer_recorded && !f.probe->finish(),
        "missing producer was accepted");
  }
  {
    FullFixture f; f.start(); f.through(0,37); drain();
    const auto before=f.external->resident_calls;
    require(f.run(37)==1 && f.external->resident_calls==before && !f.probe->finish(),
        "duplicate producer was executed");
  }
  {
    FullFixture f; f.start(); f.through(0,36); drain();
    // The entire workspace is allocated. Put the selected row inside it so
    // the following real workspace write would overlap a live producer.
    f.nodes[37]->output_ptrs[0]=f.workspace.data+8192;
    require(f.run(37)==0,"valid producer range rejected"); drain();
    const auto before=f.external->resident_calls;
    require(f.run(38)==1 && f.external->resident_calls==before && queued==0,
        "workspace overlap with live TopK was allowed");
  }
  {
    FullFixture f; f.start(); f.through(0,59); drain();
    require(f.probe->finish(),"first epoch failed");
    const auto old=f.probe->evidence();
    const auto stale=f.nodes[49]->request;
    // Reuse addresses and position0, but change actual Session identity.
    for (auto& node:f.nodes) node->request.session_id=8;
    f.routed_request.session_id=8;
    f.start();
    require(!f.probe->evidence().producer_recorded && f.probe->evidence().epoch!=old.epoch,
        "old producer survived begin");
    f.through(0,48); drain();
    const auto before=f.external->resident_calls;
    require(f.resident.plugin.launch(f.resident_instance,&stale)==1 && f.external->resident_calls==before,
        "previous Session consumer accepted in a fresh epoch");
  }
}

void pending_copies_survive_errors_until_the_external_stream_is_drained() {
  {
    FullFixture f; f.start(); f.through(0,0); drain();
    fail_copy_at=copy_attempts+2;
    const auto calls=f.external->resident_calls;
    require(f.run(1)==1 && f.external->resident_calls==calls && queued==1 &&
        f.probe->evidence().copies==1 && f.probe->evidence().failed,
        "partial PRE-copy failure reached native work or discarded queued copy");
    drain();
    require(filled(f.host,0,12288,std::byte{0x01}) && !f.probe->finish(),
        "PRE-copy owner was not retained until drain");
  }
  {
    FullFixture f; f.start(); f.through(0,3); drain();
    fail_copy_at=copy_attempts+2;
    const auto calls=f.external->resident_calls;
    require(f.run(4)==3 && f.external->resident_calls==calls+1 && queued>0 &&
        f.probe->evidence().failed && !f.probe->finish(),"partial POST-copy failure was accepted");
    drain();
    require(filled(f.host,p::roles[3].offset,83968,std::byte{0x84}),"queued cache copy did not drain");
  }
  {
    FullFixture f; f.start(); f.through(0,55); drain();
    fail_copy_at=copy_attempts+1;
    require(f.run(56)==3 && queued==1 && f.probe->evidence().shared_captures==0 &&
        f.probe->evidence().failed && !f.probe->finish(),"shared tap copy error was ignored");
    drain();
    require(f.buffer("activation.layer.3.ffn_output").memory.data[0]==std::byte{0x6a},
        "add ran after shared callback rejected the launch");
  }
  for (auto failure:{37U,55U}) {
    FullFixture f; f.start(); f.through(0,failure-1); drain();
    f.external->failure_at=static_cast<int>(failure);
    require(f.run(failure)==17 && queued>0 && f.probe->evidence().failed && !f.probe->finish(),
        "native failure status or pending work was lost");
    if (failure==37) require(!f.probe->evidence().producer_recorded,"failed producer was published");
    drain();
  }
}

void shared_callback_is_scoped_to_the_actual_pending_native_request() {
  for (int mode=1;mode<=6;++mode) {
    FullFixture f;
    std::vector<std::byte> other_host(p::frame_bytes);
    auto other=std::make_shared<p::Probe>(other_host,&enqueue_copy);
    f.external->alternate_probe=other.get(); f.external->shared_mode=mode;
    f.start(); f.through(0,55); drain();
    require(f.run(56)==3 && f.probe->evidence().failed && !f.probe->finish(),
        "wrong/missing/duplicate shared callback accepted");
    drain();
    if (mode!=5) require(f.buffer("activation.layer.3.ffn_output").memory.data[0]==std::byte{0x6a},
        "shared callback failure did not stop fake native add");
  }
  {
    FullFixture f; f.start();
    require(!p::shared_callback(f.probe.get(),f.buffer("activation.layer.3.ffn_output").memory.data,12288,
        reinterpret_cast<void*>(0x1000)) && f.probe->evidence().failed,
        "out-of-order shared callback was accepted");
  }
}

void reset_and_later_positions_keep_real_diagnostic_state_not_fabricated_zeros() {
  FullFixture f;
  for (const auto position:{0U,1U,63U,64U}) {
    f.start(position); f.through(0,59); drain();
    require(f.probe->finish(),"valid subsequent position rejected");
    require(filled(f.host,p::roles[27].offset,12288,position ? std::byte{0xb4} : std::byte{0}),
        "PRE residual was erased or mislabelled as an original zero input");
    const auto& e=f.probe->evidence();
    require(e.position==position && e.producer.position==position && e.consumer.position==position &&
        e.total_launches==60 && e.copies==35 && !e.failed,"per-frame evidence retained previous counters");
  }
  require(!f.probe->begin(65),"position beyond frozen supplied sequence accepted");
  std::memset(f.buffer("state.residual").memory.data,0,12288); // fake external Session reset
  f.start(); f.through(0,59); drain();
  require(f.probe->finish() && filled(f.host,p::roles[27].offset,12288,std::byte{0}),"reset diagnostic did not reflect actual reset");
}

void launch_storage_is_preallocated_and_activation_owners_outlive_wrappers() {
  {
    FullFixture f;
    forbid_prefix3_heap=true;
    f.start(); f.through(0,59); drain();
    const bool completed=f.probe->finish();
    forbid_prefix3_heap=false;
    require(completed,"allocation-free full frame failed");
  }
  std::vector<std::byte> host(p::frame_bytes);
  auto probe=std::make_shared<p::Probe>(host,&enqueue_copy);
  auto external=std::make_shared<FullExternal>();
  external->probe=probe.get(); expected_external=external.get();
  auto resident=p::observe(full_external,external,probe);
  auto routed=p::observe_routed(routed_external,external,probe);
  require(resident.plugin.validate==full_external.validate &&
      routed.plugin.validate_package==routed_external.validate_package,
      "stateless v1 descriptor callbacks were replaced");
  const char* reason{};
  forbid_prefix3_heap=true;
  void* failed=resident.plugin.create(resident.activation_input.get(),nullptr,0,&reason);
  forbid_prefix3_heap=false;
  require(!failed && reason && external->creates==0,"observer create allocation failure reached native create");
  external->fail_create=true;
  require(!resident.plugin.create(resident.activation_input.get(),nullptr,0,nullptr) &&
      !routed.plugin.create(routed.activation_input.get(),nullptr,nullptr) && external->destroys==0,
      "failed native create returned an observer or destroyed an uncreated delegate");
  external->fail_create=false;
  void* r=resident.plugin.create(resident.activation_input.get(),nullptr,0,nullptr);
  void* e=routed.plugin.create(routed.activation_input.get(),nullptr,nullptr);
  require(r && e,"native owner test activation failed");
  std::weak_ptr<p::Probe> weak_probe=probe;
  std::weak_ptr<FullExternal> weak_external=external;
  auto destroy_r=resident.plugin.destroy;
  auto destroy_e=routed.plugin.destroy;
  resident={}; routed={}; external.reset(); probe.reset();
  require(!weak_probe.expired() && !weak_external.expired(),"activation owner died while native instances live");
  drain(); destroy_r(r);
  require(!weak_probe.expired() && weak_external.lock()->destroys==1,"first instance retired shared owner early");
  destroy_e(e);
  require(weak_probe.expired() && weak_external.expired(),"drained observer instances retained owners");
}

template<class F> void invalid_argument(F fn) {
  bool rejected{};
  try { fn(); } catch (const std::invalid_argument&) { rejected=true; }
  require(rejected,"invalid observer activation accepted");
}
void incomplete_plugins_and_storage_are_rejected_at_activation() {
  std::vector<std::byte> host(p::frame_bytes);
  auto probe=std::make_shared<p::Probe>(host,&enqueue_copy);
  auto owner=std::make_shared<FullExternal>();
  invalid_argument([&]{ p::Probe invalid(std::span<std::byte>{host}.first(host.size()-1),&enqueue_copy); });
  invalid_argument([&]{ p::Probe invalid(host,nullptr); });
  invalid_argument([&]{ (void)p::observe(full_external,{},probe); });
  invalid_argument([&]{ (void)p::observe(full_external,owner,{}); });
  invalid_argument([&]{ auto bad=full_external; bad.abi_version=2; (void)p::observe(bad,owner,probe); });
  invalid_argument([&]{ auto bad=full_external; bad.create=nullptr; (void)p::observe(bad,owner,probe); });
  invalid_argument([&]{ auto bad=full_external; bad.validate=nullptr; (void)p::observe(bad,owner,probe); });
  invalid_argument([&]{ (void)p::observe_routed(routed_external,{},probe); });
  invalid_argument([&]{ auto bad=routed_external; bad.kernel_count=0; (void)p::observe_routed(bad,owner,probe); });
  invalid_argument([&]{ auto bad=routed_external; bad.validate_node=nullptr; (void)p::observe_routed(bad,owner,probe); });
  invalid_argument([&]{ auto bad=routed_external; bad.validate_package=nullptr; (void)p::observe_routed(bad,owner,probe); });
  require(!p::shared_callback(nullptr,nullptr,0,nullptr),"null shared owner accepted");
}
} // namespace
int main() {
  try {
    residual_input_is_copied_before_the_in_place_native_update();
    full_frame_keeps_all_original_states_and_shared_before_add();
    logical_dispatch_preserves_actual_capture_and_plugin_counts();
    malformed_logical_dispatch_fails_before_copy();
    logical_completion_cannot_be_mixed_or_repeated();
    logical_copy_failure_and_router_mismatch_poison_frame();
    observation_storage_must_not_alias_a_live_model_input();
    exact_descriptors_and_stream_context_are_checked_before_enqueue();
    layer2_producer_is_required_by_identity_not_equal_bytes();
    pending_copies_survive_errors_until_the_external_stream_is_drained();
    shared_callback_is_scoped_to_the_actual_pending_native_request();
    reset_and_later_positions_keep_real_diagnostic_state_not_fabricated_zeros();
    launch_storage_is_preallocated_and_activation_owners_outlive_wrappers();
    incomplete_plugins_and_storage_are_rejected_at_activation();
    std::cout<<"prefix3 probe: 14 test groups passed\n";
    return 0;
  } catch(const std::exception& e) { forbid_prefix3_heap=false; std::cerr<<e.what()<<'\n'; return 1; }
}

#pragma once
// Experiment-private, pinned prefix0..3 observation. No Runtime/Plugin ABI.
// Caller owns pinned storage and drains its stream before reading, finish,
// reuse or destruction. Copies share the actual launch stream; no device
// state is restored from a reference. Single sequential caller only.
#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::prefix3_probe {
using CopyAsync = bool (*)(void*, const void*, std::size_t, void*) noexcept;
inline constexpr std::string_view plan_sha256 =
    "256540f4ca3a6285445f76d41824431927509cdfd15c381e0d2707b5fd13e810";
struct Role {
  int layer;
  std::string_view name;
  std::size_t offset, bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::array<std::int64_t,4> shape, element_strides;
  bool reset_diagnostic{};
};
inline constexpr auto roles = [] {
  std::array<Role,35> result{};
  std::size_t count{}, offset{};
  auto add = [&](int layer, std::string_view name, std::size_t bytes,
                 ScalarType dtype, std::uint32_t rank,
                 std::array<std::int64_t,4> shape,
                 std::array<std::int64_t,4> strides, bool reset = false) {
    result[count++] = {layer,name,offset,bytes,dtype,rank,shape,strides,reset};
    offset += bytes;
  };
  auto hidden = [&](int layer, std::string_view name, bool reset = false) {
    add(layer,name,12288,ScalarType::bf16,2,{1,6144},{6144,1},reset);
  };
  constexpr std::string_view mla[]{"model.layers.0.self_attn.attn",
      "model.layers.1.self_attn.attn","model.layers.2.self_attn.attn",
      "model.layers.3.self_attn.attn"};
  constexpr std::string_view index[]{"model.layers.0.self_attn.indexer.k_cache",
      "model.layers.1.self_attn.indexer.k_cache","model.layers.2.self_attn.indexer.k_cache"};
  // First 27 rows exactly match prefix_reference expected_inputs + states.
  for (int layer=0;layer<4;++layer) {
    hidden(layer,"input_hidden");
    if (layer) hidden(layer,"input_residual");
    hidden(layer,"hidden"); hidden(layer,"residual");
    add(layer,mla[layer],83968,ScalarType::uint8,3,{2,64,656},{41984,656,1});
    if (layer<3)
      add(layer,index[layer],16896,ScalarType::uint8,3,{2,64,132},{8448,132,1});
    // Archive TopK has shape [2048]; this is its exact contiguous Plan view.
    add(layer,"topk",8192,ScalarType::int32,2,{1,2048},{2048,1});
    if (layer==3) add(layer,"route_ids",32,ScalarType::int32,2,{1,8},{8,1});
  }
  // This is actual PRE state. It is zero only after create/reset (p0), not
  // a fabricated input_residual tensor in the original upstream archive.
  hidden(0,"reset_residual_diagnostic",true);
  hidden(3,"ffn_input");
  add(3,"route_weights",32,ScalarType::fp32,2,{1,8},{8,1});
  hidden(3,"routed_expert_output"); hidden(3,"shared_expert_output");
  hidden(-1,"model.final_norm");
  add(-1,"logits",309760,ScalarType::bf16,2,{1,154880},{154880,1});
  add(-1,"greedy",8,ScalarType::int64,1,{1},{1});
  return result;
}();
inline constexpr std::size_t frame_bytes = [] {
  std::size_t result{};
  for (const auto& role:roles) result += role.bytes;
  return result;
}();
inline constexpr std::size_t snapshot_bytes = frame_bytes;

struct Endpoint {
  std::uintptr_t pointer{}, stream{};
  std::size_t bytes{}, order{};
  std::uint64_t epoch{}, position{}, session_id{};
  std::string_view buffer_id{};
};
struct Evidence {
  std::size_t total_launches{}, resident_launches{}, routed_launches{}, copies{}, shared_captures{};
  // Logical dispatch is not a local Plugin launch or a local Lease proof.
  std::size_t logical_dispatches{};
  std::array<std::uint32_t,8> route_ids{}; // original logical dispatch order
  std::uint64_t epoch{}, position{}, session_id{};
  std::uintptr_t stream{};
  Endpoint producer{}, consumer{};
  bool failed{}, producer_recorded{}, consumer_recorded{};
};

namespace detail {
struct Operation {
  const char* name;
  const char* kernel;
  std::size_t inputs,outputs,states,operands,workspace;
};
#define MIRAGE_PREFIX3_OP(layer,name,kernel,in,out,state,operands,workspace) \
  {"layer." layer "." name,"glm_moe_dsa." kernel ".v1",in,out,state,operands,workspace}
#define MIRAGE_PREFIX3_FULL(layer,input_kernel) \
  MIRAGE_PREFIX3_OP(layer,"input_residual_rmsnorm",input_kernel,1,1,1,1,0), \
  MIRAGE_PREFIX3_OP(layer,"qkv_a","fp8_qkv_a",1,3,0,2,32768), \
  MIRAGE_PREFIX3_OP(layer,"full_indexer_kw","full_indexer_kw",1,2,0,1,33554944), \
  MIRAGE_PREFIX3_OP(layer,"norm_rope_cache","fused_norm_rope_cache",5,1,2,5,0), \
  MIRAGE_PREFIX3_OP(layer,"q_b","fp8_q_b",1,1,0,2,2112), \
  MIRAGE_PREFIX3_OP(layer,"q_latent","q_latent_bmm",1,1,0,1,33554432), \
  MIRAGE_PREFIX3_OP(layer,"indexer_q_b","fp8_indexer_q_b",1,1,0,2,2112), \
  MIRAGE_PREFIX3_OP(layer,"query_rope_quant","fused_query_rope_quant",5,3,0,1,0), \
  MIRAGE_PREFIX3_OP(layer,"indexer_topk","sparse_indexer_topk",3,1,0,0,4608), \
  MIRAGE_PREFIX3_OP(layer,"sparse_attention","sparse_mla_attention",3,1,0,0,2105856), \
  MIRAGE_PREFIX3_OP(layer,"value_latent","value_latent_bmm",1,1,0,1,33554432), \
  MIRAGE_PREFIX3_OP(layer,"attention_output","fp8_attention_output",1,1,0,2,16896), \
  MIRAGE_PREFIX3_OP(layer,"post_attention_residual_rmsnorm","post_attention_residual_rmsnorm",1,1,1,1,0), \
  MIRAGE_PREFIX3_OP(layer,"dense_swiglu","fp8_dense_swiglu",1,1,0,4,92928)
inline constexpr Operation operations[]{
  {"model.embedding","glm_moe_dsa.embedding.v1",1,1,0,1,0},
  MIRAGE_PREFIX3_FULL("0","initialize_residual_rmsnorm"),
  MIRAGE_PREFIX3_FULL("1","input_residual_rmsnorm"),
  MIRAGE_PREFIX3_FULL("2","input_residual_rmsnorm"),
  MIRAGE_PREFIX3_OP("3","input_residual_rmsnorm","input_residual_rmsnorm",1,1,1,1,0),
  MIRAGE_PREFIX3_OP("3","qkv_a","fp8_qkv_a",1,3,0,2,32768),
  MIRAGE_PREFIX3_OP("3","norm_rope_cache","fused_norm_rope_cache",4,1,1,3,0),
  MIRAGE_PREFIX3_OP("3","q_b","fp8_q_b",1,1,0,2,2112),
  MIRAGE_PREFIX3_OP("3","q_latent","q_latent_bmm",1,1,0,1,33554432),
  MIRAGE_PREFIX3_OP("3","query_rope_quant","fused_query_rope_quant",3,1,0,1,0),
  MIRAGE_PREFIX3_OP("3","sparse_attention","sparse_mla_attention",3,1,0,0,2105856),
  MIRAGE_PREFIX3_OP("3","value_latent","value_latent_bmm",1,1,0,1,33554432),
  MIRAGE_PREFIX3_OP("3","attention_output","fp8_attention_output",1,1,0,2,16896),
  MIRAGE_PREFIX3_OP("3","post_attention_residual_rmsnorm","post_attention_residual_rmsnorm",1,1,1,1,0),
  MIRAGE_PREFIX3_OP("3","router_gate","router_gate_fp32",1,1,0,1,0),
  MIRAGE_PREFIX3_OP("3","router_topk","router_sigmoid_noaux_topk",1,2,0,1,0),
  MIRAGE_PREFIX3_OP("3","routed_expert","fp8_routed_expert",3,1,0,0,12582912),
  MIRAGE_PREFIX3_OP("3","shared_expert","fp8_shared_expert",2,1,0,4,16896),
  {"model.final_rmsnorm","glm_moe_dsa.final_rmsnorm.v1",2,1,0,1,0},
  {"model.lm_head","glm_moe_dsa.lm_head_logits.v1",1,1,0,1,33554432},
  {"model.greedy_argmax","glm_moe_dsa.greedy_argmax.v1",1,1,0,0,0}};
#undef MIRAGE_PREFIX3_FULL
#undef MIRAGE_PREFIX3_OP
static_assert(std::size(operations)==60);
enum class Source { input,output,state };
enum class Timing { before,after,shared };
struct Capture { std::size_t role,node; Source source; std::size_t index; Timing timing; const char* buffer; };
inline constexpr Capture captures[]{
  {0,1,Source::input,0,Timing::before,"activation.embedding"},
  {1,14,Source::output,0,Timing::after,"activation.layer.0.ffn_output"},
  {2,13,Source::state,0,Timing::after,"state.residual"},
  {3,4,Source::state,0,Timing::after,"state.layer.0.mla_cache"},
  {4,4,Source::state,1,Timing::after,"state.layer.0.indexer_cache"},
  {5,9,Source::output,0,Timing::after,"activation.layer.0.selected_positions"},
  {6,15,Source::input,0,Timing::before,"activation.layer.0.ffn_output"},
  {7,15,Source::state,0,Timing::before,"state.residual"},
  {8,28,Source::output,0,Timing::after,"activation.layer.1.ffn_output"},
  {9,27,Source::state,0,Timing::after,"state.residual"},
  {10,18,Source::state,0,Timing::after,"state.layer.1.mla_cache"},
  {11,18,Source::state,1,Timing::after,"state.layer.1.indexer_cache"},
  {12,23,Source::output,0,Timing::after,"activation.layer.1.selected_positions"},
  {13,29,Source::input,0,Timing::before,"activation.layer.1.ffn_output"},
  {14,29,Source::state,0,Timing::before,"state.residual"},
  {15,42,Source::output,0,Timing::after,"activation.layer.2.ffn_output"},
  {16,41,Source::state,0,Timing::after,"state.residual"},
  {17,32,Source::state,0,Timing::after,"state.layer.2.mla_cache"},
  {18,32,Source::state,1,Timing::after,"state.layer.2.indexer_cache"},
  {19,37,Source::output,0,Timing::after,"activation.layer.2.selected_positions"},
  {20,43,Source::input,0,Timing::before,"activation.layer.2.ffn_output"},
  {21,43,Source::state,0,Timing::before,"state.residual"},
  {22,56,Source::output,0,Timing::after,"activation.layer.3.ffn_output"},
  {23,52,Source::state,0,Timing::after,"state.residual"},
  {24,45,Source::state,0,Timing::after,"state.layer.3.mla_cache"},
  {25,49,Source::input,2,Timing::before,"activation.layer.2.selected_positions"},
  {26,54,Source::output,0,Timing::after,"activation.layer.3.route_ids"},
  {27,1,Source::state,0,Timing::before,"state.residual"},
  {28,52,Source::output,0,Timing::after,"activation.layer.3.ffn_input"},
  {29,54,Source::output,1,Timing::after,"activation.layer.3.route_weights"},
  {30,55,Source::output,0,Timing::after,"activation.layer.3.routed_output"},
  {31,56,Source::output,0,Timing::shared,"activation.layer.3.ffn_output"},
  {32,57,Source::output,0,Timing::after,"output.final_hidden"},
  {33,58,Source::output,0,Timing::after,"output.logits"},
  {34,59,Source::output,0,Timing::after,"output.greedy_token"}};
static_assert(std::size(captures)==roles.size());
inline bool same(const char* actual,const char* expected) noexcept {
  return actual && std::strcmp(actual,expected)==0;
}
inline bool range(const void* pointer,std::size_t bytes) noexcept {
  return pointer && bytes && reinterpret_cast<std::uintptr_t>(pointer)<=
      std::numeric_limits<std::uintptr_t>::max()-bytes;
}
inline bool overlaps(const void* a,std::size_t an,const void* b,std::size_t bn) noexcept {
  const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
  return x<y+bn && y<x+an; // callers have already checked both ranges
}
inline ResidentLaunchV1 resident_view(const RoutedExpertLaunchV1& request) noexcept {
  return {request.descriptor,request.inputs,request.outputs,request.mutable_state,
      request.resident_operands,request.workspace,request.tokens,request.session_id,
      request.position,request.stream};
}
} // namespace detail

class Probe final {
 public:
  Probe(std::span<std::byte> pinned, CopyAsync copy) : host_(pinned),copy_(copy) {
    if (host_.size()!=frame_bytes || !detail::range(host_.data(),host_.size()) || !copy_)
      throw std::invalid_argument("prefix3 probe requires complete pinned storage and copy");
  }
  bool begin(std::uint64_t position=0) noexcept {
    if (active_ || evidence_.failed || position>=65 || epoch_==std::numeric_limits<std::uint64_t>::max()) return false;
    evidence_={}; evidence_.position=position; evidence_.epoch=++epoch_;
    next_=0; seen_=0; pending_=false;
    active_=true; return true;
  }
  bool finish() noexcept {
    if (!active_ || evidence_.failed || pending_ || next_!=60 ||
        seen_!=(std::uint64_t{1}<<roles.size())-1 || !evidence_.producer_recorded ||
        !evidence_.consumer_recorded || evidence_.shared_captures!=1) return false;
    // Caller must drain its completion event before these captured host reads.
    if (evidence_.logical_dispatches) {
      for (std::size_t i=0;i<evidence_.route_ids.size();++i) {
        std::int32_t actual{};
        std::memcpy(&actual,host_.data()+roles[26].offset+i*sizeof(actual),sizeof(actual));
        if (actual<0 || static_cast<std::uint32_t>(actual)!=evidence_.route_ids[i]) return fail();
      }
    }
    active_=false; return true;
  }
  void poison() noexcept { evidence_.failed=true; }
  const Evidence& evidence() const noexcept { return evidence_; }
  bool before(const ResidentLaunchV1* request) noexcept {
    return request ? enter(*request,Kind::resident) : fail();
  }
  bool after(const ResidentLaunchV1* request) noexcept {
    return request ? leave(*request,Kind::resident) : fail();
  }
  bool before_routed(const RoutedExpertLaunchV1* request) noexcept {
    if (!request || !request->domain || !request->routes || request->route_count!=8 ||
        request->domain->layer_id!=3 || request->domain->expert_id_start!=0 ||
        request->domain->expert_count!=256 || request->domain->top_k!=8 ||
        !request->descriptor || request->workspace_bytes<request->descriptor->workspace_bytes ||
        !detail::range(request->workspace,request->workspace_bytes)) return fail();
    for (std::size_t i=0;i<request->route_count;++i) {
      const auto& route=request->routes[i];
      if (route.layer_id!=3 || route.expert_id>=256 || !route.expected_generation ||
          !detail::range(route.device_block,route.block_bytes)) return fail();
    }
    return enter(detail::resident_view(*request),Kind::routed);
  }
  bool after_routed(const RoutedExpertLaunchV1* request) noexcept {
    return request ? leave(detail::resident_view(*request),Kind::routed) : fail();
  }
  bool before_dispatch(const ResidentLaunchV1* request,const RoutedDomainDescriptorV1* domain,
                       std::span<const std::uint32_t> route_ids) noexcept {
    if (!request || !domain || domain->layer_id!=3 || domain->expert_id_start!=0 ||
        domain->expert_count!=256 || domain->top_k!=8 || route_ids.size()!=8 ||
        !detail::range(route_ids.data(),8*sizeof(std::uint32_t))) return fail();
    std::array<std::uint32_t,8> original{};
    std::memcpy(original.data(),route_ids.data(),sizeof(original));
    for (std::size_t i=0;i<original.size();++i) {
      if (original[i]>=256) return fail();
      for (std::size_t j=0;j<i;++j) if (original[j]==original[i]) return fail();
    }
    if (!enter(*request,Kind::dispatch)) return false;
    evidence_.route_ids=original;
    return true;
  }
  bool after_dispatch(const ResidentLaunchV1* request) noexcept {
    return request ? leave(*request,Kind::dispatch) : fail();
  }
  bool shared(const void* source,std::size_t bytes,void* stream) noexcept {
    if (!active_ || evidence_.failed || !pending_ || pending_kind_!=Kind::resident || next_!=56 ||
        !pending_request_.outputs || source!=pending_request_.outputs[0] ||
        bytes!=roles[31].bytes || stream!=pending_request_.stream ||
        evidence_.shared_captures || !copy(31,source,stream)) return fail();
    ++evidence_.shared_captures; return true;
  }
 private:
  enum class Kind { resident,routed,dispatch };
  bool fail() noexcept { poison(); return false; }
  static bool valid(const RuntimeTensorDescriptorV1& view,const void* pointer,
                    const Role& role,const char* buffer) noexcept {
    const auto alignment=role.dtype==ScalarType::int64 ? 8U :
        role.dtype==ScalarType::int32 || role.dtype==ScalarType::fp32 ? 4U :
        role.dtype==ScalarType::bf16 ? 2U : 1U;
    if (!detail::range(pointer,role.bytes) || reinterpret_cast<std::uintptr_t>(pointer)%alignment ||
        !detail::same(view.buffer_id,buffer) || view.bytes!=role.bytes ||
        view.dtype!=role.dtype || view.rank!=role.rank) return false;
    for (std::size_t i=0;i<4;++i)
      if (view.shape[i]!=role.shape[i] || view.element_strides[i]!=role.element_strides[i]) return false;
    return true;
  }
  bool copy(std::size_t role,const void* pointer,void* stream) noexcept {
    if ((seen_&(std::uint64_t{1}<<role)) ||
        !copy_(host_.data()+roles[role].offset,pointer,roles[role].bytes,stream)) return fail();
    ++evidence_.copies; seen_|=std::uint64_t{1}<<role; return true;
  }
  static const void* pointer(const ResidentLaunchV1& request,const detail::Capture& c) noexcept {
    if (c.source==detail::Source::input) return request.inputs[c.index];
    if (c.source==detail::Source::output) return request.outputs[c.index];
    return request.mutable_state[c.index];
  }
  static const RuntimeTensorDescriptorV1& view(const ResidentLaunchV1& request,const detail::Capture& c) noexcept {
    if (c.source==detail::Source::input) return request.descriptor->inputs[c.index];
    if (c.source==detail::Source::output) return request.descriptor->outputs[c.index];
    return request.descriptor->mutable_state[c.index];
  }
  bool safe_views(const RuntimeTensorDescriptorV1* views,const void* const* pointers,std::size_t count) noexcept {
    if (count && (!views || !pointers)) return false;
    for (std::size_t i=0;i<count;++i)
      if (!views[i].buffer_id || !*views[i].buffer_id || !detail::range(pointers[i],views[i].bytes) ||
          detail::overlaps(host_.data(),host_.size(),pointers[i],views[i].bytes)) return false;
    return true;
  }
  bool protected_writes(const ResidentLaunchV1& request) noexcept {
    if (!evidence_.producer_recorded || next_>49) return true;
    const auto* source=reinterpret_cast<const void*>(evidence_.producer.pointer);
    const auto bytes=evidence_.producer.bytes;
    for (std::size_t i=0;i<request.descriptor->output_count;++i)
      if (detail::overlaps(source,bytes,request.outputs[i],request.descriptor->outputs[i].bytes)) return false;
    for (std::size_t i=0;i<request.descriptor->mutable_state_count;++i)
      if (detail::overlaps(source,bytes,request.mutable_state[i],request.descriptor->mutable_state[i].bytes)) return false;
    return !request.descriptor->workspace_bytes || !detail::overlaps(source,bytes,
        request.workspace,request.descriptor->workspace_bytes);
  }
  Endpoint endpoint(const ResidentLaunchV1& r,const void* source) const noexcept {
    return {reinterpret_cast<std::uintptr_t>(source),reinterpret_cast<std::uintptr_t>(r.stream),
        8192,next_,evidence_.epoch,r.position,r.session_id,"activation.layer.2.selected_positions"};
  }
  bool enter(const ResidentLaunchV1& request,Kind kind) noexcept {
    if (!active_ || evidence_.failed || pending_ || next_>=60 || (next_==55)!=(kind!=Kind::resident) ||
        !request.descriptor || request.tokens!=1 || !request.stream || request.position!=evidence_.position ||
        (evidence_.stream && (evidence_.stream!=reinterpret_cast<std::uintptr_t>(request.stream) ||
         evidence_.session_id!=request.session_id))) return fail();
    const auto& node=*request.descriptor;
    const auto& expected=detail::operations[next_];
    if (!detail::same(node.operation_id,expected.name) || !detail::same(node.kernel_id,expected.kernel) ||
        !detail::same(node.target_sm,"sm_121") || node.input_count!=expected.inputs ||
        node.output_count!=expected.outputs || node.mutable_state_count!=expected.states ||
        node.resident_operand_count!=expected.operands || node.workspace_bytes!=expected.workspace ||
        node.workspace_alignment!=256 || (node.workspace_bytes &&
        (!detail::range(request.workspace,node.workspace_bytes) || reinterpret_cast<std::uintptr_t>(request.workspace)%256 ||
         detail::overlaps(host_.data(),host_.size(),request.workspace,node.workspace_bytes))) ||
        !safe_views(node.inputs,request.inputs,node.input_count) ||
        !safe_views(node.outputs,request.outputs,node.output_count) ||
        !safe_views(node.mutable_state,request.mutable_state,node.mutable_state_count)) return fail();
    if (node.resident_operand_count && (!node.resident_operands || !request.resident_operands)) return fail();
    for (std::size_t i=0;i<node.resident_operand_count;++i) {
      const auto& v=node.resident_operands[i];
      if (!v.view_id || !*v.view_id || v.offset>std::numeric_limits<std::size_t>::max()-v.bytes ||
          !detail::range(request.resident_operands[i],v.bytes) ||
          detail::overlaps(host_.data(),host_.size(),request.resident_operands[i],v.bytes)) return fail();
    }
    // All capture descriptors are checked BEFORE any copy or native enqueue.
    for (const auto& c:detail::captures)
      if (c.node==next_ && ((seen_&(std::uint64_t{1}<<c.role)) ||
          !valid(view(request,c),pointer(request,c),roles[c.role],c.buffer))) return fail();
    if (!protected_writes(request)) return fail();
    if (next_==49) {
      const auto consumer=endpoint(request,request.inputs[2]);
      const auto& producer=evidence_.producer;
      if (!evidence_.producer_recorded || evidence_.consumer_recorded || producer.order!=37 ||
          consumer.pointer!=producer.pointer || consumer.bytes!=producer.bytes ||
          consumer.epoch!=producer.epoch || consumer.position!=producer.position ||
          consumer.session_id!=producer.session_id || consumer.stream!=producer.stream) return fail();
    }
    for (const auto& c:detail::captures)
      if (c.node==next_ && c.timing==detail::Timing::before && !copy(c.role,pointer(request,c),request.stream)) return fail();
    pending_request_=request; pending_=true; pending_kind_=kind;
    evidence_.stream=reinterpret_cast<std::uintptr_t>(request.stream); evidence_.session_id=request.session_id;
    if (kind==Kind::dispatch) ++evidence_.logical_dispatches;
    else {
      ++evidence_.total_launches;
      if (kind==Kind::routed) ++evidence_.routed_launches; else ++evidence_.resident_launches;
    }
    return true;
  }
  bool leave(const ResidentLaunchV1& request,Kind kind) noexcept {
    if (!active_ || evidence_.failed || !pending_ || pending_kind_!=kind ||
        request.descriptor!=pending_request_.descriptor || request.inputs!=pending_request_.inputs ||
        request.outputs!=pending_request_.outputs || request.mutable_state!=pending_request_.mutable_state ||
        request.resident_operands!=pending_request_.resident_operands || request.workspace!=pending_request_.workspace ||
        request.tokens!=pending_request_.tokens || request.position!=pending_request_.position ||
        request.session_id!=pending_request_.session_id || request.stream!=pending_request_.stream) return fail();
    if (next_==56 && evidence_.shared_captures!=1) return fail();
    for (const auto& c:detail::captures)
      if (c.node==next_ && c.timing==detail::Timing::after && !copy(c.role,pointer(request,c),request.stream)) return fail();
    // Register producer only after its real delegate and post-copy succeeded.
    if (next_==37) { evidence_.producer=endpoint(request,request.outputs[0]); evidence_.producer_recorded=true; }
    if (next_==49) { evidence_.consumer=endpoint(request,request.inputs[2]); evidence_.consumer_recorded=true; }
    pending_=false; ++next_; return true;
  }
  std::span<std::byte> host_;
  CopyAsync copy_;
  Evidence evidence_{};
  bool active_{},pending_{};
  Kind pending_kind_{Kind::resident};
  std::uint64_t epoch_{},seen_{};
  std::size_t next_{};
  ResidentLaunchV1 pending_request_{};
};

namespace detail {
struct Activation {
  ResidentKernelPluginV1 delegate;
  std::shared_ptr<const void> input;
  std::shared_ptr<Probe> probe;
};
struct Instance {
  Activation activation;
  void* delegate{};
  ~Instance() { if (delegate) activation.delegate.destroy(delegate); }
};
inline void* create(const void* opaque,const ResidentNodeDescriptorV1* const* nodes,
                    std::size_t count,const char** reason) noexcept {
  if (reason) *reason=nullptr;
  const auto* input=static_cast<const Activation*>(opaque);
  if (!input || !input->input || !input->probe) {
    if (reason) *reason="invalid prefix3 observation activation";
    return nullptr;
  }
  try {
    auto instance=std::make_unique<Instance>(Instance{*input,nullptr});
    instance->delegate=input->delegate.create(input->input.get(),nodes,count,reason);
    return instance->delegate ? instance.release() : nullptr;
  } catch (...) {
    if (reason) *reason="cannot create prefix3 observer";
    return nullptr;
  }
}
inline void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
inline std::int32_t launch(void* opaque,const ResidentLaunchV1* request) noexcept {
  const auto* instance=static_cast<const Instance*>(opaque);
  if (!instance || !instance->activation.probe->before(request))
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  const auto status=instance->activation.delegate.launch(instance->delegate,request);
  if (status!=0) { instance->activation.probe->poison(); return status; }
  return instance->activation.probe->after(request) ? status :
      static_cast<std::int32_t>(KernelStatusV1::launch_failure);
}
struct RoutedActivation {
  RoutedExpertKernelPluginV1 delegate;
  std::shared_ptr<const void> input;
  std::shared_ptr<Probe> probe;
};
struct RoutedInstance {
  RoutedActivation activation;
  void* delegate{};
  ~RoutedInstance() { if (delegate) activation.delegate.destroy(delegate); }
};
inline void* create_routed(const void* opaque,const PackageKernelDescriptor* package,const char** reason) noexcept {
  if (reason) *reason=nullptr;
  const auto* input=static_cast<const RoutedActivation*>(opaque);
  if (!input || !input->input || !input->probe) {
    if (reason) *reason="invalid prefix3 routed observation activation";
    return nullptr;
  }
  try {
    auto instance=std::make_unique<RoutedInstance>(RoutedInstance{*input,nullptr});
    instance->delegate=input->delegate.create(input->input.get(),package,reason);
    return instance->delegate ? instance.release() : nullptr;
  } catch (...) {
    if (reason) *reason="cannot create prefix3 routed observer";
    return nullptr;
  }
}
inline void destroy_routed(void* opaque) noexcept { delete static_cast<RoutedInstance*>(opaque); }
inline bool validate_routed(void* opaque,const ResidentNodeDescriptorV1* node,
                            const RoutedDomainDescriptorV1* domain,const char** reason) noexcept {
  const auto* instance=static_cast<const RoutedInstance*>(opaque);
  if (!instance) {
    if (reason) *reason="missing prefix3 routed instance";
    return false;
  }
  return instance->activation.delegate.validate_node(instance->delegate,node,domain,reason);
}
inline std::int32_t launch_routed(void* opaque,const RoutedExpertLaunchV1* request) noexcept {
  const auto* instance=static_cast<const RoutedInstance*>(opaque);
  if (!instance || !instance->activation.probe->before_routed(request))
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  const auto status=instance->activation.delegate.launch(instance->delegate,request);
  if (status!=0) { instance->activation.probe->poison(); return status; }
  return instance->activation.probe->after_routed(request) ? status :
      static_cast<std::int32_t>(KernelStatusV1::launch_failure);
}
template<class Plugin> inline bool identity(const Plugin& p) noexcept {
  if (p.abi_version!=kernel_plugin_abi_v1 || !p.plugin_id || !*p.plugin_id ||
      !p.kernel_ids || !p.kernel_count) return false;
  for (std::size_t i=0;i<p.kernel_count;++i)
    if (!p.kernel_ids[i] || !*p.kernel_ids[i]) return false;
  return true;
}
} // namespace detail
inline ResidentKernelBinding observe(const ResidentKernelPluginV1& plugin,
    std::shared_ptr<const void> input,std::shared_ptr<Probe> probe) {
  if (!input || !probe || !detail::identity(plugin) || !plugin.validate || !plugin.create || !plugin.destroy || !plugin.launch)
    throw std::invalid_argument("prefix3 probe requires a complete Resident Plugin and owners");
  auto wrapped=plugin;
  wrapped.create=&detail::create; wrapped.destroy=&detail::destroy; wrapped.launch=&detail::launch;
  return {wrapped,std::make_shared<const detail::Activation>(detail::Activation{plugin,input,probe})};
}
inline RoutedExpertKernelBinding observe_routed(const RoutedExpertKernelPluginV1& plugin,
    std::shared_ptr<const void> input,std::shared_ptr<Probe> probe) {
  if (!input || !probe || !detail::identity(plugin) || !plugin.validate_package || !plugin.create ||
      !plugin.destroy || !plugin.validate_node || !plugin.launch)
    throw std::invalid_argument("prefix3 probe requires a complete Routed Plugin and owners");
  auto wrapped=plugin;
  wrapped.create=&detail::create_routed; wrapped.destroy=&detail::destroy_routed;
  wrapped.validate_node=&detail::validate_routed; wrapped.launch=&detail::launch_routed;
  return {wrapped,std::make_shared<const detail::RoutedActivation>(detail::RoutedActivation{plugin,input,probe})};
}
inline bool shared_callback(const void* owner,const void* source,std::size_t bytes,void* stream) noexcept {
  return owner && const_cast<Probe*>(static_cast<const Probe*>(owner))->shared(source,bytes,stream);
}
} // namespace mirage::experiments::prefix3_probe

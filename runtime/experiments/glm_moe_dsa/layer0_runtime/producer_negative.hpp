#pragma once
// Private p64 fault experiment at the existing Resident Plugin seam.
// NOT a production device-content guard. Only the out-of-range experiment
// drains/readbacks before its consumer, to avoid deliberately submitting OOB.
// Storage is owned/preallocated; caller drains before reading/destroying it.
// No allocation, repack or substitute mathematics at launch.
#include "mirage/kernel_plugin.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>

namespace mirage::experiments::layer0_producer_negative {
enum class Case { control, selector_short_length, sparse_short_length, future_selected_id,
                  out_of_range_selected_id, swapped_mla_pages };
inline constexpr std::size_t ids_bytes = 8192, cache_bytes = 83968;
inline constexpr std::size_t audit_bytes = 2 * ids_bytes + 2 * cache_bytes;
inline constexpr std::string_view names[]{"control", "selector_short_length", "sparse_short_length",
    "future_selected_id", "out_of_range_selected_id", "swapped_mla_pages"};
inline std::string_view name(Case value) {
  const auto i=static_cast<std::size_t>(value);
  if (i>=std::size(names)) throw std::invalid_argument("unknown producer negative");
  return names[i];
}
inline Case parse(std::string_view value) {
  for (std::size_t i=0;i<std::size(names);++i) if (value==names[i]) return static_cast<Case>(i);
  throw std::invalid_argument("unknown producer negative");
}
struct DeviceOps {
  bool (*set_i32)(void*, std::int32_t, void*) noexcept{};
  bool (*copy_to_host)(void*, const void*, std::size_t, void*) noexcept{};
  bool (*copy_device)(void*, const void*, std::size_t, void*) noexcept{};
  bool (*drain)(void*) noexcept{};
};
struct Storage {
  void* swapped_cache{};
  std::span<std::byte> audit;
  std::shared_ptr<const void> owner;
};
struct Evidence {
  unsigned injections{},selector_calls{},sparse_calls{},selector_at_fault{},sparse_at_fault{};
  unsigned audit_parts{};
  std::uint64_t selector_position{},sparse_position{};
  bool producer_pointer_matched{},preconsumer_rejected{},failed{};
};
inline bool range(const void* value,std::size_t bytes,std::size_t alignment) noexcept {
  const auto p=reinterpret_cast<std::uintptr_t>(value);
  return p && bytes && p%alignment==0 && p<=std::numeric_limits<std::uintptr_t>::max()-bytes;
}
inline bool overlap(const void* a,std::size_t an,const void* b,std::size_t bn) noexcept {
  const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
  return x<y+bn && y<x+an; // all operand ranges have already been checked
}
struct Injection final {
  const Case selected;
  const Storage storage;
  const DeviceOps ops;
  Evidence evidence;
  const void* selector_device{};
  void* fault_stream{};
  std::uint64_t fault_session{};
  Injection(Case value,Storage memory,DeviceOps operations)
      : selected(value),storage(std::move(memory)),ops(operations) {
    (void)name(value);
    if (!storage.owner || storage.owner.use_count()==0 || storage.audit.size()!=audit_bytes ||
        !range(storage.audit.data(),audit_bytes,4) || !range(storage.swapped_cache,cache_bytes,256) ||
        overlap(storage.audit.data(),audit_bytes,storage.swapped_cache,cache_bytes) ||
        !ops.set_i32 || !ops.copy_to_host || !ops.copy_device || !ops.drain)
      throw std::invalid_argument("negative requires owned complete preallocated storage/IO");
    std::memset(storage.audit.data(),0,audit_bytes);
  }
};
namespace detail {
struct Activation {
  ResidentKernelPluginV1 delegate;
  std::shared_ptr<const void> input;
  std::shared_ptr<Injection> injection;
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
  if (!input || !input->input || input->input.use_count()==0 ||
      !input->injection || input->injection.use_count()==0) return nullptr;
  try {
    auto instance=std::make_unique<Instance>(Instance{*input,nullptr});
    instance->delegate=input->delegate.create(input->input.get(),nodes,count,reason);
    return instance->delegate ? instance.release() : nullptr;
  } catch (...) { return nullptr; }
}
inline void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
inline std::int32_t fail(Injection& state,KernelStatusV1 status) noexcept {
  state.evidence.failed=true;
  return static_cast<std::int32_t>(status);
}
inline bool audit_disjoint(const ResidentLaunchV1& request,const Injection& state) noexcept {
  const auto& node=*request.descriptor;
  const auto safe=[&](const void* pointer,std::size_t bytes) noexcept {
    return range(pointer,bytes,16) &&
        !overlap(pointer,bytes,state.storage.audit.data(),audit_bytes) &&
        !overlap(pointer,bytes,state.storage.swapped_cache,cache_bytes);
  };
  const auto views_safe=[&](const RuntimeTensorDescriptorV1* views,std::size_t count,
                            const auto* pointers) noexcept {
    if (count>3 || (count && (!views || !pointers))) return false;
    for (std::size_t i=0;i<count;++i) if (!safe(pointers[i],views[i].bytes)) return false;
    return true;
  };
  // These two actual Plugins have no Resident/mutable-state pointer lists.
  return node.mutable_state_count==0 && node.resident_operand_count==0 &&
      views_safe(node.inputs,node.input_count,request.inputs) &&
      views_safe(node.outputs,node.output_count,request.outputs) &&
      (!node.workspace_bytes || safe(request.workspace,node.workspace_bytes));
}
inline std::int32_t launch(void* opaque,const ResidentLaunchV1* request) noexcept {
  const auto* instance=static_cast<const Instance*>(opaque);
  if (!instance) return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  auto& state=*instance->activation.injection;
  if (!request || !request->descriptor || !request->descriptor->operation_id)
    return fail(state,KernelStatusV1::invalid_launch);
  auto& evidence=state.evidence;
  if (evidence.failed || request->tokens!=1 || request->position>=65 ||
      reinterpret_cast<std::uintptr_t>(request->stream)<=2)
    return fail(state,KernelStatusV1::invalid_launch);
  const auto& node=*request->descriptor;
  const bool selector=std::strcmp(node.operation_id,"layer.0.indexer_topk")==0;
  const bool sparse=std::strcmp(node.operation_id,"layer.0.sparse_attention")==0;
  if (!selector && !sparse) return fail(state,KernelStatusV1::invalid_launch);
  auto call=[&](const ResidentLaunchV1* actual) noexcept {
    if (selector) ++evidence.selector_calls; else ++evidence.sparse_calls;
    if (actual->position==63 && request->position==64) ++evidence.injections;
    const auto status=instance->activation.delegate.launch(instance->delegate,actual);
    if (status!=0) evidence.failed=true;
    return status;
  };
  if (request->position!=64) {
    if (evidence.selector_at_fault) return fail(state,KernelStatusV1::invalid_launch);
    return call(request);
  }
  if (!audit_disjoint(*request,state)) return fail(state,KernelStatusV1::invalid_launch);
  auto* audit=state.storage.audit.data();
  if (selector) {
    if (evidence.selector_at_fault || !node.outputs || node.output_count!=1 ||
        node.outputs[0].bytes!=ids_bytes || !request->outputs ||
        !range(request->outputs[0],ids_bytes,16) ||
        overlap(request->outputs[0],ids_bytes,audit,audit_bytes))
      return fail(state,KernelStatusV1::invalid_launch);
    state.fault_stream=request->stream; state.fault_session=request->session_id;
    state.selector_device=request->outputs[0]; ++evidence.selector_at_fault;
    auto actual=*request;
    if (state.selected==Case::selector_short_length) actual.position=63;
    evidence.selector_position=actual.position;
    const auto status=call(&actual);
    if (status!=0) return status;
    if (!state.ops.copy_to_host(audit,state.selector_device,ids_bytes,request->stream))
      return fail(state,KernelStatusV1::launch_failure);
    evidence.audit_parts|=1;
    if (state.selected==Case::future_selected_id || state.selected==Case::out_of_range_selected_id) {
      const auto id=state.selected==Case::future_selected_id ? 65 : 128;
      if (!state.ops.set_i32(request->outputs[0],id,request->stream))
        return fail(state,KernelStatusV1::launch_failure);
      ++evidence.injections;
    }
    return 0;
  }
  if (evidence.selector_at_fault!=1 || evidence.sparse_at_fault || evidence.audit_parts!=1 ||
      state.fault_stream!=request->stream || state.fault_session!=request->session_id ||
      !node.inputs || node.input_count!=3 || node.inputs[0].bytes!=73728 ||
      node.inputs[1].bytes!=cache_bytes || node.inputs[2].bytes!=ids_bytes || !request->inputs ||
      request->inputs[2]!=state.selector_device || !range(request->inputs[0],73728,16) ||
      !range(request->inputs[1],cache_bytes,16) ||
      overlap(request->inputs[1],cache_bytes,audit,audit_bytes) ||
      overlap(request->inputs[1],cache_bytes,state.storage.swapped_cache,cache_bytes) ||
      overlap(request->inputs[0],73728,state.storage.swapped_cache,cache_bytes) ||
      overlap(request->inputs[2],ids_bytes,state.storage.swapped_cache,cache_bytes))
    return fail(state,KernelStatusV1::invalid_launch);
  evidence.producer_pointer_matched=true;
  if (!state.ops.copy_to_host(audit+ids_bytes,request->inputs[2],ids_bytes,request->stream) ||
      !state.ops.copy_to_host(audit+2*ids_bytes,request->inputs[1],cache_bytes,request->stream))
    return fail(state,KernelStatusV1::launch_failure);
  evidence.audit_parts|=6;
  if (state.selected==Case::out_of_range_selected_id) {
    // Diagnostic guard only. Actual copied device content, AFTER stream drain.
    if (!state.ops.drain(request->stream)) return fail(state,KernelStatusV1::launch_failure);
    std::int32_t actual{};
    std::memcpy(&actual,audit+ids_bytes,4);
    if (actual!=128) return fail(state,KernelStatusV1::launch_failure);
    evidence.preconsumer_rejected=true;
    return fail(state,KernelStatusV1::invalid_launch);
  }
  const auto* original=static_cast<const std::byte*>(request->inputs[1]);
  auto* swapped=static_cast<std::byte*>(state.storage.swapped_cache);
  const void* submitted=original;
  if (state.selected==Case::swapped_mla_pages) {
    if (!state.ops.copy_device(swapped,original+41984,41984,request->stream) ||
        !state.ops.copy_device(swapped+41984,original,41984,request->stream))
      return fail(state,KernelStatusV1::launch_failure);
    submitted=swapped; ++evidence.injections;
  }
  if (!state.ops.copy_to_host(audit+2*ids_bytes+cache_bytes,submitted,cache_bytes,request->stream))
    return fail(state,KernelStatusV1::launch_failure);
  evidence.audit_parts|=8;
  const void* inputs[]{request->inputs[0],submitted,request->inputs[2]};
  auto actual=*request;
  actual.inputs=inputs;
  if (state.selected==Case::sparse_short_length) actual.position=63;
  evidence.sparse_position=actual.position; ++evidence.sparse_at_fault;
  return call(&actual);
}
} // namespace detail
inline ResidentKernelBinding inject(const ResidentKernelPluginV1& delegate,
                                    std::shared_ptr<const void> input,
                                    std::shared_ptr<Injection> injection) {
  if (!input || input.use_count()==0 || !injection || injection.use_count()==0 ||
      delegate.abi_version!=kernel_plugin_abi_v1 ||
      !delegate.validate || !delegate.create || !delegate.destroy || !delegate.launch ||
      delegate.launch==&detail::launch)
    throw std::invalid_argument("negative experiment requires an owned actual Plugin");
  auto plugin=delegate;
  plugin.create=&detail::create; plugin.destroy=&detail::destroy; plugin.launch=&detail::launch;
  return {plugin,std::make_shared<const detail::Activation>(detail::Activation{delegate,input,injection})};
}
} // namespace mirage::experiments::layer0_producer_negative

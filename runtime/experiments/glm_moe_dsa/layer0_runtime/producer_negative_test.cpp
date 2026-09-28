// Synthetic external Plugin/Driver seam. Never model numerical evidence.
#include "producer_negative.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace mirage;
namespace p=mirage::experiments::layer0_producer_negative;
namespace {
void require(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }
struct Memory {
  alignas(256) std::array<std::byte,p::cache_bytes> scratch{},cache{};
  alignas(256) std::array<std::byte,73728> query{};
  alignas(256) std::array<std::int32_t,2048> selected{};
  std::array<std::byte,p::audit_bytes> audit{};
  std::uint64_t selector_position{},sparse_position{};
  unsigned selector_calls{},sparse_calls{};
  const void* consumed_cache{};
  Memory() {
    selected.fill(-1);
    std::fill_n(cache.data(),41984,std::byte{0x11});
    std::fill_n(cache.data()+41984,41984,std::byte{0x22});
  }
};
bool validate(const ResidentNodeDescriptorV1*,const char**) { return true; }
void* create(const void* input,const ResidentNodeDescriptorV1* const*,std::size_t,const char**) {
  return const_cast<void*>(input);
}
void destroy(void*) {}
std::int32_t launch(void* opaque,const ResidentLaunchV1* request) {
  auto& actual=*static_cast<Memory*>(opaque);
  if (std::string_view(request->descriptor->operation_id)=="layer.0.indexer_topk") {
    ++actual.selector_calls; actual.selector_position=request->position;
    // External synthetic producer; no CUDA/model numerical emulation.
    actual.selected.fill(-1);
    for (std::size_t i=0;i<=request->position;++i) actual.selected[i]=static_cast<std::int32_t>(i);
  } else {
    ++actual.sparse_calls; actual.sparse_position=request->position;
    actual.consumed_cache=request->inputs[1];
  }
  return 0;
}
const char* ids[]{"glm_moe_dsa.sparse_indexer_topk.v1","glm_moe_dsa.sparse_mla_attention.v1"};
const ResidentKernelPluginV1 delegate{kernel_plugin_abi_v1,"external.test",ids,2,validate,create,destroy,launch};
bool set_i32(void* p,std::int32_t value,void*) noexcept { std::memcpy(p,&value,4); return true; }
bool copy(void* dest,const void* src,std::size_t n,void*) noexcept { std::memcpy(dest,src,n); return true; }
bool drain(void*) noexcept { return true; }
struct Fixture {
  std::shared_ptr<Memory> memory=std::make_shared<Memory>();
  std::shared_ptr<p::Injection> state;
  ResidentKernelBinding binding;
  RuntimeTensorDescriptorV1 output{},inputs[3]{};
  ResidentNodeDescriptorV1 selector{},sparse{};
  void* outputs[1]{memory->selected.data()};
  const void* values[3]{memory->query.data(),memory->cache.data(),memory->selected.data()};
  ResidentLaunchV1 request{};
  void* instance{};
  explicit Fixture(p::Case selected) {
    state=std::make_shared<p::Injection>(selected,
        p::Storage{memory->scratch.data(),memory->audit,memory},p::DeviceOps{set_i32,copy,copy,drain});
    binding=p::inject(delegate,memory,state);
    output.bytes=8192;
    inputs[0].bytes=73728; inputs[1].bytes=p::cache_bytes; inputs[2].bytes=8192;
    selector.operation_id="layer.0.indexer_topk"; selector.outputs=&output; selector.output_count=1;
    sparse.operation_id="layer.0.sparse_attention"; sparse.inputs=inputs; sparse.input_count=3;
    const ResidentNodeDescriptorV1* nodes[]{&selector,&sparse};
    instance=binding.plugin.create(binding.activation_input.get(),nodes,2,nullptr);
    require(instance!=nullptr,"negative activation failed");
    request.outputs=outputs; request.inputs=values; request.position=64; request.tokens=1;
    request.session_id=17; request.stream=reinterpret_cast<void*>(0x2000);
  }
  ~Fixture() { binding.plugin.destroy(instance); }
  std::int32_t select() { request.descriptor=&selector; return binding.plugin.launch(instance,&request); }
  std::int32_t consume() { request.descriptor=&sparse; return binding.plugin.launch(instance,&request); }
  std::int32_t audit_id(std::size_t part) const {
    std::int32_t value{}; std::memcpy(&value,memory->audit.data()+part*8192,4); return value;
  }
};
void short_selector_changes_only_actual_delegate_position() {
  Fixture f(p::Case::selector_short_length);
  require(f.select()==0 && f.consume()==0,"short selector pipeline failed");
  require(f.memory->selector_position==63 && f.memory->sparse_position==64 &&
          f.request.position==64 && f.memory->selected[64]==-1 && f.state->evidence.injections==1,
          "negative changed observations instead of real delegate context length");
}
void short_sparse_keeps_actual_upstream_request() {
  Fixture f(p::Case::sparse_short_length);
  require(f.select()==0 && f.consume()==0,"short sparse pipeline failed");
  require(f.memory->selector_position==64 && f.memory->sparse_position==63 &&
          f.request.position==64 && f.memory->selected[64]==64 && f.state->evidence.injections==1,
          "negative changed upstream rather than actual Sparse valid count");
}
void future_id_crosses_real_device_mutation_and_observation() {
  Fixture f(p::Case::future_selected_id);
  require(f.select()==0 && f.consume()==0,"future pipeline failed");
  require(f.memory->selected[0]==65 && f.audit_id(0)==0 && f.audit_id(1)==65 &&
          f.memory->sparse_calls==1 && f.state->evidence.injections==1,
          "future ID did not cross actual device/consumer seam");
}
void out_of_range_stops_before_actual_sparse() {
  Fixture f(p::Case::out_of_range_selected_id);
  require(f.select()==0,"out-of-range producer failed");
  require(f.consume()==static_cast<std::int32_t>(KernelStatusV1::invalid_launch) &&
          f.memory->sparse_calls==0 && f.audit_id(0)==0 && f.audit_id(1)==128 &&
          f.state->evidence.preconsumer_rejected && f.state->evidence.audit_parts==7,
          "unsafe ID crossed consumer instead of experimental content guard");
}
void swapped_pages_are_consumed_without_modifying_real_cache() {
  Fixture f(p::Case::swapped_mla_pages);
  require(f.select()==0 && f.consume()==0,"swapped pipeline failed");
  require(f.memory->consumed_cache==f.memory->scratch.data() &&
          f.request.inputs[1]==f.memory->cache.data() && f.state->evidence.injections==1 &&
          std::memcmp(f.memory->scratch.data(),f.memory->cache.data()+41984,41984)==0 &&
          std::memcmp(f.memory->scratch.data()+41984,f.memory->cache.data(),41984)==0 &&
          f.memory->cache[0]==std::byte{0x11} && f.memory->cache[41984]==std::byte{0x22},
          "actual consumer did not receive safely swapped physical pages");
}
void control_preserves_and_observes_actual_producer_and_consumed_bytes() {
  Fixture f(p::Case::control);
  require(f.select()==0 && f.consume()==0,"control pipeline failed");
  require(f.state->evidence.audit_parts==15 && f.state->evidence.injections==0 &&
          f.memory->selector_calls==1 && f.memory->sparse_calls==1 &&
          std::memcmp(f.memory->audit.data(),f.memory->selected.data(),8192)==0 &&
          std::memcmp(f.memory->audit.data()+8192,f.memory->selected.data(),8192)==0 &&
          std::memcmp(f.memory->audit.data()+16384,f.memory->cache.data(),83968)==0 &&
          std::memcmp(f.memory->audit.data()+100352,f.memory->cache.data(),83968)==0,
          "control lacks real producer/consumer audit bytes");
}
}
int main() {
  try {
    short_selector_changes_only_actual_delegate_position();
    short_sparse_keeps_actual_upstream_request();
    future_id_crosses_real_device_mutation_and_observation();
    out_of_range_stops_before_actual_sparse();
    swapped_pages_are_consumed_without_modifying_real_cache();
    control_preserves_and_observes_actual_producer_and_consumed_bytes();
  } catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
  std::cout<<"producer negative seam passed\n";
}

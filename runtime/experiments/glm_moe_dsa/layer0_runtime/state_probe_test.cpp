// Host contract test at the existing v1 Plugin seam. Only the external
// asynchronous device-copy operation is substituted; no model math is emulated.
#include "state_probe.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace p = mirage::experiments::layer0_state_probe;
using namespace mirage;
namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
struct Copy { void* host; const void* device; std::size_t bytes; void* stream; };
std::vector<Copy> pending;
bool copy_failure{};
unsigned copy_attempts{}, fail_copy_at{};
bool copy_async(void* host, const void* device, std::size_t bytes, void* stream) noexcept {
  if (++copy_attempts == fail_copy_at || copy_failure) return false;
  pending.push_back({host, device, bytes, stream});
  return true;
}
void drain() {
  for (const auto& copy : pending) std::memcpy(copy.host, copy.device, copy.bytes);
  pending.clear();
}
int creates{}, destroys{}, launches{};
std::int32_t delegate_status{};
bool validate(const ResidentNodeDescriptorV1*, const char**) { return true; }
void* create(const void* input, const ResidentNodeDescriptorV1* const*, std::size_t,
             const char**) {
  ++creates;
  return const_cast<void*>(input);
}
void destroy(void*) { ++destroys; }
std::int32_t launch(void*, const ResidentLaunchV1*) { ++launches; return delegate_status; }
constexpr const char* ids[]{"synthetic.state-source.v1"};
const ResidentKernelPluginV1 delegate{
    kernel_plugin_abi_v1, "synthetic.state-source", ids, 1,
    validate, create, destroy, launch};

struct Fixture {
  std::array<std::byte, 12288> hidden{}, residual{};
  std::array<std::byte, 83968> mla{};
  std::array<std::byte, 16896> index{};
  std::array<std::byte, 8192> topk{};
  RuntimeTensorDescriptorV1 bf{"fixture.hidden",12288,ScalarType::bf16,2,{1,6144},{6144,1}};
  RuntimeTensorDescriptorV1 states[2]{
      {"fixture.mla",83968,ScalarType::uint8,3,{2,64,656},{41984,656,1}},
      {"fixture.index",16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}}};
  RuntimeTensorDescriptorV1 selected{"fixture.topk",8192,ScalarType::int32,2,{1,2048},{2048,1}};
  ResidentNodeDescriptorV1 node{};
  const void* inputs[1]{hidden.data()};
  void* outputs[1]{hidden.data()};
  void* mutable_state[2]{residual.data(),nullptr};
  ResidentLaunchV1 request{&node,inputs,outputs,mutable_state,nullptr,nullptr,1,7,0,
                         reinterpret_cast<void*>(0x2000)};
  void select(const char* operation, const char* kernel) {
    node = {operation,kernel,"sm_121",0,256,&bf,1,&bf,1,&bf,1,nullptr,0};
    mutable_state[0] = residual.data(); mutable_state[1] = nullptr;
    outputs[0] = hidden.data();
  }
};

void complete_state_snapshot_after_existing_stream_completion(std::uint64_t position = 0) {
  const int old_creates=creates, old_destroys=destroys, old_launches=launches;
  std::array<std::byte, 145920> bytes{};
  auto probe = std::make_shared<p::Probe>(bytes, &copy_async);
  const auto binding = p::observe(delegate, std::make_shared<const int>(17), probe);
  Fixture f;
  f.request.position=position;
  f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance = binding.plugin.create(binding.activation_input.get(), nodes, 1, nullptr);
  require(instance != nullptr && probe->begin(position), "cannot start observed Plugin");
  f.hidden.fill(std::byte{0x11}); f.residual.fill(std::byte{0x22});
  require(binding.plugin.launch(instance, &f.request) == 0, "capture input hidden");
  drain(); // Existing caller stream event completes before an activation can be reused.
  f.select("layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1");
  require(binding.plugin.launch(instance, &f.request) == 0, "capture residual"); drain();
  f.select("layer.0.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1");
  f.node.mutable_state = f.states; f.node.mutable_state_count = 2;
  f.mutable_state[0] = f.mla.data(); f.mutable_state[1] = f.index.data();
  f.mla.fill(std::byte{0x33}); f.index.fill(std::byte{0x44});
  require(binding.plugin.launch(instance, &f.request) == 0, "capture both complete caches"); drain();
  f.select("layer.0.indexer_topk", "glm_moe_dsa.sparse_indexer_topk.v1");
  f.node.outputs = &f.selected; f.outputs[0] = f.topk.data(); f.topk.fill(std::byte{0x55});
  require(binding.plugin.launch(instance, &f.request) == 0, "capture selected positions"); drain();
  f.select("layer.0.dense_swiglu", "glm_moe_dsa.fp8_dense_swiglu.v1");
  f.hidden.fill(std::byte{0x66});
  require(binding.plugin.launch(instance, &f.request) == 0, "capture layer output");
  require(std::all_of(bytes.begin()+12288,bytes.begin()+24576,
                      [](auto value){return value==std::byte{0};}),
          "state copy became visible before caller completion");
  drain();
  require(probe->finish(), "six state captures did not close");
  const std::array<std::size_t,7> offsets{0,12288,24576,36864,120832,137728,145920};
  const std::array<std::byte,6> values{
      std::byte{0x11},std::byte{0x66},std::byte{0x22},std::byte{0x33},std::byte{0x44},std::byte{0x55}};
  for (std::size_t i=0;i<values.size();++i)
    require(std::all_of(bytes.begin()+offsets[i],bytes.begin()+offsets[i+1],
                        [&](auto value){return value==values[i];}),
            "observed state role/order/extent differs");
  binding.plugin.destroy(instance);
  require(creates==old_creates+1 && destroys==old_destroys+1 && launches==old_launches+5,
          "delegate lifecycle differs");
}
void frame_position_is_bounded_and_cannot_change_mid_frame() {
  std::array<std::byte,145920> bytes{};
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  const auto binding=p::observe(delegate,std::make_shared<const int>(41),probe);
  Fixture f;
  f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && !probe->begin(128) && !probe->begin(UINT64_MAX) && probe->begin(63),
          "frame position accepted outside the bounded Package capacity");
  f.request.position=63;
  require(binding.plugin.launch(instance,&f.request)==0,"declared nonzero position rejected");
  drain();
  f.select("layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1");
  f.request.position=64;
  const int before=launches;
  require(binding.plugin.launch(instance,&f.request)!=0 && launches==before && pending.empty() &&
          !probe->finish() && !probe->begin(64),"changed position reached delegate or escaped poison");
  binding.plugin.destroy(instance);
}
void failed_delegate_cannot_publish_or_continue_capture() {
  std::array<std::byte,145920> bytes{};
  auto probe=std::make_shared<p::Probe>(bytes, &copy_async);
  const auto binding=p::observe(delegate,std::make_shared<const int>(19),probe);
  Fixture f;
  f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && probe->begin(),"cannot start failing delegate test");
  delegate_status=3;
  require(binding.plugin.launch(instance,&f.request)==3 && pending.empty(),
          "delegate error lost or copied failed output");
  delegate_status=0;
  require(binding.plugin.launch(instance,&f.request)!=0 && pending.empty() &&
          !probe->finish() && !probe->begin(),"failed probe accepted more state or reset");
  binding.plugin.destroy(instance);
}
void invalid_or_duplicate_capture_never_publishes_a_snapshot() {
  for (unsigned kind=0;kind<8;++kind) {
    std::array<std::byte,145920> bytes{};
    auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
    const auto binding=p::observe(delegate,std::make_shared<const int>(23),probe);
    Fixture f;
    f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
    const ResidentNodeDescriptorV1* nodes[]{&f.node};
    auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
    require(instance && probe->begin(),"cannot begin rejection case");
    if (kind>=5) {
      require(binding.plugin.launch(instance,&f.request)==0,"first capture rejected"); drain();
      if (kind==6) {
        f.select("layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1");
        f.request.session_id=9;
      }
      if (kind==7) {
        f.select("layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1");
        f.request.stream=reinterpret_cast<void*>(0x4000);
      }
    }
    if (kind==0) f.bf.bytes=12286;
    if (kind==1) f.bf.element_strides[1]=2;
    if (kind==2) f.request.position=1;
    if (kind==3) f.node.kernel_id="wrong.kernel";
    if (kind==4) f.inputs[0]=nullptr;
    const int before=launches;
    require(binding.plugin.launch(instance,&f.request)!=0 && pending.empty() && launches==before &&
            !probe->finish() && !probe->begin(),"invalid capture reached delegate or was publishable");
    binding.plugin.destroy(instance);
  }
}
void external_copy_failure_is_fail_closed_and_owner_is_retained() {
  std::array<std::byte,145920> bytes{};
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  auto owner=std::make_shared<const int>(29);
  std::weak_ptr<const int> weak=owner;
  auto binding=p::observe(delegate,owner,probe);
  Fixture f;
  f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  const auto destroy_instance=binding.plugin.destroy;
  const auto launch_instance=binding.plugin.launch;
  owner.reset(); binding.activation_input.reset();
  require(instance && !weak.expired() && probe->begin(),"observer lost delegate activation owner");
  copy_failure=true;
  require(launch_instance(instance,&f.request)==static_cast<std::int32_t>(KernelStatusV1::launch_failure) &&
          pending.empty(),"copy error not propagated");
  copy_failure=false;
  require(launch_instance(instance,&f.request)!=0 && !probe->finish() && !probe->begin(),
          "failed copy allowed reuse/publication");
  destroy_instance(instance);
  require(weak.expired(),"observer leaked delegate owner");
}
void incomplete_snapshot_cannot_finish_or_reset() {
  std::array<std::byte,145920> bytes{};
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  const auto binding=p::observe(delegate,std::make_shared<const int>(31),probe);
  Fixture f;
  f.select("layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1");
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && probe->begin() && binding.plugin.launch(instance,&f.request)==0,
          "cannot capture incomplete prefix");
  drain();
  require(!probe->finish() && !probe->begin(),"missing five states accepted or reset");
  binding.plugin.destroy(instance);
}
void partial_cache_copy_failure_requires_drain_without_publication() {
  std::array<std::byte,145920> bytes{};
  auto probe=std::make_shared<p::Probe>(bytes,&copy_async);
  const auto binding=p::observe(delegate,std::make_shared<const int>(37),probe);
  Fixture f;
  f.select("layer.0.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1");
  f.node.mutable_state=f.states; f.node.mutable_state_count=2;
  f.mutable_state[0]=f.mla.data(); f.mutable_state[1]=f.index.data();
  f.mla.fill(std::byte{0x73}); f.index.fill(std::byte{0x74});
  const ResidentNodeDescriptorV1* nodes[]{&f.node};
  auto* instance=binding.plugin.create(binding.activation_input.get(),nodes,1,nullptr);
  require(instance && probe->begin(),"cannot begin partial cache copy failure");
  copy_attempts=0; fail_copy_at=2;
  require(binding.plugin.launch(instance,&f.request)==3 && pending.size()==1 &&
          pending[0].stream==f.request.stream && !probe->finish(),
          "second copy failure lost earlier queued work or published partial state");
  fail_copy_at=0;
  drain(); // Same obligation as ModelSession's failed-launch quiesce, before host retirement.
  require(bytes[36864]==std::byte{0x73} && bytes[120832]==std::byte{0} && !probe->begin(),
          "partial copy was reused or crossed its host range");
  binding.plugin.destroy(instance);
}
}
int main() {
  try {
    complete_state_snapshot_after_existing_stream_completion();
    for (const auto position : {1U,63U,64U,127U})
      complete_state_snapshot_after_existing_stream_completion(position);
    frame_position_is_bounded_and_cannot_change_mid_frame();
    failed_delegate_cannot_publish_or_continue_capture();
    invalid_or_duplicate_capture_never_publishes_a_snapshot();
    external_copy_failure_is_fail_closed_and_owner_is_retained();
    incomplete_snapshot_cannot_finish_or_reset();
    partial_cache_copy_failure_requires_drain_without_publication();
    std::cout << "state probe contract passed\n";
  } catch(const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}

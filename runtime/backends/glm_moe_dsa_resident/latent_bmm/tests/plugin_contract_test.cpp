#include "mirage/backends/glm_moe_dsa_resident/latent_bmm_plugin.hpp"

#include <cublas_v2.h>
#include <cuda.h>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

std::atomic_bool forbid_bmm_heap{false};
void* operator new(std::size_t bytes) {
  if (forbid_bmm_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t alignment) {
  if (forbid_bmm_heap.load(std::memory_order_relaxed)) throw std::bad_alloc();
  void* pointer{};
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), bytes == 0 ? 1 : bytes) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes, std::align_val_t alignment) { return ::operator new(bytes, alignment); }
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, const std::nothrow_t& tag) noexcept { return ::operator new(bytes, tag); }
void* operator new(std::size_t bytes, std::align_val_t alignment, const std::nothrow_t&) noexcept {
  try { return ::operator new(bytes, alignment); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t& tag) noexcept {
  return ::operator new(bytes, alignment, tag);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t, const std::nothrow_t&) noexcept { std::free(pointer); }

struct cublasContext {
  std::atomic<void*> stream{}, workspace{};
  std::atomic_bool transaction{};
  CUcontext context{};
  bool alive{}, math{}, host_scalars{};
};

namespace {
using namespace mirage;
using mirage::backends::glm_moe_dsa_resident::latent_bmm_plugin;
using mirage::backends::glm_moe_dsa_resident::LatentBmmActivationInput;

void require(bool ok, const char* reason) {
  if (!ok) { std::cerr << reason << '\n'; std::exit(1); }
}
void* address(std::uintptr_t value) { return reinterpret_cast<void*>(value); }
enum Operation { init, current, device, attribute, push, pop, stream_create, drain,
                 stream_destroy, allocate, release, zero, create_handle, destroy_handle,
                 math_mode, pointer_mode, bind_stream, bind_workspace, gemm, clear_bindings, op_count };
struct Driver {
  CUcontext context{address(0xc000)}, previous{};
  int major{12}, minor{1}, sms{48};
  std::array<int,op_count> calls{};
  Operation fail{op_count};
  int fail_at{1}, handles{}, warmed_shapes{}, expected_capacity{1};
  bool memory_live{}, stream_live{}, pending{}, launch_pending{}, wrong_popped{};
  const void* input{}, *weight{};
  void* output{}, *workspace{};
  CUstream stream{};
  int m{}, n{};
  bool succeeds(Operation op) { return ++calls[op] != fail_at || fail != op; }
};
thread_local Driver driver;
cublasContext handles[8];
constexpr std::uintptr_t warm_memory = 0x80000000, warm_stream = 0x6000;
void reset() {
  driver = {};
  for (auto& handle : handles) {
    require(!handle.alive,"previous native handle leaked");
    handle.stream = nullptr; handle.workspace = nullptr; handle.transaction = false;
    handle.math = handle.host_scalars = false;
  }
}
struct Node {
  RuntimeTensorDescriptorV1 input, output;
  ResidentOperandDescriptorV1 weight;
  ResidentNodeDescriptorV1 descriptor;
  explicit Node(bool value = false, std::size_t capacity = 1)
      : input{"input", capacity*(value ? 65536UL : 32768UL), ScalarType::bf16, 3,
              {static_cast<std::int64_t>(capacity),64,value ? 512 : 256,0},
              {value ? 32768 : 16384,value ? 512 : 256,1,0}},
        output{"output", capacity*(value ? 32768UL : 65536UL), ScalarType::bf16, 3,
               {static_cast<std::int64_t>(capacity),64,value ? 256 : 512,0},
               {value ? 16384 : 32768,value ? 256 : 512,1,0}},
        weight{"weight",4096,value ? 16777216UL : 12582912UL,ScalarType::bf16,3,
               {64,value ? 512 : 192,value ? 256 : 512,0},
               {value ? 131072 : 98304,value ? 256 : 512,1,0}},
        descriptor{"opaque-node",value ? "glm_moe_dsa.value_latent_bmm.v1" : "glm_moe_dsa.q_latent_bmm.v1",
                   "sm_121",33554432,256,&input,1,&output,1,nullptr,0,&weight,1} {}
};
struct Request {
  const void* inputs[1]{address(0x100000)};
  void* outputs[1]{address(0x200000)};
  const void* operands[1]{address(0x10000000)};
  ResidentLaunchV1 request;
  explicit Request(const Node& node, std::size_t tokens = 1)
      : request{&node.descriptor,inputs,outputs,nullptr,operands,address(0x30000000),tokens,7,42,address(0x50000000)} {}
};

void descriptors() {
  const auto& plugin = latent_bmm_plugin();
  require(plugin.abi_version == kernel_plugin_abi_v1 && plugin.kernel_count == 2,
          "both BMM IDs must use one v1 Plugin");
  require(std::strcmp(plugin.kernel_ids[0], "glm_moe_dsa.q_latent_bmm.v1") == 0 &&
              std::strcmp(plugin.kernel_ids[1], "glm_moe_dsa.value_latent_bmm.v1") == 0,
          "BMM IDs differ from the Plan");
  for (bool value : {false,true}) {
    Node node(value);
    const char* reason = "not cleared";
    require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
            "exact contiguous BMM descriptor must be accepted");
    const auto rejected = [&](auto mutate) {
      Node bad(value); mutate(bad);
      require(!plugin.validate(&bad.descriptor,&reason) && reason != nullptr,
              "non-native BMM descriptor was accepted");
    };
    rejected([](auto& n) { n.descriptor.workspace_bytes = 33554944; });
    rejected([](auto& n) { n.input.shape[0] = 2; });
    rejected([](auto& n) { n.weight.element_strides[0] = 448; });
    rejected([](auto& n) { n.weight.offset = std::numeric_limits<std::size_t>::max()-15; });
    rejected([](auto& n) { n.output.element_strides[3] = 1; });
    rejected([](auto& n) { n.descriptor.operation_id = ""; });
    rejected([](auto& n) { n.descriptor.kernel_id = "other"; });
    rejected([](auto& n) { n.descriptor.target_sm = "sm_120"; });
    rejected([](auto& n) { n.descriptor.workspace_alignment = 16; });
    rejected([](auto& n) { n.descriptor.input_count = 2; });
    rejected([](auto& n) { n.descriptor.inputs = nullptr; });
    rejected([](auto& n) { n.descriptor.output_count = 0; });
    rejected([](auto& n) { n.descriptor.outputs = nullptr; });
    rejected([](auto& n) { n.descriptor.mutable_state_count = 1; });
    rejected([](auto& n) { n.descriptor.resident_operand_count = 2; });
    rejected([](auto& n) { n.descriptor.resident_operands = nullptr; });
    rejected([](auto& n) { n.input.dtype = ScalarType::fp32; });
    rejected([](auto& n) { n.input.rank = 2; });
    rejected([](auto& n) { n.input.bytes -= 2; });
    rejected([](auto& n) { n.input.buffer_id = nullptr; });
    rejected([](auto& n) { n.output.shape[3] = 1; });
    rejected([](auto& n) { n.output.bytes += 2; });
    rejected([](auto& n) { n.weight.rank = 4; });
    rejected([](auto& n) { n.weight.dtype = ScalarType::fp8_e4m3; });
    rejected([](auto& n) { n.weight.shape[0] = 1; });
    rejected([](auto& n) { n.weight.bytes -= 2; });
    rejected([](auto& n) { n.weight.offset += 1; });
    node.weight.offset = 0x400000;
    node.descriptor.mutable_state = &node.input;
    require(plugin.validate(&node.descriptor,nullptr),"relocation and zero-count pointers remain legal");
  }
  require(!plugin.validate(nullptr,nullptr),"null descriptor accepted");
}

void capacity_descriptors() {
  const auto& plugin=latent_bmm_plugin();
  for (bool value : {false,true}) {
    Node node(value,2);
    const char* reason="not cleared";
    require(plugin.validate(&node.descriptor,&reason) && reason == nullptr,
            "exact capacity-2 BMM descriptor must be accepted");
    const auto rejected=[&](auto mutate) {
      Node bad(value,2); mutate(bad);
      require(!plugin.validate(&bad.descriptor,&reason) && reason != nullptr,
              "invalid capacity-2 descriptor was accepted");
    };
    rejected([](auto& n) { n.input.shape[0]=1; n.input.bytes/=2; });
    rejected([](auto& n) { n.output.shape[0]=1; n.output.bytes/=2; });
    rejected([](auto& n) { n.input.element_strides[0]*=2; });
    rejected([](auto& n) { n.output.element_strides[0]*=2; });
    rejected([](auto& n) { n.input.bytes-=2; });
    rejected([](auto& n) { n.output.bytes+=2; });
    for (std::size_t capacity : {0,3}) {
      Node bad(value,capacity);
      require(!plugin.validate(&bad.descriptor,&reason) && reason != nullptr,
              "unsupported BMM capacity was accepted");
    }
  }
}

void prepared_capacity_submission() {
  const auto& plugin=latent_bmm_plugin();
  for (int prepared : {1,2}) {
    reset(); driver.expected_capacity=prepared;
    LatentBmmActivationInput input{driver.context,std::make_shared<int>(7)};
    void* instance{};
    {
      Node small, large(true,prepared);
      const ResidentNodeDescriptorV1* selected[]{&small.descriptor,&large.descriptor,&small.descriptor};
      const char* reason="not cleared";
      instance=plugin.create(&input,selected,3,&reason);
      require(instance != nullptr && reason == nullptr && driver.calls[gemm] == 2*prepared &&
                  driver.warmed_shapes == (prepared == 1 ? 3 : 15) && driver.calls[create_handle] == 1 &&
                  driver.calls[allocate] == 1 && driver.calls[zero] == 1 && driver.calls[drain] == 1 &&
                  driver.calls[release] == 1 && driver.calls[stream_destroy] == 1 &&
                  !driver.memory_live && !driver.stream_live && !driver.pending,
              "activation must prepare the maximum selected capacity and retire every warmup resource");
    }  // Create-time descriptors may be retired before any launch.
    for (std::size_t capacity : {1,2}) {
      for (std::size_t tokens=1; tokens<=capacity; ++tokens) {
        for (bool value : {false,true}) {
          Node node(value,capacity); Request request(node,tokens); driver.calls={};
          forbid_bmm_heap=true;
          const auto status=plugin.launch(instance,&request.request);
          forbid_bmm_heap=false;
          if (capacity > static_cast<std::size_t>(prepared)) {
            require(status == static_cast<int>(KernelStatusV1::incompatible_descriptor) &&
                        driver.calls[bind_stream] == 0 && driver.calls[allocate] == 0,
                    "capacity-1 activation admitted a valid capacity-2 descriptor");
            continue;
          }
          require(status == 0 && driver.n == static_cast<int>(tokens) && driver.m == (value ? 256 : 512) &&
                      driver.calls[gemm] == 1 && driver.calls[bind_stream] == 1 &&
                      driver.calls[bind_workspace] == 1 && driver.calls[clear_bindings] == 1 &&
                      driver.calls[allocate] == 0 && driver.calls[zero] == 0 && driver.calls[drain] == 0 &&
                      driver.calls[stream_create] == 0 && driver.calls[create_handle] == 0 &&
                      driver.input == request.inputs[0] && driver.weight == request.operands[0] &&
                      driver.output == request.outputs[0] && driver.workspace == request.request.workspace &&
                      driver.stream == request.request.stream,
                  "prepared capacity must accept each supported descriptor/token pair without setup or copy");
          require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
                  "capacity launch retained borrowed bindings");
          require(cuStreamSynchronize(request.request.stream) == 0,"capacity caller drain failed");
        }
      }
    }
    plugin.destroy(instance);
    require(driver.handles == 0,"capacity activation leaked its handle");
  }
}

void prepared_owned_submission() {
  reset();
  const auto& plugin = latent_bmm_plugin();
  require(plugin.create != nullptr && plugin.launch != nullptr && plugin.destroy != nullptr,
          "BMM activation/launch/destroy callbacks must be implemented");
  Node q, value(true);
  const ResidentNodeDescriptorV1* nodes[]{&q.descriptor,&value.descriptor,&q.descriptor};
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> weak = owner;
  LatentBmmActivationInput input{driver.context,owner};
  const char* reason = "not cleared";
  auto* instance = plugin.create(&input,nodes,3,&reason);
  require(instance != nullptr && reason == nullptr && driver.calls[create_handle] == 1 &&
              driver.calls[gemm] == 2 && driver.warmed_shapes == 3 && driver.calls[drain] == 1 && driver.calls[release] == 1 &&
              !driver.memory_live && !driver.stream_live && !driver.pending,
          "create must warm both unique shapes, drain and retire temporary resources");
  input.context_owner.reset(); owner.reset();
  require(!weak.expired(),"instance must retain the real context owner");
  for (const auto* node : {&q,&value}) {
    Request launch(*node);
    driver.calls = {};
    forbid_bmm_heap=true;
    const auto status=plugin.launch(instance,&launch.request);
    forbid_bmm_heap=false;
    require(status == 0 && driver.calls[gemm] == 1 &&
                driver.calls[bind_stream] == 1 && driver.calls[bind_workspace] == 1 &&
                driver.calls[clear_bindings] == 1 && driver.calls[allocate] == 0 && driver.calls[drain] == 0 &&
                driver.input == launch.inputs[0] && driver.weight == launch.operands[0] &&
                driver.output == launch.outputs[0] && driver.workspace == launch.request.workspace &&
                driver.stream == launch.request.stream && driver.m == node->output.shape[2],
            "launch must submit directly to the true output with no copy/setup/allocation/drain");
    require(!handles[0].stream.load() && !handles[0].workspace.load() && !handles[0].transaction.load(),
            "launch retained borrowed bindings");
    require(cuStreamSynchronize(launch.request.stream) == 0,"caller drain failed");
  }
  driver.context = address(0xd000);
  plugin.destroy(instance);
  require(weak.expired() && driver.context == address(0xd000) && driver.calls[push] == 1 &&
              driver.calls[pop] == 1 && driver.handles == 0,
          "destroy must retire in owned context, restore caller and release ownership");
}

void activation_failures(int capacity = 1) {
  reset(); driver.expected_capacity=capacity;
  const auto& plugin=latent_bmm_plugin();
  Node node(false,capacity);
  const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
  LatentBmmActivationInput input{driver.context,std::make_shared<int>(7)};
  const char* reason{};
  const auto rejected=[&](const void* opaque,const ResidentNodeDescriptorV1* const* selected,std::size_t count) {
    require(plugin.create(opaque,selected,count,&reason) == nullptr && reason != nullptr &&
                driver.calls[create_handle] == 0,"invalid activation reached native setup");
  };
  rejected(nullptr,nodes,1); rejected(&input,nullptr,1); rejected(&input,nodes,0);
  nodes[0]=nullptr; rejected(&input,nodes,1); nodes[0]=&node.descriptor;
  const auto owner=input.context_owner;
  input.context_owner.reset(); rejected(&input,nodes,1);
  input.context_owner=std::shared_ptr<const void>(std::shared_ptr<int>{},address(1)); rejected(&input,nodes,1);
  input.context_owner=owner;
  input.expected_context=nullptr; rejected(&input,nodes,1);
  input.expected_context=address(0xd000); rejected(&input,nodes,1);
  input.expected_context=driver.context;
  driver.minor=0; rejected(&input,nodes,1); driver.minor=1;
  driver.major=11; rejected(&input,nodes,1); driver.major=12;
  driver.sms=49; rejected(&input,nodes,1); driver.sms=48;
  input.context_owner=std::shared_ptr<const void>(owner,nullptr);
  auto* instance=plugin.create(&input,nodes,1,&reason);
  require(instance != nullptr,"real owning alias with null stored pointer must remain valid");
  plugin.destroy(instance);
  for (const auto operation : {init,current,device,attribute,create_handle,math_mode,pointer_mode,
                               stream_create,allocate,zero,bind_stream,bind_workspace,gemm}) {
    for (int occurrence=1; occurrence<=(operation >= bind_stream ? 2*capacity : 1); ++occurrence) {
      reset(); driver.expected_capacity=capacity; driver.fail=operation; driver.fail_at=occurrence;
      const auto references=input.context_owner.use_count();
      require(plugin.create(&input,nodes,1,&reason) == nullptr && reason != nullptr &&
                  driver.handles == 0 && !driver.memory_live && !driver.stream_live && !driver.pending &&
                  input.context_owner.use_count() == references,"failed create leaked temporary resources/owner");
    }
  }
  reset(); driver.expected_capacity=capacity; forbid_bmm_heap=true;
  instance=plugin.create(&input,nodes,1,&reason);
  forbid_bmm_heap=false;
  require(instance == nullptr && reason != nullptr && driver.calls[create_handle] == 0,"allocation failure escaped create");
  plugin.destroy(nullptr);
}

void launch_failures_and_ranges(std::size_t capacity = 1, std::size_t tokens = 1) {
  for (bool value : {false,true}) {
    reset(); driver.expected_capacity=static_cast<int>(capacity);
    Node node(value,capacity); const auto& plugin=latent_bmm_plugin();
    const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
    LatentBmmActivationInput input{driver.context,std::make_shared<int>(7)};
    auto* instance=plugin.create(&input,nodes,1,nullptr);
    require(instance != nullptr,"launch test activation failed");
    const auto rejected=[&](auto mutate,std::int32_t expected=static_cast<std::int32_t>(KernelStatusV1::invalid_launch)) {
      Request request(node,tokens); mutate(request); driver.calls={};
      require(plugin.launch(instance,&request.request) == expected && driver.calls[bind_stream] == 0,
              "invalid request reached cuBLAS or mutated the handle");
    };
    require(plugin.launch(nullptr,nullptr) == static_cast<int>(KernelStatusV1::invalid_launch) &&
                plugin.launch(instance,nullptr) == static_cast<int>(KernelStatusV1::invalid_launch),"null request admitted");
    rejected([](auto& r) { r.request.descriptor=nullptr; });
    rejected([](auto& r) { r.request.tokens=0; });
    rejected([&](auto& r) { r.request.tokens=capacity+1; });
    rejected([](auto& r) { r.request.inputs=nullptr; });
    rejected([](auto& r) { r.request.outputs=nullptr; });
    rejected([](auto& r) { r.request.resident_operands=nullptr; });
    rejected([](auto& r) { r.request.stream=nullptr; });
    for (int index=0; index<4; ++index) {
      for (auto bad : {std::uintptr_t{0},std::uintptr_t{1},std::numeric_limits<std::uintptr_t>::max()-255}) {
        rejected([&](auto& r) {
          if (index == 0) r.inputs[0]=address(bad);
          if (index == 1) r.operands[0]=address(bad);
          if (index == 2) r.outputs[0]=address(bad);
          if (index == 3) r.request.workspace=address(bad);
        });
      }
    }
    for (int writable=2; writable<4; ++writable) {
      for (int other=0; other<writable; ++other) {
        rejected([&](auto& r) {
          const void* pointers[]{r.inputs[0],r.operands[0],r.outputs[0]};
          if (writable == 2) r.outputs[0]=const_cast<void*>(pointers[other]);
          else r.request.workspace=const_cast<void*>(pointers[other]);
        });
      }
    }
    rejected([&](auto& r) { r.outputs[0]=address(0x100000+node.input.bytes-16); });
    rejected([&](auto& r) { r.inputs[0]=address(0x200000+node.output.bytes-16); });
    rejected([&](auto& r) { r.request.workspace=address(0x200000+node.output.bytes-256); });
    rejected([&](auto& r) {
      r.inputs[0]=address(std::numeric_limits<std::uintptr_t>::max()-node.input.bytes/2-15);
    });
    rejected([&](auto& r) {
      r.outputs[0]=address(std::numeric_limits<std::uintptr_t>::max()-node.output.bytes/2-15);
    });
    rejected([&](auto& r) { r.outputs[0]=address(0x10000000+node.weight.bytes-16); });
    rejected([](auto& r) { r.outputs[0]=address(0x32000000-16); });
    node.descriptor.workspace_bytes=0;
    rejected([](auto&) {},static_cast<int>(KernelStatusV1::incompatible_descriptor));
    node.descriptor.workspace_bytes=33554432;
    driver.context=address(0xd000);
    rejected([](auto&) {},static_cast<int>(KernelStatusV1::launch_failure));
    driver.context=input.expected_context;
    driver.fail=current;
    rejected([](auto&) {},static_cast<int>(KernelStatusV1::launch_failure));
    driver.fail=op_count;
    for (int legal=0; legal<5; ++legal) {
      Request request(node,tokens);
      if (legal == 0) request.inputs[0]=request.operands[0];  // read/read sharing
      if (legal == 1) request.outputs[0]=address(0x32000000);  // adjacent to full workspace
      if (legal == 2) request.outputs[0]=address(std::numeric_limits<std::uintptr_t>::max()-node.output.bytes-15);
      if (legal == 3) request.outputs[0]=address(0x100000+node.input.bytes);
      if (legal == 4) request.inputs[0]=address(0x200000+node.output.bytes);
      require(plugin.launch(instance,&request.request) == 0,"legal read alias/adjacency/upper range rejected");
      require(cuStreamSynchronize(request.request.stream) == 0,"caller drain failed");
    }
    for (const auto operation : {bind_stream,bind_workspace,gemm}) {
      Request request(node,tokens); driver.calls={}; driver.fail=operation;
      require(plugin.launch(instance,&request.request) == static_cast<int>(KernelStatusV1::launch_failure) &&
                  driver.calls[clear_bindings] == 1 && !handles[0].stream.load() && !handles[0].workspace.load() &&
                  driver.calls[allocate] == 0 && driver.calls[drain] == 0,"failed enqueue retained borrowed state");
      require(cuStreamSynchronize(request.request.stream) == 0,"failure caller drain failed");
      driver.fail=op_count;
      require(plugin.launch(instance,&request.request) == 0,"drained failure corrupted handle reuse");
      require(cuStreamSynchronize(request.request.stream) == 0,"reuse caller drain failed");
    }
    driver.calls={}; driver.fail=current;
    plugin.destroy(instance);
    require(driver.calls[push] == 1 && driver.calls[pop] == 1,"failed context query could not establish owned cleanup");
  }
}

void cleanup_terminates(int capacity = 1) {
  for (int scenario=0; scenario<9; ++scenario) {
    for (int occurrence=1; occurrence<=(scenario == 3 ? 2*capacity : 1); ++occurrence) {
      const auto pid=::fork(); require(pid >= 0,"fork failed");
      if (pid == 0) {
        std::set_terminate([] { ::_exit(86); }); reset(); driver.expected_capacity=capacity;
        Node node(false,capacity);
        const auto& plugin=latent_bmm_plugin();
        const ResidentNodeDescriptorV1* nodes[]{&node.descriptor};
        LatentBmmActivationInput input{driver.context,std::make_shared<int>(7)};
        if (scenario<4) {
          const Operation errors[]{drain,release,stream_destroy,clear_bindings};
          driver.fail=errors[scenario]; driver.fail_at=occurrence;
          plugin.create(&input,nodes,1,nullptr);
        } else {
          auto* instance=plugin.create(&input,nodes,1,nullptr); require(instance != nullptr,"death test create failed");
          driver.calls={};
          if (scenario == 4) { driver.fail=clear_bindings; Request request(node,capacity); plugin.launch(instance,&request.request); }
          else {
            driver.context=address(0xd000);
            if (scenario == 5) driver.fail=destroy_handle;
            if (scenario == 6) driver.fail=push;
            if (scenario == 7) driver.fail=pop;
            if (scenario == 8) driver.wrong_popped=true;
            plugin.destroy(instance);
          }
        }
        ::_exit(0);
      }
      int status{};
      require(::waitpid(pid,&status,0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 86,
              "unproven cleanup returned ownership instead of terminating");
    }
  }
}

void independent_activations_and_shared_handle() {
  reset(); const auto& plugin=latent_bmm_plugin(); Node q,value(true);
  const ResidentNodeDescriptorV1* nodes[]{&q.descriptor,&value.descriptor};
  LatentBmmActivationInput left{driver.context,std::make_shared<int>(1)};
  auto* first=plugin.create(&left,nodes,2,nullptr);
  driver.context=address(0xd000);
  LatentBmmActivationInput right{driver.context,std::make_shared<int>(2)};
  auto* second=plugin.create(&right,nodes,2,nullptr);
  require(first != nullptr && second != nullptr && first != second && driver.handles == 2,"independent activations collided");
  Request request(q);
  require(plugin.launch(first,&request.request) == static_cast<int>(KernelStatusV1::launch_failure),"wrong activation context admitted");
  require(plugin.launch(second,&request.request) == 0 && cuStreamSynchronize(request.request.stream) == 0,"second activation failed");
  plugin.destroy(second); driver.context=left.expected_context;
  std::atomic<int> ready{},finished{};
  std::atomic_bool start{},retire{};
  const auto worker=[&](std::uintptr_t id) {
    Request launch(id == 0 ? q : value);
    launch.request.workspace=address(0x30000000+id*0x10000000);
    launch.request.stream=address(0x50000000+id*0x1000);
    launch.outputs[0]=address(0x200000+id*0x1000000);
    ++ready; while (!start.load()) std::this_thread::yield();
    for (int i=0; i<500; ++i) {
      require(plugin.launch(first,&launch.request) == 0 && driver.workspace == launch.request.workspace &&
                  driver.stream == launch.request.stream && driver.output == launch.outputs[0] && driver.m == (id == 0 ? 512 : 256),
              "shared handle observed another Session's call arguments");
    }
    require(cuStreamSynchronize(launch.request.stream) == 0,"thread caller drain failed");
    ++finished; while (!retire.load()) std::this_thread::yield();
  };
  std::thread a(worker,0),b(worker,1);
  while (ready.load() != 2) std::this_thread::yield();
  forbid_bmm_heap=true; start=true;
  while (finished.load() != 2) std::this_thread::yield();
  forbid_bmm_heap=false; retire=true; a.join(); b.join(); plugin.destroy(first);
}
}  // namespace

// Only the external installed Driver/cuBLAS entry points are replaced; these
// tests execute the real Plugin callbacks and do not implement numerical GEMM.
extern "C" {
CUresult cuInit(unsigned flags) { require(flags == 0,"init flags"); return driver.succeeds(init) ? 0 : 1; }
CUresult cuCtxGetCurrent(CUcontext* out) { if (!driver.succeeds(current)) return 1; *out=driver.context; return 0; }
CUresult cuCtxGetDevice(CUdevice* out) { *out=0; return driver.succeeds(device) ? 0 : 1; }
CUresult cuDeviceGetAttribute(int* out, CUdevice_attribute attr, CUdevice) {
  *out = attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR ? driver.major :
         attr == CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR ? driver.minor : driver.sms;
  return driver.succeeds(attribute) ? 0 : 1;
}
CUresult cuCtxPushCurrent(CUcontext context) {
  if (!driver.succeeds(push)) return 1;
  driver.previous=driver.context; driver.context=context; return 0;
}
CUresult cuCtxPopCurrent(CUcontext* out) {
  if (!driver.succeeds(pop)) return 1;
  *out = driver.wrong_popped ? address(1) : driver.context; driver.context=driver.previous; return 0;
}
CUresult cuStreamCreate(CUstream* out, unsigned flags) {
  require(flags == CU_STREAM_NON_BLOCKING,"nonblocking warmup stream required");
  if (!driver.succeeds(stream_create)) return 1;
  driver.stream_live=true; *out=address(warm_stream); return 0;
}
CUresult cuStreamSynchronize(CUstream stream) {
  if (!driver.succeeds(drain)) return 1;
  if (stream == address(warm_stream)) driver.pending=false;
  else { require(stream != nullptr,"null caller stream"); driver.launch_pending=false; }
  return 0;
}
CUresult cuStreamDestroy(CUstream stream) {
  require(stream == address(warm_stream) && driver.stream_live && !driver.pending,"undrained warmup stream");
  if (!driver.succeeds(stream_destroy)) return 1;
  driver.stream_live=false; return 0;
}
CUresult cuMemAlloc(CUdeviceptr* out, std::size_t bytes) {
  require(bytes == (driver.expected_capacity == 1 ? 50462720UL : 50593792UL) &&
              !driver.memory_live,"warmup allocation footprint differs");
  if (!driver.succeeds(allocate)) return 1;
  driver.memory_live=true; *out=warm_memory; return 0;
}
CUresult cuMemFree(CUdeviceptr pointer) {
  require(pointer == warm_memory && driver.memory_live && !driver.pending,"undrained warmup allocation");
  if (!driver.succeeds(release)) return 1;
  driver.memory_live=false; return 0;
}
CUresult cuMemsetD8Async(CUdeviceptr pointer, unsigned char byte, std::size_t bytes, CUstream stream) {
  require(pointer == warm_memory+33554432 &&
              bytes == (driver.expected_capacity == 1 ? 16842752UL : 16908288UL) && byte == 0 &&
              stream == address(warm_stream) && driver.memory_live && driver.stream_live,
          "only full warmup input and max-weight storage must be initialized");
  driver.pending=true; return driver.succeeds(zero) ? 0 : 1;
}
cublasStatus_t cublasCreate(cublasHandle_t* out) {
  if (!driver.succeeds(create_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  for (auto& handle : handles) if (!handle.alive) {
    handle.alive=true; handle.context=driver.context; ++driver.handles; *out=&handle; return CUBLAS_STATUS_SUCCESS;
  }
  require(false,"excess handles"); return CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  require(handle->alive && handle->context == driver.context && !handle->stream.load() &&
              !handle->workspace.load() && !handle->transaction.load() && !driver.pending && !driver.launch_pending,
          "handle retirement lost context or retained borrowed/pending resources");
  if (!driver.succeeds(destroy_handle)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->alive=false; --driver.handles; return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t math) {
  require(math == CUBLAS_DEFAULT_MATH,"math mode differs"); handle->math=true;
  return driver.succeeds(math_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode) {
  require(mode == CUBLAS_POINTER_MODE_HOST,"scalar pointer mode differs"); handle->host_scalars=true;
  return driver.succeeds(pointer_mode) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t stream) {
  if (stream != nullptr) require(!handle->transaction.exchange(true),"cross-Session handle transaction overlap");
  if (!driver.succeeds(stream == nullptr ? clear_bindings : bind_stream)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->stream=stream; handle->workspace=nullptr;
  if (stream == nullptr) handle->transaction=false;
  return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void* pointer, std::size_t bytes) {
  require(handle->transaction.load() && pointer != nullptr && bytes == 33554432 &&
              reinterpret_cast<std::uintptr_t>(pointer)%256 == 0,"workspace contract differs");
  if (!driver.succeeds(bind_workspace)) return CUBLAS_STATUS_INTERNAL_ERROR;
  handle->workspace=pointer; std::this_thread::yield(); return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
    const void* alpha, const void* a, cudaDataType at, int lda, long long sa,
    const void* b, cudaDataType bt, int ldb, long long sb, const void* beta, void* c,
    cudaDataType ct, int ldc, long long sc, int batches, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
  require(handle->context == driver.context && handle->math && handle->host_scalars && handle->transaction.load() && handle->workspace.load() &&
              ta == CUBLAS_OP_N && tb == CUBLAS_OP_N && (n == 1 || n == 2) && batches == 64 &&
              at == CUDA_R_16BF && bt == CUDA_R_16BF && ct == CUDA_R_16BF &&
              compute == CUBLAS_COMPUTE_32F && algo == CUBLAS_GEMM_DEFAULT_TENSOR_OP &&
              *static_cast<const float*>(alpha) == 1 && *static_cast<const float*>(beta) == 0 &&
              ((m == 512 && k == 192 && lda == 512 && sa == 98304 && sb == 256 && sc == 512 &&
                ((n == 1 && ldb == 192 && ldc == 512) || (n == 2 && ldb == 16384 && ldc == 32768))) ||
               (m == 256 && k == 512 && lda == 256 && sa == 131072 && sb == 512 && sc == 256 &&
                ((n == 1 && ldb == 512 && ldc == 256) || (n == 2 && ldb == 32768 && ldc == 16384)))),
          "public BatchedEx arguments differ from measured Package-native calls");
  driver.input=b; driver.weight=a; driver.output=c; driver.workspace=handle->workspace;
  driver.stream=handle->stream; driver.m=m; driver.n=n;
  if (driver.stream == address(warm_stream)) {
    driver.warmed_shapes |= (m == 512 ? 1 : 2) << (2*(n-1));
    require(n <= driver.expected_capacity &&
                a == address(warm_memory+(driver.expected_capacity == 1 ? 33619968 : 33685504)) &&
                b == address(warm_memory+33554432) &&
                c == address(warm_memory+(driver.expected_capacity == 1 ? 50397184 : 50462720)),
            "warmup operand ranges differ");
    driver.pending=true;
  } else driver.launch_pending=true;
  return driver.succeeds(gemm) ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INTERNAL_ERROR;
}
}  // extern "C"

int main() {
  descriptors();
  capacity_descriptors();
  prepared_owned_submission();
  prepared_capacity_submission();
  activation_failures();
  activation_failures(2);
  launch_failures_and_ranges();
  launch_failures_and_ranges(2,1);
  launch_failures_and_ranges(2,2);
  cleanup_terminates();
  cleanup_terminates(2);
  independent_activations_and_shared_handle();
  std::cout << "latent BMM Plugin host contracts passed\n";
}

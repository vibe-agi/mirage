#include "mirage/backends/glm_moe_dsa_resident/query_rope_plugin.hpp"

// Unmodified captured cubin SHA256:
// 674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0.
#include "query_rope_cubin.hpp"
// Genuine HAS_INDEXER=False capture; not the full binary with dummy inputs.
// 0492745295c4a75d197b1d58d8cbcbd83c1e4f12cae1f09cb0d682c7d0c2ed1f.
#include "query_rope_shared_cubin.hpp"
#include <cuda.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.fused_query_rope_quant.v1"};
struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4], strides[4];
};
constexpr Layout kInputs[]{
    {32768,ScalarType::bf16,3,{1,64,256},{16384,256,1}},
    {65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}},
    {8,ScalarType::int64,1,{1},{1}},
    {8192,ScalarType::bf16,3,{1,32,128},{4096,128,1}},
    {64,ScalarType::bf16,2,{1,32},{32,1}}};
constexpr Layout kOutputs[]{
    {73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}},
    {4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
    {128,ScalarType::fp32,2,{1,32},{32,1}}};
constexpr Layout kRope{16384,ScalarType::bf16,2,{128,64},{64,1}};
Layout capacity_layout(Layout value, std::size_t capacity) noexcept {
  value.bytes *= capacity;
  value.shape[0] *= static_cast<std::int64_t>(capacity);
  return value;
}
enum class Variant : std::size_t { full, shared };
// Only use after validate has checked the complete physical descriptor.
Variant variant_of(const ResidentNodeDescriptorV1& node) noexcept {
  return node.input_count == 5 ? Variant::full : Variant::shared;
}

bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value,expected) == 0;
}
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
template <class View>
bool matches(const View& value, const Layout& expected) noexcept {
  if (value.bytes != expected.bytes || value.dtype != expected.dtype || value.rank != expected.rank)
    return false;
  for (std::size_t index=0; index<4; ++index)
    if (value.shape[index] != expected.shape[index] ||
        value.element_strides[index] != expected.strides[index]) return false;
  return true;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) || !same(node->kernel_id,kKernelIds[0]) ||
      !same(node->target_sm,"sm_121") || node->workspace_bytes != 0 ||
      node->workspace_alignment != 256)
    return reject(reason,"Query/RoPE kernel/target/workspace descriptor differs");
  const bool full = node->input_count == 5 && node->output_count == 3;
  const bool shared = node->input_count == 3 && node->output_count == 1;
  if (node->inputs == nullptr || node->outputs == nullptr || (!full && !shared) ||
      node->mutable_state_count != 0 ||
      node->resident_operands == nullptr || node->resident_operand_count != 1)
    return reject(reason,"Query/RoPE requires complete full/shared-indexer binding counts");
  const auto capacity = node->inputs[0].shape[0];
  if (capacity != 1 && !(full && capacity == 2))
    return reject(reason,"Query/RoPE requires full capacity 1/2 or shared capacity 1");
  for (std::size_t index=0; index<node->input_count; ++index)
    if (!named(node->inputs[index].buffer_id) ||
        !matches(node->inputs[index],capacity_layout(kInputs[index],capacity)))
      return reject(reason,"Query/RoPE contiguous Plan input differs");
  for (std::size_t index=0; index<node->output_count; ++index)
    if (!named(node->outputs[index].buffer_id) ||
        !matches(node->outputs[index],capacity_layout(kOutputs[index],capacity)))
      return reject(reason,"Query/RoPE contiguous Plan output differs");
  const auto& rope = node->resident_operands[0];
  const auto rows = rope.shape[0];
  if (rows != 128 && !(full && rows == 2112))
    return reject(reason,"Query/RoPE RoPE capacity differs");
  auto rope_layout = kRope;
  rope_layout.shape[0] = rows;
  rope_layout.bytes = static_cast<std::size_t>(rows) * 128;
  if (!named(rope.view_id) || !matches(rope,rope_layout) || rope.offset % 16 != 0 ||
      rope.offset > std::numeric_limits<std::size_t>::max() - rope.bytes)
    return reject(reason,"Query/RoPE requires the exact bounded BF16 Resident table");
  return true;
}

struct Instance final {
  const QueryRopeActivationInput activation;
  struct NativeKernel final {
    CUmodule module{};
    CUfunction function{};
    std::size_t prepared_capacity{}, prepared_rope_rows{};
  } kernels[2];
  explicit Instance(const QueryRopeActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (kernels[0].module == nullptr && kernels[1].module == nullptr) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Runtime has drained all submitted work, including partial failures.
    // Never return with a lost module handle or an unrestored caller context.
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    for (std::size_t index=2; index != 0; --index)
      if (kernels[index-1].module != nullptr &&
          cuModuleUnload(kernels[index-1].module) != CUDA_SUCCESS) std::terminate();
    if (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != expected))
      std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const QueryRopeActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason,"Query/RoPE activation requires an owned context and selected nodes");
    return nullptr;
  }
  bool selected[2]{};
  for (std::size_t index=0; index<count; ++index) {
    if (!validate(nodes[index],reason)) return nullptr;
    selected[static_cast<std::size_t>(variant_of(*nodes[index]))] = true;
  }
  CUcontext current{};
  CUdevice device{};
  int major{},minor{},sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason,"Query/RoPE activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    for (std::size_t index=0; index<count; ++index) {
      auto& kernel = instance->kernels[static_cast<std::size_t>(variant_of(*nodes[index]))];
      kernel.prepared_capacity = std::max(kernel.prepared_capacity,
          static_cast<std::size_t>(nodes[index]->inputs[0].shape[0]));
      kernel.prepared_rope_rows = std::max(kernel.prepared_rope_rows,
          static_cast<std::size_t>(nodes[index]->resident_operands[0].shape[0]));
    }
    const void* images[]{embedded::query_rope_cubin,embedded::query_rope_shared_cubin};
    for (std::size_t index=0; index<2; ++index) {
      if (!selected[index]) continue;
      auto& kernel = instance->kernels[index];
      if (cuModuleLoadData(&kernel.module,images[index]) != CUDA_SUCCESS ||
          cuModuleGetFunction(&kernel.function,kernel.module,"_fused_q_kernel") != CUDA_SUCCESS ||
          cuFuncLoad(kernel.function) != CUDA_SUCCESS) {
        reject(reason,"Query/RoPE native module/function preload failed");
        return nullptr;
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason,"Query/RoPE activation allocation failed");
    return nullptr;
  }
}
void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor,nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const auto variant = variant_of(*request->descriptor);
  const auto& kernel = instance->kernels[static_cast<std::size_t>(variant)];
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  const auto rope_rows = static_cast<std::size_t>(request->descriptor->resident_operands[0].shape[0]);
  if (kernel.module == nullptr || kernel.function == nullptr ||
      capacity > kernel.prepared_capacity || rope_rows > kernel.prepared_rope_rows)
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->tokens == 0 || request->tokens > capacity ||
      request->position >= rope_rows || request->tokens > rope_rows-request->position ||
      request->stream == nullptr ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr) return invalid;
  const void* pointers[9]{};
  std::size_t bytes[9]{}, pointer_count{};
  for (std::size_t index=0; index<request->descriptor->input_count; ++index) {
    pointers[pointer_count] = request->inputs[index];
    bytes[pointer_count++] = request->descriptor->inputs[index].bytes;
  }
  for (std::size_t index=0; index<request->descriptor->output_count; ++index) {
    pointers[pointer_count] = request->outputs[index];
    bytes[pointer_count++] = request->descriptor->outputs[index].bytes;
  }
  pointers[pointer_count] = request->resident_operands[0];
  bytes[pointer_count++] = request->descriptor->resident_operands[0].bytes;
  // The compiled specialization requires 16-byte pointer alignment, including
  // the 8-byte position. Validate complete allocations, not only q_pe/position0.
  for (std::size_t index=0; index<pointer_count; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    if (pointers[index] == nullptr || begin % 16 != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left=0; left<pointer_count; ++left) {
    for (std::size_t right=left+1; right<pointer_count; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second+bytes[right] && second < first+bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context)
    return failure;

  // Runtime has already resolved each view start; do not add Resident offsets.
  // Its per-Session max workspace may be nonnull, but this zero-byte node never
  // uses it. The caller's active INT64 positions must be request.position+i,
  // within the table; the host range check does not inspect device contents.
  CUdeviceptr pos = reinterpret_cast<std::uintptr_t>(request->inputs[2]);
  CUdeviceptr qpe = reinterpret_cast<std::uintptr_t>(request->inputs[0])+384;
  CUdeviceptr ql = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
  CUdeviceptr rope = reinterpret_cast<std::uintptr_t>(request->resident_operands[0]);
  CUdeviceptr query = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUdeviceptr qpe_out = query+1024, unused{};
  std::int32_t qpe_stride0=16384,qpe_stride1=256,rope_stride=64;
  std::int32_t query_stride0=36864,query_stride1=576;
  std::int32_t unused_ql_stride=512,unused_mqa_stride0=4096,unused_mqa_stride1=64;
  static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::int32_t) == 4 && sizeof(float) == 4);
  CUDA_MEMCPY2D prefix{};
  prefix.srcMemoryType=CU_MEMORYTYPE_DEVICE;
  prefix.srcDevice=ql;
  prefix.srcPitch=1024;
  prefix.dstMemoryType=CU_MEMORYTYPE_DEVICE;
  prefix.dstDevice=query;
  prefix.dstPitch=1152;
  prefix.WidthInBytes=1024;
  prefix.Height=64*request->tokens;
  const auto stream = static_cast<CUstream>(request->stream);
  // Prefix first: it cannot overwrite evidence of a bad later suffix store.
  // Either Driver call may fail after partial submission. Runtime must drain
  // this same stream before releasing any borrowed storage or the instance.
  if (cuMemcpy2DAsync(&prefix,stream) != CUDA_SUCCESS) return failure;
  if (variant == Variant::shared) {
    float unused_scale{};
    // Original False capture: only 0..5 and 17..19 are loaded by its PTX.
    // All dead pointers are NULL; unused scalar ABI values retain the capture.
    // In particular these are not missing inputs to the full 32-parameter cubin.
    void* arguments[]{
        &pos,&qpe,&qpe_stride0,&qpe_stride1,&rope,&rope_stride,       // 0..5
        &unused,&unused,&rope_stride,&unused,&unused,               // 6..10
        &unused_ql_stride,&unused_ql_stride,&unused,                // 11..13
        &unused_mqa_stride0,&unused_mqa_stride1,&unused,            // 14..16
        &qpe_out,&query_stride0,&query_stride1,&unused,             // 17..20
        &unused_scale,&unused_scale,&unused,&unused,&unused};      // 21..25
    static_assert(sizeof(arguments)/sizeof(arguments[0]) == 26);
    if (cuLaunchKernel(kernel.function,3,static_cast<unsigned>(request->tokens),32,32,1,1,0,stream,arguments,nullptr) != CUDA_SUCCESS)
      return failure;
  } else {
    CUdeviceptr index_q = reinterpret_cast<std::uintptr_t>(request->inputs[3]);
    CUdeviceptr weights = reinterpret_cast<std::uintptr_t>(request->inputs[4]);
    CUdeviceptr index_fp8 = reinterpret_cast<std::uintptr_t>(request->outputs[1]);
    CUdeviceptr adjusted = reinterpret_cast<std::uintptr_t>(request->outputs[2]);
    std::int32_t index_stride0=4096,index_stride1=128,weights_stride=32;
    float softmax_scale=std::bit_cast<float>(std::uint32_t{0x3db504f3});
    float head_scale=std::bit_cast<float>(std::uint32_t{0x3e3504f3});
    // Original full 32-parameter specialization, unchanged cubin/math.
    // PTX does not load 14..20 or 30..31. Both variants store directly into
    // query's suffix; no separate q_pe buffer or new concat/scatter kernel.
    void* arguments[]{
        &pos,&qpe,&qpe_stride0,&qpe_stride1,&rope,&rope_stride,&index_q,  // 0..6
        &index_stride0,&index_stride1,&rope,&rope_stride,&index_fp8,    // 7..11
        &index_stride0,&index_stride1,&unused,&unused_ql_stride,&unused_ql_stride,  // 12..16
        &unused,&unused_mqa_stride0,&unused_mqa_stride1,&unused,       // 17..20
        &qpe_out,&query_stride0,&query_stride1,&weights,&weights_stride,  // 21..25
        &softmax_scale,&head_scale,&adjusted,&weights_stride,&unused,&unused};  // 26..31
    static_assert(sizeof(arguments)/sizeof(arguments[0]) == 32);
    if (cuLaunchKernel(kernel.function,3,static_cast<unsigned>(request->tokens),32,32,1,1,0,stream,arguments,nullptr) != CUDA_SUCCESS)
      return failure;
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace
const ResidentKernelPluginV1& query_rope_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,"mirage.glm_moe_dsa.resident_query_rope.aot.v1",
      kKernelIds,1,&validate,&create,&destroy,&launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

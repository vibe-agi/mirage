#include "mirage/backends/glm_moe_dsa_resident/sparse_mla_plugin.hpp"

#include "sparse_mla_attention_cubin.hpp"
#include "sparse_mla_metadata_cubin.hpp"

#include <cuda.h>

#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.sparse_mla_attention.v1"};
// Exact entries from the independently executed GLM_NSA native module.
constexpr const char* kSymbols[]{
    "_ZN10flashinfer16sparse_mla_sm12031sparse_mla_decode_dsv3_2_kernelIL9ModelType2ELi64ELi2048ELi64EEEvPK13__nv_bfloat16PKhPKiPS3_PfS9_iiifm",
    "_ZN10flashinfer16sparse_mla_sm12035sparse_mla_decode_dsv4_merge_kernelILi64ELi512ELi64ELi8EEEvPK13__nv_bfloat16PKfPS2_PfS6_ii",
    "mirage_sparse_mla_lengths"};

struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4], strides[4];
};
constexpr Layout kInputsC1[]{
    {73728, ScalarType::bf16, 3, {1, 64, 576}, {36864, 576, 1}},
    {83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}},
    {8192, ScalarType::int32, 2, {1, 2048}, {2048, 1}}};
constexpr Layout kOutputC1{65536, ScalarType::bf16, 3, {1, 64, 512}, {32768, 512, 1}};
constexpr Layout kInputsC2[]{
    {147456, ScalarType::bf16, 3, {2, 64, 576}, {36864, 576, 1}},
    {1385472, ScalarType::uint8, 3, {33, 64, 656}, {41984, 656, 1}},
    {16384, ScalarType::int32, 2, {2, 2048}, {2048, 1}}};
constexpr Layout kOutputC2{131072, ScalarType::bf16, 3, {2, 64, 512}, {32768, 512, 1}};

struct Profile {
  std::size_t token_capacity, position_capacity, workspace_bytes;
  const Layout* inputs;
  const Layout* output;
};
constexpr Profile kProfiles[]{
    {1, 128, 2105856, kInputsC1, &kOutputC1},
    {2, 2112, 4211456, kInputsC2, &kOutputC2}};

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
bool matches(const RuntimeTensorDescriptorV1& value, const Layout& expected) noexcept {
  if (!named(value.buffer_id) || value.bytes != expected.bytes ||
      value.dtype != expected.dtype || value.rank != expected.rank) return false;
  for (std::size_t axis = 0; axis < 4; ++axis) {
    if (value.shape[axis] != expected.shape[axis] ||
        value.element_strides[axis] != expected.strides[axis]) return false;
  }
  return true;
}
const Profile* profile(const ResidentNodeDescriptorV1& node) noexcept {
  for (const auto& candidate : kProfiles) {
    bool exact = node.workspace_bytes == candidate.workspace_bytes;
    for (std::size_t index = 0; exact && index < 3; ++index)
      exact = matches(node.inputs[index], candidate.inputs[index]);
    if (exact && matches(node.outputs[0], *candidate.output)) return &candidate;
  }
  return nullptr;
}
std::size_t profile_index(const Profile& value) noexcept {
  return &value == &kProfiles[0] ? 0 : 1;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->kernel_id, kKernelIds[0]) || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256) {
    return reject(reason, "SparseMLA kernel/target/workspace descriptor differs");
  }
  if (node->inputs == nullptr || node->input_count != 3 ||
      node->outputs == nullptr || node->output_count != 1 ||
      node->mutable_state_count != 0 || node->resident_operand_count != 0) {
    return reject(reason, "SparseMLA requires three inputs, one output, no Resident/state bindings");
  }
  if (profile(*node) == nullptr)
    return reject(reason, "SparseMLA requires one exact C1/128 or C2/2112 physical profile");
  return true;
}

struct Instance final {
  const SparseMlaActivationInput activation;
  CUmodule modules[2]{};
  CUfunction functions[3]{};
  std::uint32_t admitted_profiles{};

  explicit Instance(const SparseMlaActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (modules[0] == nullptr && modules[1] == nullptr) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Runtime has drained every borrowed stream. Never discard handles or
    // release the context owner after uncertain native cleanup.
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    for (int index = 1; index >= 0; --index) {
      if (modules[index] != nullptr && cuModuleUnload(modules[index]) != CUDA_SUCCESS)
        std::terminate();
    }
    if (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != expected))
      std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const SparseMlaActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "SparseMLA activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
  }
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason, "SparseMLA activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    for (std::size_t index = 0; index < count; ++index) {
      const auto* physical = profile(*nodes[index]);
      instance->admitted_profiles |= std::uint32_t{1} << profile_index(*physical);
    }
    if (cuModuleLoadData(&instance->modules[0], embedded::sparse_mla_attention_cubin) != CUDA_SUCCESS) {
      reject(reason, "SparseMLA attention module load failed");
      return nullptr;
    }
    for (std::size_t index = 0; index < 2; ++index) {
      if (cuModuleGetFunction(&instance->functions[index], instance->modules[0], kSymbols[index]) != CUDA_SUCCESS ||
          cuFuncLoad(instance->functions[index]) != CUDA_SUCCESS) {
        reject(reason, "SparseMLA attention function preload failed");
        return nullptr;
      }
    }
    if (cuModuleLoadData(&instance->modules[1], embedded::sparse_mla_metadata_cubin) != CUDA_SUCCESS ||
        cuModuleGetFunction(&instance->functions[2], instance->modules[1], kSymbols[2]) != CUDA_SUCCESS ||
        cuFuncLoad(instance->functions[2]) != CUDA_SUCCESS ||
        cuFuncSetAttribute(instance->functions[0], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           98608) != CUDA_SUCCESS) {
      reject(reason, "SparseMLA metadata/shared-memory preparation failed");
      return nullptr;
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "SparseMLA activation allocation failed");
    return nullptr;
  }
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const auto* physical = profile(*request->descriptor);
  if ((instance->admitted_profiles & (std::uint32_t{1} << profile_index(*physical))) == 0)
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  // Null, legacy-default and per-thread-default handles are not owned streams.
  if (request->tokens == 0 || request->tokens > physical->token_capacity ||
      request->position >= physical->position_capacity ||
      request->tokens > physical->position_capacity - request->position ||
      reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr || request->workspace == nullptr)
    return invalid;
  const void* pointers[]{request->inputs[0], request->inputs[1], request->inputs[2],
                        request->outputs[0], request->workspace};
  const std::size_t bytes[]{physical->inputs[0].bytes, physical->inputs[1].bytes,
                            physical->inputs[2].bytes, physical->output->bytes,
                            physical->workspace_bytes};
  for (std::size_t index = 0; index < 5; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    const std::size_t alignment = index == 4 ? 256 : 16;
    if (pointers[index] == nullptr || begin % alignment != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < 5; ++left) {
    for (std::size_t right = left + 1; right < 5; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;

  // Each row's first min(position+row+1,2048) entries are the ascending,
  // unique causal selection; any remainder is -1 padding. Physical slots
  // equal logical positions in linear pages. This caller precondition is not
  // checked by reading device IDs back to CPU. Native outputs own the active
  // mid_out/mid_lse/out_lse rows; metadata writes only active length entries.
  static_assert(sizeof(int) == 4 && sizeof(std::size_t) == 8 && sizeof(CUdeviceptr) == 8);
  static_assert(2097152 + 8192 + 256 + 256 == 2105856);
  static_assert(2 * 2097152 + 2 * 8192 + 2 * 256 + 256 == 4211456);
  const auto capacity = physical->token_capacity;
  const auto workspace = reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr q = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr kv = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
  CUdeviceptr indices = reinterpret_cast<std::uintptr_t>(request->inputs[2]);
  CUdeviceptr mid_out = workspace;
  CUdeviceptr mid_lse = workspace + capacity * 2097152;
  CUdeviceptr out_lse = mid_lse + capacity * 8192;
  CUdeviceptr length = out_lse + capacity * 256;
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUdeviceptr no_sink{};
  int tokens = static_cast<int>(request->tokens), splits = 32, chunks = tokens * 3;
  // Position was bounded before any submission. The metadata kernel clamps
  // each active causal row to the native selector's TopK=2048 extent.
  int first_length = static_cast<int>(request->position) + 1;
  float scale = 0.0625F;
  std::size_t kv_stride = 41984;
  const auto stream = static_cast<CUstream>(request->stream);
  void* metadata_arguments[]{&first_length, &tokens, &length};
  if (cuLaunchKernel(instance->functions[2], tokens, 1, 1, 1, 1, 1, 0, stream,
                     metadata_arguments, nullptr) != CUDA_SUCCESS) return failure;
  void* decode_arguments[]{&q, &kv, &indices, &mid_out, &mid_lse, &length,
                           &tokens, &splits, &chunks, &scale, &kv_stride};
  if (cuLaunchKernel(instance->functions[0], tokens, 4, 32, 288, 1, 1, 98608, stream,
                     decode_arguments, nullptr) != CUDA_SUCCESS) return failure;
  void* merge_arguments[]{&mid_out, &mid_lse, &output, &out_lse, &no_sink, &tokens, &splits};
  if (cuLaunchKernel(instance->functions[1], tokens, 64, 1, 64, 1, 1, 128, stream,
                     merge_arguments, nullptr) != CUDA_SUCCESS) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& sparse_mla_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_sparse_mla.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

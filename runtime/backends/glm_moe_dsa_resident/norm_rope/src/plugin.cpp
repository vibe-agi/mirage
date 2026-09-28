#include "mirage/backends/glm_moe_dsa_resident/norm_rope_plugin.hpp"

#include "norm_rope_cubin.hpp"
#include "norm_rope_shared_cubin.hpp"

#include <cuda.h>

#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.fused_norm_rope_cache.v1"};
constexpr std::size_t kFull = 0, kShared = 1;

struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4];
  std::int64_t strides[4];
};
constexpr Layout kInputsC1[]{
    {4096, ScalarType::bf16, 2, {1, 2048}, {2048, 1}},
    {1024, ScalarType::bf16, 2, {1, 512}, {512, 1}},
    {128, ScalarType::bf16, 2, {1, 64}, {64, 1}},
    {8, ScalarType::int64, 1, {1}, {1}},
    {256, ScalarType::bf16, 2, {1, 128}, {128, 1}}};
constexpr Layout kStatesC1[]{
    {83968, ScalarType::uint8, 3, {2, 64, 656}, {41984, 656, 1}},
    {16896, ScalarType::uint8, 3, {2, 64, 132}, {8448, 132, 1}}};
constexpr Layout kOperandsC1[]{
    {16384, ScalarType::bf16, 2, {128, 64}, {64, 1}},
    {4096, ScalarType::bf16, 1, {2048}, {1}},
    {1024, ScalarType::bf16, 1, {512}, {1}},
    {512, ScalarType::fp32, 1, {128}, {1}},
    {512, ScalarType::fp32, 1, {128}, {1}}};
constexpr Layout kInputsC2[]{
    {8192, ScalarType::bf16, 2, {2, 2048}, {2048, 1}},
    {2048, ScalarType::bf16, 2, {2, 512}, {512, 1}},
    {256, ScalarType::bf16, 2, {2, 64}, {64, 1}},
    {16, ScalarType::int64, 1, {2}, {1}},
    {512, ScalarType::bf16, 2, {2, 128}, {128, 1}}};
constexpr Layout kStatesC2[]{
    {1385472, ScalarType::uint8, 3, {33, 64, 656}, {41984, 656, 1}},
    {278784, ScalarType::uint8, 3, {33, 64, 132}, {8448, 132, 1}}};
constexpr Layout kOperandsC2[]{
    {270336, ScalarType::bf16, 2, {2112, 64}, {64, 1}},
    {4096, ScalarType::bf16, 1, {2048}, {1}},
    {1024, ScalarType::bf16, 1, {512}, {1}},
    {512, ScalarType::fp32, 1, {128}, {1}},
    {512, ScalarType::fp32, 1, {128}, {1}}};

struct Profile {
  std::uint32_t token_capacity;
  std::uint64_t position_capacity;
  const Layout* inputs;
  const Layout* states;
  const Layout* operands;
};
constexpr Profile kProfiles[]{
    {1, 128, kInputsC1, kStatesC1, kOperandsC1},
    {2, 2112, kInputsC2, kStatesC2, kOperandsC2}};

bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

template <class View>
bool matches(const View& value, const Layout& expected) noexcept {
  if (value.bytes != expected.bytes || value.dtype != expected.dtype ||
      value.rank != expected.rank) return false;
  for (std::size_t index = 0; index < 4; ++index) {
    if (value.shape[index] != expected.shape[index] ||
        value.element_strides[index] != expected.strides[index]) return false;
  }
  return true;
}

const Profile* profile(const ResidentNodeDescriptorV1& node) noexcept {
  for (const auto& candidate : kProfiles) {
    bool exact = true;
    for (std::size_t index = 0; exact && index < node.input_count; ++index) {
      exact = named(node.inputs[index].buffer_id) &&
              matches(node.inputs[index], candidate.inputs[index]);
    }
    for (std::size_t index = 0; exact && index < node.resident_operand_count; ++index) {
      const auto& operand = node.resident_operands[index];
      exact = named(operand.view_id) && matches(operand, candidate.operands[index]) &&
              operand.offset % 16 == 0 &&
              operand.offset <= std::numeric_limits<std::size_t>::max() - operand.bytes;
    }
    exact = exact && named(node.outputs[0].buffer_id) &&
            matches(node.outputs[0], candidate.inputs[0]);
    for (std::size_t index = 0; exact && index < node.mutable_state_count; ++index) {
      exact = named(node.mutable_state[index].buffer_id) &&
              matches(node.mutable_state[index], candidate.states[index]);
    }
    if (exact) return &candidate;
  }
  return nullptr;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->kernel_id, kKernelIds[0]) || !same(node->target_sm, "sm_121") ||
      node->workspace_bytes != 0 || node->workspace_alignment != 256) {
    return reject(reason, "Norm/RoPE kernel/target/workspace descriptor differs");
  }
  const bool full = node->input_count == 5 && node->mutable_state_count == 2 &&
                    node->resident_operand_count == 5;
  const bool shared = node->input_count == 4 && node->mutable_state_count == 1 &&
                      node->resident_operand_count == 3;
  if ((!full && !shared) || node->inputs == nullptr ||
      node->outputs == nullptr || node->output_count != 1 ||
      node->mutable_state == nullptr || node->resident_operands == nullptr) {
    return reject(reason, "Norm/RoPE requires exact full or shared binding counts");
  }
  if (profile(*node) == nullptr)
    return reject(reason, "Norm/RoPE requires one exact C1/128 or C2/2112 physical profile");
  return true;
}

// Only called after the complete descriptor has passed validate(). The
// variant is a private physical-kernel choice, never an operation/layer ID.
std::size_t variant_index(const ResidentNodeDescriptorV1& node) noexcept {
  return node.input_count == 4 ? kShared : kFull;
}

struct Instance final {
  const NormRopeActivationInput activation;
  CUmodule modules[2]{};
  CUfunction functions[2]{};

  explicit Instance(const NormRopeActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (modules[kFull] == nullptr && modules[kShared] == nullptr) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Same fail-closed cleanup contract as QKV: Runtime has drained all work;
    // noexcept cleanup cannot return with a lost module or unrestored context.
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    for (const auto module : modules) {
      if (module != nullptr && cuModuleUnload(module) != CUDA_SUCCESS) std::terminate();
    }
    if (push && (cuCtxPopCurrent(&current) != CUDA_SUCCESS || current != expected))
      std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* input = static_cast<const NormRopeActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "Norm/RoPE activation requires an owned context and selected nodes");
    return nullptr;
  }
  bool needed[2]{};
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
    needed[variant_index(*nodes[index])] = true;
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
    reject(reason, "Norm/RoPE activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    const void* images[]{embedded::norm_rope_cubin, embedded::norm_rope_shared_cubin};
    for (std::size_t variant = 0; variant < 2; ++variant) {
      if (!needed[variant]) continue;
      if (cuModuleLoadData(&instance->modules[variant], images[variant]) != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->functions[variant], instance->modules[variant],
                              "_fused_norm_rope_kernel") != CUDA_SUCCESS ||
          cuFuncLoad(instance->functions[variant]) != CUDA_SUCCESS) {
        reject(reason, "Norm/RoPE native module/function preload failed");
        return nullptr;
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "Norm/RoPE activation allocation failed");
    return nullptr;
  }
}

void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  const auto& node = *request->descriptor;
  const auto* physical = profile(node);
  const auto variant = variant_index(node);
  if (instance->functions[variant] == nullptr) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  if (physical == nullptr || request->tokens == 0 ||
      request->tokens > physical->token_capacity ||
      request->position >= physical->position_capacity ||
      request->tokens > physical->position_capacity - request->position ||
      request->stream == nullptr ||
      request->inputs == nullptr || request->outputs == nullptr ||
      request->mutable_state == nullptr || request->resident_operands == nullptr) return invalid;

  // Only touch the selected variant's actual arrays. A shared descriptor has
  // no index-K input, indexer cache or indexer operands, even as placeholders.
  const void* pointers[13]{};
  std::size_t bytes[13]{}, count = 0;
  for (std::size_t index = 0; index < node.input_count; ++index) {
    pointers[count] = request->inputs[index];
    bytes[count++] = physical->inputs[index].bytes;
  }
  for (std::size_t index = 0; index < node.resident_operand_count; ++index) {
    pointers[count] = request->resident_operands[index];
    bytes[count++] = physical->operands[index].bytes;
  }
  const auto first_write = count;
  pointers[count] = request->outputs[0];
  bytes[count++] = physical->inputs[0].bytes;
  for (std::size_t index = 0; index < node.mutable_state_count; ++index) {
    pointers[count] = request->mutable_state[index];
    bytes[count++] = physical->states[index].bytes;
  }
  // The frozen Triton specialization requires 16-byte pointer alignment,
  // including the 8-byte positions view. Offsets are already resolved by
  // Runtime; do not add Resident offsets to the supplied pointers again.
  for (std::size_t index = 0; index < count; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    if (pointers[index] == nullptr || begin % 16 != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < count; ++left) {
    for (std::size_t right = left + 1; right < count; ++right) {
      if (right < first_write) continue;  // Inputs/Resident operands are read-only.
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) return invalid;
    }
  }
  // workspace_bytes is zero. Runtime may still pass its per-Session max
  // workspace pointer; it is unused and is not an additional writable range.
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;

  CUdeviceptr pos = reinterpret_cast<std::uintptr_t>(request->inputs[3]);
  CUdeviceptr q = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr kv = reinterpret_cast<std::uintptr_t>(request->inputs[1]);
  CUdeviceptr kpe = reinterpret_cast<std::uintptr_t>(request->inputs[2]);
  CUdeviceptr rope = reinterpret_cast<std::uintptr_t>(request->resident_operands[0]);
  CUdeviceptr q_weight = reinterpret_cast<std::uintptr_t>(request->resident_operands[1]);
  CUdeviceptr kv_weight = reinterpret_cast<std::uintptr_t>(request->resident_operands[2]);
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUdeviceptr mla_cache = reinterpret_cast<std::uintptr_t>(request->mutable_state[0]);
  CUdeviceptr unused{};
  std::int32_t q_stride = 2048, kv_stride = 512, kpe_stride = 64, index_k_stride = 128;
  std::int32_t rope_stride = 64, block_size = 64, indexer_stride = 132;
  std::int32_t mla_block_stride = 41984, mla_entry_stride = 656, topk_stride = 2048;
  float rms_eps = 1e-5f, index_k_eps = 1e-6f;
  static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::int32_t) == 4 && sizeof(float) == 4);
  if (variant == kShared) {
    // Actual HAS_INDEXER=False cubin 736729c9...: its 34-parameter ABI is not
    // the full-indexer ABI. Source constexpr strides of one remove slots.
    // PTX reads only 0..14,21,24..26,28,29; dead pointer slots and zero-size
    // global/profile scratch are NULL, unused scalars retain captured values.
    // Original four CTA are preserved: pid=0 and pid=3 return without any
    // indexer/TopK access. No full-indexer cubin receives dummy bindings.
    void* arguments[]{
        &pos, &q, &q_stride, &q_weight, &rms_eps, &output, &q_stride,
        &kv, &kv_stride, &kv_weight, &rms_eps, &kpe, &kpe_stride, &rope, &rope_stride,
        &unused, &unused, &unused, &index_k_eps, &unused, &rope_stride,
        &pos, &unused, &unused, &mla_cache, &mla_block_stride, &mla_entry_stride,
        &unused, &mla_cache, &mla_cache, &unused, &topk_stride, &unused, &unused};
    static_assert(sizeof(arguments) / sizeof(arguments[0]) == 34);
    if (cuLaunchKernel(instance->functions[kShared], 4, request->tokens, 1, 128, 1, 1, 16,
                       static_cast<CUstream>(request->stream), arguments, nullptr) != CUDA_SUCCESS)
      return failure;
    return static_cast<std::int32_t>(KernelStatusV1::success);
  }
  CUdeviceptr index_k = reinterpret_cast<std::uintptr_t>(request->inputs[4]);
  CUdeviceptr k_weight = reinterpret_cast<std::uintptr_t>(request->resident_operands[3]);
  CUdeviceptr k_bias = reinterpret_cast<std::uintptr_t>(request->resident_operands[4]);
  CUdeviceptr indexer_cache = reinterpret_cast<std::uintptr_t>(request->mutable_state[1]);
  // Pinned vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219, common/kernels.py:
  // lines 155-177 isolate TopK writes to pid=3; our grid never schedules it.
  // Lines 232-261 (MLA_CACHE_DS_MLA=true) return before the only legacy
  // mla_cache_scale_ptr load at 271-274. Those two pointers may thus be NULL.
  // The capture also attests zero global/profile scratch: both implicit ABI
  // pointers remain present as NULL. No mathematical kernel is reimplemented.
  // pos is also slot_mapping under the documented linear caller precondition.
  void* arguments[]{
      &pos, &q, &q_stride, &q_weight, &rms_eps, &output, &q_stride,
      &kv, &kv_stride, &kv_weight, &rms_eps, &kpe, &kpe_stride, &rope, &rope_stride,
      &index_k, &index_k_stride, &k_weight, &k_bias, &index_k_eps, &rope, &rope_stride,
      &pos, &indexer_cache, &indexer_cache, &block_size, &indexer_stride,
      &mla_cache, &mla_block_stride, &mla_entry_stride, &unused, &mla_cache, &mla_cache,
      &unused, &topk_stride, &unused, &unused};
  static_assert(sizeof(arguments) / sizeof(arguments[0]) == 37);
  if (cuLaunchKernel(instance->functions[kFull], 3, request->tokens, 1, 128, 1, 1, 16,
                     static_cast<CUstream>(request->stream), arguments, nullptr) != CUDA_SUCCESS)
    return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& norm_rope_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_norm_rope.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

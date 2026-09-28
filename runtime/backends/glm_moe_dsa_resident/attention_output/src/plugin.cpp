#include "mirage/backends/glm_moe_dsa_resident/attention_output_plugin.hpp"

#include "attention_output_gemm_cubin.hpp"
#include "attention_output_quant_cubin.hpp"

#include <cuda.h>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.fp8_attention_output.v1"};
constexpr std::size_t kWorkspace = 16896;
// Exact F1 entry from attention-output-measurement.json (8e60aa89...), not
// q_b's K=2048 specialization. Quantization reuses the existing CUDA source.
constexpr const char* kSymbols[]{
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj16384ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "mirage_glm_shared_quantize_hidden_m1"};

struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4], strides[4];
};
constexpr Layout kInput{32768, ScalarType::bf16, 3, {1, 64, 256}, {16384, 256, 1}};
constexpr Layout kOutput{12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
constexpr Layout kOperands[]{
    {100663296, ScalarType::fp8_e4m3, 2, {6144, 16384}, {16384, 1}},
    {786432, ScalarType::int32, 2, {6144, 32}, {1, 6144}}};

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}
template <typename Descriptor>
bool matches(const Descriptor& value, const Layout& expected) noexcept {
  if (value.bytes != expected.bytes || value.dtype != expected.dtype || value.rank != expected.rank)
    return false;
  for (std::size_t axis = 0; axis < 4; ++axis) {
    if (value.shape[axis] != expected.shape[axis] ||
        value.element_strides[axis] != expected.strides[axis]) return false;
  }
  return true;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) || !same(node->kernel_id, kKernelIds[0]) ||
      !same(node->target_sm, "sm_121") || node->workspace_bytes != kWorkspace ||
      node->workspace_alignment != 256)
    return reject(reason, "attention-output kernel/target/workspace descriptor differs");
  if (node->inputs == nullptr || node->input_count != 1 ||
      node->outputs == nullptr || node->output_count != 1 || node->mutable_state_count != 0 ||
      node->resident_operands == nullptr || node->resident_operand_count != 2 ||
      !named(node->inputs[0].buffer_id) || !named(node->outputs[0].buffer_id) ||
      !matches(node->inputs[0], kInput) || !matches(node->outputs[0], kOutput))
    return reject(reason, "attention-output requires its exact M1 physical tensors");
  for (std::size_t index = 0; index < 2; ++index) {
    const auto& value = node->resident_operands[index];
    if (!named(value.view_id) || !matches(value, kOperands[index]) || value.offset % 16 != 0 ||
        value.offset > std::numeric_limits<std::size_t>::max() - value.bytes)
      return reject(reason, "attention-output Resident physical descriptor differs");
  }
  const auto& weight = node->resident_operands[0];
  const auto& scale = node->resident_operands[1];
  if (weight.offset < scale.offset + scale.bytes && scale.offset < weight.offset + weight.bytes)
    return reject(reason, "attention-output Resident weight and scale overlap");
  return true;
}

struct Instance final {
  const AttentionOutputActivationInput activation;
  CUmodule modules[2]{};
  CUfunction functions[2]{};

  explicit Instance(const AttentionOutputActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (modules[0] == nullptr && modules[1] == nullptr) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Runtime has drained all borrowed streams, including partially submitted
    // failures. Never release the owner after uncertain unload/restoration.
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
  const auto* input = static_cast<const AttentionOutputActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason, "attention-output activation requires an owned context and selected nodes");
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
    reject(reason, "attention-output activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    const void* images[]{embedded::attention_output_gemm_cubin, embedded::attention_output_quant_cubin};
    for (std::size_t index = 0; index < 2; ++index) {
      // RAII also retains/unloads a nonnull handle left by a failed load.
      if (cuModuleLoadData(&instance->modules[index], images[index]) != CUDA_SUCCESS ||
          instance->modules[index] == nullptr ||
          cuModuleGetFunction(&instance->functions[index], instance->modules[index], kSymbols[index]) != CUDA_SUCCESS ||
          instance->functions[index] == nullptr || cuFuncLoad(instance->functions[index]) != CUDA_SUCCESS) {
        reject(reason, "attention-output native module/function preload failed");
        return nullptr;
      }
    }
    if (cuFuncSetAttribute(instance->functions[0], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                           98816) != CUDA_SUCCESS) {
      reject(reason, "attention-output native GEMM shared-memory preparation failed");
      return nullptr;
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "attention-output activation allocation failed");
    return nullptr;
  }
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, const void* pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows, CUtensorMapSwizzle swizzle) noexcept {
  const cuuint64_t shape[]{columns, rows}, strides[]{stride};
  const cuuint32_t box[]{box_columns, box_rows}, element_strides[]{1, 1};
  // Policies from pinned runtime_utils.hpp; receipt logs establish dimensions,
  // byte strides and swizzles, but do not independently observe these enum values.
  return cuTensorMapEncodeTiled(&map, dtype, 2, const_cast<void*>(pointer), shape, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  // Null, legacy-default and per-thread-default handles are not owned streams.
  if (request->tokens != 1 || reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr || request->resident_operands == nullptr)
    return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0], request->resident_operands[0],
                         request->resident_operands[1], request->workspace};
  constexpr std::size_t bytes[]{32768, 12288, 100663296, 786432, kWorkspace};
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
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context)
    return failure;
  static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::uint32_t) == 4);
  static_assert(sizeof(CUtensorMap) == 128 && alignof(CUtensorMap) == 128);
  static_assert(16384 + 32 * 4 * sizeof(std::int32_t) == kWorkspace);
  CUdeviceptr hidden = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr quantized = reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr input_scale = quantized + 16384;
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUtensorMap maps[5]{};
  if (!encode(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, request->resident_operands[0],
              16384, 6144, 16384, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !encode(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<void*>(quantized),
              16384, 1, 16384, 64, 16, CU_TENSOR_MAP_SWIZZLE_64B) ||
      !encode(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, request->resident_operands[1],
              6144, 32, 24576, 128, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, reinterpret_cast<void*>(input_scale),
              4, 32, 16, 16, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      // Frozen F1/swizzle-CD=0 only prefetches the CD descriptor; there is no
      // CD TMA payload access. Its declared extent is NOT the output capacity.
      !encode(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, reinterpret_cast<void*>(output),
              6144, 6144, 12288, 16, 128, CU_TENSOR_MAP_SWIZZLE_NONE)) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  // The existing quantizer writes all 512 scale bytes, including padded rows.
  void* quant_arguments[]{&hidden, &quantized, &input_scale};
  if (cuLaunchKernel(instance->functions[1], 8, 1, 1, 256, 1, 1, 0, stream,
                     quant_arguments, nullptr) != CUDA_SUCCESS) return failure;
  CUdeviceptr unused{};
  std::uint32_t m = 6144, n = 1, k = 16384, stride_m = 1, stride_n = 6144, stride_batch = 0;
  // Seven pointers (only D nonnull), six uint32 values, five maps BY VALUE.
  void* gemm_arguments[]{&output, &unused, &unused, &unused, &unused, &unused, &unused,
                         &m, &n, &k, &stride_m, &stride_n, &stride_batch,
                         &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
  if (cuLaunchKernel(instance->functions[0], 48, 1, 1, 384, 1, 1, 98816, stream,
                     gemm_arguments, nullptr) != CUDA_SUCCESS) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& attention_output_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_attention_output.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

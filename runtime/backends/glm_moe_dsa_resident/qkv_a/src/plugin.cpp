#include "mirage/backends/glm_moe_dsa_resident/qkv_a_plugin.hpp"

#include "qkv_a_gemm_cubin.hpp"
#include "qkv_a_gemm_m2_cubin.hpp"
#include "qkv_a_quant_cubin.hpp"
#include "qkv_a_quant_m2_cubin.hpp"
#include "qkv_a_reduce_cubin.hpp"

#include <cuda.h>

#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {

constexpr const char* kKernelIds[]{"glm_moe_dsa.fp8_qkv_a.v1"};
constexpr std::size_t kModuleCount = 5;
// Exact entries captured in qkv-a-package-measurement.json, not inferred names.
constexpr const char* kSymbols[]{
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj6144ELj128ELj128ELj1ELj128ELj16ELj128ELj128ELj128ELj0ELj5ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj2EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "_ZN9deep_gemm25sm120_split_k_reduce_implIN7cutlass10bfloat16_tELj2EEEvPT_PKfjjii",
    "mirage_glm_shared_quantize_hidden_m1",
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj2ELj6144ELj128ELj128ELj1ELj128ELj16ELj128ELj128ELj128ELj0ELj5ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj2EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "mirage_glm_shared_quantize_hidden_m2"};

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value, expected) == 0;
}

bool tensor(const RuntimeTensorDescriptorV1& value, std::int64_t width,
            std::int64_t capacity) noexcept {
  return named(value.buffer_id) &&
         value.bytes == static_cast<std::size_t>(capacity * width) * 2 &&
         value.dtype == ScalarType::bf16 && value.rank == 2 &&
         value.shape[0] == capacity && value.shape[1] == width &&
         value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == width && value.element_strides[1] == 1 &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0;
}

bool operand(const ResidentOperandDescriptorV1& value, bool scale) noexcept {
  const std::size_t bytes = scale ? 125952 : 16121856;
  return named(value.view_id) && value.bytes == bytes &&
         value.dtype == (scale ? ScalarType::int32 : ScalarType::fp8_e4m3) &&
         value.rank == 2 && value.shape[0] == 2624 &&
         value.shape[1] == (scale ? 12 : 6144) &&
         value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == (scale ? 1 : 6144) &&
         value.element_strides[1] == (scale ? 2624 : 1) &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0 &&
         value.offset % 16 == 0 &&
         value.offset <= std::numeric_limits<std::size_t>::max() - bytes;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) ||
      !same(node->kernel_id, kKernelIds[0]) || !same(node->target_sm, "sm_121") ||
      node->workspace_alignment != 256) {
    return reject(reason, "QKV kernel/target/workspace descriptor differs");
  }
  if (node->inputs == nullptr || node->input_count != 1 ||
      node->outputs == nullptr || node->output_count != 3 ||
      node->mutable_state_count != 0 || node->resident_operands == nullptr ||
      node->resident_operand_count != 2) {
    return reject(reason, "QKV requires one input, three outputs, and two operands");
  }
  const auto capacity = node->inputs[0].shape[0];
  if ((capacity != 1 && capacity != 2) ||
      node->workspace_bytes != (capacity == 1 ? 32768U : 65024U) ||
      !tensor(node->inputs[0], 6144, capacity) ||
      !tensor(node->outputs[0], 2048, capacity) ||
      !tensor(node->outputs[1], 512, capacity) ||
      !tensor(node->outputs[2], 64, capacity) ||
      !operand(node->resident_operands[0], false) ||
      !operand(node->resident_operands[1], true)) {
    return reject(reason, "QKV requires the exact C=1/C=2 N=2624/K=6144 physical bindings");
  }
  const auto& weight = node->resident_operands[0];
  const auto& scale = node->resident_operands[1];
  if (weight.offset < scale.offset + scale.bytes &&
      scale.offset < weight.offset + weight.bytes) {
    return reject(reason, "QKV Resident weight and scale ranges overlap");
  }
  return true;
}

struct Instance final {
  const QkvAActivationInput activation;
  CUmodule modules[kModuleCount]{};
  CUfunction functions[kModuleCount]{};

  explicit Instance(const QkvAActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    bool empty = true;
    for (const auto module : modules) empty = empty && module == nullptr;
    if (empty) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Runtime already drained every submitted stream. This noexcept cleanup
    // cannot return with lost module handles or an unrestored CUDA context.
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    for (int index = static_cast<int>(kModuleCount) - 1; index >= 0; --index) {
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
  const auto* input = static_cast<const QkvAActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr ||
      input->context_owner.use_count() == 0 || nodes == nullptr || count == 0) {
    reject(reason, "QKV activation requires an owned context and selected nodes");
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
    reject(reason, "QKV activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    const void* images[]{embedded::qkv_a_gemm_cubin, embedded::qkv_a_reduce_cubin,
                         embedded::qkv_a_quant_cubin, embedded::qkv_a_gemm_m2_cubin,
                         embedded::qkv_a_quant_m2_cubin};
    for (std::size_t index = 0; index < kModuleCount; ++index) {
      if (cuModuleLoadData(&instance->modules[index], images[index]) != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->functions[index], instance->modules[index],
                              kSymbols[index]) != CUDA_SUCCESS ||
          cuFuncLoad(instance->functions[index]) != CUDA_SUCCESS) {
        reject(reason, "QKV native module/function preload failed");
        return nullptr;
      }
    }
    if (cuFuncSetAttribute(instance->functions[0],
                          CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                          95616) != CUDA_SUCCESS ||
        cuFuncSetAttribute(instance->functions[3],
                          CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                          95616) != CUDA_SUCCESS) {
      reject(reason, "QKV native GEMM shared-memory preparation failed");
      return nullptr;
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "QKV activation allocation failed");
    return nullptr;
  }
}

void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, const void* pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows,
            CUtensorMapSwizzle swizzle) noexcept {
  const cuuint64_t shape[]{columns, rows};
  const cuuint64_t strides[]{stride};
  const cuuint32_t box[]{box_columns, box_rows};
  const cuuint32_t element_strides[]{1, 1};
  return cuTensorMapEncodeTiled(
      &map, dtype, 2, const_cast<void*>(pointer), shape, strides, box,
      element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr)) {
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  }
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  if (request->tokens == 0 || request->tokens > capacity || request->stream == nullptr ||
      request->inputs == nullptr ||
      request->outputs == nullptr || request->resident_operands == nullptr) return invalid;

  const void* pointers[]{request->inputs[0], request->outputs[0], request->outputs[1],
                        request->outputs[2], request->resident_operands[0],
                        request->resident_operands[1], request->workspace};
  const std::size_t bytes[]{capacity * 12288, capacity * 4096, capacity * 1024,
                            capacity * 128, 16121856, 125952,
                            request->descriptor->workspace_bytes};
  for (std::size_t index = 0; index < 7; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    const std::size_t alignment = index == 6 ? 256 : 16;
    if (pointers[index] == nullptr || begin % alignment != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < 7; ++left) {
    for (std::size_t right = left + 1; right < 7; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != instance->activation.expected_context) return failure;

  const bool m2 = request->tokens == 2;
  const auto workspace = reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr hidden = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr quantized = workspace;
  CUdeviceptr input_scale = workspace + (m2 ? 12288 : 6144);
  CUdeviceptr combined = workspace + (m2 ? 12544 : 6400);
  CUdeviceptr scratch = workspace + (m2 ? 23040 : 11776);
  // The full 192-byte packed scale storage is owned here, including padding.
  // The reused quant kernel overwrites it all. Combined BF16 has 5248 useful
  // bytes in a 5376-byte region; F=2 FP32 scratch occupies the final 20992 bytes.
  static_assert(11776 + 2 * 2624 * sizeof(float) == 32768);
  static_assert(23040 + 2 * 2624 * 2 * sizeof(float) == 65024);
  static_assert(sizeof(CUtensorMap) == 128);
  CUtensorMap maps[5]{};
  if (!encode(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, request->resident_operands[0],
              6144, 2624, 6144, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<void*>(quantized),
              6144, request->tokens, 6144, 128, 16, CU_TENSOR_MAP_SWIZZLE_128B) ||
      !encode(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, request->resident_operands[1],
              2624, 12, 10496, 128, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, reinterpret_cast<void*>(input_scale),
              4, 12, 16, 16, 1, CU_TENSOR_MAP_SWIZZLE_NONE) ||
      // Frozen swap-AB, swizzle-CD=0 specialization only prefetches this map;
      // neither GEMM nor reduce issues a CD TMA payload read/write. The declared
      // 2624x2624 extent therefore is NOT a required output allocation size.
      !encode(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, reinterpret_cast<void*>(combined),
              2624, 2624, 5248, 16, 128, CU_TENSOR_MAP_SWIZZLE_NONE)) return failure;

  const auto stream = static_cast<CUstream>(request->stream);
  void* quant_arguments[]{&hidden, &quantized, &input_scale};
  if (cuLaunchKernel(instance->functions[m2 ? 4 : 2], 3, m2 ? 4 : 1, 1,
                     256, 1, 1, 0, stream,
                     quant_arguments, nullptr) != CUDA_SUCCESS) return failure;

  CUdeviceptr unused{};
  std::uint32_t m = 2624, n = static_cast<std::uint32_t>(request->tokens), k = 6144,
                stride_m = 1, stride_n = 2624, stride_batch = 0;
  // Seven 64-bit pointers, six uint32 values, then five BY-VALUE tensor maps.
  // In particular stride_n must not be zero: zero selects a different store path.
  void* gemm_arguments[]{&combined, &unused, &unused, &unused, &unused, &unused,
                         &scratch, &m, &n, &k, &stride_m, &stride_n, &stride_batch,
                         &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
  if (cuLaunchKernel(instance->functions[m2 ? 3 : 0], 48, 1, 1, 384, 1, 1,
                     95616, stream,
                     gemm_arguments, nullptr) != CUDA_SUCCESS) return failure;

  std::int32_t reduce_stride_m = 1, reduce_stride_n = 2624;
  void* reduce_arguments[]{&combined, &scratch, &m, &n, &reduce_stride_m, &reduce_stride_n};
  const auto reduce_grid = static_cast<unsigned>((2624 * request->tokens + 255) / 256);
  if (cuLaunchKernel(instance->functions[1], reduce_grid, 1, 1, 256, 1, 1, 0, stream,
                     reduce_arguments, nullptr) != CUDA_SUCCESS) return failure;

  constexpr std::size_t offsets[]{0, 4096, 5120};
  constexpr std::size_t row_bytes[]{4096, 1024, 128};
  for (std::size_t index = 0; index < 3; ++index) {
    if (!m2) {
      if (cuMemcpyDtoDAsync(reinterpret_cast<std::uintptr_t>(request->outputs[index]),
                           combined + offsets[index], row_bytes[index], stream) != CUDA_SUCCESS)
        return failure;
      continue;
    }
    CUDA_MEMCPY2D copy{};
    copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.srcDevice = combined + offsets[index];
    copy.srcPitch = 5248;
    copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    copy.dstDevice = reinterpret_cast<std::uintptr_t>(request->outputs[index]);
    copy.dstPitch = row_bytes[index];
    copy.WidthInBytes = copy.dstPitch;
    copy.Height = 2;
    if (cuMemcpy2DAsync(&copy, stream) != CUDA_SUCCESS) return failure;
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}

}  // namespace

const ResidentKernelPluginV1& qkv_a_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_qkv_a.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}

}  // namespace mirage::backends::glm_moe_dsa_resident

#include "mirage/backends/glm_moe_dsa_resident/dense_ffn_plugin.hpp"

#include "dense_gate_up_cubin.hpp"
#include "dense_down_cubin.hpp"
#include "dense_quant_cubin.hpp"
#include "dense_activation_cubin.hpp"

#include <cuda.h>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.fp8_dense_swiglu.v1"};
constexpr std::size_t kWorkspace = 92928;
// Exact F1 entries from dense-ffn-measurement.json (9c52c225...), not
// the similarly shaped shared Expert specializations.
constexpr const char* kSymbols[]{
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj6144ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj12288ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "mirage_glm_shared_quantize_hidden_m1", "mirage_glm_dense_silu_mul_m1"};
struct Layout {
  std::size_t bytes;
  ScalarType dtype;
  std::uint32_t rank;
  std::int64_t shape[4], strides[4];
};
constexpr Layout kActivation{12288, ScalarType::bf16, 2, {1, 6144}, {6144, 1}};
constexpr Layout kOperands[]{
    {150994944, ScalarType::fp8_e4m3, 2, {24576, 6144}, {6144, 1}},
    {1179648, ScalarType::int32, 2, {24576, 12}, {1, 24576}},
    {75497472, ScalarType::fp8_e4m3, 2, {6144, 12288}, {12288, 1}},
    {589824, ScalarType::int32, 2, {6144, 24}, {1, 6144}}};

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
    if (value.shape[axis] != expected.shape[axis] || value.element_strides[axis] != expected.strides[axis])
      return false;
  }
  return true;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || !named(node->operation_id) || !same(node->kernel_id, kKernelIds[0]) ||
      !same(node->target_sm, "sm_121") || node->workspace_bytes != kWorkspace ||
      node->workspace_alignment != 256)
    return reject(reason, "dense FFN kernel/target/workspace descriptor differs");
  if (node->inputs == nullptr || node->input_count != 1 || node->outputs == nullptr ||
      node->output_count != 1 || node->mutable_state_count != 0 ||
      node->resident_operands == nullptr || node->resident_operand_count != 4 ||
      !named(node->inputs[0].buffer_id) || !named(node->outputs[0].buffer_id) ||
      !matches(node->inputs[0], kActivation) || !matches(node->outputs[0], kActivation))
    return reject(reason, "dense FFN requires exact M1 BF16 tensors and four Resident operands");
  for (std::size_t index = 0; index < 4; ++index) {
    const auto& value = node->resident_operands[index];
    if (!named(value.view_id) || !matches(value, kOperands[index]) || value.offset % 16 != 0 ||
        value.offset > std::numeric_limits<std::size_t>::max() - value.bytes)
      return reject(reason, "dense FFN Resident physical descriptor differs");
  }
  for (std::size_t left = 0; left < 4; ++left) {
    for (std::size_t right = left + 1; right < 4; ++right) {
      const auto& a = node->resident_operands[left];
      const auto& b = node->resident_operands[right];
      if (a.offset < b.offset + b.bytes && b.offset < a.offset + a.bytes)
        return reject(reason, "dense FFN Resident ranges overlap");
    }
  }
  return true;
}

struct Instance final {
  const DenseFfnActivationInput activation;
  CUmodule modules[4]{};
  CUfunction functions[4]{};
  explicit Instance(const DenseFfnActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (modules[0] == nullptr && modules[1] == nullptr && modules[2] == nullptr && modules[3] == nullptr)
      return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // Runtime must drain even partially submitted work before retirement.
    // Never release the owner after uncertain unload or context restoration.
    if (push && cuCtxPushCurrent(expected) != CUDA_SUCCESS) std::terminate();
    for (int index = 3; index >= 0; --index) {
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
  const auto* input = static_cast<const DenseFfnActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason, "dense FFN activation requires an owned context and selected nodes");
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
    reject(reason, "dense FFN activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    const void* images[]{embedded::dense_gate_up_cubin, embedded::dense_down_cubin,
                         embedded::dense_quant_cubin, embedded::dense_activation_cubin};
    for (std::size_t index = 0; index < 4; ++index) {
      // RAII also unloads a nonnull handle returned alongside a load failure.
      if (cuModuleLoadData(&instance->modules[index], images[index]) != CUDA_SUCCESS ||
          instance->modules[index] == nullptr ||
          cuModuleGetFunction(&instance->functions[index], instance->modules[index], kSymbols[index]) != CUDA_SUCCESS ||
          instance->functions[index] == nullptr || cuFuncLoad(instance->functions[index]) != CUDA_SUCCESS) {
        reject(reason, "dense FFN native module/function preload failed");
        return nullptr;
      }
    }
    for (std::size_t index = 0; index < 2; ++index) {
      if (cuFuncSetAttribute(instance->functions[index], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             98816) != CUDA_SUCCESS) {
        reject(reason, "dense FFN native GEMM shared-memory preparation failed");
        return nullptr;
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "dense FFN activation allocation failed");
    return nullptr;
  }
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, CUdeviceptr pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows, CUtensorMapSwizzle swizzle) noexcept {
  const cuuint64_t shape[]{columns, rows}, strides[]{stride};
  const cuuint32_t box[]{box_columns, box_rows}, element_strides[]{1, 1};
  // Rank/policies are source-derived from pinned runtime_utils.hpp; the
  // receipt independently observes dimensions, strides and swizzles only.
  return cuTensorMapEncodeTiled(&map, dtype, 2, reinterpret_cast<void*>(pointer), shape, strides,
      box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool gemm_maps(CUtensorMap (&maps)[5], std::uint32_t m, std::uint32_t k,
               CUdeviceptr weight, CUdeviceptr weight_scale, CUdeviceptr input,
               CUdeviceptr input_scale, CUdeviceptr output) noexcept {
  return encode(maps[0], CU_TENSOR_MAP_DATA_TYPE_UINT8, weight,
                k, m, k, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B) &&
         encode(maps[1], CU_TENSOR_MAP_DATA_TYPE_UINT8, input,
                k, 1, k, 64, 16, CU_TENSOR_MAP_SWIZZLE_64B) &&
         encode(maps[2], CU_TENSOR_MAP_DATA_TYPE_INT32, weight_scale,
                m, k / 512, m * 4, 128, 1, CU_TENSOR_MAP_SWIZZLE_NONE) &&
         encode(maps[3], CU_TENSOR_MAP_DATA_TYPE_INT32, input_scale,
                4, k / 512, 16, 16, 1, CU_TENSOR_MAP_SWIZZLE_NONE) &&
         // F1/swizzle-CD=0 prefetches this descriptor, without reading or
         // writing its TMA payload. Its extent is NOT the output capacity.
         encode(maps[4], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output,
                m, m, m * 2, 16, 128, CU_TENSOR_MAP_SWIZZLE_NONE);
}

bool gemm(CUfunction function, CUdeviceptr output, std::uint32_t m, std::uint32_t k,
          CUtensorMap (&maps)[5], CUstream stream) noexcept {
  CUdeviceptr unused{};
  std::uint32_t n = 1, stride_m = 1, stride_n = m, stride_batch = 0;
  // Eighteen arguments: D-only nonnull among seven pointers, six uint32,
  // then five 128-byte maps by value. No split-K allocation for measured F1.
  void* arguments[]{&output, &unused, &unused, &unused, &unused, &unused, &unused,
                    &m, &n, &k, &stride_m, &stride_n, &stride_batch,
                    &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
  return cuLaunchKernel(function, 48, 1, 1, 384, 1, 1, 98816, stream, arguments, nullptr) == CUDA_SUCCESS;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor, nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  if (request->tokens != 1 || reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      request->inputs == nullptr || request->outputs == nullptr || request->resident_operands == nullptr)
    return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0], request->resident_operands[0],
                         request->resident_operands[1], request->resident_operands[2],
                         request->resident_operands[3], request->workspace};
  constexpr std::size_t bytes[]{12288, 12288, 150994944, 1179648, 75497472, 589824, kWorkspace};
  for (std::size_t index = 0; index < 7; ++index) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[index]);
    const std::size_t alignment = index == 6 ? 256 : 16;
    if (pointers[index] == nullptr || begin % alignment != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[index]) return invalid;
  }
  for (std::size_t left = 0; left < 7; ++left) {
    for (std::size_t right = left + 1; right < 7; ++right) {
      const auto a = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto b = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (a < b + bytes[right] && b < a + bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context)
    return failure;
  static_assert(sizeof(CUdeviceptr) == 8 && sizeof(std::uint32_t) == 4);
  static_assert(sizeof(CUtensorMap) == 128 && alignof(CUtensorMap) == 128);
  static_assert(6144 + 192 == 6336 && 6400 + 49152 == 55552 && 55552 + 24576 == 80128 &&
                80128 + 12288 == 92416 && 92416 + 384 == 92800 && 92800 + 128 == kWorkspace);
  CUdeviceptr hidden = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  CUdeviceptr hidden_fp8 = reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr hidden_sf = hidden_fp8 + 6144, gate_up = hidden_fp8 + 6400;
  CUdeviceptr activated = hidden_fp8 + 55552, activation_fp8 = hidden_fp8 + 80128;
  CUdeviceptr activation_sf = hidden_fp8 + 92416;
  CUtensorMap maps[2][5]{};
  if (!gemm_maps(maps[0], 24576, 6144,
                 reinterpret_cast<std::uintptr_t>(request->resident_operands[0]),
                 reinterpret_cast<std::uintptr_t>(request->resident_operands[1]), hidden_fp8, hidden_sf, gate_up) ||
      !gemm_maps(maps[1], 6144, 12288,
                 reinterpret_cast<std::uintptr_t>(request->resident_operands[2]),
                 reinterpret_cast<std::uintptr_t>(request->resident_operands[3]), activation_fp8, activation_sf, output))
    return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  void* quant_hidden[]{&hidden, &hidden_fp8, &hidden_sf};
  if (cuLaunchKernel(instance->functions[2], 3, 1, 1, 256, 1, 1, 0, stream, quant_hidden, nullptr) != CUDA_SUCCESS)
    return failure;
  if (!gemm(instance->functions[0], gate_up, 24576, 6144, maps[0], stream)) return failure;
  void* activate[]{&gate_up, &activated};
  if (cuLaunchKernel(instance->functions[3], 48, 1, 1, 256, 1, 1, 0, stream, activate, nullptr) != CUDA_SUCCESS)
    return failure;
  void* quant_activation[]{&activated, &activation_fp8, &activation_sf};
  if (cuLaunchKernel(instance->functions[2], 6, 1, 1, 256, 1, 1, 0, stream, quant_activation, nullptr) != CUDA_SUCCESS)
    return failure;
  if (!gemm(instance->functions[1], output, 6144, 12288, maps[1], stream)) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& dense_ffn_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1, "mirage.glm_moe_dsa.resident_dense_ffn.aot.v1",
      kKernelIds, 1, &validate, &create, &destroy, &launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

#include "mirage/backends/glm_moe_dsa_resident/q_b_plugin.hpp"

#include "q_b_gemm_cubin.hpp"
#include "q_b_quant_cubin.hpp"
#include "q_b_gemm_m2_cubin.hpp"
#include "q_b_quant_m2_cubin.hpp"
#include <cuda.h>

#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::glm_moe_dsa_resident {
namespace {
constexpr const char* kKernelIds[]{"glm_moe_dsa.fp8_q_b.v1","glm_moe_dsa.fp8_indexer_q_b.v1"};
// Exact entry from the actual q_b measurement, not QKV-A's specialization.
constexpr const char* kSymbols[]{
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj1ELj2048ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "mirage_glm_shared_quantize_hidden_m1",
    "_ZN9deep_gemm28sm120_fp8_fp4_gemm_1d1d_implILj0ELj2ELj2048ELj128ELj128ELj1ELj128ELj16ELj64ELj64ELj64ELj0ELj10ELj128ELj256ELj48ELNS_8GemmTypeE0ELb0EN7cutlass10bfloat16_tENS_8epilogue9transform16EpilogueIdentityELb0ELb0ELb0ELb1ELb0ELj128ELj1EEEvPT17_PKS7_P13__nv_fp8_e4m3SC_PiP14CUtensorMap_stPfjjjjjjSE_SE_SE_SE_SE_",
    "mirage_glm_q_b_quantize_hidden_m2"};
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value != nullptr && value[0] != '\0'; }
bool same(const char* value, const char* expected) noexcept {
  return value != nullptr && std::strcmp(value,expected) == 0;
}
bool tensor(const RuntimeTensorDescriptorV1& value, bool output, bool indexer,
            std::int64_t capacity) noexcept {
  const std::int64_t heads = indexer ? 32 : 64, width = indexer ? 128 : 256;
  return named(value.buffer_id) && value.bytes == static_cast<std::size_t>(capacity) *
             (output ? (indexer ? 8192U : 32768U) : 4096U) &&
         value.dtype == ScalarType::bf16 && value.rank == (output ? 3U : 2U) &&
         value.shape[0] == capacity && value.shape[1] == (output ? heads : 2048) &&
         value.shape[2] == (output ? width : 0) && value.shape[3] == 0 &&
         value.element_strides[0] == (output ? heads * width : 2048) &&
         value.element_strides[1] == (output ? width : 1) &&
         value.element_strides[2] == (output ? 1 : 0) && value.element_strides[3] == 0;
}
bool operand(const ResidentOperandDescriptorV1& value, bool scale, bool indexer) noexcept {
  const std::int64_t rows = indexer ? 4096 : 16384;
  const std::size_t bytes = scale ? (indexer ? 65536 : 262144) : (indexer ? 8388608 : 33554432);
  return named(value.view_id) && value.bytes == bytes &&
         value.dtype == (scale ? ScalarType::int32 : ScalarType::fp8_e4m3) &&
         value.rank == 2 && value.shape[0] == rows &&
         value.shape[1] == (scale ? 4 : 2048) && value.shape[2] == 0 && value.shape[3] == 0 &&
         value.element_strides[0] == (scale ? 1 : 2048) &&
         value.element_strides[1] == (scale ? rows : 1) &&
         value.element_strides[2] == 0 && value.element_strides[3] == 0 &&
         value.offset % 16 == 0 && value.offset <= std::numeric_limits<std::size_t>::max() - bytes;
}
bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const bool indexer = node != nullptr && same(node->kernel_id,kKernelIds[1]);
  if (node == nullptr || !named(node->operation_id) || (!same(node->kernel_id,kKernelIds[0]) && !indexer) ||
      !same(node->target_sm,"sm_121") ||
      node->workspace_alignment != 256)
    return reject(reason,"q_b kernel/target/workspace descriptor differs");
  if (node->inputs == nullptr || node->input_count != 1 || node->outputs == nullptr ||
      node->output_count != 1 || node->mutable_state_count != 0 ||
      node->resident_operands == nullptr || node->resident_operand_count != 2)
    return reject(reason,"q_b requires the exact physical bindings for its kernel ID");
  const auto capacity = node->inputs[0].shape[0];
  if ((capacity != 1 && capacity != 2) ||
      node->workspace_bytes != static_cast<std::size_t>(capacity) * 2048 + 64 ||
      !tensor(node->inputs[0],false,indexer,capacity) || !tensor(node->outputs[0],true,indexer,capacity) ||
      !operand(node->resident_operands[0],false,indexer) || !operand(node->resident_operands[1],true,indexer))
    return reject(reason,"q_b requires the exact physical bindings for its kernel ID");
  const auto& weight = node->resident_operands[0];
  const auto& scale = node->resident_operands[1];
  if (weight.offset < scale.offset + scale.bytes && scale.offset < weight.offset + weight.bytes)
    return reject(reason,"q_b Resident weight and scale ranges overlap");
  return true;
}

struct Instance final {
  const QbActivationInput activation;
  CUmodule modules[4]{};
  CUfunction functions[4]{};
  std::size_t capacity = 1;
  explicit Instance(const QbActivationInput& input) : activation(input) {}
  ~Instance() noexcept {
    if (modules[0] == nullptr && modules[1] == nullptr) return;
    CUcontext current{};
    const auto expected = static_cast<CUcontext>(activation.expected_context);
    const bool push = cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected;
    // The caller has drained all submitted streams. Cleanup cannot return with
    // lost module handles or an unrestored CUDA context, including on create failure.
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
  const auto* input = static_cast<const QbActivationInput*>(opaque);
  if (input == nullptr || input->expected_context == nullptr || input->context_owner.use_count() == 0 ||
      nodes == nullptr || count == 0) {
    reject(reason,"q_b activation requires an owned context and selected nodes");
    return nullptr;
  }
  for (std::size_t i = 0; i < count; ++i) if (!validate(nodes[i],reason)) return nullptr;
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{}, sms{};
  if (cuInit(0) != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      current != input->expected_context || cuCtxGetDevice(&device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device) != CUDA_SUCCESS ||
      cuDeviceGetAttribute(&sms,CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,device) != CUDA_SUCCESS ||
      major != 12 || minor != 1 || sms != 48) {
    reject(reason,"q_b activation requires the current owned SM121/48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input);
    for (std::size_t i = 0; i < count; ++i)
      if (nodes[i]->inputs[0].shape[0] == 2) instance->capacity = 2;
    const void* images[]{embedded::q_b_gemm_cubin,embedded::q_b_quant_cubin,
                         embedded::q_b_gemm_m2_cubin,embedded::q_b_quant_m2_cubin};
    for (std::size_t i = 0; i < instance->capacity * 2; ++i) {
      if (cuModuleLoadData(&instance->modules[i],images[i]) != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->functions[i],instance->modules[i],kSymbols[i]) != CUDA_SUCCESS ||
          cuFuncLoad(instance->functions[i]) != CUDA_SUCCESS) {
        reject(reason,"q_b native module/function preload failed");
        return nullptr;
      }
    }
    for (std::size_t i = 0; i < instance->capacity * 2; i += 2)
      if (cuFuncSetAttribute(instance->functions[i],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,98816) != CUDA_SUCCESS) {
        reject(reason,"q_b native GEMM shared-memory preparation failed");
        return nullptr;
      }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason,"q_b activation allocation failed");
    return nullptr;
  }
}
void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

bool encode(CUtensorMap& map, CUtensorMapDataType dtype, const void* pointer,
            cuuint64_t columns, cuuint64_t rows, cuuint64_t stride,
            cuuint32_t box_columns, cuuint32_t box_rows, CUtensorMapSwizzle swizzle) noexcept {
  const cuuint64_t shape[]{columns,rows}, strides[]{stride};
  const cuuint32_t box[]{box_columns,box_rows}, element_strides[]{1,1};
  return cuTensorMapEncodeTiled(&map,dtype,2,const_cast<void*>(pointer),shape,strides,box,
      element_strides,CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return invalid;
  if (!validate(request->descriptor,nullptr))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  if (capacity > instance->capacity || request->tokens == 0 || request->tokens > capacity ||
      request->stream == nullptr || request->inputs == nullptr ||
      request->outputs == nullptr || request->resident_operands == nullptr) return invalid;
  const void* pointers[]{request->inputs[0],request->outputs[0],request->resident_operands[0],
                         request->resident_operands[1],request->workspace};
  const std::uint32_t rows = same(request->descriptor->kernel_id,kKernelIds[1]) ? 4096 : 16384;
  const std::size_t bytes[]{capacity * 4096,capacity * rows * 2U,rows * 2048U,
                           rows * 16U,capacity * 2048 + 64};
  for (std::size_t i = 0; i < 5; ++i) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointers[i]);
    if (pointers[i] == nullptr || begin % (i == 4 ? 256 : 16) != 0 ||
        begin > std::numeric_limits<std::uintptr_t>::max() - bytes[i]) return invalid;
  }
  for (std::size_t left = 0; left < 5; ++left) {
    for (std::size_t right = left+1; right < 5; ++right) {
      const auto first = reinterpret_cast<std::uintptr_t>(pointers[left]);
      const auto second = reinterpret_cast<std::uintptr_t>(pointers[right]);
      if (first < second + bytes[right] && second < first + bytes[left]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context) return failure;
  CUdeviceptr hidden = reinterpret_cast<std::uintptr_t>(request->inputs[0]);
  CUdeviceptr quantized = reinterpret_cast<std::uintptr_t>(request->workspace);
  CUdeviceptr input_scale = quantized + capacity * 2048;
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(request->outputs[0]);
  // The reused quantizer overwrites all 64 bytes, not merely the 52-byte
  // strided span observed in the original Oracle allocation.
  static_assert(2048 + 4 * 4 * sizeof(std::int32_t) == 2112);
  static_assert(sizeof(CUtensorMap) == 128 && alignof(CUtensorMap) == 128);
  CUtensorMap maps[5]{};
  if (!encode(maps[0],CU_TENSOR_MAP_DATA_TYPE_UINT8,request->resident_operands[0],
              2048,rows,2048,64,128,CU_TENSOR_MAP_SWIZZLE_64B) ||
      !encode(maps[1],CU_TENSOR_MAP_DATA_TYPE_UINT8,reinterpret_cast<void*>(quantized),
              2048,request->tokens,2048,64,16,CU_TENSOR_MAP_SWIZZLE_64B) ||
      !encode(maps[2],CU_TENSOR_MAP_DATA_TYPE_INT32,request->resident_operands[1],
              rows,4,rows * 4U,128,1,CU_TENSOR_MAP_SWIZZLE_NONE) ||
      !encode(maps[3],CU_TENSOR_MAP_DATA_TYPE_INT32,reinterpret_cast<void*>(input_scale),
              4,4,16,16,1,CU_TENSOR_MAP_SWIZZLE_NONE) ||
      // Frozen swap-AB/CD-swizzle=0 only prefetches this descriptor, without a
      // CD TMA payload access. Its declared extent is NOT the output capacity.
      !encode(maps[4],CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,reinterpret_cast<void*>(output),
              rows,rows,rows * 2U,16,128,CU_TENSOR_MAP_SWIZZLE_NONE)) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  void* quant_arguments[]{&hidden,&quantized,&input_scale};
  const std::size_t function = request->tokens == 1 ? 0 : 2;
  if (cuLaunchKernel(instance->functions[function+1],1,request->tokens == 1 ? 1 : 4,1,
                     256,1,1,0,stream,quant_arguments,nullptr) != CUDA_SUCCESS)
    return failure;
  CUdeviceptr unused{};
  std::uint32_t m = rows, n = static_cast<std::uint32_t>(request->tokens), k = 2048,
                stride_m = 1, stride_n = rows, stride_batch = 0;
  // Seven pointers (only D nonnull for F1), six UINT32, five maps BY VALUE.
  void* gemm_arguments[]{&output,&unused,&unused,&unused,&unused,&unused,&unused,
                         &m,&n,&k,&stride_m,&stride_n,&stride_batch,
                         &maps[0],&maps[1],&maps[2],&maps[3],&maps[4]};
  if (cuLaunchKernel(instance->functions[function],48,1,1,384,1,1,98816,stream,gemm_arguments,nullptr) != CUDA_SUCCESS)
    return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace
const ResidentKernelPluginV1& q_b_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{
      kernel_plugin_abi_v1,"mirage.glm_moe_dsa.resident_q_b.aot.v1",
      kKernelIds,2,&validate,&create,&destroy,&launch};
  return plugin;
}
}  // namespace mirage::backends::glm_moe_dsa_resident

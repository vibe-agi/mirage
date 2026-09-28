#include "mirage/backends/qwen3_moe_resident/linear_plugin.hpp"

#include "artifact_contract.hpp"
#include "qwen_linear_artifacts.hpp"

#include <cuda.h>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <new>

namespace mirage::backends::qwen3_moe_resident {
namespace {
constexpr const char* kernel_ids[]{"qwen3_moe.fp8_qkv.v1", "qwen3_moe.fp8_attention_output.v1"};
constexpr std::array<const embedded::GemmArtifact*, 4> artifacts{&embedded::qkv, &embedded::attention_output,
    embedded::qkv_prefill, embedded::attention_output_prefill};
constexpr const char* quant_entries[]{"mirage_qwen_quantize_2048_m1", "mirage_qwen_quantize_4096_m1",
    "mirage_qwen_quantize_2048_rows", "mirage_qwen_quantize_4096_rows"};
static_assert(embedded::qkv.n == 5120 && embedded::qkv.k == 2048);
static_assert(embedded::attention_output.n == 2048 && embedded::attention_output.k == 4096);

bool reject(const char** reason, const char* message) noexcept {
  if (reason) *reason = message;
  return false;
}
bool named(const char* value) noexcept { return value && *value; }
bool same(const char* value, const char* expected) noexcept {
  return value && std::strcmp(value, expected) == 0;
}
int selection(const char* id) noexcept {
  for (int i = 0; i != 2; ++i) if (same(id, kernel_ids[i])) return i;
  return -1;
}
std::size_t scale_packs(const embedded::GemmArtifact& a) noexcept { return (a.k / 128 + 3) / 4; }
std::size_t scale_rows(std::size_t rows) noexcept { return (rows + 3) / 4 * 4; }
std::size_t scale_bytes(const embedded::GemmArtifact& a, std::size_t capacity) noexcept { return scale_packs(a) * scale_rows(capacity) * 4; }
std::size_t workspace_bytes(const embedded::GemmArtifact& a, std::size_t capacity) noexcept { return capacity * a.k + scale_bytes(a, capacity); }

template <typename T>
bool layout(const T& t, ScalarType type, std::size_t bytes, std::int64_t rows,
            std::int64_t columns, std::int64_t row_stride, std::int64_t column_stride) noexcept {
  return t.dtype == type && t.bytes == bytes && t.rank == 2 &&
      t.shape[0] == rows && t.shape[1] == columns && t.shape[2] == 0 && t.shape[3] == 0 &&
      t.element_strides[0] == row_stride && t.element_strides[1] == column_stride &&
      t.element_strides[2] == 0 && t.element_strides[3] == 0;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto which = node ? selection(node->kernel_id) : -1;
  if (which < 0 || !named(node->operation_id) || !same(node->target_sm, "sm_121"))
    return reject(reason, "Qwen normal linear requires its exact kernel/target");
  const auto& a = *artifacts[which];
  if (node->workspace_alignment != 256 ||
      node->input_count != 1 || node->inputs == nullptr || node->output_count != 1 ||
      node->outputs == nullptr || node->mutable_state_count != 0 ||
      node->resident_operand_count != 2 || node->resident_operands == nullptr)
    return reject(reason, "Qwen linear workspace or view counts differ");
  const auto capacity = node->inputs[0].shape[0];
  if ((capacity != 1 && capacity != 1024) ||
      (capacity == 1024 && (!artifacts[which + 2] || artifacts[which + 2]->n != a.n || artifacts[which + 2]->k != a.k)) ||
      node->workspace_bytes != workspace_bytes(a, static_cast<std::size_t>(capacity)))
    return reject(reason, "Qwen linear needs C1 or captured C1024 and its complete workspace");
  if (!named(node->inputs[0].buffer_id) || !named(node->outputs[0].buffer_id) ||
      !layout(node->inputs[0], ScalarType::bf16, capacity * a.k * 2, capacity, a.k, a.k, 1) ||
      !layout(node->outputs[0], ScalarType::bf16, capacity * a.n * 2, capacity, a.n, a.n, 1))
    return reject(reason, "Qwen linear requires matching token-major BF16 input/output capacity");
  const auto& weight = node->resident_operands[0];
  const auto& scale = node->resident_operands[1];
  if (!named(weight.view_id) || !named(scale.view_id) ||
      !layout(weight, ScalarType::fp8_e4m3, a.n * a.k, a.n, a.k, a.k, 1) ||
      !layout(scale, ScalarType::int32, a.n * scale_packs(a) * 4, a.n, scale_packs(a), 1, a.n))
    return reject(reason, "Qwen linear finalized Resident operand layout differs");
  for (const auto* view : {&weight, &scale})
    if (view->offset % 16 || view->offset > std::numeric_limits<std::size_t>::max() - view->bytes)
      return reject(reason, "Qwen linear Resident view range is invalid");
  if (weight.offset < scale.offset + scale.bytes && scale.offset < weight.offset + weight.bytes)
    return reject(reason, "Qwen linear Resident operands overlap");
  return true;
}

struct Instance {
  const LinearActivationInput activation;
  const unsigned selected;
  std::array<CUmodule, 5> modules{};
  std::array<CUfunction, 4> gemms{}, quants{};
  Instance(const LinearActivationInput& input, unsigned mask) : activation(input), selected(mask) {}
  ~Instance() noexcept {
    bool loaded = false;
    for (auto module : modules) loaded = loaded || module != nullptr;
    if (!loaded) return;
    CUcontext previous{};
    const auto context = static_cast<CUcontext>(activation.expected_context);
    if (cuCtxGetCurrent(&previous) != CUDA_SUCCESS) std::terminate();
    const bool push = previous != context;
    if (push && cuCtxPushCurrent(context) != CUDA_SUCCESS) std::terminate();
    for (std::size_t i = modules.size(); i-- > 0;)
      if (modules[i] && cuModuleUnload(modules[i]) != CUDA_SUCCESS) std::terminate();
    CUcontext popped{};
    if (push && (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != context)) std::terminate();
  }
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
             std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* input = static_cast<const LinearActivationInput*>(opaque);
  if (!input || !input->expected_context || input->context_owner.use_count() == 0 || !nodes || !count) {
    reject(reason, "Qwen linear activation requires selected nodes and an owned context");
    return nullptr;
  }
  unsigned selected = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (!validate(nodes[i], reason)) return nullptr;
    const auto operation = static_cast<unsigned>(selection(nodes[i]->kernel_id));
    selected |= 1U << operation;
    if (nodes[i]->inputs[0].shape[0] == 1024) selected |= 1U << (operation + 2);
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
    reject(reason, "Qwen linear activation requires the owned GB10 sm121 / 48-SM context");
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(*input, selected);
    if (cuModuleLoadData(&instance->modules[4], embedded::quant_cubin) != CUDA_SUCCESS || !instance->modules[4]) {
      reject(reason, "Qwen quant module preload failed"); return nullptr;
    }
    for (unsigned i = 0; i < 4; ++i) {
      if (!(selected & (1U << i))) continue;
      const auto& a = *artifacts[i];
      if (cuModuleLoadData(&instance->modules[i], a.cubin) != CUDA_SUCCESS || !instance->modules[i] ||
          cuModuleGetFunction(&instance->gemms[i], instance->modules[i], a.entry) != CUDA_SUCCESS ||
          !instance->gemms[i] || cuFuncLoad(instance->gemms[i]) != CUDA_SUCCESS ||
          cuModuleGetFunction(&instance->quants[i], instance->modules[4], quant_entries[i]) != CUDA_SUCCESS ||
          !instance->quants[i] || cuFuncLoad(instance->quants[i]) != CUDA_SUCCESS ||
          cuFuncSetAttribute(instance->gemms[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             static_cast<int>(a.smem_bytes)) != CUDA_SUCCESS) {
        reject(reason, "Qwen normal GEMM/function/shared-memory preload failed"); return nullptr;
      }
    }
    return instance.release();
  } catch (const std::bad_alloc&) {
    reject(reason, "Qwen linear activation allocation failed"); return nullptr;
  }
}
void destroy(void* instance) noexcept { delete static_cast<Instance*>(instance); }

bool encode(CUtensorMap& map, const embedded::TmaRecipe& recipe, const void* pointer,
            CUtensorMapDataType type) noexcept {
  const cuuint64_t dimensions[]{recipe.dimensions[0], recipe.dimensions[1]};
  const cuuint64_t stride[]{recipe.outer_stride_bytes};
  const cuuint32_t box[]{recipe.box[0], recipe.box[1]};
  const cuuint32_t elements[]{1, 1};
  auto swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
  if (recipe.swizzle_bytes == 64) swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
  else if (recipe.swizzle_bytes == 128) swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
  else if (recipe.swizzle_bytes != 0) return false;
  return cuTensorMapEncodeTiled(&map, type, 2, const_cast<void*>(pointer),
      dimensions, stride, box, elements,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto* instance = static_cast<const Instance*>(opaque);
  if (!instance || !request || !request->descriptor) return invalid;
  if (!validate(request->descriptor, nullptr)) return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const auto capacity = static_cast<std::size_t>(request->descriptor->inputs[0].shape[0]);
  const unsigned operation = static_cast<unsigned>(selection(request->descriptor->kernel_id));
  if (!(instance->selected & (1U << operation)) || (capacity == 1024 && !(instance->selected & (1U << (operation + 2)))))
    return static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
  const bool batch = request->tokens > 1;
  const unsigned selected = operation + (batch ? 2 : 0);
  if (request->tokens == 0 || request->tokens > capacity) return invalid;
  const auto& a = *artifacts[selected];
  if (reinterpret_cast<std::uintptr_t>(request->stream) <= 2 ||
      !request->inputs || !request->outputs || !request->resident_operands) return invalid;
  const void* pointers[]{request->inputs[0], request->outputs[0], request->resident_operands[0],
                         request->resident_operands[1], request->workspace};
  const std::size_t bytes[]{capacity * a.k * 2, capacity * a.n * 2, a.n * a.k,
      a.n * scale_packs(a) * 4, workspace_bytes(a, capacity)};
  for (std::size_t i = 0; i < 5; ++i) {
    const auto address = reinterpret_cast<std::uintptr_t>(pointers[i]);
    if (!address || address % (i == 4 ? 256 : 16) || address > std::numeric_limits<std::uintptr_t>::max() - bytes[i]) return invalid;
    for (std::size_t j = 0; j < i; ++j) {
      const auto other = reinterpret_cast<std::uintptr_t>(pointers[j]);
      if (address < other + bytes[j] && other < address + bytes[i]) return invalid;
    }
  }
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context) return failure;
  CUdeviceptr input = reinterpret_cast<std::uintptr_t>(pointers[0]);
  CUdeviceptr output = reinterpret_cast<std::uintptr_t>(pointers[1]);
  CUdeviceptr quant = reinterpret_cast<std::uintptr_t>(request->workspace), sf = quant + capacity * a.k;
  auto recipes = a.tma;
  if (batch) {
    recipes[0].dimensions[1] = request->tokens;
    recipes[2].dimensions[0] = scale_rows(request->tokens);
    recipes[2].outer_stride_bytes = scale_rows(request->tokens) * 4;
    recipes[4].dimensions[1] = request->tokens;
  }
  CUtensorMap maps[5]{};
  const void* bases[]{batch ? reinterpret_cast<void*>(quant) : pointers[2],
      batch ? pointers[2] : reinterpret_cast<void*>(quant),
      batch ? reinterpret_cast<void*>(sf) : pointers[3],
      batch ? pointers[3] : reinterpret_cast<void*>(sf), pointers[1]};
  constexpr CUtensorMapDataType types[]{CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_UINT8,
      CU_TENSOR_MAP_DATA_TYPE_INT32, CU_TENSOR_MAP_DATA_TYPE_INT32, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16};
  for (std::size_t i = 0; i < 5; ++i) if (!encode(maps[i], recipes[i], bases[i], types[i])) return failure;
  const auto stream = static_cast<CUstream>(request->stream);
  auto tokens = static_cast<std::uint32_t>(request->tokens);
  void* decode_quant_args[]{&input, &quant, &sf};
  void* quant_args[]{&input, &quant, &sf, &tokens};
  if (cuLaunchKernel(instance->quants[selected], a.k / 512,
                      batch ? static_cast<unsigned>(scale_rows(tokens)) : 1U, 1, 128, 1, 1, 0,
                      stream, batch ? quant_args : decode_quant_args, nullptr) != CUDA_SUCCESS) return failure;
  CUdeviceptr unused{};
  std::uint32_t m = batch ? tokens : a.n, n = batch ? a.n : 1U, k = a.k,
      stride_m = batch ? a.n : 1U, stride_n = batch ? 1U : a.n, stride_batch = 0;
  void* gemm_args[]{&output, &unused, &unused, &unused, &unused, &unused, &unused,
                    &m, &n, &k, &stride_m, &stride_n, &stride_batch,
                    &maps[0], &maps[1], &maps[2], &maps[3], &maps[4]};
  if (cuLaunchKernel(instance->gemms[selected], a.grid_x, 1, 1, a.threads, 1, 1, a.smem_bytes,
                      stream, gemm_args, nullptr) != CUDA_SUCCESS) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
}  // namespace

const ResidentKernelPluginV1& linear_plugin() noexcept {
  static const ResidentKernelPluginV1 plugin{kernel_plugin_abi_v1,
      "mirage.qwen3_moe.resident_linear.aot.v1", kernel_ids, 2,
      &validate, &create, &destroy, &launch, true};
  return plugin;
}
}  // namespace mirage::backends::qwen3_moe_resident

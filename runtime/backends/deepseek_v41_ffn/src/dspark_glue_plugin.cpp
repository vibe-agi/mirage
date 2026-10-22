// The DSpark drafter's glue Resident Plugin (module M3b-glue); contract in
// include/mirage/backends/deepseek_v41_ffn/dspark_glue_plugin.hpp, node
// contracts in src/mirage/adapters/deepseek_v41_dspark_plan.py
// kernel_contracts(). Every node is validated against its exact buffer /
// operand shapes and pinned workspace; the launch composes this rank's kernel
// pieces (cuda/dspark_glue_v41.cu) with the official collective through the
// ActivationInput hooks, in the same stream order on every rank.
#include "mirage/backends/deepseek_v41_ffn/dspark_glue_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/dspark_glue_v41.h"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include "mirage/backends/deepseek_v41_ffn/plugin.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string_view>
#include <system_error>

namespace mirage::backends::deepseek_v41_ffn {
namespace {

constexpr std::int64_t kHidden = MIRAGE_V41_DSPARK_HIDDEN;
constexpr std::int64_t kHc = MIRAGE_V41_DSPARK_HC;
constexpr std::int64_t kBlock = MIRAGE_V41_DSPARK_BLOCK;
constexpr std::int64_t kWindow = MIRAGE_V41_DSPARK_WINDOW;
constexpr std::int64_t kMainWidth = MIRAGE_V41_DSPARK_MAIN_WIDTH;
constexpr std::int64_t kVocab = MIRAGE_V41_DSPARK_VOCAB;
constexpr std::int64_t kPart = MIRAGE_V41_DSPARK_VOCAB_PART;
constexpr std::int64_t kExperts = MIRAGE_V41_DSPARK_EXPERTS;
constexpr std::int64_t kTopK = MIRAGE_V41_DSPARK_TOPK;
constexpr std::int64_t kRank = MIRAGE_V41_DSPARK_MARKOV_RANK;
constexpr std::int64_t kNoise = MIRAGE_V41_DSPARK_NOISE_TOKEN;
constexpr std::uint32_t kWorld = MIRAGE_V41_DSPARK_WORLD;
constexpr std::int64_t kMainRows = kHidden / kWorld;      // 1,280
constexpr std::int64_t kScaleRows = kMainRows / 32;        // 40
constexpr std::int64_t kScaleColumns = kMainWidth / 32;    // 480
// main_proj workspace layout (256-byte aligned regions).
constexpr std::size_t kMainFp8Bytes = static_cast<std::size_t>(kWindow * kMainWidth);
constexpr std::size_t kMainScaleBytes = static_cast<std::size_t>(kWindow * kScaleColumns);
constexpr std::size_t kMainGatherOffset = kMainFp8Bytes + kMainScaleBytes;
static_assert(kMainFp8Bytes % 256 == 0 && kMainGatherOffset % 256 == 0);
static_assert(kMainGatherOffset + static_cast<std::size_t>(kWorld * kWindow * kMainRows) * 2U ==
              dspark_main_proj_workspace_bytes);
// Markov workspace: partials at 0, the gather slots at 4,096.
constexpr std::size_t kMarkovPairsOffset = 4096;
static_assert(MIRAGE_V41_DSPARK_MARKOV_BLOCKS * 8U <= kMarkovPairsOffset);
static_assert(kMarkovPairsOffset + kWorld * 8U <= dspark_markov_workspace_bytes);

constexpr auto kSuccess = static_cast<std::int32_t>(KernelStatusV1::success);
constexpr auto kInvalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
constexpr auto kIncompatible = static_cast<std::int32_t>(KernelStatusV1::incompatible_descriptor);
constexpr auto kFailure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);

enum class Node : unsigned { embedding, main_proj, router, markov, confidence, unsupported };

bool same(const char* left, const char* right) noexcept {
  return left != nullptr && right != nullptr && std::strcmp(left, right) == 0;
}
Node node_kind(const char* kernel_id) noexcept {
  if (same(kernel_id, dspark_embedding_kernel_id)) return Node::embedding;
  if (same(kernel_id, dspark_main_proj_kernel_id)) return Node::main_proj;
  if (same(kernel_id, dspark_router_kernel_id)) return Node::router;
  if (same(kernel_id, dspark_markov_kernel_id)) return Node::markov;
  if (same(kernel_id, dspark_confidence_kernel_id)) return Node::confidence;
  return Node::unsupported;
}
// markov.{i} -> i in [0, 5), else -1.
int markov_step(const char* operation_id) noexcept {
  if (operation_id == nullptr) return -1;
  const std::string_view value(operation_id);
  constexpr std::string_view prefix = "markov.";
  if (!value.starts_with(prefix) || value.size() != prefix.size() + 1) return -1;
  int result{-1};
  const auto digits = value.substr(prefix.size());
  const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), result);
  return parsed.ec == std::errc{} && result >= 0 && result < kBlock ? result : -1;
}
bool reject(const char** reason, const char* value) noexcept {
  if (reason != nullptr) *reason = value;
  return false;
}
template <class T>
bool tail(const T& view, std::size_t rank) noexcept {
  for (std::size_t index = rank; index < 4; ++index)
    if (view.shape[index] != 0 || view.element_strides[index] != 0) return false;
  return true;
}
constexpr std::size_t element_bytes(ScalarType dtype) noexcept {
  switch (dtype) {
    case ScalarType::fp32: case ScalarType::int32: return 4;
    case ScalarType::bf16: case ScalarType::fp16: return 2;
    case ScalarType::int64: return 8;
    default: return 1;
  }
}
template <class T>
bool vector(const T& view, ScalarType dtype, std::int64_t count) noexcept {
  return view.dtype == dtype && view.rank == 1 && view.shape[0] == count && view.element_strides[0] == 1 &&
         view.bytes == static_cast<std::size_t>(count) * element_bytes(dtype) && tail(view, 1);
}
template <class T>
bool matrix(const T& view, ScalarType dtype, std::int64_t rows, std::int64_t columns) noexcept {
  return view.dtype == dtype && view.rank == 2 && view.shape[0] == rows && view.shape[1] == columns &&
         view.element_strides[0] == columns && view.element_strides[1] == 1 &&
         view.bytes == static_cast<std::size_t>(rows * columns) * element_bytes(dtype) && tail(view, 2);
}
template <class T>
bool tensor3(const T& view, ScalarType dtype, std::int64_t first, std::int64_t second,
             std::int64_t third) noexcept {
  return view.dtype == dtype && view.rank == 3 && view.shape[0] == first && view.shape[1] == second &&
         view.shape[2] == third && view.element_strides[0] == second * third &&
         view.element_strides[1] == third && view.element_strides[2] == 1 &&
         view.bytes == static_cast<std::size_t>(first * second * third) * element_bytes(dtype) &&
         tail(view, 3);
}
bool aligned_operand(const ResidentOperandDescriptorV1& view) noexcept {
  return view.view_id != nullptr && *view.view_id != '\0' && view.offset % 4096 == 0 &&
         view.offset <= std::numeric_limits<std::size_t>::max() - view.bytes;
}
bool counts(const ResidentNodeDescriptorV1& node, std::size_t inputs, std::size_t outputs,
            std::size_t operands, std::size_t workspace) noexcept {
  return node.input_count == inputs && node.output_count == outputs && node.mutable_state_count == 0 &&
         node.resident_operand_count == operands && (operands == 0 || node.resident_operands != nullptr) &&
         node.workspace_bytes == workspace;
}

bool validate(const ResidentNodeDescriptorV1* node, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (node == nullptr || node->operation_id == nullptr || *node->operation_id == '\0' ||
      !same(node->target_sm, "sm_121") || node->workspace_alignment != 256 ||
      node->inputs == nullptr || node->outputs == nullptr ||
      node_kind(node->kernel_id) == Node::unsupported)
    return reject(reason, "DeepSeek dspark glue resident identity differs");
  const auto in = node->inputs;
  const auto out = node->outputs;
  const auto op = node->resident_operands;
  switch (node_kind(node->kernel_id)) {
    case Node::embedding:
      if (!counts(*node, 1, 2, 1, dspark_embedding_workspace_bytes) ||
          !vector(in[0], ScalarType::int64, 1) || !tensor3(out[0], ScalarType::bf16, kBlock, kHc, kHidden) ||
          !matrix(out[1], ScalarType::fp32, kBlock, kHc) || !matrix(op[0], ScalarType::bf16, kPart, kHidden))
        return reject(reason, "DeepSeek dspark embedding contract differs");
      break;
    case Node::main_proj:
      if (!counts(*node, 1, 1, 3, dspark_main_proj_workspace_bytes) ||
          !matrix(in[0], ScalarType::bf16, kWindow, kMainWidth) ||
          !matrix(out[0], ScalarType::bf16, kWindow, kHidden) ||
          !matrix(op[0], ScalarType::fp8_e4m3, kMainRows, kMainWidth) ||
          !matrix(op[1], ScalarType::uint8, kScaleRows, kScaleColumns) ||
          !vector(op[2], ScalarType::bf16, kHidden))
        return reject(reason, "DeepSeek dspark main_proj contract differs");
      break;
    case Node::router:
      if (!counts(*node, 1, 2, 2, dspark_router_workspace_bytes) ||
          !matrix(in[0], ScalarType::bf16, kBlock, kHidden) || !matrix(out[0], ScalarType::int32, kBlock, kTopK) ||
          !matrix(out[1], ScalarType::fp32, kBlock, kTopK) || !matrix(op[0], ScalarType::bf16, kExperts, kHidden) ||
          !vector(op[1], ScalarType::fp32, kExperts))
        return reject(reason, "DeepSeek dspark router top-3 contract differs");
      break;
    case Node::markov:
      if (markov_step(node->operation_id) < 0 || !counts(*node, 2, 2, 2, dspark_markov_workspace_bytes) ||
          !matrix(in[0], ScalarType::fp32, kBlock, kVocab) || !vector(in[1], ScalarType::int64, 1) ||
          !vector(out[0], ScalarType::int64, 1) || !matrix(out[1], ScalarType::bf16, 1, kRank) ||
          !matrix(op[0], ScalarType::bf16, kVocab, kRank) || !matrix(op[1], ScalarType::bf16, kPart, kRank))
        return reject(reason, "DeepSeek dspark markov step contract differs");
      break;
    case Node::confidence: {
      bool ok = counts(*node, 2 + 2 * static_cast<std::size_t>(kBlock), 2, 1, dspark_confidence_workspace_bytes) &&
                tensor3(in[0], ScalarType::bf16, kBlock, kHc, kHidden) && matrix(in[1], ScalarType::fp32, kBlock, kHc) &&
                vector(out[0], ScalarType::int64, kBlock) && vector(out[1], ScalarType::fp32, kBlock) &&
                matrix(op[0], ScalarType::bf16, 1, kHidden + kRank);
      for (std::int64_t i = 0; ok && i < kBlock; ++i)
        ok = matrix(in[2 + i], ScalarType::bf16, 1, kRank) && vector(in[2 + kBlock + i], ScalarType::int64, 1);
      if (!ok) return reject(reason, "DeepSeek dspark confidence contract differs");
      break;
    }
    case Node::unsupported:
      return reject(reason, "DeepSeek dspark glue resident identity differs");
  }
  for (std::size_t index = 0; index < node->resident_operand_count; ++index)
    if (!aligned_operand(node->resident_operands[index]))
      return reject(reason, "DeepSeek dspark resident extent differs");
  return true;
}

// The split operands must be this rank's views (".rank{r}" suffix, as the
// target's rank-local Plan names them): embedding 0, main_proj 0 and 1,
// markov 1. Everything else is replicated.
bool rank_views(const ResidentNodeDescriptorV1& node, std::uint32_t rank) noexcept {
  const char suffix[]{'.', 'r', 'a', 'n', 'k', static_cast<char>('0' + rank), '\0'};
  const auto split = [&](std::size_t index) {
    return std::string_view(node.resident_operands[index].view_id).ends_with(suffix);
  };
  switch (node_kind(node.kernel_id)) {
    case Node::embedding: return split(0);
    case Node::main_proj: return split(0) && split(1);
    case Node::markov: return split(1);
    default: return true;
  }
}

bool current_sm121(void* expected) noexcept {
  CUcontext current{};
  CUdevice device{};
  int major{}, minor{};
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr &&
         current == static_cast<CUcontext>(expected) && cuCtxGetDevice(&device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device) == CUDA_SUCCESS &&
         cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device) == CUDA_SUCCESS &&
         major == 12 && minor == 1;
}

struct Instance final {
  ActivationInput activation;
  std::uint32_t rank{};
  std::mutex submission;
  explicit Instance(const ActivationInput& value) : activation(value), rank(value.tensor_parallel_rank) {}
};

void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes, std::size_t count,
             const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* activation = static_cast<const ActivationInput*>(opaque);
  if (activation == nullptr || activation->expected_context == nullptr || !activation->context_owner ||
      nodes == nullptr || count == 0 || !current_sm121(activation->expected_context))
    return reject(reason, "DeepSeek dspark glue requires an owned current sm_121 context"), nullptr;
  if (activation->tensor_parallel_world != kWorld || activation->tensor_parallel_rank >= kWorld ||
      activation->all_reduce_bf16 == nullptr || activation->all_gather_fp32 == nullptr)
    return reject(reason, "DeepSeek dspark glue requires the TP4 rank activation with its collectives"), nullptr;
  for (std::size_t index = 0; index < count; ++index) {
    if (!validate(nodes[index], reason)) return nullptr;
    if (!rank_views(*nodes[index], activation->tensor_parallel_rank))
      return reject(reason, "DeepSeek dspark glue node needs this rank's views"), nullptr;
  }
  return new (std::nothrow) Instance(*activation);
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

bool launch_pointers(const ResidentLaunchV1& launch) noexcept {
  const auto& node = *launch.descriptor;
  const auto aligned = [](const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && reinterpret_cast<std::uintptr_t>(pointer) % alignment == 0;
  };
  if (launch.inputs == nullptr || launch.outputs == nullptr ||
      reinterpret_cast<std::uintptr_t>(launch.stream) <= 2 ||
      (node.workspace_bytes != 0 && !aligned(launch.workspace, 256)) ||
      (node.resident_operand_count != 0 && launch.resident_operands == nullptr))
    return false;
  for (std::size_t index = 0; index < node.input_count; ++index)
    if (!aligned(launch.inputs[index], 16)) return false;
  for (std::size_t index = 0; index < node.output_count; ++index)
    if (!aligned(launch.outputs[index], 16)) return false;
  for (std::size_t index = 0; index < node.resident_operand_count; ++index)
    if (!aligned(launch.resident_operands[index], 16)) return false;
  return true;
}

std::int32_t launch_embedding(Instance& instance, const ResidentLaunchV1& request,
                              cudaStream_t stream) noexcept {
  const std::lock_guard lock(instance.submission);
  const auto* anchor = static_cast<const long long*>(request.inputs[0]);
  long long token{};
  // The official ParallelEmbedding requires a vocab id: one host read per step,
  // as the target's tp4_local embedding does (rank-identical input).
  if (cudaMemcpyAsync(&token, anchor, sizeof(token), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return kFailure;
  if (token < 0 || token >= kVocab) return kInvalid;
  auto* hidden = request.outputs[0];
  if (mirage_v41_dspark_embedding(anchor, kNoise, request.resident_operands[0], instance.rank * kPart, kPart,
                                  hidden, static_cast<float*>(request.outputs[1]), static_cast<int>(kBlock),
                                  stream) != cudaSuccess)
    return kFailure;
  const auto& activation = instance.activation;
  return activation.all_reduce_bf16(activation.tensor_parallel_opaque, hidden, hidden,
                                    static_cast<std::size_t>(kBlock * kHc * kHidden), stream)
             ? kSuccess
             : kFailure;
}

std::int32_t launch_main_proj(Instance& instance, const ResidentLaunchV1& request,
                              cudaStream_t stream) noexcept {
  // ResidentLaunchV1::tokens is E: the valid rows of input.main_hidden.
  if (request.tokens < 1 || request.tokens > static_cast<std::size_t>(kWindow)) return kInvalid;
  const int rows = static_cast<int>(request.tokens);
  auto* workspace = static_cast<std::byte*>(request.workspace);
  auto* fp8 = workspace;
  auto* scales = workspace + kMainFp8Bytes;
  auto* gathered = workspace + kMainGatherOffset;
  const std::size_t quarter_words = static_cast<std::size_t>(rows) * kMainRows / 2;  // BF16 pairs
  auto* quarter = gathered + static_cast<std::size_t>(instance.rank) * quarter_words * 4;
  if (mirage_v41_act_quant(request.inputs[0], fp8, scales, rows, static_cast<int>(kMainWidth), stream) !=
          cudaSuccess ||
      mirage_v41_dspark_main_proj_rows(fp8, scales, request.resident_operands[0], request.resident_operands[1],
                                       quarter, rows, stream) != cudaSuccess)
    return kFailure;
  const auto& activation = instance.activation;
  if (!activation.all_gather_fp32(activation.tensor_parallel_opaque, quarter, gathered, quarter_words, stream))
    return kFailure;
  return mirage_v41_dspark_main_norm_gathered(gathered, request.resident_operands[2], request.outputs[0], rows,
                                              stream) == cudaSuccess
             ? kSuccess
             : kFailure;
}

std::int32_t launch_router(const ResidentLaunchV1& request, cudaStream_t stream) noexcept {
  return mirage_v41_dspark_router_top3(request.inputs[0], request.resident_operands[0],
                                       static_cast<const float*>(request.resident_operands[1]),
                                       static_cast<int*>(request.outputs[0]),
                                       static_cast<float*>(request.outputs[1]), static_cast<int>(kBlock),
                                       stream) == cudaSuccess
             ? kSuccess
             : kFailure;
}

std::int32_t launch_markov(Instance& instance, const ResidentLaunchV1& request, cudaStream_t stream) noexcept {
  const int step = markov_step(request.descriptor->operation_id);
  if (step < 0) return kInvalid;
  const auto* logits_row = static_cast<const float*>(request.inputs[0]) + static_cast<std::size_t>(step) * kVocab;
  auto* workspace = static_cast<std::byte*>(request.workspace);
  auto* pairs = workspace + kMarkovPairsOffset;
  auto* slot = pairs + static_cast<std::size_t>(instance.rank) * 8;
  if (mirage_v41_dspark_markov_local(logits_row, static_cast<const long long*>(request.inputs[1]),
                                     request.resident_operands[0], request.resident_operands[1],
                                     static_cast<long long>(instance.rank) * kPart, request.outputs[1], workspace,
                                     slot, stream) != cudaSuccess)
    return kFailure;
  const auto& activation = instance.activation;
  if (!activation.all_gather_fp32(activation.tensor_parallel_opaque, slot, pairs, 2, stream)) return kFailure;
  return mirage_v41_dspark_markov_select(pairs, static_cast<int>(kWorld), static_cast<long long*>(request.outputs[0]),
                                         stream) == cudaSuccess
             ? kSuccess
             : kFailure;
}

std::int32_t launch_confidence(const ResidentLaunchV1& request, cudaStream_t stream) noexcept {
  MirageV41DsparkConfidenceInputs inputs{};
  for (std::size_t i = 0; i < static_cast<std::size_t>(kBlock); ++i) {
    inputs.embed_bf16[i] = request.inputs[2 + i];
    inputs.token[i] = static_cast<const long long*>(request.inputs[2 + static_cast<std::size_t>(kBlock) + i]);
  }
  return mirage_v41_dspark_confidence(request.inputs[0], static_cast<const float*>(request.inputs[1]), &inputs,
                                      request.resident_operands[0], static_cast<long long*>(request.outputs[0]),
                                      static_cast<float*>(request.outputs[1]), stream) == cudaSuccess
             ? kSuccess
             : kFailure;
}

std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->descriptor == nullptr) return kInvalid;
  if (!validate(request->descriptor, nullptr)) return kIncompatible;
  if (!launch_pointers(*request)) return kInvalid;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != instance->activation.expected_context)
    return kFailure;
  const auto stream = static_cast<cudaStream_t>(request->stream);
  switch (node_kind(request->descriptor->kernel_id)) {
    case Node::embedding: return launch_embedding(*instance, *request, stream);
    case Node::main_proj: return launch_main_proj(*instance, *request, stream);
    case Node::router: return launch_router(*request, stream);
    case Node::markov: return launch_markov(*instance, *request, stream);
    case Node::confidence: return launch_confidence(*request, stream);
    case Node::unsupported: break;
  }
  return kIncompatible;
}

}  // namespace

const ResidentKernelPluginV1& dspark_glue_resident_plugin() noexcept {
  static constexpr const char* ids[]{dspark_embedding_kernel_id, dspark_main_proj_kernel_id,
                                     dspark_router_kernel_id, dspark_markov_kernel_id,
                                     dspark_confidence_kernel_id};
  static const ResidentKernelPluginV1 plugin{kernel_plugin_abi_v1, dspark_glue_plugin_id, ids, std::size(ids),
                                             &validate, &create, &destroy, &launch, false};
  return plugin;
}

}  // namespace mirage::backends::deepseek_v41_ffn

#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/mxfp4_colsplit.hpp"
#include "mxfp4_colsplit_v41.cuh"

#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <string_view>

namespace mirage::backends::deepseek_v41_ffn {
namespace {

namespace mx = mxfp4_colsplit4;
namespace kernels = mxfp4_colsplit4;
constexpr char kPluginId[] = "mirage.deepseek_v41.mxfp4.colsplit4.v1";
constexpr char kTargetSm[] = "sm_121";
constexpr std::size_t kTopK = 6, kHidden = 5120, kExperts = 384, kLayers = 40, kMaxTokens = 16;
// The DSpark drafter's routed domains (deepseek_v41_dspark_plan.py: layer ids
// 40..42, 128 experts, top-3, five block rows), served by the multi-row Window
// from the same kernel id and slot format.
constexpr std::size_t kDrafterTopK = 3, kDrafterExperts = 128, kDrafterFirstLayer = 40, kDrafterLayers = 43;
constexpr std::size_t kTokenWorkspace = mxfp4_colsplit4_workspace_bytes_per_token;
static_assert(kTokenWorkspace >= kernels::token_workspace_bytes + 256 && kTokenWorkspace % 256 == 0);

// Node capacities (buffer rows): the target's 1 / 2 / 16, the drafter's 5, the
// verify span's w; the host-routed launch runs any tokens <= capacity, the
// Window up to kernels::max_rows rows.
constexpr bool supported_capacity(std::size_t capacity) noexcept { return capacity >= 1 && capacity <= kMaxTokens; }
// The domain pairs this Plugin serves: (layer < 40, 384 experts, top-6) and
// (layer 40..42, 128 experts, top-3).
constexpr bool target_domain(const RoutedDomainDescriptorV1& domain) noexcept {
  return domain.layer_id < kLayers && domain.expert_id_start == 0 && domain.expert_count == kExperts &&
         domain.top_k == kTopK;
}
constexpr bool drafter_domain(const RoutedDomainDescriptorV1& domain) noexcept {
  return domain.layer_id >= kDrafterFirstLayer && domain.layer_id < kDrafterLayers && domain.expert_id_start == 0 &&
         domain.expert_count == kDrafterExperts && domain.top_k == kDrafterTopK;
}
bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

// Opt-in GPU split of the device-routed layer (profiling): while
// /dev/shm/mirage-window-trace exists (checked every 256 launches) each Window
// records events at its five phase boundaries and, one step later, adds the
// elapsed times to the instance's sums, reported every 256 steps x 40 layers.
struct WindowTiming final {
  bool on{};
  std::uint64_t checks{}, samples{};
  // Phases (events 0..5 and the sub-phase events 6..11): (none), act_quant +
  // shared GEMVs, routed up GEMVs, fused SwiGLU, (none), activation gather,
  // rebuild+quant, down fold, shared down, output gather, unpack.
  static constexpr std::size_t phases = 11;
  double ms[phases]{};
  bool enabled() {
    if (checks++ % 256 == 0) {
      const bool now = ::access("/dev/shm/mirage-window-trace", F_OK) == 0;
      if (now != on) {
        samples = 0;
        for (auto& value : ms) value = 0.0;
      }
      on = now;
    }
    return on;
  }
};

// M10-3: the same switch splits the multi-row Window (verify spans, the
// drafter's 5 rows) per row count: 11 phases (quant + prepare + images, shared
// GEMVs, union up GEMV, SwiGLU, activation gather, rebuild + quant + images,
// union down GEMV, fold, shared down, output gather, unpack) and the step's
// union size (the device plan's count, copied to pinned memory after the
// step). Sums restart when the switch flips; a line every 1,280 samples of a
// row count (32 spans x 40 layers).
struct RowsTiming final {
  static constexpr std::size_t phases = 11;
  std::uint64_t samples[kernels::max_rows + 1]{};
  double ms[kernels::max_rows + 1][phases]{};
  double blocks[kernels::max_rows + 1]{};
  bool on{};
  void reset() noexcept {
    for (auto& value : samples) value = 0;
    for (auto& row : ms)
      for (auto& value : row) value = 0.0;
    for (auto& value : blocks) value = 0.0;
  }
};

struct Instance final {
  std::size_t capacity{};
  std::uint32_t rank{};
  void* collective{};
  bool (*all_gather_fp32)(void*, const void*, void*, std::size_t, void*) noexcept {};
  bool (*side_gather_fp32)(void*, void* const*, const std::size_t*, std::size_t, void*) noexcept {};
  int* nonfinite{};
  WindowTiming timing{};
  RowsTiming rows_timing{};
  ~Instance() {
    if (nonfinite != nullptr) static_cast<void>(cudaFree(nonfinite));
  }
};

// View v of rank r: the full descriptor's role, dtype and shape convention
// (weights [N, K] with K in elements, scales [N, K / 32]) with N = the rank's rows.
TensorViewDescriptor view(std::size_t v, std::uint32_t r) noexcept {
  static constexpr const char* roles[] = {"w1_weight_fp4", "w1_scale_e8m0", "w2_weight_fp4",
                                          "w2_scale_e8m0", "w3_weight_fp4", "w3_scale_e8m0"};
  const bool scale = mx::view_scale(v);
  const auto rows = static_cast<std::int64_t>(mx::row_count(v / 2, r));
  const auto columns = static_cast<std::int64_t>(scale ? mx::view_k(v) / 32 : mx::view_k(v));
  return {roles[v], mx::view_offset(v, r), mx::view_bytes(v, r),
          scale ? ScalarType::uint8 : ScalarType::nvfp4_packed, 2U, {rows, columns, 0, 0}, {columns, 1, 0, 0}};
}

bool same_view(const TensorViewDescriptor& actual, const TensorViewDescriptor& expected) noexcept {
  return actual.role != nullptr && std::string_view(actual.role) == expected.role &&
         actual.offset == expected.offset && actual.bytes == expected.bytes && actual.dtype == expected.dtype &&
         actual.rank == expected.rank && actual.shape[0] == expected.shape[0] &&
         actual.shape[1] == expected.shape[1] && actual.shape[2] == 0 && actual.shape[3] == 0 &&
         actual.element_strides[0] == expected.element_strides[0] && actual.element_strides[1] == 1 &&
         actual.element_strides[2] == 0 && actual.element_strides[3] == 0;
}

bool validate_package_for(const PackageKernelDescriptor* package, std::uint32_t rank,
                          const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (package == nullptr) return reject(reason, "MXFP4 colsplit4 package is absent");
  if (package->kernel_id == nullptr || std::string_view(package->kernel_id) != mx::kernel_id ||
      package->target_sm == nullptr || std::string_view(package->target_sm) != kTargetSm ||
      package->quantization_id == nullptr || std::string_view(package->quantization_id) != mx::quantization_id)
    return reject(reason, "MXFP4 colsplit4 package identity differs");
  if (package->slot_bytes != mx::slot_bytes || package->block_alignment != mx::alignment ||
      package->workspace_bytes_per_token != kTokenWorkspace || !supported_capacity(package->workspace_max_tokens))
    return reject(reason, "MXFP4 colsplit4 package geometry differs");
  if (package->views == nullptr || package->view_count != 6)
    return reject(reason, "MXFP4 colsplit4 package must expose its six tensors");
  for (std::size_t v = 0; v < 6; ++v)
    if (!same_view(package->views[v], view(v, rank)))
      return reject(reason, "MXFP4 colsplit4 operand descriptor differs");
  return true;
}
bool validate_package(const PackageKernelDescriptor* package, const char** reason) noexcept {
  return validate_package_for(package, 0, reason) || validate_package_for(package, 2, reason);
}

bool matrix(const RuntimeTensorDescriptorV1& t, ScalarType dtype, std::size_t rows, std::size_t columns,
            std::size_t element) noexcept {
  return t.buffer_id != nullptr && t.dtype == dtype && t.rank == 2 &&
         t.shape[0] == static_cast<std::int64_t>(rows) && t.shape[1] == static_cast<std::int64_t>(columns) &&
         t.shape[2] == 0 && t.shape[3] == 0 && t.element_strides[0] == static_cast<std::int64_t>(columns) &&
         t.element_strides[1] == 1 && t.bytes == rows * columns * element;
}
template <class T>
bool operand(const T& t, ScalarType dtype, std::int64_t rows, std::int64_t columns) noexcept {
  return t.dtype == dtype && t.rank == 2 && t.shape[0] == rows && t.shape[1] == columns && t.shape[2] == 0 &&
         t.shape[3] == 0 && t.element_strides[0] == columns && t.element_strides[1] == 1 &&
         t.bytes == static_cast<std::size_t>(rows * columns);
}

// The six shared-Expert operands: the whole tensors (the target node; this
// rank's rows are read at offset 576 r / 1280 r) or this rank's row quarters
// (the drafter package stores the quarters; read at row offset 0). All six
// must be of one kind.
constexpr std::array<std::int64_t, 6> kSharedFullRows{2304, 72, 5120, 160, 2304, 72};
constexpr std::array<std::int64_t, 6> kSharedQuarterRows{576, 18, 1280, 40, 576, 18};
constexpr std::array<std::int64_t, 6> kSharedColumns{5120, 160, 2304, 72, 5120, 160};
bool shared_operands(const ResidentNodeDescriptorV1& node, bool& quarters) noexcept {
  for (const bool quarter : {false, true}) {
    bool all = true;
    for (std::size_t i = 0; i < 6 && all; ++i)
      all = operand(node.resident_operands[i], i % 2 == 0 ? ScalarType::fp8_e4m3 : ScalarType::uint8,
                    quarter ? kSharedQuarterRows[i] : kSharedFullRows[i], kSharedColumns[i]);
    if (all) {
      quarters = quarter;
      return true;
    }
  }
  return false;
}
// This rank's rows of the shared Expert from the node's operand pointers:
// W1 / W3 from row kernels::shared_up_begin(low, rank) (a multiple of 32, so
// the scale rows start at begin / 32), W2 from row 1280 rank; quarter
// operands (low must then be 576) are this rank's rows already.
kernels::SharedWeights shared_quarter(const void* const* operands, bool quarters, std::uint32_t rank,
                                      unsigned low) noexcept {
  const std::size_t up = quarters ? 0 : kernels::shared_up_begin(low, rank), down = quarters ? 0 : 1280U * rank;
  const auto at = [&](std::size_t i, std::size_t offset) {
    return static_cast<const void*>(static_cast<const std::uint8_t*>(operands[i]) + offset);
  };
  return {at(0, up * 5120),     at(1, up / 32 * 160), at(2, down * 2304),
          at(3, down / 32 * 72), at(4, up * 5120),     at(5, up / 32 * 160)};
}

// M13 MIRAGE_V41_COLSPLIT4_SHARED_SPLIT: the shared up split `low` of a multi-row step
// of the target (mxfp4_colsplit_v41.cuh, shared_up_count): ranks 0 / 1 read
// 25 % more routed up bytes than ranks 2 / 3 (the packed 640 / 512 columns),
// so they take fewer of the replicated shared Expert's W1 / W3 rows. Unset:
// the table below (rows 2..8, colsplit4 bench on GB10; rows beyond 8 repeat
// the last entry); "0": the even quarter (576, the pre-M13 split) for every
// row count; else 7 .. max_rows - 1 comma-separated values for rows 2..,
// each a multiple of 32 in [0, 576]; rows past the last value repeat it (D2:
// a 16-row Window keeps the production 7-value table valid). Anything else is
// refused once (stderr) and runs the even quarter. Every rank must run the
// same table: a rank whose staging tag differs fails the step closed (status
// bit 1). Read once. Quarter operands (the drafter) always use 576.
struct SharedSplit {
  std::array<unsigned, kernels::max_rows + 1> low{};
};
constexpr unsigned kSharedSplitMinValues = 7;  // rows 2..8, the measured table
static_assert(kernels::max_rows >= kSharedSplitMinValues + 1, "the shared split table covers rows 2..8");
constexpr SharedSplit shared_split_default() noexcept {
  SharedSplit split{};
  constexpr unsigned measured[] = {576, 576, 256, 128, 0, 0, 0, 0, 0};  // rows 0..8
  for (unsigned rows = 0; rows <= kernels::max_rows; ++rows) split.low[rows] = measured[rows < 8 ? rows : 8];
  return split;
}
constexpr SharedSplit kSharedSplitDefault = shared_split_default();
SharedSplit even_split() noexcept {
  SharedSplit split{};
  for (auto& value : split.low) value = kernels::shared_up_quarter;
  return split;
}
SharedSplit parse_shared_split(const char* text) noexcept {
  if (text == nullptr) return kSharedSplitDefault;
  if (std::string_view(text) == "0") return even_split();
  SharedSplit parsed = even_split();
  const char* at = text;
  bool ok = true;
  unsigned rows = 2;
  for (; rows <= kernels::max_rows && ok; ++rows) {
    char* end = nullptr;
    const unsigned long value = std::strtoul(at, &end, 10);
    ok = end != at && value <= kernels::shared_up_quarter &&
         kernels::shared_split_valid(static_cast<unsigned>(value)) &&
         (*end == '\0' || (*end == ',' && rows < kernels::max_rows));
    if (!ok) break;
    parsed.low[rows] = static_cast<unsigned>(value);
    if (*end == '\0') break;
    at = end + 1;
  }
  // `rows` = the last row given; fewer than 7 values is refused, the rows past it repeat it.
  ok = ok && rows >= kSharedSplitMinValues + 1;
  if (!ok) {
    std::fprintf(stderr,
                 "V4.1 colsplit4: MIRAGE_V41_COLSPLIT4_SHARED_SPLIT=%s refused (want 0 or %u..%u multiples of 32 in "
                 "[0, 576] for rows 2..); the even quarter runs\n",
                 text, kSharedSplitMinValues, kernels::max_rows - 1);
    return even_split();
  }
  for (unsigned r = rows + 1; r <= kernels::max_rows; ++r) parsed.low[r] = parsed.low[rows];
  return parsed;
}
const SharedSplit& shared_split() noexcept {
  static const SharedSplit split = [] {
    const SharedSplit value = parse_shared_split(std::getenv("MIRAGE_V41_COLSPLIT4_SHARED_SPLIT"));
    std::fprintf(stderr, "V4.1 colsplit4 shared up split (rows 2..%u, ranks 0/1 rows):", kernels::max_rows);
    for (unsigned rows = 2; rows <= kernels::max_rows; ++rows)
      std::fprintf(stderr, "%c%u", rows == 2 ? ' ' : ',', value.low[rows]);
    std::fputc('\n', stderr);
    return value;
  }();
  return split;
}

bool validate_node(void* opaque, const ResidentNodeDescriptorV1* node, const RoutedDomainDescriptorV1* domain,
                   const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr) return reject(reason, "MXFP4 colsplit4 instance is absent");
  if (node == nullptr || domain == nullptr || node->kernel_id == nullptr ||
      std::string_view(node->kernel_id) != mx::kernel_id || node->target_sm == nullptr ||
      std::string_view(node->target_sm) != kTargetSm || node->input_count != 3 || node->inputs == nullptr ||
      node->output_count != 2 || node->outputs == nullptr || node->mutable_state_count != 0 ||
      node->resident_operand_count != 6 || node->resident_operands == nullptr || node->workspace_alignment != 256 ||
      !(target_domain(*domain) || drafter_domain(*domain)) || node->inputs[0].rank != 2 ||
      node->inputs[0].shape[0] <= 0)
    return reject(reason, "MXFP4 colsplit4 node/domain differs");
  // The package's workspace_max_tokens bounds the host-routed launch (the
  // pool's workspace); a Window runs up to kernels::max_rows rows from the
  // node's own workspace, so nodes up to that capacity are admitted with any
  // package (the TP4 expert pools declare max_tokens 1).
  const auto capacity = static_cast<std::size_t>(node->inputs[0].shape[0]);
  if (!supported_capacity(capacity) || capacity > std::max<std::size_t>(instance->capacity, kernels::max_rows) ||
      node->workspace_bytes != capacity * kTokenWorkspace)
    return reject(reason, "MXFP4 colsplit4 capacity or workspace differs");
  const std::size_t top_k = domain->top_k;
  if (!matrix(node->inputs[0], ScalarType::bf16, capacity, kHidden, 2) ||
      !matrix(node->inputs[1], ScalarType::int32, capacity, top_k, 4) ||
      !matrix(node->inputs[2], ScalarType::fp32, capacity, top_k, 4) ||
      !matrix(node->outputs[0], ScalarType::fp32, capacity, kHidden, 4) ||
      !matrix(node->outputs[1], ScalarType::bf16, capacity, kHidden, 2))
    return reject(reason, "MXFP4 colsplit4 node ports differ");
  bool quarters = false;
  if (!shared_operands(*node, quarters)) return reject(reason, "MXFP4 colsplit4 shared operand differs");
  return true;
}

void* create(const void* activation, const PackageKernelDescriptor* package, const char** reason) noexcept {
  const auto* input = static_cast<const ActivationInput*>(activation);
  if (input == nullptr || input->tensor_parallel_world != 4 || input->tensor_parallel_rank >= 4 ||
      input->all_gather_fp32 == nullptr) {
    static_cast<void>(reject(reason, "MXFP4 colsplit4 requires tensor_parallel_world=4 with all_gather_fp32"));
    return nullptr;
  }
  if (!validate_package_for(package, input->tensor_parallel_rank, reason)) return nullptr;
  auto* instance = new (std::nothrow) Instance{};
  if (instance == nullptr) {
    static_cast<void>(reject(reason, "MXFP4 colsplit4 allocation failed"));
    return nullptr;
  }
  instance->capacity = package->workspace_max_tokens;
  instance->rank = input->tensor_parallel_rank;
  instance->collective = input->tensor_parallel_opaque;
  instance->all_gather_fp32 = input->all_gather_fp32;
  instance->side_gather_fp32 = input->side_gather_fp32;
  return instance;
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

// The in-place gathers of `n` buffers (one group through side_gather).
bool gather(Instance& instance, void* const* buffers, const std::size_t* words, std::size_t n, void* stream) noexcept {
  if (instance.side_gather_fp32 != nullptr && n > 1)
    return instance.side_gather_fp32(instance.collective, buffers, words, n, stream);
  for (std::size_t i = 0; i < n; ++i) {
    auto* buffer = static_cast<float*>(buffers[i]);
    if (!instance.all_gather_fp32(instance.collective, buffer + instance.rank * words[i], buffer, words[i], stream))
      return false;
  }
  return true;
}

std::int32_t launch(void* opaque, const RoutedExpertLaunchV1* request) noexcept;

}  // namespace

KernelStatusV1 launch_mxfp4_colsplit4(void* opaque, const RoutedColsplitLaunch& request) noexcept {
  constexpr auto invalid = KernelStatusV1::invalid_launch;
  constexpr auto failure = KernelStatusV1::launch_failure;
  auto* instance = static_cast<Instance*>(opaque);
  const auto* domain = request.domain;
  const auto* shared = request.shared;
  // The host-routed entries serve the target's domains only (top-6 over 384,
  // whole shared tensors); the drafter's go through the multi-row Window.
  if (instance == nullptr || request.descriptor == nullptr || domain == nullptr || request.routes == nullptr ||
      request.ordinals == nullptr || request.hidden == nullptr || request.route_weights == nullptr ||
      request.partial == nullptr || request.workspace == nullptr || request.stream == nullptr ||
      !target_domain(*domain) || request.descriptor->resident_operands == nullptr ||
      request.descriptor->resident_operand_count != 6 ||
      !operand(request.descriptor->resident_operands[0], ScalarType::fp8_e4m3, kSharedFullRows[0], kSharedColumns[0]) ||
      request.tokens == 0 || request.tokens > kMaxTokens || request.tokens > instance->capacity ||
      request.route_count != request.tokens * kTopK || request.workspace_bytes != request.descriptor->workspace_bytes ||
      request.workspace_bytes < request.tokens * kTokenWorkspace ||
      reinterpret_cast<std::uintptr_t>(request.workspace) % 256 != 0 ||
      !validate_node(opaque, request.descriptor, domain, nullptr))
    return invalid;
  if (shared != nullptr && (shared->w1 == nullptr || shared->w1_scale == nullptr || shared->w2 == nullptr ||
                            shared->w2_scale == nullptr || shared->w3 == nullptr || shared->w3_scale == nullptr ||
                            shared->output == nullptr))
    return invalid;
  // Each ordinal of the [tokens, 6] route matrix exactly once, validated
  // before anything is enqueued (or gathered).
  std::array<std::size_t, kTopK * kMaxTokens> route_of{};
  std::array<bool, kTopK * kMaxTokens> seen{};
  for (std::size_t i = 0; i < request.route_count; ++i) {
    const auto& binding = request.routes[i];
    const auto ordinal = request.ordinals[i];
    if (binding.layer_id != domain->layer_id || binding.expert_id >= kExperts || binding.expected_generation == 0 ||
        binding.device_block == nullptr || binding.block_bytes != mx::slot_bytes ||
        binding.page_index == std::numeric_limits<std::size_t>::max() ||
        reinterpret_cast<std::uintptr_t>(binding.device_block) % mx::alignment != 0 ||
        ordinal >= request.route_count || seen[ordinal])
      return invalid;
    seen[ordinal] = true;
    route_of[ordinal] = i;
  }
  for (std::size_t token = 0; token < request.tokens; ++token)
    for (std::size_t a = 0; a < kTopK; ++a)
      for (std::size_t b = 0; b < a; ++b)
        if (request.routes[route_of[token * kTopK + a]].expert_id ==
            request.routes[route_of[token * kTopK + b]].expert_id)
          return invalid;
  if (instance->nonfinite == nullptr &&
      (cudaMalloc(&instance->nonfinite, sizeof(int)) != cudaSuccess ||
       cudaMemset(instance->nonfinite, 0, sizeof(int)) != cudaSuccess))
    return failure;
  const auto stream = static_cast<cudaStream_t>(request.stream);
  const kernels::SharedWeights weights =
      shared != nullptr
          ? kernels::SharedWeights{shared->w1, shared->w1_scale, shared->w2, shared->w2_scale, shared->w3, shared->w3_scale}
          : kernels::SharedWeights{};
  const kernels::SharedWeights* fused = shared != nullptr ? &weights : nullptr;
  std::array<kernels::Token, kMaxTokens> tokens{};
  std::array<void*, kMaxTokens> buffers{};
  std::array<std::size_t, kMaxTokens> words{};
  auto* workspace = static_cast<std::uint8_t*>(request.workspace);
  for (std::size_t t = 0; t < request.tokens; ++t) {
    std::array<std::size_t, kTopK> order{};
    for (std::size_t slot = 0; slot < kTopK; ++slot) order[slot] = route_of[t * kTopK + slot];
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const auto& left = request.routes[a];
      const auto& right = request.routes[b];
      return left.expert_id != right.expert_id ? left.expert_id < right.expert_id
                                               : request.ordinals[a] < request.ordinals[b];
    });
    auto& token = tokens[t];
    token.count = kTopK;
    token.rank = instance->rank;
    std::array<unsigned, kTopK> sorted{};
    for (std::size_t i = 0; i < kTopK; ++i) {
      token.blocks[i] = request.routes[order[i]].device_block;
      token.ordinals[i] = static_cast<unsigned>(request.ordinals[order[i]] % kTopK);
      sorted[i] = request.routes[order[i]].expert_id;
    }
    colsplit_n::route_group_ends(sorted.data(), kTopK, 4, token.group_end);
    void* slice = workspace + t * kTokenWorkspace;
    if (kernels::up(static_cast<const __nv_bfloat16*>(request.hidden) + t * kHidden,
                    static_cast<const float*>(request.route_weights) + t * kTopK, token, fused, slice,
                    stream) != cudaSuccess)
      return failure;
    buffers[t] = kernels::staging(slice);
    words[t] = kernels::staging_words(fused != nullptr);
  }
  if (!gather(*instance, buffers.data(), words.data(), request.tokens, request.stream)) return failure;
  for (std::size_t t = 0; t < request.tokens; ++t) {
    void* slice = workspace + t * kTokenWorkspace;
    float* row = static_cast<float*>(request.partial) + t * kHidden;
    float* target = fused != nullptr ? kernels::pack(slice) + instance->rank * kernels::output_words(true)
                                     : row + instance->rank * mx::down_rows;
    if (kernels::down(tokens[t], fused, slice, target, instance->nonfinite, stream) != cudaSuccess) return failure;
    buffers[t] = fused != nullptr ? static_cast<void*>(kernels::pack(slice)) : static_cast<void*>(row);
    words[t] = kernels::output_words(fused != nullptr);
  }
  if (!gather(*instance, buffers.data(), words.data(), request.tokens, request.stream)) return failure;
  if (fused != nullptr)
    for (std::size_t t = 0; t < request.tokens; ++t)
      if (kernels::unpack(kernels::pack(workspace + t * kTokenWorkspace), static_cast<float*>(request.partial) + t * kHidden,
                          static_cast<__nv_bfloat16*>(shared->output) + t * kHidden, stream) != cudaSuccess)
        return failure;
  return KernelStatusV1::success;
}

namespace {
// The generic routed entry: routes in [tokens, 6] ordinal order, the shared
// Expert from the node's resident operands into outputs[1].
std::int32_t launch(void* opaque, const RoutedExpertLaunchV1* request) noexcept {
  if (request == nullptr || request->inputs == nullptr || request->outputs == nullptr ||
      request->resident_operands == nullptr || request->tokens == 0 || request->tokens > kMaxTokens ||
      request->route_count != request->tokens * kTopK)
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  std::array<std::uint32_t, kTopK * kMaxTokens> ordinals{};
  for (std::size_t i = 0; i < request->route_count; ++i) ordinals[i] = static_cast<std::uint32_t>(i);
  const RoutedColsplitShared shared{request->resident_operands[0], request->resident_operands[1],
                                    request->resident_operands[2], request->resident_operands[3],
                                    request->resident_operands[4], request->resident_operands[5],
                                    request->outputs[1]};
  RoutedColsplitLaunch split{request->descriptor, request->domain, request->routes, ordinals.data(),
                             request->route_count, request->tokens, request->inputs[0], request->inputs[2],
                             request->outputs[0], request->workspace, request->workspace_bytes, request->stream};
  split.shared = &shared;
  return static_cast<std::int32_t>(launch_mxfp4_colsplit4(opaque, split));
}
}  // namespace

namespace {
// ---- Prepared Window: device-routed decode of one domain --------------------------
// Activation-only preparation (PackageRuntime::prepare_resident_window): the
// domain's 384 bindings, pinned by the Runtime's Lease, become a device table
// of this rank's blocks in expert id order; a launch then runs the token with
// the route resolved on the device (mxfp4_colsplit_v41.cuh, device-routed
// decode), the same kernels' arithmetic in the same order, no host route read.
// MIRAGE_V41_WINDOW_GRAPH: how a Window's launch sequence (12 kernels, 2
// all-gathers) is enqueued. Unset or "0" (the default): direct launches.
// "kernels": the three kernel runs (prepare+up, down, unpack) are captured
// once each into CUDA graphs and replayed, the two gathers stay direct NCCL
// enqueues (exp10: no measurable change); "all": one graph including the
// gathers (exp9: NCCL inside a replayed graph ran at half speed here).
enum class WindowGraphs { off, kernels, all };
WindowGraphs window_graphs() noexcept {
  static const WindowGraphs mode = [] {
    const char* value = std::getenv("MIRAGE_V41_WINDOW_GRAPH");
    if (value == nullptr) return WindowGraphs::off;
    if (std::string_view(value) == "kernels") return WindowGraphs::kernels;
    if (std::string_view(value) == "all" || std::string_view(value) == "1") return WindowGraphs::all;
    return WindowGraphs::off;
  }();
  return mode;
}

struct Window final {
  Instance* instance{};
  std::uint32_t layer{};
  std::uint32_t experts{}, top_k{};  // the domain: (384, 6) below layer 40, (128, 3) at 40..42
  bool quarters{};                   // the node's shared operands are this rank's row quarters
  const void** table{};              // device [experts]
  cudaEvent_t events[12]{};  // WindowTiming boundaries: 0..5 the runs, 6..11 inside up/down (first use)
  bool pending{};            // events of the previous launch not yet read
  // The captured launch: valid for exactly these argument pointers and stream
  // (one session slot, one stream in serving; a change re-captures).
  struct GraphKey final {
    const void* inputs[3]{};
    void* outputs[2]{};
    const void* operands[6]{};
    void* workspace{};
    void* status{};
    cudaStream_t stream{};
    bool operator==(const GraphKey& other) const noexcept {
      return std::memcmp(this, &other, sizeof(GraphKey)) == 0;
    }
  };
  cudaGraphExec_t graph{};      // "all": the whole sequence
  cudaGraphExec_t runs[3]{};    // "kernels": prepare+up, down, unpack
  GraphKey key{};
  bool graph_refused{};  // a capture failed once: direct launches from then on
  // Multi-row split (RowsTiming): 12 boundaries + the union copy's, the union count (pinned) and
  // the row count of the launch whose events are not yet read (0: none).
  cudaEvent_t rows_events[13]{};
  unsigned* rows_union{};
  unsigned rows_pending{};
  ~Window() {
    if (rows_union != nullptr) static_cast<void>(cudaFreeHost(rows_union));
    for (auto event : rows_events)
      if (event != nullptr) static_cast<void>(cudaEventDestroy(event));
    if (graph != nullptr) static_cast<void>(cudaGraphExecDestroy(graph));
    for (auto run : runs)
      if (run != nullptr) static_cast<void>(cudaGraphExecDestroy(run));
    if (table != nullptr) static_cast<void>(cudaFree(table));
    for (auto event : events)
      if (event != nullptr) static_cast<void>(cudaEventDestroy(event));
  }
  // Multi-row split: the previous launch's phases (if its last event passed),
  // then this launch's first event. False: profiling resources unavailable
  // (the launch then runs untraced).
  bool rows_begin(cudaStream_t stream) noexcept {
    if (rows_events[0] == nullptr) {
      for (auto& event : rows_events)
        if (cudaEventCreateWithFlags(&event, cudaEventDefault) != cudaSuccess) return false;
      if (cudaMallocHost(&rows_union, sizeof(unsigned)) != cudaSuccess) {
        rows_union = nullptr;
        return false;
      }
    }
    auto& timing = instance->rows_timing;
    if (rows_pending != 0 && cudaEventQuery(rows_events[12]) == cudaSuccess) {
      const unsigned w = rows_pending;
      for (std::size_t phase = 0; phase < RowsTiming::phases; ++phase) {
        float elapsed{};
        if (cudaEventElapsedTime(&elapsed, rows_events[phase], rows_events[phase + 1]) == cudaSuccess)
          timing.ms[w][phase] += elapsed;
      }
      timing.blocks[w] += static_cast<double>(*rows_union);
      if (++timing.samples[w] % 1280 == 0) {
        const auto n = static_cast<double>(timing.samples[w]);
        const double* m = timing.ms[w];
        double total = 0.0;
        for (std::size_t phase = 0; phase < RowsTiming::phases; ++phase) total += m[phase];
        const unsigned low = quarters ? kernels::shared_up_quarter : shared_split().low[w];
        std::fprintf(stderr,
                     "[v41-window-rows-trace] rank=%u rows=%u k=%u low=%u launches=%llu union=%.2f total=%.4f "
                     "quant_prep_images=%.4f shared_gemvs=%.4f up_gemv=%.4f swiglu=%.4f gather1=%.4f "
                     "rebuild_quant_images=%.4f down_gemv=%.4f fold=%.4f shared_down=%.4f gather2=%.4f "
                     "unpack=%.4f (ms per layer, cumulative mean)\n",
                     instance->rank, w, top_k, low, static_cast<unsigned long long>(timing.samples[w]),
                     timing.blocks[w] / n, total / n, m[0] / n, m[1] / n, m[2] / n, m[3] / n, m[4] / n, m[5] / n,
                     m[6] / n, m[7] / n, m[8] / n, m[9] / n, m[10] / n);
      }
    }
    rows_pending = 0;
    return cudaEventRecord(rows_events[0], stream) == cudaSuccess;
  }
  // After the step's last kernel: the end event, then the union count (outside the timed range).
  bool rows_end(unsigned rows, const void* workspace, cudaStream_t stream) noexcept {
    if (cudaEventRecord(rows_events[11], stream) != cudaSuccess ||
        cudaMemcpyAsync(rows_union, kernels::rows_union_count(workspace), sizeof(unsigned), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaEventRecord(rows_events[12], stream) != cudaSuccess)
      return false;
    rows_pending = rows;
    return true;
  }
  // The previous launch's split, then this launch's event k on `stream`.
  bool mark(std::size_t k, cudaStream_t stream) noexcept {
    if (k == 0) {
      if (events[0] == nullptr)
        for (auto& event : events)
          if (cudaEventCreateWithFlags(&event, cudaEventDefault) != cudaSuccess) return false;
      if (pending && cudaEventQuery(events[5]) == cudaSuccess) {
        auto& timing = instance->timing;
        // Stream order of the recorded events: 0, 6, 7, 8, 9, 1, 2, 10, 11, 3, 4, 5.
        constexpr std::size_t order[12]{0, 6, 7, 8, 9, 1, 2, 10, 11, 3, 4, 5};
        for (std::size_t phase = 0; phase < WindowTiming::phases; ++phase) {
          float elapsed{};
          if (cudaEventElapsedTime(&elapsed, events[order[phase]], events[order[phase + 1]]) == cudaSuccess)
            timing.ms[phase] += elapsed;
        }
        if (++timing.samples % (256 * kLayers) == 0) {
          const auto n = static_cast<double>(timing.samples);
          std::fprintf(stderr,
                       "[v41-window-trace] launches=%llu pre=%.4f quant_shared_gemvs=%.4f up_gemv=%.4f "
                       "swiglu_fused=%.4f post=%.4f gather1=%.4f rebuild_quant=%.4f down_fold=%.4f "
                       "shared_down=%.4f gather2=%.4f unpack=%.4f (ms per layer, cumulative mean)\n",
                       static_cast<unsigned long long>(timing.samples), timing.ms[0] / n, timing.ms[1] / n,
                       timing.ms[2] / n, timing.ms[3] / n, timing.ms[4] / n, timing.ms[5] / n, timing.ms[6] / n,
                       timing.ms[7] / n, timing.ms[8] / n, timing.ms[9] / n, timing.ms[10] / n);
        }
      }
      pending = false;
    }
    if (cudaEventRecord(events[k], stream) != cudaSuccess) return false;
    if (k == 5) pending = true;
    return true;
  }
};
constexpr std::size_t kWindowTableBytes = kExperts * sizeof(void*);
constexpr std::size_t kWindowBound = sizeof(Window) + kWindowTableBytes + 4096;

std::size_t window_allocation_bound(void* opaque, const ResidentNodeDescriptorV1* node,
                                    const RoutedDomainDescriptorV1* domain) noexcept {
  if (opaque == nullptr || node == nullptr || domain == nullptr) return 0;
  return kWindowBound;
}

void* window_create(void* opaque, const ResidentRoutedWindowV1* request, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || request == nullptr || request->node == nullptr || request->domain == nullptr ||
      request->bindings == nullptr) {
    static_cast<void>(reject(reason, "MXFP4 colsplit4 Window request is absent"));
    return nullptr;
  }
  if (!validate_node(opaque, request->node, request->domain, reason)) return nullptr;
  const std::size_t experts = request->domain->expert_count;
  if (request->binding_count != experts || request->allocation_limit_bytes < kWindowBound) {
    static_cast<void>(reject(reason, "MXFP4 colsplit4 Window needs the whole domain within its bound"));
    return nullptr;
  }
  std::array<const void*, kExperts> table{};
  for (std::size_t expert = 0; expert < experts; ++expert) {
    const auto& binding = request->bindings[expert];
    if (binding.layer_id != request->domain->layer_id || binding.expert_id != expert ||
        binding.expected_generation == 0 || binding.device_block == nullptr || binding.block_bytes != mx::slot_bytes ||
        binding.page_index == std::numeric_limits<std::size_t>::max() ||
        reinterpret_cast<std::uintptr_t>(binding.device_block) % mx::alignment != 0) {
      static_cast<void>(reject(reason, "MXFP4 colsplit4 Window binding differs"));
      return nullptr;
    }
    table[expert] = binding.device_block;
  }
  auto* window = new (std::nothrow) Window{};
  if (window == nullptr) {
    static_cast<void>(reject(reason, "MXFP4 colsplit4 Window allocation failed"));
    return nullptr;
  }
  window->instance = instance;
  window->layer = request->domain->layer_id;
  window->experts = static_cast<std::uint32_t>(experts);
  window->top_k = request->domain->top_k;
  static_cast<void>(shared_operands(*request->node, window->quarters));
  const std::size_t table_bytes = experts * sizeof(void*);
  if (cudaMalloc(&window->table, table_bytes) != cudaSuccess ||
      cudaMemcpy(window->table, table.data(), table_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
    delete window;
    static_cast<void>(reject(reason, "MXFP4 colsplit4 Window table upload failed"));
    return nullptr;
  }
  return window;
}

void window_destroy(void* opaque) noexcept { delete static_cast<Window*>(opaque); }

// The Window's stream work for one token: up (route resolved in-kernel),
// activation gather, down, output gather, unpack; the shared Expert fused as
// in launch().
// Invalid routes and nonfinite sums reach the caller's status word, never the
// host here. Capture-safe (no host synchronization) unless `traced`.
// The three kernel runs of the sequence (no collectives, capture-safe).
bool window_run(std::size_t run, Window& window, Instance& instance, const ResidentLaunchV1& launch,
                unsigned* status, cudaStream_t stream, bool traced = false) noexcept {
  const kernels::SharedWeights weights{launch.resident_operands[0], launch.resident_operands[1],
                                       launch.resident_operands[2], launch.resident_operands[3],
                                       launch.resident_operands[4], launch.resident_operands[5]};
  void* workspace = launch.workspace;
  const kernels::RoutedIds route{static_cast<const std::int32_t*>(launch.inputs[1]), window.table, status};
  switch (run) {
    case 0:
      return (!traced || window.mark(6, stream)) &&
             kernels::up_routed(static_cast<const __nv_bfloat16*>(launch.inputs[0]),
                                static_cast<const float*>(launch.inputs[2]), instance.rank, &weights, workspace,
                                route, stream, traced ? window.events + 7 : nullptr) == cudaSuccess;
    case 1:
      return kernels::down_routed(instance.rank, &weights, workspace,
                                  kernels::pack(workspace) + instance.rank * kernels::output_words(true), route,
                                  stream, traced ? window.events + 10 : nullptr) == cudaSuccess;
    default:
      return kernels::unpack(kernels::pack(workspace), static_cast<float*>(launch.outputs[0]),
                             static_cast<__nv_bfloat16*>(launch.outputs[1]), stream) == cudaSuccess;
  }
}
bool window_gather(std::size_t which, Instance& instance, const ResidentLaunchV1& launch) noexcept {
  void* workspace = launch.workspace;
  std::array<void*, 1> buffers{which == 0 ? static_cast<void*>(kernels::staging(workspace))
                                          : static_cast<void*>(kernels::pack(workspace))};
  std::array<std::size_t, 1> words{which == 0 ? kernels::staging_words(true) : kernels::output_words(true)};
  return gather(instance, buffers.data(), words.data(), 1, launch.stream);
}
// A kernel run through its captured graph (captured on first use).
bool window_run_graph(std::size_t run, Window& window, Instance& instance, const ResidentLaunchV1& launch,
                      unsigned* status, cudaStream_t stream) noexcept {
  if (window.runs[run] == nullptr) {
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
    const bool enqueued = window_run(run, window, instance, launch, status, stream);
    cudaGraph_t captured{};
    const auto ended = cudaStreamEndCapture(stream, &captured);
    const bool ok = enqueued && ended == cudaSuccess && cudaGraphInstantiate(&window.runs[run], captured, 0) == cudaSuccess;
    if (captured != nullptr) static_cast<void>(cudaGraphDestroy(captured));
    if (!ok) {
      if (window.runs[run] != nullptr) static_cast<void>(cudaGraphExecDestroy(window.runs[run]));
      window.runs[run] = nullptr;
      static_cast<void>(cudaGetLastError());
      return false;
    }
  }
  return cudaGraphLaunch(window.runs[run], stream) == cudaSuccess;
}

std::int32_t window_enqueue(Window& window, Instance& instance, const ResidentLaunchV1& launch, unsigned* status,
                            cudaStream_t stream, bool traced) noexcept {
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const auto mark = [&](std::size_t k) { return !traced || window.mark(k, stream); };
  if (!mark(0)) return failure;
  if (!window_run(0, window, instance, launch, status, stream, traced)) return failure;
  if (!mark(1)) return failure;
  if (!window_gather(0, instance, launch)) return failure;
  if (!mark(2)) return failure;
  if (!window_run(1, window, instance, launch, status, stream, traced)) return failure;
  if (!mark(3)) return failure;
  if (!window_gather(1, instance, launch)) return failure;
  if (!mark(4)) return failure;
  if (!window_run(2, window, instance, launch, status, stream)) return failure;
  if (!mark(5)) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}
// "kernels": the three runs as graphs, the gathers direct. A refused capture
// (nothing enqueued) completes the run directly and disables graphs.
std::int32_t window_enqueue_kernel_graphs(Window& window, Instance& instance, const ResidentLaunchV1& launch,
                                          unsigned* status, cudaStream_t stream) noexcept {
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  for (std::size_t run = 0; run < 3; ++run) {
    if (!window.graph_refused && !window_run_graph(run, window, instance, launch, status, stream)) {
      window.graph_refused = true;
      std::fprintf(stderr, "V4.1 rank %u layer %u: Window kernel-graph capture refused; direct launches\n",
                   instance.rank, window.layer);
    }
    if (window.graph_refused && !window_run(run, window, instance, launch, status, stream)) return failure;
    if (run < 2 && !window_gather(run, instance, launch)) return failure;
  }
  return static_cast<std::int32_t>(KernelStatusV1::success);
}

// ---- Multi-row Window (mxfp4_colsplit_v41.cuh, up_rows / down_rows) ---------------
// w rows of one step through the layer's Window: up (route + union resolved
// on the device), activation gather, down, output gather, unpack; the shared
// Expert fused from the node's operands (whole tensors or this rank's
// quarters). Direct launches (no graphs, no trace); status bits as the
// one-token path. Rows 0..w-1 of inputs[0..2] and outputs[0..1].
std::int32_t window_enqueue_rows(Window& window, Instance& instance, const ResidentLaunchV1& launch, unsigned rows,
                                 unsigned* status, cudaStream_t stream) noexcept {
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  const unsigned low =
      window.quarters || rows > kernels::max_rows ? kernels::shared_up_quarter : shared_split().low[rows];
  const kernels::SharedWeights quarter = shared_quarter(launch.resident_operands, window.quarters, instance.rank, low);
  const kernels::RowsRoute route{static_cast<const std::int32_t*>(launch.inputs[1]), window.table, status,
                                 window.experts, window.top_k};
  void* workspace = launch.workspace;
  const unsigned k = window.top_k;
  // Profiling (/dev/shm/mirage-window-trace, RowsTiming): events only, no host wait.
  const bool switched = instance.timing.enabled();
  if (switched != instance.rows_timing.on) {
    instance.rows_timing.reset();
    instance.rows_timing.on = switched;
  }
  const bool traced = switched && window.rows_begin(stream);
  cudaEvent_t* const events = traced ? window.rows_events : nullptr;
  const auto mark = [&](std::size_t at) { return !traced || cudaEventRecord(events[at], stream) == cudaSuccess; };
  if (kernels::rows_up(static_cast<const __nv_bfloat16*>(launch.inputs[0]), static_cast<const float*>(launch.inputs[2]),
                       instance.rank, rows, quarter, low, workspace, route, stream, traced ? events + 1 : nullptr) !=
      cudaSuccess)
    return failure;
  std::array<void*, 1> buffers{kernels::rows_staging(workspace, rows, k)};
  std::array<std::size_t, 1> words{kernels::rows_staging_words(rows, k, low)};
  if (!gather(instance, buffers.data(), words.data(), 1, launch.stream) || !mark(5)) return failure;
  if (kernels::rows_down(instance.rank, rows, quarter, low, workspace, route, stream, traced ? events + 6 : nullptr) !=
      cudaSuccess)
    return failure;
  buffers[0] = kernels::rows_pack(workspace, rows, k);
  words[0] = kernels::rows_output_words(rows);
  if (!gather(instance, buffers.data(), words.data(), 1, launch.stream) || !mark(10)) return failure;
  if (kernels::rows_unpack(kernels::rows_pack(workspace, rows, k), rows, static_cast<float*>(launch.outputs[0]),
                           static_cast<__nv_bfloat16*>(launch.outputs[1]), stream) != cudaSuccess)
    return failure;
  if (traced && !window.rows_end(rows, workspace, stream)) return failure;
  return static_cast<std::int32_t>(KernelStatusV1::success);
}

// A step through the Window. Rows: below layer 40 (the target) launch.tokens
// = the rows (1 <= tokens <= capacity <= kernels::max_rows for tokens > 1);
// at layers 40..42 (the drafter) the rows are the node's capacity (its five
// block rows) and launch.tokens carries E, the drafter's valid window rows
// (1..128), which is not a row count here (deepseek_v41_dspark_plan.py,
// REUSED_KERNEL_NEEDS). One target token runs the production path (the
// captured graph when the arguments match, else the direct enqueue); every
// other shape runs the multi-row path.
std::int32_t window_launch(void* opaque, const ResidentRoutedLaunchV1* request) noexcept {
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* window = static_cast<Window*>(opaque);
  if (window == nullptr || window->instance == nullptr || request == nullptr || request->arguments == nullptr ||
      request->device_status == nullptr)
    return invalid;
  const auto& launch = *request->arguments;
  if (launch.descriptor == nullptr || launch.inputs == nullptr || launch.outputs == nullptr ||
      launch.resident_operands == nullptr || launch.workspace == nullptr || launch.stream == nullptr ||
      launch.tokens == 0 || launch.device_position != nullptr || launch.descriptor->inputs == nullptr ||
      launch.descriptor->input_count != 3 || launch.descriptor->inputs[0].shape[0] <= 0 ||
      reinterpret_cast<std::uintptr_t>(launch.workspace) % 256 != 0 ||
      reinterpret_cast<std::uintptr_t>(request->device_status) % alignof(std::uint32_t) != 0)
    return invalid;
  Instance& instance = *window->instance;
  const RoutedDomainDescriptorV1 domain{window->layer, 0, window->experts, window->top_k};
  if (!validate_node(&instance, launch.descriptor, &domain, nullptr)) return invalid;
  for (std::size_t i = 0; i < 6; ++i)
    if (launch.resident_operands[i] == nullptr) return invalid;
  if (launch.inputs[0] == nullptr || launch.inputs[1] == nullptr || launch.inputs[2] == nullptr ||
      launch.outputs[0] == nullptr || launch.outputs[1] == nullptr)
    return invalid;
  const auto capacity = static_cast<std::size_t>(launch.descriptor->inputs[0].shape[0]);
  const bool drafter = window->layer >= kDrafterFirstLayer;
  const std::size_t rows = drafter ? capacity : launch.tokens;
  if ((drafter ? launch.tokens > 128 : launch.tokens > capacity) || rows > kernels::max_rows) return invalid;
  const auto stream = static_cast<cudaStream_t>(launch.stream);
  auto* status = static_cast<unsigned*>(request->device_status);
  if (drafter || rows != 1) {
    bool quarters = false;  // the launch's node decides the operand kind (validated above), not the create-time node
    if (launch.descriptor->workspace_bytes < kernels::rows_workspace_bytes(static_cast<unsigned>(rows), window->top_k) ||
        kernels::rows_workspace_bytes(static_cast<unsigned>(rows), window->top_k) == 0 ||
        !shared_operands(*launch.descriptor, quarters))
      return invalid;
    window->quarters = quarters;
    return window_enqueue_rows(*window, instance, launch, static_cast<unsigned>(rows), status, stream);
  }
  if (launch.descriptor->workspace_bytes < kTokenWorkspace) return invalid;
  const bool traced = instance.timing.enabled();
  const auto mode = traced ? WindowGraphs::off : window_graphs();
  if (mode != WindowGraphs::off) {
    Window::GraphKey key{};
    for (std::size_t i = 0; i < 3; ++i) key.inputs[i] = launch.inputs[i];
    for (std::size_t i = 0; i < 2; ++i) key.outputs[i] = launch.outputs[i];
    for (std::size_t i = 0; i < 6; ++i) key.operands[i] = launch.resident_operands[i];
    key.workspace = launch.workspace;
    key.status = request->device_status;
    key.stream = stream;
    if (!(key == window->key)) {  // other arguments: the captured runs no longer apply
      for (auto& run : window->runs) {
        if (run != nullptr) static_cast<void>(cudaGraphExecDestroy(run));
        run = nullptr;
      }
      if (window->graph != nullptr) {
        static_cast<void>(cudaGraphExecDestroy(window->graph));
        window->graph = nullptr;
      }
      window->key = key;
    }
    if (mode == WindowGraphs::kernels) return window_enqueue_kernel_graphs(*window, instance, launch, status, stream);
  }
  if (mode == WindowGraphs::all && !window->graph_refused) {
    if (window->graph != nullptr)  // captured for exactly these arguments (see the key above)
      return cudaGraphLaunch(window->graph, stream) == cudaSuccess ? static_cast<std::int32_t>(KernelStatusV1::success)
                                                                   : failure;
    // Capture (nothing runs), instantiate, then launch the graph for this step.
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
      const auto enqueued = window_enqueue(*window, instance, launch, status, stream, false);
      cudaGraph_t captured{};
      const auto ended = cudaStreamEndCapture(stream, &captured);
      if (enqueued == static_cast<std::int32_t>(KernelStatusV1::success) && ended == cudaSuccess &&
          cudaGraphInstantiate(&window->graph, captured, 0) == cudaSuccess) {
        static_cast<void>(cudaGraphDestroy(captured));
        return cudaGraphLaunch(window->graph, stream) == cudaSuccess ? static_cast<std::int32_t>(KernelStatusV1::success)
                                                                     : failure;
      }
      if (captured != nullptr) static_cast<void>(cudaGraphDestroy(captured));
      if (window->graph != nullptr) {
        static_cast<void>(cudaGraphExecDestroy(window->graph));
        window->graph = nullptr;
      }
    }
    static_cast<void>(cudaGetLastError());  // a refused capture enqueued nothing
    window->graph_refused = true;
    std::fprintf(stderr, "V4.1 rank %u layer %u: Window graph capture refused; direct launches\n", instance.rank,
                 window->layer);
  }
  return window_enqueue(*window, instance, launch, status, stream, traced);
}
}  // namespace

bool mxfp4_colsplit4_nonfinite(void* opaque) noexcept {
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || instance->nonfinite == nullptr) return false;
  int value = 0;
  if (cudaMemcpy(&value, instance->nonfinite, sizeof(value), cudaMemcpyDeviceToHost) != cudaSuccess) return true;
  if (value != 0 && cudaMemset(instance->nonfinite, 0, sizeof(int)) != cudaSuccess) return true;
  return value != 0;
}

PackageKernelDescriptor mxfp4_colsplit4_package_descriptor(std::uint32_t rank,
                                                           std::size_t workspace_max_tokens) noexcept {
  static const std::array<std::array<TensorViewDescriptor, 6>, 2> views = [] {
    std::array<std::array<TensorViewDescriptor, 6>, 2> result{};
    for (std::size_t v = 0; v < 6; ++v) {
      result[0][v] = view(v, 0);
      result[1][v] = view(v, 2);
    }
    return result;
  }();
  const auto& table = views[rank >= 2 ? 1 : 0];
  return {mx::kernel_id, kTargetSm, mx::quantization_id, mx::slot_bytes, kTokenWorkspace,
          table.data(), table.size(), mx::alignment, workspace_max_tokens};
}

const RoutedExpertKernelPluginV1& mxfp4_colsplit4_routed_plugin() noexcept {
  static constexpr const char* ids[]{mx::kernel_id};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, kPluginId, ids, 1, &validate_package, &create, &destroy, &validate_node, &launch,
      {&window_allocation_bound, &window_create, &window_destroy, &window_launch, false}};
  return plugin;
}

}  // namespace mirage::backends::deepseek_v41_ffn

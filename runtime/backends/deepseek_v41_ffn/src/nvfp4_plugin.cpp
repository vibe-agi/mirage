#include "mirage/backends/deepseek_v41_ffn/nvfp4_plugin.hpp"
#include "mirage/backends/deepseek_v41_ffn/nvfp4_colsplit.hpp"
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
#include "nvfp4_projection.cuh"
#include "mirage/backends/deepseek_v41_ffn/decode_twins_v41.h"
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#endif

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <limits>
#include <new>
#include <string_view>

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
// cuda/fp8_gemv_m1.cu: the bit-exact M=1 twin of the admitted FP8 GEMM cubins.
extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void* a, const void* b, void* c,
                                                       const void* scales_a, const void* scales_b,
                                                       int n, int k, cudaStream_t stream);
#endif

namespace mirage::backends::deepseek_v41_ffn {
namespace {

constexpr char kPluginId[] = "mirage.deepseek_v41.nvfp4.routed.v1";
// Distinct from kPluginId: the kernel registry admits each plugin id once.
constexpr char kColsplitPluginId[] = "mirage.deepseek_v41.nvfp4.colsplit.v1";
constexpr char kColsplit4PluginId[] = "mirage.deepseek_v41.nvfp4.colsplit4.v1";
constexpr char kKernelId[] = "deepseek_v41.nvfp4_routed_expert.v1";
constexpr char kQuantization[] = "nvfp4-e2m1-e4m3-group16-w4a4-v1";
constexpr char kTargetSm[] = "sm_121";
// The three four-view projection payloads end at 19,906,584 B.  The arena
// slot is rounded to the authenticated 4096-byte package alignment.
constexpr std::size_t kPayloadBytes = 19'906'584;
constexpr std::size_t kSlotBytes = 19'910'656;
constexpr std::size_t kWorkspaceBytes = 11'149'568;
constexpr std::size_t kExperts = 384;
constexpr std::size_t kTopK = 6;
constexpr std::size_t kHidden = 5'120;
constexpr std::size_t kLayers = 40;

// The native routed ABI uses the same bounded token-capacity shapes as the
// existing V4.1 execution path.  History-bank concurrency is configured at a
// higher layer; it must not silently turn this per-node arena contract into an
// arbitrary capacity with an unbounded workspace product.
constexpr bool supported_capacity(std::size_t capacity) noexcept {
  return capacity == 1 || capacity == 2 || capacity == 16;
}

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
using ProfileClock = std::chrono::steady_clock;
struct ProfileTotals final {
  std::size_t calls{}, routes{}, tokens{}, cuda_samples{}, timing_errors{};
  double prepare_ms{}, enqueue_ms{}, sync_ms{}, flag_copy_ms{}, total_ms{}, cuda_ms{};
};

// One physical model lane uses an Instance serially. Events belong to the first
// launch context; a different context skips CUDA timing rather than reusing them.
struct OwnerProfile final {
  bool enabled{};
  bool attempted{};
  CUcontext context{};
  CUevent begin{}, end{};
  int device{-1};
  std::uint32_t layer{};
  std::array<ProfileTotals, 2> totals{};

  bool prepare() noexcept {
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current == nullptr) return false;
    if (!attempted) {
      attempted = true;
      context = current;
      static_cast<void>(cuCtxGetDevice(&device));
      if (cuEventCreate(&begin, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
          cuEventCreate(&end, CU_EVENT_DEFAULT) != CUDA_SUCCESS) return false;
    }
    return current == context && begin != nullptr && end != nullptr;
  }

  void emit(std::size_t bin) const noexcept {
    const auto& t = totals[bin];
    const char* rank = std::getenv("MIRAGE_V41_TP_RANK");
    std::fprintf(stderr,
        "[v41-nvfp4-owner-profile] rank_hint=%s device=%d layer_last=%u tokens_bin=%s "
        "calls=%zu routes=%zu tokens=%zu cuda_samples=%zu timing_errors=%zu "
        "prepare_ms=%.3f enqueue_ms=%.3f stream_sync_ms=%.3f flag_copy_ms=%.3f "
        "owner_ms=%.3f cuda_ms=%.3f cumulative=1\n",
        rank == nullptr ? "unknown" : rank, device, layer, bin == 0 ? "1" : "other",
        t.calls, t.routes, t.tokens, t.cuda_samples, t.timing_errors,
        t.prepare_ms, t.enqueue_ms, t.sync_ms, t.flag_copy_ms, t.total_ms, t.cuda_ms);
  }

  ~OwnerProfile() noexcept {
    if (!enabled) return;
    for (std::size_t i = 0; i < totals.size(); ++i)
      if (totals[i].calls % 256 != 0) emit(i);
    if (begin == nullptr && end == nullptr) return;
    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) return;
    const bool push = current != context;
    if (push && cuCtxPushCurrent(context) != CUDA_SUCCESS) return;
    if (end != nullptr) static_cast<void>(cuEventDestroy(end));
    if (begin != nullptr) static_cast<void>(cuEventDestroy(begin));
    if (push) static_cast<void>(cuCtxPopCurrent(&current));
  }
};

double profile_ms(ProfileClock::time_point a, ProfileClock::time_point b) noexcept {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

// One synchronous owner launch's profile sample (after its stream sync).
void account(OwnerProfile& profile, bool cuda_timing, std::size_t routes, std::size_t tokens,
             std::uint32_t layer, ProfileClock::time_point owner_begin,
             ProfileClock::time_point enqueue_begin, ProfileClock::time_point sync_begin,
             ProfileClock::time_point copy_begin) noexcept {
  const auto owner_end = ProfileClock::now();
  float cuda_ms{};
  // The existing stream sync completed both events. Never add an event sync.
  cuda_timing = cuda_timing &&
      cuEventElapsedTime(&cuda_ms, profile.begin, profile.end) == CUDA_SUCCESS;
  const std::size_t bin = tokens == 1 ? 0 : 1;
  auto& t = profile.totals[bin];
  ++t.calls;
  t.routes += routes;
  t.tokens += tokens;
  t.cuda_samples += cuda_timing ? 1 : 0;
  t.timing_errors += cuda_timing ? 0 : 1;
  t.prepare_ms += profile_ms(owner_begin, enqueue_begin);
  t.enqueue_ms += profile_ms(enqueue_begin, sync_begin);
  t.sync_ms += profile_ms(sync_begin, copy_begin);
  t.flag_copy_ms += profile_ms(copy_begin, owner_end);
  t.total_ms += profile_ms(owner_begin, owner_end);
  if (cuda_timing) t.cuda_ms += cuda_ms;
  profile.layer = layer;
  if (t.calls % 256 == 0) profile.emit(bin);
}
#endif

struct Instance final {
  std::size_t capacity{};
  // Column split (colsplit2 / colsplit4): this rank of a `world`-way split
  // and the TP gathers captured from the ActivationInput at create().
  bool colsplit{};
  std::uint32_t world{};
  std::uint32_t rank{};
  void* collective{};
  bool (*all_gather_fp32)(void*, const void*, void*, std::size_t, void*) noexcept{};
  bool (*side_gather_fp32)(void*, void* const*, const std::size_t*, std::size_t,
                           void*) noexcept{};
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  OwnerProfile profile{};
  bool batched_owner{};
  // Sticky per-step nonfinite flag (device). The owner no longer synchronizes
  // after every layer; ModelRuntime's complete_step reads it once per step,
  // after stream completion and before the step/output is committed.
  // MIRAGE_V41_NVFP4_SYNC_FINITE=1 restores the per-layer synchronous check.
  bool sync_finite{};
  int* nonfinite{};
  // Hide per-token staging AllGather behind the next token's up (tokens>1).
  // Opt out: MIRAGE_V41_NVFP4_AG_PIPELINE=0.
  bool ag_pipeline{};
  cudaStream_t ag_stream{};
  std::array<cudaEvent_t, 16> up_done{};
  std::array<cudaEvent_t, 16> ag_done{};
  ~Instance() {
    if (nonfinite != nullptr) static_cast<void>(cudaFree(nonfinite));
    for (auto event : up_done)
      if (event != nullptr) static_cast<void>(cudaEventDestroy(event));
    for (auto event : ag_done)
      if (event != nullptr) static_cast<void>(cudaEventDestroy(event));
    if (ag_stream != nullptr) static_cast<void>(cudaStreamDestroy(ag_stream));
  }
#endif
};

bool reject(const char** reason, const char* message) noexcept {
  if (reason != nullptr) *reason = message;
  return false;
}

bool workspace_bytes_for(std::size_t capacity, std::size_t* bytes) noexcept {
  if (capacity == 0 ||
      capacity > std::numeric_limits<std::size_t>::max() / kWorkspaceBytes)
    return false;
  if (bytes != nullptr) *bytes = capacity * kWorkspaceBytes;
  return true;
}

bool valid_runtime_tensor(const RuntimeTensorDescriptorV1& tensor,
                          ScalarType dtype, std::size_t rows,
                          std::size_t columns, std::size_t element_bytes,
                          const char** reason) noexcept {
  if (tensor.buffer_id == nullptr || tensor.dtype != dtype || tensor.rank != 2 ||
      tensor.shape[0] != static_cast<std::int64_t>(rows) ||
      tensor.shape[1] != static_cast<std::int64_t>(columns) ||
      tensor.shape[2] != 0 || tensor.shape[3] != 0 ||
      tensor.element_strides[0] != static_cast<std::int64_t>(columns) ||
      tensor.element_strides[1] != 1 || tensor.element_strides[2] != 0 ||
      tensor.element_strides[3] != 0) {
    return reject(reason, "NVFP4 routed tensor schema differs");
  }
  if (rows != 0 && columns > std::numeric_limits<std::size_t>::max() / rows)
    return reject(reason, "NVFP4 routed tensor dimensions overflow");
  const auto elements = rows * columns;
  if (element_bytes != 0 &&
      elements > std::numeric_limits<std::size_t>::max() / element_bytes)
    return reject(reason, "NVFP4 routed tensor byte extent overflows");
  if (tensor.bytes != elements * element_bytes)
    return reject(reason, "NVFP4 routed tensor byte extent differs");
  return true;
}

bool exact_view(const TensorViewDescriptor& view, const char* role,
                std::size_t offset, std::size_t bytes, ScalarType dtype,
                std::uint32_t rank, std::int64_t s0, std::int64_t s1,
                std::int64_t d0, std::int64_t d1, std::size_t slot_bytes,
                const char** reason) noexcept {
  if (view.role == nullptr || std::string_view(view.role) != role ||
      view.offset != offset || view.bytes != bytes || view.dtype != dtype ||
      view.rank != rank || view.shape[0] != s0 || view.shape[1] != s1 ||
      view.shape[2] != 0 || view.shape[3] != 0 ||
      view.element_strides[0] != d0 || view.element_strides[1] != d1 ||
      view.element_strides[2] != 0 || view.element_strides[3] != 0 ||
      offset > slot_bytes || bytes > slot_bytes - offset)
    return reject(reason, "NVFP4 operand descriptor differs");
  return true;
}

// The colsplit kernel id of a world (2: colsplit2, 4: colsplit4).
const char* colsplit_kernel_id(std::uint32_t world) noexcept {
  return world == 4 ? colsplit4::kernel_id : colsplit::kernel_id;
}

// The colsplit operand view i of rank `rank` in a `world`-way split
// (nvfp4_colsplit_package_descriptor): the full descriptor's roles, dtypes
// and shape conventions (W1/W3 weight [N, K] with K in elements and scales
// [N, K/16]; W2 weight [N, K/2] and scales [N, K/16]), with N = the rank's
// rows and the colsplit_n offsets (world 2: colsplit2, every rank alike).
TensorViewDescriptor colsplit_view(std::size_t i, std::uint32_t world, std::uint32_t rank) noexcept {
  namespace n = colsplit_n;
  static constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  const auto projection = i / 4;
  const auto kind = i % 4;
  const bool w2 = projection == 1;
  const auto rows = static_cast<std::int64_t>(n::projection_rows(projection, world, rank));
  const auto offset = kind == 0 ? n::projection_offset(projection, world, rank)
                      : kind == 1 ? n::scale_offset(projection, world, rank)
                      : kind == 2 ? n::weight_scale_2_offset(projection, world, rank)
                                  : n::input_scale_offset(projection, world, rank);
  const std::int64_t columns = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0;
  return {roles[i], offset,
          kind == 0 ? n::weight_bytes(projection, world, rank)
          : kind == 1 ? n::scale_bytes(projection, world, rank) : 4,
          kind == 0 ? ScalarType::nvfp4_packed :
              kind == 1 ? ScalarType::uint8 : ScalarType::fp32,
          kind < 2 ? 2U : 1U,
          {kind < 2 ? rows : 1, columns, 0, 0},
          {kind < 2 ? columns : 1, kind < 2 ? 1 : 0, 0, 0}};
}

// One rank's colsplit package of a world.
bool validate_colsplit_package_for(const PackageKernelDescriptor* package, std::uint32_t world,
                                   std::uint32_t rank, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (package == nullptr) return reject(reason, "NVFP4 colsplit package is absent");
  if (package->kernel_id == nullptr || std::string_view(package->kernel_id) != colsplit_kernel_id(world))
    return reject(reason, "NVFP4 colsplit package kernel differs");
  if (package->target_sm == nullptr || std::string_view(package->target_sm) != kTargetSm)
    return reject(reason, "NVFP4 colsplit package target differs");
  if (package->quantization_id == nullptr || std::string_view(package->quantization_id) != kQuantization)
    return reject(reason, "NVFP4 colsplit package quantization differs");
  if (package->slot_bytes != colsplit_n::slot_bytes(world) || package->block_alignment != colsplit_n::alignment ||
      package->workspace_bytes_per_token != kWorkspaceBytes ||
      !workspace_bytes_for(package->workspace_max_tokens, nullptr) ||
      !supported_capacity(package->workspace_max_tokens))
    return reject(reason, "NVFP4 colsplit package geometry differs");
  if (package->views == nullptr || package->view_count != 12)
    return reject(reason, "NVFP4 colsplit package must expose all 12 projection operands");
  for (std::size_t i = 0; i < 12; ++i) {
    const auto expected = colsplit_view(i, world, rank);
    if (!exact_view(package->views[i], expected.role, expected.offset, expected.bytes,
                    expected.dtype, expected.rank, expected.shape[0], expected.shape[1],
                    expected.element_strides[0], expected.element_strides[1],
                    package->slot_bytes, reason))
      return false;
  }
  if (package->views[11].offset + package->views[11].bytes != colsplit_n::payload_bytes(world, rank))
    return reject(reason, "NVFP4 colsplit package operand ranges do not close the payload");
  return true;
}

bool validate_colsplit_package(const PackageKernelDescriptor* package,
                               const char** reason) noexcept {
  return validate_colsplit_package_for(package, 2, 0, reason);
}

// A colsplit4 package is one rank's: its views are those of ranks 0/1 (640
// W1/W3 rows) or of ranks 2/3 (512). create() requires the activation's rank
// to match.
bool validate_colsplit4_package(const PackageKernelDescriptor* package,
                                const char** reason) noexcept {
  return validate_colsplit_package_for(package, colsplit4::ranks, 0, reason) ||
         validate_colsplit_package_for(package, colsplit4::ranks, 2, reason);
}

bool validate_package(const PackageKernelDescriptor* package, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  if (package == nullptr) return reject(reason, "NVFP4 package is absent");
  if (package->kernel_id == nullptr || std::string_view(package->kernel_id) != kKernelId)
    return reject(reason, "NVFP4 package kernel differs");
  if (package->target_sm == nullptr || std::string_view(package->target_sm) != kTargetSm)
    return reject(reason, "NVFP4 package target differs");
  if (package->quantization_id == nullptr || std::string_view(package->quantization_id) != kQuantization)
    return reject(reason, "NVFP4 package quantization differs");
  if (package->slot_bytes != kSlotBytes || package->block_alignment != 4096 ||
      package->workspace_bytes_per_token != kWorkspaceBytes ||
      !workspace_bytes_for(package->workspace_max_tokens, nullptr) ||
      !supported_capacity(package->workspace_max_tokens))
    return reject(reason, "NVFP4 package geometry differs");
  if (package->views == nullptr || package->view_count != 12)
    return reject(reason, "NVFP4 package must expose all 12 projection operands");
  constexpr const char* roles[] = {
      "w1_weight_fp4", "w1_scale_e4m3", "w1_weight_scale_2", "w1_input_scale",
      "w2_weight_fp4", "w2_scale_e4m3", "w2_weight_scale_2", "w2_input_scale",
      "w3_weight_fp4", "w3_scale_e4m3", "w3_weight_scale_2", "w3_input_scale"};
  constexpr std::size_t projection_span = 6'635'528;
  constexpr std::size_t weight_bytes = 5'898'240;
  constexpr std::size_t scale_bytes = 737'280;
  for (std::size_t i = 0; i < 12; ++i) {
    const auto& view = package->views[i];
    const std::size_t base = (i / 4) * projection_span;
    const std::size_t kind = i % 4;
    const std::size_t offset = base + (kind == 0 ? 0 : kind == 1 ? weight_bytes :
                                       kind == 2 ? 6'635'520 : 6'635'524);
    const auto dtype = kind == 0 ? ScalarType::nvfp4_packed :
                       kind == 1 ? ScalarType::uint8 : ScalarType::fp32;
    const auto bytes = kind == 0 ? weight_bytes : kind == 1 ? scale_bytes : 4;
    const auto rank = kind < 2 ? 2U : 1U;
    // W2 is launched as n=hidden,k=intermediate.  Its physical packed
    // descriptor is therefore [5120,1152]/[5120,144], while W1/W3 are
    // [2304,5120]/[2304,320].  Equal byte spans do not make these views
    // interchangeable: CUTLASS addresses rows using these strides.
    const bool w2 = i / 4 == 1;
    const auto s0 = kind < 2 ? (w2 ? 5120 : 2304) : 1;
    const auto s1 = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 0;
    const auto d0 = kind == 0 ? (w2 ? 1152 : 5120) : kind == 1 ? (w2 ? 144 : 320) : 1;
    const auto d1 = kind < 2 ? 1 : 0;
    if (!exact_view(view, roles[i], offset, bytes, dtype, rank, s0, s1,
                    d0, d1, package->slot_bytes, reason))
      return false;
  }
  if (kPayloadBytes > package->slot_bytes || package->views[11].offset +
      package->views[11].bytes != kPayloadBytes)
    return reject(reason, "NVFP4 package operand ranges do not close the payload");
  return true;
}

// The routed node schema of both kernel ids; `split` selects the colsplit2
// kernel id and instance kind.
bool validate_node_for(bool split, void* opaque, const ResidentNodeDescriptorV1* node,
                       const RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  if (reason != nullptr) *reason = nullptr;
  const auto* instance = static_cast<const Instance*>(opaque);
  if (instance == nullptr || instance->capacity == 0)
    return reject(reason, "NVFP4 activation instance is absent");
  if (instance->colsplit != split)
    return reject(reason, "NVFP4 activation instance kind differs");
  const std::string_view kernel_id = split ? colsplit_kernel_id(instance->world) : kKernelId;
  if (node == nullptr || domain == nullptr || node->kernel_id == nullptr ||
      std::string_view(node->kernel_id) != kernel_id || node->target_sm == nullptr ||
      std::string_view(node->target_sm) != kTargetSm || node->input_count != 3 ||
      node->inputs == nullptr || node->output_count != 1 || node->outputs == nullptr ||
      node->workspace_alignment != 256 ||
      node->mutable_state_count != 0 || node->mutable_state != nullptr ||
      node->resident_operand_count != 0 || node->resident_operands != nullptr ||
      domain->layer_id >= kLayers ||
      domain->expert_id_start != 0 || domain->expert_count != kExperts || domain->top_k != kTopK)
    return reject(reason, "NVFP4 routed node/domain differs");
  if (node->inputs[0].rank != 2 || node->inputs[0].shape[0] <= 0 ||
      static_cast<std::uint64_t>(node->inputs[0].shape[0]) >
          std::numeric_limits<std::size_t>::max())
    return reject(reason, "NVFP4 routed token capacity exceeds package");
  const auto capacity = static_cast<std::size_t>(node->inputs[0].shape[0]);
  if (!supported_capacity(capacity) || capacity > instance->capacity)
    return reject(reason, "NVFP4 routed token capacity exceeds package");
  std::size_t expected_workspace{};
  if (!workspace_bytes_for(capacity, &expected_workspace) ||
      node->workspace_bytes != expected_workspace)
    return reject(reason, "NVFP4 routed workspace extent differs");
  if (!valid_runtime_tensor(node->inputs[0], ScalarType::bf16, capacity,
                            kHidden, sizeof(std::uint16_t), reason) ||
      !valid_runtime_tensor(node->inputs[1], ScalarType::int32, capacity,
                            kTopK, sizeof(std::int32_t), reason) ||
      !valid_runtime_tensor(node->inputs[2], ScalarType::fp32, capacity,
                            kTopK, sizeof(float), reason) ||
      // The routed Expert publishes an FP32 owner partial.  TP2 all-reduces
      // this buffer before ffn_finish performs the BF16 shared-Expert add and
      // residual cast; keeping the node output BF16 would lose the admitted
      // accumulation contract before the collective.
      !valid_runtime_tensor(node->outputs[0], ScalarType::fp32, capacity,
                            kHidden, sizeof(float), reason))
    return false;
  return true;
}

bool validate_node(void* opaque, const ResidentNodeDescriptorV1* node,
                   const RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  return validate_node_for(false, opaque, node, domain, reason);
}

bool validate_colsplit_node(void* opaque, const ResidentNodeDescriptorV1* node,
                            const RoutedDomainDescriptorV1* domain, const char** reason) noexcept {
  return validate_node_for(true, opaque, node, domain, reason);
}

void* create(const void*, const PackageKernelDescriptor* package, const char** reason) noexcept {
  if (!validate_package(package, reason)) return nullptr;
  auto* instance = new (std::nothrow) Instance{};
  if (instance != nullptr) {
    instance->capacity = package->workspace_max_tokens;
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    const char* profile = std::getenv("MIRAGE_V41_NVFP4_PROFILE");
    instance->profile.enabled = profile != nullptr && std::string_view(profile) == "1";
    const char* batch = std::getenv("MIRAGE_V41_NVFP4_BATCHED_OWNER");
    instance->batched_owner = batch != nullptr && std::string_view(batch) == "1";
    const char* sync = std::getenv("MIRAGE_V41_NVFP4_SYNC_FINITE");
    instance->sync_finite = sync != nullptr && std::string_view(sync) == "1";
#endif
  }
  if (instance == nullptr && reason != nullptr) *reason = "NVFP4 activation allocation failed";
  return instance;
}

void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }

// The colsplit launch gathers activation parts between its phases, so the
// instance needs this rank's TP identity and all_gather_fp32 hook. The world
// is the package's (colsplit2: 2, colsplit4: 4) and must equal the
// ActivationInput's (MIRAGE_V41_TP_WORLD), never a silent reinterpret.
void* create_colsplit_for(std::uint32_t world, const void* activation,
                          const PackageKernelDescriptor* package, const char** reason) noexcept {
  const auto* input = static_cast<const ActivationInput*>(activation);
  if (input == nullptr || input->tensor_parallel_world != world ||
      input->tensor_parallel_rank >= input->tensor_parallel_world ||
      input->all_gather_fp32 == nullptr) {
    static_cast<void>(reject(reason, world == 4
                                         ? "NVFP4 colsplit4 requires tensor_parallel_world=4 "
                                           "(MIRAGE_V41_TP_WORLD) with all_gather_fp32"
                                         : "NVFP4 colsplit requires tensor_parallel_world=2 "
                                           "(MIRAGE_V41_TP_WORLD) with all_gather_fp32"));
    return nullptr;
  }
  if (!validate_colsplit_package_for(package, world, input->tensor_parallel_rank, reason)) return nullptr;
  auto* instance = new (std::nothrow) Instance{};
  if (instance == nullptr) {
    static_cast<void>(reject(reason, "NVFP4 activation allocation failed"));
    return nullptr;
  }
  instance->capacity = package->workspace_max_tokens;
  instance->colsplit = true;
  instance->world = world;
  instance->rank = input->tensor_parallel_rank;
  instance->collective = input->tensor_parallel_opaque;
  instance->all_gather_fp32 = input->all_gather_fp32;
  instance->side_gather_fp32 = input->side_gather_fp32;
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  const char* profile = std::getenv("MIRAGE_V41_NVFP4_PROFILE");
  instance->profile.enabled = profile != nullptr && std::string_view(profile) == "1";
  const char* sync = std::getenv("MIRAGE_V41_NVFP4_SYNC_FINITE");
  instance->sync_finite = sync != nullptr && std::string_view(sync) == "1";
  const char* pipe = std::getenv("MIRAGE_V41_NVFP4_AG_PIPELINE");
  instance->ag_pipeline = pipe == nullptr || pipe[0] != '0';
  if (instance->ag_pipeline) {
    if (cudaStreamCreateWithFlags(&instance->ag_stream, cudaStreamNonBlocking) != cudaSuccess) {
      instance->ag_pipeline = false;
      instance->ag_stream = nullptr;
    } else {
      for (std::size_t i = 0; i < instance->up_done.size(); ++i) {
        if (cudaEventCreateWithFlags(&instance->up_done[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&instance->ag_done[i], cudaEventDisableTiming) != cudaSuccess) {
          instance->ag_pipeline = false;
          break;
        }
      }
    }
  }
#endif
  return instance;
}

void* create_colsplit(const void* activation, const PackageKernelDescriptor* package,
                      const char** reason) noexcept {
  if (!validate_colsplit_package(package, reason)) return nullptr;
  return create_colsplit_for(2, activation, package, reason);
}

void* create_colsplit4(const void* activation, const PackageKernelDescriptor* package,
                       const char** reason) noexcept {
  if (!validate_colsplit4_package(package, reason)) return nullptr;
  return create_colsplit_for(4, activation, package, reason);
}

// A generic routed launch would leave the other ranks' columns ungathered:
// colsplit runs only through launch_nvfp4_colsplit.
std::int32_t launch_colsplit(void*, const RoutedExpertLaunchV1*) noexcept {
  return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
}

KernelStatusV1 launch_native(void* opaque, const ResidentNodeDescriptorV1* descriptor,
                             const RoutedDomainDescriptorV1* domain,
                             const RoutedExpertBindingV1* routes, std::size_t route_count,
                             const std::uint32_t* ordinals,
                             std::size_t tokens, const void* hidden, const void* route_weights,
                             void* partial, void* workspace, std::size_t workspace_bytes,
                             void* raw_stream) noexcept {
#ifndef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  static_cast<void>(opaque); static_cast<void>(descriptor); static_cast<void>(domain);
  static_cast<void>(routes); static_cast<void>(route_count); static_cast<void>(ordinals);
  static_cast<void>(tokens); static_cast<void>(hidden); static_cast<void>(route_weights);
  static_cast<void>(partial); static_cast<void>(workspace); static_cast<void>(workspace_bytes);
  static_cast<void>(raw_stream);
  return KernelStatusV1::launch_failure;
#else
  constexpr auto invalid = static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  constexpr auto failure = static_cast<std::int32_t>(KernelStatusV1::launch_failure);
  auto* instance = static_cast<Instance*>(opaque);
  auto* profile = instance != nullptr && instance->profile.enabled ? &instance->profile : nullptr;
  const auto owner_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  if (opaque == nullptr || descriptor == nullptr || domain == nullptr ||
      routes == nullptr || hidden == nullptr || route_weights == nullptr ||
      partial == nullptr || workspace == nullptr || raw_stream == nullptr ||
      route_count == 0 || route_count > kTopK * 16 || tokens == 0 ||
      tokens > 16 || !validate_node(opaque, descriptor, domain, nullptr) ||
      workspace_bytes != descriptor->workspace_bytes)
    return static_cast<KernelStatusV1>(invalid);
  auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
  const auto projection_ws = std::max({
      nvfp4_projection_workspace_bytes(1, 2304, 5120),
      nvfp4_projection_workspace_bytes(1, 5120, 2304)});
  const std::size_t gate_offset = (projection_ws + 255) & ~std::size_t(255);
  const std::size_t up_offset = gate_offset + 2304 * sizeof(std::uint16_t);
  const std::size_t activation_offset = up_offset + 2304 * sizeof(std::uint16_t);
  const std::size_t down_offset = activation_offset + 2304 * sizeof(std::uint16_t);
  if (down_offset + kHidden * sizeof(std::uint16_t) > workspace_bytes)
    return static_cast<KernelStatusV1>(invalid);
  auto* scratch = static_cast<std::byte*>(workspace);
  std::array<std::size_t, kTopK * 16> order{};
  for (std::size_t i = 0; i < route_count; ++i) {
    const auto& binding = routes[i];
    if (binding.layer_id != domain->layer_id || binding.expert_id >= kExperts ||
        binding.expected_generation == 0 || binding.device_block == nullptr ||
        binding.block_bytes != kSlotBytes || binding.page_index == std::numeric_limits<std::size_t>::max() ||
        reinterpret_cast<std::uintptr_t>(binding.device_block) % 4096 != 0)
      return static_cast<KernelStatusV1>(invalid);
    const auto ordinal = ordinals == nullptr ? i : ordinals[i];
    const auto token = ordinal / kTopK;
    if (token >= tokens) return static_cast<KernelStatusV1>(invalid);
    order[i] = i;
  }
  // Top-k ordinal order differs from expert-id order. Match prefill's ordered
  // FP32 combine without permuting the route weights or sparse owner ordinals.
  std::sort(order.begin(), order.begin() + route_count, [&](std::size_t a, std::size_t b) {
    const auto oa = ordinals == nullptr ? a : ordinals[a];
    const auto ob = ordinals == nullptr ? b : ordinals[b];
    if (oa / kTopK != ob / kTopK) return oa / kTopK < ob / kTopK;
    if (routes[a].expert_id != routes[b].expert_id) return routes[a].expert_id < routes[b].expert_id;
    return oa < ob;
  });
  bool cuda_timing = profile != nullptr && profile->prepare();
  const auto enqueue_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  if (cuda_timing)
    cuda_timing = cuEventRecord(profile->begin, reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  if (instance->batched_owner && tokens == 1 && route_count <= kTopK) {
    Nvfp4OwnerBatchM1 batch{};
    batch.count = static_cast<unsigned>(route_count);
    for (std::size_t position = 0; position < route_count; ++position) {
      const auto i = order[position];
      batch.blocks[position] = routes[i].device_block;
      batch.ordinals[position] = static_cast<unsigned>(ordinals == nullptr ? i : ordinals[i]);
    }
    if (nvfp4_owner_batch_m1(static_cast<const __nv_bfloat16*>(hidden),
          static_cast<const float*>(route_weights), batch, static_cast<float*>(partial),
          workspace, workspace_bytes, stream) != cudaSuccess)
      return static_cast<KernelStatusV1>(failure);
  } else {
    if (cudaMemsetAsync(partial, 0, tokens * kHidden * sizeof(float), stream) != cudaSuccess)
      return static_cast<KernelStatusV1>(failure);
    for (std::size_t position = 0; position < route_count; ++position) {
      const auto i = order[position];
      const auto& binding = routes[i];
      const auto ordinal = ordinals == nullptr ? i : ordinals[i];
      const auto token = ordinal / kTopK;
      const auto* base = static_cast<const std::byte*>(binding.device_block);
      auto view = [&](std::size_t projection) {
        Nvfp4ProjectionView result{};
        result.weight = base + projection * 6'635'528;
        result.block_scale = base + projection * 6'635'528 + 5'898'240;
        result.weight_scale_2 = reinterpret_cast<const float*>(base + projection * 6'635'528 + 6'635'520);
        result.input_scale = reinterpret_cast<const float*>(base + projection * 6'635'528 + 6'635'524);
        result.n = projection == 1 ? 5120 : 2304;
        result.k = projection == 1 ? 2304 : 5120;
        return result;
      };
      const auto* row = static_cast<const __nv_bfloat16*>(hidden) + token * kHidden;
      auto* gate = reinterpret_cast<__nv_bfloat16*>(scratch + gate_offset);
      auto* up = reinterpret_cast<__nv_bfloat16*>(scratch + up_offset);
      auto* activation = reinterpret_cast<__nv_bfloat16*>(scratch + activation_offset);
      auto* down = reinterpret_cast<__nv_bfloat16*>(scratch + down_offset);
      if (nvfp4_project(row, 1, view(0), gate, scratch, projection_ws, stream) != cudaSuccess ||
          nvfp4_project(row, 1, view(2), up, scratch, projection_ws, stream) != cudaSuccess ||
          nvfp4_weighted_swiglu(gate, up, static_cast<const float*>(route_weights) + ordinal,
                               activation, 2304, stream) != cudaSuccess ||
          nvfp4_project(activation, 1, view(1), down, scratch, projection_ws, stream) != cudaSuccess ||
          nvfp4_accumulate(down, static_cast<float*>(partial) + token * kHidden,
                           nullptr, 1, kHidden, stream) != cudaSuccess)
        return static_cast<KernelStatusV1>(failure);
    }
  }
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  if (!instance->sync_finite && profile == nullptr) {
    if (instance->nonfinite == nullptr &&
        (cudaMalloc(&instance->nonfinite, sizeof(int)) != cudaSuccess ||
         cudaMemset(instance->nonfinite, 0, sizeof(int)) != cudaSuccess))
      return static_cast<KernelStatusV1>(failure);
    if (nvfp4_check_finite(static_cast<const float*>(partial),
                           static_cast<int>(tokens * kHidden), instance->nonfinite, stream) != cudaSuccess)
      return static_cast<KernelStatusV1>(failure);
    return KernelStatusV1::success;
  }
  auto* flag = reinterpret_cast<int*>(static_cast<std::byte*>(workspace) +
                                      workspace_bytes - 256);
  if (cudaMemsetAsync(flag, 0, sizeof(int), stream) != cudaSuccess ||
      nvfp4_check_finite(static_cast<const float*>(partial),
                         static_cast<int>(tokens * kHidden), flag, stream) != cudaSuccess)
    return static_cast<KernelStatusV1>(failure);
  if (cuda_timing)
    cuda_timing = cuEventRecord(profile->end, reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  const auto sync_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  if (cudaStreamSynchronize(stream) != cudaSuccess) return static_cast<KernelStatusV1>(failure);
  const auto copy_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  int host_flag = 0;
  if (cudaMemcpy(&host_flag, flag, sizeof(host_flag), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_flag != 0)
    return static_cast<KernelStatusV1>(failure);
  if (profile != nullptr)
    account(*profile, cuda_timing, route_count, tokens, domain->layer_id, owner_begin,
            enqueue_begin, sync_begin, copy_begin);
#endif
  return KernelStatusV1::success;
#endif
}

std::int32_t launch(void* opaque, const RoutedExpertLaunchV1* request) noexcept {
  if (opaque == nullptr || request == nullptr || request->descriptor == nullptr ||
      request->domain == nullptr || request->routes == nullptr || request->inputs == nullptr ||
      request->outputs == nullptr || request->route_count != request->tokens * kTopK ||
      request->tokens == 0 || request->tokens > 16)
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  return static_cast<std::int32_t>(launch_native(
      opaque, request->descriptor, request->domain, request->routes,
      request->route_count, nullptr, request->tokens, request->inputs[0], request->inputs[2],
      request->outputs[0], request->workspace, request->workspace_bytes, request->stream));
}

}  // namespace

bool nvfp4_owner_nonfinite(void* opaque) noexcept {
#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  auto* instance = static_cast<Instance*>(opaque);
  if (instance == nullptr || instance->nonfinite == nullptr) return false;
  int value = 0;
  // Called after stream completion; a failed read is treated as nonfinite.
  if (cudaMemcpy(&value, instance->nonfinite, sizeof(value), cudaMemcpyDeviceToHost) != cudaSuccess)
    return true;
  if (value != 0 && cudaMemset(instance->nonfinite, 0, sizeof(int)) != cudaSuccess) return true;
  return value != 0;
#else
  static_cast<void>(opaque);
  return false;
#endif
}

KernelStatusV1 launch_nvfp4_owner_subset(
    void* instance, const RoutedOwnerSubsetLaunch& request) noexcept {
  if (request.route_count == 0) {
    if (request.partial == nullptr || request.stream == nullptr || request.tokens == 0)
      return KernelStatusV1::invalid_launch;
#ifndef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
    return KernelStatusV1::launch_failure;
#else
    return cudaMemsetAsync(request.partial, 0, request.tokens * kHidden * sizeof(float),
                           reinterpret_cast<cudaStream_t>(request.stream)) == cudaSuccess
               ? KernelStatusV1::success : KernelStatusV1::launch_failure;
#endif
  }
  if (request.routes == nullptr || request.ordinals == nullptr ||
      request.expected_expert_ids == nullptr || request.owner > 1)
    return KernelStatusV1::invalid_launch;
  // Owner ordinals are sparse in the global top-k matrix.  The native launch
  // helper consumes the same row-major route order; compacting route weights
  // is unnecessary because each owner subset keeps the original ordinal.
  for (std::size_t i = 0; i < request.route_count; ++i) {
    if (request.expected_expert_ids[i] != request.routes[i].expert_id ||
        request.routes[i].expert_id / 192 != request.owner ||
        request.ordinals[i] >= request.tokens * kTopK)
      return KernelStatusV1::invalid_launch;
  }
  return launch_native(instance, request.descriptor, request.domain, request.routes,
                       request.route_count, request.ordinals, request.tokens, request.hidden,
                       request.route_weights, request.partial, request.workspace,
                       request.workspace_bytes, request.stream);
}

KernelStatusV1 add_nvfp4_owner_partial(const RoutedOwnerAddLaunch& request) noexcept {
#ifndef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  static_cast<void>(request);
  return KernelStatusV1::launch_failure;
#else
  if (request.rank1 == nullptr || request.rank0 == nullptr || request.stream == nullptr ||
      request.tokens == 0 || request.tokens > 16)
    return KernelStatusV1::invalid_launch;
  return nvfp4_add_fp32(static_cast<const float*>(request.rank1),
                        static_cast<float*>(request.rank0),
                        static_cast<int>(request.tokens * kHidden),
                        reinterpret_cast<cudaStream_t>(request.stream)) == cudaSuccess
             ? KernelStatusV1::success : KernelStatusV1::launch_failure;
#endif
}

#ifdef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
namespace {
// Workspace of one colsplit launch over `tokens` tokens: the M1 batch space,
// one staging slot per token, then (world 4) one output pack per token and
// the fused shared Expert's scratch; the last 256 B stay the synchronous
// finite flag's.
struct ColsplitSpace final {
  std::size_t staging_stride{}, packs{}, pack_stride{}, shared{}, end{};
};
constexpr std::size_t align256(std::size_t value) noexcept { return (value + 255) & ~std::size_t{255}; }
// Fused shared scratch: E4M3 hidden [5120], its scale bytes [160], gate/up
// BF16 [576], the rebuilt BF16 row [2304], its E4M3 [2304] and scales [72].
constexpr std::size_t kSharedX = 0, kSharedXs = 5120, kSharedGate = 5376, kSharedUp = 6656,
                      kSharedRow = 7936, kSharedH = 12544, kSharedHs = 14848, kSharedBytes = 15104;
ColsplitSpace colsplit_space(std::uint32_t world, std::size_t tokens) noexcept {
  ColsplitSpace s{};
  s.staging_stride = nvfp4_colsplit_m1_staging_stride(world);
  s.packs = nvfp4_colsplit_m1_workspace_bytes(world) + (tokens - 1) * s.staging_stride;
  s.pack_stride = world == 4 ? align256(world * colsplit_n::output_words(world, true) * sizeof(float)) : 0;
  s.shared = s.packs + tokens * s.pack_stride;
  s.end = s.shared + (world == 4 ? kSharedBytes : 0);
  return s;
}

// The fused shared Expert's phase 1 for one token: act_quant of the hidden
// row (1x32, the decode twin), this rank's W1/W3 rows (FP8 M=1 twin), the
// glue SwiGLU into staging row `count`.
bool shared_up(const RoutedColsplitShared& shared, const Nvfp4ColsplitBatchM1& batch,
               const __nv_bfloat16* hidden, std::byte* scratch, void* staging, cudaStream_t stream) noexcept {
  const std::size_t rows = colsplit_n::shared_up_rows(batch.world), first = rows * batch.rank;
  const auto* w1 = static_cast<const std::uint8_t*>(shared.w1) + first * 5120;
  const auto* w3 = static_cast<const std::uint8_t*>(shared.w3) + first * 5120;
  const auto* s1 = static_cast<const std::uint8_t*>(shared.w1_scale) + first / 32 * 160;
  const auto* s3 = static_cast<const std::uint8_t*>(shared.w3_scale) + first / 32 * 160;
  auto* gate = reinterpret_cast<__nv_bfloat16*>(scratch + kSharedGate);
  auto* up = reinterpret_cast<__nv_bfloat16*>(scratch + kSharedUp);
  return mirage_v41_act_quant(hidden, scratch + kSharedX, scratch + kSharedXs, 1, 5120, stream) == cudaSuccess &&
         mirage_deepseek_v41_fp8_gemv_m1(scratch + kSharedX, w1, gate, scratch + kSharedXs, s1,
                                         static_cast<int>(rows), 5120, stream) == cudaSuccess &&
         mirage_deepseek_v41_fp8_gemv_m1(scratch + kSharedX, w3, up, scratch + kSharedXs, s3,
                                         static_cast<int>(rows), 5120, stream) == cudaSuccess &&
         nvfp4_colsplit_shared_swiglu(gate, up, batch, staging, stream) == cudaSuccess;
}

// Phase 2 after the gather: the full SwiGLU row, its act_quant (replicated,
// as the shared node's), this rank's W2 rows into the pack (BF16 after the
// routed FP32 columns).
bool shared_down(const RoutedColsplitShared& shared, const Nvfp4ColsplitBatchM1& batch, const void* staging,
                 std::byte* scratch, float* pack, cudaStream_t stream) noexcept {
  const std::size_t rows = colsplit_n::shared_down_rows(batch.world), first = rows * batch.rank;
  const auto* w2 = static_cast<const std::uint8_t*>(shared.w2) + first * 2304;
  const auto* s2 = static_cast<const std::uint8_t*>(shared.w2_scale) + first / 32 * 72;
  auto* row = reinterpret_cast<__nv_bfloat16*>(scratch + kSharedRow);
  auto* out = pack + batch.rank * colsplit_n::output_words(batch.world, true) + colsplit_n::down_rows(batch.world);
  return nvfp4_colsplit_shared_row(batch, staging, row, stream) == cudaSuccess &&
         mirage_v41_act_quant(row, scratch + kSharedH, scratch + kSharedHs, 1, 2304, stream) == cudaSuccess &&
         mirage_deepseek_v41_fp8_gemv_m1(scratch + kSharedH, w2, out, scratch + kSharedHs, s2,
                                         static_cast<int>(rows), 2304, stream) == cudaSuccess;
}
}  // namespace
#endif

KernelStatusV1 launch_nvfp4_colsplit(void* opaque, const RoutedColsplitLaunch& request) noexcept {
#ifndef MIRAGE_BUILD_DEEPSEEK_V41_NVFP4
  static_cast<void>(opaque);
  static_cast<void>(request);
  return KernelStatusV1::launch_failure;
#else
  constexpr auto invalid = KernelStatusV1::invalid_launch;
  constexpr auto failure = KernelStatusV1::launch_failure;
  auto* instance = static_cast<Instance*>(opaque);
  auto* profile = instance != nullptr && instance->profile.enabled ? &instance->profile : nullptr;
  const auto owner_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  const auto* domain = request.domain;
  if (instance == nullptr || !instance->colsplit || instance->all_gather_fp32 == nullptr ||
      request.descriptor == nullptr || domain == nullptr || request.routes == nullptr ||
      request.ordinals == nullptr || request.hidden == nullptr || request.route_weights == nullptr ||
      request.partial == nullptr || request.workspace == nullptr || request.stream == nullptr ||
      request.tokens == 0 || request.tokens > 16 || request.route_count != request.tokens * kTopK ||
      !validate_colsplit_node(opaque, request.descriptor, domain, nullptr) ||
      request.workspace_bytes != request.descriptor->workspace_bytes)
    return invalid;
  const std::uint32_t world = instance->world;
  const auto* shared = request.shared;
  if (shared != nullptr &&
      (world != 4 || shared->w1 == nullptr || shared->w1_scale == nullptr || shared->w2 == nullptr ||
       shared->w2_scale == nullptr || shared->w3 == nullptr || shared->w3_scale == nullptr ||
       shared->output == nullptr))
    return invalid;
  // Each ordinal of the [tokens, 6] route matrix exactly once: six routes per
  // token, all validated before anything is enqueued (or gathered).
  std::array<std::size_t, kTopK * 16> route_of{};
  std::array<bool, kTopK * 16> seen{};
  for (std::size_t i = 0; i < request.route_count; ++i) {
    const auto& binding = request.routes[i];
    const auto ordinal = request.ordinals[i];
    if (binding.layer_id != domain->layer_id || binding.expert_id >= kExperts ||
        binding.expected_generation == 0 || binding.device_block == nullptr ||
        binding.block_bytes != colsplit_n::slot_bytes(world) ||
        binding.page_index == std::numeric_limits<std::size_t>::max() ||
        reinterpret_cast<std::uintptr_t>(binding.device_block) % colsplit_n::alignment != 0 ||
        ordinal >= request.route_count || seen[ordinal])
      return invalid;
    seen[ordinal] = true;
    route_of[ordinal] = i;
  }
  const auto space = colsplit_space(world, request.tokens);
  if (space.end + 256 > request.workspace_bytes) return invalid;
  auto stream = reinterpret_cast<cudaStream_t>(request.stream);
  auto* workspace = static_cast<std::byte*>(request.workspace);
  bool cuda_timing = profile != nullptr && profile->prepare();
  const auto enqueue_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  if (cuda_timing)
    cuda_timing = cuEventRecord(profile->begin, reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  // Default: the sticky per-step flag ModelRuntime's complete_step reads.
  // MIRAGE_V41_NVFP4_SYNC_FINITE=1 or profiling: a per-launch flag in the
  // workspace's last 256 B, rejected here after a synchronization.
  const bool deferred = !instance->sync_finite && profile == nullptr;
  auto* flag = reinterpret_cast<int*>(workspace + request.workspace_bytes - 256);
  if (deferred) {
    if (instance->nonfinite == nullptr &&
        (cudaMalloc(&instance->nonfinite, sizeof(int)) != cudaSuccess ||
         cudaMemset(instance->nonfinite, 0, sizeof(int)) != cudaSuccess))
      return failure;
    flag = instance->nonfinite;
  } else if (cudaMemsetAsync(flag, 0, sizeof(int), stream) != cudaSuccess) {
    return failure;
  }
  // Per-token staging slots. For tokens>1, default to AG on a side stream so
  // gather(i) overlaps up(i+1) on the launch stream (same bits; env opt-out
  // MIRAGE_V41_NVFP4_AG_PIPELINE=0). Else: grouped side_gather or serial AG.
  std::array<Nvfp4ColsplitBatchM1, 16> batches{};
  std::array<void*, 16> staging_rows{};
  std::array<std::size_t, 16> staging_counts{};
  const bool pipeline =
      instance->ag_pipeline && instance->ag_stream != nullptr && request.tokens > 1;
  for (std::size_t token = 0; token < request.tokens; ++token) {
    std::array<std::size_t, kTopK> order{};
    for (std::size_t slot = 0; slot < kTopK; ++slot) order[slot] = route_of[token * kTopK + slot];
    // Expert order, as each EP owner sums today; group g holds the experts of
    // EP-world owner g (world 2: experts < 192 form sum A).
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      const auto& left = request.routes[a];
      const auto& right = request.routes[b];
      if (left.expert_id != right.expert_id) return left.expert_id < right.expert_id;
      return request.ordinals[a] < request.ordinals[b];
    });
    auto& batch = batches[token];
    batch.count = static_cast<unsigned>(kTopK);
    batch.rank = instance->rank;
    batch.world = world;
    batch.shared_row = shared != nullptr ? 1U : 0U;
    std::array<unsigned, kTopK> sorted{};
    for (std::size_t position = 0; position < kTopK; ++position) {
      const auto i = order[position];
      batch.blocks[position] = request.routes[i].device_block;
      batch.ordinals[position] = static_cast<unsigned>(request.ordinals[i] % kTopK);
      sorted[position] = request.routes[i].expert_id;
    }
    nvfp4_colsplit_set_groups(batch, sorted.data());
    auto* staging = static_cast<std::uint16_t*>(
        nvfp4_colsplit_m1_staging(request.workspace, world, static_cast<unsigned>(token)));
    const std::size_t rank_elements = nvfp4_colsplit_staging_rank_elements(batch);
    staging_rows[token] = staging;
    staging_counts[token] = rank_elements / 2;
    if (staging == nullptr ||
        nvfp4_colsplit_m1_up(static_cast<const __nv_bfloat16*>(request.hidden) + token * kHidden,
                             static_cast<const float*>(request.route_weights) + token * kTopK,
                             batch, request.workspace, request.workspace_bytes, stream,
                             staging) != cudaSuccess)
      return failure;
    if (shared != nullptr &&
        !shared_up(*shared, batch, static_cast<const __nv_bfloat16*>(request.hidden) + token * kHidden,
                   workspace + space.shared, staging, stream))
      return failure;
    if (pipeline) {
      if (cudaEventRecord(instance->up_done[token], stream) != cudaSuccess ||
          cudaStreamWaitEvent(instance->ag_stream, instance->up_done[token], 0) != cudaSuccess ||
          !instance->all_gather_fp32(instance->collective, staging + instance->rank * rank_elements,
                                     staging, staging_counts[token], instance->ag_stream) ||
          cudaEventRecord(instance->ag_done[token], instance->ag_stream) != cudaSuccess)
        return failure;
    }
  }
  if (!pipeline) {
    if (instance->side_gather_fp32 != nullptr && request.tokens > 1) {
      if (!instance->side_gather_fp32(instance->collective, staging_rows.data(), staging_counts.data(),
                                      request.tokens, request.stream))
        return failure;
    } else {
      for (std::size_t token = 0; token < request.tokens; ++token) {
        auto* staging = static_cast<std::uint16_t*>(staging_rows[token]);
        const auto rank_elements = staging_counts[token] * 2;
        if (!instance->all_gather_fp32(instance->collective,
                                       staging + instance->rank * rank_elements, staging,
                                       staging_counts[token], request.stream))
          return failure;
      }
    }
  }
  // Phase 2. World 2 writes this rank's half into the caller's row. World 4
  // writes this rank's columns into the row (routed only) or into the token's
  // output pack (with the shared Expert's columns), then gathers them.
  const std::size_t down = colsplit_n::down_rows(world);
  const std::size_t words = colsplit_n::output_words(world, shared != nullptr);
  std::array<void*, 16> outputs{};
  std::array<std::size_t, 16> output_counts{};
  for (std::size_t token = 0; token < request.tokens; ++token) {
    if (pipeline &&
        cudaStreamWaitEvent(stream, instance->ag_done[token], 0) != cudaSuccess)
      return failure;
    float* row = static_cast<float*>(request.partial) + token * kHidden;
    auto* pack = reinterpret_cast<float*>(workspace + space.packs + token * space.pack_stride);
    // m1_down writes partial[rank * down + i]: aim it at this rank's pack part.
    float* target = shared != nullptr ? pack + instance->rank * (words - down) : row;
    if (nvfp4_colsplit_m1_down(batches[token], target, flag, request.workspace, request.workspace_bytes,
                               stream, staging_rows[token]) != cudaSuccess)
      return failure;
    if (shared != nullptr &&
        !shared_down(*shared, batches[token], staging_rows[token], workspace + space.shared, pack, stream))
      return failure;
    outputs[token] = shared != nullptr ? static_cast<void*>(pack) : static_cast<void*>(row);
    output_counts[token] = words;
  }
  if (world == 4) {
    if (instance->side_gather_fp32 != nullptr && request.tokens > 1) {
      if (!instance->side_gather_fp32(instance->collective, outputs.data(), output_counts.data(),
                                      request.tokens, request.stream))
        return failure;
    } else {
      for (std::size_t token = 0; token < request.tokens; ++token) {
        auto* output = static_cast<float*>(outputs[token]);
        if (!instance->all_gather_fp32(instance->collective, output + instance->rank * words, output, words,
                                       request.stream))
          return failure;
      }
    }
    if (shared != nullptr)
      for (std::size_t token = 0; token < request.tokens; ++token)
        if (nvfp4_colsplit_unpack_output(static_cast<const float*>(outputs[token]), world,
                                         static_cast<float*>(request.partial) + token * kHidden,
                                         static_cast<__nv_bfloat16*>(shared->output) + token * kHidden,
                                         stream) != cudaSuccess)
          return failure;
  }
  if (deferred) return KernelStatusV1::success;
  if (cuda_timing)
    cuda_timing = cuEventRecord(profile->end, reinterpret_cast<CUstream>(stream)) == CUDA_SUCCESS;
  const auto sync_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  if (cudaStreamSynchronize(stream) != cudaSuccess) return failure;
  const auto copy_begin = profile != nullptr ? ProfileClock::now() : ProfileClock::time_point{};
  int host_flag = 0;
  if (cudaMemcpy(&host_flag, flag, sizeof(host_flag), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_flag != 0)
    return failure;
  if (profile != nullptr)
    account(*profile, cuda_timing, request.route_count, request.tokens, domain->layer_id,
            owner_begin, enqueue_begin, sync_begin, copy_begin);
  return KernelStatusV1::success;
#endif
}

PackageKernelDescriptor nvfp4_colsplit_package_descriptor(
    std::size_t workspace_max_tokens) noexcept {
  static const std::array<TensorViewDescriptor, 12> views = [] {
    std::array<TensorViewDescriptor, 12> result{};
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = colsplit_view(i, 2, 0);
    return result;
  }();
  return {colsplit::kernel_id, kTargetSm, kQuantization, colsplit::slot_bytes, kWorkspaceBytes,
          views.data(), views.size(), colsplit::alignment, workspace_max_tokens};
}

PackageKernelDescriptor nvfp4_colsplit4_package_descriptor(
    std::uint32_t rank, std::size_t workspace_max_tokens) noexcept {
  // Ranks 0/1 share one view table, ranks 2/3 the other.
  static const std::array<std::array<TensorViewDescriptor, 12>, 2> views = [] {
    std::array<std::array<TensorViewDescriptor, 12>, 2> result{};
    for (std::size_t i = 0; i < 12; ++i) {
      result[0][i] = colsplit_view(i, colsplit4::ranks, 0);
      result[1][i] = colsplit_view(i, colsplit4::ranks, 2);
    }
    return result;
  }();
  const auto& table = views[rank >= 2 ? 1 : 0];
  return {colsplit4::kernel_id, kTargetSm, kQuantization, colsplit4::slot_bytes, kWorkspaceBytes,
          table.data(), table.size(), colsplit4::alignment, workspace_max_tokens};
}

const RoutedExpertKernelPluginV1& nvfp4_routed_plugin() noexcept {
  static constexpr const char* ids[]{kKernelId};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, kPluginId, ids, 1, &validate_package, &create,
      &destroy, &validate_node, &launch, {}};
  return plugin;
}

const RoutedExpertKernelPluginV1& nvfp4_colsplit_routed_plugin() noexcept {
  static constexpr const char* ids[]{colsplit::kernel_id};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, kColsplitPluginId, ids, 1, &validate_colsplit_package,
      &create_colsplit, &destroy, &validate_colsplit_node, &launch_colsplit, {}};
  return plugin;
}

const RoutedExpertKernelPluginV1& nvfp4_colsplit4_routed_plugin() noexcept {
  static constexpr const char* ids[]{colsplit4::kernel_id};
  static const RoutedExpertKernelPluginV1 plugin{
      kernel_plugin_abi_v1, kColsplit4PluginId, ids, 1, &validate_colsplit4_package,
      &create_colsplit4, &destroy, &validate_colsplit_node, &launch_colsplit, {}};
  return plugin;
}

}  // namespace mirage::backends::deepseek_v41_ffn

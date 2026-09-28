#pragma once
// Bounded layer-0 experiment, not a Runtime/Plugin ABI extension. The caller
// owns preallocated pinned host storage and drains the existing same-stream
// completion event before reading, finish, reuse, or destruction. This observer
// wraps the real Plugin once; the original six-state Probe is composed, never
// wrapped again. There is no allocation or synchronization at launch.
// Physical layouts are bound to immutable Plan SHA256
// 16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6
// and the checked-in indexer_select/sparse_mla private Plugin workspace
// contracts. Those backends remain the numerical implementation and authority.
#include "state_probe.hpp"

namespace mirage::experiments::layer0_intermediate_probe {
inline constexpr std::size_t snapshot_bytes = 367756;
inline constexpr bool intermediate_position(std::uint64_t position) noexcept {
  return position == 1 || position == 63 || position == 64;
}
inline constexpr std::size_t frame_bytes(std::uint64_t position) noexcept {
  return intermediate_position(position) ? snapshot_bytes : layer0_state_probe::snapshot_bytes;
}
static_assert(65 * layer0_state_probe::snapshot_bytes +
              3 * (snapshot_bytes - layer0_state_probe::snapshot_bytes) == 10150308);
using CopyAsync = layer0_state_probe::CopyAsync;

class Probe final {
 public:
  Probe(std::span<std::byte> host, CopyAsync copy)
      : state_(prefix(host, copy), copy), host_(host), copy_(copy) {}
  bool begin(std::uint64_t position = 0) noexcept {
    if (active_ || failed_ || position >= 65 || !state_.begin(position)) return false;
    std::memset(host_.data() + layer0_state_probe::snapshot_bytes, 0,
                snapshot_bytes - layer0_state_probe::snapshot_bytes);
    active_ = true; position_ = position; seen_ = 0;
    return true;
  }
  bool check(const ResidentLaunchV1* request) noexcept {
    if (!active_ || failed_ || !state_.check(request)) return fail();
    return !intermediate_position(position_) || check_extra(*request);
  }
  bool capture(const ResidentLaunchV1* request) noexcept {
    // Validate every new readable range before even the legacy copies begin.
    if (!check(request) || !state_.capture(request)) return fail();
    if (!intermediate_position(position_)) return true;
    const auto kind = identify(request->descriptor->operation_id);
    const auto* workspace = static_cast<const std::byte*>(request->workspace);
    switch (kind) {
      case Kind::norm:
        if (!copy(request, 0, 145920, request->outputs[0], 4096)) return false;
        break;
      case Kind::query:
        if (!copy(request, 1, 150016, request->outputs[0], 73728) ||
            !copy(request, 2, 223744, request->outputs[1], 4096) ||
            !copy(request, 3, 227840, request->outputs[2], 128)) return false;
        break;
      case Kind::selector:
        // Only this prefix is defined; begin() zeroed the diagnostic padding.
        if (!copy(request, 4, 227968, workspace, 4 * (position_ + 1)) ||
            !copy(request, 9, 367748, workspace + 4504, 4)) return false;
        break;
      case Kind::sparse:
        // Frozen [1,64,32,512] BF16 physical layout. At positions 1/63/64,
        // only split 0 is active. The other 31 planes per head are undefined.
        for (std::size_t head = 0; head < 64; ++head)
          if (!copy_(host_.data() + 228228 + head * 1024,
                     workspace + head * 32768, 1024, request->stream)) return fail();
        seen_ |= 1U << 5;
        if (!copy(request, 6, 293764, workspace + 2097152, 8192) ||
            !copy(request, 7, 301956, request->outputs[0], 65536) ||
            !copy(request, 8, 367492, workspace + 2105344, 256) ||
            !copy(request, 10, 367752, workspace + 2105600, 4)) return false;
        break;
      case Kind::none: break;
    }
    return true;
  }
  bool finish() noexcept {
    if (!active_ || failed_ || (intermediate_position(position_) && seen_ != 2047) ||
        !state_.finish()) return false;
    active_ = false;
    return true;
  }
  void poison() noexcept { failed_ = true; state_.poison(); }

 private:
  enum class Kind { none, norm, query, selector, sparse };
  struct Layout {
    const char* id;
    std::size_t bytes;
    ScalarType dtype;
    std::uint32_t rank;
    std::int64_t shape[4], strides[4];
  };
  inline static constexpr Layout norm_{
      "activation.layer.0.normalized_q_c",4096,ScalarType::bf16,2,{1,2048},{2048,1}};
  inline static constexpr Layout query_[3]{
      {"activation.layer.0.mla_query",73728,ScalarType::bf16,3,{1,64,576},{36864,576,1}},
      {"activation.layer.0.index_query_fp8",4096,ScalarType::fp8_e4m3,3,{1,32,128},{4096,128,1}},
      {"activation.layer.0.index_query_weight",128,ScalarType::fp32,2,{1,32},{32,1}}};
  inline static constexpr Layout selector_{
      "activation.layer.0.selected_positions",8192,ScalarType::int32,2,{1,2048},{2048,1}};
  inline static constexpr Layout sparse_{
      "activation.layer.0.latent_attention",65536,ScalarType::bf16,3,{1,64,512},{32768,512,1}};
  static bool same(const char* actual, const char* expected) noexcept {
    return actual && std::strcmp(actual, expected) == 0;
  }
  static bool range(const void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    const auto start = reinterpret_cast<std::uintptr_t>(pointer);
    return pointer && bytes && start % alignment == 0 &&
           start <= std::numeric_limits<std::uintptr_t>::max() - bytes;
  }
  static bool overlaps(const void* left, std::size_t left_bytes,
                       const void* right, std::size_t right_bytes) noexcept {
    const auto a = reinterpret_cast<std::uintptr_t>(left);
    const auto b = reinterpret_cast<std::uintptr_t>(right);
    return a < b + right_bytes && b < a + left_bytes;
  }
  static std::span<std::byte> prefix(std::span<std::byte> host, CopyAsync copy) {
    if (host.size() != snapshot_bytes || !copy || !range(host.data(), host.size(), 1))
      throw std::invalid_argument("intermediate probe requires its complete pinned host allocation");
    return host.first(layer0_state_probe::snapshot_bytes);
  }
  static Kind identify(const char* operation) noexcept {
    if (same(operation, "layer.0.norm_rope_cache")) return Kind::norm;
    if (same(operation, "layer.0.query_rope_quant")) return Kind::query;
    if (same(operation, "layer.0.indexer_topk")) return Kind::selector;
    if (same(operation, "layer.0.sparse_attention")) return Kind::sparse;
    return Kind::none;
  }
  bool fail() noexcept { poison(); return false; }
  bool copy(const ResidentLaunchV1* request, unsigned bit, std::size_t offset,
            const void* source, std::size_t bytes) noexcept {
    if (!copy_(host_.data() + offset, source, bytes, request->stream)) return fail();
    seen_ |= 1U << bit;
    return true;
  }
  bool output(const ResidentLaunchV1& request, std::size_t index,
              const Layout& expected) noexcept {
    const auto& node = *request.descriptor;
    if (!node.outputs || index >= node.output_count || !request.outputs) return false;
    const auto& view = node.outputs[index];
    if (!same(view.buffer_id, expected.id) || view.bytes != expected.bytes ||
        view.dtype != expected.dtype || view.rank != expected.rank ||
        !range(request.outputs[index], expected.bytes, 16) ||
        overlaps(request.outputs[index], expected.bytes, host_.data(), host_.size())) return false;
    for (std::size_t axis = 0; axis < 4; ++axis)
      if (view.shape[axis] != expected.shape[axis] ||
          view.element_strides[axis] != expected.strides[axis]) return false;
    return true;
  }
  bool check_extra(const ResidentLaunchV1& request) noexcept {
    const auto& node = *request.descriptor;
    const auto kind = identify(node.operation_id);
    if (kind == Kind::none) {
      // These four kernels belong to precisely the frozen layer-0 nodes here.
      // A renamed operation must not silently hide a required observation.
      if (same(node.kernel_id, "glm_moe_dsa.fused_norm_rope_cache.v1") ||
          same(node.kernel_id, "glm_moe_dsa.fused_query_rope_quant.v1") ||
          same(node.kernel_id, "glm_moe_dsa.sparse_indexer_topk.v1") ||
          same(node.kernel_id, "glm_moe_dsa.sparse_mla_attention.v1")) return fail();
      return true;
    }
    const char* kernel = nullptr;
    std::size_t inputs{}, outputs{}, states{}, residents{}, workspace{};
    unsigned mask{};
    switch (kind) {
      case Kind::norm:
        kernel = "glm_moe_dsa.fused_norm_rope_cache.v1";
        inputs = 5; outputs = 1; states = 2; residents = 5; mask = 1;
        break;
      case Kind::query:
        kernel = "glm_moe_dsa.fused_query_rope_quant.v1";
        inputs = 5; outputs = 3; residents = 1; mask = 14;
        break;
      case Kind::selector:
        kernel = "glm_moe_dsa.sparse_indexer_topk.v1";
        inputs = 3; outputs = 1; workspace = 4608; mask = (1U << 4) | (1U << 9);
        break;
      case Kind::sparse:
        kernel = "glm_moe_dsa.sparse_mla_attention.v1";
        inputs = 3; outputs = 1; workspace = 2105856;
        mask = (1U << 5) | (1U << 6) | (1U << 7) | (1U << 8) | (1U << 10);
        break;
      case Kind::none: return true;
    }
    if ((seen_ & mask) || !same(node.kernel_id, kernel) || !same(node.target_sm, "sm_121") ||
        node.workspace_bytes != workspace || node.workspace_alignment != 256 ||
        node.input_count != inputs || node.output_count != outputs ||
        node.mutable_state_count != states || node.resident_operand_count != residents) return fail();
    // A zero-byte node may receive the Session's non-null max workspace; it
    // neither reads nor validates that unused pointer. Nonzero workspace must
    // cover the complete private physical footprint, not only copied spans.
    if (workspace && (!range(request.workspace, workspace, 256) ||
        overlaps(request.workspace, workspace, host_.data(), host_.size()))) return fail();
    if (kind == Kind::norm && !output(request, 0, norm_)) return fail();
    if (kind == Kind::query)
      for (std::size_t index = 0; index < 3; ++index)
        if (!output(request, index, query_[index])) return fail();
    if (kind == Kind::selector && !output(request, 0, selector_)) return fail();
    if (kind == Kind::sparse && !output(request, 0, sparse_)) return fail();
    // All observed outputs are disjoint in the immutable Plan. The real Plugin
    // remains responsible for validating its remaining inputs/Resident operands.
    for (std::size_t left = 0; left < outputs; ++left) {
      const auto bytes = node.outputs[left].bytes;
      if (workspace && overlaps(request.outputs[left], bytes, request.workspace, workspace))
        return fail();
      for (std::size_t right = left + 1; right < outputs; ++right)
        if (overlaps(request.outputs[left], bytes, request.outputs[right], node.outputs[right].bytes))
          return fail();
    }
    return true;
  }
  layer0_state_probe::Probe state_;
  std::span<std::byte> host_;
  CopyAsync copy_;
  std::uint64_t position_{};
  unsigned seen_{};
  bool active_{}, failed_{};
};

namespace detail {
struct Activation {
  ResidentKernelPluginV1 delegate;
  std::shared_ptr<const void> input;
  std::shared_ptr<Probe> probe;
};
struct Instance {
  Activation activation;
  void* delegate{};
  ~Instance() { if (delegate) activation.delegate.destroy(delegate); }
};
inline void* create(const void* opaque, const ResidentNodeDescriptorV1* const* nodes,
                    std::size_t count, const char** reason) noexcept {
  if (reason) *reason = nullptr;
  const auto* input = static_cast<const Activation*>(opaque);
  if (!input || !input->input || !input->probe) {
    if (reason) *reason = "invalid intermediate observer activation";
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(Instance{*input, nullptr});
    instance->delegate = input->delegate.create(input->input.get(), nodes, count, reason);
    return instance->delegate ? instance.release() : nullptr;
  } catch (...) {
    if (reason) *reason = "cannot create intermediate observer";
    return nullptr;
  }
}
inline void destroy(void* opaque) noexcept { delete static_cast<Instance*>(opaque); }
inline std::int32_t launch(void* opaque, const ResidentLaunchV1* request) noexcept {
  const auto* instance = static_cast<const Instance*>(opaque);
  if (!instance || !instance->activation.probe->check(request))
    return static_cast<std::int32_t>(KernelStatusV1::invalid_launch);
  const auto status = instance->activation.delegate.launch(instance->delegate, request);
  if (status != static_cast<std::int32_t>(KernelStatusV1::success)) {
    instance->activation.probe->poison();
    return status;
  }
  return instance->activation.probe->capture(request) ? status :
         static_cast<std::int32_t>(KernelStatusV1::launch_failure);
}
} // namespace detail

inline ResidentKernelBinding observe(const ResidentKernelPluginV1& delegate,
                                      std::shared_ptr<const void> input,
                                      std::shared_ptr<Probe> probe) {
  if (!input || input.use_count() == 0 || !probe || probe.use_count() == 0 ||
      delegate.abi_version != kernel_plugin_abi_v1 || !delegate.validate ||
      !delegate.create || !delegate.destroy || !delegate.launch ||
      delegate.launch == &detail::launch ||
      delegate.launch == &layer0_state_probe::detail::launch)
    throw std::invalid_argument("intermediate probe requires an owned complete real Plugin");
  auto plugin = delegate;
  plugin.create = &detail::create; plugin.destroy = &detail::destroy; plugin.launch = &detail::launch;
  return {plugin, std::make_shared<const detail::Activation>(detail::Activation{delegate, input, probe})};
}
} // namespace mirage::experiments::layer0_intermediate_probe

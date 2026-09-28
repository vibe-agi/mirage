#pragma once
// Experiment-only observation at the existing v1 Plugin seam. This is NOT a
// Runtime feature or a replacement kernel. The single sequential caller owns
// pinned host storage and must drain the existing stream event before finish,
// begin/reuse, destruction, or reading the snapshot. No launch-time allocation.
#include "mirage/kernel_plugin.hpp"

#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace mirage::experiments::layer0_state_probe {
inline constexpr std::size_t snapshot_bytes = 145920;
using CopyAsync = bool (*)(void*, const void*, std::size_t, void*) noexcept;

class Probe final {
 public:
  Probe(std::span<std::byte> host, CopyAsync copy) : host_(host), copy_(copy) {
    if (host.size() != snapshot_bytes || host.data() == nullptr || copy == nullptr)
      throw std::invalid_argument("state probe needs complete pinned host storage and copy operation");
  }
  bool begin(std::uint64_t position = 0) noexcept {
    if (active_ || failed_ || position >= 128) return false;
    std::memset(host_.data(), 0, host_.size());
    active_ = true; seen_ = 0; stream_ = nullptr; session_ = 0; position_ = position;
    return true;
  }
  bool finish() noexcept {
    if (!active_ || failed_ || seen_ != 63) return false;
    active_ = false;
    return true;
  }
  bool check(const ResidentLaunchV1* request) noexcept { return visit(request, false); }
  bool capture(const ResidentLaunchV1* request) noexcept { return visit(request, true); }
  void poison() noexcept { failed_ = true; }

 private:
  enum class Source { input, output, state };
  struct Rule {
    const char* operation;
    const char* kernel;
    Source source;
    std::size_t index, offset, bytes;
    ScalarType dtype;
    std::uint32_t rank;
    std::int64_t shape[4], strides[4];
  };
  inline static constexpr Rule rules_[]{
      {"layer.0.input_residual_rmsnorm", "glm_moe_dsa.initialize_residual_rmsnorm.v1",
       Source::input,0,0,12288,ScalarType::bf16,2,{1,6144},{6144,1}},
      {"layer.0.dense_swiglu", "glm_moe_dsa.fp8_dense_swiglu.v1",
       Source::output,0,12288,12288,ScalarType::bf16,2,{1,6144},{6144,1}},
      {"layer.0.post_attention_residual_rmsnorm", "glm_moe_dsa.post_attention_residual_rmsnorm.v1",
       Source::state,0,24576,12288,ScalarType::bf16,2,{1,6144},{6144,1}},
      {"layer.0.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1",
       Source::state,0,36864,83968,ScalarType::uint8,3,{2,64,656},{41984,656,1}},
      {"layer.0.norm_rope_cache", "glm_moe_dsa.fused_norm_rope_cache.v1",
       Source::state,1,120832,16896,ScalarType::uint8,3,{2,64,132},{8448,132,1}},
      {"layer.0.indexer_topk", "glm_moe_dsa.sparse_indexer_topk.v1",
       Source::output,0,137728,8192,ScalarType::int32,2,{1,2048},{2048,1}}};
  bool fail() noexcept { failed_ = true; return false; }
  bool visit(const ResidentLaunchV1* request, bool enqueue) noexcept {
    if (!active_ || failed_ || !request || !request->descriptor ||
        !request->descriptor->operation_id || !request->descriptor->kernel_id ||
        request->tokens != 1 || request->position != position_ || !request->stream ||
        (stream_ && (stream_ != request->stream || session_ != request->session_id)))
      return fail();
    const auto& node = *request->descriptor;
    for (std::size_t i = 0; i < std::size(rules_); ++i) {
      const auto& rule = rules_[i];
      if (std::strcmp(node.operation_id, rule.operation) != 0) continue;
      if ((seen_ & (1U << i)) || std::strcmp(node.kernel_id, rule.kernel) != 0)
        return fail();
      const auto* views = rule.source == Source::input ? node.inputs :
                          rule.source == Source::output ? node.outputs : node.mutable_state;
      const auto count = rule.source == Source::input ? node.input_count :
                         rule.source == Source::output ? node.output_count : node.mutable_state_count;
      const void* pointer = nullptr;
      if (!views || rule.index >= count) return fail();
      if (rule.source == Source::input && request->inputs) pointer = request->inputs[rule.index];
      if (rule.source == Source::output && request->outputs) pointer = request->outputs[rule.index];
      if (rule.source == Source::state && request->mutable_state) pointer = request->mutable_state[rule.index];
      const auto& view = views[rule.index];
      if (!pointer || reinterpret_cast<std::uintptr_t>(pointer) >
              std::numeric_limits<std::uintptr_t>::max() - rule.bytes ||
          view.bytes != rule.bytes || view.dtype != rule.dtype || view.rank != rule.rank)
        return fail();
      for (std::size_t axis = 0; axis < 4; ++axis)
        if (view.shape[axis] != rule.shape[axis] || view.element_strides[axis] != rule.strides[axis])
          return fail();
      if (enqueue) {
        if (!copy_(host_.data()+rule.offset, pointer, rule.bytes, request->stream)) return fail();
        seen_ |= 1U << i;
      }
    }
    if (enqueue) { stream_ = request->stream; session_ = request->session_id; }
    return true;
  }
  std::span<std::byte> host_;
  CopyAsync copy_;
  bool active_{}, failed_{};
  unsigned seen_{};
  void* stream_{};
  std::uint64_t session_{}, position_{};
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
    if (reason) *reason = "invalid experiment observer activation";
    return nullptr;
  }
  try {
    auto instance = std::make_unique<Instance>(Instance{*input, nullptr});
    instance->delegate = input->delegate.create(input->input.get(), nodes, count, reason);
    return instance->delegate ? instance.release() : nullptr;
  } catch (...) {
    if (reason) *reason = "cannot create experiment observer";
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
  if (!input || !probe || !delegate.validate || !delegate.create ||
      !delegate.destroy || !delegate.launch)
    throw std::invalid_argument("state probe requires a complete real Plugin");
  auto plugin = delegate;
  plugin.create = &detail::create; plugin.destroy = &detail::destroy; plugin.launch = &detail::launch;
  return {plugin, std::make_shared<const detail::Activation>(detail::Activation{delegate, input, probe})};
}
} // namespace mirage::experiments::layer0_state_probe

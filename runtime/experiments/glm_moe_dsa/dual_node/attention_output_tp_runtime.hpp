#pragma once

#include "mirage/kernel_plugin.hpp"
#include "transport.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Private layer-bounded experiment. The ordinary full O-projection descriptor
// remains the Package/Runtime contract; only activation selects this TP2
// implementation instead of the production enqueue-only Plugin.
struct AttentionOutputTpActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path half_cubin_path, quant_cubin_path, key_path;
  expert_transport::Digest half_cubin_sha256{}, quant_cubin_sha256{};
  expert_transport::Digest deployment{}, connection{};
  std::uint32_t first_layer{};
  std::uint32_t layer_count{1};
};

struct AttentionOutputTpWorkerInput final {
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path half_cubin_path, quant_cubin_path, key_path;
  std::filesystem::path rank1_weight_path, rank1_scale_path;
  expert_transport::Digest half_cubin_sha256{}, quant_cubin_sha256{};
  expert_transport::Digest deployment{}, connection{};
  expert_transport::Digest rank1_weight_sha256{}, rank1_scale_sha256{};
  std::uint32_t first_layer{};
  std::uint32_t layer_count{1};
};

[[nodiscard]] const ResidentKernelPluginV1&
attention_output_tp_plugin() noexcept;

int run_attention_output_tp_worker(const AttentionOutputTpWorkerInput&);

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

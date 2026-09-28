#pragma once

#include "mirage/kernel_plugin.hpp"
#include "transport.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace mirage::experiments::glm_moe_dsa::dual_node {

// Private fixed-shape decision gate. The Package keeps the complete LM-head
// descriptor; only activation selects this exact vocabulary-row TP2 bridge.
struct LmHeadTpActivationInput final {
  void* expected_context{};
  std::shared_ptr<const void> context_owner;
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path key_path;
  expert_transport::Digest deployment{}, connection{};
};

struct LmHeadTpWorkerInput final {
  std::string local_ip, peer_ip;
  std::uint16_t port{};
  std::filesystem::path key_path, rank1_weight_path;
  expert_transport::Digest deployment{}, connection{};
  expert_transport::Digest rank1_weight_sha256{};
};

[[nodiscard]] const ResidentKernelPluginV1& lm_head_tp_plugin() noexcept;

int run_lm_head_tp_worker(const LmHeadTpWorkerInput&);

}  // namespace mirage::experiments::glm_moe_dsa::dual_node

#pragma once

#include "model_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime {

namespace candidate = mirage::model_runtime_candidate;

struct ResidentOffsetsV1 {
  std::size_t router_weight{0};
  std::size_t router_correction_bias{0};
  std::size_t shared_gate_up_weight{0};
  std::size_t shared_gate_up_inverse_scale{0};
  std::size_t shared_down_weight{0};
  std::size_t shared_down_inverse_scale{0};
};

// Test-only injection for the handwritten synthetic Plan below. Official
// acceptance loads the authenticated Adapter extraction with load_bridge_plan.
struct SyntheticActivationV1 {
  candidate::ResidentImage resident;
  ResidentOffsetsV1 resident_offsets;
  std::shared_ptr<candidate::ExecutionPlatform> platform;
  std::shared_ptr<candidate::ExpertStorePort> expert_store;
  std::size_t max_sessions{1};
  std::uint64_t max_positions{2};
};

struct ContentAddressedFfnInputV1 {
  std::span<const std::byte> bf16_payload;
  std::string_view sha256;
};

class FixtureTransferPort {
 public:
  virtual ~FixtureTransferPort() = default;
  // Verify source against expected_sha256 before the first destination write.
  // The Bridge itself never opens or parses a fixture artifact online.
  // Return only after the upload is complete: source may be released and a
  // different, nonblocking Session stream may immediately read destination.
  virtual void upload_verified(candidate::BufferView destination,
                               std::span<const std::byte> source,
                               std::string_view expected_sha256) = 0;
  // Return only after destination contains the complete tensor payload.
  virtual void download(candidate::BufferView source,
                        std::span<std::byte> destination) = 0;
};

// Synthetic regression only: this handwritten Plan is not official evidence.
[[nodiscard]] candidate::ActivatedModel make_synthetic_layer3_bridge_model(
    candidate::ResidentImage resident, ResidentOffsetsV1 offsets,
    std::size_t max_sessions, std::uint64_t max_positions);

[[nodiscard]] std::unique_ptr<candidate::ModelRuntime>
activate_synthetic_layer3_bridge(SyntheticActivationV1 activation,
                                 KernelRegistry& kernels);

void inject_ffn_input(candidate::ModelSession& session,
                      ContentAddressedFfnInputV1 fixture,
                      FixtureTransferPort& transfer);

void read_ffn_output(candidate::ModelSession& session,
                     std::span<std::byte> bf16_payload,
                     FixtureTransferPort& transfer);

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime

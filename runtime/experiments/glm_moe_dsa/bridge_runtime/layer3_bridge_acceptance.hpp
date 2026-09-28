#pragma once

#include "layer3_bridge_runtime.hpp"

#include <array>
#include <filesystem>
#include <functional>
#include <string>

namespace mirage::experiments::glm_moe_dsa::bridge_runtime::acceptance {

// Acceptance-only, activation-owned storage. A native observer enqueues a
// read-only copy after w2 and before add_routed on the same stream. Runtime
// drains before reading it. capture() is the already-completed transfer helper;
// an enqueue-only native observer must not synchronize through that helper.
struct SharedOutputCaptureV1 {
  std::array<std::uint16_t, 6144> output{};
  std::size_t captures{0};

  void capture(candidate::BufferView source, FixtureTransferPort& transfer);
};

// Acceptance-only evidence. These are observations, never Router inputs.
struct StepEvidenceV1 {
  std::array<ExpertKey, 8> demand{};
  std::size_t demand_count{0};
  std::array<std::uint32_t, 8> route_ids{};
  std::array<float, 8> route_weights{};
  std::array<std::uint16_t, 6144> routed_output{};
  std::array<std::uint16_t, 6144> shared_output{};
  std::array<std::uint16_t, 6144> combined_output{};
  RuntimeSnapshot pool_after{};
};

struct ExecutionEvidenceV1 {
  RuntimeSnapshot pool_before{};
  // cold, warm, then one run after 1,000 resets.
  std::array<StepEvidenceV1, 3> steps{};
  std::size_t reserved_session_bytes{0};
  std::size_t reset_count{0};
  // Captured executions, not passed numerical/resource gates.
  std::size_t completed_steps{0};
};

// Borrowed, already authenticated artifacts from the existing Bridge fixture's
// load_fixture/load_router_fixture capture. No expectation enters the Router,
// store, or Plugin. Raw artifact scalars are little-endian I32/F32/BF16.
struct ReferenceOutputsV1 {
  std::span<const std::byte> route_ids;
  std::span<const std::byte> route_weights;
  std::span<const std::byte> routed_output;
  std::span<const std::byte> shared_output;
  std::span<const std::byte> combined_output;
};

struct NumericalEvidenceV1 {
  double cosine{0};
  double normalized_rmse{0};
  double max_abs{0};
  std::size_t exact_elements{0};
};

struct StepNumericalEvidenceV1 {
  NumericalEvidenceV1 route_weights;
  NumericalEvidenceV1 routed_output;
  NumericalEvidenceV1 shared_output;
  NumericalEvidenceV1 combined_output;
};

// Official acceptance must call this after run, before publishing success.
// All three steps need exact ordered route IDs and finite floating outputs at
// cosine >= 0.9999, normalized RMSE <= 0.01; Router weights additionally require
// nonzero norms and max_abs <= 2e-6, preserving the standalone Router gate.
// No configurable tolerance or math Oracle lives here: only comparisons with
// authenticated upstream artifacts.
[[nodiscard]] std::array<StepNumericalEvidenceV1, 3> verify_reference(
    const ExecutionEvidenceV1& evidence, const ReferenceOutputsV1& reference);

using PoolSnapshotV1 = std::function<RuntimeSnapshot()>;

struct RunInputV1 {
  // Official callers load the extracted Adapter Plan. Synthetic tests may pass
  // their synthetic model; neither case causes acceptance to construct a Plan.
  candidate::ActivatedModel model;
  std::shared_ptr<candidate::ExecutionPlatform> platform;
  std::shared_ptr<candidate::ExpertStorePort> expert_store;
  ContentAddressedFfnInputV1 input;
  std::shared_ptr<SharedOutputCaptureV1> shared_output;
};

struct DemandDiagnosticV1 {
  std::array<ExpertKey, 8> demand{};
  std::size_t demand_count{0};
  std::size_t step{0};
  bool reached_acquire{false};
};

// Uses the same four-node Plan as production. The observer delegates all
// acquisition/launch/release work to input.expert_store, and copies only
// completed tensors through transfer. It does not choose or rewrite a route.
// On failure, completed_evidence retains only the completed prefix (bounded by
// completed_steps); a captured step is not a passed step. Snapshot io_mode is
// borrowed from pool_snapshot and must remain valid while evidence is consumed.
[[nodiscard]] ExecutionEvidenceV1 run(
    RunInputV1 input, KernelRegistry& kernels, FixtureTransferPort& transfer,
    const PoolSnapshotV1& pool_snapshot,
    DemandDiagnosticV1* failure_diagnostic = nullptr,
    ExecutionEvidenceV1* completed_evidence = nullptr);

}  // namespace mirage::experiments::glm_moe_dsa::bridge_runtime::acceptance

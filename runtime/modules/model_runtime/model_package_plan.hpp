#pragma once

#include "activated_model.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

namespace mirage::model_runtime_candidate {

using ExpertPoolKey = std::pair<std::string, std::string>;

// Activation-only projection, not an online model/parser dependency. The
// caller verifies the package identity tree and retains the source file FDs.
// This function validates the serialized descriptors and their Resident view
// closure, preserving declared order and the index's physical offsets. The
// resulting Plan still passes ModelRuntime's graph/Plugin admission before any
// session can run. Pool order is the order of the caller's ExpertStore vector.
// `shared`: operands the Plan borrows from another Package (the root index's
// shared_operands): each must be a Plan operand absent from the Resident
// index whose descriptor equals the binding's; every binding must be used.
[[nodiscard]] PlanSpec project_model_plan(
    const nlohmann::json& plan, const nlohmann::json& resident_index,
    std::span<const ExpertPoolKey> pools, std::size_t max_sessions,
    std::uint64_t max_positions,
    std::span<const SharedOperandBinding> shared = {});

// Compatibility entry point for callers that require schema 1 exclusively.
[[nodiscard]] PlanSpec project_model_plan_v1(
    const nlohmann::json& plan, const nlohmann::json& resident_index,
    std::span<const ExpertPoolKey> pools, std::size_t max_sessions,
    std::uint64_t max_positions);

}  // namespace mirage::model_runtime_candidate

// Public allocation-bound seam only. No PackageRuntime substitute or CUDA run.
#include "resident_decode_store.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace m = mirage::model_runtime_candidate;
namespace gpu = m::cuda;
namespace {
void require(bool value, const char* why) {
  if (!value) throw std::runtime_error(why);
}
template<class Function>
void rejected(Function function, m::ExpertStoreErrorCode code) {
  try { function(); }
  catch (const m::ExpertStoreError& error) {
    require(error.code() == code, "wrong allocation-bound error category");
    return;
  }
  throw std::runtime_error("invalid resident-store Plan/selection was accepted");
}
m::PlanSpec plan() {
  m::PlanSpec result;
  result.target_sm = "sm_fixture";
  result.max_sessions = 2;
  result.max_positions = 16;
  result.buffers.push_back({"activation", m::BufferStorage::scratch, mirage::ScalarType::int32,
                           1, {2}, {1}, 8, 4, 0, 2});
  for (std::size_t index = 0; index != 2; ++index) {
    result.nodes.push_back({"expert-" + std::to_string(index), m::NodeKind::routed_expert,
        "operation-" + std::to_string(index), "fixture.routed", {}, {0}, {0}, {}, {}, 32, 16});
    result.routed_domains.push_back({"domain-" + std::to_string(index), static_cast<std::uint32_t>(index),
        0, index, 0, 0, 3, 2, 1, "fixture.routed", "fixture.quantization", 0});
  }
  return result;
}
}
int main() {
  try {
    const auto source = plan();
    constexpr std::array<std::size_t, 1> one{0};
    constexpr std::array<std::size_t, 2> both{0, 1};
    const auto small = gpu::resident_decode_store_allocation_bound(source, 0, both, 1024);
    const auto large = gpu::resident_decode_store_allocation_bound(source, 0, both, 2048);
    require(small > 2048 && large - small == 2048,
            "both Window budgets plus actual wrapper/status payloads must be reserved");
    require(gpu::resident_decode_store_allocation_bound(source, 0, one, 1024) < small,
            "unselected domains must not reserve a native Window");
    const auto unsupported = m::ExpertStoreErrorCode::unsupported_contract;
    const auto exhausted = m::ExpertStoreErrorCode::resource_exhausted;
    rejected([&] { constexpr std::array<std::size_t, 2> duplicate{0, 0};
      (void)gpu::resident_decode_store_allocation_bound(source, 0, duplicate, 1024); }, unsupported);
    rejected([&] { constexpr std::array<std::size_t, 1> outside{2};
      (void)gpu::resident_decode_store_allocation_bound(source, 0, outside, 1024); }, unsupported);
    rejected([&] { (void)gpu::resident_decode_store_allocation_bound(source, 1, one, 1024); }, unsupported);
    rejected([&] { (void)gpu::resident_decode_store_allocation_bound(source, 0, one, 0); }, exhausted);
    rejected([&] { (void)gpu::resident_decode_store_allocation_bound(
      source, 0, both, std::numeric_limits<std::size_t>::max()); }, exhausted);
    auto invalid = source;
    invalid.max_sessions = std::numeric_limits<std::size_t>::max();
    rejected([&] { (void)gpu::resident_decode_store_allocation_bound(invalid, 0, one, 1024); }, exhausted);
    invalid = source;
    invalid.nodes[1].inputs[0] = 7;
    rejected([&] { (void)gpu::resident_decode_store_allocation_bound(invalid, 0, one, 1024); }, unsupported);
    std::cout << "Resident decode-store allocation-bound contract: PASS (no CUDA execution)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

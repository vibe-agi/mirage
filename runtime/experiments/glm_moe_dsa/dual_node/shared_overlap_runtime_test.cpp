#include "shared_overlap_runtime.hpp"

#include "mirage/backends/glm_moe_dsa_resident/contract.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace t = mirage::experiments::glm_moe_dsa::dual_node;
namespace n = mirage::backends::glm_moe_dsa_resident;
using mirage::ResidentOperandDescriptorV1;
using mirage::ResidentNodeDescriptorV1;
using mirage::RuntimeTensorDescriptorV1;
using mirage::ScalarType;

namespace {

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

const void* pointer(const std::uintptr_t value) {
  return reinterpret_cast<const void*>(value);
}

struct DescriptorFixture final {
  std::array<RuntimeTensorDescriptorV1, 2> inputs{{
      {"hidden", 12'288, ScalarType::bf16, 2, {1, 6'144}, {6'144, 1}},
      {"routed", 12'288, ScalarType::bf16, 2, {1, 6'144}, {6'144, 1}},
  }};
  std::array<RuntimeTensorDescriptorV1, 1> outputs{{
      {"output", 12'288, ScalarType::bf16, 2, {1, 6'144}, {6'144, 1}},
  }};
  std::array<ResidentOperandDescriptorV1, 4> weights{{
      {"w13", 0, 25'165'824, ScalarType::fp8_e4m3, 2,
       {4'096, 6'144}, {6'144, 1}},
      {"w13_scale", 25'165'824, 196'608, ScalarType::int32, 2,
       {4'096, 12}, {1, 4'096}},
      {"w2", 25'362'432, 12'582'912, ScalarType::fp8_e4m3, 2,
       {6'144, 2'048}, {2'048, 1}},
      {"w2_scale", 37'945'344, 98'304, ScalarType::int32, 2,
       {6'144, 4}, {1, 6'144}},
  }};
  ResidentNodeDescriptorV1 node{
      "model.layers.3.shared", n::shared_expert_kernel_id, n::target_sm,
      16'896, 256, inputs.data(), inputs.size(), outputs.data(), outputs.size(),
      nullptr, 0, weights.data(), weights.size()};
};

t::SharedOverlapTicket ticket(const std::uint64_t session,
                              const std::uint64_t position,
                              const std::uintptr_t hidden = 0x1000,
                              const std::uintptr_t stream = 0x9000,
                              const std::uint32_t layer = 3) {
  return {session, position, layer, pointer(hidden),
          reinterpret_cast<void*>(stream)};
}

t::detail::SharedOverlapProtocol::Weights weights(
    const std::uintptr_t first = 0x2000) {
  return {pointer(first), pointer(first + 0x1000), pointer(first + 0x2000),
          pointer(first + 0x3000)};
}

void descriptor_is_an_exact_replacement() {
  DescriptorFixture fixture;
  const auto& plugin = t::shared_overlap_plugin();
  const char* reason = "stale";
  require(plugin.abi_version == mirage::kernel_plugin_abi_v1 &&
              plugin.kernel_count == 1 &&
              std::string(plugin.kernel_ids[0]) == n::shared_expert_kernel_id &&
              plugin.validate(&fixture.node, &reason) && reason == nullptr,
          "replacement Plugin changed the frozen shared descriptor");
  auto bad = fixture.node;
  bad.workspace_bytes = 0;
  require(!plugin.validate(&bad, &reason) && reason != nullptr,
          "replacement Plugin admitted a split/new Plan descriptor");
}

void baseline_then_overlap_join_is_ordered() {
  t::detail::SharedOverlapProtocol protocol(78);
  const auto first = ticket(1, 0);
  const auto second = ticket(1, 1);
  const auto resident = weights();
  require(protocol.begin(first) == t::detail::SharedBeginAction::cold_noop,
          "cold begin must not invent uncached resident pointers");
  require(protocol.launch(first, resident) ==
              t::detail::SharedLaunchAction::baseline &&
              protocol.complete_baseline(resident) && protocol.ready(),
          "first shared launch did not establish the verified cache");
  require(protocol.begin(second) == t::detail::SharedBeginAction::compute &&
              protocol.complete_begin() &&
              protocol.launch(second, resident) ==
                  t::detail::SharedLaunchAction::join &&
              protocol.complete_join() && protocol.ready(),
          "cached shared compute did not follow begin -> pending -> join");
  protocol.finish();
  protocol.finish();
  require(protocol.finished() &&
              protocol.begin(ticket(1, 2)) ==
                  t::detail::SharedBeginAction::reject &&
              protocol.finished(),
          "finish was not idempotent and terminal");
}

void identity_or_order_error_is_sticky() {
  const auto resident = weights();
  for (unsigned mismatch = 0; mismatch != 4; ++mismatch) {
    t::detail::SharedOverlapProtocol protocol(78);
    const auto first = ticket(2, 0);
    require(protocol.begin(first) == t::detail::SharedBeginAction::cold_noop &&
                protocol.launch(first, resident) ==
                t::detail::SharedLaunchAction::baseline &&
                protocol.complete_baseline(resident),
            "failure fixture baseline failed");
    const auto expected = ticket(2, 1);
    require(protocol.begin(expected) == t::detail::SharedBeginAction::compute &&
                protocol.complete_begin(),
            "failure fixture begin failed");
    auto actual = expected;
    if (mismatch == 0) ++actual.session_id;
    if (mismatch == 1) ++actual.position;
    if (mismatch == 2) actual.hidden = pointer(0x4000);
    if (mismatch == 3) actual.stream = reinterpret_cast<void*>(0xa000);
    require(protocol.launch(actual, resident) ==
                t::detail::SharedLaunchAction::reject &&
                protocol.poisoned() &&
                protocol.begin(expected) ==
                    t::detail::SharedBeginAction::reject &&
                protocol.poisoned(),
            "ticket mismatch did not fail closed");
  }

  t::detail::SharedOverlapProtocol duplicate(78);
  require(duplicate.begin(ticket(3, 0)) ==
              t::detail::SharedBeginAction::cold_noop &&
              duplicate.launch(ticket(3, 0), resident) ==
              t::detail::SharedLaunchAction::baseline &&
              duplicate.complete_baseline(resident) &&
              duplicate.begin(ticket(3, 1)) ==
                  t::detail::SharedBeginAction::compute &&
              duplicate.begin(ticket(3, 1)) ==
                  t::detail::SharedBeginAction::reject &&
              duplicate.poisoned(),
          "duplicate in-flight begin was not sticky-failed");

  t::detail::SharedOverlapProtocol changed_weight(78);
  require(changed_weight.begin(ticket(4, 0)) ==
              t::detail::SharedBeginAction::cold_noop &&
              changed_weight.launch(ticket(4, 0), resident) ==
              t::detail::SharedLaunchAction::baseline &&
              changed_weight.complete_baseline(resident) &&
              changed_weight.begin(ticket(4, 1)) ==
                  t::detail::SharedBeginAction::compute &&
              changed_weight.complete_begin() &&
              changed_weight.launch(ticket(4, 1), weights(0x8000)) ==
                  t::detail::SharedLaunchAction::reject &&
              changed_weight.poisoned(),
          "resident pointer substitution was not rejected");
}

void layer_caches_are_independent_and_bounded() {
  t::detail::SharedOverlapProtocol protocol(78);
  const auto layer3 = ticket(5, 0);
  const auto layer4 = ticket(5, 0, 0x1100, 0x9000, 4);
  const auto w3 = weights(0x2000);
  const auto w4 = weights(0x8000);
  require(protocol.begin(layer3) == t::detail::SharedBeginAction::cold_noop &&
              protocol.launch(layer3, w3) ==
                  t::detail::SharedLaunchAction::baseline &&
              protocol.complete_baseline(w3) &&
              protocol.begin(layer4) == t::detail::SharedBeginAction::cold_noop &&
              protocol.launch(layer4, w4) ==
                  t::detail::SharedLaunchAction::baseline &&
              protocol.complete_baseline(w4),
          "two layers did not establish independent Resident caches");
  const auto layer3_next = ticket(5, 1);
  require(protocol.begin(layer3_next) ==
                  t::detail::SharedBeginAction::compute &&
              protocol.weights(3) == w3 && protocol.complete_begin() &&
              protocol.launch(layer3_next, w3) ==
                  t::detail::SharedLaunchAction::join &&
              protocol.complete_join(),
          "layer 3 did not reuse only its own Resident cache");
  const auto layer4_next = ticket(5, 1, 0x1100, 0x9000, 4);
  require(protocol.begin(layer4_next) ==
                  t::detail::SharedBeginAction::compute &&
              protocol.weights(4) == w4 && protocol.complete_begin() &&
              protocol.launch(layer4_next, w4) ==
                  t::detail::SharedLaunchAction::join &&
              protocol.complete_join(),
          "layer 4 did not reuse only its own Resident cache");

  t::detail::SharedOverlapProtocol bounded(4);
  require(bounded.begin(ticket(6, 0, 0x1000, 0x9000, 4)) ==
                  t::detail::SharedBeginAction::reject &&
              bounded.poisoned(),
          "out-of-range layer did not fail closed");
}

}  // namespace

int main() {
  try {
    descriptor_is_an_exact_replacement();
    baseline_then_overlap_join_is_ordered();
    identity_or_order_error_is_sticky();
    layer_caches_are_independent_and_bounded();
    std::cout << "shared overlap contract tests passed (no CUDA execution)\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

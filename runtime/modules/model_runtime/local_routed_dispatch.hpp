#pragma once

#include "runtime_ports.hpp"

#include <algorithm>
#include <limits>

namespace mirage::model_runtime_candidate {

// Shared by the actual PackageRuntime adapter and its synthetic test stores.
// This is deliberately the local-only path: the final launch still goes
// through the real Lease Set's generation/capability checks. Cleanup belongs
// to ModelRuntime (quiesce before release), including any exception here.
template <class LocalStore>
void dispatch_local_routed(LocalStore& store, std::size_t session_slot,
                           const RoutedDispatch& request,
                           const std::atomic_bool& cancelled) {
  constexpr auto absent = std::numeric_limits<std::size_t>::max();
  const auto fail = [](const char* reason) {
    throw ExpertStoreError(ExpertStoreErrorCode::stale_generation, reason);
  };
  const auto& launch = request.launch;
  if (!launch.descriptor || !request.domain || !launch.tokens ||
      !request.domain->top_k || !request.domain->expert_count ||
      launch.tokens > absent / request.domain->top_k ||
      request.route_ids.size() != launch.tokens * request.domain->top_k ||
      request.binding_scratch.size() < request.route_ids.size() ||
      request.lookup_scratch.size() < request.domain->expert_count ||
      request.demand.empty() || request.demand.size() > request.route_ids.size()) {
    fail("local routed dispatch capacity differs");
  }
  const auto& domain = *request.domain;
  const auto end = static_cast<std::uint64_t>(domain.expert_id_start) + domain.expert_count;
  const auto relative = [&](std::uint32_t id) -> std::size_t {
    if (id < domain.expert_id_start || id >= end)
      fail("Expert is outside the routed domain");
    return static_cast<std::size_t>(id - domain.expert_id_start);
  };
  // Validate every index before using caller-provided spans or acquiring pages.
  for (auto id : request.route_ids) static_cast<void>(relative(id));
  auto lookup = request.lookup_scratch.first(domain.expert_count);
  std::fill(lookup.begin(), lookup.end(), absent);
  for (std::size_t i = 0; i < request.demand.size(); ++i) {
    const auto key = request.demand[i];
    const auto at = relative(key.expert_id);
    if (key.layer_id != domain.layer_id || lookup[at] != absent)
      fail("local dispatch demand is not unique in its domain");
    lookup[at] = i;
  }
  for (auto id : request.route_ids)
    if (lookup[relative(id)] == absent) fail("route has no stable-unique demand");

  store.acquire(session_slot, request.demand, cancelled);
  const auto leased = store.experts(session_slot);
  if (leased.size() != request.demand.size())
    fail("Expert store returned an incomplete Lease Set");
  const auto contract = store.contract();
  std::fill(lookup.begin(), lookup.end(), absent);
  for (std::size_t i = 0; i < leased.size(); ++i) {
    const auto& expert = leased[i];
    const auto at = relative(expert.key.expert_id);
    if (expert.key.layer_id != domain.layer_id || lookup[at] != absent)
      fail("Expert store returned an out-of-domain or duplicate Lease");
    lookup[at] = i;
  }
  for (const auto key : request.demand) {
    const auto i = lookup[relative(key.expert_id)];
    if (i == absent || leased[i].key != key)
      fail("Expert store Lease Set differs from stable-unique demand");
  }
  for (std::size_t route = 0; route < request.route_ids.size(); ++route) {
    const auto i = lookup[relative(request.route_ids[route])];
    if (i == absent) fail("route snapshot has no acquired Lease");
    const auto& match = leased[i];
    if (!match.device_block || !match.generation || match.block_bytes != contract.block_bytes ||
        (contract.block_alignment && reinterpret_cast<std::uintptr_t>(match.device_block) %
                                         contract.block_alignment != 0))
      fail("Expert store returned an invalid direct Block binding");
    request.binding_scratch[route] = {
        match.key.layer_id, match.key.expert_id, match.page_index,
        match.generation, match.device_block, match.block_bytes};
  }
  const RoutedExpertLaunchV1 local{
      launch.descriptor, request.domain, request.binding_scratch.data(), request.route_ids.size(),
      launch.inputs, launch.outputs, launch.mutable_state, launch.resident_operands,
      launch.workspace, request.workspace_bytes, launch.tokens, launch.session_id,
      launch.position, launch.stream};
  store.launch_routed(session_slot, local);
}

}  // namespace mirage::model_runtime_candidate

#include "package_runtime_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

// This executable intentionally supplies a small, ABI-real PackageRuntime
// implementation.  Linking and invoking PackageRuntimeExpertStore then forces
// the adapter object out of the candidate static archive and verifies every
// error translation without pulling the CUDA data plane into this host test.
namespace mirage::detail {

struct RuntimeState {
  ExpertPoolRuntimeContractV1 contract{
      "test.kernel.expert", "sm_test", "test.quantization", 64, 64, 32, 4,
      true};
  RuntimeSnapshot snapshot{};
  alignas(64) std::array<std::byte, 8 * 64> blocks{};
  std::array<LeasedExpert, 8> experts{};
  std::array<ExpertKey, 8> acquired_demand{};
  void (*edit_lease)(RuntimeState&){nullptr};
  RoutedExpertLaunchV1 last_launch{};
  std::array<RoutedExpertBindingV1, 8> launched_bindings{};
  std::size_t expert_count{0};
  bool lease_active{false};
  bool shutting_down{false};
  std::optional<RuntimeErrorCode> validate_error;
  std::optional<RuntimeErrorCode> acquire_error;
  std::optional<RuntimeErrorCode> launch_error;
  std::size_t validations{0};
  std::size_t acquisitions{0};
  std::size_t launches{0};
  std::size_t releases{0};
  std::size_t shutdowns{0};
  std::size_t prewarm_starts{0};
};

std::shared_ptr<RuntimeState> activated_state;

}  // namespace mirage::detail

namespace mirage {

RuntimeError::RuntimeError(const RuntimeErrorCode code, std::string message)
    : std::runtime_error(std::move(message)), code_(code) {}

PackageRuntime::PackageRuntime(
    std::shared_ptr<detail::RuntimeState> state) noexcept
    : state_(std::move(state)) {}

std::unique_ptr<PackageRuntime> PackageRuntime::activate(
    const std::filesystem::path&, KernelRegistry&) {
  auto state = std::make_shared<detail::RuntimeState>();
  state->snapshot.demand_slots = 2;
  detail::activated_state = state;
  return std::unique_ptr<PackageRuntime>(new PackageRuntime(std::move(state)));
}

PackageRuntime::~PackageRuntime() { shutdown(); }

ExpertPoolRuntimeContractV1 PackageRuntime::contract() const noexcept {
  return state_->contract;
}

void PackageRuntime::validate_routed_node(
    const ResidentNodeDescriptorV1&, const RoutedDomainDescriptorV1&) const {
  ++state_->validations;
  if (state_->validate_error.has_value()) {
    const auto code = *state_->validate_error;
    state_->validate_error.reset();
    throw RuntimeError(code, "injected validation error");
  }
}

ExpertLeaseSet PackageRuntime::acquire_set(
    const std::span<const ExpertKey> demand, const ExpertAdmission) {
  ++state_->acquisitions;
  if (state_->acquire_error.has_value()) {
    const auto code = *state_->acquire_error;
    state_->acquire_error.reset();
    throw RuntimeError(code, "injected acquisition error");
  }
  if (state_->shutting_down) {
    throw RuntimeError(RuntimeErrorCode::shutting_down,
                       "fake PackageRuntime is shutting down");
  }
  if (state_->lease_active || demand.empty() ||
      demand.size() > state_->experts.size()) {
    throw RuntimeError(RuntimeErrorCode::resource_exhausted,
                       "fake demand slot is unavailable");
  }
  state_->expert_count = demand.size();
  for (std::size_t index = 0; index < demand.size(); ++index) {
    state_->acquired_demand[index] = demand[index];
    state_->experts[index] = LeasedExpert{
        demand[index], index, 1, state_->blocks.data() + index * 64, 64};
  }
  if (state_->edit_lease) state_->edit_lease(*state_);
  state_->lease_active = true;
  return ExpertLeaseSet(state_, 0);
}

// Every fake Block is resident, so the resident-only tail behaves as required.
ExpertLeaseSet PackageRuntime::acquire_set(const std::span<const ExpertKey> demand,
                                           const std::size_t,
                                           const ExpertAdmission admission) {
  return acquire_set(demand, admission);
}

RuntimeSnapshot PackageRuntime::snapshot() const { return state_->snapshot; }

void PackageRuntime::start_prewarm() { ++state_->prewarm_starts; }

void PackageRuntime::shutdown() noexcept {
  if (state_ == nullptr) return;
  state_->shutting_down = true;
  ++state_->shutdowns;
}

ExpertLeaseSet::ExpertLeaseSet(
    std::shared_ptr<detail::RuntimeState> state,
    const std::size_t demand_slot) noexcept
    : state_(std::move(state)), demand_slot_(demand_slot) {}

ExpertLeaseSet::~ExpertLeaseSet() noexcept {
  if (!empty()) {
    try {
      release();
    } catch (...) {
      std::terminate();
    }
  }
}

ExpertLeaseSet::ExpertLeaseSet(ExpertLeaseSet&& other) noexcept
    : state_(std::move(other.state_)), demand_slot_(other.demand_slot_) {}

ExpertLeaseSet& ExpertLeaseSet::operator=(ExpertLeaseSet&& other) noexcept {
  if (this != &other) {
    if (!empty()) {
      try {
        release();
      } catch (...) {
        std::terminate();
      }
    }
    state_ = std::move(other.state_);
    demand_slot_ = other.demand_slot_;
  }
  return *this;
}

std::span<const LeasedExpert> ExpertLeaseSet::experts() const noexcept {
  if (state_ == nullptr || !state_->lease_active) return {};
  return {state_->experts.data(), state_->expert_count};
}

bool ExpertLeaseSet::empty() const noexcept {
  return state_ == nullptr || !state_->lease_active;
}

void ExpertLeaseSet::launch_routed(
    const RoutedExpertLaunchV1& launch) const {
  if (empty()) {
    throw RuntimeError(RuntimeErrorCode::stale_completion,
                       "fake Lease Set is empty");
  }
  ++state_->launches;
  if (launch.route_count > state_->launched_bindings.size() ||
      (launch.route_count != 0 && launch.routes == nullptr)) {
    throw RuntimeError(RuntimeErrorCode::kernel_launch_failure,
                       "fake launch capture capacity is invalid");
  }
  state_->last_launch = launch;
  for (std::size_t index = 0; index < launch.route_count; ++index)
    state_->launched_bindings[index] = launch.routes[index];
  if (state_->launch_error.has_value()) {
    const auto code = *state_->launch_error;
    state_->launch_error.reset();
    throw RuntimeError(code, "injected routed launch error");
  }
}

void ExpertLeaseSet::release() {
  if (state_ == nullptr) return;
  state_->lease_active = false;
  state_->expert_count = 0;
  ++state_->releases;
  state_.reset();
  demand_slot_ = 0;
}

}  // namespace mirage

namespace {

namespace candidate = mirage::model_runtime_candidate;

void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_store_error(Function&& function,
                         const candidate::ExpertStoreErrorCode expected,
                         const char* message) {
  try {
    function();
  } catch (const candidate::ExpertStoreError& error) {
    require(error.code() == expected, message);
    return;
  }
  throw std::runtime_error(message);
}

struct AdapterFixture {
  AdapterFixture() {
    auto runtime = mirage::PackageRuntime::activate("unused", registry);
    state = mirage::detail::activated_state;
    store = std::make_unique<candidate::PackageRuntimeExpertStore>(
        std::move(runtime), 2);
  }

  mirage::KernelRegistry registry;
  std::shared_ptr<mirage::detail::RuntimeState> state;
  std::unique_ptr<candidate::PackageRuntimeExpertStore> store;
};

void test_contract_and_delegation() {
  AdapterFixture fixture;
  const auto contract = fixture.store->contract();
  require(contract.kernel_id == "test.kernel.expert" &&
              contract.target_sm == "sm_test" &&
              contract.quantization_id == "test.quantization" &&
              contract.block_alignment == 64 && contract.block_bytes == 64 &&
              contract.workspace_bytes_per_token == 32 &&
              contract.workspace_max_tokens == 4 &&
              contract.session_capacity == 2 &&
              contract.supports_routed_launch,
          "adapter did not preserve the immutable PackageRuntime contract");

  require(fixture.state->prewarm_starts == 1,
          "adapter did not start the pool's asynchronous prewarm once");

  const mirage::ResidentNodeDescriptorV1 node{};
  const mirage::RoutedDomainDescriptorV1 domain{};
  fixture.store->validate_routed_node(node, domain);
  require(fixture.state->validations == 1,
          "adapter did not delegate routed-node validation");

  const std::array demand{mirage::ExpertKey{3, 5},
                          mirage::ExpertKey{3, 8}};
  std::atomic_bool cancelled{false};
  fixture.store->acquire(1, demand, cancelled);
  const auto experts = fixture.store->experts(1);
  require(experts.size() == demand.size() && experts[0].key == demand[0] &&
              experts[1].key == demand[1] &&
              fixture.state->acquisitions == 1,
          "adapter did not expose the PackageRuntime Lease Set");

  const mirage::RoutedExpertLaunchV1 launch{};
  fixture.store->launch_routed(1, launch);
  require(fixture.state->launches == 1,
          "adapter did not invoke route-order PackageRuntime launch");
  fixture.store->release(1);
  require(fixture.store->experts(1).empty() && fixture.state->releases == 1,
          "adapter did not release its PackageRuntime Lease Set");
  fixture.store->shutdown();
  require(fixture.state->shutdowns != 0,
          "adapter did not propagate PackageRuntime shutdown");
}

void test_runtime_error_translation() {
  using Source = mirage::RuntimeErrorCode;
  using Target = candidate::ExpertStoreErrorCode;
  const std::array cases{
      std::pair{Source::invalid_manifest, Target::unsupported_contract},
      std::pair{Source::invalid_package, Target::unsupported_contract},
      std::pair{Source::stale_binding, Target::unsupported_contract},
      std::pair{Source::incompatible_package, Target::unsupported_contract},
      std::pair{Source::unsupported_kernel, Target::unsupported_contract},
      std::pair{Source::unsupported_io, Target::unsupported_contract},
      std::pair{Source::resource_exhausted, Target::resource_exhausted},
      std::pair{Source::unavailable_expert, Target::unavailable_expert},
      std::pair{Source::io_failure, Target::io_failure},
      std::pair{Source::kernel_launch_failure, Target::launch_failure},
      std::pair{Source::stale_completion, Target::stale_generation},
      std::pair{Source::shutting_down, Target::shutting_down},
  };

  for (const auto& [source, expected] : cases) {
    AdapterFixture fixture;
    fixture.state->acquire_error = source;
    const std::array demand{mirage::ExpertKey{1, 2}};
    std::atomic_bool cancelled{false};
    require_store_error(
        [&] { fixture.store->acquire(0, demand, cancelled); }, expected,
        "PackageRuntime acquisition error translation differs");
    require(fixture.store->experts(0).empty(),
            "failed PackageRuntime acquisition published a Lease Set");
  }

  {
    AdapterFixture fixture;
    fixture.state->validate_error = Source::unsupported_kernel;
    const mirage::ResidentNodeDescriptorV1 node{};
    const mirage::RoutedDomainDescriptorV1 domain{};
    require_store_error(
        [&] { fixture.store->validate_routed_node(node, domain); },
        Target::unsupported_contract,
        "PackageRuntime validation error translation differs");
  }

  {
    AdapterFixture fixture;
    const std::array demand{mirage::ExpertKey{1, 2}};
    std::atomic_bool cancelled{false};
    fixture.store->acquire(0, demand, cancelled);
    fixture.state->launch_error = Source::stale_completion;
    const mirage::RoutedExpertLaunchV1 launch{};
    require_store_error([&] { fixture.store->launch_routed(0, launch); },
                        Target::stale_generation,
                        "PackageRuntime launch error translation differs");
    fixture.store->release(0);
  }

  {
    AdapterFixture fixture;
    const std::array demand{mirage::ExpertKey{1, 2}};
    std::atomic_bool cancelled{true};
    require_store_error(
        [&] { fixture.store->acquire(0, demand, cancelled); },
        Target::cancelled,
        "adapter-local cancellation translation differs");
    require(fixture.state->acquisitions == 0,
            "pre-cancelled acquisition reached PackageRuntime");
  }
}

// Borrowed host sentinels test argument forwarding only, not CUDA execution.
struct DispatchOperands {
  mirage::ResidentNodeDescriptorV1 node{};
  mirage::RoutedDomainDescriptorV1 domain{3, 5, 8, 2};
  std::array<std::uint32_t, 4> routes{5, 8, 8, 9};
  std::array<mirage::ExpertKey, 3> demand{{{3, 5}, {3, 8}, {3, 9}}};
  std::array<mirage::RoutedExpertBindingV1, 4> bindings{};
  std::array<std::size_t, 8> lookup{};
  alignas(64) std::array<std::byte, 6 * 64> storage{};
  std::array<const void*, 1> inputs{storage.data()};
  std::array<void*, 1> outputs{storage.data() + 64};
  std::array<void*, 1> mutable_state{storage.data() + 128};
  std::array<const void*, 1> operands{storage.data() + 192};

  candidate::RoutedDispatch request() {
    return {{&node, inputs.data(), outputs.data(), mutable_state.data(),
             operands.data(), storage.data() + 256, 2, 73, 11,
             storage.data() + 320},
            &domain, routes, demand, bindings, lookup, 64};
  }
};

void test_dispatch_restores_route_order_from_reversed_unique_leases() {
  AdapterFixture fixture;
  DispatchOperands operands;
  auto request = operands.request();
  fixture.state->edit_lease = [](mirage::detail::RuntimeState& state) {
    std::reverse(state.experts.begin(), state.experts.begin() + state.expert_count);
  };
  std::atomic_bool cancelled{false};
  candidate::ExpertStorePort& store = *fixture.store;
  store.dispatch_routed(1, request, cancelled);
  require(fixture.state->acquisitions == 1 && fixture.state->expert_count == 3 &&
              std::equal(operands.demand.begin(), operands.demand.end(),
                         fixture.state->acquired_demand.begin()) &&
              fixture.state->experts[0].key == operands.demand[2] &&
              fixture.state->experts[2].key == operands.demand[0],
          "dispatch did not acquire exactly the stable-unique demand");
  const auto& actual = fixture.state->last_launch;
  const auto& source = request.launch;
  require(fixture.state->launches == 1 && fixture.state->lease_active &&
              fixture.state->releases == 0 && actual.descriptor == source.descriptor &&
              actual.domain == request.domain && actual.routes == operands.bindings.data() &&
              actual.route_count == operands.routes.size() &&
              actual.inputs == source.inputs && actual.outputs == source.outputs &&
              actual.mutable_state == source.mutable_state &&
              actual.resident_operands == source.resident_operands &&
              actual.workspace == source.workspace && actual.workspace_bytes == 64 &&
              actual.tokens == 2 && actual.session_id == 73 && actual.position == 11 &&
              actual.stream == source.stream,
          "dispatch changed launch operands/identity or released before caller completion");
  const std::array<std::size_t, 4> pages{0, 1, 1, 2};
  for (std::size_t i = 0; i < operands.routes.size(); ++i) {
    const auto& binding = fixture.state->launched_bindings[i];
    require(binding.layer_id == 3 && binding.expert_id == operands.routes[i] &&
                binding.page_index == pages[i] && binding.expected_generation == 1 &&
                binding.device_block == fixture.state->blocks.data() + pages[i] * 64 &&
                binding.block_bytes == 64,
            "dispatch did not restore full Lease capabilities in original token route order");
  }
  store.release(1);
  store.release(1);
  require(fixture.store->experts(1).empty() && !fixture.state->lease_active &&
              fixture.state->releases == 1,
          "successful dispatch did not leave exactly one Lease for caller retirement");
}

void test_dispatch_rejects_invalid_leases_until_caller_releases() {
  using State = mirage::detail::RuntimeState;
  const std::pair<void (*)(State&), const char*> cases[]{
      {[](State& s) { --s.expert_count; }, "incomplete Lease Set was launched"},
      {[](State& s) { s.experts[1].key = s.experts[0].key; }, "duplicate Lease was launched"},
      {[](State& s) { s.experts[0].key.expert_id = 13; }, "out-of-domain Lease was launched"},
      {[](State& s) { ++s.experts[0].key.layer_id; }, "wrong-layer Lease was launched"},
      {[](State& s) { s.experts[0].key.expert_id = 10; }, "wrong in-domain key was launched"},
      {[](State& s) { s.experts[0].device_block = nullptr; }, "NULL Block was launched"},
      {[](State& s) { s.experts[0].device_block = s.blocks.data() + 1; },
       "misaligned Block was launched"},
      {[](State& s) { --s.experts[0].block_bytes; }, "wrong Block extent was launched"},
      {[](State& s) { s.experts[0].generation = 0; }, "zero-generation Lease was launched"},
  };
  for (const auto& [edit, message] : cases) {
    AdapterFixture fixture;
    DispatchOperands operands;
    const auto request = operands.request();
    std::atomic_bool cancelled{false};
    fixture.state->edit_lease = edit;
    require_store_error([&] { fixture.store->dispatch_routed(0, request, cancelled); },
                        candidate::ExpertStoreErrorCode::stale_generation, message);
    require(fixture.state->acquisitions == 1 && fixture.state->launches == 0 &&
                fixture.state->lease_active && fixture.state->releases == 0,
            "bad Lease was launched or retired before caller cleanup");
    fixture.store->release(0);
    fixture.store->release(0);
    require(!fixture.state->lease_active && fixture.store->experts(0).empty() &&
                fixture.state->releases == 1,
            "failed dispatch stranded or double-retired its Lease");
    fixture.state->edit_lease = nullptr;
    fixture.store->dispatch_routed(0, request, cancelled);
    fixture.store->release(0);
    require(fixture.state->acquisitions == 2 && fixture.state->launches == 1 &&
                fixture.state->releases == 2 && fixture.store->experts(0).empty(),
            "explicit cleanup did not make the local demand slot reusable");
  }
}

void test_dispatch_rejects_bad_capacities_and_indices_before_acquire() {
  using Data = DispatchOperands;
  using Request = candidate::RoutedDispatch;
  const std::pair<void (*)(Data&, Request&), const char*> cases[]{
      {[](Data&, Request& r) { r.binding_scratch = r.binding_scratch.first(3); },
       "short Binding scratch was accepted"},
      {[](Data&, Request& r) { r.lookup_scratch = r.lookup_scratch.first(7); },
       "short lookup scratch was accepted"},
      {[](Data&, Request& r) { r.binding_scratch = {}; }, "empty Binding scratch was accepted"},
      {[](Data&, Request& r) { r.lookup_scratch = {}; }, "empty lookup scratch was accepted"},
      {[](Data&, Request& r) { r.route_ids = r.route_ids.first(3); },
       "wrong route count was accepted"},
      {[](Data& d, Request&) { d.routes[0] = 4; }, "route below domain was accepted"},
      {[](Data& d, Request&) { d.routes[0] = 13; }, "route at domain end was accepted"},
      {[](Data& d, Request&) { d.routes[0] = std::numeric_limits<std::uint32_t>::max(); },
       "maximum uint32 route was accepted"},
      {[](Data& d, Request&) { d.demand[0].expert_id = 4; },
       "demand below domain was accepted"},
      {[](Data& d, Request&) { ++d.demand[0].layer_id; }, "wrong-layer demand was accepted"},
      {[](Data& d, Request&) { d.demand[1] = d.demand[0]; }, "duplicate demand was accepted"},
      {[](Data& d, Request&) { d.demand[2].expert_id = 10; },
       "route absent from demand was accepted"},
      {[](Data&, Request& r) { r.demand = {}; }, "empty demand was accepted"},
      {[](Data&, Request& r) { r.launch.tokens = std::numeric_limits<std::size_t>::max(); },
       "tokens times Top-K overflow was accepted"},
      {[](Data&, Request& r) { r.launch.tokens = 0; }, "zero tokens was accepted"},
      {[](Data& d, Request&) { d.domain.top_k = 0; }, "zero Top-K was accepted"},
      {[](Data& d, Request&) { d.domain.expert_count = 0; }, "empty domain was accepted"},
      {[](Data&, Request& r) { r.domain = nullptr; }, "NULL domain was accepted"},
      {[](Data&, Request& r) { r.launch.descriptor = nullptr; }, "NULL descriptor was accepted"},
  };
  for (const auto& [edit, message] : cases) {
    AdapterFixture fixture;
    DispatchOperands operands;
    auto request = operands.request();
    std::atomic_bool cancelled{false};
    edit(operands, request);
    require_store_error([&] { fixture.store->dispatch_routed(0, request, cancelled); },
                        candidate::ExpertStoreErrorCode::stale_generation, message);
    fixture.store->release(0);
    require(fixture.state->acquisitions == 0 && fixture.state->launches == 0 &&
                fixture.state->releases == 0 && fixture.store->experts(0).empty(),
            "invalid dispatch touched a PackageRuntime Lease or launch");
  }
}

}  // namespace

int main() {
  try {
    test_contract_and_delegation();
    test_runtime_error_translation();
    test_dispatch_restores_route_order_from_reversed_unique_leases();
    test_dispatch_rejects_invalid_leases_until_caller_releases();
    test_dispatch_rejects_bad_capacities_and_indices_before_acquire();
    std::cout << "mirage_package_runtime_adapter_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_package_runtime_adapter_test: FAIL: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  }
}

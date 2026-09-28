// Only the private resource experiment links these --wrap symbols. CUDA and
// libc shared-library internals, Driver allocations and new/delete are NOT a
// claimed part of this ledger. Every wrapper delegates the real call unchanged.
#include "prefix3_resource_audit.hpp"
#include "prefix3_resource_ledger.hpp"
#include "experimental/package_runtime_observation.hpp"
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace audit = mirage::experiments::prefix3_resources;
namespace experiment = mirage::model_runtime_candidate::experiment;
using Json = nlohmann::json;
namespace {
using U = std::uintptr_t;
using Kind = audit::ResourceKind;
struct PreserveErrno {
  int value{errno};
  ~PreserveErrno() { errno = value; }
};
constexpr std::size_t max_trace_bytes = 64 * 1024 * 1024;
struct Identity {
  std::uint64_t device{}, inode{}, bytes{};
  unsigned mode{};
  bool valid{};
};
Identity identity(int fd) noexcept {
  struct stat st{};
  if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) return {};
  return {static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
          static_cast<std::uint64_t>(st.st_size), st.st_mode, true};
}
bool same(Identity a, Identity b) noexcept {
  return a.valid && b.valid && a.device == b.device && a.inode == b.inode &&
         a.bytes == b.bytes && a.mode == b.mode;
}
struct Read {
  std::uint64_t order{};
  std::size_t step{};
  int fd{}, flags{}, error{};
  std::int64_t offset{}, result{};
  std::size_t requested{};
  U buffer{};
  Identity file{};
};
struct Closed {
  std::uint64_t order{};
  int fd{}, result{}, error{};
  bool via_fclose{};
  Identity file{};
};
struct Store {
  std::uint64_t order{};
  experiment::StoreObservation stage{};
  U owner{};
  std::size_t slot{}, step{}, count{}, reads{};
  bool empty{}, direct{};
  mirage::RuntimeSnapshot pool{};
  mirage::DemandMetrics metrics{};
  std::vector<mirage::LeasedExpert> experts;
  std::vector<mirage::FaultReadMetric> faults;
};
struct Launch {
  std::uint64_t before{}, returned{}, recorded{}, completed{}, session{}, position{};
  U stream{}, event{}, store{};
  std::size_t slot{}, count{};
  int result{};
  std::vector<mirage::RoutedExpertBindingV1> routes;
};
struct StateData {
  explicit StateData(audit::TraceSchedule value) : schedule(value) {
    // Validate the schedule even if activation fails before a pool is created.
    static_cast<void>(audit::trace_limits(schedule, 1, 1));
  }
  std::mutex mutex;
  std::atomic_bool failed{false};
  std::array<audit::ResourceRecord, 128> resource_storage{};
  audit::DirectResources resources{resource_storage};
  audit::TraceSchedule schedule;
  audit::TraceLimits limits{};
  std::vector<Read> reads;
  std::vector<Closed> closed;
  std::vector<Store> stores;
  std::vector<Launch> launches;
  std::size_t trace_payload_bytes{};
  bool prepared{};
  std::size_t read_count{}, close_count{}, store_count{}, launch_count{};
  std::uint64_t order{};
  U owner{};
  std::size_t slot{}, resource_count_at_step{};
  std::size_t steps{}, completed_steps{}, releases_in_step{};
  bool in_step{}, acquired{}, pending{};
  std::uint64_t next() noexcept {
    if (order == std::numeric_limits<std::uint64_t>::max()) { failed = true; return 0; }
    return ++order;
  }
  bool healthy() const noexcept { return !failed.load() && resources.healthy(); }
  void prepare(const mirage::RuntimeSnapshot& pool) {
    if (prepared || owner || pool.packages != 1 || !pool.expert_pages ||
        pool.arena_slots > pool.expert_pages) throw std::invalid_argument("resource pool observation differs");
    const auto sizes = audit::trace_limits(schedule, pool.arena_slots, pool.open_files);
    // Include row and nested capability storage in this private payload cap.
    // This is not allocator/whole-process or 96 GiB accounting.
    std::size_t bytes = sizeof(StateData);
    auto charge = [&](std::size_t count, std::size_t width) {
      if (bytes > max_trace_bytes || count > (max_trace_bytes - bytes) / width)
        throw std::length_error("resource trace exceeds its private host budget");
      bytes += count * width;
    };
    charge(sizes.reads, sizeof(Read)); charge(sizes.closed_fds, sizeof(Closed));
    charge(sizes.stores, sizeof(Store)); charge(sizes.launches, sizeof(Launch));
    for (std::size_t i = 0; i < sizes.stores; ++i) {
      charge(sizes.lease_entries, sizeof(mirage::LeasedExpert));
      charge(sizes.lease_entries, sizeof(mirage::FaultReadMetric));
    }
    for (std::size_t i = 0; i < sizes.launches; ++i)
      charge(sizes.lease_entries, sizeof(mirage::RoutedExpertBindingV1));
    reads.resize(sizes.reads); closed.resize(sizes.closed_fds);
    stores.resize(sizes.stores); launches.resize(sizes.launches);
    for (auto& row : stores) { row.experts.resize(sizes.lease_entries); row.faults.resize(sizes.lease_entries); }
    for (auto& row : launches) row.routes.resize(sizes.lease_entries);
    limits = sizes; trace_payload_bytes = bytes; prepared = true;
  }
};
std::atomic<StateData*> active{nullptr};

template<class Function> void with_state(Function&& function) noexcept {
  if (auto* state = active.load(std::memory_order_acquire)) {
    try { std::lock_guard lock(state->mutex); function(*state); }
    catch (...) { state->failed = true; }
  }
}
void allocated(Kind kind, U pointer, std::size_t bytes, int status) noexcept {
  with_state([&](StateData& s) {
    if (!s.resources.observe_allocation(kind, pointer, bytes, status, s.next())) s.failed = true;
  });
}
void released(Kind kind, U pointer, int status) noexcept {
  if (!pointer) return; // Context initialization is not an allocation retirement.
  with_state([&](StateData& s) {
    // An old address can be reused by an unobserved malloc/new caller. Only a
    // currently live direct-call allocation belongs to this partial ledger.
    for (const auto& r : s.resources.records()) {
      if (r.live && r.kind == kind && r.pointer == pointer) {
        if (!s.resources.observe_release(kind, pointer, status, s.next())) s.failed = true;
        return;
      }
    }
    if (status != 0) s.failed = true;
  });
}
void device_released(U pointer, int status) noexcept {
  if (!pointer) return;
  with_state([&](StateData& s) {
    const auto rows = s.resources.records();
    for (auto it = rows.rbegin(); it != rows.rend(); ++it) {
      if (it->live && it->pointer == pointer && (it->kind == Kind::device || it->kind == Kind::managed)) {
        if (!s.resources.observe_release(it->kind, pointer, status, s.next())) s.failed = true;
        return;
      }
    }
    if (status != cudaSuccess) s.failed = true;
  });
}
void fd_closed(int fd, Identity file, int result, int error, bool via_fclose) noexcept {
  with_state([&](StateData& s) {
    bool observed = false;
    for (std::size_t i = 0; i < s.read_count; ++i)
      observed |= s.reads[i].fd == fd && same(s.reads[i].file, file);
    if (!observed) return; // Not a whole-process FD accounting claim.
    if (s.close_count == s.closed.size()) { s.failed = true; return; }
    s.closed[s.close_count++] = {s.next(), fd, result, error, via_fclose, file};
    if (result != 0) s.failed = true;
  });
}
Json file_json(Identity f) {
  return {{"device", f.device}, {"inode", f.inode}, {"bytes", f.bytes}, {"mode", f.mode}, {"valid", f.valid}};
}
Json pool_json(const Store& r) {
  const auto& s = r.pool;
  return {{"packages", s.packages}, {"expert_pages", s.expert_pages}, {"open_files", s.open_files},
      {"arena_slots", s.arena_slots}, {"arena_slot_bytes", s.arena_slot_bytes}, {"demand_slots", s.demand_slots},
      {"ready_pages", s.ready_pages}, {"pinned_pages", s.pinned_pages}, {"loading_pages", s.loading_pages},
      {"acquisitions", s.acquisitions}, {"faults", s.faults}, {"coalesced_faults", s.coalesced_faults},
      {"filesystem_reads", s.filesystem_reads}, {"filesystem_bytes", s.filesystem_bytes},
      {"prewarm_reads", s.activation_prewarm_reads}, {"direct_pread", r.direct}};
}
struct Activation { mirage::RoutedExpertKernelBinding source; };
struct Instance {
  Activation activation;
  void* value{};
  ~Instance() { if (value) activation.source.plugin.destroy(value); }
};
void* create(const void* input, const mirage::PackageKernelDescriptor* package, const char** reason) noexcept {
  try {
    if (!input) return nullptr;
    auto instance = std::make_unique<Instance>(Instance{*static_cast<const Activation*>(input), nullptr});
    instance->value = instance->activation.source.plugin.create(
        instance->activation.source.activation_input.get(), package, reason);
    return instance->value ? instance.release() : nullptr;
  } catch (...) { return nullptr; }
}
void destroy(void* p) noexcept { delete static_cast<Instance*>(p); }
bool validate(void* p, const mirage::ResidentNodeDescriptorV1* n,
              const mirage::RoutedDomainDescriptorV1* d, const char** r) noexcept {
  auto* i = static_cast<Instance*>(p);
  return i && i->activation.source.plugin.validate_node(i->value, n, d, r);
}
std::int32_t launch(void* p, const mirage::RoutedExpertLaunchV1* request) noexcept {
  auto* instance = static_cast<Instance*>(p);
  bool admitted = false;
  with_state([&](StateData& s) {
    if (!s.healthy() || !instance || !request || !request->routes || !request->route_count ||
        request->route_count > s.limits.lease_entries || !request->stream || !s.in_step || !s.acquired || s.pending ||
        s.launch_count == s.launches.size()) { s.failed = true; return; }
    auto& r = s.launches[s.launch_count++];
    r.before = s.next(); r.session = request->session_id; r.position = request->position;
    r.stream = reinterpret_cast<U>(request->stream); r.store = s.owner; r.slot = s.slot;
    r.count = request->route_count;
    for (std::size_t i = 0; i < r.count; ++i) r.routes[i] = request->routes[i];
    s.pending = true; admitted = true;
  });
  if (!admitted) return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  const auto result = instance->activation.source.plugin.launch(instance->value, request);
  with_state([&](StateData& s) {
    auto& r = s.launches[s.launch_count - 1]; r.returned = s.next(); r.result = result;
    if (result != 0) s.failed = true;
  });
  return result;
}
} // namespace

bool experiment::observe_store(StoreObservation stage, const void* store, std::size_t slot,
                               const mirage::PackageRuntime& runtime,
                               const mirage::ExpertLeaseSet* lease) noexcept {
  bool admitted = false;
  with_state([&](StateData& s) {
    if (stage == StoreObservation::created) s.prepare(runtime.snapshot());
    if (!s.prepared) { s.failed = true; return; }
    if (s.store_count == s.stores.size()) { s.failed = true; return; }
    auto& r = s.stores[s.store_count++]; r.order = s.next(); r.stage = stage;
    r.owner = reinterpret_cast<U>(store); r.slot = slot; r.step = s.steps;
    r.pool = runtime.snapshot(); r.direct = r.pool.io_mode == "direct-pread";
    r.pool.io_mode = {}; // Do not retain a borrowed string across destruction.
    r.empty = !lease || lease->empty();
    if (lease) {
      r.metrics = lease->metrics(); const auto experts = lease->experts(); const auto reads = lease->read_metrics();
      if (experts.size() > r.experts.size() || reads.size() > r.faults.size()) { s.failed = true; return; }
      r.count = experts.size(); r.reads = reads.size();
      for (std::size_t i = 0; i < r.count; ++i) r.experts[i] = experts[i];
      for (std::size_t i = 0; i < r.reads; ++i) r.faults[i] = reads[i];
    }
    switch (stage) {
      case StoreObservation::created:
        if (s.owner || lease || !r.direct || r.pool.activation_prewarm_reads ||
            r.pool.pinned_pages || r.pool.loading_pages) s.failed = true;
        s.owner = r.owner;
        break;
      case StoreObservation::acquired:
        if (!s.in_step || s.acquired || s.pending || r.owner != s.owner || r.empty || !r.count) s.failed = true;
        s.acquired = true; s.slot = slot;
        break;
      case StoreObservation::before_release:
        if (!s.acquired || r.empty || r.owner != s.owner || slot != s.slot) s.failed = true;
        if (s.pending) {
          const auto& call = s.launches[s.launch_count - 1];
          if (!call.completed || !(call.before < call.returned && call.returned < call.recorded &&
                                  call.recorded < call.completed && call.completed < r.order)) s.failed = true;
        } else if (s.healthy()) s.failed = true; // no launch only valid as failed-acquire cleanup
        break;
      case StoreObservation::released:
        if (!s.acquired || !r.empty || r.pool.pinned_pages || r.pool.loading_pages ||
            r.owner != s.owner || slot != s.slot) s.failed = true;
        s.acquired = false; s.pending = false; ++s.releases_in_step;
        break;
    }
    admitted = s.healthy();
  });
  return admitted;
}

namespace mirage::experiments::prefix3_resources {
struct Audit::State : StateData { using StateData::StateData; };
Audit::Audit(TraceSchedule schedule) : state_(std::make_unique<State>(schedule)) {
  StateData* empty = nullptr;
  if (!active.compare_exchange_strong(empty, state_.get())) throw std::runtime_error("resource audit already active");
}
Audit::~Audit() {
  StateData* owned = state_.get();
  static_cast<void>(active.compare_exchange_strong(owned, nullptr));
}
bool Audit::begin_step(unsigned lifecycle, unsigned replay, unsigned position) noexcept {
  std::lock_guard lock(state_->mutex);
  if (!state_->prepared || state_->in_step || state_->acquired || state_->pending ||
      !matches_step(state_->schedule, state_->steps, lifecycle, replay, position)) state_->failed = true;
  state_->in_step = true; ++state_->steps; state_->releases_in_step = 0;
  state_->resource_count_at_step = state_->resources.records().size();
  return state_->healthy();
}
bool Audit::end_step() noexcept {
  std::lock_guard lock(state_->mutex);
  if (!state_->in_step || state_->acquired || state_->pending || state_->releases_in_step != 1 ||
      state_->resource_count_at_step != state_->resources.records().size()) state_->failed = true;
  state_->in_step = false; ++state_->completed_steps;
  return state_->healthy();
}
RoutedExpertKernelBinding Audit::observe(RoutedExpertKernelBinding source) {
  auto plugin = source.plugin;
  plugin.create = &create; plugin.destroy = &destroy; plugin.validate_node = &validate; plugin.launch = &launch;
  return {plugin, std::make_shared<const Activation>(Activation{std::move(source)})};
}
Json Audit::finish() {
  StateData* owned = state_.get();
  if (!active.compare_exchange_strong(owned, nullptr)) state_->failed = true;
  auto& s = *state_;
  if (!s.prepared || s.steps != s.limits.steps || s.completed_steps != s.limits.steps ||
      s.in_step || s.pending || s.acquired || s.launch_count != s.limits.launches ||
      s.store_count != s.limits.stores || !s.resources.retired() || !s.read_count) s.failed = true;
  for (std::size_t i = 0; i < s.read_count; ++i) {
    bool retired = false;
    const auto& read = s.reads[i];
    for (std::size_t j = 0; j < s.close_count; ++j) {
      const auto& close = s.closed[j];
      retired |= close.fd == read.fd && same(close.file, read.file) && close.result == 0 && close.order > read.order;
    }
    if (!retired) s.failed = true;
  }
  Json report{{"schema_version", 1}, {"kind", "prefix3-bounded-resource-observation"},
      {"bounded_trace_healthy", s.healthy()}, {"steps", s.completed_steps}, {"complete_C4", false},
      {"complete_96gib_ledger", false}, {"whole_process_resource_accounting", false},
      {"native_numerical_reference_checked", false},
      {"scope", "Mirage direct-call resources, actual Store Leases, observed direct-read FD retirement; excludes shared-library/Driver/internal heap resources"}};
  report["schedule"] = {{"lifecycles", s.schedule.lifecycles}, {"replays", s.schedule.replays},
                        {"positions", s.schedule.positions}};
  report["trace_capacity"] = {{"stores", s.limits.stores}, {"routed_launches", s.limits.launches},
      {"lease_entries_per_row", s.limits.lease_entries}, {"pread_attempts", s.limits.reads},
      {"closed_read_fds", s.limits.closed_fds}, {"payload_bytes", s.trace_payload_bytes},
      {"payload_byte_cap", max_trace_bytes}, {"preallocated_before_steps", s.prepared},
      {"overflow_is_rejection", true}};
  report["resource_kind_order"] = {"posix_host", "host_registration", "managed", "device"};
  report["store_stage_order"] = {"created", "acquired", "before_release", "released"};
  report["resources"] = Json::array();
  for (const auto& r : s.resources.records()) report["resources"].push_back({
      {"kind", static_cast<unsigned>(r.kind)}, {"pointer", r.pointer}, {"bytes", r.bytes},
      {"allocation_order", r.allocation_order}, {"allocation_status", r.allocation_status},
      {"release_attempt_order", r.release_attempt_order}, {"released_order", r.released_order},
      {"release_status", r.release_status}, {"live", r.live}});
  report["reads"] = Json::array();
  for (std::size_t i = 0; i < s.read_count; ++i) {
    const auto& r = s.reads[i]; report["reads"].push_back({{"order", r.order}, {"step", r.step},
        {"fd", r.fd}, {"flags", r.flags}, {"errno", r.error}, {"offset", r.offset}, {"result", r.result},
        {"requested", r.requested}, {"buffer", r.buffer}, {"file", file_json(r.file)}});
  }
  report["closed_read_fds"] = Json::array();
  for (std::size_t i = 0; i < s.close_count; ++i) {
    const auto& r = s.closed[i]; report["closed_read_fds"].push_back({{"order", r.order}, {"fd", r.fd},
        {"result", r.result}, {"errno", r.error}, {"via_fclose", r.via_fclose}, {"file", file_json(r.file)}});
  }
  report["stores"] = Json::array();
  for (std::size_t i = 0; i < s.store_count; ++i) {
    const auto& r = s.stores[i]; Json experts = Json::array(), faults = Json::array();
    for (std::size_t j = 0; j < r.count; ++j) { const auto& e = r.experts[j]; experts.push_back({
        {"layer", e.key.layer_id}, {"expert", e.key.expert_id}, {"page", e.page_index},
        {"generation", e.generation}, {"block", reinterpret_cast<U>(e.device_block)}, {"bytes", e.block_bytes}}); }
    for (std::size_t j = 0; j < r.reads; ++j) { const auto& f = r.faults[j]; faults.push_back({
        {"layer", f.key.layer_id}, {"expert", f.key.expert_id}, {"bytes", f.bytes}, {"latency_ns", f.latency_ns}}); }
    report["stores"].push_back({{"order", r.order}, {"stage", static_cast<unsigned>(r.stage)},
        {"store", r.owner}, {"slot", r.slot}, {"step", r.step}, {"empty", r.empty},
        {"pool", pool_json(r)}, {"metrics", {{"filesystem_reads", r.metrics.filesystem_reads},
        {"useful_bytes", r.metrics.useful_bytes}, {"io_elapsed_ns", r.metrics.io_elapsed_ns}}},
        {"experts", experts}, {"fault_read_metrics", faults}});
  }
  report["routed_launches"] = Json::array();
  for (std::size_t i = 0; i < s.launch_count; ++i) {
    const auto& r = s.launches[i]; Json routes = Json::array();
    for (std::size_t j = 0; j < r.count; ++j) { const auto& e = r.routes[j]; routes.push_back({
        {"layer", e.layer_id}, {"expert", e.expert_id}, {"page", e.page_index},
        {"generation", e.expected_generation}, {"block", reinterpret_cast<U>(e.device_block)}, {"bytes", e.block_bytes}}); }
    report["routed_launches"].push_back({{"before", r.before}, {"returned", r.returned}, {"result", r.result},
        {"event_recorded", r.recorded}, {"event_completed", r.completed}, {"event", r.event},
        {"session", r.session}, {"position", r.position}, {"stream", r.stream},
        {"store", r.store}, {"slot", r.slot}, {"routes", routes}});
  }
  return report;
}
} // namespace mirage::experiments::prefix3_resources

extern "C" {
int __real_posix_memalign(void**, std::size_t, std::size_t);
void __real_free(void*);
cudaError_t __real_cudaHostRegister(void*, std::size_t, unsigned);
cudaError_t __real_cudaHostUnregister(void*);
cudaError_t __real_cudaMallocManaged(void**, std::size_t, unsigned);
cudaError_t __real_cudaMalloc(void**, std::size_t);
cudaError_t __real_cudaFree(void*);
cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t __real_cudaEventQuery(cudaEvent_t);
ssize_t __real_pread(int, void*, std::size_t, off_t);
int __real_close(int);
int __real_fclose(FILE*);

int __wrap_posix_memalign(void** p, std::size_t alignment, std::size_t bytes) {
  const auto result = __real_posix_memalign(p, alignment, bytes); const auto saved = errno;
  allocated(Kind::posix_host, result == 0 ? reinterpret_cast<U>(*p) : 0, bytes, result); errno = saved; return result;
}
void __wrap_free(void* p) {
  const auto pointer = reinterpret_cast<U>(p); __real_free(p); const auto saved = errno;
  released(Kind::posix_host, pointer, 0); errno = saved;
}
cudaError_t __wrap_cudaHostRegister(void* p, std::size_t bytes, unsigned flags) {
  const auto result = __real_cudaHostRegister(p, bytes, flags);
  const PreserveErrno preserve;
  allocated(Kind::host_registration, reinterpret_cast<U>(p), bytes, result); return result;
}
cudaError_t __wrap_cudaHostUnregister(void* p) {
  const auto result = __real_cudaHostUnregister(p); const PreserveErrno preserve;
  released(Kind::host_registration, reinterpret_cast<U>(p), result); return result;
}
cudaError_t __wrap_cudaMallocManaged(void** p, std::size_t bytes, unsigned flags) {
  const auto result = __real_cudaMallocManaged(p, bytes, flags);
  const PreserveErrno preserve;
  allocated(Kind::managed, result == cudaSuccess ? reinterpret_cast<U>(*p) : 0, bytes, result); return result;
}
cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
  const auto result = __real_cudaMalloc(p, bytes);
  const PreserveErrno preserve;
  allocated(Kind::device, result == cudaSuccess ? reinterpret_cast<U>(*p) : 0, bytes, result); return result;
}
cudaError_t __wrap_cudaFree(void* p) {
  const auto pointer = reinterpret_cast<U>(p); const auto result = __real_cudaFree(p);
  const PreserveErrno preserve;
  device_released(pointer, result); return result;
}
cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  const auto result = __real_cudaEventRecord(event, stream);
  const PreserveErrno preserve;
  with_state([&](StateData& s) {
    if (!s.pending) return;
    auto& call = s.launches[s.launch_count - 1];
    if (call.stream != reinterpret_cast<U>(stream)) return;
    if (result != cudaSuccess || call.recorded) { s.failed = true; return; }
    call.event = reinterpret_cast<U>(event); call.recorded = s.next();
  }); return result;
}
cudaError_t __wrap_cudaEventQuery(cudaEvent_t event) {
  const auto result = __real_cudaEventQuery(event);
  const PreserveErrno preserve;
  with_state([&](StateData& s) {
    if (!s.pending) return;
    auto& call = s.launches[s.launch_count - 1];
    if (call.event != reinterpret_cast<U>(event)) return;
    if (result == cudaSuccess) { if (call.completed) s.failed = true; call.completed = s.next(); }
    else if (result != cudaErrorNotReady) s.failed = true;
  }); return result;
}
ssize_t __wrap_pread(int fd, void* buffer, std::size_t bytes, off_t offset) {
  const auto result = __real_pread(fd, buffer, bytes, offset); const auto saved = errno;
  with_state([&](StateData& s) {
    if (!s.in_step) return;
    const auto flags = ::fcntl(fd, F_GETFL); if (flags >= 0 && !(flags & O_DIRECT)) return;
    if (s.read_count == s.reads.size()) { s.failed = true; return; }
    const auto f = identity(fd);
    s.reads[s.read_count++] = {s.next(), s.steps, fd, flags, result < 0 ? saved : 0,
        offset, result, bytes, reinterpret_cast<U>(buffer), f};
    if (!f.valid || flags < 0 || (result < 0 && saved != EINTR)) s.failed = true;
  }); errno = saved; return result;
}
int __wrap_close(int fd) {
  const auto entry_errno = errno;
  const auto f = identity(fd); errno = entry_errno;
  const auto result = __real_close(fd); const auto saved = errno;
  fd_closed(fd, f, result, result < 0 ? saved : 0, false); errno = saved; return result;
}
int __wrap_fclose(FILE* file) {
  const auto entry_errno = errno;
  const auto fd = ::fileno(file); const auto f = identity(fd);
  errno = entry_errno;
  const auto result = __real_fclose(file); const auto saved = errno;
  fd_closed(fd, f, result, result != 0 ? saved : 0, true); errno = saved; return result;
}
} // extern C

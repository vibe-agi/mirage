// Build-only experiment linkage: --wrap affects direct references from linked
// Mirage objects, not CUDA/libc shared-library internals or Driver allocations.
#include "pool_post_create_audit.hpp"
#include "../../../experiments/glm_moe_dsa/layer0_runtime/prefix3_resource_ledger.hpp"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace audit = mirage::experiments::pool_post_create;
namespace ledger = mirage::experiments::prefix3_resources;
using Json = nlohmann::json;
namespace {
using U = std::uintptr_t;
using Kind = ledger::ResourceKind;
constexpr std::size_t resource_capacity = 128, call_capacity = 256, fd_capacity = 128;
struct PreserveErrno { int value{errno}; ~PreserveErrno() { errno = value; } };
struct Fd {
  int fd{}, flags{}, descriptor_flags{};
  std::uint64_t device{}, inode{}, mode{}, rdev{};
  bool operator==(const Fd&) const = default;
};
struct Snapshot {
  std::array<Fd, fd_capacity> rows{};
  std::size_t count{};
  bool valid{};
};

// Capture every current FD, including sockets/devices. The enumeration's own
// FD is excluded. Size/offset/timestamps are not FD identity: redirected output
// may legitimately grow during activation. No JSON/allocation under observer
// locks; opendir/closedir's libc-internal allocations are outside --wrap scope.
bool snapshot(Snapshot& out) noexcept {
  const PreserveErrno preserve;
  if (out.valid || out.count) return false;
  auto* directory = ::opendir("/proc/self/fd");
  if (!directory) return false;
  const int own = ::dirfd(directory);
  bool ok = own >= 0;
  while (ok) {
    errno = 0;
    const auto* entry = ::readdir(directory);
    if (!entry) { ok = errno == 0; break; }
    if (entry->d_name[0] == '.') continue;
    unsigned value = 0;
    for (const char* c = entry->d_name; *c; ++c) {
      if (*c < '0' || *c > '9' ||
          value > (static_cast<unsigned>(std::numeric_limits<int>::max()) - (*c - '0')) / 10) {
        ok = false; break;
      }
      value = value * 10 + static_cast<unsigned>(*c - '0');
    }
    if (!ok) break;
    const auto fd = static_cast<int>(value);
    if (fd == own) continue;
    if (out.count == out.rows.size()) { ok = false; break; }
    struct stat st{};
    const int flags = ::fcntl(fd, F_GETFL), descriptor_flags = ::fcntl(fd, F_GETFD);
    if (::fstat(fd, &st) != 0 || flags < 0 || descriptor_flags < 0) { ok = false; break; }
    out.rows[out.count++] = {fd, flags, descriptor_flags,
        static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
        static_cast<std::uint64_t>(st.st_mode), static_cast<std::uint64_t>(st.st_rdev)};
  }
  if (::closedir(directory) != 0) ok = false;
  std::sort(out.rows.begin(), out.rows.begin() + out.count,
            [](const Fd& a, const Fd& b) { return a.fd < b.fd; });
  for (std::size_t i = 1; i < out.count; ++i)
    if (out.rows[i - 1].fd == out.rows[i].fd) ok = false;
  out.valid = ok;
  return ok;
}
bool same(const Snapshot& a, const Snapshot& b) noexcept {
  return a.valid && b.valid && a.count == b.count &&
      std::equal(a.rows.begin(), a.rows.begin() + a.count, b.rows.begin());
}
struct Call {
  const char* operation{};
  std::uint64_t order{};
  U pointer{}, output{};
  std::size_t bytes{}, alignment{}, live_contexts{};
  unsigned flags{};
  int status{}, error{};
  bool injected{};
};
struct Context {
  U pointer{}, arena{};
  std::size_t creates{}, destroys{};
  bool live{};
};
struct ContextEvent {
  const char* operation{};
  std::uint64_t order{};
  std::size_t ordinal{}, live_contexts{};
  U pointer{}, arena{};
};
struct StateData {
  explicit StateData(bool inject) : inject_registration(inject) {}
  bool inject_registration{}, did_inject{}, finished{};
  std::atomic_bool failed{false};
  std::uint64_t order{};
  std::size_t registrations{}, calls_used{}, resident_used{}, events_used{};
  std::array<ledger::ResourceRecord, resource_capacity> storage{};
  ledger::DirectResources resources{storage};
  // cudaHostAlloc is not a ResourceKind in the shared private ledger. Keep its
  // real allocation/retirement separately instead of relabeling it as posix.
  std::array<ledger::ResourceRecord, resource_capacity> resident{};
  std::array<Call, call_capacity> calls{};
  std::array<Context, 2> contexts{};
  std::array<ContextEvent, 8> events{};
  Snapshot before, create0, create1, after;
  std::uint64_t next() noexcept {
    if (order == UINT64_MAX) { failed = true; return 0; }
    return ++order;
  }
  std::size_t live() const noexcept { return contexts[0].live + contexts[1].live; }
  bool healthy() const noexcept { return !failed.load() && resources.healthy(); }
  const ledger::ResourceRecord* find(Kind kind, U pointer) const noexcept {
    for (const auto& r : resources.records())
      if (r.live && r.kind == kind && r.pointer == pointer) return &r;
    return nullptr;
  }
  std::size_t live_kind(Kind kind) const noexcept {
    std::size_t count = 0;
    for (const auto& r : resources.records()) count += r.live && r.kind == kind;
    return count;
  }
  std::uint64_t call(const char* operation, U pointer, U output, std::size_t bytes,
                     unsigned flags, std::size_t alignment, int status, int error,
                     bool injected = false) noexcept {
    const auto n = next();
    if (calls_used == calls.size()) { failed = true; return n; }
    calls[calls_used++] = {operation, n, pointer, output, bytes, alignment, live(), flags, status, error, injected};
    if (status != 0 && !injected) failed = true;
    return n;
  }
};
std::mutex mutex;
StateData* active{};

template<class Function> void with_state(Function&& function) noexcept {
  StateData* owned = nullptr;
  try {
    std::lock_guard lock(mutex);
    owned = active;
    if (owned) function(*owned);
  } catch (...) { if (owned) owned->failed = true; }
}

void allocation(const char* operation, Kind kind, U pointer, std::size_t bytes,
                unsigned flags, std::size_t alignment, int result, int error,
                bool injected = false) noexcept {
  with_state([&](StateData& s) {
    const auto n = s.call(operation, pointer, 0, bytes, flags, alignment, result, error, injected);
    // No failed output (possibly uninitialized) ever enters DirectResources.
    if (result == 0 && !s.resources.observe_allocation(kind, pointer, bytes, 0, n)) s.failed = true;
  });
}
void release(const char* operation, Kind kind, U pointer, int result, int error,
             bool either_device = false) noexcept {
  with_state([&](StateData& s) {
    // Freeing a reused, unobserved malloc/new address is not evidence of a
    // double-free of a historical posix allocation. Only current owners count.
    const auto* r = s.find(kind, pointer);
    if (!r && either_device) r = s.find(Kind::managed, pointer);
    if (!r && kind == Kind::posix_host && result == 0) return;
    const auto n = s.call(operation, pointer, 0, r ? r->bytes : 0, 0, 0, result, error);
    if (r && !s.resources.observe_release(r->kind, pointer, result, n)) s.failed = true;
  });
}
bool inject_register(U pointer, std::size_t bytes, unsigned flags) noexcept {
  bool inject = false;
  with_state([&](StateData& s) {
    ++s.registrations;
    if (!s.inject_registration || s.did_inject || s.registrations != 2) return;
    const auto* second = s.find(Kind::posix_host, pointer);
    const auto* first = s.find(Kind::host_registration, s.contexts[0].arena);
    if (!s.healthy() || s.live() != 2 || s.contexts[0].creates != 1 || s.contexts[1].creates != 1 ||
        s.contexts[1].arena != pointer || !second || second->bytes != bytes ||
        !first || first->pointer == pointer || s.find(Kind::host_registration, pointer) ||
        s.live_kind(Kind::posix_host) != 2 || s.live_kind(Kind::host_registration) != 1 ||
        s.live_kind(Kind::managed) != 1 || flags != cudaHostRegisterMapped) {
      s.failed = true; return;
    }
    s.did_inject = true;
    inject = true;
  });
  return inject;
}
const char* kind_name(Kind kind) {
  switch (kind) {
    case Kind::posix_host: return "posix_host";
    case Kind::host_registration: return "host_registration";
    case Kind::managed: return "managed";
    case Kind::device: return "device";
  }
  throw std::logic_error("invalid direct resource kind");
}
Json resource_json(const ledger::ResourceRecord& r, const char* kind) {
  return {{"kind", kind}, {"pointer", r.pointer}, {"bytes", r.bytes},
      {"allocation_order", r.allocation_order}, {"allocation_status", r.allocation_status},
      {"release_attempt_order", r.release_attempt_order}, {"released_order", r.released_order},
      {"release_status", r.release_status}, {"live", r.live}};
}
Json snapshot_json(const Snapshot& s) {
  Json rows = Json::array();
  for (std::size_t i = 0; i < s.count; ++i) {
    const auto& r = s.rows[i];
    rows.push_back({{"fd", r.fd}, {"flags", r.flags}, {"descriptor_flags", r.descriptor_flags},
        {"device", r.device}, {"inode", r.inode}, {"mode", r.mode}, {"rdev", r.rdev}});
  }
  return rows;
}
}  // namespace

namespace mirage::experiments::pool_post_create {
struct Audit::State : StateData { using StateData::StateData; };
Audit::Audit(std::string_view mode) {
  if (mode != "two-pool-post-create-control" && mode != "two-pool-post-create-register")
    throw std::invalid_argument("unknown Pool post-create audit mode");
  state_ = std::make_unique<State>(mode == "two-pool-post-create-register");
  std::lock_guard lock(mutex);
  if (active) throw std::runtime_error("another Pool post-create audit is active");
  if (!snapshot(state_->before)) throw std::runtime_error("cannot capture complete FD baseline");
  active = state_.get();
}
Audit::~Audit() {
  std::lock_guard lock(mutex);
  if (active == state_.get()) active = nullptr;
}
void Audit::pool_created(std::size_t ordinal, void* context) noexcept {
  const PreserveErrno preserve;
  with_state([&](StateData& s) {
    if (&s != state_.get() || ordinal >= s.contexts.size() || !context || s.finished ||
        s.events_used == s.events.size()) { s.failed = true; return; }
    auto& c = s.contexts[ordinal];
    if (c.creates || c.destroys || c.live || s.live() != ordinal ||
        s.live_kind(Kind::posix_host) != ordinal + 1) { s.failed = true; return; }
    U arena = 0;
    for (const auto& r : s.resources.records()) {
      if (!r.live || r.kind != Kind::posix_host) continue;
      if (ordinal == 1 && s.contexts[0].arena == r.pointer) continue;
      if (arena) { s.failed = true; return; }
      arena = r.pointer;
    }
    if (!arena || (ordinal == 1 && s.contexts[0].pointer == reinterpret_cast<U>(context))) {
      s.failed = true; return;
    }
    c = {reinterpret_cast<U>(context), arena, 1, 0, true};
    s.events[s.events_used++] = {"created", s.next(), ordinal, s.live(), c.pointer, c.arena};
    if (!snapshot(ordinal == 0 ? s.create0 : s.create1)) s.failed = true;
  });
}
void Audit::pool_destroyed(std::size_t ordinal, void* context) noexcept {
  const PreserveErrno preserve;
  with_state([&](StateData& s) {
    if (&s != state_.get() || ordinal >= s.contexts.size() || !context || s.finished ||
        s.events_used == s.events.size()) { s.failed = true; return; }
    auto& c = s.contexts[ordinal];
    if (!c.live || c.creates != 1 || c.destroys || c.pointer != reinterpret_cast<U>(context)) {
      s.failed = true; return;
    }
    c.live = false; c.destroys = 1;
    s.events[s.events_used++] = {"destroyed", s.next(), ordinal, s.live(), c.pointer, c.arena};
  });
}
bool Audit::injected() const noexcept {
  try { std::lock_guard lock(mutex); return state_->did_inject; } catch (...) { return false; }
}
Json Audit::finish() {
  {
    std::lock_guard lock(mutex);
    if (active != state_.get() || state_->finished) state_->failed = true;
    if (active == state_.get()) active = nullptr;
    state_->finished = true;
  }
  auto& s = *state_;
  if (!snapshot(s.after)) s.failed = true;
  if (!s.create0.valid || !s.create1.valid || !same(s.before, s.after) ||
      s.did_inject != s.inject_registration || s.registrations != 2 || s.events_used != 4 ||
      !s.resources.retired() || s.resident_used == 0) s.failed = true;
  for (const auto& c : s.contexts)
    if (c.creates != 1 || c.destroys != 1 || c.live) s.failed = true;
  std::array<std::size_t, 4> counts{};
  for (const auto& r : s.resources.records()) {
    ++counts[static_cast<std::size_t>(r.kind)];
    if (r.allocation_status || r.release_status || r.live || r.released_order <= r.allocation_order) s.failed = true;
  }
  if (counts[0] != 2 || counts[1] != (s.inject_registration ? 1U : 2U) ||
      counts[2] != (s.inject_registration ? 1U : 2U)) s.failed = true;
  for (std::size_t i = 0; i < s.resident_used; ++i) {
    const auto& r = s.resident[i];
    if (r.allocation_status || r.release_status || r.live || r.released_order <= r.allocation_order) s.failed = true;
  }
  Json report{{"schema_version", 1}, {"injected", s.did_inject},
      {"injected_operation", s.did_inject ? "cudaHostRegister" : ""},
      {"bounded_observation_healthy", s.healthy()}, {"resources_retired", s.healthy() && s.resources.retired()},
      {"fd_baseline_restored", same(s.before, s.after)},
      {"fd_snapshots", {{"before", snapshot_json(s.before)}, {"create0", snapshot_json(s.create0)},
                        {"create1", snapshot_json(s.create1)}, {"after", snapshot_json(s.after)}}},
      {"snapshot_valid", {{"before", s.before.valid}, {"create0", s.create0.valid},
                           {"create1", s.create1.valid}, {"after", s.after.valid}}},
      {"capacity", {{"resources", resource_capacity}, {"resident_host_resources", resource_capacity},
                    {"calls", call_capacity}, {"fds_per_snapshot", fd_capacity}, {"overflow_is_rejection", true}}},
      {"scope", {{"whole_process_allocation_accounting", false}, {"complete_96gib_ledger", false},
                  {"native_numerical_reference_checked", false}, {"shared_library_internals_observed", false},
                  {"fd_snapshot_enumeration", "/proc/self/fd; own enumeration FD excluded"}}}};
  report["resources"] = Json::array();
  for (const auto& r : s.resources.records()) report["resources"].push_back(resource_json(r, kind_name(r.kind)));
  report["resident_host_resources"] = Json::array();
  for (std::size_t i = 0; i < s.resident_used; ++i)
    report["resident_host_resources"].push_back(resource_json(s.resident[i], "cuda_host_alloc"));
  report["calls"] = Json::array();
  for (std::size_t i = 0; i < s.calls_used; ++i) {
    const auto& r = s.calls[i];
    report["calls"].push_back({{"operation", r.operation}, {"order", r.order}, {"pointer", r.pointer},
        {"output", r.output}, {"bytes", r.bytes}, {"alignment", r.alignment}, {"flags", r.flags},
        {"status", r.status}, {"errno", r.error}, {"injected", r.injected}, {"live_contexts", r.live_contexts}});
  }
  report["context_events"] = Json::array();
  for (std::size_t i = 0; i < s.events_used; ++i) {
    const auto& r = s.events[i];
    report["context_events"].push_back({{"operation", r.operation}, {"order", r.order}, {"ordinal", r.ordinal},
        {"pointer", r.pointer}, {"arena", r.arena}, {"live_contexts", r.live_contexts}});
  }
  return report;
}
}  // namespace mirage::experiments::pool_post_create

extern "C" {
int __real_posix_memalign(void**, std::size_t, std::size_t);
void __real_free(void*);
cudaError_t __real_cudaHostRegister(void*, std::size_t, unsigned);
cudaError_t __real_cudaHostUnregister(void*);
cudaError_t __real_cudaHostGetDevicePointer(void**, void*, unsigned);
cudaError_t __real_cudaMallocManaged(void**, std::size_t, unsigned);
cudaError_t __real_cudaMalloc(void**, std::size_t);
cudaError_t __real_cudaFree(void*);
cudaError_t __real_cudaHostAlloc(void**, std::size_t, unsigned);
cudaError_t __real_cudaFreeHost(void*);

int __wrap_posix_memalign(void** p, std::size_t alignment, std::size_t bytes) noexcept {
  const int result = __real_posix_memalign(p, alignment, bytes);
  const PreserveErrno preserve;
  allocation("posix_memalign", Kind::posix_host, result == 0 ? reinterpret_cast<U>(*p) : 0,
             bytes, 0, alignment, result, preserve.value);
  return result;
}
void __wrap_free(void* p) noexcept {
  const auto pointer = reinterpret_cast<U>(p);
  __real_free(p); const PreserveErrno preserve;
  release("free", Kind::posix_host, pointer, 0, preserve.value);
}
cudaError_t __wrap_cudaHostRegister(void* p, std::size_t bytes, unsigned flags) noexcept {
  const int entry_errno = errno;
  const bool injected = inject_register(reinterpret_cast<U>(p), bytes, flags);
  errno = entry_errno;
  const auto result = injected ? cudaErrorMemoryAllocation : __real_cudaHostRegister(p, bytes, flags);
  const PreserveErrno preserve;
  allocation("cudaHostRegister", Kind::host_registration, reinterpret_cast<U>(p),
             bytes, flags, 0, result, preserve.value, injected);
  return result;
}
cudaError_t __wrap_cudaHostUnregister(void* p) noexcept {
  const auto pointer = reinterpret_cast<U>(p);
  const auto result = __real_cudaHostUnregister(p); const PreserveErrno preserve;
  release("cudaHostUnregister", Kind::host_registration, pointer, result, preserve.value);
  return result;
}
cudaError_t __wrap_cudaHostGetDevicePointer(void** output, void* p, unsigned flags) noexcept {
  const auto result = __real_cudaHostGetDevicePointer(output, p, flags); const PreserveErrno preserve;
  with_state([&](StateData& s) {
    s.call("cudaHostGetDevicePointer", reinterpret_cast<U>(p),
           result == cudaSuccess ? reinterpret_cast<U>(*output) : 0, 0, flags, 0, result, preserve.value);
  });
  return result;
}
cudaError_t __wrap_cudaMallocManaged(void** p, std::size_t bytes, unsigned flags) noexcept {
  const auto result = __real_cudaMallocManaged(p, bytes, flags); const PreserveErrno preserve;
  allocation("cudaMallocManaged", Kind::managed, result == cudaSuccess ? reinterpret_cast<U>(*p) : 0,
             bytes, flags, 0, result, preserve.value);
  return result;
}
cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) noexcept {
  const auto result = __real_cudaMalloc(p, bytes); const PreserveErrno preserve;
  allocation("cudaMalloc", Kind::device, result == cudaSuccess ? reinterpret_cast<U>(*p) : 0,
             bytes, 0, 0, result, preserve.value);
  return result;
}
cudaError_t __wrap_cudaFree(void* p) noexcept {
  const auto pointer = reinterpret_cast<U>(p);
  const auto result = __real_cudaFree(p); const PreserveErrno preserve;
  release("cudaFree", Kind::device, pointer, result, preserve.value, true);
  return result;
}
cudaError_t __wrap_cudaHostAlloc(void** p, std::size_t bytes, unsigned flags) noexcept {
  const auto result = __real_cudaHostAlloc(p, bytes, flags); const PreserveErrno preserve;
  with_state([&](StateData& s) {
    const U pointer = result == cudaSuccess ? reinterpret_cast<U>(*p) : 0;
    const auto order = s.call("cudaHostAlloc", pointer, 0, bytes, flags, 0, result, preserve.value);
    if (result != cudaSuccess) return;
    if (!pointer || !bytes || bytes > std::numeric_limits<U>::max() - pointer ||
        s.resident_used == s.resident.size()) { s.failed = true; return; }
    for (std::size_t i = 0; i < s.resident_used; ++i)
      if (s.resident[i].live && s.resident[i].pointer == pointer) { s.failed = true; return; }
    s.resident[s.resident_used++] = {Kind::posix_host, pointer, bytes, order, 0, 0, 0, 0, true};
  });
  return result;
}
cudaError_t __wrap_cudaFreeHost(void* p) noexcept {
  const U pointer = reinterpret_cast<U>(p);
  const auto result = __real_cudaFreeHost(p); const PreserveErrno preserve;
  with_state([&](StateData& s) {
    const auto order = s.call("cudaFreeHost", pointer, 0, 0, 0, 0, result, preserve.value);
    for (std::size_t i = s.resident_used; i != 0; --i) {
      auto& r = s.resident[i - 1];
      if (!r.live || r.pointer != pointer) continue;
      r.release_attempt_order = order; r.release_status = result;
      if (result == cudaSuccess) { r.released_order = order; r.live = false; }
      return;
    }
  });
  return result;
}
}  // extern C

// Private F6 observation. Derived from this repository's prefix3_resource_audit
// experiment; no imported CUDA implementation. All external calls delegate.
#include "resource_audit.hpp"
#include "experimental/package_runtime_observation.hpp"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace experiment = mirage::model_runtime_candidate::experiment;
using Json = nlohmann::json;
namespace {
using U = std::uintptr_t;
constexpr std::size_t byte_cap = 64 * 1024 * 1024;
constexpr auto absent = std::numeric_limits<std::size_t>::max();
struct PreserveErrno { int value{errno}; ~PreserveErrno() { errno = value; } };
std::size_t add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a) throw std::length_error("audit size overflow");
  return a + b;
}
std::size_t mul(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::length_error("audit size overflow");
  return a * b;
}
std::uint64_t integer(const Json& v, bool positive = false) {
  if ((!v.is_number_unsigned() && !v.is_number_integer()) ||
      (v.is_number_integer() && !v.is_number_unsigned() && v.get<std::int64_t>() < 0))
    throw std::invalid_argument("audit Plan integer differs");
  const auto n = v.get<std::uint64_t>();
  if (positive && !n) throw std::invalid_argument("audit Plan dimension is zero");
  return n;
}
std::string name(const Json& v) {
  if (!v.is_string()) throw std::invalid_argument("audit Plan ID not string");
  auto n = v.get<std::string>();
  if (n.empty() || n.find('\0') != std::string::npos) throw std::invalid_argument("audit Plan ID invalid");
  return n;
}
struct Node { std::string id, operation, kernel; mirage::RoutedDomainDescriptorV1 domain{}; };
struct Identity { std::uint64_t device{}, inode{}, bytes{}; unsigned mode{}; bool valid{}; };
Identity identity(int fd) noexcept {
  struct stat st{};
  if (::fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0) return {};
  return {static_cast<std::uint64_t>(st.st_dev), static_cast<std::uint64_t>(st.st_ino),
      static_cast<std::uint64_t>(st.st_size), st.st_mode, true};
}
bool same(Identity a, Identity b) noexcept {
  return a.valid && b.valid && a.device == b.device && a.inode == b.inode && a.bytes == b.bytes && a.mode == b.mode;
}
bool contains(U base, std::size_t bytes, U p, std::size_t n) noexcept {
  return base && p >= base && p - base <= bytes && n <= bytes - (p - base);
}
enum class Kind { posix_host, registration, managed, device, cuda_host, driver_device, driver_host };
const char* kind_name(Kind k) noexcept {
  switch (k) {
    case Kind::posix_host: return "posix_memalign";
    case Kind::registration: return "cudaHostRegister";
    case Kind::managed: return "cudaMallocManaged";
    case Kind::device: return "cudaMalloc";
    case Kind::cuda_host: return "cudaHostAlloc";
    case Kind::driver_device: return "cuMemAlloc_v2";
    case Kind::driver_host: return "cuMemHostAlloc";
  }
  return "invalid";
}
const char* release_name(Kind k) noexcept {
  switch (k) {
    case Kind::posix_host: return "free";
    case Kind::registration: return "cudaHostUnregister";
    case Kind::managed:
    case Kind::device: return "cudaFree";
    case Kind::cuda_host: return "cudaFreeHost";
    case Kind::driver_device: return "cuMemFree_v2";
    case Kind::driver_host: return "cuMemFreeHost";
  }
  return "invalid";
}
struct Resource {
  Kind kind{}; U pointer{}, device_alias{}; std::size_t bytes{};
  std::uint64_t allocated{}, alias_order{}, release_attempt{}, retired{};
  int status{}, alias_status{}, release_status{}; bool live{};
};
struct Read {
  std::uint64_t order{}; std::size_t forward{}, node{}, fault{absent};
  int fd{}, flags{}, error{}; std::int64_t offset{}, result{};
  std::size_t requested{}; U buffer{}; Identity file{};
};
struct Closed { std::uint64_t order{}; int fd{}, result{}, error{}; bool via_fclose{}; Identity file{}; };
struct UnexplainedRelease { Kind kind{}; U pointer{}; int status{}; std::uint64_t order{}; };
struct Store {
  std::uint64_t order{}; experiment::StoreObservation stage{}; U owner{};
  std::size_t slot{}, forward{}, node{}, count{}, read_count{};
  bool empty{}, direct{}; mirage::RuntimeSnapshot snapshot{}; mirage::DemandMetrics metrics{};
  std::vector<mirage::LeasedExpert> experts;
  std::vector<mirage::FaultReadMetric> faults;
};
struct Launch {
  std::uint64_t before{}, returned{}, recorded{}, completed{}, session{}, position{};
  U stream{}, event{}, owner{}; std::size_t slot{}, forward{}, node{}, count{}, acquired{absent};
  int result{}; std::vector<mirage::RoutedExpertBindingV1> routes;
};
struct Page { bool seen{}; mirage::LeasedExpert expert{}; };
struct Pool {
  U owner{}; mirage::RuntimeSnapshot initial{}, last{};
  std::vector<Page> pages, slots;
};
struct Forward { std::size_t replay{}, first_launch{}, releases{}; std::uint64_t position{}; bool complete{}; };
struct StateData {
  std::mutex mutex;
  const char* error{};
  std::vector<Node> nodes;
  std::vector<Resource> resources;
  std::vector<UnexplainedRelease> unexplained;
  std::vector<Read> reads;
  std::vector<Closed> closed;
  std::vector<Store> stores;
  std::vector<Launch> launches;
  std::vector<Pool> pools;
  std::vector<Forward> forwards;
  std::size_t resource_count{}, read_count{}, close_count{}, store_count{}, launch_count{}, pool_count{};
  std::size_t unexplained_count{};
  std::size_t forward_count{}, completed_forwards{}, next_node{}, current_acquisition{absent}, current_pool{absent};
  std::size_t unclaimed_read{}, max_top_k{}, payload_bytes{sizeof(StateData)}, resource_count_at_forward{};
  std::uint64_t max_positions{}, max_sessions{}, order{}, physical_live{}, physical_peak{}, hits{}, faults{}, fsbytes{};
  bool in_forward{}, acquired{}, pending{}, finished{};
  bool healthy() const noexcept { return error == nullptr; }
  bool fail(const char* why) noexcept { if (!error) error = why; return false; }
  std::uint64_t next() noexcept {
    if (order == std::numeric_limits<std::uint64_t>::max()) { fail("observation order overflow"); return 0; }
    return ++order;
  }
  void charge(std::size_t n, std::size_t width) {
    payload_bytes = add(payload_bytes, mul(n, width));
    if (payload_bytes > byte_cap) throw std::length_error("audit exceeds private trace byte cap");
  }
  template<class T> void reserve_rows(std::vector<T>& target, std::size_t n) {
    charge(n, sizeof(T)); target.resize(n);
  }
  explicit StateData(const Json& plan, std::size_t maximum) {
    if (!maximum || maximum > 128 || integer(plan.at("schema_version")) != 1)
      throw std::invalid_argument("audit forward budget or Plan schema differs");
    max_positions = integer(plan.at("limits").at("max_positions"), true);
    max_sessions = integer(plan.at("limits").at("max_sessions"), true);
    const auto& domains = plan.at("routed_domains");
    if (!domains.is_array() || !plan.at("nodes").is_array() || !plan.at("buffers").is_array())
      throw std::invalid_argument("audit Plan arrays differ");
    for (const auto& n : plan.at("nodes")) {
      if (n.at("node_kind") != "routed-expert") continue;
      Node row{name(n.at("node_id")), name(n.at("operation_id")), name(n.at("kernel_id")), {}};
      const Json* found = nullptr;
      for (const auto& d : domains) if (d.at("expert_node_id") == row.id) {
        if (found) throw std::invalid_argument("audit duplicate routed domain");
        found = &d;
      }
      if (!found || name(found->at("expert_kernel_id")) != row.kernel)
        throw std::invalid_argument("audit domain does not close routed node");
      const auto layer = integer(found->at("layer_id")), first = integer(found->at("expert_id_start"));
      const auto count = integer(found->at("expert_count"), true), k = integer(found->at("top_k"), true);
      constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
      if (layer > limit || first > limit || count > limit || k > count || count > limit + 1ULL - first)
        throw std::invalid_argument("audit routed domain bounds differ");
      row.domain = {static_cast<std::uint32_t>(layer), static_cast<std::uint32_t>(first),
          static_cast<std::uint32_t>(count), static_cast<std::size_t>(k)};
      for (const auto& prior : nodes) if (prior.id == row.id || prior.operation == row.operation)
        throw std::invalid_argument("audit duplicate routed operation");
      max_top_k = std::max(max_top_k, row.domain.top_k); nodes.push_back(std::move(row));
    }
    if (nodes.empty() || nodes.size() != domains.size()) throw std::invalid_argument("audit routed coverage differs");
    charge(nodes.size(), sizeof(Node));
    const auto calls = mul(maximum, nodes.size());
    reserve_rows(forwards, maximum); reserve_rows(launches, calls);
    reserve_rows(stores, add(mul(calls, 3), nodes.size())); reserve_rows(pools, nodes.size());
    reserve_rows(reads, mul(mul(calls, max_top_k), 4)); // finite real EINTR capacity, not a retry claim
    reserve_rows(closed, add(mul(calls, max_top_k), nodes.size()));
    const auto objects = add(add(plan.at("buffers").size(), plan.at("nodes").size()),
                             add(static_cast<std::size_t>(max_sessions), maximum));
    reserve_rows(resources, add(64, mul(objects, 4)));
    reserve_rows(unexplained, resources.size());
    for (auto& s : stores) { reserve_rows(s.experts, max_top_k); reserve_rows(s.faults, max_top_k); }
    for (auto& l : launches) reserve_rows(l.routes, max_top_k);
  }
  void allocation(Kind kind, U p, std::size_t bytes, int status) noexcept {
    const auto sequence = next();
    if (resource_count == resources.size()) { fail("direct resource record overflow"); return; }
    auto& r = resources[resource_count++];
    r.kind = kind; r.pointer = status == 0 ? p : 0; r.bytes = bytes; r.status = status; r.allocated = sequence;
    if (status || !p || !bytes || bytes > std::numeric_limits<U>::max() - p) { fail("direct allocation failed or invalid"); return; }
    for (std::size_t i = 0; i + 1 < resource_count; ++i) {
      const auto& prior = resources[i];
      if (prior.live && prior.kind == kind && p < prior.pointer + prior.bytes && prior.pointer < p + bytes)
        fail("overlapping live direct allocations");
    }
    r.live = true;
    if (kind != Kind::registration) {
      if (bytes > std::numeric_limits<std::uint64_t>::max() - physical_live) fail("direct physical byte overflow");
      else { physical_live += bytes; physical_peak = std::max(physical_peak, physical_live); }
    }
    if (in_forward) fail("direct allocation inside forward");
  }
  void release(U p, int result, Kind first, Kind second) noexcept {
    if (!p) { if (result) fail("null direct release failed"); return; }
    for (std::size_t i = resource_count; i; --i) {
      auto& r = resources[i - 1];
      if (!r.live || r.pointer != p || (r.kind != first && r.kind != second)) continue;
      r.release_attempt = next(); r.release_status = result;
      if (result) { fail("direct release failed"); return; }
      r.retired = r.release_attempt; r.live = false;
      if (r.kind != Kind::registration) {
        if (physical_live < r.bytes) fail("direct byte retirement underflow"); else physical_live -= r.bytes;
      }
      if (in_forward) fail("direct release inside forward");
      return;
    }
    // Ordinary successful libc free may belong to unobserved malloc/new.
    // Typed CUDA frees are part of this closed direct-call set: preserve their
    // real return and identity instead of pretending the allocation was seen.
    if (first == Kind::posix_host && second == Kind::posix_host) {
      if (result) fail("unmatched direct release failed");
      return;
    }
    fail("unmatched typed release");
    if (unexplained_count == unexplained.size()) { fail("unmatched release record overflow"); return; }
    unexplained[unexplained_count++] = {first, p, result, next()};
  }
  void alias(U host, U device, int status) noexcept {
    for (std::size_t i = 0; i < resource_count; ++i) {
      auto& r = resources[i];
      if (!r.live || (r.kind != Kind::registration && r.kind != Kind::cuda_host) || r.pointer != host) continue;
      r.alias_order = next(); r.alias_status = status;
      if (status || !device || r.bytes > std::numeric_limits<U>::max() - device || r.device_alias)
        { fail("host/device alias differs"); return; }
      for (std::size_t j = 0; j < resource_count; ++j) {
        const auto& prior = resources[j];
        if (prior.live && prior.device_alias && device < prior.device_alias + prior.bytes &&
            prior.device_alias < device + r.bytes) fail("overlapping live device aliases");
      }
      r.device_alias = device; return;
    }
    fail("host/device alias lacks observed host allocation");
  }
  U host_for_device(U device, std::size_t bytes) const noexcept {
    U host{};
    for (std::size_t i = 0; i < resource_count; ++i) {
      const auto& r = resources[i];
      if (r.live && r.device_alias && contains(r.device_alias, r.bytes, device, bytes)) {
        if (host) return 0;
        host = r.pointer + device - r.device_alias;
      }
    }
    return host;
  }
};
std::mutex active_mutex;
StateData* active{};
template<class F> void with_state(F&& f) noexcept {
  std::lock_guard life(active_mutex);
  if (!active) return;
  try { std::lock_guard lock(active->mutex); f(*active); }
  catch (...) { active->fail("observation exception"); }
}
void allocated(Kind k, U p, std::size_t bytes, int status) noexcept {
  with_state([&](StateData& s) { s.allocation(k, p, bytes, status); });
}
void released(U p, int status, Kind first, Kind second) noexcept {
  with_state([&](StateData& s) { s.release(p, status, first, second); });
}
bool same(const mirage::LeasedExpert& a, const mirage::LeasedExpert& b) noexcept {
  return a.key == b.key && a.page_index == b.page_index && a.generation == b.generation &&
      a.device_block == b.device_block && a.block_bytes == b.block_bytes;
}
bool same(const mirage::LeasedExpert& a, const mirage::RoutedExpertBindingV1& b) noexcept {
  return a.key.layer_id == b.layer_id && a.key.expert_id == b.expert_id && a.page_index == b.page_index &&
      a.generation == b.expected_generation && a.device_block == b.device_block && a.block_bytes == b.block_bytes;
}
std::size_t pool_index(StateData& s, U owner) noexcept {
  for (std::size_t i = 0; i < s.pool_count; ++i) if (s.pools[i].owner == owner) return i;
  return absent;
}
void admit_acquired(StateData& s, Store& row) noexcept {
  const auto p = pool_index(s, row.owner);
  if (!s.in_forward || s.acquired || s.pending || p == absent || row.empty || s.next_node >= s.nodes.size())
    { s.fail("acquired Store phase differs"); return; }
  auto& pool = s.pools[p]; const auto& d = s.nodes[s.next_node].domain;
  const auto& snap = row.snapshot;
  if (row.count != d.top_k || row.slot >= s.max_sessions || row.read_count > row.count ||
      snap.pinned_pages != row.count || snap.loading_pages || snap.activation_prewarm_reads ||
      snap.coalesced_faults != pool.last.coalesced_faults || snap.acquisitions != pool.last.acquisitions + 1 ||
      snap.faults != pool.last.faults + row.read_count || snap.filesystem_reads != pool.last.filesystem_reads + row.read_count ||
      row.metrics.filesystem_reads != row.read_count) s.fail("acquired Snapshot/metrics differ");
  std::uint64_t bytes{};
  for (std::size_t i = 0; i < row.count; ++i) {
    const auto& e = row.experts[i];
    if (e.key.layer_id != d.layer_id || e.key.expert_id < d.expert_id_start ||
        std::uint64_t(e.key.expert_id) >= std::uint64_t(d.expert_id_start) + d.expert_count ||
        e.page_index >= pool.pages.size() || !e.generation || !e.device_block || e.block_bytes != snap.arena_slot_bytes)
      { s.fail("Lease capability out of actual domain"); continue; }
    for (std::size_t j = 0; j < i; ++j)
      if (row.experts[j].key == e.key || row.experts[j].page_index == e.page_index) s.fail("duplicate Lease capability");
    std::size_t fault = absent;
    for (std::size_t j = 0; j < row.read_count; ++j) if (row.faults[j].key == e.key) {
      if (fault != absent) s.fail("duplicate Fault metric");
      fault = j;
    }
    // Arena generation belongs to a physical slot, not an Expert. A reloaded
    // logical page may legitimately move from generation 5 on one slot to
    // generation 3 on another. Preserve exact warm-page AND current-slot state.
    std::size_t slot_index = absent, unused_slot = absent;
    for (std::size_t j = 0; j < pool.slots.size(); ++j) {
      const auto& slot = pool.slots[j];
      if (!slot.seen && unused_slot == absent) unused_slot = j;
      if (slot.seen && slot.expert.device_block == e.device_block) slot_index = j;
    }
    if (slot_index == absent) {
      if (fault == absent || unused_slot == absent) { s.fail("Lease has no observed Arena slot"); continue; }
      slot_index = unused_slot;
    }
    auto& slot = pool.slots[slot_index];
    auto& page = pool.pages[e.page_index];
    if (fault != absent) {
      const auto& metric = row.faults[fault];
      if (metric.bytes != e.block_bytes || (slot.seen && e.generation <= slot.expert.generation))
        s.fail("Fault bytes or physical slot generation differ");
      const auto host = s.host_for_device(reinterpret_cast<U>(e.device_block), e.block_bytes);
      std::size_t matches = 0;
      for (std::size_t j = s.unclaimed_read; j < s.read_count; ++j) {
        auto& read = s.reads[j];
        if (read.result <= 0 || read.buffer != host || read.requested != metric.bytes) continue;
        ++matches;
        if (read.fault != absent || read.node != s.next_node || read.forward != s.forward_count - 1 ||
            read.result != static_cast<std::int64_t>(metric.bytes) || read.error)
          s.fail("actual direct read does not close its Fault");
        read.fault = s.store_count - 1;
      }
      if (!host || matches != 1) s.fail("Fault lacks unique real pread and actual alias");
      bytes += metric.bytes;
      if (slot.seen) pool.pages[slot.expert.page_index].seen = false;
    } else if (!page.seen || !same(e, page.expert) || !slot.seen || !same(e, slot.expert)) {
      s.fail("Hit lacks observed stable page and physical slot generation");
    }
    page = slot = {true, e};
  }
  for (std::size_t j = s.unclaimed_read; j < s.read_count; ++j) {
    const auto& read = s.reads[j];
    if (read.result >= 0 && read.fault == absent) s.fail("unexplained direct read");
  }
  if (snap.filesystem_bytes != pool.last.filesystem_bytes + bytes) s.fail("Snapshot filesystem bytes differ");
  s.fsbytes += bytes; s.faults += row.read_count; s.hits += row.count - row.read_count;
  s.unclaimed_read = s.read_count; pool.last = snap; s.current_pool = p;
  s.current_acquisition = s.store_count - 1; s.acquired = true;
}
struct Activation { mirage::RoutedExpertKernelBinding source; };
struct Instance {
  Activation activation; void* native{};
  ~Instance() { if (native) activation.source.plugin.destroy(native); }
};
void* create(const void* input, const mirage::PackageKernelDescriptor* p, const char** reason) noexcept {
  try {
    if (!input) return nullptr;
    auto i = std::make_unique<Instance>(); i->activation = *static_cast<const Activation*>(input);
    i->native = i->activation.source.plugin.create(i->activation.source.activation_input.get(), p, reason);
    return i->native ? i.release() : nullptr;
  } catch (...) { return nullptr; }
}
void destroy(void* p) noexcept { delete static_cast<Instance*>(p); }
bool validate(void* p, const mirage::ResidentNodeDescriptorV1* n,
              const mirage::RoutedDomainDescriptorV1* d, const char** reason) noexcept {
  auto* i = static_cast<Instance*>(p);
  return i && i->activation.source.plugin.validate_node(i->native, n, d, reason);
}
std::int32_t launch(void* p, const mirage::RoutedExpertLaunchV1* q) noexcept {
  auto* instance = static_cast<Instance*>(p); std::size_t index = absent;
  with_state([&](StateData& s) {
    if (!s.healthy() || !instance || !q || !q->descriptor || !q->domain || !q->routes || !q->stream ||
        !s.in_forward || !s.acquired || s.pending || s.next_node >= s.nodes.size() ||
        s.launch_count == s.launches.size()) { s.fail("routed launch phase differs"); return; }
    const auto& n = s.nodes[s.next_node]; const auto& d = n.domain;
    if (!q->descriptor->operation_id || !q->descriptor->kernel_id || n.operation != q->descriptor->operation_id ||
        n.kernel != q->descriptor->kernel_id || q->tokens != 1 || q->route_count != d.top_k ||
        q->domain->layer_id != d.layer_id || q->domain->expert_id_start != d.expert_id_start ||
        q->domain->expert_count != d.expert_count || q->domain->top_k != d.top_k ||
        q->position != s.forwards[s.forward_count - 1].position) { s.fail("launch differs from actual Plan order"); return; }
    const auto& a = s.stores[s.current_acquisition];
    for (std::size_t j = 0; j < q->route_count; ++j) {
      std::size_t matches{};
      for (std::size_t k = 0; k < a.count; ++k) matches += same(a.experts[k], q->routes[j]);
      if (matches != 1) { s.fail("launch capability differs from copied Lease"); return; }
      for (std::size_t k = 0; k < j; ++k) if (q->routes[k].page_index == q->routes[j].page_index)
        { s.fail("launch repeats route"); return; }
    }
    index = s.launch_count++; auto& l = s.launches[index];
    l.before = s.next(); l.session = q->session_id; l.position = q->position;
    l.stream = reinterpret_cast<U>(q->stream); l.owner = a.owner; l.slot = a.slot;
    l.forward = s.forward_count - 1; l.node = s.next_node; l.acquired = s.current_acquisition; l.count = q->route_count;
    std::copy_n(q->routes, l.count, l.routes.begin()); s.pending = true;
  });
  if (index == absent) return static_cast<std::int32_t>(mirage::KernelStatusV1::invalid_launch);
  const auto result = instance->activation.source.plugin.launch(instance->native, q);
  with_state([&](StateData& s) { auto& l = s.launches[index]; l.returned = s.next(); l.result = result;
    if (result) s.fail("actual routed Plugin failed"); });
  return result;
}
Json file_json(Identity f) { return {{"device", f.device}, {"inode", f.inode}, {"bytes", f.bytes},
    {"mode", f.mode}, {"valid", f.valid}}; }
Json expert_json(const mirage::LeasedExpert& e) { return {{"layer", e.key.layer_id}, {"expert", e.key.expert_id},
    {"page", e.page_index}, {"generation", e.generation}, {"block", reinterpret_cast<U>(e.device_block)}, {"bytes", e.block_bytes}}; }
Json snapshot_json(const Store& r) {
  const auto& s = r.snapshot;
  return {{"packages", s.packages}, {"expert_pages", s.expert_pages}, {"open_files", s.open_files},
      {"arena_slots", s.arena_slots}, {"arena_slot_bytes", s.arena_slot_bytes}, {"demand_slots", s.demand_slots},
      {"queue_depth", s.queue_depth}, {"direct_pread", r.direct}, {"fixed_files", s.fixed_files}, {"fixed_buffers", s.fixed_buffers},
      {"ready_pages", s.ready_pages}, {"pinned_pages", s.pinned_pages}, {"loading_pages", s.loading_pages},
      {"acquisitions", s.acquisitions}, {"faults", s.faults}, {"coalesced_faults", s.coalesced_faults},
      {"filesystem_reads", s.filesystem_reads}, {"filesystem_bytes", s.filesystem_bytes},
      {"activation_prewarm_reads", s.activation_prewarm_reads}, {"activation_prewarm_ns", s.activation_prewarm_ns},
      {"last_io_elapsed_ns", s.last_io_elapsed_ns}};
}
void fd_closed(int fd, Identity file, int result, int error, bool via_fclose) noexcept {
  with_state([&](StateData& s) {
    bool observed{};
    for (std::size_t i = 0; i < s.read_count; ++i) observed |= s.reads[i].fd == fd && same(s.reads[i].file, file);
    if (!observed) return;
    if (s.close_count == s.closed.size()) { s.fail("closed-FD record overflow"); return; }
    s.closed[s.close_count++] = {s.next(), fd, result, error, via_fclose, file};
    if (result) s.fail("actual observed read FD close failed");
  });
}
}  // namespace

bool experiment::observe_store(StoreObservation stage, const void* owner, std::size_t slot,
                        const mirage::PackageRuntime& runtime, const mirage::ExpertLeaseSet* lease) noexcept {
  bool accepted{};
  with_state([&](StateData& s) {
    if (s.store_count == s.stores.size()) { s.fail("Store record overflow"); return; }
    auto& row = s.stores[s.store_count++]; row.order = s.next(); row.stage = stage;
    row.owner = reinterpret_cast<U>(owner); row.slot = slot;
    row.forward = s.in_forward ? s.forward_count - 1 : absent; row.node = s.next_node;
    row.snapshot = runtime.snapshot(); row.direct = row.snapshot.io_mode == "direct-pread";
    row.snapshot.io_mode = {}; // copy fields, never retain a borrowed string
    row.empty = !lease || lease->empty();
    if (lease) {
      row.metrics = lease->metrics(); const auto experts = lease->experts(); const auto faults = lease->read_metrics();
      if (experts.size() > row.experts.size() || faults.size() > row.faults.size())
        { s.fail("borrowed Lease exceeds preallocated row"); return; }
      row.count = experts.size(); row.read_count = faults.size();
      std::copy(experts.begin(), experts.end(), row.experts.begin()); std::copy(faults.begin(), faults.end(), row.faults.begin());
    }
    if (!row.direct) s.fail("F6 trace requires actual direct-pread mode");
    switch (stage) {
      case StoreObservation::created: {
        const auto& snap = row.snapshot;
        if (s.in_forward || s.forward_count || lease || !row.owner || pool_index(s, row.owner) != absent ||
            s.pool_count == s.pools.size() || !snap.expert_pages || !snap.open_files ||
            !snap.arena_slots || snap.arena_slots > snap.expert_pages || !snap.arena_slot_bytes ||
            snap.demand_slots < s.max_sessions || snap.activation_prewarm_reads || snap.acquisitions ||
            snap.filesystem_reads || snap.pinned_pages || snap.loading_pages)
          { s.fail("actual Store activation differs"); break; }
        auto& pool = s.pools[s.pool_count++]; pool.owner = row.owner; pool.initial = pool.last = snap;
        s.reserve_rows(pool.pages, snap.expert_pages); // actual geometry before first launch
        s.reserve_rows(pool.slots, snap.arena_slots);
        break;
      }
      case StoreObservation::acquired: admit_acquired(s, row); break;
      case StoreObservation::before_release: {
        if (!s.acquired || s.current_acquisition == absent || row.empty)
          { s.fail("before-release phase differs"); break; }
        const auto& a = s.stores[s.current_acquisition];
        if (row.owner != a.owner || row.slot != a.slot || row.count != a.count || row.read_count != a.read_count)
          s.fail("before-release Lease shape differs");
        else for (std::size_t i = 0; i < row.count; ++i)
          if (!same(row.experts[i], a.experts[i])) s.fail("borrowed Lease changed before release");
        if (!s.pending) s.fail("Lease has no actual routed launch");
        else {
          const auto& l = s.launches[s.launch_count - 1];
          if (!(l.before < l.returned && l.returned < l.recorded && l.recorded < l.completed && l.completed < row.order))
            s.fail("Lease release precedes actual CUDA completion");
        }
        break;
      }
      case StoreObservation::released:
        if (!s.acquired || !row.empty || row.snapshot.pinned_pages || row.snapshot.loading_pages ||
            s.current_acquisition == absent || row.owner != s.stores[s.current_acquisition].owner ||
            row.slot != s.stores[s.current_acquisition].slot) s.fail("actual Lease retirement differs");
        if (s.current_pool != absent) s.pools[s.current_pool].last = row.snapshot;
        s.acquired = false; s.pending = false; s.current_acquisition = absent; s.current_pool = absent;
        if (s.in_forward) { ++s.forwards[s.forward_count - 1].releases; ++s.next_node; }
        break;
    }
    accepted = s.healthy();
  });
  return accepted;
}

namespace mirage::experiments::full_target_runtime {
struct ResourceAudit::State : StateData { using StateData::StateData; };
ResourceAudit::ResourceAudit(const Json& plan, std::size_t maximum)
    : state_(std::make_unique<State>(plan, maximum)) {
  std::lock_guard lock(active_mutex);
  if (active) throw std::runtime_error("another private resource observation is active");
  active = state_.get();
}
ResourceAudit::~ResourceAudit() {
  std::lock_guard lock(active_mutex); if (active == state_.get()) active = nullptr;
}
bool ResourceAudit::begin_forward(std::size_t replay, std::uint64_t position) noexcept {
  std::lock_guard lock(state_->mutex); auto& s = *state_;
  if (!s.healthy() || s.finished || !s.pool_count || s.in_forward || s.acquired || s.pending ||
      s.forward_count == s.forwards.size() || position >= s.max_positions) return s.fail("forward entry differs");
  if (!s.forward_count) { if (replay || position) return s.fail("first forward is not replay0 position0"); }
  else {
    const auto& last = s.forwards[s.forward_count - 1];
    if (!last.complete || !((replay == last.replay && position == last.position + 1) ||
        (replay == last.replay + 1 && position == 0))) return s.fail("forward/reset order differs");
  }
  s.forwards[s.forward_count++] = {replay, s.launch_count, 0, position, false};
  s.in_forward = true; s.next_node = 0; s.resource_count_at_forward = s.resource_count;
  return true;
}
bool ResourceAudit::end_forward() noexcept {
  std::lock_guard lock(state_->mutex); auto& s = *state_;
  if (!s.in_forward || s.acquired || s.pending || s.next_node != s.nodes.size() ||
      s.forwards[s.forward_count - 1].releases != s.nodes.size() ||
      s.resource_count_at_forward != s.resource_count) return s.fail("forward resource/Lease closure differs");
  s.in_forward = false;
  if (!s.healthy()) return false;
  s.forwards[s.forward_count - 1].complete = true; ++s.completed_forwards; return true;
}
RoutedExpertKernelBinding ResourceAudit::observe(RoutedExpertKernelBinding source) {
  if (!source.plugin.create || !source.plugin.destroy || !source.plugin.validate_node || !source.plugin.launch)
    throw std::invalid_argument("resource observer requires complete source Plugin");
  auto wrapped = source.plugin;
  wrapped.create = &create; wrapped.destroy = &destroy; wrapped.validate_node = &validate; wrapped.launch = &launch;
  return {wrapped, std::make_shared<const Activation>(Activation{std::move(source)})};
}
Json ResourceAudit::finish() {
  { std::lock_guard life(active_mutex);
    if (active != state_.get()) state_->fail("resource observer not active at finish"); else active = nullptr; }
  std::lock_guard lock(state_->mutex); auto& s = *state_;
  if (s.finished || !s.completed_forwards || s.completed_forwards != s.forward_count || s.in_forward ||
      s.pending || s.acquired || s.launch_count != s.completed_forwards * s.nodes.size() ||
      s.store_count != s.pool_count + 3 * s.launch_count || s.unclaimed_read != s.read_count)
    s.fail("incomplete bounded execution observation");
  s.finished = true;
  bool retired = s.physical_live == 0;
  for (std::size_t i = 0; i < s.resource_count; ++i) retired &= !s.resources[i].live;
  for (std::size_t i = 0; i < s.read_count; ++i) {
    const auto& r = s.reads[i]; bool closed{};
    for (std::size_t j = 0; j < s.close_count; ++j) { const auto& c = s.closed[j];
      closed |= c.fd == r.fd && same(c.file, r.file) && c.result == 0 && c.order > r.order; }
    if (!closed) retired = false;
  }
  if (!retired) s.fail("observed direct allocation or read FD remains live");
  Json out{{"schema_version", 1}, {"kind", "full-target-bounded-resource-observation"},
      {"bounded_trace_healthy", s.healthy()}, {"first_error", s.error ? Json(s.error) : Json(nullptr)},
      {"completed_forwards", s.completed_forwards}, {"observed_resources_retired", retired},
      {"whole_process_resource_accounting", false}, {"complete_96gib_ledger", false},
      {"generation_scope", "physical Arena slot address; warm Hits also match the current page"},
      {"native_numerical_reference_checked", false}, {"shared_library_internals_observed", false},
      {"scope", "actual sequential Plan routed calls, copied Leases, O_DIRECT pread and direct ELF allocation/event calls"},
      {"totals", {{"faults", s.faults}, {"hits", s.hits}, {"filesystem_bytes", s.fsbytes},
                  {"observed_direct_physical_peak_bytes", s.physical_peak}, {"observed_direct_physical_live_bytes", s.physical_live}}},
      {"capacity", {{"maximum_forwards", s.forwards.size()}, {"routed_nodes_per_forward", s.nodes.size()},
          {"maximum_top_k", s.max_top_k}, {"stores", s.stores.size()}, {"launches", s.launches.size()},
          {"pread_attempts", s.reads.size()}, {"resources", s.resources.size()},
          {"unexplained_release_attempts", s.unexplained.size()},
          {"payload_bytes", s.payload_bytes}, {"payload_byte_cap", byte_cap},
          {"overflow_is_rejection", true}, {"one_token_sequential_forwards", true}}}};
  out["unobserved"] = {"shared-library CUDA/cuBLAS internal allocations", "ordinary new/delete and libc heap",
      "metadata/Resident and other non-O_DIRECT file descriptors", "module/context lifetime", "kernel math correctness"};
  out["unexplained_typed_releases"] = Json::array();
  for (std::size_t i = 0; i < s.unexplained_count; ++i) { const auto& r = s.unexplained[i];
    out["unexplained_typed_releases"].push_back({{"api", release_name(r.kind)}, {"pointer", r.pointer},
                                             {"status", r.status}, {"order", r.order}}); }
  out["resources"] = Json::array();
  for (std::size_t i = 0; i < s.resource_count; ++i) { const auto& r = s.resources[i];
    out["resources"].push_back({{"kind", kind_name(r.kind)}, {"pointer", r.pointer}, {"bytes", r.bytes},
        {"physical_bytes", r.kind == Kind::registration || r.status != 0 ? 0 : r.bytes}, {"allocation_order", r.allocated},
        {"allocation_status", r.status}, {"device_alias", r.device_alias}, {"alias_order", r.alias_order},
        {"alias_status", r.alias_status}, {"release_attempt_order", r.release_attempt},
        {"released_order", r.retired}, {"release_status", r.release_status}, {"live", r.live}}); }
  out["reads"] = Json::array();
  for (std::size_t i = 0; i < s.read_count; ++i) { const auto& r = s.reads[i];
    out["reads"].push_back({{"order", r.order}, {"forward", r.forward}, {"node", r.node},
        {"acquisition_row", r.fault}, {"fd", r.fd}, {"flags", r.flags}, {"errno", r.error},
        {"offset", r.offset}, {"requested", r.requested}, {"result", r.result}, {"buffer", r.buffer}, {"file", file_json(r.file)}}); }
  out["closed_read_fds"] = Json::array();
  for (std::size_t i = 0; i < s.close_count; ++i) { const auto& r = s.closed[i];
    out["closed_read_fds"].push_back({{"order", r.order}, {"fd", r.fd}, {"result", r.result},
        {"errno", r.error}, {"via_fclose", r.via_fclose}, {"file", file_json(r.file)}}); }
  out["stores"] = Json::array();
  for (std::size_t i = 0; i < s.store_count; ++i) { const auto& r = s.stores[i];
    Json entries = Json::array(), faults = Json::array();
    for (std::size_t j = 0; j < r.count; ++j) entries.push_back(expert_json(r.experts[j]));
    for (std::size_t j = 0; j < r.read_count; ++j) { const auto& f = r.faults[j];
      faults.push_back({{"layer", f.key.layer_id}, {"expert", f.key.expert_id}, {"bytes", f.bytes}, {"latency_ns", f.latency_ns}}); }
    out["stores"].push_back({{"order", r.order}, {"stage", static_cast<unsigned>(r.stage)},
        {"owner", r.owner}, {"slot", r.slot}, {"forward", r.forward}, {"node", r.node}, {"empty", r.empty},
        {"snapshot", snapshot_json(r)}, {"experts", entries}, {"fault_read_metrics", faults},
        {"metrics", {{"filesystem_reads", r.metrics.filesystem_reads}, {"useful_bytes", r.metrics.useful_bytes},
                     {"io_elapsed_ns", r.metrics.io_elapsed_ns}}}}); }
  out["routed_launches"] = Json::array();
  for (std::size_t i = 0; i < s.launch_count; ++i) { const auto& r = s.launches[i]; Json entries = Json::array();
    for (std::size_t j = 0; j < r.count; ++j) { const auto& e = r.routes[j];
      entries.push_back(expert_json({{e.layer_id, e.expert_id}, e.page_index, e.expected_generation, e.device_block, e.block_bytes})); }
    out["routed_launches"].push_back({{"before", r.before}, {"returned", r.returned}, {"result", r.result},
        {"event_recorded", r.recorded}, {"event_completed", r.completed}, {"event", r.event},
        {"session", r.session}, {"position", r.position}, {"stream", r.stream},
        {"owner", r.owner}, {"slot", r.slot}, {"forward", r.forward}, {"node", r.node},
        {"operation_id", s.nodes[r.node].operation}, {"acquisition_row", r.acquired}, {"routes", entries}}); }
  out["forwards"] = Json::array();
  for (std::size_t i = 0; i < s.forward_count; ++i) { const auto& f = s.forwards[i];
    out["forwards"].push_back({{"replay", f.replay}, {"position", f.position}, {"first_launch", f.first_launch},
                             {"releases", f.releases}, {"complete", f.complete}}); }
  return out;
}
}  // namespace mirage::experiments::full_target_runtime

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
CUresult __real_cuMemAlloc_v2(CUdeviceptr*, std::size_t);
CUresult __real_cuMemFree_v2(CUdeviceptr);
CUresult __real_cuMemHostAlloc(void**, std::size_t, unsigned);
CUresult __real_cuMemFreeHost(void*);
cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
cudaError_t __real_cudaEventQuery(cudaEvent_t);
ssize_t __real_pread(int, void*, std::size_t, off_t);
int __real_close(int);
int __real_fclose(FILE*);
int __wrap_posix_memalign(void** p, std::size_t alignment, std::size_t bytes) {
  const auto r = __real_posix_memalign(p, alignment, bytes); const PreserveErrno save;
  allocated(Kind::posix_host, r == 0 ? reinterpret_cast<U>(*p) : 0, bytes, r); return r;
}
void __wrap_free(void* p) { const auto v = reinterpret_cast<U>(p); __real_free(p); const PreserveErrno save;
  released(v, 0, Kind::posix_host, Kind::posix_host); }
cudaError_t __wrap_cudaHostRegister(void* p, std::size_t bytes, unsigned flags) {
  const auto r = __real_cudaHostRegister(p, bytes, flags); const PreserveErrno save;
  allocated(Kind::registration, reinterpret_cast<U>(p), bytes, r); return r;
}
cudaError_t __wrap_cudaHostUnregister(void* p) {
  const auto r = __real_cudaHostUnregister(p); const PreserveErrno save;
  released(reinterpret_cast<U>(p), r, Kind::registration, Kind::registration); return r;
}
cudaError_t __wrap_cudaHostGetDevicePointer(void** p, void* host, unsigned flags) {
  const auto r = __real_cudaHostGetDevicePointer(p, host, flags); const PreserveErrno save;
  with_state([&](StateData& s) { s.alias(reinterpret_cast<U>(host), r == cudaSuccess ? reinterpret_cast<U>(*p) : 0, r); }); return r;
}
cudaError_t __wrap_cudaMallocManaged(void** p, std::size_t bytes, unsigned flags) {
  const auto r = __real_cudaMallocManaged(p, bytes, flags); const PreserveErrno save;
  allocated(Kind::managed, r == cudaSuccess ? reinterpret_cast<U>(*p) : 0, bytes, r); return r;
}
cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
  const auto r = __real_cudaMalloc(p, bytes); const PreserveErrno save;
  allocated(Kind::device, r == cudaSuccess ? reinterpret_cast<U>(*p) : 0, bytes, r); return r;
}
cudaError_t __wrap_cudaFree(void* p) {
  const auto r = __real_cudaFree(p); const PreserveErrno save;
  released(reinterpret_cast<U>(p), r, Kind::device, Kind::managed); return r;
}
cudaError_t __wrap_cudaHostAlloc(void** p, std::size_t bytes, unsigned flags) {
  const auto r = __real_cudaHostAlloc(p, bytes, flags); const PreserveErrno save;
  allocated(Kind::cuda_host, r == cudaSuccess ? reinterpret_cast<U>(*p) : 0, bytes, r); return r;
}
cudaError_t __wrap_cudaFreeHost(void* p) {
  const auto r = __real_cudaFreeHost(p); const PreserveErrno save;
  released(reinterpret_cast<U>(p), r, Kind::cuda_host, Kind::cuda_host); return r;
}
// Explicit ELF names: the installed CUDA 13 headers lower cuMemAlloc/Free to
// these _v2 symbols. Wrapping an unused unversioned name would prove nothing.
CUresult __wrap_cuMemAlloc_v2(CUdeviceptr* p, std::size_t bytes) {
  const auto r = __real_cuMemAlloc_v2(p, bytes); const PreserveErrno save;
  allocated(Kind::driver_device, r == CUDA_SUCCESS ? static_cast<U>(*p) : 0, bytes, r); return r;
}
CUresult __wrap_cuMemFree_v2(CUdeviceptr p) {
  const auto r = __real_cuMemFree_v2(p); const PreserveErrno save;
  released(static_cast<U>(p), r, Kind::driver_device, Kind::driver_device); return r;
}
CUresult __wrap_cuMemHostAlloc(void** p, std::size_t bytes, unsigned flags) {
  const auto r = __real_cuMemHostAlloc(p, bytes, flags); const PreserveErrno save;
  allocated(Kind::driver_host, r == CUDA_SUCCESS ? reinterpret_cast<U>(*p) : 0, bytes, r); return r;
}
CUresult __wrap_cuMemFreeHost(void* p) {
  const auto r = __real_cuMemFreeHost(p); const PreserveErrno save;
  released(reinterpret_cast<U>(p), r, Kind::driver_host, Kind::driver_host); return r;
}
cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t stream) {
  const auto r = __real_cudaEventRecord(e, stream); const PreserveErrno save;
  with_state([&](StateData& s) {
    if (!s.pending) return;
    auto& l = s.launches[s.launch_count - 1];
    if (l.stream != reinterpret_cast<U>(stream)) return;
    if (r != cudaSuccess || l.recorded || !l.returned) { s.fail("actual event record differs"); return; }
    l.event = reinterpret_cast<U>(e); l.recorded = s.next();
  }); return r;
}
cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
  const auto r = __real_cudaEventQuery(e); const PreserveErrno save;
  with_state([&](StateData& s) {
    if (!s.pending) return;
    auto& l = s.launches[s.launch_count - 1];
    if (l.event != reinterpret_cast<U>(e)) return;
    if (r == cudaSuccess) { if (l.completed) s.fail("duplicate completed event"); l.completed = s.next(); }
    else if (r != cudaErrorNotReady) s.fail("actual event query failed");
  }); return r;
}
ssize_t __wrap_pread(int fd, void* buffer, std::size_t bytes, off_t offset) {
  const auto r = __real_pread(fd, buffer, bytes, offset); const PreserveErrno save;
  with_state([&](StateData& s) {
    const auto flags = ::fcntl(fd, F_GETFL); if (flags >= 0 && !(flags & O_DIRECT)) return;
    if (s.read_count == s.reads.size()) { s.fail("pread record overflow"); return; }
    const auto f = identity(fd);
    s.reads[s.read_count++] = {s.next(), s.in_forward ? s.forward_count - 1 : absent, s.next_node, absent,
        fd, flags, r < 0 ? save.value : 0, offset, r, bytes, reinterpret_cast<U>(buffer), f};
    if (!s.in_forward || !f.valid || flags < 0 || offset < 0 || !bytes ||
        (r < 0 ? save.value != EINTR : r != static_cast<ssize_t>(bytes))) s.fail("actual direct read failed or outside forward");
  }); return r;
}
int __wrap_close(int fd) {
  const auto saved = errno; const auto f = identity(fd); errno = saved;
  const auto r = __real_close(fd); const PreserveErrno save;
  fd_closed(fd, f, r, r ? save.value : 0, false); return r;
}
int __wrap_fclose(FILE* file) {
  const auto saved = errno; const auto fd = ::fileno(file); const auto f = identity(fd); errno = saved;
  const auto r = __real_fclose(file); const PreserveErrno save;
  fd_closed(fd, f, r, r ? save.value : 0, true); return r;
}
}  // extern C

// CPU-only acceptance of the Expert store v2 (no CUDA): LRU cache, streaming
// ring and scan resistance, prefetch accounting, layer-scoped streaming pins,
// asynchronous prewarm, the streamed-read limit, failures, shutdown, and no
// allocation after activation. An in-memory engine makes ordering
// deterministic; the production pread and io_uring engines run the same
// workload against a real file.
//
//   mirage_expert_store_test [--require-io-uring]

#include "expert_store.hpp"
#include "io_engine.hpp"
#include "package_catalog.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <new>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
std::atomic_bool count_allocations{false};
std::atomic<std::uint64_t> allocations{0};
}  // namespace

void* operator new(const std::size_t size) {
  if (count_allocations.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (void* pointer = std::malloc(size); pointer != nullptr) return pointer;
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

namespace d = mirage::detail;
using mirage::ExpertAdmission;
using mirage::ExpertKey;
using mirage::RuntimeErrorCode;
using namespace std::chrono_literals;

constexpr std::size_t block_bytes = 16384;  // 4 pages: chunked speculative reads engage

// String literals only on the hot path: building a std::string message for
// every check would itself allocate inside the counted windows.
void require(const bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
void require(const bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void require_error(Function&& function, const RuntimeErrorCode code, const std::string& message) {
  try {
    function();
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == code, message + " (wrong code: " + error.what() + ")");
    return;
  }
  throw std::runtime_error(message + " (no error)");
}

std::byte pattern(const std::size_t page, const std::size_t offset) {
  return static_cast<std::byte>((page * 131 + offset * 7 + 1) & 0xffU);
}

// Deterministic in-memory engine: completes queued reads by copying from the
// pack image unless held; can fail chosen pages. Allocation-free after setup.
class MemoryEngine final : public d::IoEngine {
 public:
  MemoryEngine(const std::vector<std::byte>& pack, const std::size_t capacity)
      : pack_(pack) {
    queue_.reserve(capacity);
  }
  void submit(const std::span<const d::ReadRequest> requests) override {
    std::lock_guard lock(mutex_);
    for (const auto& request : requests) {
      queue_.push_back(request);
      ++submitted_;
    }
  }
  std::size_t reap(const std::span<d::ReadCompletion> out, const bool block) override {
    std::unique_lock lock(mutex_);
    for (;;) {
      std::size_t count = 0;
      for (std::size_t index = 0; index < queue_.size() && count < out.size();) {
        const auto request = queue_[index];
        const auto page = request.offset / block_bytes;
        if (held_.contains(page)) {
          ++index;
          continue;
        }
        if (failing_.contains(page)) {
          out[count++] = d::ReadCompletion{request.identity, -1, EIO};
        } else {
          std::memcpy(request.destination, pack_.data() + request.offset, request.bytes);
          out[count++] = d::ReadCompletion{request.identity,
                                           static_cast<std::int64_t>(request.bytes), 0};
        }
        queue_.erase(queue_.begin() + static_cast<std::ptrdiff_t>(index));
      }
      if (count != 0 || !block || queue_.empty()) return count;
      if (woken_) {
        woken_ = false;
        return 0;
      }
      changed_.wait(lock);
    }
  }
  void wake() noexcept override {
    std::lock_guard lock(mutex_);
    woken_ = true;
    changed_.notify_all();
  }
  [[nodiscard]] std::size_t in_flight() const noexcept override {
    std::lock_guard lock(mutex_);
    return queue_.size();
  }
  [[nodiscard]] bool fixed_files() const noexcept override { return false; }
  [[nodiscard]] bool fixed_buffers() const noexcept override { return false; }

  void hold(const std::size_t page) {
    std::lock_guard lock(mutex_);
    held_.insert(page);
  }
  void release(const std::size_t page) {
    std::lock_guard lock(mutex_);
    held_.erase(page);
    changed_.notify_all();
  }
  void fail(const std::size_t page) {
    std::lock_guard lock(mutex_);
    failing_.insert(page);
  }
  void heal(const std::size_t page) {
    std::lock_guard lock(mutex_);
    failing_.erase(page);
  }
  [[nodiscard]] std::size_t submitted() const {
    std::lock_guard lock(mutex_);
    return submitted_;
  }
  [[nodiscard]] std::size_t queued() const {
    std::lock_guard lock(mutex_);
    return queue_.size();
  }

 private:
  const std::vector<std::byte>& pack_;
  mutable std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<d::ReadRequest> queue_;
  std::set<std::size_t> held_;
  std::set<std::size_t> failing_;
  std::size_t submitted_{0};
  bool woken_{false};
};

enum class EngineKind { memory, pread, io_uring };

struct Options {
  std::uint32_t layers{4};
  std::uint32_t experts{8};
  std::size_t cache{8};
  std::size_t ring{8};
  std::size_t demands{4};
  EngineKind engine{EngineKind::memory};
  std::vector<std::size_t> prewarm;
};

struct TemporaryDirectory {
  TemporaryDirectory() {
    static std::atomic<int> sequence{0};
    path = std::filesystem::temp_directory_path() /
           ("mirage-expert-store-" + std::to_string(::getpid()) + "-" +
            std::to_string(sequence++));
    std::filesystem::create_directories(path);
  }
  ~TemporaryDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  TemporaryDirectory(const TemporaryDirectory&) = delete;
  TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;
  std::filesystem::path path;
};

struct FreeDeleter {
  void operator()(std::byte* pointer) const noexcept { std::free(pointer); }
};

// One store over a real pack file (layers x experts blocks, page = key order).
class Fixture {
 public:
  explicit Fixture(Options options) : options_(std::move(options)) {
    const auto& directory_ = directory_holder_.path;
    const auto pages = static_cast<std::size_t>(options_.layers) * options_.experts;
    image_.resize(pages * block_bytes);
    for (std::size_t page = 0; page < pages; ++page) {
      for (std::size_t offset = 0; offset < block_bytes; ++offset) {
        image_[page * block_bytes + offset] = pattern(page, offset);
      }
    }
    const auto pack = directory_ / "experts.pack";
    {
      const int fd = ::open(pack.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
      require(fd >= 0, "cannot create test pack");
      require(::write(fd, image_.data(), image_.size()) == static_cast<ssize_t>(image_.size()),
              "short test pack write");
      ::close(fd);
    }
    catalog_.kernel.slot_bytes = block_bytes;
    catalog_.kernel.alignment = 4096;
    catalog_.settings = d::ActivationSettings{
        options_.cache, options_.demands, options_.cache + options_.ring, 0,
        options_.engine == EngineKind::io_uring ? d::IoMode::io_uring_direct
                                                : d::IoMode::direct_pread,
        options_.engine == EngineKind::io_uring, d::BufferRegistration::disabled,
        d::FaultIntegrity::retained_fd, options_.ring};
    const int fd = ::open(pack.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "cannot open test pack");
    catalog_.packages.push_back(
        d::BoundPackage{"owner", "identity", "", pack, image_.size(), d::UniqueFd(fd)});
    for (std::uint32_t layer = 0; layer < options_.layers; ++layer) {
      for (std::uint32_t expert = 0; expert < options_.experts; ++expert) {
        const auto page = catalog_.experts.size();
        catalog_.experts.push_back(d::ExpertRecord{
            ExpertKey{layer, expert}, page, 0, page * block_bytes, block_bytes, ""});
      }
    }
    const auto slots = options_.cache + options_.ring;
    arena_bytes_ = slots * block_bytes;
    arena_owner_.reset(static_cast<std::byte*>(std::aligned_alloc(4096, arena_bytes_)));
    arena_ = arena_owner_.get();
    require(arena_ != nullptr, "arena allocation failed");
    std::memset(arena_, 0, arena_bytes_);
    std::unique_ptr<d::IoEngine> engine;
    if (options_.engine == EngineKind::memory) {
      auto memory = std::make_unique<MemoryEngine>(image_, slots);
      memory_ = memory.get();
      engine = std::move(memory);
    } else {
      engine = d::create_io_engine(catalog_.settings, catalog_.packages, arena_,
                                   arena_bytes_, slots);
    }
    d::PagePublisher publisher{this, &Fixture::on_publish, &Fixture::on_invalidate};
    published_.assign(pages, 0);
    store_ = std::make_unique<d::ExpertStore>(catalog_, arena_,
                                              reinterpret_cast<std::uintptr_t>(arena_),
                                              publisher, std::move(engine), options_.prewarm);
  }
  ~Fixture() { store_.reset(); }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;

  d::ExpertStore& store() { return *store_; }
  MemoryEngine& memory() { return *memory_; }
  std::size_t page(const ExpertKey key) const { return key.layer_id * options_.experts + key.expert_id; }

  // Verifies that a leased block holds exactly its pack bytes.
  void check_block(const mirage::LeasedExpert& leased) const {
    const auto* data = static_cast<const std::byte*>(leased.device_block);
    require(leased.block_bytes == block_bytes && data >= arena_ &&
                data + block_bytes <= arena_ + arena_bytes_,
            "Lease points outside the Arena");
    require(std::memcmp(data, image_.data() + leased.page_index * block_bytes, block_bytes) == 0,
            "leased block bytes differ from the pack");
    require(published_[leased.page_index] == leased.generation,
            "device Page Table entry was not published for the Lease");
  }
  std::vector<mirage::CachedPage> cache() const {
    std::vector<mirage::CachedPage> order(options_.cache + options_.ring);
    order.resize(store_->cache_order(order));
    return order;
  }
  std::size_t acquire_release(const std::vector<ExpertKey>& keys,
                              const ExpertAdmission admission = ExpertAdmission::cache) {
    const auto context = store_->acquire(keys, admission, true);
    const auto& demand = store_->demand(context);
    for (std::size_t index = 0; index < keys.size(); ++index) {
      require(demand.entries[index].key == keys[index], "Lease order differs from the keys");
      check_block(demand.entries[index]);
    }
    const auto reads = demand.read_count;
    store_->release(context);
    return reads;
  }

 private:
  static void on_publish(void* context, const std::size_t page, std::uintptr_t,
                         const std::uint64_t generation) noexcept {
    static_cast<Fixture*>(context)->published_[page] = generation;
  }
  static void on_invalidate(void* context, const std::size_t page) noexcept {
    static_cast<Fixture*>(context)->published_[page] = 0;
  }

  Options options_;
  TemporaryDirectory directory_holder_;
  std::vector<std::byte> image_;
  d::PackageCatalog catalog_;
  std::unique_ptr<std::byte, FreeDeleter> arena_owner_;
  std::byte* arena_{nullptr};
  std::size_t arena_bytes_{0};
  MemoryEngine* memory_{nullptr};
  std::vector<std::uint64_t> published_;
  std::unique_ptr<d::ExpertStore> store_;
};

std::vector<std::size_t> pages_of(const std::vector<mirage::CachedPage>& order) {
  std::vector<std::size_t> pages;
  for (const auto& entry : order) pages.push_back(entry.page);
  return pages;
}

std::vector<ExpertKey> layer_keys(const std::uint32_t layer, const std::uint32_t experts) {
  std::vector<ExpertKey> keys;
  for (std::uint32_t expert = 0; expert < experts; ++expert) keys.push_back({layer, expert});
  return keys;
}

// ------------------------------------------------------------------ tests --

void test_lru_hits_misses_and_eviction_order() {
  Fixture fixture({2, 8, 4, 0, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  require(fixture.acquire_release({{0, 0}, {0, 1}}) == 2, "two misses were not read");
  require(fixture.acquire_release({{0, 1}, {0, 0}, {0, 1}}) == 0, "hits caused reads");
  require(fixture.acquire_release({{0, 2}, {0, 3}}) == 2, "misses were not read");
  // Order MRU->LRU: 3 2 (then 0 1 touched earlier: 1 0 -> last touch order 0,1? no)
  require(pages_of(fixture.cache()) == std::vector<std::size_t>{3, 2, 1, 0},
          "LRU order after hits and misses differs");
  require(fixture.acquire_release({{0, 4}}) == 1, "miss into a full cache was not read");
  require(pages_of(fixture.cache()) == std::vector<std::size_t>{4, 3, 2, 1},
          "the least recently used page was not evicted");
  const auto counters = store.counters();
  require(counters.cache_hits == 2 && counters.cache_misses == 5 &&
              counters.arena.evictions == 1 && counters.reads_completed == 5 &&
              counters.acquisitions == 4,
          "LRU counters differ");
}

void test_unknown_key_fails_before_any_read() {
  Fixture fixture({2, 8, 4, 0, 2, EngineKind::memory, {}});
  const std::vector<ExpertKey> keys{{0, 1}, {9, 9}};
  require_error([&] { static_cast<void>(fixture.store().acquire(keys, ExpertAdmission::cache, true)); },
                RuntimeErrorCode::unavailable_expert, "a non-owned key was admitted");
  require(fixture.memory().submitted() == 0, "a rejected Demand Set started a read");
  require(fixture.store().idle(), "a rejected Demand Set left state behind");
}

void test_scan_through_ring_leaves_cache_untouched() {
  Fixture fixture({6, 8, 6, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{0, 0}, {1, 3}, {2, 5}, {3, 7}, {4, 1}, {5, 2}});
  const auto before = fixture.cache();
  require(before.size() == 6, "cache was not filled");
  const auto reads_before = store.counters().reads_completed;
  // Full scan: every page of every layer streamed and used once.
  for (std::uint32_t layer = 0; layer < 6; ++layer) {
    const auto keys = layer_keys(layer, 8);
    for (std::size_t window = 0; window < keys.size(); window += 3) {
      const std::vector<ExpertKey> part(keys.begin() + static_cast<std::ptrdiff_t>(window),
                                        keys.begin() + static_cast<std::ptrdiff_t>(std::min(window + 3, keys.size())));
      fixture.acquire_release(part, ExpertAdmission::stream);
    }
  }
  const auto after = fixture.cache();
  require(after.size() == before.size(), "scan changed the cache size");
  for (std::size_t index = 0; index < after.size(); ++index) {
    require(after[index].page == before[index].page && after[index].slot == before[index].slot &&
                after[index].generation == before[index].generation,
            "scan changed cache contents, order or generations");
  }
  const auto counters = store.counters();
  require(counters.reads_completed - reads_before == 48 - 6,
          "scan did not read exactly the uncached pages");
  require(counters.arena.evictions == 0 && counters.arena.recycles >= 48 - 6 - 8,
          "scan evicted the cache instead of recycling the ring");
}

void test_ring_hit_promotes_for_decode_without_io() {
  Fixture fixture({2, 8, 2, 8, 2, EngineKind::memory, {}});
  fixture.acquire_release({{0, 0}, {0, 1}});
  fixture.acquire_release({{1, 4}}, ExpertAdmission::stream);
  const auto submitted = fixture.memory().submitted();
  require(fixture.acquire_release({{1, 4}}) == 0, "decode hit on a ring page read again");
  require(fixture.memory().submitted() == submitted, "promotion performed I/O");
  require(pages_of(fixture.cache()) == std::vector<std::size_t>{12, 1},
          "promoted page is not most recently used, or the LRU page stayed");
  const auto counters = fixture.store().counters();
  require(counters.arena.promotions == 1 && counters.ring_hits == 1 &&
              counters.arena.cache_slots == 2 && counters.arena.ring_slots == 8,
          "promotion accounting differs");
}

// End of a prefill: the driver admits the blocks the last prompt rows used
// (a cache-admission prefetch before release_stream_layer): ring blocks are
// promoted without I/O, cached blocks move to the most recently used end.
void test_cache_prefetch_promotes_ring_and_touches_cache_without_io() {
  Fixture fixture({2, 8, 3, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{0, 0}, {0, 1}, {0, 2}});
  const auto streamed = store.acquire_stream({1, 5});
  fixture.check_block(streamed);
  const auto submitted = fixture.memory().submitted();
  const std::vector<ExpertKey> last_rows{{0, 0}, {1, 5}};
  const auto id = store.prefetch(last_rows, ExpertAdmission::cache);
  const auto status = store.wait_prefetch(id);
  store.drop_prefetch(id);
  store.release_stream_layer(1);
  require(status.present == 2 && status.issued == 0 && fixture.memory().submitted() == submitted,
          "end-of-prefill admission performed I/O");
  require(pages_of(fixture.cache()) == std::vector<std::size_t>{13, 0, 2},
          "promoted and touched blocks are not most recently used");
  require(store.counters().arena.promotions == 1 && store.counters().arena.evictions == 1,
          "promotion did not replace the LRU tail");
  require(store.idle(), "end-of-prefill admission left pins");
}

void test_cold_start_streams_into_free_cache_slots_without_eviction() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  fixture.acquire_release({{0, 0}});
  fixture.acquire_release({{1, 0}, {1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7},
                           {0, 5}},
                          ExpertAdmission::stream);
  const auto counters = fixture.store().counters();
  require(counters.arena.evictions == 0, "a streamed read evicted the cache");
  // One cache page, then the ring (8) and after that free cache slots only.
  require(fixture.cache().front().page == 0, "streamed pages displaced the decode page");
}

void test_prefetch_accounting_and_non_blocking() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  fixture.acquire_release({{0, 0}});
  engine.hold(fixture.page({1, 0}));
  const std::vector<ExpertKey> keys{{0, 0}, {1, 0}, {1, 1}, {1, 1}, {7, 7}};
  const auto id = store.prefetch(keys, ExpertAdmission::stream);
  auto status = store.prefetch_status(id);
  require(status.requested == 5 && status.present == 1 && status.rejected == 1 &&
              status.issued == 2 && status.in_flight == 1,
          "prefetch classification differs");
  require(!status.done, "prefetch waited for its reads (it must not block)");
  // acquire_set waits only for its own key: page (1,1) completes, (1,0) is held.
  const std::vector<ExpertKey> other{{1, 1}};
  const auto context = store.acquire(other, ExpertAdmission::stream, true);
  store.release(context);
  status = store.prefetch_status(id);
  require(!status.done && status.completed == 1, "held prefetch read completed early");
  engine.release(fixture.page({1, 0}));
  status = store.wait_prefetch(id);
  require(status.done && status.completed == 2 && status.failed == 0,
          "prefetch did not complete");
  store.drop_prefetch(id);
  require_error([&] { static_cast<void>(store.prefetch_status(id)); },
                RuntimeErrorCode::stale_completion, "dropped prefetch handle stayed valid");
  const auto counters = store.counters();
  // (1,1) was either still loading (coalesced) or already in the ring (hit).
  require(counters.prefetch_issued == 2 && counters.prefetch_completed == 2 &&
              counters.prefetch_rejected == 1 && counters.prefetch_present == 1 &&
              counters.prefetch_in_flight == 1 && counters.coalesced + counters.ring_hits == 1,
          "global prefetch counters differ: issued=" + std::to_string(counters.prefetch_issued) +
              " completed=" + std::to_string(counters.prefetch_completed) +
              " rejected=" + std::to_string(counters.prefetch_rejected) +
              " coalesced=" + std::to_string(counters.coalesced) +
              " ring_hits=" + std::to_string(counters.ring_hits));
}

void test_acquire_waits_only_for_its_own_keys() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  engine.hold(fixture.page({1, 2}));
  const std::vector<ExpertKey> slow{{1, 2}};
  const auto id = store.prefetch(slow, ExpertAdmission::cache);
  const auto started = std::chrono::steady_clock::now();
  require(fixture.acquire_release({{0, 3}}) == 1, "independent miss was not read");
  require(std::chrono::steady_clock::now() - started < 2s,
          "an unrelated held read delayed acquire_set");
  // A key that is in flight is waited for, and read only once.
  std::atomic_bool finished{false};
  std::thread waiter([&] {
    const auto context = store.acquire(slow, ExpertAdmission::cache, true);
    require(store.demand(context).read_count == 0, "coalesced key was read twice");
    store.release(context);
    finished = true;
  });
  std::this_thread::sleep_for(50ms);
  require(!finished.load(), "acquire_set returned before its in-flight key");
  engine.release(fixture.page({1, 2}));
  waiter.join();
  require(finished.load() && engine.submitted() == 2, "coalescing read differs");
  static_cast<void>(store.wait_prefetch(id));
  store.drop_prefetch(id);
}

template <typename Predicate>
bool bounded_wait(Predicate predicate) {
  const auto deadline = std::chrono::steady_clock::now() + 2s;
  while (!predicate() && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(1ms);
  return predicate();
}

void test_complete_demand_reservations(const bool stream = false) {
  Fixture fixture(stream ? Options{3, 2, 1, 2, 2, EngineKind::memory, {}}
                         : Options{1, 4, 2, 0, 2, EngineKind::memory, {1}});
  const auto admission = stream ? ExpertAdmission::stream : ExpertAdmission::cache;
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  if (stream) fixture.acquire_release({{2, 0}});  // leave only the ring usable
  fixture.acquire_release({{0, 0}}, admission);
  engine.hold(1);
  d::ExpertStore::PrefetchId prefetch{};
  if (stream) prefetch = store.prefetch(std::vector<ExpertKey>{{0, 1}}, admission);
  else store.start_prewarm();
  require(bounded_wait([&] { return engine.queued() == 1; }), "background read did not start");
  const std::vector<ExpertKey> first{{0, 0}, stream ? ExpertKey{1, 0} : ExpertKey{0, 2}};
  const std::vector<ExpertKey> second{{0, 1}, stream ? ExpertKey{1, 1} : ExpertKey{0, 3}};
  std::atomic<int> completed{0}, failed{0};
  std::atomic<int> start{0};
  auto acquire = [&](const auto& keys, int turn) {
    while (start.load() < turn) std::this_thread::yield();
    std::size_t context = d::no_index;
    try {
      context = store.acquire(keys, admission, true);
      for (const auto& entry : std::span(store.demand(context).entries.data(), keys.size()))
        fixture.check_block(entry);
      store.release(context);
      context = d::no_index;
      ++completed;
    } catch (...) {
      if (context != d::no_index) store.release(context);
      ++failed;
    }
  };
  std::thread a([&] { acquire(first, 1); }), b([&] { acquire(second, 2); });
  allocations = 0;
  count_allocations = true;
  start = 1;
  const bool first_waiting = bounded_wait([&] { return store.counters().demand_contexts == 1; });
  start = 2;
  const bool waiting = bounded_wait([&] { return store.counters().demand_contexts == 2; });
  engine.release(1);
  const bool finished = bounded_wait([&] { return completed.load() + failed.load() == 2; });
  count_allocations = false;
  if (!finished) store.shutdown();
  a.join();
  b.join();
  require(first_waiting && waiting && finished && completed == 2 && failed == 0,
          "partial demand reservations prevented concurrent progress (2s watchdog)");
  require(allocations == 0, "concurrent reservations allocated after activation");
  if (stream) store.drop_prefetch(prefetch);
  require(store.counters().arena.pinned == 0 && store.idle(), "reservations leaked pins");
}

// Three admitted requests share one read; a failing owner must leave that
// read valid for the other two, including after its context is reused.
void test_shared_reservations_and_failed_owner() {
  for (const bool fail_owner : {false, true}) {
    Fixture fixture({1, 4, 4, 0, 3, EngineKind::memory, {}});
    auto& store = fixture.store();
    auto& engine = fixture.memory();
    engine.hold(0);
    engine.hold(1);
    if (fail_owner) engine.fail(1);
    const std::vector<ExpertKey> keys[] = {{{0, 0}, {0, 1}}, {{0, 0}, {0, 2}}, {{0, 0}, {0, 3}}};
    std::atomic<int> completed{0}, failed{0}, unexpected{0};
    auto acquire = [&](const int index) {
      std::size_t context = d::no_index;
      try {
        context = store.acquire(keys[index], ExpertAdmission::cache, true);
        for (std::size_t key = 0; key < 2; ++key) fixture.check_block(store.demand(context).entries[key]);
        store.release(context);
        context = d::no_index;
        ++completed;
      } catch (const mirage::RuntimeError& error) {
        if (error.code() == RuntimeErrorCode::io_failure) ++failed;
        else ++unexpected;
      } catch (...) {
        if (context != d::no_index) store.release(context);
        ++unexpected;
      }
    };
    std::thread owner([&] { acquire(0); });
    const bool owner_started = bounded_wait([&] { return engine.submitted() == 2; });
    std::thread second([&] { acquire(1); }), third([&] { acquire(2); });
    const bool shared = bounded_wait([&] {
      return store.counters().demand_contexts == 3 && engine.submitted() == 4;
    });
    engine.release(1);
    const bool owner_failed = !fail_owner || bounded_wait([&] { return failed.load() == 1; });
    const bool retained = store.page(0).state == mirage::PageState::loading && completed == 0;
    const bool reusable = !fail_owner || bounded_wait([&] {
      return store.page(2).state == mirage::PageState::ready;
    });
    const std::vector<ExpertKey> reused_key{{0, 2}};
    const auto reused = fail_owner ? store.acquire_resident(reused_key) : d::no_index;
    engine.release(0);
    const bool finished = bounded_wait([&] { return completed + failed + unexpected == 3; });
    if (!finished) store.shutdown();
    owner.join(); second.join(); third.join();
    bool reused_intact = true;
    if (reused != d::no_index) {
      fixture.check_block(store.demand(reused).entries[0]);
      reused_intact = store.demand(reused).read_count == 0 && store.demand(reused).read_bytes == 0;
      store.release(reused);
    }
    require(owner_started && shared && owner_failed && retained && reusable && reused_intact &&
                (!fail_owner || reused != d::no_index) && finished && unexpected == 0,
            "shared read ownership was lost on failure or concurrent acquisition");
    require(completed == (fail_owner ? 2 : 3) && failed == (fail_owner ? 1 : 0),
            "shared demand outcomes differ");
    require(engine.submitted() == 4 && store.idle(), "shared requests duplicated reads or leaked pins");
    if (fail_owner) {
      engine.heal(1);
      require(fixture.acquire_release(keys[0]) == 1, "next request did not recover the failed page");
    }
  }
}

void test_required_key_upgrades_queued_prefetch_placement() {
  Fixture fixture({3, 2, 2, 2, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{0, 0}, {0, 1}});
  const auto stream_first = store.acquire_stream({1, 0});
  const auto stream_second = store.acquire_stream({1, 1});
  const std::vector<ExpertKey> pending{{2, 1}}, keys{{2, 1}};
  const auto prefetch = store.prefetch(pending, ExpertAdmission::stream);
  require(store.counters().arena.queued == 1, "prefetch did not queue behind stream pins");
  std::atomic<int> completed{0}, failed{0};
  std::atomic_bool start{false};
  std::thread demand([&] {
    while (!start.load()) std::this_thread::yield();
    std::size_t context = d::no_index;
    try {
      context = store.acquire(keys, ExpertAdmission::cache, true);
      fixture.check_block(store.demand(context).entries[0]);
      require(store.demand(context).read_count == 0, "demand stole queued prefetch accounting");
      store.release(context);
      context = d::no_index;
      ++completed;
    } catch (...) {
      if (context != d::no_index) store.release(context);
      ++failed;
    }
  });
  allocations = 0;
  count_allocations = true;
  start = true;
  const bool finished = bounded_wait([&] { return completed + failed == 1; });
  count_allocations = false;
  if (!finished) store.shutdown();
  demand.join();
  fixture.check_block(stream_first);
  fixture.check_block(stream_second);
  const auto status = store.prefetch_status(prefetch);
  store.release_stream_layer(1);
  store.drop_prefetch(prefetch);
  require(finished && completed == 1 && failed == 0 && status.issued == 1 &&
              status.completed == 1 && status.failed == 0,
          "single required key could not place queued prefetch in evictable cache (2s watchdog)");
  require(allocations == 0, "queued required placement allocated after activation");
  require(fixture.memory().submitted() == 5, "queued demand duplicated the prefetch read");
  require(store.idle(), "queued prefetch overlap leaked reservations");
}

void test_rollback_preserves_queued_prefetch_owner() {
  Fixture fixture({3, 2, 2, 2, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{0, 0}, {0, 1}});
  const std::vector<ExpertKey> held{{0, 0}};
  const auto cache_lease = store.acquire(held, ExpertAdmission::cache, true);
  const auto stream_first = store.acquire_stream({1, 0});
  const auto stream_second = store.acquire_stream({1, 1});
  const std::vector<ExpertKey> pending{{2, 0}}, keys{{2, 0}, {2, 1}};
  const auto prefetch = store.prefetch(pending, ExpertAdmission::stream);
  require(store.counters().arena.queued == 1, "prefetch did not queue behind stream pins");
  std::atomic<int> completed{0}, failed{0};
  std::thread demand([&] {
    std::size_t context = d::no_index;
    try {
      context = store.acquire(keys, ExpertAdmission::cache, true);
      fixture.check_block(store.demand(context).entries[0]);
      fixture.check_block(store.demand(context).entries[1]);
      require(store.demand(context).read_count == 1, "demand stole queued prefetch accounting");
      store.release(context);
      context = d::no_index;
      ++completed;
    } catch (...) {
      if (context != d::no_index) store.release(context);
      ++failed;
    }
  });
  // The queued first key can reserve a cache slot, but the second key
  // cannot fit until the delivered cache lease is released. Rollback must
  // restore the pending owner, which can then use the freed cache slot.
  const bool rolled_back = bounded_wait([&] {
    return store.counters().arena.aborts != 0 && store.prefetch_status(prefetch).done;
  });
  const bool no_partial_demand = fixture.memory().submitted() == 5 && completed == 0;
  fixture.check_block(store.demand(cache_lease).entries[0]);
  store.release(cache_lease);
  const bool finished = bounded_wait([&] { return completed + failed == 1; });
  if (!finished) store.shutdown();
  demand.join();
  fixture.check_block(stream_first);
  fixture.check_block(stream_second);
  const auto status = store.prefetch_status(prefetch);
  store.release_stream_layer(1);
  store.drop_prefetch(prefetch);
  require(rolled_back && no_partial_demand && finished && completed == 1 && failed == 0 && status.issued == 1 &&
              status.completed == 1 && status.failed == 0,
          "rollback stranded a queued prefetch or lost shared I/O ownership");
  require(store.idle(), "queued prefetch overlap leaked reservations");
}

void test_blocked_reservation_allows_independent_progress(const bool layer_pin = false) {
  Fixture fixture({1, 4, 3, 0, 3, EngineKind::memory, {}});
  auto& store = fixture.store();
  const std::vector<ExpertKey> resident{{0, 0}}, whole{{0, 1}, {0, 2}, {0, 3}}, small{{0, 1}};
  fixture.acquire_release(resident);
  const auto lease = layer_pin ? d::no_index : store.acquire(resident, ExpertAdmission::cache, true);
  const auto held = layer_pin ? store.acquire_stream(resident[0]) : store.demand(lease).entries[0];
  std::atomic<int> completed{0}, failed{0};
  auto acquire = [&](const auto& keys) {
    std::size_t context = d::no_index;
    try {
      context = store.acquire(keys, ExpertAdmission::cache, true);
      for (std::size_t key = 0; key < keys.size(); ++key)
        fixture.check_block(store.demand(context).entries[key]);
      store.release(context);
      context = d::no_index;
      ++completed;
    } catch (...) {
      if (context != d::no_index) store.release(context);
      ++failed;
    }
  };
  std::thread blocked([&] { acquire(whole); });
  const bool waiting = bounded_wait([&] { return store.counters().demand_contexts == (layer_pin ? 1U : 2U); });
  const bool no_partial_io = fixture.memory().submitted() == 1;
  std::thread independent([&] { acquire(small); });
  const bool progressed = bounded_wait([&] { return completed.load() == 1; });
  fixture.check_block(held);
  // Either form of cache pin release must wake the blocked reservation.
  if (layer_pin) store.release_stream_layer(0);
  else store.release(lease);
  const bool finished = bounded_wait([&] { return completed + failed == 2; });
  if (!finished) store.shutdown();
  blocked.join(); independent.join();
  require(waiting && no_partial_io && progressed && finished && completed == 2 && failed == 0,
          "blocked reservation issued partial I/O or blocked a feasible independent request");
  require(store.idle(), "independent progress leaked pins or reservations");
}

void test_shutdown_wakes_reservation_and_io_waiters() {
  Fixture fixture({1, 4, 2, 0, 3, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  // An already-delivered lease must remain valid through shutdown.
  const std::vector<ExpertKey> resident{{0, 0}};
  const auto lease = store.acquire(resident, ExpertAdmission::cache, true);
  engine.hold(1);
  const std::vector<ExpertKey> shared{{0, 1}}, blocked{{0, 2}, {0, 3}};
  std::atomic<int> shutdown{0}, unexpected{0};
  auto acquire = [&](const auto& keys) {
    try {
      const auto context = store.acquire(keys, ExpertAdmission::cache, true);
      store.release(context);
      ++unexpected;
    } catch (const mirage::RuntimeError& error) {
      if (error.code() == RuntimeErrorCode::shutting_down) ++shutdown;
      else ++unexpected;
    } catch (...) { ++unexpected; }
  };
  std::thread first([&] { acquire(shared); });
  const bool started = bounded_wait([&] { return engine.queued() == 1; });
  std::thread second([&] { acquire(blocked); });
  const bool waiting = bounded_wait([&] { return store.counters().demand_contexts == 3; });
  store.shutdown();
  const bool awakened = bounded_wait([&] { return shutdown + unexpected == 2; });
  engine.release(1);
  first.join(); second.join();
  fixture.check_block(store.demand(lease).entries[0]);
  store.release(lease);
  require(started && waiting && awakened && shutdown == 2 && unexpected == 0,
          "shutdown did not wake all reservation and I/O waiters");
  require(bounded_wait([&] { return store.idle(); }), "shutdown leaked pins or I/O");
}

void test_layer_streaming_pins_and_release() {
  // The V8 prefill pattern: prefetch(L+1) while acquiring L, release_layer(L).
  Fixture fixture({5, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{0, 0}, {2, 2}, {3, 3}, {4, 4}});
  const auto before = fixture.cache();
  auto first = store.prefetch(layer_keys(0, 8), ExpertAdmission::stream);
  for (std::uint32_t layer = 0; layer < 5; ++layer) {
    d::ExpertStore::PrefetchId next{};
    const bool has_next = layer + 1 < 5;
    if (has_next) next = store.prefetch(layer_keys(layer + 1, 8), ExpertAdmission::stream);
    for (std::uint32_t expert = 0; expert < 8; expert += (expert % 3 == 1) ? 2 : 1) {
      const auto leased = store.acquire_stream({layer, expert});
      fixture.check_block(leased);
      const auto again = store.acquire_stream({layer, expert});
      require(again.device_block == leased.device_block, "stream acquire is not idempotent");
    }
    require(store.counters().stream_pins > 0, "stream pins were not held");
    store.release_stream_layer(layer);
    require(store.counters().stream_pins == 0, "release_stream_layer kept pins");
    store.drop_prefetch(first);
    if (has_next) first = next;
  }
  const auto after = fixture.cache();
  require(pages_of(after) == pages_of(before), "layer streaming changed the cache");
  const auto counters = store.counters();
  // Acquired cached pages: (0,0), (3,3), (4,4); (2,2) is skipped by the pattern.
  require(counters.arena.evictions == 0 && counters.cache_hits == 3,
          "streaming evicted the cache or missed cached pages");
  require(store.idle(), "layer streaming left pins, reads or queued pages");
}

void test_ring_backpressure_queues_prefetch_until_release() {
  Fixture fixture({3, 8, 2, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{2, 0}, {2, 1}});  // cache full
  for (std::uint32_t expert = 0; expert < 8; ++expert) {
    static_cast<void>(store.acquire_stream({0, expert}));
  }
  const auto id = store.prefetch(layer_keys(1, 8), ExpertAdmission::stream);
  auto status = store.prefetch_status(id);
  require(status.issued == 8 && store.counters().arena.queued == 8,
          "prefetch into a pinned ring was not queued");
  store.release_stream_layer(0);
  status = store.wait_prefetch(id);
  require(status.done && status.completed == 8 && store.counters().arena.queued == 0,
          "queued prefetch did not start after release");
  for (std::uint32_t expert = 0; expert < 8; ++expert) {
    fixture.check_block(store.acquire_stream({1, expert}));
  }
  require(store.counters().ring_hits >= 8, "prefetched layer was not a ring hit");
  store.release_stream_layer(1);
  store.drop_prefetch(id);
}

void test_ring_exhausted_by_pins_fails_fast() {
  Fixture fixture({3, 8, 2, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{2, 0}, {2, 1}});
  for (std::uint32_t expert = 0; expert < 8; ++expert) {
    static_cast<void>(store.acquire_stream({0, expert}));
  }
  const auto start = std::chrono::steady_clock::now();
  require_error([&] { static_cast<void>(store.acquire_stream({1, 0})); },
                RuntimeErrorCode::resource_exhausted, "exhausted ring did not fail fast");
  require(std::chrono::steady_clock::now() - start < 2s, "exhausted ring blocked");
  store.release_stream_layer(0);
  fixture.check_block(store.acquire_stream({1, 0}));
  store.release_stream_layer(1);
}

void test_ring_must_hold_one_layer() {
  bool rejected = false;
  try {
    Fixture fixture({2, 8, 4, 4, 2, EngineKind::memory, {}});
  } catch (const mirage::RuntimeError& error) {
    rejected = error.code() == RuntimeErrorCode::invalid_manifest;
  }
  require(rejected, "a ring smaller than one layer was admitted");
}

void test_demand_steals_unclaimed_prefetch() {
  Fixture fixture({3, 8, 2, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.acquire_release({{2, 0}, {2, 1}});
  const auto id = store.prefetch(layer_keys(1, 8), ExpertAdmission::stream);
  static_cast<void>(store.wait_prefetch(id));
  // The ring is full of unclaimed prefetches; a demand must not wait on them.
  const auto leased = store.acquire_stream({0, 5});
  fixture.check_block(leased);
  require(store.counters().arena.steals == 1, "demand did not steal the oldest prefetch");
  store.release_stream_layer(0);
  store.release_stream_layer(1);
  store.drop_prefetch(id);
}

void wait_ready(Fixture& fixture, const std::vector<std::size_t>& pages) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  for (const auto page : pages) {
    while (fixture.store().page(page).state != mirage::PageState::ready) {
      require(std::chrono::steady_clock::now() < deadline, "page did not become ready");
      std::this_thread::sleep_for(1ms);
    }
  }
}

void test_prewarm_is_async_in_profile_order_and_never_evicts() {
  Options options{2, 8, 4, 8, 2, EngineKind::memory, {9, 3, 12, 1, 5, 7}};
  Fixture fixture(options);
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  engine.hold(9);
  store.start_prewarm();
  wait_ready(fixture, {3, 12, 1});
  // Demand runs while prewarm is stalled; it evicts the least popular page.
  require(fixture.acquire_release({{0, 0}}) == 1, "demand did not run during prewarm");
  engine.release(9);
  store.wait_prewarm();
  const auto counters = store.counters();
  require(counters.prewarm_done && counters.prewarm_planned == 6 &&
              counters.prewarm_completed == 4 && counters.arena.evictions == 1,
          "prewarm evicted, or did not stop at a full cache");
  // Demand page most recent; prewarm pages at the cold end in profile order.
  require(pages_of(fixture.cache()) == std::vector<std::size_t>{0, 3, 12, 9},
          "prewarm order differs from the profile");
}

void test_cache_miss_waits_for_loading_slots() {
  Options options{2, 8, 2, 8, 2, EngineKind::memory, {4, 5}};
  Fixture fixture(options);
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  engine.hold(4);
  engine.hold(5);
  store.start_prewarm();
  std::atomic_bool finished{false};
  std::thread demand([&] {
    fixture.acquire_release({{0, 0}});
    finished = true;
  });
  std::this_thread::sleep_for(50ms);
  require(!finished.load(), "a miss into loading-only slots did not wait");
  engine.release(4);
  demand.join();
  engine.release(5);
  store.wait_prewarm();
  require(store.counters().arena.evictions == 1, "the waiting miss did not evict");
}

void test_stream_read_limit_pauses_bulk_reads_only() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  store.set_stream_read_limit(0);
  const auto id = store.prefetch(layer_keys(1, 8), ExpertAdmission::stream);
  std::this_thread::sleep_for(50ms);
  require(engine.submitted() == 0 && !store.prefetch_status(id).done,
          "paused streamed reads were submitted");
  require(fixture.acquire_release({{0, 1}}) == 1, "a decode miss was throttled");
  store.set_stream_read_limit(2);
  const auto status = store.wait_prefetch(id);
  require(status.done && status.completed == 8, "raised limit did not resume streaming");
  require(store.counters().stream_read_limit == 2, "limit was not reported");
  store.set_stream_read_limit(std::numeric_limits<std::size_t>::max());
  store.drop_prefetch(id);
}

void test_read_failure_rolls_back_and_recovers() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  engine.fail(fixture.page({0, 6}));
  const std::vector<ExpertKey> keys{{0, 5}, {0, 6}};
  // The second read of the set fails; the error names it with its errno,
  // bytes returned and bytes expected.
  const auto expected = "Expert Fault read 1 failed: errno=" + std::to_string(EIO) +
                        " returned=-1 expected=" + std::to_string(block_bytes);
  try {
    static_cast<void>(store.acquire(keys, ExpertAdmission::cache, true));
    throw std::runtime_error("failed read was not reported");
  } catch (const mirage::RuntimeError& error) {
    require(error.code() == RuntimeErrorCode::io_failure && expected == error.what(),
            std::string("failed read detail differs: ") + error.what());
  }
  require(store.idle(), "failed acquire_set leaked pins or reads");
  const auto failed = store.prefetch(std::vector<ExpertKey>{{1, 6}}, ExpertAdmission::stream);
  engine.fail(fixture.page({1, 6}));
  const auto status = store.wait_prefetch(failed);
  require(status.failed + status.completed == 1, "prefetch failure accounting differs");
  store.drop_prefetch(failed);
  engine.heal(fixture.page({0, 6}));
  require(fixture.acquire_release(keys) >= 1, "store did not recover after a failure");
  require(store.counters().read_failures >= 1, "read failure was not counted");
}

void test_shutdown_wakes_waiters() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  fixture.memory().hold(fixture.page({1, 1}));
  std::atomic<int> outcome{0};
  std::thread waiter([&] {
    try {
      const std::vector<ExpertKey> keys{{1, 1}};
      static_cast<void>(store.acquire(keys, ExpertAdmission::cache, true));
      outcome = 1;
    } catch (const mirage::RuntimeError& error) {
      outcome = error.code() == RuntimeErrorCode::shutting_down ? 2 : 3;
    }
  });
  std::this_thread::sleep_for(50ms);
  store.shutdown();
  waiter.join();
  require(outcome.load() == 2, "shutdown did not wake a waiting acquire_set");
  require_error([&] { static_cast<void>(store.prefetch(std::vector<ExpertKey>{{0, 0}}, ExpertAdmission::cache)); },
                RuntimeErrorCode::shutting_down, "prefetch after shutdown was accepted");
  fixture.memory().release(fixture.page({1, 1}));  // the destructor drains it
}

void test_demand_and_prefetch_capacity_are_bounded() {
  Fixture fixture({2, 8, 4, 8, 1, EngineKind::memory, {}});
  auto& store = fixture.store();
  const auto context = store.acquire(std::vector<ExpertKey>{{0, 0}}, ExpertAdmission::cache, true);
  require_error([&] { static_cast<void>(store.acquire(std::vector<ExpertKey>{{0, 1}}, ExpertAdmission::cache, true)); },
                RuntimeErrorCode::resource_exhausted, "demand slots were not bounded");
  store.release(context);
  require_error([&] { static_cast<void>(store.acquire(layer_keys(0, 8), ExpertAdmission::cache, true)); },
                RuntimeErrorCode::resource_exhausted, "Demand Set larger than the cache was admitted");
  std::vector<d::ExpertStore::PrefetchId> handles;
  for (std::size_t index = 0; index < d::ExpertStore::prefetch_handles; ++index) {
    handles.push_back(store.prefetch(std::vector<ExpertKey>{{0, 0}}, ExpertAdmission::cache));
  }
  require_error([&] { static_cast<void>(store.prefetch(std::vector<ExpertKey>{{0, 0}}, ExpertAdmission::cache)); },
                RuntimeErrorCode::resource_exhausted, "prefetch handles were not bounded");
  for (const auto handle : handles) store.drop_prefetch(handle);
}

// The Loader ledger and the Python Rule H term share one formula; both tests
// pin the DeepSeek-V4.1 owner-pool value (tests/test_cache_sizing.py).
void test_ledger_matches_python_reference() {
  const d::ActivationSettings settings{4862, 2, 5054, 4862, d::IoMode::io_uring_direct, true,
                                       d::BufferRegistration::disabled,
                                       d::FaultIntegrity::retained_fd, 192};
  require(d::StoreLedger::bytes(settings, 7680) == 9'798'000,
          "StoreLedger drifted from src/mirage/cache_sizing.py");
}

// Real engines, one workload: every request path, then zero allocations
// while the same workload repeats (Memory Rule H2). Keys are built once.
struct Workload {
  std::vector<ExpertKey> decode_a{{0, 1}, {1, 2}, {2, 3}};
  std::vector<ExpertKey> decode_b{{3, 4}, {0, 1}, {1, 5}};
  std::vector<ExpertKey> predicted{{2, 6}, {3, 0}};
  std::vector<ExpertKey> speculated{{1, 7}, {2, 7}};  // lookahead guesses for layers 1, 2
  std::vector<ExpertKey> decode_c{{1, 7}};
  std::vector<std::vector<ExpertKey>> layers{layer_keys(0, 8), layer_keys(1, 8),
                                             layer_keys(2, 8), layer_keys(3, 8)};
  // Speculative verify: row 0's keys required, the other rows' resident-only.
  std::vector<ExpertKey> verify{{2, 3}, {2, 6}, {2, 0}, {2, 5}, {2, 3}};
  mutable std::vector<ExpertKey> pending = std::vector<ExpertKey>(8);  // the driver's span
};

void run_real_engine_workload(Fixture& fixture, const Workload& work) {
  auto& store = fixture.store();
  fixture.acquire_release(work.decode_a);
  fixture.acquire_release(work.decode_b);
  static_cast<void>(store.speculate(work.speculated, 2));
  fixture.acquire_release(work.decode_c);
  for (std::uint32_t layer = 0; layer < 4; ++layer) {
    const auto& keys = work.layers[layer];
    const auto id = store.prefetch(keys, ExpertAdmission::stream);
    if (layer < 2) {
      for (const auto key : keys) fixture.check_block(store.acquire_stream(key));
    } else {  // v8h: a try pass, then completion order
      if (layer == 2) static_cast<void>(store.speculate(work.layers[3], 3, true));
      std::size_t count = 0;
      mirage::LeasedExpert lease{};
      for (const auto key : keys) {
        if (store.try_acquire_stream(key, lease)) {
          fixture.check_block(lease);
        } else {
          work.pending[count++] = key;
        }
      }
      while (count != 0) {
        const auto index =
            store.acquire_stream_any(std::span<const ExpertKey>(work.pending.data(), count), lease);
        fixture.check_block(lease);
        work.pending[index] = work.pending[--count];
      }
    }
    store.release_stream_layer(layer);
    static_cast<void>(store.wait_prefetch(id));
    store.drop_prefetch(id);
  }
  const auto id = store.prefetch(work.predicted, ExpertAdmission::cache);
  static_cast<void>(store.wait_prefetch(id));
  store.drop_prefetch(id);
  fixture.acquire_release(work.predicted);
  const auto verify = store.acquire(work.verify, ExpertAdmission::cache, true, 2);
  for (std::size_t index = 0; index < work.verify.size(); ++index) {
    const auto& entry = store.demand(verify).entries[index];
    if (index < 2 || entry.device_block != nullptr) fixture.check_block(entry);
  }
  store.release(verify);
  const auto resident = store.acquire_resident(work.verify);
  require(resident != d::no_index, "acquire_resident did not run");
  for (std::size_t index = 0; index < work.verify.size(); ++index) {
    const auto& entry = store.demand(resident).entries[index];
    if (entry.device_block != nullptr) fixture.check_block(entry);
  }
  store.release(resident);
}

// ------------------------------------------------------------- statistics --

// Waits (bounded) until `page` is ready.
void wait_ready(d::ExpertStore& store, const std::size_t page) {
  for (int attempt = 0; attempt < 2000; ++attempt) {
    if (store.page(page).state == mirage::PageState::ready) return;
    std::this_thread::sleep_for(1ms);
  }
  throw std::runtime_error("page did not become ready");
}

void test_statistics_count_decode_paths() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  const auto start = store.counters().stats;
  // Three cold Blocks (one key twice): 3 lookups, 3 reads.
  require(fixture.acquire_release({{0, 1}, {0, 2}, {0, 3}, {0, 1}}) == 3, "cold set reads differ");
  // Two LRU hits and one miss.
  require(fixture.acquire_release({{0, 1}, {0, 2}, {0, 4}}) == 1, "warm set reads differ");
  // A Block streamed into the ring is a decode ring hit (promoted, no read;
  // the full LRU evicts its tail).
  const auto streamed = store.prefetch(std::vector<ExpertKey>{{1, 5}}, ExpertAdmission::stream);
  static_cast<void>(store.wait_prefetch(streamed));
  store.drop_prefetch(streamed);
  require(fixture.acquire_release({{1, 5}}) == 0, "ring hit read again");
  // A decode of a Block another caller is still reading waits for that read.
  engine.hold(fixture.page({1, 6}));
  const auto loading = store.prefetch(std::vector<ExpertKey>{{1, 6}}, ExpertAdmission::stream);
  std::thread waiter([&] { static_cast<void>(fixture.acquire_release({{1, 6}})); });
  for (int attempt = 0; attempt < 2000 && store.counters().stats.decode_inflight == 0; ++attempt) {
    std::this_thread::sleep_for(1ms);
  }
  engine.release(fixture.page({1, 6}));
  waiter.join();
  static_cast<void>(store.wait_prefetch(loading));
  store.drop_prefetch(loading);
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.decode_sets == 4 && stats.decode_lookups == 3 + 3 + 1 + 1, "decode lookups differ");
  require(stats.decode_hits == 2 && stats.decode_ring_hits == 1 && stats.decode_inflight == 1,
          "decode hit classes differ");
  require(stats.decode_misses == 4 && stats.decode_miss_bytes == 4 * block_bytes,
          "decode misses differ");
  require(stats.decode_waits == 3 && stats.decode_stall_ns > 0, "decode stalls differ");
  require(stats.prefill_lookups == 0 && stats.prefill_prefetched == 2 && stats.prefill_reads == 2 &&
              stats.prefill_bytes == 2 * block_bytes && stats.prefill_used == 2,
          "stream prefetch reads differ");
  require(stats.io_reads == 6 && stats.io_bytes == 6 * block_bytes && stats.io_failures == 0 &&
              stats.io_busy_ns > 0 && stats.io_bulk_busy_ns > 0 &&
              stats.io_busy_ns >= stats.io_bulk_busy_ns,
          "I/O totals differ");
  require(stats.churn_promotions >= 1 && stats.churn_evictions >= 1, "churn differs");
}

void test_statistics_count_prefill_paths() {
  Fixture fixture({3, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  fixture.acquire_release({{1, 0}});  // cached before the prefill
  const auto start = store.counters().stats;
  engine.hold(fixture.page({1, 5}));
  // (1,7) is prefetched but never acquired: streamed for nothing.
  const std::vector<ExpertKey> keys{{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 7}};
  const auto id = store.prefetch(keys, ExpertAdmission::stream);
  for (std::uint32_t expert = 1; expert <= 4; ++expert) wait_ready(store, fixture.page({1, expert}));
  for (std::uint32_t expert = 1; expert <= 4; ++expert) {
    static_cast<void>(store.acquire_stream({1, expert}));  // prefetched in time
  }
  static_cast<void>(store.acquire_stream({1, 0}));  // LRU hit
  static_cast<void>(store.acquire_stream({1, 6}));  // not prefetched: read on demand
  std::thread late([&] { static_cast<void>(store.acquire_stream({1, 5})); });  // still loading
  for (int attempt = 0; attempt < 2000 && store.counters().stats.prefill_inflight == 0; ++attempt) {
    std::this_thread::sleep_for(1ms);
  }
  engine.release(fixture.page({1, 5}));
  late.join();
  store.release_stream_layer(1);
  static_cast<void>(store.wait_prefetch(id));
  store.drop_prefetch(id);
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.prefill_lookups == 7 && stats.prefill_ready == 4 && stats.prefill_cache_hits == 1 &&
              stats.prefill_on_demand == 1 && stats.prefill_inflight == 1,
          "prefill classes differ");
  require(stats.prefill_prefetched == 6 && stats.prefill_reads == 7 &&
              stats.prefill_bytes == 7 * block_bytes && stats.prefill_used == 5,
          "prefill reads differ");
  require(stats.prefill_waits == 2 && stats.prefill_stall_ns > 0, "prefill stalls differ");
  require(stats.decode_sets == 0 && stats.decode_misses == 0 && stats.churn_evictions == 0,
          "prefill touched the decode path or the LRU");
  require(stats.io_bulk_busy_ns > 0, "streamed I/O time was not measured");
}

// Cold start: layer 0's prefetched set fills the ring (protected until its
// release), so layer 1's prefetch lands in FREE cache slots. Those acquires
// count as LRU hits, yet `used` counts each read once (ready + late alone
// undercounts use here: the 15K-prompt artifact).
void test_statistics_count_spilled_prefetch_use() {
  Fixture fixture({2, 8, 8, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  const auto start = store.counters().stats;
  const auto layer0 = layer_keys(0, 8);
  const std::vector<ExpertKey> layer1{{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}};
  const auto first = store.prefetch(layer0, ExpertAdmission::stream);
  for (const auto key : layer0) wait_ready(store, fixture.page(key));
  const auto second = store.prefetch(layer1, ExpertAdmission::stream);
  for (const auto key : layer1) wait_ready(store, fixture.page(key));
  for (const auto key : layer0) static_cast<void>(store.acquire_stream(key));
  store.release_stream_layer(0);
  for (std::uint32_t expert = 1; expert <= 4; ++expert) static_cast<void>(store.acquire_stream({1, expert}));
  store.release_stream_layer(1);
  for (const auto id : {first, second}) {
    static_cast<void>(store.wait_prefetch(id));
    store.drop_prefetch(id);
  }
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.prefill_prefetched == 13 && stats.prefill_reads == 13 && stats.prefill_used == 12,
          "spilled prefetch use differs");
  require(stats.prefill_lookups == 12 && stats.prefill_ready == 8 && stats.prefill_cache_hits == 4 &&
              stats.prefill_inflight == 0,
          "spilled prefetch classes differ");
  require(stats.churn_evictions == 0, "a stream prefetch evicted a cached Block");
}

// ----------------------------------------------------------- speculation --

// Speculative reads land in the ring behind demand; a decode use promotes the
// Block without I/O; resident and in-flight keys are skipped; the cap holds.
void test_speculation_is_used_and_skips_resident() {
  Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  const auto start = store.counters().stats;
  const std::vector<ExpertKey> candidates{{1, 3}, {1, 4}, {2, 5}};
  require(store.speculate(candidates, 2) == 2, "speculation ignored its cap");
  wait_ready(store, fixture.page({1, 3}));
  wait_ready(store, fixture.page({1, 4}));
  require(store.page(fixture.page({2, 5})).state == mirage::PageState::absent,
          "a candidate past the cap was read");
  require(fixture.acquire_release({{1, 3}}) == 0, "a speculated Block was read again");
  require(store.speculate(std::vector<ExpertKey>{{1, 3}, {1, 4}}, 4) == 0,
          "speculation re-read a resident Block");
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.spec_issued == 2 && stats.spec_used == 1 && stats.decode_ring_hits == 1 &&
              stats.decode_misses == 0 && stats.prefill_reads == 0 && stats.prefill_prefetched == 0,
          "speculation accounting differs");
}

// Queued (unsubmitted) speculative reads: one this layer demands moves ahead as
// demand; one for a layer that is not ahead is dropped without a read; one for
// the next two layers stays, until a new token begins.
void test_speculation_promotes_and_cancels_queued_reads() {
  Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  const auto start = store.counters().stats;
  store.set_stream_read_limit(0);  // keep speculative (bulk) reads queued
  require(store.speculate(std::vector<ExpertKey>{{2, 1}, {2, 2}, {3, 1}}, 3) == 3,
          "speculation did not queue its reads");
  require(fixture.acquire_release({{2, 1}}) == 0, "the demanded speculative read was read twice");
  auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.spec_promoted == 1 && stats.spec_cancelled == 1 && stats.spec_used == 1 &&
              store.page(fixture.page({2, 2})).state == mirage::PageState::absent &&
              store.page(fixture.page({3, 1})).state == mirage::PageState::loading,
          "layer 2 demand did not promote, cancel and keep the right reads");
  // Layer 0 of the next token: the layer-3 guess belongs to the previous token.
  require(fixture.acquire_release({{0, 1}}) == 1, "the next token's miss differs");
  stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.spec_cancelled == 2 && store.page(fixture.page({3, 1})).state == mirage::PageState::absent,
          "a previous token's speculation survived");
  store.set_stream_read_limit(std::numeric_limits<std::size_t>::max());
  require(stats.io_reads == 2, "cancelled speculation reached the device");
}

// A speculative Block recycled from the ring before any use counts as wasted.
void test_speculation_waste_is_counted() {
  Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  const auto start = store.counters().stats;
  require(store.speculate(std::vector<ExpertKey>{{0, 7}}, 1) == 1, "speculation did not start");
  wait_ready(store, fixture.page({0, 7}));
  // A prefill pass over layer 1 recycles every ring slot.
  for (int pass = 0; pass < 2; ++pass) {
    const auto keys = layer_keys(static_cast<std::uint32_t>(1 + pass), 8);
    const auto id = store.prefetch(keys, ExpertAdmission::stream);
    for (const auto key : keys) static_cast<void>(store.acquire_stream(key));
    store.release_stream_layer(static_cast<std::uint32_t>(1 + pass));
    static_cast<void>(store.wait_prefetch(id));
    store.drop_prefetch(id);
  }
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.spec_issued == 1 && stats.spec_used == 0 && stats.spec_wasted == 1,
          "a recycled unused speculative read was not counted as wasted");
}

// Chunked speculation: a Block read in 4 sequential parts (4 submissions, one
// counted read, its bytes intact); a decode that waits for it mid-read gets the
// remaining parts as demand; a queued part of a passed layer is dropped.
void test_speculation_chunks() {
  {
    Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    auto& engine = fixture.memory();
    store.set_speculation_chunks(4);
    const auto start = store.counters().stats;
    const auto submitted = engine.submitted();
    require(store.speculate(std::vector<ExpertKey>{{1, 3}}, 1) == 1, "chunked speculation did not start");
    wait_ready(store, fixture.page({1, 3}));
    require(engine.submitted() == submitted + 4, "a chunked read was not submitted in 4 parts");
    require(fixture.acquire_release({{1, 3}}) == 0, "the chunked Block was read again");
    const auto stats = mirage::counters_delta(store.counters().stats, start);
    require(stats.io_reads == 1 && stats.io_bytes == block_bytes && stats.spec_used == 1,
            "a chunked read was not counted once");
  }
  {
    // A decode waits for a speculative read whose first part is on the drive.
    Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    auto& engine = fixture.memory();
    store.set_speculation_chunks(4);
    const auto start = store.counters().stats;
    engine.hold(fixture.page({1, 4}));
    require(store.speculate(std::vector<ExpertKey>{{1, 4}}, 1) == 1, "speculation did not start");
    std::thread waiter([&] { static_cast<void>(fixture.acquire_release({{1, 4}})); });
    for (int attempt = 0; attempt < 2000 && store.counters().stats.decode_inflight == 0; ++attempt) {
      std::this_thread::sleep_for(1ms);
    }
    engine.release(fixture.page({1, 4}));
    waiter.join();  // acquire_release checks the Block's bytes
    const auto stats = mirage::counters_delta(store.counters().stats, start);
    require(stats.decode_inflight == 1 && stats.spec_used == 1 && stats.decode_misses == 0 && stats.io_reads == 1,
            "a decode on a chunked speculative read differs");
  }
  {
    // Decode passes the target layer while a part is on the drive: the read is
    // dropped when that part completes (no further parts are read).
    Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    auto& engine = fixture.memory();
    store.set_speculation_chunks(4);
    const auto start = store.counters().stats;
    engine.hold(fixture.page({1, 5}));
    require(store.speculate(std::vector<ExpertKey>{{1, 5}}, 1) == 1, "speculation did not start");
    for (int attempt = 0; attempt < 2000 && engine.submitted() == 0; ++attempt) {
      std::this_thread::sleep_for(1ms);
    }
    require(fixture.acquire_release({{3, 0}}) == 1, "the layer-3 miss differs");
    engine.release(fixture.page({1, 5}));
    for (int attempt = 0; attempt < 2000 &&
                          store.page(fixture.page({1, 5})).state != mirage::PageState::absent;
         ++attempt) {
      std::this_thread::sleep_for(1ms);
    }
    const auto stats = mirage::counters_delta(store.counters().stats, start);
    require(stats.spec_cancelled == 1 && stats.io_reads == 1 &&
                store.page(fixture.page({1, 5})).state == mirage::PageState::absent,
            "a queued part of a passed layer was not dropped: cancelled=" + std::to_string(stats.spec_cancelled) +
                " reads=" + std::to_string(stats.io_reads) + " state=" +
                std::to_string(static_cast<int>(store.page(fixture.page({1, 5})).state)));
  }
  bool rejected = false;
  try {
    Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
    fixture.store().set_speculation_chunks(17);
  } catch (const mirage::RuntimeError&) {
    rejected = true;
  }
  require(rejected, "17 chunks were accepted");
}

// Decayed LFU keeps a frequently used Block that LRU would evict.
void test_lfu_keeps_frequent_blocks() {
  for (const bool lfu : {false, true}) {
    Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    if (lfu) store.set_eviction(d::EvictionPolicy::lfu, 128.0);
    for (int use = 0; use < 3; ++use) static_cast<void>(fixture.acquire_release({{0, 1}}));
    for (std::uint32_t expert = 2; expert <= 4; ++expert) {
      static_cast<void>(fixture.acquire_release({{0, expert}}));
    }
    static_cast<void>(fixture.acquire_release({{0, 5}}));  // the cache (4 slots) must evict
    const bool frequent = store.page(fixture.page({0, 1})).state == mirage::PageState::ready;
    const bool oldest_once = store.page(fixture.page({0, 2})).state == mirage::PageState::ready;
    require(lfu ? (frequent && !oldest_once) : (!frequent && oldest_once),
            lfu ? "LFU evicted the frequent Block" : "LRU did not evict its tail");
  }
  bool rejected = false;
  try {
    Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
    fixture.store().set_eviction(d::EvictionPolicy::lfu, 0.5);
  } catch (const mirage::RuntimeError&) {
    rejected = true;
  }
  require(rejected, "a half-life below one token was accepted");
}

void test_statistics_limiter_pauses_and_throttle() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  store.set_stream_read_limit(0);
  const auto id = store.prefetch(layer_keys(1, 4), ExpertAdmission::stream);
  std::this_thread::sleep_for(30ms);
  const auto paused = store.counters().stats;
  require(paused.limiter_pauses == 1 && paused.limiter_paused_ns >= 20'000'000 &&
              paused.limiter_throttled_ns >= 20'000'000 && paused.prefill_reads == 0,
          "a paused limiter was not measured");
  store.set_stream_read_limit(std::numeric_limits<std::size_t>::max());
  static_cast<void>(store.wait_prefetch(id));
  store.drop_prefetch(id);
  store.set_stream_read_limit(0);
  store.set_stream_read_limit(0);  // still the same pause
  store.set_stream_read_limit(std::numeric_limits<std::size_t>::max());
  const auto resumed = store.counters().stats;
  require(resumed.limiter_pauses == 2 && resumed.prefill_reads == 4 &&
              resumed.limiter_throttled_ns >= paused.limiter_throttled_ns,
          "limiter counters differ after resuming");
  std::this_thread::sleep_for(10ms);
  const auto idle = store.counters().stats;
  require(idle.limiter_paused_ns == resumed.limiter_paused_ns &&
              idle.limiter_throttled_ns == resumed.limiter_throttled_ns &&
              idle.io_busy_ns == resumed.io_busy_ns,
          "closed intervals kept growing");
}

void test_counters_json_delta_and_words() {
  mirage::ExpertStoreCounters begin{};
  begin.decode_sets = 5;
  begin.prefill_bytes = 1ULL << 40;
  auto end = begin;
  end.decode_sets = 9;
  end.limiter_pauses = 2;
  end.churn_ring_steals = 7;
  const auto delta = mirage::counters_delta(end, begin);
  require(delta.decode_sets == 4 && delta.limiter_pauses == 2 && delta.prefill_bytes == 0 &&
              delta.churn_ring_steals == 7,
          "counters_delta differs");
  const auto words = mirage::counter_words(end);
  require(mirage::counter_words(mirage::counters_from_words(words)) == words,
          "counter words do not round-trip");
  const auto json = mirage::counters_json(end);
  require(json.starts_with("{\"decode\":{\"sets\":9,\"lookups\":0,") &&
              json.find("},\"prefill\":{\"lookups\":0,") != std::string::npos &&
              json.find("\"bytes\":1099511627776}") != std::string::npos &&
              json.find("\"limiter\":{\"pauses\":2,") != std::string::npos &&
              json.ends_with("\"ring_steals\":7},\"spec\":{\"issued\":0,\"used\":0,\"promoted\":0,\"cancelled\":0,\"wasted\":0},"
                            "\"prefill_spec\":{\"issued\":0,\"used\":0,\"promoted\":0,\"cancelled\":0,\"wasted\":0}}"),
          "counters_json differs: " + json);
  // Every field exactly once: one ':' per field and one per group.
  require(static_cast<std::size_t>(std::count(json.begin(), json.end(), ':')) ==
              mirage::expert_store_counter_fields.size() + 8,
          "counters_json fields differ");
}

// --------------------------------------------- resident-only and try/any --

bool cached(const Fixture& fixture, const std::size_t page) {
  for (const auto& entry : fixture.cache())
    if (entry.page == page) return true;
  return false;
}

// Speculative verify: a required prefix plus a resident-only tail in one set.
// Resident-only Blocks are pinned in place (cache or ring) without a touch or
// a promotion; loading, absent and unknown ones come back nullptr with no read
// and no wait; a key also in the required part is required.
void test_resident_only_tail() {
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  for (const std::uint32_t expert : {6U, 7U, 0U, 1U}) fixture.acquire_release({{0, expert}});
  // MRU: 1, 0, 7, 6 (full)
  const auto streamed = store.prefetch(std::vector<ExpertKey>{{0, 2}}, ExpertAdmission::stream);
  static_cast<void>(store.wait_prefetch(streamed));
  store.drop_prefetch(streamed);
  engine.hold(fixture.page({0, 3}));
  const auto before = engine.submitted();
  const auto loading = store.prefetch(std::vector<ExpertKey>{{0, 3}}, ExpertAdmission::stream);
  for (int attempt = 0; attempt < 2000 && engine.submitted() == before; ++attempt) {
    std::this_thread::sleep_for(1ms);
  }
  const auto submitted = engine.submitted();
  require(submitted == before + 1, "the held read was not submitted");
  const auto start = store.counters().stats;
  // required: (0,5) miss, (0,0) hit; resident-only: (0,1) cache, (0,2) ring,
  // (0,3) loading, (0,4) absent, (0,0) again, (9,9) not in the pool.
  const std::vector<ExpertKey> keys{{0, 5}, {0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 0}, {9, 9}};
  const auto context = store.acquire(keys, ExpertAdmission::cache, true, 2);
  const auto& demand = store.demand(context);
  for (const std::size_t present : {0, 1, 2, 3, 6}) {
    require(demand.entries[present].key == keys[present], "resident-only Lease order differs");
    fixture.check_block(demand.entries[present]);
  }
  for (const std::size_t absent : {4, 5, 7}) {
    require(demand.entries[absent].key == keys[absent] && demand.entries[absent].device_block == nullptr &&
                demand.entries[absent].generation == 0,
            "an absent resident-only key has a block");
  }
  require(engine.submitted() == submitted + 1 && demand.read_count == 1,
          "a resident-only key was read");
  require(store.page(fixture.page({0, 4})).state == mirage::PageState::absent,
          "an absent resident-only key changed state");
  require(!cached(fixture, fixture.page({0, 2})), "a resident-only ring hit was promoted");
  // LRU: the required hit (0,0) and miss (0,5) were touched, (0,1) was not.
  const auto order = pages_of(fixture.cache());
  require(order == std::vector<std::size_t>{fixture.page({0, 5}), fixture.page({0, 0}),
                                            fixture.page({0, 1}), fixture.page({0, 7})},
          "resident-only keys changed the LRU order or pinned Blocks were evicted");
  store.release(context);
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.decode_sets == 1 && stats.decode_lookups == 2 && stats.decode_hits == 1 &&
              stats.decode_misses == 1 && stats.decode_ring_hits == 0 && stats.decode_inflight == 0,
          "required keys were not counted as decode");
  require(stats.decode_resident_only_lookups == 5 && stats.decode_resident_only_absent == 3,
          "resident-only counters differ");
  engine.release(fixture.page({0, 3}));
  static_cast<void>(store.wait_prefetch(loading));
  store.drop_prefetch(loading);
  require(store.idle(), "the resident-only set left state behind");
}

// Required resources take precedence over optional cache residents. Every
// optional block returned still owns a real pin and correct bytes.
void test_required_reservations_precede_optional_pins() {
  for (const std::size_t cache : {2U, 3U}) {
    Fixture fixture({2, 8, cache, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    for (std::uint32_t expert = 0; expert < cache; ++expert)
      fixture.acquire_release({{0, expert}});
    const std::vector<ExpertKey> keys{{0, 3}, {0, 0}, {0, 1}, {0, 3}};
    const auto context = store.acquire(keys, ExpertAdmission::cache, true, 1);
    const auto& demand = store.demand(context);
    fixture.check_block(demand.entries[0]);
    fixture.check_block(demand.entries[3]);  // required + optional duplicate
    require(demand.entries[0].device_block == demand.entries[3].device_block,
            "required/optional overlap did not share a pin");
    require(demand.entries[1].device_block == nullptr, "optional LRU blocked required eviction");
    for (const auto& entry : std::span(demand.entries.data(), keys.size()))
      if (entry.device_block != nullptr) fixture.check_block(entry);
    store.release(context);
    require(store.idle(), "optional overlap leaked a reservation");
  }
}

// acquire_resident never throws and never reads: absent and unknown keys come
// back nullptr; no free Demand slot, no keys or a shutdown give no_index.
void test_acquire_resident_never_throws() {
  Fixture fixture({2, 8, 4, 8, 1, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  fixture.acquire_release({{1, 1}});
  fixture.acquire_release({{1, 2}});
  const auto order = pages_of(fixture.cache());
  const auto submitted = engine.submitted();
  const auto start = store.counters().stats;
  const std::vector<ExpertKey> keys{{1, 1}, {1, 3}, {7, 7}, {1, 2}};
  const auto context = store.acquire_resident(keys);
  require(context != d::no_index, "acquire_resident did not run");
  const auto& demand = store.demand(context);
  fixture.check_block(demand.entries[0]);
  fixture.check_block(demand.entries[3]);
  require(demand.entries[1].device_block == nullptr && demand.entries[2].device_block == nullptr,
          "acquire_resident leased a missing key");
  // The only Demand slot is taken: a second call reports instead of throwing.
  require(store.acquire_resident(keys) == d::no_index, "a full Demand pool did not give no_index");
  store.release(context);
  require(store.acquire_resident({}) == d::no_index, "an empty set did not give no_index");
  require(engine.submitted() == submitted && pages_of(fixture.cache()) == order,
          "acquire_resident read or changed the LRU");
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.decode_sets == 0 && stats.decode_lookups == 0 && stats.decode_resident_only_lookups == 4 &&
              stats.decode_resident_only_absent == 2,
          "acquire_resident counters differ");
  store.shutdown();
  require(store.acquire_resident(keys) == d::no_index, "acquire_resident ran after shutdown");
}

// The v8h driver loop: a try pass takes what is resident or landed, then
// acquire_stream_any returns the rest in completion order (lowest ready index
// first) and issues the on-demand read of a key no prefetch covered. Each key
// counts once per layer pass; "late" means a blocking call waited for it.
void test_try_and_any_stream() {
  Fixture fixture({3, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  auto& engine = fixture.memory();
  for (const ExpertKey key : {ExpertKey{0, 1}, ExpertKey{0, 2}, ExpertKey{0, 3}, ExpertKey{1, 0}}) {
    fixture.acquire_release({key});  // a full cache: streamed Blocks go to the ring
  }
  const auto start = store.counters().stats;
  engine.hold(fixture.page({1, 3}));
  const std::vector<ExpertKey> prefetched{{1, 1}, {1, 2}, {1, 3}};
  const auto id = store.prefetch(prefetched, ExpertAdmission::stream);
  wait_ready(store, fixture.page({1, 1}));
  wait_ready(store, fixture.page({1, 2}));
  mirage::LeasedExpert lease{};
  require(store.try_acquire_stream({1, 0}, lease), "a cached Block was not taken");
  fixture.check_block(lease);
  require(store.try_acquire_stream({1, 1}, lease), "a landed ring Block was not taken");
  fixture.check_block(lease);
  require(store.try_acquire_stream({1, 1}, lease), "a second try of a pinned Block failed");
  const auto pins = store.counters().stream_pins;
  require(!store.try_acquire_stream({1, 3}, lease), "a loading Block was taken");
  require(!store.try_acquire_stream({1, 4}, lease), "an absent Block was taken");
  require(store.counters().stream_pins == pins && store.page(fixture.page({1, 4})).state ==
                                                      mirage::PageState::absent,
          "a failed try pinned or read");
  // Already-ready keys: the lowest index wins.
  std::vector<ExpertKey> pending{{1, 3}, {1, 4}, {1, 2}, {1, 1}};
  require(store.acquire_stream_any(pending, lease) == 2, "the lowest ready index did not win");
  fixture.check_block(lease);
  require(store.page(fixture.page({1, 4})).state != mirage::PageState::absent,
          "the scan did not start the on-demand read");
  pending = {{1, 3}, {1, 4}};
  const auto first = store.acquire_stream_any(pending, lease);
  require(first == 1 && lease.key == ExpertKey{1, 4}, "the on-demand key did not arrive first");
  fixture.check_block(lease);
  pending = {{1, 3}};
  std::thread releaser([&] {
    std::this_thread::sleep_for(50ms);
    engine.release(fixture.page({1, 3}));
  });
  require(store.acquire_stream_any(pending, lease) == 0, "the late key was not returned");
  releaser.join();
  fixture.check_block(lease);
  store.release_stream_layer(1);
  static_cast<void>(store.wait_prefetch(id));
  store.drop_prefetch(id);
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.prefill_lookups == 5 && stats.prefill_cache_hits == 1 && stats.prefill_ready == 2 &&
              stats.prefill_on_demand == 1 && stats.prefill_inflight == 1,
          "try/any prefill classes differ");
  require(stats.prefill_waits >= 1 && stats.prefill_stall_ns >= 40'000'000, "try/any stall differs");
  require(store.idle(), "try/any left state behind");
  // A new layer pass counts again; a failed read is reported.
  engine.fail(fixture.page({2, 2}));
  const std::vector<ExpertKey> failing{{2, 2}};
  require_error([&] { static_cast<void>(store.acquire_stream_any(failing, lease)); },
                RuntimeErrorCode::io_failure, "a failed read was not reported");
  store.release_stream_layer(2);
  engine.heal(fixture.page({2, 2}));
  require(store.acquire_stream_any(failing, lease) == 0, "a healed key was not read");
  fixture.check_block(lease);
  store.release_stream_layer(2);
  require(mirage::counters_delta(store.counters().stats, start).prefill_lookups == 6,
          "a new layer pass did not count again");
  require_error([&] { static_cast<void>(store.acquire_stream_any({}, lease)); },
                RuntimeErrorCode::unavailable_expert, "an empty pending set was accepted");
}

// Prefill speculation (v8h step 2): layer L+1's guesses issued during layer L.
// A chunked guess survives its part boundaries while the stream calls are on
// layer L (even after a decode left its layer behind); prefetch(L+1) makes a
// queued guess demand; entering L+1 drops the queued guesses it did not name
// and keeps those for L+2; a landed guess is ready for try_acquire_stream.
// Counted under prefill_spec, never under the decode lookahead's spec.
void test_prefill_speculation() {
  Fixture fixture({4, 8, 4, 8, 2, EngineKind::memory, {}});
  auto& store = fixture.store();
  // The last decode step ended on layer 3; the cache is full (guesses go to the ring).
  for (std::uint32_t expert = 0; expert < 4; ++expert) fixture.acquire_release({{3, expert}});
  store.set_speculation_chunks(4);
  const auto start = store.counters().stats;
  mirage::LeasedExpert lease{};
  // Layer 1.
  const std::vector<ExpertKey> layer1{{1, 0}};
  const auto first = store.prefetch(layer1, ExpertAdmission::stream);
  require(store.acquire_stream_any(layer1, lease) == 0, "layer 1's Block was not acquired");
  require(store.speculate(std::vector<ExpertKey>{{2, 4}}, 1, true) == 1, "a prefill guess did not start");
  wait_ready(store, fixture.page({2, 4}));  // all 4 parts: not dropped against decode's layer 3
  store.set_stream_read_limit(0);  // keep the next guesses queued
  require(store.speculate(std::vector<ExpertKey>{{2, 1}, {2, 2}, {3, 5}}, 3, true) == 3,
          "prefill guesses were not queued");
  store.release_stream_layer(1);
  // Layer 2: its touched set names (2,1) (queued guess) and (2,4) (landed guess).
  const std::vector<ExpertKey> layer2{{2, 1}, {2, 3}, {2, 4}};
  const auto second = store.prefetch(layer2, ExpertAdmission::stream);
  require(store.try_acquire_stream({2, 4}, lease), "a landed guess was not ready");
  fixture.check_block(lease);
  require(store.page(fixture.page({2, 2})).state == mirage::PageState::absent,
          "an unnamed guess for the current layer was not dropped");
  require(store.page(fixture.page({3, 5})).state == mirage::PageState::loading,
          "a guess for the next layer was dropped");
  store.set_stream_read_limit(std::numeric_limits<std::size_t>::max());
  std::vector<ExpertKey> pending{{2, 1}, {2, 3}};
  for (std::size_t count = pending.size(); count != 0;) {
    const auto index = store.acquire_stream_any(std::span<const ExpertKey>(pending.data(), count), lease);
    fixture.check_block(lease);
    pending[index] = pending[--count];
  }
  store.release_stream_layer(2);
  for (const auto id : {first, second}) {
    static_cast<void>(store.wait_prefetch(id));
    store.drop_prefetch(id);
  }
  const auto stats = mirage::counters_delta(store.counters().stats, start);
  require(stats.prefill_spec_issued == 4 && stats.prefill_spec_used == 2 && stats.prefill_spec_promoted == 1 &&
              stats.prefill_spec_cancelled == 1,
          "prefill speculation counters differ");
  require(stats.spec_issued == 0 && stats.spec_used == 0 && stats.spec_promoted == 0 && stats.spec_cancelled == 0,
          "prefill speculation was counted as decode speculation");
  require(stats.prefill_on_demand == 0, "a guessed key was read again on demand");
  // A full ring: layer 1's 8 pinned Blocks leave no slot, so a guess is not started.
  const auto all = layer_keys(1, 8);
  const auto third = store.prefetch(all, ExpertAdmission::stream);
  for (const auto key : all) static_cast<void>(store.acquire_stream(key));
  require(store.speculate(std::vector<ExpertKey>{{2, 6}}, 1, true) == 0, "a guess started without a slot");
  store.release_stream_layer(1);
  static_cast<void>(store.wait_prefetch(third));
  store.drop_prefetch(third);
}

// MIRAGE_V41_PREFILL_LFU: a prefill hit on a cache-resident Block scores like
// a decode access (decayed LFU only), so it outlives a Block decode used once
// later; 0 keeps today's decode-only order; a ring hit is not scored; LRU
// ignores it; values outside [0, 64] are rejected.
void test_prefill_lfu() {
  const auto evicted_after_prefill_hit = [](const double score, const bool lfu, const bool ring_hit) {
    Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
    auto& store = fixture.store();
    if (lfu) store.set_eviction(d::EvictionPolicy::lfu, 128.0);
    store.set_prefill_lfu(score);
    // One decode token each, oldest first: (0,0) has the lowest score / is LRU.
    for (std::uint32_t expert = 0; expert < 4; ++expert) fixture.acquire_release({{0, expert}});
    mirage::LeasedExpert lease{};
    if (ring_hit) {  // a prefetched ring Block of (1,5): never in the cache, not scored
      const auto id = store.prefetch(std::vector<ExpertKey>{{1, 5}}, ExpertAdmission::stream);
      static_cast<void>(store.wait_prefetch(id));
      store.drop_prefetch(id);
      require(store.try_acquire_stream({1, 5}, lease), "the ring Block was not taken");
      store.release_stream_layer(1);
    }
    // Prefill pass over layer 0 hits (0,0) (twice: scored once per pass).
    require(store.try_acquire_stream({0, 0}, lease), "the cached Block was not a prefill hit");
    require(store.try_acquire_stream({0, 0}, lease), "a repeated prefill hit failed");
    store.release_stream_layer(0);
    fixture.acquire_release({{0, 4}});  // a decode miss into the full cache evicts one Block
    for (std::uint32_t expert = 0; expert < 4; ++expert) {
      if (store.page(fixture.page({0, expert})).state == mirage::PageState::absent) return expert;
    }
    throw std::runtime_error("no Block was evicted");
  };
  require(evicted_after_prefill_hit(0.0, true, false) == 0, "PREFILL_LFU=0 changed the decode-only LFU");
  require(evicted_after_prefill_hit(1.0, true, false) == 1, "a prefill hit did not keep its Block");
  require(evicted_after_prefill_hit(1.0, true, true) == 1, "a ring hit changed the cache order");
  // LRU: try_acquire_stream never touches the cache order either way.
  require(evicted_after_prefill_hit(1.0, false, false) == 0, "PREFILL_LFU changed the LRU");
  Fixture fixture({2, 8, 4, 8, 2, EngineKind::memory, {}});
  require_error([&] { fixture.store().set_prefill_lfu(-1.0); }, RuntimeErrorCode::invalid_manifest,
                "a negative prefill LFU score was accepted");
  require_error([&] { fixture.store().set_prefill_lfu(65.0); }, RuntimeErrorCode::invalid_manifest,
                "a prefill LFU score above 64 was accepted");
  require_error([&] { fixture.store().set_prefill_lfu(std::nan("")); }, RuntimeErrorCode::invalid_manifest,
                "a NaN prefill LFU score was accepted");
}

void test_real_engine(const EngineKind kind, const std::string& name, const bool lfu = false,
                      const std::size_t chunks = 1) {
  Options options{4, 8, 6, 8, 2, kind, {5, 6, 7}};
  Fixture fixture(options);
  const Workload work;
  auto& store = fixture.store();
  if (lfu) {
    store.set_eviction(d::EvictionPolicy::lfu, 128.0);
    store.set_prefill_lfu(1.0);  // prefill hits scored on the counted path
  }
  store.set_speculation_chunks(chunks);
  store.wait_prewarm();
  run_real_engine_workload(fixture, work);
  allocations = 0;
  count_allocations = true;
  for (int round = 0; round < 20; ++round) run_real_engine_workload(fixture, work);
  count_allocations = false;
  require(allocations.load() == 0,
          std::string(name) + " store allocated " + std::to_string(allocations.load()) +
              " times after activation");
  const auto counters = store.counters();
  require(store.idle() && counters.read_failures == 0 && counters.reads_completed > 100,
          std::string(name) + " workload left state or failed reads");
  std::cout << "  " << name << ": reads=" << counters.reads_completed
            << " cache_hits=" << counters.cache_hits << " ring_hits=" << counters.ring_hits
            << " stall_ms=" << static_cast<double>(counters.stall_ns) / 1e6
            << " allocations_after_activation=0\n";
}

bool io_uring_available() {
  try {
    Fixture fixture({1, 8, 8, 0, 1, EngineKind::io_uring, {}});
    return true;
  } catch (const mirage::RuntimeError& error) {
    std::cout << "  io_uring unavailable here: " << error.what() << '\n';
    return false;
  }
}

template <typename Test>
void run(const char* name, Test test) {
  std::cout << "  " << name << '\n' << std::flush;
  test();
}

}  // namespace

int main(int argc, char** argv) {
  const bool require_io_uring = argc == 2 && std::string_view(argv[1]) == "--require-io-uring";
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--repeat-reservations") {
      for (int iteration = 0; iteration < 100; ++iteration) {
        test_complete_demand_reservations();
        test_complete_demand_reservations(true);
      }
      std::cout << "complete demand reservations: 100/100, correct bytes, zero pins, zero allocations\n";
      return EXIT_SUCCESS;
    }
    run("test_lru_hits_misses_and_eviction_order", test_lru_hits_misses_and_eviction_order);
    run("test_unknown_key_fails_before_any_read", test_unknown_key_fails_before_any_read);
    run("test_scan_through_ring_leaves_cache_untouched", test_scan_through_ring_leaves_cache_untouched);
    run("test_ring_hit_promotes_for_decode_without_io", test_ring_hit_promotes_for_decode_without_io);
    run("test_cache_prefetch_promotes_ring_and_touches_cache_without_io", test_cache_prefetch_promotes_ring_and_touches_cache_without_io);
    run("test_cold_start_streams_into_free_cache_slots_without_eviction", test_cold_start_streams_into_free_cache_slots_without_eviction);
    run("test_prefetch_accounting_and_non_blocking", test_prefetch_accounting_and_non_blocking);
    run("test_acquire_waits_only_for_its_own_keys", test_acquire_waits_only_for_its_own_keys);
    run("test_complete_demand_reservations", [] { test_complete_demand_reservations(); });
    run("test_complete_stream_reservations", [] { test_complete_demand_reservations(true); });
    run("test_shared_reservations_and_failed_owner", test_shared_reservations_and_failed_owner);
    run("test_required_key_upgrades_queued_prefetch_placement", test_required_key_upgrades_queued_prefetch_placement);
    run("test_rollback_preserves_queued_prefetch_owner", test_rollback_preserves_queued_prefetch_owner);
    run("test_blocked_reservation_allows_independent_progress", [] { test_blocked_reservation_allows_independent_progress(); });
    run("test_stream_layer_release_wakes_reservation", [] { test_blocked_reservation_allows_independent_progress(true); });
    run("test_shutdown_wakes_reservation_and_io_waiters", test_shutdown_wakes_reservation_and_io_waiters);
    run("test_layer_streaming_pins_and_release", test_layer_streaming_pins_and_release);
    run("test_ring_backpressure_queues_prefetch_until_release", test_ring_backpressure_queues_prefetch_until_release);
    run("test_ring_exhausted_by_pins_fails_fast", test_ring_exhausted_by_pins_fails_fast);
    run("test_ring_must_hold_one_layer", test_ring_must_hold_one_layer);
    run("test_demand_steals_unclaimed_prefetch", test_demand_steals_unclaimed_prefetch);
    run("test_prewarm_is_async_in_profile_order_and_never_evicts", test_prewarm_is_async_in_profile_order_and_never_evicts);
    run("test_cache_miss_waits_for_loading_slots", test_cache_miss_waits_for_loading_slots);
    run("test_stream_read_limit_pauses_bulk_reads_only", test_stream_read_limit_pauses_bulk_reads_only);
    run("test_read_failure_rolls_back_and_recovers", test_read_failure_rolls_back_and_recovers);
    run("test_shutdown_wakes_waiters", test_shutdown_wakes_waiters);
    run("test_demand_and_prefetch_capacity_are_bounded", test_demand_and_prefetch_capacity_are_bounded);
    run("test_ledger_matches_python_reference", test_ledger_matches_python_reference);
    run("test_statistics_count_decode_paths", test_statistics_count_decode_paths);
    run("test_statistics_count_prefill_paths", test_statistics_count_prefill_paths);
    run("test_statistics_count_spilled_prefetch_use", test_statistics_count_spilled_prefetch_use);
    run("test_speculation_is_used_and_skips_resident", test_speculation_is_used_and_skips_resident);
    run("test_speculation_promotes_and_cancels_queued_reads",
        test_speculation_promotes_and_cancels_queued_reads);
    run("test_speculation_waste_is_counted", test_speculation_waste_is_counted);
    run("test_speculation_chunks", test_speculation_chunks);
    run("test_lfu_keeps_frequent_blocks", test_lfu_keeps_frequent_blocks);
    run("test_statistics_limiter_pauses_and_throttle", test_statistics_limiter_pauses_and_throttle);
    run("test_counters_json_delta_and_words", test_counters_json_delta_and_words);
    run("test_resident_only_tail", test_resident_only_tail);
    run("test_required_reservations_precede_optional_pins",
        test_required_reservations_precede_optional_pins);
    run("test_acquire_resident_never_throws", test_acquire_resident_never_throws);
    run("test_try_and_any_stream", test_try_and_any_stream);
    run("test_prefill_speculation", test_prefill_speculation);
    run("test_prefill_lfu", test_prefill_lfu);
    test_real_engine(EngineKind::pread, "direct-pread");
    test_real_engine(EngineKind::pread, "direct-pread, decayed LFU", true);
    test_real_engine(EngineKind::pread, "direct-pread, LFU, 4-part speculation", true, 4);
    if (io_uring_available()) {
      test_real_engine(EngineKind::io_uring, "io-uring-direct");
      test_real_engine(EngineKind::io_uring, "io-uring-direct, decayed LFU", true);
      test_real_engine(EngineKind::io_uring, "io-uring-direct, LFU, 4-part speculation", true, 4);
    } else if (require_io_uring) {
      throw std::runtime_error("io_uring was required");
    }
    std::cout << "mirage_expert_store_test: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_expert_store_test: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

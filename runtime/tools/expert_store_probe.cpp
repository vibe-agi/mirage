// CPU-only acceptance of the Expert store v2 on a real Execution Package: the
// production catalog admission (with the owner filter), prewarm profile,
// store and I/O engines, on a plain host Arena. No CUDA context is created.
//
//   mirage_expert_store_probe scan   OPTIONS   owner filter, prewarm, full streamed scan
//   mirage_expert_store_probe decode OPTIONS   acquire_set miss batches (--batches 1,2,6,32)
//
// OPTIONS: --package DIR (repeatable; DIR holds index.json and experts.pack)
//          --model-id ID --revision REV --layout SHA --target-sm SM
//          --expert-id-range B:E --cache N --ring N --mode io-uring-direct|direct-pread
//          [--rounds N] [--batches LIST] [--seed N] [--verify N]
//          scan: --profile PATH (a mirage-expert-profile-v1 file, e.g. the
//          routing-profile tools' output) or --profile-out PATH (writes a
//          seeded synthetic permutation of the owned keys first)
// Prints one JSON object; exit 1 on any failed check.

#include "expert_store.hpp"
#include "io_engine.hpp"
#include "package_catalog.hpp"
#include "sha256.hpp"

#include <nlohmann/json.hpp>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace d = mirage::detail;
using Clock = std::chrono::steady_clock;
using mirage::ExpertAdmission;
using mirage::ExpertKey;

struct Options {
  std::string command;
  std::vector<std::string> packages;
  std::string model_id, revision, layout, target_sm;
  std::uint64_t id_begin{0}, id_end{std::uint64_t{1} << 32U};
  std::size_t cache{0}, ring{0}, rounds{40}, verify{16};
  std::string mode{"io-uring-direct"};
  std::vector<std::size_t> batches{1, 2, 6, 32};
  std::string profile;
  std::string profile_out;
  std::uint64_t seed{1};
};

void require(const bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::vector<std::size_t> parse_list(const std::string& text) {
  std::vector<std::size_t> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) values.push_back(std::stoull(item));
  return values;
}

Options parse(int argc, char** argv) {
  Options options;
  require(argc >= 2, "usage: mirage_expert_store_probe scan|decode OPTIONS");
  options.command = argv[1];
  for (int index = 2; index < argc; ++index) {
    const std::string flag = argv[index];
    require(index + 1 < argc, "missing value for " + flag);
    const std::string value = argv[++index];
    if (flag == "--package") options.packages.push_back(value);
    else if (flag == "--model-id") options.model_id = value;
    else if (flag == "--revision") options.revision = value;
    else if (flag == "--layout") options.layout = value;
    else if (flag == "--target-sm") options.target_sm = value;
    else if (flag == "--expert-id-range") {
      const auto colon = value.find(':');
      require(colon != std::string::npos, "--expert-id-range is B:E");
      options.id_begin = std::stoull(value.substr(0, colon));
      options.id_end = std::stoull(value.substr(colon + 1));
    } else if (flag == "--cache") options.cache = std::stoull(value);
    else if (flag == "--ring") options.ring = std::stoull(value);
    else if (flag == "--mode") options.mode = value;
    else if (flag == "--rounds") options.rounds = std::stoull(value);
    else if (flag == "--batches") options.batches = parse_list(value);
    else if (flag == "--profile") options.profile = value;
    else if (flag == "--profile-out") options.profile_out = value;
    else if (flag == "--seed") options.seed = std::stoull(value);
    else if (flag == "--verify") options.verify = std::stoull(value);
    else throw std::runtime_error("unknown option " + flag);
  }
  require(!options.packages.empty() && options.cache > 0, "--package and --cache are required");
  return options;
}

std::string read_file(const std::string& path) {
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream), "cannot read " + path);
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

// A routed Plugin stand-in: admission only checks that the kernel is
// registered and accepts the package descriptor; nothing is launched here.
struct StubPlugin {
  static bool validate(const mirage::PackageKernelDescriptor*, const char**) { return true; }
  static void* create(const void*, const mirage::PackageKernelDescriptor*, const char**) { return nullptr; }
  static void destroy(void*) {}
  static bool validate_node(void*, const mirage::ResidentNodeDescriptorV1*,
                            const mirage::RoutedDomainDescriptorV1*, const char**) { return false; }
  static std::int32_t launch(void*, const mirage::RoutedExpertLaunchV1*) { return 1; }
};

std::uint64_t mem_available() {
  std::ifstream meminfo("/proc/meminfo");
  std::string key;
  std::uint64_t value = 0;
  std::string unit;
  while (meminfo >> key >> value >> unit) {
    if (key == "MemAvailable:") return value * 1024;
  }
  return 0;
}

// Samples MemAvailable at 10 Hz for Memory Rule H evidence.
class MemoryWatch {
 public:
  MemoryWatch() : minimum_(mem_available()), thread_([this] { run(); }) {}
  ~MemoryWatch() {
    stop_ = true;
    thread_.join();
  }
  std::uint64_t minimum() const { return minimum_.load(); }

 private:
  void run() {
    while (!stop_) {
      const auto value = mem_available();
      auto current = minimum_.load();
      while (value < current && !minimum_.compare_exchange_weak(current, value)) {
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  std::atomic<std::uint64_t> minimum_;
  std::atomic_bool stop_{false};
  std::thread thread_;
};

struct Probe {
  Options options;
  d::PackageCatalog catalog;
  std::size_t total_blocks{0};
  std::byte* arena{nullptr};
  std::size_t arena_bytes{0};
  std::unique_ptr<d::ExpertStore> store;

  explicit Probe(Options input) : options(std::move(input)) {}
  ~Probe() {
    store.reset();
    std::free(arena);
  }

  void admit(const std::size_t prewarm_blocks) {
    mirage::KernelRegistry registry;
    std::vector<d::RetainedPackageInput> inputs;
    std::string kernel_id;
    for (const auto& directory : options.packages) {
      auto payload = read_file(directory + "/index.json");
      const auto sha = d::sha256_hex(payload);
      const auto pack = directory + "/experts.pack";
      const int fd = ::open(pack.c_str(), O_RDONLY | O_DIRECT | O_NONBLOCK | O_CLOEXEC);
      require(fd >= 0, "cannot open " + pack);
      struct stat status {};
      require(::fstat(fd, &status) == 0, "cannot stat " + pack);
      // Owner and pack pins come from the index itself: this probe checks
      // admission and I/O, not the Binding (retained-fd trust).
      const auto index = nlohmann::json::parse(payload);
      kernel_id = index.at("kernel_id").get<std::string>();
      total_blocks += index.at("blocks").size();
      inputs.push_back({std::move(payload),
                        d::BoundPackage{index.at("owner").get<std::string>(), sha,
                                        index.at("pack_sha256").get<std::string>(), pack,
                                        static_cast<std::uint64_t>(status.st_size),
                                        d::UniqueFd(fd)}});
    }
    static std::string id_storage;
    id_storage = kernel_id;
    static const char* ids[] = {id_storage.c_str()};
    mirage::RoutedExpertKernelPluginV1 plugin{};
    plugin.abi_version = mirage::kernel_plugin_abi_v1;
    plugin.plugin_id = "expert-store-probe";
    plugin.kernel_ids = ids;
    plugin.kernel_count = 1;
    plugin.validate_package = &StubPlugin::validate;
    plugin.create = &StubPlugin::create;
    plugin.destroy = &StubPlugin::destroy;
    plugin.validate_node = &StubPlugin::validate_node;
    plugin.launch = &StubPlugin::launch;
    registry.register_routed_expert_plugin(plugin);
    const bool uring = options.mode == "io-uring-direct";
    const d::ActivationSettings settings{
        options.cache, 2, options.cache + options.ring, prewarm_blocks,
        uring ? d::IoMode::io_uring_direct : d::IoMode::direct_pread, uring,
        d::BufferRegistration::disabled, d::FaultIntegrity::retained_fd,
        options.ring, options.id_begin, options.id_end};
    catalog = d::admit_package_catalog({options.model_id, options.revision, options.layout,
                                        options.target_sm},
                                       settings, std::move(inputs), registry);
  }

  void activate() {
    const auto slots = options.cache + options.ring;
    arena_bytes = slots * catalog.kernel.slot_bytes;
    arena = static_cast<std::byte*>(std::aligned_alloc(catalog.kernel.alignment, arena_bytes));
    require(arena != nullptr, "Arena allocation failed");
    std::memset(arena, 0, arena_bytes);  // fault every page in before timing
    auto engine = d::create_io_engine(catalog.settings, catalog.packages, arena, arena_bytes, slots);
    std::vector<std::size_t> prewarm;
    for (const auto key : catalog.prewarm_order) {
      if (prewarm.size() == catalog.settings.prewarm_blocks) break;
      const auto found = std::lower_bound(
          catalog.experts.begin(), catalog.experts.end(), key,
          [](const d::ExpertRecord& record, const ExpertKey expected) { return record.key < expected; });
      if (found != catalog.experts.end() && found->key == key) prewarm.push_back(found->page_index);
    }
    store = std::make_unique<d::ExpertStore>(catalog, arena, reinterpret_cast<std::uintptr_t>(arena),
                                             d::PagePublisher{}, std::move(engine), std::move(prewarm));
  }

  bool digest_matches(const mirage::LeasedExpert& leased) const {
    const auto* data = static_cast<const std::byte*>(leased.device_block);
    return d::sha256_hex(std::span(data, leased.block_bytes)) ==
           catalog.experts[leased.page_index].sha256;
  }
};

std::vector<ExpertKey> owned_keys(const d::PackageCatalog& catalog) {
  std::vector<ExpertKey> keys;
  keys.reserve(catalog.experts.size());
  for (const auto& record : catalog.experts) keys.push_back(record.key);
  return keys;
}

// Synthetic popularity profile (a seeded permutation of the owned keys) in
// the V10 schema, written to disk and loaded through the production parser.
void write_profile(const Options& options, const d::PackageCatalog& catalog) {
  auto keys = owned_keys(catalog);
  std::mt19937_64 random(options.seed);
  std::shuffle(keys.begin(), keys.end(), random);
  const auto [begin, end] = d::admitted_expert_ids(catalog);
  std::ofstream out(options.profile_out, std::ios::trunc);
  out << "{\"schema\":\"mirage-expert-profile-v1\",\"model_id\":\"" << catalog.model_id
      << "\",\"revision\":\"" << catalog.revision
      << "\",\"source\":{\"corpus\":\"synthetic-permutation\",\"seed\":" << options.seed
      << "},\"owners\":[{\"owner\":0,\"expert_id_begin\":" << begin << ",\"expert_id_end\":" << end
      << ",\"order\":[";
  for (std::size_t index = 0; index < keys.size(); ++index) {
    out << (index ? "," : "") << '[' << keys[index].layer_id << ',' << keys[index].expert_id << ']';
  }
  out << "]}]}\n";
  require(static_cast<bool>(out), "cannot write profile");
}

double seconds(const Clock::duration duration) {
  return std::chrono::duration<double>(duration).count();
}

int run_scan(const Options& options) {
  MemoryWatch memory;
  Probe probe(options);
  probe.admit(options.cache);
  auto& catalog = probe.catalog;
  const auto admitted = catalog.experts.size();
  require(options.profile.empty() != options.profile_out.empty(),
          "scan needs exactly one of --profile and --profile-out");
  if (!options.profile_out.empty()) write_profile(options, catalog);
  const auto profile = options.profile.empty() ? options.profile_out : options.profile;
  d::load_prewarm_profile(catalog, profile);  // the production parser
  require(catalog.prewarm_order.size() >= options.cache, "profile has fewer keys than the cache");
  probe.activate();
  auto& store = *probe.store;

  // 1. Owner filter: a non-owned key never reaches the engine.
  const auto faults_before = store.counters().arena.faults;
  bool rejected = false;
  try {
    const std::vector<ExpertKey> foreign{{0, static_cast<std::uint32_t>(options.id_end)}};
    static_cast<void>(store.acquire(foreign, ExpertAdmission::cache, true));
  } catch (const mirage::RuntimeError& error) {
    rejected = error.code() == mirage::RuntimeErrorCode::unavailable_expert;
  }
  require(rejected && store.counters().arena.faults == faults_before,
          "a non-owned Expert was admitted or read");

  // 2. Asynchronous prewarm fills the whole LRU in profile order.
  const auto prewarm_start = Clock::now();
  store.start_prewarm();
  store.wait_prewarm();
  const auto prewarm_seconds = seconds(Clock::now() - prewarm_start);
  auto counters = store.counters();
  require(counters.arena.ready == options.cache && counters.arena.evictions == 0,
          "prewarm did not fill the LRU exactly");
  std::vector<mirage::CachedPage> before(options.cache + options.ring);
  before.resize(store.cache_order(before));

  // 3. Full streamed scan, layer-major like the prefill driver: prefetch L+1
  // while acquiring L, release L after its (simulated) FFN.
  std::map<std::uint32_t, std::vector<ExpertKey>> layers;
  for (const auto& record : catalog.experts) layers[record.key.layer_id].push_back(record.key);
  const auto reads_before = counters.reads_completed;
  const auto bytes_before = counters.bytes_read;
  const auto hits_before = counters.cache_hits;
  const auto scan_start = Clock::now();
  std::vector<double> layer_ms;
  auto current = store.prefetch(layers.begin()->second, ExpertAdmission::stream);
  for (auto layer = layers.begin(); layer != layers.end(); ++layer) {
    const auto layer_start = Clock::now();
    const auto next_layer = std::next(layer);
    d::ExpertStore::PrefetchId next{};
    if (next_layer != layers.end()) next = store.prefetch(next_layer->second, ExpertAdmission::stream);
    for (const auto key : layer->second) {
      const auto leased = store.acquire_stream(key);
      require(leased.device_block != nullptr, "streamed Lease has no block");
    }
    store.release_stream_layer(layer->first);
    store.drop_prefetch(current);
    current = next;
    layer_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - layer_start).count());
  }
  const auto scan_seconds = seconds(Clock::now() - scan_start);
  auto sorted_ms = layer_ms;
  std::sort(sorted_ms.begin(), sorted_ms.end());
  counters = store.counters();
  const auto scan_reads = counters.reads_completed - reads_before;
  const auto scan_bytes = counters.bytes_read - bytes_before;
  const auto scan_gbps = static_cast<double>(scan_bytes) / scan_seconds / 1e9;
  std::vector<mirage::CachedPage> after(options.cache + options.ring);
  after.resize(store.cache_order(after));
  bool untouched = after.size() == before.size();
  for (std::size_t index = 0; untouched && index < after.size(); ++index) {
    untouched = after[index].page == before[index].page && after[index].slot == before[index].slot &&
                after[index].generation == before[index].generation;
  }

  // 4. Integrity sample, outside the timed scan: cached and streamed blocks
  // hold exactly the bytes their index SHA-256 names.
  std::size_t verified = 0;
  std::mt19937_64 random(options.seed + 1);
  for (std::size_t index = 0; index < options.verify; ++index) {
    const auto& cached = before[random() % before.size()];
    const std::vector<ExpertKey> key{catalog.experts[cached.page].key};
    const auto context = store.acquire(key, ExpertAdmission::stream, true);
    const bool ok = probe.digest_matches(store.demand(context).entries[0]);
    store.release(context);
    require(ok, "cached block bytes differ from the index SHA-256");
    ++verified;
  }
  for (std::size_t index = 0; index < options.verify; ++index) {
    const auto key = catalog.experts[random() % admitted].key;
    const auto leased = store.acquire_stream(key);
    const bool ok = probe.digest_matches(leased);
    store.release_stream_layer(key.layer_id);
    require(ok, "streamed block bytes differ from the index SHA-256");
    ++verified;
  }
  const auto final_counters = store.counters();
  const auto min_available = memory.minimum();
  constexpr std::uint64_t floor = 8ULL << 30U;  // mirage.rule_h.OS_FLOOR_BYTES
  std::cout << "{\"command\":\"scan\",\"mode\":\"" << options.mode
            << "\",\"total_blocks\":" << probe.total_blocks << ",\"admitted_blocks\":" << admitted
            << ",\"expert_id_range\":[" << options.id_begin << ',' << options.id_end
            << "],\"non_owned_rejected_without_io\":" << (rejected ? "true" : "false")
            << ",\"cache_slots\":" << options.cache << ",\"ring_slots\":" << options.ring
            << ",\"slot_bytes\":" << catalog.kernel.slot_bytes
            << ",\"profile\":\"" << profile << "\",\"profile_keys\":" << catalog.prewarm_order.size()
            << ",\"prewarm_blocks\":" << final_counters.prewarm_completed
            << ",\"prewarm_seconds\":" << prewarm_seconds
            << ",\"prewarm_gb_per_s\":"
            << static_cast<double>(final_counters.prewarm_completed * catalog.kernel.slot_bytes) /
                   prewarm_seconds / 1e9
            << ",\"scan_blocks\":" << admitted << ",\"scan_reads\":" << scan_reads
            << ",\"scan_cache_hits\":" << counters.cache_hits - hits_before
            << ",\"scan_bytes\":" << scan_bytes << ",\"scan_seconds\":" << scan_seconds
            << ",\"scan_gb_per_s\":" << scan_gbps
            << ",\"layer_ms_min\":" << sorted_ms.front()
            << ",\"layer_ms_p50\":" << sorted_ms[sorted_ms.size() / 2]
            << ",\"layer_ms_max\":" << sorted_ms.back()
            << ",\"cache_untouched\":" << (untouched ? "true" : "false")
            << ",\"cache_evictions\":" << final_counters.arena.evictions
            << ",\"ring_recycles\":" << counters.arena.recycles
            << ",\"ring_steals\":" << counters.arena.steals
            << ",\"stall_ms\":" << static_cast<double>(counters.stall_ns) / 1e6
            << ",\"read_failures\":" << final_counters.read_failures
            << ",\"verified_blocks\":" << verified
            << ",\"min_mem_available_bytes\":" << min_available
            << ",\"rule_h_floor_bytes\":" << floor << "}\n";
  const bool pass = rejected && untouched && final_counters.arena.evictions == 0 &&
                    scan_reads == admitted - options.cache &&
                    counters.cache_hits - hits_before == options.cache &&
                    final_counters.read_failures == 0 && min_available >= floor &&
                    scan_gbps >= 11.0;
  std::cerr << (pass ? "SCAN GATE PASS\n" : "SCAN GATE FAIL\n");
  return pass ? 0 : 1;
}

int run_decode(const Options& options) {
  MemoryWatch memory;
  Probe probe(options);
  probe.admit(0);
  probe.activate();
  auto& store = *probe.store;
  const auto keys = owned_keys(probe.catalog);
  std::mt19937_64 random(options.seed);
  std::cout << "{\"command\":\"decode\",\"mode\":\"" << options.mode << "\",\"cache_slots\":"
            << options.cache << ",\"results\":[";
  bool first = true;
  for (const auto batch : options.batches) {
    std::vector<ExpertKey> demand(batch);
    std::vector<double> milliseconds;
    std::uint64_t bytes = 0;
    Clock::duration busy{};
    for (std::size_t round = 0; round < options.rounds; ++round) {
      // Distinct keys that are not resident: every one is a miss.
      std::size_t count = 0;
      while (count < batch) {
        const auto key = keys[random() % keys.size()];
        const auto* record = store.find(key);
        if (store.page(record->page_index).state != mirage::PageState::absent) continue;
        if (std::find(demand.begin(), demand.begin() + static_cast<std::ptrdiff_t>(count), key) !=
            demand.begin() + static_cast<std::ptrdiff_t>(count)) {
          continue;
        }
        demand[count++] = key;
      }
      const auto start = Clock::now();
      const auto context = store.acquire(demand, ExpertAdmission::cache, true);
      const auto elapsed = Clock::now() - start;
      require(store.demand(context).read_count == batch, "decode batch was not all misses");
      bytes += store.demand(context).read_bytes;
      store.release(context);
      busy += elapsed;
      milliseconds.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(milliseconds.begin(), milliseconds.end());
    const auto total = std::accumulate(milliseconds.begin(), milliseconds.end(), 0.0);
    std::cout << (first ? "" : ",") << "{\"batch\":" << batch << ",\"rounds\":" << options.rounds
              << ",\"acquire_ms_p50\":" << milliseconds[milliseconds.size() / 2]
              << ",\"acquire_ms_p90\":" << milliseconds[milliseconds.size() * 9 / 10]
              << ",\"block_ms_mean\":" << total / static_cast<double>(options.rounds * batch)
              << ",\"gb_per_s\":" << static_cast<double>(bytes) / seconds(busy) / 1e9 << '}';
    first = false;
  }
  const auto counters = store.counters();
  std::cout << "],\"read_failures\":" << counters.read_failures
            << ",\"min_mem_available_bytes\":" << memory.minimum() << "}\n";
  return counters.read_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto options = parse(argc, argv);
    if (options.command == "scan") return run_scan(options);
    if (options.command == "decode") return run_decode(options);
    throw std::runtime_error("unknown command " + options.command);
  } catch (const std::exception& error) {
    std::cerr << "expert store probe failed: " << error.what() << '\n';
    return 1;
  }
}

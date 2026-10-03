// V4.1 Engram row service bench (module V9): IOPS / latency / stall on the real
// shards, alone and under an emulated V7 Expert streaming load.
//
// The streamer reads 18,800,640 B Expert blocks with io_uring O_DIRECT from a
// pack at queue depth K (V7's bulk ring reads) and honors an in-flight limit that
// the service's pressure hook sets, exactly like PackageRuntime::
// set_stream_read_limit would: --arbiter=none|U,B (limit U while urgent, B while
// background, K when idle).
//
// Modes (fresh service per run, so its row cache starts cold):
//   batch    submit a prompt; time until table 0 / all rows are resident
//   prefill  15K-style timeline: layer 0 compute, layer 1 fills per 4,096-row span
//            (+ compute), layers 2..13 compute, layer 14 fills; Expert bursts of
//            --burst-blocks per layer; reports fill stalls
//   decode   per step: submit 1 token, fill table 0 after --layer0-us, table 1
//            after --layer14-us; reports fill waits
//   turns    the fixture's five successive requests of one session: submit only
//            each turn's new suffix; reports rows read vs cache hits per turn
// Prefill options: --engram-after-l0 (submit once layer 0's Experts landed),
// --cached-layers=N (no bursts for layers < N), --no-engram (Expert baseline).
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"

#include <linux/io_uring.h>
#include <linux/time_types.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
namespace v41 = mirage::backends::deepseek_v41_ffn;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

[[noreturn]] void die(const std::string& message) { throw std::runtime_error(message); }
double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename T>
std::vector<T> read_file(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  if (bytes.empty() || bytes.size() % sizeof(T) != 0) die("cannot read " + path.string());
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

// Minimal io_uring for the streamer (one thread).
struct StreamRing {
  int fd{-1};
  unsigned *sq_tail{}, *sq_array{}, *cq_head{}, *cq_tail{};
  unsigned sq_mask{}, cq_mask{};
  io_uring_sqe* sqes{};
  io_uring_cqe* cqes{};
  explicit StreamRing(unsigned entries) {
    io_uring_params p{};
    fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
    if (fd < 0) die("stream io_uring_setup");
    auto* sq = static_cast<char*>(::mmap(nullptr, p.sq_off.array + p.sq_entries * 4, PROT_READ | PROT_WRITE,
                                         MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING));
    auto* cq = static_cast<char*>(::mmap(nullptr, p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe),
                                         PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                                         IORING_OFF_CQ_RING));
    sqes = static_cast<io_uring_sqe*>(::mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe),
                                             PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                                             IORING_OFF_SQES));
    sq_tail = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask = *reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    cq_head = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask = *reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
  }
  void read(int file, void* buffer, unsigned bytes, std::uint64_t offset, std::uint64_t data) {
    const unsigned tail = *sq_tail;
    io_uring_sqe& sqe = sqes[tail & sq_mask];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = IORING_OP_READ;
    sqe.fd = file;
    sqe.addr = reinterpret_cast<std::uint64_t>(buffer);
    sqe.len = bytes;
    sqe.off = offset;
    sqe.user_data = data;
    sq_array[tail & sq_mask] = tail & sq_mask;
    __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    if (::syscall(__NR_io_uring_enter, fd, 1, 0, 0, nullptr, 0) != 1) die("stream submit");
  }
  // Waits up to `timeout_us` for completions; returns completed user_data.
  void wait(std::vector<std::uint64_t>& done, long timeout_us) {
    done.clear();
    if (timeout_us > 0) {
      __kernel_timespec ts{timeout_us / 1'000'000, (timeout_us % 1'000'000) * 1000};
      io_uring_getevents_arg arg{};
      arg.ts = reinterpret_cast<std::uint64_t>(&ts);
      ::syscall(__NR_io_uring_enter, fd, 0, 1, IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG, &arg,
                sizeof(arg));
    }
    unsigned head = *cq_head;
    const unsigned tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
    for (; head != tail; ++head) {
      const io_uring_cqe& c = cqes[head & cq_mask];
      if (c.res < 0) die("stream read failed: " + std::string(std::strerror(-c.res)));
      done.push_back(c.user_data);
    }
    __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
  }
};

constexpr std::uint64_t kBlock = 18'800'640;

// Emulated V7 bulk reader. schedule: continuous (bursts=0) or `blocks` per burst
// released by start_burst().
class Streamer {
 public:
  Streamer(const std::string& path, unsigned depth, std::uint64_t seed)
      : depth_(depth), ring_(depth * 2) {
    file_ = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (file_ < 0) die("cannot open stream pack " + path);
    const auto size = static_cast<std::uint64_t>(::lseek(file_, 0, SEEK_END));
    blocks_in_file_ = size / kBlock;
    cursor_ = (seed * 7919) % blocks_in_file_;
    buffer_ = static_cast<std::byte*>(::mmap(nullptr, depth * kBlock, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0));
    if (buffer_ == MAP_FAILED) die("stream buffer");
    limit_ = depth;
  }
  ~Streamer() {
    stop();
    ::munmap(buffer_, depth_ * kBlock);
    ::close(file_);
  }
  void set_limit(unsigned limit) { limit_.store(std::min(limit, depth_)); }
  void start(bool continuous) {
    continuous_ = continuous;
    started_ = Clock::now();
    done_at_.reserve(1 << 16);
    thread_ = std::thread([this] { run(); });
  }
  // Seconds after start() at which block k (0-based, in completion order) finished.
  std::vector<double> completion_times() const { return done_at_; }
  void add_blocks(std::uint64_t blocks) { budget_.fetch_add(blocks); }
  void stop() {
    stopping_ = true;
    if (thread_.joinable()) thread_.join();
  }
  std::uint64_t bytes() const { return completed_.load() * kBlock; }
  std::uint64_t completed() const { return completed_.load(); }
  std::uint64_t issued() const { return issued_.load(); }

 private:
  void run() {
    std::vector<std::uint64_t> done;
    std::vector<unsigned> free_slots;
    for (unsigned i = 0; i < depth_; ++i) free_slots.push_back(i);
    unsigned in_flight = 0;
    while (!stopping_ || in_flight != 0) {
      while (!stopping_ && in_flight < limit_.load() && !free_slots.empty() &&
             (continuous_ || budget_.load() > 0)) {
        if (!continuous_) budget_.fetch_sub(1);
        const unsigned slot = free_slots.back();
        free_slots.pop_back();
        ring_.read(file_, buffer_ + slot * kBlock, static_cast<unsigned>(kBlock),
                   (cursor_++ % blocks_in_file_) * kBlock, slot);
        ++in_flight;
        issued_.fetch_add(1);
      }
      ring_.wait(done, in_flight != 0 ? 1000 : 0);
      for (const auto slot : done) {
        free_slots.push_back(static_cast<unsigned>(slot));
        --in_flight;
        if (done_at_.size() < done_at_.capacity()) done_at_.push_back(seconds_since(started_));
        completed_.fetch_add(1);
      }
      if (in_flight == 0 && done.empty()) std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  unsigned depth_;
  StreamRing ring_;
  int file_{-1};
  std::uint64_t blocks_in_file_{}, cursor_{};
  std::byte* buffer_{};
  std::atomic<unsigned> limit_{};
  std::atomic<std::int64_t> budget_{0};
  std::atomic<std::uint64_t> completed_{0}, issued_{0};
  std::atomic<bool> stopping_{false};
  bool continuous_{true};
  Clock::time_point started_{};
  std::vector<double> done_at_;
  std::thread thread_;
};

struct Arbiter {
  Streamer* streamer{};
  unsigned urgent{}, background{}, idle{};
  std::atomic<std::uint64_t> transitions{0};
};
void arbiter_hook(void* context, v41::EngramIoPressure pressure) noexcept {
  auto* arbiter = static_cast<Arbiter*>(context);
  arbiter->transitions.fetch_add(1);
  if (arbiter->streamer == nullptr) return;
  arbiter->streamer->set_limit(pressure == v41::EngramIoPressure::urgent ? arbiter->urgent
                               : pressure == v41::EngramIoPressure::background ? arbiter->background
                                                                              : arbiter->idle);
}

struct Percentiles {
  double p50{}, p90{}, p99{}, max{};
};
Percentiles percentiles(std::vector<double> values) {
  if (values.empty()) return {};
  std::sort(values.begin(), values.end());
  const auto at = [&](double q) {
    return values[std::min(values.size() - 1, static_cast<std::size_t>(q * values.size()))];
  };
  return {at(0.5), at(0.9), at(0.99), values.back()};
}
Percentiles latency_from(const v41::EngramRowStats& stats) {
  std::uint64_t total = 0;
  for (auto count : stats.read_latency) total += count;
  Percentiles result;
  const auto quantile = [&](double q) {
    std::uint64_t seen = 0;
    for (std::size_t b = 0; b < stats.read_latency.size(); ++b) {
      seen += stats.read_latency[b];
      if (seen > 0 && static_cast<double>(seen) >= q * static_cast<double>(total))
        return v41::engram_latency_bucket_floor_us(b + 1);  // bucket upper edge
    }
    return 0.0;
  };
  result.p50 = quantile(0.5);
  result.p90 = quantile(0.9);
  result.p99 = quantile(0.99);
  result.max = quantile(1.0);
  return result;
}

struct Options {
  fs::path fixture;
  std::string shard0, shard1, stream, mode{"batch"}, prompt{"r5"}, arbiter{"none"};
  std::size_t random_tokens{0}, steps{256}, burst_blocks{69}, span{4096};
  unsigned stream_qd{8}, io_threads{2}, queue_depth{256};
  double layer_ms{240.0}, layer0_us{1500.0}, layer14_us{21000.0};
  bool engram_after_l0{false}, no_engram{false};
  std::size_t cached_layers{0};  // leading layers whose Experts are already cached
};

std::uint64_t tensor_offset(int fd, const std::string& name) {
  std::uint64_t header = 0;
  if (::pread(fd, &header, 8, 0) != 8) die("header");
  std::string text(header, '\0');
  if (::pread(fd, text.data(), header, 8) != static_cast<ssize_t>(header)) die("header");
  // Minimal scan: "name":{"dtype":...,"shape":[...],"data_offsets":[begin,end]}
  const auto at = text.find("\"" + name + "\"");
  if (at == std::string::npos) die("tensor missing " + name);
  const auto offsets = text.find("data_offsets", at);
  const auto open = text.find('[', offsets);
  return 8 + header + std::stoull(text.substr(open + 1));
}

}  // namespace

int main(int argc, char** argv) try {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&](const char* key) -> const char* {
      const std::size_t n = std::strlen(key);
      return arg.compare(0, n, key) == 0 ? argv[i] + n : nullptr;
    };
    if (const char* v = value("--fixture=")) options.fixture = v;
    else if (const char* v = value("--shard0=")) options.shard0 = v;
    else if (const char* v = value("--shard1=")) options.shard1 = v;
    else if (const char* v = value("--stream=")) options.stream = v;
    else if (const char* v = value("--stream-qd=")) options.stream_qd = static_cast<unsigned>(std::stoul(v));
    else if (const char* v = value("--arbiter=")) options.arbiter = v;
    else if (const char* v = value("--mode=")) options.mode = v;
    else if (const char* v = value("--prompt=")) options.prompt = v;
    else if (const char* v = value("--random-tokens=")) options.random_tokens = std::stoul(v);
    else if (const char* v = value("--steps=")) options.steps = std::stoul(v);
    else if (const char* v = value("--burst-blocks=")) options.burst_blocks = std::stoul(v);
    else if (const char* v = value("--span=")) options.span = std::stoul(v);
    else if (const char* v = value("--layer-ms=")) options.layer_ms = std::stod(v);
    else if (const char* v = value("--layer0-us=")) options.layer0_us = std::stod(v);
    else if (const char* v = value("--layer14-us=")) options.layer14_us = std::stod(v);
    else if (const char* v = value("--io-threads=")) options.io_threads = static_cast<unsigned>(std::stoul(v));
    else if (arg == "--engram-after-l0") options.engram_after_l0 = true;
    else if (arg == "--no-engram") options.no_engram = true;
    else if (const char* v = value("--cached-layers=")) options.cached_layers = std::stoul(v);
    else if (const char* v = value("--queue-depth=")) options.queue_depth = static_cast<unsigned>(std::stoul(v));
    else die("unknown argument " + arg);
  }
  const auto token_map = read_file<std::int32_t>(options.fixture / "token_map.i32");
  const auto primes = read_file<std::int64_t>(options.fixture / "primes.i64");
  const auto offsets = read_file<std::int64_t>(options.fixture / "offsets.i64");
  const auto multipliers = read_file<std::int64_t>(options.fixture / "multipliers.i64");
  std::vector<std::int32_t> tokens;
  if (options.random_tokens != 0) {
    std::mt19937_64 random(12345);
    tokens.resize(options.random_tokens);
    for (auto& token : tokens) token = static_cast<std::int32_t>(random() % v41::engram_vocab);
  } else {
    tokens = read_file<std::int32_t>(options.fixture / ("tokens_" + options.prompt + ".i32"));
  }

  v41::EngramRowServiceConfig config;
  const std::array<std::string, 2> shards{options.shard0, options.shard1};
  const std::array<int, 2> layers{1, 14};
  const std::array<std::uint64_t, 2> rows{384'006'168, 384'016'682};
  std::array<int, 2> fds{};
  for (std::size_t t = 0; t < 2; ++t) {
    fds[t] = ::open(shards[t].c_str(), O_RDONLY | O_CLOEXEC);
    if (fds[t] < 0) die("open shard");
    const std::string prefix = "layers." + std::to_string(layers[t]) + ".engram.embed.";
    config.tables[t] = {fds[t], tensor_offset(fds[t], prefix + "weight"), fds[t],
                        tensor_offset(fds[t], prefix + "scale"), rows[t]};
  }
  config.hash = {token_map, primes, offsets, multipliers, 2};
  config.io_threads = options.io_threads;
  config.queue_depth = options.queue_depth;

  std::unique_ptr<Streamer> streamer;
  Arbiter arbiter;
  if (!options.stream.empty()) {
    streamer = std::make_unique<Streamer>(options.stream, options.stream_qd,
                                          static_cast<std::uint64_t>(Clock::now().time_since_epoch().count()));
    arbiter.streamer = streamer.get();
    arbiter.idle = options.stream_qd;
    if (options.arbiter == "none") {
      arbiter.urgent = arbiter.background = options.stream_qd;
    } else {
      const auto comma = options.arbiter.find(',');
      arbiter.urgent = static_cast<unsigned>(std::stoul(options.arbiter.substr(0, comma)));
      arbiter.background = comma == std::string::npos
                               ? arbiter.urgent
                               : static_cast<unsigned>(std::stoul(options.arbiter.substr(comma + 1)));
    }
  }
  config.pressure_hook = arbiter_hook;
  config.pressure_context = &arbiter;
  std::string reason;
  auto service = v41::EngramRowService::open(config, &reason);
  if (service == nullptr) die("open: " + reason);

  std::vector<std::byte> weight(options.span * 24 * 256), scale(options.span * 24 * 8);
  std::printf("{\"mode\":\"%s\",\"prompt_tokens\":%zu,\"stream_qd\":%u,\"arbiter\":\"%s\","
              "\"io_threads\":%u,\"queue_depth\":%u",
              options.mode.c_str(), tokens.size(), streamer ? options.stream_qd : 0,
              options.arbiter.c_str(), options.io_threads, options.queue_depth);

  if (options.mode == "batch") {
    if (streamer) {
      streamer->start(true);
      std::this_thread::sleep_for(std::chrono::milliseconds(300));  // reach steady streaming
    }
    const std::uint64_t stream_before = streamer ? streamer->bytes() : 0;
    const auto start = Clock::now();
    if (!service->submit(0, {}, tokens, &reason)) die(reason);
    double table0_s = -1, all_s = -1;
    while (all_s < 0) {
      const auto stats = service->stats();
      (void)stats;
      if (table0_s < 0 && service->pressure() != v41::EngramIoPressure::urgent &&
          service->stats().row_refs >= tokens.size() * 24)
        table0_s = seconds_since(start);
      if (service->stats().row_refs == tokens.size() * 48 && service->backlog_rows() == 0)
        all_s = seconds_since(start);
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    const double stream_gbps = streamer ? (streamer->bytes() - stream_before) / all_s / 1e9 : 0.0;
    if (streamer) streamer->stop();
    const auto stats = service->stats();
    const auto latency = latency_from(stats);
    std::printf(",\"refs\":%llu,\"hits\":%llu,\"rows_read\":%llu,\"ios\":%llu,\"table0_s\":%.4f,"
                "\"all_s\":%.4f,\"iops\":%.0f,\"rows_per_s\":%.0f,\"stream_GBps\":%.2f,"
                "\"row_latency_us\":{\"p50\":%.0f,\"p90\":%.0f,\"p99\":%.0f,\"max\":%.0f},"
                "\"pressure_transitions\":%llu}\n",
                static_cast<unsigned long long>(stats.row_refs),
                static_cast<unsigned long long>(stats.cache_hits),
                static_cast<unsigned long long>(stats.row_reads),
                static_cast<unsigned long long>(stats.read_ios), table0_s, all_s,
                stats.read_ios / all_s, stats.row_reads / all_s, stream_gbps, latency.p50,
                latency.p90, latency.p99, latency.max,
                static_cast<unsigned long long>(arbiter.transitions.load()));
  } else if (options.mode == "prefill") {
    // Emulated V8 layer-major pass over the prompt (the last token runs later as
    // a decode step). Per layer: Engram fill per attention span (layers 1, 14),
    // attention = 40% of the layer, then the FFN waits for this layer's Expert
    // burst (V7 bulk reads: layer 0's burst at t0, layer L+1's at the start of
    // layer L), FFN = 60%. elapsed - ideal is the stall this I/O schedule costs.
    const std::size_t n = tokens.size() - 1;
    const double layer_s = options.layer_ms / 1000.0;
    const auto start = Clock::now();
    const auto sleep_until = [&](double t) {
      std::this_thread::sleep_until(start + std::chrono::duration_cast<Clock::duration>(
                                                std::chrono::duration<double>(t)));
    };
    bool submitted = false;
    const auto submit_prompt = [&] {
      if (!options.no_engram && !service->submit(0, {}, tokens, &reason)) die(reason);
      submitted = true;
    };
    // Bulk blocks that must be done before layer L's FFN (cached layers stream nothing).
    const auto needed = [&](std::size_t layer) -> std::uint64_t {
      return layer < options.cached_layers ? 0 : (layer + 1 - options.cached_layers) * options.burst_blocks;
    };
    if (streamer) {
      streamer->start(false);
      if (options.cached_layers == 0) streamer->add_blocks(options.burst_blocks);  // layer 0
    }
    if (!options.engram_after_l0 || !streamer) submit_prompt();
    double engram_stall[2] = {0, 0}, expert_stall = 0, submit_at = 0;
    for (std::size_t layer = 0; layer <= 14; ++layer) {
      const int table = options.no_engram ? -1 : layer == 1 ? 0 : layer == 14 ? 1 : -1;
      if (streamer && layer + 1 >= options.cached_layers)
        streamer->add_blocks(options.burst_blocks);  // next layer's Experts
      double clock = seconds_since(start);
      for (std::size_t first = 0; first < n; first += options.span) {
        const std::size_t count = std::min(options.span, n - first);
        if (table >= 0) {
          const auto fill_start = Clock::now();
          if (!service->fill(static_cast<std::size_t>(table), first, count, weight.data(),
                             scale.data(), &reason))
            die(reason);
          engram_stall[table] += seconds_since(fill_start);
          clock = std::max(clock, seconds_since(start));
        }
        clock += 0.4 * layer_s * static_cast<double>(count) / static_cast<double>(n);
        // Layer 0 only: start the Engram reads once layer 0's Experts landed.
        while (!submitted && seconds_since(start) < clock) {
          if (streamer->completed() >= needed(0)) {
            submit_at = seconds_since(start);
            submit_prompt();
          } else {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
          }
        }
        sleep_until(clock);
      }
      if (table >= 0) service->release(static_cast<std::size_t>(table), n);
      if (streamer) {
        const auto wait_start = Clock::now();
        while (streamer->completed() < needed(layer))
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        expert_stall += seconds_since(wait_start);
        clock = std::max(clock, seconds_since(start));
      }
      if (!submitted) {  // layer 0 ended before its Experts: submit now
        submit_at = seconds_since(start);
        submit_prompt();
      }
      sleep_until(clock + 0.6 * layer_s);
    }
    const double total_s = seconds_since(start);
    if (streamer) streamer->stop();
    const auto stats = service->stats();
    const auto latency = latency_from(stats);
    std::printf(",\"cached_layers\":%zu,\"no_engram\":%d", options.cached_layers,
                options.no_engram ? 1 : 0);
    std::printf(",\"layers\":15,\"layer_ms\":%.1f,\"engram_after_l0\":%d,\"submit_at_s\":%.3f,"
                "\"layer1_stall_s\":%.4f,\"layer14_stall_s\":%.4f,\"expert_stall_s\":%.4f,"
                "\"elapsed_s\":%.3f,\"ideal_s\":%.3f,\"total_stall_s\":%.3f,\"rows_read\":%llu,"
                "\"row_latency_us\":{\"p50\":%.0f,\"p90\":%.0f,\"p99\":%.0f,\"max\":%.0f}}\n",
                options.layer_ms, options.engram_after_l0 ? 1 : 0, submit_at, engram_stall[0],
                engram_stall[1], expert_stall, total_s, 15 * layer_s, total_s - 15 * layer_s,
                static_cast<unsigned long long>(stats.row_reads), latency.p50, latency.p90,
                latency.p99, latency.max);
  } else if (options.mode == "decode") {
    // Warm prefix: the first request, consumed in full, then decode steps over
    // the continuation of the real transcript.
    const std::size_t prefix = std::min<std::size_t>(tokens.size() / 2, 8192);
    if (!service->submit(0, {}, {tokens.data(), prefix}, &reason)) die(reason);
    for (std::size_t t = 0; t < 2; ++t)
      for (std::size_t first = 0; first < prefix; first += options.span) {
        const std::size_t count = std::min(options.span, prefix - first);
        if (!service->fill(t, first, count, weight.data(), scale.data(), &reason)) die(reason);
      }
    if (streamer) {
      streamer->start(true);
      std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    std::vector<double> wait0, wait1, ready;
    const auto before = service->stats();
    for (std::size_t step = 0; step < options.steps && prefix + step < tokens.size(); ++step) {
      const std::size_t position = prefix + step;
      const auto step_start = Clock::now();
      if (!service->submit(position, {tokens.data() + position - 3, 3},
                           {tokens.data() + position, 1}, &reason))
        die(reason);
      std::this_thread::sleep_until(step_start + std::chrono::microseconds(
                                                     static_cast<long>(options.layer0_us)));
      auto t = Clock::now();
      if (!service->fill(0, position, 1, weight.data(), scale.data(), &reason)) die(reason);
      wait0.push_back(seconds_since(t) * 1e6);
      std::this_thread::sleep_until(step_start + std::chrono::microseconds(
                                                     static_cast<long>(options.layer14_us)));
      t = Clock::now();
      if (!service->fill(1, position, 1, weight.data(), scale.data(), &reason)) die(reason);
      wait1.push_back(seconds_since(t) * 1e6);
      ready.push_back(seconds_since(step_start) * 1e6);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));  // rest of the step
    }
    if (streamer) streamer->stop();
    const auto stats = service->stats();
    const auto a = percentiles(wait0), b = percentiles(wait1);
    std::printf(",\"steps\":%zu,\"layer0_us\":%.0f,\"layer14_us\":%.0f,\"step_rows_read\":%llu,"
                "\"step_hits\":%llu,\"layer1_wait_us\":{\"p50\":%.0f,\"p90\":%.0f,\"p99\":%.0f,"
                "\"max\":%.0f},\"layer14_wait_us\":{\"p50\":%.0f,\"p90\":%.0f,\"p99\":%.0f,\"max\":%.0f}}\n",
                wait0.size(), options.layer0_us, options.layer14_us,
                static_cast<unsigned long long>(stats.row_reads - before.row_reads),
                static_cast<unsigned long long>(stats.cache_hits - before.cache_hits), a.p50, a.p90,
                a.p99, a.max, b.p50, b.p90, b.p99, b.max);
  } else if (options.mode == "turns") {
    // Later turns of one session: request k+1 extends request k; only the new
    // suffix after the common prefix is submitted (the prefix's state is reused),
    // so the row cache decides how much of a later turn is read from NVMe.
    std::vector<std::int32_t> previous;
    std::printf(",\"turns\":[");
    for (int turn = 1; turn <= 5; ++turn) {
      const auto request = read_file<std::int32_t>(options.fixture / ("tokens_r" + std::to_string(turn) + ".i32"));
      std::size_t common = 0;
      while (common < previous.size() && common < request.size() && previous[common] == request[common])
        ++common;
      const std::size_t context = std::min<std::size_t>(common, 3);
      const auto before = service->stats();
      const auto start = Clock::now();
      if (!service->submit(common, {request.data() + common - context, context},
                           {request.data() + common, request.size() - common}, &reason))
        die(reason);
      for (std::size_t t = 0; t < 2; ++t)
        for (std::size_t first = common; first < request.size(); first += options.span) {
          const std::size_t count = std::min(options.span, request.size() - first);
          if (!service->fill(t, first, count, weight.data(), scale.data(), &reason)) die(reason);
        }
      const double seconds = seconds_since(start);
      const auto after = service->stats();
      std::printf("%s{\"turn\":%d,\"tokens\":%zu,\"reused\":%zu,\"new\":%zu,\"refs\":%llu,"
                  "\"hits\":%llu,\"rows_read\":%llu,\"seconds\":%.4f}",
                  turn == 1 ? "" : ",", turn, request.size(), common, request.size() - common,
                  static_cast<unsigned long long>(after.row_refs - before.row_refs),
                  static_cast<unsigned long long>(after.cache_hits - before.cache_hits),
                  static_cast<unsigned long long>(after.row_reads - before.row_reads), seconds);
      previous = request;
    }
    std::printf("]}\n");
  } else {
    die("unknown mode " + options.mode);
  }
  service.reset();
  for (int fd : fds) ::close(fd);
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "bench error: %s\n", error.what());
  return 2;
}

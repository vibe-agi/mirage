// CPU gate of the V4.1 Engram row service on synthetic tables (O_DIRECT files in
// the working directory; the official-data gate is engram_rows_gate.cu).
// Covers: CPU hash twin vs an independent reference, split/contiguous submits,
// dedup and eviction under the minimum cache, consumption-order windows, rollback
// restarts, pressure transitions, failure paths, and zero allocations on the
// request path (Rule H2).
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <mutex>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
std::atomic<bool> g_counting{false};
std::atomic<std::uint64_t> g_allocations{0};
}  // namespace

void* operator new(std::size_t bytes) {
  if (g_counting.load(std::memory_order_relaxed)) g_allocations.fetch_add(1);
  if (void* pointer = std::malloc(bytes == 0 ? 1 : bytes)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t bytes) { return operator new(bytes); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {
namespace v41 = mirage::backends::deepseek_v41_ffn;

int failures = 0;
// No std::string temporaries: the request-path region counts allocations.
void check(bool condition, const char* what, const std::string& detail = std::string()) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s %s\n", what, detail.c_str());
  }
}

struct Parameters {
  std::vector<std::int32_t> token_map;
  std::vector<std::int64_t> primes, offsets, multipliers;
  std::int64_t pad{2};
  std::array<std::uint64_t, 2> rows{};
  v41::EngramHashParameters view() const {
    return {token_map, primes, offsets, multipliers, pad};
  }
};

// Small tables with the official structure: 24 disjoint prime-sized buckets per
// table, offsets = exclusive prefix sums, odd multipliers.
Parameters make_parameters(std::uint64_t seed) {
  Parameters parameters;
  std::mt19937_64 random(seed);
  parameters.token_map.resize(v41::engram_vocab);
  for (auto& token : parameters.token_map) token = static_cast<std::int32_t>(random() % 997);
  const auto is_prime = [](std::int64_t value) {
    for (std::int64_t d = 2; d * d <= value; ++d)
      if (value % d == 0) return false;
    return value > 1;
  };
  std::int64_t candidate = 211;
  for (std::size_t table = 0; table < 2; ++table) {
    std::int64_t offset = 0;
    for (std::size_t column = 0; column < 24; ++column) {
      do ++candidate;
      while (!is_prime(candidate));
      parameters.primes.push_back(candidate);
      parameters.offsets.push_back(offset);
      offset += candidate;
    }
    parameters.rows[table] = static_cast<std::uint64_t>(offset);
    for (std::size_t shift = 0; shift < 4; ++shift)
      parameters.multipliers.push_back(static_cast<std::int64_t>((random() % 1'000'003) * 2 + 1));
  }
  return parameters;
}

// Independent reference: materialize the padded look-back window like the
// official gather + where, then XOR products one look-back at a time.
std::vector<std::int64_t> reference_hashes(const Parameters& parameters,
                                           const std::vector<std::int32_t>& tokens) {
  std::vector<std::int64_t> output(tokens.size() * 48);
  for (std::size_t position = 0; position < tokens.size(); ++position) {
    std::int64_t window[4];
    bool blocked = false;
    for (std::size_t shift = 0; shift < 4; ++shift) {
      blocked = blocked || position < shift;
      window[shift] = blocked ? parameters.pad
                              : parameters.token_map[static_cast<std::size_t>(tokens[position - shift])];
    }
    for (std::size_t table = 0; table < 2; ++table) {
      std::int64_t rolling = window[0] * parameters.multipliers[table * 4];
      for (std::size_t n = 1; n < 4; ++n) {
        rolling ^= window[n] * parameters.multipliers[table * 4 + n];
        for (std::size_t head = 0; head < 8; ++head) {
          const std::size_t column = (n - 1) * 8 + head;
          output[(position * 2 + table) * 24 + column] =
              rolling % parameters.primes[table * 24 + column] +
              parameters.offsets[table * 24 + column];
        }
      }
    }
  }
  return output;
}

std::uint8_t weight_byte(std::size_t table, std::uint64_t row, std::size_t column) {
  return static_cast<std::uint8_t>((row * 131 + column * 7 + table * 59 + (row >> 8)) & 0xFF);
}
std::uint8_t scale_byte(std::size_t table, std::uint64_t row, std::size_t block) {
  return static_cast<std::uint8_t>(100 + (row * 3 + block + table) % 50);
}

// Writes a shard-like file: header gap, weight [rows,256], scale [rows,8].
std::string write_table(const std::filesystem::path& path, std::size_t table, std::uint64_t rows,
                        std::uint64_t weight_offset, std::uint64_t* scale_offset) {
  std::vector<std::uint8_t> bytes(weight_offset + rows * 264 + 4096, 0xEE);
  for (std::uint64_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < 256; ++column)
      bytes[weight_offset + row * 256 + column] = weight_byte(table, row, column);
  *scale_offset = weight_offset + rows * 256;
  for (std::uint64_t row = 0; row < rows; ++row)
    for (std::size_t block = 0; block < 8; ++block)
      bytes[*scale_offset + row * 8 + block] = scale_byte(table, row, block);
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr || std::fwrite(bytes.data(), 1, bytes.size(), file) != bytes.size())
    return "cannot write " + path.string();
  std::fclose(file);
  return {};
}

struct Fixture {
  Parameters parameters;
  std::array<int, 2> fds{-1, -1};
  std::array<std::uint64_t, 2> weight_offsets{664, 672}, scale_offsets{};
  ~Fixture() {
    for (int fd : fds)
      if (fd >= 0) ::close(fd);
  }
  v41::EngramRowServiceConfig config(std::size_t window, std::size_t cache_rows) const {
    v41::EngramRowServiceConfig result;
    for (std::size_t table = 0; table < 2; ++table)
      result.tables[table] = {fds[table], weight_offsets[table], fds[table],
                              scale_offsets[table], parameters.rows[table]};
    result.hash = parameters.view();
    result.window_positions = window;
    result.cache_rows = cache_rows;
    result.max_request_tokens = 1 << 16;
    result.io_threads = 2;
    result.queue_depth = 64;
    return result;
  }
};

bool verify_rows(const Fixture& fixture, const std::vector<std::int64_t>& hashes,
                 std::size_t table, std::uint64_t position, std::size_t count,
                 const std::vector<std::byte>& weight, const std::vector<std::byte>& scale) {
  for (std::size_t index = 0; index < count; ++index) {
    for (std::size_t column = 0; column < 24; ++column) {
      const auto row = static_cast<std::uint64_t>(
          hashes[((position + index) * 2 + table) * 24 + column]);
      const std::size_t at = index * 24 + column;
      for (std::size_t k = 0; k < 256; ++k)
        if (static_cast<std::uint8_t>(weight[at * 256 + k]) != weight_byte(table, row, k))
          return false;
      for (std::size_t k = 0; k < 8; ++k)
        if (static_cast<std::uint8_t>(scale[at * 8 + k]) != scale_byte(table, row, k))
          return false;
    }
  }
  (void)fixture;
  return true;
}

std::vector<v41::EngramIoPressure> g_pressures;
std::mutex g_pressure_mutex;
void record_pressure(void*, v41::EngramIoPressure pressure) noexcept {
  std::lock_guard lock(g_pressure_mutex);
  if (g_pressures.size() < g_pressures.capacity()) g_pressures.push_back(pressure);
}

}  // namespace

int main(int argc, char** argv) {
  const std::filesystem::path directory = argc > 1 ? argv[1] : std::filesystem::current_path();
  Fixture fixture;
  fixture.parameters = make_parameters(7);
  for (std::size_t table = 0; table < 2; ++table) {
    const auto path = directory / ("engram_rows_test_table" + std::to_string(table) + ".bin");
    const std::string error = write_table(path, table, fixture.parameters.rows[table],
                                          fixture.weight_offsets[table],
                                          &fixture.scale_offsets[table]);
    if (!error.empty()) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    fixture.fds[table] = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    std::filesystem::remove(path);  // the open descriptor keeps it alive
  }
  std::printf("tables rows=%llu,%llu\n",
              static_cast<unsigned long long>(fixture.parameters.rows[0]),
              static_cast<unsigned long long>(fixture.parameters.rows[1]));

  // ---- 1. hash twin ---------------------------------------------------------------
  std::mt19937_64 random(11);
  std::vector<std::int32_t> tokens(3000);
  for (auto& token : tokens) token = static_cast<std::int32_t>(random() % v41::engram_vocab);
  for (std::size_t index = 100; index < 400; ++index) tokens[index] = tokens[index % 7];  // repeats
  const auto expected = reference_hashes(fixture.parameters, tokens);
  {
    std::vector<std::int64_t> whole(tokens.size() * 48);
    check(v41::engram_hash_positions(fixture.parameters.view(), 0, {}, tokens, whole),
          "hash whole prompt");
    check(whole == expected, "hash twin equals the reference");
    // Split calls with explicit context, including the first positions.
    std::vector<std::int64_t> split(tokens.size() * 48);
    std::size_t position = 0;
    for (const std::size_t chunk : {1, 2, 1, 5, 64, 1, 700}) {
      const std::size_t context = std::min<std::size_t>(position, 3);
      std::span<const std::int32_t> ctx(tokens.data() + position - context, context);
      std::span<const std::int32_t> part(tokens.data() + position, chunk);
      check(v41::engram_hash_positions(fixture.parameters.view(), position, ctx, part,
                                       std::span<std::int64_t>(split.data() + position * 48, chunk * 48)),
            "hash split chunk");
      position += chunk;
    }
    check(std::equal(split.begin(), split.begin() + static_cast<std::ptrdiff_t>(position * 48),
                     expected.begin()),
          "hash split equals whole");
    std::string reason;
    std::vector<std::int64_t> one(48);
    check(!v41::engram_hash_positions(fixture.parameters.view(), 5, {}, {tokens.data(), 1}, one, &reason),
          "hash rejects a missing context");
    const std::int32_t bad = static_cast<std::int32_t>(v41::engram_vocab);
    check(!v41::engram_hash_positions(fixture.parameters.view(), 0, {}, {&bad, 1}, one, &reason),
          "hash rejects an out-of-vocabulary token");
  }

  // ---- 2. prompt + decode with the minimum cache (forces eviction) ----------------
  {
    const std::size_t window = 64;
    auto config = fixture.config(window, 2 * window * 48 + 64);
    std::string reason;
    g_pressures.reserve(1 << 20);
    config.pressure_hook = record_pressure;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open", reason);
    if (service == nullptr) return 1;
    std::vector<std::byte> weight(window * 24 * 256), scale(window * 24 * 8);
    const std::size_t prompt = 1000;
    std::vector<std::int64_t> service_hashes(10 * 48);
    g_allocations = 0;
    g_counting = true;
    check(service->submit(0, {}, {tokens.data(), prompt}, &reason), "submit prompt");
    // Layer-major consumer: per window, table 0 in 16-row spans, then table 1.
    bool rows_ok = true;
    for (std::size_t base = 0; base < prompt; base += window) {
      const std::size_t count = std::min(window, prompt - base);
      for (std::size_t table = 0; table < 2; ++table) {
        for (std::size_t span = 0; span < count; span += 16) {
          const std::size_t n = std::min<std::size_t>(16, count - span);
          if (!service->fill(table, base + span, n, weight.data(), scale.data(), &reason)) {
            check(false, "fill prompt", reason);
            rows_ok = false;
            break;
          }
          rows_ok = rows_ok && verify_rows(fixture, expected, table, base + span, n, weight, scale);
        }
        service->release(table, base + count);
      }
    }
    check(rows_ok, "prompt rows equal the table bytes");
    // Decode: one token per step, contiguous (append).
    for (std::size_t position = prompt; position < prompt + 200; ++position) {
      std::span<const std::int32_t> context(tokens.data() + position - 3, 3);
      check(service->submit(position, context, {tokens.data() + position, 1}, &reason),
            "submit decode");
      for (std::size_t table = 0; table < 2; ++table) {
        rows_ok = service->fill(table, position, 1, weight.data(), scale.data(), &reason) &&
                  verify_rows(fixture, expected, table, position, 1, weight, scale);
        if (!rows_ok) break;
      }
      if (!rows_ok) break;
    }
    check(rows_ok, "decode rows equal the table bytes");
    // Rollback: restart at an earlier position with its true context.
    const std::size_t rollback = 777;
    check(service->submit(rollback, {tokens.data() + rollback - 3, 3},
                          {tokens.data() + rollback, 300}, &reason),
          "submit rollback");
    for (std::size_t table = 0; table < 2; ++table) {
      check(service->fill(table, rollback, 64, weight.data(), scale.data(), &reason) &&
                verify_rows(fixture, expected, table, rollback, 64, weight, scale),
            "rollback rows");
    }
    check(service->hashes(rollback + 5, 10, service_hashes) &&
              std::equal(service_hashes.begin(), service_hashes.end(),
                         expected.begin() + static_cast<std::ptrdiff_t>((rollback + 5) * 48)),
          "service hashes() equal the reference");
    g_counting = false;
    check(g_allocations.load() == 0, "request path allocated",
          std::to_string(g_allocations.load()));
    const auto stats = service->stats();
    std::printf("stats refs=%llu hits=%llu reads=%llu ios=%llu bytes=%llu evictions=%llu "
                "restarts=%llu capacity_waits=%llu max_backlog=%llu\n",
                static_cast<unsigned long long>(stats.row_refs),
                static_cast<unsigned long long>(stats.cache_hits),
                static_cast<unsigned long long>(stats.row_reads),
                static_cast<unsigned long long>(stats.read_ios),
                static_cast<unsigned long long>(stats.read_bytes),
                static_cast<unsigned long long>(stats.evictions),
                static_cast<unsigned long long>(stats.window_restarts),
                static_cast<unsigned long long>(stats.planner_capacity_waits),
                static_cast<unsigned long long>(stats.max_backlog_rows));
    check(stats.row_refs == stats.cache_hits + stats.row_reads, "refs = hits + reads");
    check(stats.evictions > 0, "minimum cache evicted rows");
    check(stats.window_restarts == 1, "one rollback restart");
    check(stats.read_errors == 0, "no read errors");
    // Bad calls fail closed without disturbing the service.
    check(!service->fill(0, 0, 4, weight.data(), scale.data(), &reason), "fill before window");
    service->release(0, rollback + 64);
    check(!service->fill(0, rollback, 4, weight.data(), scale.data(), &reason),
          "fill of a released position");
    check(!service->fill(0, rollback + 299, 5, weight.data(), scale.data(), &reason),
          "fill beyond submitted tokens");
    check(!service->submit(10, {tokens.data(), 2}, {tokens.data() + 10, 1}, &reason),
          "submit with a short context");
    const auto wait_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (service->backlog_rows() != 0 && std::chrono::steady_clock::now() < wait_until)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto drained = service->stats();
    check(drained.read_ios == 2 * drained.row_reads, "two reads per row once drained");
    std::uint64_t latency_samples = 0;
    for (const auto count : drained.read_latency) latency_samples += count;
    check(latency_samples == drained.row_reads, "one latency sample per row read");
    service.reset();
    std::lock_guard lock(g_pressure_mutex);
    const bool saw_urgent = std::find(g_pressures.begin(), g_pressures.end(),
                                      v41::EngramIoPressure::urgent) != g_pressures.end();
    check(saw_urgent, "pressure hook reported urgent");
    check(!g_pressures.empty() && g_pressures.back() == v41::EngramIoPressure::idle,
          "pressure hook ends idle");
  }

  // ---- 2b. restart storm with the minimum cache: rollbacks while reads are in
  // flight leave unpinned in-flight rows, which exercises planner rollback.
  {
    const std::size_t window = 32;
    auto config = fixture.config(window, 2 * window * 48 + 64);
    config.io_threads = 1;
    config.queue_depth = 128;
    std::string reason;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open storm", reason);
    if (service != nullptr) {
      std::vector<std::byte> weight(window * 24 * 256), scale(window * 24 * 8);
      std::mt19937_64 pick(5);
      bool ok = true;
      for (int round = 0; round < 300 && ok; ++round) {
        const std::size_t position = pick() % 2500;
        const std::size_t context = std::min<std::size_t>(position, 3);
        const std::size_t count = 1 + pick() % 200;
        ok = service->submit(position, {tokens.data() + position - context, context},
                             {tokens.data() + position, count}, &reason);
        // Consume only a prefix sometimes, so the next submit restarts mid-flight.
        const std::size_t consume = round % 3 == 0 ? count : std::min<std::size_t>(count, 8);
        for (std::size_t first = 0; ok && first < consume; first += window) {
          const std::size_t n = std::min(window, consume - first);
          for (std::size_t table = 0; table < 2 && ok; ++table)
            ok = service->fill(table, position + first, n, weight.data(), scale.data(), &reason) &&
                 verify_rows(fixture, expected, table, position + first, n, weight, scale);
        }
      }
      check(ok, "restart storm rows", reason);
      const auto stats = service->stats();
      check(stats.row_refs == stats.cache_hits + stats.row_reads, "storm refs = hits + reads");
      check(stats.row_refs % 24 == 0, "storm refs are whole positions");
      check(stats.window_restarts >= 250, "storm restarted the window");
      std::printf("storm restarts=%llu refs=%llu reads=%llu capacity_waits=%llu evictions=%llu\n",
                  static_cast<unsigned long long>(stats.window_restarts),
                  static_cast<unsigned long long>(stats.row_refs),
                  static_cast<unsigned long long>(stats.row_reads),
                  static_cast<unsigned long long>(stats.planner_capacity_waits),
                  static_cast<unsigned long long>(stats.evictions));
    }
  }

  // ---- 2c. a consumer more than two windows ahead on one table fails at once
  // (instead of blocking forever); consuming the other table recovers.
  {
    const std::size_t window = 64;
    auto config = fixture.config(window, 2 * window * 48 + 64);
    std::string reason;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open order", reason);
    if (service != nullptr) {
      std::vector<std::byte> weight(window * 24 * 256), scale(window * 24 * 8);
      check(service->submit(0, {}, {tokens.data(), 1000}, &reason), "submit order");
      check(service->fill(0, 0, window, weight.data(), scale.data(), &reason) &&
                service->fill(0, window, window, weight.data(), scale.data(), &reason),
            "two windows ahead are allowed", reason);
      const auto start = std::chrono::steady_clock::now();
      check(!service->fill(0, 2 * window, window, weight.data(), scale.data(), &reason),
            "third window ahead fails");
      check(std::chrono::steady_clock::now() - start < std::chrono::seconds(1),
            "third window ahead fails without blocking");
      bool ok = true;
      for (std::size_t first = 0; ok && first < 2 * window; first += window)
        ok = service->fill(1, first, window, weight.data(), scale.data(), &reason) &&
             verify_rows(fixture, expected, 1, first, window, weight, scale);
      ok = ok && service->fill(0, 2 * window, window, weight.data(), scale.data(), &reason) &&
           verify_rows(fixture, expected, 0, 2 * window, window, weight, scale);
      check(ok, "order recovers after the other table is consumed", reason);
    }
  }

  // ---- 2d. long append-only sequence through a small token buffer (compaction)
  {
    const std::size_t window = 32;
    auto config = fixture.config(window, 2 * window * 48 + 64);
    config.max_request_tokens = 256;
    std::string reason;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open compaction", reason);
    if (service != nullptr) {
      std::vector<std::byte> weight(window * 24 * 256), scale(window * 24 * 8);
      const std::size_t prompt = 200;
      bool ok = service->submit(0, {}, {tokens.data(), prompt}, &reason);
      for (std::size_t first = 0; ok && first < prompt; first += window)
        for (std::size_t table = 0; ok && table < 2; ++table) {
          const std::size_t n = std::min(window, prompt - first);
          ok = service->fill(table, first, n, weight.data(), scale.data(), &reason) &&
               verify_rows(fixture, expected, table, first, n, weight, scale);
        }
      for (std::size_t position = prompt; ok && position < 1500; ++position) {
        ok = service->submit(position, {tokens.data() + position - 3, 3},
                             {tokens.data() + position, 1}, &reason);
        for (std::size_t table = 0; ok && table < 2; ++table)
          ok = service->fill(table, position, 1, weight.data(), scale.data(), &reason) &&
               verify_rows(fixture, expected, table, position, 1, weight, scale);
      }
      check(ok, "1,300 appended decode steps through a 256-token buffer", reason);
      std::vector<std::int64_t> recent(4 * 48);
      check(service->hashes(1496, 4, recent) &&
                std::equal(recent.begin(), recent.end(),
                           expected.begin() + static_cast<std::ptrdiff_t>(1496 * 48)),
            "hashes after compaction");
      check(service->stats().window_restarts == 0, "compaction never restarts");
    }
  }

  // ---- 2e. look-back sources: empty context (retained sequence), compressed IDs
  {
    const std::size_t window = 64;
    auto config = fixture.config(window, 2 * window * 48 + 64);
    std::string reason;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open context", reason);
    if (service != nullptr) {
      std::vector<std::byte> weight(window * 24 * 256), scale(window * 24 * 8);
      const auto consume = [&](std::size_t first, std::size_t count) {
        bool ok = true;
        for (std::size_t at = first; ok && at < first + count; at += window)
          for (std::size_t table = 0; ok && table < 2; ++table) {
            const std::size_t n = std::min(window, first + count - at);
            ok = service->fill(table, at, n, weight.data(), scale.data(), &reason) &&
                 verify_rows(fixture, expected, table, at, n, weight, scale);
          }
        return ok;
      };
      const auto compressed = [&](std::size_t at) {
        return static_cast<std::int64_t>(fixture.parameters.token_map[static_cast<std::size_t>(tokens[at])]);
      };
      // Prompt at 0 needs no context; decode appends with an empty context.
      bool ok = service->submit(0, {}, {tokens.data(), 300}, &reason) && consume(0, 300);
      for (std::size_t position = 300; ok && position < 340; ++position)
        ok = service->submit(position, {}, {tokens.data() + position, 1}, &reason) &&
             consume(position, 1);
      check(ok, "empty-context appends", reason);
      // Restart inside the retained sequence (a later turn rewinding 20 tokens).
      ok = service->submit(320, {}, {tokens.data() + 320, 200}, &reason) && consume(320, 200);
      check(ok, "empty-context restart inside the retained sequence", reason);
      check(!service->submit(2000, {}, {tokens.data() + 2000, 5}, &reason),
            "empty context outside the retained sequence fails");
      // Compressed look-back (state.engram.token_cache values) for any position.
      check(!service->submit_compressed(2900, {}, {tokens.data() + 2900, 50}, &reason),
            "compressed submit without a retained look-back fails");
      const std::array<std::int64_t, 3> at2900{compressed(2897), compressed(2898), compressed(2899)};
      ok = service->submit_compressed(2900, at2900, {tokens.data() + 2900, 50}, &reason) &&
           consume(2900, 50);
      check(ok, "compressed-context restart", reason);
      // A matching compressed look-back at the end appends; a different one restarts.
      const auto restarts = service->stats().window_restarts;
      const std::array<std::int64_t, 3> at2950{compressed(2947), compressed(2948), compressed(2949)};
      ok = service->submit_compressed(2950, at2950, {tokens.data() + 2950, 30}, &reason) &&
           consume(2950, 30);
      check(ok && service->stats().window_restarts == restarts, "compressed-context append", reason);
      const std::array<std::int64_t, 3> other{at2950[0], at2950[1], at2950[2] + 1};
      check(service->submit_compressed(2980, other, {tokens.data() + 2980, 1}, &reason) &&
                service->stats().window_restarts == restarts + 1,
            "a different compressed look-back restarts", reason);
      const std::array<std::int64_t, 3> bad{static_cast<std::int64_t>(1) << 40, 0, 0};
      check(!service->submit_compressed(10, bad, {tokens.data() + 10, 1}, &reason),
            "compressed ID out of range fails");
      check(service->stats().read_errors == 0, "context section read errors");
    }
  }

  // ---- 3. large window, dedup-heavy prompt, both tables planned before consumption
  {
    auto config = fixture.config(4096, 2 * 4096 * 48 + 256);
    std::string reason;
    auto service = v41::EngramRowService::open(config, &reason);
    check(service != nullptr, "open large", reason);
    if (service != nullptr) {
      check(service->submit(0, {}, tokens, &reason), "submit 3000");
      std::vector<std::byte> weight(3000 * 24 * 256), scale(3000 * 24 * 8);
      bool ok = true;
      for (std::size_t table = 0; table < 2 && ok; ++table)
        ok = service->fill(table, 0, 3000, weight.data(), scale.data(), &reason) &&
             verify_rows(fixture, expected, table, 0, 3000, weight, scale);
      check(ok, "whole-prompt fills", reason);
      const auto stats = service->stats();
      check(stats.cache_hits > 0 && stats.row_refs == 3000 * 48, "dedup hits on repeats");
    }
  }

  // ---- 4. open() fails closed ----------------------------------------------------
  {
    std::string reason;
    auto config = fixture.config(64, 2 * 64 * 48 + 64);
    auto small = config;
    small.cache_rows = 2 * 64 * 48 - 1;
    check(v41::EngramRowService::open(small, &reason) == nullptr, "cache below two windows");
    auto extent = config;
    extent.tables[1].rows += 1;
    check(v41::EngramRowService::open(extent, &reason) == nullptr, "table extent beyond file");
    auto bad_fd = config;
    bad_fd.tables[0].weight_fd = -1;
    check(v41::EngramRowService::open(bad_fd, &reason) == nullptr, "invalid weight descriptor");
    auto bad_scale = config;
    bad_scale.tables[1].scale_fd = -1;
    check(v41::EngramRowService::open(bad_scale, &reason) == nullptr, "invalid scale descriptor");
    auto overlap = config;
    overlap.tables[0].scale_offset = overlap.tables[0].weight_offset + 256;
    check(v41::EngramRowService::open(overlap, &reason) == nullptr, "overlapping tensors");
    auto shapes = config;
    shapes.hash.primes = shapes.hash.primes.first(47);
    check(v41::EngramRowService::open(shapes, &reason) == nullptr, "hash parameter shape");
  }

  // ---- 5. Rule H1 line for the production configuration --------------------------
  {
    v41::EngramRowServiceConfig production;
    const std::size_t bytes = v41::EngramRowService::memory_bytes(production);
    std::printf("production memory_bytes=%zu (%.3f GB)\n", bytes, bytes / 1e9);
    check(bytes <= 1'100'000'000, "production footprint within the 1.1 GB Rule H line");
  }

  std::printf("%s failures=%d\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}

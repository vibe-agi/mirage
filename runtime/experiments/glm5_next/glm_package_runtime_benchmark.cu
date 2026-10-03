#include "glm5_next_plugin.cuh"
#include "mirage/package_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using mirage::experiments::glm5_next::experts;
using mirage::experiments::glm5_next::expert_stored_bytes;
using mirage::experiments::glm5_next::top_k;

struct Sample {
  std::size_t round;
  std::array<std::uint32_t, top_k> ids;
  double acquire_ms;
  double io_ms;
  double cpu_ms;
  std::array<double, top_k> block_complete_ms;
};

std::uint64_t parse_unsigned(const char* raw, const char* name) {
  char* end = nullptr;
  const auto value = std::strtoull(raw, &end, 10);
  if (end == raw || *end != '\0') {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return value;
}

double thread_cpu_ms(const timespec value) {
  return static_cast<double>(value.tv_sec) * 1'000.0 +
         static_cast<double>(value.tv_nsec) / 1'000'000.0;
}

std::array<std::uint32_t, top_k> next_set(
    std::mt19937_64& random,
    const std::array<std::uint32_t, top_k>& previous) {
  std::array<bool, experts> excluded{};
  for (const auto id : previous) excluded[id] = true;
  std::vector<std::uint32_t> candidates;
  candidates.reserve(experts - top_k);
  for (std::uint32_t id = 0; id < experts; ++id) {
    if (!excluded[id]) candidates.push_back(id);
  }
  std::shuffle(candidates.begin(), candidates.end(), random);
  std::array<std::uint32_t, top_k> result{};
  std::copy_n(candidates.begin(), top_k, result.begin());
  return result;
}

std::vector<mirage::ExpertKey> demand_for(
    const std::array<std::uint32_t, top_k>& ids) {
  std::vector<mirage::ExpertKey> result;
  result.reserve(top_k);
  for (const auto id : ids) result.push_back(mirage::ExpertKey{3, id});
  return result;
}

Sample measure(mirage::PackageRuntime& runtime,
               const std::array<std::uint32_t, top_k>& ids,
               const std::size_t round) {
  const auto demand = demand_for(ids);
  timespec cpu_start{};
  timespec cpu_stop{};
  if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_start) != 0) {
    throw std::runtime_error("clock_gettime start failed");
  }
  const auto started = std::chrono::steady_clock::now();
  auto lease = runtime.acquire_set(demand);
  const auto stopped = std::chrono::steady_clock::now();
  if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cpu_stop) != 0) {
    throw std::runtime_error("clock_gettime stop failed");
  }
  const auto metrics = lease.metrics();
  const auto reads = lease.read_metrics();
  if (lease.experts().size() != top_k || metrics.filesystem_reads != top_k ||
      reads.size() != top_k) {
    throw std::runtime_error("benchmark Demand Set was not an all-cold Top-8");
  }
  std::array<double, top_k> block_ms{};
  for (std::size_t index = 0; index < reads.size(); ++index) {
    block_ms[index] = static_cast<double>(reads[index].latency_ns) / 1'000'000.0;
  }
  lease.release();
  return Sample{
      round,
      ids,
      std::chrono::duration<double, std::milli>(stopped - started).count(),
      static_cast<double>(metrics.io_elapsed_ns) / 1'000'000.0,
      thread_cpu_ms(cpu_stop) - thread_cpu_ms(cpu_start),
      block_ms};
}

double percentile(std::vector<double> values, const double quantile) {
  std::sort(values.begin(), values.end());
  const auto rank = quantile * static_cast<double>(values.size() - 1);
  const auto lower = static_cast<std::size_t>(std::floor(rank));
  const auto upper = static_cast<std::size_t>(std::ceil(rank));
  const auto fraction = rank - static_cast<double>(lower);
  return values[lower] * (1.0 - fraction) + values[upper] * fraction;
}

void print_ids(const std::array<std::uint32_t, top_k>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    std::cout << (index == 0 ? "" : ",") << values[index];
  }
  std::cout << ']';
}

void print_doubles(const std::array<double, top_k>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    std::cout << (index == 0 ? "" : ",") << values[index];
  }
  std::cout << ']';
}

void print_samples(const std::vector<Sample>& values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto& sample = values[index];
    std::cout << (index == 0 ? "" : ",") << "{\"round\":" << sample.round
              << ",\"ids\":";
    print_ids(sample.ids);
    std::cout << ",\"acquire_ms\":" << sample.acquire_ms
              << ",\"io_ms\":" << sample.io_ms
              << ",\"cpu_ms\":" << sample.cpu_ms
              << ",\"block_complete_ms\":";
    print_doubles(sample.block_complete_ms);
    std::cout << '}';
  }
  std::cout << ']';
}

void print_summary(const std::vector<Sample>& samples) {
  std::vector<double> io;
  std::vector<double> acquire;
  std::vector<double> cpu;
  io.reserve(samples.size());
  acquire.reserve(samples.size());
  cpu.reserve(samples.size());
  for (const auto& sample : samples) {
    io.push_back(sample.io_ms);
    acquire.push_back(sample.acquire_ms);
    cpu.push_back(sample.cpu_ms);
  }
  std::cout << "{\"io_p50_ms\":" << percentile(io, 0.50)
            << ",\"io_p95_ms\":" << percentile(io, 0.95)
            << ",\"io_max_ms\":" << *std::max_element(io.begin(), io.end())
            << ",\"acquire_p50_ms\":" << percentile(acquire, 0.50)
            << ",\"acquire_p95_ms\":" << percentile(acquire, 0.95)
            << ",\"cpu_p50_ms\":" << percentile(cpu, 0.50) << '}';
}

}  // namespace

int main(int argc, char** argv) {
  using mirage::experiments::glm5_next::kernel_plugin;
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: mirage_glm_package_runtime_benchmark "
                 "SYNC_ACTIVATION URING_ACTIVATION ROUNDS SEED "
                 "[random|sweep|fixed]\n";
    return EXIT_FAILURE;
  }
  try {
    const auto rounds = parse_unsigned(argv[3], "rounds");
    const auto seed = parse_unsigned(argv[4], "seed");
    const std::string selection = argc == 6 ? argv[5] : "random";
    if (rounds < 2 || rounds > 10'000) {
      throw std::invalid_argument("rounds must be in [2,10000]");
    }
    if (selection != "random" && selection != "sweep" &&
        selection != "fixed") {
      throw std::invalid_argument("selection must be random, sweep, or fixed");
    }
    if (selection == "sweep" && rounds != experts / top_k) {
      throw std::invalid_argument("sweep requires exactly experts/top_k rounds");
    }
    mirage::KernelRegistry kernels;
    kernels.register_plugin(kernel_plugin());
    if (selection == "fixed") {
      const std::array<std::uint32_t, top_k> fixed_ids{
          108, 111, 53, 239, 94, 46, 169, 75};
      std::vector<Sample> synchronous_samples;
      std::vector<Sample> io_uring_samples;
      bool synchronous_fixed_files = false;
      bool synchronous_fixed_buffers = false;
      bool io_uring_fixed_files = false;
      bool io_uring_fixed_buffers = false;
      synchronous_samples.reserve(rounds);
      io_uring_samples.reserve(rounds);
      for (std::size_t round = 0; round < rounds; ++round) {
        const auto run_sync = [&] {
          auto runtime = mirage::PackageRuntime::activate(argv[1], kernels);
          runtime->wait_prewarm();  // keep the former synchronous-prewarm semantics
          const auto state = runtime->snapshot();
          synchronous_fixed_files = state.fixed_files;
          synchronous_fixed_buffers = state.fixed_buffers;
          synchronous_samples.push_back(measure(*runtime, fixed_ids, round));
        };
        const auto run_uring = [&] {
          auto runtime = mirage::PackageRuntime::activate(argv[2], kernels);
          runtime->wait_prewarm();
          const auto state = runtime->snapshot();
          io_uring_fixed_files = state.fixed_files;
          io_uring_fixed_buffers = state.fixed_buffers;
          io_uring_samples.push_back(measure(*runtime, fixed_ids, round));
        };
        if (round % 2 == 0) {
          run_sync();
          run_uring();
        } else {
          run_uring();
          run_sync();
        }
      }
      std::cout << std::setprecision(9)
                << "{\"schema_version\":1,\"rounds\":" << rounds
                << ",\"seed\":" << seed
                << ",\"bytes_per_demand\":"
                << top_k * expert_stored_bytes
                << ",\"warmup_sets\":0,\"selection\":\"fixed\","
                   "\"order\":\"alternating\",\"sync\":{"
                   "\"fixed_files\":"
                << (synchronous_fixed_files ? "true" : "false")
                << ",\"fixed_buffers\":"
                << (synchronous_fixed_buffers ? "true" : "false")
                << ",\"total_reads\":"
                << rounds * top_k << ",\"summary\":";
      print_summary(synchronous_samples);
      std::cout << ",\"samples\":";
      print_samples(synchronous_samples);
      std::cout << "},\"io_uring\":{\"fixed_files\":"
                << (io_uring_fixed_files ? "true" : "false")
                << ",\"fixed_buffers\":"
                << (io_uring_fixed_buffers ? "true" : "false")
                << ",\"total_reads\":"
                << rounds * top_k << ",\"summary\":";
      print_summary(io_uring_samples);
      std::cout << ",\"samples\":";
      print_samples(io_uring_samples);
      std::cout << "}}\n";
      return EXIT_SUCCESS;
    }
    auto synchronous = mirage::PackageRuntime::activate(argv[1], kernels);
    auto io_uring = mirage::PackageRuntime::activate(argv[2], kernels);
    synchronous->wait_prewarm();
    io_uring->wait_prewarm();
    std::mt19937_64 random(seed);
    std::vector<std::array<std::uint32_t, top_k>> demand_sets;
    demand_sets.reserve(rounds);
    std::size_t warmup_sets = 0;
    if (selection == "random") {
      std::array<std::uint32_t, top_k> previous{};
      std::iota(previous.begin(), previous.end(), 0);
      const auto warmup = next_set(random, previous);
      {
        auto lease = synchronous->acquire_set(demand_for(warmup));
      }
      {
        auto lease = io_uring->acquire_set(demand_for(warmup));
      }
      previous = warmup;
      warmup_sets = 1;
      for (std::size_t round = 0; round < rounds; ++round) {
        const auto ids = next_set(random, previous);
        demand_sets.push_back(ids);
        previous = ids;
      }
    } else {
      std::vector<std::uint32_t> permutation(experts);
      std::iota(permutation.begin(), permutation.end(), 0);
      std::shuffle(permutation.begin(), permutation.end(), random);
      for (std::size_t round = 0; round < rounds; ++round) {
        std::array<std::uint32_t, top_k> ids{};
        std::copy_n(permutation.begin() + round * top_k, top_k, ids.begin());
        demand_sets.push_back(ids);
      }
    }

    std::vector<Sample> synchronous_samples;
    std::vector<Sample> io_uring_samples;
    synchronous_samples.reserve(rounds);
    io_uring_samples.reserve(rounds);
    for (std::size_t round = 0; round < rounds; ++round) {
      const auto& ids = demand_sets[round];
      if (round % 2 == 0) {
        synchronous_samples.push_back(measure(*synchronous, ids, round));
        io_uring_samples.push_back(measure(*io_uring, ids, round));
      } else {
        io_uring_samples.push_back(measure(*io_uring, ids, round));
        synchronous_samples.push_back(measure(*synchronous, ids, round));
      }
    }

    const auto sync_state = synchronous->snapshot();
    const auto uring_state = io_uring->snapshot();
    std::cout << std::setprecision(9)
              << "{\"schema_version\":1,\"rounds\":" << rounds
              << ",\"seed\":" << seed
              << ",\"bytes_per_demand\":"
              << top_k * sync_state.arena_slot_bytes
              << ",\"warmup_sets\":" << warmup_sets
              << ",\"selection\":\"" << selection
              << "\",\"order\":\"alternating\","
                 "\"sync\":{\"fixed_files\":false,"
                 "\"fixed_buffers\":false,\"total_reads\":"
              << sync_state.filesystem_reads << ",\"summary\":";
    print_summary(synchronous_samples);
    std::cout << ",\"samples\":";
    print_samples(synchronous_samples);
    std::cout << "},\"io_uring\":{\"fixed_files\":"
              << (uring_state.fixed_files ? "true" : "false")
              << ",\"fixed_buffers\":"
              << (uring_state.fixed_buffers ? "true" : "false")
              << ",\"total_reads\":" << uring_state.filesystem_reads
              << ",\"summary\":";
    print_summary(io_uring_samples);
    std::cout << ",\"samples\":";
    print_samples(io_uring_samples);
    std::cout << "}}\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "mirage_glm_package_runtime_benchmark: " << error.what()
              << '\n';
    return EXIT_FAILURE;
  }
}

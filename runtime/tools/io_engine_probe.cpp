// CPU-only probe of the production Expert I/O engines on a real pack.
//
//   mirage_io_engine_probe PACK BLOCK_BYTES BATCH ROUNDS direct-pread|io-uring-direct [SEED]
//
// Reads ROUNDS batches of BATCH distinct, block-aligned blocks (the demand wave
// of one acquire_set) with O_DIRECT into a plain aligned host buffer, through
// the same create_io_engine/submit/reap the Expert store's I/O thread uses,
// and prints one JSON line of batch latencies. No CUDA context, Catalog or
// Plugin is created, so it runs in a CPU-only container; io-uring-direct
// additionally proves that the container admits io_uring_setup and
// IORING_REGISTER_FILES (fixed files, no fixed buffers).

#include "io_engine.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace d = mirage::detail;

std::uint64_t parse(const char* raw, const char* name) {
  char* end = nullptr;
  errno = 0;
  const auto value = std::strtoull(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0') {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return value;
}

double percentile(std::vector<std::uint64_t> values, const double fraction) {
  std::sort(values.begin(), values.end());
  const auto index = static_cast<std::size_t>(
      fraction * static_cast<double>(values.size() - 1) + 0.5);
  return static_cast<double>(values[index]) / 1e6;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "usage: mirage_io_engine_probe PACK BLOCK_BYTES BATCH ROUNDS "
                 "direct-pread|io-uring-direct [SEED]\n";
    return 2;
  }
  void* arena = nullptr;
  try {
    const std::string path = argv[1];
    const auto block = parse(argv[2], "BLOCK_BYTES");
    const auto batch = parse(argv[3], "BATCH");
    const auto rounds = parse(argv[4], "ROUNDS");
    const std::string_view mode = argv[5];
    const auto seed = argc == 7 ? parse(argv[6], "SEED") : 1;
    if (block == 0 || block % 4096 != 0 || batch == 0 || batch > 256 ||
        rounds == 0 || rounds > 100'000 ||
        (mode != "direct-pread" && mode != "io-uring-direct")) {
      throw std::invalid_argument(
          "BLOCK_BYTES must be a 4 KiB multiple, BATCH 1..256, ROUNDS 1..100000");
    }
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (descriptor < 0) {
      throw std::runtime_error("open O_DIRECT: " + std::string(std::strerror(errno)));
    }
    d::UniqueFd retained(descriptor);
    struct stat status {};
    if (::fstat(descriptor, &status) != 0 || !S_ISREG(status.st_mode)) {
      throw std::runtime_error("pack is not a regular file");
    }
    const auto blocks = static_cast<std::uint64_t>(status.st_size) / block;
    if (blocks < batch) throw std::runtime_error("pack has fewer blocks than BATCH");

    std::vector<d::BoundPackage> packages;
    packages.push_back({"probe", "probe", "", path,
                        static_cast<std::uint64_t>(status.st_size),
                        std::move(retained)});
    const bool uring = mode == "io-uring-direct";
    const d::ActivationSettings settings{
        static_cast<std::size_t>(batch), 1, static_cast<std::size_t>(batch), 0,
        uring ? d::IoMode::io_uring_direct : d::IoMode::direct_pread, uring,
        d::BufferRegistration::disabled, d::FaultIntegrity::retained_fd};
    const auto arena_bytes = static_cast<std::size_t>(batch * block);
    arena = std::aligned_alloc(4096, arena_bytes);
    if (arena == nullptr) throw std::runtime_error("arena allocation failed");
    auto engine = d::create_io_engine(settings, packages, arena, arena_bytes,
                                      static_cast<std::size_t>(batch));

    std::mt19937_64 random(seed);
    std::uniform_int_distribution<std::uint64_t> pick(0, blocks - 1);
    std::vector<d::ReadRequest> requests(batch);
    std::vector<d::ReadCompletion> completions(batch);
    std::vector<std::uint64_t> elapsed;
    elapsed.reserve(rounds);
    std::uint64_t bytes = 0;
    for (std::uint64_t round = 0; round < rounds; ++round) {
      std::set<std::uint64_t> chosen;
      while (chosen.size() < batch) chosen.insert(pick(random));
      std::size_t slot = 0;
      for (const auto index : chosen) {
        requests[slot] = {0, index * block, static_cast<std::size_t>(block),
                          static_cast<std::byte*>(arena) + slot * block, slot + 1};
        ++slot;
      }
      const auto started = std::chrono::steady_clock::now();
      engine->submit(requests);
      std::size_t done = 0;
      while (done < batch) {
        const auto count = engine->reap(std::span(completions).subspan(done), true);
        for (std::size_t index = done; index < done + count; ++index) {
          if (completions[index].error_number != 0 ||
              completions[index].result_bytes != static_cast<std::int64_t>(block)) {
            throw std::runtime_error("short or failed read: errno " +
                                     std::to_string(completions[index].error_number));
          }
        }
        done += count;
      }
      elapsed.push_back(static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - started)
              .count()));
      bytes += batch * block;
    }
    std::uint64_t total = 0;
    for (const auto value : elapsed) total += value;
    std::cout << "{\"mode\":\"" << mode << "\",\"fixed_files\":"
              << (engine->fixed_files() ? "true" : "false")
              << ",\"fixed_buffers\":" << (engine->fixed_buffers() ? "true" : "false")
              << ",\"block_bytes\":" << block << ",\"batch\":" << batch
              << ",\"rounds\":" << rounds << ",\"pack_blocks\":" << blocks
              << ",\"batch_ms_p50\":" << percentile(elapsed, 0.5)
              << ",\"batch_ms_p90\":" << percentile(elapsed, 0.9)
              << ",\"block_ms_mean\":"
              << static_cast<double>(total) / 1e6 / static_cast<double>(rounds * batch)
              << ",\"gb_per_s\":" << static_cast<double>(bytes) / static_cast<double>(total)
              << "}\n";
    engine.reset();
    std::free(arena);
    return 0;
  } catch (const std::exception& error) {
    std::free(arena);
    std::cerr << "io engine probe failed: " << error.what() << '\n';
    return 1;
  }
}

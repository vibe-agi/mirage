// Execute both exact source-built hash exports against the original 8+3 oracle
// vectors. No model, service, shards, runtime-linked replacement kernels or new
// hashing oracle. Source-mode embedding binds complete cubin bytes and names.
#include "deepseek_v41_ffn_engram_hash.hpp"
#include "engram_hash_fixture.hpp"
#include <cuda.h>

#include <iostream>

namespace e = mirage::backends::deepseek_v41_ffn::embedded;
namespace f = mirage::backends::deepseek_v41_ffn::tests;
namespace {

void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(result, &message);
  throw std::runtime_error(std::string(operation) + ": " + (message ? message : "CUDA error"));
}

struct Context {
  CUdevice device{};
  CUcontext context{};
  Context() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
    check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
  }
  ~Context() { if (context) cuDevicePrimaryCtxRelease(device); }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
};

struct Module {
  CUmodule module{};
  Module() { check(cuModuleLoadData(&module, e::engram_hash_cubin), "cuModuleLoadData"); }
  ~Module() { if (module) cuModuleUnload(module); }
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
};

struct Buffer {
  CUdeviceptr pointer{};
  std::size_t bytes;
  explicit Buffer(std::size_t size) : bytes(size) { check(cuMemAlloc(&pointer, bytes), "cuMemAlloc"); }
  ~Buffer() { if (pointer) cuMemFree(pointer); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  template <class T> void upload(const std::vector<T>& data) {
    if (data.size() * sizeof(T) != bytes) throw std::runtime_error("device upload size mismatch");
    check(cuMemcpyHtoD(pointer, data.data(), bytes), "cuMemcpyHtoD");
  }
  template <class T> std::vector<T> read() const {
    std::vector<T> data(bytes / sizeof(T));
    check(cuMemcpyDtoH(data.data(), pointer, bytes), "cuMemcpyDtoH");
    return data;
  }
};

}  // namespace

int main(int argc, char** argv) try {
  std::filesystem::path fixture_path, summary_path;
  bool negative = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument(argv[i]);
    if (argument.starts_with("--fixture=")) fixture_path = argument.substr(10);
    else if (argument.starts_with("--summary=")) summary_path = argument.substr(10);
    else if (argument == "--negative") negative = true;
    else throw std::runtime_error("unknown argument: " + argument);
  }
  if (fixture_path.empty())
    throw std::runtime_error("usage: engram_hash_driver_test --fixture=DIR [--summary=FILE] [--negative]");
  auto fixture = f::load_hash_fixture(fixture_path);  // Every original file size/SHA, before CUDA.
  const auto cubin_sha = f::sha256_hex({e::engram_hash_cubin, e::engram_hash_cubin + sizeof(e::engram_hash_cubin)});
  if (cubin_sha != e::engram_hash_cubin_sha256) throw std::runtime_error("embedded cubin SHA-256 mismatch");
  // Deliberately perturb a loaded reference to prove the gate detects wrong results.
  // Normal mode always compares the exact original frozen oracle vectors.
  if (negative) fixture.calls[0].expected_hashes[0] ^= 1;

  Context context;
  Module module;
  CUfunction update{}, hash{};
  check(cuModuleGetFunction(&update, module.module, e::engram_update_cache_entry), "update_cache cuModuleGetFunction");
  check(cuModuleGetFunction(&hash, module.module, e::engram_hash_ngrams_entry), "hash_ngrams cuModuleGetFunction");
  check(cuFuncLoad(update), "update_cache cuFuncLoad");
  check(cuFuncLoad(hash), "hash_ngrams cuFuncLoad");

  Buffer token_map(fixture.token_map.size() * sizeof(std::int32_t)); token_map.upload(fixture.token_map);
  Buffer primes(fixture.primes.size() * sizeof(std::int64_t)); primes.upload(fixture.primes);
  Buffer offsets(fixture.offsets.size() * sizeof(std::int64_t)); offsets.upload(fixture.offsets);
  Buffer multipliers(fixture.multipliers.size() * sizeof(std::int64_t)); multipliers.upload(fixture.multipliers);
  constexpr std::int64_t guard = 0x5a5aa5a55a5aa5a5;
  constexpr int capacity = 32;
  std::vector<std::int64_t> expected_cache(capacity + 2, guard);
  Buffer cache(expected_cache.size() * sizeof(std::int64_t)); cache.upload(expected_cache);
  std::size_t hash_mismatches = 0, cache_mismatches = 0, guard_violations = 0;
  std::size_t update_launches = 0, hash_launches = 0, hash_values = 0, cache_values = 0, cases = 0;

  for (const auto& call : fixture.calls) {
    int start = call.start, count = static_cast<int>(call.ids.size());
    if (count <= 0 || start < 0 || start + count > capacity)
      throw std::runtime_error("invalid or empty bounded hash call");
    Buffer ids(call.ids.size() * sizeof(std::int64_t)); ids.upload(call.ids);
    Buffer mask(call.mask.size()); mask.upload(call.mask);
    std::vector<std::int64_t> output_guard(call.expected_hashes.size() + 2, guard);
    Buffer output(output_guard.size() * sizeof(std::int64_t)); output.upload(output_guard);
    auto cache_data = cache.pointer + sizeof(std::int64_t);
    auto output_data = output.pointer + sizeof(std::int64_t);
    std::int64_t pad = 2;
    // Exact consuming ABI: six update arguments; eight hash arguments.
    void* update_args[]{&ids.pointer, &mask.pointer, &token_map.pointer, &cache_data, &start, &count};
    check(cuLaunchKernel(update, 1, 1, 1, 32, 1, 1, 0, nullptr, update_args, nullptr), "update_cache cuLaunchKernel");
    ++update_launches;
    void* hash_args[]{&cache_data, &primes.pointer, &offsets.pointer, &multipliers.pointer,
                      &pad, &start, &count, &output_data};
    check(cuLaunchKernel(hash, count, 2, 1, 32, 1, 1, 0, nullptr, hash_args, nullptr), "hash_ngrams cuLaunchKernel");
    ++hash_launches;
    check(cuCtxSynchronize(), "hash call cuCtxSynchronize");
    const auto actual_hashes = output.read<std::int64_t>();
    const auto actual_cache = cache.read<std::int64_t>();
    for (std::size_t i = 0; i < call.expected_hashes.size(); ++i) {
      hash_mismatches += actual_hashes[i + 1] != call.expected_hashes[i];
      ++hash_values;
    }
    // Independent expected update state, preserving prior-call cache and unwritten slots.
    for (int i = 0; i < count; ++i)
      expected_cache[start + i + 1] = call.mask[i] ? fixture.token_map[call.ids[i]] : -1;
    for (int i = 1; i <= capacity; ++i) {
      cache_mismatches += actual_cache[i] != expected_cache[i];
      ++cache_values;
    }
    guard_violations += actual_hashes.front() != guard;
    guard_violations += actual_hashes.back() != guard;
    guard_violations += actual_cache.front() != guard;
    guard_violations += actual_cache.back() != guard;
    ++cases;
  }
  const bool passed = cases == 2 && update_launches == 2 && hash_launches == 2 &&
      hash_values == 528 && cache_values == 64 && hash_mismatches == 0 &&
      cache_mismatches == 0 && guard_violations == 0;
  std::string summary = "{\"schema\":\"mirage.v41.engram-hash-driver-test.v1\",\"skipped\":false,\"passed\":";
  summary += passed ? "true" : "false";
  summary += ",\"negative_reference\":" + std::string(negative ? "true" : "false");
  summary += ",\"cubin_sha256\":\"" + cubin_sha + "\",\"update_cache_entry\":\"" + e::engram_update_cache_entry +
             "\",\"hash_ngrams_entry\":\"" + e::engram_hash_ngrams_entry + "\"";
  summary += ",\"module_load_count\":1,\"function_load_count\":2,\"cases\":" + std::to_string(cases) +
             ",\"update_cache_launches\":" + std::to_string(update_launches) +
             ",\"hash_ngrams_launches\":" + std::to_string(hash_launches) +
             ",\"executed_kernel_count\":" + std::to_string(update_launches + hash_launches) +
             ",\"hash_values_checked\":" + std::to_string(hash_values) +
             ",\"cache_values_checked\":" + std::to_string(cache_values) +
             ",\"guard_checks\":8,\"hash_mismatches\":" + std::to_string(hash_mismatches) +
             ",\"cache_mismatches\":" + std::to_string(cache_mismatches) +
             ",\"guard_violations\":" + std::to_string(guard_violations) + ",\"fixture_sha256\":{";
  for (std::size_t i = 0; i < f::hash_fixture_artifacts.size(); ++i) {
    const auto& artifact = f::hash_fixture_artifacts[i];
    if (i) summary += ',';
    summary += "\"" + std::string(artifact.name) + "\":\"" + artifact.sha256 + "\"";
  }
  summary += "}}\n";
  if (!summary_path.empty()) {
    std::ofstream file(summary_path);
    if (!file || !(file << summary)) throw std::runtime_error("cannot write summary: " + summary_path.string());
  }
  std::cout << summary;
  return passed ? 0 : 2;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}

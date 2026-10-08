#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

template <typename T>
std::vector<T> read_file(const std::filesystem::path& path, std::size_t count) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || static_cast<std::size_t>(stream.tellg()) != count * sizeof(T)) {
    throw std::runtime_error("unexpected input size: " + path.string());
  }
  std::vector<T> value(count);
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(value.data()), count * sizeof(T))) {
    throw std::runtime_error("short input: " + path.string());
  }
  return value;
}

__global__ void update_cache(const std::int64_t* ids, const std::uint8_t* mask,
                             const std::int32_t* token_map, std::int64_t* cache,
                             int start, int count) {
  const int index = static_cast<int>(threadIdx.x);
  if (index < count) {
    cache[start + index] = mask[index] ? token_map[ids[index]] : -1;
  }
}

__global__ void hash_ngrams(const std::int64_t* cache, const std::int64_t* primes,
                            const std::int64_t* offsets,
                            const std::int64_t* multipliers, std::int64_t pad,
                            int start, int count, std::int64_t* output) {
  const int column = static_cast<int>(threadIdx.x);
  const int token = static_cast<int>(blockIdx.x);
  const int layer = static_cast<int>(blockIdx.y);
  if (token >= count || layer >= 2 || column >= 24) return;
  const int position = start + token;
  std::int64_t values[4];
  bool blocked = false;
  for (int shift = 0; shift < 4; ++shift) {
    const int source_position = position > shift ? position - shift : 0;
    const std::int64_t source = cache[source_position];
    blocked = blocked || position < shift || source == -1;
    values[shift] = blocked ? pad : source;
  }
  const int ngram = column / 8 + 1;
  std::int64_t rolling = values[0] * multipliers[layer * 4];
  for (int shift = 1; shift <= ngram; ++shift) {
    rolling ^= values[shift] * multipliers[layer * 4 + shift];
  }
  const int table = layer * 24 + column;
  output[(token * 2 + layer) * 24 + column] =
      rolling % primes[table] + offsets[table];
}

template <typename T>
T* allocate(std::size_t count) {
  T* result = nullptr;
  check(cudaMalloc(&result, count * sizeof(T)), "cudaMalloc");
  return result;
}

template <typename T>
void upload(T* target, const std::vector<T>& source) {
  check(cudaMemcpy(target, source.data(), source.size() * sizeof(T), cudaMemcpyHostToDevice),
        "cudaMemcpy H2D");
}

bool run_call(const std::filesystem::path& root, const char* prefix, int start,
              int count, const std::int32_t* token_map, std::int64_t* cache,
              const std::int64_t* primes, const std::int64_t* offsets,
              const std::int64_t* multipliers, std::int64_t pad) {
  const auto ids = read_file<std::int64_t>(root / (std::string(prefix) + "_ids.i64"), count);
  const auto mask = read_file<std::uint8_t>(root / (std::string(prefix) + "_mask.u8"), count);
  const auto expected = read_file<std::int64_t>(
      root / (std::string(prefix) + "_hashes.i64"), count * 2 * 24);
  auto* device_ids = allocate<std::int64_t>(count);
  auto* device_mask = allocate<std::uint8_t>(count);
  auto* device_output = allocate<std::int64_t>(expected.size());
  upload(device_ids, ids);
  upload(device_mask, mask);
  update_cache<<<1, 32>>>(device_ids, device_mask, token_map, cache, start, count);
  hash_ngrams<<<dim3(count, 2), 32>>>(cache, primes, offsets, multipliers, pad,
                                     start, count, device_output);
  check(cudaGetLastError(), "Engram hash kernels");
  std::vector<std::int64_t> actual(expected.size());
  check(cudaMemcpy(actual.data(), device_output, actual.size() * sizeof(std::int64_t),
                   cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
  cudaFree(device_output);
  cudaFree(device_mask);
  cudaFree(device_ids);
  std::size_t differences = 0;
  for (std::size_t index = 0; index < actual.size(); ++index) differences += actual[index] != expected[index];
  std::cout << prefix << "_different_elements=" << differences << '\n';
  return differences == 0;
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: official_engram_hash_native PACKAGE PAD_ID");
  const std::filesystem::path root(argv[1]);
  const auto token_map = read_file<std::int32_t>(root / "token_map.i32", 129280);
  const auto primes = read_file<std::int64_t>(root / "primes.i64", 2 * 3 * 8);
  const auto offsets = read_file<std::int64_t>(root / "offsets.i64", 2 * 24);
  const auto multipliers = read_file<std::int64_t>(root / "multipliers.i64", 2 * 4);
  auto* device_token_map = allocate<std::int32_t>(token_map.size());
  auto* device_primes = allocate<std::int64_t>(primes.size());
  auto* device_offsets = allocate<std::int64_t>(offsets.size());
  auto* device_multipliers = allocate<std::int64_t>(multipliers.size());
  auto* device_cache = allocate<std::int64_t>(32);
  upload(device_token_map, token_map);
  upload(device_primes, primes);
  upload(device_offsets, offsets);
  upload(device_multipliers, multipliers);
  const auto pad = std::stoll(argv[2]);
  const bool prefill = run_call(root, "prefill", 0, 8, device_token_map, device_cache,
                                device_primes, device_offsets, device_multipliers, pad);
  const bool decode = run_call(root, "decode", 8, 3, device_token_map, device_cache,
                               device_primes, device_offsets, device_multipliers, pad);
  cudaFree(device_cache);
  cudaFree(device_multipliers);
  cudaFree(device_offsets);
  cudaFree(device_primes);
  cudaFree(device_token_map);
  return prefill && decode ? 0 : 2;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}

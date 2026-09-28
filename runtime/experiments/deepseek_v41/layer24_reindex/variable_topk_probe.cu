// Bounded correctness/performance probe; not an online Plugin or admission.
// Online use must pass a Plan-preallocated CUB workspace, never cudaMalloc.
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

struct Device {
  void* pointer{};
  explicit Device(std::size_t bytes) { check(cudaMalloc(&pointer, bytes), "cudaMalloc"); }
  ~Device() { if (pointer) cudaFree(pointer); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  template <typename T> T* as() const { return static_cast<T*>(pointer); }
};

std::vector<char> read(const std::filesystem::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("Top-K oracle extent differs: " + path.string());
  std::vector<char> value(bytes);
  stream.seekg(0);
  if (!stream.read(value.data(), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("Top-K oracle read failed: " + path.string());
  return value;
}

std::vector<float> scores_for(std::size_t count,
                              const std::filesystem::path& oracle) {
  std::vector<float> scores(count);
  if (count == 513) {
    const auto raw = read(oracle / "index_score_global_bf16.bin", count * 2);
    for (std::size_t index = 0; index < count; ++index) {
      const auto word = static_cast<std::uint16_t>(
          static_cast<unsigned char>(raw[2 * index]) |
          (static_cast<unsigned char>(raw[2 * index + 1]) << 8));
      scores[index] = std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
    }
  } else {
    for (std::size_t index = 0; index < count; ++index) {
      scores[index] = count == 1'048'576 && (index / 8) % 64 != 0
                          ? -std::numeric_limits<float>::infinity()
                          : static_cast<float>((index * 73) % 997) / 16.0F;
    }
  }
  for (auto& score : scores) {
    if (std::isnan(score) || score == std::numeric_limits<float>::infinity())
      throw std::runtime_error("invalid Top-K score");
    if (score == 0) score = 0;  // PyTorch numeric tie: normalize negative zero.
  }
  return scores;
}

std::vector<int> expected(const std::vector<float>& scores) {
  std::vector<int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  std::stable_sort(ids.begin(), ids.end(), [&](int left, int right) {
    return scores[left] > scores[right];
  });
  ids.resize(512);
  std::sort(ids.begin(), ids.end());
  return ids;
}

void probe(std::size_t count, const std::filesystem::path& oracle) {
  const auto scores = scores_for(count, oracle);
  auto reference = expected(scores);
  if (count == 513) {
    const auto raw = read(oracle / "index_topk_i32.bin", 512 * 4);
    for (std::size_t index = 0; index < 512; ++index) {
      const auto observed = static_cast<std::uint32_t>(
          static_cast<unsigned char>(raw[4 * index]) |
          (static_cast<unsigned char>(raw[4 * index + 1]) << 8) |
          (static_cast<unsigned char>(raw[4 * index + 2]) << 16) |
          (static_cast<unsigned char>(raw[4 * index + 3]) << 24));
      if (reference[index] + 128 != static_cast<int>(observed))
        throw std::runtime_error("stable-sort tie policy differs from official 513 Oracle");
    }
  }
  std::vector<int> ids(count);
  std::iota(ids.begin(), ids.end(), 0);
  Device keys_in(count * sizeof(float)), keys_out(count * sizeof(float));
  Device ids_in(count * sizeof(int)), ids_out(count * sizeof(int));
  Device selected(512 * sizeof(int));
  check(cudaMemcpy(keys_in.pointer, scores.data(), count * sizeof(float),
                   cudaMemcpyHostToDevice), "upload scores");
  check(cudaMemcpy(ids_in.pointer, ids.data(), count * sizeof(int),
                   cudaMemcpyHostToDevice), "upload IDs");
  std::size_t pairs_bytes{}, keys_bytes{};
  check(cub::DeviceRadixSort::SortPairsDescending(
            nullptr, pairs_bytes, keys_in.as<float>(), keys_out.as<float>(),
            ids_in.as<int>(), ids_out.as<int>(), static_cast<int>(count)),
        "query pair-sort workspace");
  check(cub::DeviceRadixSort::SortKeys(
            nullptr, keys_bytes, ids_out.as<int>(), selected.as<int>(), 512),
        "query ID-sort workspace");
  Device workspace(std::max(pairs_bytes, keys_bytes));
  cudaEvent_t start{}, end{};
  check(cudaEventCreate(&start), "cudaEventCreate(start)");
  check(cudaEventCreate(&end), "cudaEventCreate(end)");
  check(cudaEventRecord(start), "cudaEventRecord(start)");
  check(cub::DeviceRadixSort::SortPairsDescending(
            workspace.pointer, pairs_bytes, keys_in.as<float>(),
            keys_out.as<float>(), ids_in.as<int>(), ids_out.as<int>(),
            static_cast<int>(count)), "sort score/ID pairs");
  check(cub::DeviceRadixSort::SortKeys(
            workspace.pointer, keys_bytes, ids_out.as<int>(),
            selected.as<int>(), 512), "sort selected IDs");
  check(cudaEventRecord(end), "cudaEventRecord(end)");
  check(cudaEventSynchronize(end), "cudaEventSynchronize");
  float milliseconds{};
  check(cudaEventElapsedTime(&milliseconds, start, end), "cudaEventElapsedTime");
  check(cudaEventDestroy(start), "cudaEventDestroy(start)");
  check(cudaEventDestroy(end), "cudaEventDestroy(end)");
  std::vector<int> actual(512);
  check(cudaMemcpy(actual.data(), selected.pointer, 512 * sizeof(int),
                   cudaMemcpyDeviceToHost), "download Top-512");
  if (actual != reference) throw std::runtime_error("CUB Top-512 differs from stable reference");
  std::cout << "width=" << count << " exact=1 workspace_bytes="
            << std::max(pairs_bytes, keys_bytes) << " gpu_ms="
            << milliseconds << '\n';
}

__global__ void block_max(const float* scores, float* blocks,
                          int width, int visible) {
  const int block = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (block >= (width + 7) / 8) return;
  if (block == (visible - 1) / 8) {
    blocks[block] = CUDART_INF_F;  // The newest, possibly partial block is pinned.
    return;
  }
  float value = -CUDART_INF_F;
  for (int i = block * 8; i < block * 8 + 8 && i < visible; ++i)
    value = fmaxf(value, scores[i]);
  blocks[block] = value;
}

void probe_candidate_blocks(int width, int visible,
                            const std::filesystem::path& oracle) {
  if (visible <= 0 || visible > width) throw std::runtime_error("invalid visible width");
  const int count = (width + 7) / 8;
  const int top = std::min(2048, count);
  const auto seed = scores_for(513, oracle);  // Preserve frozen BF16 score values.
  std::vector<float> scores(width), blocks(count, -std::numeric_limits<float>::infinity());
  for (int i = 0; i < width; ++i)
    scores[i] = seed[static_cast<std::size_t>(i) % seed.size()];
  for (int b = 0; b < count; ++b) {
    for (int i = b * 8; i < b * 8 + 8 && i < visible; ++i)
      blocks[b] = std::max(blocks[b], scores[i]);
  }
  blocks[(visible - 1) / 8] = std::numeric_limits<float>::infinity();
  std::vector<int> expected_blocks(count), ids(count);
  std::iota(expected_blocks.begin(), expected_blocks.end(), 0);
  std::iota(ids.begin(), ids.end(), 0);
  std::stable_sort(expected_blocks.begin(), expected_blocks.end(),
                   [&](int a, int b) { return blocks[a] > blocks[b]; });
  expected_blocks.resize(top);
  std::erase_if(expected_blocks, [&](int b) {
    return blocks[b] == -std::numeric_limits<float>::infinity();
  });
  std::sort(expected_blocks.begin(), expected_blocks.end());

  Device input(scores.size() * sizeof(float)), keys_in(count * sizeof(float));
  Device keys_out(count * sizeof(float)), ids_in(count * sizeof(int));
  Device ids_out(count * sizeof(int));
  check(cudaMemcpy(input.pointer, scores.data(), scores.size() * sizeof(float),
                   cudaMemcpyHostToDevice), "upload candidate scores");
  check(cudaMemcpy(ids_in.pointer, ids.data(), ids.size() * sizeof(int),
                   cudaMemcpyHostToDevice), "upload candidate block IDs");
  block_max<<<(count + 255) / 256, 256>>>(input.as<float>(), keys_in.as<float>(),
                                          width, visible);
  check(cudaGetLastError(), "block max launch");
  std::size_t workspace_bytes{};
  check(cub::DeviceRadixSort::SortPairsDescending(
            nullptr, workspace_bytes, keys_in.as<float>(), keys_out.as<float>(),
            ids_in.as<int>(), ids_out.as<int>(), count), "candidate workspace");
  Device workspace(workspace_bytes);
  check(cub::DeviceRadixSort::SortPairsDescending(
            workspace.pointer, workspace_bytes, keys_in.as<float>(), keys_out.as<float>(),
            ids_in.as<int>(), ids_out.as<int>(), count), "sort candidate blocks");
  std::vector<float> selected_scores(top);
  std::vector<int> selected_ids(top), actual;
  check(cudaMemcpy(selected_scores.data(), keys_out.pointer, top * sizeof(float),
                   cudaMemcpyDeviceToHost), "download candidate scores");
  check(cudaMemcpy(selected_ids.data(), ids_out.pointer, top * sizeof(int),
                   cudaMemcpyDeviceToHost), "download candidate IDs");
  for (int i = 0; i < top; ++i) {
    if (selected_scores[i] > -std::numeric_limits<float>::infinity())
      actual.push_back(selected_ids[i]);
  }
  std::sort(actual.begin(), actual.end());
  if (actual != expected_blocks)
    throw std::runtime_error("CUB candidate-block selection differs");
  std::cout << "candidate_width=" << width << " visible=" << visible
            << " selected_blocks=" << actual.size()
            << " workspace_bytes=" << workspace_bytes << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2)
    throw std::runtime_error("usage: variable_topk_probe LAYER24_ORACLE_DIR");
  for (const std::size_t count : {513U, 4096U, 19'999U, 20'000U, 1'048'576U})
    probe(count, argv[1]);
  for (const auto [width, visible] : {std::pair{16'385, 16'385},
                                      std::pair{1'048'576, 1'048'573},
                                      std::pair{1'048'576, 16}})
    probe_candidate_blocks(width, visible, argv[1]);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}

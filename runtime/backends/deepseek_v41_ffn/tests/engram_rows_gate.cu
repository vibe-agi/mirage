// Official-data gate of the V4.1 Engram row service (module V9).
//
// Inputs: a fixture written by tests/engram_official_fixture.py (official
// NgramHashState hashes of a real Claude Code prompt and the official TP2
// ParallelEngramEmbedding values) and the two official Engram shards.
// Checks, all zero-tolerance:
//   1. CPU hash twin == official hashes (whole prompt and a split replay);
//   2. service rows (io_uring O_DIRECT, cache, windows) -> the ADMITTED glue
//      cubin's deepseek_v41_engram_dequantize_rows (rank 0) == the official
//      owner-rank value before the all-reduce, including -0;
//   3. rank 0 value + rank 1's +0 with the BF16 adder NCCL uses == the official
//      TP2 result for every (position, column) reference, both tables;
//   4. synthetic rows forcing every signed-zero/underflow/NaN path, same chain;
//   5. every BF16 pattern v: v + (+0) and (+0) + v under __hadd/__hadd2 and the
//      float path equal torch's CUDA results and the value+0 rule.
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"
#include "deepseek_v41_ffn_glue.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace v41 = mirage::backends::deepseek_v41_ffn;
namespace fs = std::filesystem;

[[noreturn]] void die(const std::string& message) { throw std::runtime_error(message); }
void cu(CUresult status, const char* what) {
  if (status != CUDA_SUCCESS) {
    const char* name = nullptr;
    cuGetErrorName(status, &name);
    die(std::string(what) + ": " + (name != nullptr ? name : "?"));
  }
}
void rt(cudaError_t status, const char* what) {
  if (status != cudaSuccess) die(std::string(what) + ": " + cudaGetErrorString(status));
}

std::string sha256_hex(const std::vector<unsigned char>& bytes) {
  unsigned char digest[32];
  unsigned length = 0;
  EVP_Digest(bytes.data(), bytes.size(), digest, &length, EVP_sha256(), nullptr);
  static const char* hex = "0123456789abcdef";
  std::string text;
  for (unsigned i = 0; i < length; ++i) {
    text.push_back(hex[digest[i] >> 4]);
    text.push_back(hex[digest[i] & 15]);
  }
  return text;
}

template <typename T>
std::vector<T> load(const fs::path& root, const nlohmann::json& receipt, const std::string& name) {
  std::ifstream stream(root / name, std::ios::binary);
  std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(stream)), {});
  const auto& entry = receipt.at("artifacts").at(name);
  if (bytes.size() != entry.at("bytes").get<std::size_t>() ||
      sha256_hex(bytes) != entry.at("sha256").get<std::string>() || bytes.size() % sizeof(T) != 0)
    die("fixture artifact differs from its receipt: " + name);
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

struct TensorAt {
  std::uint64_t offset{}, bytes{};
};
// Absolute offsets of the Engram table tensors from the safetensors header.
std::pair<TensorAt, TensorAt> engram_tensors(int fd, int layer, std::uint64_t rows) {
  std::uint64_t header = 0;
  if (::pread(fd, &header, 8, 0) != 8 || header > (64u << 20)) die("safetensors header differs");
  std::string text(header, '\0');
  if (::pread(fd, text.data(), header, 8) != static_cast<ssize_t>(header)) die("short header");
  const auto document = nlohmann::json::parse(text);
  const auto find = [&](const std::string& name, const char* dtype, std::uint64_t columns) {
    const auto& entry = document.at(name);
    if (entry.at("dtype") != dtype || entry.at("shape") != nlohmann::json::array({rows, columns}))
      die(name + " dtype/shape differs");
    const auto begin = entry.at("data_offsets").at(0).get<std::uint64_t>();
    const auto end = entry.at("data_offsets").at(1).get<std::uint64_t>();
    return TensorAt{8 + header + begin, end - begin};
  };
  const std::string prefix = "layers." + std::to_string(layer) + ".engram.embed.";
  return {find(prefix + "weight", "F8_E4M3", 256), find(prefix + "scale", "F8_E8M0", 8)};
}

// Rank 1 holds +0 for every element; the all-reduce is one BF16 add per element.
__global__ void add_rank1_zero(const __nv_bfloat16* rank0, __nv_bfloat16* output, std::size_t n) {
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n) output[i] = __hadd(rank0[i], __ushort_as_bfloat16(0));
}

__global__ void bf16_plus_zero(std::uint16_t* output) {
  const unsigned v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= 65536) return;
  const __nv_bfloat16 value = __ushort_as_bfloat16(static_cast<unsigned short>(v));
  const __nv_bfloat16 zero = __ushort_as_bfloat16(0);
  const __nv_bfloat162 pair = __hadd2(__halves2bfloat162(value, zero), __halves2bfloat162(zero, value));
  output[v * 5 + 0] = __bfloat16_as_ushort(__hadd(value, zero));
  output[v * 5 + 1] = __bfloat16_as_ushort(__hadd(zero, value));
  output[v * 5 + 2] = __bfloat16_as_ushort(__low2bfloat16(pair));
  output[v * 5 + 3] = __bfloat16_as_ushort(__high2bfloat16(pair));
  output[v * 5 + 4] = __bfloat16_as_ushort(
      __float2bfloat16_rn(__fadd_rn(__bfloat162float(value), 0.0f)));
}

std::uint16_t expected_plus_zero(std::uint16_t v) {
  if ((v & 0x7FFF) > 0x7F80) return 0x7FFF;  // canonical NaN
  if ((v & 0x7FFF) == 0) return 0;            // -0 and +0 -> +0
  return v;
}

struct Device {
  CUcontext context{};
  CUmodule glue{};
  CUfunction dequant{};
  Device() {
    cu(cuInit(0), "cuInit");
    CUdevice device{};
    cu(cuDeviceGet(&device, 0), "cuDeviceGet");
    cu(cuDevicePrimaryCtxRetain(&context, device), "primary context");
    cu(cuCtxSetCurrent(context), "set context");
    cu(cuModuleLoadData(&glue, v41::embedded::glue_cubin), "load admitted glue cubin");
    cu(cuModuleGetFunction(&dequant, glue, "deepseek_v41_engram_dequantize_rows"), "dequant entry");
  }
  // Admitted kernel: grid (24, tokens), 256 threads, weight [T,24,256], scale [T,24,8].
  void dequantize(CUdeviceptr weight, CUdeviceptr scale, CUdeviceptr output, unsigned tokens) {
    void* arguments[] = {&weight, &scale, &output};
    cu(cuLaunchKernel(dequant, 24, tokens, 1, 256, 1, 1, 0, nullptr, arguments, nullptr),
       "dequant launch");
  }
};

struct Counts {
  std::uint64_t elements{}, pre_mismatch{}, post_mismatch{}, rank0_negative_zero{},
      post_negative_zero{}, naive_mismatch{};
};

}  // namespace

int main(int argc, char** argv) try {
  fs::path fixture;
  std::string shard0, shard1, summary_path;
  std::size_t span = 4096;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&](const char* key) -> const char* {
      const std::size_t length = std::strlen(key);
      return arg.compare(0, length, key) == 0 ? argv[i] + length : nullptr;
    };
    if (const char* v = value("--fixture=")) fixture = v;
    else if (const char* v = value("--shard0=")) shard0 = v;
    else if (const char* v = value("--shard1=")) shard1 = v;
    else if (const char* v = value("--summary=")) summary_path = v;
    else if (const char* v = value("--span=")) span = std::stoul(v);
    else die("unknown argument " + arg);
  }
  if (fixture.empty() || shard0.empty() || shard1.empty())
    die("usage: gate --fixture=DIR --shard0=LAYER1_SHARD --shard1=LAYER14_SHARD");
  std::ifstream receipt_stream(fixture / "receipt.json");
  const auto receipt = nlohmann::json::parse(receipt_stream);
  if (receipt.at("kind") != "deepseek-v41-engram-service-official-fixture") die("fixture kind");

  const auto tokens = load<std::int32_t>(fixture, receipt, "tokens_r5.i32");
  const auto official_hashes = load<std::int64_t>(fixture, receipt, "hashes.i64");
  const auto token_map = load<std::int32_t>(fixture, receipt, "token_map.i32");
  const auto primes = load<std::int64_t>(fixture, receipt, "primes.i64");
  const auto offsets = load<std::int64_t>(fixture, receipt, "offsets.i64");
  const auto multipliers = load<std::int64_t>(fixture, receipt, "multipliers.i64");
  const auto pad = receipt.at("contract").at("pad_id").get<std::int64_t>();
  const auto first_request = receipt.at("contract").at("first_request_tokens").get<std::size_t>();
  const v41::EngramHashParameters parameters{token_map, primes, offsets, multipliers, pad};
  nlohmann::json summary;
  bool pass = true;

  // ---- 1. hash twin -------------------------------------------------------------
  {
    std::vector<std::int64_t> whole(tokens.size() * 48), split(tokens.size() * 48);
    std::string reason;
    if (!v41::engram_hash_positions(parameters, 0, {}, tokens, whole, &reason)) die(reason);
    std::size_t position = 0;
    const auto hash_span = [&](std::size_t count) {
      const std::size_t context = std::min<std::size_t>(position, 3);
      if (!v41::engram_hash_positions(
              parameters, position, {tokens.data() + position - context, context},
              {tokens.data() + position, count},
              {split.data() + position * 48, count * 48}, &reason))
        die(reason);
      position += count;
    };
    hash_span(first_request);
    for (int step = 0; step < 64 && position < tokens.size(); ++step) hash_span(1);
    hash_span(tokens.size() - position);
    std::uint64_t whole_diff = 0, split_diff = 0;
    for (std::size_t i = 0; i < whole.size(); ++i) {
      whole_diff += whole[i] != official_hashes[i];
      split_diff += split[i] != official_hashes[i];
    }
    summary["hash"] = {{"positions", tokens.size()}, {"ids_per_table", tokens.size() * 24},
                       {"whole_mismatches", whole_diff}, {"split_mismatches", split_diff}};
    pass = pass && whole_diff == 0 && split_diff == 0 && whole.size() == official_hashes.size();
  }

  // ---- 2/3. service rows -> admitted dequant -> +0 all-reduce vs official TP2 ----
  Device device;
  const std::array<std::string, 2> shards{shard0, shard1};
  const std::array<int, 2> layers{1, 14};
  const std::array<std::uint64_t, 2> rows{384'006'168, 384'016'682};
  std::array<int, 2> fds{};
  v41::EngramRowServiceConfig config;
  for (std::size_t table = 0; table < 2; ++table) {
    fds[table] = ::open(shards[table].c_str(), O_RDONLY | O_CLOEXEC);
    if (fds[table] < 0) die("cannot open " + shards[table]);
    const auto [weight, scale] = engram_tensors(fds[table], layers[table], rows[table]);
    config.tables[table] = {fds[table], weight.offset, fds[table], scale.offset, rows[table]};
  }
  config.hash = parameters;
  std::string reason;
  const auto open_start = std::chrono::steady_clock::now();
  auto service = v41::EngramRowService::open(config, &reason);
  if (service == nullptr) die("service open: " + reason);
  const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - open_start).count();
  const auto t0 = std::chrono::steady_clock::now();
  if (!service->submit(0, {}, tokens, &reason)) die("submit: " + reason);

  const std::size_t max_rows = span * 24;
  void* host_weight = nullptr;
  void* host_scale = nullptr;
  void* host_bf16 = nullptr;
  void* host_sum = nullptr;
  cu(cuMemHostAlloc(&host_weight, max_rows * 256, 0), "pinned weight");
  cu(cuMemHostAlloc(&host_scale, max_rows * 8, 0), "pinned scale");
  cu(cuMemHostAlloc(&host_bf16, max_rows * 512, 0), "pinned rank0");
  cu(cuMemHostAlloc(&host_sum, max_rows * 512, 0), "pinned sum");
  CUdeviceptr device_weight{}, device_scale{}, device_rank0{}, device_sum{};
  cu(cuMemAlloc(&device_weight, max_rows * 256), "device weight");
  cu(cuMemAlloc(&device_scale, max_rows * 8), "device scale");
  cu(cuMemAlloc(&device_rank0, max_rows * 512), "device rank0");
  cu(cuMemAlloc(&device_sum, max_rows * 512), "device sum");
  std::array<Counts, 2> counts{};
  std::array<double, 2> fill_seconds{};
  for (std::size_t table = 0; table < 2; ++table) {
    const auto ids = load<std::int64_t>(fixture, receipt, "ids_t" + std::to_string(table) + ".i64");
    const auto official = load<std::uint16_t>(fixture, receipt, "values_t" + std::to_string(table) + ".bf16");
    const auto rank0 = load<std::uint16_t>(fixture, receipt, "rank0_t" + std::to_string(table) + ".bf16");
    const auto rank1 = load<std::uint16_t>(fixture, receipt, "rank1_t" + std::to_string(table) + ".bf16");
    const std::uint64_t part = (rows[table] + 1) / 2;
    auto& count = counts[table];
    for (std::size_t first = 0; first < tokens.size(); first += span) {
      const std::size_t n = std::min(span, tokens.size() - first);
      const auto fill_start = std::chrono::steady_clock::now();
      if (!service->fill(table, first, n, static_cast<std::byte*>(host_weight),
                         static_cast<std::byte*>(host_scale), &reason))
        die("fill: " + reason);
      fill_seconds[table] += std::chrono::duration<double>(std::chrono::steady_clock::now() - fill_start).count();
      cu(cuMemcpyHtoD(device_weight, host_weight, n * 24 * 256), "H2D weight");
      cu(cuMemcpyHtoD(device_scale, host_scale, n * 24 * 8), "H2D scale");
      device.dequantize(device_weight, device_scale, device_rank0, static_cast<unsigned>(n));
      const std::size_t elements = n * 24 * 256;
      add_rank1_zero<<<static_cast<unsigned>((elements + 255) / 256), 256>>>(
          reinterpret_cast<const __nv_bfloat16*>(device_rank0),
          reinterpret_cast<__nv_bfloat16*>(device_sum), elements);
      rt(cudaGetLastError(), "add launch");
      cu(cuCtxSynchronize(), "sync");
      cu(cuMemcpyDtoH(host_bf16, device_rank0, elements * 2), "D2H rank0");
      cu(cuMemcpyDtoH(host_sum, device_sum, elements * 2), "D2H sum");
      const auto* mine0 = static_cast<const std::uint16_t*>(host_bf16);
      const auto* mine = static_cast<const std::uint16_t*>(host_sum);
      for (std::size_t p = 0; p < n; ++p) {
        for (std::size_t column = 0; column < 24; ++column) {
          const std::int64_t id = official_hashes[((first + p) * 2 + table) * 24 + column];
          const auto at = std::lower_bound(ids.begin(), ids.end(), id);
          if (at == ids.end() || *at != id) die("hash ID missing from the official fixture");
          const std::size_t index = static_cast<std::size_t>(at - ids.begin());
          const std::uint16_t* owner = (static_cast<std::uint64_t>(id) < part ? rank0 : rank1).data() + index * 256;
          const std::uint16_t* expected = official.data() + index * 256;
          const std::uint16_t* local = mine0 + (p * 24 + column) * 256;
          const std::uint16_t* reduced = mine + (p * 24 + column) * 256;
          for (std::size_t k = 0; k < 256; ++k) {
            count.elements += 1;
            count.pre_mismatch += local[k] != owner[k];
            count.post_mismatch += reduced[k] != expected[k];
            count.rank0_negative_zero += local[k] == 0x8000;
            count.post_negative_zero += reduced[k] == 0x8000;
            count.naive_mismatch += local[k] != expected[k];
          }
        }
      }
    }
    summary["table" + std::to_string(table)] = {
        {"layer", layers[table]}, {"unique_ids", ids.size()}, {"refs", tokens.size() * 24},
        {"elements", count.elements}, {"rank0_vs_official_owner_mismatches", count.pre_mismatch},
        {"tp2_mismatches", count.post_mismatch},
        {"rank0_negative_zero_elements", count.rank0_negative_zero},
        {"result_negative_zero_elements", count.post_negative_zero},
        {"without_allreduce_mismatches", count.naive_mismatch},
        {"fill_seconds", fill_seconds[table]}};
    pass = pass && count.pre_mismatch == 0 && count.post_mismatch == 0 &&
           count.post_negative_zero == 0 && ids.size() >= 100'000;
  }
  const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto stats = service->stats();
  summary["service"] = {{"open_seconds", open_s}, {"submit_to_last_fill_seconds", total_s},
                        {"row_refs", stats.row_refs}, {"cache_hits", stats.cache_hits},
                        {"row_reads", stats.row_reads}, {"read_ios", stats.read_ios},
                        {"read_bytes", stats.read_bytes}, {"read_errors", stats.read_errors},
                        {"memory_bytes", v41::EngramRowService::memory_bytes(config)}};
  pass = pass && stats.read_errors == 0;

  // ---- 4. synthetic signed-zero / underflow / NaN rows ----------------------------
  {
    const auto weight = load<std::uint8_t>(fixture, receipt, "synthetic_weight.u8");
    const auto scale = load<std::uint8_t>(fixture, receipt, "synthetic_scale.u8");
    const std::size_t rows_count = weight.size() / 256;  // 48 = 2 tokens x 24
    cu(cuMemcpyHtoD(device_weight, weight.data(), weight.size()), "H2D synthetic weight");
    cu(cuMemcpyHtoD(device_scale, scale.data(), scale.size()), "H2D synthetic scale");
    device.dequantize(device_weight, device_scale, device_rank0, static_cast<unsigned>(rows_count / 24));
    const std::size_t elements = rows_count * 256;
    add_rank1_zero<<<static_cast<unsigned>((elements + 255) / 256), 256>>>(
        reinterpret_cast<const __nv_bfloat16*>(device_rank0),
        reinterpret_cast<__nv_bfloat16*>(device_sum), elements);
    rt(cudaGetLastError(), "synthetic add");
    cu(cuCtxSynchronize(), "sync");
    std::vector<std::uint16_t> local(elements), reduced(elements);
    cu(cuMemcpyDtoH(local.data(), device_rank0, elements * 2), "D2H");
    cu(cuMemcpyDtoH(reduced.data(), device_sum, elements * 2), "D2H");
    std::uint64_t mismatches = 0, negative_zero = 0, nan = 0;
    for (std::size_t table = 0; table < 2; ++table) {
      const auto expected = load<std::uint16_t>(
          fixture, receipt, "synthetic_values_t" + std::to_string(table) + ".bf16");
      if (expected.size() != elements) die("synthetic fixture size differs");
      for (std::size_t i = 0; i < elements; ++i) mismatches += reduced[i] != expected[i];
    }
    for (std::size_t i = 0; i < elements; ++i) {
      negative_zero += local[i] == 0x8000;
      nan += (local[i] & 0x7FFF) > 0x7F80;
    }
    summary["synthetic"] = {{"elements", elements}, {"rank0_negative_zero_elements", negative_zero},
                            {"nan_elements", nan}, {"tp2_mismatches_both_tables", mismatches}};
    pass = pass && mismatches == 0 && negative_zero > 0;
  }

  // ---- 5. exhaustive BF16 value + (+0) -------------------------------------------
  {
    const auto torch_table = load<std::uint16_t>(fixture, receipt, "bf16_plus_zero.u16");
    std::uint16_t* device_table = nullptr;
    rt(cudaMalloc(&device_table, 65536 * 5 * 2), "cudaMalloc exhaustive");
    bf16_plus_zero<<<256, 256>>>(device_table);
    rt(cudaDeviceSynchronize(), "exhaustive");
    std::vector<std::uint16_t> mine(65536 * 5);
    rt(cudaMemcpy(mine.data(), device_table, mine.size() * 2, cudaMemcpyDeviceToHost), "D2H");
    rt(cudaFree(device_table), "cudaFree");
    std::uint64_t rule = 0, torch_diff = 0;
    for (std::uint32_t v = 0; v < 65536; ++v) {
      const std::uint16_t want = expected_plus_zero(static_cast<std::uint16_t>(v));
      for (int k = 0; k < 5; ++k) rule += mine[v * 5 + k] != want;
      torch_diff += mine[v * 5] != torch_table[v] || mine[v * 5 + 1] != torch_table[65536 + v];
    }
    summary["exhaustive_bf16_plus_zero"] = {{"patterns", 65536}, {"rule_mismatches", rule},
                                            {"torch_cuda_mismatches", torch_diff}};
    pass = pass && rule == 0 && torch_diff == 0;
  }

  service.reset();
  for (int fd : fds) ::close(fd);
  summary["pass"] = pass;
  summary["admitted_glue_cubin_sha256"] = v41::embedded::glue_cubin_sha256;
  const std::string text = summary.dump(2);
  std::printf("%s\n", text.c_str());
  if (!summary_path.empty()) std::ofstream(summary_path) << text << '\n';
  return pass ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "engram gate error: %s\n", error.what());
  return 2;
}

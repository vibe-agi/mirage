// Contract-R gate of the M-row Engram (prefill_engram_v41.h): M-row == M C1
// decode steps, bit for bit, at M in {1, 17, 256, 4096}, layers 1 and 14.
//
// Rows: the Engram row service on the official shards (real hash IDs of the
// fixture prompt, incl. real -0 elements). Weights: the official wkv / q / k of
// each layer from the shards. Hidden state: deterministic BF16 with per-row
// scales 2^-14..2^14 plus special rows (zeros, -0, one zero copy, huge).
// Reference: the Plugin's C1 sequence (launch_engram_math, tokens = 1) re-issued
// per row from independently loaded cubins: dequant, +0 all-reduce, act_quant,
// wkv (A: the M=1 FP8 twin the C1 decode uses; B: the admitted cubin at M=1, the
// MIRAGE_V41_AOT_FP8_GEMM path), gate at 128 threads, out of place. The M-row
// path runs in place on hc. Compared: dequantized rows, kv, gates, hc.
#include "mirage/backends/deepseek_v41_ffn/engram_rows.hpp"
#include "../../../experiments/deepseek_v41/serve/joint_decode_driver.hpp"
#include "mirage/backends/deepseek_v41_ffn/prefill_engram_v41.h"
#include "deepseek_v41_ffn_engram_quant.hpp"
#include "deepseek_v41_ffn_engram_wkv.hpp"
#include "deepseek_v41_ffn_glue.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" cudaError_t mirage_deepseek_v41_fp8_gemv_m1(const void*, const void*, void*, const void*,
                                                        const void*, int, int, cudaStream_t);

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

template <typename T>
std::vector<T> read_file(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  if (bytes.empty() || bytes.size() % sizeof(T) != 0) die("cannot read " + path.string());
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}

struct Tensor {
  std::uint64_t offset{}, bytes{};
};
std::map<std::string, Tensor> tensors(int fd) {
  std::uint64_t header = 0;
  if (::pread(fd, &header, 8, 0) != 8 || header > (64u << 20)) die("safetensors header");
  std::string text(header, '\0');
  if (::pread(fd, text.data(), header, 8) != static_cast<ssize_t>(header)) die("short header");
  std::map<std::string, Tensor> result;
  const auto document = nlohmann::json::parse(text);
  for (const auto& [name, entry] : document.items()) {
    if (name == "__metadata__") continue;
    const auto begin = entry.at("data_offsets").at(0).get<std::uint64_t>();
    const auto end = entry.at("data_offsets").at(1).get<std::uint64_t>();
    result[name] = {8 + header + begin, end - begin};
  }
  return result;
}

CUdeviceptr upload_tensor(int fd, const Tensor& tensor, std::uint64_t expected) {
  if (tensor.bytes != expected) die("tensor size differs");
  std::vector<unsigned char> host(tensor.bytes);
  std::uint64_t done = 0;
  while (done < tensor.bytes) {
    const auto n = ::pread(fd, host.data() + done, tensor.bytes - done,
                           static_cast<off_t>(tensor.offset + done));
    if (n <= 0) die("tensor read failed");
    done += static_cast<std::uint64_t>(n);
  }
  CUdeviceptr device{};
  cu(cuMemAlloc(&device, tensor.bytes), "alloc tensor");
  cu(cuMemcpyHtoD(device, host.data(), tensor.bytes), "upload tensor");
  return device;
}

std::uint16_t to_bf16(float value) {  // round to nearest even; NaN stays NaN
  std::uint32_t bits;
  std::memcpy(&bits, &value, 4);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFF;
  bits += 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}

std::uint64_t mix64(std::uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  return x ^ (x >> 33);
}

// Hidden rows [rows][4][5120] with per-row scales and special rows.
std::vector<std::uint16_t> hidden_rows(int rows, std::uint64_t seed) {
  std::vector<std::uint16_t> h(static_cast<std::size_t>(rows) * 4 * 5120);
  for (int r = 0; r < rows; ++r) {
    const float scale = std::ldexp(1.0f, (r * 7) % 29 - 14);
    for (int c = 0; c < 4; ++c)
      for (int i = 0; i < 5120; ++i) {
        const std::uint64_t u = mix64(seed ^ (static_cast<std::uint64_t>(r) << 32) ^
                                      (static_cast<std::uint64_t>(c) << 20) ^ static_cast<std::uint64_t>(i));
        const float unit = static_cast<float>(static_cast<std::int64_t>(u >> 11) - (1ll << 52)) /
                           static_cast<float>(1ll << 52);  // [-1, 1)
        float value = unit * scale;
        if (rows >= 17) {
          if (r == 3) value = 0.0f;
          if (r == 5) value = -0.0f;
          if (r == 7 && c == 2) value = 0.0f;
          if (r == 11) value = unit * 0x1p100f;
          if (r == 13 && i % 3 == 0) value = -0.0f;
        }
        h[(static_cast<std::size_t>(r) * 4 + c) * 5120 + i] = to_bf16(value);
      }
  }
  return h;
}

__global__ void plus_zero(__nv_bfloat16* values, std::size_t n) {  // rank 1's +0 in the all-reduce
  const std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < n) values[i] = __hadd(values[i], __ushort_as_bfloat16(0));
}

// The Plugin's C1 Engram sequence (launch_engram_math, tokens = 1), own modules.
struct C1Reference {
  CUmodule glue{}, quant_module{}, wkv_module{};
  CUfunction dequant{}, gate{}, quant{}, wkv{};
  CUdeviceptr embed{}, fp8{}, scale{}, kv{}, gates{};
  C1Reference() {
    cu(cuModuleLoadData(&glue, v41::embedded::glue_cubin), "ref glue");
    cu(cuModuleGetFunction(&dequant, glue, "deepseek_v41_engram_dequantize_rows"), "ref dequant");
    cu(cuModuleGetFunction(&gate, glue, "deepseek_v41_engram_gate"), "ref gate");
    cu(cuModuleLoadData(&quant_module, v41::embedded::engram_quant_cubin), "ref quant");
    cu(cuModuleGetFunction(&quant, quant_module, "act_quant_kernel__kernel"), "ref quant fn");
    cu(cuFuncSetAttribute(quant, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 2048), "quant attr");
    cu(cuModuleLoadData(&wkv_module, v41::embedded::engram_wkv_cubin), "ref wkv");
    cu(cuModuleGetFunction(&wkv, wkv_module, "fp8_gemm_kernel__kernel"), "ref wkv fn");
    cu(cuFuncSetAttribute(wkv, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 10240), "wkv attr");
    cu(cuMemAlloc(&embed, 6144 * 2), "ref embed");
    cu(cuMemAlloc(&fp8, 6144), "ref fp8");
    cu(cuMemAlloc(&scale, 256), "ref scale");
    cu(cuMemAlloc(&kv, 25600 * 2), "ref kv");
    cu(cuMemAlloc(&gates, 256), "ref gates");
  }
  // One decode step's Engram for row weight/scale, hidden x -> output; kv/gates copied out.
  void step(CUdeviceptr row_weight, CUdeviceptr row_scale, CUdeviceptr x, CUdeviceptr output,
            CUdeviceptr wkv_weight, CUdeviceptr wkv_scale, CUdeviceptr q, CUdeviceptr k, bool twin,
            CUdeviceptr embed_out, CUdeviceptr kv_out, CUdeviceptr gates_out, int* twin_declined) {
    void* dq[] = {&row_weight, &row_scale, &embed};
    cu(cuLaunchKernel(dequant, 24, 1, 1, 256, 1, 1, 0, nullptr, dq, nullptr), "ref dequant launch");
    plus_zero<<<24, 256>>>(reinterpret_cast<__nv_bfloat16*>(embed), 6144);
    rt(cudaGetLastError(), "ref plus zero");
    int one = 1;
    void* qa[] = {&scale, &embed, &fp8, &one};
    cu(cuLaunchKernel(quant, 1, 192, 1, 128, 1, 1, 2048, nullptr, qa, nullptr), "ref quant launch");
    bool done = false;
    if (twin) {
      const cudaError_t status = mirage_deepseek_v41_fp8_gemv_m1(
          reinterpret_cast<const void*>(fp8), reinterpret_cast<const void*>(wkv_weight),
          reinterpret_cast<void*>(kv), reinterpret_cast<const void*>(scale),
          reinterpret_cast<const void*>(wkv_scale), 25600, 6144, nullptr);
      if (status == cudaSuccess) done = true;
      else if (status == cudaErrorInvalidValue) ++*twin_declined;
      else rt(status, "twin");
    }
    if (!done) {
      void* wa[] = {&fp8, &wkv_weight, &kv, &scale, &wkv_scale, &one};
      cu(cuLaunchKernel(wkv, 200, 1, 1, 128, 1, 1, 10240, nullptr, wa, nullptr), "ref wkv launch");
    }
    void* ga[] = {&x, &kv, &q, &k, &gates, &output};
    cu(cuLaunchKernel(gate, 4, 1, 1, 128, 1, 1, 0, nullptr, ga, nullptr), "ref gate launch");
    cu(cuMemcpyDtoDAsync(embed_out, embed, 6144 * 2, nullptr), "ref embed copy");
    cu(cuMemcpyDtoDAsync(kv_out, kv, 25600 * 2, nullptr), "ref kv copy");
    cu(cuMemcpyDtoDAsync(gates_out, gates, 16, nullptr), "ref gates copy");
  }
};

template <typename T>
std::vector<T> download(CUdeviceptr source, std::size_t count) {
  std::vector<T> host(count);
  cu(cuMemcpyDtoH(host.data(), source, count * sizeof(T)), "download");
  return host;
}
template <typename T>
std::uint64_t differences(const std::vector<T>& a, const std::vector<T>& b) {
  std::uint64_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i) if(std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
    if(count<8) std::printf("engram_mismatch element=%zu expected=%llu actual=%llu\n",i,
        static_cast<unsigned long long>(a[i]),static_cast<unsigned long long>(b[i]));
    ++count;
  }
  return count;
}

}  // namespace

int main(int argc, char** argv) try {
  bool joint_components=false;
  fs::path fixture;
  std::string shard0, shard1, summary_path;
  // 16: the D2 verify span (A1d: split up to 16 rows; 17 declines).
  // One start per case, ascending (the service consumes positions in order).
  std::vector<int> row_counts{1, 16, 17, 256, 4096};
  std::vector<std::uint64_t> starts{0, 500, 1000, 5000, 8000};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&](const char* key) -> const char* {
      const std::size_t n = std::strlen(key);
      return arg.compare(0, n, key) == 0 ? argv[i] + n : nullptr;
    };
    if (const char* v = value("--fixture=")) fixture = v;
    else if (const char* v = value("--shard0=")) shard0 = v;
    else if (const char* v = value("--shard1=")) shard1 = v;
    else if (const char* v = value("--summary=")) summary_path = v;
    else if(arg=="--joint-components") joint_components=true;
    else die("unknown argument " + arg);
  }
  if (fixture.empty() || shard0.empty() || shard1.empty())
    die("usage: prefill_engram_gate --fixture=DIR --shard0=LAYER1 --shard1=LAYER14");
  const auto tokens = read_file<std::int32_t>(fixture / "tokens_r5.i32");
  const auto token_map = read_file<std::int32_t>(fixture / "token_map.i32");
  const auto primes = read_file<std::int64_t>(fixture / "primes.i64");
  const auto offsets = read_file<std::int64_t>(fixture / "offsets.i64");
  const auto multipliers = read_file<std::int64_t>(fixture / "multipliers.i64");

  cu(cuInit(0), "cuInit");
  CUdevice device{};
  CUcontext context{};
  cu(cuDeviceGet(&device, 0), "device");
  cu(cuDevicePrimaryCtxRetain(&context, device), "context");
  cu(cuCtxSetCurrent(context), "set context");

  const char* reason_c = nullptr;
  MirageV41PrefillEngram* engram = mirage_v41_prefill_engram_create(&reason_c);
  if (engram == nullptr) die(std::string("create: ") + (reason_c ? reason_c : "?"));
  C1Reference reference;

  // Row service on the official shards.
  const std::array<std::string, 2> shards{shard0, shard1};
  const std::array<int, 2> layers{1, 14};
  const std::array<std::uint64_t, 2> table_rows{384'006'168, 384'016'682};
  std::array<int, 2> fds{};
  std::array<std::map<std::string, Tensor>, 2> layout;
  v41::EngramRowServiceConfig config;
  for (std::size_t t = 0; t < 2; ++t) {
    fds[t] = ::open(shards[t].c_str(), O_RDONLY | O_CLOEXEC);
    if (fds[t] < 0) die("open shard");
    layout[t] = tensors(fds[t]);
    const std::string prefix = "layers." + std::to_string(layers[t]) + ".engram.";
    config.tables[t] = {fds[t], layout[t].at(prefix + "embed.weight").offset, fds[t],
                        layout[t].at(prefix + "embed.scale").offset, table_rows[t]};
  }
  config.hash = {token_map, primes, offsets, multipliers, 2};
  std::string reason;
  auto service = v41::EngramRowService::open(config, &reason);
  if (service == nullptr) die("service: " + reason);
  if (!service->submit(0, {}, tokens, &reason)) die("submit: " + reason);

  if(joint_components) {row_counts={1,2,3,4,8};starts={127,128,2047,2048,127};}
  const int max_rows = *std::max_element(row_counts.begin(), row_counts.end());
  std::vector<std::byte> independent_raw(joint_components?2*max_rows*6336:0);
  void* host_weight = nullptr;
  void* host_scale = nullptr;
  cu(cuMemHostAlloc(&host_weight, static_cast<std::size_t>(max_rows) * 6144, 0), "pinned weight");
  cu(cuMemHostAlloc(&host_scale, static_cast<std::size_t>(max_rows) * 192, 0), "pinned scale");
  const std::size_t hc_elements = static_cast<std::size_t>(max_rows) * 4 * 5120;
  CUdeviceptr row_weight{}, row_scale{}, values{}, hc{}, hc_input{}, workspace{};
  CUdeviceptr ref_out{}, ref_embed{}, ref_kv{}, ref_gates{};
  // + the V3 split's parts staging (rows <= 8: <= 8 x 51,200 B after the views).
  const auto workspace_bytes = mirage_v41_prefill_engram_workspace(max_rows) + 8ull * 51200;
  cu(cuMemAlloc(&row_weight, static_cast<std::size_t>(max_rows) * 6144), "row weight");
  cu(cuMemAlloc(&row_scale, static_cast<std::size_t>(max_rows) * 192), "row scale");
  cu(cuMemAlloc(&values, static_cast<std::size_t>(max_rows) * 6144 * 2), "values");
  cu(cuMemAlloc(&hc, hc_elements * 2), "hc");
  cu(cuMemAlloc(&hc_input, hc_elements * 2), "hc input");
  cu(cuMemAlloc(&workspace, workspace_bytes), "workspace");
  cu(cuMemAlloc(&ref_out, hc_elements * 2), "ref out");
  cu(cuMemAlloc(&ref_embed, static_cast<std::size_t>(max_rows) * 6144 * 2), "ref embed");
  cu(cuMemAlloc(&ref_kv, static_cast<std::size_t>(max_rows) * 25600 * 2), "ref kv");
  cu(cuMemAlloc(&ref_gates, static_cast<std::size_t>(max_rows) * 16), "ref gates");
  CUevent begin{}, end{};
  cu(cuEventCreate(&begin, CU_EVENT_DEFAULT), "event");
  cu(cuEventCreate(&end, CU_EVENT_DEFAULT), "event");

  nlohmann::json summary;
  summary["workspace_bytes_4096"] = mirage_v41_prefill_engram_workspace(4096);
  bool pass = true;
  int twin_declined = 0;
  for (std::size_t t = 0; t < 2; ++t) {
    const std::string prefix = "layers." + std::to_string(layers[t]) + ".engram.";
    const CUdeviceptr wkv = upload_tensor(fds[t], layout[t].at(prefix + "wkv.weight"), 25600ull * 6144);
    const CUdeviceptr wkv_scale = upload_tensor(fds[t], layout[t].at(prefix + "wkv.scale"), 800ull * 192);
    const CUdeviceptr q = upload_tensor(fds[t], layout[t].at(prefix + "q_weight"), 4ull * 5120 * 2);
    const CUdeviceptr k = upload_tensor(fds[t], layout[t].at(prefix + "k_weight"), 4ull * 5120 * 2);
    for (std::size_t c = 0; c < row_counts.size(); ++c) {
      const int rows = row_counts[c];
      const std::uint64_t position = starts[c];
      const std::size_t n = static_cast<std::size_t>(rows);
      if(joint_components) {
        const std::array<std::uint64_t,8> positions{127,128,2047,2048,128,127,2048,2047};
        for(std::size_t i=0;i<n;++i) {
          const auto history=n-i-1;
          std::array<std::int64_t,3> context{};
          for(std::size_t j=0;j<3;++j) context[j]=token_map.at(tokens.at((97*history+j)%tokens.size()));
          const auto token=tokens.at((97*history+3)%tokens.size());
          mirage::experiments::deepseek_v41::serve::stage_joint_engram(*service,
              {history,1,positions[history],token},i,n,context,token,independent_raw.data());
        }
        std::memcpy(host_weight,independent_raw.data()+t*n*6336,n*6144);
        std::memcpy(host_scale,independent_raw.data()+t*n*6336+n*6144,n*192);
      } else if (!service->fill(t, position, n, static_cast<std::byte*>(host_weight),
                         static_cast<std::byte*>(host_scale), &reason)) die("fill: " + reason);
      cu(cuMemcpyHtoD(row_weight, host_weight, n * 6144), "H2D rows");
      cu(cuMemcpyHtoD(row_scale, host_scale, n * 192), "H2D scales");
      const auto hidden = hidden_rows(rows, 0x5eed0000u + t * 131 + c);
      cu(cuMemcpyHtoD(hc_input, hidden.data(), n * 4 * 5120 * 2), "H2D hidden");
      cu(cuMemcpyDtoD(hc, hc_input, n * 4 * 5120 * 2), "hc copy");
      // ---- M-row path (as V8's port: rows -> all-reduce -> gate, in place)
      cu(cuEventRecord(begin, nullptr), "record");
      rt(mirage_v41_prefill_engram_rows(engram, reinterpret_cast<void*>(row_weight),
                                        reinterpret_cast<void*>(row_scale), rows,
                                        reinterpret_cast<void*>(values), nullptr),
         "M-row dequant");
      plus_zero<<<static_cast<unsigned>((n * 6144 + 255) / 256), 256>>>(
          reinterpret_cast<__nv_bfloat16*>(values), n * 6144);
      rt(cudaGetLastError(), "M-row plus zero");
      const MirageV41PrefillEngramV1 args{rows, reinterpret_cast<void*>(values), reinterpret_cast<void*>(hc),
                                          reinterpret_cast<void*>(wkv), reinterpret_cast<void*>(wkv_scale),
                                          reinterpret_cast<void*>(q), reinterpret_cast<void*>(k),
                                          reinterpret_cast<void*>(workspace), workspace_bytes};
      rt(mirage_v41_prefill_engram_gate(engram, &args, nullptr), "M-row gate");
      cu(cuEventRecord(end, nullptr), "record");
      cu(cuCtxSynchronize(), "M-row sync");
      float milliseconds = 0;
      cu(cuEventElapsedTime(&milliseconds, begin, end), "elapsed");
      void* kv_view = nullptr;
      float* gates_view = nullptr;
      mirage_v41_prefill_engram_views(reinterpret_cast<void*>(workspace), rows, &kv_view, &gates_view);
      const auto m_hc = download<std::uint16_t>(hc, n * 4 * 5120);
      const auto m_values = download<std::uint16_t>(values, n * 6144);
      const auto m_kv = download<std::uint16_t>(reinterpret_cast<CUdeviceptr>(kv_view), n * 25600);
      const auto m_gates = download<std::uint32_t>(reinterpret_cast<CUdeviceptr>(gates_view), n * 4);
      nlohmann::json entry{{"layer", layers[t]}, {"rows", rows}, {"position", position},
                           {"mrow_ms", milliseconds}, {"mrow_us_per_row", 1000.0 * milliseconds / rows}};
      for (const bool twin : {true, false}) {
        for (int r = 0; r < rows; ++r) {
          const auto rr = static_cast<std::size_t>(r);
          reference.step(row_weight + rr * 6144, row_scale + rr * 192, hc_input + rr * 4 * 5120 * 2,
                         ref_out + rr * 4 * 5120 * 2, wkv, wkv_scale, q, k, twin,
                         ref_embed + rr * 6144 * 2, ref_kv + rr * 25600 * 2, ref_gates + rr * 16,
                         &twin_declined);
        }
        cu(cuCtxSynchronize(), "reference sync");
        const auto r_hc = download<std::uint16_t>(ref_out, n * 4 * 5120);
        const auto r_values = download<std::uint16_t>(ref_embed, n * 6144);
        const auto r_kv = download<std::uint16_t>(ref_kv, n * 25600);
        const auto r_gates = download<std::uint32_t>(ref_gates, n * 4);
        const auto d_values = differences(m_values, r_values);
        const auto d_kv = differences(m_kv, r_kv);
        const auto d_gates = differences(m_gates, r_gates);
        const auto d_hc = differences(m_hc, r_hc);
        entry[twin ? "vs_c1_twin" : "vs_c1_aot"] = {{"values", d_values}, {"kv", d_kv},
                                                    {"gates", d_gates}, {"hc", d_hc}};
        pass = pass && d_values == 0 && d_kv == 0 && d_gates == 0 && d_hc == 0;
      }
      std::size_t negative_zero = 0, nan_gates = 0;
      for (const auto v : m_values) negative_zero += v == 0x8000;
      for (const auto g : m_gates) nan_gates += (g & 0x7FFFFFFFu) > 0x7F800000u;
      std::size_t changed = 0;
      for (std::size_t i = 0; i < m_hc.size(); ++i) changed += m_hc[i] != hidden[i];
      entry["values_negative_zero"] = negative_zero;
      entry["nan_gates"] = nan_gates;
      if(joint_components) {
        std::size_t nonfinite=0;
        for(const auto v:m_values) nonfinite+=(v&0x7f80U)==0x7f80U;
        for(const auto v:m_kv) nonfinite+=(v&0x7f80U)==0x7f80U;
        for(const auto v:m_hc) nonfinite+=(v&0x7f80U)==0x7f80U;
        for(const auto v:m_gates) nonfinite+=(v&0x7f800000U)==0x7f800000U;
        const auto hash=[](const auto& values) {std::uint64_t h=1469598103934665603ULL;for(auto v:values) h=(h^v)*1099511628211ULL;return h;};
        entry["joint_hashes"]={hash(m_values),hash(m_kv),hash(m_gates),hash(m_hc)};
        entry["joint_nonfinite"]=nonfinite;entry["independent_histories"]=true;
        pass=pass && nonfinite==0;
      }
      // V3: the column-split gate (every rank's wkv part into one staging, as
      // the rank-ordered all-gather leaves it) == the M-row gate, byte for byte.
      // A1d: the split admits up to 16 rows (MIRAGE_V41_ENGRAM_SPLIT_ROWS16=0: 8).
      const char* rows16 = std::getenv("MIRAGE_V41_ENGRAM_SPLIT_ROWS16");
      const int split_cap = rows16 != nullptr && rows16[0] == '0' && rows16[1] == '\0' ? 8 : 16;
      if (rows <= split_cap) {
        for (const int world : {2, 4}) {
          cu(cuMemcpyDtoD(hc, hc_input, n * 4 * 5120 * 2), "hc copy");
          cu(cuMemsetD8(workspace, 0xA5, workspace_bytes), "workspace poison");
          for (int rank = 0; rank < world; ++rank)
            rt(mirage_v41_prefill_engram_wkv_part(engram, &args, rank, world, nullptr), "split wkv part");
          rt(mirage_v41_prefill_engram_gate_parts(engram, &args, world, nullptr), "split gate");
          cu(cuCtxSynchronize(), "split sync");
          mirage_v41_prefill_engram_views(reinterpret_cast<void*>(workspace), rows, &kv_view, &gates_view);
          const auto s_hc = download<std::uint16_t>(hc, n * 4 * 5120);
          const auto s_kv = download<std::uint16_t>(reinterpret_cast<CUdeviceptr>(kv_view), n * 25600);
          const auto s_gates = download<std::uint32_t>(reinterpret_cast<CUdeviceptr>(gates_view), n * 4);
          const auto d_split = differences(s_hc, m_hc) + differences(s_kv, m_kv) + differences(s_gates, m_gates);
          entry[world == 2 ? "split2_vs_mrow" : "split4_vs_mrow"] = d_split;
          pass = pass && d_split == 0;
        }
      } else {
        // D2 (rows above the split cap): the split twin declines before any
        // launch; the serve then runs the replicated gate on every rank (the
        // M-row path compared above).
        const auto declined = mirage_v41_prefill_engram_wkv_part(engram, &args, 0, 4, nullptr);
        entry["split_declined_above_cap"] = declined == cudaErrorInvalidValue;
        entry["split_cap_rows"] = split_cap;
        pass = pass && declined == cudaErrorInvalidValue;
      }
      entry["hc_elements_changed"] = changed;
      summary["cases"].push_back(entry);
      std::printf("%s\n", entry.dump().c_str());
    }
    service->release(t, tokens.size());
    for (CUdeviceptr pointer : {wkv, wkv_scale, q, k}) cu(cuMemFree(pointer), "free weights");
  }
  summary["twin_declined"] = twin_declined;
  summary["pass"] = pass && twin_declined == 0;
  // Bad arguments fail closed without launching.
  MirageV41PrefillEngramV1 bad{};
  summary["rejects_empty_args"] = mirage_v41_prefill_engram_gate(engram, &bad, nullptr) == cudaErrorInvalidValue;
  bool rejected = summary["rejects_empty_args"].get<bool>();
  MirageV41PrefillEngramV1 small{4, reinterpret_cast<void*>(values), reinterpret_cast<void*>(hc),
                                 reinterpret_cast<void*>(values), reinterpret_cast<void*>(values),
                                 reinterpret_cast<void*>(values), reinterpret_cast<void*>(values),
                                 reinterpret_cast<void*>(workspace), mirage_v41_prefill_engram_workspace(4) - 1};
  rejected = rejected && mirage_v41_prefill_engram_gate(engram, &small, nullptr) == cudaErrorInvalidValue;
  summary["rejects_bad_args"] = rejected;
  summary["pass"] = summary["pass"].get<bool>() && rejected;
  mirage_v41_prefill_engram_destroy(engram);
  service.reset();
  for (int fd : fds) ::close(fd);
  const std::string text = summary.dump(2);
  std::printf("%s\n", text.c_str());
  if (!summary_path.empty()) std::ofstream(summary_path) << text << '\n';
  return summary["pass"].get<bool>() ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "prefill engram gate error: %s\n", error.what());
  return 2;
}

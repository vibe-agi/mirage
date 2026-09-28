// Bounded pure-Driver gate for official V4 layer-0 Attention FP8 projections.
#include <cuda.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
namespace {
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* detail{};
  static_cast<void>(cuGetErrorString(result, &detail));
  throw std::runtime_error(std::string(operation) + ": " +
                           (detail ? detail : "unknown CUDA error"));
}
void check(cublasStatus_t result, const char* operation) {
  if (result != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(result));
}
std::vector<char> read(const fs::path& path, std::size_t bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("artifact extent differs: " + path.string());
  std::vector<char> value(bytes);
  stream.seekg(0);
  if (!stream.read(value.data(), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("artifact read failed: " + path.string());
  return value;
}
struct Context {
  CUdevice device{};
  CUcontext value{};
  Context() {
    check(cuInit(0), "cuInit");
    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    int major{}, minor{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                               device), "GPU major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                               device), "GPU minor");
    if (major != 12 || minor != 1) throw std::runtime_error("V4 Attention requires sm_121");
    check(cuDevicePrimaryCtxRetain(&value, device), "retain context");
    if (cuCtxPushCurrent(value) != CUDA_SUCCESS) {
      static_cast<void>(cuDevicePrimaryCtxRelease(device));
      throw std::runtime_error("push context failed");
    }
  }
  ~Context() {
    CUcontext popped{};
    if (cuCtxSynchronize() != CUDA_SUCCESS ||
        cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != value ||
        cuDevicePrimaryCtxRelease(device) != CUDA_SUCCESS) std::terminate();
  }
};
struct Stream {
  CUstream value{};
  Stream() { check(cuStreamCreate(&value, CU_STREAM_NON_BLOCKING), "create stream"); }
  ~Stream() { if (cuStreamDestroy(value) != CUDA_SUCCESS) std::terminate(); }
};
struct Buffer {
  CUdeviceptr value{};
  explicit Buffer(std::size_t bytes) { check(cuMemAlloc(&value, bytes), "allocate probe buffer"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Blas {
  cublasHandle_t value{};
  Blas(CUstream stream, void* workspace, std::size_t bytes) {
    check(cublasCreate(&value), "create cuBLAS");
    check(cublasSetStream(value, reinterpret_cast<cudaStream_t>(stream)),
          "set cuBLAS stream");
    check(cublasSetWorkspace(value, workspace, bytes), "set cuBLAS workspace");
  }
  ~Blas() { if (value && cublasDestroy(value) != CUBLAS_STATUS_SUCCESS) std::terminate(); }
};
struct Module {
  CUmodule module{};
  CUfunction function{};
  void open(const fs::path& path, const char* entry, int shared) {
    check(cuModuleLoad(&module, path.c_str()), "load AOT cubin");
    check(cuModuleGetFunction(&function, module, entry), "resolve AOT entry");
    check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             shared), "set shared-memory bound");
    check(cuFuncLoad(function), "preload AOT entry");
  }
  ~Module() { if (module && cuModuleUnload(module) != CUDA_SUCCESS) std::terminate(); }
};
constexpr std::size_t wq_a_bytes = 1024U * 4096U;
constexpr std::size_t wq_a_scale_bytes = 8U * 32U;
constexpr std::size_t wq_b_at = wq_a_bytes + wq_a_scale_bytes;
constexpr std::size_t wq_b_bytes = 32768U * 1024U;
constexpr std::size_t wq_b_scale_bytes = 256U * 8U;
constexpr std::size_t wkv_at = wq_b_at + wq_b_bytes + wq_b_scale_bytes;
constexpr std::size_t wkv_bytes = 512U * 4096U;
constexpr std::size_t wkv_scale_bytes = 4U * 32U;
constexpr std::size_t wo_b_at = wkv_at + wkv_bytes + wkv_scale_bytes;
constexpr std::size_t wo_b_bytes = 4096U * 8192U;
constexpr std::size_t wo_b_scale_bytes = 32U * 64U;
constexpr std::size_t q_norm_at = wo_b_at + wo_b_bytes + wo_b_scale_bytes;
constexpr std::size_t kv_norm_at = q_norm_at + 1024U * 2U;
constexpr std::size_t sink_at = kv_norm_at + 512U * 2U;
constexpr std::size_t wo_a_at = sink_at + 64U * 4U;
constexpr std::size_t pack_bytes = wo_a_at + 8192U * 4096U * 2U;
static_assert(pack_bytes == 140'516'992);

std::vector<char> snapshot(CUdeviceptr pointer, std::size_t bytes, CUstream stream) {
  check(cuStreamSynchronize(stream), "drain FP8 projection");
  std::vector<char> value(bytes);
  check(cuMemcpyDtoH(value.data(), pointer, bytes), "download projection");
  return value;
}
void compare(const std::vector<char>& actual, const fs::path& expected) {
  const auto reference = read(expected, actual.size());
  if (actual != reference) {
    const auto mismatch = std::mismatch(actual.begin(), actual.end(), reference.begin());
    const auto byte = static_cast<std::size_t>(mismatch.first - actual.begin());
    std::size_t differing_words{};
    for (std::size_t i = 0; i + 1 < actual.size(); i += 2)
      differing_words += actual[i] != reference[i] || actual[i + 1] != reference[i + 1];
    throw std::runtime_error(expected.filename().string() + " differs at byte " +
                             std::to_string(byte) + "; differing 16-bit words=" +
                             std::to_string(differing_words));
  }
}

void run_sparse_tp2(const fs::path& cubin, const fs::path& oracle) {
  constexpr std::size_t all_heads_bytes = 64 * 512 * 2, guard = 256;
  const auto kv_bytes = fs::file_size(oracle / "sparse_kv_bf16.bin");
  const auto index_bytes = fs::file_size(oracle / "sparse_indices_i32.bin");
  if (!kv_bytes || kv_bytes % 1024 || kv_bytes > 1152 * 1024 ||
      !index_bytes || index_bytes % 4 || index_bytes > 1152 * 4)
    throw std::runtime_error("local-head probe KV/index extent differs");
  int keys = static_cast<int>(kv_bytes / 1024), topk = static_cast<int>(index_bytes / 4);
  const auto q_raw = read(oracle / "sparse_q_bf16.bin", all_heads_bytes);
  const auto kv_raw = read(oracle / "sparse_kv_bf16.bin", kv_bytes);
  const auto sink_raw = read(oracle / "sparse_sink_fp32.bin", 64 * 4);
  const auto indices_raw = read(oracle / "sparse_indices_i32.bin", index_bytes);
  bool any_key = false;
  for (std::size_t offset = 0; offset < index_bytes; offset += 4) {
    std::int32_t id{};
    std::memcpy(&id, indices_raw.data() + offset, 4);
    if (id < -1 || id >= keys) throw std::runtime_error("sparse index exceeds KV extent");
    any_key |= id >= 0;
  }
  if (!any_key) throw std::runtime_error("sparse fixture has no valid key");
  Context context;
  Stream stream;
  Module kernel;
  // Actual generated host launch: H32/KV16, 128 threads, 51,696 dynamic bytes.
  kernel.open(cubin, "sparse_attn_kernel__kernel", 51696);
  Buffer q(q_raw.size()), kv(kv_raw.size()), sink(sink_raw.size()), indices(index_bytes);
  Buffer output(all_heads_bytes + 2 * guard);
  check(cuMemcpyHtoD(q.value, q_raw.data(), q_raw.size()), "upload local-head Q");
  check(cuMemcpyHtoD(kv.value, kv_raw.data(), kv_raw.size()), "upload shared KV");
  check(cuMemcpyHtoD(sink.value, sink_raw.data(), sink_raw.size()), "upload head sinks");
  check(cuMemcpyHtoD(indices.value, indices_raw.data(), indices_raw.size()), "upload indices");
  for (int repeat = 0; repeat < 2; ++repeat) {
    check(cuMemsetD8Async(output.value, 0xa5, all_heads_bytes + 2 * guard, stream.value),
          "initialize local-head output guards");
    for (int rank = 0; rank < 2; ++rank) {
      CUdeviceptr local_q = q.value + rank * all_heads_bytes / 2;
      CUdeviceptr local_out = output.value + guard + rank * all_heads_bytes / 2;
      CUdeviceptr local_sink = sink.value + rank * 32 * sizeof(float);
      int batch = 1, positions = 1;
      std::array<void*, 9> args{&local_sink, &kv.value, &local_out, &local_q,
                                &indices.value, &batch, &positions, &keys, &topk};
      check(cuLaunchKernel(kernel.function, 1, 1, 1, 128, 1, 1, 51696,
                           stream.value, args.data(), nullptr), "rank-local sparse Attention");
    }
    const auto actual = snapshot(output.value, all_heads_bytes + 2 * guard, stream.value);
    const auto untouched = [](char c) { return static_cast<unsigned char>(c) == 0xa5; };
    if (!std::all_of(actual.begin(), actual.begin() + guard, untouched) ||
        !std::all_of(actual.end() - guard, actual.end(), untouched))
      throw std::runtime_error("rank-local sparse output guard changed");
    compare(std::vector<char>(actual.begin() + guard, actual.end() - guard),
            oracle / "sparse_output_bf16.bin");
  }
  std::cout << "V4 H32 sparse TP2: 32768 BF16 words bit-exact, 2 repeats, guards intact; keys="
            << keys << ", topk=" << topk << '\n';
}

void run(const fs::path& expert_aot, const fs::path& attention_aot,
         const fs::path& package, const fs::path& oracle,
         const fs::path& wo_oracle, const fs::path& glue_cubin,
         const fs::path& head_norm_oracle) {
  const auto pack = read(package / "attention.pack", pack_bytes);
  const auto hidden_raw = read(oracle / "attention_input_bf16.bin", 4096 * 2);
  const auto sparse_q_raw = read(oracle / "sparse_q_bf16.bin", 64 * 512 * 2);
  const auto sparse_sink_raw = read(oracle / "sparse_sink_fp32.bin", 64 * 4);
  const auto sparse_indices_raw = read(oracle / "sparse_indices_i32.bin", 4);
  const auto wo_input_raw = read(wo_oracle / "wo_b_input_bf16.bin", 8192 * 2);
  Context context;
  Stream stream;
  Module quant_hidden, quant_q, quant_kv, quant_wo, wq_a, wq_b, wkv, wo_b, sparse;
  Module weighted_norm, head_norm, rope;
  quant_hidden.open(expert_aot / "cubins/quant_hidden.cubin",
                    "act_quant_kernel__kernel", 8192);
  quant_q.open(attention_aot / "cubins/quant_q.cubin", "act_quant_kernel__kernel", 8192);
  quant_kv.open(attention_aot / "cubins/quant_kv.cubin", "act_quant_kernel__kernel", 4096);
  quant_wo.open(attention_aot / "cubins/quant_wo.cubin", "act_quant_kernel__kernel", 8192);
  wq_a.open(attention_aot / "cubins/wq_a.cubin", "fp8_gemm_kernel__kernel", 20608);
  wq_b.open(attention_aot / "cubins/wq_b.cubin", "fp8_gemm_kernel__kernel", 20608);
  wkv.open(attention_aot / "cubins/wkv.cubin", "fp8_gemm_kernel__kernel", 20608);
  wo_b.open(attention_aot / "cubins/wo_b.cubin", "fp8_gemm_kernel__kernel", 20608);
  sparse.open(attention_aot / "cubins/sparse.cubin", "sparse_attn_kernel__kernel", 87024);
  weighted_norm.open(glue_cubin, "deepseek_v4_weighted_rmsnorm", 0);
  head_norm.open(glue_cubin, "deepseek_v4_head_rmsnorm", 0);
  rope.open(glue_cubin, "deepseek_v4_base_rope", 0);
  Buffer weights(pack_bytes), hidden(hidden_raw.size()), hidden_fp8(4096), hidden_scale(32),
      q_fp8(1024), q_scale(8),
      q_a(1024 * 2), q_b(32768 * 2), kv(512 * 2),
      qnorm_native(1024 * 2), kvnorm_native(512 * 2),
      q_heads(32768 * 2), q_head_scale(64 * 2),
      kv_nope(448 * 2), kv_nope_scale(7), sparse_kv_native(512 * 2),
      sparse_indices(sparse_indices_raw.size()),
      sparse_output(sparse_q_raw.size()), sparse_inverse(sparse_q_raw.size()),
      wo_input(wo_input_raw.size()), wo_fp8(8192), wo_scale(64),
      wo_output(4096 * 2), blas_workspace(4 * 1024 * 1024);
  Blas blas(stream.value, reinterpret_cast<void*>(blas_workspace.value),
            4 * 1024 * 1024);
  check(cuMemcpyHtoD(weights.value, pack.data(), pack.size()), "upload Attention Block");
  check(cuMemcpyHtoD(hidden.value, hidden_raw.data(), hidden_raw.size()),
        "upload Attention hidden");
  if (sparse_indices_raw != std::vector<char>{0, 0, 0, 0})
    throw std::runtime_error("first-token sparse index differs");
  if (!std::equal(sparse_sink_raw.begin(), sparse_sink_raw.end(),
                  pack.begin() + static_cast<std::ptrdiff_t>(sink_at)))
    throw std::runtime_error("Attention Package sink differs from official layer");
  int rows = 1;
  auto launch = [&] {
    std::array<void*, 4> quant_hidden_args{&hidden_scale.value, &hidden.value,
                                            &hidden_fp8.value, &rows};
    check(cuLaunchKernel(quant_hidden.function, 1, 32, 1, 128, 1, 1, 8192,
                         stream.value, quant_hidden_args.data(), nullptr), "quantize hidden");
    CUdeviceptr wa = weights.value, sa = wa + wq_a_bytes;
    CUdeviceptr wb = weights.value + wq_b_at, sb = wb + wq_b_bytes;
    CUdeviceptr wk = weights.value + wkv_at, sk = wk + wkv_bytes;
    std::array<void*, 6> wq_a_args{&hidden_fp8.value, &wa, &q_a.value,
                                   &hidden_scale.value, &sa, &rows};
    std::array<void*, 6> wkv_args{&hidden_fp8.value, &wk, &kv.value,
                                  &hidden_scale.value, &sk, &rows};
    check(cuLaunchKernel(wq_a.function, 8, 1, 1, 128, 1, 1, 20608,
                         stream.value, wq_a_args.data(), nullptr), "WQ-A");
    check(cuLaunchKernel(wkv.function, 4, 1, 1, 128, 1, 1, 20608,
                         stream.value, wkv_args.data(), nullptr), "WKV");
    CUdeviceptr q_weight = weights.value + q_norm_at;
    CUdeviceptr kv_weight = weights.value + kv_norm_at;
    int q_elements = 1024, kv_elements = 512;
    std::array<void*, 4> qnorm_args{&q_a.value, &q_weight,
                                    &qnorm_native.value, &q_elements};
    std::array<void*, 4> kvnorm_args{&kv.value, &kv_weight,
                                     &kvnorm_native.value, &kv_elements};
    check(cuLaunchKernel(weighted_norm.function, 1, 1, 1, 256, 1, 1, 0,
                         stream.value, qnorm_args.data(), nullptr), "native Q norm");
    check(cuLaunchKernel(weighted_norm.function, 1, 1, 1, 256, 1, 1, 0,
                         stream.value, kvnorm_args.data(), nullptr), "native KV norm");
    std::array<void*, 4> quant_q_args{&q_scale.value, &qnorm_native.value,
                                      &q_fp8.value, &rows};
    check(cuLaunchKernel(quant_q.function, 1, 8, 1, 128, 1, 1, 8192,
                         stream.value, quant_q_args.data(), nullptr), "quantize Q norm");
    std::array<void*, 6> wq_b_args{&q_fp8.value, &wb, &q_b.value,
                                   &q_scale.value, &sb, &rows};
    check(cuLaunchKernel(wq_b.function, 256, 1, 1, 128, 1, 1, 20608,
                         stream.value, wq_b_args.data(), nullptr), "WQ-B");
    std::array<void*, 3> head_args{&q_b.value, &q_heads.value,
                                   &q_head_scale.value};
    check(cuLaunchKernel(head_norm.function, 64, 1, 1, 256, 1, 1, 0,
                         stream.value, head_args.data(), nullptr), "native Q head norm");
    int position = 0, q_heads_count = 64, kv_heads_count = 1, inverse = 0;
    std::array<void*, 4> q_rope_args{&q_heads.value, &position,
                                     &q_heads_count, &inverse};
    std::array<void*, 4> kv_rope_args{&kvnorm_native.value, &position,
                                      &kv_heads_count, &inverse};
    check(cuLaunchKernel(rope.function, 8, 1, 1, 256, 1, 1, 0,
                         stream.value, q_rope_args.data(), nullptr), "native Q RoPE");
    check(cuLaunchKernel(rope.function, 1, 1, 1, 256, 1, 1, 0,
                         stream.value, kv_rope_args.data(), nullptr), "native KV RoPE");
    CUdeviceptr kv_input = kvnorm_native.value;
    std::array<void*, 4> quant_kv_args{&kv_nope_scale.value, &kv_input,
                                       &kv_nope.value, &rows};
    check(cuLaunchKernel(quant_kv.function, 1, 7, 1, 128, 1, 1, 4096,
                         stream.value, quant_kv_args.data(), nullptr),
          "native KV FP8 simulation");
    check(cuMemcpyDtoDAsync(sparse_kv_native.value, kvnorm_native.value,
                            512 * 2, stream.value), "copy KV with RoPE");
    check(cuMemcpyDtoDAsync(sparse_kv_native.value, kv_nope.value,
                            448 * 2, stream.value), "apply KV FP8 simulation");
    check(cuMemsetD32Async(sparse_indices.value, 0, 1, stream.value),
          "generate first-token sparse index");
  };
  launch();
  const std::array first{snapshot(q_a.value, 1024 * 2, stream.value),
                         snapshot(q_b.value, 32768 * 2, stream.value),
                         snapshot(kv.value, 512 * 2, stream.value),
                         snapshot(qnorm_native.value, 1024 * 2, stream.value),
                         snapshot(kvnorm_native.value, 512 * 2, stream.value),
                         snapshot(q_head_scale.value, 64 * 2, stream.value),
                         snapshot(q_heads.value, 32768 * 2, stream.value),
                         snapshot(sparse_kv_native.value, 512 * 2, stream.value)};
  launch();
  const std::array second{snapshot(q_a.value, 1024 * 2, stream.value),
                          snapshot(q_b.value, 32768 * 2, stream.value),
                          snapshot(kv.value, 512 * 2, stream.value),
                          snapshot(qnorm_native.value, 1024 * 2, stream.value),
                          snapshot(kvnorm_native.value, 512 * 2, stream.value),
                          snapshot(q_head_scale.value, 64 * 2, stream.value),
                          snapshot(q_heads.value, 32768 * 2, stream.value),
                          snapshot(sparse_kv_native.value, 512 * 2, stream.value)};
  if (first != second) throw std::runtime_error("FP8 projection changed on identical replay");
  compare(second[0], oracle / "wq_a_bf16.bin");
  compare(second[1], oracle / "wq_b_bf16.bin");
  compare(second[2], oracle / "wkv_bf16.bin");
  compare(second[3], oracle / "q_norm_bf16.bin");
  compare(second[4], oracle / "kv_norm_bf16.bin");
  compare(second[5], head_norm_oracle / "scale_bf16.bin");
  compare(second[6], oracle / "sparse_q_bf16.bin");
  compare(second[7], oracle / "sparse_kv_bf16.bin");
  int batch = 1, positions = 1, keys = 1, topk = 1;
  const auto launch_sparse = [&] {
    CUdeviceptr sink = weights.value + sink_at;
    std::array<void*, 9> arguments{&sink, &sparse_kv_native.value,
                                   &sparse_output.value, &q_heads.value,
                                   &sparse_indices.value, &batch, &positions,
                                   &keys, &topk};
    check(cuLaunchKernel(sparse.function, 1, 1, 1, 256, 1, 1, 87024,
                         stream.value, arguments.data(), nullptr), "one-key sparse Attention");
  };
  launch_sparse();
  const auto sparse_first = snapshot(sparse_output.value, sparse_q_raw.size(), stream.value);
  launch_sparse();
  const auto sparse_second = snapshot(sparse_output.value, sparse_q_raw.size(), stream.value);
  if (sparse_first != sparse_second)
    throw std::runtime_error("sparse Attention changed on identical replay");
  compare(sparse_second, oracle / "sparse_output_bf16.bin");
  const auto launch_wo = [&] {
    check(cuMemcpyDtoDAsync(sparse_inverse.value, sparse_output.value,
                            sparse_q_raw.size(), stream.value),
          "copy sparse output before inverse RoPE");
    int position = 0, heads = 64, inverse = 1;
    std::array<void*, 4> rope_args{&sparse_inverse.value, &position,
                                   &heads, &inverse};
    check(cuLaunchKernel(rope.function, 8, 1, 1, 256, 1, 1, 0,
                         stream.value, rope_args.data(), nullptr), "inverse Attention RoPE");
    constexpr float alpha = 1.0F, beta = 0.0F;
    check(cublasGemmStridedBatchedEx(
              blas.value, CUBLAS_OP_T, CUBLAS_OP_N, 1024, 1, 4096,
              &alpha, reinterpret_cast<const void*>(weights.value + wo_a_at),
              CUDA_R_16BF, 4096, 1024LL * 4096,
              reinterpret_cast<const void*>(sparse_inverse.value),
              CUDA_R_16BF, 4096, 4096,
              &beta, reinterpret_cast<void*>(wo_input.value),
              CUDA_R_16BF, 1024, 1024, 8,
              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
          "grouped BF16 WO-A");
    std::array<void*, 4> quant_args{&wo_scale.value, &wo_input.value,
                                    &wo_fp8.value, &rows};
    check(cuLaunchKernel(quant_wo.function, 1, 64, 1, 128, 1, 1, 8192,
                         stream.value, quant_args.data(), nullptr), "quantize WO-B input");
    CUdeviceptr weight = weights.value + wo_b_at, scale = weight + wo_b_bytes;
    std::array<void*, 6> gemm_args{&wo_fp8.value, &weight, &wo_output.value,
                                   &wo_scale.value, &scale, &rows};
    check(cuLaunchKernel(wo_b.function, 32, 1, 1, 128, 1, 1, 20608,
                         stream.value, gemm_args.data(), nullptr), "WO-B");
  };
  launch_wo();
  const auto wo_input_first = snapshot(wo_input.value, 8192 * 2, stream.value);
  const auto wo_first = snapshot(wo_output.value, 4096 * 2, stream.value);
  launch_wo();
  const auto wo_input_second = snapshot(wo_input.value, 8192 * 2, stream.value);
  const auto wo_second = snapshot(wo_output.value, 4096 * 2, stream.value);
  if (wo_input_first != wo_input_second)
    throw std::runtime_error("WO-A changed on identical replay");
  if (wo_first != wo_second) throw std::runtime_error("WO-B changed on identical replay");
  compare(wo_input_second, wo_oracle / "wo_b_input_bf16.bin");
  compare(wo_second, wo_oracle / "wo_b_output_bf16.bin");
  std::cout << "V4 Attention connected C1: WQ-A/WQ-B/WKV/sparse/WO-A/WO-B bit-exact\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string_view(argv[1]) == "--sparse-tp2") {
      run_sparse_tp2(argv[2], argv[3]);
      return 0;
    }
    if (argc != 8) throw std::runtime_error(
        "usage: attention_driver EXPERT_AOT ATTENTION_AOT ATTENTION_PACK ORACLE WO_ORACLE GLUE_CUBIN HEAD_NORM_ORACLE");
    run(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6], argv[7]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

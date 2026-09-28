// Bounded pure-Driver gate for official V4 layer-0 HC Sinkhorn.
#include <cuda.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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
std::vector<char> read(const fs::path& path, std::size_t length) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream || stream.tellg() != static_cast<std::streamoff>(length))
    throw std::runtime_error("HC artifact extent differs: " + path.string());
  std::vector<char> value(length);
  stream.seekg(0);
  if (!stream.read(value.data(), static_cast<std::streamsize>(length)))
    throw std::runtime_error("HC artifact read failed: " + path.string());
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
    if (major != 12 || minor != 1) throw std::runtime_error("HC requires GB10/sm_121");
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
  explicit Buffer(std::size_t bytes) { check(cuMemAlloc(&value, bytes), "allocate HC buffer"); }
  ~Buffer() { if (cuMemFree(value) != CUDA_SUCCESS) std::terminate(); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
struct Blas {
  cublasHandle_t value{};
  Blas(CUstream stream, void* workspace, std::size_t bytes) {
    check(cublasCreate(&value), "create HC cuBLAS");
    check(cublasSetMathMode(value, CUBLAS_PEDANTIC_MATH), "pedantic HC cuBLAS");
    check(cublasSetStream(value, reinterpret_cast<cudaStream_t>(stream)),
          "set HC cuBLAS stream");
    check(cublasSetWorkspace(value, workspace, bytes), "set HC cuBLAS workspace");
  }
  ~Blas() { if (value && cublasDestroy(value) != CUBLAS_STATUS_SUCCESS) std::terminate(); }
};
struct Module {
  CUmodule value{};
  CUfunction function{};
  Module(const fs::path& path, const char* entry, int shared) {
    check(cuModuleLoad(&value, path.c_str()), "load HC cubin");
    check(cuModuleGetFunction(&function, value, entry),
          "resolve HC entry");
    check(cuFuncSetAttribute(function,
                             CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             shared), "set HC shared-memory bound");
    check(cuFuncLoad(function), "preload HC entry");
  }
  ~Module() { if (value && cuModuleUnload(value) != CUDA_SUCCESS) std::terminate(); }
};
std::vector<char> snapshot(CUdeviceptr pointer, std::size_t bytes, CUstream stream) {
  check(cuStreamSynchronize(stream), "drain HC Sinkhorn");
  std::vector<char> result(bytes);
  check(cuMemcpyDtoH(result.data(), pointer, bytes), "download HC output");
  return result;
}
void compare(const std::vector<char>& observed, const fs::path& reference) {
  const auto expected = read(reference, observed.size());
  if (observed != expected) {
    const auto mismatch = std::mismatch(observed.begin(), observed.end(), expected.begin());
    throw std::runtime_error(reference.filename().string() + " differs at byte " +
                             std::to_string(mismatch.first - observed.begin()));
  }
}
void run(const fs::path& aot, const fs::path& glue_cubin,
         const fs::path& package, const fs::path& layer_reference,
         const fs::path& hc_oracle, const fs::path& coefficients) {
  constexpr std::size_t pack_bytes = 3'163'136;
  const auto packed = read(package / "hc.pack", pack_bytes);
  const auto expanded = read(layer_reference / "expanded_input_bf16.bin", 4 * 4096 * 2);
  Context context;
  Stream stream;
  Module sinkhorn(aot / "cubins/sinkhorn.cubin", "hc_split_sinkhorn_kernel__kernel", 96);
  Module convert(glue_cubin, "deepseek_v4_hc_bf16_to_fp32", 0);
  Module scale_mixes(glue_cubin, "deepseek_v4_hc_scale_mixes", 0);
  Module hc_pre(glue_cubin, "deepseek_v4_hc_pre", 0);
  Module rmsnorm(glue_cubin, "deepseek_v4_hc_rmsnorm4096", 0);
  Module hc_post(glue_cubin, "deepseek_v4_hc_post", 0);
  Buffer weights(pack_bytes), state(4 * 4096 * 2), branch(4096 * 2),
      flat(4 * 4096 * 4), mixes(24 * 4), rsqrt(4),
      pre(4 * 4), post(4 * 4), comb(16 * 4),
      pre_hidden(4096 * 2), normalized(4096 * 2), next_state(4 * 4096 * 2),
      blas_workspace(4 * 1024 * 1024);
  Blas blas(stream.value, reinterpret_cast<void*>(blas_workspace.value),
            4 * 1024 * 1024);
  check(cuMemcpyHtoD(weights.value, packed.data(), packed.size()), "upload HC pack");
  check(cuMemcpyHtoD(state.value, expanded.data(), expanded.size()),
        "upload expanded layer input");
  struct Side {
    const char* name;
    std::size_t fn, scale, base, norm;
    const char* branch_file;
    const char* normalized_file;
  };
  constexpr std::array sides{
      Side{"attn", 0, 1'572'864, 1'573'120, 1'573'376,
           "attention_output_bf16.bin", "attention_input_bf16.bin"},
      Side{"ffn", 1'581'568, 3'154'432, 3'154'688, 3'154'944,
           "ffn_output_bf16.bin", "ffn_input_bf16.bin"}};
  for (const auto& side : sides) {
    const auto update = read(layer_reference / side.branch_file, 4096 * 2);
    check(cuMemcpyHtoD(branch.value, update.data(), update.size()), "upload HC branch output");
    const auto launch = [&] {
      std::array<void*, 2> convert_args{&state.value, &flat.value};
      check(cuLaunchKernel(convert.function, 64, 1, 1, 256, 1, 1, 0,
                           stream.value, convert_args.data(), nullptr),
            "convert HC state to FP32");
      constexpr float alpha = 1.0F, beta = 0.0F;
      check(cublasSgemm(blas.value, CUBLAS_OP_T, CUBLAS_OP_N,
                        24, 1, 4 * 4096, &alpha,
                        reinterpret_cast<const float*>(weights.value + side.fn),
                        4 * 4096, reinterpret_cast<const float*>(flat.value),
                        4 * 4096, &beta, reinterpret_cast<float*>(mixes.value), 24),
            "HC FP32 mixes GEMM");
      std::array<void*, 3> scale_args{&flat.value, &mixes.value, &rsqrt.value};
      check(cuLaunchKernel(scale_mixes.function, 1, 1, 1, 256, 1, 1, 0,
                           stream.value, scale_args.data(), nullptr),
            "scale HC mixes");
      CUdeviceptr scale = weights.value + side.scale, base = weights.value + side.base;
      int rows = 1;
      std::array<void*, 7> arguments{&comb.value, &base, &scale, &mixes.value,
                                     &post.value, &pre.value, &rows};
      check(cuLaunchKernel(sinkhorn.function, 1, 1, 1, 64, 1, 1, 96,
                           stream.value, arguments.data(), nullptr), "launch HC Sinkhorn");
      std::array<void*, 3> pre_args{&state.value, &pre.value, &pre_hidden.value};
      check(cuLaunchKernel(hc_pre.function, 16, 1, 1, 256, 1, 1, 0,
                           stream.value, pre_args.data(), nullptr), "HC pre");
      CUdeviceptr gamma = weights.value + side.norm;
      std::array<void*, 3> norm_args{&pre_hidden.value, &gamma, &normalized.value};
      check(cuLaunchKernel(rmsnorm.function, 1, 1, 1, 256, 1, 1, 0,
                           stream.value, norm_args.data(), nullptr), "HC RMSNorm");
      std::array<void*, 5> post_args{&branch.value, &state.value, &post.value,
                                     &comb.value, &next_state.value};
      check(cuLaunchKernel(hc_post.function, 64, 1, 1, 256, 1, 1, 0,
                           stream.value, post_args.data(), nullptr), "HC post");
    };
    const auto capture = [&] {
      return std::array{snapshot(rsqrt.value, 4, stream.value),
                        snapshot(mixes.value, 24 * 4, stream.value),
                        snapshot(pre.value, 4 * 4, stream.value),
                        snapshot(post.value, 4 * 4, stream.value),
                        snapshot(comb.value, 16 * 4, stream.value),
                        snapshot(pre_hidden.value, 4096 * 2, stream.value),
                        snapshot(normalized.value, 4096 * 2, stream.value),
                        snapshot(next_state.value, 4 * 4096 * 2, stream.value)};
    };
    launch();
    const auto first = capture();
    launch();
    const auto second = capture();
    if (first != second) throw std::runtime_error("HC chain replay differs");
    const std::string prefix(side.name);
    compare(second[0], hc_oracle / (prefix + "_rsqrt_fp32.bin"));
    compare(second[1], hc_oracle / (prefix + "_mixes_fp32.bin"));
    compare(second[2], coefficients / (prefix + "_pre_coeff_fp32.bin"));
    compare(second[3], coefficients / (prefix + "_post_fp32.bin"));
    compare(second[4], coefficients / (prefix + "_comb_fp32.bin"));
    compare(second[5], hc_oracle / (prefix + "_pre_bf16.bin"));
    compare(second[6], layer_reference / side.normalized_file);
    compare(second[7], hc_oracle / (prefix + "_after_hc_bf16.bin"));
    check(cuMemcpyDtoDAsync(state.value, next_state.value, expanded.size(),
                            stream.value), "advance HC state");
  }
  std::cout << "V4 HC connected C1: attn/ffn mixes/pre/norm/post bit-exact\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 7)
      throw std::runtime_error("usage: hc_driver HC_AOT HC_GLUE HC_PACK LAYER_REFERENCE HC_ORACLE COEFF_ORACLE");
    run(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6]);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

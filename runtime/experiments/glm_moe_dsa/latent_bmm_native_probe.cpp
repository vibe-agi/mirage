// Own isolated BLAS harness; no kernel math copied or reimplemented.
// Reference: vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219 attention.py:425,531
// and the externally hash-bound latent-bmm-measurement.json / cublas.log.
// stdin: full q storage, attention output, shared native W storage, Package UK,
// Package UV (58818560 B). No reference output is uploaded; no online repack.
// stdout: observed Q/Value, Package Q/Value (196608 B), only after retirement.
// Isolated measurement only: preallocated vendor workspace does not prove that
// cuBLAS performs no internal allocation/lazy setup. No Runtime/Plugin claim.
#include <cuda.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifndef MIRAGE_LATENT_BMM_SOURCE_SHA256
#error "Compile with MIRAGE_LATENT_BMM_SOURCE_SHA256 bound to this source file"
#endif

namespace {
constexpr char source_sha[] = MIRAGE_LATENT_BMM_SOURCE_SHA256;
static_assert(sizeof(source_sha) == 65, "expected a SHA-256 hex string");
constexpr std::size_t guard = 256, workspace_bytes = 33554432;
constexpr std::array<std::size_t, 5> input_sizes{
    32768, 65536, 29360128, 12582912, 16777216};
constexpr std::array<std::size_t, 4> output_sizes{65536, 32768, 65536, 32768};
struct Call {
  cublasOperation_t transpose;
  int m, k, lda, ldb;
  long long stride_a, stride_b;
  std::size_t weight, input, weight_byte_offset;
};
// cuBLAS column-major parameters, not Torch's row-major argument order.
// Observed UV starts 192 BF16 elements into its shared storage; Package UV does
// NOT. Package UK is contiguous [H,K,N], so its column-major call is N, not T.
constexpr std::array<Call, 4> calls{{
    {CUBLAS_OP_T, 512, 192, 28672, 192, 448, 256, 2, 0, 0},
    {CUBLAS_OP_N, 256, 512, 28672, 512, 448, 512, 2, 1, 384},
    {CUBLAS_OP_N, 512, 192, 512, 192, 98304, 256, 3, 0, 0},
    {CUBLAS_OP_N, 256, 512, 256, 512, 131072, 512, 4, 1, 0},
}};

void require(bool ok, const char* reason) {
  if (!ok) throw std::runtime_error(reason);
}
void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name{};
  cuGetErrorName(result, &name);
  std::cerr << operation << ": " << (name ? name : "CUDA error") << '\n';
  throw std::runtime_error(operation);
}
void blas(cublasStatus_t result, const char* operation) {
  if (result == CUBLAS_STATUS_SUCCESS) return;
  std::cerr << operation << ": cuBLAS status " << static_cast<int>(result) << '\n';
  throw std::runtime_error(operation);
}
void unchanged(const std::byte* first, const std::byte* last) {
  require(std::all_of(first, last, [](auto value) { return value == std::byte{0xa5}; }),
          "BMM writable allocation guard was overwritten");
}
void finite(const std::byte* first, std::size_t size) {
  for (std::size_t i = 0; i < size; i += 2) {
    const auto bits = std::to_integer<unsigned>(first[i]) |
                      (std::to_integer<unsigned>(first[i + 1]) << 8);
    require((bits & 0x7f80U) != 0x7f80U, "BMM output is nonfinite");
  }
}
}  // namespace

int main() {
  try {
    require(std::endian::native == std::endian::little, "little-endian probe only");
    std::array<std::vector<std::byte>, 5> inputs;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      inputs[i].resize(input_sizes[i]);
      std::cin.read(reinterpret_cast<char*>(inputs[i].data()),
                    static_cast<std::streamsize>(inputs[i].size()));
      require(std::cin.good(), "short BMM probe input");
    }
    require(std::cin.peek() == std::char_traits<char>::eof(), "trailing BMM input");
    // All host/device storage is allocated before the eight measured calls.
    std::vector<std::byte> result(196608), current(65536 + 2 * guard), after(29360128);
    std::array<std::byte, 2 * guard> workspace_guards{};
    check(cuInit(0), "init");
    CUdevice device{};
    check(cuDeviceGet(&device, 0), "device");
    int major{}, minor{}, sm_count{}, driver_version{};
    check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device), "major");
    check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device), "minor");
    check(cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
    require(major == 12 && minor == 1 && sm_count == 48, "BMM probe requires GB10 sm_121/48");
    check(cuDriverGetVersion(&driver_version), "driver version");
    CUcontext context{};
    check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
    check(cuCtxPushCurrent(context), "push context");
    std::array<CUdeviceptr, 5> readonly{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      check(cuMemAlloc(&readonly[i], input_sizes[i]), "allocate exact readonly");
      check(cuMemcpyHtoD(readonly[i], inputs[i].data(), input_sizes[i]), "upload readonly");
    }
    // Pageable cuMemcpyHtoD may return after staging; nonblocking streams do
    // not inherit legacy-stream ordering. Fence ALL uploads explicitly.
    check(cuCtxSynchronize(), "complete readonly uploads before nonblocking launches");
    CUstream stream{};
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create stream");
    CUdeviceptr workspace{};
    check(cuMemAlloc(&workspace, workspace_bytes + 2 * guard), "allocate guarded workspace");
    std::array<CUdeviceptr, 4> outputs{};
    for (std::size_t i = 0; i < outputs.size(); ++i)
      check(cuMemAlloc(&outputs[i], output_sizes[i] + 2 * guard), "allocate guarded output");
    cublasHandle_t handle{};
    blas(cublasCreate(&handle), "create cuBLAS handle");
    // SetStream resets user workspace: it must precede SetWorkspace.
    blas(cublasSetStream(handle, reinterpret_cast<cudaStream_t>(stream)), "set stream");
    blas(cublasSetWorkspace(handle, reinterpret_cast<void*>(workspace + guard), workspace_bytes), "set workspace");
    blas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "set default math");
    blas(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST), "set host scalar pointers");
    int cublas_version{};
    blas(cublasGetVersion(handle, &cublas_version), "cuBLAS version");
    // Pinned ATen bmm: alpha=1, beta=0. Logger scalar addresses are not values.
    const float alpha = 1.0F, beta = 0.0F;
    for (int round = 0; round < 2; ++round) {
      std::size_t result_offset = 0;
      for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto& call = calls[i];
        check(cuMemsetD8Async(workspace, 0xa5, workspace_bytes + 2 * guard, stream), "poison workspace");
        check(cuMemsetD8Async(outputs[i], 0xa5, output_sizes[i] + 2 * guard, stream), "poison output");
        blas(cublasGemmStridedBatchedEx(
                 handle, call.transpose, CUBLAS_OP_N, call.m, 1, call.k, &alpha,
                 reinterpret_cast<const void*>(readonly[call.weight] + call.weight_byte_offset),
                 CUDA_R_16BF, call.lda, call.stride_a,
                 reinterpret_cast<const void*>(readonly[call.input]), CUDA_R_16BF,
                 call.ldb, call.stride_b, &beta,
                 reinterpret_cast<void*>(outputs[i] + guard), CUDA_R_16BF,
                 call.m, call.m, 64, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
             "latent cublasGemmStridedBatchedEx");
        check(cuStreamSynchronize(stream), "drain BMM");
        const auto size = output_sizes[i];
        check(cuMemcpyDtoH(current.data(), outputs[i], size + 2 * guard), "read guarded output");
        unchanged(current.data(), current.data() + guard);
        unchanged(current.data() + guard + size, current.data() + 2 * guard + size);
        check(cuMemcpyDtoH(workspace_guards.data(), workspace, guard), "read workspace prefix");
        check(cuMemcpyDtoH(workspace_guards.data() + guard, workspace + guard + workspace_bytes, guard), "read workspace suffix");
        unchanged(workspace_guards.data(), workspace_guards.data() + workspace_guards.size());
        finite(current.data() + guard, size);
        if (round == 0)
          std::copy_n(current.data() + guard, size, result.data() + result_offset);
        else
          require(std::equal(current.data() + guard, current.data() + guard + size,
                             result.data() + result_offset), "repeated BMM output changed");
        result_offset += size;
      }
    }
    for (std::size_t i = 0; i < readonly.size(); ++i) {
      check(cuMemcpyDtoH(after.data(), readonly[i], input_sizes[i]), "read complete readonly");
      require(std::equal(inputs[i].begin(), inputs[i].end(), after.begin()), "BMM readonly storage changed");
    }
    // No result is visible until every stream, handle, allocation and owned
    // context has been retired successfully. Failure exits the isolated process.
    blas(cublasDestroy(handle), "destroy handle");
    for (auto pointer : outputs) check(cuMemFree(pointer), "free output");
    check(cuMemFree(workspace), "free workspace");
    for (auto pointer : readonly) check(cuMemFree(pointer), "free readonly");
    check(cuStreamDestroy(stream), "destroy stream");
    CUcontext popped{};
    check(cuCtxPopCurrent(&popped), "pop context");
    require(popped == context, "BMM context stack changed");
    check(cuDevicePrimaryCtxRelease(device), "release context");
    std::cerr << "{\"protocol\":\"latent-bmm-native-v1\",\"source_sha256\":\"" << source_sha
              << "\",\"cublas_version\":" << cublas_version << ",\"driver_version\":" << driver_version
              << ",\"compute_capability\":[12,1],\"sm_count\":48}\n" << std::flush;
    require(std::cerr.good(), "cannot write BMM native identity");
    std::cout.write(reinterpret_cast<const char*>(result.data()), static_cast<std::streamsize>(result.size()));
    std::cout.flush();
    require(std::cout.good(), "cannot write BMM results");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << std::flush;
    // Do not reuse allocations or publish success after uncertain completion.
    std::_Exit(1);
  }
}

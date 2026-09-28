#include <cuda.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(CUresult status, const char* operation) {
  if (status == CUDA_SUCCESS) return;
  const char* name = nullptr;
  cuGetErrorName(status, &name);
  throw std::runtime_error(std::string(operation) + ": " +
                           (name == nullptr ? "unknown" : name));
}

std::vector<char> read(const std::filesystem::path& path, std::size_t bytes) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("FP4 probe input extent differs: " + path.string());
  std::vector<char> result(bytes);
  input.seekg(0);
  if (!input.read(result.data(), static_cast<std::streamsize>(bytes)))
    throw std::runtime_error("FP4 probe input read failed: " + path.string());
  return result;
}

struct Buffer {
  CUdeviceptr address{};
  explicit Buffer(std::size_t bytes) { check(cuMemAlloc(&address, bytes), "cuMemAlloc"); }
  ~Buffer() { if (address != 0) cuMemFree(address); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

void upload(const Buffer& buffer, const std::vector<char>& bytes) {
  check(cuMemcpyHtoD(buffer.address, bytes.data(), bytes.size()), "cuMemcpyHtoD");
}

void launch(CUfunction gemm, CUdeviceptr input, CUdeviceptr weight,
            CUdeviceptr output, CUdeviceptr input_scale,
            CUdeviceptr weight_scale, int rows, unsigned tiles,
            CUstream stream) {
  std::array<void*, 6> args{&input, &weight, &output, &input_scale,
                            &weight_scale, &rows};
  check(cuLaunchKernel(gemm, tiles, 1, 1, 128, 1, 1, 14336, stream,
                       args.data(), nullptr), "cuLaunchKernel(FP4 GEMM)");
}

}  // namespace

int main(int argc, char** argv) try {
  if ((argc != 3 && argc != 4) ||
      (std::string(argv[2]) != "up" && std::string(argv[2]) != "down") ||
      (argc == 4 && std::string(argv[3]) != "vary"))
    throw std::runtime_error("usage: probe_fp4_gemm_batch REPORT_ROOT up|down [vary]");
  const std::filesystem::path root(argv[1]);
  const bool up = std::string(argv[2]) == "up";
  const bool vary = argc == 4;
  const auto a_row = up ? 5120U : 2304U;
  const auto scale_row = up ? 160U : 72U;
  const auto output_row = up ? 4608U : 10240U;
  const auto tiles = up ? 18U : 40U;
  const auto oracle = root / "native-aot/oracle";
  const auto samples = root / "bounded-inputs/samples";
  const auto cubin = root / "native-aot/cubins" /
                     (up ? "gemm_up.cubin" : "gemm_down.cubin");
  const auto source_a = read(oracle / (up ? "input_fp8.bin" : "swiglu_fp8.bin"), a_row);
  const auto source_scale = read(oracle / (up ? "input_scale_e8m0.bin" :
                                          "swiglu_scale_e8m0.bin"), scale_row);
  const auto source_weight = read(samples / (up ? "00.bin" : "02.bin"), 5898240);
  const auto source_weight_scale = read(samples / (up ? "01.bin" : "03.bin"), 368640);

  constexpr unsigned max_rows = 16;
  std::vector<char> a(max_rows * a_row), scales(max_rows * scale_row);
  for (unsigned row = 0; row < max_rows; ++row) {
    for (unsigned index = 0; index < a_row; ++index)
      a[row * a_row + index] =
          source_a[(index + (vary ? row * 32 : 0)) % a_row];
    for (unsigned index = 0; index < scale_row; ++index)
      scales[row * scale_row + index] =
          source_scale[(index + (vary ? row : 0)) % scale_row];
  }
  check(cuInit(0), "cuInit");
  CUdevice device{};
  CUcontext context{};
  CUstream stream{};
  CUmodule module{};
  CUfunction gemm{};
  check(cuDeviceGet(&device, 0), "cuDeviceGet");
  check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
  check(cuCtxSetCurrent(context), "cuCtxSetCurrent");
  check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
  check(cuModuleLoad(&module, cubin.c_str()), "cuModuleLoad");
  check(cuModuleGetFunction(&gemm, module, "fp4_gemm_kernel__kernel"),
        "cuModuleGetFunction");
  {
    Buffer input(a.size()), input_scale(scales.size());
    Buffer weight(source_weight.size()), weight_scale(source_weight_scale.size());
    Buffer separate(max_rows * output_row), grouped(max_rows * output_row);
    upload(input, a);
    upload(input_scale, scales);
    upload(weight, source_weight);
    upload(weight_scale, source_weight_scale);

    for (const int rows : {1, 2, 4, 8, 16}) {
      const auto separate_launch = [&] {
        for (int row = 0; row < rows; ++row)
          launch(gemm, input.address + row * a_row, weight.address,
                 separate.address + row * output_row,
                 input_scale.address + row * scale_row, weight_scale.address,
                 1, tiles, stream);
      };
      const auto grouped_launch = [&] {
        launch(gemm, input.address, weight.address, grouped.address,
               input_scale.address, weight_scale.address, rows, tiles, stream);
      };
      separate_launch();
      grouped_launch();
      check(cuStreamSynchronize(stream), "cuStreamSynchronize(compare)");
      std::vector<char> expected(rows * output_row), actual(rows * output_row);
      check(cuMemcpyDtoH(expected.data(), separate.address, expected.size()),
            "cuMemcpyDtoH(separate)");
      check(cuMemcpyDtoH(actual.data(), grouped.address, actual.size()),
            "cuMemcpyDtoH(grouped)");
      if (actual != expected)
        throw std::runtime_error("grouped FP4 GEMM differs from repeated M=1 at M=" +
                                 std::to_string(rows));

      constexpr int repeats = 20;
      const auto time = [&](const auto& work) {
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) work();
        check(cuStreamSynchronize(stream), "cuStreamSynchronize(timing)");
        return std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - begin).count() / repeats;
      };
      const double separate_us = time(separate_launch);
      const double grouped_us = time(grouped_launch);
      std::cout << (up ? "up" : "down") << " pattern="
                << (vary ? "varied" : "repeated") << " M=" << rows
                << " exact=1 separate_us=" << separate_us
                << " grouped_us=" << grouped_us
                << " speedup=" << separate_us / grouped_us << '\n';
    }
  }
  check(cuModuleUnload(module), "cuModuleUnload");
  check(cuStreamDestroy(stream), "cuStreamDestroy");
  check(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease");
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
